#!/usr/bin/env bash
# Routing experiments on one set of engines: N engines (TPE tiles each) started once, then the same multi-turn / mixed-length workload is run
# through common/serve/lb.py under several policies. The engines' prefix caches are flushed between policies (POST /reset_prefix_cache), so every
# policy starts cold. Output: $LOGS/<TAG>.out with one SESSION_JSON= line per policy.
#
#   KEY=<models.sh key> POLICIES="rr sticky" [NREP=6 TPE=2 SESSIONS=24 TURNS=4 CTX=3000 MIXED=0 OUTTOK=32 TAG=route_x EXTRA_ENGINE='...' ] common/vllm/route_bench.sh
# Policy strings: rr | sticky | "length:LONGTOKENS:LONGIDXS" e.g. length:2048:0,1   (long prompts to engines 0,1)
# SAME_PROMPTS=1 gives every policy the same session prompts (matched comparison); repeat a policy in POLICIES to see run-to-run noise.
# Engine layouts with unequal TP (e.g. 2 x TP4 + 2 x TP2) use LAYOUT="4 4 2 2" instead of NREP/TPE.
set -o pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"; source "$REPO/common/vllm/models.sh"
cfg "${KEY:?}" || exit 2
NREP=${NREP:-6}; TPE_DEFAULT=${TPE_OVERRIDE:-$TPE}; LAYOUT=${LAYOUT:-$(printf '%s ' $(for _ in $(seq 1 $NREP); do echo $TPE_DEFAULT; done))}
POLICIES=${POLICIES:-"rr sticky"}; SESSIONS=${SESSIONS:-24}; TURNS=${TURNS:-4}; CTX=${CTX:-3000}; OUTTOK=${OUTTOK:-32}; MML=${MML:-32768}
TAG=${TAG:-route_$KEY}; OUT="$LOGS/$TAG.out"; : > "$OUT"; BASE_PORT=${BASE_PORT:-8401}; LB_PORT=${LB_PORT:-8400}; STAGGER=${STAGGER_ENGINES:-30}
KV=${KVGIB_OVERRIDE:-$KVGIB}; EXTRA="$EXTRA_ARGS --max-num-batched-tokens 16384 ${EXTRA_ENGINE:-}"
[ "$OVERLAY_KERNELS" != 0 ] && export OVERLAY_KERNELS
vllm_env; vllm_overlays
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false XPUGRAPH=1 VLLM_XPU_ENABLE_XPU_GRAPH=1 VLLM_SERVER_DEV_MODE=1   # dev mode exposes /reset_prefix_cache
export TIKTOKEN_RS_CACHE_DIR=${TIKTOKEN_RS_CACHE_DIR:-$DATA/tiktoken/.tiktoken_cache} NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
echo "$(date -Is) host=$(hostname) key=$KEY layout=[$LAYOUT] policies=[$POLICIES] sessions=$SESSIONS turns=$TURNS ctx=$CTX mixed=${MIXED:-0} extra=[$EXTRA]" | tee -a "$OUT"
pids=(); backs=(); first=0; i=0; T0=$(date +%s)
for tp in $LAYOUT; do
  port=$((BASE_PORT+i)); backs+=("http://127.0.0.1:$port")
  ( export ZE_AFFINITY_MASK=$(seq -s, $first $((first+tp-1))); vllm_cache "${TAG}_e$i"; export VLLM_RPC_BASE_PATH="/tmp/s_${PBS_JOBID%%.*}_${TAG}_$i"; mkdir -p "$VLLM_RPC_BASE_PATH"
    exec "$VLLM_BIN" serve "$MODEL" --tensor-parallel-size "$tp" --max-model-len "$MML" --max-num-seqs ${MNS:-32} --gpu-memory-utilization "$MEMUTIL" \
      --kv-cache-memory-bytes $((KV*1073741824)) --served-model-name "$SERVED" --host 127.0.0.1 --port "$port" $EXTRA ) > "$LOGS/${TAG}_engine$i.out" 2>&1 &
  pids+=($!); first=$((first+tp)); i=$((i+1)); sleep "$STAGGER"
done
LBP=""; cleanup() { [ -n "$LBP" ] && kill $LBP 2>/dev/null; for p in "${pids[@]}"; do kill "$p" 2>/dev/null; done; sleep 5; for p in "${pids[@]}"; do kill -9 "$p" 2>/dev/null; done; pkill -u "$USER" -f "vllm serve $MODEL" 2>/dev/null; }
trap cleanup EXIT
for k in "${!backs[@]}"; do
  until curl -sf "${backs[$k]}/health" >/dev/null 2>&1; do
    kill -0 "${pids[$k]}" 2>/dev/null || { echo "ENGINE_DIED $k"; grep -E "Error" "$LOGS/${TAG}_engine$k.out" | grep -vE "File |warn" | tail -3 | cut -c1-250 | tee -a "$OUT"; exit 4; }
    [ $(( $(date +%s) - T0 )) -gt "${LOAD_TIMEOUT:-2400}" ] && { echo LOAD_TIMEOUT | tee -a "$OUT"; exit 5; }
    sleep 10
  done
done
echo "$(date -Is) engines ready after $(( $(date +%s) - T0 ))s" | tee -a "$OUT"
for pol in $POLICIES; do
  # a different seed per policy gives fresh session prompts, so no policy can reuse another's cached prefixes even if the reset were missed
  PSEED=$((11 + 100 * ${pidx:-0})); pidx=$(( ${pidx:-0} + 1 ))
  [ "${SAME_PROMPTS:-0}" = 1 ] && PSEED=11    # identical session prompts for every policy (caches are reset in between): a matched comparison
  for b in "${backs[@]}"; do code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$b/reset_prefix_cache"); [ "$code" = 200 ] || echo "WARN reset_prefix_cache http $code on $b" | tee -a "$OUT"; done; sleep 2
  case "$pol" in
    rr) ARGS="--policy rr" ;;
    sticky) ARGS="--policy sticky" ;;
    length:*) IFS=: read -r _ LT LI <<<"$pol"; ARGS="--policy length --long-tokens $LT --long-backends $LI" ;;
    length-sticky:*) IFS=: read -r _ LT LI <<<"$pol"; ARGS="--policy length --long-tokens $LT --long-backends $LI --sticky-in-pool" ;;
    *) echo "bad policy $pol"; continue ;;
  esac
  "$FWPY" "$REPO/common/serve/lb.py" --host 127.0.0.1 --port $LB_PORT --backends "${backs[@]}" $ARGS --health-interval 30 > "$LOGS/${TAG}_lb.out" 2>&1 & LBP=$!; sleep 3
  echo "=== policy $pol $(date -Is)" | tee -a "$OUT"
  "$FWPY" "$REPO/common/serve/session_bench.py" --url "http://127.0.0.1:$LB_PORT" --model "$SERVED" --sessions "$SESSIONS" --turns "$TURNS" --ctx-tokens "$CTX" --out-tokens "$OUTTOK" \
     ${MIXED:+--mixed} --seed "$PSEED" --plan-seed 11 --tag "$pol" 2>&1 | grep -E "^SESSION_JSON" | tee -a "$OUT"
  curl -s "http://127.0.0.1:$LB_PORT/lb-health" | sed 's/^/LB_STATE /' | tee -a "$OUT"; echo | tee -a "$OUT" >/dev/null
  kill $LBP 2>/dev/null; wait $LBP 2>/dev/null; LBP=""; sleep 2
done
for b in "${backs[@]}"; do curl -s "$b/metrics" | grep -E "^vllm:prefix_cache_(hits|queries)_total" | sed "s|^|METRIC $b |" | tee -a "$OUT"; done
echo "$(date -Is) done" | tee -a "$OUT"
