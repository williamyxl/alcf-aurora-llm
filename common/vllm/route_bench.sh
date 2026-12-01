#!/usr/bin/env bash
# Routing experiments on one set of engines: N engines (TPE tiles each) started once, then the same multi-turn / mixed-length workload is run
# through common/serve/lb.py under several policies. The engines' prefix caches are flushed between policies (POST /reset_prefix_cache), so every
# policy starts cold. Output: $LOGS/<TAG>.out with one SESSION_JSON= line per policy.
#
#   KEY=<models.sh key> POLICIES="rr sticky" [NREP=6 TPE=2 SESSIONS=24 TURNS=4 CTX=3000 MIXED=0 OUTTOK=32 TAG=route_x EXTRA_ENGINE='...' ] common/vllm/route_bench.sh
# Policy strings: rr | least | sticky | sticky-unbounded (no load bound) | "length:LONGTOKENS:LONGIDXS" e.g. length:2048:0,1   (long prompts to engines 0,1)
# SAME_PROMPTS=1 gives every policy the same session prompts (matched comparison); repeat a policy in POLICIES to see run-to-run noise.
# Engine layouts with unequal TP (e.g. 2 x TP4 + 2 x TP2) use LAYOUT="4 4 2 2" instead of NREP/TPE.
set -o pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"; source "$REPO/common/vllm/models.sh"
cfg "${KEY:?}" || exit 2
NREP=${NREP:-6}; TPE_DEFAULT=${TPE_OVERRIDE:-$TPE}; LAYOUT=${LAYOUT:-$(printf '%s ' $(for _ in $(seq 1 $NREP); do echo $TPE_DEFAULT; done))}
POLICIES=${POLICIES:-"rr sticky"}; SESSIONS=${SESSIONS:-24}; TURNS=${TURNS:-4}; CTX=${CTX:-3000}; OUTTOK=${OUTTOK:-32}; MML=${MML:-32768}
TAG=${TAG:-route_$KEY}; OUT="$LOGS/$TAG.out"; : > "$OUT"; BASE_PORT=${BASE_PORT:-8401}; LB_PORT=${LB_PORT:-8400}; STAGGER=${STAGGER_ENGINES:-30}
KV=${KVGIB_OVERRIDE:-$KVGIB}; EXTRA="$EXTRA_ARGS ${EXTRA_ENGINE:-}"
[ "$OVERLAY_KERNELS" != 0 ] && export OVERLAY_KERNELS
vllm_env; vllm_overlays
export VLLM_SERVER_DEV_MODE=1   # dev mode exposes /reset_prefix_cache
export TIKTOKEN_RS_CACHE_DIR=${TIKTOKEN_RS_CACHE_DIR:-$DATA/tiktoken/.tiktoken_cache} NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
echo "$(date -Is) host=$(hostname) key=$KEY layout=[$LAYOUT] policies=[$POLICIES] sessions=$SESSIONS turns=$TURNS ctx=$CTX mixed=${MIXED:-0} extra=[$EXTRA]" | tee -a "$OUT"
source "$REPO/common/vllm/engines.sh"
export MODEL SERVED MML MNS=${MNS:-32} KVGIB=$KV MEMUTIL LAYOUT BASE_PORT STAGGER EAGER=0 BATCHED=16384 EXTRA_ARGS="$EXTRA_ARGS ${EXTRA_ENGINE:-}" LOGDIR="$LOGS" TAG
LBP=""; trap '[ -n "$LBP" ] && kill $LBP 2>/dev/null; engines_stop' EXIT
engines_start || exit 3
backs=("${ENG_URLS[@]}")
engines_wait "${LOAD_TIMEOUT:-2400}"; rc=$?; [ $rc -ne 0 ] && { echo "engines not ready (rc=$rc)" | tee -a "$OUT"; exit $rc; }
echo "$(date -Is) engines ready after ${ENG_READY_S}s" | tee -a "$OUT"
for pol in $POLICIES; do
  # a different seed per policy gives fresh session prompts, so no policy can reuse another's cached prefixes even if the reset were missed
  PSEED=$((11 + 100 * ${pidx:-0})); pidx=$(( ${pidx:-0} + 1 ))
  [ "${SAME_PROMPTS:-0}" = 1 ] && PSEED=11    # identical session prompts for every policy (caches are reset in between): a matched comparison
  for b in "${backs[@]}"; do code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$b/reset_prefix_cache"); [ "$code" = 200 ] || echo "WARN reset_prefix_cache http $code on $b" | tee -a "$OUT"; done; sleep 2
  case "$pol" in
    rr) ARGS="--policy rr" ;;
    least) ARGS="--policy least" ;;
    sticky) ARGS="--policy sticky" ;;
    sticky-unbounded) ARGS="--policy sticky --sticky-load-factor 0" ;;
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
