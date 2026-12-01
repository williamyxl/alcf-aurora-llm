#!/usr/bin/env bash
# HTTP-level test of ONE model, the way clients use it: NREP vLLM servers (TPE tiles each) -> chat/reasoning/JSON/tool check
# -> streaming concurrency sweep (common/serve/bench_client.py) per replica, summed. Use from a PBS job after sourcing env.sh.
#
#   MODEL=<dir> SERVED=<name> NREP=6 TPE=2 [MML=8192 MNS=64 KVGIB=8 MEMUTIL=0.9 EAGER_FLAG=--enforce-eager XPUGRAPH=0|1
#     OVERLAY_KERNELS=1 EXTRA_ARGS='...' LEVELS='1 16 64' MAXTOK=256 SAMPLE='--temperature 0.6 --top-p 0.95' TOOLS=1 TAG=x] common/vllm/api_bench.sh
# Output: $LOGS/<TAG>.out with CHECK_JSON= and API_JSON= lines (API_JSON = per-level node aggregate).
set -o pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"
: "${MODEL:?}"; : "${SERVED:?}"
NREP=${NREP:-1}; TPE=${TPE:-8}; MML=${MML:-8192}; MNS=${MNS:-64}; KVGIB=${KVGIB:-8}; MEMUTIL=${MEMUTIL:-0.9}
LEVELS=${LEVELS:-"1 16 64"}; MAXTOK=${MAXTOK:-256}; TAG=${TAG:-$SERVED}
BASE_PORT=${BASE_PORT:-8201}; LOAD_TIMEOUT=${LOAD_TIMEOUT:-2700}; STAGGER=${STAGGER:-15}
# Engine mode. New interface: EAGER=1 (default 0 = XPU graph), BATCHED (default empty = vLLM default), PREFIX_CACHING=1.
# Legacy interface (still honoured): EAGER_FLAG unset or --enforce-eager means eager; EAGER_FLAG= (empty) with XPUGRAPH=1 means graph.
if [ -z "${EAGER+x}" ]; then
  case "${EAGER_FLAG---enforce-eager}" in --enforce-eager) EAGER=1 ;; *) EAGER=0 ;; esac
fi
OUT="$LOGS/$TAG.out"; : > "$OUT"
source "$REPO/common/vllm/engines.sh"
vllm_env; vllm_overlays
export TIKTOKEN_RS_CACHE_DIR=${TIKTOKEN_RS_CACHE_DIR:-$DATA/tiktoken/.tiktoken_cache}
require_file "$MODEL/config.json" "model"
echo "$(date -Is) host=$(hostname) tag=$TAG model=$SERVED NREP=$NREP TPE=$TPE MML=$MML MNS=$MNS KVGIB=$KVGIB eager=$EAGER batched=${BATCHED:-default} prefix_caching=${PREFIX_CACHING:-0} extra=[${EXTRA_ARGS:-}]" | tee -a "$OUT"
export MODEL SERVED NREP TPE MML MNS KVGIB MEMUTIL EAGER BATCHED PREFIX_CACHING EXTRA_ARGS BASE_PORT STAGGER LOAD_TIMEOUT LOGDIR="$LOGS" TAG
engines_start || exit 3
trap engines_stop EXIT
urls=(); for u in "${ENG_URLS[@]}"; do urls+=("$u/v1"); done; pids=("${ENG_PIDS[@]}"); T0=$ENG_T0
engines_wait "$LOAD_TIMEOUT"; rc=$?
if [ $rc -ne 0 ]; then
  echo "engines not ready (rc=$rc)" | tee -a "$OUT"
  echo "API_JSON={\"ok\":false,\"stage\":\"load\"}" | tee -a "$OUT"; exit $rc
fi
LOAD_S=$(( $(date +%s) - T0 )); echo "$(date -Is) all $NREP engine(s) ready after ${LOAD_S}s" | tee -a "$OUT"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
"$FWPY" "$REPO/common/serve/chat_check.py" --url "$(IFS=,; echo "${urls[*]}")" --model "$SERVED" ${SAMPLE:-} ${TOOLS:+--tools} ${CHECK_ARGS:-} 2>&1 | tee -a "$OUT"
for L in $LEVELS; do
  bp=()
  for i in "${!urls[@]}"; do
    "$FWPY" "$REPO/common/serve/bench_client.py" --url "${urls[$i]}" --model "$SERVED" --max-tokens "$MAXTOK" --concurrency "$L" --requests-per-level $((L*2)) --warmup \
      > "$LOGS/${TAG}_bench_L${L}_r$i.out" 2>&1 &
    bp+=($!)
  done; for p in "${bp[@]}"; do wait "$p"; done
  "$FWPY" - "$LOGS" "$TAG" "$L" "$NREP" "$LOAD_S" <<'PY' | tee -a "$OUT"
import sys, json, glob
logs, tag, L, nrep, load = sys.argv[1:]
tot = rps = 0.0; pr = []; tt = []; n = 0
for f in glob.glob(f"{logs}/{tag}_bench_L{L}_r*.out"):
    for l in open(f, errors="ignore"):
        if l.startswith("BENCH_ROW="):
            d = json.loads(l.split("=", 1)[1])
            if "error" in d: print("BENCH_ERR", f, d["error"][:200]); continue
            tot += d["agg_gen_tps"] or 0; rps += d["req_per_s"] or 0; n += 1
            if d.get("client_decode_tps_per_req_mean"): pr.append(d["client_decode_tps_per_req_mean"])
            if d.get("ttft_ms_p50"): tt.append(d["ttft_ms_p50"])
print("API_JSON=" + json.dumps({"tag": tag, "per_replica_conc": int(L), "replicas_ok": n, "replicas": int(nrep), "node_agg_gen_tps": round(tot, 1), "node_req_s": round(rps, 3),
      "per_req_decode_tps": round(sum(pr) / len(pr), 2) if pr else None, "ttft_ms_p50": round(sum(tt) / len(tt), 1) if tt else None, "load_s": int(load)}))
PY
done
echo "$(date -Is) done" | tee -a "$OUT"
