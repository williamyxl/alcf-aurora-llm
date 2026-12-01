#!/usr/bin/env bash
# Acceptance test of the production serving path. Starts common/vllm/serve_api.sh for KEY exactly as a user would, waits for the endpoint,
# runs the functional check (chat / reasoning / JSON / tool call) and a streaming concurrency sweep THROUGH THE LOAD BALANCER, then stops it.
# The concurrency level is per engine in docs/RESULTS.md; here LEVELS are total client concurrency, so PER_ENGINE=1 multiplies by the engine count.
#   KEY=laguna-xs-2.1 [LEVELS="1 16 64"] [MAXTOK=256] [PER_ENGINE=1] [SERVE_ENV='EAGER=1 BATCHED='] [TAG=accept_x] common/vllm/accept_serve.sh
# Output: $LOGS/<TAG>.out with CHECK_JSON= and ACCEPT_JSON= lines.
set -o pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"; source "$REPO/common/vllm/models.sh"
: "${KEY:?}"; LEVELS=${LEVELS:-"1 16 64"}; MAXTOK=${MAXTOK:-256}; PER_ENGINE=${PER_ENGINE:-1}; TAG=${TAG:-accept_$KEY}
LB_PORT=${LB_PORT:-8000}; OUT="$LOGS/$TAG.out"; : > "$OUT"
cfg "$KEY" >/dev/null || exit 2
NENG=$NREP; SAMPLE_ARGS=$SAMPLE
[ -n "${LAYOUT:-}" ] && NENG=$(echo $LAYOUT | wc -w)
echo "$(date -Is) accept key=$KEY engines=$NENG serve_env=[${SERVE_ENV:-}] levels=[$LEVELS] per_engine=$PER_ENGINE" | tee -a "$OUT"
rm -f "$LOGS/ENDPOINT.txt"
( [ -n "${SERVE_ENV:-}" ] && export $SERVE_ENV; export KEY LB_PORT; exec "$REPO/common/vllm/serve_api.sh" ) > "$LOGS/${TAG}_serve.out" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; sleep 5; pkill -u "$USER" -f "vllm serve" 2>/dev/null; pkill -u "$USER" -f "serve/lb.py" 2>/dev/null' EXIT
T0=$(date +%s)
until [ -f "$LOGS/ENDPOINT.txt" ]; do
  kill -0 $SP 2>/dev/null || { echo "serve_api exited early"; tail -15 "$LOGS/${TAG}_serve.out" | tee -a "$OUT"; echo 'ACCEPT_JSON={"ok":false,"stage":"serve"}' | tee -a "$OUT"; exit 4; }
  [ $(( $(date +%s) - T0 )) -gt "${LOAD_TIMEOUT:-3300}" ] && { echo "endpoint timeout" | tee -a "$OUT"; exit 5; }
  sleep 10
done
READY_S=$(( $(date +%s) - T0 )); URL="http://127.0.0.1:$LB_PORT/v1"; export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
echo "$(date -Is) endpoint up after ${READY_S}s: $(grep '^url=' $LOGS/ENDPOINT.txt)" | tee -a "$OUT"
grep -E "^[0-9T:+-]+ host=" "$LOGS/${TAG}_serve.out" | head -1 | cut -c1-400 | tee -a "$OUT"
vllm_env
SERVED=$(grep '^model=' "$LOGS/ENDPOINT.txt" | cut -d= -f2)
"$FWPY" "$REPO/common/serve/chat_check.py" --url "$URL" --model "$SERVED" $SAMPLE_ARGS ${TOOLS:+--tools} 2>&1 | tee -a "$OUT"
# Warm EVERY engine directly (not through the load balancer, which would warm only the engine it happens to pick): first requests on a
# cold engine pay lazy kernel initialisation and skew the low-concurrency rows. 4 parallel requests per engine, 2 rounds.
WPIDS=()
for i in $(seq 0 $((NENG-1))); do
  "$FWPY" "$REPO/common/serve/bench_client.py" --url "http://127.0.0.1:$((${BASE_PORT:-8001}+i))/v1" --model "$SERVED" --max-tokens 16 --concurrency 4 4 --requests-per-level 8 > /dev/null 2>&1 &
  WPIDS+=($!)
done
for p in "${WPIDS[@]}"; do wait "$p"; done
echo "$(date -Is) engines warmed ($NENG)" | tee -a "$OUT"
for L in $LEVELS; do
  C=$(( L * ( PER_ENGINE == 1 ? NENG : 1 ) ))
  "$FWPY" "$REPO/common/serve/bench_client.py" --url "$URL" --model "$SERVED" --max-tokens "$MAXTOK" --concurrency "$C" --requests-per-level $((C*2)) --warmup 2>&1 | grep -E "^BENCH_ROW=" | sed "s/^/PER_ENGINE_LEVEL=$L /" | tee -a "$OUT"
done
"$FWPY" - "$OUT" "$KEY" "$READY_S" <<'PY' | tee -a "$OUT"
import sys, json
rows = []
for l in open(sys.argv[1]):
    if l.startswith("PER_ENGINE_LEVEL="):
        lvl, rest = l.split(" ", 1); d = json.loads(rest.split("=", 1)[1].strip())
        if "error" in d: print("ROW_ERR", lvl, d["error"][:160]); continue
        rows.append({"per_engine_level": int(lvl.split("=")[1]), "client_concurrency": d["concurrency"], "agg_gen_tps": d["agg_gen_tps"], "req_s": d["req_per_s"],
                     "ttft_ms_p50": d["ttft_ms_p50"], "per_req_decode_tps": d["client_decode_tps_per_req_mean"]})
print("ACCEPT_JSON=" + json.dumps({"key": sys.argv[2], "ready_s": int(sys.argv[3]), "rows": rows}))
PY
