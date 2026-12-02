#!/usr/bin/env bash
# Acceptance test of the production serving path. Starts common/vllm/serve_api.sh for KEY exactly as a user would, waits for the endpoint,
# runs the functional check (chat / reasoning / JSON / tool call) and a streaming concurrency sweep THROUGH THE LOAD BALANCER, then stops it.
# The concurrency level is per engine in docs/RESULTS.md; here LEVELS are total client concurrency, so PER_ENGINE=1 multiplies by the engine count.
#   KEY=laguna-xs-2.1 [LEVELS="1 16 64"] [MAXTOK=256] [PER_ENGINE=1] [SERVE_ENV='EAGER=1 BATCHED='] [TAG=accept_x] common/vllm/accept_serve.sh
# MODES (default "lb"): which client layouts to run at each level, to separate load-balancer / client effects from engine speed:
#   lb       one client process through the load balancer, client concurrency = level x engines, 2 requests per client slot (the original test)
#   direct   one client process PER ENGINE straight to that engine (the method of docs/RESULTS.md section 3), summed
#   lblong   like lb but REPS requests per client slot (default 8), so a straggler or a start-up wave is a small part of the run
#   directlong  like direct with REPS requests per slot
# REPEATS=3 repeats every (mode, level) three times on the same running endpoint (rows carry REPEAT=<n>); docs report the median and the range.
# MODES="lb direct lblong directlong" runs all four on the same endpoint. REPS=8 sets the long modes.
# PROMPT_MODE=mix (default) cycles 8 prompts, so engines get different work (output lengths differ); PROMPT_MODE=same sends the first prompt every time
# (identical work per request at temperature 0), which removes work imbalance from the comparison.
# Output: $LOGS/<TAG>.out with CHECK_JSON=, MODE_ROW= and ACCEPT_JSON= lines (ACCEPT_JSON rows carry the mode).
set -o pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"; source "$REPO/common/vllm/models.sh"
: "${KEY:?}"; LEVELS=${LEVELS:-"1 16 64"}; MAXTOK=${MAXTOK:-256}; PER_ENGINE=${PER_ENGINE:-1}; TAG=${TAG:-accept_$KEY}
LB_PORT=${LB_PORT:-8000}; OUT="$LOGS/$TAG.out"; : > "$OUT"
cfg "$KEY" >/dev/null || exit 2
NENG=$NREP; SAMPLE_ARGS=$SAMPLE
[ -n "${LAYOUT:-}" ] && NENG=$(echo $LAYOUT | wc -w)
echo "$(date -Is) accept key=$KEY engines=$NENG serve_env=[${SERVE_ENV:-}] levels=[$LEVELS] per_engine=$PER_ENGINE" | tee -a "$OUT"
EPF="$LOGS/${TAG}_ENDPOINT.txt"; rm -f "$EPF"   # a per-run file: two accept jobs in one repository must not share ENDPOINT.txt
( [ -n "${SERVE_ENV:-}" ] && export $SERVE_ENV; export KEY LB_PORT ENDPOINT_FILE="$EPF" LB_LOG="$LOGS/${TAG}_lb.out" TAG; exec "$REPO/common/vllm/serve_api.sh" ) > "$LOGS/${TAG}_serve.out" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; sleep 5; pkill -u "$USER" -f "vllm serve" 2>/dev/null; pkill -u "$USER" -f "serve/lb.py" 2>/dev/null' EXIT
T0=$(date +%s)
until [ -f "$EPF" ]; do
  kill -0 $SP 2>/dev/null || { echo "serve_api exited early"; tail -15 "$LOGS/${TAG}_serve.out" | tee -a "$OUT"; echo 'ACCEPT_JSON={"ok":false,"stage":"serve"}' | tee -a "$OUT"; exit 4; }
  [ $(( $(date +%s) - T0 )) -gt "${LOAD_TIMEOUT:-3300}" ] && { echo "endpoint timeout" | tee -a "$OUT"; exit 5; }
  sleep 10
done
# The endpoint file is only a hint: confirm that THIS node's balancer and every engine answer before measuring (a missing or foreign file must not count as ready).
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
for i in $(seq 0 $((NENG-1))); do
  until curl -sf "http://127.0.0.1:$((${BASE_PORT:-8001}+i))/health" >/dev/null 2>&1; do
    kill -0 $SP 2>/dev/null || { echo "serve_api exited before engine $i was healthy"; echo 'ACCEPT_JSON={"ok":false,"stage":"engine_health"}' | tee -a "$OUT"; exit 4; }
    [ $(( $(date +%s) - T0 )) -gt "${LOAD_TIMEOUT:-3300}" ] && { echo "engine $i not healthy in time" | tee -a "$OUT"; exit 5; }
    sleep 5
  done
done
until curl -sf "http://127.0.0.1:$LB_PORT/health" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { echo "serve_api exited before the balancer answered"; exit 4; }
  sleep 2
done
READY_S=$(( $(date +%s) - T0 )); URL="http://127.0.0.1:$LB_PORT/v1"
echo "$(date -Is) endpoint up after ${READY_S}s: $(grep '^url=' $EPF)" | tee -a "$OUT"
grep -E "^[0-9T:+-]+ host=" "$LOGS/${TAG}_serve.out" | head -1 | cut -c1-400 | tee -a "$OUT"
vllm_env
SERVED=$(grep '^model=' "$EPF" | cut -d= -f2)
"$FWPY" "$REPO/common/serve/chat_check.py" --url "$URL" --model "$SERVED" $SAMPLE_ARGS ${TOOLS:+--tools} 2>&1 | tee -a "$OUT"
grep -q "^CHECK_JSON=" "$OUT" || { echo "functional check produced no result: not measuring"; echo 'ACCEPT_JSON={"ok":false,"stage":"check"}' | tee -a "$OUT"; exit 6; }
# Warm EVERY engine directly (not through the load balancer, which would warm only the engine it happens to pick): first requests on a
# cold engine pay lazy kernel initialisation and skew the low-concurrency rows. 4 parallel requests per engine, 2 rounds.
WPIDS=()
for i in $(seq 0 $((NENG-1))); do
  "$FWPY" "$REPO/common/serve/bench_client.py" --url "http://127.0.0.1:$((${BASE_PORT:-8001}+i))/v1" --model "$SERVED" --max-tokens 16 --concurrency 4 4 --requests-per-level 8 > /dev/null 2>&1 &
  WPIDS+=($!)
done
for p in "${WPIDS[@]}"; do wait "$p"; done
echo "$(date -Is) engines warmed ($NENG)" | tee -a "$OUT"
MODES=${MODES:-lb}; REPS=${REPS:-8}; REPEATS=${REPEATS:-1}
run_lb() { # level reps_per_slot
  local C=$(( $1 * ( PER_ENGINE == 1 ? NENG : 1 ) ))
  "$FWPY" "$REPO/common/serve/bench_client.py" --url "$URL" --model "$SERVED" --max-tokens "$MAXTOK" --concurrency "$C" --requests-per-level $((C*$2)) --warmup --prompt-mode "${PROMPT_MODE:-mix}" 2>&1 | grep -E "^BENCH_ROW=" | sed "s/^BENCH_ROW=//"
}
run_direct() { # level reps_per_slot : one client process per engine, level concurrent requests each; rows summed
  local L=$1 R=$2 i pids=()
  for i in $(seq 0 $((NENG-1))); do
    "$FWPY" "$REPO/common/serve/bench_client.py" --url "http://127.0.0.1:$((${BASE_PORT:-8001}+i))/v1" --model "$SERVED" --max-tokens "$MAXTOK" --concurrency "$L" --requests-per-level $((L*R)) --warmup --prompt-mode "${PROMPT_MODE:-mix}" 2>&1 | grep -E "^BENCH_ROW=" | sed "s/^BENCH_ROW=//" > "$LOGS/${TAG}_direct_$i.row" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  "$FWPY" - "$LOGS" "$TAG" "$NENG" <<'PY2'
import sys, json
logs, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = []
for i in range(n):
    try: rows.append(json.loads(open(f"{logs}/{tag}_direct_{i}.row").read().strip()))
    except Exception: pass
rows = [r for r in rows if "error" not in r]
if not rows: print(json.dumps({"error": "no direct rows"})); sys.exit()
print(json.dumps({"concurrency": sum(r["concurrency"] for r in rows), "n_requests": sum(r["n_requests"] for r in rows), "wall_s": max(r["wall_s"] for r in rows),
  "ttft_ms_p50": sorted(r["ttft_ms_p50"] for r in rows)[len(rows)//2], "ttft_ms_max": max(r["ttft_ms_max"] for r in rows),
  "client_decode_tps_per_req_mean": round(sum(r["client_decode_tps_per_req_mean"] for r in rows) / len(rows), 2),
  "agg_gen_tps": round(sum(r["agg_gen_tps"] for r in rows), 1), "req_per_s": round(sum(r["req_per_s"] for r in rows), 3),
  "total_gen_tokens": sum(r["total_gen_tokens"] for r in rows), "engines_ok": len(rows)}))
PY2
}
for L in $LEVELS; do
  for m in $MODES; do
    for rep in $(seq 1 "$REPEATS"); do
      case "$m" in
        lb) row=$(run_lb "$L" 2) ;;
        lblong) row=$(run_lb "$L" "$REPS") ;;
        direct) row=$(run_direct "$L" 2) ;;
        directlong) row=$(run_direct "$L" "$REPS") ;;
        *) echo "bad mode $m"; continue 2 ;;
      esac
      echo "MODE_ROW=$m PER_ENGINE_LEVEL=$L REPEAT=$rep $row" | tee -a "$OUT"
    done
  done
done
"$FWPY" - "$OUT" "$KEY" "$READY_S" <<'PY' | tee -a "$OUT"
import sys, json
rows = []
for l in open(sys.argv[1]):
    if l.startswith("MODE_ROW="):
        head, rest = l.strip().split(" PER_ENGINE_LEVEL=", 1); mode = head.split("=", 1)[1]
        lvl, rest2 = rest.split(" ", 1); rep = 1
        if rest2.startswith("REPEAT="): rtok, js = rest2.split(" ", 1); rep = int(rtok.split("=")[1])
        else: js = rest2
        try: d = json.loads(js)
        except Exception: print("ROW_ERR", mode, lvl); continue
        if "error" in d: print("ROW_ERR", mode, lvl, str(d["error"])[:160]); continue
        rows.append({"mode": mode, "repeat": rep, "per_engine_level": int(lvl), "client_concurrency": d["concurrency"], "n_requests": d.get("n_requests"), "wall_s": d.get("wall_s"),
                     "agg_gen_tps": d["agg_gen_tps"], "req_s": d["req_per_s"], "ttft_ms_p50": d["ttft_ms_p50"], "ttft_ms_max": d.get("ttft_ms_max"),
                     "per_req_decode_tps": d["client_decode_tps_per_req_mean"], "total_gen_tokens": d.get("total_gen_tokens")})
print("ACCEPT_JSON=" + json.dumps({"key": sys.argv[2], "ready_s": int(sys.argv[3]), "rows": rows}))
PY
