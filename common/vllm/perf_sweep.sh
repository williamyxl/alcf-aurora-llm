#!/usr/bin/env bash
# Engine-variant sweep for latency/throughput tuning. Starts every variant at once on its own tiles (so the slow model loads overlap),
# waits until each is healthy, then benchmarks them ONE AT A TIME with common/serve/perf_bench.py (engines are idle while another is measured,
# so numbers do not interfere except for shared host CPU / Lustre). Kills everything on exit.
#
#   MODEL=<dir> SERVED=<name> VARIANTS=<file> [MML=32768 KVGIB=12 MEMUTIL=0.9 BASE_EXTRA='...' BENCH_ARGS='--quick' LOAD_TIMEOUT=2400] common/vllm/perf_sweep.sh
# SESSION_ARGS='--sessions 16 --turns 4 --ctx-tokens 3000' also runs common/serve/session_bench.py per variant (prefix-cache reuse across turns); SKIP_PERF=1 skips perf_bench.
# VARIANTS file, one variant per line, '|' separated:   name | first_tile | n_tiles(TP) | ENV assignments (space separated) | extra vllm args
#   e.g.  graph_b16k | 2 | 2 | VLLM_XPU_ENABLE_XPU_GRAPH=1 | --max-num-batched-tokens 16384
# "eager" is the baseline: add --enforce-eager in the args column yourself; variants without it run with compile + XPU graph only if
# VLLM_XPU_ENABLE_XPU_GRAPH=1 is in the ENV column.   Output: $LOGS/<TAG>.out with one PERF_JSON= line per variant + a PERF_TABLE.
set -o pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"
: "${MODEL:?}"; : "${SERVED:?}"; : "${VARIANTS:?}"
MML=${MML:-32768}; KVGIB=${KVGIB:-12}; MEMUTIL=${MEMUTIL:-0.9}; LOAD_TIMEOUT=${LOAD_TIMEOUT:-2400}; TAG=${TAG:-sweep_$SERVED}; BASE_PORT=${BASE_PORT:-8301}
OUT="$LOGS/$TAG.out"; : > "$OUT"
vllm_env; vllm_overlays
export VLLM_SERVER_DEV_MODE=${VLLM_SERVER_DEV_MODE:-0} OMP_NUM_THREADS=${ENGINE_THREADS:-8} MKL_NUM_THREADS=${ENGINE_THREADS:-8} RAYON_NUM_THREADS=${ENGINE_THREADS:-8} TOKENIZERS_PARALLELISM=false
export TIKTOKEN_RS_CACHE_DIR=${TIKTOKEN_RS_CACHE_DIR:-$DATA/tiktoken/.tiktoken_cache}
require_file "$MODEL/config.json" model
echo "$(date -Is) host=$(hostname) tag=$TAG model=$SERVED mml=$MML kv=${KVGIB}GiB" | tee -a "$OUT"
names=(); ports=(); pids=(); i=0; T0=$(date +%s)
while IFS='|' read -r name first tp envs args; do
  trim() { local v="$1"; v="${v#"${v%%[![:space:]]*}"}"; v="${v%"${v##*[![:space:]]}"}"; printf '%s' "$v"; }   # xargs would eat JSON quotes
  name=$(trim "$name"); [ -z "$name" ] && continue; case "$name" in \#*) continue;; esac
  first=$(trim "$first"); tp=$(trim "$tp"); envs=$(trim "$envs"); args=$(trim "$args")
  port=$((BASE_PORT+i)); names+=("$name"); ports+=("$port"); i=$((i+1))
  ( export ZE_AFFINITY_MASK=$(seq -s, "$first" $((first+tp-1))); vllm_cache "${TAG}_$name"
    export VLLM_RPC_BASE_PATH="/tmp/s_${PBS_JOBID%%.*}_${TAG}_$name"; mkdir -p "$VLLM_RPC_BASE_PATH"
    # shellcheck disable=SC2086
    exec env $envs "$VLLM_BIN" serve "$MODEL" --tensor-parallel-size "$tp" --max-model-len "$MML" --gpu-memory-utilization "$MEMUTIL" \
      --kv-cache-memory-bytes $((KVGIB*1073741824)) --served-model-name "$SERVED" --host 127.0.0.1 --port "$port" ${BASE_EXTRA:-} $args ) > "$LOGS/${TAG}_$name.engine" 2>&1 &
  pids+=($!); echo "  variant $name tiles=$first+$tp port=$port env=[$envs] args=[$args]" | tee -a "$OUT"; sleep "${STAGGER:-12}"
done < "$VARIANTS"
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null; done; sleep 5; for p in "${pids[@]}"; do kill -9 "$p" 2>/dev/null; done; pkill -u "$USER" -f "vllm serve $MODEL" 2>/dev/null; }
trap cleanup EXIT
ok=(); for k in "${!names[@]}"; do
  until curl -sf "http://127.0.0.1:${ports[$k]}/health" >/dev/null 2>&1; do
    kill -0 "${pids[$k]}" 2>/dev/null || { echo "VARIANT_DIED ${names[$k]}: $(grep -E 'Error|error' "$LOGS/${TAG}_${names[$k]}.engine" | grep -vE 'File |\^\^|shm_broadcast' | tail -2 | cut -c1-260 | tr '\n' ' ')" | tee -a "$OUT"; break; }
    [ $(( $(date +%s) - T0 )) -gt "$LOAD_TIMEOUT" ] && { echo "LOAD_TIMEOUT ${names[$k]}" | tee -a "$OUT"; break; }
    sleep 10
  done
  curl -sf "http://127.0.0.1:${ports[$k]}/health" >/dev/null 2>&1 && { ok+=("$k"); echo "READY ${names[$k]} after $(( $(date +%s) - T0 ))s" | tee -a "$OUT"; }
done
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
for k in "${ok[@]}"; do
  echo "=== bench ${names[$k]} $(date -Is)" | tee -a "$OUT"
  [ "${SKIP_PERF:-0}" = 1 ] || "$FWPY" "$REPO/common/serve/perf_bench.py" --url "http://127.0.0.1:${ports[$k]}" --model "$SERVED" --tag "${names[$k]}" ${BENCH_ARGS:-} 2>&1 | grep -E "^(PERF_JSON|SINGLE|CONC|NATURAL)" | tee -a "$OUT"
  if [ -n "${SESSION_ARGS:-}" ]; then
    "$FWPY" "$REPO/common/serve/session_bench.py" --url "http://127.0.0.1:${ports[$k]}" --model "$SERVED" --tag "${names[$k]}" $SESSION_ARGS 2>&1 | grep -E "^SESSION_JSON" | tee -a "$OUT"
    curl -s "http://127.0.0.1:${ports[$k]}/metrics" | grep -E "^vllm:prefix_cache_(hits|queries)_total|^vllm:(cpu|external)_prefix_cache" | sed "s|^|METRIC ${names[$k]} |" | tee -a "$OUT"
  fi
done
"$FWPY" - "$OUT" <<'PY' | tee -a "$OUT"
import sys, json
R = [json.loads(l.split("=", 1)[1]) for l in open(sys.argv[1]) if l.startswith("PERF_JSON=")]
if R:
    lens = [s["len"] for s in R[0]["single"]]; cs = [c["c"] for c in R[0].get("conc", [])]
    print("PERF_TABLE")
    print("variant".ljust(20) + "".join(f"TTFT@{L}(ms)".rjust(13) for L in lens) + "  prefill@max(tok/s)  decode(tok/s) ITL(ms) " + "".join(f"out@c{c}".rjust(10) for c in cs) + "  burst-prefill")
    for r in R:
        s = r["single"]; row = r["tag"].ljust(20)
        row += "".join(str(x.get("ttft_ms", "-")).rjust(13) for x in s)
        row += f"  {s[-1].get('prefill_tok_s','-'):>18}  {s[0].get('decode_tok_s','-'):>13} {s[0].get('itl_ms','-'):>7} "
        row += "".join(str(c.get("out_tok_s", "-")).rjust(10) for c in r.get("conc", []))
        row += f"  {r.get('burst', {}).get('prefill_tok_s', '-'):>13}"
        nat = r.get("natural")
        if nat: row += f"  natural: {nat.get('decode_tok_s')} tok/s, accept {nat.get('accept_rate')}, len {nat.get('mean_accept_len')}"
        print(row)
PY
