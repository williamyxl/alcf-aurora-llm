#!/usr/bin/env bash
# Shared vLLM engine launcher. Source it, then:  engines_start ; engines_wait ; ... ; engines_stop
# Every script that starts several engines on one node (serve_api, api_bench, route_bench, perf_sweep, probes) uses this, so a fix is made once.
#
# Inputs (environment):
#   MODEL SERVED                       model directory and served name (required)
#   LAYOUT="2 2 2 2 2 2"               tensor-parallel width of each engine, in tile order; or NREP and TPE for equal engines
#   BASE_PORT=8001                     engine i listens on BASE_PORT+i
#   MML MNS KVGIB MEMUTIL              --max-model-len, --max-num-seqs, KV cache GiB per tile, --gpu-memory-utilization
#   EAGER=0|1                          1 adds --enforce-eager (default 0: XPU graph, exported as VLLM_XPU_ENABLE_XPU_GRAPH=1)
#   BATCHED=16384                      --max-num-batched-tokens (empty: vLLM default)
#   PREFIX_CACHING=0|1                 1 adds --enable-prefix-caching (hybrid Mamba models default to off in vLLM)
#   EXTRA_ARGS                         further vllm serve arguments (word-split; JSON arguments must not contain spaces)
#   STAGGER=15                         seconds between engine starts (use 45 with DFlash drafters)
#   ENGINE_ENV="A=1 B=2"               environment assignments for every engine
#   LOGDIR TAG                         engine logs go to $LOGDIR/${TAG}_engine<i>.out
#   ENGINES_DRY=1                      print the commands instead of running them (tests)
# Outputs: ENG_PIDS, ENG_URLS (http://127.0.0.1:port, no /v1), ENG_TILES arrays; ENG_LOGS.
# Needs from the caller: vllm_env and vllm_overlays already run (VLLM_BIN, FWPY set), vllm_cache from common/env.sh.

engines_threads() {  # the job cgroup allows 8192 tasks and PBS sets OMP_NUM_THREADS=208: cap every per-process pool
  export OMP_NUM_THREADS=${ENGINE_THREADS:-8} MKL_NUM_THREADS=${ENGINE_THREADS:-8} RAYON_NUM_THREADS=${ENGINE_THREADS:-8} TOKENIZERS_PARALLELISM=false
}

engines_layout() {
  if [ -z "${LAYOUT:-}" ]; then
    local n=${NREP:-1} t=${TPE:-8} i; LAYOUT=""
    for i in $(seq 1 "$n"); do LAYOUT="$LAYOUT$t "; done
  fi
  LAYOUT=$(echo $LAYOUT)
}

engines_args() {  # prints the common vllm serve arguments (one engine), TP and port added by the caller
  local a="--max-model-len ${MML:-8192} --max-num-seqs ${MNS:-64} --gpu-memory-utilization ${MEMUTIL:-0.9}"
  a="$a --kv-cache-memory-bytes $(( ${KVGIB:-12} * 1073741824 ))"
  [ "${EAGER:-0}" = 1 ] && a="$a --enforce-eager"
  [ -n "${BATCHED:-}" ] && a="$a --max-num-batched-tokens $BATCHED"
  [ "${PREFIX_CACHING:-0}" = 1 ] && a="$a --enable-prefix-caching"
  echo "$a --served-model-name $SERVED ${EXTRA_ARGS:-}"
}

engines_start() {
  : "${MODEL:?engines_start: MODEL}"; : "${SERVED:?engines_start: SERVED}"
  engines_layout; engines_threads
  [ "${EAGER:-0}" = 1 ] || export VLLM_XPU_ENABLE_XPU_GRAPH=1
  [ "${EAGER:-0}" = 1 ] && unset VLLM_XPU_ENABLE_XPU_GRAPH
  local base=${BASE_PORT:-8001} logdir=${LOGDIR:-${LOGS:-.}} tag=${TAG:-engine} first=0 i=0 tp port
  ENG_PIDS=(); ENG_URLS=(); ENG_TILES=(); ENG_LOGS=(); ENG_T0=$(date +%s)
  mkdir -p "$logdir"
  for tp in $LAYOUT; do
    port=$((base + i)); local tiles; tiles=$(seq -s, "$first" $((first + tp - 1)))
    ENG_URLS+=("http://127.0.0.1:$port"); ENG_TILES+=("$tiles"); ENG_LOGS+=("$logdir/${tag}_engine$i.out")
    if [ "${ENGINES_DRY:-0}" = 1 ]; then
      echo "DRY engine $i tiles=$tiles tp=$tp port=$port :: $VLLM_BIN serve $MODEL --tensor-parallel-size $tp --host 127.0.0.1 --port $port $(engines_args)"
    else
      ( export ZE_AFFINITY_MASK="$tiles"; vllm_cache "${tag}_e$i"
        export VLLM_RPC_BASE_PATH="/tmp/s_${PBS_JOBID%%.*}_${tag}_e$i"; mkdir -p "$VLLM_RPC_BASE_PATH"
        [ -n "${ENGINE_ENV:-}" ] && export $ENGINE_ENV
        # shellcheck disable=SC2046
        exec "$VLLM_BIN" serve "$MODEL" --tensor-parallel-size "$tp" --host 127.0.0.1 --port "$port" $(engines_args) ) > "${ENG_LOGS[$i]}" 2>&1 &
      ENG_PIDS+=($!)
      sleep "${STAGGER:-15}"
    fi
    first=$((first + tp)); i=$((i + 1))
  done
  [ "$first" -le "${NTILES:-12}" ] || { echo "engines_start: layout [$LAYOUT] needs $first tiles, node has ${NTILES:-12}" >&2; return 3; }
}

# engines_wait [timeout_s]: returns 0 when every engine answers /health, 4 when one died (reason printed), 5 on timeout.
engines_wait() {
  local limit=${1:-${LOAD_TIMEOUT:-2400}} k
  for k in "${!ENG_URLS[@]}"; do
    until curl -sf "${ENG_URLS[$k]}/health" >/dev/null 2>&1; do
      if ! kill -0 "${ENG_PIDS[$k]}" 2>/dev/null; then
        echo "ENGINE_DIED $k (tiles ${ENG_TILES[$k]}): $(grep -E 'Error|error' "${ENG_LOGS[$k]}" | grep -vE 'File |\^\^|pytree|shm_broadcast|[Ww]arn' | tail -2 | cut -c1-250 | tr '\n' ' ')"
        return 4
      fi
      [ $(( $(date +%s) - ENG_T0 )) -gt "$limit" ] && { echo "LOAD_TIMEOUT after ${limit}s (engine $k)"; return 5; }
      sleep "${WAIT_POLL:-10}"
    done
  done
  ENG_READY_S=$(( $(date +%s) - ENG_T0 )); return 0
}

engines_stop() {
  local p
  for p in "${ENG_PIDS[@]}"; do kill "$p" 2>/dev/null; done
  sleep "${STOP_GRACE:-5}"
  for p in "${ENG_PIDS[@]}"; do kill -9 "$p" 2>/dev/null; done
  [ -n "${MODEL:-}" ] && pkill -u "$USER" -f "vllm serve $MODEL" 2>/dev/null
  return 0
}

# engine_start_one <name> <first_tile> <tp> <port> <logfile> [ENV assignments...] [-- extra vllm args]
# One engine with its own tiles, environment and arguments (variant sweeps, probes). Sets ENG_ONE_PID. Uses the same thread caps,
# cache directories and RPC dir as engines_start, but takes the full argument list from the caller (no engines_args defaults).
engine_start_one() {
  local name=$1 first=$2 tp=$3 port=$4 log=$5; shift 5
  local envs=() args=() seen=0 a
  for a in "$@"; do
    if [ "$a" = "--" ]; then seen=1; elif [ $seen = 1 ]; then args+=("$a"); else envs+=("$a"); fi
  done
  engines_threads
  local tiles; tiles=$(seq -s, "$first" $((first + tp - 1)))
  if [ "${ENGINES_DRY:-0}" = 1 ]; then
    echo "DRY one $name tiles=$tiles tp=$tp port=$port env=[${envs[*]}] :: $VLLM_BIN serve $MODEL --tensor-parallel-size $tp --host 127.0.0.1 --port $port ${args[*]}"
    ENG_ONE_PID=0; return 0
  fi
  ( export ZE_AFFINITY_MASK="$tiles"; vllm_cache "${TAG:-engine}_$name"
    export VLLM_RPC_BASE_PATH="/tmp/s_${PBS_JOBID%%.*}_${TAG:-engine}_$name"; mkdir -p "$VLLM_RPC_BASE_PATH"
    exec env "${envs[@]}" "$VLLM_BIN" serve "$MODEL" --tensor-parallel-size "$tp" --host 127.0.0.1 --port "$port" "${args[@]}" ) > "$log" 2>&1 &
  ENG_ONE_PID=$!
}
