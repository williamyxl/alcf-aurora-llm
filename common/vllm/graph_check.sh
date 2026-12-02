#!/usr/bin/env bash
# Per-engine eager-versus-graph comparison for model keys, with repeats. For every key in KEYS it builds a variants file from common/vllm/models.sh
# and runs common/vllm/perf_sweep.sh on it, so each model gets:  eager (default batching), graph + the key's batch size, and the same two again
# (run-to-run spread) on separate tile sets of one node, benchmarked one at a time. Keys with TP wider than 3 get one repeat less.
#   KEYS="granite-4.2-30b olmo-3.1-32b-think" [MML=8192 BENCH_ARGS='--natural --lens 128 4096 --conc 1 16 64 --reps 2'] [PER_KEY_S=1100] [ONLY='eager_2'] [SUFFIX=b] common/vllm/graph_check.sh
#   ONLY=<names> runs just those variants (eager_1 graph_1 graph_2 eager_2) on their usual tiles, SUFFIX=<s> adds a suffix to the log name so an earlier
#   log is kept; tools/perf_table.py merges logs of the same model. The default benchmark is the shorter one above (about 3 minutes per variant).
# Output: $LOGS/gc_<key>.out per key (PERF_JSON= lines, tags eager_1 graph_1 graph_2 eager_2).
set -o pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"; source "$REPO/common/vllm/models.sh"
PER_KEY_S=${PER_KEY_S:-1800}
for key in ${KEYS:?}; do
  ( cfg "$key" || exit 1
    tp=$TPE; mns=$MNS_KEY; bt=$BATCHED_KEY; pc=""; [ "$PREFIX_KEY" = 1 ] && pc="--enable-prefix-caching"
    n=$(( 12 / tp )); [ $n -gt 4 ] && n=4
    [ $tp -ge 4 ] && n=$(( n < 3 ? n : 3 ))
    vf="$LOGS/gc_${key}${SUFFIX:-}.variants"; : > "$vf"
    echo "# generated from models.sh key $key: eager vs graph + batch $bt ${pc:+(prefix caching on in graph variants)}" >> "$vf"
    order=(eager_1 graph_1 graph_2 eager_2); first=0
    for v in $(seq 0 $((n-1))); do
      name=${order[$v]}
      if [ -n "${ONLY:-}" ] && ! echo " $ONLY " | grep -q " $name "; then first=$((first + tp)); continue; fi
      if [ "${name%%_*}" = eager ]; then
        echo "$name | $first | $tp | | --enforce-eager --max-num-seqs $mns $EXTRA_ARGS" >> "$vf"
      else
        echo "$name | $first | $tp | VLLM_XPU_ENABLE_XPU_GRAPH=1 | --max-num-seqs $mns --max-num-batched-tokens $bt $pc $EXTRA_ARGS" >> "$vf"
      fi
      first=$((first + tp))
    done
    echo "##### graph_check $key tp=$tp variants=$n $(date -Is)"
    [ "$OVERLAY_KERNELS" != 0 ] && export OVERLAY_KERNELS
    export MODEL SERVED KVGIB MEMUTIL VARIANTS="$vf" TAG="gc_${key}${SUFFIX:-}" MML=${MML:-8192} BENCH_ARGS="${BENCH_ARGS:---natural --lens 128 4096 --conc 1 16 64 --reps 2}" LOAD_TIMEOUT=${LOAD_TIMEOUT:-1500}
    timeout "$PER_KEY_S" "$REPO/common/vllm/perf_sweep.sh" 2>&1 | grep -E "READY|VARIANT_DIED|LOAD_TIMEOUT|^PERF_TABLE|^[a-z_0-9]+ +[0-9.-]+ " | cut -c1-260 )
  pkill -u "$USER" -f "vllm serve" 2>/dev/null; sleep 30
done
