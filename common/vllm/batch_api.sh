#!/usr/bin/env bash
# Run common/vllm/api_bench.sh for several models one after another inside ONE PBS job (each gets a fixed time budget).
#   MODELS_LIST="gemma-4-26b-a4b gemma-4-31b" PER_MODEL_S=1500 common/vllm/batch_api.sh
# Table below = per-model engine settings taken from each model card (parsers, sampling) restricted to what works on XPU
# (no fp8 KV cache, no flashinfer mamba backend, no cudagraph/expert-parallel flags).
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"
PER_MODEL_S=${PER_MODEL_S:-1500}
source "$REPO/common/vllm/models.sh"
for k in $(echo "${MODELS_LIST:?}" | tr "+" " "); do
  ( cfg "$k" || exit 1
    echo "===== $(date -Is) $k NREP=$NREP TPE=$TPE =====" | tee -a "$LOGS/batch_${PBS_JOBID%%.*}.out"
    export OVERLAY_KERNELS TOOLS MEMUTIL MODEL SERVED NREP TPE KVGIB SAMPLE EXTRA_ARGS
    # TUNED=1: XPU graph + 16384 batched tokens (docs/RESULTS.md). SPEC=<extra --speculative-config json> adds a drafter.
    # TUNED=1 -> graph (EAGER=0) and the batch size from BATCHED / the key; otherwise the plain eager recipe of the earlier measurements.
    export TUNED; if [ "${TUNED:-0}" = 1 ]; then export EAGER=0 BATCHED="${BATCHED:-$BATCHED_KEY}" PREFIX_CACHING="${PREFIX_CACHING:-$PREFIX_KEY}"; else export EAGER=1; unset BATCHED; fi
    [ -n "${SPEC:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --speculative-config $SPEC"; export EXTRA_ARGS
    TAG=${TAG_PREFIX:-api}_$k MML=${MML:-8192} MNS=${MNS:-64} LEVELS=$(echo "${LEVELS:-1 16 64}" | tr "+" " ") MAXTOK=${MAXTOK:-256} STAGGER=${STAGGER:-15} LOAD_TIMEOUT=${LOAD_TIMEOUT:-1200} \
      timeout "$PER_MODEL_S" "$REPO/common/vllm/api_bench.sh" 2>&1 | tail -40 | cut -c1-700 | tee -a "$LOGS/batch_${PBS_JOBID%%.*}.out" )
  pkill -u "$USER" -f "vllm serve" 2>/dev/null; sleep 15
done
