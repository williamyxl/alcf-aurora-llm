#!/usr/bin/env bash
# OpenAI-compatible endpoint on ONE Aurora node: several vLLM engines behind common/serve/lb.py. Run from a PBS job.
#
#   KEY=laguna-xs-2.1 common/vllm/serve_api.sh                  model, layout, parsers, KV size from common/vllm/models.sh
#   NREP=6 TPE=2 MODEL=... SERVED_NAME=... common/vllm/serve_api.sh      without a key (old interface)
#
# Defaults are the measured-best settings (docs/RESULTS.md): XPU graph, --max-num-batched-tokens 16384 (per key), per-process thread caps, round-robin routing.
# A key whose model has no XPU graph measurement yet (GRAPH_VERIFIED=0 in models.sh) defaults to eager until it is measured; EAGER=0 forces the graph.
# Escape hatches (restore the previous behaviour):
#   EAGER=1        --enforce-eager, no XPU graph            (the old default)
#   BATCHED=       empty = vLLM's default batching
#   POLICY=rr|least|sticky|length   load-balancer policy (default rr). least = fewest requests in flight; sticky = same conversation -> same engine
#                    (bounded load, STICKY_LOAD_FACTOR default 1.5); length needs LONG_TOKENS and LONG_BACKENDS
#   PREFIX_CACHING=1          turn prefix caching on explicitly (off by default for hybrid Mamba models in vLLM)
#   SPEC='{"method":...}'     speculative decoding (drafters are opt-in; none by default)
# Other knobs: NREP TPE LAYOUT (e.g. "4 4 2 2") MML MNS KVGIB MEMUTIL LB_PORT BASE_PORT STAGGER EXTRA_ARGS LONG_TOKENS LONG_BACKENDS STOP file.
# Writes the endpoint URL to $LOGS/ENDPOINT.txt (ENDPOINT_FILE=<path> to use another file, LB_LOG=<path> for the balancer log): two jobs that run at the same
# time in one repository must not share them.
set -o pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$REPO/common/env.sh"; source "$REPO/common/vllm/engines.sh"
[ -f "$REPO/STOP" ] && { echo "STOP file present"; exit 0; }

if [ -n "${KEY:-}" ]; then
  source "$REPO/common/vllm/models.sh"
  # keep any value the caller already set; models.sh supplies the rest
  _nrep=${NREP:-}; _tpe=${TPE:-}; _kv=${KVGIB:-}; _extra=${EXTRA_ARGS:-}; _tuned_set=${TUNED+x}
  cfg "$KEY" || exit 2
  [ -n "$_nrep" ] && NREP=$_nrep; [ -n "$_tpe" ] && TPE=$_tpe; [ -n "$_kv" ] && KVGIB=$_kv; [ -n "$_extra" ] && EXTRA_ARGS="$EXTRA_ARGS $_extra"
  SERVED_NAME=${SERVED_NAME:-$SERVED}
  [ "$OVERLAY_KERNELS" != 0 ] && export OVERLAY_KERNELS
  # per-key serving defaults (explicit caller values win)
  [ -z "${EAGER+x}" ] && { [ "$GRAPH_VERIFIED" = 1 ] && EAGER=0 || EAGER=1; }
  [ -z "${BATCHED+x}" ] && BATCHED=$BATCHED_KEY
  [ -z "${PREFIX_CACHING+x}" ] && [ "$PREFIX_KEY" = 1 ] && PREFIX_CACHING=1
  [ -z "${MNS+x}" ] && MNS=$MNS_KEY
fi
: "${MODEL:?set MODEL or KEY}"; : "${SERVED_NAME:?set SERVED_NAME or KEY}"
SERVED=$SERVED_NAME
NREP=${NREP:-3}; TPE=${TPE:-4}; MML=${MML:-16384}; MNS=${MNS:-64}; MEMUTIL=${MEMUTIL:-0.9}; KVGIB=${KVGIB:-12}
LB_PORT=${LB_PORT:-8000}; BASE_PORT=${BASE_PORT:-8001}; EXTRA_ARGS=${EXTRA_ARGS:-}
POLICY=${POLICY:-rr}; STAGGER=${STAGGER:-15}; LOAD_TIMEOUT=${LOAD_TIMEOUT:-3000}
# legacy interface: an explicit EAGER_FLAG=--enforce-eager still means eager; EAGER_FLAG= (empty) and XPUGRAPH=1 mean graph
if [ -z "${EAGER+x}" ]; then
  case "${EAGER_FLAG-unset}" in --enforce-eager) EAGER=1 ;; *) EAGER=0 ;; esac
fi
[ -z "${BATCHED+x}" ] && BATCHED=16384
[ -n "${SPEC:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --speculative-config $SPEC"
export MODEL SERVED MML MNS MEMUTIL KVGIB EAGER BATCHED PREFIX_CACHING EXTRA_ARGS STAGGER
export NREP TPE; [ -n "${LAYOUT:-}" ] && export LAYOUT
export BASE_PORT LOGDIR="$LOGS" TAG=${TAG:-api}

vllm_env; vllm_overlays
export TIKTOKEN_RS_CACHE_DIR=${TIKTOKEN_RS_CACHE_DIR:-$DATA/tiktoken/.tiktoken_cache}
require_file "$MODEL/config.json" "model"
echo "$(date -Is) host=$(hostname) job=${PBS_JOBID:-none} key=${KEY:-none} model=$SERVED layout=[${LAYOUT:-$NREP x $TPE}] MML=$MML MNS=$MNS KVGIB=$KVGIB eager=$EAGER batched=${BATCHED:-default} prefix_caching=${PREFIX_CACHING:-0} policy=$POLICY FW=$FW"

LB=""; trap '[ -n "$LB" ] && kill $LB 2>/dev/null; engines_stop' EXIT
engines_start || exit 3
engines_wait "$LOAD_TIMEOUT"; rc=$?; [ $rc -ne 0 ] && { echo "engines not ready (rc=$rc)"; exit $rc; }
echo "$(date -Is) all engines ready after ${ENG_READY_S}s"

LBARGS="--policy $POLICY --sticky-load-factor ${STICKY_LOAD_FACTOR:-1.5}"
[ "$POLICY" = length ] && LBARGS="$LBARGS --long-tokens ${LONG_TOKENS:-1500} --long-backends ${LONG_BACKENDS:?POLICY=length needs LONG_BACKENDS (comma list of engine indices)} --sticky-in-pool"
"$FWPY" "$REPO/common/serve/lb.py" --host 0.0.0.0 --port "$LB_PORT" --backends "${ENG_URLS[@]}" $LBARGS > "${LB_LOG:-$LOGS/api_lb.out}" 2>&1 &
LB=$!; sleep 3
EP=${ENDPOINT_FILE:-$LOGS/ENDPOINT.txt}
write_endpoint "$EP" "$LB_PORT" "$SERVED"; cat "$EP"
wait "${ENG_PIDS[@]}"
