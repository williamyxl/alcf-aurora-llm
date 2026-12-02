#!/bin/bash
# Single-node co-located body: LLM (llama.cpp full-XPU, one tile group) + ChemGraph science on the
# remaining tiles + idle CPU. Driven by env: MODEL, PORT, SERVE_CTX. Called per-node by
# four_models_capacity.pbs (or standalone on a node).

set -o pipefail
MODEL=${MODEL:-gpt-oss-120b}
PORT=${PORT:-8000}
ALCF=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm
BIN=${BIN:-$ALCF/inkling/build-llamacpp-sycl/build/bin}
CG_REPO=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/ChemGraph
CG_VENV=/lus/flare/projects/MatSciAI/xiaoliyan/software/venvs/chemgraph
CENV=/lus/flare/projects/MatSciAI/xiaoliyan/software/conda/envs/aurora-llm
CGI=$ALCF/nemotron/chemgraph-integration; LOGDIR=$CGI/logs; mkdir -p "$LOGDIR"
SERVE_CTX=${SERVE_CTX:-16384}

case "$MODEL" in
  gpt-oss-120b)
    GGUF=$ALCF/gpt-oss-120b/models/ggml-org-gpt-oss-120b-GGUF/gpt-oss-120b-MXFP4.gguf
    LLM_TILES=0,1;             SCI_TILES=2,3,4,5,6,7,8,9,10,11; MAXCTX=131072; TS=""
    export http_proxy=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128
    export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
    export TIKTOKEN_RS_CACHE_DIR=$ALCF/gpt-oss-120b/.tiktoken_cache; mkdir -p "$TIKTOKEN_RS_CACHE_DIR" ;;
  nemotron-3-ultra)
    GGUF=$(ls $ALCF/nemotron/models/gguf/UD-IQ2_M/*-00001-of-*.gguf | head -1)
    LLM_TILES=0,1,2,3,4,5;     SCI_TILES=6,7,8,9,10,11;        MAXCTX=262144; TS="" ;;
  inkling)
    GGUF=$ALCF/inkling/models/unsloth-Inkling-GGUF/UD-IQ1_S/inkling-UD-IQ1_S-00001-of-00007.gguf
    LLM_TILES=0,1,2,3,4,5,6,7; SCI_TILES=8,9,10,11;            MAXCTX=131072
    TS="-ts 0.125,0.125,0.125,0.125,0.125,0.125,0.125,0.125" ;;
  nemotron-4-340b)
    GGUF=$ALCF/nemotron/models/gguf-n4/nemotron4-340b-i1-Q4_K_M.gguf
    LLM_TILES=0,1,2,3,4,5;     SCI_TILES=6,7,8,9,10,11;        MAXCTX=32768; TS="" ;;
  *) echo "unknown MODEL '$MODEL'"; exit 2 ;;
esac
[ "$SERVE_CTX" = "max" ] && SERVE_CTX=$MAXCTX
[ "$SERVE_CTX" -gt "$MAXCTX" ] 2>/dev/null && SERVE_CTX=$MAXCTX

echo "START $(date -Is) host=$(hostname) MODEL=$MODEL LLM_TILES=$LLM_TILES SCI_TILES=$SCI_TILES serve_ctx=$SERVE_CTX"
[ -e "$GGUF" ] || { echo "ERROR: GGUF not found ($GGUF)"; exit 2; }

module load oneapi/release/2025.3.1
JT=${PBS_JOBID:-$$}_${MODEL}

# 1) LLM full-XPU on its tile group (socket-0 CPU threads; no -ncmoe)
(
  export ZE_FLAT_DEVICE_HIERARCHY=FLAT ZE_AFFINITY_MASK=$LLM_TILES
  export ONEAPI_DEVICE_SELECTOR=level_zero:gpu ZES_ENABLE_SYSMAN=1 GGML_SYCL_ENABLE_VMM=0
  export TRITON_CACHE_DIR=/tmp/tc_$JT SYCL_CACHE_DIR=/tmp/sc_$JT; mkdir -p "$TRITON_CACHE_DIR" "$SYCL_CACHE_DIR"
  numactl --physcpubind=1-51,105-155 --interleave=all \
    "$BIN/llama-server" -m "$GGUF" \
      -c "$SERVE_CTX" -ngl 99 --split-mode layer $TS \
      -fa on -t 32 --no-mmap --jinja --parallel 1 --cont-batching \
      --alias "$MODEL" --host 0.0.0.0 --port "$PORT"
) > "$LOGDIR/colocated_llm_${MODEL}.out" 2>&1 &
SRV_PID=$!

READY=0
for _ in $(seq 1 240); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { READY=1; echo "LLM ready $(date -Is)"; break; }
  kill -0 "$SRV_PID" 2>/dev/null || { echo "LLM DIED; tail:"; tail -40 "$LOGDIR/colocated_llm_${MODEL}.out"; break; }
  sleep 10
done
[ "$READY" = 1 ] || { echo "LLM NOT READY"; tail -60 "$LOGDIR/colocated_llm_${MODEL}.out"; kill "$SRV_PID" 2>/dev/null; exit 4; }

# 2) free-tile GPU sanity
# pre-warm: first generation triggers JIT/alloc at max context; do it before ChemGraph's 30s init probe
echo "=== pre-warm (first-call JIT at ctx=$SERVE_CTX) $(date -Is) ==="
curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}" \
  >/dev/null 2>&1
echo "pre-warm done $(date -Is)"

echo "=== free-tile GPU sanity (science tiles=$SCI_TILES) ==="
ZE_AFFINITY_MASK=$SCI_TILES ZE_FLAT_DEVICE_HIERARCHY=FLAT "$BIN/llama-ls-sycl-device" 2>/dev/null | grep -iE "Device|Total|found" | head

# 3) ChemGraph science on free tiles + idle CPU
export AURORA_BASE_URL="http://127.0.0.1:$PORT/v1"
export OPENAI_API_KEY=dummy no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export LD_LIBRARY_PATH="$CENV/lib:$LD_LIBRARY_PATH"
export ZE_AFFINITY_MASK=$SCI_TILES ZE_FLAT_DEVICE_HIERARCHY=FLAT
export CHEMGRAPH_LOG_DIR="$LOGDIR/cg_colocated_${MODEL}"; mkdir -p "$CHEMGRAPH_LOG_DIR"
cd "$CG_REPO"
echo "=== ChemGraph run (aurora:$MODEL) on free tiles + idle CPU ==="
numactl --interleave=all \
  "$CG_VENV/bin/chemgraph" run \
    --model "aurora:$MODEL" --workflow single_agent --output last_message -v \
    -q "Build water from SMILES O, optimize it with EMT, and report the final energy." \
    2>&1 | tee "$LOGDIR/colocated_cg_${MODEL}.out"
echo "CHEMGRAPH_RC=${PIPESTATUS[0]}"

kill "$SRV_PID" 2>/dev/null
echo "DONE $(date -Is) MODEL=$MODEL"
