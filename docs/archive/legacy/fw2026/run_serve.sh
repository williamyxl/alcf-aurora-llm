#!/bin/bash
# Usage (inside PBS job): run_serve.sh <tag> <model_dir> <tiles> <extra serve_conc.py args...>
# Env: OVERLAY=1 adds transformers 5.23 + Beam rope shim; KERNEL_OVERLAY=1 adds patched vllm_xpu_kernels; FW=2026|2025
TAG=$1; MODEL=$2; TILES=$3; shift 3
R=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm; D=$R/fw2026; O=$D/overlay
module use /soft/modulefiles
if [ "${FW:-2026}" = "2025" ]; then
  module use /opt/aurora/26.26.0/frameworks/modulefiles; module load frameworks
  PY=/opt/aurora/26.26.0/frameworks/aurora_frameworks-2025.3.1/bin/python
else
  module load frameworks/2026.1.0
  PY=/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0/bin/python
fi
PP=""
[ "${KERNEL_OVERLAY:-0}" = "1" ] && PP="$O/kernels:$PP"
[ "${OVERLAY:-0}" = "1" ] && PP="$PP$O/shim:$O/py:"
export PYTHONPATH="${PP}${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TMPDIR=/tmp ZE_FLAT_DEVICE_HIERARCHY=FLAT
[ "${XPUGRAPH:-0}" = "1" ] && export VLLM_XPU_ENABLE_XPU_GRAPH=1
export ZE_AFFINITY_MASK=$(seq -s, 0 $((TILES-1)))
export TRITON_CACHE_DIR=/tmp/tc_${PBS_JOBID}_$TAG SYCL_CACHE_DIR=/tmp/sc_${PBS_JOBID}_$TAG
mkdir -p $TRITON_CACHE_DIR $SYCL_CACHE_DIR $D/logs
echo "host=$(hostname) $(date -Is) tag=$TAG tiles=$TILES FW=${FW:-2026} OVERLAY=${OVERLAY:-0} KERNEL_OVERLAY=${KERNEL_OVERLAY:-0} XPUGRAPH=${XPUGRAPH:-0}"
$PY $D/serve_conc.py --model $MODEL --tag $TAG "$@" > $D/logs/serve_$TAG.out 2>&1
echo "rc=$? $(date -Is)"; grep -hE "QUALITY_TEXT=|^SINGLE |SERVE_JSON=" $D/logs/serve_$TAG.out | cut -c1-900
