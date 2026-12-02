#!/usr/bin/env bash
# Resilient sequential downloads of quantized checkpoints (retry on network drops; resumable).
D=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/fw2026
export HF_HOME=$D/.hf_cache TMPDIR=/tmp HF_HUB_DISABLE_TELEMETRY=1
export http_proxy=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128
HF=/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0/bin/hf
declare -A REPO=(
 [laguna_fp8]=poolside/Laguna-S-2.1-FP8
 [ultra_int4]=RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-quantized.w4a16
 [n4_fp8]=mgoin/Nemotron-4-340B-Instruct-FP8-Dynamic
)
declare -A DIR=(
 [laguna_fp8]=poolside-Laguna-S-2.1-FP8
 [ultra_int4]=Nemotron-3-Ultra-550B-w4a16
 [n4_fp8]=Nemotron-4-340B-FP8-Dynamic
)
for k in ${@:-laguna_fp8 ultra_int4 n4_fp8}; do
  for i in $(seq 1 200); do
    echo "=== $(date -Is) $k attempt $i"
    $HF download "${REPO[$k]}" --local-dir "$D/models/${DIR[$k]}" --max-workers 6 && { echo "=== $(date -Is) $k COMPLETE"; break; }
    echo "=== $(date -Is) $k retry (rc=$?)"; sleep 30
  done
done
echo "=== $(date -Is) ALL DONE"
