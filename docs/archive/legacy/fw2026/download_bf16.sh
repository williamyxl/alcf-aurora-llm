#!/usr/bin/env bash
# Sequential BF16 HF downloads (login node, I/O only). Resumable: re-run to continue.
# Usage: bash download_bf16.sh [laguna|beam|muse ...]   (default: all, in that order)
D=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/fw2026
export HF_HOME=$D/.hf_cache TMPDIR=/tmp HF_HUB_DISABLE_TELEMETRY=1
export http_proxy=${http_proxy:-http://proxy.alcf.anl.gov:3128} https_proxy=${https_proxy:-http://proxy.alcf.anl.gov:3128}
HF=/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0/bin/hf
declare -A REPO=( [laguna]=poolside/Laguna-S-2.1 [beam]=reflection/Beam-1.0-501B-A23B [muse]=unsloth/Muse-Spark-Open-816B-A42B )
declare -A DIR=( [laguna]=poolside-Laguna-S-2.1 [beam]=reflection-Beam-1.0-501B-A23B-bf16 [muse]=Muse-Spark-Open-816B-A42B-bf16 )
for k in ${@:-laguna beam muse}; do
  echo "=== $(date -Is) START $k ${REPO[$k]}"
  $HF download "${REPO[$k]}" --local-dir "$D/models/${DIR[$k]}" --max-workers 8
  echo "=== $(date -Is) END $k rc=$?"
done
