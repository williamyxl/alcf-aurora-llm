#!/usr/bin/env bash
# Resilient resume of Muse Spark Open BF16 (unsloth). Retries on network drops. Resumable.
D=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/fw2026
export HF_HOME=$D/.hf_cache TMPDIR=/tmp HF_HUB_DISABLE_TELEMETRY=1
export http_proxy=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128
HF=/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0/bin/hf
DIR=$D/models/Muse-Spark-Open-816B-A42B-bf16
for i in $(seq 1 100); do
  echo "=== $(date -Is) attempt $i"
  $HF download unsloth/Muse-Spark-Open-816B-A42B --local-dir "$DIR" --max-workers 6 && { echo "=== $(date -Is) COMPLETE"; break; }
  echo "=== $(date -Is) retry after drop (rc=$?)"; sleep 30
done
