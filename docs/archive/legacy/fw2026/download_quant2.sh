#!/usr/bin/env bash
# Resilient downloads; completion judged by downloaded-shards vs index (hf CLI exits nonzero even on success).
D=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/fw2026
export HF_HOME=$D/.hf_cache TMPDIR=/tmp HF_HUB_DISABLE_TELEMETRY=1
export http_proxy=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128
HF=/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0/bin/hf
declare -A REPO=( [ultra_int4]=RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-quantized.w4a16 [n4_fp8]=mgoin/Nemotron-4-340B-Instruct-FP8-Dynamic )
declare -A DIR=( [ultra_int4]=Nemotron-3-Ultra-550B-w4a16 [n4_fp8]=Nemotron-4-340B-FP8-Dynamic )
complete(){ # dir -> 0 if all index shards present and no .incomplete
  local d=$D/models/$1 idx=$D/models/$1/model.safetensors.index.json
  [ -f "$idx" ] || return 1
  [ "$(find "$d" -name '*.incomplete' 2>/dev/null|wc -l)" -eq 0 ] || return 1
  local want=$(python3 -c "import json;print(len(set(json.load(open('$idx'))['weight_map'].values())))" 2>/dev/null)
  local have=$(ls "$d"/*.safetensors 2>/dev/null|wc -l)
  [ -n "$want" ] && [ "$have" -ge "$want" ]
}
for k in ${@:-ultra_int4 n4_fp8}; do
  for i in $(seq 1 300); do
    echo "=== $(date -Is) $k attempt $i"
    $HF download "${REPO[$k]}" --local-dir "$D/models/${DIR[$k]}" --max-workers 6 || true
    if complete "${DIR[$k]}"; then echo "=== $(date -Is) $k COMPLETE"; break; fi
    echo "=== $(date -Is) $k incomplete, retry"; sleep 30
  done
done
echo "=== $(date -Is) ALL DONE"
