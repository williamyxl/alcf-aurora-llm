#!/usr/bin/env bash
# Nemotron 3.5 Super VL 120B-A12B BF16 (249 GB, NemotronH_Omni_Reasoning_V3). Login node.
# data/models/nemotron-3-5-super-vl/bf16-hf may point at an existing copy; FETCH=1 downloads a private one:  FETCH=1 bash nemotron-3-5-super-vl/download.sh
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"; source "$REPO/common/env.sh"
D="$DATA/store/nemotron-3-5-super-vl/bf16"; mkdir -p "$MODELS/nemotron-3-5-super-vl"
if [ "${FETCH:-0}" = 1 ]; then
  "$REPO/common/tools/hf_download.sh" nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 "$D"; ln -sfn "$D" "$MODELS/nemotron-3-5-super-vl/bf16-hf"
else
  echo "using $(readlink -f "$MODELS/nemotron-3-5-super-vl/bf16-hf")"
fi
