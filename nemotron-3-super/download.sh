#!/usr/bin/env bash
# Nemotron-3-Super-120B-A12B BF16 (247 GB, text-only NemotronHForCausalLM). Login node. Also queued by common/tools/download_us_models.sh A.
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"; source "$REPO/common/env.sh"
D="$DATA/store/nemotron-3-super/bf16"; mkdir -p "$MODELS/nemotron-3-super"
"$REPO/common/tools/hf_download.sh" nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 "$D"
ln -sfn "$D" "$MODELS/nemotron-3-super/bf16-hf"
