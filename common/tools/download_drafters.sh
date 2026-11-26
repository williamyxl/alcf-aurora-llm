#!/usr/bin/env bash
# Speculative-decoding draft models (small, 1-10 GB). Login node. Links into $MODELS/drafters/<name>.
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"
mkdir -p "$MODELS/drafters"
while read -r id name; do
  [ -z "$id" ] && continue
  "$REPO/common/tools/hf_download.sh" "$id" "$DATA/store/drafters/$name" && ln -sfn "$DATA/store/drafters/$name" "$MODELS/drafters/$name" && echo "DONE $id"
done <<LIST
poolside/Laguna-XS-2.1-DFlash laguna-xs-2.1-dflash
poolside/Laguna-S-2.1-DFlash laguna-s-2.1-dflash
google/gemma-4-31B-it-assistant gemma-4-31b-assistant
google/gemma-4-26B-A4B-it-assistant gemma-4-26b-a4b-assistant
RedHatAI/gemma-4-31B-it-speculator.eagle3 gemma-4-31b-eagle3
RedHatAI/gemma-4-31B-it-speculator.dflash gemma-4-31b-dflash
RedHatAI/gemma-4-31B-it-speculator.dspark gemma-4-31b-dspark
RedHatAI/NVIDIA-Nemotron-3-Super-120B-A12B-speculator.dflash nemotron-3-super-dflash
RedHatAI/gpt-oss-20b-speculator.eagle3 gpt-oss-20b-eagle3
RedHatAI/gpt-oss-120b-speculator.eagle3 gpt-oss-120b-eagle3
LIST
