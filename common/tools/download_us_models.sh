#!/usr/bin/env bash
# Queue of US-made open-weight checkpoints (docs/MODELS.md). Login node only (needs the proxy). Resumable; skips finished repos.
#   common/tools/download_us_models.sh <queue: A|B>        A and B are meant to run side by side
# Each line: <hf_repo> <store_dir_under_$DATA/store> <models_link_under_$MODELS>
set -o pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; source "$REPO/common/env.sh"
Q=${1:?queue A or B}
QA=(
"nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 nemotron-3-super/bf16 nemotron-3-super/bf16-hf"
"ibm-granite/granite-4.2-30b granite-4.2/30b-bf16 granite-4.2-30b/bf16-hf"
"ibm-granite/granite-4.0-h-small granite-4.0-h/small-bf16 granite-4.0-h-small/bf16-hf"
"poolside/Laguna-XS-2.1 laguna-xs-2.1/bf16 laguna-xs-2.1/bf16-hf"
"poolside/Laguna-S-2.1-INT4 laguna-s-2.1/int4 laguna-s-2.1/int4-hf"
"nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 nemotron-3-5-lightning/bf16 nemotron-3-5-lightning/bf16-hf"
"nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 nemotron-3-nano/bf16 nemotron-3-nano/bf16-hf"
"openai/gpt-oss-20b gpt-oss-20b/mxfp4 gpt-oss-20b/mxfp4-hf"
"openai/gpt-oss-safeguard-120b gpt-oss-safeguard-120b/mxfp4 gpt-oss-safeguard-120b/mxfp4-hf"
"nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16 nemotron-3-5-bolt-74b/bf16 nemotron-3-5-bolt-74b/bf16-hf"
"poolside/Laguna-M.1 laguna-m1/bf16 laguna-m1/bf16-hf"
)
QB=(
"google/gemma-4-26B-A4B-it gemma-4/26b-a4b-it gemma-4-26b-a4b/bf16-hf"
"google/gemma-4-31B-it gemma-4/31b-it gemma-4-31b/bf16-hf"
"allenai/Olmo-3.1-32B-Think olmo-3.1/32b-think olmo-3.1-32b-think/bf16-hf"
"allenai/Olmo-3.1-32B-Instruct olmo-3.1/32b-instruct olmo-3.1-32b-instruct/bf16-hf"
"arcee-ai/Trinity-Mini trinity-mini/bf16 trinity-mini/bf16-hf"
"arcee-ai/Trinity-Large-Thinking-W4A16 trinity-large/w4a16 trinity-large-thinking/w4a16-hf"
"google/gemma-4-31B-it-qat-w4a16-ct gemma-4/31b-it-qat-w4a16 gemma-4-31b/qat-w4a16-hf"
"google/gemma-4-12B-it gemma-4/12b-it gemma-4-12b/bf16-hf"
"ibm-granite/granite-4.2-8b granite-4.2/8b-bf16 granite-4.2-8b/bf16-hf"
)
declare -n LIST="Q$Q"
for e in "${LIST[@]}"; do
  read -r id sub link <<<"$e"
  d="$DATA/store/$sub"; mkdir -p "$(dirname "$d")" "$MODELS/$(dirname "$link")"
  echo "##### $(date -Is) START $id -> $d"
  "$REPO/common/tools/hf_download.sh" "$id" "$d" && ln -sfn "$d" "$MODELS/$link" && echo "##### $(date -Is) DONE $id ($(du -sh "$d" | cut -f1))" || echo "##### $(date -Is) FAILED $id"
done
echo "##### $(date -Is) QUEUE $Q FINISHED"
