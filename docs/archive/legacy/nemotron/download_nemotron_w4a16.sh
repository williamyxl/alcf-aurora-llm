#!/bin/bash
# Download NVIDIA Nemotron-3-Ultra-550B-A55B INT4 (w4a16) checkpoint. Resumable.
# ~293 GB, 225 safetensors shards. Run on a login/UAN node (has proxy internet),
# NOT a compute node. hf skips already-complete shards on rerun.
#
# Usage:
#   bash download_nemotron_w4a16.sh
#   (or: REPO=nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 bash download_nemotron_w4a16.sh  # 1.1TB)
#
# Gate: config.json + tokenizer + N safetensors present and TOTAL_BYTES >= MIN_OK_BYTES.

set -euo pipefail

export WORKDIR=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/nemotron
export REPO=${REPO:-RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-quantized.w4a16}
# local dir name derived from repo (strip org/, keep leaf)
LEAF=${REPO##*/}
export OUT_DIR=${OUT_DIR:-$WORKDIR/models/$LEAF}
export HF_HOME=${HF_HOME:-$WORKDIR/.cache/huggingface}
export http_proxy=${http_proxy:-http://proxy.alcf.anl.gov:3128}
export https_proxy=${https_proxy:-http://proxy.alcf.anl.gov:3128}
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-0}
export HF_XET_HIGH_PERFORMANCE=${HF_XET_HIGH_PERFORMANCE:-1}

# w4a16 INT4 is ~293GB. Override MIN_OK_BYTES for other variants (BF16 ~1.1TB).
MIN_OK_BYTES=${MIN_OK_BYTES:-270000000000}   # ~270GB floor for the INT4 checkpoint

mkdir -p "$OUT_DIR" "$HF_HOME"

if [ -f /lus/flare/projects/MatSciAI/xiaoliyan/software/conda/envs/aurora-llm/bin/hf ]; then
  # shellcheck source=/dev/null
  source /lus/flare/projects/MatSciAI/xiaoliyan/miniforge3/etc/profile.d/conda.sh
  conda activate /lus/flare/projects/MatSciAI/xiaoliyan/software/conda/envs/aurora-llm
fi

echo "host=$(hostname) date=$(date -Is)"
echo "REPO=$REPO OUT_DIR=$OUT_DIR MIN_OK_BYTES=$MIN_OK_BYTES"
df -h "$WORKDIR" | tail -1

BYTES_BEFORE=$(du -sb "$OUT_DIR" 2>/dev/null | awk '{print $1}')
echo "BYTES_BEFORE=${BYTES_BEFORE:-0}"

echo "Starting hf download (resumable)…"
set +e
hf download "$REPO" --local-dir "$OUT_DIR"
RC=$?
set -e
echo "hf_exit=$RC"

echo "=== top-level ==="
ls -la "$OUT_DIR" | head -30

BYTES=$(du -sb "$OUT_DIR" 2>/dev/null | awk '{print $1}')
echo "TOTAL_BYTES=$BYTES TOTAL_GB=$(awk -v b="$BYTES" 'BEGIN{printf "%.1f", b/1e9}')"

HAS_CONFIG=0; HAS_TOK=0; N_ST=0
[ -f "$OUT_DIR/config.json" ] && HAS_CONFIG=1
{ [ -f "$OUT_DIR/tokenizer.json" ] || [ -f "$OUT_DIR/tokenizer.model" ] || [ -f "$OUT_DIR/tokenizer_config.json" ]; } && HAS_TOK=1
N_ST=$(ls "$OUT_DIR"/*.safetensors 2>/dev/null | wc -l)
echo "HAS_CONFIG=$HAS_CONFIG HAS_TOK=$HAS_TOK N_SAFETENSORS=$N_ST"

if [ "$HAS_CONFIG" = 1 ] && [ "$HAS_TOK" = 1 ] && [ "$N_ST" -ge 1 ] && [ "${BYTES:-0}" -ge "$MIN_OK_BYTES" ]; then
  echo "DOWNLOAD_OK"
  exit 0
else
  echo "DOWNLOAD_INCOMPLETE (rerun to resume)"
  exit 3
fi
