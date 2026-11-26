#!/usr/bin/env bash
# Per-model engine settings (model-card parsers and sampling, restricted to what works on XPU: no fp8 KV cache, no flashinfer mamba backend,
# no cudagraph / expert-parallel flags). Source this, then:  cfg <key>  -> sets MODEL SERVED NREP TPE KVGIB SAMPLE EXTRA_ARGS OVERLAY_KERNELS TOOLS MEMUTIL
# Used by common/vllm/batch_api.sh (HTTP benchmark) and the perf_sweep / perf_chain jobs.
cfg() { # key -> sets MODEL SERVED NREP TPE MML MNS KVGIB SAMPLE EXTRA_ARGS OVERLAY_KERNELS
  OVERLAY_KERNELS=0; TOOLS=1; MEMUTIL=0.9; TUNED=${TUNED:-0}
  case "$1" in
    gemma-4-26b-a4b) MODEL=$MODELS/gemma-4-26b-a4b/bf16-hf; SERVED=gemma-4-26b-a4b; NREP=6; TPE=2; KVGIB=12
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"; EXTRA_ARGS="--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4" ;;
    gemma-4-31b) MODEL=$MODELS/gemma-4-31b/bf16-hf; SERVED=gemma-4-31b; NREP=6; TPE=2; KVGIB=10
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"; EXTRA_ARGS="--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4" ;;
    granite-4.2-30b) MODEL=$MODELS/granite-4.2-30b/bf16-hf; SERVED=granite-4.2-30b; NREP=6; TPE=2; KVGIB=12
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 3000"; EXTRA_ARGS="--reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder" ;;   # card: built-in nemotron_v3 parser works; thinking is on by default
    granite-4.0-h-small) MODEL=$MODELS/granite-4.0-h-small/bf16-hf; SERVED=granite-4.0-h-small; NREP=6; TPE=2; KVGIB=12
        SAMPLE="--temperature 0.0 --max-tokens 1000"; EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser granite4" ;;
    olmo-3.1-32b-think) MODEL=$MODELS/olmo-3.1-32b-think/bf16-hf; SERVED=olmo-3.1-32b-think; NREP=6; TPE=2; KVGIB=10
        SAMPLE="--temperature 0.6 --top-p 0.95 --max-tokens 2500"; EXTRA_ARGS="--reasoning-parser olmo3 --enable-auto-tool-choice --tool-call-parser olmo3" ;;
    olmo-3.1-32b-instruct) MODEL=$MODELS/olmo-3.1-32b-instruct/bf16-hf; SERVED=olmo-3.1-32b-instruct; NREP=6; TPE=2; KVGIB=10
        SAMPLE="--temperature 0.6 --top-p 0.95 --max-tokens 1000"; EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser olmo3" ;;
    laguna-xs-2.1) MODEL=$MODELS/laguna-xs-2.1/bf16-hf; SERVED=laguna-xs-2.1; NREP=6; TPE=2; KVGIB=12
        SAMPLE="--temperature 1.0 --max-tokens 1500"; EXTRA_ARGS="--reasoning-parser poolside_v1 --enable-auto-tool-choice --tool-call-parser poolside_v1" ;;
    trinity-mini) MODEL=$MODELS/trinity-mini/bf16-hf; SERVED=trinity-mini; NREP=6; TPE=2; KVGIB=12
        SAMPLE="--temperature 0.5 --top-p 0.95 --max-tokens 1500"; EXTRA_ARGS="--trust-remote-code --reasoning-parser deepseek_r1 --enable-auto-tool-choice --tool-call-parser hermes" ;;
    nemotron-3-nano) MODEL=$MODELS/nemotron-3-nano/bf16-hf; SERVED=nemotron-3-nano; NREP=6; TPE=2; KVGIB=12
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"; EXTRA_ARGS="--trust-remote-code --reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder"; OVERLAY_KERNELS=0 ;;
    nemotron-3.5-lightning) MODEL=$MODELS/nemotron-3-5-lightning/bf16-hf; SERVED=nemotron-3.5-lightning; NREP=6; TPE=2; KVGIB=12
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"; EXTRA_ARGS="--trust-remote-code --reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder" ;;
    gpt-oss-20b) MODEL=$MODELS/gpt-oss-20b/mxfp4-hf; SERVED=gpt-oss-20b; NREP=12; TPE=1; KVGIB=20
        SAMPLE="--max-tokens 1500"; EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser openai"; export TIKTOKEN_RS_CACHE_DIR=$DATA/tiktoken/.tiktoken_cache ;;
    gemma-4-31b-qat-w4a16) MODEL=$MODELS/gemma-4-31b/qat-w4a16-hf; SERVED=gemma-4-31b-qat-w4a16; NREP=12; TPE=1; KVGIB=8
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"; EXTRA_ARGS="--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4" ;;
    laguna-s-2.1-int4) MODEL=$MODELS/laguna-s-2.1/int4-hf; SERVED=laguna-s-2.1-int4; NREP=3; TPE=4; KVGIB=12
        SAMPLE="--temperature 1.0 --max-tokens 1500"; EXTRA_ARGS="--reasoning-parser poolside_v1 --enable-auto-tool-choice --tool-call-parser poolside_v1" ;;
    trinity-large-w4a16) MODEL=$MODELS/trinity-large-thinking/w4a16-hf; SERVED=trinity-large-thinking-w4a16; NREP=1; TPE=8; KVGIB=8
        SAMPLE="--temperature 0.5 --top-p 0.95 --max-tokens 1500"; EXTRA_ARGS="--trust-remote-code --reasoning-parser deepseek_r1 --enable-auto-tool-choice --tool-call-parser qwen3_coder"; LOAD_TIMEOUT=2400 ;;
    nemotron-3-5-bolt-74b) MODEL=$MODELS/nemotron-3-5-bolt-74b/bf16-hf; SERVED=nemotron-3.5-bolt-74b; NREP=3; TPE=4; KVGIB=6; OVERLAY_KERNELS=9; MEMUTIL=0.92; LOAD_TIMEOUT=2400   # needs the top-k 9 kernel overlay: qsub common/vllm/setup_overlay_k9.pbs
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"
        EXTRA_ARGS="--trust-remote-code --hf-overrides {\"architectures\":[\"NemotronH_Super_Omni_Reasoning_V3\"]} --limit-mm-per-prompt {\"image\":0,\"video\":0,\"audio\":0} --reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder" ;;
    nemotron-3-super) MODEL=$MODELS/nemotron-3-super/bf16-hf; SERVED=nemotron-3-super; NREP=1; TPE=8; KVGIB=4; MEMUTIL=0.92; OVERLAY_KERNELS=1; LOAD_TIMEOUT=2700
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"; EXTRA_ARGS="--trust-remote-code --reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder" ;;
    nemotron-3.5-super-vl) MODEL=$MODELS/nemotron-3-5-super-vl/bf16-hf; SERVED=nemotron-3.5-super-vl; NREP=1; TPE=8; KVGIB=4; MEMUTIL=0.90; OVERLAY_KERNELS=1; LOAD_TIMEOUT=2700
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"
        EXTRA_ARGS="--trust-remote-code --hf-overrides {\"architectures\":[\"NemotronH_Super_Omni_Reasoning_V3\"]} --limit-mm-per-prompt {\"image\":0,\"video\":0,\"audio\":0} --reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder" ;;
    nemotron-3-ultra-int4) MODEL=$MODELS/nemotron-3-ultra/w4a16-hf; SERVED=nemotron-3-ultra; NREP=1; TPE=8; KVGIB=4; MEMUTIL=0.92; OVERLAY_KERNELS=1; LOAD_TIMEOUT=4800
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"; EXTRA_ARGS="--trust-remote-code --reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder" ;;
    gemma-4-31b-fast) MODEL=$MODELS/gemma-4-31b/bf16-hf; SERVED=gemma-4-31b; NREP=3; TPE=4; KVGIB=12; TUNED=1   # latency-first dense: TP4 (prefill 2x) + graph + MTP drafter (decode ~3x)
        SAMPLE="--temperature 1.0 --top-p 0.95 --max-tokens 1500"
        EXTRA_ARGS="--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4 --speculative-config {\"method\":\"mtp\",\"model\":\"$MODELS/drafters/gemma-4-31b-assistant\",\"num_speculative_tokens\":5}" ;;
    laguna-xs-2.1-fast) MODEL=$MODELS/laguna-xs-2.1/bf16-hf; SERVED=laguna-xs-2.1; NREP=6; TPE=2; KVGIB=12; TUNED=1   # latency-first: graph + 16k batch + DFlash drafter (decode 2.3-2.6x, aggregate -25% at 16-way)
        SAMPLE="--temperature 1.0 --max-tokens 1500"
        EXTRA_ARGS="--reasoning-parser poolside_v1 --enable-auto-tool-choice --tool-call-parser poolside_v1 --speculative-config {\"method\":\"dflash\",\"model\":\"$MODELS/drafters/laguna-xs-2.1-dflash\",\"num_speculative_tokens\":8}" ;;
    laguna-s-2.1) MODEL=$MODELS/laguna-s-2.1/bf16-hf; SERVED=laguna-s-2.1; NREP=1; TPE=8; KVGIB=12
        SAMPLE="--temperature 1.0 --max-tokens 1500"; EXTRA_ARGS="--reasoning-parser poolside_v1 --enable-auto-tool-choice --tool-call-parser poolside_v1" ;;
    *) echo "unknown model key $1"; return 1 ;;
  esac
}
