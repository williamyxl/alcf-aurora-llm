# Nemotron 3.5 Super VL (NVIDIA, 120B-A12B, vision + audio + text)

`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`, architecture `NemotronH_Omni_Reasoning_V3`, 88 layers (40 Mamba, 40 MoE, 8 attention), 512 experts top-22, 12B active, BF16 249 GB (63 shards), native context 1,048,576. The language backbone is initialised from Nemotron 3 Super Base. Card sampling for text: temperature 1.0, top_p 0.95. The complete result tables are in [`docs/RESULTS.md`](../docs/RESULTS.md) (section 3).

## How it has to be served here
- vLLM 0.26.1 registers `NemotronH_Super_Omni_Reasoning_V3` (same class), not `..._Omni_Reasoning_V3`, so pass `--hf-overrides '{"architectures":["NemotronH_Super_Omni_Reasoning_V3"]}' --trust-remote-code`; disable vision and audio for text use with `--limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'`.
- `OVERLAY_KERNELS=1` (top-k 22 kernel), TP8, eager. XPU graph and a drafter were not tried on this model; the text-only Nemotron-3-Super (`nemotron-3-super/`) gains 2.2x from the graph and 4.9x with its MTP head.
- **`--reasoning-parser nemotron_v3` is required**: without it the model writes its reasoning into the answer text. Also pass `--enable-auto-tool-choice --tool-call-parser qwen3_coder`.
- Every worker prints "Unexpected gate/up projection names: up_proj". This is expected: the experts are non-gated relu2, and Nemotron-3-Ultra prints it too.
- `FETCH=1 bash nemotron-3-5-super-vl/download.sh` downloads a private copy; otherwise `data/models/nemotron-3-5-super-vl/bf16-hf` must already point at one.

Run: `qsub -v REPO=$PWD nemotron-3-5-super-vl/vllm/api_bench_tp8.pbs`.

## Measured (vLLM 0.26.1, 1 x TP8, eager, BF16, ctx 32768, max-num-seqs 32, 256 output tokens)
| Check | Result |
|---|---|
| chat, reasoning split (`nemotron_v3`) | ok; reasoning in `reasoning_content` (741 characters), answer clean |
| JSON-only reply | ok, no `<think>` leaked |
| tool call (`qwen3_coder`) | ok |
| load | 736 s |

| Concurrent requests | per-request decode | node aggregate | req/s | TTFT p50 |
|---|---:|---:|---:|---:|
| 1 | 9.4 tok/s | 9.4 tok/s | 0.037 | 0.14 s |
| 8 | 8.8 | 68.9 | 0.269 | 0.41 s |
| 32 | 9.0 | 285.2 | 1.114 | 0.40 s |

About 25% slower per request than the text-only Nemotron-3-Super in eager mode (12.7 tok/s); the 32-way aggregate is higher (285 vs 241 tok/s) because the runs used different `--max-num-seqs` and KV settings (one run each). For text-only work prefer `nemotron-3-super/` (no vision stack, no architecture override).
