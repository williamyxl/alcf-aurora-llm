# Laguna S 2.1 (Poolside, 48 layers, 256 experts top-10, sliding window 512)

Serves at high concurrency on Aurora with vLLM in BF16 (INT4 and FP8 checkpoints also run). vLLM only: no llama.cpp run was attempted, although the `inkling` llama.cpp build has a `laguna` architecture.

## Recommended recipe
BF16, one engine on 8 tiles (TP8), XPU graph, `--max-num-batched-tokens 16384`; optionally Poolside's DFlash drafter for latency (`vllm/serve_conc_graph.pbs` is the offline-engine benchmark; serve keys `laguna-s-2.1` in `common/vllm/models.sh`, sweep files `common/vllm/sweeps/lagunas_graph.txt`, `lagunas_dflash.txt`). Model load takes 12 to 14 minutes (219 GB off Lustre). OpenAI endpoint: `vllm/serve_api.pbs`. The full tables are in [`docs/RESULTS.md`](../docs/RESULTS.md) (sections 4.9 and 6).

| Config (BF16 TP8 unless noted) | Single-stream decode (tok/s) | Prefill (tok/s) | TTFT | Aggregate | Notes |
|---|---:|---:|---:|---|---|
| eager, offline engine | 13.6 to 14.3 | 758 | 80 ms | 1,350 tok/s, 10.6 req/s at 128-way | `vllm/serve_conc_eager.pbs`; a 6k-token prompt prefilled at 5,135 tok/s |
| XPU graph, offline engine | 36.6 to 37.0 | 1,069 to 1,084 | 58 ms | 2,342 to 2,423 tok/s, 18.3 to 18.9 req/s at 128-way | `vllm/serve_conc_graph.pbs`; 512 of 512 requests OK; load 867 s including about 53 s compile and graph capture |
| graph + 16k batch, HTTP | 36.8 (natural text 35.7) | 12,748 at 4k tokens | 105 ms at 128 tokens, 323 ms at 4k | 412 tok/s at c=16 | 16 x 4k burst prefill 17,980 tok/s; repeated 4k prompt 52 ms |
| graph + 16k batch + DFlash x8 (`drafters/laguna-s-2.1-dflash`), HTTP | 122.5 on repetitive text, **75.5 on natural text** (accept 24%, mean accepted length 2.96) | 11,521 at 4k tokens | 94 ms at 128 tokens, 354 ms at 4k | 272 tok/s at c=16 | the drafter cuts engine throughput at 16 concurrent requests by 34% |
| FP8, eager | 2.84 | - | - | 129.5 tok/s | works but about 5x slower than BF16; not recommended (checkpoint deleted after this measurement; `download.sh` shows how to fetch it again) |
| INT4 (w4a16), 3 x TP4, eager, HTTP | 12.1 | - | 99 ms | 480 tok/s at c=16, 1,919 at c=64 per node | passes chat and tool call, leaks `</think>` into content on the JSON-only prompt |

## Triton shadowing (fixed)
If a vLLM job fails with `0 active drivers` or `Cannot find a working triton installation`, a pip-installed triton in `~/.local/aurora/frameworks/*` is shadowing the framework's. `common/env.sh` sets `PYTHONNOUSERSITE=1` to avoid that. Eager and graph recipes both work with the fix; see `vllm/RUN_LAGUNA.md` and `vllm/ROOT_CAUSE_triton_shadowing.md`.

## Setup
`bash laguna-s-2.1/download.sh` (login node, 219 GB), then `qsub -v REPO=$PWD laguna-s-2.1/vllm/serve_conc_graph.pbs`. No overlays needed.

## Not done
- FP8 with the XPU graph failed to construct (`laguna-s-2.1/vllm/fp8_not_recommended.pbs` is the eager variant); the FP8 MoE path is the reason to avoid FP8 on this hardware.
- BF16 at TP4 / data-parallel layouts: the 219 GB weights leave little room at TP4 (55 GB/tile of 64); untested. (The INT4 checkpoint runs as 3 x TP4.)
