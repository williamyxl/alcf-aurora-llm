# Nemotron-3-Ultra-550B-A55B (hybrid Mamba2 + MoE, 512 experts top-22)

Runs on both engines, but neither is fast. Pick by goal.

| Engine | Recipe | Result |
|---|---|---|
| vLLM, INT4 w4a16 (RedHatAI) | `vllm/serve_int4_patched.pbs` (needs `OVERLAY_KERNELS=1`) | **7.8 tok/s** single, **115 tok/s at 16-way**, quality OK |
| llama.cpp, UD-IQ2_M, 1 tile (experts on CPU) | `llamacpp/single_tile_moecpu.pbs` | 7.1 tok/s decode, TTFT 2.7 s; aggregate flat ~6-7 tok/s c=1..32 |
| llama.cpp, 3 x 4 tiles full-XPU | `llamacpp/dp3_fullxpu.pbs` | 12.9 / 13.9 / **15.7 tok/s** at c=1/4/8 |

## Serve it like the model card
The `serve_int4_patched.pbs` offline benchmark uses no reasoning parser, so for chat or agent clients the thinking text lands in the answer. Add to `vllm serve`: `--trust-remote-code --reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder`, and sample at temperature 1.0, top_p 0.95 (card). Do not copy the card's CUDA-only flags (`--kv-cache-dtype fp8`, `--mamba-backend flashinfer`, `--enable-expert-parallel`).

## vLLM: why the patched kernel
Ultra routes each token to 22 of 512 experts. Stock `vllm_xpu_kernels` (0.1.11.x) only has top-k dispatch for {1,2,3,4,6,7,8,10} and raises `RuntimeError: Unsupported TopK value`. `common/vllm/kernels/topk22.patch` adds 22 in two tables; `common/vllm/setup_overlay.sh kernels` rebuilds `_moe_C` (about ten minutes, compute node) and `OVERLAY_KERNELS=1` loads it. With it the model loads (INT4, hybrid Mamba2 + MoE) and generates correctly.
Pitfall: never name a shell variable `OVERLAY` (it is the overlay directory in `common/env.sh`); `OVERLAY=1` makes the kernel path `1/kernels` and the engine dies with `Unsupported TopK value`.

Limits found: the offline recipe uses `--max-num-seqs 16 --max-model-len 2048`; a larger batch ran out of XPU resources (`UR_RESULT_ERROR_OUT_OF_RESOURCES`) on one node. HTTP serving works with `--max-num-seqs 8 --max-model-len 32768` and a 4 GiB KV cache per tile. Weight loading takes 28 to 52 minutes for 273 GB, so use a `capacity` job. Eager only so far; the top-k 22 path is verified, not tuned.

## Graph and MTP head
XPU graph with `--max-num-batched-tokens 4096 --max-num-seqs 8` (ctx 16384, 4 GiB KV per tile, `OVERLAY_KERNELS=1`) and the checkpoint's built-in MTP head (`--speculative-config '{"method":"nemotron_h_mtp","num_speculative_tokens":3}'`). With 16384 batched tokens and 16 sequences the Mamba2 SSD warmup fails with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, so keep the smaller limits. Sweep files: `common/vllm/sweeps/ultra_graph.txt`, `ultra_mtp.txt`; run with `common/vllm/jobs/perf_chain.pbs` (`KEY=nemotron-3-ultra-int4`).

| Configuration | Decode (tok/s) | ITL (ms) | TTFT 128 / 4k tokens (ms) | Prefill 4k (tok/s) | Out tok/s c=1 / c=16 |
|---|---:|---:|---|---:|---|
| eager (vLLM offline recipe) | 7.8 | - | 185 | 194 | - / 115 (16-way) |
| graph | 20.3 (natural text) | 48.6 | 200 / 1,445 | 2,833 | 19 / 106 |
| graph + MTP head x3 | **48.2** (natural text; accept 76%, mean accepted length 3.29) | 64.7 | 244 / 1,464 | 2,772 | 46 / 184 |

The graph gives 2.6x decode and the MTP head another 2.4x (6.2x over eager); the MTP head also raises the c=16 throughput from 106 to 184 tok/s. Engines were ready after 613 to 663 s. Full tables: [`docs/RESULTS.md`](../docs/RESULTS.md) section 4.10.

## Setup
```
bash nemotron-3-ultra/download_hf_w4a16.sh          # vLLM INT4, 273 GB
bash nemotron-3-ultra/download_gguf.sh               # llama.cpp, QUANT=UD-IQ2_M default
qsub -v REPO=$PWD common/vllm/setup_overlay.pbs      # builds the top-k=22 kernel once
```
llama.cpp details and the CPU-bound explanation: `llamacpp/MEASUREMENTS.md`, `llamacpp/FINDINGS.md`.
