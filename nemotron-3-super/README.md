# Nemotron-3-Super-120B-A12B (NVIDIA, text-only hybrid Mamba2 + MoE)

`NemotronHForCausalLM`, 88 layers (40 Mamba, 40 MoE, 8 attention), 512 experts top-22, 12B active, BF16 247 GB, native context 262144. Same code path as Nemotron-3-Ultra with 4.5x fewer active parameters, so it is the Nemotron to use when speed matters. All numbers below are on one node, vLLM 0.26.1, one engine on 8 tiles (TP8), BF16, ctx 32768; the complete tables are in [`docs/RESULTS.md`](../docs/RESULTS.md) (sections 3, 4.8).

## Recommended recipe
XPU graph, `--max-num-batched-tokens 16384`, the checkpoint's own MTP head as drafter, `OVERLAY_KERNELS=1` (top-k 22 kernel):
```
--trust-remote-code --max-num-seqs 32 --max-num-batched-tokens 16384 --reasoning-parser nemotron_v3 \
--enable-auto-tool-choice --tool-call-parser qwen3_coder \
--speculative-config '{"method":"nemotron_h_mtp","num_speculative_tokens":3}'      # VLLM_XPU_ENABLE_XPU_GRAPH=1, no --enforce-eager
```
Setup: `bash nemotron-3-super/download.sh` (login node). HTTP check: `qsub -v REPO=$PWD nemotron-3-super/vllm/api_bench_tp8.pbs` (eager). Tuned variants: `common/vllm/sweeps/n3super_graph_b16k.txt`, `n3super_graph_mtp.txt` with `common/vllm/jobs/perf_sweep.pbs` (`KEY=nemotron-3-super`). Load takes 9 to 25 minutes (247 GB off Lustre; shorter when the files are in the page cache), so use a `capacity` job for anything long.

## Settings versus the model card
| Card says | Used here | Why |
|---|---|---|
| `--reasoning-parser nemotron_v3` | yes | reasoning arrives in `reasoning_content`; without it the thinking text lands in the answer; the parser leaves leading newlines in `content`, strip them |
| `--tool-call-parser qwen3_coder`, `--enable-auto-tool-choice` | yes | |
| temperature 1.0, top_p 0.95 | yes | card: valid for all tasks and backends |
| `--kv-cache-dtype fp8`, `--mamba-backend flashinfer`, `--enable-expert-parallel`, cudagraph size flags | no | CUDA-only or untested on this GPU; FP8 is slow or wrong here |
| MTP speculation | yes, as `nemotron_h_mtp`, 3 tokens | works with the XPU graph |
| `--mamba-ssm-cache-dtype float32` | default | vLLM already reads float32 from `config.json` |

## Measured
HTTP checks (eager): chat answer in `content` with reasoning in `reasoning_content`, JSON-only reply correct with no `<think>` leaked, tool call returned. Load 1,451 s (eager run).

| Configuration | Decode, natural text (tok/s) | ITL (ms) | TTFT 128 / 4k tokens (ms) | Prefill 4k (tok/s) | 16 x 4k burst (tok/s) | Out tok/s at c = 1 / 16 |
|---|---:|---:|---|---:|---:|---|
| eager, default batching (node HTTP test) | 12.7 | - | 2,202 (first request, includes warm-up) | - | - | 10.1 at c=1; 59.8 at c=8; 240.6 at c=32 |
| graph + 16k batch | 28.4 | 34.5 | 176 / 508 | 7,970 | 11,171 | 27 / 296 |
| graph + 16k batch + MTP head x3 | **61.7** (accept 67%, mean accepted length 3.02) | 45.3 | 122 / 557 | 7,422 | 10,526 | 55 / 282 |

Per-request speed barely drops up to 32 concurrent requests in the eager run, so aggregate scales almost linearly (10.1 / 59.8 / 240.6 tok/s at c = 1 / 8 / 32). The graph gives 2.2x decode; the built-in MTP head adds another 2.2x with no loss of throughput at c=16 (296 vs 282) because the head is a single extra layer. For comparison Nemotron-3-Ultra INT4 (55B active) does 7.8 tok/s single and 115 tok/s at 16-way in eager mode.

## Multi-turn traffic
Prefix caching is off by default for the Nemotron hybrid models on this stack. Add `--enable-prefix-caching` for multi-turn or shared-prompt traffic: on Nemotron-3-Nano it cut later-turn TTFT from 4,660 to 1,604 ms and doubled throughput (63.8% hit rate; `docs/RESULTS.md` section 4.11). The same flag is expected to work on Super (same architecture) but has not been measured on it. With several engines, route conversations with `common/serve/lb.py --policy sticky`.
