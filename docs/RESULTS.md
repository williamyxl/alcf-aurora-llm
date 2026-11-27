# Results: LLM serving on one Aurora node (12 x Intel Max 1550 tiles, 768 GB HBM)

Every number in this repository's results comes from this file or from the per-model README it links. All figures are single runs (no error bars), taken on one node.
Nothing here is an estimate: a dash means the value was not measured. Sections are organised by topic and model, not by when a measurement was taken.

## 1. Setup and definitions

| Item | Value |
|---|---|
| Hardware | 1 node = 6 GPUs x 2 tiles = 12 tiles x 64 GB HBM, 2 sockets; tiles pinned with `ZE_AFFINITY_MASK` |
| vLLM runs | `frameworks/2026.1.0`: vLLM 0.26.1, torch 2.13, triton-xpu 3.7.2, vllm-xpu-kernels 0.1.11.2; one OpenAI-compatible server per engine |
| llama.cpp runs | SYCL builds `gptoss` (master 9d57ce4) and `inkling` (PR 25731 @ 368b24c35), oneAPI 2025.3.1 |
| Layout notation | `N x TPk` = N independent engines (data parallel) of k tiles each; node aggregate is summed over engines |
| Modes | **eager** = `--enforce-eager`, default batching; **graph** = XPU graph (`VLLM_XPU_ENABLE_XPU_GRAPH=1`, no `--enforce-eager`); **16k batch** = `--max-num-batched-tokens 16384`; **drafter** = speculative decoding with a draft model or the model's own MTP head |
| Node HTTP client | `common/vllm/api_bench.sh`: streaming chat completions, about 20-token prompt, 256 output tokens, concurrency per engine c, 2c requests per level; also checks the reasoning split, a JSON-only answer and a tool call |
| Per-engine client | `common/serve/perf_bench.py`: random-word prompts of 128 / 1024 / 4096 / 16384 tokens (unique per request, so no accidental prefix-cache hits), forced full-length decode (`ignore_eos`), 16 simultaneous 4096-token prompts for burst prefill, one repeated 4096-token prompt for the prefix-cache hit |
| Natural-text decode | 8 chat prompts, greedy, 256 tokens; used wherever a drafter is involved, because random text is a worst case for speculation. Accept rate comes from vLLM's `spec_decode` counters |
| Definitions | TTFT = time to first streamed token; ITL = median gap between streamed tokens; prefill tok/s = prompt tokens / TTFT of a single request; decode tok/s = tokens after the first / time between first and last |

## 2. Best configuration per model (decode, TTFT, prefill)

Single-engine measurements with `perf_bench.py` unless a column says otherwise. "Eager" is the plain recipe, "best" is the fastest tested configuration for one request.

| Model | Layout of the engine | Eager decode (tok/s) | Best configuration | Best decode (tok/s) | TTFT at 4k prompt (ms) | Prefill at 4k (tok/s) |
|---|---|---:|---|---:|---:|---:|
| gpt-oss-20b MXFP4 | 1 tile | 61.8 | graph + EAGLE3 drafter (graph alone: 97.8) | 112.9 | 442 (graph: 390) | 9,409 (graph: 10,328) |
| Laguna XS 2.1 | TP2 | 17.4 | graph + 16k batch + DFlash x8 (graph + 16k alone: 44.3) | 116.2 | 266 (graph + 16k: 252) | 15,156 (graph + 16k: 16,287) |
| Nemotron-3-Nano 30B-A3B | TP2 | 18.8 | graph + 16k batch | 58.1 | 273 (default batching, eager: 680) | 14,897 (eager default: 6,081) |
| Gemma 4 31B (dense) | TP2 / TP4 | 13.8 | graph + MTP drafter x5 (TP2); TP4 graph for prefill | 55.3 | 3,334 (TP2) / 1,700 (TP4 graph, 23.9 tok/s) | 1,215 (TP2) / 2,362 (TP4) |
| Laguna S 2.1 BF16 | TP8 | 14.3 | graph + 16k batch + DFlash x8 (graph + 16k alone: 35.7) | 75.5 | 354 (graph + 16k: 323) | 11,521 (graph + 16k: 12,748) |
| Nemotron-3-Super 120B-A12B | TP8 | 12.7 | graph + 16k batch + built-in MTP x3 (graph + 16k alone: 28.4) | 61.7 | 557 (graph + 16k: 508) | 7,422 (graph + 16k: 7,970) |
| Nemotron-3-Ultra 550B INT4 | TP8 | 7.8 | graph + 4k batch + built-in MTP x3 (graph alone: 20.3) | 48.2 | 1,464 (graph: 1,445) | 2,772 (graph: 2,833) |
| Gemma 4 26B-A4B | TP2 | 13.8 (HTTP) | graph + 16k batch (HTTP, node test) | 39.4 (HTTP) | - | - |

Eager decode for Laguna S 2.1 is the offline-engine figure in section 6; for Gemma 26B-A4B only HTTP node figures exist (section 3).

## 3. Node-level HTTP results (all engines of the node together)

Node aggregate = generation tok/s summed over the engines of the node; c = concurrent requests per engine. Rows for the same model differ only in the configuration column. `-` in the checks column means the check was run only for the eager row.

| Model | Layout | Config | Load (s) | 1-stream decode (tok/s) | TTFT p50 at c=1 (ms) | Node aggregate (tok/s) | Checks (chat / JSON-only / tool call) |
|---|---|---|---:|---:|---:|---|---|
| gpt-oss-20b MXFP4 | 12 x TP1 | eager | 220 | 57.1 | 105 | 670 / 7,776 / 21,944 (c = 1 / 16 / 64) | ok / ok / ok |
| gpt-oss-20b MXFP4 | 12 x TP1 | graph + 16k batch | 230 | 96.7 | 59 | 1,136 / 7,507 / 21,280 (c = 1 / 16 / 64) | - |
| Laguna XS 2.1 (33B MoE) | 6 x TP2 | eager | 170 | 14.9 | 109 | 89.3 / 970 / 3,610 (c = 1 / 16 / 64) | ok / ok / ok |
| Laguna XS 2.1 (33B MoE) | 6 x TP2 | graph + 16k batch | 220 | 44.6 | 53 | 265 / 2,280 / 5,950 (c = 1 / 16 / 64) | - |
| Laguna XS 2.1 (33B MoE) | 6 x TP2 | graph + 16k batch + DFlash x8 (45 s engine stagger) | 330 | 61.3 | 78 | 362 / 1,324 / 3,934 (c = 1 / 8 / 32) | - |
| Nemotron-3-Nano 30B-A3B | 6 x TP2 | eager | 440 | 15.7 | 90 | 94.1 / 1,113 / 4,520 (c = 1 / 16 / 64) | ok / ok / ok |
| Nemotron-3-Nano 30B-A3B | 6 x TP2 | graph + 16k batch | 440 | 58.3 | 47 | 347 / 2,323 / 6,316 (c = 1 / 16 / 64) | - |
| Nemotron-3.5-Lightning 30B-A3B | 6 x TP2 | eager | 451 | 16.5 | 87 | 99.0 / 1,372 / 5,473 (c = 1 / 16 / 64) | ok / ok / ok |
| Gemma 4 26B-A4B | 6 x TP2 | eager | 300 | 13.8 | 85 | 82.2 / 508 / 3,563 (c = 1 / 16 / 64) | ok / ok / ok |
| Gemma 4 26B-A4B | 6 x TP2 | graph + 16k batch | 341 | 39.4 | 45 | 236 / 1,866 / 5,446 (c = 1 / 16 / 64) | - |
| Trinity-Mini 26B | 6 x TP2 | eager | 160 | 16.2 | 112 | 96.7 / 1,434 / 5,596 (c = 1 / 16 / 64) | ok / ok / ok |
| Granite 4.2-30b (dense) | 6 x TP2 | eager (no reasoning parser) | 170 | 19.4 | 68 | 116 / 1,656 / 5,752 (c = 1 / 16 / 64) | ok / **fail** (answer inside prose) / see notes |
| Olmo 3.1 32B Think | 6 x TP2 | eager | 170 | 14.8 | 106 | 88.7 / 1,231 / 3,940 (c = 1 / 16 / 64) | ok / ok / **fail** (tool call) |
| Olmo 3.1 32B Instruct | 6 x TP2 | eager | 170 | 14.2 | 144 | 84.8 / 862 / 2,656 (c = 1 / 16 / 64) | ok / ok / ok |
| Granite 4.0-h-small (hybrid Mamba) | 6 x TP2 | eager | 411 | 11.1 | 126 | 66.6 / 669 / 2,470 (c = 1 / 16 / 64) | ok / ok / ok |
| Gemma 4 31B (dense) | 6 x TP2 | eager | 271 | 12.6 | 177 | 75.3 / 542 / 2,810 (c = 1 / 16 / 64) | ok / ok / ok |
| Gemma 4 31B (dense) | 3 x TP4 | graph + 16k batch + MTP drafter x5 | 385 | 53.2 | 119 | 154 / 745 / 657 (c = 1 / 8 / 32) | - |
| Gemma 4 31B QAT w4a16 | 12 x TP1 | eager | 290 | 19.2 | 137 | 228 / 1,418 / 4,293 (c = 1 / 16 / 64) | ok / ok / ok |
| Laguna S 2.1 INT4 | 3 x TP4 | eager | 185 | 12.1 | 99 | 36.3 / 480 / 1,919 (c = 1 / 16 / 64) | ok / **fail** (`</think>` leaked into content) / ok |
| Trinity-Large-Thinking 398B W4A16 | 1 x TP8 | eager | 556 | 9.3 | 125 | 9.3 / 68.6 / 268 (c = 1 / 8 / 32) | ok / ok / **fail** with the `hermes` tool parser (card says `qwen3_coder`; not re-run) |
| Nemotron-3.5-Bolt-74B-A9B | 3 x TP4 | eager, top-k 9 kernel | 535 | 8.2 | 170 | 24.5 / 200 / 809 (c = 1 / 8 / 32) | ok / ok / ok |
| Nemotron-3.5 Super VL 120B-A12B (text use) | 1 x TP8 | eager, top-k 22 kernel | 736 | 9.4 | 143 | 9.4 / 68.9 / 285 (c = 1 / 8 / 32) | ok / ok / ok |
| Nemotron-3-Super 120B-A12B | 1 x TP8 | eager, top-k 22 kernel | 1451 | 12.7 | 2,202 | 10.1 / 59.8 / 241 (c = 1 / 8 / 32) | ok / ok / ok |

Notes on the table:
- Granite 4.2-30b was run without a reasoning parser; its card allows `--reasoning-parser nemotron_v3` and `common/vllm/models.sh` now uses it. The JSON-only check failed because the answer came inside prose.
- Olmo 3.1 32B Think: the first run lost replica 0 to a GPU page fault (`Segmentation fault from GPU`), so the row shows the clean second run in which all six replicas worked. Its tool call returned nothing.
- Laguna S 2.1 INT4 leaked `</think>` into the content on the JSON-only prompt. Trinity-Large returned no tool call with the `hermes` parser; the model card names `qwen3_coder`, which `models.sh` now uses (not re-run).
- Nemotron-3.5-Bolt-74B needs the top-k 9 kernel build (`OVERLAY_KERNELS=9`): its pruned layers route to 9 of 240-496 experts and the stock kernels stop with `RuntimeError: Unsupported TopK value`.
- Gemma 4 31B with the MTP drafter at 3 x TP4: the c=32 level only completed on 1 of 3 engines (the other two died with `TimeoutError: RPC call to sample_tokens timed out`), so 657 tok/s is a one-engine figure. Keep `--max-num-seqs` at 16 or below with this drafter.
- Six Laguna XS DFlash engines started 15 s apart never became healthy; with a 45 s stagger all came up.
- Nemotron-3-Super and Super VL: the eager Super run showed TTFT 2,202 ms for a 20-token prompt because the first request included warm-up; later requests in the same run were 4,360 to 4,794 ms TTFT under 8-32 concurrency.

## 4. Per-engine latency tables

Columns: TTFT at 128 and 4096 prompt tokens, single-request prefill at 4096 tokens, aggregate prefill of 16 simultaneous 4096-token prompts, decode tok/s (natural text where measured, otherwise forced-length decode), inter-token latency, generated tok/s of one engine at 1 and 16 concurrent requests, TTFT of a repeated 4096-token prompt (prefix-cache hit), and for drafters the accept rate and mean accepted length per verify step.

### 4.1 Laguna XS 2.1 (33B MoE, BF16 67 GB), TP2, batching and graph, up to 16k-token prompts
| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | TTFT 16k (ms) | Prefill 16k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text where measured (tok/s) | ITL (ms) | Out tok/s c=1 / c=16 | Repeat-prompt TTFT 4k (ms) | Accept rate / mean accepted length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager, default batching (8192) | 68 | 274 | 14,996 | 1,243 | 13,196 | 15,483 | 17.4 | 57.3 | 17 / 263 | 65 | - |
| XPU graph, default batching | 44 | 304 | 13,474 | 1,344 | 12,171 | 13,570 | 45.2 | 22.1 | 40 / 466 | 50 | - |
| graph, 16384 batched tokens | 44 | 252 | 16,287 | 908 | 18,182 | 22,249 | 44.3 | 22.6 | 40 / 492 | 44 | - |
| graph, 4096 batched tokens | 46 | 231 | 17,640 | 1,062 | 15,425 | 18,039 | 45.5 | 22.0 | 41 / 493 | 49 | - |
| graph, 8192, prefix caching off | 45 | 243 | 16,815 | 1,016 | 16,264 | 19,496 | 44.7 | 22.4 | 40 / 499 | 239 | - |
| eager, 16384 batched tokens | 88 | 249 | 16,361 | 918 | 17,750 | 21,023 | 13.9 | 71.8 | 14 / 212 | 106 | - |

### 4.2 Laguna XS 2.1, tensor-parallel width (16384 batched tokens)
| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text where measured (tok/s) | ITL (ms) | Out tok/s c=1 / c=16 | Repeat-prompt TTFT 4k (ms) | Accept rate / mean accepted length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TP2 eager, 16384 | 75 | 273 | 14,991 | 21,288 | 16.5 | 60.7 | 16 / 250 | 75 | - |
| TP2 graph, 16384 | 67 | 270 | 15,376 | 21,994 | 44.7 | 22.3 | 41 / 502 | 50 | - |
| TP4 eager, 16384 | 71 | 249 | 16,759 | 24,734 | 17.2 | 58.0 | 17 / 258 | 305 | - |
| TP4 graph, 16384 | 66 | 244 | 16,740 | 24,792 | 46.7 | 21.4 | 43 / 569 | 42 | - |

### 4.3 Laguna XS 2.1, speculative decoding (graph, 16k batch)
| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text where measured (tok/s) | ITL (ms) | Out tok/s c=1 / c=16 | Repeat-prompt TTFT 4k (ms) | Accept rate / mean accepted length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| graph, no drafter | 45 | 248 | 16,538 | 22,869 | 44.2 | 21.9 | 40 / 506 | 39 | - |
| graph + DFlash, 4 draft tokens | 75 | 259 | 15,789 | 19,599 | 102.0 | 29.8 | 54 / 376 | 61 | 51% / 3.05 |
| graph + DFlash, 8 draft tokens | 78 | 266 | 15,156 | 20,284 | 116.2 | 30.3 | 46 / 385 | 64 | 30% / 3.39 |
| graph + n-gram, 3 draft tokens | 45 | 246 | 16,591 | 22,655 | 29.7 | 24.9 | 123 / 660 | 46 | 48% / 2.43 |

### 4.4 Laguna XS 2.1, placement on different tile pairs
Same flags on pairs of tiles of both sockets (socket 0 = tiles 0-5, socket 1 = tiles 6-11).
| Tiles | Mode | TTFT 128 (ms) | TTFT 4k (ms) | Decode (tok/s) | Out tok/s c=16 |
|---|---|---:|---:|---:|---:|
| 0-1 | eager | 95.9 | 287 | 15.5 | 227 |
| 4-5 | eager | 79.0 | 347 | 15.2 | 248 |
| 6-7 | eager | 72.0 | 320 | 16.1 | 246 |
| 8-9 | eager | 69.1 | 291 | 16.8 | 254 |
| 2-3 | graph | 43.7 | 310 | 44.6 | 469 |
| 10-11 | graph | 44.6 | 324 | 45.0 | 477 |

### 4.5 Gemma 4 31B (dense, BF16 63 GB)
| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text where measured (tok/s) | ITL (ms) | Out tok/s c=1 / c=16 | Repeat-prompt TTFT 4k (ms) | Accept rate / mean accepted length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TP2 eager | 92 | 2,976 | 1,361 | 1,215 | 13.8 | 70.9 | 13 / 113 | 698 | - |
| TP2 graph | 117 | 3,047 | 1,344 | 1,366 | 16.7 | 59.7 | 15 / 119 | 175 | - |
| TP2 graph + MTP assistant drafter, 2 tokens | 128 | 3,168 | 1,303 | - | 38.9 | 69.8 | 22 / - | 267 | 83% / 2.65 |
| TP2 graph + MTP assistant drafter, 3 tokens | 111 | 3,271 | 1,255 | 1,314 | 46.0 | 72.2 | 22 / 140 | 431 | 75% / 3.25 |
| TP2 graph + MTP assistant drafter, 5 tokens | 208 | 3,334 | 1,215 | 1,246 | 55.3 | 77.3 | 27 / 117 | 432 | 62% / 4.12 |
| TP2 graph + EAGLE3 (RedHatAI), 3 tokens | 105 | 3,054 | 1,331 | 1,364 | 39.0 | 71.0 | 17 / 103 | 273 | 56% / 2.68 |
| TP2 graph + n-gram, 4 tokens | 95 | 2,917 | 1,399 | 1,408 | 13.6 | 66.7 | 37 / 229 | 184 | 32% / 2.28 |
| TP4 graph | 108 | 1,700 | 2,362 | 1,996 | 23.9 | 41.2 | 21 / 194 | 141 | - |

### 4.6 gpt-oss-20b MXFP4 (13 GB), one tile per engine
| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text where measured (tok/s) | ITL (ms) | Out tok/s c=1 / c=16 | Repeat-prompt TTFT 4k (ms) | Accept rate / mean accepted length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 39 | 395 | 10,284 | 9,820 | 61.8 | 16.4 | 59 / 676 | 42 | - |
| graph | 32 | 390 | 10,328 | 9,940 | 97.8 | 10.4 | 90 / 699 | 34 | - |
| graph, 16384 batched tokens | 31 | 400 | 10,068 | 10,920 | 96.1 | 10.5 | 89 / 700 | 37 | - |
| graph, 32768 batched tokens | 32 | 381 | 10,842 | 11,023 | 96.2 | 10.5 | 88 / 688 | 34 | - |
| graph + EAGLE3 drafter, 3 tokens | 51 | 442 | 9,409 | 10,614 | 112.9 | 17.0 | 106 / 456 | 66 | 47% / 2.42 |

### 4.7 Nemotron-3-Nano 30B-A3B (hybrid Mamba2 + MoE, BF16 59 GB), TP2
| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text where measured (tok/s) | ITL (ms) | Out tok/s c=1 / c=16 | Repeat-prompt TTFT 4k (ms) | Accept rate / mean accepted length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager, default batching | 77 | 680 | 6,081 | 14,942 | 18.8 | 52.7 | 19 / 252 | 344 | - |
| eager, 16384 batched tokens | 76 | 336 | 12,307 | 21,039 | 19.4 | 51.6 | 19 / 273 | 226 | - |
| graph, 16384 batched tokens | 71 | 273 | 14,897 | 23,383 | 58.1 | 16.4 | 53 / 478 | 205 | - |

### 4.8 Nemotron-3-Super 120B-A12B (BF16 247 GB), TP8
| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text where measured (tok/s) | ITL (ms) | Out tok/s c=1 / c=16 | Repeat-prompt TTFT 4k (ms) | Accept rate / mean accepted length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| graph, 16384 batched tokens | 176 | 508 | 7,970 | 11,171 | 28.4 | 34.5 | 27 / 296 | 409 | - |
| graph + built-in MTP head, 3 tokens | 122 | 557 | 7,422 | 10,526 | 61.7 | 45.3 | 55 / 282 | 481 | 67% / 3.02 |

### 4.9 Laguna S 2.1 (BF16 219 GB), TP8
| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text where measured (tok/s) | ITL (ms) | Out tok/s c=1 / c=16 | Repeat-prompt TTFT 4k (ms) | Accept rate / mean accepted length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| graph, 16384 batched tokens | 105 | 323 | 12,748 | 17,980 | 35.7 | 27.1 | 33 / 412 | 52 | - |
| graph + DFlash (Poolside S drafter), 8 tokens | 94 | 354 | 11,521 | 15,938 | 75.5 | 37.0 | 50 / 272 | 113 | 24% / 2.96 |

### 4.10 Nemotron-3-Ultra 550B INT4 (w4a16, 273 GB), TP8, top-k 22 kernel
`--max-num-batched-tokens 4096 --max-num-seqs 8`, ctx 16384, 4 GiB KV per tile. A first attempt with 16384 batched tokens and 16 sequences died in the Mamba2 SSD Triton warmup with `UR_RESULT_ERROR_OUT_OF_RESOURCES`; this model needs the smaller limits. Engine ready after 663 s (graph) and 613 s (MTP head). The eager figure is the 7.8 tok/s of section 6.
| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text where measured (tok/s) | ITL (ms) | Out tok/s c=1 / c=16 | Repeat-prompt TTFT 4k (ms) | Accept rate / mean accepted length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| graph, 4096 batched tokens, 8 sequences | 200 | 1,445 | 2,833 | 3,035 | 20.3 | 48.6 | 19 / 106 | 1,370 | - |
| graph + built-in MTP head, 3 tokens | 244 | 1,464 | 2,772 | 3,002 | 48.2 | 64.7 | 46 / 184 | 1,427 | 76% / 3.29 |

## 5. What each knob does (from the tables above)

| Knob | Measured effect | Use it when |
|---|---|---|
| XPU graph (`VLLM_XPU_ENABLE_XPU_GRAPH=1`, no `--enforce-eager`) | Decode: Laguna XS 17.4 to 45.2 tok/s (2.6x), Nemotron-3-Nano 18.8 to 58.1 (3.1x), Laguna S 14.3 to 36.8 (2.6x), Nemotron-3-Super 12.7 to 28.4 (2.2x), Nemotron-3-Ultra 7.8 to 20.3 (2.6x), gpt-oss-20b 61.8 to 97.8 (1.6x), gpt-oss-120b 26.3 to 60.0 (2.3x), Gemma 31B only 13.8 to 16.7 (1.2x). Prefill unchanged | Always for MoE and hybrid models; for dense models decode is bandwidth-bound and gains little. It does not fit the 96-layer Nemotron-4-340B (30-minute initialisation timeout) |
| `--max-num-batched-tokens 16384` (default 8192) | Laguna XS 16k-token TTFT 1,344 to 908 ms, prefill 12,171 to 18,182 tok/s (+49%), burst +64%; Nemotron-3-Nano 4k prefill 6,081 to 12,307 tok/s (2.0x, TTFT 680 to 336 ms); gpt-oss-20b no change (a 4k prompt fits one chunk) | Whenever prompts exceed about 4k tokens. 4096 gives an intermediate gain, never better than 16384 |
| TP2 to TP4 | MoE (Laguna XS, graph): prefill +9%, burst +13%, decode +4%, c=16 +13% for twice the tiles. Dense Gemma 31B: prefill 1,344 to 2,362 tok/s (1.8x), 4k TTFT 3,047 to 1,700 ms, decode 16.7 to 23.9 tok/s | Dense models where TTFT matters; for MoE use two TP2 engines instead |
| MTP assistant drafter (Gemma 4) | Natural-text decode 16.7 to 38.9 / 46.0 / 55.3 tok/s at 2 / 3 / 5 draft tokens (2.3x / 2.8x / 3.3x), accept rate 83% / 75% / 62%; TTFT of the 8 chat prompts 84 ms (graph alone) to 187 / 209 / 245 ms at 2 / 3 / 5 draft tokens | Dense models on latency-first engines |
| DFlash drafter (Laguna) | Natural-text decode XS 44.2 to 102.0 / 116.2 tok/s (4 / 8 tokens), S 35.7 to 75.5 tok/s; engine throughput at 16 concurrent drops 26% (XS), 34% (S) | MoE engines serving few concurrent users |
| Built-in MTP head (Nemotron-3-Super, Ultra) | Super 28.4 to 61.7 tok/s (2.2x over graph, 4.9x over eager), accept 67%, c=16 throughput 296 to 282; Ultra 20.3 to 48.2 tok/s (2.4x over graph, 6.2x over eager), accept 76%, c=16 throughput 106 to 184; 4k-prompt TTFT Super 508 to 557 ms, Ultra 1,445 to 1,464 ms | Always for Super and Ultra |
| EAGLE3 drafter | Gemma 31B 16.7 to 39.0 tok/s; gpt-oss-20b 97.8 to 112.9 (+15%) with c=16 throughput 699 to 456 | Optional |
| n-gram speculation | Natural text: slower than no drafter (Laguna XS 29.7 vs 44.2, Gemma 31B 13.6 vs 16.7); the large figures on random prompts come from the model repeating itself | Do not use |
| Tile placement | Spread between tile pairs 2% (graph) to 8% (eager) | Not a lever |
| Prefix caching | Repeated 4k prompt: Laguna XS 235-290 ms to 44-65 ms; none on Mamba hybrids (Nemotron-3-Nano 205-344 ms either way) | Keep on |
| Per-process thread caps | Required when several engines share a node: the job cgroup allows 8192 tasks and PBS sets `OMP_NUM_THREADS=208`; export `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=8` | Always with more than one engine |
| Engine start stagger | 45 s between DFlash engines; 15 s is enough without drafters | Many-engine layouts |
| Data-parallel layout | gpt-oss-120b MXFP4: 6 x TP2 11,860 tok/s vs 3 x TP4 6,849 tok/s (+73%). Laguna XS: 2 x TP2 beats 1 x TP4 | Any model that fits on 2 tiles |
| FP8 on this GPU | Laguna S FP8 is about 5x slower than BF16; Nemotron-4 FP8 output is garbage | Avoid; use MXFP4 (gpt-oss only), BF16 or INT4 weight-only |

Where speculative decoding does not work on this stack: DFlash (7 tokens) on Gemma 31B decoded at about 0.1 tok/s; DSpark (8 tokens) failed at start with `UR_RESULT_ERROR_OUT_OF_RESOURCES`.

## 6. Large models and other engines (vLLM and llama.cpp)

These runs used the offline engine or `llama-server`, not the HTTP clients of section 1, so TTFT and prefill are not directly comparable with sections 3 and 4.

| Model | Engine, layout | Mode | Decode, single (tok/s) | Prefill (tok/s) | TTFT (ms) | Aggregate at concurrency |
|---|---|---|---:|---:|---:|---|
| gpt-oss-120b MXFP4 | vLLM 0.26.1, 1 x TP4 | eager | 26.3 | 1,977 | 44 | - |
| gpt-oss-120b MXFP4 | vLLM 0.26.1, 1 x TP4 | graph | 60.0 | 2,887 | 30 | - |
| gpt-oss-120b MXFP4 | vLLM 0.26.1, 3 x TP4 | eager | - | - | - | 6,849 tok/s, 53.5 req/s (128-way per engine) |
| gpt-oss-120b MXFP4 | vLLM 0.26.1, 6 x TP2 | eager | - | - | - | **11,860 tok/s**, 92.7 req/s (128-way per engine) |
| gpt-oss-120b BF16 | vLLM 0.26.1, 1 x TP8 | eager | 24.5 | 1,825 | - | 2,459 tok/s, 19.2 req/s |
| gpt-oss-120b MXFP4 | vLLM 0.15 (frameworks 2025.3.1), TP4 engines | eager | 31.9 | - | - | 4,565 tok/s, 35.7 req/s (3 x TP4) |
| gpt-oss-120b MXFP4 | llama.cpp, 1 tile, MoE on CPU, HBM bind | - | 42.4 | 48.6 | - | 194 tok/s (2-tile batched, 64 seq) |
| gpt-oss-120b MXFP4 | llama.cpp, 2 tiles pure GPU | - | about 30 | - | - | - |
| Laguna S 2.1 BF16 | vLLM 0.26.1, 1 x TP8 | eager | 13.6 to 14.3 | 758 | 80 | 1,352 tok/s, 10.6 req/s (128-way) |
| Laguna S 2.1 BF16 | vLLM 0.26.1, 1 x TP8 | graph | 36.6 to 37.0 | 1,069 | 58 | 2,342 to 2,423 tok/s, 18.3 to 18.9 req/s (128-way) |
| Laguna S 2.1 FP8 | vLLM 0.26.1, 1 x TP8 | eager | 2.84 | - | - | 129.5 tok/s |
| Nemotron-3-Ultra 550B INT4 w4a16 | vLLM 0.26.1, 1 x TP8, top-k 22 kernel | eager | 7.8 | 194 | 185 | 115 tok/s (16-way, `--max-num-seqs 16`, ctx 2048) |
| Nemotron-3-Ultra 550B INT4 w4a16 | vLLM 0.26.1, 1 x TP8, top-k 22 kernel | graph, 4096 batch, 8 seqs | 20.4 | 2,833 | 200 (128 tok) | 106 tok/s at c=16 |
| Nemotron-3-Ultra 550B INT4 w4a16 | vLLM 0.26.1, 1 x TP8, top-k 22 kernel | graph + built-in MTP head x3 | 53.9 (natural text 48.2) | 2,772 | 244 (128 tok) | 184 tok/s at c=16 |
| Nemotron-3-Ultra UD-IQ2_M | llama.cpp, 1 tile, experts on CPU | - | 7.1 | 11.9 | 2,670 | 6.2 / 6.9 / 7.4 tok/s at c = 1 / 8 / 16 |
| Nemotron-3-Ultra UD-IQ2_M | llama.cpp, 3 x 4 tiles | - | - | - | - | 12.9 / 13.9 / 15.7 tok/s at c = 1 / 4 / 8 per instance (0.102 / 0.128 / 0.132 req/s) |
| Nemotron-4-340B i1-Q4_K_M | llama.cpp, 1 server on 6 tiles | - | 2.3 to 2.4 | 11.0 | 2,375 to 2,390 | 2.3 tok/s at c = 1..8 (requests serialise) |
| Nemotron-4-340B i1-Q4_K_M | llama.cpp, 2 x 6 tiles | - | - | - | - | 4.4 / 6.0 / 6.6 tok/s at c = 1 / 4 / 8 |
| Nemotron-4-340B i1-Q4_K_M | llama.cpp, 3 x 4 tiles | - | - | - | - | 9.9 tok/s |
| Nemotron-4-340B FP8-Dynamic | vLLM 0.26.1, 1 x TP8 | eager | 10.0 | 167 | - | 381 tok/s at 64-way, **output is garbage (not usable)** |
| opt-125m fp16 (control) | vLLM 0.26.1, 1 tile | eager | 160 | - | - | 16,508 tok/s, 129 req/s |
| Inkling UD-IQ1_S (~975B) | llama.cpp, 12 tiles pure GPU | - | 6.57 (12 tiles); 6.73 (10 tiles) | 6.19 (12 tiles); 8.70 (10 tiles) | 2,300 (10 tiles) | 15.3 tok/s at 64 sequences, 17.1 at 128 (12 tiles) |

Support matrix for the installed vLLM (0.26.1) by checkpoint: gpt-oss-120b MXFP4 and BF16 run; opt-125m runs; Laguna S BF16, FP8 (slow) and INT4 run; Nemotron-4-340B FP8 runs with garbage output; Nemotron-3-Ultra INT4 runs with the top-k 22 kernel; Nemotron GGUF, Inkling GGUF and the other GGUF checkpoints are not loadable (vLLM has no GGUF loader here); Beam and Muse Spark do not run. vLLM 0.26.1 registers `InklingForConditionalGeneration`, `NemotronHForCausalLM` and `LagunaForCausalLM`, and its XPU MoE path advertises `RELU2_NO_MUL`, the kernel gap that blocked Nemotron on the older vLLM 0.15. `VLLM_XPU_FUSED_MOE_USE_REF` is needed on `frameworks/2025.3.1` but not on 2026.1.0. The gpt-oss BF16 single-stream run degenerated into repetition under greedy decoding with `ignore_eos` while its concurrency run was clean, so treat BF16 single-stream quality there as unchecked.

## 7. Models that do not run, and why

| Model | Result | Cause |
|---|---|---|
| Beam 1.0 501B-A23B | not servable | vLLM module does not know `model_type: beam`; a transformers 5.23 overlay fixes that but a fourth no-RoPE site in the attention path still fails; BF16 934 GB does not fit 768 GB HBM; newer llama.cpp and vLLM have the architecture, the local builds do not |
| Muse Spark Open 816B-A42B | not servable | unknown `model_type: muse_spark`; a 4-layer dummy build runs out of XPU memory; BF16 1.5 TB needs about three nodes; FP4 variants need a native FP4 path the GPU does not have |
| Inkling (vLLM) | not servable | only GGUF weights are local and vLLM has no GGUF loader; vLLM's Inkling model code targets NVIDIA only |
| Nemotron-4-340B BF16 | not tested | about 1 TB, does not fit one node |
| Nemotron-4-340B FP8 | runs, output invalid | FP8 MoE kernels return wrong text on this GPU |
| DFlash / DSpark drafters for Gemma 4 31B | do not work | see section 5 |

## 8. Failures that have a fix, in one place

| Symptom | Cause | Fix |
|---|---|---|
| `0 active drivers`, `Cannot find a working triton installation`, `No module named 'triton.backends.intel'` | a pip-installed `triton` in the user site shadows the framework's `triton_xpu` | `PYTHONNOUSERSITE=1`, unset `PYTHONUSERBASE` (set in `common/env.sh` `vllm_env`) |
| `libpti_view.so.0: cannot open shared object file` | frameworks module not loaded | call `vllm_env` first |
| `can't start new thread`, Rust `global thread pool has not been initialized`, with several engines | job cgroup limit of 8192 tasks and `OMP_NUM_THREADS=208` | thread caps of 8 (section 5) |
| `RuntimeError: Unsupported TopK value` | stock `_moe_C` has no top-k 22 or 9 | `OVERLAY_KERNELS=1` (22) or `=9` (9 and 22); do not name a shell variable `OVERLAY` |
| `ValueError: ... KV cache is needed, which is larger than the available KV cache memory` | too little KV memory for the context | raise `KVGIB` or lower `--max-model-len`; a drafter needs about 1 GiB more |
| `UR_RESULT_ERROR_OUT_OF_RESOURCES` in a Mamba hybrid warmup | large batch or sequence count | `--max-num-batched-tokens 4096 --max-num-seqs 8` on Nemotron-3-Ultra (16384 / 16 fails) |
| Answers contain the reasoning text | no reasoning parser | pass the model's parser (`nemotron_v3`, `gemma4`, `poolside_v1`, `deepseek_r1`, ...) |
| A load balancer in front of the engines hangs keep-alive clients | `common/serve/lb.py` kept backend sockets open | fixed: it now sends `Connection: close` in both directions |
| `qsub: would exceed queue generic's per-user limit` | per-user limit on queued jobs across queues | `common/vllm/submit_when_free.sh` retries |

## 9. Reproducing the numbers

```bash
# weights (login node)
bash common/tools/download_us_models.sh A ; bash common/tools/download_us_models.sh B ; bash common/tools/download_drafters.sh
# node-level HTTP results (section 3); keys are in common/vllm/models.sh, TUNED=1 adds graph + 16k batch
qsub -N api -v REPO=$PWD,MODELS_LIST=laguna-xs-2.1+nemotron-3-nano,TUNED=1 common/vllm/jobs/batch.pbs
# per-engine variant sweeps (section 4); variant files are in common/vllm/sweeps/
qsub -N sw -v REPO=$PWD,KEY=laguna-xs-2.1,VARIANTS=common/vllm/sweeps/laguna_xs_a.txt,KVGIB_OVERRIDE=10,MML=32768 common/vllm/jobs/perf_sweep.pbs
# several TP8 variants in one job
qsub -N ch -l walltime=03:00:00 -v REPO=$PWD,KEY=laguna-s-2.1,VLIST=common/vllm/sweeps/lagunas_graph.txt+common/vllm/sweeps/lagunas_dflash.txt,KVGIB_OVERRIDE=12,TAGP=sw_lagunas,BENCH_ARGS=--natural+--quick common/vllm/jobs/perf_chain.pbs
```
Raw output of a run goes to `logs/` (not tracked): `PERF_JSON=` lines from `perf_bench.py`, `API_JSON=` and `CHECK_JSON=` lines from `api_bench.sh`. Per-model details and recipes: the README in each model folder. Versions, add-on kernels and hardware facts: `docs/ENGINES.md`.
