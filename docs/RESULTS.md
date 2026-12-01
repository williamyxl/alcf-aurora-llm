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
| Session client | `common/serve/session_bench.py`: N concurrent sessions, each a unique system prompt (3000 tokens, or a mix of 256 / 2048 / 8192 tokens with 70% / 20% / 10% of sessions) plus follow-up turns that resend the whole conversation; reports TTFT per turn and per length class. Routing runs go through `common/serve/lb.py` (round-robin, prefix-sticky or length-aware) with the engines' prefix caches reset between policies (`/reset_prefix_cache`, needs `VLLM_SERVER_DEV_MODE=1`) and different prompt text per policy |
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

### 4.6b gpt-oss-120b MXFP4 (65 GB), TP2 per engine
One engine per tile pair, run side by side on one node; `--max-num-seqs 64` unless noted; ctx 16384; 8 natural-text prompts for the decode column. A dash means that length was not measured for that variant (16k prompts only ran for the 16384-token variants).

| Variant | TTFT 128 tok (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | TTFT 16k (ms) | Prefill 16k (tok/s) | 16 x 4k burst prefill (tok/s) | Decode, natural text (tok/s) | ITL (ms) | Out tok/s at c = 1 / 4 / 16 / 64 | Repeat-prompt TTFT 4k (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| eager, 8192 batched tokens (previous default) | 57 | 410 | 9,998 | - | - | 9,225 | 21.8 | 43.9 | 21 / 82 / 300 / 848 | 60 |
| graph, 8192 batched tokens | 53 | 496 | 8,425 | - | - | 8,677 | 52.1 | 18.3 | 47 / 168 / 415 / 809 | 33 |
| graph, 16384 batched tokens (new default) | 53 | 393 | 10,313 | 1,622 | 9,957 | 11,175 | 52.4 | 18.2 | 47 / 174 / 445 / 906 | 40 |
| graph, 16384, max-num-seqs 128 | 50 | 397 | 10,305 | 1,641 | 9,905 | 11,356 | 51.2 | 18.7 | 46 / 162 / 440 / 885 | 44 |
| graph, 32768 batched tokens | 52 | 390 | 10,538 | - | - | 11,775 | 50.6 | 18.9 | 46 / 162 / 447 / 895 | 42 |

Findings: the XPU graph gives 2.4x single-stream decode (natural text 21.8 to 52.4 tok/s; forced-length decode 22.8 to 54.9 tok/s; ITL 44 to 18 ms) and 2.1x to 2.2x at c = 1 to 4 per engine, 1.5x at c = 16, and only 1.07x at c = 64 where the batch is full; 16384 batched tokens adds about 21% to burst prefill (9.2k to 11.2k tok/s) and removes the graph-only prefill regression at 4k (496 to 393 ms); 32768 batched tokens and `--max-num-seqs 128` change nothing measurable. The six-engine node aggregate at high concurrency was measured earlier in eager mode (section 6, 11,860 tok/s at 128-way per engine); this table is the per-engine evidence for making graph + 16k the serving default.

### 4.7 Nemotron-3-Nano 30B-A3B (hybrid Mamba2 + MoE, BF16 59 GB), TP2
Prefix caching is **off by default** for this model on this stack (`enable_prefix_caching=False`), so the "Repeat-prompt TTFT" column below is a no-cache figure; section 4.11 measures it with caching on.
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

### 4.11 Session routing, prefix caching and KV offload: baseline versus technique
Workload (`common/serve/session_bench.py`): concurrent sessions, each with a unique system prompt and follow-up turns that resend the whole conversation; turn 0 is a cold prefill, turns 1+ can hit a prefix cache. Every row is one run; each baseline and each technique was run **twice** on the same engines. "Same prompts" rows use identical session text for both policies (caches reset in between, `SAME_PROMPTS=1`); "fresh prompts" rows (an earlier protocol) used different text per policy. Compare policies within a table.

**Summary: does the technique help?** Ratios use the mean of the two matched runs; baseline / technique.

| Model and layout | Technique (vs baseline) | Later-turn TTFT p50 | Later-turn TTFT p95 | Wall time | Out tok/s | Verdict |
|---|---|---|---|---|---|---|
| Laguna XS 2.1, 6 x TP2, 48 sessions x 4 turns, 3k-token prompts | prefix-sticky routing (vs round-robin) | 342 to 167 ms (**2.0x**) | 422 to 415 ms (none) | 14.4 to 13.3 s (1.08x) | 414 to 448 (+8%) | helps median latency; tail and throughput nearly unchanged |
| Gemma 4 31B, 6 x TP2, 36 mixed-length sessions x 3 turns | prefix-sticky routing | 694 to 817 ms (none; run-to-run range 592 to 796 vs 788 to 846) | 18,876 to 1,617 ms (**11.7x**) | 75.5 to 46.0 s (**1.64x**) | 45.0 to 76.1 (**+69%**) | helps tail latency and throughput, not the median |
| Gemma 4 31B, 2 x TP4 + 2 x TP2, same sessions | length-aware pools + sticky inside pools (vs round-robin) | 1,888 to 632 ms (**3.0x**) | 18,391 to 1,166 ms (**15.8x**) | 76.3 to 34.1 s (**2.2x**) | 45.3 to 99.6 (**+120%**) | large win; short-session p95 22,075 to 853 ms (26x) |
| Nemotron-3-Nano, 1 x TP2, 48 sessions x 4 turns, 3k-token prompts | `--enable-prefix-caching` (vs default, no cache) | 4,660 to 1,604 ms (**2.9x**) | 5,369 to 3,146 ms (1.7x) | 43.7 to 21.5 s (**2.0x**) | 70.2 to 142.7 (**+103%**) | large win (64% cache hit rate) |
| Nemotron-3-Nano, same, cache fits in GPU | + CPU KV offload (vs prefix cache alone) | 1,604 to 1,582 ms (none) | 3,146 to 3,164 ms (none) | 21.5 to 22.0 s (none) | 142.7 to 139.8 (none) | no gain when nothing is evicted (cost: turn 0 +0.2 s) |
| Nemotron-3-Nano, GPU KV cache only 65k tokens, 48 sessions | + CPU KV offload 128 GiB (vs prefix cache alone) | 7,734 to 4,010 ms (**1.9x**) | 8,113 to 6,129 ms (1.3x) | 47.8 to 29.7 s (**1.6x**) | 64.2 to 103.3 (+61%) | wins only when the GPU cache is too small |

**Laguna XS 2.1, 6 x TP2** (graph, 16k batch, 3,000-token system prompt, 5.2k to 5.7k tokens per request)
| Run, policy | Turn 0 TTFT p50 (ms) | Later turns TTFT p50 / p95 (ms) | Wall (s) | Out tok/s | Requests per engine |
|---|---:|---:|---:|---:|---:|
| 48 sessions, same prompts: round-robin, run 1 | 339 | 341 / 436 | 14.4 | 409.0 | 33, 33, 32, 32, 32, 32 |
| 48 sessions, same prompts: round-robin, run 2 | 331 | 342 / 408 | 14.3 | 418.5 | 33, 33, 32, 32, 32, 32 |
| 48 sessions, same prompts: prefix-sticky, run 1 | 340 | 168 / 411 | 12.9 | 458.9 | 37, 63, 14, 24, 28, 28 |
| 48 sessions, same prompts: prefix-sticky, run 2 | 337 | 166 / 418 | 13.6 | 436.4 | 37, 62, 15, 24, 28, 28 |
| 24 sessions, fresh prompts per policy: round-robin, run 1 | 350 | 331 / 369 | 9.5 | 301.9 | 17, 17, 16, 16, 16, 16 |
| 24 sessions, fresh prompts per policy: round-robin, run 2 | 323 | 333 / 360 | 9.2 | 327.7 | 17, 17, 16, 16, 16, 16 |
| 24 sessions, fresh prompts per policy: prefix-sticky | 329 | 157 / 235 | 9.5 | 315.4 | 10, 4, 16, 24, 13, 31 |

**Gemma 4 31B (dense), 6 x TP2** (36 sessions x 3 turns; 70% 256-token, 20% 2,048-token, 10% 8,192-token system prompts; graph, 16k batch, ctx 16384, 14 GiB KV per tile)
| Run, policy | Turn 0 TTFT p50 (ms) | Later turns TTFT p50 / p95 (ms) | Wall (s) | Out tok/s | Short p50 / p95 (ms) | Medium p50 / p95 (ms) | Long p50 / p95 (ms) | Requests per engine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| same prompts: round-robin, run 1 | 8,208 | 796 / 20,420 | 72.2 | 47.0 | 5,550 / 22,337 | 9,108 / 18,019 | 16,758 / 20,596 | 19, 19, 18, 18, 18, 18 |
| same prompts: round-robin, run 2 | 2,150 | 592 / 17,331 | 78.8 | 43.0 | 477 / 18,858 | 2,410 / 4,515 | 16,822 / 17,331 | 19, 19, 18, 18, 18, 18 |
| same prompts: prefix-sticky, run 1 | 619 | 788 / 1,628 | 53.6 | 63.6 | 610 / 14,952 | 944 / 4,164 | 968 / 16,858 | 25, 32, 14, 15, 12, 12 |
| same prompts: prefix-sticky, run 2 | 596 | 846 / 1,606 | 38.3 | 88.6 | 614 / 14,902 | 1,540 / 4,198 | 931 / 16,693 | 25, 32, 14, 15, 12, 12 |
| fresh prompts per policy: round-robin | 17,334 | 1,872 / 28,837 | 97.9 | 34.6 | 4,447 / 24,614 | 12,037 / 27,436 | 17,883 / 26,517 | 19, 19, 18, 18, 18, 18 |
| fresh prompts per policy: prefix-sticky | 2,148 | 790 / 1,404 | 68.8 | 50.0 | 842 / 34,395 | 749 / 2,212 | 1,339 / 17,639 | 16, 6, 15, 24, 19, 30 |

**Gemma 4 31B (dense), 2 x TP4 + 2 x TP2**, same session mix; length-aware policy sends sessions estimated at 1,500 tokens or more to the two TP4 engines
| Run, policy | Turn 0 TTFT p50 (ms) | Later turns TTFT p50 / p95 (ms) | Wall (s) | Out tok/s | Short p50 / p95 (ms) | Medium p50 / p95 (ms) | Long p50 / p95 (ms) | Requests per engine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| same prompts: round-robin, run 1 | 17,563 | 2,760 / 18,338 | 66.5 | 51.0 | 7,265 / 23,714 | 12,207 / 21,126 | 9,329 / 23,101 | 28, 28, 27, 27 |
| same prompts: round-robin, run 2 | 6,521 | 1,016 / 18,444 | 86.1 | 39.5 | 780 / 20,435 | 1,485 / 19,981 | 9,643 / 17,981 | 28, 28, 27, 27 |
| same prompts: length-aware pools + sticky, run 1 | 648 | 650 / 1,165 | 34.0 | 99.6 | 608 / 866 | 1,210 / 16,243 | 1,150 / 9,269 | 12, 6, 32, 60 |
| same prompts: length-aware pools + sticky, run 2 | 643 | 614 / 1,166 | 34.1 | 99.5 | 603 / 840 | 1,218 / 16,251 | 1,154 / 9,276 | 12, 6, 32, 60 |
| fresh prompts per policy: round-robin | 16,402 | 1,317 / 19,248 | 97.7 | 34.7 | 5,603 / 24,224 | 2,494 / 20,885 | 9,593 / 23,613 | 28, 28, 27, 27 |
| fresh prompts per policy: prefix-sticky | 9,385 | 1,382 / 1,657 | 41.5 | 83.1 | 1,420 / 18,926 | 1,674 / 10,680 | 1,269 / 9,464 | 49, 25, 3, 33 |
| fresh prompts per policy: length-aware pools + sticky | 592 | 573 / 1,060 | 31.4 | 110.1 | 553 / 829 | 1,232 / 8,733 | 1,337 / 9,359 | 9, 9, 57, 35 |

**Nemotron-3-Nano 30B-A3B (hybrid Mamba2 + MoE), one TP2 engine**, 48 sessions x 4 turns, 3,000-token system prompt, 16 output tokens, graph, 16k batch, 4 GiB KV per tile; identical sessions across variants. Prefix caching defaults to off for this model.
| Variant (same sessions, 263k-token GPU KV cache) | Turn 0 TTFT p50 (ms) | Later turns TTFT p50 / p95 (ms) | Wall (s) | Out tok/s |
|---|---:|---:|---:|---:|
| base (no prefix cache), run 1 | 2,581 | 4,687 / 5,410 | 44.0 | 69.7 |
| + prefix caching (mamba cache mode all) | 2,654 | 1,604 / 3,146 | 21.5 | 142.7 |
| + prefix caching + CPU offload 128 GiB | 2,871 | 1,582 / 3,164 | 22.0 | 139.8 |
| base (no prefix cache), run 2 | 2,558 | 4,634 / 5,328 | 43.4 | 70.6 |

Prefix-cache hit rate with caching on: 63.8% (626,688 of 981,706 queried tokens), identical with and without offload. `--mamba-cache-mode align` (12 GiB KV, 902k-token cache) gave later-turn TTFT 1,519 / 3,136 ms, wall 21.7 s, hit rate 59.6%: no better than the default mode `all`.

With the GPU KV cache cut to 1 GiB per tile (65,536 tokens per engine, fewer than the 48 live sessions need):

| Variant (65k-token GPU KV cache) | Later turns TTFT p50 / p95 (ms) | Wall (s) | Out tok/s | Cache hits |
|---|---|---:|---:|---|
| no prefix cache | 6,676 / 7,381 | 44.7 | 68.6 | - |
| prefix cache only | 7,734 / 8,113 | 47.8 | 64.2 | 0 of 1.80 M queried tokens (evicted before reuse) |
| prefix cache + `--kv-offloading-size 128` | **4,010 / 6,129** | **29.7** | **103.3** | 0 GPU; 626,688 of 981,706 tokens restored from the CPU tier |

Findings:
1. **Routing by session and length is the largest win on a dense model.** Gemma 31B finishes the same mixed workload 2.2x faster with length-aware pools than with round-robin (34 s vs 76 s), its later-turn p95 TTFT falls 16x, and the pool run is reproducible to 0.3% (34.0 and 34.1 s, 99.6 and 99.5 tok/s) while round-robin wall time differs by 29% between its two runs (66.5 and 86.1 s).
2. **Prefix-sticky routing alone helps MoE less:** Laguna XS later-turn median halves (342 to 167 ms) but the p95 and throughput stay about the same, because a 5k-token prefill costs only 0.3 s there. It also unbalances the load (14 to 63 requests per engine).
3. **On Gemma 31B the sticky median did not improve** (592 to 796 ms round-robin vs 788 to 846 ms sticky); the gain is in the tail (p95 18.9 to 1.6 s) and total throughput.
4. **The two Gemma round-robin runs differ strongly** (turn-0 TTFT p50 8.2 s and 2.2 s on identical prompts with caches reset), so a round-robin baseline on this model is noisy; both runs are shown rather than averaged away. The conclusions hold against either run.
5. **Prefix caching on a Mamba hybrid works once enabled** (the earlier claim that hybrids gain nothing was wrong: the cache is off by default). It doubles throughput on multi-turn sessions. CPU offload is useful only when the GPU cache is smaller than the live sessions.
6. Limits: single engine for the Nano rows; no error bars beyond the repeat; prompts are synthetic words; turn counts and output lengths are short (16 to 32 tokens), so decode time is not represented.

### 4.11b Balancer policies on a mixed multi-turn workload (Gemma 4 31B, 6 x TP2)
Same session mix and prompts for every policy (`SAME_PROMPTS=1`, caches reset between policies): 36 sessions x 3 turns; 70% 256-token, 20% 2,048-token, 10% 8,192-token system prompts; graph, 16k batch, ctx 16384, 14 GiB KV per tile. Policies are `common/serve/lb.py` options: round-robin, least-loaded (fewest requests in flight), sticky without a load bound, sticky with the bound (an engine is the owner of a conversation only while its in-flight count is below max(2, ceil(1.5 x mean in-flight)); otherwise the next engine in hash order takes the request). Each session has its own system prompt.

| Policy | Wall (s) | Out tok/s | Turn 0 TTFT p50 (ms) | Later turns TTFT p50 / p95 (ms) | Short sessions p50 / p95 (ms) | Requests per engine | Moved off owner |
|---|---:|---:|---:|---|---|---|---:|
| round-robin, run 1 | 88.4 | 38.5 | 8,150 | 1,600 / 25,544 | 4,265 / 26,252 | 19, 19, 18, 18, 18, 18 | - |
| round-robin, run 2 | 71.8 | 47.2 | 2,199 | 708 / 17,407 | 653 / 18,705 | 19, 19, 18, 18, 18, 18 | - |
| least-loaded | 64.6 | 52.5 | 1,959 | 462 / 17,418 | 428 / 16,639 | 28, 14, 26, 12, 18, 12 | - |
| sticky, no bound | **41.2** | **82.3** | 636 | 837 / **1,648** | 632 / 15,108 | 25, 39, 7, 15, 12, 12 | 0 |
| sticky, bounded, run 1 | 52.0 | 65.2 | 499 | 595 / 13,518 | 499 / 17,704 | 23, 21, 18, 24, 12, 12 | 21 |
| sticky, bounded, run 2 | 51.9 | 65.2 | 489 | 606 / 1,495 | 493 / 17,005 | 23, 21, 18, 24, 12, 12 | 21 |

Findings:
1. **Sticky routing is the best policy here** (wall 41 to 52 s against 72 to 88 s for round-robin), because every follow-up turn of a dense model reuses the conversation's KV on the engine that holds it; this matches section 4.11.
2. **The load bound costs throughput on this workload:** 52.0 and 51.9 s (reproducible to 0.2%) against 41.2 s unbounded (one run). The bound moved 21 of the 110 requests (108 session requests plus 2 warm-up requests) off their owner, and each of those pays a full re-prefill of a multi-thousand-token prompt on a dense model. The unbalanced load of the unbounded run (7 to 39 requests per engine) did **not** hurt wall time here.
3. **Least-loaded is better than round-robin here (64.6 s against 71.8 and 88.4 s), but not distinguishably so:** round-robin differs by 23% between its own two runs. Least-loaded does not use the prefix cache, so it cannot match sticky.
4. **None of the routing policies removes the short-session tail** (short p95 15 to 26 s in every row): a short first turn waits behind long prefills on the same engine. Separating long from short prompts does (section 4.11, length-aware pools).
5. **What the bound is for was not measured on hardware.** With unique system prompts per session a conversation never becomes hot. A workload in which many requests share the same first two messages (a templated batch job, or `PROMPT_MODE=same` in the benchmark clients) hashes to one engine under unbounded sticky routing; the mock test (`common/serve/tests/test_lb.py`) shows 16 identical concurrent requests all landing on one backend without the bound and spreading over at least three with it. That protects throughput in the shared-prompt case at the price shown in finding 2 in the unique-prompt case.

### 4.12 Prefill/decode disaggregation: connector probe (opt-125m, one tile)
Question: can vLLM's KV connectors run on this stack, as the first step of splitting prefill and decode across engines? One engine per connector, tiny model, `--enforce-eager`.

| Connector | Result |
|---|---|
| none (control) | starts and answers |
| `NixlConnector` | does not start: `RuntimeError: NIXL is not available` (the `nixl` Python package, and the UCX/libfabric plugin it needs, are not installed) |
| `SimpleCPUOffloadConnector` | does not start: `AssertionError: Torch not compiled with CUDA enabled` (the connector assumes CUDA) |
| `ExampleConnector` (shared-storage files) | starts and answers; it turns the hybrid KV cache manager off |

The module's own KV offloading (`--kv-offloading-size`, `OffloadingConnector` with `CPUOffloadingSpec`) does work, as section 4.11 shows. No cross-engine KV handoff was run, so nothing is claimed about prefill/decode splitting speed; the only connector that starts is the file-based example, and a real handoff would need NIXL (or another transport) built for Aurora.

### 4.13 Serving-path acceptance: the endpoint with default settings versus the reference rows
`common/vllm/accept_serve.sh` starts `serve_api.sh` exactly as a user would (`KEY=...`, defaults only: XPU graph, per-key batch size, round-robin load balancer), checks chat / JSON-only / tool call, then drives a streaming load **through the load balancer**. Concurrency is per engine (client concurrency = level x engines) so the rows line up with section 3. Reference = the tuned node HTTP rows of section 3 (one client process per engine).

| Model | Engines | Endpoint ready (s) | Checks (chat / JSON / tool) | c=1 per engine: node agg (ref) / per-request decode (ref) | c=16: node agg (ref) | c=64: node agg (ref) |
|---|---|---:|---|---|---|---|
| gpt-oss-20b | 12 x TP1 | 240 | ok / ok / ok | 836 (1,136) / 93.4 (96.7) | 7,372 (7,507) | 20,458 (21,281) |
| Laguna XS 2.1 | 6 x TP2 | 190 | ok / ok / ok | 177 (265) / 44.0 (44.6) | 2,122 (2,280) | 5,639 (5,950) |
| Nemotron-3-Nano | 6 x TP2, prefix caching on | 450 | ok / ok / ok | 274 (347) / 55.7 (58.3) | 2,296 (2,323) | 6,084 (6,316) |
| Gemma 4 31B (graph, no drafter) | 6 x TP2 | 330 | ok / ok / ok | 69 (75, eager) / 17.1 (12.6, eager) | 900 (542, eager) | 2,664 (2,810, eager) |
| Nemotron-3-Super | 1 x TP8, 32 seqs | 501 | ok / ok / ok | 28.6 (28.4 single) / 28.7 | c=8: 160; c=16: 275 (296) | - |

Reading:
1. **Where the load is high the endpoint reproduces the measurements:** at c=16 and c=64 per engine the node aggregate is within 7% of the reference for gpt-oss-20b, Laguna XS and Nemotron-3-Nano (-1.8% to -6.9%), Gemma 31B at c=64 (-5.2%), and Nemotron-3-Super at c=16 (-7.3%). Gemma 31B at c=16 is 66% above its eager reference because the reference was eager.
2. **Per-request decode speed matches the reference everywhere** (gpt-oss-20b -3.4%, Laguna XS -1.3%, Nano -4.5%, Super +1.1%), so the tuned settings are in effect in the served engines.
3. **The c=1 aggregate shortfall through the balancer is a property of the test's request mix, not of the engines or the balancer.** Isolated on the same running endpoint with four client layouts and two prompt modes. The default client cycles 8 different prompts, whose answers differ in length (about 170 tokens on average, 225 for the first prompt), so one engine can be given more output than another and the run ends when the slowest engine finishes; the aggregate is then below (engines x per-request speed). With one client per engine every engine gets the same two prompts and the aggregate reproduces the reference; with `PROMPT_MODE=same` (identical work per request at temperature 0) the balancer path reproduces it too.

| Model (engines) | Prompts | Client layout | Requests | Wall (s) | Node agg (tok/s) | vs reference | Per-request decode (tok/s) | Efficiency = agg / (clients x per-request) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gpt-oss-20b (12 x TP1), reference 1,136 | mixed | through balancer (round-robin), 2 per client slot | 24 | 5.5 | 1,058 | -6.8% | 96.0 | 92% |
| | mixed | one client per engine, 2 per slot | 24 | 5.1 | 1,139 | +0.2% | 96.9 | 98% |
| | mixed | through balancer (round-robin), 8 per slot | 96 | 21.3 | 1,093 | -3.8% | 95.9 | 95% |
| | mixed | through balancer (least-loaded), 2 per slot | 24 | 5.5 | 1,068 | -6.0% | 96.6 | 92% |
| | mixed | through balancer (least-loaded), 8 per slot | 96 | 21.8 | 1,073 | -5.5% | 96.8 | 92% |
| Laguna XS 2.1 (6 x TP2), reference 265 | mixed | through balancer (round-robin), 2 per slot | 12 | 11.6 | 175 | -33.8% | 44.1 | 66% |
| | mixed | one client per engine, 2 per slot | 12 | 8.4 | 262 | -1.1% | 44.0 | 99% |
| | mixed | through balancer (round-robin), 8 per slot | 48 | 33.1 | 239 | -9.7% | 43.1 | 92% |
| | mixed | through balancer (least-loaded), 2 per slot | 12 | 11.5 | 179 | -32.6% | 44.5 | 67% |
| | mixed | through balancer (least-loaded), 8 per slot | 48 | 33.1 | 241 | -9.1% | 43.2 | 93% |
| | **same** | through balancer (round-robin), 2 per slot | 12 | 10.4 | 257 | -2.9% | 44.4 | 97% |
| | same | one client per engine, 2 per slot | 12 | 11.2 | 262 | -1.2% | 43.9 | 99% |
| | same | through balancer (least-loaded), 2 per slot | 12 | 11.0 | 251 | -5.2% | 44.2 | 95% |
| | same | through balancer (round-robin), 8 per slot | 48 | 43.7 | 249 | -6.0% | 42.6 | 97% |
| | same | through balancer (least-loaded), 8 per slot | 48 | 45.0 | 244 | -8.0% | 42.6 | 95% |
| | same | one client per engine, 8 per slot | 48 | 45.4 | 244 | -8.0% | 40.9 | 99% |

   What this shows: (a) with identical work per request the balancer path reaches 95% to 97% efficiency and 251 to 257 tok/s at 12 requests, against 66% to 67% with the mixed prompts (175 to 179 tok/s), so **the loss follows the work imbalance, not the routing policy**; (b) a **least-loaded balancer does not help**: with mixed prompts it gives the same result as round-robin (gpt-oss-20b 1,068 vs 1,058; Laguna XS 179 vs 175 at 12 requests), because at the moment the 12 requests arrive every engine is idle and both policies place one request per engine; what differs afterwards is how long each request runs, which no routing policy knows in advance; (c) the long same-prompt runs read 6% to 8% below the reference in every layout including one client per engine (244 to 249 against 265), which is the c=1 reference value being a little optimistic for longer runs and not a balancer effect; (d) the earlier explanation recorded here and in the plan (round-robin not load-aware) is **withdrawn**: the test with a least-loaded policy did not support it. The 10% rule stays applied to c >= 16 per engine and to per-request decode speed; the c=1 aggregate through the balancer should be read with the prompt mix in mind (`PROMPT_MODE=same` for a like-for-like comparison with the reference).
4. One run each, with no repeat; the load balancer was round-robin, so these rows exclude any sticky or length-aware effect.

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
| Prefix caching | Repeated 4k prompt: Laguna XS 235-290 ms to 44-65 ms. Hybrid Mamba models (Nemotron) have it off by default; with `--enable-prefix-caching` Nemotron-3-Nano later turns of a 5k-token conversation drop from 4,660 to 1,604 ms median TTFT and the run from 43.7 to 21.5 s (section 4.11) | Keep on; enable explicitly on hybrids |
| Prefix-sticky routing (`lb.py --policy sticky`; bounded by default, `--sticky-load-factor 0` = unbounded) | Matched runs, 6 engines (4.11b: unbounded 41 s, bounded 52 s, round-robin 72 to 88 s on Gemma 31B): Laguna XS later-turn median 342 to 167 ms (p95 unchanged); Gemma 31B 6 x TP2 wall 75.5 to 46.0 s, p95 18.9 to 1.6 s, median unchanged. Cost: uneven engine load | Multi-turn or shared-prefix traffic across several engines |
| Length-aware pools + sticky (`--policy length --sticky-in-pool`) | Matched runs, Gemma 31B on 2 x TP4 + 2 x TP2: wall 76.3 to 34.1 s (2.2x), out tok/s 45 to 100, later-turn p95 18.4 to 1.2 s, short-session p95 22.1 to 0.85 s | Dense models with mixed prompt lengths |
| CPU KV offload (`--kv-offloading-size`) | Nemotron-3-Nano: no gain when the GPU cache holds the sessions (1,604 vs 1,582 ms); with a 65k-token GPU cache and 48 sessions later-turn TTFT 7,734 to 4,010 ms, wall 47.8 to 29.7 s | Only when live sessions exceed the GPU KV cache |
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
| gpt-oss-120b MXFP4 | vLLM 0.26.1, 6 x TP2 | eager | 22.8 per engine, forced-length decode (section 4.6b) | - | - | **11,860 tok/s**, 92.7 req/s (128-way per engine) |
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
| Prefill/decode disaggregation across engines | not possible yet | no usable KV transport: `NixlConnector` needs the missing NIXL package, `SimpleCPUOffloadConnector` is CUDA-only (section 4.12) |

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
| `POST /reset_prefix_cache` returns 404 | the endpoint exists only in dev mode | start the engine with `VLLM_SERVER_DEV_MODE=1` |
| A vLLM probe or job dies at once with `Segfault ... sycl::context::get_devices` in the engine core | per-engine cache directories missing | call `vllm_cache <name>` (sets `TRITON_CACHE_DIR`, `SYCL_CACHE_DIR`) before `vllm serve` |
| Several engines fail on startup with `Free memory on device ... less than desired GPU memory utilization` | a stale process from an earlier job still holds tile memory | rerun on a clean node; `pkill -f "vllm serve"` in the job epilogue |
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
Routing, session and cache runs: `qsub -N rt -v REPO=$PWD,KEY=laguna-xs-2.1,POLICIES=rr+sticky,SESSIONS=24,TURNS=4,CTX=3000 common/vllm/jobs/route.pbs` (`LAYOUT=4+4+2+2` and `POLICIES=length-sticky:1500:0/1` for pools), `qsub ... common/vllm/jobs/perf_sweep.pbs` with `SESSION_ARGS=--sessions+48+--turns+4+--ctx-tokens+3000 SKIP_PERF=1` and `common/vllm/sweeps/nano_cache*.txt` for cache variants, `qsub -v REPO=$PWD common/vllm/jobs/pd_probe.pbs` for the connector probe. Matched baseline-versus-technique comparisons (section 4.11) add `SAME_PROMPTS=1` and repeat each policy, e.g. `qsub -N cmp -v REPO=$PWD,KEY=gemma-4-31b,SAME_PROMPTS=1,LAYOUT=4+4+2+2,POLICIES=rr+length-sticky:1500:0/1+rr+length-sticky:1500:0/1,SESSIONS=36,TURNS=3,MIXED=1,KVGIB_OVERRIDE=14,MML=16384 common/vllm/jobs/route.pbs`; `common/vllm/jobs/compare.pbs` runs several engine configurations in one job, and `common/vllm/sweeps/nano_cmp.txt` is the Nemotron-3-Nano cache comparison (`perf_sweep.pbs` with `SKIP_PERF=1` and `SESSION_ARGS`).
Raw output of a run goes to `logs/` (not tracked): `PERF_JSON=` lines from `perf_bench.py`, `API_JSON=` and `CHECK_JSON=` lines from `api_bench.sh`. Per-model details and recipes: the README in each model folder. Versions, add-on kernels and hardware facts: `docs/ENGINES.md`.
