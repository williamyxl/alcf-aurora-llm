# Model catalog: US-made open-weight models for local serving on Aurora

Scope rule: only models made by a US developer. NVIDIA Nemotron models count as US-made. No Qwen, DeepSeek, Kimi, GLM, MiMo, InternVL, Seed-OSS, Mistral/Mixtral, Falcon or EXAONE models, and no US-branded fine-tunes of them (for example Arete-27B, Hermes-4-14B and 4.3-36B, NousCoder-14B, Fara1.5, AesCode, cogito-671b and the Qwen-based cogito-v1 models, the Qwen-based Snowflake and Arctic models, every `nvidia/*-Qwen*-Draft`, `nvidia/Kimi-*`, `nvidia/DeepSeek-*`, `nvidia/MiMo-*`). `marin-community/marin-32b-base` is trained from scratch but uses the Qwen3 architecture and is base-only, so it is not used. Llama 4 is not used.

Measured results for every model that runs are in [`RESULTS.md`](RESULTS.md); this file lists what exists, how it is stored and served, and why the rest does not run. Engine setup is in [`ENGINES.md`](ENGINES.md).

## Precision rules on this GPU
Working precisions are BF16, INT4 weight-only (compressed-tensors w4a16) and MXFP4 (gpt-oss only). FP8 is slow (Laguna S about 5x) or wrong (Nemotron-4); there is no FP4 path. Rule of thumb for fitting: weights per tile must stay under about 55 GB, so a BF16 replica needs weights / tiles-per-replica below that.

## Models that run (vLLM 0.26.1 unless noted)
Size is the checkpoint on disk. Serve key = key in `common/vllm/models.sh`; `*-fast` keys add a drafter. Layout = what `models.sh` uses. Results: `RESULTS.md` section 3 (node HTTP), 4 (per-engine tables), 6 (large models).

| Model | Maker | Shape | Size | Serve key | Layout | Notes |
|---|---|---|---:|---|---|---|
| gpt-oss-20b | OpenAI | MoE, MXFP4 | 13 GB | `gpt-oss-20b` | 12 x TP1 | EAGLE3 drafter downloaded (`drafters/gpt-oss-20b-eagle3`) |
| gpt-oss-120b | OpenAI | 117B MoE, MXFP4 | 65 GB | `gpt-oss-120b`; folder `gpt-oss-120b/` | 6 x TP2 | graph + 16k batch is the serving default (2.4x single-stream decode over eager); also runs on llama.cpp |
| gpt-oss-safeguard-120b | OpenAI | MXFP4 | 65 GB | - | - | downloaded, not served |
| Gemma 4 31B | Google | dense | 63 GB | `gemma-4-31b`, `gemma-4-31b-fast` | 6 x TP2 / 3 x TP4 | MTP assistant drafter works, EAGLE3 works, DFlash and DSpark do not |
| Gemma 4 31B QAT w4a16 | Google | dense, INT4 | 23 GB | `gemma-4-31b-qat-w4a16` | 12 x TP1 | |
| Gemma 4 26B-A4B | Google | MoE | 52 GB | `gemma-4-26b-a4b` | 6 x TP2 | |
| Gemma 4 12B | Google | dense | 24 GB | - | - | downloaded, not served |
| Granite 4.2-30b | IBM | dense | 59 GB | `granite-4.2-30b` | 6 x TP2 | use `--reasoning-parser nemotron_v3`; eager by default (the XPU graph is 0.89x, section 4.14) |
| Granite 4.2-8b | IBM | dense | 18 GB | - | - | downloaded, not served |
| Granite 4.0-h-small | IBM | hybrid Mamba2 + MoE, 32B | 64 GB | `granite-4.0-h-small` | 6 x TP2; graph gives 2.2x decode (section 4.14) |
| Olmo 3.1 32B Think / Instruct | Ai2 | dense | 65 GB each | `olmo-3.1-32b-think`, `olmo-3.1-32b-instruct` | 6 x TP2 | eager by default (the XPU graph is 0.81x / 0.87x, section 4.14) |
| Laguna XS 2.1 | Poolside | 33B MoE, 256 experts top-8 | 67 GB | `laguna-xs-2.1`, `laguna-xs-2.1-fast` | 6 x TP2 | DFlash drafter (`drafters/laguna-xs-2.1-dflash`) works |
| Laguna S 2.1 | Poolside | MoE, 256 experts top-10 | 219 GB BF16, 100 GB INT4 | `laguna-s-2.1`, `laguna-s-2.1-int4` | 1 x TP8 / 3 x TP4 | DFlash drafter works; see `laguna-s-2.1/` |
| Laguna M.1 | Poolside | 225B-A23B MoE, top-16 | 452 GB BF16 | - | - | downloaded; BF16 leaves about 7 GB per tile at TP8, so it needs an INT4 quantisation first |
| Trinity-Mini | Arcee | 26B MoE, 128 experts top-8 | 52 GB | `trinity-mini` | 6 x TP2; graph gives 2.7x decode (section 4.14) |
| Trinity-Large-Thinking W4A16 | Arcee | 398B-A13B MoE | 213 GB | `trinity-large-w4a16` | 1 x TP8 | tool parser must be `qwen3_coder`; graph gives 2.6x decode; the `qwen3_coder` tool parser passes the check |
| Nemotron-3-Nano 30B-A3B | NVIDIA | hybrid Mamba2 + MoE, top-6 | 63 GB | `nemotron-3-nano` | 6 x TP2 | prefix caching is off by default: pass `--enable-prefix-caching` (64% hit rate on multi-turn sessions); `--kv-offloading-size` works |
| Nemotron-3.5-Lightning 30B-A3B | NVIDIA | hybrid, top-6 | 66 GB | `nemotron-3.5-lightning` | 6 x TP2; graph gives 3.1x decode (section 4.14) |
| Nemotron-3-Super 120B-A12B | NVIDIA | hybrid, 512 experts top-22 | 247 GB | `nemotron-3-super` | 1 x TP8 | needs `OVERLAY_KERNELS=1`; built-in MTP head usable as a drafter; folder `nemotron-3-super/`; prefix caching on by default (2.0x lower later-turn TTFT, section 4.11c) |
| Nemotron-3.5 Super VL 120B-A12B | NVIDIA | hybrid + vision/audio, top-22 | 249 GB | `nemotron-3.5-super-vl` | 1 x TP8 | architecture override and `OVERLAY_KERNELS=1`; text use; folder `nemotron-3-5-super-vl/`; graph gives 3.0x decode (section 4.15) |
| Nemotron-3.5-Bolt-74B-A9B | NVIDIA | pruned hybrid, top-k 9, 240-496 experts per layer | 150 GB | `nemotron-3-5-bolt-74b` | 3 x TP4 | needs `OVERLAY_KERNELS=9`; folder `nemotron-3-5-bolt-74b/`; graph gives 3.2x decode (section 4.14) |
| Nemotron-3-Ultra 550B-A55B INT4 | NVIDIA | hybrid, 512 experts top-22 | 273 GB | `nemotron-3-ultra-int4` | 1 x TP8 | `OVERLAY_KERNELS=1`; graph and MTP head work with `--max-num-batched-tokens 4096 --max-num-seqs 8`; also llama.cpp UD-IQ2_M; folder `nemotron-3-ultra/`; prefix caching on by default (5.7x lower later-turn TTFT, section 4.11c) |
| Nemotron-4-340B | NVIDIA | dense | 196 GB GGUF | folder `nemotron-4-340b/` | llama.cpp only | vLLM FP8 output is garbage |
| Inkling | Thinking Machines | ~975B MoE | 250 GB GGUF | folder `inkling/` | llama.cpp only | |

Downloads: `common/tools/download_us_models.sh A|B` (two queues, run side by side), `common/tools/download_drafters.sh`. Everything is resumable and lands under `$DATA/store`, linked from `$DATA/models/<model>/<variant>`.

## Draft models for speculative decoding
`drafters/` under `$DATA/models`: Gemma 4 31B and 26B-A4B MTP assistants, Gemma 4 31B EAGLE3 / DFlash / DSpark, Laguna XS and S DFlash, gpt-oss-20b and 120b EAGLE3, Nemotron-3-Super DFlash. Working here: Gemma MTP assistant, Gemma EAGLE3, Laguna DFlash, gpt-oss-20b EAGLE3, and the Nemotron-3-Super built-in MTP head (no download). Not working: Gemma DFlash and DSpark. Not tried: Nemotron-3-Super DFlash, gpt-oss-120b EAGLE3, Gemma 26B-A4B assistant.

## Candidates that exist but are not served
| Model | Maker | Size | Why not served |
|---|---|---|---|
| Beam 1.0 501B-A23B | Reflection AI | 934 GB BF16 (on disk) | not servable with the installed vLLM; needs a newer llama.cpp build (the architecture exists upstream); see `beam-1.0/` |
| Muse Spark Open 816B-A42B | Meta | 1.5 TB BF16 (on disk) | needs about three nodes in BF16; newer llama.cpp has the architecture; see `muse-spark-open/` |
| Inkling 2 Small / Mini, Inkling Small | Thinking Machines | 394 GB mixed MXFP8/NVFP4 / 20 GB / 531 GB | vLLM model code is NVIDIA-only; GGUF versions exist and need a newer llama.cpp |
| Muse-Glimmer-30B | Meta | 60 GB | llama.cpp architecture only; not downloaded |
| ZAYA1-74B-preview, ZAYA1-8B | Zyphra | 150 GB / 18 GB | preview, unusual attention; not downloaded |
| Granite Switch 4.1 8b / 30b | IBM | 60 GB | not in vLLM 0.26.1; not downloaded |
| rnj-1.5 8B, phi-4 14B | Essential AI, Microsoft | small | not downloaded |
