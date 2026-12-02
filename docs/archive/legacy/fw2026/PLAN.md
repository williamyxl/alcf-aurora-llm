# Plan: model test matrix on frameworks/2026.1.0 (vllm 0.26.1 / torch 2.13)

Created 2026-11-14. Account `MatSciAI`, queue `debug-scaling` only, no weight downloads without explicit approval.

## Constraints
- Queue: `debug-scaling`, `-A MatSciAI`, `-l filesystems=flare`, walltime <= 1 h. Observed per-user limit: 1 running and 1 queued job, shared with other sessions (for example `nitro-n1diag`). Jobs run strictly one at a time, with a status check before every `qsub`.
- Node: 12 tiles x 64 GB HBM = 768 GB. Usable vLLM TP sizes depend on KV heads (8 KV heads gives TP in {2,4,8}, so TP=12 is invalid).
- Loading: HBM total must hold weights plus KV. For 200+ GB checkpoints, loading from Lustre takes minutes of the 1 h window.
- Metrics (same as the earlier campaign, so numbers compare): single-stream TTFT, prefill tok/s, decode tok/s; concurrency aggregate gen tok/s and req/s (vLLM `MNS=128`, `llama-server --parallel`); quality gate (non-empty, coherent output).
- Reuse `fw2026/vllm_bench2.py` and `vllm_concurrency.py`. llama.cpp harnesses stay in `inkling/` and `nemotron/`.

## Findings so far (no downloads, no GPU time)

| Model | Params | vLLM 0.26.1 class | llama.cpp (local build 368b24c35, 2026-08-12) | Local weights |
|---|---|---|---|---|
| gpt-oss-120b | 117B MXFP4 | yes (done: 26.3 tok/s single, 6849 tok/s 3xTP4) | yes | HF MXFP4, HF BF16, GGUF |
| Inkling | 256x23B | class registered, ops are NVIDIA-only | yes | GGUF only |
| Nemotron-3-Ultra | 550B-A55B | yes, XPU MoE now lists relu2 | yes | GGUF only |
| Nemotron-4-340B | 340B dense | `NemotronForCausalLM` | yes | GGUF only |
| **Laguna S 2.1** | 48 layers, 256 experts top-10, SWA 512, 1M ctx | **yes** (`LagunaForCausalLM`) | **yes** (`laguna` arch and S-2.1 template present) | none |
| **Beam 1.0** | 501B-A23B, 52 layers, 256 experts top-8, SWA 512 | **no** (`BeamForCausalLM` not registered) | **no** (no `beam` arch) | none |
| **Muse Spark Open** | 816B-A42B, multimodal | **no** (`MuseSparkForConditionalGeneration` not registered) | **no** (only `muse-glimmer`, the 30B Glimmer model) | none |

Download options (sizes from the HF API; nothing fetched):
- **Laguna S 2.1**
  - `poolside/Laguna-S-2.1` BF16: 235 GB.
  - `-FP8`: 131 GB.
  - `-NVFP4`: 100 GB.
  - `unsloth/Laguna-S-2.1-GGUF`: UD-Q4_K_M 73 GB, MXFP4_MOE 71 GB, Q8_0 125 GB, UD-IQ2_M 37 GB.
- **Beam 1.0** (`reflection/`, ungated)
  - BF16: 1003 GB, which does not fit one node.
  - FP8: 503 GB.
  - NVFP4: 294 GB.
  - `unsloth/Beam-1.0-501B-A23B-GGUF`: UD-IQ2_M 165 GB, UD-Q2_K_XL 187 GB, UD-Q4_K_XL 307 GB, Q8_0 533 GB.
- **Muse Spark Open** (816B-A42B)
  - `meta-models/` originals are gated (manual approval). They are 1644 GB BF16 or 533 GB NVFP4.
  - `unsloth/...-GGUF` is ungated: UD-IQ1_S 176 GB, UD-IQ2_XXS 226 GB, UD-Q2_K_XL 311 GB, UD-Q4_K_XL 506 GB, plus a 4 GB `mmproj` for vision.
  - `ggml-org/...-GGUF` is also ungated (Q2_K, Q4_K_S, Q8_0, BF16 in 10 to 22 shards). I did not total its shard sizes.
- PVC has no native FP4, so NVFP4 files are low priority. FP8 MoE on XPU only supports static per-tensor FP8 (`xpu_moe.py`), so the Laguna and Beam FP8 files may not load. BF16 is the safe vLLM path for Laguna.

## Phases

### Phase 0: login-node checks (no GPU, no download)
1. Check upstream llama.cpp for `beam` and `muse-spark` (`git fetch` in a scratch clone, then grep `llama-arch.cpp`). This decides whether Beam and Muse are testable at all.
2. Check the upstream vLLM XPU or `main` model registry for Beam and MuseSpark, and whether a newer `frameworks` module is announced.
3. Fetch only the small `config.json` and tokenizer files (KB size) for the three models. These are not weights. This allows dummy-weight smoke tests.

### Phase 1: remaining local models (no approval needed)
Order, one job each:
1. `opt-125m`, TP=1, vLLM smoke. This validates the harness on the new module.
2. `openai-gpt-oss-120b-bf16` (218 GB), vLLM TP=8: single stream, then 128-way concurrency. This is a new data point.
3. Nemotron-3-Ultra UD-IQ2_M, Nemotron-4-340B Q4_K_M and Inkling UD-IQ1_S on llama.cpp, unchanged from earlier. vLLM loads none of them (no GGUF loader). Rerun only if llama.cpp is rebuilt on oneAPI 2026.1.
4. A dummy-weight vLLM load of reduced-layer configs (`load_format=dummy`) for Nemotron-H and Inkling. This tells us whether the attention, MoE and Mamba/shortconv ops run on PVC without any checkpoint.

### Phase 2: Laguna S 2.1 (the only new model vLLM may run)
Approval needed for the download. Recommended: BF16 (235 GB) for vLLM, plus GGUF UD-Q4_K_M (73 GB) for llama.cpp.
1. vLLM TP=8 single stream, then 128-way concurrency. Also try TP=4 x 3 data-parallel if the weights fit per tile (235 GB / 4 = 59 GB, which is too tight, so expect TP=8 with 1 replica and an optional 2 x TP=4 on FP8).
2. Long-context spot check (32k, 128k) for the SWA layers.
3. llama.cpp single tile with MoE on CPU (F4_hbm style) and 12-tile pure GPU.
4. Compare vLLM and llama.cpp against the gpt-oss and Nemotron results.

### Phase 3: Beam 1.0 and Muse Spark Open (gated by Phase 0)
- If upstream llama.cpp has the architecture, rebuild the SYCL llama.cpp in a `debug-scaling` job (no builds on login nodes), then:
  - Beam: UD-IQ2_M (165 GB, about 14 GB/tile at 12 tiles). Optionally UD-Q4_K_XL (307 GB).
  - Muse Spark Open: UD-IQ1_S (176 GB), then IQ2_XXS (226 GB) if it fits.
  - Test single stream (12-tile pure GPU and MoE to CPU) and concurrency with `llama-batched-bench`, like Inkling.
- If vLLM later registers either class, add a vLLM run. Because Beam and Laguna share a similar shape (256 experts, SWA 512), I could try a prototype class alias for Beam. This is speculative and needs your sign-off.
- If upstream has nothing, record "blocked: no engine support" with evidence, as was done for Inkling.

## Decisions needed from you
1. Approve the Laguna download (BF16 235 GB plus GGUF Q4_K_M 73 GB), or name different variants.
2. Approve Phase 0 network checks (git fetch and small config files).
3. For Beam and Muse GGUFs, give a go or no-go on the downloads after Phase 0 (about 165 GB for Beam UD-IQ2_M and 176 GB for Muse UD-IQ1_S as starting points).
4. For Muse Spark Open, the original weights need HF access approval. The GGUFs are ungated and avoid that.
