# Engines, versions and add-ons

Every recipe runs on one of three engine setups. All are reproducible from this repo; none needs root or a write to `/opt/aurora`.

## 1. vLLM on the Aurora frameworks module (default)

| | `FW=2026` (default) | `FW=2025` (legacy) |
|---|---|---|
| module | `frameworks/2026.1.0` | `frameworks` from `/opt/aurora/26.26.0/frameworks/modulefiles` (2025.3.1) |
| vLLM / torch / triton | 0.26.1 / 2.13 / triton-xpu 3.7.2 | 0.15 / 2.10 / 3.6 |
| vllm-xpu-kernels | 0.1.11.2 (base `a692986`, tag `v0.1.11.1`) | bundled |
| transformers | 5.14.1 | older |
| used for | everything except the legacy gpt-oss API recipe | `gpt-oss-120b/vllm/serve_api_legacy_fw2025.pbs` |

Selected by `FW=` in `common/env.sh`; recipes call `vllm_env`.

### Serving settings that matter (measurements: `RESULTS.md` sections 4 and 5)
1. **XPU graph.** Set `XPUGRAPH=1` (`VLLM_XPU_ENABLE_XPU_GRAPH=1`) and do not pass `--enforce-eager`; it is off in a default run. Decode speed-up: 2.6x Laguna XS, 3.1x Nemotron-3-Nano, 2.2x Nemotron-3-Super (88 layers, ready in about 9 minutes), 2.6x Laguna S, 2.3x gpt-oss-120b, 1.6x gpt-oss-20b, only 1.2x for the dense Gemma 4 31B. Capture warmup scales with layer count and is too slow for the 96-layer Nemotron-4-340B (the 30-minute distributed-init timeout fires), so use eager for that model.
2. **`--max-num-batched-tokens 16384`** (default 8192 chunks long prompts): up to 2x prefill on long prompts.
3. **Data-parallel layout.** For a model that fits on 2 tiles, six TP=2 engines beat three TP=4 engines (gpt-oss MXFP4: 11,860 vs 6,849 tok/s); two TP2 engines beat one TP4 for MoE models.
4. **Speculative drafters:** Gemma 4 MTP assistant, Laguna DFlash, Nemotron-3-Super's built-in MTP head (`nemotron_h_mtp`), gpt-oss EAGLE3. They speed one request and, except the Nemotron head, cost aggregate throughput.
5. **Per-process thread caps** (done once in `common/vllm/engines.sh`, which every multi-engine script uses) (`OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, `RAYON_NUM_THREADS=8`) whenever several engines share a node: the job cgroup allows 8192 tasks and PBS sets `OMP_NUM_THREADS=208`.
6. **Engine start stagger:** 45 s between DFlash engines, 15 s otherwise.
7. `OVERLAY_KERNELS=1` (top-k 22) or `=9` (top-k 9 and 22) for the Nemotron models that need them.
8. **Multi-turn traffic:** use `common/serve/lb.py --policy sticky` (or `length` with `--sticky-in-pool` for mixed prompt lengths) in front of several engines; enable `--enable-prefix-caching` on hybrid Mamba models and add `--kv-offloading-size` when sessions exceed the GPU KV cache. `/reset_prefix_cache` needs `VLLM_SERVER_DEV_MODE=1`. Cross-engine KV transfer (NIXL, `SimpleCPUOffloadConnector`) is unavailable on this stack.
9. Tools: `common/serve/perf_bench.py`, `common/serve/session_bench.py`, `common/vllm/route_bench.sh`, `common/vllm/perf_sweep.sh`, `jobs/perf_sweep.pbs` and `perf_chain.pbs`, variant files in `common/vllm/sweeps/`.

### Add-ons on top of the read-only module (`common/vllm/setup_overlay.sh`)
These live in `data/overlay/` and are switched on per run, so the module itself is never modified.

| Switch | What it adds | Needed for |
|---|---|---|
| `OVERLAY_KERNELS=1` | a shadow of `vllm_xpu_kernels` whose `_moe_C` was rebuilt with top-k = 22 (`common/vllm/kernels/topk22.patch`) | Nemotron-3-Ultra, Nemotron-3-Super and Super VL (512 experts, top-22). Stock kernel stops with `Unsupported TopK value`. |
| `OVERLAY_KERNELS=9` | the same shadow built from `common/vllm/kernels/topk9_22.patch` (top-k 9 and 22), `common/vllm/setup_overlay_k9.pbs` | Nemotron-3.5-Bolt-74B (pruned layers, top-k 9) |
| `OVERLAY_TF=1` | transformers 5.23.0 + tokenizers 0.23.3 + huggingface_hub 2.4.0, and `shim_sitecustomize.py` (tolerates `None` RoPE entries) | Beam / Muse Spark: lets vLLM recognise `model_type` `beam` / `muse_spark`. This gets the config and model class to resolve; it does **not** make them serve (see their READMEs). |

The kernel patch is two table edits (`csrc/moe/remap_hidden_states.cpp`, `csrc/moe/moe_gather.cpp`). The rebuild compiles only the 11 files of `_moe_C` against the module's own torch 2.13 and `icpx` 2026.1, PVC-only, in about ten minutes on one node. Only `_moe_C` is replaced, so the rest of the package stays ABI-matched.

## 2. llama.cpp SYCL (two prebuilt trees)

Built with `common/llamacpp/build.sh` (oneAPI 2025.3.1, `-DGGML_SYCL=ON -DGGML_SYCL_DEVICE_ARCH=pvc`).

| `LLAMA=` | llama.cpp | architectures |
|---|---|---|
| `gptoss` | master `9d57ce4` | gpt-oss |
| `inkling` | PR 25731 at `368b24c35` | inkling, nemotron-h (Ultra), nemotron (4-340B), laguna |

The binaries keep the RUNPATH of the directory they were built in, so `common/env.sh` sets `LD_LIBRARY_PATH` to the build's `bin/`. Rebuild with `common/llamacpp/build.sh` if you move the tree. The `inkling` tree is also the engine for Nemotron.

The llama.cpp numbers in this repo were measured on these unchanged builds. They do not exercise `frameworks/2026.1.0`.

## 3. Not used any more
The self-built Torch 2.10 + IPEX + vLLM stack never ran vLLM correctly on PVC; its history is in `gpt-oss-120b/vllm/WHY_SELFBUILT_FAILED.md`. The module-based setup above replaced it. The LoRA scripts in `*/training/` depended on that stack and are kept as reference only.

## Hardware facts that shape every recipe
- One Aurora node: 6 GPUs x 2 tiles = 12 tiles, 64 GB HBM each (768 GB), 2 sockets. Set `ZE_FLAT_DEVICE_HIERARCHY=FLAT` and pin tiles with `ZE_AFFINITY_MASK`.
- PVC has no native FP4, and the XPU FP8 MoE path is both slow and (for Nemotron-4) wrong. Working precisions here: MXFP4 (gpt-oss only), BF16, INT4 weight-only.
- `common/env.sh` sets `PYTHONNOUSERSITE=1` and unsets `PYTHONUSERBASE` after loading the frameworks module. Otherwise a pip-installed triton in `~/.local/aurora/frameworks/*` shadows the framework's `triton_xpu` (see the README Troubleshooting section).
- Compute nodes need `proxy.alcf.anl.gov:3128` for any download; do downloads on a login node.
- Queues used: `debug` and `debug-scaling` (1 h cap, one running plus one queued job per user per queue), `capacity` for long serving jobs. Always `-l filesystems=flare`, account `MatSciAI` (change in `common/env.local.sh`).
