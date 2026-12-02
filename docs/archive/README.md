# Archive

Records kept for history. Nothing here is a current recipe, and the numbers in these files predate the measurements in [`../RESULTS.md`](../RESULTS.md); where they disagree, `RESULTS.md` is right.

## `legacy/`
Notes, scripts and patches of the first measurement campaign, which used a self-built Torch 2.10 + IPEX + vLLM stack and early llama.cpp builds (that environment no longer exists). Large build output and Hugging Face download caches were deleted when this archive was made.

| Folder | What it is |
|---|---|
| `legacy/gpt-oss-120b/` | recipes, PBS jobs, performance plans and results for the self-built stack, `build-vllm-xpu/` notes (`VERSIONS.md`, `PERF.md`, `BEST_PRACTICE.md`, `patches/`) |
| `legacy/fw2026/` | the first `frameworks/2026.1.0` chain scripts and plans |
| `legacy/nemotron/` | early Nemotron recipes and the ChemGraph integration plan |
| `legacy/inkling/` | early llama.cpp / SYCL benchmarks for Inkling |
| `legacy/api_serve_high_concurrency/` | the first OpenAI-endpoint client example and talking points |
| `legacy/mixed_workload/` | the mixed-workload plan (see also `plans/MIXED_WORKLOAD_PLAN.md`) |

`legacy/gpt-oss-120b/build-vllm-xpu/patches/vllm-xpu-kernels-aurora-build.patch` records the local edits (13 lines) that the old self-built `vllm-xpu-kernels` build carried: `CMAKE_BUILD_WITH_INSTALL_RPATH`, a `--gcc-toolchain` flag from `$GCC_TOOLCHAIN`, and a `mem_info.cpp` fallback for Level Zero headers without `ZE_STRUCTURE_TYPE_DEVICE_USABLEMEM_SIZE_EXT_PROPERTIES`. The current top-k kernel overlay (`common/vllm/setup_overlay.sh`) compiles single files with `icpx` and does not need them.

## `plans/`
Plans written before the work was done. Each file says whether it was carried out.
