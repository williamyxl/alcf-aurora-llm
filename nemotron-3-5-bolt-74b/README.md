# Nemotron 3.5 Bolt 74B-A9B (NVIDIA, pruned from Super VL, `NemotronHPuzzleForCausalLM`)

BF16 150 GB (91 files), 88 layers (mamba / moe / attention), pruned MoE layers: 240, 304, 368, 432 or 496 experts per layer, **top-k 9**, 9B active. Served text-only through the Omni wrapper config (`NemotronH_Omni_Reasoning_V3`).

## Needs its own kernel build
Stock `vllm_xpu_kernels` dispatches top-k {1,2,4,6,7,8,10}; Bolt's layers use 9, so every worker stops with `RuntimeError: Unsupported TopK value`. Fix: `common/vllm/kernels/topk9_22.patch` adds 9 (and 22) to the two dispatch tables. Build a separate overlay (about 10 min on a compute node, does not touch the top-k 22 overlay):
```
qsub -v REPO=$PWD common/vllm/setup_overlay_k9.pbs        # -> $DATA/overlay/kernels9 ; use with OVERLAY_KERNELS=9
```

## Run
`qsub -N api-bolt -v REPO=$PWD,MODELS_LIST=nemotron-3-5-bolt-74b,LOAD_TIMEOUT=2400 common/vllm/jobs/batch.pbs`
Settings (`common/vllm/models.sh`): 3 engines x TP4, eager, `--hf-overrides '{"architectures":["NemotronH_Super_Omni_Reasoning_V3"]}'`, vision/audio off, `--reasoning-parser nemotron_v3`, `qwen3_coder` tool parser, temperature 1.0 / top_p 0.95.

## Measured (3 x TP4, ctx 8192, 256 output tokens)
| Check | Result |
|---|---|
| chat + reasoning split, JSON-only, tool call | all ok |
| load | 535 s |

| Concurrent requests per engine | per-request decode | node aggregate (3 engines) | req/s | TTFT p50 |
|---|---:|---:|---:|---:|
| 1 | 8.2 tok/s | 24.5 tok/s | 0.095 | 0.17 s |
| 8 | 8.7 | 199.7 | 0.79 | 0.54 s |
| 32 | 8.7 | **809.4** | 3.21 | 0.45 s |

For comparison, one TP8 engine of Nemotron-3-Super (120B-A12B) gives 241 tok/s at 32-way; three TP4 engines of Bolt give 3.4x that.
