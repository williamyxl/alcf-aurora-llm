<!--
Thanks for contributing! Keep PRs small and focused — one logical change.
See CONTRIBUTING.md for the full workflow.
-->

## Summary

Additions for running ChemGraph on ALCF Aurora with a locally-served LLM (four models), plus a bug fix
that benefits all providers:

**1. Fix: invalid `calculator_type` error now lists accepted field values** (`schemas/ase_input.py`)

The previous error listed calculator *class names* (`['MaceCalc', 'EMTCalc']`), but the schema requires
a *field value* (`'emt'`, `'mace_mp'`, …). A tool-calling LLM that passed `"EMTCalc"` would read the
error, see `EMTCalc` in the list, and retry with the same wrong value — looping until the recursion
limit. The message now reads:

```
Calculator 'EMTCalc' is not an allowed or available calculator.
Set 'calculator_type' to one of these accepted values: 'emt', 'mace_mp', 'mace_off', 'mace_anicc'
(available calculators: ['MaceCalc', 'EMTCalc']).
```

**2. New provider: `aurora:` for Aurora on-node inference** (`models/aurora_endpoints.py` + wiring)

Adds a first-class `aurora:` prefix provider for OpenAI-compatible LLM servers running on ALCF Aurora
compute nodes (llama.cpp SYCL `llama-server`). Analogous to the existing `alcf:` provider. Base URL is
resolved from `--base-url` / `AURORA_BASE_URL` env / `[api.aurora].base_url` in config /
`http://127.0.0.1:8000/v1` default. API key defaults to `"dummy"` (on-node servers don't enforce auth).
Any served model id works; the curated list (`aurora:gpt-oss-120b`, `aurora:inkling`,
`aurora:nemotron-3-ultra`, `aurora:nemotron-4-340b`) is for discovery only.

**3. New recipes: full-XPU llama.cpp inference alongside scientific workloads** (`scripts/aurora/`,
`docs/aurora_recipes.md`)

A recipe document (`docs/aurora_recipes.md`) covers all four models. Every recipe is **full-XPU**
(all weights on GPU, **no MoE→CPU offload**), runs at each model's **native maximum context**, and
partitions GPU tiles so the LLM and the scientific workload never share tiles (both CPU sockets stay
free for science). Tile isolation is via `ZE_AFFINITY_MASK` set independently per process; all use
`--jinja` for tool calls, `--parallel 1` (single serve).

| Model | `aurora:` id | LLM tiles | Free for science | Max context |
|-------|--------------|-----------|-----------------|-------------|
| gpt-oss-120b (MXFP4) | `aurora:gpt-oss-120b` | 2 (1 GPU) | 10 tiles + both CPUs | 131 072 |
| Nemotron-3-Ultra (UD-IQ2_M) | `aurora:nemotron-3-ultra` | 6 (3 GPUs) | 6 tiles + both CPUs | 262 144 |
| Inkling (UD-IQ1_S) | `aurora:inkling` | 8 (4 GPUs) | 4 tiles + both CPUs | 131 072 |
| Nemotron-4-340B (i1-Q4_K_M) | `aurora:nemotron-4-340b` | 6 (3 GPUs) | 6 tiles + both CPUs | **4 096** ⚠ |

⚠ Nemotron-4-340B-Instruct was pretrained with `max_position_embeddings = 4096` and no RoPE scaling
(confirmed in the upstream HF config and GGUF header). This is a hard architectural limit — no
long-context variant exists and RoPE extension degrades tool-calling quality. Use gpt-oss-120b,
Inkling, or Nemotron-3-Ultra for long-context ChemGraph workflows.

The KV cache is small vs weights (few KV heads), so max context fits the listed tile counts with
headroom. For Nemotron-3-Ultra (hybrid Mamba2 + MoE), only the 12 attention layers carry
context-scaling KV (kv_heads=2), so KV at max context is only ~3 GB.

Scripts / config:
- `scripts/aurora/build_llamacpp_sycl.pbs`: **build llama.cpp with the SYCL backend** — there is no
  facility-wide llama.cpp module on Aurora, so users build it once. Self-contained (Aurora oneapi/
  cmake/ninja modules + system git, no conda); merges Inkling PR #25731 so one build serves all four
  models. Portable output at `$HOME/llamacpp-sycl/build/bin` (the serve scripts' default `BIN`).
- `scripts/aurora/serve_llamacpp_maxctx.sh`: unified full-XPU max-context serve; selects tiles, GGUF,
  context, and alias from the model key (`gpt-oss-120b|nemotron-3-ultra|inkling|nemotron-4-340b`).
- `scripts/aurora/two_node_inkling.pbs`, `scripts/aurora/two_node_nemotron_ultra.pbs`: two-node PBS
  (`select=2`); LLM on node 0 (SSH launch), ChemGraph on node 1, via intra-cluster IP.
- `scripts/aurora/chemgraph_aurora_env.sh`: sets `AURORA_BASE_URL` from `ENDPOINT.txt`.
- Configs: `config/aurora_gpt_oss.toml`, `config/aurora_inkling.toml`,
  `config/aurora_nemotron_ultra.toml`, `config/aurora_nemotron4.toml`.
- All four ids registered in `supported_aurora_models`.

## Related issues

None.

## Type of change

- [x] Bug fix — invalid `calculator_type` error message misleading tool-calling agents
- [x] New feature — `aurora:` LLM provider + full-XPU llama.cpp serving recipes (4 models)
- [x] Docs — `docs/aurora_recipes.md` (recipes + llama.cpp build + known caveats),
      `docs/running_local_models.md` (Aurora section), mkdocs nav

## How was this tested?

**Calculator fix** — regression test added
(`tests/test_calculators.py::test_invalid_calculator_type_error_lists_accepted_values`). Also verified
live: with the fix, a tool-calling agent that passed `"EMTCalc"` self-corrected to `"emt"` on the next
call and completed the EMT optimization successfully.

**`aurora:` provider** — 13 hermetic tests in `tests/test_aurora_endpoints.py` covering prefix
stripping, base URL resolution (flat + nested config, env var override, default fallback),
`load_aurora_model` construction, `load_chat_model` dispatch, and `LLMSettings` TOML extraction. No
network required.

**End-to-end on Aurora — all four models validated** (ALCF `capacity` queue, 4-node parallel job):
each model ran co-located on one node (LLM full-XPU on its tile group + ChemGraph scientific workload
on the same node using the free tiles + idle CPU socket). All four completed an EMT geometry
optimization via the `aurora:` provider — `smiles_to_coordinate_file` → `run_ase` → converged,
energy reported — with `overall_rc=0`.

| Model | Context served | ChemGraph result |
|-------|---------------|-----------------|
| gpt-oss-120b | 131 072 | ✅ converged, 1.879 eV |
| Nemotron-3-Ultra | 262 144 | ✅ converged |
| Inkling | 131 072 | ✅ converged |
| Nemotron-4-340B | 4 096 (model max) | ✅ converged |

Two issues found and fixed during testing: (a) ChemGraph's 30s init probe timed out on the first
request at max context → added a pre-warm request before ChemGraph connects; (b) Inkling OOM at
131 072 with `--parallel 4` → switched to `--parallel 1` (single serve, matching the recipe intent).

**CI gate on `feature/aurora-llm-inference`:**
```
ruff check .                      # all checks passed
pytest tests/ -k "not tblite"    # 477 passed, 29 skipped
```

**Two-node PBS scripts** — bash syntax validated (`bash -n`). Two-node design is derived from the
validated single-node recipes and the established two-node SSH pattern used across the
alcf-aurora-llm campaign.

## Checklist

- [x] Branched off the latest `main` and targets `main`
- [x] PR is focused on a single logical change (split if it grew large)
- [x] `ruff check .` passes
- [x] `pytest tests/ -k "not tblite"` passes (plus extras tests if Academy/backends touched)
- [x] Added/updated tests for the change
- [x] Updated docs / README for any user-facing change
