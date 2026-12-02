## Summary

Adds a first-class **`aurora:`** LLM provider for ALCF Aurora on-node inference servers
(llama.cpp SYCL `llama-server` or vLLM-XPU) that expose an OpenAI-compatible `/v1` endpoint. This lets
ChemGraph agents run against a model served on the same Aurora node (or via an SSH tunnel from a login
node), analogous to the existing `alcf:` provider.

## Motivation

ALCF Aurora can host large open-weight models on-node with an OpenAI-compatible endpoint. Before this
change, using one required the generic unknown-model fallback plus `VLLM_BASE_URL`, with no discovery
(`chemgraph models`) or config support. `aurora:` makes this a supported, documented path.

## What's included

- `models/aurora_endpoints.py`: `load_aurora_model()` → `ChatOpenAI`. Strips the `aurora:` prefix
  (the remainder is the served model id / `--alias` / `--served-model-name`); resolves base_url from
  the explicit arg, `AURORA_BASE_URL`, `[api.aurora].base_url`, then `AURORA_DEFAULT_BASE_URL`; api_key
  defaults to `"dummy"` (these servers usually don't enforce auth).
- `models/supported_models.py`: `supported_aurora_models` (discovery-only list) + `AURORA_DEFAULT_BASE_URL`,
  added to `all_supported_models`. Dispatch is by prefix, so any served id also works.
- `models/loader.py` and `agent/llm_agent.py`: `aurora:` dispatch branch.
- `utils/config_utils.py`: `[api.aurora].base_url` resolution (nested + flat).
- `config.toml`: `[api.aurora]` section.
- `docs/running_local_models.md`: usage section.
- `tests/test_aurora_endpoints.py`: 12 hermetic tests (no network).

## Notes

- The selected model must support OpenAI tool calling (ChemGraph is tool-driven).
- Compute nodes have no public IP and the address changes per job, so base_url is normally set per run
  (co-located `127.0.0.1` or a tunnel).

## Testing

- `ruff check .` — clean.
- `pytest tests/ -k "not tblite"` — 476 passed, 29 skipped.
- Live end-to-end on Aurora: `chemgraph run --model aurora:gpt-oss-120b` against a co-located
  `llama-server` completed a tool-using EMT geometry optimization (converged, energy reported).
