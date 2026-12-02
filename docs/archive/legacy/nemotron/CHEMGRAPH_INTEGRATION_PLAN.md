# ChemGraph × Aurora LLM Inference — Integration Plan

Integrate our Aurora on-node LLM inference (llama.cpp SYCL `llama-server`, OpenAI-compatible `/v1`;
optionally vLLM-XPU) as an LLM provider/back-end for ChemGraph's agent workflows.

Repos:
- ChemGraph: `/lus/flare/projects/MatSciAI/xiaoliyan/workdir/ChemGraph` (LangGraph/LangChain agent).
- Inference: `/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/nemotron`
  (validated `llama-server` recipes: single-serve + 3× data-parallel + LB → one `/v1` endpoint).

---

## 1. How ChemGraph selects an LLM (verified)

- Default workflow `single_agent`: `ChemGraph.__init__` (`src/chemgraph/agent/llm_agent.py:299-377`)
  dispatches by `model_name` (openai/argo/ollama/alcf/anthropic/gemini/groq/codex/openrouter).
- **Generic OpenAI-compatible fallback already exists** (`llm_agent.py:343-377`): for any *unknown*
  `model_name`, it builds a raw `langchain_openai.ChatOpenAI` using
  `base_url = os.getenv("VLLM_BASE_URL", base_url)` and
  `api_key = os.getenv("OPENAI_API_KEY", api_key or "dummy_vllm_key")`. It only raises
  `ValueError` if **no** base_url is available.
- CLI/TOML flow: `--model` / `[general].model` → model_name; `--base-url` /
  `get_base_url_for_model_from_flat_config` → base_url (`cli/main.py:482-484`,
  `utils/config_utils.py:142-181`). A custom (unlisted) model id falls through to
  `[api.openai].base_url` (`config_utils.py:181`).
- `academy` path uses `LLMSettings(provider="openai_compatible_tools", base_url, model, api_key)` +
  `run_turn`/`_load_turn_llm` (`agent/turn.py:266-300`) — same ChatOpenAI fallback with `VLLM_BASE_URL`.
- **Hard requirement: tool calling.** ChemGraph is tool-driven; the endpoint must implement OpenAI
  function/tool calling. (ALCF Metis/SambaNova is explicitly excluded for lacking it —
  `supported_models.py`.) `llama-server --jinja` supports tool calls for tool-capable models.

**Conclusion:** basic integration needs **no source changes** — point ChemGraph at our `/v1` via
`--base-url` + a custom `--model`, or `VLLM_BASE_URL`. First-class provider support is optional polish.

---

## 2. Integration options (incremental, smallest first)

### Option A — Zero-code: env / CLI base_url (validate first) ⭐ start here
Run our `llama-server` (from the nemotron kit), then:
```bash
export VLLM_BASE_URL="http://<node_ip>:8000/v1"    # or use --base-url
export OPENAI_API_KEY="dummy"                        # llama-server ignores auth
chemgraph run --model nemotron-4-340b --base-url "$VLLM_BASE_URL" \
  -q "Build water from SMILES O, optimize with EMT, report the energy."
```
- Uses the existing generic fallback. `--model` must match `llama-server --alias` (served name).
- Proves the end-to-end path (agent → tools → our model) before any code.
- Deliverable: a `config.toml` snippet + a wrapper doc; NO ChemGraph edits.

### Option B — First-class `aurora:` provider (clean, upstreamable)
Add a provider so `chemgraph models` lists it and users don't need env tricks:
- `src/chemgraph/models/aurora_endpoints.py`: `load_aurora_model(model_name, base_url, api_key)` →
  `ChatOpenAI` (mirror `alcf_endpoints.py`; strip `aurora:` prefix; base_url from
  `AURORA_BASE_URL`/config/`ENDPOINT.txt`; api_key default `"dummy"`).
- Register `supported_aurora_models` + `AURORA_DEFAULT_BASE_URL` in `supported_models.py`.
- Wire dispatch in `models/loader.py` and `agent/llm_agent.py` (`aurora:` prefix branch).
- Add `[api.aurora]` to `config.toml` + `get_base_url_for_model_from_flat_config`.
- Tests (hermetic, no network): loader returns ChatOpenAI with right base_url/model; `chemgraph
  models` lists aurora ids. Follows AGENTS.md (lazy imports, small PR, ruff+pytest).

### Option C — Endpoint auto-publish glue (ops convenience)
Our serving job writes `serve*/ENDPOINT.txt` (node IP changes per job). Add a tiny helper to read it:
- `scripts/aurora/chemgraph_env.sh`: `export VLLM_BASE_URL=$(grep '^url=' ENDPOINT.txt|cut -d= -f2)`.
- Optional: `chemgraph run --config` snippet that points `[api.aurora].base_url` at the tunnel.
- Covers the "node changes each run" reality (SSH tunnel from UAN; compute nodes have no public IP).

### Option D — MCP-side (out of scope for LLM integration)
ChemGraph can also *serve* tools via MCP or consume MCP tools; unrelated to swapping the LLM back-end.
Note only: our LLM integration is orthogonal to MCP.

---

## 3. Recommended path & sequencing

1. **Phase 0 — feasibility (Option A):** run `llama-server` (Nemotron-4-340B or gpt-oss GGUF) on a
   debug node, reach it from a ChemGraph run via `--base-url`, confirm a **tool-using** query works
   (EMT water optimize). Verify tool-call reliability of the chosen model — this is the make-or-break.
2. **Phase 1 — provider (Option B):** if Phase 0 tool calling is reliable, add the `aurora:` provider +
   config + tests as one small PR (per AGENTS.md). Keeps the zero-code path working too.
3. **Phase 2 — ops glue (Option C):** ENDPOINT.txt → env helper + docs (`running_local_models.md`
   "Advanced OpenAI-compatible endpoints" already anticipates this).
4. **Phase 3 — HPC co-location (optional):** a PBS recipe that launches `llama-server` (DP) AND runs
   ChemGraph against `127.0.0.1:8000` on the same node — self-contained on-node agent+LLM.

Model choice for the agent: prefer a **strong tool-calling** model. Candidates already on disk/served:
gpt-oss-120b (good tool use), Nemotron-4-340B, Nemotron-3-Ultra. Validate tool-call fidelity per model
(smaller/aggressively-quantized models emit worse tool schemas — see `running_local_models.md`).

---

## 4. Risks / open questions

- **Tool-calling fidelity** on llama.cpp `--jinja` for our specific GGUFs/quants — must be tested
  (Phase 0). If a model won't emit clean tool_calls, it can't drive ChemGraph workflows.
- **Endpoint reachability:** compute nodes have no public IP → ChemGraph must run on-node (127.0.0.1),
  on another Aurora node (intra-cluster IP), or via SSH tunnel from a UAN. Endpoint moves each job.
- **Throughput vs agent latency:** agent runs are low-concurrency, latency-sensitive → the single-serve
  recipe (low TTFT) is the right default; DP is for many concurrent agents.
- **Context length / max_tokens:** ChemGraph sets `max_tokens=4000-6000`; ensure `llama-server -c` and
  per-slot ctx are large enough for tool-heavy prompts.
- **Upstream fit:** ChemGraph is an ANL repo (Apache-2.0, PR workflow, no dev branch). Option B should
  be a small, tested, focused PR. Option A/C need no upstream changes.

## 5. Concrete first deliverables (Phase 0)
- `chemgraph_aurora.md` (in our nemotron repo or ChemGraph docs): the exact `llama-server` launch +
  `chemgraph run --base-url` commands + tunnel instructions.
- A Phase-0 smoke: one EMT tool-using query through our endpoint, transcript saved as evidence.
- Decision memo: which served model(s) pass tool-calling reliability → gate for Phase 1.

---

## 6. PHASE 0 RESULT ✅ (2026-08-20, job 8767655)

**Outcome: integration works end-to-end.** ChemGraph `single_agent` drove multi-step chemistry tools
through our Aurora llama.cpp `llama-server`, co-located on one debug node (127.0.0.1, no tunnel).

Setup (co-located, `chemgraph-integration/phase0_colocated_debug.pbs`):
- `llama-server` = gpt-oss-120b MXFP4 GGUF, 1 tile, `-ncmoe 99 --no-mmap --jinja`, port 8080.
- ChemGraph venv `/lus/flare/projects/MatSciAI/xiaoliyan/software/venvs/chemgraph` (chemgraph 0.6.0).
- `chemgraph run --model gpt-oss-120b --base-url http://127.0.0.1:8080/v1` (+ `VLLM_BASE_URL`,
  `OPENAI_API_KEY=dummy`). **No ChemGraph source changes** — used the existing generic
  OpenAI-compatible fallback (`llm_agent.py:343-377`).

Evidence:
1. **Raw tool-call probe**: `finish_reason: tool_calls`, clean `get_weather({"city":"Paris"})` — the
   endpoint emits valid OpenAI tool calls (prefill ~66 tok/s, decode ~37 tok/s for gpt-oss on 1 tile).
2. **ChemGraph agent loop** (query: build water from SMILES, EMT-optimize, report energy):
   - ✅ called `smiles_to_coordinate_file(smiles="O")` → wrote `cg_logs/water.xyz` (3 atoms);
   - ✅ called `run_ase(driver=opt, optimizer=bfgs, calculator=EMTCalc, ...)`.
   - CLI exit rc=0; ChemGraph loaded `ChatOpenAI` at the custom endpoint successfully.

Nuance (ChemGraph-side, not the endpoint): the model passed `calculator_type: "EMTCalc"` but the
schema requires `"emt"` (`schemas/calculators/emt_calc.py:48`). ChemGraph's error lists **class names**
(`['MaceCalc','EMTCalc']`), which misled the model into retrying the same wrong value. This is a
tool-schema/error-ergonomics + model-fidelity issue, exactly the risk flagged in §4.

**Fixes / follow-ups for Phase 1:**
- Prefer a query that names the calculator as `emt`, or improve ChemGraph's error to show the accepted
  `calculator_type` literal (`"emt"`) rather than the class name (upstream-able ergonomics fix).
- gpt-oss-120b **passes tool-calling fidelity** (emits valid tool_calls, chains tools); it's the
  recommended agent model. Re-test Nemotron-4-340B / Nemotron-3-Ultra for tool-call fidelity before
  using them as the agent LLM.

**Gate decision: PASS.** Proceed to Phase 1 (first-class `aurora:` provider) — the transport, tool
calling, and agent wiring are proven. Artifacts: `chemgraph-integration/logs/{phase0.out,
llama_server.out,chemgraph_run.out}`, `chemgraph-integration/cg_logs/water.xyz`.

---

## 7. PHASE 1 COMPLETE ✅ (2026-08-20, job 8767759)

Two focused ChemGraph changes (each its own branch, ruff + hermetic tests green), live-verified together.

### Change 1 — first-class `aurora:` provider (branch `feature/aurora-inference-provider`)
- `models/aurora_endpoints.py`: `load_aurora_model()` → `ChatOpenAI`; `aurora:` prefix stripped;
  base_url from arg / `AURORA_BASE_URL` / `[api.aurora]` / `AURORA_DEFAULT_BASE_URL`; api_key defaults
  to `"dummy"`.
- `supported_models.py` (`supported_aurora_models`, `AURORA_DEFAULT_BASE_URL`), `loader.py` +
  `agent/llm_agent.py` (prefix dispatch), `config_utils.py` (`[api.aurora]` base_url), `config.toml`,
  `docs/running_local_models.md`, `tests/test_aurora_endpoints.py` (12 tests, no network).
- Prefix-routed: any served model id works; the list is discovery-only (`chemgraph models`).

### Change 2 — calculator_type error ergonomics (branch `fix/calculator-type-error-message`)
- `schemas/ase_input.py`: invalid `calculator_type` now lists the **accepted field values**
  (e.g. `'emt', 'mace_mp', ...`) instead of only class names, so tool-calling agents self-correct.
- Regression test in `tests/test_calculators.py`.

### Live verification (both changes, branch `test/aurora-phase1-verify`)
`chemgraph run --model aurora:gpt-oss-120b` (only `AURORA_BASE_URL` set) against a co-located
`llama-server` (gpt-oss-120b, `--jinja`):
1. `aurora:` provider dispatched correctly to our endpoint (no `--base-url` needed). ✅
2. Agent tried `calculator_type:"EMTCalc"` → got the **new** error listing `'emt'` → **self-corrected to
   `"emt"`** → EMT/BFGS optimization **converged in 4 steps, final energy 1.879 eV**, `water_opt.json`
   written. ✅ (This is exactly the Phase-0 loop, now fixed.)

Evidence: `chemgraph-integration/logs/{phase1.out,phase1_chemgraph_run.out}`,
`chemgraph-integration/cg_logs_phase1/{water.xyz,water_opt.json}`.

### PR readiness (per ChemGraph AGENTS.md)
- Two small, focused branches off `main` (~60 + ~30 lines); lazy imports; hermetic tests; ruff clean.
- Open as **two separate PRs**: `feature/aurora-inference-provider` and
  `fix/calculator-type-error-message`. Run the full CI gate (`ruff check .`,
  `pytest tests/ -k "not tblite"`) in the ChemGraph venv before opening.
- `test/aurora-phase1-verify` is a local merge for live testing only — do not push it.

### Next (Phase 2/3, optional)
- Phase 2: `ENDPOINT.txt` → `AURORA_BASE_URL` helper + tunnel doc for cross-node use.
- Phase 3: PBS that launches DP `llama-server` + ChemGraph on one node (self-contained agent+LLM).
- Re-test Nemotron-4-340B / Nemotron-3-Ultra tool-call fidelity before using them as the agent LLM.
