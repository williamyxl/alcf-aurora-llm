# Recipe: run the same ChemGraph task with Ollama vs vLLM serving gpt-oss-120b

Same task, two serving backends. Both expose an LLM to ChemGraph; the difference is the server and,
crucially, the hardware each can actually use.

Sample task (tool-using, deterministic):
```
Build water from SMILES O, optimize it with EMT, and report the final energy.
```

> **Aurora reality check.** Ollama has **no Intel XPU backend** (CUDA/Metal/CPU only) and is **not
> installed on Aurora**, so on an Aurora node it would run gpt-oss-120b on **CPU** (very slow, minutes
> per response). The XPU-accelerated path on Aurora is **vLLM (TP=2)**. Use Ollama on a CUDA
> workstation/laptop, or on Aurora CPU only as a functional (not performance) comparison.

---

## A) Ollama serving gpt-oss-120b

Ollama ships a `gpt-oss:120b` tag (MXFP4, ~65 GB; needs a large-VRAM GPU or lots of RAM on CPU).

### A.1 Start Ollama and pull the model
```bash
# install: https://ollama.com/download  (Linux: curl -fsSL https://ollama.com/install.sh | sh)
ollama serve &                     # serves OpenAI-compatible API on http://localhost:11434
ollama pull gpt-oss:120b
ollama list
```

### A.2 Point ChemGraph at it
`gpt-oss:120b` is not in ChemGraph's curated `supported_ollama_models` (only `llama3.1`/`llama3.2`), so
use one of these:

- **Simplest — the OpenAI-compatible route** (Ollama exposes `/v1`), via the generic fallback:
  ```bash
  export VLLM_BASE_URL="http://localhost:11434/v1"   # generic OpenAI-compatible endpoint
  export OPENAI_API_KEY="ollama"                      # any non-empty value; Ollama ignores it
  chemgraph run --model gpt-oss:120b \
    --base-url "http://localhost:11434/v1" \
    --workflow single_agent --output last_message \
    -q "Build water from SMILES O, optimize it with EMT, and report the final energy."
  ```
- **Or register it as an Ollama model** (native `ChatOllama`, port 11434): add `"gpt-oss:120b"` to
  `supported_ollama_models` in `src/chemgraph/models/supported_models.py`, then:
  ```bash
  chemgraph run --model gpt-oss:120b -q "<task>"      # base_url from [api.local] (localhost:11434)
  ```

### A.3 Notes
- Tool calling: use a recent Ollama (tool-calling support) so gpt-oss emits OpenAI `tool_calls`;
  otherwise ChemGraph can't execute chemistry tools.
- Hardware: on CPU this is functional but slow; on a single 80 GB GPU it fits at MXFP4.

---

## B) vLLM serving gpt-oss-120b on Aurora (TP=2, one GPU = 2 tiles) — the validated recipe

Uses the `aurora:` provider and the committed launch script
(`ChemGraph/scripts/aurora/serve_gpt_oss_vllm_tp2.pbs`). Runs entirely on the XPU (IPEX Marlin MXFP4).

### B.1 Start the endpoint (on an Aurora compute node)
```bash
cd /path/to/ChemGraph
qsub -q debug-scaling -l select=1 scripts/aurora/serve_gpt_oss_vllm_tp2.pbs
# writes ENDPOINT.txt (url=http://<node_ip>:8000/v1, model aurora:gpt-oss-120b)
```
The script already: pins one GPU's 2 tiles (TP=2, no ZE_AFFINITY_MASK), sets the ALCF proxy +
`no_proxy` (so openai_harmony can fetch its vocab), and serves with
`--enable-auto-tool-choice --tool-call-parser openai` (structured tool calls).

### B.2 Point ChemGraph at it
```bash
# co-located on the same node, or via SSH tunnel from a login node:
source scripts/aurora/chemgraph_aurora_env.sh ENDPOINT.txt   # exports AURORA_BASE_URL
chemgraph run --model aurora:gpt-oss-120b \
  --workflow single_agent --output last_message \
  -q "Build water from SMILES O, optimize it with EMT, and report the final energy."
```
Or with the bundled config:
```bash
chemgraph run --config config/aurora_gpt_oss.toml -q "<task>"
```

### B.3 Measured (validated)
- vLLM TP=2 on one Aurora GPU: generation ~27–30 tok/s, prefill ~1288 tok/s, TTFT ~68 ms.
- End-to-end: ChemGraph completed the EMT optimization (tool calls emitted + executed, RC=0).

---

## Side-by-side

| | Ollama (A) | vLLM on Aurora (B) |
|---|---|---|
| ChemGraph model id | `gpt-oss:120b` (via `--base-url` or added to ollama list) | `aurora:gpt-oss-120b` (first-class provider) |
| Endpoint | `http://localhost:11434/v1` | `http://<node>:8000/v1` (write to ENDPOINT.txt) |
| Hardware | CUDA GPU / Metal / **CPU** (no Intel XPU) | **Aurora XPU**, TP=2 = one GPU (2 tiles) |
| On Aurora? | not installed; CPU-only if built → slow | native, validated |
| Tool calling | needs recent Ollama | `--enable-auto-tool-choice --tool-call-parser openai` |
| Speed (120b) | fast on 80 GB GPU; very slow on CPU | ~27–30 tok/s decode |
| Best for | quick local dev on a CUDA box | Aurora production / accelerated inference |

**Bottom line:** identical `chemgraph run ... -q "<task>"` command; only `--model`/`--base-url` differ.
For Aurora, use **B (vLLM TP=2)** for real performance; use **A (Ollama)** for local development on a
CUDA machine.
