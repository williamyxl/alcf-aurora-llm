# Poster Talking Points — Local LLM Inference on ALCF Aurora

*Section: ~1/5 of the poster. Audience: HPC + computational-science researchers.*

---

## One-line pitch

> **We stood up production-grade, OpenAI-compatible LLM inference entirely on ALCF Aurora GPUs
> (Intel Data Center GPU Max / PVC) — no cloud, no NVIDIA — and wired it into a scientific agent
> (ChemGraph) that runs chemistry calculations from natural language.**

---

## Why this matters (motivation)

- **Data stays on-prem.** Sensitive / large scientific data never leaves the facility — the LLM runs
  next to the data on the same filesystem and nodes.
- **No per-token cloud cost.** Leadership-class GPUs already allocated; inference is "free" capacity.
- **Aurora is an Intel-GPU machine.** Most open LLM tooling targets NVIDIA/CUDA. We made the mainstream
  stacks (vLLM, llama.cpp) run on the **XPU/SYCL** backend — a non-trivial port.
- **Agentic science.** The endpoint drives a tool-calling agent that runs real DFT/MD/force-field jobs,
  not just chat.

---

## What we deployed (the numbers)

| Model | Params | Engine | Aurora footprint | Peak throughput |
|-------|--------|--------|------------------|-----------------|
| **gpt-oss-120b** | 120B (MXFP4) | vLLM 0.15 (XPU) | 3× TP=4 = 12 tiles / node | **~4565 tok/s** aggregate, ~36 req/s |
| Nemotron-3-Ultra | 550B MoE | llama.cpp SYCL | full-XPU, 6 tiles | ~5.8 tok/s single-stream |
| Nemotron-4-340B | 340B dense | llama.cpp SYCL | full-XPU, 6 tiles | ~2.3 tok/s single-stream |
| Inkling | (MoE) | llama.cpp SYCL | 8-tile pure GPU | ~6.7 tok/s |

- **1 Aurora node = 6 GPUs × 2 tiles = 12 tiles, ~64 GB HBM each.**
- Production endpoint: **gpt-oss-120b**, one node, 24 h `capacity` job, unified OpenAI API.
- Max context served: **131072 tokens** (gpt-oss native max).

---

## How it works (the architecture in words)

1. **One PBS job** on a single Aurora node launches **3 independent vLLM engines**, each tensor-parallel
   across 4 tiles (one engine per pair of GPUs).
2. A tiny **round-robin load balancer** fronts all 3 engines → clients see **one OpenAI-compatible
   endpoint** (`/v1/chat/completions`). Two-level concurrency: LB fans out requests, each engine
   continuous-batches internally (128-way).
3. **Access:** intra-cluster nodes hit the endpoint directly; laptops reach it via a two-hop SSH tunnel
   (laptop → login node → compute node — compute nodes have no public IP).
4. **Agent integration:** **ChemGraph** (LangGraph chemistry agent) added a first-class `aurora:`
   provider. A natural-language query → the model emits OpenAI **tool calls** → ChemGraph runs the tool
   (e.g. build molecule from SMILES, EMT/DFT geometry optimization) → result returned to the model.

---

## Key technical wins (talking points at the poster)

- **Ported vLLM + llama.cpp to Intel XPU (SYCL).** IPEX Marlin MXFP4 MoE kernels on PVC; pure-Triton
  Mamba2 kernels for hybrid models. No CUDA anywhere.
- **Data-parallel > tensor-parallel for throughput here.** 3× TP=4 replicas beat one big TP=12 by
  ~5–9× at high concurrency (KV-head sharding caps clean TP at ≤8; DP sidesteps it).
- **Model-specific gotchas solved:**
  - gpt-oss needs `--tool-call-parser openai` + a cached `openai_harmony` tiktoken vocab.
  - Must set **only** `ZE_AFFINITY_MASK` per engine — forcing `ONEAPI_DEVICE_SELECTOR` crashes the JIT.
  - Nemotron-3-Ultra's non-gated relu² MoE has **no vLLM-XPU kernel** → llama.cpp is the only path.
  - Nemotron-4-340B is hard-capped at **4096 context** (model architecture, not a bug).
- **End-to-end validated:** all 4 models ran a co-located agent workflow (LLM + science on one node,
  free tiles + idle CPU for the calculation) — geometry optimizations converged, `rc=0`.

---

## Impact / takeaway

> **Aurora can be an on-prem, OpenAI-compatible LLM inference platform for agentic science — the same
> node hosts the model and the calculation it drives.** Recipes are reproducible PBS scripts; the
> ChemGraph provider is upstream-ready.

---

## Anticipated questions (prep)

- *"Why not just use the cloud / an API?"* → data locality, cost, no external dependency, and we can
  co-locate the LLM with the simulation on the same node.
- *"How fast vs an H100?"* → single-stream is modest (Intel GPU + quantized), but **aggregate
  throughput on one node is production-grade (~4.5k tok/s)**; the sweet spot is many concurrent
  agent/screening requests, not one fast chat.
- *"Tool calling reliability?"* → gpt-oss-120b emits clean OpenAI tool calls; we added an error-message
  fix so agents self-correct malformed tool args.
- *"Can others use it?"* → yes: one `qsub`, read `ENDPOINT.txt`, point any OpenAI SDK at it.

---

## Numbers to memorize for the booth

- **120B** model, **12 tiles**, **1 node**, **~4565 tok/s**, **131k** context, **OpenAI-compatible**.
- **4 models** served on Aurora XPU; **0** lines of CUDA.

---

## Diagram prompt (for GPT-5.6 Luna)

Paste the following to generate the poster workflow figure:

> **Create a clean, poster-quality horizontal workflow diagram titled "On-Prem Agentic LLM Inference on
> ALCF Aurora."** Use a professional HPC style: rounded rectangles, clear arrows, a muted blue/teal +
> orange accent palette, generous whitespace, legible sans-serif labels, no clutter.
>
> Show this left-to-right flow, grouped into three labeled zones:
>
> **Zone 1 — "User / Agent" (left):**
> - A box "Researcher" → box "ChemGraph agent (natural-language query)".
> - An arrow labeled "OpenAI-compatible /v1 API (tool calls)" pointing right into Zone 2.
> - Below, a small "Laptop" icon with a dashed arrow "SSH tunnel via login node" into Zone 2.
>
> **Zone 2 — "ALCF Aurora — 1 compute node (12 GPU tiles)" (center, the biggest box):**
> - At the entry, a box "Load Balancer (round-robin, :8000)".
> - It fans out with 3 arrows to three identical stacked boxes:
>   "vLLM engine 0 — TP=4 (tiles 0–3)", "vLLM engine 1 — TP=4 (tiles 4–7)",
>   "vLLM engine 2 — TP=4 (tiles 8–11)". Each labeled "gpt-oss-120b (MXFP4)".
> - Under the three engines, a thin bar labeled "6× Intel Data Center GPU Max (PVC) = 12 tiles · SYCL/XPU · no CUDA".
> - A small side box "Aggregate ≈ 4565 tok/s, 131k context".
>
> **Zone 3 — "Scientific Tools (same node)" (right):**
> - Arrow from an engine labeled "tool call" into a box "ASE / RDKit / DFT · MD · force fields".
> - That box uses "free GPU tiles + idle CPU sockets" (small label).
> - A return arrow "results" loops back to the ChemGraph agent in Zone 1 (a feedback loop).
>
> At the bottom, a caption strip: "Single PBS job · capacity queue · OpenAI-compatible endpoint ·
> LLM and simulation co-located on one Aurora node."
>
> Make the three vLLM engines visually identical (data-parallel replicas), emphasize the single
> unified API in front of them, and make the feedback loop (agent ⇄ model ⇄ tools) obvious.
> 16:9 landscape, high resolution, suitable for a printed research poster.

*(If a simpler figure is preferred, ask Luna for "just the Aurora node internals: LB → 3 vLLM TP=4
engines over 12 tiles" as a standalone panel.)*
