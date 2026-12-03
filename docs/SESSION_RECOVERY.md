# Session recovery: LLM serving on one Aurora node

Purpose: let a new session (person or agent) continue without the earlier conversation. Read this file first, then the file it points to for the topic at hand. Facts below were checked on the dates given; anything that can change (queue, disk, running jobs) has the command that shows the current state next to it. Where this file and `RESULTS.md` disagree about a measurement, `RESULTS.md` is right.

State recorded: 2026-12-03 03:14 UTC. Repository `main` = `origin/main` = `e7c0b8a`, 44 commits, no uncommitted tracked changes.

## 1. What this repository is
Recipes, launchers, tests, tools and measured results for serving open-weight US-made LLMs on one Aurora node (12 Intel Max 1550 tiles x 64 GB HBM, 2 sockets) with vLLM 0.26.1 from `module load frameworks/2026.1.0`, plus llama.cpp SYCL builds for models vLLM cannot load. The goal is tok/s (prefill and generation) and TTFT, and a serving path that uses the measured-best settings by default.

Scope rules set by the owner (do not break them):
- Only models made by a US developer. NVIDIA Nemotron counts as US-made. No Qwen, DeepSeek, Kimi, GLM, Mistral and similar models, and no US-branded fine-tunes of them. No Llama 4.
- **No accuracy-benchmark work, code, results or mentions of the separate accuracy project in this repository, its history or its docs.** `common/tools/check.sh` enforces this (one old commit, `7fa9dcc`, is the single allowed exception because rewriting it would need another force-push).
- Write only inside this directory (`/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm`). Do not edit other projects under `workdir/`.
- Do not delete weights or data without an explicit approval naming the checkpoint.
- Commit only when asked; pushing has been done together with commits when the owner asked for "commit".

## 2. Where things are
| Need | File |
|---|---|
| All measured results, by topic and model (no dates) | `docs/RESULTS.md` |
| Model catalog: what runs, serve key, layout, drafters, what does not run | `docs/MODELS.md` |
| Versions, env switches, kernel overlays, hardware facts | `docs/ENGINES.md` |
| Campaign plan, decisions of the owner, outcome of each phase | `docs/202612_plan.md` |
| Archived first-campaign notes and early plans | `docs/archive/` (index in `docs/archive/README.md`) |
| Per-model recipes and READMEs | `gpt-oss-120b/`, `laguna-s-2.1/`, `nemotron-3-super/`, `nemotron-3-ultra/`, `nemotron-3-5-super-vl/`, `nemotron-3-5-bolt-74b/`, `nemotron-4-340b/`, `inkling/`, `beam-1.0/`, `muse-spark-open/` |
| Per-model engine settings (single source) | `common/vllm/models.sh` |
| Shared engine launcher | `common/vllm/engines.sh` |
| Serving endpoint | `common/vllm/serve_api.sh`, job `common/vllm/jobs/serve.pbs` |
| Repository checks | `common/tools/check.sh` |

## 3. Environment and where state lives
- Repository: `/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm`, remote `https://github.com/williamyxl/alcf-aurora-llm` (SSH `git@github.com:williamyxl/alcf-aurora-llm.git`), branch `main`. PBS account `MatSciAI`, queues `debug`, `debug-scaling` (59 minutes), `capacity` (long jobs, shared).
- `common/env.sh` sets paths and the environment (`vllm_env`, `vllm_overlays`, `vllm_cache`); `DATA` defaults to `./data`, `LOGS` to `./logs`. `PYTHONNOUSERSITE=1` is set there on purpose (a pip-installed triton in the user site shadows the framework's and breaks vLLM; see `laguna-s-2.1/vllm/ROOT_CAUSE_triton_shadowing.md`).
- **Untracked state** (gitignored, not recoverable from git): `data/store` (weights), `data/models` (links), `data/overlay` (kernel overlays and the transformers overlay), `data/llamacpp` (builds), `data/tiktoken`, `logs/` (every benchmark log; the tables in `RESULTS.md` were generated from these), and the two upstream checkouts `sglang/` and `sgl-kernel-xpu/` (git submodules, `git submodule update --init` fetches them; no recipe or result uses SGLang).
- Allowlist `.gitignore`: it ignores everything not named. A new file or directory type must be added there or it never reaches git (this hid `.gitmodules` once).

### Second working copy that shares this data
`/lus/flare/projects/MatSciAI/xiaoliyan/workdir/ChemGraph/aurora_llm/page_test/alcf-aurora-llm` is a clone of this repository (same commit `e7c0b8a`, own `logs/`, own `data/models`) whose `data/store` and `data/overlay` are **symlinks into this repository's `data/`**. It belongs to another project; do not edit it. Consequence: deleting or moving anything under this repository's `data/store` or `data/overlay` can break it. At the time of writing a job from that copy was running (section 5).

## 4. How to do the common things
Run `common/tools/check.sh` before every commit (`--fast` skips the slow mock-server tests; the full run takes about two minutes and must be run from a shell with a long timeout or in the background). It needs no GPU or network.

| Task | Command |
|---|---|
| Serve a model (endpoint URL goes to `logs/ENDPOINT.txt`) | `qsub -N api -v REPO=$PWD,KEY=<key> common/vllm/jobs/serve.pbs` (keys: `common/vllm/models.sh`; `EAGER=1 BATCHED=` restores the old eager path; `POLICY=sticky\|length\|least`; `SPEC=<json>` adds a drafter) |
| Acceptance of the serving path (start endpoint, chat / JSON / tool-call check, load through the balancer) | `qsub -N acc -v REPO=$PWD,KEYS=a+b,LEVELS=1+16+64,MODES=lb+direct,REPEATS=3,PROMPT_MODE=same common/vllm/jobs/accept.pbs` |
| Eager vs graph per model, with repeats | `qsub -N gc -v REPO=$PWD,KEYS=a+b common/vllm/jobs/graph_check.pbs` |
| One model, several engine variants side by side | `common/vllm/jobs/perf_sweep.pbs` with a variants file from `common/vllm/sweeps/` |
| Several TP8 variants in one capacity job | `common/vllm/jobs/perf_chain.pbs` (walltime on the qsub line) |
| Routing policies on multi-turn sessions | `common/vllm/jobs/route.pbs`, `compare.pbs` |
| Tables from raw logs | `common/tools/graph_table.py`, `accept_table.py`, `perf_table.py` |
| Download weights (login node only; resumable) | `common/tools/download_us_models.sh A\|B`, `download_drafters.sh`, per-model `download*.sh` |
| Retry a submission until the per-user queue limit lets it in | `common/vllm/submit_when_free.sh` (use a launcher script file, not `pkill -f` with a pattern that matches your own shell) |

Notes for qsub: `-v` cannot carry spaces, so lists use `+` (keys, levels, `SERVE_ENV=EAGER=1+MNS=32`); the job scripts translate them. Per-user queued-job limit is shared across queues and by other work of the same user; check `qstat -u xiaoliyan` first.

## 5. Current state (check, do not trust)
Commands: `qstat -u xiaoliyan`; `ps -u xiaoliyan -o pid,etimes,cmd | grep -E "vllm serve|lb.py|submit_when_free"`; `df -h /lus/flare/projects/MatSciAI`.

At 2026-12-03 03:14 UTC:
- No benchmark job of this campaign is queued or running, and no retrier or engine process of this session is alive.
- Running job `9154542` (`serve.pbs`, queue `debug`, started 02:55, 50-minute walltime, node `x4116c6s1b0n0`): **not started by this session.** It was submitted from the `ChemGraph/aurora_llm/page_test` copy with `KEY=gpt-oss-120b,MML=32768`; its endpoint is `http://10.115.18.170:8000/v1` (model `gpt-oss-120b`, 6 x TP2, graph, 16k batch), written to that copy's `logs/ENDPOINT.txt`. It ends by itself at about 03:45 UTC.
- Other jobs in the queue that are not part of this work: `gcmc_*`, `tip4p_*`, `add-svlS1`.
- An `argo-shim` process of the same user is running on the login node; it is unrelated to this repository.
- Project file system: 35 TB used of 40 TB, about 6 TB free (shared with others). `data/` was 5.8 TB after Phase 4.
- Weights present (`data/models`): gpt-oss-20b, gpt-oss-120b, gpt-oss-safeguard-120b, Gemma 4 (12B, 26B-A4B, 31B, 31B QAT), Granite 4.2-30b / 4.2-8b / 4.0-h-small, Olmo 3.1 32B Think and Instruct, Laguna XS 2.1, Laguna S 2.1 (BF16 and INT4), Laguna M.1 (never served), Trinity-Mini, Trinity-Large W4A16, Nemotron-3-Nano, 3.5-Lightning, 3-Super, 3.5-Super-VL, 3.5-Bolt-74B, 3-Ultra INT4, Nemotron-4-340B (GGUF only), Inkling (GGUF), Beam 1.0 and Muse Spark Open (BF16, not servable yet), drafters, opt-125m. `data/store/fw2026` holds Laguna S BF16, Nemotron-3-Ultra INT4, Beam and Muse Spark.
- Overlays in `data/overlay`: `kernels` (top-k 22 `_moe_C`, `OVERLAY_KERNELS=1`), `kernels9` (top-k 9 and 22, `OVERLAY_KERNELS=9`, needed by Bolt-74B), `py` and `shim` (transformers 5.23.0, tokenizers 0.23.3, huggingface_hub 2.4.0 and `sitecustomize.py`, used with `OVERLAY_TF=1` so vLLM can parse the Beam and Muse Spark configs; `pth` is empty), plus the build trees `kernels_build` and `kernels_build_kernels9` and two dummy-model configs (`beam_6l.json`, `muse_4l.json`).

## 6. What has been done (read `docs/202612_plan.md` for detail)
1. US-made model sweep: HTTP serving results and a per-engine latency study for more than 20 models; Nemotron documentation corrected; top-k 9 kernel build for Bolt-74B.
2. Latency tuning: XPU graph, `--max-num-batched-tokens 16384`, official drafters; session routing (sticky, length-aware), prefix caching and CPU KV offload; prefill/decode connector probe (not possible here).
3. Campaign December 2026, Phases 1 to 4 (outcomes in plan sections 11 to 14): shared engine launcher; tuned serving defaults with escape hatches; hardened load balancer; repository check script; graph versus eager for every remaining model with repeats; prefix caching on Super and Ultra; cleanup of core dumps, the first-campaign tree (archived), scratch files and the two FP8 checkpoints; `.gitmodules`.

Findings that change what you should do:
- **The XPU graph helps MoE and hybrid models (2.2x to 3.2x decode) but slows the dense Granite 4.2-30b (0.89x) and Olmo 3.1 (0.81x to 0.87x).** `models.sh` has `GRAPH_VERIFIED=0` for those, so `serve_api.sh` starts them eager. The cause is not known.
- Prefix caching is off by default for the Nemotron hybrids and works when enabled (2.0x to 5.7x lower later-turn TTFT); it is on by default for Nano, Super and Ultra.
- Nemotron-3-Ultra needs `--max-num-batched-tokens 4096 --max-num-seqs 8` with the graph; 16384 / 16 fails in the Mamba2 warm-up.
- The Gemma 4 31B MTP drafter killed engines at 32 concurrent requests per engine; drafters are opt-in only.
- Default balancer policy is round-robin by decision. Sticky (bounded) is better for multi-turn traffic; unbounded sticky was faster than bounded on a unique-prompt workload; the bound's benefit on a shared-prompt workload is mock-tested only.
- Do not name a shell variable `OVERLAY`; do not call `pkill -f` with a pattern that also matches your own command line; a PBS job cgroup allows 8192 tasks, so every multi-engine script must cap per-process threads (done in `engines.sh`).

## 7. Open items (nothing is queued for any of them)
1. Why the graph is slower on dense Granite and Olmo (nothing was varied).
2. Bounded versus unbounded sticky routing on a shared-prompt workload, on hardware.
3. The balancer loses 4% to 14% against one client per engine at 16 requests per engine for the fastest engines; a second balancer process or another balancer was not tested.
4. Super and Ultra prefix-caching results are single runs; Granite 4.0-h-small, Olmo Instruct, Nemotron-3.5-Lightning and Gemma 31B (eager) have fewer repeats than planned.
5. Owner decisions pending: Laguna M.1 (421 GB, never served; BF16 does not fit TP8 with KV room, needs an INT4 quantisation first), the gpt-oss BF16 variant (about 218 GB), and six untracked files in `diag/` from the Laguna triton diagnosis (the conclusion is in `laguna-s-2.1/vllm/ROOT_CAUSE_triton_shadowing.md`).
6. Not possible until the infrastructure exists: prefill/decode splitting (no NIXL, the CPU-offload connector is CUDA-only), Beam and Muse Spark (need a newer llama.cpp build), Inkling 2 family.
7. Process note: `git status` and `du` over `data/` can take minutes on this file system; use `git status -uno`, `ls`, and narrow `du` targets with a timeout.

## 8. First ten minutes of a new session
1. `cd /lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm && git log --oneline -5 && git status -sb -uno`
2. `qstat -u xiaoliyan` and the process check in section 5; note jobs you did not start (section 5 explains the one that exists now).
3. Read `docs/202612_plan.md` sections 9 (decisions of the owner) and 11 to 14 (outcomes), then the topic file.
4. Before any change: `common/tools/check.sh --fast`. Before a commit: the full `common/tools/check.sh`.
5. Before any deletion: confirm the path is inside this directory, untracked or archived, and approved; check that the other working copy in section 3 does not depend on it.
