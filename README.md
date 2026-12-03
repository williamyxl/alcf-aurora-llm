# LLM serving recipes for ALCF Aurora (Intel Max 1550 / PVC)

Reproducible recipes for running large language models on one Aurora node (12 GPU tiles, 768 GB HBM) with **vLLM** and **llama.cpp (SYCL)**.
One folder per model; each has `llamacpp/` and `vllm/` recipes, a README with measured numbers, and a `download` script.

## Results at a glance

One row per model and configuration, all on one Aurora node (12 tiles). Most rows are single runs; where a row is built from repeats the full tables in `docs/RESULTS.md` give the median and range (sections 4.14 and 4.15), and the repeats there agree to within 3% unless stated. "Decode" is single-stream tok/s; "node aggregate" is generation tok/s summed over all engines of the node under concurrent load (concurrency in the last column). Full tables with TTFT, prefill, ITL, accept rates and every variant are in [`docs/RESULTS.md`](docs/RESULTS.md); the model list and what does not run is in [`docs/MODELS.md`](docs/MODELS.md).
Modes: **eager** = `--enforce-eager`; **graph** = XPU graph; **16k** = `--max-num-batched-tokens 16384`; **drafter** = speculative decoding.

| Model | Engine and layout | Mode | Decode (tok/s) | TTFT 4k prompt (ms) | Node aggregate (tok/s) | Concurrency |
|---|---|---|---:|---:|---:|---|
| gpt-oss-120b MXFP4 | vLLM 6 x TP2, offline engine | eager | - | - | **11,860** | 128 per engine |
| gpt-oss-120b MXFP4 | vLLM 6 x TP2, HTTP endpoint | graph + 16k | 52.4 per engine (natural text) | 393 | 9,125 (through balancer; 9,582 one client per engine) | 64 per engine |
| gpt-oss-120b MXFP4 | vLLM 1 x TP4 | graph | 60.0 | 30 (short prompt) | - | - |
| gpt-oss-120b MXFP4 | llama.cpp 1 tile, MoE on CPU | - | 42.4 | - | - | - |
| gpt-oss-20b MXFP4 | vLLM 12 x TP1 | eager | 57.1 | 395 | 21,944 | 64 per engine |
| gpt-oss-20b MXFP4 | vLLM 12 x TP1 | graph + 16k | 96.7 | 400 | 21,281 | 64 per engine |
| gpt-oss-20b MXFP4 | vLLM 1 tile | graph + EAGLE3 drafter | 112.9 (natural text) | 442 | - | - |
| Laguna XS 2.1 33B MoE | vLLM 6 x TP2 | eager | 14.9 | 274 | 3,610 | 64 per engine |
| Laguna XS 2.1 33B MoE | vLLM 6 x TP2 | graph + 16k | 44.6 | 252 | 5,950 | 64 per engine |
| Laguna XS 2.1 33B MoE | vLLM 6 x TP2 | graph + 16k + DFlash drafter | 61.3 (116.2 natural text, 1 engine) | 266 | 3,934 | 32 per engine |
| Laguna S 2.1 BF16 | vLLM 1 x TP8 | eager | 13.6 to 14.3 | - | 1,352 | 128 |
| Laguna S 2.1 BF16 | vLLM 1 x TP8 | graph (+ 16k for TTFT) | 36.6 to 37.0 | 323 | 2,342 to 2,423 | 128 |
| Laguna S 2.1 BF16 | vLLM 1 x TP8 | graph + 16k + DFlash drafter | 75.5 (natural text) | 354 | - | - |
| Laguna S 2.1 INT4 | vLLM 3 x TP4 | eager | 12.1 | - | 1,919 | 64 per engine |
| Nemotron-3-Nano 30B-A3B | vLLM 6 x TP2 | eager | 15.7 | 680 | 4,520 | 64 per engine |
| Nemotron-3-Nano 30B-A3B | vLLM 6 x TP2 | graph + 16k | 58.3 | 273 | 6,316 | 64 per engine |
| Nemotron-3.5-Lightning 30B-A3B | vLLM 6 x TP2 | eager | 16.5 | - | 5,473 | 64 per engine |
| Nemotron-3.5-Lightning 30B-A3B | vLLM 1 engine TP2 | graph + 16k | 57.7 (eager 18.4) | 306 | - | - |
| Nemotron-3-Super 120B-A12B | vLLM 1 x TP8 | eager | 12.7 | - | 241 | 32 |
| Nemotron-3-Super 120B-A12B | vLLM 1 x TP8 | graph + 16k | 28.4 | 508 | 296 | 16 |
| Nemotron-3-Super 120B-A12B | vLLM 1 x TP8 | graph + 16k + built-in MTP head | **61.7** (natural text) | 557 | 282 | 16 |
| Nemotron-3.5 Super VL 120B-A12B | vLLM 1 x TP8 | eager | 9.4 | - | 285 | 32 |
| Nemotron-3.5 Super VL 120B-A12B | vLLM 1 x TP8 | graph + 16k | 28.6 | - | 329 | 16 |
| Nemotron-3.5-Bolt-74B-A9B | vLLM 3 x TP4 (top-k 9 kernel) | eager | 8.2 | - | 809 | 32 per engine |
| Nemotron-3.5-Bolt-74B-A9B | vLLM 1 engine TP4 | graph + 16k | 27.7 (eager 8.7) | 600 (eager 962) | c=64 per engine 670 (eager 420) | 64 |
| Nemotron-3-Ultra 550B INT4 | vLLM 1 x TP8 | eager | 7.8 | - | 115 | 16 |
| Nemotron-3-Ultra 550B INT4 | vLLM 1 x TP8 | graph, 4k batch, 8 seqs | 20.4 | 1,445 | 106 | 16 |
| Nemotron-3-Ultra 550B INT4 | vLLM 1 x TP8 | graph + built-in MTP head | 48.2 (natural text) | 1,464 | 184 | 16 |
| Nemotron-3-Ultra 550B UD-IQ2_M | llama.cpp 3 x 4 tiles | - | - | - | 15.7 | 8 per instance |
| Nemotron-3-Ultra 550B UD-IQ2_M | llama.cpp 1 tile, experts on CPU | - | 7.1 | - | - | - |
| Gemma 4 26B-A4B | vLLM 6 x TP2 | eager | 13.8 | - | 3,563 | 64 per engine |
| Gemma 4 26B-A4B | vLLM 6 x TP2 | graph + 16k | 39.4 | - | 5,446 | 64 per engine |
| Gemma 4 31B dense | vLLM 6 x TP2 | eager | 12.6 | 2,976 | 2,810 | 64 per engine |
| Gemma 4 31B dense | vLLM TP4 | graph | 23.9 (natural text) | 1,700 | - | - |
| Gemma 4 31B dense | vLLM 3 x TP4 | graph + 16k + MTP assistant drafter x5 | 53.2 | - | 745 | 8 per engine |
| Gemma 4 31B QAT w4a16 | vLLM 12 x TP1 | eager | 19.2 | - | 4,293 | 64 per engine |
| Granite 4.2-30b dense | vLLM 6 x TP2 | eager | 19.4 | - | 5,752 | 64 per engine |
| Granite 4.2-30b dense | vLLM 1 engine TP2 | graph is **slower**: 19.8 vs eager 22.2 (0.89x) | 22.2 | 1,003 | - | - |
| Granite 4.0-h-small hybrid | vLLM 6 x TP2 | eager | 11.1 | - | 2,470 | 64 per engine |
| Granite 4.0-h-small hybrid | vLLM 1 engine TP2 | graph + 16k | 27.6 (eager 12.7) | 644 (eager 739) | - | - |
| Olmo 3.1 32B Think / Instruct | vLLM 6 x TP2 | eager | 14.8 / 14.2 | - | 3,940 / 2,656 | 64 per engine |
| Olmo 3.1 32B Think / Instruct | vLLM 1 engine TP2 | graph is **slower**: 13.3 / 13.3 vs eager 16.4 / 15.2 (0.81x / 0.87x) | 16.4 / 15.2 | 1,206 / 1,241 | - | - |
| Trinity-Mini 26B | vLLM 6 x TP2 | eager | 16.2 | - | 5,596 | 64 per engine |
| Trinity-Mini 26B | vLLM 1 engine TP2 | graph + 16k | 48.6 (eager 18.1) | 266 | - | - |
| Trinity-Large-Thinking 398B W4A16 | vLLM 1 x TP8 | eager | 9.3 | - | 268 | 32 |
| Trinity-Large-Thinking 398B W4A16 | vLLM 1 x TP8 | graph + 16k | 24.2 | - | 294 | 16 |
| Nemotron-4-340B i1-Q4_K_M | llama.cpp 2 x 6 tiles | - | 2.4 | 2,375 (short prompt) | 6.6 | 8 per instance |
| Inkling ~975B UD-IQ1_S | llama.cpp 12 tiles | - | 6.57 | 2,300 | 17.1 | 128 sequences |
| Nemotron-4-340B FP8 | vLLM 1 x TP8 | eager | output is garbage, not usable | | | |
| Beam 1.0 501B, Muse Spark Open 816B | not servable here | | | | | |

Multi-turn and mixed-length sessions (TTFT, routing, prefix cache, KV offload) are in `docs/RESULTS.md` section 4.11.

Multi-turn sessions (unique 3,000-token system prompts, 4 turns, same prompts with prefix caching off and on, one run each; `docs/RESULTS.md` 4.11 and 4.11c):

| Model | Engine | Prefix caching | Later-turn TTFT p50 | Wall time | Cache hit rate |
|---|---|---|---:|---:|---:|
| Nemotron-3-Nano 30B-A3B | 1 engine TP2, graph | off / on | 4,660 / 1,604 ms | 43.7 / 21.5 s | 64% |
| Nemotron-3-Super 120B-A12B | 1 x TP8, graph, 16 sessions | off / on | 6,380 / 3,130 ms | 43.2 / 28.6 s | 67% |
| Nemotron-3-Ultra 550B INT4 | 1 x TP8, graph, 8 sessions | off / on | 5,278 / 923 ms | 62.7 / 31.2 s | 64% |
| Laguna XS 2.1 (6 x TP2, 256-token outputs) | mean of 2 runs per policy | round-robin / bounded sticky routing | 336 / 158 ms | 22.5 / 16.3 s | - |

What moves the numbers (all measured, details in [`docs/RESULTS.md`](docs/RESULTS.md) section 5 and [`docs/ENGINES.md`](docs/ENGINES.md)):
- **XPU graph** (`VLLM_XPU_ENABLE_XPU_GRAPH=1`, no `--enforce-eager`): decode 2.2x to 3.2x on MoE and hybrid models, 1.15x on the dense Gemma 31B, and **slower on the dense Granite 4.2-30b (0.89x) and Olmo 3.1 (0.81x to 0.87x)**, which therefore default to eager in `serve_api.sh`.
- **`--max-num-batched-tokens 16384`**: up to 2x prefill on long prompts.
- **Drafters** (Gemma MTP assistant, Laguna DFlash, gpt-oss EAGLE3, the built-in MTP head of Nemotron-3-Super and Ultra): 1.15x to 3.3x single-stream decode; they cost aggregate throughput except the Nemotron head.
- **More, smaller engines**: 6 x TP2 beats 3 x TP4 by 73% on gpt-oss-120b; for dense models TP4 doubles prefill instead.
- **Rebuilt `_moe_C` kernels** let vLLM run Nemotron-3-Ultra, Super and Super VL (top-k 22) and Bolt-74B (top-k 9).
- **Route by session and prompt length** (`common/serve/lb.py`): matched comparisons (each run twice) show prefix-sticky routing halves later-turn median TTFT on Laguna XS (342 to 167 ms), and length-aware pools plus sticky routing on dense Gemma 31B finish a mixed-length workload 2.2x faster (76 to 34 s) with short-prompt p95 TTFT 22 s to 0.85 s (`docs/RESULTS.md` 4.11).
- **Enable prefix caching explicitly on hybrid Mamba models** (`--enable-prefix-caching`; default on for Nemotron-3-Nano, Super and Ultra): later-turn TTFT Nano 4.66 s to 1.60 s, Super 6.4 s to 3.1 s, Ultra 5.3 s to 0.92 s, 64% to 67% hit rates; `--kv-offloading-size` only helps when live sessions exceed the GPU KV cache (7.7 to 4.0 s then, no gain otherwise).
- **Always use the model's reasoning parser** (`nemotron_v3`, `gemma4`, `poolside_v1`, ...); without it the reasoning lands in the answer text.
- **Avoid FP8 on PVC**: slower (Laguna S, about 5x) or wrong (Nemotron-4).

## Quick start
```bash
git clone https://github.com/williamyxl/alcf-aurora-llm.git && cd alcf-aurora-llm
cp common/env.local.sh.example common/env.local.sh     # set PBS_ACCOUNT and DATA (where weights/builds live); see below
bash gpt-oss-120b/download.sh                          # login node: fetches weights into $DATA/store, links $DATA/models/...
qsub -v REPO=$PWD common/vllm/smoke_opt125m.pbs        # ~10 min stack check (needs the opt-125m weights, see below)
qsub -v REPO=$PWD gpt-oss-120b/vllm/dp_6xtp2.pbs       # the headline recipe
```
Serve an OpenAI-compatible endpoint (keys in `common/vllm/models.sh`). The serving path defaults to the measured-best settings: XPU graph, `--max-num-batched-tokens 16384` (4096 for Nemotron-3-Ultra), prefix caching on Nemotron-3-Nano, per-process thread caps, round-robin routing. A key whose model has no graph measurement yet starts in eager mode. `EAGER=1 BATCHED=` restores the old behaviour, `POLICY=sticky|length` selects another routing policy, `SPEC=<json>` adds a drafter:
```bash
qsub -N api -v REPO=$PWD,KEY=laguna-xs-2.1 common/vllm/jobs/serve.pbs           # endpoint URL in logs/ENDPOINT.txt
qsub -N acc -v REPO=$PWD,KEYS=gpt-oss-20b+laguna-xs-2.1 common/vllm/jobs/accept.pbs   # acceptance: start the endpoint, check chat/JSON/tool call, measure through the load balancer
```
Serve and benchmark models without the endpoint (`TUNED=1` adds XPU graph + 16k batch to the benchmark scripts; `*-fast` keys add a drafter):
```bash
bash common/tools/download_us_models.sh A               # login node: weights queue (B in parallel); drafters: common/tools/download_drafters.sh
qsub -N api -v REPO=$PWD,MODELS_LIST=laguna-xs-2.1+nemotron-3-nano,TUNED=1 common/vllm/jobs/batch.pbs     # HTTP chat/JSON/tool check + concurrency sweep
qsub -N sw -v REPO=$PWD,KEY=laguna-xs-2.1,VARIANTS=common/vllm/sweeps/laguna_xs_a.txt common/vllm/jobs/perf_sweep.pbs   # engine-variant sweep (TTFT, prefill, decode)
```
Every recipe is a small PBS script that sources `common/env.sh` and calls a shared launcher. Submit from the repo root with `-v REPO=$PWD`. The `#PBS` headers name account `MatSciAI`; use a different one with `qsub -A <account>` (command-line options override the header), and change queue with `qsub -q <queue>`. Results go to `logs/` (gitignored). vLLM tests print a `SERVE_JSON=` / `PERF_JSON=` / `CONC_JSON=` line.

## Layout
```
common/
  env.sh                site config: account, data dirs, module setup, engine switches (edit env.local.sh, not this)
  lib.sh                bash helpers
  vllm/                 run_bench.sh (single+concurrency), run_dp.sh (data parallel), serve_api.sh (OpenAI endpoint + LB),
                        engines.sh (shared engine launcher), accept_serve.sh + jobs/accept.pbs (serving-path acceptance), tests/ (dry-run tests, run with bash),
                        serve_conc.py, bench_single.py, bench_conc.py, setup_overlay.sh (transformers 5.23 + top-k kernels), kernels/topk22.patch, topk9_22.patch,
                        models.sh (per-model serve settings: parsers, sampling, layout, *-fast keys), api_bench.sh + batch_api.sh (HTTP check + sweep),
                        perf_sweep.sh + jobs/perf_sweep.pbs / perf_chain.pbs + sweeps/*.txt (engine-variant tuning), route_bench.sh + jobs/route.pbs (routing policies),
                        jobs/pd_probe.pbs (KV connector probe), jobs/batch.pbs, submit_when_free.sh
  llamacpp/             build.sh (SYCL build), oneshot.sh (single-stream / batched-bench), serve_bench.sh (llama-server + load test)
  serve/                lb.py (LB with round-robin, prefix-sticky and length-aware policies, keep-alive safe), bench_client.py, perf_bench.py (TTFT / prefill / decode / ITL / spec accept),
                        session_bench.py (multi-turn / mixed-length sessions), chat_check.py,
                        client_example.py, uan_tunnel.sh, download_tiktoken_cache.sh
  tools/                hf_download.sh (resumable), download_us_models.sh + download_drafters.sh (download queues), plot_gptoss_serving.py, plot_then_vs_now.py
<model>/                gpt-oss-120b  laguna-s-2.1  nemotron-3-super  nemotron-3-ultra  nemotron-3-5-super-vl  nemotron-3-5-bolt-74b  nemotron-4-340b  inkling  beam-1.0  muse-spark-open
                        (other models are served from models.sh keys and documented in docs/)
  README.md             what runs, measured numbers, caveats
  vllm/RUN_*.md         step-by-step run notes where a model needed debugging (laguna-s-2.1: RUN_LAGUNA.md, ROOT_CAUSE_triton_shadowing.md)
  download*.sh          checkpoint download (login node)
  llamacpp/*.pbs        llama.cpp recipes + MEASUREMENTS.md (imported campaign notes)
  vllm/*.pbs            vLLM recipes
  training/             LoRA smoke tests (reference only; env no longer exists; paths now derive from the repo or $WORKDIR)
docs/                   SESSION_RECOVERY.md (start here when resuming), RESULTS.md (all measured results), MODELS.md (model catalog), ENGINES.md (versions, switches, hardware),
                        202612_plan.md (the campaign plan and its outcomes), archive/ (first-campaign notes and the three early plans)
sglang/, sgl-kernel-xpu/  upstream SGLang checkouts as git submodules (`git submodule update --init` fetches them; no recipe or result here uses SGLang)
data/   (gitignored)    store/ weights  models/<model>/<variant> links  llamacpp/ builds  overlay/  -- relocate with DATA=
logs/   (gitignored)
```

## Data and engines (not in git)
Weights (about 5.8 TB here after the cleanup in `docs/202612_plan.md` section 14), the two llama.cpp builds and the vLLM overlays live under `$DATA` (default `./data`; point it at project storage with `DATA=` in `common/env.local.sh`). Recipes only ever refer to `$MODELS/<model>/<variant>`, so relocating data means re-linking, not editing scripts.

Rebuild what is not in git:
- **vLLM**: nothing to build; it comes from the Aurora module. For the add-ons: `common/vllm/setup_overlay.sh py` (login node) and `qsub -v REPO=$PWD common/vllm/setup_overlay.pbs` (compiles the kernel on a compute node).
- **llama.cpp**: `qsub -v REPO=$PWD,NAME=gptoss,REF=9d57ce4 common/llamacpp/build.pbs` and `NAME=inkling,PR=25731,REF=368b24c35` (see `docs/ENGINES.md`).
- **Weights**: each model's `download*.sh`. Nothing downloads on its own.
- `opt-125m` (the smoke test model) is a plain Hugging Face download: `common/tools/hf_download.sh facebook/opt-125m $DATA/store/opt-125m`, then `ln -s ../../store/opt-125m $DATA/models/opt-125m/fp16-hf` after `mkdir -p $DATA/models/opt-125m`.

## Troubleshooting
- **vLLM fails with `0 active drivers`, `Cannot find a working triton installation`, or `No module named 'triton.backends.intel'`.** `module load frameworks/2026.1.0` sets `PYTHONUSERBASE=~/.local/aurora/frameworks/2026.1.0`. A pip-installed `triton` (or `torchcodec`) there shadows the framework's `triton_xpu` and has no Intel backend. `common/env.sh` `vllm_env` now sets `PYTHONNOUSERSITE=1` and unsets `PYTHONUSERBASE`, so every recipe that sources it is protected. Custom launchers must do the same. Check with `PYTHONNOUSERSITE=1 python -c "import triton; print(triton.__version__, triton.__file__)"` on a compute node (expect 3.7.2 under `/opt/aurora/`). Do not work around it with `PYTHONPATH`, `sitecustomize.py`, or a dummy `vllm` package. Details: [`laguna-s-2.1/vllm/ROOT_CAUSE_triton_shadowing.md`](laguna-s-2.1/vllm/ROOT_CAUSE_triton_shadowing.md).
- **`libpti_view.so.0: cannot open shared object file`.** The frameworks module was not loaded; call `vllm_env` (or `module load frameworks/2026.1.0`) before starting `vllm`.
- **Several engines on one node die with `can't start new thread` or Rust `global thread pool has not been initialized`.** The PBS job cgroup allows 8192 tasks and PBS sets `OMP_NUM_THREADS=208`. Export `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=8` (done in `api_bench.sh` and `perf_sweep.sh`).
- **`POST /reset_prefix_cache` returns 404.** Start the engine with `VLLM_SERVER_DEV_MODE=1`.
- **Prefill/decode disaggregation is not available here:** the NIXL connector is not installed and the CPU-offload connector assumes CUDA (`docs/RESULTS.md` 4.12).
- **A set of DFlash engines never becomes healthy.** Start them 45 s apart (`STAGGER=45`).
- **`ValueError ... KV cache is needed, which is larger than the available KV cache memory`.** Raise `KVGIB` or lower `--max-model-len`; speculative decoding needs about 1 GiB more.
- **`Unsupported TopK value`.** The stock `_moe_C` has no top-k 22 or 9: use `OVERLAY_KERNELS=1` (22) or `=9` (9 and 22), never name a shell variable `OVERLAY`.
- **`qsub: would exceed queue generic's per-user limit`.** The queued-job limit is per user across queues; `common/vllm/submit_when_free.sh` retries until a slot opens.
- **Eager runs must pass `--enforce-eager`** (`serve_conc.py --eager`, or `EAGER=1` for `serve_api.sh`; the old `EAGER_FLAG=--enforce-eager` still works); otherwise vLLM uses the inductor/compile path.

## Contributing
Run `common/tools/check.sh` before every commit (`--fast` skips the slow mock-server tests; about 15 s fast, 2 minutes full). It needs no GPU, queue or network and checks: shell and Python syntax, that every repo path named in a script exists and that no user path is hard-coded, that every `common/vllm/models.sh` key sets the fields the serving path needs and appears in `docs/MODELS.md`, that every PBS file has account, queue, walltime and select, the dry-run engine and serve tests (`common/vllm/tests/`), the mock load-balancer and session-client tests (`common/serve/tests/`), the repository guards (no reference to the separate accuracy-benchmark project in files, paths or commit messages) and hygiene (no core dumps or job outputs tracked, no file over 1.5 MB). Rules of the repository: one implementation per behaviour (engine start-up lives in `common/vllm/engines.sh`), a changed default needs a measurement behind it and an escape hatch, results go into `docs/RESULTS.md` by topic and model (not by date), and nothing is deleted from `data/` without the owner's approval.

## Known limits
- Throughput is not limited to gpt-oss: node aggregates of 3k to 21k tok/s are reached by gpt-oss-20b, Laguna XS, Nemotron-3-Nano, Lightning, Granite, Trinity-Mini and Gemma 26B-A4B (data-parallel TP1/TP2 engines). The 100B+ models on TP8 (Nemotron-3-Super / Super VL / Ultra, Trinity-Large, Laguna S) stay between 115 and 2,400 tok/s.
- Speculative drafters trade aggregate throughput for per-request speed (except the Nemotron MTP head); DFlash and DSpark drafters for Gemma 4 31B do not work on this stack; the Gemma 31B + MTP engine is unstable above 16 concurrent requests per engine.
- Nemotron-3-Ultra needs `--max-num-batched-tokens 4096 --max-num-seqs 8` with the graph: 16384 / 16 fails in the Mamba2 warmup with `UR_RESULT_ERROR_OUT_OF_RESOURCES`.
- llama.cpp results come from SYCL builds that predate `frameworks/2026.1.0` and were rerun unchanged.
- Most configurations were measured once. Repeats exist for the eager-versus-graph checks of the remaining models (4.14), for the endpoint rows of seven models (4.15), the balancer-policy comparisons (4.11, 4.11b) and the Phase 1 acceptance rows (4.13); they agree to within 3% except where `docs/RESULTS.md` says otherwise. Prompts are synthetic.
- Beam, Muse Spark and Inkling cannot be served by vLLM here; upstream vLLM/llama.cpp `main` have newer support not present in the installed module.
- Nemotron-4-340B BF16 (~1 TB) does not fit one Aurora node's 768 GB HBM; downloading it would not enable vLLM without multi-node, which is not set up. Only FP8 (garbage output) and GGUF (llama.cpp only) were tested locally.

Remote: https://github.com/williamyxl/alcf-aurora-llm
