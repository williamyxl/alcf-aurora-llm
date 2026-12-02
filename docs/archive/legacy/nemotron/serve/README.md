# Hosting Nemotron-3-Ultra as a service on Aurora (vLLM, OpenAI-compatible)

Single-node vLLM serving for **NVIDIA Nemotron-3-Ultra-550B-A55B** (INT4 w4a16), adapted from the
gpt-oss-120b serving kit. OpenAI-compatible endpoint behind a round-robin load balancer.

## Architecture (single node)
```
client ──> LB :8000 (node IP, all interfaces)
              └─ vllm serve  tiles 0-7 (TP=8)  :8001
```
Nemotron-3-Ultra is a 550B hybrid Mamba2+MoE model; one INT4 copy (~293 GB) is served as a **single
TP=8 engine** (8 of 12 tiles). Unlike gpt-oss (3× TP=4 data-parallel), a second same-model engine does
not fit on the remaining 4 tiles, so the LB fronts one backend here (it also gives a health endpoint and
lets you scale out across *additional nodes* later). TP is capped at 8 because the Mamba `n_groups=8`
must divide TP (valid TP ∈ {1,2,4,8}).

## Files
- `serve_test_debug.pbs` — **debug-queue (≤1 h) validation**: launches the engine + LB, waits for
  `/health`, writes `ENDPOINT.txt`, runs a self-smoke, then exits. Use this first.
- `lb.py` — stdlib async round-robin LB with health checks (`/lb-health`).
- `client_example.py` — OpenAI-compatible client; auto-reads `ENDPOINT.txt`.

## 1. Prerequisite: download the checkpoint
```bash
cd /lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/nemotron
bash download_nemotron_w4a16.sh          # ~293 GB, run on a login/UAN node (proxy internet)
```

## 2. Validate on the debug queue (single node, ≤1 h)
```bash
qsub -q debug serve/serve_test_debug.pbs
# tune: -v TP=8,MML=4096,MNS=8,KVGIB=16
tail -f serve/logs/serve_test.out         # watch: model load (several min), then SMOKE output
```
When ready, `serve/ENDPOINT.txt` shows `lb_url=http://<node_ip>:8000/v1`.

## 3. Reach the service
Aurora compute nodes have **no public IP** — reach them via a login node (UAN).
```bash
NODE_IP=$(grep '^ip=' serve/ENDPOINT.txt | cut -d= -f2)
# intra-cluster:
curl http://$NODE_IP:8000/v1/models
# from laptop (SSH tunnel via a UAN):
ssh -N -L 8000:$NODE_IP:8000 <you>@aurora.alcf.anl.gov
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"nemotron-3-ultra","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```
Any OpenAI SDK works: `base_url=http://127.0.0.1:8000/v1`, `api_key="dummy"`, `model="nemotron-3-ultra"`.

## 4. Operate
- Status: `qstat -u $USER`; LB health: `curl http://$NODE_IP:8000/lb-health`.
- Logs: `serve/logs/{serve_test.out,engine_r0.out,lb.out}`.
- The endpoint moves on every (re)start — clients should read `ENDPOINT.txt`.

## Notes / caveats
- Test/validate on **debug** (1–2 nodes) or **debug-scaling** (≥2 nodes) only, ≤1 h. Long-running
  hosting would use `capacity` (≤168 h) — mirror the gpt-oss `serve/vllm_serve_node.pbs`/`submit_chain.sh`
  pattern once the debug-queue run is green.
- INT4 model load is slower than gpt-oss (225 shards); the PBS waits up to ~15 min for `/health`.
- The LB has no auth and binds an intra-cluster IP only. Do not expose beyond ALCF.
- If TP=8 OOMs: lower `MML` / `KVGIB` first (see `../PLAN.md` fallbacks).
