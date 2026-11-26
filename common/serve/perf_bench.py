#!/usr/bin/env python
# Latency/throughput benchmark for an OpenAI-compatible vLLM endpoint (/v1/completions, stdlib only).
# Measures what matters for serving: TTFT and prefill tok/s vs prompt length, decode tok/s and inter-token latency,
# aggregate throughput under concurrency, a prefill burst, and the prefix-cache hit. Prompts are random words (unique per request, so no
# accidental prefix-cache hits); token counts come from the server's own usage block. Prints one PERF_JSON= line.
#   perf_bench.py --url http://127.0.0.1:8301 --model NAME --tag NAME [--lens 128 1024 4096 16384] [--conc 1 4 16 64] [--quick]
import argparse, http.client, json, random, statistics as st, threading, time, urllib.parse

WORDS = None

def words():
    global WORDS
    if WORDS is None:
        r = random.Random(7); syl = ["ka","to","mi","ra","ne","lo","su","vi","da","po","re","ti","an","el","or","um","ex","in","al","st"]
        WORDS = list({"".join(r.choice(syl) for _ in range(r.randint(2, 4))) for _ in range(4000)})
    return WORDS

class Client:
    def __init__(self, url, model):
        u = urllib.parse.urlparse(url); self.host, self.port, self.model = u.hostname, u.port, model
        self.ratio = None
    def _post(self, path, body, timeout=3600):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json", "Authorization": "Bearer x"}); r = c.getresponse(); d = r.read(); c.close()
        return r.status, json.loads(d) if d else {}
    def count(self, text):
        s, d = self._post("/tokenize", {"model": self.model, "prompt": text}); return d.get("count")
    def prompt(self, ntok, seed):
        if self.ratio is None:
            sample = " ".join(random.Random(1).choices(words(), k=2000)); self.ratio = self.count(sample) / 2000.0
        n = max(1, int(ntok / self.ratio)); return " ".join(random.Random(seed).choices(words(), k=n))
    def stream(self, prompt, max_tokens):
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
        c = http.client.HTTPConnection(self.host, self.port, timeout=3600)
        t0 = time.perf_counter(); c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json", "Authorization": "Bearer x"}); r = c.getresponse()
        times = []; usage = None
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            try: o = json.loads(d)
            except Exception: continue
            if o.get("choices") and o["choices"][0].get("text"): times.append(time.perf_counter())
            if o.get("usage"): usage = o["usage"]
        t1 = time.perf_counter(); c.close()
        if not times or not usage: return None
        n = usage["completion_tokens"]; ttft = times[0] - t0
        dec = (n - 1) / (times[-1] - times[0]) if n > 1 and times[-1] > times[0] else None
        gaps = [b - a for a, b in zip(times, times[1:])]
        return dict(ttft=ttft, pt=usage["prompt_tokens"], n=n, wall=t1 - t0, dec=dec, itl=(st.median(gaps) if gaps else None), itl99=(sorted(gaps)[int(0.99 * (len(gaps) - 1))] if gaps else None))

NATURAL = [
 "Explain how a lithium-ion battery works, covering the anode, cathode, electrolyte and what happens during charge and discharge.",
 "Write a Python function that reads a CSV file with columns time, voltage and current, and returns the cumulative charge in amp-hours using the trapezoid rule. Include docstring and type hints.",
 "Convert this table to JSON with keys name, age, city: Alice 31 Chicago; Bob 45 Denver; Carol 27 Austin; Dave 52 Boston. Output only JSON.",
 "Summarize the main differences between TCP and UDP, then give three use cases for each.",
 "Write a SQL query that finds the top five customers by total order value in 2024, given tables customers(id, name) and orders(id, customer_id, total, created_at).",
 "Describe the steps of a typical metal-organic framework synthesis and why solvent choice matters.",
 "Write a bash script that loops over all .log files in a directory, counts lines containing the word ERROR, and prints a sorted summary.",
 "Give a step-by-step derivation of the quadratic formula starting from ax^2 + bx + c = 0.",
]
def metrics(cl):
    try:
        c = http.client.HTTPConnection(cl.host, cl.port, timeout=30); c.request("GET", "/metrics"); t = c.getresponse().read().decode(); c.close()
    except Exception: return {}
    out = {}
    for line in t.splitlines():
        if line.startswith("vllm:spec_decode") and "_total" in line and not line.startswith("#"):
            k = line.split("{")[0]; out[k] = out.get(k, 0.0) + float(line.rsplit(" ", 1)[1])
    return out

def natural(cl, max_tokens=256):
    m0 = metrics(cl); rs = []
    for q in NATURAL:
        body = {"model": cl.model, "messages": [{"role": "user", "content": q}], "max_tokens": max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
        c = http.client.HTTPConnection(cl.host, cl.port, timeout=3600); t0 = time.perf_counter()
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", "Authorization": "Bearer x"}); r = c.getresponse(); times = []; usage = None
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            try: o = json.loads(d)
            except Exception: continue
            ch = o.get("choices") or []
            if ch and (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content") or ch[0].get("delta", {}).get("reasoning")): times.append(time.perf_counter())
            if o.get("usage"): usage = o["usage"]
        c.close()
        if times and usage and usage["completion_tokens"] > 8 and times[-1] > times[0]:
            rs.append(((usage["completion_tokens"] - 1) / (times[-1] - times[0]), times[0] - t0, usage["completion_tokens"]))
    m1 = metrics(cl); d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
    res = {"n": len(rs), "decode_tok_s": round(st.mean(x[0] for x in rs), 2) if rs else None, "ttft_ms": round(1000 * st.mean(x[1] for x in rs), 1) if rs else None}
    drafted = d.get("vllm:spec_decode_num_draft_tokens_total"); acc = d.get("vllm:spec_decode_num_accepted_tokens_total"); drafts = d.get("vllm:spec_decode_num_drafts_total")
    if drafted: res["accept_rate"] = round(acc / drafted, 3)
    if drafts: res["mean_accept_len"] = round(1 + acc / drafts, 2)
    return res

def med(xs): xs = [x for x in xs if x is not None]; return round(st.median(xs), 4) if xs else None
def pct(xs, p): xs = sorted(x for x in xs if x is not None); return round(xs[int(p * (len(xs) - 1))], 4) if xs else None

def run_many(cl, jobs, conc):
    out = [None] * len(jobs); idx = [0]; lock = threading.Lock()
    def w():
        while True:
            with lock:
                i = idx[0]; idx[0] += 1
            if i >= len(jobs): return
            try: out[i] = cl.stream(*jobs[i])
            except Exception as e: out[i] = None
    t = time.perf_counter(); th = [threading.Thread(target=w) for _ in range(conc)]
    [x.start() for x in th]; [x.join() for x in th]; return [o for o in out if o], time.perf_counter() - t

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="x")
    ap.add_argument("--lens", type=int, nargs="+", default=[128, 1024, 4096, 16384]); ap.add_argument("--conc", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--out-tokens", type=int, default=256); ap.add_argument("--conc-in", type=int, default=1024); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--burst", type=int, default=16); ap.add_argument("--burst-len", type=int, default=4096); ap.add_argument("--quick", action="store_true"); ap.add_argument("--natural", action="store_true", help="also run natural-text decode (needed to judge speculative decoding)"); ap.add_argument("--natural-only", action="store_true")
    a = ap.parse_args()
    if a.quick: a.lens = [128, 4096]; a.conc = [1, 16]; a.reps = 2
    cl = Client(a.url, a.model); R = {"tag": a.tag, "model": a.model}; seed = [1000]
    if a.natural_only:
        natural(cl, 32); R["natural"] = natural(cl); print("NATURAL", json.dumps(R["natural"]), flush=True); print("PERF_JSON=" + json.dumps(dict(R, single=[{"len": 0}], conc=[]))); return
    def sd(): seed[0] += 1; return seed[0]
    for _ in range(2): cl.stream(cl.prompt(128, sd()), 16)
    R["single"] = []
    for L in a.lens:
        rs = [x for x in (cl.stream(cl.prompt(L, sd()), 128) for _ in range(a.reps)) if x]
        if not rs: R["single"].append({"len": L, "error": True}); continue
        R["single"].append({"len": L, "prompt_tokens": rs[0]["pt"], "ttft_ms": round(1000 * med([x["ttft"] for x in rs]), 1),
                            "prefill_tok_s": round(rs[0]["pt"] / med([x["ttft"] for x in rs]), 1), "decode_tok_s": med([x["dec"] for x in rs]),
                            "itl_ms": round(1000 * med([x["itl"] for x in rs]), 2) if med([x["itl"] for x in rs]) else None})
        print("SINGLE", json.dumps(R["single"][-1]), flush=True)
    if a.natural: R["natural"] = natural(cl); print("NATURAL", json.dumps(R["natural"]), flush=True)
    p = cl.prompt(4096, 777); r1 = cl.stream(p, 8); r2 = cl.stream(p, 8)
    if r1 and r2: R["prefix"] = {"len": r1["pt"], "ttft_first_ms": round(1000 * r1["ttft"], 1), "ttft_repeat_ms": round(1000 * r2["ttft"], 1)}
    R["conc"] = []
    for C in a.conc:
        n = max(2 * C, 4); jobs = [(cl.prompt(a.conc_in, sd()), a.out_tokens) for _ in range(n)]
        rs, wall = run_many(cl, jobs, C)
        if not rs: R["conc"].append({"c": C, "error": True}); continue
        R["conc"].append({"c": C, "ok": len(rs), "of": n, "out_tok_s": round(sum(x["n"] for x in rs) / wall, 1), "total_tok_s": round(sum(x["n"] + x["pt"] for x in rs) / wall, 1),
                          "req_s": round(len(rs) / wall, 2), "ttft_p50_ms": round(1000 * pct([x["ttft"] for x in rs], .5), 1), "ttft_p95_ms": round(1000 * pct([x["ttft"] for x in rs], .95), 1),
                          "per_req_decode_tok_s": med([x["dec"] for x in rs]), "itl_p50_ms": round(1000 * med([x["itl"] for x in rs]), 2) if med([x["itl"] for x in rs]) else None})
        print("CONC", json.dumps(R["conc"][-1]), flush=True)
    jobs = [(cl.prompt(a.burst_len, sd()), 1) for _ in range(a.burst)]
    rs, wall = run_many(cl, jobs, a.burst)
    if rs: R["burst"] = {"n": a.burst, "len": rs[0]["pt"], "prefill_tok_s": round(sum(x["pt"] for x in rs) / wall, 1), "ttft_p50_ms": round(1000 * pct([x["ttft"] for x in rs], .5), 1), "wall_s": round(wall, 2)}
    print("PERF_JSON=" + json.dumps(R), flush=True)

if __name__ == "__main__": main()
