#!/usr/bin/env python
# Multi-turn session and mixed-length workload client (stdlib only) for an OpenAI-compatible endpoint or a load balancer in front of several.
# Each session has a unique system prompt of --ctx-tokens tokens (random words), then --turns follow-up turns; every turn re-sends the whole
# conversation, so a prefix cache (or prefix-sticky routing) should turn turns 2..N into cache hits. Sessions run concurrently (--sessions),
# turns inside a session are sequential. Reports TTFT by turn index, plus the whole-run decode and request rates.
#   session_bench.py --url http://127.0.0.1:8100 --model NAME --sessions 24 --turns 4 --ctx-tokens 3000 --out-tokens 32 --tag rr
#   --mixed: draw each session's context length from the mix  short(256) 70% / medium(2048) 20% / long(8192) 10%  and report TTFT per class
# Prints SESSION_JSON=...
import argparse, http.client, json, random, statistics as st, threading, time, urllib.parse

SYL = ["ka","to","mi","ra","ne","lo","su","vi","da","po","re","ti","an","el","or","um","ex","in","al","st"]
def words(rng, n):
    return " ".join("".join(rng.choice(SYL) for _ in range(rng.randint(2, 4))) for _ in range(n))

class C:
    def __init__(self, url, model):
        u = urllib.parse.urlparse(url); self.h, self.p, self.model = u.hostname, u.port, model
    def chat(self, msgs, max_tokens):
        body = {"model": self.model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
        c = http.client.HTTPConnection(self.h, self.p, timeout=3600); t0 = time.perf_counter()
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", "Authorization": "Bearer x"})
        r = c.getresponse(); first = None; text = []; usage = None
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            try: o = json.loads(d)
            except Exception: continue
            ch = o.get("choices") or []
            if ch:
                dl = ch[0].get("delta", {})
                t = dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")
                if t:
                    if first is None: first = time.perf_counter()
                    text.append(dl.get("content") or "")
            if o.get("usage"): usage = o["usage"]
        c.close(); t1 = time.perf_counter()
        if first is None or usage is None: return None
        return dict(ttft=first - t0, wall=t1 - t0, pt=usage["prompt_tokens"], n=usage["completion_tokens"], text="".join(text) or "ok")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="x")
    ap.add_argument("--sessions", type=int, default=24); ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--ctx-tokens", type=int, default=3000); ap.add_argument("--out-tokens", type=int, default=32)
    ap.add_argument("--follow-words", type=int, default=40, help="new user words per follow-up turn")
    ap.add_argument("--mixed", action="store_true"); ap.add_argument("--seed", type=int, default=11, help="seed of the prompt text")
    ap.add_argument("--plan-seed", type=int, default=None, help="seed of the session length mix (default: --seed); keep it fixed across policies")
    ap.add_argument("--stagger", type=float, default=0.15, help="seconds between session starts"); ap.add_argument("--warm", type=int, default=2)
    a = ap.parse_args(); cl = C(a.url, a.model); rng = random.Random(a.seed); prng = random.Random(a.seed if a.plan_seed is None else a.plan_seed)
    for _ in range(a.warm): cl.chat([{"role": "user", "content": words(rng, 20)}], 8)
    classes = [("short", 256, .7), ("medium", 2048, .2), ("long", 8192, .1)]
    plan = []
    for s in range(a.sessions):
        if a.mixed:
            x = prng.random(); acc = 0; cls = classes[-1]
            for c in classes:
                acc += c[2]
                if x <= acc: cls = c; break
            plan.append((s, cls[0], cls[1]))
        else: plan.append((s, "ctx", a.ctx_tokens))
    ratio = 1.55   # tokens per random word measured on the chat template; only sets prompt size, actual counts come from usage
    results = []; lock = threading.Lock(); t_start = time.perf_counter()
    def session(s, cls, ctx):
        r = random.Random(a.seed * 1000 + s)
        msgs = [{"role": "system", "content": f"Session {s}. " + words(r, int(ctx / ratio))},
                {"role": "user", "content": words(r, a.follow_words)}]
        for t in range(a.turns):
            res = cl.chat(msgs, a.out_tokens)
            with lock: results.append(dict(s=s, cls=cls, turn=t, **({k: v for k, v in res.items() if k != "text"} if res else {"failed": True})))
            if not res: return
            msgs += [{"role": "assistant", "content": res["text"]}, {"role": "user", "content": words(r, a.follow_words)}]
    ths = []
    for s, cls, ctx in plan:
        th = threading.Thread(target=session, args=(s, cls, ctx)); th.start(); ths.append(th); time.sleep(a.stagger)
    for th in ths: th.join()
    wall = time.perf_counter() - t_start
    ok = [x for x in results if "ttft" in x]
    def med(v): return round(1000 * st.median(v), 1) if v else None
    def p95(v): v = sorted(v); return round(1000 * v[int(.95 * (len(v) - 1))], 1) if v else None
    out = {"tag": a.tag, "sessions": a.sessions, "turns": a.turns, "requests_ok": len(ok), "requests": len(results), "wall_s": round(wall, 1),
           "out_tok_s": round(sum(x["n"] for x in ok) / wall, 1), "prompt_tok_s_total": round(sum(x["pt"] for x in ok) / wall, 1), "by_turn": [], "by_class": {}}
    for t in range(a.turns):
        v = [x["ttft"] for x in ok if x["turn"] == t]; pts = [x["pt"] for x in ok if x["turn"] == t]
        out["by_turn"].append({"turn": t, "n": len(v), "ttft_p50_ms": med(v), "ttft_p95_ms": p95(v), "prompt_tokens_mean": round(st.mean(pts)) if pts else None})
    later = [x["ttft"] for x in ok if x["turn"] >= 1]; first = [x["ttft"] for x in ok if x["turn"] == 0]
    out["turn0_ttft_p50_ms"] = med(first); out["later_turns_ttft_p50_ms"] = med(later); out["later_turns_ttft_p95_ms"] = p95(later)
    for cname in sorted({x["cls"] for x in ok}):
        v = [x["ttft"] for x in ok if x["cls"] == cname]; v1 = [x["ttft"] for x in ok if x["cls"] == cname and x["turn"] == 0]
        out["by_class"][cname] = {"n": len(v), "ttft_p50_ms": med(v), "ttft_p95_ms": p95(v), "turn0_p50_ms": med(v1)}
    print("SESSION_JSON=" + json.dumps(out), flush=True)

if __name__ == "__main__": main()
