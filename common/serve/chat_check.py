#!/usr/bin/env python
# Functional check of a running OpenAI-compatible vLLM endpoint: plain chat, reasoning split, JSON-only answer, tool call.
# Prints one CHECK_JSON= line. Stdlib only.
#   chat_check.py --url http://127.0.0.1:8001/v1 --model NAME [--temperature T] [--top-p P] [--max-tokens N] [--thinking on|off|default]
import argparse, json, time, urllib.request

def post(url, body, timeout=1800):
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer x"})
    t = time.perf_counter(); r = json.load(urllib.request.urlopen(req, timeout=timeout)); return r, time.perf_counter() - t

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="one URL, or several separated by commas (first one that answers is used)"); ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=None); ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=2048); ap.add_argument("--thinking", default="default")
    ap.add_argument("--tools", action="store_true", help="also send a tool-call request (needs --enable-auto-tool-choice)")
    a = ap.parse_args()
    for u in a.url.split(","):
        try: urllib.request.urlopen(u.rsplit("/v1", 1)[0] + "/health", timeout=10); a.url = u; break
        except Exception: continue
    else: a.url = a.url.split(",")[0]
    base = {"model": a.model, "max_tokens": a.max_tokens}
    if a.temperature is not None: base["temperature"] = a.temperature
    if a.top_p is not None: base["top_p"] = a.top_p
    if a.thinking in ("on", "off"): base["chat_template_kwargs"] = {"enable_thinking": a.thinking == "on"}
    out = {"model": a.model}
    def msg(r):
        m = r["choices"][0]["message"]
        return m.get("content") or "", m.get("reasoning_content") or m.get("reasoning") or "", r["choices"][0]["finish_reason"], r["usage"]
    r, dt = post(a.url, dict(base, messages=[{"role": "user", "content": "What is a metal-organic framework? Answer in two sentences."}]))
    c, rs, fin, u = msg(r)
    out["chat"] = {"ok": len(c.split()) > 10, "finish": fin, "content_head": c[:200], "reasoning_chars": len(rs), "completion_tokens": u["completion_tokens"], "s": round(dt, 2)}
    q = ('Reply with ONLY a JSON object {"unit": <string>, "scale": <number>} for a column named "elapsed_h" measured in hours '
         'whose target unit is seconds. No prose.')
    r, dt = post(a.url, dict(base, messages=[{"role": "user", "content": q}]))
    c, rs, fin, u = msg(r)
    try: j = json.loads(c.strip().strip("`").removeprefix("json").strip()); jok = isinstance(j, dict) and float(j.get("scale", 0)) == 3600.0
    except Exception: jok = False
    out["json_only"] = {"ok": jok, "finish": fin, "content_head": c[:200], "reasoning_chars": len(rs), "reasoning_leaked_into_content": ("<think>" in c or "</think>" in c), "completion_tokens": u["completion_tokens"], "s": round(dt, 2)}
    if a.tools:
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        try:
            r, dt = post(a.url, dict(base, messages=[{"role": "user", "content": "What is the weather in Chicago? Use the tool."}], tools=tools))
            tc = r["choices"][0]["message"].get("tool_calls") or []
            out["tool_call"] = {"ok": bool(tc) and tc[0]["function"]["name"] == "get_weather", "n": len(tc), "s": round(dt, 2)}
        except Exception as e: out["tool_call"] = {"ok": False, "err": str(e)[:200]}
    print("CHECK_JSON=" + json.dumps(out), flush=True)

if __name__ == "__main__": main()
