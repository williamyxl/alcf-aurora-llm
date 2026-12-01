#!/usr/bin/env python
# Smoke test of common/serve/session_bench.py against a mock chat server: all requests complete, turns are counted, the length-class mix is
# honoured, and the JSON summary has the fields the docs use. Run:  python3 common/serve/tests/test_session_bench.py
import http.server, json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); SB = os.path.join(HERE, "..", "session_bench.py")
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        pt = sum(len(m["content"].split()) for m in b["messages"]) * 2
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()
        for _ in range(4):
            self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": "ok "}}]}) + "\n\n").encode()); self.wfile.flush()
        self.wfile.write(("data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": 4}}) + "\n\n").encode()); self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        self.close_connection = True

def run(extra):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = subprocess.run([sys.executable, SB, "--url", f"http://127.0.0.1:{srv.server_port}", "--model", "m", "--stagger", "0.01", "--warm", "1"] + extra, capture_output=True, text=True, timeout=100).stdout
    srv.shutdown()
    return json.loads([l for l in out.splitlines() if l.startswith("SESSION_JSON=")][0].split("=", 1)[1])

fails = []
def chk(name, got, want):
    ok = got == want; print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got!r} want {want!r}")); 
    if not ok: fails.append(name)

d = run(["--sessions", "6", "--turns", "3", "--ctx-tokens", "300"])
chk("all 18 requests ok", (d["requests_ok"], d["requests"]), (18, 18)); chk("3 turn rows", len(d["by_turn"]), 3)
chk("prompt grows by turn", d["by_turn"][2]["prompt_tokens_mean"] > d["by_turn"][0]["prompt_tokens_mean"], True)
chk("summary fields", all(k in d for k in ("turn0_ttft_p50_ms", "later_turns_ttft_p50_ms", "later_turns_ttft_p95_ms", "wall_s", "out_tok_s")), True)
d1 = run(["--sessions", "30", "--turns", "2", "--mixed", "--plan-seed", "5"]); d2 = run(["--sessions", "30", "--turns", "2", "--mixed", "--plan-seed", "5", "--seed", "99"])
chk("mixed run has the three classes", sorted(d1["by_class"]), ["long", "medium", "short"])
chk("same plan seed gives the same class mix even with different prompt text", {k: v["n"] for k, v in d1["by_class"].items()}, {k: v["n"] for k, v in d2["by_class"].items()})
print("\nRESULT:", "ALL PASS" if not fails else f"{len(fails)} FAIL"); sys.exit(1 if fails else 0)
