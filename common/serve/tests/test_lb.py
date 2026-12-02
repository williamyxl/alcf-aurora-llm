#!/usr/bin/env python
# Tests of common/serve/lb.py against mock backends (no GPU, no vLLM). Run:  python3 common/serve/tests/test_lb.py
import asyncio, http.client, json, os, socket, subprocess, sys, threading, time, http.server, collections

HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.join(HERE, "..", "lb.py")
fails = []
LIVE = []                                   # every balancer started here, stopped at exit even when a check raises
def chk(name, got, want):
    ok = got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got!r} want {want!r}"), flush=True)
    if not ok: fails.append(name)

class Mock(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        te = self.headers.get("transfer-encoding", "")
        if "chunked" in te.lower():
            body = b""
            while True:
                size = int(self.rfile.readline().strip() or b"0", 16)
                if size == 0: self.rfile.readline(); break
                body += self.rfile.read(size); self.rfile.read(2)
        else:
            body = self.rfile.read(int(self.headers.get("content-length", 0)))
        mode = self.server.mode
        if mode == "slow":
            time.sleep(float(self.server.delay))
        if mode == "dead_midstream":
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()
            self.wfile.write(b"data: part1\n\n"); self.wfile.flush(); time.sleep(0.2); self.connection.close(); return
        if mode == "stream":
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()
            for i in range(50):
                try: self.wfile.write(b"data: x\n\n"); self.wfile.flush()
                except Exception: self.server.aborted = True; return
                time.sleep(0.05)
            return
        out = json.dumps({"port": self.server.server_port, "len": len(body), "sum": sum(body) % 997}).encode()
        try:
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)
        except (BrokenPipeError, ConnectionResetError): pass

def start_backend(port, mode="ok", delay=0.0):
    s = http.server.ThreadingHTTPServer(("127.0.0.1", port), Mock); s.mode = mode; s.delay = delay; s.aborted = False
    threading.Thread(target=s.serve_forever, daemon=True).start(); return s

def free_ports(n):
    socks = [socket.socket() for _ in range(n)]
    for k in socks: k.bind(("127.0.0.1", 0))
    ports = [k.getsockname()[1] for k in socks]
    for k in socks: k.close()
    return ports

def start_lb(port, backs, *args):
    p = subprocess.Popen([sys.executable, LB, "--host", "127.0.0.1", "--port", str(port), "--backends"] + [f"http://127.0.0.1:{b}" for b in backs] + list(args),
                         stdout=open("/tmp/lb_test.out", "w"), stderr=subprocess.STDOUT)
    LIVE.append(p)
    for _ in range(50):
        try: socket.create_connection(("127.0.0.1", port), 0.2).close(); break
        except OSError: time.sleep(0.1)
    return p

def post(port, body, headers=None, path="/v1/chat/completions", timeout=20):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, body, headers or {"Content-Type": "application/json"}); r = c.getresponse(); d = r.read(); c.close(); return r.status, d

def chat(k): return json.dumps({"messages": [{"role": "system", "content": f"conv {k} " + "ctx " * 80}, {"role": "user", "content": "hi"}]}).encode()
def state(port): return json.loads(http.client.HTTPConnection("127.0.0.1", port).request("GET", "/lb-health") or b"{}") if False else _health(port)
def _health(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5); c.request("GET", "/lb-health"); r = c.getresponse(); d = json.loads(r.read()); c.close(); return d

def main():
    bp = free_ports(6); lp = free_ports(1)[0]; backs = [start_backend(p) for p in bp[:4]]
    # ---- chunked and content-length bodies
    lb = start_lb(lp, bp[:4], "--policy", "rr")
    s, d = post(lp, b"x" * 1000); chk("content-length body forwarded", (s, json.loads(d)["len"]), (200, 1000))
    chunks = b"".join(b"%x\r\n%s\r\n" % (len(c), c) for c in (b"a" * 300, b"b" * 700)) + b"0\r\n\r\n"
    s, d = post(lp, chunks, {"Content-Type": "application/json", "Transfer-Encoding": "chunked"})
    chk("chunked body forwarded intact", (s, json.loads(d)["len"], json.loads(d)["sum"]), (200, 1000, (97 * 300 + 98 * 700) % 997))
    # keep-alive client sequence
    c = http.client.HTTPConnection("127.0.0.1", lp, timeout=10); ok = 0
    for _ in range(4):
        c.request("POST", "/v1/x", b"{}", {"Content-Type": "application/json", "Connection": "keep-alive"}); r = c.getresponse(); r.read(); ok += r.status == 200
    chk("keep-alive client works (4 requests)", ok, 4)
    # expect: 100-continue
    sk = socket.create_connection(("127.0.0.1", lp), 5); sk.sendall(b"POST /v1/x HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\n")
    first = sk.recv(100); sk.sendall(b"{}"); time.sleep(0.5); rest = sk.recv(2000); sk.close()
    chk("100-continue answered", first.startswith(b"HTTP/1.1 100"), True); chk("then the real response", b"200 OK" in rest, True)
    lb.terminate(); lb.wait()
    # ---- 413 for oversize body
    lb = start_lb(lp, bp[:4], "--max-body-mb", "1")
    s, d = post(lp, b"x" * (2 * 1048576)); chk("oversize body -> 413", s, 413); lb.terminate(); lb.wait()
    # ---- policies
    lb = start_lb(lp, bp[:4], "--policy", "rr")
    ports = [json.loads(post(lp, chat(k))[1])["port"] for k in range(8)]
    chk("round-robin spreads 8 requests over 4 backends evenly", sorted(collections.Counter(ports).values()), [2, 2, 2, 2]); lb.terminate(); lb.wait()
    # least: four simultaneous requests spread one per backend (ties rotate, in-flight is counted at once); backend 0 is slow, so while it
    # holds its request the other three must take every new request
    for b in backs: b.mode = "ok"
    backs[0].mode = "slow"; backs[0].delay = 1.5
    lb = start_lb(lp, bp[:4], "--policy", "least")
    res = []; lock = threading.Lock()
    def fire(k):
        port = json.loads(post(lp, chat(k))[1])["port"]
        with lock: res.append(port)
    batch = [threading.Thread(target=fire, args=(k,)) for k in range(4)]; [t.start() for t in batch]; time.sleep(0.5)
    for k in range(4, 12): fire(k)
    [t.join() for t in batch]
    cnt = collections.Counter(res); slow_port = bp[0]
    chk("least-loaded: initial 4 simultaneous requests land on 4 different backends", sorted(cnt.values())[:1] + [len(cnt)], [1, 4])
    chk("least-loaded: the busy backend took only its initial request", cnt[slow_port], 1)
    chk("least-loaded: the other three took the other 11", sum(v for k, v in cnt.items() if k != slow_port), 11); lb.terminate(); lb.wait(); backs[0].mode = "ok"
    # least with equal load rotates over all backends
    lb = start_lb(lp, bp[:4], "--policy", "least")
    ports = [json.loads(post(lp, chat(k))[1])["port"] for k in range(8)]
    chk("least-loaded with idle backends rotates over all four", sorted(collections.Counter(ports).values()), [2, 2, 2, 2]); lb.terminate(); lb.wait()
    # sticky: same conversation -> same backend; many conversations spread
    lb = start_lb(lp, bp[:4], "--policy", "sticky")
    own = {k: {json.loads(post(lp, chat(k))[1])["port"] for _ in range(4)} for k in range(12)}
    chk("sticky: every conversation stays on one backend", all(len(v) == 1 for v in own.values()), True)
    chk("sticky: 12 conversations use at least 3 of 4 backends", len({next(iter(v)) for v in own.values()}) >= 3, True); lb.terminate(); lb.wait()
    # sticky load bound: a hot conversation (many concurrent requests) must spill over once the owner is full
    for b in backs: b.mode = "slow"; b.delay = 0.6
    lb = start_lb(lp, bp[:4], "--policy", "sticky", "--sticky-load-factor", "1.5", "--sticky-min-slots", "2"); res = []
    def hot(): res.append(json.loads(post(lp, chat(99))[1])["port"])
    ths = [threading.Thread(target=hot) for _ in range(16)]; [t.start() for t in ths]; [t.join() for t in ths]
    used = len(set(res)); h = _health(lp)
    chk("bounded sticky: one hot conversation of 16 concurrent requests spills to other backends", used >= 3, True)
    chk("bounded sticky: spill counted in /lb-health", h["sticky_moved"] > 0, True); lb.terminate(); lb.wait()
    lb = start_lb(lp, bp[:4], "--policy", "sticky", "--sticky-load-factor", "0"); res = []
    ths = [threading.Thread(target=hot) for _ in range(16)]; [t.start() for t in ths]; [t.join() for t in ths]
    chk("unbounded sticky (factor 0): the hot conversation stays on one backend", len(set(res)), 1); lb.terminate(); lb.wait()
    for b in backs: b.mode = "ok"
    # length policy
    lb = start_lb(lp, bp[:4], "--policy", "length", "--long-tokens", "500", "--long-backends", "0,1")
    longb = json.dumps({"prompt": "word " * 4000}).encode(); shortb = json.dumps({"prompt": "hi"}).encode()
    lp_ports = {json.loads(post(lp, longb)[1])["port"] for _ in range(6)}; sp_ports = {json.loads(post(lp, shortb)[1])["port"] for _ in range(6)}
    chk("length: long prompts only on backends 0 and 1", lp_ports <= {bp[0], bp[1]}, True); chk("length: short prompts only on backends 2 and 3", sp_ports <= {bp[2], bp[3]}, True); lb.terminate(); lb.wait()
    # ---- failures
    victim = start_backend(bp[4])
    lb = start_lb(lp, [bp[0], bp[4]], "--policy", "rr", "--health-interval", "60")      # health check sees both up; then bp[4] dies
    [post(lp, chat(k)) for k in range(2)]
    victim.shutdown(); victim.server_close(); time.sleep(0.2)
    codes = [post(lp, chat(k))[0] for k in range(6)]
    chk("backend that died after the health check: clients get 502, never a hang", 502 in codes, True); chk("the live backend still serves", 200 in codes, True)
    h = _health(lp); chk("errors counted per backend", h["errors"][1] >= 1, True)
    chk("3 consecutive failures mark the backend down at once", h["alive"], [True, False]); lb.terminate(); lb.wait()
    lb = start_lb(lp, [bp[4]], "--policy", "rr", "--health-interval", "60"); time.sleep(0.5)
    s_, d_ = post(lp, chat(1)); chk("all backends down: 502 with a JSON error body", (s_, "error" in json.loads(d_)), (502, True)); lb.terminate(); lb.wait()
    backs[1].mode = "slow"; backs[1].delay = 5
    lb = start_lb(lp, [bp[1]], "--first-byte-timeout", "1"); t0 = time.time(); s, d = post(lp, chat(1)); el = time.time() - t0
    chk("first-byte timeout -> 504 within about the limit", (s, 0.9 < el < 3.0), (504, True)); chk("timeout counted", _health(lp)["timeouts"][0], 1); lb.terminate(); lb.wait(); backs[1].mode = "ok"
    backs[2].mode = "dead_midstream"
    lb = start_lb(lp, [bp[2]]); c = http.client.HTTPConnection("127.0.0.1", lp, timeout=10); c.request("POST", "/v1/x", b"{}"); r = c.getresponse()
    try: data = r.read()
    except Exception: data = b"<read error>"
    chk("backend dying mid-stream: client gets the partial stream then a closed connection (no hang)", b"part1" in data or data == b"<read error>", True); lb.terminate(); lb.wait(); backs[2].mode = "ok"
    # client abort propagates
    backs[3].mode = "stream"; backs[3].aborted = False
    lb = start_lb(lp, [bp[3]]); sk = socket.create_connection(("127.0.0.1", lp), 5)
    sk.sendall(b"POST /v1/x HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}"); sk.recv(300); sk.close(); time.sleep(1.5)
    chk("client disconnect aborts the backend request", backs[3].aborted, True); h = _health(lp); chk("abort counted", h["client_aborts"][0], 1); chk("in-flight returns to 0", h["inflight"][0], 0); lb.terminate(); lb.wait()
    # backend marked down after repeated failures then recovers via health check
    for b in backs: b.mode = "ok"
    lb = start_lb(lp, [bp[0], bp[5]], "--policy", "rr", "--health-interval", "1")
    [post(lp, chat(k)) for k in range(6)]
    time.sleep(1.5); h = _health(lp); chk("dead backend marked down", h["alive"], [True, False])
    ports = [json.loads(post(lp, chat(k))[1])["port"] for k in range(4)]; chk("traffic goes only to the live backend", set(ports), {bp[0]}); lb.terminate(); lb.wait()
    print("\nRESULT:", "ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}"); return 1 if fails else 0

def cleanup():
    for p in LIVE:
        try:
            if p.poll() is None: p.terminate(); p.wait(timeout=5)
        except Exception:
            try: p.kill()
            except Exception: pass

if __name__ == "__main__":
    import atexit; atexit.register(cleanup)
    try: rc = main()
    finally: cleanup()
    sys.exit(rc)
