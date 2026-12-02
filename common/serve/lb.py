#!/usr/bin/env python
# Stdlib async load balancer for N OpenAI-compatible vLLM backends. Streams responses. No external dependencies.
#
#   python lb.py --port 8000 --backends http://127.0.0.1:8001 http://127.0.0.1:8002 ...        # round-robin (default)
#   python lb.py ... --policy least                        # fewest requests in flight (ties rotate)
#   python lb.py ... --policy sticky                       # same conversation / same prompt prefix -> same backend (prefix-cache hits)
#   python lb.py ... --policy length --long-tokens 2048 --long-backends 0,1     # long prompts to a subset (e.g. TP4 engines), rest elsewhere
#
# Policies
#   rr      round-robin over live backends.
#   least   the live backend with the fewest requests in flight; ties go round-robin. Fixes the idle-engine-while-another-has-two effect of rr.
#   sticky  hash of the first --prefix-chars characters of the prompt (or of the first two chat messages) picks the owner backend, so a multi-turn
#           conversation, or any request sharing a long prefix, lands where its KV is cached. Bounded load: the owner is used only while
#           its in-flight count is below max(--sticky-min-slots, ceil(--sticky-load-factor * mean in-flight)); otherwise the next backend in
#           hash order that is under the bound takes the request (one cache miss, the owner keeps the conversation afterwards).
#           --sticky-load-factor 0 removes the bound (pure hashing).
#   length  requests estimated at >= --long-tokens tokens go to --long-backends, the rest to the others; least-loaded inside each pool, or
#           bounded-sticky inside each pool with --sticky-in-pool. Prompt length = characters / --chars-per-token (default 4, no tokenizer).
#
# Robustness
#   request bodies: Content-Length or chunked transfer encoding; "Expect: 100-continue" is answered; bodies over --max-body-mb get 413.
#   timeouts: --connect-timeout to reach a backend; --first-byte-timeout for the backend's response headers (a non-streaming completion
#             answers only when it is finished, so this is long); --idle-timeout between streamed chunks.
#   failures: a backend that cannot be reached or closes before answering gives the client 502 (504 on timeout) and counts against the backend;
#             3 consecutive failures mark it down until the health check (every --health-interval s, non-blocking) sees it again.
#             A backend that dies mid-stream closes the client connection (the stream is truncated, as it would be without the balancer).
#   client disconnects: the backend connection is closed at once, which makes vLLM abort the request.
# GET /lb-health returns the backend list, liveness, in-flight, totals, errors, timeouts, aborts and the policy settings.
# --log-requests prints one line per routing decision.
import argparse, asyncio, hashlib, itertools, json, math, time

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def prompt_text(body):
    try:
        d = json.loads(body)
    except Exception:
        return "", 0
    if isinstance(d.get("messages"), list):
        parts = []
        for m in d["messages"]:
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
            parts.append(f"{m.get('role','')}:{c or ''}")
        text = "\n".join(parts)
        head = "\n".join(parts[:2])      # system + first user message: stable across the turns of a conversation
        return head, len(text)
    p = d.get("prompt", "")
    if isinstance(p, list):
        p = p[0] if p and isinstance(p[0], str) else json.dumps(p)
    return p, len(p)

class LB:
    def __init__(self, backends, policy="rr", prefix_chars=512, long_tokens=2048, long_backends=None, chars_per_token=4.0,
                 sticky_load_factor=1.5, sticky_min_slots=2, sticky_in_pool=False):
        self.backends = backends; n = len(backends)
        self.policy = policy; self.prefix_chars = prefix_chars; self.long_tokens = long_tokens
        self.chars_per_token = chars_per_token; self.sticky_in_pool = sticky_in_pool
        self.sticky_load_factor = sticky_load_factor; self.sticky_min_slots = sticky_min_slots
        self.long_idx = set(long_backends or []); self.short_idx = [i for i in range(n) if i not in self.long_idx]
        self.rr = itertools.cycle(range(n)); self.tick = 0; self.alive = [True] * n
        self.inflight = [0] * n; self.total = [0] * n
        self.errors = [0] * n; self.timeouts = [0] * n; self.aborts = [0] * n; self.consec_fail = [0] * n
        self.moved = 0                                  # sticky requests placed off their owner because of the load bound

    def _live(self, pool):
        live = [i for i in pool if self.alive[i]]
        return live or list(pool)

    def _least_loaded(self, pool):
        live = self._live(pool); self.tick += 1; t = self.tick
        return min(live, key=lambda i: (self.inflight[i], (i - t) % len(self.backends)))

    def _sticky(self, pool, key):
        live = self._live(pool)
        h = int(hashlib.sha1(key.encode("utf-8", "ignore")).hexdigest(), 16)
        order = [live[(h + k) % len(live)] for k in range(len(live))]
        if self.sticky_load_factor <= 0:
            return order[0]
        bound = max(self.sticky_min_slots, math.ceil(self.sticky_load_factor * (sum(self.inflight[i] for i in live) + 1) / len(live)))
        for r, i in enumerate(order):
            if self.inflight[i] < bound:
                if r: self.moved += 1
                return i
        self.moved += 1
        return self._least_loaded(live)

    def pick(self, body=b"", path=""):
        n = len(self.backends)
        if self.policy == "rr" or not body:
            for _ in range(n):
                i = next(self.rr)
                if self.alive[i]:
                    return i
            return next(self.rr)
        if self.policy == "least":
            return self._least_loaded(range(n))
        head, nchars = prompt_text(body)
        key = head[: self.prefix_chars]
        if self.policy == "sticky":
            return self._sticky(range(n), key)
        est_tokens = nchars / self.chars_per_token
        pool = list(self.long_idx if est_tokens >= self.long_tokens else self.short_idx) or list(range(n))
        return self._sticky(pool, key) if self.sticky_in_pool else self._least_loaded(pool)

class TooLarge(Exception): pass

async def read_chunked(reader, limit):
    out = bytearray()
    while True:
        line = await reader.readline()
        if not line: raise ConnectionError("eof in chunked body")
        size = int(line.split(b";")[0].strip() or b"0", 16)
        if size == 0:
            while True:                                   # trailers
                t = await reader.readline()
                if t in (b"\r\n", b"\n", b""): break
            return bytes(out)
        out += await reader.readexactly(size)
        await reader.readexactly(2)
        if len(out) > limit: raise TooLarge()

async def read_request(reader, writer, limit):
    req_line = await reader.readline()
    if not req_line: return None
    hdrs = []; low = {}
    while True:
        line = await reader.readline()
        if line in (b"\r\n", b"\n", b""): break
        line = line.rstrip(b"\r\n"); hdrs.append(line)
        if b":" in line:
            k, v = line.split(b":", 1); low[k.strip().lower()] = v.strip()
    if low.get(b"expect", b"").lower() == b"100-continue":
        writer.write(b"HTTP/1.1 100 Continue\r\n\r\n"); await writer.drain()
    if b"chunked" in low.get(b"transfer-encoding", b"").lower():
        body = await read_chunked(reader, limit)
    else:
        clen = int(low.get(b"content-length", b"0") or 0)
        if clen > limit: raise TooLarge()
        body = await reader.readexactly(clen) if clen else b""
    method, path, _ = req_line.decode("latin1").split(" ", 2)
    return method, path, hdrs, body

HOP = (b"host:", b"connection:", b"keep-alive:", b"proxy-connection:", b"transfer-encoding:", b"content-length:", b"expect:")

def error_response(code, text, msg):
    body = json.dumps({"error": {"message": msg, "type": "lb_error", "code": code}}).encode()
    return (b"HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % (code, text.encode(), len(body))) + body

async def watch_client(reader):
    try:
        while True:
            if not await reader.read(4096): return
    except Exception:
        return

async def handle(reader, writer, lb, opt):
    i = None
    try:
        try:
            req = await read_request(reader, writer, opt.max_body_mb * 1048576)
        except TooLarge:
            writer.write(error_response(413, "Payload Too Large", "request body too large")); await writer.drain()
            # discard what the client is still sending (bounded), so it can read the 413 instead of seeing a connection reset (RFC 7230 section 6.6)
            try:
                budget = 4 * opt.max_body_mb * 1048576
                while budget > 0:
                    chunk = await asyncio.wait_for(reader.read(65536), 1.0)
                    if not chunk: break
                    budget -= len(chunk)
            except Exception:
                pass
            writer.close(); return
        if req is None:
            writer.close(); return
        method, path, hdrs, body = req
        if path == "/lb-health":
            payload = json.dumps({"backends": lb.backends, "alive": lb.alive, "inflight": lb.inflight, "total": lb.total, "errors": lb.errors,
                                  "timeouts": lb.timeouts, "client_aborts": lb.aborts, "sticky_moved": lb.moved, "policy": lb.policy,
                                  "sticky_load_factor": lb.sticky_load_factor, "sticky_min_slots": lb.sticky_min_slots}).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(payload), payload))
            await writer.drain(); writer.close(); return

        i = lb.pick(body, path); backend = lb.backends[i]
        lb.inflight[i] += 1; lb.total[i] += 1
        if opt.log_requests:
            head, nchars = prompt_text(body)
            log(f"req policy={lb.policy} est_tokens={int(nchars / lb.chars_per_token)} key={hashlib.sha1(head[:lb.prefix_chars].encode('utf-8', 'ignore')).hexdigest()[:8]}"
                f" -> {i} inflight={lb.inflight}")
        host = backend.split("://", 1)[1]; bhost, bport = (host.split(":") + ["80"])[:2]
        try:
            bre, bwr = await asyncio.wait_for(asyncio.open_connection(bhost, int(bport)), opt.connect_timeout)
        except Exception:
            lb.errors[i] += 1; lb.consec_fail[i] += 1
            lb.alive[i] = False
            writer.write(error_response(502, "Bad Gateway", "backend unreachable")); await writer.drain(); writer.close(); return
        try:
            out = b"%s %s HTTP/1.1\r\nHost: %s\r\n" % (method.encode(), path.encode(), host.encode())
            for hl in hdrs:
                if not hl.lower().startswith(HOP): out += hl + b"\r\n"
            out += b"Connection: close\r\n"
            if body or method in ("POST", "PUT", "PATCH"): out += b"Content-Length: %d\r\n" % len(body)
            bwr.write(out + b"\r\n" + body); await bwr.drain()

            state = {"head_sent": False}

            async def relay():
                head = b""
                while b"\r\n\r\n" not in head:
                    chunk = await asyncio.wait_for(bre.read(65536), opt.first_byte_timeout)
                    if not chunk: break
                    head += chunk
                if b"\r\n\r\n" not in head:
                    return "nohead"
                h, rest = head.split(b"\r\n\r\n", 1)
                lines = [l for l in h.split(b"\r\n") if not l.lower().startswith((b"connection:", b"keep-alive:"))]
                lines.append(b"Connection: close")
                writer.write(b"\r\n".join(lines) + b"\r\n\r\n" + rest); state["head_sent"] = True; await writer.drain()
                while True:
                    chunk = await asyncio.wait_for(bre.read(65536), opt.idle_timeout)
                    if not chunk: return "done"
                    writer.write(chunk); await writer.drain()

            rt = asyncio.ensure_future(relay()); wt = asyncio.ensure_future(watch_client(reader))
            await asyncio.wait({rt, wt}, return_when=asyncio.FIRST_COMPLETED)
            if rt.done():
                wt.cancel()
                try:
                    res = rt.result()
                except asyncio.TimeoutError:
                    lb.timeouts[i] += 1; lb.errors[i] += 1; res = "timeout"
                except Exception:
                    lb.errors[i] += 1; res = "error"
                if res == "done":
                    lb.consec_fail[i] = 0
                else:
                    lb.consec_fail[i] += 1
                    if lb.consec_fail[i] >= 3 and lb.alive[i]:
                        lb.alive[i] = False; log("backend DOWN after repeated failures", backend)
                    log(f"backend {i} request ended: {res}")
                    if res in ("nohead", "timeout", "error") and not state["head_sent"]:
                        # nothing was forwarded yet, so the client can still get a proper gateway error
                        try:
                            writer.write(error_response(504 if res == "timeout" else 502, "Gateway Timeout" if res == "timeout" else "Bad Gateway", f"backend {res}"))
                            await writer.drain()
                        except Exception: pass
            else:
                rt.cancel(); lb.aborts[i] += 1
        finally:
            try: bwr.close()
            except Exception: pass
        try: writer.close()
        except Exception: pass
    except Exception:
        try: writer.close()
        except Exception: pass
    finally:
        if i is not None:
            lb.inflight[i] -= 1

async def probe(host, port, timeout=3.0):
    try:
        r, w = await asyncio.wait_for(asyncio.open_connection(host, int(port)), timeout)
        w.write(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"); await w.drain()
        line = await asyncio.wait_for(r.readline(), timeout)
        w.close()
        return line.startswith((b"HTTP/1.1 200", b"HTTP/1.0 200"))
    except Exception:
        return False

async def healthcheck(lb, interval):
    while True:
        ups = await asyncio.gather(*[probe(*(b.split("://", 1)[1].split(":") + ["80"])[:2]) for b in lb.backends])
        for i, up in enumerate(ups):
            if up and not lb.alive[i]: log("backend UP", lb.backends[i]); lb.consec_fail[i] = 0
            if not up and lb.alive[i]: log("backend DOWN", lb.backends[i])
            lb.alive[i] = up
        await asyncio.sleep(interval)

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--backends", nargs="+", required=True)
    ap.add_argument("--policy", choices=["rr", "least", "sticky", "length"], default="rr")
    ap.add_argument("--prefix-chars", type=int, default=512)
    ap.add_argument("--long-tokens", type=int, default=2048)
    ap.add_argument("--long-backends", default="", help="comma-separated backend indices used for long prompts (policy length)")
    ap.add_argument("--chars-per-token", type=float, default=4.0)
    ap.add_argument("--sticky-load-factor", type=float, default=1.5, help="bounded-load factor for sticky routing; 0 = unbounded")
    ap.add_argument("--sticky-min-slots", type=int, default=2, help="the owner is always used below this many in-flight requests")
    ap.add_argument("--sticky-in-pool", action="store_true")
    ap.add_argument("--health-interval", type=float, default=15)
    ap.add_argument("--connect-timeout", type=float, default=10)
    ap.add_argument("--first-byte-timeout", type=float, default=3600)
    ap.add_argument("--idle-timeout", type=float, default=600)
    ap.add_argument("--max-body-mb", type=int, default=64)
    ap.add_argument("--log-requests", action="store_true")
    opt = ap.parse_args()
    lng = [int(x) for x in opt.long_backends.split(",") if x != ""]
    lb = LB(opt.backends, opt.policy, opt.prefix_chars, opt.long_tokens, lng, opt.chars_per_token, opt.sticky_load_factor, opt.sticky_min_slots, opt.sticky_in_pool)
    asyncio.ensure_future(healthcheck(lb, opt.health_interval))
    server = await asyncio.start_server(lambda r, w: handle(r, w, lb, opt), opt.host, opt.port, limit=1 << 20)
    log(f"LB listening on {opt.host}:{opt.port} policy={opt.policy} -> {opt.backends} long={sorted(lb.long_idx)}")
    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())
