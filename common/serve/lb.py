#!/usr/bin/env python
# Stdlib async load balancer for N OpenAI-compatible vLLM backends. Streams responses. Skips backends that are down. No external deps.
#
#   python lb.py --port 8000 --backends http://127.0.0.1:8001 http://127.0.0.1:8002 ...        # round-robin (default)
#   python lb.py ... --policy sticky                       # same conversation / same prompt prefix -> same backend (prefix-cache hits)
#   python lb.py ... --policy length --long-tokens 2048 --long-backends 0,1     # long prompts to a subset (e.g. TP4 engines), rest elsewhere
#
# Policies
#   rr      round-robin over live backends.
#   sticky  hash of the first --prefix-chars characters of the prompt (or of the first messages of a chat) picks the backend, so a
#           multi-turn conversation, or any request sharing a long prefix, lands where its KV is cached. A backend that is down or
#           already holds more than --max-skew times the average load is skipped (the key then moves to the next live backend).
#   length  requests whose prompt is estimated at >= --long-tokens tokens go to --long-backends (least loaded of them); the rest go to the
#           other backends (least loaded). Combine with sticky inside each pool with --sticky-in-pool.
# Prompt length is estimated as characters / --chars-per-token (default 4); no tokenizer is loaded.
# GET /lb-health returns the backend list, liveness, in-flight counts and per-backend request totals.
import argparse, asyncio, hashlib, itertools, json, time, urllib.request

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def prompt_text(body):
    try:
        d = json.loads(body)
    except Exception:
        return "", 0
    if isinstance(d.get("messages"), list):
        msgs = d["messages"]
        parts = []
        for m in msgs:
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
                 max_skew=2.5, sticky_in_pool=False):
        self.backends = backends; n = len(backends)
        self.policy = policy; self.prefix_chars = prefix_chars; self.long_tokens = long_tokens
        self.chars_per_token = chars_per_token; self.max_skew = max_skew; self.sticky_in_pool = sticky_in_pool
        self.long_idx = set(long_backends or []); self.short_idx = [i for i in range(n) if i not in self.long_idx]
        self.rr = itertools.cycle(range(n)); self.alive = [True] * n
        self.inflight = [0] * n; self.total = [0] * n

    def _live(self, pool):
        live = [i for i in pool if self.alive[i]]
        return live or list(pool)

    def _least_loaded(self, pool):
        live = self._live(pool)
        return min(live, key=lambda i: (self.inflight[i], self.total[i]))

    def _sticky(self, pool, key):
        live = self._live(pool)
        h = int(hashlib.sha1(key.encode("utf-8", "ignore")).hexdigest(), 16)
        order = [live[(h + k) % len(live)] for k in range(len(live))]
        avg = (sum(self.inflight[i] for i in live) + 1) / len(live)
        for i in order:
            if self.inflight[i] <= self.max_skew * avg + 2:
                return i
        return order[0]

    def pick(self, body=b"", path=""):
        n = len(self.backends)
        if self.policy == "rr" or not body:
            for _ in range(n):
                i = next(self.rr)
                if self.alive[i]:
                    return i
            return next(self.rr)
        head, nchars = prompt_text(body)
        key = head[: self.prefix_chars]
        if self.policy == "sticky":
            return self._sticky(range(n), key)
        est_tokens = nchars / self.chars_per_token
        pool = self.long_idx if est_tokens >= self.long_tokens else self.short_idx
        if not pool:
            pool = range(n)
        return self._sticky(list(pool), key) if self.sticky_in_pool else self._least_loaded(list(pool))

async def handle(reader, writer, lb):
    i = None
    try:
        req_line = await reader.readline()
        if not req_line:
            writer.close(); return
        headers = b""; clen = 0
        while True:
            line = await reader.readline()
            headers += line
            if line in (b"\r\n", b"\n", b""):
                break
            if line.lower().startswith(b"content-length:"):
                clen = int(line.split(b":")[1].strip())
        body = await reader.readexactly(clen) if clen else b""
        method, path, _ = req_line.decode("latin1").split(" ", 2)
        if path == "/lb-health":
            payload = json.dumps({"backends": lb.backends, "alive": lb.alive, "inflight": lb.inflight, "total": lb.total, "policy": lb.policy}).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(payload), payload))
            await writer.drain(); writer.close(); return

        i = lb.pick(body, path); backend = lb.backends[i]
        lb.inflight[i] += 1; lb.total[i] += 1
        host = backend.split("://", 1)[1]
        bhost, bport = (host.split(":") + ["80"])[:2]
        try:
            bre, bwr = await asyncio.open_connection(bhost, int(bport))
        except Exception:
            lb.alive[i] = False
            msg = b'{"error":"backend down"}'
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: %d\r\n\r\n%s" % (len(msg), msg))
            await writer.drain(); writer.close(); return

        out = b"%s %s HTTP/1.1\r\n" % (method.encode(), path.encode())
        out += b"Host: %s\r\n" % host.encode()
        for hl in headers.split(b"\r\n"):
            # drop hop-by-hop headers: each backend connection is one-shot
            if hl and not hl.lower().startswith((b"host:", b"connection:", b"keep-alive:", b"proxy-connection:")):
                out += hl + b"\r\n"
        out += b"Connection: close\r\n\r\n" + body
        bwr.write(out); await bwr.drain()

        head = b""
        while b"\r\n\r\n" not in head:
            chunk = await bre.read(65536)
            if not chunk: break
            head += chunk
        if b"\r\n\r\n" in head:
            h, rest = head.split(b"\r\n\r\n", 1)
            lines = [l for l in h.split(b"\r\n") if not l.lower().startswith((b"connection:", b"keep-alive:"))]
            lines.append(b"Connection: close")
            writer.write(b"\r\n".join(lines) + b"\r\n\r\n" + rest)
        else:
            writer.write(head)
        await writer.drain()
        while True:
            chunk = await bre.read(65536)
            if not chunk: break
            writer.write(chunk); await writer.drain()
        bwr.close(); writer.close()
    except Exception:
        try: writer.close()
        except Exception: pass
    finally:
        if i is not None:
            lb.inflight[i] -= 1

async def healthcheck(lb, interval=15):
    while True:
        for i, b in enumerate(lb.backends):
            try:
                urllib.request.urlopen(b + "/health", timeout=3)
                if not lb.alive[i]: log("backend UP", b)
                lb.alive[i] = True
            except Exception:
                if lb.alive[i]: log("backend DOWN", b)
                lb.alive[i] = False
        await asyncio.sleep(interval)

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--backends", nargs="+", required=True)
    ap.add_argument("--policy", choices=["rr", "sticky", "length"], default="rr")
    ap.add_argument("--prefix-chars", type=int, default=512)
    ap.add_argument("--long-tokens", type=int, default=2048)
    ap.add_argument("--long-backends", default="", help="comma-separated backend indices used for long prompts (policy length)")
    ap.add_argument("--chars-per-token", type=float, default=4.0)
    ap.add_argument("--max-skew", type=float, default=2.5)
    ap.add_argument("--sticky-in-pool", action="store_true")
    ap.add_argument("--health-interval", type=float, default=15)
    args = ap.parse_args()
    lng = [int(x) for x in args.long_backends.split(",") if x != ""]
    lb = LB(args.backends, args.policy, args.prefix_chars, args.long_tokens, lng, args.chars_per_token, args.max_skew, args.sticky_in_pool)
    asyncio.create_task(healthcheck(lb, args.health_interval))
    server = await asyncio.start_server(lambda r, w: handle(r, w, lb), args.host, args.port)
    log(f"LB listening on {args.host}:{args.port} policy={args.policy} -> {args.backends} long={sorted(lb.long_idx)}")
    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())
