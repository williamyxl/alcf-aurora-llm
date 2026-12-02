#!/usr/bin/env python
# Minimal OpenAI-compatible mock server for tests (streaming and non-streaming chat, /health). No GPU. Usage: mock_openai_server.py PORT
import http.server, json, sys, time

class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        if b.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()
            for _ in range(8):
                self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": "tok "}}]}) + "\n\n").encode()); self.wfile.flush(); time.sleep(0.005)
            self.wfile.write(("data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 8}}) + "\n\n").encode()); self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            self.close_connection = True; return
        txt = '{"unit": "seconds", "scale": 3600}' if "JSON" in json.dumps(b) else "A metal-organic framework is a porous crystal made of metal nodes and organic linkers. It is used for gas storage and catalysis."
        out = json.dumps({"choices": [{"message": {"content": txt, "tool_calls": [{"function": {"name": "get_weather"}}] if b.get("tools") else None}, "finish_reason": "stop"}],
                          "usage": {"completion_tokens": 20}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")

if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
