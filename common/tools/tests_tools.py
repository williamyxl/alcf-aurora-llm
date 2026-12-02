#!/usr/bin/env python
# Tests of the table tools (common/tools/graph_table.py, accept_table.py, perf_table.py) on synthetic logs. Run:  python3 common/tools/tests_tools.py
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); fails = []
def chk(name, got, want):
    ok = got == want; print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got!r} want {want!r}"))
    if not ok: fails.append(name)
def perf(tag, model, dec, itl, c16):
    return "PERF_JSON=" + json.dumps({"tag": tag, "model": model, "single": [{"len": 128, "ttft_ms": 60, "decode_tok_s": dec, "itl_ms": itl}, {"len": 4096, "ttft_ms": 500, "prefill_tok_s": 8000}],
                                       "conc": [{"c": 1, "out_tok_s": dec}, {"c": 16, "out_tok_s": c16}, {"c": 64, "out_tok_s": c16 * 2}], "burst": {"prefill_tok_s": 9000}})
d = tempfile.mkdtemp()
open(f"{d}/a.out", "w").write("\n".join([perf("eager_1", "m1", 20.0, 50, 200), perf("eager_2", "m1", 22.0, 45, 220), perf("graph_1", "m1", 60.0, 16, 400), perf("graph_2", "m1", 66.0, 15, 440)]) + "\n")
open(f"{d}/b.out", "w").write(perf("eager_1", "m2", 30.0, 33, 300) + "\n" + perf("graph_1", "m2", 21.0, 47, 250) + "\n")
out = subprocess.run([sys.executable, f"{HERE}/graph_table.py", f"{d}/a.out", f"{d}/b.out"], capture_output=True, text=True).stdout
chk("median of two eager runs is 21.0", "21.0" in out.split("| m1")[1].split("\n")[0] or "21.0 (20.0-22.0)" in out, True)
chk("graph ratio for m1 is 3.00x (63.0 / 21.0)", "| m1 | 21.0 to 63.0 | 3.00x |" in out, True)
chk("a model where the graph is slower shows a ratio below 1", "| m2 | 30.0 to 21.0 | 0.70x |" in out, True)
chk("range of repeats is printed", "63.0 (60.0-66.0)" in out, True)
open(f"{d}/acc.out", "w").write("ACCEPT_JSON=" + json.dumps({"key": "k", "ready_s": 100, "rows": [{"mode": "lb", "repeat": r, "per_engine_level": 1, "client_concurrency": 6, "agg_gen_tps": a, "req_s": 1.0, "ttft_ms_p50": 50, "ttft_ms_max": 60, "per_req_decode_tps": 40.0} for r, a in ((1, 100), (2, 110), (3, 105))]}) + "\n")
out = subprocess.run([sys.executable, f"{HERE}/accept_table.py", f"{d}/acc.out"], capture_output=True, text=True).stdout
chk("accept_table median and range", "105 (100-110)" in out, True)
out = subprocess.run([sys.executable, f"{HERE}/perf_table.py", f"{d}/a.out"], capture_output=True, text=True).stdout
chk("perf_table graph/eager ratio line", "Graph / eager ratio of the medians" in out, True)
print("\nRESULT:", "ALL PASS" if not fails else f"{len(fails)} FAIL"); sys.exit(1 if fails else 0)
