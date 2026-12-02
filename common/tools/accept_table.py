#!/usr/bin/env python
# Summarise ACCEPT_JSON lines (common/vllm/accept_serve.sh): median and range over the repeats, per mode and per-engine level.
#   accept_table.py logs/p3acc_trinity-large-w4a16.out [more logs]            -> markdown on stdout
import json, sys, statistics as st, collections

def rows(path):
    out = None
    for l in open(path, errors="ignore"):
        if l.startswith("ACCEPT_JSON="): out = json.loads(l.split("=", 1)[1])
    return out

def cell(v, nd=0):
    v = [x for x in v if x is not None]
    if not v: return "-"
    f = f"{{:,.{nd}f}}"
    return f.format(st.median(v)) if len(v) == 1 else f"{f.format(st.median(v))} ({f.format(min(v))}-{f.format(max(v))})"

def main(paths):
    for p in paths:
        d = rows(p)
        if not d: print(f"{p}: no ACCEPT_JSON"); continue
        g = collections.OrderedDict()
        for r in d["rows"]: g.setdefault((r["mode"], r["per_engine_level"], r["client_concurrency"]), []).append(r)
        print(f"**{d['key']}** (endpoint ready {d['ready_s']} s; median and range over repeats)\n")
        print("| Mode | Per-engine level | Clients | Repeats | Node agg (tok/s) | Per-request decode (tok/s) | TTFT p50 (ms) | TTFT max (ms) | Requests/s |"); print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for (m, lv, cc), rs in g.items():
            print(f"| {m} | {lv} | {cc} | {len(rs)} | {cell([r['agg_gen_tps'] for r in rs])} | {cell([r['per_req_decode_tps'] for r in rs], 1)} | {cell([r['ttft_ms_p50'] for r in rs])} | {cell([r.get('ttft_ms_max') for r in rs])} | {cell([r['req_s'] for r in rs], 2)} |")
        print()

if __name__ == "__main__":
    main(sys.argv[1:])
