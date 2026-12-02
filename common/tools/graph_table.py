#!/usr/bin/env python
# Eager-versus-graph tables for the per-engine checks (common/vllm/graph_check.sh): one line per model and configuration, with the median and range of the repeats,
# and a summary table of the ratios. Logs of the same model (a rerun with a suffix) are merged by the model name inside PERF_JSON.
#   graph_table.py logs/gc_*.out [--summary-only]
import json, sys, statistics as st, collections

def load(path):
    out = []
    for l in open(path, errors="ignore"):
        if l.startswith("PERF_JSON="):
            try: out.append(json.loads(l.split("=", 1)[1]))
            except Exception: pass
    return out

def val(d, k):
    s = {x["len"]: x for x in d["single"]}; c = {x["c"]: x for x in d.get("conc", [])}; b = d.get("burst") or {}; n = d.get("natural") or {}
    return {"ttft128": s.get(128, {}).get("ttft_ms"), "ttft4k": s.get(4096, {}).get("ttft_ms"), "prefill4k": s.get(4096, {}).get("prefill_tok_s"), "burst": b.get("prefill_tok_s"),
            "decode": n.get("decode_tok_s") or s.get(128, {}).get("decode_tok_s"), "itl": s.get(128, {}).get("itl_ms"),
            "c1": c.get(1, {}).get("out_tok_s"), "c16": c.get(16, {}).get("out_tok_s"), "c64": c.get(64, {}).get("out_tok_s")}[k]

def cell(vs, nd=0):
    v = [x for x in vs if x is not None]
    if not v: return "-"
    f = f"{{:,.{nd}f}}"; m = st.median(v)
    return f.format(m) if len(v) == 1 else f"{f.format(m)} ({f.format(min(v))}-{f.format(max(v))})"

def med(R, k):
    v = [val(r, k) for r in R if val(r, k)]
    return st.median(v) if v else None

def main(paths, summary_only=False):
    by = collections.OrderedDict()
    for p in paths:
        for d in load(p): by.setdefault(d["model"], []).append(d)
    lines = ["| Model | Config (runs) | TTFT 128 (ms) | TTFT 4k (ms) | Prefill 4k (tok/s) | 16 x 4k burst (tok/s) | Decode (tok/s) | ITL (ms) | Out tok/s c=1 / 16 / 64 |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    summ = ["| Model | Decode, eager to graph (tok/s) | Decode ratio | c=16 ratio | c=64 ratio | 16 x 4k burst ratio | 4k-prompt TTFT ratio |", "|---|---|---:|---:|---:|---:|---:|"]
    fm = lambda x: "-" if x is None else f"{x:.2f}x"
    for m, rows in by.items():
        E = [r for r in rows if r["tag"].startswith("eager")]; G = [r for r in rows if r["tag"].startswith("graph")]
        for lab, R in (("eager", E), ("graph + batch", G)):
            if not R: continue
            c = [cell([val(r, k) for r in R], nd) for k, nd in (("ttft128", 0), ("ttft4k", 0), ("prefill4k", 0), ("burst", 0), ("decode", 1), ("itl", 1))]
            cc = " / ".join(cell([val(r, k) for r in R], 0) for k in ("c1", "c16", "c64"))
            lines.append(f"| {m if lab == 'eager' else ''} | {lab} (x{len(R)}) | " + " | ".join(c) + f" | {cc} |")
        if E and G:
            r = lambda k: (med(G, k) / med(E, k)) if med(E, k) and med(G, k) else None
            summ.append(f"| {m} | {med(E, 'decode'):.1f} to {med(G, 'decode'):.1f} | {fm(r('decode'))} | {fm(r('c16'))} | {fm(r('c64'))} | {fm(r('burst'))} | {fm(r('ttft4k'))} |")
    if not summary_only: print("\n".join(lines) + "\n")
    print("\n".join(summ))

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a, "--summary-only" in sys.argv)
