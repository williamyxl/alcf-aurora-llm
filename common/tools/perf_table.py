#!/usr/bin/env python
# Summarise PERF_JSON lines (common/serve/perf_bench.py) from one or more logs: eager versus graph per model, with the repeat spread.
#   perf_table.py logs/gc_granite-4.2-30b.out [more logs ...]        -> markdown tables on stdout
# Variants are grouped by the part of the tag before '_' (eager / graph / ...); with repeats the value shown is the median and the range.
import json, sys, statistics as st, collections

def load(path):
    out = []
    for l in open(path, errors="ignore"):
        if l.startswith("PERF_JSON="):
            try: out.append(json.loads(l.split("=", 1)[1]))
            except Exception: pass
    return out

def get(d, key):
    s = {x["len"]: x for x in d["single"]}; c = {x["c"]: x for x in d.get("conc", [])}; b = d.get("burst") or {}; n = d.get("natural") or {}; p = d.get("prefix") or {}
    f = {
      "ttft128": s.get(128, {}).get("ttft_ms"), "ttft1k": s.get(1024, {}).get("ttft_ms"), "ttft4k": s.get(4096, {}).get("ttft_ms"),
      "prefill4k": s.get(4096, {}).get("prefill_tok_s"), "burst": b.get("prefill_tok_s"), "decode": n.get("decode_tok_s") or s.get(128, {}).get("decode_tok_s"),
      "itl": s.get(128, {}).get("itl_ms"), "c1": c.get(1, {}).get("out_tok_s"), "c16": c.get(16, {}).get("out_tok_s"), "c64": c.get(64, {}).get("out_tok_s"),
      "repeat4k": p.get("ttft_repeat_ms"),
    }
    return f[key]

def cell(vals, nd=0):
    v = [x for x in vals if x is not None]
    if not v: return "-"
    m = st.median(v); fmt = f"{{:,.{nd}f}}"
    if len(v) == 1: return fmt.format(m)
    return f"{fmt.format(m)} ({fmt.format(min(v))}-{fmt.format(max(v))})"

COLS = [("ttft128", "TTFT 128 (ms)", 0), ("ttft4k", "TTFT 4k (ms)", 0), ("prefill4k", "Prefill 4k (tok/s)", 0), ("burst", "16 x 4k burst (tok/s)", 0),
        ("decode", "Decode (tok/s)", 1), ("itl", "ITL (ms)", 1), ("c1", "Out tok/s c=1", 0), ("c16", "Out tok/s c=16", 0), ("c64", "Out tok/s c=64", 0)]

def main(paths):
    by_model = collections.OrderedDict()                   # logs of the same model (a rerun with a suffix) are merged
    for path in paths:
        for d in load(path): by_model.setdefault(d.get("model", path), []).append(d)
    for name, rows in by_model.items():
        name = name.split("/")[-1]
        groups = collections.OrderedDict()
        for d in rows: groups.setdefault(d["tag"].split("_")[0], []).append(d)
        cols = [c for c in COLS if any(get(d, c[0]) is not None for d in rows)]
        print(f"**{name}** ({', '.join(f'{k} x{len(v)}' for k, v in groups.items())}; median and range of the repeats)\n")
        print("| Variant | " + " | ".join(c[1] for c in cols) + " |"); print("|---|" + "---:|" * len(cols))
        for k, v in groups.items():
            print(f"| {k} | " + " | ".join(cell([get(d, c[0]) for d in v], c[2]) for c in cols) + " |")
        if "eager" in groups and "graph" in groups:
            ratios = []
            for key, label, nd in cols:
                e = [x for x in (get(d, key) for d in groups["eager"]) if x]; g = [x for x in (get(d, key) for d in groups["graph"]) if x]
                if e and g: ratios.append((label, st.median(g) / st.median(e)))
            print("\nGraph / eager ratio of the medians: " + "; ".join(f"{l} {r:.2f}x" for l, r in ratios))
        print()

if __name__ == "__main__":
    main(sys.argv[1:])
