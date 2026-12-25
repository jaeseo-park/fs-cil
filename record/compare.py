#!/usr/bin/env python
# Summarise eval.json files of runs vs a baseline (mean over the given baseline runs).
import json, os, sys, glob, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="base_s0,base_s1,base_s2")          # comma list of baseline runs (averaged)
ap.add_argument("runs", nargs="*")
ap.add_argument("--md", action="store_true")
a = ap.parse_args()


def load(name):
    p = os.path.join(HERE, "runs", name, "eval.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    tl = os.path.join(HERE, "runs", name, "train_log.txt")
    tt = None
    for line in open(tl):
        if line.startswith("train done"):
            tt = float(line.split()[2].rstrip("s"))
    r["_train_time"] = tt
    return r


bases = [load(b) for b in a.base.split(",")]
bases = [b for b in bases if b]
if not bases:
    sys.exit("no baseline")


def bavg(f):
    return float(np.mean([f(b) for b in bases]))


runs = a.runs or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(HERE, "runs", "*", "eval.json")))
hdr = ["run", "dProse%", "dCode%", "dCross%", "x@15", "x@20", "x@25", "x@35", "avg@20", "avg@25", "p@20", "c@20",
       "dead", "uniq/seq", "uniq/128", "switch", "ovh%", "PASS"]
rows = []
bt = min(b["_train_time"] for b in bases if b["_train_time"])
for n in runs:
    r = load(n)
    if r is None:
        continue
    def rel(f):
        return 100 * (f(r) / bavg(f) - 1)
    def red(f):
        return 100 * (1 - f(r) / bavg(f))
    dp = rel(lambda x: x["prose"]["val_ppl"]); dc = rel(lambda x: x["code"]["val_ppl"]); dx = rel(lambda x: x["cross"]["val_ppl"])
    x = {c: red(lambda q, c=c: q["cross"][f"miss@{c}"]) for c in (15, 20, 25, 35)}
    av20 = red(lambda q: q["avg_miss@20"]); av25 = red(lambda q: q["avg_miss@25"])
    p20 = red(lambda q: q["prose"]["miss@20"]); c20 = red(lambda q: q["code"]["miss@20"])
    ok = dp <= 1.0 and dc <= 1.0 and min(x[20], x[25], av20, av25) >= 30 and r["dead_experts"] == 0
    ovh = 100 * ((r["_train_time"] or 0) / bt - 1) if bt else 0
    rows.append([n, f"{dp:+.2f}", f"{dc:+.2f}", f"{dx:+.2f}", f"{x[15]:.1f}", f"{x[20]:.1f}", f"{x[25]:.1f}", f"{x[35]:.1f}",
                 f"{av20:.1f}", f"{av25:.1f}", f"{p20:.1f}", f"{c20:.1f}", str(r["dead_experts"]),
                 f"{r['cross']['unique_per_seq']:.1f}", f"{r['cross']['unique_per_128win']:.1f}", f"{r['cross']['switch_rate']:.3f}",
                 f"{ovh:+.0f}", "YES" if ok else "no"])
print("baseline:", a.base, "| prose ppl %.3f code ppl %.3f | cross miss@20 %.4f @25 %.4f | avg@20 %.4f @25 %.4f" % (
    bavg(lambda b: b["prose"]["val_ppl"]), bavg(lambda b: b["code"]["val_ppl"]),
    bavg(lambda b: b["cross"]["miss@20"]), bavg(lambda b: b["cross"]["miss@25"]),
    bavg(lambda b: b["avg_miss@20"]), bavg(lambda b: b["avg_miss@25"])))
print("(dX% = PPL change vs baseline; x@C = relative miss-rate REDUCTION on cross stream at cache ratio C%; avg = mean of prose/code/cross; p/c = prose/code stream)")
if a.md:
    print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(r) + " |")
else:
    w = [max(len(h), max((len(r[i]) for r in rows), default=0)) for i, h in enumerate(hdr)]
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
    for r in rows:
        print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)))
