#!/usr/bin/env python
# Pareto plot: cross-domain miss@20 reduction vs worst-domain PPL change, for all small runs.
import json, os, glob, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
base = sys.argv[1].split(",") if len(sys.argv) > 1 else ["base_s0", "base_s1", "base_s2", "base_s3", "base_s4"]
pat = sys.argv[2] if len(sys.argv) > 2 else "*"
B = [json.load(open(os.path.join(HERE, "runs", b, "eval.json"))) for b in base if os.path.exists(os.path.join(HERE, "runs", b, "eval.json"))]
bp = np.mean([b["prose"]["val_ppl"] for b in B]); bc = np.mean([b["code"]["val_ppl"] for b in B])
bm20 = np.mean([b["cross"]["miss@20"] for b in B]); bm25 = np.mean([b["cross"]["miss@25"] for b in B])
pts = []
for p in sorted(glob.glob(os.path.join(HERE, "runs", pat, "eval.json"))):
    n = os.path.basename(os.path.dirname(p))
    r = json.load(open(p))
    if r["config"]["d_model"] != B[0]["config"]["d_model"]:
        continue
    dp = 100 * (r["prose"]["val_ppl"] / bp - 1); dc = 100 * (r["code"]["val_ppl"] / bc - 1)
    x20 = 100 * (1 - r["cross"]["miss@20"] / bm20); x25 = 100 * (1 - r["cross"]["miss@25"] / bm25)
    pts.append((n, max(dp, dc), dp, dc, x20, x25, r["dead_experts"]))
fig, ax = plt.subplots(figsize=(9, 6))
for n, w, dp, dc, x20, x25, dead in pts:
    fam = "base" if n.startswith("base") else ("FS-CIL (free-slot + floor)" if (n.startswith("fs") or n.endswith("_fl")) and ("free1" in n or n.startswith("f1") or n.startswith("fs"))
                                            else ("free-slot" if ("free1" in n or n.startswith("f1")) else "full-hinge/other"))
    col = {"base": "#444444", "free-slot": "#1f77b4", "FS-CIL (free-slot + floor)": "#2ca02c", "full-hinge/other": "#d62728"}[fam]
    mk = "x" if dead > 0 else "o"
    ax.scatter(x20, w, c=col, marker=mk, s=40, label=fam)
    ax.annotate(n, (x20, w), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax.axhline(1.0, ls="--", c="k", lw=0.8); ax.axvline(30, ls="--", c="k", lw=0.8)
ax.fill_between([30, 100], -2, 1.0, color="green", alpha=0.06)
ax.set_xlabel("cross-domain LRU miss reduction @20% cache (%)")
ax.set_ylabel("worst-domain PPL change vs baseline mean (%)  [max(prose, code)]")
ax.set_title("Locality vs quality (o = no dead experts, x = dead experts present)")
ax.set_xlim(-5, 100); ax.set_ylim(-1.5, 5.6)
hd, lb = ax.get_legend_handles_labels(); u = dict(zip(lb, hd)); ax.legend(u.values(), u.keys(), fontsize=8, loc="upper right")
plt.tight_layout()
out = os.path.join(HERE, "pareto_small.png")
plt.savefig(out, dpi=140)
print("saved", out)
