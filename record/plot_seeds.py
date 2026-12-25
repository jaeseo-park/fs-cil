#!/usr/bin/env python
# Per-run PPL changes (prose vs code) of baseline seeds and FS-CIL runs, relative to the mean of the baseline seeds of the
# same scale; dashed box = the +1 % budget on both domains.
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
L = lambda n: json.load(open(os.path.join(HERE, "runs", n, "eval.json"))) if os.path.exists(os.path.join(HERE, "runs", n, "eval.json")) else None
groups = [
    ("small baseline seeds", ["base_s0", "base_s1", "base_s2", "base_s3", "base_s4"], "small", "#444444", "s"),
    ("small FS-CIL beta 0.1", ["f1_b1_L17_fl", "fs_s1", "fs_s2", "fs_s3", "fs_s4"], "small", "#2ca02c", "o"),
    ("small FS-CIL beta 0.05", ["fs_b05", "fs_b05_s1", "fs_b05_s2"], "small", "#9467bd", "o"),
    ("350M baseline seeds", ["base_big_s0", "base_big_s1", "base_big_s2"], "big", "#444444", "D"),
    ("350M FS-CIL beta 0.1", ["fs_big_s0", "fs_big_s1", "fs_big_s2"], "big", "#d62728", "^"),
    ("350M FS-CIL beta 0.05", ["fs_b05_big_s2"], "big", "#ff7f0e", "^"),
]
base = {"small": [n for n in groups[0][1] if L(n)], "big": [n for n in groups[3][1] if L(n)]}
ref = {k: (np.mean([L(n)["prose"]["val_ppl"] for n in v]), np.mean([L(n)["code"]["val_ppl"] for n in v])) for k, v in base.items() if v}
fig, ax = plt.subplots(figsize=(7, 6))
for lab, names, sc, col, mk in groups:
    pts = [(100 * (L(n)["prose"]["val_ppl"] / ref[sc][0] - 1), 100 * (L(n)["code"]["val_ppl"] / ref[sc][1] - 1)) for n in names if L(n) and sc in ref]
    if pts:
        ax.scatter(*zip(*pts), c=col, marker=mk, s=55, label=f"{lab} (n={len(pts)})", alpha=0.85)
        mx, my = np.mean(pts, 0)
        if len(pts) > 1 and "baseline" not in lab:
            ax.scatter([mx], [my], c=col, marker="*", s=260, edgecolors="k")
ax.plot([-3, 1, 1], [1, 1, -3], "k--", lw=1)
ax.axhline(0, c="grey", lw=0.5); ax.axvline(0, c="grey", lw=0.5)
ax.set_xlabel("prose PPL change vs baseline-seed mean (%)"); ax.set_ylabel("code PPL change vs baseline-seed mean (%)")
ax.set_title("Per-run quality change (stars = means; dashed = +1 % budget)")
ax.set_xlim(-1.5, 2.5); ax.set_ylim(-1.5, 2.6); ax.legend(fontsize=7, loc="upper left")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "seeds_ppl.png"), dpi=140); print("saved seeds_ppl.png")
