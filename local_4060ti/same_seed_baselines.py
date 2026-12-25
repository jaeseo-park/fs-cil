#!/usr/bin/env python
"""Step 2c -- comparison-group check for record/REPORT.md section 5.1.  Every row of the headline table is compared with the mean of ALL
baseline seeds of its scale (small: s0-s4).  Rows that only have seeds s0-s2 (or fewer) are therefore compared with a
baseline mean that includes seeds 3-4, whose PPL happens to be higher -- which flatters those rows.  This prints, for
every row, the Δ vs the full baseline mean (as reported) next to the Δ vs the mean of the baselines with the SAME seeds,
and the per-seed pass counts under both references.  Writes local_4060ti/results/same_seed_baselines.json."""
import json, os, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout import RECORD, RES


def load(n):
    p = os.path.join(RECORD, "runs", n, "eval.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    head = open(os.path.join(RECORD, "runs", n, "train_log.txt"), encoding="utf-8").readline()
    r["_seed"] = json.loads(head.split(" | ", 1)[1])["seed"]
    return r


SB = ["base_s0", "base_s1", "base_s2", "base_s3", "base_s4"]
BB = ["base_big_s0", "base_big_s1", "base_big_s2"]
ROWS = [("FS-CIL (final) — small", ["f1_b1_L17_fl", "fs_s1", "fs_s2", "fs_s3", "fs_s4"], SB),
        ("FS-CIL + detached locality grad — small", ["fs_det_s0", "fs_det_s1", "fs_det_s2"], SB),
        ("FS-CIL beta 0.05 — small", ["fs_b05", "fs_b05_s1", "fs_b05_s2"], SB),
        ("FS-CIL beta 0.2 + detached — small", ["fs_det_b2_s0", "fs_det_b2_s2"], SB),
        ("FS-CIL (final) — big (350 M)", ["fs_big_s0", "fs_big_s1", "fs_big_s2"], BB),
        ("FS-CIL beta 0.05 — big (350 M)", ["fs_b05_big_s2"], BB),
        ("ablation: baseline + floor only — small", ["base_fl"], SB),
        ("ablation: FS-CIL without CenterGrad — small", ["fs_nocenter"], SB),
        ("full hinge + CenterGrad + floor — small", ["hinge_b01_fl", "hinge_b01_fl_s1", "hinge_b01_fl_s2"], SB),
        ("control: LB 0.001 — small", ["base_lb001"], SB),
        ("control: lr 3e-3 — small", ["base_lr3e3"], SB)]


def stats(R, B):
    bp = np.mean([b["prose"]["val_ppl"] for b in B]); bc = np.mean([b["code"]["val_ppl"] for b in B])
    b20 = np.mean([b["cross"]["miss@20"] for b in B]); b25 = np.mean([b["cross"]["miss@25"] for b in B])
    dp = [100 * (r["prose"]["val_ppl"] / bp - 1) for r in R]
    dc = [100 * (r["code"]["val_ppl"] / bc - 1) for r in R]
    x20 = [100 * (1 - r["cross"]["miss@20"] / b20) for r in R]
    x25 = [100 * (1 - r["cross"]["miss@25"] / b25) for r in R]
    npass = sum(1 for i, r in enumerate(R) if dp[i] <= 1 and dc[i] <= 1 and x20[i] >= 30 and x25[i] >= 30 and r["dead_experts"] == 0)
    return {"prose": float(np.mean(dp)), "code": float(np.mean(dc)), "x20": float(np.mean(x20)), "x25": float(np.mean(x25)),
            "prose_runs": dp, "code_runs": dc, "pass": npass, "n": len(R)}


def paired(R, Bmap):
    out = []
    for r in R:
        b = Bmap[r["_seed"]]
        out.append((100 * (r["prose"]["val_ppl"] / b["prose"]["val_ppl"] - 1), 100 * (r["code"]["val_ppl"] / b["code"]["val_ppl"] - 1)))
    return out


def main():
    res = []
    print(f"{'row':44s} {'seeds':8s} | {'vs all baseline seeds':24s} | {'vs same-seed baselines':26s} | paired mean (p/c)")
    for lab, Mn, Bn in ROWS:
        R = [load(n) for n in Mn]; B = [load(n) for n in Bn]
        seeds = sorted(r["_seed"] for r in R)
        Bs = [b for b in B if b["_seed"] in seeds]
        a, s = stats(R, B), stats(R, Bs)
        pr = paired(R, {b["_seed"]: b for b in B})
        row = {"row": lab, "runs": Mn, "seeds": seeds, "baseline_all": Bn, "baseline_same_seed": [n for n, b in zip(Bn, B) if b["_seed"] in seeds],
               "vs_all": a, "vs_same_seed": s, "paired_mean_prose": float(np.mean([p for p, _ in pr])),
               "paired_mean_code": float(np.mean([c for _, c in pr]))}
        res.append(row)
        print(f"{lab:44s} {','.join(map(str, seeds)):8s} | {a['prose']:+.2f} / {a['code']:+.2f}  pass {a['pass']}/{a['n']}    | "
              f"{s['prose']:+.2f} / {s['code']:+.2f}  pass {s['pass']}/{s['n']}      | {row['paired_mean_prose']:+.2f} / {row['paired_mean_code']:+.2f}")
    sb = [load(n) for n in SB]
    print("\nsmall baseline prose PPL by seed:", {b["_seed"]: round(b["prose"]["val_ppl"], 2) for b in sb},
          "| code:", {b["_seed"]: round(b["code"]["val_ppl"], 3) for b in sb})
    json.dump(res, open(os.path.join(RES, "same_seed_baselines.json"), "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
