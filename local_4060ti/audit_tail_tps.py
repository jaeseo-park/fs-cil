#!/usr/bin/env python
"""Step 2b(1) -- impact of the tail-step throughput bug on the reported numbers.

train.py (before the fix) logged   tps = (log_every if step else 1) * tok_per_step / (now - t_last)
also for the final step (step == steps-1), whose window holds only (steps-1) - last_logged_step steps, not log_every.
The tail line therefore over-states tok/s by a factor log_every / n_tail (small: 50/30 = 1.67x, 350M: 50/11 = 4.5x).
record/make_tables.py steady_tps() takes the median of the logged tok/s over steps >= 35 % of training, tail line included.
This script recomputes that median (a) as reported, (b) with the tail value corrected, (c) with the tail line dropped,
and the "train-step overhead" columns of record/REPORT.md that depend on it.  Writes local_4060ti/results/tail_tps_audit.json.
"""
import json, os, re, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout import RECORD, RES
RUNS = os.path.join(RECORD, "runs")           # frozen original training logs
LINE = re.compile(r"step (\d+)/(\d+) .* tok/s (\d+)K")


def parse(run):
    f = os.path.join(RUNS, run, "train_log.txt")
    if not os.path.exists(f):
        return None
    log_every = 50
    pts = []
    for line in open(f):
        if line.startswith("== "):
            try:
                log_every = json.loads(line.split(" | ", 1)[1]).get("log_every", 50)
            except Exception:
                pass
        m = LINE.match(line)
        if m:
            pts.append((int(m.group(1)), int(m.group(2)), float(m.group(3)) * 1e3))
    return pts, log_every


def medians(pts, log_every):
    total = pts[0][1]
    rep, cor, drop = [], [], []
    prev = -1
    tail = None
    for s, tot, v in pts:
        n_true = s - prev if prev >= 0 else 1
        n_used = log_every if s else 1
        vc = v * n_true / n_used
        if s == tot - 1 and n_true != n_used:
            tail = {"step": s, "n_steps_in_window": n_true, "logged_tok_s": v, "true_tok_s": vc, "inflation": n_used / n_true}
        if s >= 0.35 * tot:
            rep.append(v); cor.append(vc)
            if not (s == tot - 1 and n_true != n_used):
                drop.append(v)
        prev = s
    return float(np.median(rep)), float(np.median(cor)), float(np.median(drop)), tail


SB = ["base_s0", "base_s1", "base_s2", "base_s3", "base_s4"]
BB = ["base_big_s0", "base_big_s1", "base_big_s2"]
GROUPS = {  # REPORT.md 5.1 rows (method runs, baseline runs)
    "FS-CIL (final) small": (["f1_b1_L17_fl", "fs_s1", "fs_s2", "fs_s3", "fs_s4"], SB),
    "FS-CIL detached small": (["fs_det_s0", "fs_det_s1", "fs_det_s2"], SB),
    "FS-CIL beta0.05 small": (["fs_b05", "fs_b05_s1", "fs_b05_s2"], SB),
    "FS-CIL beta0.2+det small": (["fs_det_b2_s0", "fs_det_b2_s2"], SB),
    "FS-CIL (final) 350M": (["fs_big_s0", "fs_big_s1", "fs_big_s2"], BB),
    "FS-CIL beta0.05 350M": (["fs_b05_big_s2"], BB),
    "baseline+floor small": (["base_fl"], SB),
    "FS-CIL no CenterGrad small": (["fs_nocenter"], SB),
    "full hinge small": (["hinge_b01_fl", "hinge_b01_fl_s1", "hinge_b01_fl_s2"], SB),
    "control LB 0.001 small": (["base_lb001"], SB),
    "control lr 3e-3 small": (["base_lr3e3"], SB),
}


def main():
    per_run = {}
    for r in sorted(os.listdir(RUNS)):
        p = parse(r)
        if not p or not p[0]:
            continue
        rep, cor, drop, tail = medians(*p)
        per_run[r] = {"median_reported": rep, "median_tail_corrected": cor, "median_tail_dropped": drop, "tail": tail}
    out = {"per_run": per_run, "headline_overhead_pct": {}, "pareto_overhead_pct": {}}
    print(f"{'group':28s} {'reported':>9s} {'tail-fixed':>10s} {'tail-dropped':>12s}   (train-step overhead, REPORT 5.1)")
    for g, (M, B) in GROUPS.items():
        row = {}
        for key in ("median_reported", "median_tail_corrected", "median_tail_dropped"):
            bt = float(np.median([per_run[b][key] for b in B]))
            row[key] = float(np.mean([100 * (bt / per_run[m][key] - 1) for m in M]))
        out["headline_overhead_pct"][g] = row
        print(f"{g:28s} {row['median_reported']:+8.1f}% {row['median_tail_corrected']:+9.1f}% {row['median_tail_dropped']:+11.1f}%")
    changed = []
    for r in per_run:
        if r.startswith("base_big") or r.startswith("fs_big") or r.startswith("fs_b05_big") or r.startswith("hinge_big"):
            B = BB
        else:
            B = SB
        vals = {}
        for key in ("median_reported", "median_tail_corrected"):
            bt = float(np.median([per_run[b][key] for b in B]))
            vals[key] = 100 * (bt / per_run[r][key] - 1)
        out["pareto_overhead_pct"][r] = vals
        if f"{vals['median_reported']:+.0f}" != f"{vals['median_tail_corrected']:+.0f}":
            changed.append((r, vals["median_reported"], vals["median_tail_corrected"]))
    infl = [v["tail"]["inflation"] for v in per_run.values() if v["tail"]]
    print(f"\ntail lines found in {len(infl)} runs; inflation factor min/max {min(infl):.2f}/{max(infl):.2f}")
    print("per-run medians changed by the fix (rel.):",
          f"max {max(abs(v['median_tail_corrected']/v['median_reported']-1) for v in per_run.values())*100:.2f} %")
    print("Pareto-table overhead cells (rounded to 1 %) that change:", changed if changed else "none")
    out["pareto_cells_changed"] = changed
    json.dump(out, open(os.path.join(RES, "tail_tps_audit.json"), "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
