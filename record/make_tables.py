#!/usr/bin/env python
# Builds the markdown tables of REPORT.md from runs/*/eval.json.
import json, os, glob, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(n):
    p = os.path.join(HERE, "runs", n, "eval.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    tt = None
    for line in open(os.path.join(HERE, "runs", n, "train_log.txt")):
        if line.startswith("train done"):
            tt = float(line.split()[2].rstrip("s"))
    r["_tt"] = tt
    r["_tps"] = steady_tps(n)
    return r


def steady_tps(n):
    """median instantaneous training throughput (tok/s) over log lines in the fully-ramped phase (>= 35 % of steps)"""
    v = []
    for line in open(os.path.join(HERE, "runs", n, "train_log.txt")):
        m = re.match(r"step (\d+)/(\d+) .* tok/s (\d+)K", line)
        if m and int(m.group(1)) >= 0.35 * int(m.group(2)):
            v.append(float(m.group(3)) * 1e3)
    return float(np.median(v)) if v else None


def ms(vals, fmt="{:.3f}"):
    vals = [v for v in vals if v is not None]
    if len(vals) == 1:
        return fmt.format(vals[0])
    return (fmt + " ± " + fmt).format(np.mean(vals), np.std(vals, ddof=1))


def group_table(groups, title):
    """groups: list of (label, [run names])"""
    rows = []
    hdr = ["model", "seeds", "prose PPL", "code PPL", "cross PPL", "cross miss@15", "cross miss@20", "cross miss@25",
           "cross miss@35", "avg miss@20 (3 streams)", "avg miss@25", "dead experts", "min load/uniform", "uniq experts / 128 tok", "train s"]
    for lab, names in groups:
        R = [load(n) for n in names]
        R = [r for r in R if r]
        if not R:
            continue
        rows.append([lab, str(len(R)),
                     ms([r["prose"]["val_ppl"] for r in R], "{:.2f}"), ms([r["code"]["val_ppl"] for r in R], "{:.3f}"),
                     ms([r["cross"]["val_ppl"] for r in R], "{:.2f}"),
                     *[ms([r["cross"][f"miss@{c}"] for r in R]) for c in (15, 20, 25, 35)],
                     ms([r["avg_miss@20"] for r in R]), ms([r["avg_miss@25"] for r in R]),
                     ms([r["dead_experts"] for r in R], "{:.0f}"), ms([r["load_share_min_over_uniform"] for r in R], "{:.2f}"),
                     ms([r["cross"]["unique_per_128win"] for r in R], "{:.1f}"), ms([r["_tt"] for r in R], "{:.0f}")])
    out = [f"**{title}**", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def rel_table(base, meth, title):
    """per-seed paired + mean-vs-mean relative changes"""
    B = [load(n) for n in base]; M = [load(n) for n in meth]
    B = [b for b in B if b]; M = [m for m in M if m]
    if not B or not M:
        return ""
    def mean(R, f):
        return np.mean([f(r) for r in R])
    lines = [f"**{title}**", "",
             "| comparison | prose PPL Δ% | code PPL Δ% | cross PPL Δ% | cross miss@15 Δ% | cross miss@20 Δ% | cross miss@25 Δ% | cross miss@35 Δ% | avg(3 streams) miss@20 Δ% | avg miss@25 Δ% | prose-stream miss@20 Δ% | code-stream miss@20 Δ% |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def row(lab, b, m):
        f = lambda key: 100 * (m(key) / b(key) - 1)
        return "| " + lab + " | " + " | ".join(f"{v:+.2f}" for v in [
            f(lambda r: r["prose"]["val_ppl"]), f(lambda r: r["code"]["val_ppl"]), f(lambda r: r["cross"]["val_ppl"]),
            f(lambda r: r["cross"]["miss@15"]), f(lambda r: r["cross"]["miss@20"]), f(lambda r: r["cross"]["miss@25"]),
            f(lambda r: r["cross"]["miss@35"]), f(lambda r: r["avg_miss@20"]), f(lambda r: r["avg_miss@25"]),
            f(lambda r: r["prose"]["miss@20"]), f(lambda r: r["code"]["miss@20"])]) + " |"
    lines.append(row(f"mean of {len(M)} vs mean of {len(B)}", lambda k: mean(B, k), lambda k: mean(M, k)))
    for i, (b, m) in enumerate(zip(B, M)):
        lines.append(row(f"seed {i} paired", lambda k, b=b: k(b), lambda k, m=m: k(m)))
    return "\n".join(lines)


def pareto_table(base, names, title):
    B = [load(n) for n in base]
    B = [b for b in B if b]
    bt = float(np.median([b["_tps"] for b in B]))
    mean = lambda f: np.mean([f(b) for b in B])
    hdr = ["run", "prose PPL Δ%", "code PPL Δ%", "cross-domain miss reduction @20% / @25% (%)", "avg-3-stream reduction @20/@25 (%)",
           "dead experts", "train-step overhead (steady-state tok/s)"]
    out = [f"**{title}**", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for n in names:
        r = load(n)
        if r is None:
            continue
        dp = 100 * (r["prose"]["val_ppl"] / mean(lambda b: b["prose"]["val_ppl"]) - 1)
        dc = 100 * (r["code"]["val_ppl"] / mean(lambda b: b["code"]["val_ppl"]) - 1)
        x20 = 100 * (1 - r["cross"]["miss@20"] / mean(lambda b: b["cross"]["miss@20"]))
        x25 = 100 * (1 - r["cross"]["miss@25"] / mean(lambda b: b["cross"]["miss@25"]))
        a20 = 100 * (1 - r["avg_miss@20"] / mean(lambda b: b["avg_miss@20"]))
        a25 = 100 * (1 - r["avg_miss@25"] / mean(lambda b: b["avg_miss@25"]))
        ovh = 100 * (bt / r["_tps"] - 1) if r["_tps"] else float("nan")
        out.append(f"| {n} | {dp:+.2f} | {dc:+.2f} | {x20:.1f} / {x25:.1f} | {a20:.1f} / {a25:.1f} | {r['dead_experts']} | {ovh:+.0f}% |")
    return "\n".join(out)


def headline_table(rows, title):
    """rows: list of (label, [method runs], [baseline runs]); method runs compared with the MEAN of the baseline runs
    of the same scale. Reports mean ± sd over seeds (sd of the per-seed relative changes) and the per-seed pass count."""
    hdr = ["model / setting", "seeds", "prose PPL Δ%", "code PPL Δ%", "cross miss red. @20%", "cross miss red. @25%",
           "3-stream avg red. @20 / @25", "dead experts (max)", "train-step overhead", "seeds passing all criteria"]
    out = [f"**{title}**", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for lab, M, Bn in rows:
        B = [load(n) for n in Bn]; B = [b for b in B if b]
        R = [load(n) for n in M]; R = [r for r in R if r]
        if not B or not R:
            continue
        bm = lambda f: np.mean([f(b) for b in B])
        bt = float(np.median([b["_tps"] for b in B]))
        def stat(f, base_f, rel="ppl"):
            v = []
            for r in R:
                if rel == "ppl":
                    v.append(100 * (f(r) / bm(base_f) - 1))
                else:
                    v.append(100 * (1 - f(r) / bm(base_f)))
            return v
        dp = stat(lambda r: r["prose"]["val_ppl"], lambda b: b["prose"]["val_ppl"])
        dc = stat(lambda r: r["code"]["val_ppl"], lambda b: b["code"]["val_ppl"])
        x20 = stat(lambda r: r["cross"]["miss@20"], lambda b: b["cross"]["miss@20"], "red")
        x25 = stat(lambda r: r["cross"]["miss@25"], lambda b: b["cross"]["miss@25"], "red")
        a20 = stat(lambda r: r["avg_miss@20"], lambda b: b["avg_miss@20"], "red")
        a25 = stat(lambda r: r["avg_miss@25"], lambda b: b["avg_miss@25"], "red")
        ov = [100 * (bt / r["_tps"] - 1) for r in R if r["_tps"]]
        npass = sum(1 for i, r in enumerate(R) if dp[i] <= 1.0 and dc[i] <= 1.0 and x20[i] >= 30 and x25[i] >= 30 and r["dead_experts"] == 0)
        f = lambda v, d=2: (f"{np.mean(v):+.{d}f} ± {np.std(v, ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:+.{d}f}")
        g = lambda v: (f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}")
        is_base = list(M) == list(Bn)
        out.append(f"| {lab} | {len(R)} | {f(dp)} | {f(dc)} | {g(x20)} | {g(x25)} | {np.mean(a20):.1f} / {np.mean(a25):.1f} | "
                   f"{max(r['dead_experts'] for r in R)} | {'(reference)' if is_base else f'{np.mean(ov):+.1f} %'} | {'—' if is_base else f'{npass}/{len(R)}'} |")
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    small_base = [n for n in ["base_s0", "base_s1", "base_s2", "base_s3", "base_s4"] if load(n)]
    small_fs = [n for n in ["f1_b1_L17_fl", "fs_s1", "fs_s2", "fs_s3", "fs_s4"] if load(n)]
    big_base = [n for n in ["base_big_s0", "base_big_s1", "base_big_s2"] if load(n)]
    big_fs = [n for n in ["fs_big_s0", "fs_big_s1", "fs_big_s2"] if load(n)]
    print(group_table([("baseline (Switch LB 0.01)", small_base), ("FS-CIL (ours)", small_fs),
                       ("baseline + floor (ablation)", ["base_fl", "base_fl_s1"])], "Small scale (135M total / 41M active, 120M tokens)"))
    print()
    print(rel_table(small_base, small_fs, "Small scale: FS-CIL vs baseline (relative change, negative miss = reduction)"))
    print()
    print(group_table([("baseline (Switch LB 0.01)", big_base), ("FS-CIL (ours)", big_fs)], "Validation scale (350M total / 85M active, 240M tokens)"))
    print()
    print(rel_table(big_base, big_fs, "Validation scale: FS-CIL vs baseline"))
    print()
    order = ["base_s0", "base_s1", "base_s2", "base_fl", "base_fl_s1", "base_lr3e3",
             "cil_h_b01", "cil_h_b003", "cil_h_b01_bb", "cil_h_b01_c", "cil_hmax_b03_c", "cil_h_b01_cd",
             "cil_free1_b03_c", "f1_b03_doc", "cil_free1_b1_c", "f1_b1_L17", "f1_b1_L17_s1", "f1_b1_L17_lb0",
             "f1_b1_L17_cap1", "f1_b1_L17_cap1_fl", "f1_b1_L17_fl", "fs_s1", "fs_s2",
             "tv_b1_fl", "win_b03_fl", "hinge_b01_fl", "f1_b3_L17", "f1_b1_L17_C46", "f1_b1_L17_t2"]
    print(pareto_table(small_base, order, "All small-scale runs vs. mean of 3 baseline seeds"))
