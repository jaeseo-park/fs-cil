#!/usr/bin/env python
"""Compare a local eval_frozen.py output with the reference record/runs/<run>/eval.json produced on the training machine.
Usage: python local_4060ti/compare_eval.py REF.json LOCAL.json [LOCAL2.json ...] [--md OUT.md] [--json OUT.json]
"""
import argparse, json, math, os, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCALARS = ["val_loss", "val_ppl", "miss@15", "miss@20", "miss@25", "miss@35", "unique_per_seq", "unique_per_128win",
           "switch_rate"]
CROSS_EXTRA = ["prose_seg_ppl", "code_seg_ppl", "miss@20_after_switch64", "miss@20_steady", "miss@25_after_switch64",
               "miss@25_steady"]
TOP = ["avg_miss@20", "avg_miss@25", "dead_experts", "zero_load_experts", "load_share_min_over_uniform",
       "load_share_max_over_uniform", "load_entropy_norm"]


def rows(ref, loc):
    out = []
    for d in ("prose", "code", "cross"):
        for k in SCALARS + (CROSS_EXTRA if d == "cross" else []):
            out.append((f"{d}.{k}", ref[d][k], loc[d][k]))
    for k in TOP:
        out.append((k, ref[k], loc[k]))
    out.append(("per_layer_dead", ref["per_layer_dead"], loc["per_layer_dead"]))
    for d in ("prose", "code", "cross"):
        for r in (20, 25):
            a, b = ref[d]["per_layer"][f"miss@{r}"], loc[d]["per_layer"][f"miss@{r}"]
            out.append((f"{d}.per_layer_miss@{r} max|diff|", 0.0, max(abs(x - y) for x, y in zip(a, b))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("local", nargs="+")
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    locs = [json.load(open(p)) for p in a.local]
    names = [os.path.basename(p) for p in a.local]
    hdr = "| metric | reference (training GPU) | " + " | ".join(f"{n} | Δ" for n in names) + " |"
    md = [f"Reference: `{a.ref}`", "", hdr, "|---|---|" + "---|---|" * len(locs)]
    summary = {"ref": a.ref, "local": a.local, "checks": []}
    table = [rows(ref, l) for l in locs]
    for i in range(len(table[0])):
        name, rv, _ = table[0][i]
        cells = []
        for t in table:
            _, _, lv = t[i]
            if isinstance(rv, list):
                cells += [str(lv), "same" if lv == rv else "DIFF"]
            elif name.endswith("max|diff|"):
                cells += [f"{lv:.2e}", ""]
            else:
                d = lv - rv
                rel = (100 * d / rv) if rv else float("nan")
                fmt = "{:.0f}" if isinstance(rv, int) else "{:.6g}"
                cells += [fmt.format(lv), (f"{d:+.0f}" if isinstance(rv, int) else f"{d:+.2e} ({rel:+.3f} %)")]
        rvs = str(rv) if isinstance(rv, list) else ("—" if name.endswith("max|diff|") else
                                                     ("{:.0f}" if isinstance(rv, int) else "{:.6g}").format(rv))
        md.append(f"| {name} | {rvs} | " + " | ".join(cells) + " |")
    # headline checks
    for p, l in zip(a.local, locs):
        c = {"file": p}
        for d in ("prose", "code", "cross"):
            c[f"{d}_ppl_rel_diff_pct"] = 100 * (l[d]["val_ppl"] / ref[d]["val_ppl"] - 1)
            for r in (15, 20, 25, 35):
                c[f"{d}_miss@{r}_abs_diff"] = l[d][f"miss@{r}"] - ref[d][f"miss@{r}"]
        c["dead_experts_ref"], c["dead_experts_local"] = ref["dead_experts"], l["dead_experts"]
        c["eval_frozen_sha256_same"] = l["eval_frozen_sha256"] == ref["eval_frozen_sha256"]
        c["data_sha256_same"] = l["data_sha256"] == ref["data_sha256"]
        c["max_abs_ppl_rel_diff_pct"] = max(abs(c[f"{d}_ppl_rel_diff_pct"]) for d in ("prose", "code", "cross"))
        c["max_abs_miss_diff"] = max(abs(c[f"{d}_miss@{r}_abs_diff"]) for d in ("prose", "code", "cross") for r in (15, 20, 25, 35))
        summary["checks"].append(c)
        md.append("")
        md.append(f"`{os.path.basename(p)}`: max |PPL diff| = {c['max_abs_ppl_rel_diff_pct']:.4f} %, max |miss diff| = "
                  f"{c['max_abs_miss_diff']:.5f} (abs), dead experts {c['dead_experts_local']} vs {c['dead_experts_ref']}, "
                  f"evaluator sha256 {'identical' if c['eval_frozen_sha256_same'] else 'DIFFERENT'}, data sha256 "
                  f"{'identical' if c['data_sha256_same'] else 'DIFFERENT'}.")
    text = "\n".join(md)
    print(text)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(text + "\n")
    if a.json:
        json.dump(summary, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
