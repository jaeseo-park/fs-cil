"""Write ckpt/INDEX.md: every run checkpoint kept from the exploration, with its frozen-harness metrics
and, if exported, its label in checkpoints_final/ (hard links, no extra disk space)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
CK, RUNS = os.path.join(HERE, "ckpt"), os.path.join(HERE, "runs")
exported = {}
idx = os.path.join(HERE, "checkpoints_final", "index.json")
if os.path.exists(idx):
    for e in json.load(open(idx)):
        exported.setdefault(e["source_run"], []).append(e["label"])

rows, total = [], 0
for n in sorted(os.listdir(CK)):
    f = os.path.join(CK, n, "model.pt")
    if not os.path.exists(f):
        continue
    sz = os.path.getsize(f); total += sz
    ev = os.path.join(RUNS, n, "eval.json")
    if os.path.exists(ev):
        r = json.load(open(ev))
        m = (f"{r['prose']['val_ppl']:.2f} | {r['code']['val_ppl']:.3f} | {r['cross']['miss@20']:.3f} / {r['cross']['miss@25']:.3f} | "
             f"{r['dead_experts']}")
    else:
        m = "— | — | — | —"
    rows.append(f"| `{n}` | {sz / 2**30:.2f} GB | {m} | {', '.join(exported.get(n, [])) or ''} |")

out = ["# Run checkpoints (exploration + validation)", "",
       f"{len(rows)} checkpoints, {total / 2**30:.1f} GB in total. Each is `ckpt/<run>/model.pt` (fp32, same layout as "
       "`checkpoints_final/README.md`); metrics are from `runs/<run>/eval.json` (frozen harness). The cycle in "
       "`experiment_log.md` that introduces each run explains its settings. Runs marked *exported* are hard-linked "
       "into `checkpoints_final/` (the deliverables). The others are kept for reproducibility and can be deleted "
       "without affecting the report.", "",
       "| run | size | prose PPL | code PPL | cross miss@20 / @25 | dead experts | exported as |",
       "|---|---|---|---|---|---|---|"] + rows
open(os.path.join(CK, "INDEX.md"), "w").write("\n".join(out) + "\n")
print(f"ckpt/INDEX.md: {len(rows)} checkpoints, {total / 2**30:.1f} GB")
