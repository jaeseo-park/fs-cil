#!/usr/bin/env python
"""Renders REPORT.md from REPORT_template.md + runs/*/eval.json (+ policy.json, checkpoints_final/index.json)."""
import hashlib, json, os, stat, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tables as T

FROZEN_SHA = open(os.path.join(HERE, "logs", "eval_frozen.sha256")).read().split()[0]


def have(names):
    return [n for n in names if T.load(n)]


SB = have(["base_s0", "base_s1", "base_s2", "base_s3", "base_s4"])
SF = have(["f1_b1_L17_fl", "fs_s1", "fs_s2", "fs_s3", "fs_s4"])
BB = have(["base_big_s0", "base_big_s1", "base_big_s2"])
BF = have(["fs_big_s0", "fs_big_s1", "fs_big_s2"])


def sha_section():
    cur = hashlib.sha256(open(os.path.join(HERE, "eval_frozen.py"), "rb").read()).hexdigest()
    st = os.stat(os.path.join(HERE, "eval_frozen.py"))
    shas = set()
    for p in sorted(os.listdir(os.path.join(HERE, "runs"))):
        f = os.path.join(HERE, "runs", p, "eval.json")
        if os.path.exists(f):
            shas.add(json.load(open(f)).get("eval_frozen_sha256"))
    n_eval = sum(1 for p in os.listdir(os.path.join(HERE, "runs")) if os.path.exists(os.path.join(HERE, "runs", p, "eval.json")))
    ok = (cur == FROZEN_SHA) and shas == {FROZEN_SHA}
    return (f"**`sha256(eval_frozen.py)` = `{FROZEN_SHA}`**\n\n"
            f"* Recorded at 16:13Z (right after the first baseline evaluation) in `logs/eval_frozen.sha256`; file mode "
            f"`{oct(stat.S_IMODE(st.st_mode))}` (read-only), last modified "
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(st.st_mtime))}.\n"
            f"* Re-hashed when this report was generated ({time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}): "
            f"`{cur}` -> **{'identical' if cur == FROZEN_SHA else 'MISMATCH'}**.\n"
            f"* Every one of the {n_eval} evaluations in `runs/*/eval.json` stores the hash of the evaluator that produced it; "
            f"distinct values found: {sorted(shas)} -> **{'all runs were scored by the frozen file' if ok else 'CHECK'}**.")


def per_seed_table(base, meth, title):
    out = [f"**{title}**", "", "| seed | baseline prose / code PPL | FS-CIL prose / code PPL | paired Δ prose | paired Δ code | Δ vs baseline mean (prose / code) | cross miss@20 base -> FS | @25 base -> FS | dead |",
           "|---|---|---|---|---|---|---|---|---|"]
    B = [T.load(n) for n in base]; M = [T.load(n) for n in meth]
    bp = np.mean([b["prose"]["val_ppl"] for b in B]); bc = np.mean([b["code"]["val_ppl"] for b in B])
    for i, (b, m) in enumerate(zip(B, M)):
        out.append(f"| {i} | {b['prose']['val_ppl']:.2f} / {b['code']['val_ppl']:.3f} | {m['prose']['val_ppl']:.2f} / {m['code']['val_ppl']:.3f} | "
                   f"{100*(m['prose']['val_ppl']/b['prose']['val_ppl']-1):+.2f} % | {100*(m['code']['val_ppl']/b['code']['val_ppl']-1):+.2f} % | "
                   f"{100*(m['prose']['val_ppl']/bp-1):+.2f} / {100*(m['code']['val_ppl']/bc-1):+.2f} % | "
                   f"{b['cross']['miss@20']:.3f} -> {m['cross']['miss@20']:.3f} | {b['cross']['miss@25']:.3f} -> {m['cross']['miss@25']:.3f} | {m['dead_experts']} |")
    return "\n".join(out)


def per_layer_table():
    rows = [("small baseline (mean)", SB), ("small FS-CIL (mean)", SF), ("big baseline (mean)", BB), ("big FS-CIL (mean)", BF)]
    out = ["**Per-layer cross-stream miss@20 % (mean over seeds)**", "", "| model | per-layer miss (layer 0 … L-1) |", "|---|---|"]
    for lab, names in rows:
        if not names:
            continue
        v = np.mean([T.load(n)["cross"]["per_layer"]["miss@20"] for n in names], 0)
        out.append(f"| {lab} | {' '.join(f'{x:.2f}' for x in v)} |")
    return "\n".join(out)


def switch_table():
    out = ["**Cache re-adaptation after a domain switch (cross stream; miss@20 in the 64 tokens after each prose<->code boundary vs. steady state)**", "",
           "| model | after switch (64 tok) | steady | ratio |", "|---|---|---|---|"]
    for lab, names in [("small baseline", SB), ("small FS-CIL", SF), ("big baseline", BB), ("big FS-CIL", BF)]:
        if not names:
            continue
        a = np.mean([T.load(n)["cross"]["miss@20_after_switch64"] for n in names]); s_ = np.mean([T.load(n)["cross"]["miss@20_steady"] for n in names])
        out.append(f"| {lab} | {a:.3f} | {s_:.3f} | {a/s_:.2f} |")
    return "\n".join(out)


def transfer_table():
    out = ["**What it means for offloading (single-stream decoding, per-layer LRU at 20 % / 25 %):** expert loads per generated token "
           "= layers x 2 x miss rate; bytes = loads x expert size (bf16). PCIe time assumes ~12 GB/s effective host->GPU bandwidth "
           "(e.g. PCIe 4.0 x8 on an RTX 4060 Ti); it is a lower bound on the stall per token without prefetching.", "",
           "| model | cache | expert loads / token | MB moved / token | PCIe stall / token (12 GB/s) | vs baseline |", "|---|---|---|---|---|---|"]
    for lab, names, base in [("small baseline", SB, SB), ("small FS-CIL", SF, SB), ("350M baseline", BB, BB), ("350M FS-CIL", BF, BB)]:
        if not names:
            continue
        c = T.load(names[0])["config"]
        mb = 3 * c["d_model"] * c["d_expert"] * 2 / 2**20
        for r in (20, 25):
            miss = np.mean([T.load(n)["cross"][f"miss@{r}"] for n in names]); bmiss = np.mean([T.load(n)["cross"][f"miss@{r}"] for n in base])
            loads = c["n_layers"] * c["top_k"] * miss
            out.append(f"| {lab} | {r} % | {loads:.1f} | {loads*mb:.1f} | {loads*mb/12e3*1e3:.2f} ms | {bmiss/miss:.2f}x fewer |" if names != base else
                       f"| {lab} | {r} % | {loads:.1f} | {loads*mb:.1f} | {loads*mb/12e3*1e3:.2f} ms | — |")
    return "\n".join(out)


def offload_measured():
    f = os.path.join(HERE, "runs", "offload_bench.jsonl")
    if not os.path.exists(f):
        return ""
    R = [json.loads(l) for l in open(f) if l.startswith("{")]
    out = ["**Measured expert streaming (offload_bench.py; trace replay of 4x512 held-out cross-stream tokens, 350 M models, "
           "all experts in pinned host memory, per-layer LRU of C slots on the GPU, synchronous host->device copies on a miss "
           "+ the 2 expert FFNs per layer; attention/dense parts excluded; this machine = PCIe 5.0-class host link)**", "",
           "| model | cache | expert loads / token | MB / token | MoE ms / token | speed-up |", "|---|---|---|---|---|---|"]
    for r_ in (0.2, 0.25):
        rows = [x for x in R if abs(x["ratio"] - r_) < 1e-9]
        b = [x for x in rows if "base_big" in x["ckpt"]]; m = [x for x in rows if "fs_big" in x["ckpt"]]
        if not b or not m:
            continue
        bt = np.mean([x["ms_per_token_moe"] for x in b]); mt = np.mean([x["ms_per_token_moe"] for x in m])
        out.append(f"| baseline (seeds {len(b)}) | {int(r_*100)} % | {np.mean([x['expert_loads_per_token'] for x in b]):.1f} | {np.mean([x['MB_per_token'] for x in b]):.1f} | {bt:.2f} | — |")
        out.append(f"| FS-CIL (seeds {len(m)}) | {int(r_*100)} % | {np.mean([x['expert_loads_per_token'] for x in m]):.1f} | {np.mean([x['MB_per_token'] for x in m]):.1f} | {mt:.2f} | {bt/mt:.2f}x |")
    out.append("")
    out.append("On this machine the host link is fast (the marginal cost works out to ~22 GB/s), so ~1.1 ms/token of fixed per-token "
               "overhead (Python loop and kernel launches of this naive engine) dilutes the 2.0–2.3x byte reduction to a 1.3x MoE-time "
               "speed-up. On an RTX 4060 Ti (PCIe 4.0 x8, ~12 GB/s effective) the transfer share is ~2x larger. The speed-up should "
               "approach the byte ratio for an engine with low fixed overhead. This is an estimate; the released checkpoints "
               "allow the real measurement.")
    return "\n".join(out)


def results_section():
    parts = []
    rows = [("baseline (Switch LB 0.01 + z-loss) — small", SB, SB),
            ("**FS-CIL (final) — small**", SF, SB),
            ("FS-CIL + detached locality grad — small", have(["fs_det_s0", "fs_det_s1", "fs_det_s2"]), SB),
            ("FS-CIL beta 0.05 — small", have(["fs_b05", "fs_b05_s1", "fs_b05_s2"]), SB),
            ("FS-CIL beta 0.2 + detached — small", have(["fs_det_b2_s0", "fs_det_b2_s2"]), SB),
            ("baseline — big (350 M)", BB, BB),
            ("**FS-CIL (final) — big (350 M)**", BF, BB),
            ("FS-CIL beta 0.05 — big (350 M)", have(["fs_b05_big_s2"]), BB),
            ("ablation: baseline + floor only — small", have(["base_fl", "base_fl_s1"]), SB),
            ("ablation: FS-CIL without CenterGrad — small", have(["fs_nocenter"]), SB),
            ("late finding: full hinge (no free slot) + CenterGrad + floor, layers 1..L-1 — small", have(["hinge_b01_fl", "hinge_b01_fl_s1", "hinge_b01_fl_s2"]), SB),
            ("late finding: full hinge + CenterGrad + floor — big (350 M)", have(["hinge_big_s0"]), BB),
            ("control: baseline with 10x weaker LB (0.001) — small", have(["base_lb001"]), SB),
            ("control: baseline with lr 3e-3 (instead of 2e-3) — small", have(["base_lr3e3"]), SB)]
    parts.append("### 5.1 Headline (Pareto) table — training only, standard top-2 inference\n\n"
                 "Δ% = change of held-out PPL vs. the **mean of the baseline seeds of the same scale** (mean ± sd over seeds); "
                 "miss reduction = relative reduction of the per-layer LRU miss rate on the cross-domain stream "
                 "(prose->code->prose) at 20 % / 25 % cache; \"passing\" = prose and code Δ <= +1 %, both reductions >= 30 %, 0 dead experts.\n\n"
                 + T.headline_table(rows, "Main result"))
    parts.append("### 5.2 Per-seed results (paired: same seed, same data order)\n\n![per-run PPL](seeds_ppl.png)\n\n" + per_seed_table(SB, SF, "Small scale (135 M total / 41 M active, 120 M tokens)")
                 + "\n\n" + per_seed_table(BB, BF, "Validation scale (350 M total / 85 M active, 240 M tokens)"))
    parts.append("### 5.3 Absolute numbers\n\n" + T.group_table([("baseline", SB), ("FS-CIL", SF)], "Small scale") + "\n\n"
                 + T.group_table([("baseline", BB), ("FS-CIL", BF)], "Validation scale (350 M)"))
    parts.append("### 5.4 Where the locality comes from\n\n" + per_layer_table() + "\n\n" + switch_table() + "\n\n" + transfer_table() + "\n\n" + offload_measured())
    order = ["base_s0", "base_s1", "base_s2", "base_s3", "base_s4", "base_fl", "base_fl_s1", "base_lr3e3", "base_lb001",
             "cil_h_b01", "cil_h_b003", "cil_h_b01_bb", "cil_h_b01_c", "cil_hmax_b03_c", "cil_h_b01_cd", "hinge_b01_fl", "hinge_b01_fl_s1", "hinge_b01_fl_s2",
             "cil_free1_b03_c", "f1_b03_doc", "cil_free1_b1_c", "f1_b1_L17", "f1_b1_L17_s1", "f1_b1_L17_lb0",
             "f1_b1_L17_cap1", "f1_b1_L17_cap1_fl", "fs_all", "f1_b1_L17_fl", "fs_s1", "fs_s2", "fs_s3", "fs_s4",
             "fs_nocenter", "fs_b05", "fs_b05_s1", "fs_b05_s2", "fs_det_s0", "fs_det_s1", "fs_det_s2", "fs_det_b2_s0", "fs_det_b2_s2",
             "fs_ls3_s2", "tv_b1_fl", "win_b03_fl", "fs_b2", "fs_m1", "fs_C5811", "fs_st0"]
    parts.append("### 5.5 All small-scale runs (exploration Pareto table; vs. mean of the small baseline seeds)\n\n"
                 "Run names map to hypotheses in `experiment_log.md`. ![pareto](pareto_small.png)\n\n" + T.pareto_table(SB, order, "Exploration runs"))
    return "\n\n".join(parts)


def policy_section():
    out = ["Causal cache-biased top-2 (`eval_policy.py`): bonus delta on the logits of experts currently in the layer's LRU cache, gates from the "
           "original logits, top-k = 2, no lookahead; 256 held-out sequences per domain; PPL relative to the **baseline at delta = 0** of the same "
           "scale and sequences. These rows are *not* part of the training-only claim.", "",
           "| model | cache | delta | prose PPL Δ | code PPL Δ | cross miss | cross miss red. vs baseline delta=0 |", "|---|---|---|---|---|---|---|"]
    for base, meths in [("base_s0", ["base_s0", "f1_b1_L17_fl"]), ("base_big_s0", ["base_big_s0", "fs_big_s0"])]:
        pb = os.path.join(HERE, "runs", base, "policy.json")
        if not os.path.exists(pb):
            continue
        Pb = {(r["ratio"], r["delta"]): r for r in json.load(open(pb))}
        for mname in meths:
            pm = os.path.join(HERE, "runs", mname, "policy.json")
            if not os.path.exists(pm):
                continue
            lab = {"base_s0": "baseline small s0", "f1_b1_L17_fl": "FS-CIL small s0", "base_big_s0": "baseline 350M s0", "fs_big_s0": "FS-CIL 350M s0"}[mname]
            for r in json.load(open(pm)):
                b0 = Pb[(r["ratio"], 0.0)]
                out.append(f"| {lab} | {int(r['ratio']*100)} % | {r['delta']:g} | {100*(r['prose_ppl']/b0['prose_ppl']-1):+.2f} % | "
                           f"{100*(r['code_ppl']/b0['code_ppl']-1):+.2f} % | {r['cross_miss']:.3f} | {100*(1-r['cross_miss']/b0['cross_miss']):.1f} % |")
    return "\n".join(out)


def ckpt_section():
    p = os.path.join(HERE, "checkpoints_final", "index.json")
    if not os.path.exists(p):
        return "(checkpoints not exported yet)"
    out = ["See `checkpoints_final/README.md` for the tensor layout, loading code and an offloading recipe.", "",
           "| folder | source run | params (total / active) | prose PPL | code PPL | cross miss@20 / @25 | weights sha256 (prefix) |", "|---|---|---|---|---|---|---|"]
    for c in json.load(open(p)):
        ev = T.load(c["source_run"])
        out.append(f"| `checkpoints_final/{c['label']}/` | {c['source_run']} | {ev['n_params_total']/1e6:.1f} M / {ev['n_params_active']/1e6:.1f} M | "
                   f"{c['prose_ppl']:.2f} | {c['code_ppl']:.3f} | {c['cross_miss']['miss@20']:.3f} / {c['cross_miss']['miss@25']:.3f} | `{c['weights_sha256'][:16]}` |")
    return "\n".join(out)


def tldr():
    def stats(M, B):
        bm = lambda k, d: np.mean([T.load(n)[d][k] for n in B])
        dp = [100 * (T.load(n)["prose"]["val_ppl"] / bm("val_ppl", "prose") - 1) for n in M]
        dc = [100 * (T.load(n)["code"]["val_ppl"] / bm("val_ppl", "code") - 1) for n in M]
        x20 = [100 * (1 - T.load(n)["cross"]["miss@20"] / bm("miss@20", "cross")) for n in M]
        x25 = [100 * (1 - T.load(n)["cross"]["miss@25"] / bm("miss@25", "cross")) for n in M]
        return np.mean(dp), np.mean(dc), np.mean(x20), np.mean(x25), max(T.load(n)["dead_experts"] for n in M)
    s = stats(SF, SB); b = stats(BF, BB) if BF and BB else None
    lines = [f"* **Method (FS-CIL):** a training-only routing loss that simulates the *exact* per-layer LRU expert cache inside the training "
             f"forward pass and penalises tokens whose top-2 experts would **both** miss (one \"free slot\" per token), with a balance-neutral "
             f"(gradient-centred) update and a one-sided load floor. Inference is an unmodified top-2 MoE.",
             f"* **Small scale (135 M / 41 M active, {len(SF)} seeds vs {len(SB)} baseline seeds):** cross-domain LRU miss "
             f"**-{s[2]:.1f} % @20 %** and **-{s[3]:.1f} % @25 %** cache; PPL **{s[0]:+.2f} % prose / {s[1]:+.2f} % code** (mean); dead experts {s[4]}."]
    if b:
        lines.append(f"* **350 M scale (85 M active, 2x tokens, {len(BF)} seed{"s" if len(BF) > 1 else ""} vs {len(BB)} baseline seed{"s" if len(BB) > 1 else ""}):** miss **-{b[2]:.1f} % @20 %**, "
                     f"**-{b[3]:.1f} % @25 %**; PPL **{b[0]:+.2f} % prose / {b[1]:+.2f} % code** (mean); dead experts {b[4]}; ~+2 % step time.")
    def npass(M, B):
        bm = lambda k, d: np.mean([T.load(n)[d][k] for n in B])
        c = 0
        for n in M:
            r = T.load(n)
            ok = (100 * (r["prose"]["val_ppl"] / bm("val_ppl", "prose") - 1) <= 1 and 100 * (r["code"]["val_ppl"] / bm("val_ppl", "code") - 1) <= 1
                  and 100 * (1 - r["cross"]["miss@20"] / bm("miss@20", "cross")) >= 30 and 100 * (1 - r["cross"]["miss@25"] / bm("miss@25", "cross")) >= 30
                  and r["dead_experts"] == 0)
            c += ok
        return c
    def npass_paired(M, B):
        c = 0
        for m, bn in zip(M, B):
            r, q = T.load(m), T.load(bn)
            c += (100 * (r["prose"]["val_ppl"] / q["prose"]["val_ppl"] - 1) <= 1 and 100 * (r["code"]["val_ppl"] / q["code"]["val_ppl"] - 1) <= 1
                  and 100 * (1 - r["cross"]["miss@20"] / q["cross"]["miss@20"]) >= 30 and 100 * (1 - r["cross"]["miss@25"] / q["cross"]["miss@25"]) >= 30
                  and r["dead_experts"] == 0)
        return c
    mean_ok = s[0] <= 1 and s[1] <= 1 and s[2] >= 30 and s[3] >= 30 and (b is None or (b[0] <= 1 and b[1] <= 1 and b[2] >= 30 and b[3] >= 30))
    lines.append(f"* **Verdict:** the multi-seed means {'meet' if mean_ok else 'do NOT meet'} both success criteria"
                 f"{' at both scales' if b else ''}. The locality gain is rock-solid (sd ~1 point), but the PPL change scatters by about "
                 f"±1 % per run, and code is the binding domain. Individually, {npass(SF, SB)}/{len(SF)} small runs"
                 + (f" and {npass(BF, BB)}/{len(BF)} 350 M runs" if b else "") + " satisfy every criterion against the baseline-seed mean; "
                 f"against the same-seed baseline it is {npass_paired(SF, SB)}/{min(len(SF), len(SB))}"
                 + (f" and {npass_paired(BF, BB)}/{min(len(BF), len(BB))}" if b else "") + " (§5.2, §9).")
    return "\n".join(lines)


if __name__ == "__main__":
    s = open(os.path.join(HERE, "REPORT_template.md")).read()
    s = s.replace("_Status: DRAFT (numbers are regenerated from `runs/*/eval.json` by `make_tables.py` at the end of the session)._",
                  f"_Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by `write_report.py` from `runs/*/eval.json` (frozen harness)._")
    s = s.replace("<!--TLDR-->", tldr()).replace("<!--SHA-->", sha_section()).replace("<!--RESULTS-->", results_section())
    s = s.replace("<!--POLICY-->", policy_section()).replace("<!--CKPT-->", ckpt_section())
    open(os.path.join(HERE, "REPORT.md"), "w").write(s)
    print("REPORT.md written", len(s), "chars")
