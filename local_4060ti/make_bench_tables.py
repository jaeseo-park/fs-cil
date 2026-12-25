#!/usr/bin/env python
"""Renders every table of LOCAL_4060TI_BENCH.md from the result files in local_4060ti/results/ (no number is typed by
hand).  Without arguments it writes local_4060ti/results/bench_tables.md (all tables); with --doc it fills
local_4060ti/bench_doc_template.md into LOCAL_4060TI_BENCH.md at the repository root.  Paths: layout.py."""
import json, math, os, re, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout import HERE, ROOT, RECORD, RES
PAIRS = [("baseline_350m_s0", "fscil_350m_s0"), ("baseline_350m_s1", "fscil_350m_s1"), ("baseline_350m_s2", "fscil_350m_s2")]
REF_RUN = {"baseline_350m_s0": "base_big_s0", "baseline_350m_s1": "base_big_s1", "baseline_350m_s2": "base_big_s2",
           "fscil_350m_s0": "fs_big_s0", "fscil_350m_s1": "fs_big_s1", "fscil_350m_s2": "fs_big_s2",
           "fscil_b005_350m_s2": "fs_b05_big_s2", "baseline_small_s0": "base_s0", "fscil_small_s0": "f1_b1_L17_fl"}


def mib(x):
    """MiB moved per token. Results written before the field was renamed store the same value as MB_per_token."""
    return x["MiB_per_token"] if "MiB_per_token" in x else x["MB_per_token"]


def val(x, key):
    return mib(x) if key == "MiB_per_token" else x[key]


def jload(*p):
    f = os.path.join(*p)
    return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None


def md_table(hdr, rows):
    return "\n".join(["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


# ------------------------------------------------------------------------------------------------ step 1
def integrity_table():
    d = jload(RES, "integrity.json")
    if not d:
        return "(integrity.json missing)"
    rows = [(f"`{c['label']}`", f"{c['bytes']/1e6:,.1f} MB", f"`{c['sha256'][:16]}…`",
             "✓" if c["match_model_card"] else "✗", "✓" if c["match_index_json"] else "✗",
             "✓" if c["match_report_prefix"] else "✗") for c in d["checkpoints"]]
    t = md_table(["checkpoint", "size", "SHA-256 (this copy)", "= model_card.json", "= index.json", "= record/REPORT.md §8"], rows)
    ef = d["eval_frozen"]
    same = ef["sha256_now"] == ef["logged"] == ef.get("record_copy") == ef.get("rerun_sha256_file")
    extra = (f"\n\n`rerun/eval_frozen.py`: SHA-256 `{ef['sha256_now']}` -> identical to `record/eval_frozen.py`, "
             f"`record/logs/eval_frozen.sha256` and `rerun/eval_frozen.sha256` ({'yes' if same else 'NO'}), quoted in "
             f"`record/REPORT.md` ({'yes' if ef['in_report'] else 'NO'}), the only value stored in the {ef['n_runs']} "
             f"`record/runs/*/eval.json` ({'yes' if ef['distinct_in_runs'] == [ef['sha256_now']] else 'NO'}); "
             f"held-out data files: **{'all match' if all(x.get('ok') for x in d['data'].values()) else 'MISMATCH'}**; "
             f"overall: **{'ALL OK' if d['all_ok'] else 'CHECK'}**.")
    return t + extra


def reproduction_table():
    rows, worst_p, worst_m = [], 0.0, 0.0
    tags = ([(n, "fp32") for p in PAIRS for n in p] + [(n, "fp32") for n in ("fscil_b005_350m_s2", "baseline_small_s0", "fscil_small_s0")]
            + [("baseline_350m_s0", "bf16"), ("fscil_350m_s0", "bf16")])
    for n, prec in tags:
        loc = jload(RES, f"eval_{n}_{prec}.json")
        ref = jload(RECORD, "runs", REF_RUN[n], "eval.json")
        if not loc or not ref:
            continue
        dp = [100 * (loc[d]["val_ppl"] / ref[d]["val_ppl"] - 1) for d in ("prose", "code", "cross")]
        dm = [loc[d][f"miss@{r}"] - ref[d][f"miss@{r}"] for d in ("prose", "code", "cross") for r in (15, 20, 25, 35)]
        worst_p, worst_m = max(worst_p, max(map(abs, dp))), max(worst_m, max(map(abs, dm)))
        rows.append((f"`{n}` (`{REF_RUN[n]}`)", prec, f"{loc['prose']['val_ppl']:.3f} / {ref['prose']['val_ppl']:.3f}",
                     f"{loc['code']['val_ppl']:.4f} / {ref['code']['val_ppl']:.4f}",
                     f"{loc['cross']['val_ppl']:.3f} / {ref['cross']['val_ppl']:.3f}",
                     f"{loc['cross']['miss@20']:.4f} / {ref['cross']['miss@20']:.4f}",
                     f"{loc['cross']['miss@25']:.4f} / {ref['cross']['miss@25']:.4f}",
                     f"{loc['dead_experts']} / {ref['dead_experts']}",
                     f"{max(map(abs, dp)):.4f} %", f"{max(map(abs, dm)):.5f}",
                     "✓" if loc.get("eval_frozen_sha256") == ref.get("eval_frozen_sha256") else "✗"))
    t = md_table(["checkpoint (source run)", "weights", "prose PPL (4060 Ti / ref)", "code PPL", "cross PPL", "cross miss@20", "cross miss@25",
                  "dead", "max abs PPL diff", "max abs miss diff", "same evaluator sha"], rows)
    return t, worst_p, worst_m


# ------------------------------------------------------------------------------------------------ step 2
def router_tables():
    d = jload(RES, "router_dtype_diag.json")
    if not d:
        return "(router_dtype_diag.json missing)", None
    rows = []
    for k, lab in [("A_eager_as_trained", "eager, as trained (`legacy`)"), ("B_compiled_as_trained", "torch.compile, as trained (`legacy`)"),
                   ("E_eager_autocast_off", "eager, autocast disabled around the router linear (the audit package's first `fp32` option)"),
                   ("E_compiled_autocast_off", "torch.compile, autocast disabled around the router linear"),
                   ("C_eager_router_fp32", "eager, `--router_precision fp32` (`_FP32Linear`, this release)"),
                   ("B_compiled_router_fp32", "torch.compile, `--router_precision fp32` (`_FP32Linear`, this release)")]:
        v = d.get(k)
        if not v:
            continue
        ops = ""
        if "route_call_layer3" in v:
            ops = "; ".join(f"`{o['op'].split('.')[1]}` {'×'.join(o['in'])}->{o['out'][0]}"
                            for o in v["route_call_layer3"]["aten_ops"] if o["op"].split(".")[1] in ("_to_copy", "mm"))
        rows.append((lab, ops or "(compiled graph)", v["rl_dtype_returned_by_model"].replace("torch.", ""),
                     f"{v['rl_bf16_representable_frac']:.4f}", f"{v['router_grad_bf16_representable_frac']:.4f}",
                     f"{v['route_call_layer3']['top2set_mismatch_vs_strict_fp32']*100:.2f} %" if "route_call_layer3" in v else "—"))
    t1 = md_table(["training step (1 step, small config, bf16 autocast)", "aten ops inside `MoE.route` (layer 3)", "logits dtype",
                   "logits exactly bf16-representable", "router weight-grad bf16-representable", "top-2 set ≠ strict fp32 (init)"], rows)
    rows = []
    for c in d.get("D_checkpoints", []):
        rows.append((f"`{os.path.basename(os.path.dirname(c['ckpt']))}`", c["n_tokens"], f"{c['top1_bf16_vs_fp32_mean']*100:.2f} %",
                     f"{c['top2_bf16_vs_fp32_mean']*100:.2f} %", f"{c['top2_tf32_vs_fp32_mean']*100:.3f} %",
                     f"{c['max_abs_logit_diff_bf16_vs_fp32']:.3f}",
                     f"{c['miss@20_bf16_routing']:.4f} / {c['miss@20_fp32_routing']:.4f}",
                     f"{c['miss@25_bf16_routing']:.4f} / {c['miss@25_fp32_routing']:.4f}"))
    t2 = md_table(["released checkpoint (training-model forward, 16 cross sequences)", "tokens", "top-1 changed (bf16 vs fp32 router)",
                   "top-2 set changed", "top-2 set changed (TF32 vs fp32)", "max abs logit diff", "LRU miss@20 bf16 / fp32 routing",
                   "miss@25 bf16 / fp32"], rows)
    return t1 + "\n\n" + t2, d


def tail_table():
    d = jload(RES, "tail_tps_audit.json")
    if not d:
        return "(tail_tps_audit.json missing)"
    pr = d["per_run"]
    infl = [v["tail"]["inflation"] for v in pr.values() if v.get("tail")]
    shift = [abs(v["median_tail_corrected"] / v["median_reported"] - 1) * 100 for v in pr.values()
             if v.get("median_reported") and v.get("median_tail_corrected") and not math.isnan(v["median_reported"])
             and not math.isnan(v["median_tail_corrected"])]
    ex = pr.get("fs_big_s0", {}).get("tail")
    s = (f"* In all {len(infl)} completed runs, the last log line covered fewer steps than `log_every` but was converted as if it "
         f"had `log_every` steps, which inflated it **{min(infl):.2f}–{max(infl):.2f}x**")
    if ex:
        s += f" (e.g. `fs_big_s0`: step {ex['step']} logged {ex['logged_tok_s']/1e3:.0f}K tok/s, true {ex['true_tok_s']/1e3:.0f}K)"
    s += (f".\n* Effect on the steady-state medians used for the overhead column: at most **{max(shift):.2f} %** "
          f"(median shift {np.median(shift):.2f} %).\n")
    ch = d.get("pareto_cells_changed") or []
    ho = d.get("headline_overhead_pct") or {}
    changed = [(k, v) for k, v in ho.items() if f"{v['median_reported']:+.1f}" != f"{v['median_tail_corrected']:+.1f}"]
    s += ("* Headline (§5.1) overhead cells that change at the printed precision: "
          + ("; ".join(f"{k}: {v['median_reported']:+.1f} % -> {v['median_tail_corrected']:+.1f} %" for k, v in changed) if changed else "none")
          + f" (of {len(ho)} rows).\n")
    if ch:
        s += ("* Exploration-table (§5.5) overhead cells that change: "
              + "; ".join(f"`{c[0]}` {c[1]:+.0f} % -> {c[2]:+.0f} %" for c in ch) + ".")
    return s


# ------------------------------------------------------------------------------------------------ step 3
# Host-driven rows (dma, replay_dma) were re-measured in a quiet session after the main run: during the main run other
# small jobs ran on the CPU, and the host-driven engine (a Python loop with one GPU->CPU sync per layer) is sensitive to
# that; the dma + delta rows also use a faster host-side cache-membership update (offload_engine.py).  The re-run rows
# replace the main-run rows; the main-run value is kept as first_run_ms_per_token (table T13).
RERUNS = ["offload_engine_dma_policy_rerun.json", "offload_engine_dma_rerun_d0.json"]


def load_engine():
    d = jload(RES, "offload_engine.json")
    if not d:
        return None, {}
    idx = {}
    for r in d["results"]:
        idx[(r["model"], r["mode"], r["ratio"], r["delta"])] = r
    d["replaced_by_rerun"] = []
    for fn in RERUNS:
        e = jload(RES, fn)
        if not e:
            continue
        for r in e["results"]:
            k = (r["model"], r["mode"], r["ratio"], r["delta"])
            if k in idx:
                r = dict(r, first_run_ms_per_token=idx[k]["ms_per_token"], source=fn)
                d["replaced_by_rerun"].append(k)
            idx[k] = r
    return d, idx


def sync_check_table():
    """T14: streaming latency check on one sequence: tokens enqueued back to back vs. a device sync after every token."""
    e = jload(RES, "offload_engine_sync_check.json")
    if not e:
        return "(offload_engine_sync_check.json missing)", None
    rows, diffs = [], {}
    for r in e["results"]:
        if "ms_per_token_seq0_nosync" not in r:
            continue
        a, s = r["ms_per_token_seq0_nosync"], r["ms_per_token_sync_each"]
        diffs.setdefault(r["mode"], []).append(100 * (s / a - 1))
        rows.append((f"`{r['model']}`", {"zc": "low-overhead", "dma": "host-driven", "resident": "all resident"}[r["mode"]],
                     "—" if r["ratio"] is None else f"{int(r['ratio']*100)} %", f"{a:.3f}", f"{s:.3f}", f"{100*(s/a-1):+.1f} %"))
    return md_table(["model", "engine", "cache", "sequence 0, tokens enqueued back to back: ms / token (median of 3)",
                     "sequence 0, device sync after every token: ms / token (median of 3)", "difference"], rows), diffs


def rerun_table(idx):
    """T13: host-driven rows, main run vs. quiet re-run (mean over the 3 baseline and the 3 FS-CIL checkpoints)."""
    rows = []
    for mode, dl in (("dma", 0.0), ("dma", 0.5), ("replay_dma", 0.0)):
        for r in (0.2, 0.25):
            for who, ms in (("baseline", [b for b, _ in PAIRS]), ("FS-CIL", [f for _, f in PAIRS])):
                L = [idx[(m, mode, r, dl)] for m in ms if (m, mode, r, dl) in idx and "first_run_ms_per_token" in idx[(m, mode, r, dl)]]
                if not L:
                    continue
                f0 = [x["first_run_ms_per_token"] for x in L]; f1 = [x["ms_per_token"] for x in L]
                rows.append((("host-driven" if mode == "dma" else "MoE-only replay, `cudaMemcpyAsync`"), dl, f"{int(r*100)} %", who,
                             f"{np.mean(f0):.3f} ({min(f0):.2f}–{max(f0):.2f})", f"{np.mean(f1):.3f} ({min(f1):.2f}–{max(f1):.2f})"))
    return md_table(["engine", "δ", "cache", "model", "main run ms / token: mean (range over seeds)",
                     "quiet re-run ms / token (used in the tables)"], rows)


def pcie_table(d):
    p = d["pcie"]
    zc = p["zerocopy_2experts_GBps_by_block_x_warps"]
    rows = [("DMA host->device, 256 MiB (`cudaMemcpyAsync`, pinned)", f"{p['dma_h2d_256MiB_GBps']:.2f} GB/s"),
            ("DMA device->host, 256 MiB", f"{p['dma_d2h_256MiB_GBps']:.2f} GB/s"),
            ("one expert (1.41 MiB) host->device, synchronous copy", f"{p['dma_expert_sync_us']:.0f} µs = {p['dma_expert_sync_GBps']:.2f} GB/s"),
            ("one expert, asynchronous copies back to back", f"{p['dma_expert_async_us']:.0f} µs = {p['dma_expert_async_GBps']:.2f} GB/s"),
            ("zero-copy fetch kernel (2 experts per launch, GPU reads pinned host RAM)",
             f"{min(zc.values()):.2f}–{max(zc.values()):.2f} GB/s over {len(zc)} block/warp configs (used: {p['zerocopy_best']['config']}, {p['zerocopy_best']['GBps']:.2f} GB/s)")]
    return md_table(["transfer", "measured"], rows)


def paired_speedup(idx, mode_b, mode_f, ratio, delta_b=0.0, delta_f=0.0):
    """mean over seeds of (baseline time / FS-CIL time), same seed, same cache size."""
    v = [idx[(bm, mode_b, ratio, delta_b)]["ms_per_token"] / idx[(fm, mode_f, ratio, delta_f)]["ms_per_token"]
         for bm, fm in PAIRS if (bm, mode_b, ratio, delta_b) in idx and (fm, mode_f, ratio, delta_f) in idx]
    return v


def a_by_seed(A, r):
    """original offload_bench.py runs: per seed, mean over repetitions -> (baseline ms, FS-CIL ms) lists aligned by seed."""
    b, f = [], []
    for bm, fm in PAIRS:
        xb = [x["ms_per_token_moe"] for x in A if x["model"] == bm and abs(x["ratio"] - r) < 1e-9]
        xf = [x["ms_per_token_moe"] for x in A if x["model"] == fm and abs(x["ratio"] - r) < 1e-9]
        if xb and xf:
            b.append(float(np.mean(xb))); f.append(float(np.mean(xf)))
    return b, f


def mean_pair(idx, mode, ratio, delta, key="ms_per_token"):
    b = [val(idx[(bm, mode, ratio, delta)], key) for bm, _ in PAIRS if (bm, mode, ratio, delta) in idx]
    f = [val(idx[(fm, mode, ratio, delta)], key) for _, fm in PAIRS if (fm, mode, ratio, delta) in idx]
    return b, f


def e2e_tables(d, idx):
    out = []
    # main table: mean over seeds
    rows = []
    res_b, res_f = mean_pair(idx, "resident", None, 0.0)
    if res_b:
        rows.append(("all experts in VRAM (no offloading)", "100 %", f"{np.mean(res_b):.3f}", f"{np.mean(res_f):.3f}", "—", "0", "0", "—", "—"))
    for mode, lab in [("zc", "**low-overhead** (GPU-driven LRU + zero-copy fetch, 1 CUDA graph / token)"),
                      ("dma", "host-driven (1 sync / layer, Python LRU, `cudaMemcpyAsync`)")]:
        for r in (0.2, 0.25):
            b, f = mean_pair(idx, mode, r, 0.0)
            if not b:
                continue
            mb_b, mb_f = mean_pair(idx, mode, r, 0.0, "MiB_per_token")
            sp = [x / y for x, y in zip(b, f)]
            rows.append((lab, f"{int(r*100)} %", f"{np.mean(b):.3f}", f"{np.mean(f):.3f}",
                         f"**{np.mean(sp):.2f}x** ({min(sp):.2f}–{max(sp):.2f})", f"{np.mean(mb_b):.2f}", f"{np.mean(mb_f):.2f}",
                         f"{(np.mean(mb_b) / np.mean(mb_f)):.2f}x", f"{1e3/np.mean(b):.0f} -> {1e3/np.mean(f):.0f}"))
    out.append(md_table(["engine", "cache", "baseline ms / token", "FS-CIL ms / token", "FS-CIL speed-up (seed range)",
                         "baseline MiB / token", "FS-CIL MiB / token", "byte ratio", "tokens / s (baseline -> FS-CIL)"], rows))
    # per seed detail
    rows = []
    for bm, fm in PAIRS:
        for mode in ("resident", "zc", "dma"):
            for r in ((None,) if mode == "resident" else (0.2, 0.25)):
                kb, kf = (bm, mode, r, 0.0), (fm, mode, r, 0.0)
                if kb not in idx or kf not in idx:
                    continue
                B, F_ = idx[kb], idx[kf]
                rows.append((bm.split("_")[-1], mode, "—" if r is None else f"{int(r*100)} %",
                             f"{B['ms_per_token']:.3f} ({', '.join(f'{x:.3f}' for x in B['ms_per_token_runs'])})",
                             f"{F_['ms_per_token']:.3f} ({', '.join(f'{x:.3f}' for x in F_['ms_per_token_runs'])})",
                             f"{B['ms_per_token']/F_['ms_per_token']:.2f}x",
                             f"{B.get('expert_loads_per_token', 0):.2f} / {F_.get('expert_loads_per_token', 0):.2f}"))
    out.append(md_table(["seed", "engine", "cache", "baseline ms/token (median; 3 runs)", "FS-CIL ms/token (median; 3 runs)", "speed-up",
                         "expert loads / token (base / FS)"], rows))
    # breakdown: offload time and effective bandwidth
    rows = []
    for bm, fm in PAIRS:
        for m in (bm, fm):
            rr = idx.get((m, "resident", None, 0.0))
            for r in (0.2, 0.25):
                z = idx.get((m, "zc", r, 0.0))
                if not rr or not z:
                    continue
                ov = z["ms_per_token"] - rr["ms_per_token"]
                bw = mib(z) * 2**20 / (ov * 1e-3) / 1e9 if ov > 0 else float("nan")
                rows.append((f"`{m}`", f"{int(r*100)} %", f"{rr['ms_per_token']:.3f}", f"{z['ms_per_token']:.3f}", f"{ov:.3f}",
                             f"{100*ov/z['ms_per_token']:.0f} %", f"{bw:.1f} GB/s"))
    out.append(md_table(["model", "cache", "compute floor (all resident) ms", "offloaded (zc) ms", "added by offloading ms",
                         "share of token time", "effective fetch bandwidth"], rows))
    return out


def policy_table(idx):
    rows = []
    for mode in ("zc", "dma"):
        for r in (0.2, 0.25):
            for who, ms in (("baseline", [b for b, _ in PAIRS]), ("FS-CIL", [f for _, f in PAIRS])):
                p = [idx[(m, mode, r, 0.5)] for m in ms if (m, mode, r, 0.5) in idx]
                z = [idx[(m, mode, r, 0.0)] for m in ms if (m, mode, r, 0.0) in idx]
                bz = [idx[(b, mode, r, 0.0)] for b, _ in PAIRS if (b, mode, r, 0.0) in idx]
                if not p or len(p) != len(z):
                    continue
                rows.append((who, "low-overhead" if mode == "zc" else "host-driven", f"{int(r*100)} %",
                             f"{np.mean([x['expert_loads_per_token'] for x in z]):.2f} -> {np.mean([x['expert_loads_per_token'] for x in p]):.2f}",
                             f"{np.mean([mib(x) for x in p]):.2f}",
                             f"{np.mean([x['ms_per_token'] for x in z]):.3f} -> **{np.mean([x['ms_per_token'] for x in p]):.3f}**",
                             f"{np.mean([b['ms_per_token'] / x['ms_per_token'] for b, x in zip(bz, p)]):.2f}x",
                             f"{np.mean([100*(x['ppl_engine']/y['ppl_engine']-1) for x, y in zip(p, z)]):+.2f} %",
                             f"{min(x.get('routing_top2_agreement_vs_eval_policy', float('nan')) for x in p)*100:.2f} % / "
                             f"{max(abs(x.get('ppl_rel_diff_vs_eval_policy_pct', float('nan'))) for x in p):.2f} %"))
    return md_table(["model (mean s0–s2)", "engine", "cache", "expert loads / token (δ=0 -> δ=0.5)", "MiB / token (δ=0.5)",
                     "ms / token (δ=0 -> δ=0.5)", "speed-up vs baseline δ=0", "PPL change vs δ=0 (bench tokens only)",
                     "vs `eval_policy.py`: min routing agreement / max PPL diff"], rows)


def replay_table(idx):
    A = [json.loads(l) for l in open(os.path.join(RES, "offload_bench_A.jsonl"))] if os.path.exists(os.path.join(RES, "offload_bench_A.jsonl")) else []
    r0p = os.path.join(RECORD, "runs", "offload_bench.jsonl")
    R0 = [json.loads(l) for l in open(r0p) if l.startswith("{")] if os.path.exists(r0p) else []
    rows = []
    for r in (0.2, 0.25):
        def m_(L, pick):
            v = [x["ms_per_token_moe"] for x in L if abs(x["ratio"] - r) < 1e-9 and pick(x)]
            return v
        a_b = m_(A, lambda x: x["model"].startswith("baseline")); a_f = m_(A, lambda x: x["model"].startswith("fscil"))
        o_b = m_(R0, lambda x: "base_big" in x["ckpt"]); o_f = m_(R0, lambda x: "fs_big" in x["ckpt"])
        z_b, z_f = mean_pair(idx, "replay_zc", r, 0.0)
        d_b, d_f = mean_pair(idx, "replay_dma", r, 0.0)
        mb_b = [mib(x) for x in A if abs(x["ratio"] - r) < 1e-9 and x["model"].startswith("baseline")]
        mb_f = [mib(x) for x in A if abs(x["ratio"] - r) < 1e-9 and x["model"].startswith("fscil")]
        if o_b and o_f:
            rows.append(("`offload_bench.py` (original, unmodified) — training machine (RTX PRO 6000 96 GB; PCIe link not recorded)", f"{int(r*100)} %",
                         f"{np.mean(o_b):.2f}", f"{np.mean(o_f):.2f}", f"{np.mean(o_b)/np.mean(o_f):.2f}x", f"{len(o_b)}"))
        if a_b and a_f:
            sb, sf = a_by_seed(A, r)
            rows.append(("`offload_bench.py` (original, unmodified) — **RTX 4060 Ti**", f"{int(r*100)} %",
                         f"{np.mean(a_b):.2f}", f"{np.mean(a_f):.2f}", f"**{np.mean([x / y for x, y in zip(sb, sf)]):.2f}x**",
                         f"{len(a_b)} + {len(a_f)} runs (3 seeds x 2 repetitions)"))
        if z_b:
            sp = paired_speedup(idx, "replay_zc", "replay_zc", r)
            rows.append(("low-overhead replay, zero-copy (1 CUDA graph / token) — RTX 4060 Ti", f"{int(r*100)} %",
                         f"{np.mean(z_b):.2f}", f"{np.mean(z_f):.2f}", f"**{np.mean(sp):.2f}x**", f"{len(z_b)} seeds"))
        if d_b:
            sp = paired_speedup(idx, "replay_dma", "replay_dma", r)
            rows.append(("low-overhead replay, `cudaMemcpyAsync` schedule — RTX 4060 Ti", f"{int(r*100)} %",
                         f"{np.mean(d_b):.2f}", f"{np.mean(d_f):.2f}", f"{np.mean(sp):.2f}x", f"{len(d_b)} seeds"))
        if mb_b:
            rows.append(("*(bytes moved: baseline / FS-CIL MiB per token)*", f"{int(r*100)} %", f"{np.mean(mb_b):.2f}", f"{np.mean(mb_f):.2f}",
                         f"byte ratio {np.mean(mb_b)/np.mean(mb_f):.2f}x", ""))
    return md_table(["MoE-only trace replay (attention / dense excluded)", "cache", "baseline MoE ms / token", "FS-CIL MoE ms / token",
                     "speed-up", "n"], rows), A


def bench_A_detail(A):
    rows = []
    for x in sorted(A, key=lambda x: (x["ratio"], x["model"].split("_")[-1], x["model"], x["repeat"])):
        rows.append((f"`{x['model']}`", f"{int(x['ratio']*100)} %", x["repeat"], f"{x['expert_loads_per_token']:.2f}", f"{mib(x):.2f}",
                     f"{x['ms_per_token_moe']:.3f}"))
    return md_table(["checkpoint", "cache", "run", "expert loads / token", "MiB / token", "MoE ms / token"], rows)


def validation_table(idx):
    rows = []
    groups = {}
    for (m, mode, r, dl), x in idx.items():
        groups.setdefault((mode, dl), []).append(x)
    for (mode, dl), L in sorted(groups.items(), key=lambda t: (t[0][0], t[0][1])):
        ex = [x.get("lru_exact") for x in L if "lru_exact" in x]
        ag = [x.get("routing_top2_agreement_vs_reference", x.get("routing_top2_agreement_vs_eval_policy")) for x in L]
        ag = [a for a in ag if a is not None]
        pdiff = [abs(x.get("ppl_rel_diff_pct" if dl == 0 else "ppl_rel_diff_vs_eval_policy_pct", float("nan"))) for x in L]
        pdiff = [p for p in pdiff if not math.isnan(p)]
        rows.append((mode, dl, len(L), f"{sum(ex)}/{len(ex)}" if ex else "—",
                     f"{min(ag)*100:.2f} %" if ag else "—", f"{max(pdiff):.3f} %" if pdiff else "—",
                     "`eval_frozen` forward (bf16)" if dl == 0 else "`eval_policy.forward_policy` (bf16)"))
    return md_table(["engine mode", "δ", "configs", "miss count == `eval_frozen.lru_stack_distance` on the engine's routing",
                     "min top-2 routing agreement", "max abs PPL diff", "reference"], rows)


def same_seed_table():
    d = jload(RES, "same_seed_baselines.json")
    if not d:
        return "(same_seed_baselines.json missing)"
    rows = []
    for r in d:
        a_, s_ = r["vs_all"], r["vs_same_seed"]
        same = len(r["baseline_same_seed"]) == len(r["baseline_all"])
        rows.append((r["row"], ",".join(map(str, r["seeds"])), f"{a_['prose']:+.2f} / {a_['code']:+.2f}",
                     "(identical)" if same else f"**{s_['prose']:+.2f} / {s_['code']:+.2f}**",
                     f"{a_['pass']}/{a_['n']}", "(identical)" if same else f"{s_['pass']}/{s_['n']}"))
    return md_table(["row of record/REPORT.md §5.1", "seeds", "Δ% vs all baseline seeds (prose / code)", "Δ% vs same-seed baselines",
                     "passing (all-seed ref.)", "passing (same-seed ref.)"], rows)


TEST_MODULES = [
    ("test_record", "audit package: the records re-aggregate to the published tables; a modified metric is rejected (CPU)"),
    ("test_rerun", "audit package: frozen-evaluator hash, publishing of evaluations, tok/s windows, queue restart (CPU; the queue test needs Bash)"),
    ("test_cuda", "audit package: frozen LRU simulator vs. the training LRU mask; fp32 router forward on the normal and detached path (CUDA; skipped in the package)"),
    ("test_rerun_e2e", "added: the 12 regression checks of this verification, ported to `rerun/`: `train.py` in a sandbox (CUDA) and `queue_runner.py` (Bash)"),
    ("test_router_fp32", "added: router precision under bf16 autocast, forward and backward, eager and `torch.compile` (CUDA)"),
]


def tests_table():
    """T15 from local_4060ti/results/logs/unittest_4060ti.log (python -m unittest discover -s tests -v)."""
    p = os.path.join(RES, "logs", "unittest_4060ti.log")
    if not os.path.exists(p):
        return "(unittest_4060ti.log missing)", {}
    s = open(p, encoding="utf-8", errors="replace").read()
    names = re.findall(r"^test_\w+ \((test_\w+)\.\w+\.test_\w+\) \.\.\.", s, re.M)
    bad = re.findall(r"^(?:FAIL|ERROR): test_\w+ \((test_\w+)\.", s, re.M)
    skipped = re.findall(r"^test_\w+ \((test_\w+)\.\w+\.test_\w+\) \.\.\. skipped", s, re.M)
    ran = re.search(r"^Ran (\d+) tests? in ([\d.]+)s", s, re.M)
    ok = re.search(r"^OK$", s, re.M) is not None
    env = re.search(r"^# env: (.*)$", s, re.M)
    rows = []
    for mod, what in TEST_MODULES + [(m, "") for m in sorted(set(names)) if m not in dict(TEST_MODULES)]:
        n, nb, ns = names.count(mod), bad.count(mod), skipped.count(mod)
        rows.append((f"`tests/{mod}.py`", what, n, "all pass" if n and not nb and not ns else f"{nb} failed, {ns} skipped"))
    n_all = int(ran.group(1)) if ran else len(names)
    good = ok and not bad and not skipped and n_all == len(names)
    result = f"All {n_all} tests pass" if good else f"{len(bad)} of {n_all} tests fail, {len(skipped)} skipped"
    t = md_table(["test file", "what", "tests", "result"], rows)
    t += f"\n\n{n_all} tests in {float(ran.group(2)):.0f} s" if ran else ""
    t += f" ({env.group(1)})." if env else "."
    return t, {"{{TESTS_RESULT}}": result}


# Cycle 21 of record/experiment_log.md (gate_diag.py, 128 cross sequences, C = 6, layers 1-7). Two of its rows are released
# checkpoints: base_s0 = baseline_small_s0 and "FS-CIL s0" = f1_b1_L17_fl (log, cycle 14: "fs_s0 = f1_b1_L17_fl") = fscil_small_s0.
JH_NAMES = {"top1_hit": "top-1 hit", "top2_hit": "top-2 hit", "both_miss": "both-miss"}
CYCLE21 = [("base_s0", "baseline_small_s0", {"gate": 0.283, "top1_hit": (0.28, 0.66), "top2_hit": (0.24, 0.40), "both_miss": (0.22, 0.56)}),
           ("FS-CIL s0 (`f1_b1_L17_fl`)", "fscil_small_s0", {"gate": 0.286, "top1_hit": (0.64, 0.85), "top2_hit": (0.67, 0.77), "both_miss": (0.03, 0.06)})]
JH_ROWS = [("baseline_small_s0", "135 M baseline s0"), ("fscil_small_s0", "135 M FS-CIL s0"),
           ("baseline_350m_s0", "350 M baseline s0"), ("fscil_350m_s0", "350 M FS-CIL s0"),
           ("baseline_350m_s1", "350 M baseline s1"), ("fscil_350m_s1", "350 M FS-CIL s1"),
           ("baseline_350m_s2", "350 M baseline s2"), ("fscil_350m_s2", "350 M FS-CIL s2")]


def joint_hit_table():
    """TJOINT from local_4060ti/results/joint_hit.json (local_4060ti/joint_hit.py) and the {{JH_...}} numbers."""
    d = jload(RES, "joint_hit.json")
    if not d:
        return "(joint_hit.json missing)", {}
    pc = lambda x: f"{100 * x:.1f}"
    rows = []
    for lab, name in JH_ROWS:
        m = d["models"][lab]
        c6, c8 = m["C6"], m["C8"]
        g = lambda c, k: c[k + "_mean_layers1+"]
        rows.append((f"{name} (`{lab}`)", f"{pc(g(c6, 'top1_hit'))} / {pc(g(c6, 'top2_hit'))}",
                     f"**{pc(g(c6, 'both_hit'))}**", pc(g(c6, "both_miss")),
                     f"{pc(g(c8, 'top1_hit'))} / {pc(g(c8, 'top2_hit'))}", f"**{pc(g(c8, 'both_hit'))}**",
                     pc(g(c8, "both_miss")), f"{m['top2_gate_mean']:.3f}"))
    t = md_table(["checkpoint", "C = 6: top-1 / top-2 expert hit %", "C = 6: both hit %", "C = 6: both miss %", "C = 8: top-1 / top-2 hit %", "C = 8: both hit %",
                  "C = 8: both miss %", "mean 2nd gate"], rows)
    fs = [d["models"][lab] for lab, _ in JH_ROWS if lab.startswith("fscil")]
    bs = [d["models"][lab] for lab, _ in JH_ROWS if lab.startswith("baseline")]
    def rng(ms, c, k):
        lo, hi = (f"{100 * f(x[c][k + '_mean_layers1+'] for x in ms):.1f}" for f in (min, max))
        return lo if lo == hi else f"{lo}–{hi}"
    rows21, diff21 = [], []
    for row, lab, ref in CYCLE21:
        m = d["models"][lab]
        cells = [f"{m['top2_gate_mean']:.3f} / {ref['gate']:.3f}"]
        short = row.split(" (")[0]
        if f"{m['top2_gate_mean']:.3f}" != f"{ref['gate']:.3f}":
            diff21.append(f"the mean second gate of {short}: {m['top2_gate_mean']:.3f} here vs {ref['gate']:.3f} logged")
        for k in ("top1_hit", "top2_hit", "both_miss"):
            here = "–".join(f"{v:.2f}" for v in m["C6"][k + "_range_layers1+"])
            logged = "–".join(f"{v:.2f}" for v in ref[k])
            cells.append(f"{here} / {logged}" if here == logged else f"**{here} / {logged}**")
            per = m["C6"][k][1:]
            for end, (h, l), f in (("lower", (m["C6"][k + "_range_layers1+"][0], ref[k][0]), min),
                                   ("upper", (m["C6"][k + "_range_layers1+"][1], ref[k][1]), max)):
                if f"{h:.2f}" != f"{l:.2f}":
                    diff21.append(f"the {end} end of {short}'s {JH_NAMES[k]} range: {h:.2f} here (layer "
                                  f"{1 + per.index(f(per))}) vs {l:.2f} logged")
        rows21.append((f"{row} = `{lab}`", *cells))
    t += "\n\nThe two rows of cycle 21 that are released checkpoints, measured here / as logged in cycle 21 (C = 6, layers 1–7):\n\n"
    t += md_table(["cycle-21 row", "mean 2nd gate", "top-1 expert hit", "top-2 expert hit", "both miss"], rows21)
    n = {"{{JH_FS6_T1}}": rng(fs, "C6", "top1_hit"), "{{JH_FS6_T2}}": rng(fs, "C6", "top2_hit"),
         "{{JH_FS6_BOTH}}": rng(fs, "C6", "both_hit"), "{{JH_FS8_BOTH}}": rng(fs, "C8", "both_hit"),
         "{{JH_FS6_MISS}}": rng(fs, "C6", "both_miss"), "{{JH_B6_BOTH}}": rng(bs, "C6", "both_hit"),
         "{{JH_B6_MISS}}": rng(bs, "C6", "both_miss"),
         "{{JH_CYCLE21}}": (f"{14 - len(diff21)} reproduce. The exception{'s are' if len(diff21) > 1 else ' is'} "
                            + "; ".join(diff21) + " (bold)" if diff21 else "all reproduce"),
         "{{JH_NSEQ}}": str(d["n_seq"])}
    return t, n


TRUNC_COND = [
    ("A_prose_to_code", "mid-file", "A: prose + EOS (as in the cross stream)"),
    ("B_code_to_code", "mid-file", "B: unrelated code + EOS (no domain switch)"),
    ("C_cold_start", "mid-file", "C: nothing (EOS only)"),
    ("D_true_context", "mid-file", "D: its own preceding code (no cut, no switch)"),
    ("E_prose_to_filestart", "file start", "E: prose + EOS (domain switch, no cut)"),
    ("F_cold_filestart", "file start", "F: nothing (EOS only)"),
    ("G_code_to_filestart", "file start", "G: the preceding file(s) + EOS, as in the stream (no switch)"),
]


def truncation_table():
    d = jload(RES, "truncation_control.json")
    if not d:
        return "(truncation_control.json missing)"
    rows = []
    for c, where, lab in TRUNC_COND:
        if f"{c} {d['bins'][0]}" not in d["summary"]:
            continue
        cells = []
        for b in d["bins"]:
            v = d["summary"][f"{c} {b}"]
            cells.append(f"**{pct1(v['fscil_vs_baseline_ppl_pct'])} %** ({', '.join(pct1(x) for x in v['per_seed_pct'])})")
        v0 = d["summary"][f"{c} {d['bins'][0]}"]
        n = d.get("n_per_condition", {}).get(c, "")
        rows.append((where, lab, n, f"{math.exp(v0['baseline_nll']):.1f} / {math.exp(v0['fscil_nll']):.1f}", *cells))
    return md_table(["code starts", "context before it", "sequences", "PPL of code tokens 0–15: baseline / FS-CIL"]
                    + [f"FS-CIL vs baseline, code tokens {int(b.split('-')[0])}–{int(b.split('-')[1]) - 1} (seeds s0, s1, s2)"
                       for b in d["bins"]], rows)


def doc_numbers(d, idx, A, wp, wm):
    n = {"{{MAXPPL}}": f"{wp:.4f}", "{{MAXMISS}}": f"{wm:.5f}"}
    if not d:
        return n
    sp = lambda mode, r, db=0.0, df=0.0, mb=None: f"{np.mean(paired_speedup(idx, mb or mode, mode, r, db, df)):.2f}"
    for r, t in ((0.2, "20"), (0.25, "25")):
        mbb, mbf = mean_pair(idx, "zc", r, 0.0, "MiB_per_token")
        n[f"{{{{BYTE{t}}}}}"] = f"{np.mean(mbb) / np.mean(mbf):.2f}"
        n[f"{{{{ZC{t}_SPEEDUP}}}}"] = sp("zc", r)
        n[f"{{{{DMA{t}_SPEEDUP}}}}"] = sp("dma", r)
        n[f"{{{{RZC{t}_SPEEDUP}}}}"] = sp("replay_zc", r)
        sb, sf = a_by_seed(A, r)
        n[f"{{{{A{t}_SPEEDUP}}}}"] = f"{np.mean([x / y for x, y in zip(sb, sf)]):.2f}" if sb else "?"
        n[f"{{{{POL_FS{t}}}}}"] = f"{np.mean(paired_speedup(idx, 'zc', 'zc', r, 0.0, 0.5)):.2f}"
        n[f"{{{{POL_B{t}}}}}"] = f"{np.mean([idx[(b, 'zc', r, 0.0)]['ms_per_token'] / idx[(b, 'zc', r, 0.5)]['ms_per_token'] for b, _ in PAIRS]):.2f}"
        b, f = mean_pair(idx, "zc", r, 0.0)
        n[f"{{{{ZC{t}_BASE_MS}}}}"], n[f"{{{{ZC{t}_FS_MS}}}}"] = f"{np.mean(b):.2f}", f"{np.mean(f):.2f}"
        b, f = mean_pair(idx, "dma", r, 0.0)
        n[f"{{{{DMA{t}_BASE_MS}}}}"], n[f"{{{{DMA{t}_FS_MS}}}}"] = f"{np.mean(b):.2f}", f"{np.mean(f):.2f}"
        # Amdahl prediction from independent inputs: all-resident time + bytes / measured zero-copy link bandwidth
        bw = d["pcie"]["zerocopy_best"]["GBps"] * 1e9
        rb, rf = mean_pair(idx, "resident", None, 0.0)
        pb = np.mean(rb) + np.mean(mbb) * 2**20 / bw * 1e3; pf = np.mean(rf) + np.mean(mbf) * 2**20 / bw * 1e3
        n[f"{{{{AMDAHL{t}}}}}"] = f"{pb / pf:.2f}"
        fb = [idx[(m, "zc", r, 0.0)]["ms_per_token"] - idx[(m, "resident", None, 0.0)]["ms_per_token"] for m, _ in PAIRS]
        ff = [idx[(m, "zc", r, 0.0)]["ms_per_token"] - idx[(m, "resident", None, 0.0)]["ms_per_token"] for _, m in PAIRS]
        n[f"{{{{FETCH_B{t}}}}}"], n[f"{{{{FETCH_F{t}}}}}"] = f"{np.mean(fb):.2f}", f"{np.mean(ff):.2f}"
        n[f"{{{{FETCH_RATIO{t}}}}}"] = f"{np.mean(fb) / np.mean(ff):.2f}"
        if t == "20":
            tot = [idx[(m, "zc", r, 0.0)]["ms_per_token"] for m, _ in PAIRS]
            n["{{SHARE_B20}}"] = f"{100 * np.mean([x / y for x, y in zip(fb, tot)]):.0f}"
            n["{{DMA_OVERHEAD}}"] = f"{np.mean([idx[(m, 'dma', r, 0.0)]['ms_per_token'] - idx[(m, 'zc', r, 0.0)]['ms_per_token'] for p in PAIRS for m in p]):.1f}"
    res = [idx[(m, "resident", None, 0.0)]["ms_per_token"] for p in PAIRS for m in p]
    n["{{RES_MS}}"] = f"{np.mean(res):.2f}"
    if A:                                      # original offload_bench.py: T = fixed + per_load * loads (12 model x cache means)
        pts = {}
        for x in A:
            pts.setdefault((x["model"], x["ratio"]), []).append((x["expert_loads_per_token"], x["ms_per_token_moe"]))
        L_ = np.array([np.mean([a for a, _ in v]) for v in pts.values()]); T_ = np.array([np.mean([t for _, t in v]) for v in pts.values()])
        k, f0 = np.polyfit(L_, T_, 1)
        n["{{A_FIXED}}"], n["{{A_PERLOAD}}"] = f"{f0:.2f}", f"{k:.3f}"
        n["{{XFER_PERLOAD}}"] = f"{1474560 / (d['pcie']['dma_expert_async_GBps'] * 1e9) * 1e3:.3f}"
        r0p = os.path.join(RECORD, "runs", "offload_bench.jsonl")    # same fit on the training machine's runs
        if os.path.exists(r0p):
            R0 = [json.loads(l) for l in open(r0p) if l.startswith("{")]
            if len(R0) >= 2:
                k0, f00 = np.polyfit([x["expert_loads_per_token"] for x in R0], [x["ms_per_token_moe"] for x in R0], 1)
                n["{{A_FIXED_TRAIN}}"], n["{{A_PERLOAD_TRAIN}}"] = f"{f00:.2f}", f"{k0:.3f}"
                n["{{A_FIXED_RATIO}}"] = f"{f0 / f00:.1f}"
    bws = []
    for p in PAIRS:
        for m in p:
            for r in (0.2, 0.25):
                ov = idx[(m, "zc", r, 0.0)]["ms_per_token"] - idx[(m, "resident", None, 0.0)]["ms_per_token"]
                bws.append(mib(idx[(m, "zc", r, 0.0)]) * 2**20 / (ov * 1e-3) / 1e9)
    n["{{BW_ZC}}"] = f"{np.mean(bws):.1f}"
    _, sd = sync_check_table()
    if sd:
        for mode, tag in (("zc", "ZC"), ("dma", "DMA"), ("resident", "RES")):
            if mode in sd:
                n[f"{{{{SYNC_{tag}}}}}"] = f"{min(sd[mode]):+.1f} to {max(sd[mode]):+.1f}"
    n.update(trunc_numbers())
    n.update(natural_miss_numbers())
    sc = jload(RES, "offload_engine_sync_check.json")          # session-to-session spread (s0 models)
    if sc:
        sci = {(r["model"], r["mode"], r["ratio"], r["delta"]): r for r in sc["results"]}
        dsp, zsp = [], []
        bm, fm = PAIRS[0]
        for r, t_ in ((0.2, "20"), (0.25, "25")):
            kb, kf = (bm, "dma", r, 0.0), (fm, "dma", r, 0.0)
            if not all(k in sci and "first_run_ms_per_token" in idx[k] for k in (kb, kf)):
                continue
            sb = [idx[kb]["first_run_ms_per_token"], idx[kb]["ms_per_token"], sci[kb]["ms_per_token"]]
            sf = [idx[kf]["first_run_ms_per_token"], idx[kf]["ms_per_token"], sci[kf]["ms_per_token"]]
            n[f"{{{{DMA_S0_SESSIONS{t_}}}}}"] = " / ".join(f"{x / y:.2f}x" for x, y in zip(sb, sf))
            dsp += [100 * (max(v) / min(v) - 1) for v in (sb, sf)]
            for m in (bm, fm):
                k = (m, "zc", r, 0.0)
                v = [idx[k]["ms_per_token"], sci[k]["ms_per_token"]]
                zsp.append(100 * (max(v) / min(v) - 1))
        if dsp:
            n["{{DMA_SESSION_SPREAD}}"] = f"{max(dsp):.0f}"
            n["{{ZC_SESSION_SPREAD}}"] = f"{max(zsp):.1f}"
    return n


def pct1(v):
    return "±0.0" if abs(v) < 0.05 else f"{v:+.1f}"


def trunc_numbers():
    """{{TRUNC_SENTENCE}}, {{TR_<cond><bin>}} (e.g. {{TR_A0_16}}), {{TRS_...}} (per seed), {{TR_NFILES}}."""
    t = jload(RES, "truncation_control.json")
    n = {}
    if not t:
        return n
    g = {c: t["summary"][f"{c} 0-16"]["fscil_vs_baseline_ppl_pct"] for c, _, _ in TRUNC_COND if f"{c} 0-16" in t["summary"]}
    n["{{TRUNC_SENTENCE}}"] = (f"on the same mid-file code segments, FS-CIL's extra cost on the first 16 code tokens is "
                               f"{pct1(g['A_prose_to_code'])} % after prose, {pct1(g['B_code_to_code'])} % after unrelated code, "
                               f"{pct1(g['C_cold_start'])} % with no context and {pct1(g['D_true_context'])} % when the segment's own "
                               f"preceding code is kept.")
    if "E_prose_to_filestart" in g:
        n["{{TRUNC_SENTENCE}}"] += (f" When the code starts at a real file start, the cost after prose is "
                                    f"{pct1(g['E_prose_to_filestart'])} % ({pct1(g['G_code_to_filestart'])} % after the preceding code file).")
    for c, _, _ in TRUNC_COND:
        for b in t["bins"]:
            k = f"{c} {b}"
            if k in t["summary"]:
                tag = c.split("_")[0] + b.replace("-", "_")
                n[f"{{{{TR_{tag}}}}}"] = pct1(t["summary"][k]["fscil_vs_baseline_ppl_pct"])
                n[f"{{{{TRS_{tag}}}}}"] = ", ".join(pct1(x) for x in t["summary"][k]["per_seed_pct"])
    n["{{TR_NFILES}}"] = str(t.get("n_filestarts", ""))
    return n


def natural_miss_numbers():
    """Miss-rate reduction of the final FS-CIL runs on the natural per-domain held-out streams (no synthetic cuts),
    from record/runs/*/eval.json: {{NM_<scale>_<dom><cache>}}, e.g. {{NM_BIG_P20}}."""
    n = {}
    groups = {"SMALL": (["base_s0", "base_s1", "base_s2", "base_s3", "base_s4"], ["f1_b1_L17_fl", "fs_s1", "fs_s2", "fs_s3", "fs_s4"]),
              "BIG": (["base_big_s0", "base_big_s1", "base_big_s2"], ["fs_big_s0", "fs_big_s1", "fs_big_s2"])}
    for g, (B, F) in groups.items():
        eb = [jload(RECORD, "runs", r, "eval.json") for r in B]; ef = [jload(RECORD, "runs", r, "eval.json") for r in F]
        if not all(eb) or not all(ef):
            continue
        for dom, dt in (("cross", "X"), ("prose", "P"), ("code", "C")):
            for c in ("20", "25"):
                b = np.mean([e[dom][f"miss@{c}"] for e in eb]); f = np.mean([e[dom][f"miss@{c}"] for e in ef])
                n[f"{{{{NM_{g}_{dt}{c}}}}}"] = f"{100 * (f / b - 1):+.1f}".replace("-", "−")
    return n


def fill_doc():
    """LOCAL_4060TI_BENCH.md = local_4060ti/bench_doc_template.md with the <!--Tn--> tables and {{NUMBER}} values filled in
    from local_4060ti/results/."""
    tpl = os.path.join(HERE, "bench_doc_template.md")
    s = open(tpl, encoding="utf-8").read()
    t2, wp, wm = reproduction_table()
    rt, _ = router_tables()
    d, idx = load_engine()
    rp, A = replay_table(idx)
    sub = {"<!--T1-->": integrity_table(), "<!--T2-->": t2, "<!--T3-->": rt, "<!--T4-->": tail_table(),
           "<!--TSAME-->": same_seed_table(), "<!--TTRUNC-->": truncation_table(), "<!--T10-->": rp,
           "<!--T12-->": bench_A_detail(A) if A else ""}
    if d:
        e = e2e_tables(d, idx)
        sub.update({"<!--T5-->": pcie_table(d), "<!--T6-->": e[0], "<!--T7-->": e[1], "<!--T8-->": e[2],
                    "<!--T9-->": policy_table(idx), "<!--T11-->": validation_table(idx), "<!--T13-->": rerun_table(idx),
                    "<!--T14-->": sync_check_table()[0],
                    "<!--ENV-->": "```\n" + json.dumps(d["env"], indent=1) + "\n```",
                    "<!--GPUSTATE-->": f"start `{d['gpu_state_start']}`, end `{d['gpu_state_end']}`"})
    sub.update(doc_numbers(d, idx, A, wp, wm))
    tt, tn = tests_table()
    sub["<!--TTESTS-->"] = tt
    sub.update(tn)
    jt, jn = joint_hit_table()
    sub["<!--TJOINT-->"] = jt
    sub.update(jn)
    import re as _re
    for src, dst in ((s, "LOCAL_4060TI_BENCH.md"),):
        for k, v in sub.items():
            src = src.replace(k, v)
        left = sorted(set(_re.findall(r"<!--T[A-Z0-9]+-->|\{\{[A-Z0-9_]+\}\}", src)))
        open(os.path.join(ROOT, dst), "w", encoding="utf-8", newline="\n").write(src)
        print(dst, "written", len(src), "chars; unfilled placeholders:", left)


def main():
    if "--doc" in sys.argv:
        return fill_doc()
    parts = []
    parts.append("## T1. Checkpoint integrity\n\n" + integrity_table())
    t, wp, wm = reproduction_table()
    parts.append(f"## T2. Re-evaluation with the frozen harness on the RTX 4060 Ti\n\n{t}\n\nmax abs PPL diff over all rows **{wp:.4f} %**, max abs miss-rate diff **{wm:.5f}** (absolute).")
    rt, rd = router_tables()
    parts.append("## T3. Router precision during training\n\n" + rt)
    parts.append("## T4. Throughput log fix\n\n" + tail_table())
    d, idx = load_engine()
    if d:
        parts.append("## T5. PCIe on this machine\n\n" + pcie_table(d) + f"\n\nGPU state at start: `{d['gpu_state_start']}`; at end: `{d['gpu_state_end']}`.")
        e = e2e_tables(d, idx)
        parts.append("## T6. End-to-end decoding, mean over seeds s0–s2\n\n" + e[0])
        parts.append("## T7. End-to-end decoding per seed\n\n" + e[1])
        parts.append("## T8. Where the time goes (low-overhead engine)\n\n" + e[2])
        parts.append("## T9. Cache-biased routing policy (δ = 0.5)\n\n" + policy_table(idx))
        parts.append("## T11. Engine validation\n\n" + validation_table(idx))
    rp, A = replay_table(idx)
    parts.append("## T10. MoE-only trace replay (scope of `offload_bench.py`)\n\n" + rp)
    if A:
        parts.append("## T12. `offload_bench.py` raw runs on the RTX 4060 Ti\n\n" + bench_A_detail(A))
    if d:
        parts.append("## T13. Host-driven rows: main run vs. quiet re-run\n\n" + rerun_table(idx))
        parts.append("## T14. Streaming latency check (sequence 0)\n\n" + sync_check_table()[0])
        parts.append("## TTRUNC. Truncation control\n\n" + truncation_table())
        parts.append("## T15. Tests on this GPU\n\n" + tests_table()[0])
        parts.append("## T16. Joint hit rate of the two selected experts (cross stream)\n\n" + joint_hit_table()[0])
        parts.append("## Environment\n\n```\n" + json.dumps(d["env"], indent=1) + "\n```")
    s = "\n\n".join(parts) + "\n"
    open(os.path.join(RES, "bench_tables.md"), "w", encoding="utf-8", newline="\n").write(s)
    print(s)


if __name__ == "__main__":
    main()
