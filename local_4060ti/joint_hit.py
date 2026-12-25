#!/usr/bin/env python
"""Joint top-1 / top-2 LRU hit rates of the released checkpoints (ERRATA.md section 2, "two-slot hit").

The original cycle-21 diagnostic (record/experiment_log.md) reported the hit rate of each of the two selected experts
separately and the rate at which both missed. Those marginal rates do not give the rate at which both hit:
both_hit = top1_hit + top2_hit - 1 + both_miss. This script counts it directly, with the routing trace and the LRU of
rerun/gate_diag.py (fp32 router outside autocast, as in the frozen evaluation; exact LRU, cold start per sequence), on
the first 128 sequences of the cross stream, as in cycle 21. Read-only use of rerun/eval_frozen.py.

Usage: python local_4060ti/joint_hit.py [out.json]   (default local_4060ti/results/joint_hit.json)
"""
import json
import os
import sys

import numpy as np
import torch

from layout import CKPT, DATA, RERUN, RES

sys.path.insert(0, str(RERUN))
import gate_diag as gd  # noqa: E402  (rerun/gate_diag.py: router_trace, hits)

LABELS = ["baseline_small_s0", "fscil_small_s0",
          "baseline_350m_s0", "fscil_350m_s0", "baseline_350m_s1", "fscil_350m_s1",
          "baseline_350m_s2", "fscil_350m_s2"]
N_SEQ, BS = 128, 32


def layer_stats(TI, C):
    h = gd.hits(TI, C)                      # [L, B, T, 2] bool, cache state before the token
    top1 = h[..., 0].float().mean((1, 2))
    top2 = h[..., 1].float().mean((1, 2))
    both = h.all(-1).float().mean((1, 2))
    none = (~h).all(-1).float().mean((1, 2))
    per = {"top1_hit": top1, "top2_hit": top2, "both_hit": both, "both_miss": none}
    out = {k: [round(float(x), 5) for x in v] for k, v in per.items()}
    for k, v in per.items():
        out[k + "_mean_layers1+"] = round(float(v[1:].mean()), 5)
        out[k + "_range_layers1+"] = [round(float(v[1:].min()), 5), round(float(v[1:].max()), 5)]
    return out


@torch.no_grad()
def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "joint_hit.json")
    data = np.load(os.path.join(DATA, "cross_eval.npy"))[:N_SEQ]
    res = {"what": __doc__.strip().splitlines()[0], "stream": "cross_eval.npy", "n_seq": N_SEQ,
           "tokens_per_seq": int(data.shape[1] - 1), "slots": [6, 8], "models": {}}
    for label in LABELS:
        ck = torch.load(os.path.join(CKPT, label, "model.pt"), map_location="cpu", weights_only=True)
        m = gd.ev.FrozenMoE(ck["config"], ck["state_dict"], "cuda")
        TI, G = [], []
        for i in range(0, len(data), BS):
            ti, g = gd.router_trace(m, torch.from_numpy(data[i:i + BS, :-1]).long().cuda())
            TI.append(ti)
            G.append(g)
        TI, G = torch.cat(TI, 1), torch.cat(G, 1)
        r = {"top2_gate_mean": round(float(G[..., 1].mean()), 4)}
        for C in (6, 8):
            r[f"C{C}"] = layer_stats(TI, C)
        res["models"][label] = r
        s6 = r["C6"]
        print(f"{label:20s} C=6 layers 1+: top-1 hit {s6['top1_hit_mean_layers1+']:.3f}  top-2 hit "
              f"{s6['top2_hit_mean_layers1+']:.3f}  both hit {s6['both_hit_mean_layers1+']:.3f}  both miss "
              f"{s6['both_miss_mean_layers1+']:.3f}  (2nd gate {r['top2_gate_mean']:.3f})", flush=True)
        del m, ck, TI, G
        torch.cuda.empty_cache()
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    print("->", os.path.relpath(out_path))


if __name__ == "__main__":
    main()
