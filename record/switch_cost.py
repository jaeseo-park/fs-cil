#!/usr/bin/env python
"""Per-position NLL inside the code segment of the cross stream (tokens after the prose->code switch), read-only use of
eval_frozen. Usage: python switch_cost.py run [run ...]"""
import os, sys, json, math
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_frozen as ev
X = np.load(os.path.join(HERE, "data", "cross_eval.npy"))[:512]
D = np.load(os.path.join(HERE, "data", "cross_eval_dom.npy"))[:512]
bins = [(0, 16), (16, 64), (64, 128), (128, 341)]
for name in sys.argv[1:]:
    ck = torch.load(os.path.join(HERE, "ckpt", name, "model.pt"), map_location="cpu", weights_only=False)
    m = ev.FrozenMoE(ck["config"], ck["state_dict"], "cuda")
    acc = {b: [0.0, 0] for b in bins}
    acc_p2 = {b: [0.0, 0] for b in bins}
    for i in range(0, len(X), 32):
        x = torch.from_numpy(X[i:i + 32]).long().cuda()
        lo, _ = m.forward(x[:, :-1])
        nll = F.cross_entropy(lo.float().reshape(-1, lo.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1).cpu().numpy()
        dom = D[i:i + 32, 1:]                      # domain of each target token
        for r in range(nll.shape[0]):
            d = dom[r]
            sw = np.where((d[1:] != d[:-1]))[0] + 1  # first index of each new segment (targets)
            for s_idx, s in enumerate(sw[:2]):
                tgt = acc if s_idx == 0 else acc_p2
                seg_end = sw[s_idx + 1] if s_idx + 1 < len(sw) else len(d)
                for (a, b) in bins:
                    lo_, hi_ = s + a, min(s + b, seg_end)
                    if hi_ > lo_:
                        tgt[(a, b)][0] += float(nll[r, lo_:hi_].sum()); tgt[(a, b)][1] += hi_ - lo_
    print(json.dumps({"run": name, "first_switch_segment": {f"{a}-{b}": acc[(a, b)][0] / max(1, acc[(a, b)][1]) for a, b in bins},
                      "second_switch_segment": {f"{a}-{b}": acc_p2[(a, b)][0] / max(1, acc_p2[(a, b)][1]) for a, b in bins}}))
