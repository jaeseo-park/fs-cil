#!/usr/bin/env python
# Routing diagnostics (uses eval_frozen's inference model read-only): expert domain specialisation,
# working-set dynamics, per-layer miss rates.  Usage: python analyze_routing.py run_name [run_name ...]
import sys, os, json, math
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_frozen as ev

torch.backends.cuda.matmul.allow_tf32 = True
N = 256
prose = np.load(os.path.join(HERE, "data/prose_eval.npy"))[:N]
code = np.load(os.path.join(HERE, "data/code_eval.npy"))[:N]


def tops_of(m, data):
    out = []
    for i in range(0, len(data), 32):
        x = torch.from_numpy(data[i:i + 32]).long().cuda()
        _, t = m.forward(x[:, :-1])
        out.append(t)
    return torch.cat(out, 1)  # [L,N,T,K]


for name in sys.argv[1:]:
    ck = torch.load(os.path.join(HERE, "ckpt", name, "model.pt"), map_location="cpu", weights_only=False)
    m = ev.FrozenMoE(ck["config"], ck["state_dict"], "cuda")
    E = ck["config"]["n_experts"]
    tp, tc = tops_of(m, prose), tops_of(m, code)
    L = tp.shape[0]
    lp = torch.zeros(L, E); lc = torch.zeros(L, E)
    for l in range(L):
        lp[l] = torch.bincount(tp[l].reshape(-1).long(), minlength=E).float().cpu()
        lc[l] = torch.bincount(tc[l].reshape(-1).long(), minlength=E).float().cpu()
    fp = lp / lp.sum(-1, keepdim=True); fc = lc / lc.sum(-1, keepdim=True)
    # code share of each expert's load (balanced by domain size)
    cshare = fc / (fp + fc + 1e-9)
    spec = (cshare - 0.5).abs().mean(-1) * 2  # 0 = no domain specialisation, 1 = perfectly split
    # experts used per sequence and run-length of top-1
    def runlen(t):
        same = (t[:, :, 1:, 0] == t[:, :, :-1, 0]).float()
        return 1.0 / (1.0 - same.mean((1, 2))).clamp_min(1e-6)
    d = ev.lru_stack_distance(tp.reshape(-1, tp.shape[2], tp.shape[3])).view(tp.shape)
    dc = ev.lru_stack_distance(tc.reshape(-1, tc.shape[2], tc.shape[3])).view(tc.shape)
    print(f"== {name}")
    print("  domain specialisation per layer (0=none,1=full):", [round(float(x), 2) for x in spec])
    print("  #experts with >70% code share per layer:", [(cshare[l] > 0.7).sum().item() for l in range(L)],
          " >70% prose:", [(cshare[l] < 0.3).sum().item() for l in range(L)])
    print("  top-1 mean run length prose:", [round(float(x), 2) for x in runlen(tp)])
    print("  top-1 mean run length code :", [round(float(x), 2) for x in runlen(tc)])
    print("  prose miss@6 per layer:", [round(float((d[l] >= 6).float().mean()), 3) for l in range(L)])
    print("  code  miss@6 per layer:", [round(float((dc[l] >= 6).float().mean()), 3) for l in range(L)])
    # stack-distance histogram (prose, all layers)
    h = [(d == k).float().mean().item() for k in range(12)]
    print("  prose stack-distance histogram d=0..11:", [round(x, 3) for x in h], " cold/>=12:", round(float((d >= 12).float().mean()), 3))


def mi_stats(name, n=256):
    """I(top-1 expert; token id) and I(top-1 expert; document) per layer on prose eval (bits)."""
    ck = torch.load(os.path.join(HERE, "ckpt", name, "model.pt"), map_location="cpu", weights_only=False)
    m = ev.FrozenMoE(ck["config"], ck["state_dict"], "cuda")
    E = ck["config"]["n_experts"]
    data = prose[:n]
    t = tops_of(m, data)[:, :, :, 0].long()            # [L,N,T] top-1
    tok = torch.from_numpy(data[:, :-1]).long().cuda()  # [N,T]
    L, N, T = t.shape
    def H(c):
        p = c.float() / c.sum()
        p = p[p > 0]
        return float(-(p * p.log2()).sum())
    out_tok, out_doc = [], []
    tf = tok.reshape(-1)
    cnt = torch.bincount(tf, minlength=50304)
    keep = cnt[tf] >= 20
    for l in range(L):
        e = t[l].reshape(-1)
        He = H(torch.bincount(e, minlength=E))
        # H(e | tok) over frequent tokens
        ek, tk = e[keep], tf[keep]
        joint = torch.bincount(tk * E + ek, minlength=50304 * E).view(50304, E).float()
        pt = joint.sum(1)
        nz = pt > 0
        pj = joint[nz] / pt[nz].unsqueeze(1)
        Hc = float((pt[nz] / pt[nz].sum() * (-(pj * pj.clamp_min(1e-12).log2()).sum(1))).sum())
        He_k = H(torch.bincount(ek, minlength=E))
        out_tok.append(He_k - Hc)
        jd = torch.stack([torch.bincount(t[l, i], minlength=E) for i in range(N)]).float()  # [N,E]
        pd = jd / jd.sum(1, keepdim=True)
        Hd = float((-(pd * pd.clamp_min(1e-12).log2()).sum(1)).mean())
        out_doc.append(He - Hd)
    print(f"== {name} MI(top1; token) bits per layer:", [round(x, 2) for x in out_tok])
    print(f"== {name} MI(top1; document) bits per layer:", [round(x, 2) for x in out_doc])
