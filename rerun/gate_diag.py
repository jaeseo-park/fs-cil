#!/usr/bin/env python
"""Gate / cache-role diagnostics (read-only use of eval_frozen): for each layer, mean gate of the top-1 and top-2 expert,
and how often the top-1 / top-2 expert is an LRU hit (C slots) on the cross stream. Usage: python gate_diag.py run [run ...]"""
import os, sys, json
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_frozen as ev


@torch.no_grad()
def router_trace(m, idx):
    c, w = m.c, m.w
    B, T = idx.shape
    D, H, L, E, K = c["d_model"], c["n_heads"], c["n_layers"], c["n_experts"], c["top_k"]
    hd = D // H
    cos, sin = ev.rope(T, hd, c.get("rope_theta", 10000.0), m.dev)
    x = F.embedding(idx, w["emb.weight"]).float()
    tops, gates = [], []
    for l in range(L):
        p = f"blocks.{l}."
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hN = ev.rms(x, w[p + "n1.weight"], m.eps)
            q, k, v = F.linear(hN, w[p + "attn.qkv.weight"]).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
            q = ev.apply_rope(q.float(), cos, sin).to(v.dtype); k = ev.apply_rope(k.float(), cos, sin).to(v.dtype)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + F.linear(a.transpose(1, 2).reshape(B, T, D), w[p + "attn.proj.weight"]).float()
            hN = ev.rms(x, w[p + "n2.weight"], m.eps).reshape(B * T, D)
        rb = w.get(p + "moe.router.bias")
        logits = F.linear(hN.float(), w[p + "moe.router.weight"].float(),
                          None if rb is None else rb.float()).view(B, T, E)
        tv, ti = logits.topk(K, -1)
        g = torch.softmax(tv, -1)
        tops.append(ti); gates.append(g)
        fe = ti.reshape(-1); order = torch.argsort(fe, stable=True)
        counts = torch.bincount(fe, minlength=E).tolist(); tok = order // K; xs = hN[tok]; out = torch.empty_like(xs); s = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for e in range(E):
                n = counts[e]
                if n == 0: continue
                gg, u = (xs[s:s + n] @ w[p + "moe.w_in"][e].to(xs.dtype)).chunk(2, -1)
                out[s:s + n] = ((F.silu(gg) * u) @ w[p + "moe.w_out"][e].to(xs.dtype)).to(out.dtype); s += n
        contrib = out * g.reshape(-1)[order].to(out.dtype).unsqueeze(-1)
        x = x + torch.zeros(B * T, D, device=m.dev).index_add_(0, tok, contrib.float()).view(B, T, D)
    return torch.stack(tops), torch.stack(gates)   # [L,B,T,K]


def hits(topi, C):
    """per-slot hit flags under exact LRU (cache state before the token), via stack distances of each slot"""
    L, B, T, K = topi.shape
    d = ev.lru_stack_distance(topi.reshape(L * B, T, K).to(torch.int16)).view(L, B, T, K)
    return d < C


if __name__ == "__main__":
    data = np.load(os.path.join(HERE, "data", "cross_eval.npy"))[:128]
    for name in sys.argv[1:]:
        ck = torch.load(os.path.join(HERE, "ckpt", name, "model.pt"), map_location="cpu", weights_only=False)
        m = ev.FrozenMoE(ck["config"], ck["state_dict"], "cuda")
        TI, G = [], []
        for i in range(0, len(data), 32):
            ti, g = router_trace(m, torch.from_numpy(data[i:i + 32, :-1]).long().cuda()); TI.append(ti); G.append(g)
        TI = torch.cat(TI, 1); G = torch.cat(G, 1)
        h = hits(TI, 6).float()
        g2 = G[..., 1].mean((1, 2)); h1 = h[..., 0].mean((1, 2)); h2 = h[..., 1].mean((1, 2))
        both_miss = ((~h.bool()).all(-1)).float().mean((1, 2))
        # Marginal top-1 and top-2 hit rates do not give the joint hit rate.
        both_hit = h.bool().all(-1).float().mean((1, 2))
        print(f"   both-hit per layer {both_hit.tolist()} (layers 1+ mean {both_hit[1:].mean().item():.4f})")
        print(f"== {name}: mean top-2 gate per layer {[round(float(x), 3) for x in g2]} (all {float(g2.mean()):.3f})")
        print(f"   hit-rate top-1 slot {[round(float(x), 2) for x in h1]}  top-2 slot {[round(float(x), 2) for x in h2]}  both-miss {[round(float(x), 2) for x in both_miss]}")
