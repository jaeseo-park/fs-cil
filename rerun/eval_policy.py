#!/usr/bin/env python
"""
eval_policy.py -- SEPARATELY REPORTED causal inference policy (not part of the frozen main criterion).

Policy "cache-biased top-k" (causal): at token t, layer l, with an LRU cache of C slots holding the experts used
by tokens < t, select top-k on  z_e + delta * 1[e in cache_t]  ; gates = softmax of the ORIGINAL logits of the
selected experts.  delta = 0 is exactly standard routing.  Only past routing decisions are used (no lookahead);
top-k stays 2.  The same C is used for the policy and for the miss-rate measurement.
Reuses eval_frozen's data files, weights loader and LRU stack-distance simulator (imported read-only).
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_frozen as ev


def policy_select(lg, C, delta, K):
    """Sequential (causal) cache-biased top-K on the CPU. lg: [B,T,E] float32 logits. The LRU state is the set of the C
    most recently used experts (timestamps; the top-1 expert of a token is the most recent). Returns [B,T,K] int64."""
    B, T, E = lg.shape
    ar = np.arange(B)
    ts = np.full((B, E), -1, dtype=np.int64)
    out = np.empty((B, T, K), dtype=np.int64)
    for t in range(T):
        ids = np.argpartition(-ts, C - 1, axis=1)[:, :C]
        inc = np.zeros((B, E), dtype=np.float32)
        inc[ar[:, None], ids] = (ts[ar[:, None], ids] >= 0)
        sc = lg[:, t] + delta * inc
        top = np.argpartition(-sc, K - 1, axis=1)[:, :K]
        order = np.argsort(-sc[ar[:, None], top], axis=1, kind="stable")
        sel = top[ar[:, None], order]
        out[:, t] = sel
        for j in range(K):
            ts[ar, sel[:, j]] = t * K + (K - 1 - j)
    return out


@torch.no_grad()
def forward_policy(m, idx, C, delta):
    c, w = m.c, m.w
    B, T = idx.shape
    D, H, L, E, K = c["d_model"], c["n_heads"], c["n_layers"], c["n_experts"], c["top_k"]
    hd = D // H
    cos, sin = ev.rope(T, hd, c.get("rope_theta", 10000.0), m.dev)
    x = F.embedding(idx, w["emb.weight"]).float()
    tops = []
    ar = torch.arange(B, device=m.dev)
    for l in range(L):
        p = f"blocks.{l}."
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hN = ev.rms(x, w[p + "n1.weight"], m.eps)
            q, k, v = F.linear(hN, w[p + "attn.qkv.weight"]).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
            q = ev.apply_rope(q.float(), cos, sin).to(v.dtype)
            k = ev.apply_rope(k.float(), cos, sin).to(v.dtype)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + F.linear(a.transpose(1, 2).reshape(B, T, D), w[p + "attn.proj.weight"]).float()
            hN = ev.rms(x, w[p + "n2.weight"], m.eps).reshape(B * T, D)
        rb = w.get(p + "moe.router.bias")
        logits = F.linear(hN.float(), w[p + "moe.router.weight"].float(), None if rb is None else rb.float()).view(B, T, E)
        if delta == 0:
            topi = logits.topk(K, -1).indices
        else:
            topi = torch.from_numpy(policy_select(logits.cpu().numpy(), C, delta, K)).to(m.dev)
        gates = torch.softmax(logits.gather(-1, topi), -1).reshape(-1, K)
        topi = topi.reshape(-1, K)
        tops.append(topi.view(B, T, K).to(torch.int16))
        fe = topi.reshape(-1)
        order = torch.argsort(fe, stable=True)
        counts = torch.bincount(fe, minlength=E).tolist()
        tok = order // K
        xs = hN[tok]
        out = torch.empty_like(xs)
        s = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for e in range(E):
                n = counts[e]
                if n == 0:
                    continue
                g, u = (xs[s:s + n] @ w[p + "moe.w_in"][e].to(xs.dtype)).chunk(2, -1)
                out[s:s + n] = ((F.silu(g) * u) @ w[p + "moe.w_out"][e].to(xs.dtype)).to(out.dtype)
                s += n
        contrib = out * gates.reshape(-1)[order].to(out.dtype).unsqueeze(-1)
        y = torch.zeros(B * T, D, device=m.dev).index_add_(0, tok, contrib.float())
        x = x + y.view(B, T, D)
    return x, torch.stack(tops, 0)


@torch.no_grad()
def nll_sum(m, x, targets, chunk=16):
    tot = 0.0
    for i in range(0, x.shape[0], chunk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = F.linear(ev.rms(x[i:i + chunk], m.w["norm.weight"], m.eps), m.w["emb.weight"])
        tot += float(F.cross_entropy(o.float().reshape(-1, o.size(-1)), targets[i:i + chunk].reshape(-1), reduction="sum"))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--deltas", default="0,0.5,1,2")
    ap.add_argument("--ratios", default="0.20,0.25")
    ap.add_argument("--n", type=int, default=256)   # sequences per domain
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = ev.FrozenMoE(ck["config"], ck["state_dict"], "cuda")
    E, K = ck["config"]["n_experts"], ck["config"]["top_k"]
    res = []
    data = {d: np.load(os.path.join(ev.DATA, f"{d}_eval.npy"))[: a.n] for d in ("prose", "code", "cross")}
    for r in [float(x) for x in a.ratios.split(",")]:
        C = ev.slots_for(r, E, K)
        for delta in [float(x) for x in a.deltas.split(",")]:
            row = {"ratio": r, "slots": C, "delta": delta}
            for d, arr in data.items():
                nll, cnt, tops = 0.0, 0, []
                for i in range(0, len(arr), a.bs):
                    x = torch.from_numpy(arr[i:i + a.bs]).long().cuda()
                    hid, tp = forward_policy(m, x[:, :-1], C, delta)
                    nll += nll_sum(m, hid, x[:, 1:]); cnt += x[:, 1:].numel(); tops.append(tp)
                    del hid
                tops = torch.cat(tops, 1)
                Lh, N, T, _ = tops.shape
                dist = ev.lru_stack_distance(tops.reshape(Lh * N, T, K))
                row[f"{d}_ppl"] = math.exp(nll / cnt)
                row[f"{d}_miss"] = float((dist >= C).float().mean())
            print(json.dumps(row), flush=True)
            res.append(row)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
