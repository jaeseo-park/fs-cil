#!/usr/bin/env python
"""
eval_frozen.py  --  FROZEN evaluation harness (do not modify after the baseline measurement; SHA-256 is logged).

Self-contained: it re-implements STANDARD MoE inference (Pre-LN Transformer, RoPE, SwiGLU experts,
linear softmax router, top-k selection on router logits, gates = softmax over the k selected logits,
DROPLESS) and loads checkpoints with strict=True.  Nothing from the training code is imported, so no
training-side trick can change what is evaluated.  Top-k is read from the checkpoint config and checked
against --expect_topk (default 2): inference never uses fewer experts.

Held-out data (built by prepare_data.py from shards never used for training):
  prose_eval.npy  [2048,1025]  FineWeb-Edu documents (web prose)
  code_eval.npy   [2048,1025]  codeparrot-clean Python files
  cross_eval.npy  [1024,1025]  continuous stream prose(341) -> EOS -> code(341) -> EOS -> prose(341)

Metrics per domain: val_loss / val_ppl (mean NLL over all 1024 predicted tokens of every sequence);
online-streaming LRU expert-cache simulation (token-by-token, causal: decisions at token t only use
routing of tokens <= t; per-layer cache, cold at the start of every 1024-token sequence) for cache
ratios 15/20/25/35% of the experts of a layer (slots = max(k, round(r*E))); per-layer unique active
experts (global / per sequence / per 128-token window); top-k switch rate; expert load and dead experts.

LRU semantics (per layer, per sequence): at token t the router requests its k experts. A requested
expert is a HIT iff it is resident before token t is served.  Afterwards all k requested experts are
resident and most-recently-used (top-1 the most recent); least-recently-used other experts are evicted.
Equivalently: hit iff the expert's LRU stack distance (number of distinct experts used more recently
than its last use) < slots.  Compulsory (cold) misses are counted.  miss_rate = misses / (k * T).
"""
import argparse, hashlib, json, math, os, sys, time
from collections import OrderedDict
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CACHE_RATIOS = (0.15, 0.20, 0.25, 0.35)
DEAD_FRAC = 0.10       # expert is "dead" if its share of routed assignments < 10% of the uniform share 1/E
WINDOW = 128


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# Standard MoE inference model (independent implementation)
# ----------------------------------------------------------------------------------------------
def rms(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def rope(T, hd, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    fr = torch.outer(torch.arange(T, device=device).float(), inv)
    emb = torch.cat([fr, fr], -1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    h = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin


class FrozenMoE:
    REQUIRED = ("vocab_size", "d_model", "n_layers", "n_heads", "n_experts", "top_k", "d_expert")

    def __init__(self, cfg, sd, device):
        for k in self.REQUIRED:
            assert k in cfg, f"config missing {k}"
        self.c = cfg
        self.dev = device
        self.eps = cfg.get("norm_eps", 1e-5)
        L, E = cfg["n_layers"], cfg["n_experts"]
        expect = {"emb.weight", "norm.weight"}
        for l in range(L):
            p = f"blocks.{l}."
            expect |= {p + "n1.weight", p + "attn.qkv.weight", p + "attn.proj.weight", p + "n2.weight",
                       p + "moe.router.weight", p + "moe.w_in", p + "moe.w_out"}
            if cfg.get("router_bias", False):
                expect.add(p + "moe.router.bias")
        got = set(sd.keys())
        assert got == expect, f"strict load failed: missing={sorted(expect-got)[:5]} unexpected={sorted(got-expect)[:5]}"
        self.w = {k: v.to(device) for k, v in sd.items()}
        for l in range(L):
            assert self.w[f"blocks.{l}.moe.w_in"].shape == (E, cfg["d_model"], 2 * cfg["d_expert"])
            assert self.w[f"blocks.{l}.moe.router.weight"].shape == (E, cfg["d_model"])

    @torch.no_grad()
    def forward(self, idx):
        """idx [B,T] -> logits [B,T,V] (bf16), topk experts [L,B,T,k] (int16, ordered by score)."""
        c, w = self.c, self.w
        B, T = idx.shape
        D, H, L, E, K = c["d_model"], c["n_heads"], c["n_layers"], c["n_experts"], c["top_k"]
        hd = D // H
        cos, sin = rope(T, hd, c.get("rope_theta", 10000.0), self.dev)
        x = F.embedding(idx, w["emb.weight"]).float()
        tops = []
        for l in range(L):
            p = f"blocks.{l}."
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hN = rms(x, w[p + "n1.weight"], self.eps)
                q, k, v = F.linear(hN, w[p + "attn.qkv.weight"]).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
                q = apply_rope(q.float(), cos, sin).to(v.dtype)
                k = apply_rope(k.float(), cos, sin).to(v.dtype)
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + F.linear(a.transpose(1, 2).reshape(B, T, D), w[p + "attn.proj.weight"]).float()
                hN = rms(x, w[p + "n2.weight"], self.eps).reshape(B * T, D)
            # ---- router: fp32, standard top-k ----
            rb = w.get(p + "moe.router.bias")
            logits = F.linear(hN.float(), w[p + "moe.router.weight"].float(), None if rb is None else rb.float())
            topv, topi = logits.topk(K, dim=-1)
            gates = torch.softmax(topv, dim=-1)
            tops.append(topi.view(B, T, K).to(torch.int16))
            # ---- dropless expert computation ----
            fe = topi.reshape(-1)
            order = torch.argsort(fe, stable=True)
            counts = torch.bincount(fe, minlength=E).tolist()
            tok = order // K
            xs = hN[tok]
            out = torch.empty_like(xs)
            s = 0
            w_in, w_out = w[p + "moe.w_in"], w[p + "moe.w_out"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for e in range(E):
                    n = counts[e]
                    if n == 0:
                        continue
                    g, u = (xs[s:s + n] @ w_in[e].to(xs.dtype)).chunk(2, dim=-1)
                    out[s:s + n] = ((F.silu(g) * u) @ w_out[e].to(xs.dtype)).to(out.dtype)
                    s += n
            contrib = out * gates.reshape(-1)[order].to(out.dtype).unsqueeze(-1)
            y = torch.zeros(B * T, D, device=self.dev, dtype=torch.float32).index_add_(0, tok, contrib.float())
            x = x + y.view(B, T, D)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hN = rms(x, w["norm.weight"], self.eps)
            out = F.linear(hN, w["emb.weight"])
        return out, torch.stack(tops, 0)


# ----------------------------------------------------------------------------------------------
# LRU simulation
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def lru_stack_distance(topi):
    """topi [S,T,k] int (experts in score order) -> stack distance [S,T,k] int32 (BIG for cold misses).
    hit(slots) == (dist < slots)."""
    S, T, K = topi.shape
    E = int(topi.max().item()) + 1
    E = max(E, 1)
    big = 1 << 20
    ts = torch.full((S, E), -1, dtype=torch.int64, device=topi.device)
    out = torch.empty((S, T, K), dtype=torch.int32, device=topi.device)
    ar = torch.arange(S, device=topi.device)
    ti = topi.long()
    for t in range(T):
        e = ti[:, t, :]                                   # [S,K]
        tse = ts.gather(1, e)                             # [S,K]
        d = (ts.unsqueeze(1) > tse.unsqueeze(2)).sum(-1)  # [S,K]
        d = torch.where(tse < 0, torch.full_like(d, big), d)
        out[:, t, :] = d.to(torch.int32)
        for j in range(K):                                # top-1 becomes most recent
            ts[ar, e[:, j]] = t * K + (K - 1 - j)
    return out


def lru_reference(seq, slots):
    """Pure-python reference LRU with the documented semantics. seq: list of tuples (top-1 first)."""
    cache = OrderedDict()
    miss = 0
    for req in seq:
        for e in req:
            if e not in cache:
                miss += 1
        for e in reversed(req):
            if e in cache:
                cache.move_to_end(e)
            else:
                cache[e] = True
        while len(cache) > slots:
            cache.popitem(last=False)
    return miss


def selftest():
    rng = np.random.default_rng(0)
    E, K, T, S = 32, 2, 300, 40
    seqs = []
    for s in range(S):
        # mixture of random and sticky routing
        cur = list(rng.choice(E, K, replace=False))
        seq = []
        for t in range(T):
            if rng.random() < (0.2 if s % 2 else 0.9):
                cur = list(rng.choice(E, K, replace=False))
            if rng.random() < 0.3:
                cur = [cur[1], cur[0]]
            seq.append(tuple(int(c) for c in cur))
        seqs.append(seq)
    topi = torch.tensor(seqs, dtype=torch.int16, device="cuda")
    dist = lru_stack_distance(topi)
    for slots in (2, 3, 5, 6, 8, 11):
        vec = (dist >= slots).sum(dim=(1, 2)).cpu().numpy()
        ref = np.array([lru_reference(sq, slots) for sq in seqs])
        assert (vec == ref).all(), (slots, vec[:5], ref[:5])
    print("selftest LRU: vectorized == reference OrderedDict LRU for slots 2,3,5,6,8,11  OK")


# ----------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------
def slots_for(r, E, K):
    return max(K, int(math.floor(r * E + 0.5)))


@torch.no_grad()
def routing_metrics(tops, E, K, dom=None):
    """tops [L,N,T,K] int16 on GPU."""
    L, N, T, _ = tops.shape
    res = {"per_layer": {}}
    dist = lru_stack_distance(tops.reshape(L * N, T, K)).view(L, N, T, K)
    for r in CACHE_RATIOS:
        sl = slots_for(r, E, K)
        miss = (dist >= sl).float()
        pl = miss.mean(dim=(1, 2, 3)).cpu().tolist()
        res[f"miss@{int(r*100)}"] = float(np.mean(pl))
        res["per_layer"][f"miss@{int(r*100)}"] = pl
        res[f"slots@{int(r*100)}"] = sl
        if dom is not None:  # cross-domain: miss rate in the 64 tokens after a domain switch vs rest
            sw = torch.zeros(T, dtype=torch.bool, device=tops.device)
            d = dom[0]
            ch = (d[1:] != d[:-1]).nonzero().flatten() + 1
            for c in ch.tolist():
                sw[c:c + 64] = True
            res[f"miss@{int(r*100)}_after_switch64"] = float(miss[:, :, sw].mean())
            res[f"miss@{int(r*100)}_steady"] = float(miss[:, :, ~sw].mean())
    oh = torch.zeros((L, N, T, E), dtype=torch.bool, device=tops.device)
    oh.scatter_(3, tops.long(), True)                    # [L,N,T,E]: expert used by token
    seq_unique = oh.amax(dim=2).sum(-1).float().mean(1)   # [L]
    nw = T // WINDOW
    win_unique = oh[:, :, : nw * WINDOW].view(L, N, nw, WINDOW, E).amax(3).sum(-1).float().mean((1, 2))
    load = oh.sum(dim=(1, 2)).float()                     # [L,E] assignments
    share = load / load.sum(-1, keepdim=True)
    same = (oh[:, :, 1:] == oh[:, :, :-1]).all(-1).float()  # top-k set identical to previous token
    res["per_layer"]["unique_global"] = (load > 0).sum(-1).cpu().tolist()
    res["per_layer"]["unique_per_seq"] = seq_unique.cpu().tolist()
    res["per_layer"][f"unique_per_{WINDOW}win"] = win_unique.cpu().tolist()
    res["per_layer"]["switch_rate"] = (1 - same.mean((1, 2))).cpu().tolist()
    res["unique_per_seq"] = float(seq_unique.mean()); res[f"unique_per_{WINDOW}win"] = float(win_unique.mean())
    res["switch_rate"] = float(1 - same.mean())
    res["_load"] = load.cpu()
    del oh, dist
    return res


@torch.no_grad()
def eval_domain(model, data, bs, dom=None):
    N = data.shape[0]
    nll_sum, cnt = 0.0, 0
    tops = []
    seg_nll = {0: [0.0, 0], 1: [0.0, 0]}
    for i in range(0, N, bs):
        x = torch.from_numpy(data[i:i + bs]).long().to(model.dev)
        logits, top = model.forward(x[:, :-1])
        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
        nll_sum += float(nll.sum()); cnt += nll.numel()
        if dom is not None:
            dm = torch.from_numpy(dom[i:i + bs, 1:]).to(model.dev).reshape(-1)
            for d in (0, 1):
                seg_nll[d][0] += float(nll[dm == d].sum()); seg_nll[d][1] += int((dm == d).sum())
        tops.append(top)
        del logits, nll
    tops = torch.cat(tops, 1)  # [L,N,T,K]
    E, K = model.c["n_experts"], model.c["top_k"]
    res = routing_metrics(tops, E, K, None if dom is None else torch.from_numpy(dom[:, :-1]).to(model.dev))
    res["val_loss"] = nll_sum / cnt
    res["val_ppl"] = math.exp(res["val_loss"])
    res["n_tokens"] = cnt
    if dom is not None:
        res["prose_seg_ppl"] = math.exp(seg_nll[0][0] / seg_nll[0][1])
        res["code_seg_ppl"] = math.exp(seg_nll[1][0] / seg_nll[1][1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=False)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--expect_topk", type=int, default=2)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg, sd = ck["config"], ck["state_dict"]
    assert cfg["top_k"] == a.expect_topk, f"top_k={cfg['top_k']} != expected {a.expect_topk} (Top-k reduction forbidden)"
    model = FrozenMoE(cfg, sd, "cuda")
    E, K, L = cfg["n_experts"], cfg["top_k"], cfg["n_layers"]
    files = {n: os.path.join(DATA, n) for n in ("prose_eval.npy", "code_eval.npy", "cross_eval.npy", "cross_eval_dom.npy")}
    out = {"eval_frozen_sha256": sha256_file(os.path.abspath(__file__)),
           "data_sha256": {n: sha256_file(p) for n, p in files.items()},
           "ckpt": os.path.abspath(a.ckpt), "config": cfg,
           "n_params_total": int(sum(v.numel() for v in sd.values())),
           "n_params_active": int(sum(v.numel() for k_, v in sd.items() if "moe.w_" not in k_)
                                  + sum(v[:K].numel() for k_, v in sd.items() if "moe.w_" in k_)),
           "meta": ck.get("meta", {})}
    loads = []
    for name, f, df in (("prose", "prose_eval.npy", None), ("code", "code_eval.npy", None),
                        ("cross", "cross_eval.npy", "cross_eval_dom.npy")):
        data = np.load(files[f])
        dom = np.load(files[df]) if df else None
        r = eval_domain(model, data, a.bs, dom)
        loads.append(r.pop("_load"))
        out[name] = r
    load = sum(loads)                                       # [L,E] over all held-out data
    share = load / load.sum(-1, keepdim=True)
    dead = share < DEAD_FRAC / E
    out["dead_experts"] = int(dead.sum()); out["dead_expert_ratio"] = float(dead.float().mean())
    out["zero_load_experts"] = int((load == 0).sum())
    out["per_layer_dead"] = dead.sum(-1).tolist()
    out["load_share_min_over_uniform"] = float(share.min() * E)
    out["load_share_max_over_uniform"] = float(share.max() * E)
    out["load_entropy_norm"] = float((-(share * share.clamp_min(1e-12).log()).sum(-1) / math.log(E)).mean())
    for r in (20, 25):
        out[f"avg_miss@{r}"] = float(np.mean([out[d][f"miss@{r}"] for d in ("prose", "code", "cross")]))
    out["eval_seconds"] = time.time() - t0
    s = (f"[eval_frozen] prose ppl {out['prose']['val_ppl']:.3f} | code ppl {out['code']['val_ppl']:.3f} | "
         f"cross ppl {out['cross']['val_ppl']:.3f} | miss@15/20/25/35 cross "
         + "/".join(f"{out['cross'][f'miss@{r}']:.4f}" for r in (15, 20, 25, 35))
         + f" | prose@20/25 {out['prose']['miss@20']:.4f}/{out['prose']['miss@25']:.4f}"
         + f" | code@20/25 {out['code']['miss@20']:.4f}/{out['code']['miss@25']:.4f}"
         + f" | dead {out['dead_experts']}/{L*E} | uniq/seq {out['cross']['unique_per_seq']:.1f}"
         + f" | {out['eval_seconds']:.0f}s")
    print(s)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
