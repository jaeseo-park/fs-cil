#!/usr/bin/env python
"""
Expert-offloading micro-benchmark (trace replay). For a checkpoint, the routing trace of held-out cross-stream sequences is
computed with the frozen evaluator (standard top-2). Then single-token decoding is *replayed* for the MoE part only: all
experts live in pinned CPU memory (bf16); each layer keeps an LRU cache of C expert slots on the GPU; for every token and
layer, the 2 routed experts are looked up, missing ones are copied host->device into the LRU victim slot (synchronous
copy, like a naive offloading engine without prefetch), and the expert FFNs are applied to a 1-token activation.
Attention / dense parts are identical for baseline and FS-CIL and are excluded. Reports ms/token for the MoE part.
Usage: python offload_bench.py --ckpt ckpt/NAME/model.pt --ratio 0.2 [--seqs 4 --tokens 512]
"""
import argparse, os, sys, time, json
from collections import OrderedDict
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_frozen as ev

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--ratio", type=float, default=0.2)
ap.add_argument("--seqs", type=int, default=4)
ap.add_argument("--tokens", type=int, default=512)
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
c = ck["config"]; L, E, K, D, H = c["n_layers"], c["n_experts"], c["top_k"], c["d_model"], c["d_expert"]
m = ev.FrozenMoE(c, ck["state_dict"], "cuda")
X = torch.from_numpy(np.load(os.path.join(HERE, "data", "cross_eval.npy"))[:a.seqs, :a.tokens]).long().cuda()
with torch.no_grad():
    _, tops = m.forward(X)                    # [L, N, T, K]
tops = tops.long().cpu().numpy()
del m; torch.cuda.empty_cache()
C = ev.slots_for(a.ratio, E, K)
sd = ck["state_dict"]
host_in = [sd[f"blocks.{l}.moe.w_in"].to(torch.bfloat16).pin_memory() for l in range(L)]    # [E, D, 2H]
host_out = [sd[f"blocks.{l}.moe.w_out"].to(torch.bfloat16).pin_memory() for l in range(L)]  # [E, H, D]
dev_in = torch.empty(L, C, D, 2 * H, dtype=torch.bfloat16, device="cuda")
dev_out = torch.empty(L, C, H, D, dtype=torch.bfloat16, device="cuda")
x = torch.randn(1, D, dtype=torch.bfloat16, device="cuda")


def run():
    loads = 0
    for n in range(tops.shape[1]):
        caches = [OrderedDict() for _ in range(L)]     # expert -> slot, LRU order (last = most recent)
        free = [list(range(C)) for _ in range(L)]
        for t in range(tops.shape[2]):
            for l in range(L):
                cache = caches[l]
                sel = tops[l, n, t]
                slots = []
                for e in sel:                           # lookup before insertion (same semantics as eval_frozen)
                    e = int(e)
                    if e in cache:
                        slots.append(cache[e])
                    else:
                        if free[l]:
                            s = free[l].pop()
                        else:
                            victim, s = next(iter(cache.items()))
                            if victim in sel.tolist():  # never evict an expert needed by this token
                                for v, sv in cache.items():
                                    if v not in sel.tolist():
                                        victim, s = v, sv
                                        break
                            del cache[victim]
                        dev_in[l, s].copy_(host_in[l][e], non_blocking=False)
                        dev_out[l, s].copy_(host_out[l][e], non_blocking=False)
                        cache[e] = s; slots.append(s); loads += 1
                for e in reversed([int(v) for v in sel]):  # top-1 ends most recent
                    cache.move_to_end(e)
                y = 0
                for s in slots:
                    g, u = (x @ dev_in[l, s]).chunk(2, -1)
                    y = y + (F.silu(g) * u) @ dev_out[l, s]
    torch.cuda.synchronize()
    return loads


run_small = tops.shape[1]
t0 = time.time(); loads = run(); dt = time.time() - t0
ntok = tops.shape[1] * tops.shape[2]
res = {"ckpt": a.ckpt, "ratio": a.ratio, "slots": C, "tokens": ntok, "expert_loads_per_token": loads / ntok,
       "ms_per_token_moe": 1e3 * dt / ntok, "MiB_per_token": loads / ntok * 3 * D * H * 2 / 2**20}
print(json.dumps(res))
