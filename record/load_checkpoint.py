#!/usr/bin/env python
"""
Minimal loader for the released checkpoints (baseline and FS-CIL), e.g. for real expert-offloading speed tests on an
8 GB GPU (RTX 4060 Ti).  Checkpoint format: torch.save({"config": dict, "state_dict": {...}, "meta": {...}}).

State-dict layout (standard MoE, identical for baseline and FS-CIL):
  emb.weight [V,D] (tied LM head) | norm.weight [D]
  blocks.{l}.n1.weight, blocks.{l}.attn.qkv.weight [3D,D], blocks.{l}.attn.proj.weight [D,D], blocks.{l}.n2.weight
  blocks.{l}.moe.router.weight [E,D]          (router: logits = W x in fp32, top-k=2, gates = softmax over the 2 logits)
  blocks.{l}.moe.w_in  [E, D, 2*H]  (expert e: gate|up projections, SwiGLU)      -> offload unit = (w_in[e], w_out[e])
  blocks.{l}.moe.w_out [E, H, D]

Usage:
  python load_checkpoint.py checkpoints_final/fs_cil_small_s0/model.pt          # quick PPL sanity check on held-out prose
  from load_checkpoint import load; model, cfg = load(path)                       # FrozenMoE (pure-torch reference forward)
  experts = expert_tensors(cfg, sd, layer, e)                                     # the two tensors to move per expert
"""
import os, sys, math
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_frozen as ev


def load(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ev.FrozenMoE(ck["config"], ck["state_dict"], device), ck["config"]


def expert_tensors(sd, layer, e):
    return sd[f"blocks.{layer}.moe.w_in"][e], sd[f"blocks.{layer}.moe.w_out"][e]


if __name__ == "__main__":
    import numpy as np
    import torch.nn.functional as F
    m, cfg = load(sys.argv[1])
    x = torch.from_numpy(np.load(os.path.join(HERE, "data", "prose_eval.npy"))[:8]).long().cuda()
    lo, tops = m.forward(x[:, :-1])
    nll = F.cross_entropy(lo.float().reshape(-1, lo.size(-1)), x[:, 1:].reshape(-1))
    per_expert_mb = 3 * cfg["d_model"] * cfg["d_expert"] * 2 / 2**20
    print(f"config: {cfg}\nprose PPL on 8 held-out sequences: {math.exp(nll.item()):.2f}")
    print(f"one expert = {per_expert_mb:.2f} MB in bf16; {cfg['n_experts']} experts x {cfg['n_layers']} layers")
