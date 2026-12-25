# Training-side MoE Transformer (Pre-LN, RMSNorm, RoPE, SwiGLU experts, top-k softmax router).
# Inference semantics (what eval_frozen.py re-implements independently):
#   logits = W_r x (+ b_r) in fp32 ; topk on logits ; gates = softmax over the k selected logits.
# Training uses a static-capacity (compile friendly) dispatch with capacity factor `cf`; overflow is logged.
# Router precision during TRAINING (measured on an RTX 4060 Ti, torch 2.14; local_4060ti/diag_router_dtype.py):
#   legacy (force_fp32_router = False, every reported run): train.py runs the model under torch.autocast(bfloat16), and
#     autocast casts both operands of F.linear back to bf16 despite the .float() calls. The router GEMM runs in bf16 and
#     returns bf16 logits; its backward is bf16 too. Only evaluation (eval_frozen.py, router outside autocast) is fp32.
#   fp32 (force_fp32_router = True, train.py --router_precision fp32): _FP32Linear below computes the GEMM in fp32 in the
#     forward AND the backward pass. Wrapping F.linear in torch.autocast(enabled=False) alone is not enough: the forward
#     becomes fp32, but under torch.compile the backward GEMMs are still autocast to bf16 (measured: router weight
#     gradient 100 % bf16-representable). TF32 follows torch.backends.cuda.matmul.allow_tf32, as in eval_frozen.py.
import math
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F


class _FP32Linear(torch.autograd.Function):
    """y = x W^T (+ b) in fp32 in both passes, also inside a bf16 autocast region and under torch.compile."""

    @staticmethod
    def forward(ctx, x, w, b):
        ctx.save_for_backward(x, w)
        ctx.has_b = b is not None
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.float(), w.float(), None if b is None else b.float())

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gx = gw = gb = None
        with torch.autocast(device_type=g.device.type, enabled=False):
            g = g.float()
            if ctx.needs_input_grad[0]:
                gx = (g @ w.float()).to(x.dtype)
            g2 = g.reshape(-1, g.shape[-1])
            if ctx.needs_input_grad[1]:
                gw = (g2.t() @ x.float().reshape(-1, x.shape[-1])).to(w.dtype)
            if ctx.has_b and ctx.needs_input_grad[2]:
                gb = g2.sum(0)
        return gx, gw, gb


@dataclass
class MoEConfig:
    vocab_size: int = 50304
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_experts: int = 32
    top_k: int = 2
    d_expert: int = 256
    seq_len: int = 1024
    rope_theta: float = 10000.0
    router_bias: bool = False
    norm_eps: float = 1e-5

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_cache(T, hd, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(T, device=device).float()
    fr = torch.outer(t, inv)
    emb = torch.cat([fr, fr], -1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):  # x [B,H,T,hd]
    hd = x.shape[-1]
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    rot = torch.cat([-x2, x1], -1)
    return x * cos + rot * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h = cfg.n_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q = apply_rope(q, cos, sin).type_as(v)
        k = apply_rope(k, cos, sin).type_as(v)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.E, self.k, self.d, self.h = cfg.n_experts, cfg.top_k, cfg.d_model, cfg.d_expert
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=cfg.router_bias)
        self.w_in = nn.Parameter(torch.empty(self.E, self.d, 2 * self.h))   # fused gate|up
        self.w_out = nn.Parameter(torch.empty(self.E, self.h, self.d))
        self.cf = 2.0
        self.logit_bias = None  # optional training-time additive routing bias [B,T,E] (set externally)
        self.return_det = False  # also return router logits computed on a detached input (locality-loss path)
        self.force_fp32_router = False

    def route(self, x):
        if self.force_fp32_router:
            # FP32 in the forward and the backward pass (_FP32Linear), with the same TF32 policy as eval.
            # This is a separate training condition. It can change top-k decisions.
            return _FP32Linear.apply(x, self.router.weight, self.router.bias)
        # Legacy path. Inside train.py's bf16 autocast this GEMM runs in bf16 despite the .float() casts.
        b = self.router.bias.float() if self.router.bias is not None else None
        return F.linear(x.float(), self.router.weight.float(), b)

    def forward(self, x):
        B, T, D = x.shape
        N = B * T
        logits = self.route(x)                                         # [B,T,E]
        sel_logits = logits if self.logit_bias is None else logits + self.logit_bias
        topv, topi = sel_logits.topk(self.k, dim=-1)                   # [B,T,k]
        gl = logits.gather(-1, topi)                                   # gates from (unbiased) logits
        gates = torch.softmax(gl, dim=-1)                              # renormalised top-k softmax
        xf = x.reshape(N, D)
        # ---- static capacity dispatch (priority: all top-1 assignments, then top-2, ...) ----
        if self.cf > 0:
            cap = int(math.ceil(self.cf * N * self.k / self.E))
        else:  # dropless: capacity = max expert load (host sync), rounded up to multiple of 64
            cap = int(torch.bincount(topi.reshape(-1), minlength=self.E).max().item())
            cap = (cap + 63) // 64 * 64
        e_flat = topi.reshape(N, self.k).t().reshape(-1)               # [k*N]
        tok = torch.arange(N, device=x.device).repeat(self.k)          # [k*N]
        g_flat = gates.reshape(N, self.k).t().reshape(-1)
        oh = F.one_hot(e_flat, self.E).to(torch.int32)
        pos = (torch.cumsum(oh, 0) * oh).sum(-1) - 1                    # position within expert
        keep = pos < cap
        ND = 4096  # overflow assignments are spread over ND dummy rows (avoids atomic contention on one row)
        dummy = self.E * cap + torch.remainder(torch.arange(pos.numel(), device=x.device), ND)
        slot = torch.where(keep, e_flat * cap + pos, dummy)
        buf = x.new_zeros(self.E * cap + ND, D)
        buf.index_copy_(0, slot, xf[tok])
        hbuf = buf[: self.E * cap].view(self.E, cap, D)
        gu = torch.bmm(hbuf, self.w_in.to(x.dtype))
        g, u = gu.chunk(2, dim=-1)
        o = torch.bmm(F.silu(g) * u, self.w_out.to(x.dtype)).reshape(self.E * cap, D)
        o = torch.cat([o, o.new_zeros(ND, D)], 0)
        contrib = (o[slot] * (g_flat * keep).to(o.dtype).unsqueeze(-1)).to(x.dtype)
        y = x.new_zeros(N, D).index_add_(0, tok, contrib)
        drop = 1.0 - keep.float().mean()
        if self.return_det:
            ld = self.route(x.detach())
            return y.view(B, T, D), (logits, ld), topi, drop
        return y.view(B, T, D), logits, topi, drop


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.moe = MoE(cfg)

    def attn_part(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x, self.n2(x)

    def forward(self, x, cos, sin):
        x, h = self.attn_part(x, cos, sin)
        y, logits, topi, drop = self.moe(h)
        return x + y, logits, topi, drop


class MoETransformer(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = rope_cache(cfg.seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        std = 0.02
        so = std / math.sqrt(2 * self.cfg.n_layers)
        nn.init.normal_(self.emb.weight, std=std)
        for b in self.blocks:
            nn.init.normal_(b.attn.qkv.weight, std=std)
            nn.init.normal_(b.attn.proj.weight, std=so)
            nn.init.normal_(b.moe.router.weight, std=std)
            if b.moe.router.bias is not None:
                nn.init.zeros_(b.moe.router.bias)
            nn.init.normal_(b.moe.w_in, std=std)
            nn.init.normal_(b.moe.w_out, std=so)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.emb(idx)
        cos, sin = self.cos[:T].to(x.dtype), self.sin[:T].to(x.dtype)
        all_logits, all_topi, drops, all_det = [], [], [], []
        for b in self.blocks:
            x, lg, ti, dr = b(x, cos, sin)
            if isinstance(lg, tuple):
                lg, ld = lg
                all_det.append(ld)
            all_logits.append(lg); all_topi.append(ti); drops.append(dr)
        x = self.norm(x)
        logits = F.linear(x, self.emb.weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        if all_det:
            return loss, (torch.stack(all_logits, 0), torch.stack(all_det, 0)), torch.stack(all_topi, 0), torch.stack(drops).mean()
        return loss, torch.stack(all_logits, 0), torch.stack(all_topi, 0), torch.stack(drops).mean()

    def export_state_dict(self):
        """Standard MoE weights only (what eval_frozen.py loads, strict)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}


def count_params(cfg: MoEConfig):
    d, L, E, h, V = cfg.d_model, cfg.n_layers, cfg.n_experts, cfg.d_expert, cfg.vocab_size
    attn = 4 * d * d
    expert = 3 * d * h
    total = V * d + L * (attn + E * expert + E * d + 2 * d) + d
    active = V * d + L * (attn + cfg.top_k * expert + E * d + 2 * d) + d
    return total, active
