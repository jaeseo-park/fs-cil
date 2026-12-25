#!/usr/bin/env python
"""
Low-overhead expert-offloading decode engine for the released checkpoints (step 3B/3C of LOCAL_4060TI_BENCH.md).

Single-stream, token-by-token decoding of the full model (embedding, 12 x [RMSNorm, attention with KV cache, RMSNorm,
router, top-2 MoE], final norm, tied LM head) with the experts offloaded to pinned host RAM and a per-layer LRU cache of
C expert slots in VRAM -- the cache semantics of eval_frozen.lru_stack_distance (a token's two experts are looked up
before insertion, the top-1 expert becomes most recent, the least-recently-used *other* expert is evicted, the cache is
cold at the start of every sequence).  Inputs are teacher-forced from held-out text, so the routing is comparable with
the frozen metric; the work per token is that of real generation (the logits, the greedy arg-max and the NLL of the next
token are computed every step).

Fetch / control variants
  "zc"       GPU-driven: router, top-2, (optional cache bias), LRU bookkeeping and the fetch decision run in ONE Triton
             kernel per layer; a second kernel copies the missing experts straight from pinned host memory over PCIe
             (zero-copy loads through UVA).  No host synchronisation at all -> the whole token is one CUDA-graph replay.
  "dma"      host-driven: per layer the GPU segment up to the router is a CUDA graph, the two expert ids are copied to
             the host (1 sync per layer), a Python LRU decides, and missing experts are copied with cudaMemcpyAsync
             (copy engine, full DMA bandwidth) before the expert graph segment is launched.
  "resident" all experts stay in VRAM (no offloading) -- the compute floor of this engine.
Cache-biased policy (eval_policy.py semantics, causal): select top-2 on  z + delta * 1[e in cache]  but take the gates
from the original logits.  delta = 0 is standard routing.

MoE-only trace replay (same scope as offload_bench.py, for comparison): routing is read from a recorded trace, the
attention/dense part is skipped, the two experts are applied to a fixed activation.  Variants "zc" (GPU-driven, one
CUDA graph per token) and "dma" (host-scheduled cudaMemcpyAsync copies, no synchronisation).
"""
import math, os, sys, time
from collections import OrderedDict
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout import RERUN
sys.path.insert(0, RERUN)                      # eval_frozen (read-only), for the LRU reference


# ------------------------------------------------------------------------------------------------------------------
# Triton kernels
# ------------------------------------------------------------------------------------------------------------------
@triton.jit
def embed_k(emb_ptr, tok_ptr, pos_ptr, x_ptr, D, DP: tl.constexpr):
    o = tl.arange(0, DP)
    m = o < D
    tok = tl.load(tok_ptr + tl.load(pos_ptr)).to(tl.int64)
    tl.store(x_ptr + o, tl.load(emb_ptr + tok * D + o, mask=m, other=0.0).to(tl.float32), mask=m)


@triton.jit
def rmsnorm_k(x_ptr, w_ptr, ob_ptr, eps, D, DP: tl.constexpr):
    o = tl.arange(0, DP)
    m = o < D
    x = tl.load(x_ptr + o, mask=m, other=0.0)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    y = x * r * tl.load(w_ptr + o, mask=m, other=0.0)
    tl.store(ob_ptr + o, y.to(tl.bfloat16), mask=m)


@triton.jit
def add_rmsnorm_k(x_ptr, a_ptr, w_ptr, o32_ptr, ob_ptr, eps, D, DP: tl.constexpr):
    o = tl.arange(0, DP)
    m = o < D
    x = tl.load(x_ptr + o, mask=m, other=0.0) + tl.load(a_ptr + o, mask=m, other=0.0).to(tl.float32)
    tl.store(x_ptr + o, x, mask=m)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    y = x * r * tl.load(w_ptr + o, mask=m, other=0.0)
    tl.store(o32_ptr + o, y, mask=m)
    tl.store(ob_ptr + o, y.to(tl.bfloat16), mask=m)


@triton.jit
def rope_kv_k(qkv_ptr, cos_ptr, sin_ptr, pos_ptr, q_ptr, kc_ptr, vc_ptr, D, TMAX, HD: tl.constexpr):
    h = tl.program_id(0)
    pos = tl.load(pos_ptr)
    j = tl.arange(0, HD)
    half: tl.constexpr = HD // 2
    jr = tl.where(j < half, j + half, j - half)
    sg = tl.where(j < half, -1.0, 1.0)
    c = tl.load(cos_ptr + pos * HD + j)
    s = tl.load(sin_ptr + pos * HD + j)
    qb = qkv_ptr + h * HD
    q = tl.load(qb + j).to(tl.float32) * c + sg * tl.load(qb + jr).to(tl.float32) * s
    tl.store(q_ptr + h * HD + j, q.to(tl.bfloat16))
    kb = qkv_ptr + D + h * HD
    k = tl.load(kb + j).to(tl.float32) * c + sg * tl.load(kb + jr).to(tl.float32) * s
    dst = (h * TMAX + pos).to(tl.int64) * HD + j
    tl.store(kc_ptr + dst, k.to(tl.bfloat16))
    tl.store(vc_ptr + dst, tl.load(qkv_ptr + 2 * D + h * HD + j))


@triton.jit
def attn_decode_k(q_ptr, kc_ptr, vc_ptr, pos_ptr, o_ptr, TMAX, scale, HD: tl.constexpr, BT: tl.constexpr):
    h = tl.program_id(0)
    pos = tl.load(pos_ptr)
    d = tl.arange(0, HD)
    q = tl.load(q_ptr + h * HD + d).to(tl.float32) * scale
    m_i = tl.zeros([], tl.float32) - float("inf")
    l_i = tl.zeros([], tl.float32)
    acc = tl.zeros([HD], tl.float32)
    base = h.to(tl.int64) * TMAX * HD
    for t0 in range(0, pos + 1, BT):
        t = t0 + tl.arange(0, BT)
        ok = t <= pos
        kv_off = base + t[:, None].to(tl.int64) * HD + d[None, :]
        k = tl.load(kc_ptr + kv_off, mask=ok[:, None], other=0.0).to(tl.float32)
        sc = tl.where(ok, tl.sum(k * q[None, :], 1), -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 0))
        p = tl.exp(sc - m_new)
        alpha = tl.exp(m_i - m_new)
        v = tl.load(vc_ptr + kv_off, mask=ok[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        l_i = l_i * alpha + tl.sum(p, 0)
        m_i = m_new
    tl.store(o_ptr + h * HD + d, (acc / l_i).to(tl.bfloat16))


@triton.jit
def router_lru_k(h_ptr, wr_ptr, exp_slot_ptr, slot_exp_ptr, slot_time_ptr, t_ptr, cnt_ptr, rec_ptr, pos_ptr,
                 use_ptr, fetch_ptr, gate_ptr, delta, D, C,
                 E: tl.constexpr, CP: tl.constexpr, BD: tl.constexpr, MODE: tl.constexpr):
    """MODE 0: offload (LRU + fetch decision), 1: resident (slot == expert), 2: router only (host-driven LRU),
    3: replay (top-2 read from rec_ptr instead of computed; gates fixed 0.5/0.5)."""
    ee = tl.arange(0, E)
    pos = tl.load(pos_ptr)
    es = tl.load(exp_slot_ptr + ee)                              # slot of each expert, -1 if not cached
    if MODE == 3:
        e0 = tl.load(rec_ptr + pos * 2)
        e1 = tl.load(rec_ptr + pos * 2 + 1)
        g0 = 0.5
        g1 = 0.5
    else:
        z = tl.zeros([E], tl.float32)
        for d0 in range(0, D, BD):
            dd = d0 + tl.arange(0, BD)
            w = tl.load(wr_ptr + ee[:, None] * D + dd[None, :])
            z += tl.sum(w * tl.load(h_ptr + dd)[None, :], 1)
        sel = z + tl.where(es >= 0, delta, 0.0)                  # causal cache bias (delta = 0: standard routing)
        e0 = tl.argmax(sel, 0)
        e1 = tl.argmax(tl.where(ee == e0, -float("inf"), sel), 0)
        z0 = tl.sum(tl.where(ee == e0, z, 0.0), 0)
        z1 = tl.sum(tl.where(ee == e1, z, 0.0), 0)
        mz = tl.maximum(z0, z1)
        p0 = tl.exp(z0 - mz)
        p1 = tl.exp(z1 - mz)
        g0 = p0 / (p0 + p1)
        g1 = p1 / (p0 + p1)
        tl.store(rec_ptr + pos * 2, e0)
        tl.store(rec_ptr + pos * 2 + 1, e1)
    tl.store(gate_ptr, g0)
    tl.store(gate_ptr + 1, g1)
    if MODE == 1:
        tl.store(use_ptr, e0)
        tl.store(use_ptr + 1, e1)
    if MODE == 2:
        tl.store(fetch_ptr, e0)        # host reads the ids from here (use_ptr keeps valid slot indices)
        tl.store(fetch_ptr + 1, e1)
    if (MODE == 0) or (MODE == 3):
        s0 = tl.sum(tl.where(ee == e0, es, 0), 0)
        s1 = tl.sum(tl.where(ee == e1, es, 0), 0)
        t = tl.load(t_ptr)
        so = tl.arange(0, CP)
        valid = so < C
        stime = tl.load(slot_time_ptr + so, mask=valid, other=0)
        sexp = tl.load(slot_exp_ptr + so, mask=valid, other=-1)
        BIG: tl.constexpr = 1 << 30
        cand = tl.where(valid & (so != s0) & (so != s1), stime, BIG)
        v0 = tl.argmin(cand, 0)
        v1 = tl.argmin(tl.where(so == v0, BIG, cand), 0)
        miss0 = s0 < 0
        miss1 = s1 < 0
        slot0 = tl.where(miss0, v0, s0)
        slot1 = tl.where(miss1, tl.where(miss0, v1, v0), s1)
        old0 = tl.sum(tl.where(so == slot0, sexp, 0), 0)
        old1 = tl.sum(tl.where(so == slot1, sexp, 0), 0)
        if miss0:
            if old0 >= 0:
                tl.store(exp_slot_ptr + old0, -1)
            tl.store(exp_slot_ptr + e0, slot0)
            tl.store(slot_exp_ptr + slot0, e0)
        if miss1:
            if old1 >= 0:
                tl.store(exp_slot_ptr + old1, -1)
            tl.store(exp_slot_ptr + e1, slot1)
            tl.store(slot_exp_ptr + slot1, e1)
        tl.store(slot_time_ptr + slot1, 2 * t)          # top-2 expert: less recent
        tl.store(slot_time_ptr + slot0, 2 * t + 1)      # top-1 expert: most recent
        tl.store(use_ptr, slot0)
        tl.store(use_ptr + 1, slot1)
        tl.store(fetch_ptr, tl.where(miss0, e0, -1))
        tl.store(fetch_ptr + 1, tl.where(miss1, e1, -1))
        tl.store(cnt_ptr, tl.load(cnt_ptr) + miss0.to(tl.int32) + miss1.to(tl.int32))


@triton.jit
def fetch_zc_k(host_ptr, cache_ptr, fetch_ptr, use_ptr, host_off, cache_off, NE8, BLOCK: tl.constexpr):
    k = tl.program_id(0)
    j = tl.program_id(1)
    e = tl.load(fetch_ptr + k)
    if e >= 0:
        s = tl.load(use_ptr + k)
        offs = j * BLOCK + tl.arange(0, BLOCK)
        msk = offs < NE8
        v = tl.load(host_ptr + host_off + e.to(tl.int64) * NE8 + offs, mask=msk)
        tl.store(cache_ptr + cache_off + s.to(tl.int64) * NE8 + offs, v, mask=msk)


@triton.jit
def expert_up_k(x_ptr, cache_ptr, use_ptr, act_ptr, layer_off, NE, D, HE: tl.constexpr, BD: tl.constexpr, BH: tl.constexpr):
    k = tl.program_id(0)
    hb = tl.program_id(1)
    s = tl.load(use_ptr + k).to(tl.int64)
    base = cache_ptr + layer_off + s * NE                       # w_in [D, 2*HE] row-major
    hh = hb * BH + tl.arange(0, BH)
    ag = tl.zeros([BH], tl.float32)
    au = tl.zeros([BH], tl.float32)
    for d0 in range(0, D, BD):
        dd = d0 + tl.arange(0, BD)
        xv = tl.load(x_ptr + dd).to(tl.float32)
        row = base + dd[:, None].to(tl.int64) * (2 * HE)
        ag += tl.sum(xv[:, None] * tl.load(row + hh[None, :]).to(tl.float32), 0)
        au += tl.sum(xv[:, None] * tl.load(row + HE + hh[None, :]).to(tl.float32), 0)
    ag = ag.to(tl.bfloat16).to(tl.float32)
    au = au.to(tl.bfloat16).to(tl.float32)
    sg = (ag * tl.sigmoid(ag)).to(tl.bfloat16).to(tl.float32)
    tl.store(act_ptr + k * HE + hh, (sg * au).to(tl.bfloat16).to(tl.float32))


@triton.jit
def expert_down_k(act_ptr, gate_ptr, cache_ptr, use_ptr, y_ptr, layer_off, NE, WIN, D,
                  HE: tl.constexpr, BH: tl.constexpr, BDO: tl.constexpr, ACCUM: tl.constexpr):
    db = tl.program_id(0)
    dd = db * BDO + tl.arange(0, BDO)
    acc = tl.zeros([BDO], tl.float32)
    for k in tl.static_range(2):
        s = tl.load(use_ptr + k).to(tl.int64)
        g = tl.load(gate_ptr + k).to(tl.bfloat16).to(tl.float32)
        base = cache_ptr + layer_off + s * NE + WIN              # w_out [HE, D] row-major
        part = tl.zeros([BDO], tl.float32)
        for h0 in range(0, HE, BH):
            hh = h0 + tl.arange(0, BH)
            av = tl.load(act_ptr + k * HE + hh)
            w = tl.load(base + hh[:, None].to(tl.int64) * D + dd[None, :]).to(tl.float32)
            part += tl.sum(av[:, None] * w, 0)
        acc += (part.to(tl.bfloat16).to(tl.float32) * g).to(tl.bfloat16).to(tl.float32)
    if ACCUM:
        tl.store(y_ptr + dd, tl.load(y_ptr + dd) + acc)
    else:
        tl.store(y_ptr + dd, acc)


@triton.jit
def head_loss_k(logit_ptr, tok_ptr, pos_ptr, t_ptr, nll_ptr, arg_ptr, V, BV: tl.constexpr):
    pos = tl.load(pos_ptr)
    tgt = tl.load(tok_ptr + pos + 1)
    m = tl.zeros([], tl.float32) - float("inf")
    s = tl.zeros([], tl.float32)
    best = tl.zeros([], tl.float32) - float("inf")
    bi = tl.zeros([], tl.int32)
    for v0 in range(0, V, BV):
        vv = v0 + tl.arange(0, BV)
        x = tl.load(logit_ptr + vv, mask=vv < V, other=-float("inf")).to(tl.float32)
        bm = tl.max(x, 0)
        bidx = tl.argmax(x, 0) + v0
        upd = bm > best
        bi = tl.where(upd, bidx, bi)
        best = tl.maximum(best, bm)
        m_new = tl.maximum(m, bm)
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
        m = m_new
    lse = m + tl.log(s)
    zt = tl.load(logit_ptr + tgt).to(tl.float32)
    tl.store(nll_ptr, tl.load(nll_ptr) + (lse - zt))
    tl.store(arg_ptr + pos, bi)
    tl.store(pos_ptr, pos + 1)
    tl.store(t_ptr, tl.load(t_ptr) + 1)


@triton.jit
def bump_k(pos_ptr, t_ptr):
    tl.store(pos_ptr, tl.load(pos_ptr) + 1)
    tl.store(t_ptr, tl.load(t_ptr) + 1)


# ------------------------------------------------------------------------------------------------------------------
# Engine
# ------------------------------------------------------------------------------------------------------------------
def _pow2(n):
    return 1 << (int(n) - 1).bit_length()


class OffloadEngine:
    """Holds one model.  `configure(mode, ratio, delta)` (re)builds the cache and captures the CUDA graphs."""

    def __init__(self, ckpt_path, tmax=512, fetch_block=256, fetch_warps=1, device="cuda"):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        c = ck["config"]
        self.cfg = c
        self.L, self.E, self.K = c["n_layers"], c["n_experts"], c["top_k"]
        self.D, self.H, self.HE, self.V = c["d_model"], c["n_heads"], c["d_expert"], c["vocab_size"]
        self.hd = self.D // self.H
        self.eps = c.get("norm_eps", 1e-5)
        assert self.K == 2
        self.tmax, self.dev = tmax, device
        self.fetch_block, self.fetch_warps = fetch_block, fetch_warps
        sd = ck["state_dict"]
        bf, dv = torch.bfloat16, device
        L, E, D, HE = self.L, self.E, self.D, self.HE
        self.emb = sd["emb.weight"].to(bf).to(dv).contiguous()
        r32 = lambda t: t.to(bf).float().to(dv).contiguous()          # bf16 deployment: weights rounded to bf16
        self.norm_w = r32(sd["norm.weight"])
        self.n1 = [r32(sd[f"blocks.{l}.n1.weight"]) for l in range(L)]
        self.n2 = [r32(sd[f"blocks.{l}.n2.weight"]) for l in range(L)]
        self.wqkv = [sd[f"blocks.{l}.attn.qkv.weight"].to(bf).to(dv).contiguous() for l in range(L)]
        self.wproj = [sd[f"blocks.{l}.attn.proj.weight"].to(bf).to(dv).contiguous() for l in range(L)]
        assert f"blocks.0.moe.router.bias" not in sd
        self.wr = [r32(sd[f"blocks.{l}.moe.router.weight"]) for l in range(L)]
        self.WIN = D * 2 * HE
        self.NE = self.WIN + HE * D                                  # elements of one expert (w_in | w_out)
        assert (self.NE * 2) % 8 == 0
        self.NE8 = self.NE * 2 // 8
        self.expert_bytes = self.NE * 2
        hs = torch.empty(L, E, self.NE, dtype=bf)
        for l in range(L):
            hs[l, :, : self.WIN] = sd[f"blocks.{l}.moe.w_in"].to(bf).reshape(E, -1)
            hs[l, :, self.WIN:] = sd[f"blocks.{l}.moe.w_out"].to(bf).reshape(E, -1)
        self.hstore = hs.pin_memory()                                 # all experts, pinned host RAM
        self.hstore8 = self.hstore.view(torch.int64)
        del hs, sd, ck
        inv = 1.0 / (c.get("rope_theta", 10000.0) ** (torch.arange(0, self.hd, 2).float() / self.hd))
        fr = torch.outer(torch.arange(tmax + 1).float(), inv)
        emb_ = torch.cat([fr, fr], -1)
        self.cos, self.sin = emb_.cos().to(dv).contiguous(), emb_.sin().to(dv).contiguous()
        # static per-token buffers
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dv)
        self.tok = z(tmax + 2, dt=torch.int32)
        self.pos, self.t = z(1, dt=torch.int32), z(1, dt=torch.int32)
        self.x, self.h32 = z(D), z(D)
        self.hb, self.qb, self.ob = z(D, dt=bf), z(D, dt=bf), z(D, dt=bf)
        self.kc = [z(self.H, tmax + 1, self.hd, dt=bf) for _ in range(L)]
        self.vc = [z(self.H, tmax + 1, self.hd, dt=bf) for _ in range(L)]
        self.act = z(2, HE)
        self.gates_all, self.use_all, self.fetch_all = z(L, 2), z(L, 2, dt=torch.int32), z(L, 2, dt=torch.int32)
        self.gates = [self.gates_all[l] for l in range(L)]
        self.use = [self.use_all[l] for l in range(L)]
        self.fetch = [self.fetch_all[l] for l in range(L)]
        self.rec = z(L, tmax + 1, 2, dt=torch.int32)                  # routing trace of the current sequence
        self.cnt = z(L, dt=torch.int32)                                # misses per layer
        self.nll = z(1)
        self.argmax = z(tmax + 1, dt=torch.int32)
        self.x0 = torch.randn(D, device=dv).to(bf)                     # fixed activation for MoE-only replay
        self.y0 = z(D)
        self.DP = _pow2(D)
        self.mode = None
        self.graphs = []

    # ---------------- cache state ----------------
    def _alloc_cache(self, C):
        L, E = self.L, self.E
        self.C, self.CP = C, _pow2(max(C, 2))
        if self.mode == "resident":
            self.cache = self.hstore.to(self.dev)                     # [L, E, NE] all experts in VRAM
            self.cache_layer_elems = E * self.NE
        else:
            self.cache = torch.zeros(L, C, self.NE, dtype=torch.bfloat16, device=self.dev)
            self.cache_layer_elems = C * self.NE
        self.cache8 = self.cache.view(torch.int64)
        self.exp_slot = torch.full((L, E), -1, dtype=torch.int32, device=self.dev)
        self.slot_exp = torch.full((L, self.CP), -1, dtype=torch.int32, device=self.dev)
        self.slot_time = torch.full((L, self.CP), -1, dtype=torch.int32, device=self.dev)

    def reset_sequence(self, tokens):
        """tokens: 1-D int array of length T+1 (inputs + final target)."""
        T = len(tokens) - 1
        assert T <= self.tmax
        self.tok[: T + 1].copy_(torch.as_tensor(np.asarray(tokens, dtype=np.int32)))
        self.pos.zero_(); self.t.zero_(); self.nll.zero_()
        self.exp_slot.fill_(-1); self.slot_exp.fill_(-1); self.slot_time.fill_(-1)
        self.rec.zero_()
        if self.mode == "dma" or self.mode == "replay_dma":
            self.hcache = [OrderedDict() for _ in range(self.L)]    # host-side LRU: expert -> slot (last = MRU)
            self.hfree = [list(range(self.C)) for _ in range(self.L)]
            if getattr(self, "es_np", None) is not None:
                self.es_np.fill(-1)                                    # host copy of the cache membership (policy)
        return T

    # ---------------- graph segments ----------------
    def _attn_part(self, l):
        D, H, hd = self.D, self.H, self.hd
        rmsnorm_k[(1,)](self.x, self.n1[l], self.hb, self.eps, D, DP=self.DP)
        qkv = F.linear(self.hb.view(1, D), self.wqkv[l])
        self._qkv = qkv
        rope_kv_k[(H,)](qkv, self.cos, self.sin, self.pos, self.qb, self.kc[l], self.vc[l], D, self.tmax + 1, HD=hd)
        attn_decode_k[(H,)](self.qb, self.kc[l], self.vc[l], self.pos, self.ob, self.tmax + 1, 1.0 / math.sqrt(hd),
                            HD=hd, BT=64)
        a = F.linear(self.ob.view(1, D), self.wproj[l])
        add_rmsnorm_k[(1,)](self.x, a, self.n2[l], self.h32, self.hb, self.eps, D, DP=self.DP)

    def _router(self, l, mode_code):
        router_lru_k[(1,)](self.h32, self.wr[l], self.exp_slot[l], self.slot_exp[l], self.slot_time[l], self.t,
                           self.cnt[l:l + 1], self.rec[l], self.pos, self.use[l], self.fetch[l], self.gates[l],
                           float(self.delta), self.D, self.C, E=self.E, CP=self.CP, BD=128, MODE=mode_code,
                           num_warps=4)

    def _fetch_zc(self, l):
        grid = (2, triton.cdiv(self.NE8, self.fetch_block))
        fetch_zc_k[grid](self.hstore8, self.cache8, self.fetch[l], self.use[l], l * self.E * self.NE8,
                         l * self.C * self.NE8, self.NE8, BLOCK=self.fetch_block, num_warps=self.fetch_warps)

    def _experts(self, l, x_in, y_out, accum):
        HE, D = self.HE, self.D
        off = l * self.cache_layer_elems
        expert_up_k[(2, HE // 32)](x_in, self.cache, self.use[l], self.act, off, self.NE, D, HE=HE, BD=64, BH=32)
        expert_down_k[(D // 32,)](self.act, self.gates[l], self.cache, self.use[l], y_out, off, self.NE, self.WIN, D,
                                  HE=HE, BH=64, BDO=32, ACCUM=accum)

    def _head(self):
        rmsnorm_k[(1,)](self.x, self.norm_w, self.hb, self.eps, self.D, DP=self.DP)
        logits = F.linear(self.hb.view(1, self.D), self.emb)
        self._logits = logits
        head_loss_k[(1,)](logits, self.tok, self.pos, self.t, self.nll, self.argmax, self.V, BV=4096, num_warps=8)

    def _token_full(self, mode_code, zc):
        embed_k[(1,)](self.emb, self.tok, self.pos, self.x, self.D, DP=self.DP)
        for l in range(self.L):
            self._attn_part(l)
            self._router(l, mode_code)
            if zc:
                self._fetch_zc(l)
            self._experts(l, self.hb, self.x, True)
        self._head()

    def _token_replay(self):
        for l in range(self.L):
            self._router(l, 3)
            if self.mode == "replay_zc":
                self._fetch_zc(l)
            self._experts(l, self.x0, self.y0, False)
        bump_k[(1,)](self.pos, self.t)

    def _capture(self, fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()                                                       # warm-up: compiles Triton, inits cuBLAS
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g

    def configure(self, mode, ratio=None, delta=0.0, replay_trace=None):
        """mode: resident | zc | dma | replay_zc | replay_dma.  replay_trace: int array [L, N, T, 2] (replay modes)."""
        import eval_frozen as ev
        self.mode, self.delta, self.ratio = mode, float(delta), ratio
        C = self.E if mode == "resident" else ev.slots_for(ratio, self.E, self.K)
        self.graphs = []
        torch.cuda.empty_cache()
        self._alloc_cache(C)
        self.replay_trace = replay_trace
        dummy = np.zeros(self.tmax + 1, dtype=np.int32)
        self.reset_sequence(dummy)
        self.use_all.zero_()                                           # slot 0 is valid in every mode
        self.fetch_all.fill_(-1)
        if mode == "resident":
            self.g_token = self._capture(lambda: self._token_full(1, False))
        elif mode == "zc":
            self.g_token = self._capture(lambda: self._token_full(0, True))
        elif mode == "dma":
            self.g_embed = self._capture(lambda: embed_k[(1,)](self.emb, self.tok, self.pos, self.x, self.D, DP=self.DP))
            self.g_pre, self.g_post = [], []
            for l in range(self.L):
                self.g_pre.append(self._capture(lambda l=l: (self._attn_part(l), self._router(l, 2))))
                self.g_post.append(self._capture(lambda l=l: self._experts(l, self.hb, self.x, True)))
            self.g_head = self._capture(self._head)
            self.use_host = torch.zeros(self.L, 2, dtype=torch.int32).pin_memory()
            self.slot_host = torch.zeros(self.L, 2, dtype=torch.int32).pin_memory()
            self.es_host = torch.full((self.L, self.E), -1, dtype=torch.int32).pin_memory()   # cache membership (bias)
            self.es_np = self.es_host.numpy()                          # numpy view: cheap element updates
            self.ev = torch.cuda.Event()
            self.cache_flat = self.cache.view(self.L * C, self.NE)
            self.hstore_flat = self.hstore.view(self.L * self.E, self.NE)
        elif mode == "replay_zc":
            self.g_token = self._capture(self._token_replay)
        elif mode == "replay_dma":
            self.g_token = self._capture(lambda: (
                [self._experts(l, self.x0, self.y0, False) for l in range(self.L)], bump_k[(1,)](self.pos, self.t)))
            self.slot_host = torch.zeros(self.L, 2, dtype=torch.int32).pin_memory()
            self.slots_dev = torch.zeros(self.L, 2, dtype=torch.int32, device=self.dev)
            self.cache_flat = self.cache.view(self.L * C, self.NE)
            self.hstore_flat = self.hstore.view(self.L * self.E, self.NE)
        else:
            raise ValueError(mode)
        torch.cuda.synchronize()
        self.cnt.zero_()
        self.host_loads = 0

    # ---------------- host-side LRU (dma modes) ----------------
    def _host_lru(self, l, e0, e1):
        """Same semantics as the GPU kernel / eval_frozen. Returns (slot0, slot1, [(expert, slot) to load])."""
        cache, free = self.hcache[l], self.hfree[l]
        req = (e0, e1)
        slots, loads = [], []
        self._last_evicted = []
        for e in req:
            if e in cache:
                slots.append(cache[e])
            else:
                if free:
                    s = free.pop(0)
                else:
                    victim = next(v for v in cache if v not in req)     # least recently used non-requested expert
                    s = cache.pop(victim)
                    self._last_evicted.append(victim)
                cache[e] = s
                slots.append(s)
                loads.append((e, s))
        cache.move_to_end(e1)
        cache.move_to_end(e0)                                          # top-1 most recent
        return slots[0], slots[1], loads

    # ---------------- per-sequence runners ----------------
    def run_sequence(self, tokens, sync_each_token=False, seq_idx=0):
        """Decode one sequence (teacher forced). Returns (elapsed seconds incl. all GPU work, T, NLL sum)."""
        self._seq_idx = seq_idx
        T = self.reset_sequence(tokens)
        if self.mode == "replay_zc":
            self.rec.copy_(self._replay_rec())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if self.mode in ("resident", "zc", "replay_zc"):
            for _ in range(T):
                self.g_token.replay()
                if sync_each_token:
                    torch.cuda.synchronize()
        elif self.mode == "dma":
            for _ in range(T):
                self.g_embed.replay()
                for l in range(self.L):
                    self.g_pre[l].replay()
                    self.use_host[l].copy_(self.fetch[l], non_blocking=True)
                    self.ev.record()
                    self.ev.synchronize()                              # 1 GPU->CPU sync per layer
                    e0, e1 = int(self.use_host[l, 0]), int(self.use_host[l, 1])
                    s0, s1, loads = self._host_lru(l, e0, e1)
                    for e, s in loads:
                        self.cache_flat[l * self.C + s].copy_(self.hstore_flat[l * self.E + e], non_blocking=True)
                    self.host_loads += len(loads)
                    self.slot_host[l, 0], self.slot_host[l, 1] = s0, s1
                    self.use[l].copy_(self.slot_host[l], non_blocking=True)
                    if self.delta != 0.0 and loads:                    # cache-biased routing needs the cached set:
                        row = self.es_np[l]                            # update only what changed, upload only then
                        for v in self._last_evicted:
                            row[v] = -1
                        for e, s in loads:
                            row[e] = s
                        self.exp_slot[l].copy_(self.es_host[l], non_blocking=True)
                    self.g_post[l].replay()
                self.g_head.replay()
                if sync_each_token:
                    torch.cuda.synchronize()
        elif self.mode == "replay_dma":
            tr = self.replay_trace[:, self._seq_idx]                  # [L, T, 2]
            sched = []                                                 # precomputed: no sync while replaying
            for tt in range(T):
                loads_t, slots_t = [], np.zeros((self.L, 2), dtype=np.int32)
                for l in range(self.L):
                    s0, s1, loads = self._host_lru(l, int(tr[l, tt, 0]), int(tr[l, tt, 1]))
                    slots_t[l] = (s0, s1)
                    loads_t += [(l, e, s) for e, s in loads]
                sched.append((loads_t, slots_t))
            host_slots = torch.zeros(T, self.L, 2, dtype=torch.int32).pin_memory()
            for tt in range(T):
                host_slots[tt] = torch.from_numpy(sched[tt][1])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for tt in range(T):
                for l, e, s in sched[tt][0]:
                    self.cache_flat[l * self.C + s].copy_(self.hstore_flat[l * self.E + e], non_blocking=True)
                self.use_all.copy_(host_slots[tt], non_blocking=True)
                self.g_token.replay()
                self.host_loads += len(sched[tt][0])
        torch.cuda.synchronize()
        return time.perf_counter() - t0, T, float(self.nll)

    def _replay_rec(self):
        tr = self.replay_trace[:, self._seq_idx]                       # [L, T, 2]
        r = torch.zeros(self.L, self.tmax + 1, 2, dtype=torch.int32)
        r[:, : tr.shape[1]] = torch.as_tensor(tr.astype(np.int32))
        return r.to(self.dev)

    def misses(self):
        return int(self.cnt.sum()) if self.mode not in ("dma", "replay_dma") else self.host_loads
