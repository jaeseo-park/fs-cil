# Router auxiliary losses (training-time only; inference stays standard top-k routing).
import torch
import torch.nn.functional as F


class CenterGrad(torch.autograd.Function):
    """Identity in the forward pass; in the backward pass the gradient is centred per (layer, expert) over all tokens of
    the micro-batch. The feature-weighted parameter gradient need not sum to zero.
    This is a stabilizer, not a guarantee about global routing frequency."""
    @staticmethod
    def forward(ctx, z):
        return z.view_as(z)

    @staticmethod
    def backward(ctx, g):
        L, E = g.shape[0], g.shape[-1]
        gm = g.reshape(L, -1, E).mean(1)
        return g - gm.view(L, *([1] * (g.dim() - 2)), E)


def center_grad(z):
    return CenterGrad.apply(z)


def switch_lb(logits, topi, E):
    """Standard Switch/GShard load-balancing loss per layer over all tokens of the micro-batch.
    logits [L,B,T,E] fp32, topi [L,B,T,k]. returns mean over layers of E * sum_e f_e P_e (=1 when uniform)."""
    L = logits.shape[0]
    P = torch.softmax(logits, -1).reshape(L, -1, E).mean(1)                 # [L,E] mean router prob
    f = F.one_hot(topi.reshape(L, -1), E).float().sum(1)                    # [L,E] assignments
    f = f / f.sum(-1, keepdim=True)
    return (E * (f * P).sum(-1)).mean()


def switch_lb_seq(logits, topi, E):
    """Sequence-scoped balance (each sequence balanced): anti-locality reference."""
    L, B, T, _ = logits.shape
    p = torch.softmax(logits, -1)
    P = p.mean(2)                                                            # [L,B,E]
    f = F.one_hot(topi, E).float().sum((2, 3))
    f = f / f.sum(-1, keepdim=True)
    return (E * (f * P).sum(-1)).mean()


def floor_loss(logits, topi, E, tau=0.3):
    """One-sided revival term: for every layer, experts whose assignment share in the batch is below tau/E get their mean
    router probability pushed up. Softmax couples the other experts indirectly."""
    L = logits.shape[0]
    P = torch.softmax(logits, -1).reshape(L, -1, E).mean(1)
    with torch.no_grad():
        f = F.one_hot(topi.reshape(L, -1), E).float().sum(1)
        f = f / f.sum(-1, keepdim=True)
        mask = (f < tau / E).float()
    return (mask * (tau / E - P)).sum(-1).mean()


def z_loss(logits):
    return torch.logsumexp(logits, -1).pow(2).mean()


@torch.no_grad()
def lru_cache_mask(topi, C, E, seg_start=None):
    """Exact LRU (C slots, cold start per sequence) cache membership BEFORE each token.
    topi [S,T,k] long -> in_cache [S,T,E] bool, full [S,T] bool (cache holds C experts), vals.
    seg_start [S,T] (optional): experts last used before seg_start are treated as not cached (episode reset)."""
    S, T, k = topi.shape
    dev = topi.device
    ts = (torch.arange(T, device=dev).view(1, T, 1) * k + (k - 1 - torch.arange(k, device=dev)).view(1, 1, k)).int()
    A = torch.full((S, T, E), -1, dtype=torch.int32, device=dev)
    A.scatter_(2, topi, ts.expand(S, T, k).contiguous())
    last = torch.cummax(A, dim=1).values
    prev = torch.cat([torch.full((S, 1, E), -1, dtype=torch.int32, device=dev), last[:, :-1]], 1)
    if seg_start is not None:
        prev = torch.where(prev >= (seg_start * k).int().unsqueeze(-1), prev, torch.full_like(prev, -1))
    vals, idx = prev.topk(C, dim=-1)
    m = torch.zeros((S, T, E), dtype=torch.bool, device=dev)
    m.scatter_(2, idx, vals >= 0)
    full = vals[..., -1] >= 0
    return m, full, vals


def doc_seg_start(x, eos=0):
    """x [B,T] input ids -> [B,T] index of the most recent EOS at or before t (0 if none)."""
    B, T = x.shape
    pos = torch.arange(T, device=x.device).view(1, T).expand(B, T)
    return torch.cummax(torch.where(x == eos, pos, torch.zeros_like(pos)), dim=1).values


def cache_loss(logits, topi, C, kind="hinge", margin=0.5, seg_start=None, n_free=0, cap=0.0):
    """Cache-in-the-loop loss: penalise routing outside the (exact, causal) LRU cache of the model's own past routing.
    logits [L,B,T,E] fp32 (grad), topi [L,B,T,k]. seg_start [B,T] optional document-episode reset."""
    L, B, T, E = logits.shape
    k = topi.shape[-1]
    z = logits.reshape(L * B, T, E)
    ss = None if seg_start is None else seg_start.unsqueeze(0).expand(L, B, T).reshape(L * B, T)
    m, _, vals = lru_cache_mask(topi.reshape(L * B, T, k), C, E, ss)
    full = vals[..., k - 1] >= 0          # at least k experts resident -> hinge is well defined
    valid = full.float()
    if kind == "hinge":
        zin = z.masked_fill(~m, float("-inf"))
        kth = zin.topk(k, -1).values[..., -1:]                               # k-th best cached logit
        viol = F.relu(z - kth + margin).masked_fill(m, 0.0)
        per = viol.sum(-1)
    elif kind == "hingemax":   # zero-miss condition: best uncached logit below k-th best cached logit (- margin)
        zin = z.masked_fill(~m, float("-inf"))
        kth = zin.topk(k, -1).values[..., -1]
        zout = z.masked_fill(m, float("-inf")).max(-1).values
        per = F.relu(zout - kth + margin)
    elif kind == "freemax":    # at most n_free misses per token: (n_free+1)-th best uncached < (k-n_free)-th best cached
        zin = z.masked_fill(~m, float("-inf"))
        cth = zin.topk(k - n_free, -1).values[..., -1]
        zout = z.masked_fill(m, float("-inf"))
        uth = zout.topk(n_free + 1, -1).values[..., -1]
        # A single current hit can still incur loss when its margin is too small.
        per = F.relu(uth - cth + margin)
        per = torch.where(torch.isfinite(per), per, torch.zeros_like(per))
        if cap > 0:   # truncated hinge: tokens that strongly prefer an uncached expert get no locality gradient
            per = per.clamp(max=cap)   # zero gradient beyond the cap
    elif kind == "mass":
        p = torch.softmax(z, -1)
        per = 1.0 - (p * m).sum(-1)
    elif kind == "logmass":
        p = torch.softmax(z, -1)
        per = -torch.log((p * m).sum(-1).clamp_min(1e-6))
    else:
        raise ValueError(kind)
    per = torch.where(full, per, torch.zeros_like(per))
    return per.sum() / valid.sum().clamp_min(1.0)


def tv_loss(logits):
    p = torch.softmax(logits, -1)
    return 0.5 * (p[:, :, 1:] - p[:, :, :-1]).abs().sum(-1).mean()


def prev_loss(logits, topi):
    """-log mass on previous token's top-k set."""
    E = logits.shape[-1]
    p = torch.softmax(logits[:, :, 1:], -1)
    prev = torch.zeros_like(p, dtype=torch.bool).scatter_(-1, topi[:, :, :-1], True)
    return -torch.log((p * prev).sum(-1).clamp_min(1e-6)).mean()


def window_loss(logits, W=128, m=6, kind="topm"):
    """Working-set concentration per non-overlapping window of W tokens."""
    L, B, T, E = logits.shape
    p = torch.softmax(logits, -1)
    nw = T // W
    pw = p[:, :, : nw * W].reshape(L, B, nw, W, E).mean(3)                  # [L,B,nw,E]
    if kind == "topm":
        return (1.0 - pw.topk(m, -1).values.sum(-1)).mean()
    elif kind == "entropy":
        return -(pw * pw.clamp_min(1e-9).log()).sum(-1).mean()
    raise ValueError(kind)


@torch.no_grad()
def routing_stats(topi, E, C_list=(6, 8)):
    """quick train-time monitor: switch rate and LRU miss rate per C (avg over layers/batch)."""
    L, B, T, k = topi.shape
    S = L * B
    t2 = topi.reshape(S, T, k)
    out = {}
    for C in C_list:
        m, _, _ = lru_cache_mask(t2, C, E)
        hit = m.gather(2, t2)                                                # [S,T,k]
        out[f"miss{C}"] = 1.0 - hit.float().mean().item()
    oh = torch.zeros((S, T, E), dtype=torch.bool, device=topi.device).scatter_(2, t2, True)
    out["switch"] = 1.0 - (oh[:, 1:] == oh[:, :-1]).all(-1).float().mean().item()
    return out
