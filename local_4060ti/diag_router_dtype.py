#!/usr/bin/env python
"""Step 2a -- is the TRAINING-time router really fp32?

rerun/model.py's legacy path -- the router of every reported run, the same computation as record/model.py -- computes
the router as  F.linear(x.float(), self.router.weight.float(), b)  and train.py calls the model inside
`with torch.autocast("cuda", dtype=torch.bfloat16)`.  Autocast casts the inputs of `linear` to bf16 *regardless* of the
.float() calls, so the GEMM may silently run in bf16.  This script measures what actually happens (eval_frozen.py is
neither modified nor used for the training-side checks; its router runs outside autocast).

  A. one real training step (train.py's loss recipe, FS-CIL loss, backward, AdamW step), eager, small config:
     - every aten op executed inside MoE.route is logged *below* the autocast layer (TorchDispatchMode), i.e. the dtypes
       the kernels really received;
     - dtype of the logits returned by the model (train.py's `rl` before .float()), fraction of values that are exactly
       bf16-representable, same for router.weight.grad.
  B. the same step under torch.compile (as train.py runs it), if available on this machine.
  C. the same with MoE.force_fp32_router = True (train.py --router_precision fp32, alias --router_fp32): _FP32Linear,
     fp32 in the forward and the backward pass.
  E. the same (eager and compiled) with the audit package's first fp32 option, copied verbatim below as
     route_autocast_off: autocast disabled around the router linear.  Its forward is fp32; under torch.compile its
     backward GEMMs are still autocast to bf16.
  D. consequence on the released 350M checkpoints: on the training-time hidden states of held-out cross-domain
     sequences, how often would the top-1 / top-2 choice differ between the bf16 router GEMM (as trained) and an fp32 /
     TF32 router (what eval_frozen.py measures)?
Writes local_4060ti/results/router_dtype_diag.json, or the path given as the first argument.
"""
import json, math, os, sys, time
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout import CKPT, DATA, RERUN, RES, ROOT
sys.path.insert(0, RERUN)
import model as M      # rerun/model.py: legacy router unless force_fp32_router is set on a MoE module
import losses as LS

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "router_dtype_diag.json")
dev = "cuda"


def tensors(x):
    return [t for t in tree_flatten(x)[0] if isinstance(t, torch.Tensor)]


class OpLog(TorchDispatchMode):
    """Logs aten ops (name, input dtypes, output dtypes) while .on is True."""
    def __init__(self):
        super().__init__()
        self.on = False
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if self.on:
            self.ops.append({"op": str(func), "in": [str(t.dtype).replace("torch.", "") for t in tensors((args, kwargs))],
                             "out": [str(t.dtype).replace("torch.", "") for t in tensors(out)]})
        return out


def bf16_repr_frac(t):
    t = t.detach().float()
    nz = t != 0
    if nz.sum() == 0:
        return float("nan")
    return float(((t.to(torch.bfloat16).float() == t) & nz).sum() / nz.sum())


def autocast_state():
    try:
        return bool(torch.is_autocast_enabled("cuda")), str(torch.get_autocast_dtype("cuda"))
    except TypeError:
        return bool(torch.is_autocast_enabled()), str(torch.get_autocast_gpu_dtype())


ROUTE_ORIG = M.MoE.route
TRACE = {"calls": [], "oplog": None, "route": ROUTE_ORIG}


def route_autocast_off(self, x):
    """The audit package's first fp32 option (its rerun/model.py before _FP32Linear replaced it), verbatim."""
    b = self.router.bias.float() if self.router.bias is not None else None
    with torch.autocast("cuda", enabled=False):
        return F.linear(x.float(), self.router.weight.float(), b)


def traced_route(self, x):
    ac, acd = autocast_state()
    ol = TRACE["oplog"]
    n0 = len(ol.ops) if ol else 0
    if ol:
        ol.on = True
    out = TRACE["route"](self, x)
    if ol:
        ol.on = False
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        b = self.router.bias.float() if self.router.bias is not None else None
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = F.linear(x.detach().float(), self.router.weight.float(), b)            # strict IEEE fp32
        torch.backends.cuda.matmul.allow_tf32 = prev
    o = out.detach().float()
    t_o = o.topk(2, -1).indices.sort(-1).values
    t_r = ref.topk(2, -1).indices.sort(-1).values
    TRACE["calls"].append({
        "x_dtype_in": str(x.dtype), "autocast_enabled": ac, "autocast_dtype": acd,
        "logits_dtype_out": str(out.dtype), "logits_bf16_representable_frac": bf16_repr_frac(out),
        "max_abs_diff_vs_strict_fp32": float((o - ref).abs().max()),
        "top1_mismatch_vs_strict_fp32": float((o.argmax(-1) != ref.argmax(-1)).float().mean()),
        "top2set_mismatch_vs_strict_fp32": float((t_o != t_r).any(-1).float().mean()),
        "aten_ops": ol.ops[n0:] if ol else None})
    return out


def one_step(compiled, variant, seed=0, bs=4):
    """One training step with train.py's objective (baseline aux losses + FS-CIL locality loss).
    variant: "legacy" (as trained), "fp32_function" (force_fp32_router, _FP32Linear) or "autocast_off"."""
    torch.manual_seed(seed)
    TRACE["route"] = route_autocast_off if variant == "autocast_off" else ROUTE_ORIG
    M.MoE.route = TRACE["route"] if compiled else traced_route
    cfg = M.MoEConfig()
    model = M.MoETransformer(cfg).to(dev)
    for b in model.blocks:
        b.moe.cf = 4.0
        b.moe.force_fp32_router = variant == "fp32_function"
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), fused=True)
    if compiled:
        torch._dynamo.reset()
    fwd = torch.compile(model) if compiled else model
    data = np.load(os.path.join(DATA, "prose_eval.npy"), mmap_mode="r")[:bs]
    xy = torch.from_numpy(np.ascontiguousarray(data)).long().to(dev)
    x, y = xy[:, :-1], xy[:, 1:]
    TRACE["calls"].clear()
    TRACE["oplog"] = None if compiled else OpLog()
    t0 = time.time()
    ctx = TRACE["oplog"] if TRACE["oplog"] is not None else torch.no_grad.__new__(torch.no_grad)  # placeholder
    if TRACE["oplog"] is not None:
        with TRACE["oplog"]:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, rl, ti, drop = fwd(x, y)
    else:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, rl, ti, drop = fwd(x, y)
    rl_dtype_returned = str(rl.dtype)
    rl_repr = bf16_repr_frac(rl)
    rl = rl.float(); ti = ti.long()
    E = cfg.n_experts
    aux = 0.01 * LS.switch_lb(rl, ti, E) + 1e-3 * LS.z_loss(rl) + 0.05 * LS.floor_loss(rl, ti, E, 0.3)
    rl_loc = LS.center_grad(rl[1:])
    aux = aux + 0.1 * LS.cache_loss(rl_loc, ti[1:], 6, "freemax", 0.5, None, 1, 0.0)
    (loss + aux).backward()
    g = model.blocks[3].moe.router.weight.grad
    res = {"compiled": compiled, "variant": variant, "router_fp32_flag": variant == "fp32_function", "loss": float(loss),
           "rl_dtype_returned_by_model": rl_dtype_returned, "rl_bf16_representable_frac": rl_repr,
           "router_weight_dtype": str(model.blocks[3].moe.router.weight.dtype),
           "router_grad_dtype": str(g.dtype), "router_grad_bf16_representable_frac": bf16_repr_frac(g),
           "seconds": time.time() - t0}
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if not compiled:
        c0 = TRACE["calls"][3]                     # layer 3 (any layer is identical in kind)
        res["route_call_layer3"] = {k: v for k, v in c0.items() if k != "aten_ops"}
        res["route_call_layer3"]["aten_ops"] = c0["aten_ops"]
        res["all_layers_logits_dtype"] = sorted(set(c["logits_dtype_out"] for c in TRACE["calls"]))
        res["all_layers_top2set_mismatch_vs_strict_fp32"] = [c["top2set_mismatch_vs_strict_fp32"] for c in TRACE["calls"]]
    M.MoE.route = ROUTE_ORIG
    TRACE["route"] = ROUTE_ORIG
    del model, opt, fwd
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def checkpoint_consequence(path, nseq=16):
    """Training-model forward (autocast bf16, dropless) on held-out cross sequences; at every layer compare the router as
    trained (bf16 GEMM) with TF32 and strict-fp32 routers on the *same* hidden states."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = M.MoEConfig(**ck["config"])
    model = M.MoETransformer(cfg).to(dev)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    for b in model.blocks:
        b.moe.cf = 0.0          # dropless, like evaluation (force_fp32_router stays False: the router as trained)
    stats = {k: [[] for _ in range(cfg.n_layers)] for k in ("top1_bf16_vs_fp32", "top2_bf16_vs_fp32", "top2_tf32_vs_fp32", "maxdiff")}
    tops = {"bf16": [[] for _ in range(cfg.n_layers)], "fp32": [[] for _ in range(cfg.n_layers)]}
    layer_of = {id(b.moe): l for l, b in enumerate(model.blocks)}

    def route_cmp(self, x):
        out = ROUTE_ORIG(self, x)                                         # as trained (autocast active)
        l = layer_of[id(self)]
        with torch.autocast("cuda", enabled=False):
            xf, wf = x.float(), self.router.weight.float()
            torch.backends.cuda.matmul.allow_tf32 = True
            tf = F.linear(xf, wf)
            torch.backends.cuda.matmul.allow_tf32 = False
            fp = F.linear(xf, wf)
        o = out.float()
        a1, f1 = o.argmax(-1), fp.argmax(-1)
        a2 = o.topk(2, -1).indices; f2 = fp.topk(2, -1).indices; t2 = tf.topk(2, -1).indices
        stats["top1_bf16_vs_fp32"][l].append(float((a1 != f1).float().mean()))
        stats["top2_bf16_vs_fp32"][l].append(float((a2.sort(-1).values != f2.sort(-1).values).any(-1).float().mean()))
        stats["top2_tf32_vs_fp32"][l].append(float((t2.sort(-1).values != f2.sort(-1).values).any(-1).float().mean()))
        stats["maxdiff"][l].append(float((o - fp).abs().max()))
        tops["bf16"][l].append(a2.reshape(x.shape[0], x.shape[1], 2).cpu())
        tops["fp32"][l].append(f2.reshape(x.shape[0], x.shape[1], 2).cpu())
        return out

    M.MoE.route = route_cmp
    X = np.load(os.path.join(DATA, "cross_eval.npy"))[:nseq]
    for i in range(0, nseq, 4):
        xb = torch.from_numpy(X[i:i + 4, :-1]).long().to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(xb)
    M.MoE.route = ROUTE_ORIG
    import eval_frozen as ev      # read-only import, only for its LRU simulator
    res = {"ckpt": os.path.relpath(path, ROOT).replace("\\", "/"), "n_tokens": int(nseq * 1024)}
    for k in ("top1_bf16_vs_fp32", "top2_bf16_vs_fp32", "top2_tf32_vs_fp32"):
        per_layer = [float(np.mean(v)) for v in stats[k]]
        res[k + "_per_layer"] = per_layer
        res[k + "_mean"] = float(np.mean(per_layer))
    res["max_abs_logit_diff_bf16_vs_fp32"] = float(max(max(v) for v in stats["maxdiff"]))
    for kind in ("bf16", "fp32"):
        t = torch.stack([torch.cat(tops[kind][l], 0) for l in range(cfg.n_layers)], 0)   # [L,N,T,2]
        Lh, N, T, K = t.shape
        dist = ev.lru_stack_distance(t.reshape(Lh * N, T, K).to(dev).to(torch.int16))
        for r in (0.20, 0.25):
            C = ev.slots_for(r, cfg.n_experts, K)
            res[f"miss@{int(r*100)}_{kind}_routing"] = float((dist >= C).float().mean())
    del model
    torch.cuda.empty_cache()
    return res


def main():
    torch.backends.cuda.matmul.allow_tf32 = True     # as in train.py
    torch.backends.cudnn.allow_tf32 = True
    out = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    print("A. eager, as trained ...", flush=True)
    out["A_eager_as_trained"] = one_step(compiled=False, variant="legacy")
    print(json.dumps({k: v for k, v in out["A_eager_as_trained"].items() if k != "route_call_layer3"}, indent=1))
    for op in out["A_eager_as_trained"]["route_call_layer3"]["aten_ops"]:
        print("   aten:", op)
    print("C. eager, force_fp32_router=True (_FP32Linear) ...", flush=True)
    out["C_eager_router_fp32"] = one_step(compiled=False, variant="fp32_function")
    for op in out["C_eager_router_fp32"]["route_call_layer3"]["aten_ops"]:
        print("   aten:", op)
    print(json.dumps({k: v for k, v in out["C_eager_router_fp32"].items() if k != "route_call_layer3"}, indent=1))
    print("E. eager, autocast disabled around the router (the audit package's first fp32 option) ...", flush=True)
    out["E_eager_autocast_off"] = one_step(compiled=False, variant="autocast_off")
    print(json.dumps({k: v for k, v in out["E_eager_autocast_off"].items() if k != "route_call_layer3"}, indent=1))
    for variant, key in (("legacy", "B_compiled_as_trained"), ("fp32_function", "B_compiled_router_fp32"),
                         ("autocast_off", "E_compiled_autocast_off")):
        print(f"B/E. torch.compile, {variant} ...", flush=True)
        try:
            out[key] = one_step(compiled=True, variant=variant)
            print(json.dumps(out[key], indent=1))
        except Exception as e:   # torch.compile may be unavailable on some Windows setups
            out[key] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
            print("   compile failed:", out[key]["error"])
    out["D_checkpoints"] = []
    for name in ("baseline_350m_s0", "fscil_350m_s0"):
        print(f"D. {name} ...", flush=True)
        r = checkpoint_consequence(os.path.join(CKPT, name, "model.pt"))
        print(json.dumps({k: v for k, v in r.items() if not k.endswith("per_layer")}, indent=1))
        out["D_checkpoints"].append(r)
    json.dump(out, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1)
    print("->", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
