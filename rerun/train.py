#!/usr/bin/env python
# MoE training with pluggable router-locality objectives. Output: standard MoE checkpoint + frozen eval.
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import MoETransformer, MoEConfig, count_params
import losses as LS
from run_support import evaluate, interval_tps, sha256, verify_evaluator

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--size", default="small", choices=["small", "big"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data_seed", type=int, default=0)
ap.add_argument("--tokens", type=float, default=120e6)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--min_lr_frac", type=float, default=0.1)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--cf", type=float, default=4.0)
ap.add_argument("--lb", type=float, default=0.01)
ap.add_argument("--lb_scope", default="batch", choices=["batch", "seq", "none"])
ap.add_argument("--zloss", type=float, default=1e-3)
ap.add_argument("--lb_layer0", type=float, default=0.0)  # extra Switch-LB coefficient on layer 0 only
ap.add_argument("--floor_coef", type=float, default=0.0)
ap.add_argument("--floor_tau", type=float, default=0.3)
# locality objectives
ap.add_argument("--cache_coef", type=float, default=0.0)
ap.add_argument("--cache_C", type=str, default="6")          # comma list -> random per step
ap.add_argument("--cache_kind", default="hinge")
ap.add_argument("--cache_margin", type=float, default=0.5)
ap.add_argument("--cache_doc_reset", action="store_true")
ap.add_argument("--cache_free", type=int, default=0)
ap.add_argument("--cache_cap", type=float, default=0.0)
ap.add_argument("--cache2_coef", type=float, default=0.0)  # optional second-tier cache loss
ap.add_argument("--cache2_kind", default="hinge")
ap.add_argument("--cache2_free", type=int, default=0)
ap.add_argument("--cache2_margin", type=float, default=0.5)
ap.add_argument("--center", action="store_true")  # center per-expert logit gradients
ap.add_argument("--router_precision", choices=["legacy", "fp32"], default="legacy",
                help="legacy follows the original autocast path (bf16 router GEMM, as in every reported run). "
                     "fp32 computes the router GEMM in fp32 in the forward and backward pass (model._FP32Linear).")
ap.add_argument("--router_fp32", dest="router_precision", action="store_const", const="fp32",
                help="same as --router_precision fp32")
ap.add_argument("--loc_detach", action="store_true")  # locality loss trains only router weights (input detached)
ap.add_argument("--tv_coef", type=float, default=0.0)
ap.add_argument("--prev_coef", type=float, default=0.0)
ap.add_argument("--win_coef", type=float, default=0.0)
ap.add_argument("--win_W", type=int, default=128)
ap.add_argument("--win_m", type=int, default=6)
ap.add_argument("--win_kind", default="topm")
ap.add_argument("--loc_start", type=float, default=0.0)       # fraction of training where locality starts
ap.add_argument("--loc_ramp", type=float, default=0.0)        # ramp length (fraction)
ap.add_argument("--loc_end", type=float, default=1.0)         # fraction where locality stops
ap.add_argument("--layers", type=str, default="all")          # which layers get locality loss
ap.add_argument("--bias_balance", type=float, default=0.0)  # aux-loss-free balancing step size (router bias, no grad)
ap.add_argument("--bias_mode", default="sign", choices=["sign", "prop"])
ap.add_argument("--no_compile", action="store_true")
ap.add_argument("--no_eval", action="store_true")
ap.add_argument("--log_every", type=int, default=50)
ap.add_argument("--stat_every", type=int, default=250)
args = ap.parse_args()
if not args.name or args.name in (".", "..") or "/" in args.name or "\\" in args.name:
    ap.error("--name must be a single directory name")
if min(args.bs, args.accum, args.log_every, args.stat_every) <= 0:
    ap.error("batch, accumulation and logging intervals must be positive")
if not args.no_eval:
    verify_evaluator(HERE)

torch.manual_seed(args.seed); np.random.seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
run_dir = os.path.join(HERE, "runs", args.name)
ck_dir = os.path.join(HERE, "ckpt", args.name)
if os.path.exists(ck_dir) or os.path.exists(run_dir):
    ap.error("Run or checkpoint directory exists. Use a fresh --name.")


def log(s):
    print(s, flush=True); logf.write(s + "\n"); logf.flush()


# ---------------- data ----------------
# Use the actual experiment's data. The historical shared path could reuse a stale file.
train_path = Path(HERE) / "data" / "train.bin"
train_hash = sha256(train_path)
manifest = train_path.parent / "sha256.json"
if manifest.exists() and json.loads(manifest.read_text())["train.bin"] != train_hash:
    raise ValueError("train.bin differs from the data preparation manifest")
data = np.memmap(train_path, dtype=np.uint16, mode="r")
T = 1024
n_chunks = (len(data) - 1) // T
order = np.random.default_rng(args.data_seed).permutation(n_chunks)
tok_per_step = args.bs * T * args.accum
steps = int(args.tokens // tok_per_step)
if steps < 1 or steps * args.bs * args.accum > n_chunks:
    ap.error("Training budget must fit the prepared stream with at least one complete step")
os.makedirs(run_dir, exist_ok=False)
logf = open(os.path.join(run_dir, "train_log.txt"), "x", encoding="utf-8")
source_hashes = {p.name: sha256(p) for p in Path(HERE).glob("*.py")}


def get_batch(step, micro):
    base = (step * args.accum + micro) * args.bs
    idx = order[base: base + args.bs]
    x = np.stack([data[i * T: i * T + T + 1] for i in idx]).astype(np.int64)
    x = torch.from_numpy(x).pin_memory().to(dev, non_blocking=True)
    return x[:, :-1], x[:, 1:]


# ---------------- model ----------------
cfg = MoEConfig() if args.size == "small" else MoEConfig(d_model=768, n_layers=12, n_heads=12, d_expert=320)
if args.bias_balance > 0:
    cfg.router_bias = True
model = MoETransformer(cfg).to(dev)
for b in model.blocks:
    b.moe.cf = args.cf
    b.moe.return_det = args.loc_detach
    b.moe.force_fp32_router = args.router_precision == "fp32"
    if b.moe.router.bias is not None:
        b.moe.router.bias.requires_grad_(False)
ntot, nact = count_params(cfg)
decay, no_decay = [], []
for n, p in [(n, p) for n, p in model.named_parameters() if p.requires_grad]:
    (decay if p.dim() >= 2 and "emb" not in n else no_decay).append(p)
# embeddings (tied) get weight decay too in many setups; keep them in decay group for simplicity
decay_ids = set(id(p) for p in decay)
for n, p in [(n, p) for n, p in model.named_parameters() if p.requires_grad]:
    if "emb" in n:
        decay.append(p); no_decay = [q for q in no_decay if q is not p]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
fwd = model if args.no_compile else torch.compile(model)
E, K, L = cfg.n_experts, cfg.top_k, cfg.n_layers
cache_Cs = [int(c) for c in args.cache_C.split(",")]
layer_mask = None
if args.layers != "all":
    lo, hi = [int(v) for v in args.layers.split("-")]
    layer_mask = list(range(lo, hi + 1))


def lr_at(s):
    if s < args.warmup:
        return args.lr * (s + 1) / args.warmup
    pr = (s - args.warmup) / max(1, steps - args.warmup)
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * pr)))


def loc_w(s):
    fr = s / steps
    if fr < args.loc_start or fr >= args.loc_end:
        return 0.0
    if args.loc_ramp <= 0:
        return 1.0
    return min(1.0, (fr - args.loc_start) / args.loc_ramp)


log(f"== {args.name} | {json.dumps(vars(args))}")
log(f"training data sha256 {train_hash}, torch {torch.__version__}")
log(f"params total {ntot/1e6:.1f}M active {nact/1e6:.1f}M | steps {steps} tok/step {tok_per_step}")
rng = np.random.default_rng(args.seed + 999)
t_start = time.perf_counter()
t_last, last_tokens, tok_seen = t_start, 0, 0
last_step = -1  # "win N" in the log = steps since the previous log line (the first and final windows are shorter)
hist = []
for step in range(steps):
    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    w_loc = loc_w(step)
    agg = {}
    for micro in range(args.accum):
        x, y = get_batch(step, micro)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, rl, ti, drop = fwd(x, y)
        if step == 0 and micro == 0:
            outputs = rl if isinstance(rl, tuple) else (rl,)
            router_dtypes = [str(t.dtype) for t in outputs]
            log(f"router output before auxiliary cast {router_dtypes}, TF32 allowed {torch.backends.cuda.matmul.allow_tf32}")
            if args.router_precision == "fp32" and any(t.dtype != torch.float32 for t in outputs):
                raise RuntimeError("Unexpected router dtype in fp32 mode")
        if isinstance(rl, tuple):
            rl, rl_det = rl
            rl_det = rl_det.float()
        else:
            rl_det = None
        rl = rl.float()
        ti = ti.long()
        aux = {}
        if args.lb > 0 and args.lb_scope == "batch":
            aux["lb"] = args.lb * LS.switch_lb(rl, ti, E)
        elif args.lb > 0 and args.lb_scope == "seq":
            aux["lb"] = args.lb * LS.switch_lb_seq(rl, ti, E)
        if args.zloss > 0:
            aux["z"] = args.zloss * LS.z_loss(rl)
        if args.floor_coef > 0:
            aux["floor"] = args.floor_coef * LS.floor_loss(rl, ti, E, args.floor_tau)
        if args.lb_layer0 > 0:
            aux["lb0"] = args.lb_layer0 * LS.switch_lb(rl[:1], ti[:1], E)
        rsrc = rl if rl_det is None else rl_det
        rl_loc, ti_loc = (rsrc, ti) if layer_mask is None else (rsrc[layer_mask], ti[layer_mask])
        if w_loc > 0:
            if args.center:
                rl_loc = LS.center_grad(rl_loc)
            if args.cache_coef > 0:
                C = cache_Cs[rng.integers(len(cache_Cs))]
                ss = LS.doc_seg_start(x) if args.cache_doc_reset else None
                aux["cache"] = w_loc * args.cache_coef * LS.cache_loss(rl_loc, ti_loc, C, args.cache_kind, args.cache_margin, ss, args.cache_free, args.cache_cap)
                if args.cache2_coef > 0:
                    aux["cache2"] = w_loc * args.cache2_coef * LS.cache_loss(rl_loc, ti_loc, C, args.cache2_kind, args.cache2_margin, ss, args.cache2_free)
            if args.tv_coef > 0:
                aux["tv"] = w_loc * args.tv_coef * LS.tv_loss(rl_loc)
            if args.prev_coef > 0:
                aux["prev"] = w_loc * args.prev_coef * LS.prev_loss(rl_loc, ti_loc)
            if args.win_coef > 0:
                aux["win"] = w_loc * args.win_coef * LS.window_loss(rl_loc, args.win_W, args.win_m, args.win_kind)
        total = loss + sum(aux.values())
        (total / args.accum).backward()
        agg["loss"] = agg.get("loss", 0) + loss.detach() / args.accum
        agg["drop"] = agg.get("drop", 0) + drop.detach() / args.accum
        for k_, v in aux.items():
            agg[k_] = agg.get(k_, 0) + v.detach() / args.accum
    gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    if args.bias_balance > 0:
        with torch.no_grad():
            for l, b in enumerate(model.blocks):
                load = torch.bincount(ti[l].reshape(-1), minlength=E).float()
                load = load / load.sum()
                err = 1.0 / E - load
                upd = err.sign() if args.bias_mode == "sign" else err * E
                b.moe.router.bias.add_(args.bias_balance * upd)
    tok_seen += tok_per_step
    if step % args.log_every == 0 or step == steps - 1:
        torch.cuda.synchronize()
        now = time.perf_counter()
        # First and final intervals can each have fewer than log_every steps.
        tps = interval_tps(tok_seen, last_tokens, now - t_last)
        t_last, last_tokens, n_win, last_step = now, tok_seen, step - last_step, step
        msg = " ".join(f"{k_} {float(v):.4f}" for k_, v in agg.items())
        log(f"step {step}/{steps} lr {lr:.2e} wloc {w_loc:.2f} {msg} gn {float(gn):.2f} tok/s {tps/1e3:.0f}K win {n_win} el {now-t_start:.0f}s")
    if step % args.stat_every == 0 or step == steps - 1:
        st = LS.routing_stats(ti[:, :16], E)
        hist.append({"step": step, "loss": float(agg["loss"]), **st})
        extra = ""
        if args.bias_balance > 0:
            bs_ = torch.stack([b.moe.router.bias for b in model.blocks])
            extra = f" bias_range {float(bs_.min()):.2f}..{float(bs_.max()):.2f}"
        with torch.no_grad():
            ld = torch.stack([torch.bincount(ti[l].reshape(-1), minlength=E) for l in range(L)]).float()
            ld = ld / ld.sum(-1, keepdim=True) * E
        extra += f" load_min/max {float(ld.min()):.2f}/{float(ld.max()):.2f}"
        log(f"  [route] step {step} miss6 {st['miss6']:.3f} miss8 {st['miss8']:.3f} switch {st['switch']:.3f}{extra}")

train_time = time.perf_counter() - t_start
log(f"train done {train_time:.0f}s  ({tok_seen/train_time/1e3:.0f}K tok/s)")
os.makedirs(ck_dir, exist_ok=False)
ck_path = os.path.join(ck_dir, "model.pt")
torch.save({"config": cfg.to_dict(), "state_dict": model.export_state_dict(),
            "meta": {"args": vars(args), "train_time_s": train_time, "tokens": tok_seen, "steps": steps,
                     "route_hist": hist, "router_dtypes": router_dtypes,
                     "train_sha256": train_hash, "source_sha256": source_hashes}}, ck_path)
log(f"saved {ck_path}")
if not args.no_eval:
    out_json = os.path.join(run_dir, "eval.json")
    evaluate(HERE, ck_path, out_json, log)
