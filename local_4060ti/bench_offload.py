#!/usr/bin/env python
"""
Step 3B / 3C -- real expert-offloading speed on this GPU with the low-overhead engine (offload_engine.py).

For every checkpoint: the first N sequences x T tokens of the held-out cross-domain stream (default 4 x 512, the same
tokens offload_bench.py replays) are decoded token by token (teacher forced) under several engine variants:

  resident        all experts in VRAM (no offloading)                        -> compute floor of the engine
  zc   @20/25 %   GPU-driven LRU + zero-copy fetch, 1 CUDA graph per token     -> main low-overhead result (3B)
  dma  @20/25 %   host-driven LRU, 1 sync per layer, cudaMemcpyAsync fetch    -> typical host-driven engine
  zc/dma + delta  causal cache-biased routing (eval_policy.py semantics)      -> 3C
  replay_zc/dma   MoE-only trace replay (offload_bench.py scope, low overhead)

Every configuration is validated before it is timed:
  * LRU exactness: the engine's miss counter must equal eval_frozen.lru_stack_distance applied to the engine's own
    routing trace (same cache semantics as the frozen metric);
  * routing agreement and PPL vs. eval_frozen's reference forward (bf16 weights) on the same tokens (delta = 0).
Timing: CUDA work is enqueued back to back and the wall clock is taken after a device synchronisation, i.e. the
throughput of single-stream decoding; "sync latency" additionally synchronises after every token.
Writes local_4060ti/results/offload_engine_<date>_<time>.json, or --out. The transfer field is MiB_per_token; results
written before the field was renamed store the same value as MB_per_token.
"""
import argparse, json, math, os, platform, subprocess, sys, time
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn.functional as F
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from layout import CKPT, DATA, RERUN, RES
sys.path.insert(0, RERUN)
import eval_frozen as ev                       # read-only: reference forward, slots_for, lru_stack_distance
import eval_policy as EP                       # read-only: reference implementation of the cache-biased policy
from offload_engine import OffloadEngine, fetch_zc_k


def environment():
    q = "name,driver_version,pcie.link.gen.max,pcie.link.width.max,memory.total,clocks.max.sm,clocks.max.mem"
    try:
        smi = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception as e:
        smi = str(e)
    cpu = platform.processor()
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name; [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)"],
                             capture_output=True, text=True, timeout=30).stdout.split("\n")
        cpu, ram = out[0].strip(), out[1].strip() + " GB"
    except Exception:
        ram = "?"
    return {"gpu_smi": smi, "cpu": cpu, "ram": ram, "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__}


def gpu_state():
    q = "utilization.gpu,memory.used,pcie.link.gen.current,pcie.link.width.current,clocks.sm,temperature.gpu,power.draw"
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception as e:
        return str(e)


@torch.no_grad()
def pcie_bench(expert_bytes):
    """Effective host->device bandwidth: DMA (copy engine) vs zero-copy kernel loads, large and expert-sized."""
    res = {}
    n = 256 * 2**20
    h = torch.empty(n // 2, dtype=torch.bfloat16).pin_memory(); d = torch.empty_like(h, device="cuda")
    for _ in range(2):
        d.copy_(h, non_blocking=True)
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(5):
        t = time.perf_counter(); d.copy_(h, non_blocking=True); torch.cuda.synchronize(); best = min(best, time.perf_counter() - t)
    res["dma_h2d_256MiB_GBps"] = n / best / 1e9
    dh = torch.empty_like(h)
    best = 1e9
    for _ in range(5):
        t = time.perf_counter(); dh.copy_(d, non_blocking=True); torch.cuda.synchronize(); best = min(best, time.perf_counter() - t)
    res["dma_d2h_256MiB_GBps"] = n / best / 1e9
    he = torch.empty(expert_bytes // 2, dtype=torch.bfloat16).pin_memory(); de = torch.empty_like(he, device="cuda")
    for mode in ("sync", "async"):
        for _ in range(20):
            de.copy_(he, non_blocking=(mode == "async"))
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(300):
            de.copy_(he, non_blocking=(mode == "async"))
        torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 300
        res[f"dma_expert_{mode}_us"] = dt * 1e6
        res[f"dma_expert_{mode}_GBps"] = expert_bytes / dt / 1e9
    # zero-copy: the engine's fetch kernel copying 2 experts per launch from pinned host memory
    NE8 = expert_bytes // 8
    E = 32
    host = torch.randint(-2**62, 2**62, (E, NE8), dtype=torch.int64).pin_memory()
    cache = torch.zeros(8, NE8, dtype=torch.int64, device="cuda")
    fetch = torch.tensor([3, 17], dtype=torch.int32, device="cuda")
    use = torch.tensor([1, 5], dtype=torch.int32, device="cuda")
    zc = {}
    for blk in (128, 256, 512, 1024, 2048):
        for nw in (1, 2, 4, 8):
            grid = (2, triton.cdiv(NE8, blk))
            fetch_zc_k[grid](host, cache, fetch, use, 0, 0, NE8, BLOCK=blk, num_warps=nw)
            torch.cuda.synchronize()
            reps = 200
            t = time.perf_counter()
            for _ in range(reps):
                fetch_zc_k[grid](host, cache, fetch, use, 0, 0, NE8, BLOCK=blk, num_warps=nw)
            torch.cuda.synchronize(); dt = (time.perf_counter() - t) / reps
            zc[f"{blk}x{nw}"] = 2 * expert_bytes / dt / 1e9
    assert torch.equal(cache[1].cpu(), host[3]) and torch.equal(cache[5].cpu(), host[17])
    best = max(zc, key=zc.get)
    res["zerocopy_2experts_GBps_by_block_x_warps"] = zc
    res["zerocopy_best"] = {"config": best, "GBps": zc[best]}
    del h, d, dh, he, de, host, cache
    torch.cuda.empty_cache()
    return res, tuple(int(v) for v in best.split("x"))


@torch.no_grad()
def reference(ckpt, X, policies=()):
    """eval_frozen's forward (standard top-2) and eval_policy's forward_policy for every (slots, delta) in policies, on
    the same tokens, bf16 weights.  Returns (tops [L,N,T,2], nll per sequence, {(C, delta): (tops, nll_sum)})."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = {k: v.to(torch.bfloat16) for k, v in ck["state_dict"].items()}
    m = ev.FrozenMoE(ck["config"], sd, "cuda")
    x = torch.from_numpy(X).long().cuda()
    lo, tops = m.forward(x[:, :-1])
    nll = F.cross_entropy(lo.float().reshape(-1, lo.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1)
    out = (tops.cpu().numpy().astype(np.int32), nll.sum(1).cpu().numpy().astype(np.float64))
    del lo, tops, nll
    pol = {}
    for C, delta in policies:
        hid, ptops = EP.forward_policy(m, x[:, :-1], C, delta)
        pol[(C, delta)] = (ptops.cpu().numpy().astype(np.int32), EP.nll_sum(m, hid, x[:, 1:]))
        del hid, ptops
    del m, sd, ck
    torch.cuda.empty_cache()
    return out + (pol,)


def run_config(eng, X, mode, ratio, delta, ref_tops, ref_nll, repeats, label, pol_ref=None):
    N, T = X.shape[0], X.shape[1] - 1
    eng.configure(mode, ratio, delta, replay_trace=ref_tops if mode.startswith("replay") else None)
    # ---- validation pass (also warm-up)
    traces, nll = [], 0.0
    for n in range(N):
        _, _, s = eng.run_sequence(X[n], seq_idx=n)
        nll += s
        traces.append(eng.rec[:, :T].cpu().numpy().copy())
    misses = eng.misses()
    tr = ref_tops if mode.startswith("replay") else np.stack(traces, 1)   # [L, N, T, 2]
    r = {"model": label, "mode": mode, "ratio": ratio, "delta": delta, "slots": None if mode == "resident" else eng.C,
         "tokens": N * T}
    if mode != "resident":
        dist = ev.lru_stack_distance(torch.from_numpy(tr.reshape(-1, T, 2)).to(torch.int16).cuda())
        sim = int((dist >= eng.C).sum())
        r["misses_engine"], r["misses_lru_simulator"] = misses, sim
        r["lru_exact"] = misses == sim
        r["expert_loads_per_token"] = misses / (N * T)
        r["miss_rate"] = misses / (N * T * eng.L * 2)
        r["MiB_per_token"] = misses / (N * T) * eng.expert_bytes / 2**20
    if not mode.startswith("replay"):
        r["ppl_engine"] = math.exp(nll / (N * T))
        r["ppl_reference_eval_frozen_bf16"] = math.exp(ref_nll.sum() / (N * T))
        r["ppl_rel_diff_pct"] = 100 * (r["ppl_engine"] / r["ppl_reference_eval_frozen_bf16"] - 1)
        if delta == 0:
            a = np.sort(tr, -1); b = np.sort(ref_tops, -1)
            r["routing_top2_agreement_vs_reference"] = float((a == b).all(-1).mean())
        elif pol_ref is not None:                                  # cache-biased policy: vs eval_policy.forward_policy
            ptops, pnll = pol_ref
            a = np.sort(tr, -1); b = np.sort(ptops, -1)
            r["routing_top2_agreement_vs_eval_policy"] = float((a == b).all(-1).mean())
            r["ppl_eval_policy_reference"] = math.exp(pnll / (N * T))
            r["ppl_rel_diff_vs_eval_policy_pct"] = 100 * (r["ppl_engine"] / r["ppl_eval_policy_reference"] - 1)
            pd = ev.lru_stack_distance(torch.from_numpy(ptops.reshape(-1, T, 2)).to(torch.int16).cuda())
            r["misses_eval_policy_reference"] = int((pd >= eng.C).sum())
    # ---- timing
    per, seq0 = [], []
    for _ in range(repeats):
        tot = 0.0
        for n in range(N):
            dt, _, _ = eng.run_sequence(X[n], seq_idx=n)
            tot += dt
            if n == 0:
                seq0.append(1e3 * dt / T)
        per.append(1e3 * tot / (N * T))
    r["ms_per_token_runs"] = per
    r["ms_per_token"] = float(np.median(per))
    r["tok_per_s"] = 1e3 / r["ms_per_token"]
    r["ms_per_token_seq0_runs"] = seq0                          # sequence 0 alone, no per-token sync (same runs)
    if not mode.startswith("replay"):
        # streaming latency: synchronise after every token.  Compare with ms_per_token_seq0_nosync (same sequence);
        # the main run (offload_engine.json) stored a single sync run here and no sequence-0 time.
        se = []
        for _ in range(repeats):
            dt, _, _ = eng.run_sequence(X[0], sync_each_token=True, seq_idx=0)
            se.append(1e3 * dt / T)
        r["ms_per_token_sync_each_runs"] = se
        r["ms_per_token_sync_each"] = float(np.median(se))
        r["ms_per_token_seq0_nosync"] = float(np.median(seq0))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="baseline_350m_s0,fscil_350m_s0")
    ap.add_argument("--seqs", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--modes", default="resident,zc,dma,replay_zc,replay_dma")
    ap.add_argument("--ratios", default="0.20,0.25")
    ap.add_argument("--deltas", default="0,0.5")
    ap.add_argument("--fetch", default="auto", help="BLOCKxWARPS for the zero-copy fetch kernel, or auto")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    X = np.load(os.path.join(DATA, "cross_eval.npy"))[: a.seqs, : a.tokens + 1].astype(np.int64)
    out = {"env": environment(), "gpu_state_start": gpu_state(), "args": vars(a), "results": []}
    print(json.dumps(out["env"], indent=1), flush=True)
    first = os.path.join(CKPT, a.models.split(",")[0], "model.pt")
    ck = torch.load(first, map_location="cpu", weights_only=True)["config"]
    expert_bytes = 3 * ck["d_model"] * ck["d_expert"] * 2
    out["pcie"], best = pcie_bench(expert_bytes)
    if a.fetch != "auto":
        best = tuple(int(v) for v in a.fetch.split("x"))
    out["fetch_kernel_config"] = {"block": best[0], "warps": best[1]}
    print("PCIe:", json.dumps(out["pcie"], indent=1), flush=True)
    ratios = [float(r) for r in a.ratios.split(",")]
    deltas = [float(d) for d in a.deltas.split(",")]
    for name in a.models.split(","):
        ckpt = os.path.join(CKPT, name, "model.pt")
        E_, K_ = ck["n_experts"], ck["top_k"]
        pols = [(ev.slots_for(r, E_, K_), d) for r in ratios for d in deltas if d != 0]
        ref_tops, ref_nll, pol = reference(ckpt, X, pols)
        eng = OffloadEngine(ckpt, tmax=a.tokens, fetch_block=best[0], fetch_warps=best[1])
        cfgs = []
        for mode in a.modes.split(","):
            if mode == "resident":
                cfgs.append((mode, None, 0.0))
            elif mode in ("zc", "dma"):
                cfgs += [(mode, r, d) for d in deltas for r in ratios]
            else:
                cfgs += [(mode, r, 0.0) for r in ratios]
        for mode, r, d in cfgs:
            t0 = time.time()
            pr = pol.get((ev.slots_for(r, E_, K_), d)) if (r is not None and d != 0) else None
            res = run_config(eng, X, mode, r, d, ref_tops, ref_nll, a.repeats, name, pr)
            res["wall_s"] = time.time() - t0
            out["results"].append(res)
            print(f"{name:18s} {mode:10s} r={r} d={d}: {res['ms_per_token']:.3f} ms/tok "
                  f"(seq0 {res.get('ms_per_token_seq0_nosync', float('nan')):.3f}, seq0 sync {res.get('ms_per_token_sync_each', float('nan')):.3f})"
                  f" loads/tok {res.get('expert_loads_per_token', 0):.2f} MiB/tok {res.get('MiB_per_token', 0):.2f}"
                  f" lru_exact={res.get('lru_exact')} ppl {res.get('ppl_engine', float('nan')):.3f}"
                  f" (ref {res.get('ppl_reference_eval_frozen_bf16', float('nan')):.3f})"
                  f" agree {res.get('routing_top2_agreement_vs_reference', res.get('routing_top2_agreement_vs_eval_policy', float('nan'))):.4f}"
                  + (f" | policy ref ppl {res['ppl_eval_policy_reference']:.3f} misses {res['misses_eval_policy_reference']}"
                     if 'ppl_eval_policy_reference' in res else ""), flush=True)
        del eng
        torch.cuda.empty_cache()
    out["gpu_state_end"] = gpu_state()
    path = a.out or os.path.join(RES, time.strftime("offload_engine_%Y%m%d_%H%M%S.json"))   # never overwrite
    json.dump(out, open(path, "w", encoding="utf-8", newline="\n"), indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
