#!/usr/bin/env python
"""
Control for finding 9 of record/REPORT.md ("switch inertia": the first 16 code tokens after a prose->code switch cost +14 % PPL
for FS-CIL at 350 M).  In the synthetic cross stream every code segment is an arbitrary 341-token window of the held-out
code stream, i.e. it usually starts in the middle of a file.  The +14 % therefore mixes two things: (i) the domain switch
and (ii) a restart in the middle of an unrelated document.  This script keeps the *same* code segments at the *same*
position and changes only what precedes them.  prepare_data.py cuts the code segments of consecutive cross sequences as
consecutive 341-token windows of ONE EOS-joined code stream, so the code segment of sequence n-1 is exactly the
preceding text of the code segment of sequence n.  Conditions (same 511 code segments b = code segment of sequence n,
n = 1..511, starting at absolute position 342 except in C):

  A  prose -> code      original cross sequence: 341 prose tokens + EOS, then b                   -- as reported
  B  other code -> code 341 tokens of an unrelated code window (sequence n+256) + EOS, then b     -- restart, no switch
  C  cold               EOS, then b (no context; b starts at position 1)                          -- restart, no context
  D  true context       EOS + code segment of sequence n-1 (the preceding text of b), then b      -- no restart, no switch

A-D only use code that starts mid-file.  E-G use code that starts at a real file start (no cut), taken from
code_eval.npy, a contiguous window of the held-out code stream (documents disjoint from the cross stream's): every
file start with >= 341 tokens of preceding text and >= 128 tokens of file (the first 1024 such files), w = the file's
first tokens:

  E  prose -> file start  341 prose tokens + EOS (from cross_eval), then w                        -- clean domain switch
  F  cold file start      EOS, then w (w starts at position 1)                                    -- no context
  G  code -> file start   EOS + the 341 tokens before w in the stream (ending in its EOS), then w  -- as in the stream

For each condition: mean NLL of predicting the first 16 / next 48 / next 64 code tokens (b[0..15], b[16..63],
b[64..127]), for baseline and FS-CIL 350 M s0-s2, and the FS-CIL - baseline gap (as a PPL ratio).  Condition A
reproduces switch_cost.py.  Read-only use of eval_frozen (FrozenMoE forward, bf16 experts, fp32 router).
Writes local_4060ti/results/truncation_control.json, or the path given as the first argument.
"""
import json, math, os, sys, time
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from layout import CKPT, DATA, RERUN, RES
sys.path.insert(0, RERUN)
import eval_frozen as ev                       # read-only
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "truncation_control.json")

N, SEG, BS = 512, 341, 8
BINS = [(0, 16), (16, 64), (64, 128)]
X = np.load(os.path.join(DATA, "cross_eval.npy"))[:N].astype(np.int64)
DOM = np.load(os.path.join(DATA, "cross_eval_dom.npy"))[:N]
EOS = int(X[0, SEG])
assert (X[:, SEG] == EOS).all() and (X[:, 2 * SEG + 1] == EOS).all()
assert (DOM[:, SEG + 1: 2 * SEG + 1] == DOM[0, SEG + 1]).all() and DOM[0, SEG + 1] != DOM[0, 0], "code segment layout"
CODE = X[:, SEG + 1: 2 * SEG + 1]                         # [N, 341] code segments; CODE[n-1] precedes CODE[n] in the stream
IDX = np.arange(1, N)                                      # n = 1..511 (n = 0 has no preceding window)
OTHER = (IDX + N // 2) % N                                  # an unrelated window ~87 k code tokens away
L_NEED = 128 + 1                                           # code tokens needed for the bins
E1 = np.full((len(IDX), 1), EOS)

cond = {}
cond["A_prose_to_code"] = (np.concatenate([X[IDX, : SEG + 1], CODE[IDX, :L_NEED]], 1), SEG + 1)
cond["B_code_to_code"] = (np.concatenate([CODE[OTHER], E1, CODE[IDX, :L_NEED]], 1), SEG + 1)
cond["C_cold_start"] = (np.concatenate([E1, CODE[IDX, :L_NEED]], 1), 1)
cond["D_true_context"] = (np.concatenate([E1, CODE[IDX - 1], CODE[IDX, :L_NEED]], 1), SEG + 1)

# file starts: the code begins at the first token of a real file (no mid-file cut)
NF = 1024
XS = np.load(os.path.join(DATA, "code_eval.npy")).astype(np.int64).reshape(-1)   # contiguous held-out code stream
FILE_STARTS = [p for p in (np.flatnonzero(XS[:-1] == EOS) + 1).tolist()
               if p >= SEG and p + L_NEED <= len(XS) and not (XS[p:p + 128] == EOS).any()][:NF]
FSP = np.array(FILE_STARTS)
W = np.stack([XS[p:p + L_NEED] for p in FSP])
XALL = np.load(os.path.join(DATA, "cross_eval.npy")).astype(np.int64)
PROSE = XALL[np.arange(len(FSP)) % len(XALL), : SEG + 1]                # 341 prose tokens + EOS
assert (PROSE[:, SEG] == EOS).all() and (XS[FSP - 1] == EOS).all()
EF = np.full((len(FSP), 1), EOS)
cond["E_prose_to_filestart"] = (np.concatenate([PROSE, W], 1), SEG + 1)
cond["F_cold_filestart"] = (np.concatenate([EF, W], 1), 1)
cond["G_code_to_filestart"] = (np.concatenate([EF, np.stack([XS[p - SEG:p] for p in FSP]), W], 1), SEG + 1)


@torch.no_grad()
def bins_nll(m, seqs, start):
    """mean NLL of predicting code token b[j] (at absolute position start+j) for each bin."""
    acc = {b: [0.0, 0] for b in BINS}
    for i in range(0, len(seqs), BS):
        x = torch.from_numpy(seqs[i:i + BS]).cuda()
        lo, _ = m.forward(x[:, :-1])
        nll = F.cross_entropy(lo.float().reshape(-1, lo.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1)
        for (a, b) in BINS:                                  # target b[j] sits at position start+j -> predicted at index start+j-1
            v = nll[:, start + a - 1: start + b - 1]
            acc[(a, b)][0] += float(v.sum()); acc[(a, b)][1] += v.numel()
    return {f"{a}-{b}": acc[(a, b)][0] / acc[(a, b)][1] for (a, b) in BINS}


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    models = ["baseline_350m_s0", "baseline_350m_s1", "baseline_350m_s2", "fscil_350m_s0", "fscil_350m_s1", "fscil_350m_s2"]
    res = {"n_sequences": len(IDX), "n_filestarts": len(FSP), "bins": [f"{a}-{b}" for a, b in BINS],
           "n_per_condition": {c: int(len(s)) for c, (s, _) in cond.items()}, "per_model": {}}
    for name in models:
        t0 = time.time()
        ck = torch.load(os.path.join(CKPT, name, "model.pt"), map_location="cpu", weights_only=True)
        m = ev.FrozenMoE(ck["config"], ck["state_dict"], "cuda")
        res["per_model"][name] = {c: bins_nll(m, s, st) for c, (s, st) in cond.items()}
        print(name, json.dumps(res["per_model"][name]), f"{time.time()-t0:.0f}s", flush=True)
        del m, ck
        torch.cuda.empty_cache()
    summ = {}
    for c in cond:
        for b in res["bins"]:
            base = [res["per_model"][f"baseline_350m_s{s}"][c][b] for s in range(3)]
            fs = [res["per_model"][f"fscil_350m_s{s}"][c][b] for s in range(3)]
            summ[f"{c} {b}"] = {"baseline_nll": float(np.mean(base)), "fscil_nll": float(np.mean(fs)),
                               "fscil_vs_baseline_ppl_pct": 100 * (math.exp(np.mean(fs) - np.mean(base)) - 1),
                               "per_seed_pct": [100 * (math.exp(f - b_) - 1) for f, b_ in zip(fs, base)]}
    res["summary"] = summ
    for k, v in summ.items():
        print(f"{k:28s} baseline {v['baseline_nll']:.4f}  FS-CIL {v['fscil_nll']:.4f}  gap {v['fscil_vs_baseline_ppl_pct']:+.2f} %  "
              f"(seeds {', '.join(f'{x:+.1f}' for x in v['per_seed_pct'])})")
    json.dump(res, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
