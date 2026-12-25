# Training sparse MoE LMs for expert-cache locality — FS-CIL (Free-Slot Cache-in-the-Loop routing loss)

_Generated 2026-12-25 00:57 UTC by `write_report.py` from `runs/*/eval.json` (frozen harness)._

## TL;DR

* **Method (FS-CIL):** a training-only routing loss that simulates the *exact* per-layer LRU expert cache inside the training forward pass and penalises tokens whose top-2 experts would **both** miss (one "free slot" per token), with a balance-neutral (gradient-centred) update and a one-sided load floor. Inference is an unmodified top-2 MoE.
* **Small scale (135 M / 41 M active, 5 seeds vs 5 baseline seeds):** cross-domain LRU miss **-50.6 % @20 %** and **-57.3 % @25 %** cache; PPL **+0.04 % prose / +0.38 % code** (mean); dead experts 0.
* **350 M scale (85 M active, 2x tokens, 3 seeds vs 3 baseline seeds):** miss **-51.7 % @20 %**, **-57.9 % @25 %**; PPL **+0.32 % prose / +0.91 % code** (mean); dead experts 0; ~+2 % step time.
* **Verdict:** the multi-seed means meet both success criteria at both scales. The locality gain is rock-solid (sd ~1 point), but the PPL change scatters by about ±1 % per run, and code is the binding domain. Individually, 3/5 small runs and 1/3 350 M runs satisfy every criterion against the baseline-seed mean; against the same-seed baseline it is 4/5 and 1/3 (§5.2, §9).

## 1. Problem and success criteria

On an 8 GB consumer GPU only a fraction of a sparse MoE's experts fit in fast memory; every token whose top-k experts are
not resident triggers a PCIe/NVMe expert load. A standard MoE router (Switch LB loss) has essentially **no temporal
locality**: at a 20 % per-layer LRU cache the baseline misses ~60 % of its expert accesses (uniformly random routing would
miss 81 %). Goal: change only *training* so that, with standard weights and standard top-k routing at inference,
(1) the per-layer LRU miss rate at 20 % and 25 % cache ratio drops by >= 30 % (relative), and (2) held-out PPL rises by
<= 1.0 % on prose **and** on code separately, without dead experts / densification, with top-k unchanged and no lookahead.

## 2. Frozen evaluation harness (unchanged since the first baseline evaluation)

**`sha256(eval_frozen.py)` = `02f9c2eff81c1aeeb1f6d2b7e7d57a4498974f9ccbb65bce2407b3260129f67d`**

* Recorded at 16:13Z (right after the first baseline evaluation) in `logs/eval_frozen.sha256`; file mode `0o444` (read-only), last modified 2026-12-24T15:55:00Z.
* Re-hashed when this report was generated (2026-12-25T00:57:39Z): `02f9c2eff81c1aeeb1f6d2b7e7d57a4498974f9ccbb65bce2407b3260129f67d` -> **identical**.
* Every one of the 48 evaluations in `runs/*/eval.json` stores the hash of the evaluator that produced it; distinct values found: ['02f9c2eff81c1aeeb1f6d2b7e7d57a4498974f9ccbb65bce2407b3260129f67d'] -> **all runs were scored by the frozen file**.

* `eval_frozen.py` re-implements standard MoE inference from the state dict alone (strict key check, dropless, top-k == 2
  asserted, fp32 router, bf16 experts) — no training code is imported, so training-side changes cannot leak into the
  evaluation.
* Held-out data: never-trained shards (FineWeb-Edu sample-10BT shard 013; codeparrot-clean file 054).
  prose 2048x1025 tokens, code 2048x1025, cross-domain 1024 sequences = prose(341) EOS code(341) EOS prose(341)
  built from documents disjoint from the prose/code sets. Data SHA-256s are stored in every eval.json.
* Cache simulation: per layer, per sequence (1024 tokens, online, cache empty at sequence start), exact LRU with
  C = max(k, round(r*E)) slots for r in {15, 20, 25, 35 %} (5/6/8/11 slots of 32); a token's k experts are looked up
  against the cache state *before* the token, then inserted (top-1 most recent). Implemented with stack distances and
  validated against a pure-Python `OrderedDict` LRU (`python eval_frozen.py --selftest`). The miss rate is averaged over
  layers and tokens; "cross" is the primary stream (domain switches inside the sequence), prose/code streams also reported.
* Other metrics: per-domain val loss / PPL; cross-stream PPL per segment; unique experts per sequence / per 128-token window;
  top-k-set switch rate; per-layer load share; **dead expert = load share < 10 % of uniform over all eval tokens**
  (stricter than "zero load").

## 3. Setup

* Hardware: 1x RTX PRO 6000 Blackwell (96 GB), bf16 autocast, `torch.compile` (MoE dispatch = static-capacity scatter + `bmm`,
  capacity factor 4.0 in training; evaluation is dropless).
* Data: GPT-NeoX-20B BPE; train stream 2.14 B tokens = FineWeb-Edu (prose, 70 %) + codeparrot-clean Python (30 %),
  document-shuffled; every run of a given scale sees exactly the same token sequence (same data order for baseline and method).
* Architecture (both scales): Pre-LN, RMSNorm, RoPE, SwiGLU experts, top-2 of 32 experts per layer, fp32 router,
  gates = softmax over the 2 selected logits, tied embeddings.

| scale | d_model / layers / heads / d_expert | total params | active params | tokens | steps x batch | lr |
|---|---|---|---|---|---|---|
| exploration ("small") | 512 / 8 / 8 / 256 | 134.9 M | 40.6 M | 120 M | 1831 x 64x1024 | 2e-3 |
| validation ("big") | 768 / 12 / 12 / 320 | 350.4 M | 85.0 M | 240 M | 3662 x 64x1024 | 1.5e-3 |

* Optimiser: AdamW (0.9, 0.95), wd 0.1, warmup, cosine to 10 %, grad-clip 1.0.
* **Baseline objective** (identical in every run): LM loss + 0.01 x Switch load-balancing loss + 1e-3 x router z-loss.
  The method only *adds* training-time terms; parameters, active parameters, top-k, tokens and data order are identical.

## 4. Method: FS-CIL

FS-CIL adds one locality term (plus two small stabilisers) to the baseline objective. For every routed layer l and
token t of a training sequence:

1. **Cache in the loop.** Compute the *exact* causal LRU cache state S_t (C slots) produced by the model's own top-2
   decisions on tokens < t of the same sequence — the same quantity the evaluation measures. It is computed in parallel
   (scatter last-use timestamps per expert -> `cummax` over time -> top-C by recency; verified to match the frozen
   evaluator's stack distances exactly). C is sampled per step from {6, 8} (20 % / 25 % of 32 experts).
2. **Free-slot hinge.** With router logits z, let c_1 = max_{e in S_t} z_e (best cached expert) and u_2 = the
   *second*-largest logit among uncached experts. Penalty p_t = relu(u_2 - c_1 + m), m = 0.5.
   p_t = 0 iff at least one of the token's top-2 experts is cache-resident with a margin: the token keeps **one
   unconstrained ("free") slot** for its strongest token-level preference, and the other slot is pulled into the
   recent working set. Loss = beta * mean(p), beta = 0.1, linearly ramped from 10 % to 30 % of training; applied to
   layers 1..L-1 (layer 0's router input is essentially the token embedding).
3. **CenterGrad (balance-neutral locality gradient).** The router logits pass through an identity whose backward pass
   subtracts, for every (layer, expert), the mean of the locality gradient over all tokens in the batch. The locality term
   can therefore only move an expert's logit mass *between tokens / sequences*; it cannot make an expert globally more or
   less popular. This removes the rich-get-richer feedback (cached -> chosen -> cached) that collapses experts under any
   history-consistency objective.
4. **Floor loss (one-sided).** 0.05 * sum_e 1[f_e < 0.3/E] * (0.3/E - mean_t P_e) per layer, where f_e is the expert's
   assignment share in the batch: only *under-used* experts are pushed up; nothing else is affected.

Inference is unchanged: plain top-2 over the trained router logits, standard weights, no cache-awareness, no lookahead.
Training overhead is a few element-wise ops on [L, B, T, E] tensors (+1–2 % step time).

## 5. Results

### 5.1 Headline (Pareto) table — training only, standard top-2 inference

Δ% = change of held-out PPL vs. the **mean of the baseline seeds of the same scale** (mean ± sd over seeds); miss reduction = relative reduction of the per-layer LRU miss rate on the cross-domain stream (prose->code->prose) at 20 % / 25 % cache; "passing" = prose and code Δ <= +1 %, both reductions >= 30 %, 0 dead experts.

**Main result**

| model / setting | seeds | prose PPL Δ% | code PPL Δ% | cross miss red. @20% | cross miss red. @25% | 3-stream avg red. @20 / @25 | dead experts (max) | train-step overhead | seeds passing all criteria |
|---|---|---|---|---|---|---|---|---|---|
| baseline (Switch LB 0.01 + z-loss) — small | 5 | -0.00 ± 0.58 | +0.00 ± 0.79 | 0.0 ± 0.9 | 0.0 ± 0.8 | -0.0 / -0.0 | 0 | (reference) | — |
| **FS-CIL (final) — small** | 5 | +0.04 ± 0.86 | +0.38 ± 1.03 | 50.6 ± 0.7 | 57.3 ± 0.9 | 52.4 / 59.7 | 0 | +1.8 % | 3/5 |
| FS-CIL + detached locality grad — small | 3 | +0.16 ± 0.59 | -0.19 ± 0.60 | 45.2 ± 0.6 | 51.4 ± 1.0 | 47.1 / 53.8 | 0 | +1.8 % | 3/3 |
| FS-CIL beta 0.05 — small | 3 | -0.18 ± 0.46 | +0.34 ± 0.34 | 41.5 ± 0.6 | 47.7 ± 0.8 | 43.2 / 50.0 | 0 | +1.7 % | 3/3 |
| FS-CIL beta 0.2 + detached — small | 2 | +0.56 ± 1.57 | +0.27 ± 1.85 | 49.9 ± 0.8 | 56.2 ± 1.3 | 51.6 / 58.6 | 0 | +1.8 % | 1/2 |
| baseline — big (350 M) | 3 | -0.00 ± 0.14 | +0.00 ± 0.23 | -0.0 ± 0.2 | 0.0 ± 0.2 | -0.0 / 0.0 | 0 | (reference) | — |
| **FS-CIL (final) — big (350 M)** | 3 | +0.32 ± 0.25 | +0.91 ± 0.62 | 51.7 ± 0.6 | 57.9 ± 0.8 | 53.5 / 60.2 | 0 | +2.1 % | 1/3 |
| FS-CIL beta 0.05 — big (350 M) | 1 | +0.23 | +0.84 | 43.7 | 49.4 | 45.6 / 51.9 | 0 | +2.1 % | 1/1 |
| ablation: baseline + floor only — small | 1 | -0.16 | +0.19 | -0.8 | -0.7 | -0.1 / 0.3 | 0 | +0.0 % | 0/1 |
| ablation: FS-CIL without CenterGrad — small | 1 | +0.88 | +0.09 | 43.7 | 46.1 | 44.0 / 46.6 | 6 | +1.5 % | 0/1 |
| late finding: full hinge (no free slot) + CenterGrad + floor, layers 1..L-1 — small | 3 | +0.87 ± 1.22 | +0.43 ± 1.31 | 62.3 ± 0.5 | 68.7 ± 0.5 | 63.8 / 70.7 | 0 | +1.7 % | 2/3 |
| control: baseline with 10x weaker LB (0.001) — small | 1 | +4.23 | +2.20 | 44.3 | 49.6 | 44.1 / 49.1 | 23 | -0.7 % | 0/1 |
| control: baseline with lr 3e-3 (instead of 2e-3) — small | 1 | +4.86 | +5.19 | 1.2 | 1.5 | 1.5 / 1.8 | 0 | -0.4 % | 0/1 |

### 5.2 Per-seed results (paired: same seed, same data order)

![per-run PPL](seeds_ppl.png)

**Small scale (135 M total / 41 M active, 120 M tokens)**

| seed | baseline prose / code PPL | FS-CIL prose / code PPL | paired Δ prose | paired Δ code | Δ vs baseline mean (prose / code) | cross miss@20 base -> FS | @25 base -> FS | dead |
|---|---|---|---|---|---|---|---|---|
| 0 | 59.10 / 8.355 | 58.73 / 8.272 | -0.63 % | -1.00 % | -1.23 / -1.03 % | 0.608 -> 0.290 | 0.520 -> 0.214 | 0 |
| 1 | 59.44 / 8.305 | 59.39 / 8.355 | -0.08 % | +0.60 % | -0.10 / -0.03 % | 0.598 -> 0.301 | 0.513 -> 0.224 | 0 |
| 2 | 59.14 / 8.282 | 60.00 / 8.480 | +1.45 % | +2.39 % | +0.91 / +1.47 % | 0.594 -> 0.300 | 0.509 -> 0.224 | 0 |
| 3 | 59.82 / 8.410 | 59.36 / 8.371 | -0.77 % | -0.46 % | -0.16 / +0.16 % | 0.598 -> 0.294 | 0.513 -> 0.217 | 0 |
| 4 | 59.78 / 8.435 | 59.92 / 8.468 | +0.22 % | +0.39 % | +0.78 / +1.32 % | 0.603 -> 0.298 | 0.517 -> 0.221 | 0 |

**Validation scale (350 M total / 85 M active, 240 M tokens)**

| seed | baseline prose / code PPL | FS-CIL prose / code PPL | paired Δ prose | paired Δ code | Δ vs baseline mean (prose / code) | cross miss@20 base -> FS | @25 base -> FS | dead |
|---|---|---|---|---|---|---|---|---|
| 0 | 41.50 / 6.200 | 41.55 / 6.197 | +0.13 % | -0.06 % | +0.05 / +0.21 % | 0.601 -> 0.290 | 0.518 -> 0.218 | 0 |
| 1 | 41.60 / 6.173 | 41.76 / 6.270 | +0.39 % | +1.57 % | +0.55 / +1.39 % | 0.603 -> 0.294 | 0.519 -> 0.221 | 0 |
| 2 | 41.50 / 6.178 | 41.69 / 6.254 | +0.45 % | +1.22 % | +0.38 / +1.13 % | 0.601 -> 0.287 | 0.517 -> 0.213 | 0 |

### 5.3 Absolute numbers

**Small scale**

| model | seeds | prose PPL | code PPL | cross PPL | cross miss@15 | cross miss@20 | cross miss@25 | cross miss@35 | avg miss@20 (3 streams) | avg miss@25 | dead experts | min load/uniform | uniq experts / 128 tok | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 5 | 59.46 ± 0.34 | 8.358 ± 0.066 | 35.86 ± 0.19 | 0.648 ± 0.006 | 0.600 ± 0.005 | 0.514 ± 0.004 | 0.404 ± 0.003 | 0.583 ± 0.007 | 0.497 ± 0.005 | 0 ± 0 | 0.20 ± 0.06 | 29.1 ± 0.1 | 455 ± 31 |
| FS-CIL | 5 | 59.48 ± 0.51 | 8.389 ± 0.086 | 36.00 ± 0.31 | 0.347 ± 0.004 | 0.297 ± 0.004 | 0.220 ± 0.004 | 0.144 ± 0.004 | 0.277 ± 0.004 | 0.200 ± 0.004 | 0 ± 0 | 0.29 ± 0.03 | 20.4 ± 0.2 | 439 ± 0 |

**Validation scale (350 M)**

| model | seeds | prose PPL | code PPL | cross PPL | cross miss@15 | cross miss@20 | cross miss@25 | cross miss@35 | avg miss@20 (3 streams) | avg miss@25 | dead experts | min load/uniform | uniq experts / 128 tok | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 3 | 41.53 ± 0.06 | 6.184 ± 0.014 | 25.84 ± 0.04 | 0.647 ± 0.001 | 0.601 ± 0.001 | 0.518 ± 0.001 | 0.410 ± 0.001 | 0.584 ± 0.001 | 0.499 ± 0.001 | 0 ± 0 | 0.16 ± 0.05 | 29.3 ± 0.0 | 1714 ± 46 |
| FS-CIL | 3 | 41.67 ± 0.10 | 6.240 ± 0.038 | 26.03 ± 0.04 | 0.338 ± 0.003 | 0.290 ± 0.003 | 0.218 ± 0.004 | 0.144 ± 0.004 | 0.271 ± 0.003 | 0.199 ± 0.004 | 0 ± 0 | 0.27 ± 0.01 | 20.7 ± 0.3 | 1697 ± 14 |

### 5.4 Where the locality comes from

**Per-layer cross-stream miss@20 % (mean over seeds)**

| model | per-layer miss (layer 0 … L-1) |
|---|---|
| small baseline (mean) | 0.65 0.72 0.68 0.65 0.59 0.56 0.53 0.42 |
| small FS-CIL (mean) | 0.65 0.30 0.23 0.22 0.22 0.26 0.25 0.26 |
| big baseline (mean) | 0.69 0.72 0.70 0.70 0.65 0.61 0.58 0.56 0.55 0.56 0.49 0.40 |
| big FS-CIL (mean) | 0.69 0.33 0.28 0.24 0.21 0.23 0.24 0.26 0.26 0.27 0.23 0.25 |

**Cache re-adaptation after a domain switch (cross stream; miss@20 in the 64 tokens after each prose<->code boundary vs. steady state)**

| model | after switch (64 tok) | steady | ratio |
|---|---|---|---|
| small baseline | 0.591 | 0.601 | 0.98 |
| small FS-CIL | 0.321 | 0.293 | 1.09 |
| big baseline | 0.593 | 0.603 | 0.98 |
| big FS-CIL | 0.308 | 0.288 | 1.07 |

**What it means for offloading (single-stream decoding, per-layer LRU at 20 % / 25 %):** expert loads per generated token = layers x 2 x miss rate; bytes = loads x expert size (bf16). PCIe time assumes ~12 GB/s effective host->GPU bandwidth (e.g. PCIe 4.0 x8 on an RTX 4060 Ti); it is a lower bound on the stall per token without prefetching.

| model | cache | expert loads / token | MB moved / token | PCIe stall / token (12 GB/s) | vs baseline |
|---|---|---|---|---|---|
| small baseline | 20 % | 9.6 | 7.2 | 0.60 ms | — |
| small baseline | 25 % | 8.2 | 6.2 | 0.51 ms | — |
| small FS-CIL | 20 % | 4.7 | 3.6 | 0.30 ms | 2.02x fewer |
| small FS-CIL | 25 % | 3.5 | 2.6 | 0.22 ms | 2.34x fewer |
| 350M baseline | 20 % | 14.4 | 20.3 | 1.69 ms | — |
| 350M baseline | 25 % | 12.4 | 17.5 | 1.46 ms | — |
| 350M FS-CIL | 20 % | 7.0 | 9.8 | 0.82 ms | 2.07x fewer |
| 350M FS-CIL | 25 % | 5.2 | 7.3 | 0.61 ms | 2.38x fewer |

**Measured expert streaming (offload_bench.py; trace replay of 4x512 held-out cross-stream tokens, 350 M models, all experts in pinned host memory, per-layer LRU of C slots on the GPU, synchronous host->device copies on a miss + the 2 expert FFNs per layer; attention/dense parts excluded; this machine = PCIe 5.0-class host link)**

| model | cache | expert loads / token | MB / token | MoE ms / token | speed-up |
|---|---|---|---|---|---|
| baseline (seeds 2) | 20 % | 14.5 | 20.4 | 2.03 | — |
| FS-CIL (seeds 2) | 20 % | 7.3 | 10.2 | 1.57 | 1.30x |
| baseline (seeds 2) | 25 % | 12.5 | 17.6 | 1.90 | — |
| FS-CIL (seeds 2) | 25 % | 5.5 | 7.7 | 1.44 | 1.32x |

On this machine the host link is fast (the marginal cost works out to ~22 GB/s), so ~1.1 ms/token of fixed per-token overhead (Python loop and kernel launches of this naive engine) dilutes the 2.0–2.3x byte reduction to a 1.3x MoE-time speed-up. On an RTX 4060 Ti (PCIe 4.0 x8, ~12 GB/s effective) the transfer share is ~2x larger. The speed-up should approach the byte ratio for an engine with low fixed overhead. This is an estimate; the released checkpoints allow the real measurement.

### 5.5 All small-scale runs (exploration Pareto table; vs. mean of the small baseline seeds)

Run names map to hypotheses in `experiment_log.md`. ![pareto](pareto_small.png)

**Exploration runs**

| run | prose PPL Δ% | code PPL Δ% | cross-domain miss reduction @20% / @25% (%) | avg-3-stream reduction @20/@25 (%) | dead experts | train-step overhead (steady-state tok/s) |
|---|---|---|---|---|---|---|
| base_s0 | -0.60 | -0.03 | -1.3 / -1.0 | -1.8 / -1.7 | 0 | +0% |
| base_s1 | -0.03 | -0.63 | 0.3 / 0.2 | 0.6 / 0.4 | 0 | +0% |
| base_s2 | -0.53 | -0.90 | 1.1 / 1.1 | 1.2 / 1.2 | 0 | +11% |
| base_s3 | +0.61 | +0.63 | 0.4 / 0.3 | 0.5 / 0.4 | 0 | -0% |
| base_s4 | +0.55 | +0.93 | -0.6 / -0.5 | -0.5 / -0.4 | 0 | -0% |
| base_fl | -0.16 | +0.19 | -0.8 / -0.7 | -0.1 / 0.3 | 0 | +0% |
| base_lr3e3 | +4.86 | +5.19 | 1.2 / 1.5 | 1.5 / 1.8 | 0 | -0% |
| base_lb001 | +4.23 | +2.20 | 44.3 / 49.6 | 44.1 / 49.1 | 23 | -1% |
| cil_h_b01 | +1.75 | +1.52 | 83.0 / 89.6 | 84.6 / 90.8 | 128 | +39% |
| cil_h_b003 | -0.21 | +1.28 | 64.4 / 74.3 | 67.3 / 76.7 | 98 | +1% |
| cil_h_b01_bb | +2.09 | +1.60 | 64.6 / 75.0 | 66.6 / 77.2 | 79 | +2% |
| cil_h_b01_c | +2.00 | +2.66 | 64.3 / 73.1 | 66.6 / 75.7 | 7 | +1% |
| cil_hmax_b03_c | +3.59 | +2.39 | 72.4 / 79.3 | 74.1 / 81.1 | 5 | +1% |
| cil_h_b01_cd | +1.68 | +1.83 | 55.5 / 64.3 | 57.1 / 66.1 | 3 | +1% |
| hinge_b01_fl | -0.28 | -0.55 | 61.8 / 68.2 | 63.6 / 70.3 | 0 | +2% |
| hinge_b01_fl_s1 | +0.75 | -0.08 | 62.5 / 68.9 | 64.3 / 71.0 | 0 | +1% |
| hinge_b01_fl_s2 | +2.15 | +1.93 | 62.7 / 69.2 | 63.7 / 70.7 | 0 | +2% |
| cil_free1_b03_c | +0.29 | +0.71 | 35.5 / 42.1 | 37.3 / 44.5 | 0 | +1% |
| f1_b03_doc | +0.68 | +1.45 | 37.7 / 44.7 | 39.3 / 46.8 | 0 | +1% |
| cil_free1_b1_c | -0.14 | +0.30 | 53.4 / 61.7 | 56.3 / 65.2 | 1 | +1% |
| f1_b1_L17 | +0.63 | +0.65 | 50.6 / 58.3 | 52.1 / 60.3 | 1 | +1% |
| f1_b1_L17_s1 | +0.33 | +0.67 | 51.3 / 59.3 | 53.0 / 61.5 | 1 | +1% |
| f1_b1_L17_lb0 | +1.67 | +3.12 | 50.0 / 56.7 | 51.6 / 58.7 | 1 | +1% |
| f1_b1_L17_cap1 | +0.16 | +0.53 | 48.3 / 55.7 | 50.4 / 58.1 | 1 | +1% |
| f1_b1_L17_cap1_fl | -0.64 | +0.16 | 48.9 / 55.6 | 50.6 / 57.7 | 0 | +2% |
| fs_all | +0.37 | +1.64 | 51.4 / 58.9 | 53.9 / 62.0 | 0 | +1% |
| f1_b1_L17_fl | -1.23 | -1.03 | 51.7 / 58.4 | 53.5 / 60.9 | 0 | +2% |
| fs_s1 | -0.10 | -0.03 | 49.9 / 56.5 | 51.7 / 58.9 | 0 | +2% |
| fs_s2 | +0.91 | +1.47 | 50.0 / 56.5 | 52.1 / 59.2 | 0 | +2% |
| fs_s3 | -0.16 | +0.16 | 51.0 / 57.9 | 52.8 / 60.2 | 0 | +2% |
| fs_s4 | +0.78 | +1.32 | 50.3 / 57.0 | 52.0 / 59.1 | 0 | +2% |
| fs_nocenter | +0.88 | +0.09 | 43.7 / 46.1 | 44.0 / 46.6 | 6 | +1% |
| fs_b05 | -0.56 | +0.73 | 40.9 / 46.9 | 42.8 / 49.4 | 0 | +2% |
| fs_b05_s1 | +0.33 | +0.15 | 41.9 / 48.5 | 43.7 / 50.7 | 0 | +2% |
| fs_b05_s2 | -0.30 | +0.15 | 41.6 / 47.7 | 43.2 / 49.8 | 0 | +1% |
| fs_det_s0 | -0.44 | -0.16 | 45.3 / 51.9 | 47.1 / 54.2 | 0 | +2% |
| fs_det_s1 | +0.73 | +0.39 | 44.5 / 50.2 | 46.5 / 52.7 | 0 | +2% |
| fs_det_s2 | +0.19 | -0.80 | 45.7 / 52.0 | 47.7 / 54.5 | 0 | +2% |
| fs_det_b2_s0 | +1.67 | +1.58 | 49.3 / 55.3 | 51.1 / 57.8 | 0 | +2% |
| fs_det_b2_s2 | -0.55 | -1.04 | 50.5 / 57.1 | 52.2 / 59.3 | 0 | +2% |
| fs_ls3_s2 | +1.17 | +0.57 | 41.0 / 46.8 | 43.0 / 49.3 | 0 | +2% |

## 6. Key findings

1. **Why a standard MoE has no cache locality.** The Switch-LB router is essentially a *token-id lookup*: its top-1 expert
   carries 2.3–4.3 bits of information about the current token and only 0.1–0.2 bits about the document. Consecutive
   tokens are different tokens, so the top-2 set changes for 97 % of tokens and a 20 % LRU cache misses ~60 % of accesses
   (random routing: 81 %). Locality must be *taught*; it does not emerge from the LM loss.
2. **Optimising the cache directly works for locality but breaks the model in two distinct ways.**
   (a) *Collapse:* a differentiable cache-in-the-loop hinge on both slots reaches -65 … -83 % misses but kills 98–128 of
   256 experts — a rich-get-richer loop (cached -> chosen -> cached) that acts through the **gradient** of the locality
   loss; neither the Switch LB loss nor aux-loss-free bias balancing (bias diverged to ±20–30) can stop it.
   **CenterGrad** (centre the locality gradient per expert over the batch) removes the mechanism (dead 128 -> 3–7) for free.
   (b) *Specialisation loss:* even without collapse, forcing **both** experts of every token into a recent working set
   costs +2 … +4 % PPL, because it destroys token-level specialisation (MI(token) 3.5 -> 1.6–2.1 bits); detaching the
   router input does not change the cost-per-locality ratio, so the cost is in the routing, not in the representations.
3. **The free slot was the key structural idea of the exploration.** Penalising only tokens whose top-2 experts would
   *both* miss (each token keeps one unconstrained, token-level choice) gives ~-50 % misses at ~1/3 of the cost per unit
   of locality of the full hinge *as it was tested then* (with layer 0 and without the floor; see 6b for the full hinge
   with the later scaffolding). It is a tolerance, not a dedicated uncached slot: after training both slots hit ~75 % of the time,
   double misses drop from ~40 % to ~4–5 % of tokens, and the second expert's gate stays at 0.28 (the model does not
   degenerate into top-1 + a "parking" expert).
4. **Expert hygiene matters.** Locality pressure starves a few experts into a borderline-dead state (7–10 % of uniform load,
   always in the first or last layer). Extra standard LB on the offending layer is very harmful (+2 / +3.5 %); a one-sided
   floor loss (push up only experts below 30 % of uniform) fixes it, and on its own (baseline + floor) changes neither
   PPL nor locality.
5. **Leave the first layer alone.** Layer 0's router sees (almost) only the token embedding; making it cache-local costs
   code +2.2 % and does not improve the average miss rate (other layers get worse).
6. **Locality is perfectly reproducible, PPL is noisy.** Across seeds the miss reduction varies by ~1 point, but the
   per-seed PPL change of the free-slot family scatters by ~0.9–1.0 % (sd), ~1.5x the baseline's own seed noise
   (0.58 % prose / 0.79 % code with 5 seeds at small scale; 0.13 / 0.23 % at 350 M). Because training is not
   bit-deterministic, a "bad seed" is not a reproducible property — single-seed "rescue" experiments are confounded with
   re-rolling (cycles 23–28); decisions must use multi-seed means.
7. **Scale.** The method transfers unchanged to 2.6x the parameters and 2x the tokens (same hyper-parameters, layers
   1..L-1) with the same ~-52 % / -58 % miss reduction (3 seeds, sd < 1 point). The PPL cost does not shrink with scale:
   at 350 M it is +0.3 % prose / +0.9 % code on average, so code sits at the edge of the budget. Halving the pressure
   (beta 0.05) does not help. At small scale (3 seeds) the mean cost is about the same (-0.2 % / +0.3 % vs +0.0 % / +0.4 %
   for beta 0.1, both against the 5-seed baseline mean) at ~9 points less locality. At 350 M it buys only ~0.15 / 0.3 points. The code cost and the run-to-run spread come with the
   context-partitioned routing regime itself, not with the coefficient; beta 0.1 dominates beta 0.05.
8. **Prose vs code.** Code is the binding domain for the free-slot family. For the final config code pays ~0.3 (small) to
   ~0.6 (350 M) points more than prose on average, while also gaining more locality: code miss -56 … -60 % vs prose -50 … -52 %). Once the expert pool is
   partitioned by context, code (30 % of tokens) gets only ~9 of 32 experts per layer. In the baseline it could use any
   expert token by token. Over all 28 free-slot runs code pays more than prose in 21 (median gap +0.36 points).
   The one exception is the *detached* (router-only) locality gradient: 4 of its 5 runs put the cost on prose. Its mean
   over 3 small beta-0.1 seeds is prose +0.16 % / code -0.19 % at -45 % miss. That is suggestive (n = 3, ~1 % run spread)
   and untested at 350 M, where code is binding. It is the first follow-up to try. Prose was hurt most only by the
   strongest constraint (both slots cached, `hingemax`: prose +4.0 %, code +2.9 %); no prose collapse occurred in any
   free-slot run (worst single run +1.67 %).
9. **Part of the cost is a transient at domain switches.** Within the cross stream, FS-CIL's routing shows *inertia*
   right after a prose->code switch: the first ~16 code tokens cost +11 % (small) / +14 % (350 M, 3 seeds) PPL because the
   router keeps using the prose working set while the hidden state still carries prose context. The extra cost decays
   within 64–128 tokens to a steady-state code cost of ~+0.5 % (both scales). Code *segments embedded after prose* therefore
   pay more than stand-alone code. A document-boundary reset of the training cache did not remove the inertia (§9,
   experiment log cycle 32).
10. **Training and cache-aware serving compose.** A causal cache-biased top-2 policy (inference only, reported separately)
   gets -35 … -41 % on the baseline at ~+0.3 … +1 % PPL; on FS-CIL models it adds another ~20 points (-62 … -75 % vs the
   baseline at <= +0.7 %), and FS-CIL models degrade ~2x more gracefully under strong bias.

### 6b. Late finding (last hour of exploration): the free slot is not strictly necessary

An ablation run in the final hour, meant to show that the free slot is needed, instead showed the opposite at small
scale. The original *full* hinge passes once it gets the same scaffolding as FS-CIL: CenterGrad, the floor loss and a
free layer 0. The full hinge penalises every uncached expert that beats the k-th best cached one (beta 0.01). Runs
`hinge_b01_fl*` (3 seeds) are in §5.1. At small scale it gives **~11 points more locality (-62 % @20 %, -69 %
@25 %)**, with a higher and more variable PPL cost than FS-CIL: prose +0.9 ± 1.2 %, code +0.4 ± 1.3 %, and one of the
3 runs above +2 % on both domains. The same loss had failed in cycle 4 (+2.4 / +3.2 %, 7 dead experts). The
difference is exactly the layer-0 and floor fixes found later, so part of the free slot's earlier advantage was its
tolerance of layer-0 pressure. This variant has only 3 small-scale seeds and no 350 M run (it did not fit in the time
budget), so it is reported as a higher-locality, higher-risk alternative, not as the validated method. Its reliability (run-to-run spread, code at scale) needs the same multi-seed
treatment FS-CIL received.

## 7. Separately reported: causal cache-aware inference policy (not part of the training-only claim)

Causal cache-biased top-2 (`eval_policy.py`): bonus delta on the logits of experts currently in the layer's LRU cache, gates from the original logits, top-k = 2, no lookahead; 256 held-out sequences per domain; PPL relative to the **baseline at delta = 0** of the same scale and sequences. These rows are *not* part of the training-only claim.

| model | cache | delta | prose PPL Δ | code PPL Δ | cross miss | cross miss red. vs baseline delta=0 |
|---|---|---|---|---|---|---|
| baseline small s0 | 20 % | 0 | +0.00 % | +0.00 % | 0.611 | 0.0 % |
| baseline small s0 | 20 % | 0.25 | +0.17 % | +0.16 % | 0.470 | 23.1 % |
| baseline small s0 | 20 % | 0.5 | +0.98 % | +0.73 % | 0.360 | 41.0 % |
| baseline small s0 | 20 % | 1 | +12.28 % | +9.08 % | 0.227 | 62.9 % |
| baseline small s0 | 25 % | 0 | +0.00 % | +0.00 % | 0.522 | 0.0 % |
| baseline small s0 | 25 % | 0.25 | +0.17 % | +0.15 % | 0.373 | 28.6 % |
| baseline small s0 | 25 % | 0.5 | +0.93 % | +0.77 % | 0.272 | 47.9 % |
| baseline small s0 | 25 % | 1 | +10.51 % | +7.79 % | 0.161 | 69.2 % |
| FS-CIL small s0 | 20 % | 0 | -0.49 % | -1.62 % | 0.295 | 51.7 % |
| FS-CIL small s0 | 20 % | 0.25 | -0.25 % | -1.43 % | 0.212 | 65.2 % |
| FS-CIL small s0 | 20 % | 0.5 | +0.36 % | -0.90 % | 0.166 | 72.9 % |
| FS-CIL small s0 | 20 % | 1 | +4.86 % | +5.03 % | 0.119 | 80.6 % |
| FS-CIL small s0 | 25 % | 0 | -0.49 % | -1.62 % | 0.218 | 58.3 % |
| FS-CIL small s0 | 25 % | 0.25 | -0.27 % | -1.45 % | 0.149 | 71.6 % |
| FS-CIL small s0 | 25 % | 0.5 | +0.22 % | -1.01 % | 0.115 | 78.0 % |
| FS-CIL small s0 | 25 % | 1 | +4.13 % | +4.35 % | 0.083 | 84.2 % |
| baseline 350M s0 | 20 % | 0 | +0.00 % | +0.00 % | 0.604 | 0.0 % |
| baseline 350M s0 | 20 % | 0.25 | +0.05 % | +0.08 % | 0.491 | 18.7 % |
| baseline 350M s0 | 20 % | 0.5 | +0.33 % | +0.33 % | 0.394 | 34.7 % |
| baseline 350M s0 | 20 % | 1 | +2.52 % | +1.47 % | 0.263 | 56.4 % |
| baseline 350M s0 | 25 % | 0 | +0.00 % | +0.00 % | 0.521 | 0.0 % |
| baseline 350M s0 | 25 % | 0.25 | +0.05 % | +0.06 % | 0.401 | 22.9 % |
| baseline 350M s0 | 25 % | 0.5 | +0.36 % | +0.31 % | 0.309 | 40.6 % |
| baseline 350M s0 | 25 % | 1 | +2.58 % | +1.38 % | 0.196 | 62.3 % |
| FS-CIL 350M s0 | 20 % | 0 | +0.17 % | -0.08 % | 0.294 | 51.4 % |
| FS-CIL 350M s0 | 20 % | 0.25 | +0.34 % | -0.02 % | 0.228 | 62.3 % |
| FS-CIL 350M s0 | 20 % | 0.5 | +0.71 % | +0.19 % | 0.184 | 69.5 % |
| FS-CIL 350M s0 | 20 % | 1 | +2.51 % | +1.14 % | 0.135 | 77.7 % |
| FS-CIL 350M s0 | 25 % | 0 | +0.17 % | -0.08 % | 0.222 | 57.4 % |
| FS-CIL 350M s0 | 25 % | 0.25 | +0.32 % | -0.04 % | 0.165 | 68.2 % |
| FS-CIL 350M s0 | 25 % | 0.5 | +0.67 % | +0.13 % | 0.131 | 74.8 % |
| FS-CIL 350M s0 | 25 % | 1 | +2.07 % | +0.86 % | 0.095 | 81.7 % |

## 8. Checkpoints (for real offloading tests on an 8 GB GPU)

See `checkpoints_final/README.md` for the tensor layout, loading code and an offloading recipe.

| folder | source run | params (total / active) | prose PPL | code PPL | cross miss@20 / @25 | weights sha256 (prefix) |
|---|---|---|---|---|---|---|
| `checkpoints_final/baseline_small_s0/` | base_s0 | 134.9 M / 40.6 M | 59.10 | 8.355 | 0.608 / 0.520 | `8ba9a24de391435e` |
| `checkpoints_final/fscil_small_s0/` | f1_b1_L17_fl | 134.9 M / 40.6 M | 58.73 | 8.272 | 0.290 / 0.214 | `b910ec5ae2fe3cae` |
| `checkpoints_final/baseline_350m_s0/` | base_big_s0 | 350.4 M / 85.0 M | 41.50 | 6.200 | 0.601 / 0.518 | `ebed69420d27b9a0` |
| `checkpoints_final/baseline_350m_s1/` | base_big_s1 | 350.4 M / 85.0 M | 41.60 | 6.173 | 0.603 / 0.519 | `0b7bc7b368c14beb` |
| `checkpoints_final/baseline_350m_s2/` | base_big_s2 | 350.4 M / 85.0 M | 41.50 | 6.178 | 0.601 / 0.517 | `4068536c29f345ef` |
| `checkpoints_final/fscil_350m_s0/` | fs_big_s0 | 350.4 M / 85.0 M | 41.55 | 6.197 | 0.290 / 0.218 | `f3e672b07d8cbae6` |
| `checkpoints_final/fscil_350m_s1/` | fs_big_s1 | 350.4 M / 85.0 M | 41.76 | 6.270 | 0.294 / 0.221 | `03f7b177bc1b6830` |
| `checkpoints_final/fscil_350m_s2/` | fs_big_s2 | 350.4 M / 85.0 M | 41.69 | 6.254 | 0.287 / 0.213 | `5791254fbb1730ce` |
| `checkpoints_final/fscil_b005_350m_s2/` | fs_b05_big_s2 | 350.4 M / 85.0 M | 41.63 | 6.236 | 0.339 / 0.262 | `f0be8c533ff8c8b4` |

Each checkpoint is fp32 on disk (0.5 GB small / 1.3 GB 350 M). Cast to bf16 it needs 0.27 / 0.7 GB, so all of them load on an 8 GB RTX 4060 Ti, with room for any cache ratio. `checkpoints_final/` holds hard links, so it uses no extra disk space. All run checkpoints of the exploration and validation (48 runs including the exported ones, ~30 GB) are kept under `ckpt/<run>/model.pt`. `ckpt/INDEX.md` lists them with their frozen-harness metrics; they can be deleted without affecting this report.

## 9. Limitations / honest caveats

* **Per-run PPL spread.** The miss-rate reduction is very stable, but individual FS-CIL runs scatter by about ±1 % in PPL
  (about 1.5x small-scale baseline seed noise, and several times the smaller 350 M baseline noise). Multi-seed means
  are within budget, but not every single run is; see the per-seed rows in §5.
  Someone training once should expect a small chance of a ~+1–2 % run. We found no knob that reliably removes this
  (lower beta, a detached locality gradient, and a later start were screened; see the experiment log, cycles 23–28 and
  37–38). Because training is not bit-deterministic, re-running the same seed is a re-roll, not a reproduction.
* **Switch inertia.** In mixed-domain contexts the first ~16–64 tokens after a prose->code switch are noticeably worse
  (see finding 9). Code segments that follow prose in the same context therefore pay more than the stand-alone code
  metric (the success criterion) shows. A real assistant that mixes instructions and code should measure this on its
  own traffic.
* **Short training.** Both scales are trained for ~0.7–0.9 tokens per parameter (120 M / 240 M tokens). How the PPL cost
  behaves with much longer training is untested. At 350 M (2x tokens) the code cost is larger than at small scale
  (+0.9 % vs +0.4 %, 3 vs 5 seeds), so it may grow with scale or training length. This is the main open risk.
* **Simulated cache only.** The metric is a per-layer LRU at a fixed fraction of experts with sequence-local state
  (1024 tokens, cold start). Real engines add prefetching, cross-layer budgets and batching across requests. The
  streaming benchmark in §5 replays traces with real host->device copies on this machine (96 GB GPU, fast host link).
  No end-to-end measurement on an actual 8 GB card was done; the checkpoints are provided for that.
* **Data.** English educational web text plus Python. The cross-domain stream is synthetic
  (prose | code | prose concatenation of held-out documents).
* **Baseline tuning.** The baseline uses a standard recipe (lr 2e-3 small / 1.5e-3 big, Switch LB 0.01, z-loss 1e-3) with
  no per-scale learning-rate sweep. Two controls are in §5.1. A 1.5x higher learning rate (`base_lr3e3`) is clearly
  worse (+4.9 % prose / +5.2 % code), so the baseline lr is not too low. A 10x weaker LB loss (`base_lb001`) buys
  "locality" only through collapse (+4.2 % prose, 23 dead experts). A lower lr was not tested.
* **Training overhead** is reported as the steady-state step-time ratio (median tok/s over the fully ramped phase) vs.
  the baseline median. Wall-clock including `torch.compile` and evaluation is in the train logs.
