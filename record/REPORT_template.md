# Training sparse MoE LMs for expert-cache locality — FS-CIL (Free-Slot Cache-in-the-Loop routing loss)

_Status: DRAFT (numbers are regenerated from `runs/*/eval.json` by `make_tables.py` at the end of the session)._

## TL;DR

<!--TLDR-->

## 1. Problem and success criteria

On an 8 GB consumer GPU only a fraction of a sparse MoE's experts fit in fast memory; every token whose top-k experts are
not resident triggers a PCIe/NVMe expert load. A standard MoE router (Switch LB loss) has essentially **no temporal
locality**: at a 20 % per-layer LRU cache the baseline misses ~60 % of its expert accesses (uniformly random routing would
miss 81 %). Goal: change only *training* so that, with standard weights and standard top-k routing at inference,
(1) the per-layer LRU miss rate at 20 % and 25 % cache ratio drops by >= 30 % (relative), and (2) held-out PPL rises by
<= 1.0 % on prose **and** on code separately, without dead experts / densification, with top-k unchanged and no lookahead.

## 2. Frozen evaluation harness (unchanged since the first baseline evaluation)

<!--SHA-->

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

<!--RESULTS-->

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

<!--POLICY-->

## 8. Checkpoints (for real offloading tests on an 8 GB GPU)

<!--CKPT-->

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
