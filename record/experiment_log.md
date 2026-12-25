# Experiment log — training MoE models for expert-cache locality

Start time: 2026-12-24T15:41:38Z (each exploration run ~8 min incl. compile+eval) (epoch 1798126898). Budget: 10 h (exploration stop at 9 h = 00:41Z).

## 0. Setup (15:41–16:15)

* Hardware: RTX PRO 6000 Blackwell Server (sm_120, 96 GB), torch 2.8.0+cu129, triton 3.4. Dense bf16 GEMM = 390 TFLOPS.
  `torch._grouped_mm` is sm90-only -> MoE uses a static-capacity scatter + `bmm` dispatch, fully `torch.compile`d.
* Data (prepare_data.py), tokenizer GPT-NeoX-20B BPE (50277 -> padded 50304; keeps whitespace runs, good for code):
  * train stream 2.140 B tokens: FineWeb-Edu sample-10BT shards 000+001 (prose, 1.497 B tok) + codeparrot-clean Python
    files 1–3 (30 % of tokens), document-level shuffled, EOS-separated, fixed order (data_seed).
  * held-out (never-trained shards: FineWeb-Edu 013, codeparrot 054): prose 2048x1025, code 2048x1025,
    cross-domain 1024x1025 = prose(341) EOS code(341) EOS prose(341); cross docs disjoint from prose/code eval docs.
* Model ("small", exploration): Pre-LN, RMSNorm, RoPE, SwiGLU experts, d=512, 8 layers, 8 heads, E=32 experts/layer,
  top-2, d_expert=256, tied embeddings. 134.9 M total / 40.6 M active (14.8 M non-embedding active).
  "big" (validation): d=768, 12 layers, 12 heads, E=32, top-2, d_expert=320: 350.4 M total / 85.0 M active.
* Router: fp32 linear, top-k on logits, gates = softmax over the k selected logits. Training capacity factor 4.0
  (drop rate logged, <1 % in steady state), evaluation is dropless.
* Training: AdamW (0.9, 0.95), wd 0.1, lr 2e-3, warmup 200, cosine to 10 %, grad-clip 1.0, bf16 autocast,
  64x1024 tokens/step, 120 M tokens (1831 steps) per exploration run (~7.5 min @ 279 K tok/s).
  Baseline objective = LM loss + 0.01 * Switch load-balancing loss (micro-batch scope) + 1e-3 * router z-loss.
* Throughput note: two concurrent runs on the GPU give 2 x 110 K tok/s < 279 K for one run -> runs are executed
  sequentially by `queue_runner.py`.

## 1. Frozen evaluation harness

`eval_frozen.py` — self-contained standard-MoE inference re-implementation (strict state-dict load, dropless,
top-k checked == 2), LRU simulation validated against a pure-python OrderedDict LRU (`--selftest`), metrics listed in
the file docstring. SHA-256 recorded after the baseline evaluation (see §2).

**FROZEN at 16:13Z (immediately after the base_s0 evaluation), chmod 444.**
`sha256(eval_frozen.py) = 02f9c2eff81c1aeeb1f6d2b7e7d57a4498974f9ccbb65bce2407b3260129f67d` (also in logs/eval_frozen.sha256 and in
every eval.json as `eval_frozen_sha256`). Held-out data SHA-256: prose 10255139…, code 62726ce8…, cross 24659780…, cross_dom ef8595c0….

## 2. Baseline

`base_s0` (seed 0, 120 M tokens, 505 s incl. compile): prose PPL 59.10 | code PPL 8.355 | cross PPL 35.71 | dead 0/256.
LRU miss (cross stream) @15/20/25/35 % = 0.657 / 0.608 / 0.520 / 0.408 ; prose @20/25 = 0.635/0.549 ; code @20/25 = 0.538/0.445.
Per-layer cross miss@20: [0.646, 0.732, 0.678, 0.613, 0.619, 0.595, 0.524, 0.454]; unique experts per 128-token window ~27–31 of 32,
top-k-set switch rate 0.973. => the standard router has almost no temporal locality (random routing would give miss@20 = 0.81).
Code is naturally more local than prose. Targets for success: cross miss@20 <= 0.425, miss@25 <= 0.364 with |dPPL| <= +1 %.

## Hypothesis index (one line per cycle; numbers vs. the small-scale 3-seed baseline mean unless stated; details below)

| cycle | hypothesis / question | run(s) | outcome |
|---|---|---|---|
| 1 | H1 cache-in-the-loop hinge on both slots (beta .01) | cil_h_b01 | miss -83 %, PPL +2.2/+2.1 %, **128 dead** — collapse |
| 2 | H1 weaker (beta .003) | cil_h_b003 | -64 %, +0.2/+1.8 %, 98 dead — collapse is not a coefficient issue |
| 3 | H2 + aux-loss-free bias balancing | cil_h_b01_bb | 79 dead, bias diverges — rich-get-richer acts through gradients |
| 4 | H3 CenterGrad (balance-neutral locality gradient) | cil_h_b01_c | dead 128 -> 7; PPL +2.4/+3.2 % — collapse fixed, cost remains |
| 5 | H1b zero-miss hinge (hingemax) | cil_hmax_b03_c | -72 %, prose +4.0 % — strongest constraint hurts prose most |
| 6 | H4 router-only locality gradient (full hinge) | cil_h_b01_cd | cost and locality drop together — cost is in the routing |
| 7 | **H5 free slot** (only "both-miss" is penalised), beta .03 | cil_free1_b03_c | -36 %, +0.7/+1.2 %, 0 dead — 3x better cost/locality |
| 8 | H5 beta .1 | cil_free1_b1_c | -53 %, +0.3/+0.8 %, 1 borderline-dead (layer 0) |
| 9 | H6 doc-boundary cache reset | f1_b03_doc | no gain (+1.1/+2.0 %) |
| 10–11 | H7 layers 1..L-1 only (2 seeds) | f1_b1_L17(_s1) | -51 %, ~+0.9/+1.2 %, layer-0 borderline-dead persists |
| 12 | extra LB on layer 0 | f1_b1_L17_lb0 | +2.1/+3.7 % — harmful |
| 13 | H8 capped (truncated) hinge | f1_b1_L17_cap1 | slightly cheaper, slightly less local; dead 1 |
| 14 | **H9 one-sided floor loss** | f1_b1_L17_fl | -52 %, -0.9/-0.5 %, 0 dead — first clean pass |
| 15 | H8+H9 | f1_b1_L17_cap1_fl | dominated by H9 alone — cap dropped |
| 16 | ablation: baseline + floor | base_fl | floor alone: no locality, no PPL gain |
| 17 | 3rd baseline seed | base_s2 | baseline sd 0.31 % prose / 0.45 % code |
| 18 | causal cache-biased *inference* policy (separate rows) | eval_policy | base -41 % @ ~+1 %; FS-CIL + policy -73 % |
| 19 | FS-CIL incl. layer 0 | fs_all | code +2.2 %, no extra locality — keep layer 0 free |
| 20 | FS-CIL seeds 1, 2 | fs_s1, fs_s2 | +0.3/+0.5 % pass; +1.3/+2.0 % fail — PPL spread ~3x baseline |
| 21 | gate / slot diagnostics | gate_diag | 2nd gate unchanged (0.28); double misses 40 % -> 4 % |
| 22 | **350 M seed 0** | fs_big_s0 | -52/-58 %, +0.13/-0.06 % |
| 23–25 | "rescue" screens on seed 2: beta .05 / detach / late start | fs_b05_s2, fs_det_s2, fs_ls3_s2 | pass / pass / fail |
| 26–28 | detach multi-seed; detach + beta .2; FS-CIL seed 3 | fs_det_s*, fs_det_b2_s*, fs_s3 | rescues don't generalise (non-deterministic training = re-rolls); fs_s3 passes |
| 29 | routing information (MI) | mi_stats | 1–2 bits move from token to document; good/bad runs identical |
| 30 | inference policy at 350 M | eval_policy | base -35 % @ +0.3 %; FS-CIL + policy -62…-75 % |
| 31 | 350 M baseline seed 1 | base_big_s1 | baseline sd at 350 M ~0.1–0.2 % |
| 32 | where is the residual cost? | switch_cost | transient after prose->code switches (+11–15 % on first 16 tokens); steady state +0.5 % (3 big seeds; seed 0 alone suggested ~0) |
| 33 | expert specialisation | analyze_routing | expert pool partitioned by domain (~21 prose : 9 code) |
| 34 | 350 M seed 1 | fs_big_s1 | -51/-57 %, +0.5/+1.35 % — code is the binding domain |
| 35 | 350 M baseline seed 2 | base_big_s2 | 350 M baseline seed sd 0.13 / 0.23 % |
| 36 | 350 M FS-CIL seed 2 | fs_big_s2 | -52 / -59 %, +0.38 / +1.13 % -> 350 M mean +0.33 / +0.91 %, 1/3 within budget |
| 37 | lower pressure at 350 M | fs_b05_big_s2 | beta 0.05: +0.23 / +0.84 %, -44 / -49 % — little PPL gain for 8 points of locality |
| 38 | beta 0.05, 3 small seeds | fs_b05, _s1, _s2 | same mean PPL cost, 9 points less locality -> beta 0.1 dominates |
| 39 | control: weaker LB only | base_lb001 | "locality" through collapse: +4.4 % prose, 23 dead |
| 40 | ablation: no CenterGrad | fs_nocenter | 6 dead, hubs 10x uniform, only -46 % @25 % -> CenterGrad is necessary |
| 41 | full hinge + FS-CIL scaffolding | hinge_b01_fl | -62 / -68 % at ~0 % PPL: the cycle-4 failure was layer 0 + no floor |
| 42 | 4th small baseline seed | base_s3 | baseline seed sd revised up to 0.56 / 0.67 % |
| 43 | full hinge, 2 more seeds | hinge_b01_fl_s1, _s2 | mean +1.0 / +0.7 %, one run +2.3 % -> more locality, more risk |
| 44 | measured offload | offload_bench | 2.0–2.3x fewer bytes per token, 1.3x MoE time on this host |
| 45 | 5th small seed pair (post-9 h) | fs_s4, base_s4 | 5 paired seeds: +0.04 / +0.38 % (SE 0.40 / 0.58), 4/5 within budget |
| 46 | baseline LR control (post-9 h) | base_lr3e3 | lr 3e-3: +4.9 / +5.2 % -> baseline lr not too low |

## 3. Hypothesis / experiment cycles

Seed noise: `base_s1` vs `base_s0`: prose +0.58 %, code -0.60 %, cross +0.51 % (miss rates within ~2 %). Seed noise in
per-domain PPL (~0.6 %) is of the same order as the +1 % budget -> all decisions are made against the **mean of the
baseline seeds** and the final claim is validated with >= 3 seeds. Baseline reference (mean s0,s1): prose 59.27,
code 8.330, cross miss@20 0.603, @25 0.517.

Inference-only reference (eval_policy.py, 32 seq, base_s0): causal cache-biased top-k with delta=1 at C=6 cuts prose miss
0.63 -> 0.25 but costs **+12.3 % prose / +11.7 % code PPL** -> post-hoc routing hacks on a standard model are far too
expensive; locality has to be learned.

### Cycle 1 — H1: cache-in-the-loop hinge loss ("CIL"), beta=0.01, C_train in {6,8}, margin 0.5, start 10 %, ramp 20 %
Loss: for every token and layer, the exact causal LRU cache content (C slots) of the model's *own* past routing is computed
in parallel (scatter of timestamps -> cummax over time -> top-C); penalty = sum over uncached experts of
relu(z_e - z_(k-th best cached) + margin)  (a margin surrogate of the miss count; switching *within* the cache is free).
Result `cil_h_b01`: cross miss@20 0.102 (-83 %), @25 0.053 (-90 %), prose +2.07 %, code +1.85 % PPL, **dead 128/256** -> FAIL.
Analysis: locality is achieved through a per-document *working set* (stack distances 0–3 dominate, top-1 run length still
only 1.3–2.0 tokens: token-level choice inside the cache survives) and experts became strongly domain-specialised
(specialisation index 0.82–0.95 vs 0.25–0.53 baseline). But rich-get-richer feedback (popular experts are cached more often
-> chosen more often) overwhelms the standard LB loss (alpha=0.01): train-time capacity drops rose to 10–20 % (cf=4!) and
15–21 experts per layer died (layer 0, whose input is ~token embedding, stayed non-local: miss 0.33). The PPL loss is
plausibly mostly capacity loss from the dead half of the experts.
Next: decouple balance from gradients — aux-loss-free *router-bias balancing* (bias_e += gamma*sign(1/E - load_e) after every
step; the bias is an ordinary router bias at inference, so evaluation stays standard) + ablation of that alone.

### Cycle 2 — H1 with weaker pressure: CIL hinge beta=0.003 (`cil_h_b003`)
cross miss@20 0.214 (-64.5 %), @25 0.132 (-74.4 %); prose +0.10 %, **code +1.61 %**, **dead 98/256** -> FAIL.
Even 3x weaker pressure still collapses half of the experts (per-layer dead [3,20,14,13,13,13,7,15]); with fewer live experts
the *code* domain (30 % of tokens, ~10 code-specialised experts/layer) is the one that loses capacity here.
Lesson: the collapse is not a matter of coefficient size — it is a feedback instability of history-consistency objectives.

### Cycle 3 — H2: CIL beta=0.01 + aux-loss-free router-bias balancing (gamma=0.01, proportional) (`cil_h_b01_bb`)
prose +2.41 %, code +1.94 %, cross miss@20 -64.8 %, @25 -75.1 %, **dead 79/256** -> FAIL.
The bias diverged (range -8.9..+3.9 at step 500, -28.7..+16.3 at the end) while some experts kept zero load: the bias
controller (0.01/step) cannot compete with Adam-driven router-weight updates (a router logit can move O(lr*||h||_1) ~ 1 per
step) that *consistently* push rarely-cached experts down (the hinge penalises an uncached expert at every token, so an expert
that is rarely cached is pushed down everywhere -> dies) and frequently-cached experts up.
Diagnosis: the rich-get-richer force acts through the *gradient*, not only through selection.
Next (H3): **balance-neutral locality gradient** — pass the router logits through an identity whose backward pass centres the
gradient per (layer, expert) over all tokens of the batch (`CenterGrad`). The locality loss can then only *move* an
expert's logit mass between sequences/tokens; it cannot change an expert's overall popularity. Balance is left to the
standard LB loss, which no longer faces an adversary.

### Cycle 4 — H3: CIL hinge beta=0.01 + CenterGrad (`cil_h_b01_c`)
dead **7/256** (vs 128 / 79) -> the gradient-level rich-get-richer diagnosis is confirmed; but prose **+2.33 %**, code **+3.00 %**,
cross miss@20 -64.5 %, @25 -73.2 % -> FAIL on quality.
End-of-training train loss (same data order): baselines 3.499/3.502, cil_h_b01 3.522, cil_h_b003 3.508, cil_h_b01_c 3.525 —
the PPL cost is real (not an eval mismatch). Comparison with cycle 2: *without* centering, part of the "locality" was obtained
cheaply by collapsing onto fewer experts; with collapse prevented, genuine per-document working sets at this strength cost ~2.5 %.
Hypotheses for the cost: (a) the locality gradient flowing through the router into the residual stream distorts the
representations (in a standard MoE the router barely back-propagates into h); (b) forcing *both* top-2 experts into a
document-level working set forces experts to become topic generalists, replicating token-level skills (syntax/punctuation)
in every topic expert.
Next: (a) H4 `--loc_detach`: locality loss only trains router weights (router input detached);
(b) H5 "one free slot" (`freemax`, n_free=1): only require the best cached expert to beat the 2nd-best uncached one —
each token keeps one unconstrained token-level expert, the other comes from the cache. Bounded at <= 50 % misses but
needs only -30 %.

### Cycle 5 — H1b: zero-miss condition hinge (`hingemax`, beta=0.03) + CenterGrad (`cil_hmax_b03_c`)
cross miss@20 -72.6 %, @25 -79.4 %, dead 5/256, prose **+3.92 %**, code +2.73 % -> FAIL. Stronger locality = steeply higher
cost; with collapse removed the cost curve is roughly 0.4–0.5 % PPL per 10 % miss reduction in this regime.

### Cycle 6 — H4: CenterGrad + router-only locality gradient (`--loc_detach`, `cil_h_b01_cd`)
prose +2.00 %, code +2.16 %, cross miss@20 -55.7 %, @25 -64.4 %, dead 3/256 -> FAIL. Detaching lowers both the cost and the
locality by similar amounts (cost per unit of miss reduction ~unchanged) => representation distortion is *not* the main cost;
the cost is in what the routing does to expert specialisation.

**Mechanism analysis (analyze_routing.py `mi_stats`, prose eval, top-1 expert):**

| model | MI(expert; token-id) bits, layers 0..7 | MI(expert; document) bits |
|---|---|---|
| base_s0 | 4.22 4.05 3.56 3.41 3.54 3.28 2.85 2.56 | 0.10 0.13 0.13 0.16 0.15 0.15 0.26 0.15 |
| cil_h_b01_cd | 4.16 2.02 2.08 1.59 1.89 2.14 1.57 2.10 | 0.11 0.72 0.51 0.67 0.78 0.52 0.83 0.28 |
| cil_h_b01_c | 3.98 1.55 2.13 1.15 2.15 1.52 1.84 2.19 | 0.10 1.09 0.56 1.10 0.47 0.87 0.61 0.28 |

The standard router is essentially a *token-id lookup* (~3.5 of <=5 bits of routing entropy explained by the current token),
which is exactly why it has no temporal locality. Locality training converts it into document-level routing and loses
~half of the token-level information -> the PPL cost = loss of token-specialised experts. Layer 0 (input ~ embedding) stays
token-routed in every model.

### Cycle 7 — H5: "one free slot" (`freemax`, n_free=1, beta=0.03) + CenterGrad (`cil_free1_b03_c`)  ** best so far **
Loss per token/layer: relu(u_2 - c_1 + margin), u_2 = 2nd-best *uncached* logit, c_1 = best *cached* logit — i.e. at most one of
the two experts may be a cache miss; the token's strongest (token-level) preference stays unconstrained.
prose **+0.60 %**, code **+1.05 %**, cross +0.74 %; cross miss@20 0.387 (-35.8 %), @25 0.298 (-42.4 %); avg over domains
-37.7 % / -44.8 %; dead 0/256; overhead ~0 %.  -> just misses (code +1.05 %).
MI(expert; token) is largely preserved [4.01 3.64 3.70 2.75 2.60 2.82 2.54 2.15] (baseline [4.22 4.05 3.56 3.41 3.54 3.28 2.85 2.56])
while MI(expert; document) rises modestly [0.10 0.24 0.18 0.39 0.35 0.35 0.46 0.13]. Every layer improves, incl. layer 0
(0.646 -> 0.521). The cost per unit of miss reduction is ~3x lower than the full-hinge family (cycle 4–6).
=> Decomposition "one token-level expert + one cache-resident (context) expert" is the right structure.
(`cil_h_b01_c_doc`, full hinge + doc reset, was killed at start to prioritise the free-slot family.)

### Cycle 8 — H5 stronger: free-slot beta=0.1 (`cil_free1_b1_c`)
prose **+0.17 %**, code **+0.63 %**, cross +0.32 %; cross miss@20 0.280 (**-53.6 %**), @25 0.197 (**-61.9 %**); avg -56.5 / -65.4 %;
dead **1/256** (layer 0, load = 1.0 % of uniform; everything else >= 15 %).  -> passes both PPL and cache criteria but has one
(nearly) dead expert in layer 0 -> not a clean pass.
Surprise: 3x stronger free-slot pressure gives *more* locality and *no more* PPL cost than beta=0.03 (the PPL differences are
within seed noise). MI(token) per layer [4.14 2.81 2.71 1.77 2.44 2.70 2.08 2.36], MI(doc) [0.10 0.71 0.48 0.66 0.57 0.60 0.54 0.20].
Per-layer cross miss@20 [0.512 0.299 0.230 0.197 0.236 0.232 0.226 0.307]: layer 0 barely moves (its routing is a function
of the token embedding) and is where the near-dead expert appears -> next: apply locality to layers 1–7 only
(expected avg reduction still ~-50 %), seed replicate, beta=0.3, doc reset, start-at-0.

### Cycle 9 — H6: free-slot beta=0.03 + document-boundary episode reset (`f1_b03_doc`)
(cache treated as empty after every EOS for the loss, so a new document may pick a fresh working set for free)
prose +1.00 %, code +1.78 %, cross miss@20 -38.0 %, @25 -44.9 %, dead 0 -> no gain (slightly worse than without reset, within
noise). Rejected. Note the spread among beta=0.03 variants (code +1.05 … +1.78 %) ~ seed noise -> single-seed differences
< ~0.6 % are not meaningful; final claims need >= 3 seeds.

### Cycle 10 — H7: free-slot beta=0.1 on layers 1–7 only (`f1_b1_L17`)
prose +0.95 %, code +0.99 %, cross +1.86 %; cross miss@20 -50.8 %, @25 -58.5 %; dead 1/256 (layer 0, 6.9 % of uniform).
Layer 0 now stays at baseline locality (0.637) as expected; PPL is within noise of `cil_free1_b1_c` (+0.17/+0.63) — the two
differ only in the layer-0 term, so the ~0.8 % gap is seed-level noise -> need multiple seeds.
Observation across all centred runs: the only (near-)dead experts are always in **layer 0** (min load share 1–13 % of
uniform vs 16–23 % in baselines), even when layer 0 carries no locality loss — layer 0's router still receives gradients
from deeper-layer locality terms through its gate values / the residual stream. Fix to test: extra LB on layer 0
(`--lb_layer0 0.05`, standard gradient LB, nothing changes at inference).

### Cycle 11 — seed replicate of H7 (`f1_b1_L17_s1`, seed 1)
prose +0.65 %, code +1.00 %, cross +1.43 % (vs. own-seed baseline base_s1: prose +0.36 %, code +1.31 %); miss@20 -51.5 %,
@25 -59.4 %; dead 1 (layer 0). The miss reduction is very reproducible (-50.8 / -51.5 %), the **code** PPL cost (~1.0 %) is
the binding constraint, and the layer-0 near-dead expert recurs.
Next (H8): **truncated ("capped") free-slot hinge**: per-token penalty clamp(relu(u_2 - c_1 + m), max=cap) — a token whose
2nd-best expert is *strongly* preferred over every cached expert (violation > cap) receives no locality gradient, so the
locality pressure concentrates on near-tie tokens where it is cheap; plus `--lb_layer0 0.05` against the layer-0 issue.

### Cycle 12 — H7 + extra LB on layer 0 (`f1_b1_L17_lb0`, lb_layer0=0.05)
prose **+1.99 %**, code **+3.46 %**, miss@20 -50.2 %; dead 1 — now in layer 7 (min share 0.099 of uniform). -> FAIL.
Strong balancing of the token-routed first layer is very harmful (layer-0 experts specialise on token classes whose
frequencies are intrinsically skewed). The "dead" experts of cycles 10–12 are *borderline* (min load share 0.069 / 0.096 /
0.099 of uniform vs the frozen 0.10 threshold), i.e. rarely-used rather than collapsed — the standard LB gives almost no
upward push to an under-used expert (its gradient ~ alpha*E*f_e -> 0).
Next (H9): one-sided **floor loss**: for experts whose batch assignment share < tau/E (tau=0.3), push their mean router
probability up (other experts untouched). (`f1_b3_L17_lb0`, `f1_b1_L17_lb0_cap1` were cancelled at start.)

### Cycle 13 — H8: capped free-slot hinge (cap=1.0), layers 1–7 (`f1_b1_L17_cap1`)
prose +0.47 %, code +0.86 %, cross +0.73 %; miss@20 -48.5 %, @25 -55.9 %; dead 1 (layer 7, share 0.096 — borderline).
Truncating the hinge gives a slightly better PPL at slightly lower locality (consistent with concentrating the pressure on
near-tie tokens; differences are within noise). Both criteria pass except the borderline dead expert.

### Cycle 14 — H9: H7 + one-sided floor loss (tau=0.3, coef 0.05) (`f1_b1_L17_fl`)  ** first clean PASS **
prose **-0.92 %**, code **-0.70 %**, cross -0.60 % (i.e. *better* than the baseline); cross miss@20 0.290 (**-51.9 %**),
@25 0.214 (**-58.6 %**), avg -53.8 / -61.1 %; dead **0/256**, min load share **0.307** of uniform (baseline 0.16–0.23).
The floor term removes the borderline-dead experts and apparently also improves quality -> must be ablated on the
baseline (`base_fl`) to separate "better expert utilisation" from "locality", and replicated over seeds.

### Cycle 15 — H8+H9: capped hinge + floor (`f1_b1_L17_cap1_fl`)
prose -0.32 %, code +0.49 %, miss@20 -49.1 %, @25 -55.8 %, dead 0 -> PASS, but dominated by the uncapped version on both
axes -> the cap is dropped (simpler method).

## FINAL METHOD (chosen at 18:25Z, 2.7 h elapsed): "FS-CIL" = Free-Slot Cache-in-the-Loop routing loss
`--cache_coef 0.1 --cache_kind freemax --cache_free 1 --cache_C 6,8 --cache_margin 0.5 --center --loc_start 0.1 --loc_ramp 0.2
 --layers 1-(L-1) --floor_coef 0.05 --floor_tau 0.3` on top of the unchanged baseline objective (LM + 0.01 LB + 1e-3 z-loss).
Validation plan: small scale seeds 0,1,2 (fs_s0 = f1_b1_L17_fl) vs base_s0,1,2; 350M scale (2x tokens = 240M) seeds 0,1
vs baseline seeds 0,1; ablation baseline+floor (seeds 0,1); alternative locality objectives with the same scaffolding.

### Cycle 16 — ablation: baseline + floor loss only (`base_fl`, seed 0)
prose +0.16 %, code +0.52 %, cross miss@20 -0.3 % (unchanged locality), dead 0, min share 0.33.
=> the floor term by itself does **not** improve quality (within noise, slightly worse) and does nothing for locality;
in FS-CIL it matters because locality pressure starves a few experts (borderline-dead in cycles 10–13) and the floor
gives them back a share of tokens. The quality numbers of FS-CIL are therefore not a "floor-loss artefact".

### Cycle 17 — third baseline seed (`base_s2`) -> final small-scale reference = mean of base_s0/s1/s2
prose 59.14, code 8.282, cross miss@20 0.594, @25 0.509. 3-seed baseline: prose PPL 59.23 ± 0.19 (sd 0.31 %), code 8.314 ±
0.037 (0.45 %), cross miss@20 0.600 ± 0.007, @25 0.514 ± 0.006. **All relative numbers from here on (and in REPORT.md) are
w.r.t. this 3-seed mean** (earlier cycles used the 2-seed mean; the shift is <= 0.3 %).

Side result (separately reported causal *inference policy*, eval_policy.py, 64 seq/domain, C=6): on the FS-CIL model,
cache-biased top-k with delta=0.5 lowers cross miss 0.304 -> 0.171 for +0.8 % prose / +0.8 % code PPL, whereas on the
baseline delta=1 cost +12 %: training makes the router *robust* to cache-aware serving because a cached alternative is
almost always within the margin. (Full policy table at the end, on the final checkpoints.)

### Cycle 18 — separately-reported causal inference policy, full sweep (eval_policy.py, 256 seq/domain)
Cache-biased top-2 (bonus delta to the logits of experts in the current LRU cache; gates from the original logits; causal;
top-k unchanged). PPL relative to **base_s0 at delta=0** on the same 256 sequences; miss = cross stream.

| model | cache | delta | prose PPL | code PPL | cross miss | miss vs base(delta=0) |
|---|---|---|---|---|---|---|
| base_s0 | 20 % | 0 | 57.55 | 8.306 | 0.611 | — |
| base_s0 | 20 % | 0.25 | +0.17 % | +0.16 % | 0.470 | -23 % |
| base_s0 | 20 % | 0.5 | +0.97 % | +0.73 % | 0.360 | -41 % |
| base_s0 | 20 % | 1.0 | +12.3 % | +9.1 % | 0.227 | -63 % |
| FS-CIL s0 | 20 % | 0 | -0.50 % | -1.61 % | 0.295 | -52 % |
| FS-CIL s0 | 20 % | 0.25 | -0.24 % | -1.43 % | 0.212 | -65 % |
| FS-CIL s0 | 20 % | 0.5 | +0.37 % | -0.90 % | 0.166 | -73 % |
| FS-CIL s0 | 20 % | 1.0 | +4.9 % | +5.0 % | 0.119 | -81 % |

**Correction of the early remark** (cycle 0, 32 sequences, delta=1 only): a *mild* inference-time bias is not useless — on
the baseline, delta=0.5 reaches -41 % at ~+1 % PPL (borderline), i.e. inference-only cache-aware routing is a real
competitor. But (i) training alone (FS-CIL, delta=0) gives more (-52 %) at *no* PPL cost, and (ii) the two compose:
FS-CIL + delta=0.5 gives -73 % (20 % cache) / -78 % (25 % cache) at +0.4 % prose / -0.9 % code vs. the baseline,
and FS-CIL degrades ~2x more gracefully under strong bias (delta=1 vs own delta=0: +5.4 % / +6.8 % vs +12.3 % / +9.1 %), because its router keeps a cached
alternative within the margin for almost every token.

### Cycle 19 — FS-CIL on *all* layers incl. layer 0 (`fs_all`)  -> FAIL (code)
prose +0.76 %, **code +2.17 %**, cross miss@20 -51.4 % (same as layers 1–7: -51.6 %), dead 0.
Per-layer cross miss@20: layers 1–7 version [0.635 0.245 0.285 0.174 0.231 0.263 0.212 0.276] vs all-layer version
[0.513 0.319 0.237 0.225 0.242 0.265 0.275 0.257]: layer 0 gains, the deeper layers lose, the average is unchanged —
and the code PPL cost is ~2.7 % worse than `f1_b1_L17_fl` (well beyond the 0.45 % seed sd). Layer 0's router sees
(almost) only the token embedding, so making it cache-local means making token-class experts document-specific, which
code (syntax-heavy, precise token-level processing) pays for. => keep layer 0 free (big runs use layers 1–11).
Big-scale baseline `base_big_s0` (350 M / 85 M active, 240 M tokens): prose 41.50, code 6.200, cross miss@20 0.601,
@25 0.518 (same lack of locality as at small scale), dead 0/384.

### Cycle 20 — seed replicates of FS-CIL (small): `fs_s1`, `fs_s2`
| seed | prose vs 3-seed base mean | code | paired vs same-seed baseline (prose / code) | cross miss@20 / @25 red. | dead |
|---|---|---|---|---|---|
| 0 (`f1_b1_L17_fl`) | -0.85 % | -0.51 % | -0.63 / -1.00 % | -51.6 / -58.4 % | 0 |
| 1 (`fs_s1`) | +0.28 % | +0.49 % | -0.08 / +0.60 % | -49.9 / -56.5 % | 0 |
| 2 (`fs_s2`) | **+1.30 %** | **+2.00 %** | +1.45 / +2.39 % | -50.0 / -56.5 % | 0 |
| mean | +0.24 % | +0.66 % | +0.25 / +0.66 % | -50.5 / -57.1 % | 0 |

The miss reduction is extremely reproducible (sd ~1 point), the PPL is not: FS-CIL's per-seed PPL spread (sd ~1.1 % prose,
1.3 % code) is ~3x the baseline's (0.31 % / 0.45 %). Seed 2's train loss is a *steady* +0.02 nats above its baseline from
step ~600 (right after the locality ramp) to the end — no spike, routing statistics (per-layer miss, min load share 0.26,
load entropy, unique experts) indistinguishable from seeds 0/1. So the 3-seed mean passes (+0.24 / +0.66 %), but 1 of 3
seeds violates the 1 % budget -> the method's *reliability* must be characterised and, if possible, improved.
Plan: screen variants on the bad seed (seed 2): beta 0.05, router-only locality gradient (`--loc_detach`), late locality
start (30 %, ramp 30 %); add seeds 3 and 4 for both FS-CIL and the baseline (5 vs 5) for a tighter estimate.

### Cycle 21 — mechanism diagnostics (gate_diag.py, 128 cross sequences, C=6)
| model | mean top-2 gate | top-1 slot hit rate (layers 1–7) | top-2 slot hit rate (layers 1–7) | both experts missed (layers 1–7) |
|---|---|---|---|---|
| base_s0 | 0.283 | 0.28–0.66 | 0.24–0.40 | 0.22–0.56 |
| FS-CIL s0 | 0.286 | 0.64–0.85 | 0.67–0.77 | 0.03–0.06 |
| FS-CIL s1 | 0.284 | 0.66–0.81 | 0.71–0.78 | 0.04–0.06 |
| FS-CIL s2 | 0.287 | 0.59–0.84 | 0.69–0.79 | 0.03–0.09 |
(i) The second expert's gate is unchanged (0.28): FS-CIL does **not** turn the model into a de-facto top-1 model with a
"parking" expert in the cached slot (a failure mode we explicitly checked for). (ii) The free slot is a *tolerance*, not a
dedicated uncached slot: both slots hit ~75 % of the time; tokens with two misses fall from ~40 % to ~4–5 %. The
locality loss only needs to fire on those few "both-miss" tokens. (iii) Nothing in the routing statistics distinguishes the
bad seed 2 from seeds 0/1, so its PPL gap is in what the experts learned, not in how the routing looks.

### Cycle 22 — scale-up, seed 0: FS-CIL at 350 M total / 85 M active, 240 M tokens (`fs_big_s0` vs `base_big_s0`)
prose 41.553 vs 41.500 (**+0.13 %**), code 6.197 vs 6.200 (**-0.06 %**), cross PPL +0.63 %; cross miss@20 0.290 vs 0.601
(**-51.7 %**), @25 0.218 vs 0.518 (**-57.8 %**), 3-stream avg -53.3 / -59.8 %; dead 0/384 (min load share 0.27 vs 0.11 of
uniform in the baseline); unique experts per 128-token window 29.2 -> 20.8; steady-state step overhead ~+2 %.
Per-layer cross miss@20 (FS / base): L0 0.697/0.688 (free by design), L1–L11 0.18–0.33 vs 0.37–0.74.
The train-loss gap vs the baseline stayed at +0.003…+0.009 nats throughout; the locality result transfers unchanged to
2.6x the parameters and 2x the tokens.

### Cycle 23 — seed-2 rescue screen (a): beta 0.05 (`fs_b05_s2`)
prose **+0.08 %**, code **+0.67 %** (paired vs base_s2: +0.23 / +1.06 %), cross miss@20 -41.6 %, @25 -47.7 %, dead 0 -> PASS
on the seed where beta 0.1 failed (+1.30 / +2.00 %). Halving the pressure costs ~9 points of miss reduction (-50 -> -42 %)
and removes most of the PPL cost on the bad seed -> beta is the main reliability knob; beta 0.05 is a candidate "safe" setting.

### Cycle 24 — seed-2 rescue screen (b): router-only locality gradient (`fs_det_s2`, beta 0.1, `--loc_detach`)
prose +0.58 %, code **-0.29 %** (paired vs base_s2: +0.73 / +0.10 %), cross miss@20 -45.6 %, @25 -52.0 %, dead 0 -> PASS on
the bad seed, with more locality left than beta 0.05 (-45.6 vs -41.6 %). With the free-slot loss, cutting the locality
gradient into the residual stream removes most of the cost (code +2.00 -> -0.29 %) for -4.4 points of locality
(contrast with the full hinge in cycle 6, where detaching moved cost and locality together): the residual-stream part
of the locality gradient is what made seed 2 bad. -> seeds 0, 1, 3, 4 of the detached variant queued.

### Cycle 25 — seed-2 rescue screen (c): late locality start (30 %, ramp 30 %) (`fs_ls3_s2`)
prose **+1.57 %**, code +1.09 %, cross miss@20 -40.9 %, @25 -46.7 % -> FAIL, worse on every axis than both beta 0.05 and
detach. Starting late does not help: the router has to re-organise already-specialised experts at a lower learning rate
(less locality *and* more cost). The early start (10 %, while experts are still forming) is the right schedule.

### Cycle 26 — detached variant on more seeds (`fs_det_s0`, `fs_det_s1`)
| seed | beta 0.1 (vs 3-seed base mean) | beta 0.1 + detach | miss@20 red. (0.1 / 0.1+det) |
|---|---|---|---|
| 0 | -0.85 / -0.51 % | -0.05 / +0.36 % | -51.6 / -45.3 % |
| 1 | +0.28 / +0.49 % | **+1.12** / +0.92 % | -49.9 / -44.4 % |
| 2 | **+1.30 / +2.00 %** | +0.58 / -0.29 % | -50.0 / -45.6 % |
| mean | +0.24 / +0.66 % | +0.55 / +0.33 % | -50.5 / -45.1 % |
Detaching rescues seed 2 but seed 1 now lands just above budget on prose (+1.12 %; paired vs base_s1 +0.76 / +1.02 %).
So detaching does not remove the seed sensitivity; it trades ~5 points of locality for a somewhat tighter code
distribution (paired code: -0.13 / +1.02 / +0.10 %). Conclusion so far: at this scale (135 M, 120 M tokens) the free-slot
family has a mean PPL cost of ~+0.3–0.6 % with a per-seed spread of ~±1 %, i.e. single runs land above the 1 % budget with
non-negligible probability (2 of 6 runs). Need: (i) 5-seed estimates incl. 2 more baseline seeds, (ii) the scale trend.

### Cycle 27 — detach + double pressure (`fs_det_b2_s2`: beta 0.2, `--loc_detach`, seed 2)
prose **-0.16 %**, code **-0.53 %** (paired vs base_s2: -0.02 / -0.14 %), cross miss@20 **-50.4 %**, @25 **-57.1 %**, dead 0
-> PASS on the hard seed with the *full* locality of the non-detached beta 0.1 version (which cost +1.30 / +2.00 % on this
seed). Interpretation: a router-only locality gradient is weaker per unit beta (the residual stream cannot help), so beta
must be doubled to get the same locality, but the cost then stays in the router instead of distorting representations.
-> seeds 0 and 1 queued immediately; if they hold, the remaining 350 M FS runs switch to this setting ("FS-CIL-R").

### Cycle 28 — `fs_s3` (beta 0.1, seed 3) and `fs_det_b2_s0` (detach + beta 0.2, seed 0)
* fs_s3: prose +0.22 %, code +0.69 %, miss@20 -50.9 %, @25 -57.8 % -> PASS. beta 0.1 now 3 of 4 seeds within budget,
  mean prose +0.24 %, code +0.67 %.
* fs_det_b2_s0: prose **+2.06 %**, code **+2.11 %** -> FAIL (the setting that was best on seed 2 is worst on seed 0,
  where plain beta 0.1 was best).
**Methodological lesson.** Training is not bit-deterministic (atomic scatter-adds in the MoE dispatch), so "seed 2 is a bad
seed" is not a reproducible property: a re-run of the same config/seed is a fresh draw. Screening "rescue" variants on
the bad seed (cycles 23–27) was therefore confounded with simple re-rolling; the apparent rescues are consistent with
noise. The honest summary of the free-slot family at this scale is a per-run PPL spread of ~±1 % around a small mean cost,
and variants should be compared by multi-seed means: beta 0.1 (4 seeds) +0.24 / +0.67 %; beta 0.1 + detach (3 seeds)
+0.55 / +0.33 %; beta 0.2 + detach (2 seeds) +0.95 / +0.79 %. -> plain beta 0.1 stays the final setting (best mean,
most locality); the remaining 350 M runs use it. (`fs_det_b2_s1` was stopped at start.)

### Cycle 29 — routing information (prose eval, top-1 expert; analyze_routing.mi_stats)
| model | MI(expert; token) bits, L0..L7 | MI(expert; document) bits |
|---|---|---|
| base_s1 | 4.34 4.01 4.10 3.71 3.33 3.01 3.17 2.28 | 0.10 0.14 0.13 0.15 0.17 0.18 0.18 0.15 |
| FS-CIL s0 (good) | 4.24 2.52 3.20 1.81 2.31 2.42 1.82 2.45 | 0.10 0.76 0.42 1.04 0.50 0.34 0.86 0.24 |
| FS-CIL s2 (bad) | 4.43 3.61 2.83 2.33 1.71 1.89 2.25 2.58 | 0.10 0.39 0.56 0.58 0.97 0.59 0.49 0.36 |
| det+beta0.2 s0 (bad) | 4.23 3.31 2.39 1.45 2.29 2.19 2.16 1.98 | 0.11 0.48 0.53 0.88 0.58 0.66 0.46 0.82 |
FS-CIL moves ~1–2 bits of the top-1 expert's information from "which token" to "which document/context" in layers 1–7
(layer 0 untouched by design); good and bad runs have the same profile -> the PPL spread is not visible in routing
information either (it is in what the experts learn given the routing).

### Cycle 30 — inference-policy rows at 350 M (separately reported; 256 seq/domain; PPL vs base_big_s0 at delta=0)
| model | cache | delta | prose PPL | code PPL | cross miss | miss vs base(delta=0) |
|---|---|---|---|---|---|---|
| base_big_s0 | 20 % | 0 | 40.46 | 6.182 | 0.604 | — |
| base_big_s0 | 20 % | 0.5 | +0.32 % | +0.32 % | 0.394 | -35 % |
| base_big_s0 | 20 % | 1.0 | +2.5 % | +1.5 % | 0.263 | -56 % |
| FS-CIL big s0 | 20 % | 0 | +0.17 % | -0.08 % | 0.294 | -51 % |
| FS-CIL big s0 | 20 % | 0.25 | +0.35 % | -0.02 % | 0.228 | -62 % |
| FS-CIL big s0 | 20 % | 0.5 | +0.72 % | +0.18 % | 0.184 | -70 % |
| FS-CIL big s0 | 25 % | 0.5 | +0.67 % | +0.11 % | 0.131 | -75 % (vs 0.521) |
The larger baseline tolerates cache-biased serving much better than the small one (delta=1: +2.5 % vs +12 %), so an
inference-only policy is a stronger competitor at scale: -35 % at +0.3 %. Training alone still dominates it at equal PPL
(-51 % at +0.2 % / -0.1 %), and training + a mild policy reaches -62 … -75 % within ~+0.7 %.

### Cycle 31 — second 350 M baseline seed (`base_big_s1`)
prose 41.597, code 6.173, cross miss@20 0.603, @25 0.519, dead 0/384. 350 M baseline seed spread is small
(prose ±0.12 %, code ±0.22 % around the 2-seed mean 41.549 / 6.187). `fs_big_s0` vs the 2-seed mean: prose +0.01 %,
code +0.17 %, cross miss -51.8 % / -57.9 %.

### Cycle 32 — where does FS-CIL's residual PPL cost sit? (switch_cost.py: per-position NLL after each domain switch, cross stream)
Within the cross stream the code segment (which follows 341 prose tokens) pays more than stand-alone code
(segment PPL: small +1.56 %, 350 M +1.25 %; stand-alone code +0.67 % / +0.17 %). Per-position decomposition:

| tokens after the switch | small: code-after-prose dPPL | small: prose-after-code | 350 M: code-after-prose | 350 M: prose-after-code |
|---|---|---|---|---|
| 0–16 | **+10.9 %** | +1.1 % | **+14.9 %** | +2.1 % |
| 16–64 | +4.1 % | +0.7 % | +1.1 % | +0.6 % |
| 64–128 | +1.2 % | +0.2 % | +0.4 % | +0.5 % |
| 128–341 | +0.5 % | +0.0 % | -0.1 % | +0.1 % |

=> FS-CIL's routing has **inertia at domain switches**: right after a prose->code switch the router keeps choosing the
prose working set (the hidden state still carries the prose context), costing ~+11–15 % PPL on the first ~16 code
tokens; it recovers within ~64 (350 M) to ~128 (small) tokens, after which the cost is ~0. The steady-state cost is
essentially nil — most of the residual cost is this transient. The reverse switch (code->prose) is mild.
Hypothesis H10: the **document-boundary reset** of the training cache (cycle 9's `--cache_doc_reset`, rejected then on
stand-alone PPL at beta 0.03 without floor) is the principled fix: the loss treats the cache as empty after every EOS,
so the router is never trained to carry a working set across documents. Queued `fs_doc`, `fs_doc_s1` (beta 0.1 + floor).
Check on existing runs (beta 0.03, cycle 9 pair): switch cost in the first 16 code tokens after prose is +5.9 % without and
**+11.6 % with** doc reset (16–64: +3.0 / +2.7 %; 128+: +1.2 / +1.8 %) -> at least at beta 0.03 the reset does *not* remove
the inertia. The inertia is therefore more likely a property of context-based routing itself (the first code tokens' hidden
states still carry the prose context through attention) than of the loss referencing pre-EOS experts. `fs_doc` /
`fs_doc_s1` stay queued as the direct test at the final setting.

### Cycle 33 — expert specialisation (analyze_routing.py, 256 prose + 256 code held-out sequences)
| model | domain-specialisation index, layers 1.. (0 = none, 1 = full split) | experts >70 % code / >70 % prose (layers 1..) | top-1 run length |
|---|---|---|---|
| base_s0 | 0.25–0.53 | 3–7 / 3–13 | 1.06–1.23 |
| FS-CIL small s0 | 0.80–0.93 | 7–12 / 20–23 | 1.24–1.71 |
| base_big_s0 | 0.36–0.53 | 3–9 / 8–15 | 1.04–1.40 |
| FS-CIL big s0 | 0.76–0.88 | 7–10 / 18–22 | 1.21–1.93 |
FS-CIL turns almost every expert of layers 1.. into a domain expert, and the prose:code split of the expert pool
(~21:9) mirrors the 70:30 data mix — locality is obtained by *partitioning the expert pool by context* and then using a
small working set (~6 experts) inside the partition, not by repeating the same expert (top-1 run length only 1.2–1.9).
This partition is also what produces the switch inertia of cycle 32 (the router must migrate to the other pool).

### Cycle 34 — second 350 M seed of FS-CIL (`fs_big_s1`)
prose 41.760 (**+0.51 %** vs 2-seed base mean; paired +0.39 %), code 6.270 (**+1.35 %**; paired +1.57 %), cross miss@20
-51.1 %, @25 -57.3 %, dead 0/384 -> fails the code budget. 350 M, 2 seeds: prose +0.26 %, code +0.76 % (mean), miss
-51.5 / -57.6 %. Same picture as at small scale: locality identical across seeds, PPL scatter of ~±0.6 %, **code is the
binding domain**. Consistent with cycle 33, code (30 % of tokens) ends up with only ~9 of 32 experts per layer once the
expert pool is partitioned by context, whereas in the baseline code tokens could use any expert token-by-token.
Response within the remaining budget: (i) third 350 M seed of beta 0.1 (`fs_big_s2`) for the mean; (ii) beta 0.05 at
350 M (`fs_b05_big_s2`, paired with `base_big_s2`) and beta 0.05 small seeds 0/1, the lower-cost operating point
(-42 % on small seed 2).

### Cycle 35 — third 350 M baseline seed (`base_big_s2`)
prose 41.499, code 6.178, cross miss@20 0.601, @25 0.517, dead 0/384. 350 M baseline (3 seeds): prose 41.532 ± 0.056,
code 6.184 ± 0.014 (sd 0.13 % / 0.23 % — about half the small-scale seed noise).

### Cycle 36 — third 350 M seed of FS-CIL (`fs_big_s2`)
prose 41.688 (+0.38 % vs 3-seed base mean; paired +0.45 %), code 6.254 (**+1.13 %**; paired +1.22 %), cross miss@20
-52.2 %, @25 -58.8 %, dead 0/384. **350 M, 3 seeds (beta 0.1): prose +0.33 %, code +0.91 %, miss -51.7 / -57.9 %**, 1/3
runs individually within budget. The scale-up preserves the locality exactly and halves the *baseline* noise, but the
code cost (~+0.9 %) does not shrink with scale -> at 350 M beta 0.1 sits at the edge of the code budget.
Decision: beta 0.05 (lower pressure; -42 % on small seed 2) gets a second 350 M seed (`fs_b05_big_s0`) after the two small
beta-0.05 seeds; the extra small seeds of beta 0.1 (base_s3/fs_s4/base_s4) move to the end of the queue.
Update to cycle 32 with all three 350 M seeds (switch_cost.py, 3 FS vs 3 baseline seeds): code-after-prose dPPL by
position 0–16: +14.1 %, 16–64: +1.4 %, 64–128: +0.9 %, 128–341: +0.5 %; prose-after-code +1.2 / +0.7 / +0.6 / +0.4 %.
So the transient is robust, but seed 0 understated the steady state: with 3 seeds a steady-state code cost of ~+0.5 %
remains (consistent with the stand-alone code cost of +0.9 %). The cost is transient-heavy, but not purely transient.

### Cycle 37 — lower pressure at 350 M (`fs_b05_big_s2`: beta 0.05, seed 2)
prose 41.626 (+0.23 % vs 3-seed base mean; paired +0.31 %), code 6.236 (+0.84 %; paired +0.94 %), cross miss@20 -43.7 %,
@25 -49.3 %, dead 0/384. vs beta 0.1 on the same seed (+0.38 / +1.13 %, -52.2 / -58.8 %): halving beta buys only
~0.15 / 0.3 points of PPL for ~8–9 points of locality -> the ~+0.8–0.9 % code cost at 350 M is not a pressure-level
artefact; it comes with the context-partitioned routing itself. beta 0.1 stays the final setting; the planned second
beta-0.05 350 M seed was dropped in favour of the small-scale ablations and the 5-vs-5 small-seed comparison.

### Cycle 38 — beta 0.05 multi-seed (small): `fs_b05`, `fs_b05_s1`, `fs_b05_s2`
| seed | prose | code | miss@20 / @25 red. |
|---|---|---|---|
| 0 | -0.18 % | **+1.26 %** | -40.8 / -46.9 % |
| 1 | +0.72 % | +0.67 % | -41.9 / -48.4 % |
| 2 | +0.08 % | +0.67 % | -41.6 / -47.7 % |
| mean | +0.21 % | +0.87 % | -41.4 / -47.7 % |
Halving beta costs ~9 points of locality and does **not** lower the mean PPL cost (beta 0.1: +0.24 / +0.67 % with
-50.6 / -57.3 % vs the same 3-seed reference). Its spread over these 3 seeds is smaller (sd ~0.5 / 0.3 vs ~0.9 / 1.0 %),
but n = 3 makes that weak evidence. (Against the later 4-seed baseline mean all three beta-0.05 runs are within budget;
the code values are +0.97 / +0.38 / +0.38 %.) Together with cycle 37 (350 M): within beta in [0.05, 0.1] the PPL
cost is flat while locality scales with beta, so beta 0.1 dominates; the code cost and the run-to-run spread are
properties of the context-partitioned routing regime, not of the penalty strength.

### Cycle 39 — control: is locality just weaker balancing? (`base_lb001`: Switch LB 0.001 instead of 0.01, no locality loss)
prose **+4.6 %**, code **+2.7 %**, cross miss@20 -44 %, **dead 23/256** (max load 14x uniform during training).
A 10x weaker LB loss also produces "locality" — by collapsing onto a few overloaded experts — at a large quality cost
and with dead experts. FS-CIL's locality at ~+0.3 / +0.7 % with 0 dead experts and min load share 0.26–0.31 of uniform is
a different mechanism (context partitioning of a fully used expert pool), not a side effect of weaker balancing.

### Cycle 40 — ablation: FS-CIL without CenterGrad (`fs_nocenter`; floor kept)
prose **+1.27 %**, code +0.61 %, cross miss@20 -43.7 %, @25 -46.1 %, **dead 6/256** (layers 1–3), max load share **10x**
uniform (FS-CIL: ~4x). Without the balance-neutral gradient the rich-get-richer loop returns although the floor loss is on:
a few experts become hubs that are cached and chosen everywhere, others die, and the locality at larger caches is worse
(-46 % vs -58 % @25 %). CenterGrad is a necessary component; the floor alone cannot replace it.

### Cycle 41 — ablation that turned into a finding: full hinge (no free slot) + CenterGrad + floor, layers 1–7 (`hinge_b01_fl`)
prose **+0.11 %**, code **-0.03 %**, cross miss@20 **-61.8 %**, @25 **-68.2 %**, dead 0, min load share 0.25 -> PASS with ~10
points *more* locality than FS-CIL. The same hinge failed in cycle 4 (`cil_h_b01_c`: +2.4 / +3.2 %, 7 dead) — that run
differed only in (a) including layer 0 and (b) having no floor. Cycle 19 showed layer-0 locality costs ~+2 % code, and
cycle 14 showed the floor removes starving experts; with both fixes the full hinge no longer pays the cost attributed in
cycles 4–6 to "losing token-level specialisation". The free slot was therefore *not* the only route; part of its
advantage in cycles 7–8 came from tolerating layer 0. Single seed -> seeds 1, 2 queued, then one 350 M run
(`hinge_big_s0`) if they hold (late-stage; it ends inside the 10 h budget).

### Cycle 42 — fourth small baseline seed (`base_s3`) — revises the noise estimate
prose 59.821, code 8.410 (the highest baseline so far). With 4 baseline seeds the baseline seed sd is **0.56 % prose /
0.67 % code** (the 3-seed estimate 0.31 / 0.45 % was optimistic), so FS-CIL's per-run spread (~0.9 / 1.0 %) is ~1.5x
baseline noise, not ~3x as stated in cycles 20/26. Against the 4-seed baseline mean, FS-CIL (4 seeds) is -0.01 % prose /
+0.38 % code; seed-paired differences: prose -0.63 / -0.08 / +1.45 / -0.77 %, code -1.00 / +0.60 / +2.39 / -0.46 %.

### Cycle 43 — replication of the late finding (`hinge_b01_fl_s1`, `hinge_b01_fl_s2`)
| seed | prose (vs 4-seed base mean) | code | miss@20 / @25 red. | dead |
|---|---|---|---|---|
| 0 | -0.14 % | -0.31 % | -61.7 / -68.2 % | 0 |
| 1 | +0.89 % | +0.16 % | -62.5 / -68.8 % | 0 |
| 2 | **+2.29 %** | **+2.16 %** | -62.6 / -69.1 % | 0 |
| mean | +1.01 % | +0.67 % | -62.3 / -68.7 % | 0 |
The full hinge with the FS-CIL scaffolding (CenterGrad + floor + free layer 0) is a genuinely higher-locality operating
point (+11 points over FS-CIL, again with sd < 1 point), but with a higher mean cost (prose +1.0 % vs ~0 %) and a larger
run-to-run spread (one run at +2.3 %). FS-CIL remains the validated method; the full hinge is reported as the
"more locality, more risk" point of the same family. (`hinge_big_s0` was stopped at start: at 9 h exploration ended.)

### Cycle 44 — measured expert streaming (offload_bench.py, 350 M, trace replay, real host->device copies)
20 % cache: baseline 14.5 expert loads / 20.4 MB / 2.03 ms per token (MoE part), FS-CIL 7.3 / 10.2 MB / 1.57 ms (1.30x);
25 % cache: 12.5 / 17.6 MB / 1.90 ms vs 5.5 / 7.7 MB / 1.44 ms (1.32x). Bytes moved drop 2.0–2.3x. On this PCIe-5-class
host the naive engine's fixed per-token overhead (~1.1 ms) dilutes the time gain; on a 4060 Ti-class link (~12 GB/s)
the transfer share is ~2x larger, so the speed-up should approach the byte ratio for an engine with low fixed overhead.

## Prose vs code trade-off — summary over all runs

* **Which domain pays?** Over all 28 free-slot runs (Δ vs the 5-seed small / 3-seed 350 M baseline means) code pays more
  than prose in 21 of 28 runs (median gap +0.36 points). Over the final-config seeds the mean cost is +0.04 % prose vs +0.38 %
  code (small, 5 paired seeds) and +0.33 % vs +0.91 % (350 M, 3 seeds); the gap widens with scale. Code also *gains more
  locality* (code-stream miss −56 … −60 % vs prose −50 … −52 %): code files are internally repetitive (identifiers,
  syntax), so a context-partitioned router serves them with very few experts, which is exactly what costs capacity.
* **Why code?** Once the expert pool is partitioned by context (cycle 33), the code partition is ~9 of 32 experts per layer
  (≈ the 30 % token share) while code tokens in the baseline could use *any* expert token-by-token; code also has the
  sharper transient at prose->code switches (cycle 32: +11–15 % on the first 16 tokens).
* **The one knob that moves the cost onto prose: a detached locality gradient** (router-only, `--loc_detach`). 4 of the 5
  detached runs have prose >= code cost, against 3 of 23 non-detached runs. The mean of the 3 beta-0.1 detached seeds is
  prose +0.16 % / code -0.19 % at -45 % miss (vs +0.04 / +0.38 % at -51 % for FS-CIL). The reading: without the trunk
  gradient the representations are not reshaped for the code partition, so code keeps more token-level capacity. With n = 3
  and a ~1 % run spread this is suggestive, not established, and it was not tried at 350 M (where code is binding). It is
  the first thing to try next.
* **Prose collapse never happened** in any free-slot run (worst single run +1.67 %, beta 0.2 detached seed 0; the final
  config's worst is +0.91 %). Prose was hurt most only by the
  strongest constraint — both slots forced into the working set (`hingemax` +4.0 % prose vs +2.9 % code) — because prose
  has the least natural locality and the richest vocabulary, so it loses the most token-level specialisation.
* **Layer 0 is a code-specific hazard:** making the token-embedding-driven first layer local cost code +2.2 % (prose +0.8 %).
* **Collapse regime:** with dead experts (cycles 1–3) code paid more (fewer live code experts: +1.8 % code vs +0.2 % prose
  at beta .003), in line with code being the minority domain.

## 9 h mark (00:41Z) — exploration stopped
Only final validation runs of the chosen method afterwards: `fs_s4` + `base_s4` (5th small seed pair) and `base_lr3e3`
(baseline learning-rate control). Then report generation, checkpoint export and SHA verification.

### Cycle 45 (post-9 h validation) — fifth small seed pair (`fs_s4`, `base_s4`)
fs_s4: prose 59.918, code 8.468, cross miss@20 0.298 (-50.6 % vs 5-seed base mean), dead 0. base_s4: prose 59.783, code 8.435.
Paired (same seed): prose **+0.22 %**, code **+0.39 %** -> within budget. Final small-scale statistics over 5 seed pairs:
| | baseline (5) | FS-CIL (5) |
|---|---|---|
| prose PPL | 59.457 (seed sd 0.58 %) | 59.479 (sd 0.86 %) |
| code PPL | 8.358 (sd 0.79 %) | 8.389 (sd 1.03 %) |
| paired Δ prose | — | -0.63 / -0.08 / +1.45 / -0.77 / +0.22 -> mean **+0.04 % (SE 0.40)** |
| paired Δ code | — | -1.00 / +0.60 / +2.39 / -0.46 / +0.39 -> mean **+0.38 % (SE 0.58)** |
| cross miss@20 / @25 red. | — | **-50.6 % / -57.3 %** (sd 0.7 / 0.9 points) |
4 of 5 paired runs satisfy every criterion. At small scale the PPL cost is statistically indistinguishable from zero.

### Cycle 46 (post-9 h control) — is the baseline learning rate too low? (`base_lr3e3`: lr 3e-3 instead of 2e-3)
prose 62.347 (**+4.9 %** vs the 5-seed baseline mean), code 8.791 (**+5.2 %**), cross miss@20 0.593 (no locality change),
dead 0. A 1.5x higher learning rate is clearly worse, so the baseline is not handicapped by a too-low lr. FS-CIL uses the
same lr, so its comparison is fair. Whether a *lower* lr would improve both models was not tested.

## Final conclusions
1. **Problem diagnosis.** Standard top-2 routers are token-id lookups (MI(token) ≈ 2.3–4.3 bits, MI(document) ≈ 0.1–0.2),
   so a 20 % per-layer LRU misses ~60 % of expert accesses. Locality has to be trained.
2. **Final method FS-CIL** (beta 0.1 free-slot cache-in-the-loop hinge + CenterGrad + one-sided floor, layers 1..L-1, start
   10 % ramp 20 %; inference unchanged). It meets both criteria on the multi-seed means at 135 M (5 seeds) and 350 M
   (3 seeds), with -51 … -52 % miss @20 % and -57 … -58 % @25 % (sd < 1 point), 0 dead experts and +2 % step time.
   Mean PPL cost: small +0.04 % prose / +0.38 % code (5 paired seeds, SE 0.4 / 0.6; 4/5 runs within budget); 350 M
   +0.33 % prose / +0.91 % code (1/3 runs within budget; see REPORT.md §5).
3. **Reliability caveat.** Individual runs scatter by ~±1 % PPL (≈1.5x small-baseline seed noise; non-deterministic
   training makes this a property of the run, not the seed). Code is the binding domain; at 350 M, 1 of 3 runs is fully
   within budget. beta 0.05, late start and doc reset did not remove the code cost. It comes with the context-partitioned
   expert pool (~9 code experts of 32 per layer) and a transient at prose->code switches. Only the detached (router-only)
   gradient moved the cost from code to prose: 3 small seeds, prose +0.16 % / code -0.19 % at -45 % miss. That is suggestive
   but not validated at 350 M.
4. **What did not work, and why.** Plain cache hinge -> expert collapse via gradient rich-get-richer (LB and bias
   balancing cannot stop it). CenterGrad fixes the collapse. Locality in layer 0 costs code. Extra LB on the starving
   layer hurts. Late locality start hurts. Weaker LB alone buys "locality" through collapse (+4.2 % prose, 23 dead).
5. **Late finding.** With the same scaffolding the *full* hinge (no free slot) is a higher-locality point (-62 / -69 %)
   with higher mean cost (+0.9 % prose) and larger spread (3 seeds); not validated at scale.
6. **Serving.** Training composes with a causal cache-biased top-2 policy (-62 … -78 % vs baseline at <= +0.7 %).
   Measured expert streaming moves 2.0–2.3x fewer bytes per token.
