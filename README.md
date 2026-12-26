[English](README.md) | [한국어](README.ko.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)
[![Hardware: RTX 4060 Ti verified](https://img.shields.io/badge/Hardware-RTX%204060%20Ti%20verified-39744b)](LOCAL_4060TI_BENCH.md)
[![Weights: Hugging Face](https://img.shields.io/badge/Weights-Hugging%20Face-ffcc4d)](https://huggingface.co/js99999/fs-cil-checkpoints)

# FS-CIL · Simulating an LRU cache during MoE training

Can a mixture-of-experts model learn to reuse experts while keeping standard top-2 routing at inference? We trained 135M and 350M models on a single RTX PRO 6000 Blackwell. The final configuration cut the cache miss rate by at least half in all 8 seed pairs. At 350M, only one of three pairs kept the perplexity (PPL) increase within 1% on both prose and code.

This repository preserves the [original experiment](record/). The results below come from the [recorded evaluations](record/runs). No models have been retrained with the [corrected code](rerun/). The [errata](ERRATA.md) document the issues, their impact and what needs to be rerun. We re-evaluated all 9 checkpoints on an RTX 4060 Ti with 8 GB of VRAM and measured [expert offloading speed](LOCAL_4060TI_BENCH.md) on the same GPU.

## Results

| Model | Seed pairs | Miss rate change, 6 slots | Miss rate change, 8 slots | Prose PPL change | Code PPL change | Pairs passing all criteria |
|---|---:|---:|---:|---:|---:|---:|
| 135M | 5 | −52.44% | −59.67% | +0.04% | +0.38% | 4/5 |
| 350M | 3 | −53.54% | −60.18% | +0.32% | +0.91% | 1/3 |

> **How to read the 135M counts** — **4/5** compares each FS-CIL run with its baseline in a 1:1 seed pairing. The **3/5** in [the benchmark, §3.4](LOCAL_4060TI_BENCH.md#34-comparison-group-rows-with-fewer-seeds-vs-the-all-seed-baseline-mean) and [§5.4](LOCAL_4060TI_BENCH.md#54-differences-from-cacheable-by-design-suram-arxiv260818261-v3-2026-12-15) compares each run with the mean of all baseline seeds. Even the “same-seed” column in §3.4 uses the mean over the matching set of seeds. All runs meet the miss criteria either way. The reference changes which runs pass the code PPL limit.

- Each percentage compares the FS-CIL mean with the baseline mean at the same model size. Pass counts use individual seed pairs. Seeds varied the initialization while the data order stayed fixed.
- Each layer has 32 experts. The nominal 20% cache rounds to 6 slots (18.75%), and 25% gives 8 slots. Each sequence of 1,024 input tokens starts with an empty cache. We count misses per expert request and weight prose, code and the mixed stream equally.
- The original report and the local benchmark highlight the mixed stream alone (350M, −51.7% / −57.9%). On the separate 350M evaluation sets, the changes were −50.9% / −56.6% for prose and −58.9% / −67.6% for code. The reduction was similar for prose and larger for code.
- A pair passes if misses fall by at least 30% at each capacity, PPL rises by at most 1% on each domain and there are 0 dead experts. The original task left aggregation across seeds unspecified. All final models retained top-2 routing. No expert received less than 10% of its uniform share of assignments over the full evaluation.

![Prose and code PPL changes relative to the baseline with the same seed. Points right of the dashed line exceed the 1% limit.](paired.svg)

At 350M, code PPL changed by −0.055%, +1.573% and +1.222% in seed order. In a separate diagnostic, code segments following prose averaged +1.60%. This diagnostic did not count toward the pass criteria.

## Method

FS-CIL (Free-Slot Cache-in-the-Loop) tracks when each expert was last selected in each layer, using only previous tokens. Let `c1` be the highest router logit among cached experts and `u2` the second-highest among uncached experts. Training adds the following penalty.

```text
penalty = max(0, u2 - c1 + 0.5)
```

The penalty leaves the rank-1 uncached expert free. It encourages the rank-1 cached expert to outrank the rank-2 uncached expert by a margin. Each training step uses a cache of 6 or 8 slots. We excluded the first layer from the locality loss, subtracted the mean logit gradient per expert and added an auxiliary loss for underused experts. Evaluation uses standard top-2 routing and scores the LRU cache after the forward pass.

On the 350M mixed stream, the mean number of distinct experts per layer fell from 29.26 to 20.69 over 128 tokens. Over all 1,024 tokens it fell from 31.97 to 30.41. Most of the extra reuse occurred within short windows.

## Verification on an RTX 4060 Ti

We checked the checkpoints and evaluation data on an 8 GB consumer GPU (RTX 4060 Ti, PCIe 4.0 x8, Windows 11) on 2026-12-25. The [local benchmark](LOCAL_4060TI_BENCH.md) describes the protocol and includes the full tables generated from `local_4060ti/results/`.

- **Reproduction.** All 9 checkpoint SHA-256 hashes matched their export cards. We re-evaluated all 9 with the unchanged `eval_frozen.py`. Including the bf16 conversion of the 350M seed 0 pair, the maximum differences from the training machine were 0.0067% in PPL and 0.00008 in absolute miss rate.
- **Router precision.** The original report described an FP32 router, but training ran it in bf16. The frozen evaluator uses FP32, so the reported metrics stand. The `--router_fp32` option for reruns uses FP32 in both forward and backward passes, including under `torch.compile`.
- **Joint hits.** The original report’s “both slots hit ~75%” described per-slot rates. With 6 slots, both experts were cached in 50.8–54.8% of decisions for FS-CIL and 15.9–17.0% for the baseline. Joint misses fell from 37.5–38.5% to 4.6%.
- **Tests.** All 29 tests passed on this GPU, including the 2 CUDA tests originally skipped without a GPU.

### Measured offloading speed

These are 350M averages over seeds 0–2. Experts reside in pinned host RAM, with only a per-layer LRU expert cache in VRAM. Decoding uses batch size 1. The first row divides baseline bytes by FS-CIL bytes. The remaining rows show speedups over the baseline with the same seed.

| Measurement | 20% cache (6 slots) | 25% cache (8 slots) |
|---|---:|---:|
| Reduction in bytes transferred per token | 1.99× | 2.28× |
| Original `offload_bench.py`, MoE-only replay (unchanged) | 1.35× | 1.37× |
| Low-overhead engine, MoE-only replay | 1.69× | 1.83× |
| **Low-overhead engine, full-model decoding** | **1.42×** (2.77 → 1.95 ms/token) | **1.47×** (2.54 → 1.73 ms/token) |
| Host-driven engine, full-model decoding | 1.28× | 1.27× |
| FS-CIL with cache-biased routing (δ = 0.5) vs. plain baseline | 1.70× | 1.73× |

- The low-overhead engine updates the LRU cache on the GPU, fetches missing experts via zero-copy reads and runs one CUDA graph per token. The training machine’s 1.30× / 1.32× results used the original `offload_bench.py` with two seeds.
- Expert transfers run near the PCIe limit at about 12 GB/s. Transfer time falls roughly in proportion to bytes moved. Attention, the LM head and expert GEMVs still take about 1.04 ms per token, so a 2.0–2.3× reduction in bytes falls short of a 2× speedup.
- All experts in this 350M model (540 MiB) fit in 8 GB. Keeping them in VRAM takes 1.04 ms/token and beats every offloading configuration. The benchmark uses a small model to simulate the transfer bottleneck of a model that exceeds VRAM capacity.
- Cache-biased routing applies only at inference. The [original report](record/REPORT.md) gives its PPL cost in §7.

### Why PPL rose after a switch to code

The original report attributed a +14.1% PPL change on the first 16 code tokens in the 350M mixed stream to routing inertia after prose. Most code segments in the stream start mid-file, so we tested the effect of truncation on the RTX 4060 Ti.

For the same 511 fragments, the change was +14.1% after prose, +8.8% after unrelated code and +13.6% without context. Restoring the original preceding code brought it to ±0.0%. For 699 samples starting at the beginning of a real file, the change after prose was +0.8%, similar to later code tokens. The control traces the +14.1% increase to missing mid-file context. See the table in [the errata](ERRATA.md) §3.

## Scope and limitations

- A coding agent implemented and ran the [original task](record/PROMPT.md). Training used about 120M and 240M tokens respectively, drawn from English FineWeb-Edu and Python codeparrot-clean. Method selection reused the same validation sets.
- On the training machine, replaying host-to-GPU copies and expert FFNs alone for two 350M seeds gave 1.30× and 1.32× speedups at the two capacities. The RTX 4060 Ti benchmark covered full-model decoding for all three seeds with teacher forcing and batch size 1. We did not measure NVMe bottlenecks, batched serving or Korean language quality.

## Checkpoints and evaluation data

- The 9 checkpoints (fp32, 0.54–1.40 GB each) are excluded from Git.
  - [Download the checkpoints from Hugging Face](https://huggingface.co/js99999/fs-cil-checkpoints/tree/main).
  - [Checkpoint instructions](checkpoints_final/README.md) list file locations and SHA-256 hashes.
- Evaluation data are also excluded from Git. Follow the [rerun instructions](rerun/README.md) to rebuild them and check the recorded hashes with `rerun/check_data.py`. The original training data had no recorded hash, so their identity cannot be verified.

## Reproducing the results

### Without a GPU

Use Python 3.9 or later to re-aggregate the tables and run the tests. Of 29 tests, 12 require PyTorch and a BF16-capable CUDA GPU, and 7 require Bash. Tests with missing prerequisites are skipped.

```bash
python audit_moe.py
python -m unittest discover -s tests -v
```

### With a GPU

After obtaining the checkpoints and evaluation data, use `--bs 4` on an 8 GB GPU. Batch size does not enter the metrics.

```bash
python local_4060ti/verify_integrity.py
python rerun/eval_frozen.py --ckpt checkpoints_final/fscil_350m_s0/model.pt --out my_eval.json --bs 4
python local_4060ti/compare_eval.py record/runs/fs_big_s0/eval.json my_eval.json
```

On Windows, set `PYTHONUTF8=1` and run the tests from Git Bash to include the Bash tests. The local verification scripts can overwrite files in `local_4060ti/results/`. Use `git diff` to compare them with the recorded results. [Benchmark §6](LOCAL_4060TI_BENCH.md#6-reproduce) lists all commands, including timing runs.

## Reference files

[Audit output](audit_output.txt) · [Experiment log](record/experiment_log.md) · [Original report](record/REPORT.md) · [Errata](ERRATA.md) · [Rerun instructions](rerun/README.md) · [Local benchmark](LOCAL_4060TI_BENCH.md) · [Checkpoints](checkpoints_final/README.md)

Run `python plot_paired.py` to regenerate the figure. The original report’s plots use the overall baseline mean, so they can differ from the paired comparisons here.

## Related Work

The negative result in Suram’s [*Cacheable by Design?* (arXiv:2608.18261)](https://arxiv.org/abs/2608.18261) motivated this experiment. Locality training reduced cache misses, but no configuration met the preregistered criteria for both misses and PPL. FS-CIL asks whether using the cache state directly during training changes that trade-off.

Suram used 16 experts per layer and 3 domains. FS-CIL uses 32 experts and 2 domains. Suram’s loss rewards overlap between adjacent routing distributions and the evaluation measures LRU misses over a long stream. FS-CIL uses a hinge loss on simulated LRU state and starts each evaluation sequence with an empty cache. Given the differences in loss, cache protocol and quality criteria, we defer direct performance comparisons and any claim of novelty. See the [comparison table in benchmark §5.4](LOCAL_4060TI_BENCH.md#54-differences-from-cacheable-by-design-suram-arxiv260818261-v3-2026-12-15).

- **[solar-tiered-moe](https://github.com/jaeseo-park/solar-tiered-moe)**: Tackles the same MoE expert-offloading bottleneck at inference with three-tier caching (8 GB VRAM / 32 GB RAM / NVMe) and prefetching. It runs the published Solar-Open-100B GGUF weights unchanged, without FS-CIL training.

## License

The [MIT license](LICENSE) applies to the code in this repository and to all [model weights on Hugging Face](https://huggingface.co/js99999/fs-cil-checkpoints/blob/main/LICENSE). The training datasets retain their own licenses and terms.
