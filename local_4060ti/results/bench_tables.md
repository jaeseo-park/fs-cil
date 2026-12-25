## T1. Checkpoint integrity

| checkpoint | size | SHA-256 (this copy) | = model_card.json | = index.json | = record/REPORT.md §8 |
|---|---|---|---|---|---|
| `baseline_350m_s0` | 1,401.5 MB | `ebed69420d27b9a0…` | ✓ | ✓ | ✓ |
| `baseline_350m_s1` | 1,401.5 MB | `0b7bc7b368c14beb…` | ✓ | ✓ | ✓ |
| `baseline_350m_s2` | 1,401.5 MB | `4068536c29f345ef…` | ✓ | ✓ | ✓ |
| `baseline_small_s0` | 539.8 MB | `8ba9a24de391435e…` | ✓ | ✓ | ✓ |
| `fscil_350m_s0` | 1,401.5 MB | `f3e672b07d8cbae6…` | ✓ | ✓ | ✓ |
| `fscil_350m_s1` | 1,401.5 MB | `03f7b177bc1b6830…` | ✓ | ✓ | ✓ |
| `fscil_350m_s2` | 1,401.5 MB | `5791254fbb1730ce…` | ✓ | ✓ | ✓ |
| `fscil_b005_350m_s2` | 1,401.5 MB | `f0be8c533ff8c8b4…` | ✓ | ✓ | ✓ |
| `fscil_small_s0` | 539.8 MB | `b910ec5ae2fe3cae…` | ✓ | ✓ | ✓ |

`rerun/eval_frozen.py`: SHA-256 `02f9c2eff81c1aeeb1f6d2b7e7d57a4498974f9ccbb65bce2407b3260129f67d` -> identical to `record/eval_frozen.py`, `record/logs/eval_frozen.sha256` and `rerun/eval_frozen.sha256` (yes), quoted in `record/REPORT.md` (yes), the only value stored in the 48 `record/runs/*/eval.json` (yes); held-out data files: **all match**; overall: **ALL OK**.

## T2. Re-evaluation with the frozen harness on the RTX 4060 Ti

| checkpoint (source run) | weights | prose PPL (4060 Ti / ref) | code PPL | cross PPL | cross miss@20 | cross miss@25 | dead | max abs PPL diff | max abs miss diff | same evaluator sha |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline_350m_s0` (`base_big_s0`) | fp32 | 41.499 / 41.500 | 6.2004 / 6.2003 | 25.822 / 25.823 | 0.6007 / 0.6007 | 0.5179 / 0.5179 | 0 / 0 | 0.0028 % | 0.00002 | ✓ |
| `fscil_350m_s0` (`fs_big_s0`) | fp32 | 41.553 / 41.553 | 6.1968 / 6.1969 | 25.984 / 25.985 | 0.2900 / 0.2900 | 0.2184 / 0.2184 | 0 / 0 | 0.0022 % | 0.00001 | ✓ |
| `baseline_350m_s1` (`base_big_s1`) | fp32 | 41.597 / 41.597 | 6.1731 / 6.1730 | 25.886 / 25.886 | 0.6027 / 0.6027 | 0.5186 / 0.5186 | 0 / 0 | 0.0010 % | 0.00001 | ✓ |
| `fscil_350m_s1` (`fs_big_s1`) | fp32 | 41.759 / 41.760 | 6.2700 / 6.2701 | 26.052 / 26.051 | 0.2940 / 0.2940 | 0.2214 / 0.2214 | 0 / 0 | 0.0019 % | 0.00001 | ✓ |
| `baseline_350m_s2` (`base_big_s2`) | fp32 | 41.498 / 41.499 | 6.1782 / 6.1783 | 25.811 / 25.811 | 0.6006 / 0.6006 | 0.5166 / 0.5166 | 0 / 0 | 0.0020 % | 0.00001 | ✓ |
| `fscil_350m_s2` (`fs_big_s2`) | fp32 | 41.687 / 41.688 | 6.2538 / 6.2538 | 26.066 / 26.066 | 0.2872 / 0.2872 | 0.2135 / 0.2135 | 0 / 0 | 0.0027 % | 0.00001 | ✓ |
| `fscil_b005_350m_s2` (`fs_b05_big_s2`) | fp32 | 41.625 / 41.626 | 6.2360 / 6.2360 | 26.049 / 26.049 | 0.3385 / 0.3385 | 0.2620 / 0.2620 | 0 / 0 | 0.0024 % | 0.00001 | ✓ |
| `baseline_small_s0` (`base_s0`) | fp32 | 59.098 / 59.100 | 8.3553 / 8.3552 | 35.707 / 35.709 | 0.6077 / 0.6077 | 0.5198 / 0.5198 | 0 / 0 | 0.0050 % | 0.00002 | ✓ |
| `fscil_small_s0` (`f1_b1_L17_fl`) | fp32 | 58.726 / 58.725 | 8.2716 / 8.2716 | 35.588 / 35.587 | 0.2901 / 0.2901 | 0.2137 / 0.2138 | 0 / 0 | 0.0030 % | 0.00001 | ✓ |
| `baseline_350m_s0` (`base_big_s0`) | bf16 | 41.501 / 41.500 | 6.2004 / 6.2003 | 25.822 / 25.823 | 0.6006 / 0.6007 | 0.5179 / 0.5179 | 0 / 0 | 0.0037 % | 0.00005 | ✓ |
| `fscil_350m_s0` (`fs_big_s0`) | bf16 | 41.554 / 41.553 | 6.1965 / 6.1969 | 25.985 / 25.985 | 0.2900 / 0.2900 | 0.2184 / 0.2184 | 0 / 0 | 0.0067 % | 0.00008 | ✓ |

max abs PPL diff over all rows **0.0067 %**, max abs miss-rate diff **0.00008** (absolute).

## T3. Router precision during training

| training step (1 step, small config, bf16 autocast) | aten ops inside `MoE.route` (layer 3) | logits dtype | logits exactly bf16-representable | router weight-grad bf16-representable | top-2 set ≠ strict fp32 (init) |
|---|---|---|---|---|---|
| eager, as trained (`legacy`) | `_to_copy` float32->bfloat16; `_to_copy` float32->bfloat16; `mm` bfloat16×bfloat16->bfloat16 | bfloat16 | 1.0000 | 1.0000 | 1.05 % |
| torch.compile, as trained (`legacy`) | (compiled graph) | bfloat16 | 1.0000 | 1.0000 | — |
| eager, autocast disabled around the router linear (the audit package's first `fp32` option) | `mm` float32×float32->float32 | float32 | 0.0000 | 0.0001 | 0.07 % |
| torch.compile, autocast disabled around the router linear | (compiled graph) | float32 | 0.0000 | 1.0000 | — |
| eager, `--router_precision fp32` (`_FP32Linear`, this release) | `mm` float32×float32->float32 | float32 | 0.0000 | 0.0001 | 0.07 % |
| torch.compile, `--router_precision fp32` (`_FP32Linear`, this release) | (compiled graph) | float32 | 0.0000 | 0.0000 | — |

| released checkpoint (training-model forward, 16 cross sequences) | tokens | top-1 changed (bf16 vs fp32 router) | top-2 set changed | top-2 set changed (TF32 vs fp32) | max abs logit diff | LRU miss@20 bf16 / fp32 routing | miss@25 bf16 / fp32 |
|---|---|---|---|---|---|---|---|
| `baseline_350m_s0` | 16384 | 0.21 % | 1.52 % | 0.053 % | 0.038 | 0.6171 / 0.6173 | 0.5339 / 0.5341 |
| `fscil_350m_s0` | 16384 | 0.23 % | 1.01 % | 0.045 % | 0.098 | 0.3062 / 0.3061 | 0.2310 / 0.2309 |

## T4. Throughput log fix

* In all 48 completed runs, the last log line covered fewer steps than `log_every` but was converted as if it had `log_every` steps, which inflated it **1.67–4.55x** (e.g. `fs_big_s0`: step 3661 logged 646K tok/s, true 142K).
* Effect on the steady-state medians used for the overhead column: at most **0.80 %** (median shift 0.00 %).
* Headline (§5.1) overhead cells that change at the printed precision: FS-CIL beta0.05 small: +1.7 % -> +1.8 % (of 11 rows).
* Exploration-table (§5.5) overhead cells that change: `base_s2` +11 % -> +12 %; `fs_b05_s2` +1 % -> +2 %.

## T5. PCIe on this machine

| transfer | measured |
|---|---|
| DMA host->device, 256 MiB (`cudaMemcpyAsync`, pinned) | 13.14 GB/s |
| DMA device->host, 256 MiB | 11.40 GB/s |
| one expert (1.41 MiB) host->device, synchronous copy | 129 µs = 11.47 GB/s |
| one expert, asynchronous copies back to back | 114 µs = 12.94 GB/s |
| zero-copy fetch kernel (2 experts per launch, GPU reads pinned host RAM) | 11.21–12.77 GB/s over 20 block/warp configs (used: 128x4, 12.77 GB/s) |

GPU state at start: `1 %, 823 MiB, 1, 8, 255 MHz, 47, 15.04 W`; at end: `94 %, 1626 MiB, 4, 8, 2790 MHz, 48, 54.59 W`.

## T6. End-to-end decoding, mean over seeds s0–s2

| engine | cache | baseline ms / token | FS-CIL ms / token | FS-CIL speed-up (seed range) | baseline MiB / token | FS-CIL MiB / token | byte ratio | tokens / s (baseline -> FS-CIL) |
|---|---|---|---|---|---|---|---|---|
| all experts in VRAM (no offloading) | 100 % | 1.034 | 1.042 | — | 0 | 0 | — | — |
| **low-overhead** (GPU-driven LRU + zero-copy fetch, 1 CUDA graph / token) | 20 % | 2.770 | 1.947 | **1.42x** (1.41–1.43) | 20.39 | 10.24 | 1.99x | 361 -> 514 |
| **low-overhead** (GPU-driven LRU + zero-copy fetch, 1 CUDA graph / token) | 25 % | 2.539 | 1.729 | **1.47x** (1.46–1.47) | 17.54 | 7.71 | 2.28x | 394 -> 578 |
| host-driven (1 sync / layer, Python LRU, `cudaMemcpyAsync`) | 20 % | 3.851 | 3.000 | **1.28x** (1.25–1.33) | 20.39 | 10.24 | 1.99x | 260 -> 333 |
| host-driven (1 sync / layer, Python LRU, `cudaMemcpyAsync`) | 25 % | 3.583 | 2.816 | **1.27x** (1.26–1.29) | 17.54 | 7.71 | 2.28x | 279 -> 355 |

## T7. End-to-end decoding per seed

| seed | engine | cache | baseline ms/token (median; 3 runs) | FS-CIL ms/token (median; 3 runs) | speed-up | expert loads / token (base / FS) |
|---|---|---|---|---|---|---|
| s0 | resident | — | 1.036 (1.036, 1.029, 1.037) | 1.041 (1.043, 1.031, 1.041) | 1.00x | 0.00 / 0.00 |
| s0 | zc | 20 % | 2.765 (2.765, 2.770, 2.759) | 1.938 (1.938, 1.936, 1.938) | 1.43x | 14.51 / 7.17 |
| s0 | zc | 25 % | 2.545 (2.545, 2.545, 2.537) | 1.728 (1.726, 1.728, 1.733) | 1.47x | 12.54 / 5.45 |
| s0 | dma | 20 % | 3.776 (3.784, 3.756, 3.776) | 3.014 (2.900, 3.014, 3.065) | 1.25x | 14.51 / 7.17 |
| s0 | dma | 25 % | 3.548 (3.538, 3.548, 3.605) | 2.785 (2.758, 2.785, 2.810) | 1.27x | 12.54 / 5.45 |
| s1 | resident | — | 1.033 (1.026, 1.033, 1.034) | 1.030 (1.032, 1.030, 1.026) | 1.00x | 0.00 / 0.00 |
| s1 | zc | 20 % | 2.770 (2.771, 2.764, 2.770) | 1.941 (1.941, 1.941, 1.942) | 1.43x | 14.51 / 7.38 |
| s1 | zc | 25 % | 2.536 (2.536, 2.536, 2.528) | 1.731 (1.731, 1.730, 1.731) | 1.46x | 12.46 / 5.56 |
| s1 | dma | 20 % | 3.864 (3.783, 3.864, 3.926) | 2.904 (2.904, 2.883, 2.929) | 1.33x | 14.51 / 7.38 |
| s1 | dma | 25 % | 3.546 (3.546, 3.641, 3.545) | 2.817 (2.777, 3.018, 2.817) | 1.26x | 12.46 / 5.56 |
| s2 | resident | — | 1.032 (1.032, 1.036, 1.028) | 1.055 (1.063, 1.033, 1.055) | 0.98x | 0.00 / 0.00 |
| s2 | zc | 20 % | 2.775 (2.775, 2.776, 2.762) | 1.962 (1.971, 1.962, 1.948) | 1.41x | 14.47 / 7.30 |
| s2 | zc | 25 % | 2.537 (2.520, 2.540, 2.537) | 1.727 (1.750, 1.727, 1.723) | 1.47x | 12.40 / 5.43 |
| s2 | dma | 20 % | 3.912 (3.912, 3.868, 3.994) | 3.081 (3.095, 3.081, 3.023) | 1.27x | 14.47 / 7.30 |
| s2 | dma | 25 % | 3.657 (3.618, 3.657, 3.658) | 2.845 (2.972, 2.845, 2.730) | 1.29x | 12.40 / 5.43 |

## T8. Where the time goes (low-overhead engine)

| model | cache | compute floor (all resident) ms | offloaded (zc) ms | added by offloading ms | share of token time | effective fetch bandwidth |
|---|---|---|---|---|---|---|
| `baseline_350m_s0` | 20 % | 1.036 | 2.765 | 1.729 | 63 % | 12.4 GB/s |
| `baseline_350m_s0` | 25 % | 1.036 | 2.545 | 1.509 | 59 % | 12.3 GB/s |
| `fscil_350m_s0` | 20 % | 1.041 | 1.938 | 0.897 | 46 % | 11.8 GB/s |
| `fscil_350m_s0` | 25 % | 1.041 | 1.728 | 0.687 | 40 % | 11.7 GB/s |
| `baseline_350m_s1` | 20 % | 1.033 | 2.770 | 1.737 | 63 % | 12.3 GB/s |
| `baseline_350m_s1` | 25 % | 1.033 | 2.536 | 1.502 | 59 % | 12.2 GB/s |
| `fscil_350m_s1` | 20 % | 1.030 | 1.941 | 0.911 | 47 % | 11.9 GB/s |
| `fscil_350m_s1` | 25 % | 1.030 | 1.731 | 0.701 | 41 % | 11.7 GB/s |
| `baseline_350m_s2` | 20 % | 1.032 | 2.775 | 1.742 | 63 % | 12.2 GB/s |
| `baseline_350m_s2` | 25 % | 1.032 | 2.537 | 1.505 | 59 % | 12.2 GB/s |
| `fscil_350m_s2` | 20 % | 1.055 | 1.962 | 0.907 | 46 % | 11.9 GB/s |
| `fscil_350m_s2` | 25 % | 1.055 | 1.727 | 0.672 | 39 % | 11.9 GB/s |

## T9. Cache-biased routing policy (δ = 0.5)

| model (mean s0–s2) | engine | cache | expert loads / token (δ=0 -> δ=0.5) | MiB / token (δ=0.5) | ms / token (δ=0 -> δ=0.5) | speed-up vs baseline δ=0 | PPL change vs δ=0 (bench tokens only) | vs `eval_policy.py`: min routing agreement / max PPL diff |
|---|---|---|---|---|---|---|---|---|
| baseline | low-overhead | 20 % | 14.50 -> 9.29 | 13.07 | 2.770 -> **2.180** | 1.27x | +0.08 % | 99.12 % / 0.09 % |
| FS-CIL | low-overhead | 20 % | 7.28 -> 4.57 | 6.43 | 1.947 -> **1.631** | 1.70x | +0.55 % | 99.00 % / 0.13 % |
| baseline | low-overhead | 25 % | 12.47 -> 7.20 | 10.13 | 2.539 -> **1.928** | 1.32x | +0.22 % | 98.93 % / 0.09 % |
| FS-CIL | low-overhead | 25 % | 5.48 -> 3.28 | 4.62 | 1.729 -> **1.470** | 1.73x | +0.73 % | 99.41 % / 0.08 % |
| baseline | host-driven | 20 % | 14.50 -> 9.29 | 13.07 | 3.851 -> **3.169** | 1.22x | +0.08 % | 99.12 % / 0.09 % |
| FS-CIL | host-driven | 20 % | 7.28 -> 4.57 | 6.43 | 3.000 -> **2.580** | 1.49x | +0.55 % | 99.00 % / 0.13 % |
| baseline | host-driven | 25 % | 12.47 -> 7.20 | 10.13 | 3.583 -> **2.895** | 1.24x | +0.22 % | 98.93 % / 0.09 % |
| FS-CIL | host-driven | 25 % | 5.48 -> 3.28 | 4.62 | 2.816 -> **2.452** | 1.46x | +0.73 % | 99.41 % / 0.08 % |

## T11. Engine validation

| engine mode | δ | configs | miss count == `eval_frozen.lru_stack_distance` on the engine's routing | min top-2 routing agreement | max abs PPL diff | reference |
|---|---|---|---|---|---|---|
| dma | 0.0 | 12 | 12/12 | 99.53 % | 0.157 % | `eval_frozen` forward (bf16) |
| dma | 0.5 | 12 | 12/12 | 98.93 % | 0.129 % | `eval_policy.forward_policy` (bf16) |
| replay_dma | 0.0 | 12 | 12/12 | — | — | `eval_frozen` forward (bf16) |
| replay_zc | 0.0 | 12 | 12/12 | — | — | `eval_frozen` forward (bf16) |
| resident | 0.0 | 6 | — | 99.53 % | 0.157 % | `eval_frozen` forward (bf16) |
| zc | 0.0 | 12 | 12/12 | 99.53 % | 0.157 % | `eval_frozen` forward (bf16) |
| zc | 0.5 | 12 | 12/12 | 98.93 % | 0.129 % | `eval_policy.forward_policy` (bf16) |

## T10. MoE-only trace replay (scope of `offload_bench.py`)

| MoE-only trace replay (attention / dense excluded) | cache | baseline MoE ms / token | FS-CIL MoE ms / token | speed-up | n |
|---|---|---|---|---|---|
| `offload_bench.py` (original, unmodified) — training machine (RTX PRO 6000 96 GB; PCIe link not recorded) | 20 % | 2.03 | 1.57 | 1.30x | 2 |
| `offload_bench.py` (original, unmodified) — **RTX 4060 Ti** | 20 % | 5.30 | 3.93 | **1.35x** | 6 + 6 runs (3 seeds x 2 repetitions) |
| low-overhead replay, zero-copy (1 CUDA graph / token) — RTX 4060 Ti | 20 % | 1.97 | 1.16 | **1.69x** | 3 seeds |
| low-overhead replay, `cudaMemcpyAsync` schedule — RTX 4060 Ti | 20 % | 2.02 | 1.18 | 1.71x | 3 seeds |
| *(bytes moved: baseline / FS-CIL MiB per token)* | 20 % | 20.39 | 10.25 | byte ratio 1.99x |  |
| `offload_bench.py` (original, unmodified) — training machine (RTX PRO 6000 96 GB; PCIe link not recorded) | 25 % | 1.90 | 1.44 | 1.32x | 2 |
| `offload_bench.py` (original, unmodified) — **RTX 4060 Ti** | 25 % | 4.92 | 3.60 | **1.37x** | 6 + 6 runs (3 seeds x 2 repetitions) |
| low-overhead replay, zero-copy (1 CUDA graph / token) — RTX 4060 Ti | 25 % | 1.74 | 0.95 | **1.83x** | 3 seeds |
| low-overhead replay, `cudaMemcpyAsync` schedule — RTX 4060 Ti | 25 % | 1.78 | 0.97 | 1.84x | 3 seeds |
| *(bytes moved: baseline / FS-CIL MiB per token)* | 25 % | 17.54 | 7.71 | byte ratio 2.27x |  |

## T12. `offload_bench.py` raw runs on the RTX 4060 Ti

| checkpoint | cache | run | expert loads / token | MiB / token | MoE ms / token |
|---|---|---|---|---|---|
| `baseline_350m_s0` | 20 % | 0 | 14.52 | 20.42 | 5.139 |
| `baseline_350m_s0` | 20 % | 1 | 14.52 | 20.42 | 5.395 |
| `fscil_350m_s0` | 20 % | 0 | 7.18 | 10.10 | 3.850 |
| `fscil_350m_s0` | 20 % | 1 | 7.18 | 10.10 | 4.056 |
| `baseline_350m_s1` | 20 % | 0 | 14.52 | 20.41 | 5.225 |
| `baseline_350m_s1` | 20 % | 1 | 14.52 | 20.41 | 5.426 |
| `fscil_350m_s1` | 20 % | 0 | 7.39 | 10.39 | 3.923 |
| `fscil_350m_s1` | 20 % | 1 | 7.39 | 10.39 | 4.068 |
| `baseline_350m_s2` | 20 % | 0 | 14.47 | 20.35 | 5.239 |
| `baseline_350m_s2` | 20 % | 1 | 14.47 | 20.35 | 5.360 |
| `fscil_350m_s2` | 20 % | 0 | 7.30 | 10.27 | 3.813 |
| `fscil_350m_s2` | 20 % | 1 | 7.30 | 10.27 | 3.898 |
| `baseline_350m_s0` | 25 % | 0 | 12.56 | 17.66 | 5.018 |
| `baseline_350m_s0` | 25 % | 1 | 12.56 | 17.66 | 4.908 |
| `fscil_350m_s0` | 25 % | 0 | 5.45 | 7.67 | 3.679 |
| `fscil_350m_s0` | 25 % | 1 | 5.45 | 7.67 | 3.537 |
| `baseline_350m_s1` | 25 % | 0 | 12.46 | 17.53 | 5.017 |
| `baseline_350m_s1` | 25 % | 1 | 12.46 | 17.53 | 4.848 |
| `fscil_350m_s1` | 25 % | 0 | 5.57 | 7.83 | 3.635 |
| `fscil_350m_s1` | 25 % | 1 | 5.57 | 7.83 | 3.534 |
| `baseline_350m_s2` | 25 % | 0 | 12.41 | 17.45 | 4.865 |
| `baseline_350m_s2` | 25 % | 1 | 12.41 | 17.45 | 4.837 |
| `fscil_350m_s2` | 25 % | 0 | 5.43 | 7.64 | 3.696 |
| `fscil_350m_s2` | 25 % | 1 | 5.43 | 7.64 | 3.512 |

## T13. Host-driven rows: main run vs. quiet re-run

| engine | δ | cache | model | main run ms / token: mean (range over seeds) | quiet re-run ms / token (used in the tables) |
|---|---|---|---|---|---|
| host-driven | 0.0 | 20 % | baseline | 3.938 (3.77–4.26) | 3.851 (3.78–3.91) |
| host-driven | 0.0 | 20 % | FS-CIL | 3.219 (2.95–3.52) | 3.000 (2.90–3.08) |
| host-driven | 0.0 | 25 % | baseline | 3.702 (3.54–4.02) | 3.583 (3.55–3.66) |
| host-driven | 0.0 | 25 % | FS-CIL | 2.936 (2.72–3.11) | 2.816 (2.79–2.85) |
| host-driven | 0.5 | 20 % | baseline | 3.511 (3.35–3.82) | 3.169 (3.15–3.20) |
| host-driven | 0.5 | 20 % | FS-CIL | 3.308 (2.91–3.67) | 2.580 (2.54–2.62) |
| host-driven | 0.5 | 25 % | baseline | 3.366 (3.20–3.69) | 2.895 (2.88–2.92) |
| host-driven | 0.5 | 25 % | FS-CIL | 3.149 (2.84–3.47) | 2.452 (2.42–2.51) |
| MoE-only replay, `cudaMemcpyAsync` | 0.0 | 20 % | baseline | 2.037 (2.04–2.04) | 2.017 (2.01–2.02) |
| MoE-only replay, `cudaMemcpyAsync` | 0.0 | 20 % | FS-CIL | 1.185 (1.17–1.19) | 1.179 (1.16–1.20) |
| MoE-only replay, `cudaMemcpyAsync` | 0.0 | 25 % | baseline | 1.807 (1.79–1.83) | 1.783 (1.78–1.79) |
| MoE-only replay, `cudaMemcpyAsync` | 0.0 | 25 % | FS-CIL | 0.976 (0.97–0.98) | 0.969 (0.96–0.98) |

## T14. Streaming latency check (sequence 0)

| model | engine | cache | sequence 0, tokens enqueued back to back: ms / token (median of 3) | sequence 0, device sync after every token: ms / token (median of 3) | difference |
|---|---|---|---|---|---|
| `baseline_350m_s0` | all resident | — | 1.048 | 1.068 | +1.9 % |
| `baseline_350m_s0` | low-overhead | 20 % | 2.653 | 2.662 | +0.3 % |
| `baseline_350m_s0` | low-overhead | 25 % | 2.439 | 2.515 | +3.1 % |
| `baseline_350m_s0` | host-driven | 20 % | 3.787 | 3.790 | +0.1 % |
| `baseline_350m_s0` | host-driven | 25 % | 3.629 | 3.451 | -4.9 % |
| `fscil_350m_s0` | all resident | — | 1.033 | 1.049 | +1.6 % |
| `fscil_350m_s0` | low-overhead | 20 % | 1.848 | 1.872 | +1.3 % |
| `fscil_350m_s0` | low-overhead | 25 % | 1.695 | 1.688 | -0.4 % |
| `fscil_350m_s0` | host-driven | 20 % | 2.843 | 2.850 | +0.3 % |
| `fscil_350m_s0` | host-driven | 25 % | 2.632 | 2.611 | -0.8 % |

## TTRUNC. Truncation control

| code starts | context before it | sequences | PPL of code tokens 0–15: baseline / FS-CIL | FS-CIL vs baseline, code tokens 0–15 (seeds s0, s1, s2) | FS-CIL vs baseline, code tokens 16–63 (seeds s0, s1, s2) | FS-CIL vs baseline, code tokens 64–127 (seeds s0, s1, s2) |
|---|---|---|---|---|---|---|
| mid-file | A: prose + EOS (as in the cross stream) | 511 | 127.4 / 145.4 | **+14.1 %** (+15.9, +16.9, +9.7) | **+1.4 %** (+1.3, +1.7, +1.2) | **+0.9 %** (+0.3, +1.6, +0.8) |
| mid-file | B: unrelated code + EOS (no domain switch) | 511 | 117.5 / 127.7 | **+8.8 %** (+18.0, +3.2, +5.7) | **+2.9 %** (+2.7, +3.1, +3.0) | **+1.2 %** (+0.6, +2.0, +1.1) |
| mid-file | C: nothing (EOS only) | 511 | 103.5 / 117.5 | **+13.6 %** (+22.4, +9.7, +9.1) | **+2.1 %** (+1.8, +2.2, +2.2) | **+1.1 %** (+0.4, +1.7, +1.3) |
| mid-file | D: its own preceding code (no cut, no switch) | 511 | 5.4 / 5.4 | **±0.0 %** (-0.2, -0.2, +0.4) | **+0.7 %** (±0.0, +1.1, +1.0) | **+0.7 %** (+0.2, +0.6, +1.4) |
| file start | E: prose + EOS (domain switch, no cut) | 699 | 11.2 / 11.3 | **+0.8 %** (-0.4, +1.4, +1.4) | **+0.9 %** (+0.2, +1.3, +1.4) | **+0.9 %** (+0.3, +1.1, +1.2) |
| file start | F: nothing (EOS only) | 699 | 11.4 / 11.5 | **+1.3 %** (-1.4, +5.0, +0.5) | **+1.1 %** (+0.5, +1.2, +1.5) | **+0.9 %** (+0.2, +1.1, +1.3) |
| file start | G: the preceding file(s) + EOS, as in the stream (no switch) | 699 | 11.3 / 11.4 | **+0.9 %** (-0.2, +2.4, +0.7) | **+1.0 %** (+0.5, +1.2, +1.2) | **+0.9 %** (+0.3, +1.1, +1.3) |

## T15. Tests on this GPU

| test file | what | tests | result |
|---|---|---|---|
| `tests/test_record.py` | audit package: the records re-aggregate to the published tables; a modified metric is rejected (CPU) | 4 | all pass |
| `tests/test_rerun.py` | audit package: frozen-evaluator hash, publishing of evaluations, tok/s windows, queue restart (CPU; the queue test needs Bash) | 7 | all pass |
| `tests/test_cuda.py` | audit package: frozen LRU simulator vs. the training LRU mask; fp32 router forward on the normal and detached path (CUDA; skipped in the package) | 2 | all pass |
| `tests/test_rerun_e2e.py` | added: the 12 regression checks of this verification, ported to `rerun/`: `train.py` in a sandbox (CUDA) and `queue_runner.py` (Bash) | 12 | all pass |
| `tests/test_router_fp32.py` | added: router precision under bf16 autocast, forward and backward, eager and `torch.compile` (CUDA) | 4 | all pass |

29 tests in 37 s (NVIDIA GeForce RTX 4060 Ti (8 GiB), Python 3.12.3, torch 2.14.1+cu130, Windows 11, run from Git Bash).

## T16. Joint hit rate of the two selected experts (cross stream)

| checkpoint | C = 6: top-1 / top-2 expert hit % | C = 6: both hit % | C = 6: both miss % | C = 8: top-1 / top-2 hit % | C = 8: both hit % | C = 8: both miss % | mean 2nd gate |
|---|---|---|---|---|---|---|---|
| 135 M baseline s0 (`baseline_small_s0`) | 44.4 / 33.0 | **15.9** | 38.5 | 53.9 / 41.2 | **23.8** | 28.7 | 0.283 |
| 135 M FS-CIL s0 (`fscil_small_s0`) | 75.0 / 75.2 | **54.8** | 4.6 | 82.7 / 82.6 | **67.7** | 2.4 | 0.286 |
| 350 M baseline s0 (`baseline_350m_s0`) | 44.7 / 34.5 | **17.0** | 37.7 | 53.4 / 42.7 | **24.6** | 28.6 | 0.278 |
| 350 M FS-CIL s0 (`fscil_350m_s0`) | 72.1 / 76.0 | **52.7** | 4.6 | 79.7 / 82.8 | **65.1** | 2.5 | 0.277 |
| 350 M baseline s1 (`baseline_350m_s1`) | 44.6 / 34.5 | **16.7** | 37.5 | 53.5 / 42.6 | **24.4** | 28.3 | 0.275 |
| 350 M FS-CIL s1 (`fscil_350m_s1`) | 69.7 / 76.6 | **50.8** | 4.6 | 77.7 / 83.2 | **63.4** | 2.5 | 0.270 |
| 350 M baseline s2 (`baseline_350m_s2`) | 44.8 / 34.7 | **17.0** | 37.5 | 53.6 / 42.8 | **24.8** | 28.3 | 0.276 |
| 350 M FS-CIL s2 (`fscil_350m_s2`) | 72.0 / 76.4 | **53.0** | 4.6 | 79.9 / 83.4 | **65.8** | 2.5 | 0.278 |

The two rows of cycle 21 that are released checkpoints, measured here / as logged in cycle 21 (C = 6, layers 1–7):

| cycle-21 row | mean 2nd gate | top-1 expert hit | top-2 expert hit | both miss |
|---|---|---|---|---|
| base_s0 = `baseline_small_s0` | 0.283 / 0.283 | 0.28–0.66 / 0.28–0.66 | 0.24–0.40 / 0.24–0.40 | 0.22–0.56 / 0.22–0.56 |
| FS-CIL s0 (`f1_b1_L17_fl`) = `fscil_small_s0` | 0.286 / 0.286 | 0.64–0.85 / 0.64–0.85 | **0.67–0.79 / 0.67–0.77** | 0.03–0.06 / 0.03–0.06 |

## Environment

```
{
 "gpu_smi": "NVIDIA GeForce RTX 4060 Ti, 610.88, 4, 8, 8188 MiB, 3105 MHz, 9001 MHz",
 "cpu": "13th Gen Intel(R) Core(TM) i5-13400F",
 "ram": "32 GB",
 "os": "Windows-11-10.0.26300-SP0",
 "python": "3.12.3",
 "torch": "2.14.1+cu130",
 "cuda": "13.0",
 "triton": "3.8.0"
}
```
