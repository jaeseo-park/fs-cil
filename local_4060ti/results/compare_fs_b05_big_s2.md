Reference: `runs/fs_b05_big_s2/eval.json`

| metric | reference (training GPU) | eval_fscil_b005_350m_s2_fp32.json | Δ |
|---|---|---|---|
| prose.val_loss | 3.72872 | 3.7287 | -2.37e-05 (-0.001 %) |
| prose.val_ppl | 41.626 | 41.625 | -9.88e-04 (-0.002 %) |
| prose.miss@15 | 0.410956 | 0.410956 | -6.76e-07 (-0.000 %) |
| prose.miss@20 | 0.367049 | 0.367052 | +3.50e-06 (+0.001 %) |
| prose.miss@25 | 0.294725 | 0.294716 | -9.26e-06 (-0.003 %) |
| prose.miss@35 | 0.209013 | 0.209002 | -1.09e-05 (-0.005 %) |
| prose.unique_per_seq | 28.3495 | 28.3495 | +4.20e-05 (+0.000 %) |
| prose.unique_per_128win | 22.7807 | 22.7804 | -3.05e-04 (-0.001 %) |
| prose.switch_rate | 0.892777 | 0.89277 | -6.62e-06 (-0.001 %) |
| code.val_loss | 1.83034 | 1.83035 | +1.07e-05 (+0.001 %) |
| code.val_ppl | 6.23598 | 6.23605 | +6.69e-05 (+0.001 %) |
| code.miss@15 | 0.30351 | 0.303503 | -7.55e-06 (-0.002 %) |
| code.miss@20 | 0.24737 | 0.247361 | -8.90e-06 (-0.004 %) |
| code.miss@25 | 0.163578 | 0.163577 | -8.74e-07 (-0.001 %) |
| code.miss@35 | 0.09111 | 0.091109 | -9.54e-07 (-0.001 %) |
| code.unique_per_seq | 23.9278 | 23.9268 | -1.02e-03 (-0.004 %) |
| code.unique_per_128win | 16.7255 | 16.7249 | -5.86e-04 (-0.004 %) |
| code.switch_rate | 0.882349 | 0.882348 | -1.19e-07 (-0.000 %) |
| cross.val_loss | 3.25997 | 3.25999 | +2.04e-05 (+0.001 %) |
| cross.val_ppl | 26.0488 | 26.0494 | +5.31e-04 (+0.002 %) |
| cross.miss@15 | 0.386627 | 0.386628 | +1.79e-06 (+0.000 %) |
| cross.miss@20 | 0.33854 | 0.338546 | +6.83e-06 (+0.002 %) |
| cross.miss@25 | 0.262025 | 0.262022 | -2.58e-06 (-0.001 %) |
| cross.miss@35 | 0.18036 | 0.180358 | -1.99e-06 (-0.001 %) |
| cross.unique_per_seq | 31.3042 | 31.304 | -2.44e-04 (-0.001 %) |
| cross.unique_per_128win | 22.6233 | 22.6236 | +3.05e-04 (+0.001 %) |
| cross.switch_rate | 0.897206 | 0.897216 | +1.02e-05 (+0.001 %) |
| cross.prose_seg_ppl | 47.4304 | 47.4317 | +1.34e-03 (+0.003 %) |
| cross.code_seg_ppl | 7.88449 | 7.88452 | +3.47e-05 (+0.000 %) |
| cross.miss@20_after_switch64 | 0.347583 | 0.347615 | +3.18e-05 (+0.009 %) |
| cross.miss@20_steady | 0.337248 | 0.337251 | +3.25e-06 (+0.001 %) |
| cross.miss@25_after_switch64 | 0.274846 | 0.274836 | -1.02e-05 (-0.004 %) |
| cross.miss@25_steady | 0.260193 | 0.260192 | -1.49e-06 (-0.001 %) |
| avg_miss@20 | 0.317653 | 0.317653 | +4.77e-07 (+0.000 %) |
| avg_miss@25 | 0.240109 | 0.240105 | -4.24e-06 (-0.002 %) |
| dead_experts | 0 | 0 | +0 |
| zero_load_experts | 0 | 0 | +0 |
| load_share_min_over_uniform | 0.291989 | 0.291959 | -3.05e-05 (-0.010 %) |
| load_share_max_over_uniform | 4.37433 | 4.37441 | +7.30e-05 (+0.002 %) |
| load_entropy_norm | 0.966856 | 0.966856 | -4.77e-07 (-0.000 %) |
| per_layer_dead | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | same |
| prose.per_layer_miss@20 max|diff| | — | 4.24e-05 |  |
| prose.per_layer_miss@25 max|diff| | — | 4.60e-05 |  |
| code.per_layer_miss@20 max|diff| | — | 4.15e-05 |  |
| code.per_layer_miss@25 max|diff| | — | 4.77e-05 |  |
| cross.per_layer_miss@20 max|diff| | — | 4.72e-05 |  |
| cross.per_layer_miss@25 max|diff| | — | 3.10e-05 |  |

`eval_fscil_b005_350m_s2_fp32.json`: max |PPL diff| = 0.0024 %, max |miss diff| = 0.00001 (abs), dead experts 0 vs 0, evaluator sha256 identical, data sha256 identical.
