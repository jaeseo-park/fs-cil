Reference: `runs/base_big_s2/eval.json`

| metric | reference (training GPU) | eval_baseline_350m_s2_fp32.json | Δ |
|---|---|---|---|
| prose.val_loss | 3.72567 | 3.72565 | -2.02e-05 (-0.001 %) |
| prose.val_ppl | 41.499 | 41.4982 | -8.37e-04 (-0.002 %) |
| prose.miss@15 | 0.67848 | 0.678484 | +3.93e-06 (+0.001 %) |
| prose.miss@20 | 0.634023 | 0.634024 | +1.57e-06 (+0.000 %) |
| prose.miss@25 | 0.552286 | 0.552297 | +1.08e-05 (+0.002 %) |
| prose.miss@35 | 0.444432 | 0.44444 | +7.61e-06 (+0.002 %) |
| prose.unique_per_seq | 31.7669 | 31.7671 | +2.44e-04 (+0.001 %) |
| prose.unique_per_128win | 29.5263 | 29.5265 | +1.77e-04 (+0.001 %) |
| prose.switch_rate | 0.971709 | 0.971712 | +3.34e-06 (+0.000 %) |
| code.val_loss | 1.82104 | 1.82102 | -1.79e-05 (-0.001 %) |
| code.val_ppl | 6.17829 | 6.17818 | -1.11e-04 (-0.002 %) |
| code.miss@15 | 0.566663 | 0.566663 | +2.38e-07 (+0.000 %) |
| code.miss@20 | 0.515847 | 0.515848 | +4.37e-07 (+0.000 %) |
| code.miss@25 | 0.426311 | 0.426314 | +3.02e-06 (+0.001 %) |
| code.miss@35 | 0.315528 | 0.315535 | +7.73e-06 (+0.002 %) |
| code.unique_per_seq | 31.2345 | 31.2337 | -8.14e-04 (-0.003 %) |
| code.unique_per_128win | 26.2166 | 26.2163 | -3.05e-04 (-0.001 %) |
| code.switch_rate | 0.959946 | 0.959938 | -8.52e-06 (-0.001 %) |
| cross.val_loss | 3.2508 | 3.25082 | +1.61e-05 (+0.000 %) |
| cross.val_ppl | 25.811 | 25.8114 | +4.16e-04 (+0.002 %) |
| cross.miss@15 | 0.64678 | 0.646772 | -8.86e-06 (-0.001 %) |
| cross.miss@20 | 0.600641 | 0.600639 | -2.15e-06 (-0.000 %) |
| cross.miss@25 | 0.516594 | 0.516585 | -9.26e-06 (-0.002 %) |
| cross.miss@35 | 0.408565 | 0.408569 | +4.25e-06 (+0.001 %) |
| cross.unique_per_seq | 31.9679 | 31.9681 | +2.44e-04 (+0.001 %) |
| cross.unique_per_128win | 29.2795 | 29.28 | +4.88e-04 (+0.002 %) |
| cross.switch_rate | 0.969435 | 0.969436 | +1.01e-06 (+0.000 %) |
| cross.prose_seg_ppl | 47.1886 | 47.19 | +1.45e-03 (+0.003 %) |
| cross.code_seg_ppl | 7.74947 | 7.74937 | -1.01e-04 (-0.001 %) |
| cross.miss@20_after_switch64 | 0.592192 | 0.592154 | -3.78e-05 (-0.006 %) |
| cross.miss@20_steady | 0.601848 | 0.601851 | +2.98e-06 (+0.000 %) |
| cross.miss@25_after_switch64 | 0.509658 | 0.509623 | -3.49e-05 (-0.007 %) |
| cross.miss@25_steady | 0.517585 | 0.51758 | -5.60e-06 (-0.001 %) |
| avg_miss@20 | 0.583504 | 0.583504 | -4.64e-08 (-0.000 %) |
| avg_miss@25 | 0.498397 | 0.498399 | +1.52e-06 (+0.000 %) |
| dead_experts | 0 | 0 | +0 |
| zero_load_experts | 0 | 0 | +0 |
| load_share_min_over_uniform | 0.203046 | 0.203116 | +7.02e-05 (+0.035 %) |
| load_share_max_over_uniform | 4.69229 | 4.69208 | -2.07e-04 (-0.004 %) |
| load_entropy_norm | 0.971019 | 0.971018 | -2.98e-07 (-0.000 %) |
| per_layer_dead | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | same |
| prose.per_layer_miss@20 max|diff| | — | 5.13e-05 |  |
| prose.per_layer_miss@25 max|diff| | — | 4.41e-05 |  |
| code.per_layer_miss@20 max|diff| | — | 6.96e-05 |  |
| code.per_layer_miss@25 max|diff| | — | 5.22e-05 |  |
| cross.per_layer_miss@20 max|diff| | — | 6.15e-05 |  |
| cross.per_layer_miss@25 max|diff| | — | 8.87e-05 |  |

`eval_baseline_350m_s2_fp32.json`: max |PPL diff| = 0.0020 %, max |miss diff| = 0.00001 (abs), dead experts 0 vs 0, evaluator sha256 identical, data sha256 identical.
