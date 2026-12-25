Reference: `runs/base_s0/eval.json`

| metric | reference (training GPU) | eval_baseline_small_s0_fp32.json | Δ |
|---|---|---|---|
| prose.val_loss | 4.07922 | 4.0792 | -2.40e-05 (-0.001 %) |
| prose.val_ppl | 59.0996 | 59.0982 | -1.42e-03 (-0.002 %) |
| prose.miss@15 | 0.682476 | 0.682484 | +7.75e-06 (+0.001 %) |
| prose.miss@20 | 0.635068 | 0.635062 | -6.23e-06 (-0.001 %) |
| prose.miss@25 | 0.549319 | 0.549326 | +6.97e-06 (+0.001 %) |
| prose.miss@35 | 0.438057 | 0.438061 | +4.11e-06 (+0.001 %) |
| prose.unique_per_seq | 31.6792 | 31.6797 | +4.88e-04 (+0.002 %) |
| prose.unique_per_128win | 29.3754 | 29.376 | +6.18e-04 (+0.002 %) |
| prose.switch_rate | 0.972287 | 0.972285 | -2.15e-06 (-0.000 %) |
| code.val_loss | 2.12288 | 2.1229 | +1.62e-05 (+0.001 %) |
| code.val_ppl | 8.35518 | 8.35531 | +1.35e-04 (+0.002 %) |
| code.miss@15 | 0.591061 | 0.591065 | +4.26e-06 (+0.001 %) |
| code.miss@20 | 0.537533 | 0.537533 | -1.19e-07 (-0.000 %) |
| code.miss@25 | 0.445119 | 0.445127 | +8.20e-06 (+0.002 %) |
| code.miss@35 | 0.330019 | 0.330031 | +1.20e-05 (+0.004 %) |
| code.unique_per_seq | 31.1092 | 31.1102 | +9.77e-04 (+0.003 %) |
| code.unique_per_128win | 26.1343 | 26.1349 | +5.65e-04 (+0.002 %) |
| code.switch_rate | 0.97064 | 0.970641 | +1.79e-07 (+0.000 %) |
| cross.val_loss | 3.57541 | 3.57536 | -4.95e-05 (-0.001 %) |
| cross.val_ppl | 35.7092 | 35.7075 | -1.77e-03 (-0.005 %) |
| cross.miss@15 | 0.656845 | 0.656857 | +1.25e-05 (+0.002 %) |
| cross.miss@20 | 0.607652 | 0.607663 | +1.08e-05 (+0.002 %) |
| cross.miss@25 | 0.519755 | 0.519774 | +1.88e-05 (+0.004 %) |
| cross.miss@35 | 0.408148 | 0.408168 | +1.98e-05 (+0.005 %) |
| cross.unique_per_seq | 31.9387 | 31.9386 | -1.22e-04 (-0.000 %) |
| cross.unique_per_128win | 29.1321 | 29.1325 | +4.12e-04 (+0.001 %) |
| cross.switch_rate | 0.973228 | 0.973236 | +8.05e-06 (+0.001 %) |
| cross.prose_seg_ppl | 66.7711 | 66.7684 | -2.70e-03 (-0.004 %) |
| cross.code_seg_ppl | 10.2507 | 10.25 | -6.91e-04 (-0.007 %) |
| cross.miss@20_after_switch64 | 0.600214 | 0.600204 | -9.06e-06 (-0.002 %) |
| cross.miss@20_steady | 0.608715 | 0.608729 | +1.36e-05 (+0.002 %) |
| cross.miss@25_after_switch64 | 0.513085 | 0.513147 | +6.25e-05 (+0.012 %) |
| cross.miss@25_steady | 0.520708 | 0.520721 | +1.26e-05 (+0.002 %) |
| avg_miss@20 | 0.593418 | 0.593419 | +1.50e-06 (+0.000 %) |
| avg_miss@25 | 0.504731 | 0.504742 | +1.13e-05 (+0.002 %) |
| dead_experts | 0 | 0 | +0 |
| zero_load_experts | 0 | 0 | +0 |
| load_share_min_over_uniform | 0.157846 | 0.157834 | -1.22e-05 (-0.008 %) |
| load_share_max_over_uniform | 3.9959 | 3.99583 | -7.32e-05 (-0.002 %) |
| load_entropy_norm | 0.96151 | 0.96151 | -3.58e-07 (-0.000 %) |
| per_layer_dead | [0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0] | same |
| prose.per_layer_miss@20 max|diff| | — | 4.27e-05 |  |
| prose.per_layer_miss@25 max|diff| | — | 3.46e-05 |  |
| code.per_layer_miss@20 max|diff| | — | 4.32e-05 |  |
| code.per_layer_miss@25 max|diff| | — | 5.22e-05 |  |
| cross.per_layer_miss@20 max|diff| | — | 6.63e-05 |  |
| cross.per_layer_miss@25 max|diff| | — | 9.30e-05 |  |

`eval_baseline_small_s0_fp32.json`: max |PPL diff| = 0.0050 %, max |miss diff| = 0.00002 (abs), dead experts 0 vs 0, evaluator sha256 identical, data sha256 identical.
