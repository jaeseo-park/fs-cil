Reference: `runs/base_big_s1/eval.json`

| metric | reference (training GPU) | eval_baseline_350m_s1_fp32.json | Δ |
|---|---|---|---|
| prose.val_loss | 3.72804 | 3.72803 | -8.29e-06 (-0.000 %) |
| prose.val_ppl | 41.5974 | 41.597 | -3.45e-04 (-0.001 %) |
| prose.miss@15 | 0.676512 | 0.676506 | -5.72e-06 (-0.001 %) |
| prose.miss@20 | 0.632691 | 0.632689 | -1.97e-06 (-0.000 %) |
| prose.miss@25 | 0.551873 | 0.551867 | -6.28e-06 (-0.001 %) |
| prose.miss@35 | 0.444776 | 0.444767 | -8.40e-06 (-0.002 %) |
| prose.unique_per_seq | 31.7666 | 31.7663 | -2.84e-04 (-0.001 %) |
| prose.unique_per_128win | 29.5031 | 29.5026 | -4.98e-04 (-0.002 %) |
| prose.switch_rate | 0.972885 | 0.972884 | -2.38e-07 (-0.000 %) |
| code.val_loss | 1.82019 | 1.82019 | +3.94e-06 (+0.000 %) |
| code.val_ppl | 6.17303 | 6.17305 | +2.43e-05 (+0.000 %) |
| code.miss@15 | 0.570798 | 0.570793 | -4.21e-06 (-0.001 %) |
| code.miss@20 | 0.519343 | 0.519339 | -3.38e-06 (-0.001 %) |
| code.miss@25 | 0.42946 | 0.429456 | -3.97e-06 (-0.001 %) |
| code.miss@35 | 0.317627 | 0.317628 | +7.95e-07 (+0.000 %) |
| code.unique_per_seq | 31.2 | 31.2003 | +3.26e-04 (+0.001 %) |
| code.unique_per_128win | 26.1444 | 26.1444 | -2.48e-05 (-0.000 %) |
| code.switch_rate | 0.96133 | 0.961326 | -4.23e-06 (-0.000 %) |
| cross.val_loss | 3.25372 | 3.25371 | -9.84e-06 (-0.000 %) |
| cross.val_ppl | 25.8863 | 25.8861 | -2.55e-04 (-0.001 %) |
| cross.miss@15 | 0.648904 | 0.648912 | +7.43e-06 (+0.001 %) |
| cross.miss@20 | 0.602666 | 0.602681 | +1.47e-05 (+0.002 %) |
| cross.miss@25 | 0.518552 | 0.518561 | +8.78e-06 (+0.002 %) |
| cross.miss@35 | 0.410069 | 0.410069 | -5.56e-07 (-0.000 %) |
| cross.unique_per_seq | 31.9742 | 31.9742 | +0.00e+00 (+0.000 %) |
| cross.unique_per_128win | 29.2837 | 29.2839 | +1.13e-04 (+0.000 %) |
| cross.switch_rate | 0.972355 | 0.972361 | +6.20e-06 (+0.001 %) |
| cross.prose_seg_ppl | 47.4308 | 47.4299 | -9.71e-04 (-0.002 %) |
| cross.code_seg_ppl | 7.73799 | 7.73808 | +8.82e-05 (+0.001 %) |
| cross.miss@20_after_switch64 | 0.59497 | 0.594989 | +1.97e-05 (+0.003 %) |
| cross.miss@20_steady | 0.603766 | 0.60378 | +1.39e-05 (+0.002 %) |
| cross.miss@25_after_switch64 | 0.512414 | 0.512428 | +1.43e-05 (+0.003 %) |
| cross.miss@25_steady | 0.519429 | 0.519437 | +7.99e-06 (+0.002 %) |
| avg_miss@20 | 0.5849 | 0.584903 | +3.12e-06 (+0.001 %) |
| avg_miss@25 | 0.499962 | 0.499961 | -4.90e-07 (-0.000 %) |
| dead_experts | 0 | 0 | +0 |
| zero_load_experts | 0 | 0 | +0 |
| load_share_min_over_uniform | 0.15029 | 0.150311 | +2.14e-05 (+0.014 %) |
| load_share_max_over_uniform | 4.79495 | 4.79475 | -1.96e-04 (-0.004 %) |
| load_entropy_norm | 0.968648 | 0.968648 | +2.38e-07 (+0.000 %) |
| per_layer_dead | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | same |
| prose.per_layer_miss@20 max|diff| | — | 5.01e-05 |  |
| prose.per_layer_miss@25 max|diff| | — | 3.74e-05 |  |
| code.per_layer_miss@20 max|diff| | — | 3.34e-05 |  |
| code.per_layer_miss@25 max|diff| | — | 4.86e-05 |  |
| cross.per_layer_miss@20 max|diff| | — | 5.77e-05 |  |
| cross.per_layer_miss@25 max|diff| | — | 5.53e-05 |  |

`eval_baseline_350m_s1_fp32.json`: max |PPL diff| = 0.0010 %, max |miss diff| = 0.00001 (abs), dead experts 0 vs 0, evaluator sha256 identical, data sha256 identical.
