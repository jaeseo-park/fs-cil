Reference: `runs/f1_b1_L17_fl/eval.json`

| metric | reference (training GPU) | eval_fscil_small_s0_fp32.json | Δ |
|---|---|---|---|
| prose.val_loss | 4.07287 | 4.07289 | +1.74e-05 (+0.000 %) |
| prose.val_ppl | 58.7254 | 58.7264 | +1.02e-03 (+0.002 %) |
| prose.miss@15 | 0.355324 | 0.355329 | +4.86e-06 (+0.001 %) |
| prose.miss@20 | 0.306494 | 0.306489 | -5.42e-06 (-0.002 %) |
| prose.miss@25 | 0.231125 | 0.231126 | +5.36e-07 (+0.000 %) |
| prose.miss@35 | 0.151706 | 0.151703 | -3.19e-06 (-0.002 %) |
| prose.unique_per_seq | 26.4922 | 26.4928 | +5.49e-04 (+0.002 %) |
| prose.unique_per_128win | 20.0627 | 20.0628 | +1.83e-04 (+0.001 %) |
| prose.switch_rate | 0.864973 | 0.864959 | -1.41e-05 (-0.002 %) |
| code.val_loss | 2.11282 | 2.11283 | +5.27e-06 (+0.000 %) |
| code.val_ppl | 8.27157 | 8.27162 | +4.36e-05 (+0.001 %) |
| code.miss@15 | 0.272684 | 0.272678 | -6.17e-06 (-0.002 %) |
| code.miss@20 | 0.216115 | 0.216107 | -7.48e-06 (-0.003 %) |
| code.miss@25 | 0.137723 | 0.137723 | +0.00e+00 (+0.000 %) |
| code.miss@35 | 0.0803318 | 0.0803343 | +2.56e-06 (+0.003 %) |
| code.unique_per_seq | 22.0484 | 22.0494 | +1.04e-03 (+0.005 %) |
| code.unique_per_128win | 15.2116 | 15.2113 | -2.21e-04 (-0.001 %) |
| code.switch_rate | 0.868437 | 0.868432 | -5.25e-06 (-0.001 %) |
| cross.val_loss | 3.57198 | 3.57201 | +2.95e-05 (+0.001 %) |
| cross.val_ppl | 35.5869 | 35.588 | +1.05e-03 (+0.003 %) |
| cross.miss@15 | 0.34143 | 0.341432 | +1.67e-06 (+0.000 %) |
| cross.miss@20 | 0.290078 | 0.290088 | +1.01e-05 (+0.003 %) |
| cross.miss@25 | 0.213754 | 0.213744 | -1.04e-05 (-0.005 %) |
| cross.miss@35 | 0.140646 | 0.140644 | -2.03e-06 (-0.001 %) |
| cross.unique_per_seq | 30.4012 | 30.401 | -2.44e-04 (-0.001 %) |
| cross.unique_per_128win | 20.4827 | 20.482 | -7.48e-04 (-0.004 %) |
| cross.switch_rate | 0.873529 | 0.873544 | +1.55e-05 (+0.002 %) |
| cross.prose_seg_ppl | 66.4365 | 66.4358 | -6.81e-04 (-0.001 %) |
| cross.code_seg_ppl | 10.2481 | 10.2492 | +1.11e-03 (+0.011 %) |
| cross.miss@20_after_switch64 | 0.312496 | 0.312479 | -1.62e-05 (-0.005 %) |
| cross.miss@20_steady | 0.286875 | 0.286889 | +1.39e-05 (+0.005 %) |
| cross.miss@25_after_switch64 | 0.240454 | 0.240427 | -2.77e-05 (-0.012 %) |
| cross.miss@25_steady | 0.20994 | 0.209932 | -7.90e-06 (-0.004 %) |
| avg_miss@20 | 0.270896 | 0.270895 | -9.24e-07 (-0.000 %) |
| avg_miss@25 | 0.194201 | 0.194197 | -3.28e-06 (-0.002 %) |
| dead_experts | 0 | 0 | +0 |
| zero_load_experts | 0 | 0 | +0 |
| load_share_min_over_uniform | 0.306781 | 0.306638 | -1.43e-04 (-0.047 %) |
| load_share_max_over_uniform | 3.99922 | 3.99944 | +2.17e-04 (+0.005 %) |
| load_entropy_norm | 0.95792 | 0.957918 | -1.73e-06 (-0.000 %) |
| per_layer_dead | [0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0] | same |
| prose.per_layer_miss@20 max|diff| | — | 3.46e-05 |  |
| prose.per_layer_miss@25 max|diff| | — | 2.91e-05 |  |
| code.per_layer_miss@20 max|diff| | — | 2.60e-05 |  |
| code.per_layer_miss@25 max|diff| | — | 4.17e-05 |  |
| cross.per_layer_miss@20 max|diff| | — | 5.29e-05 |  |
| cross.per_layer_miss@25 max|diff| | — | 6.20e-05 |  |

`eval_fscil_small_s0_fp32.json`: max |PPL diff| = 0.0030 %, max |miss diff| = 0.00001 (abs), dead experts 0 vs 0, evaluator sha256 identical, data sha256 identical.
