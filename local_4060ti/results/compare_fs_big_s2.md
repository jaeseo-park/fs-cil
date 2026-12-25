Reference: `runs/fs_big_s2/eval.json`

| metric | reference (training GPU) | eval_fscil_350m_s2_fp32.json | Δ |
|---|---|---|---|
| prose.val_loss | 3.73021 | 3.73019 | -2.31e-05 (-0.001 %) |
| prose.val_ppl | 41.6878 | 41.6869 | -9.62e-04 (-0.002 %) |
| prose.miss@15 | 0.353751 | 0.353743 | -7.55e-06 (-0.002 %) |
| prose.miss@20 | 0.308411 | 0.3084 | -1.12e-05 (-0.004 %) |
| prose.miss@25 | 0.236706 | 0.236697 | -9.16e-06 (-0.004 %) |
| prose.miss@35 | 0.156686 | 0.156682 | -4.25e-06 (-0.003 %) |
| prose.unique_per_seq | 26.1562 | 26.1553 | -8.95e-04 (-0.003 %) |
| prose.unique_per_128win | 20.0576 | 20.0571 | -5.25e-04 (-0.003 %) |
| prose.switch_rate | 0.862943 | 0.862937 | -6.56e-06 (-0.001 %) |
| code.val_loss | 1.83318 | 1.83318 | -1.08e-06 (-0.000 %) |
| code.val_ppl | 6.25377 | 6.25376 | -6.78e-06 (-0.000 %) |
| code.miss@15 | 0.260704 | 0.260693 | -1.08e-05 (-0.004 %) |
| code.miss@20 | 0.206895 | 0.206885 | -9.97e-06 (-0.005 %) |
| code.miss@25 | 0.131211 | 0.131205 | -5.62e-06 (-0.004 %) |
| code.miss@35 | 0.0724729 | 0.0724729 | -7.95e-08 (-0.000 %) |
| code.unique_per_seq | 20.8852 | 20.8839 | -1.26e-03 (-0.006 %) |
| code.unique_per_128win | 14.9473 | 14.9474 | +8.58e-05 (+0.001 %) |
| code.switch_rate | 0.852593 | 0.852581 | -1.21e-05 (-0.001 %) |
| cross.val_loss | 3.26062 | 3.26065 | +2.75e-05 (+0.001 %) |
| cross.val_ppl | 26.0656 | 26.0664 | +7.16e-04 (+0.003 %) |
| cross.miss@15 | 0.335609 | 0.335607 | -2.30e-06 (-0.001 %) |
| cross.miss@20 | 0.28721 | 0.287209 | -4.77e-07 (-0.000 %) |
| cross.miss@25 | 0.213499 | 0.213498 | -1.23e-06 (-0.001 %) |
| cross.miss@35 | 0.139815 | 0.139823 | +8.30e-06 (+0.006 %) |
| cross.unique_per_seq | 30.3108 | 30.3103 | -4.88e-04 (-0.002 %) |
| cross.unique_per_128win | 20.3382 | 20.3387 | +5.80e-04 (+0.003 %) |
| cross.switch_rate | 0.868183 | 0.868188 | +5.72e-06 (+0.001 %) |
| cross.prose_seg_ppl | 47.5038 | 47.5037 | -6.33e-05 (-0.000 %) |
| cross.code_seg_ppl | 7.87541 | 7.87608 | +6.69e-04 (+0.008 %) |
| cross.miss@20_after_switch64 | 0.304024 | 0.303995 | -2.96e-05 (-0.010 %) |
| cross.miss@20_steady | 0.284808 | 0.284812 | +3.67e-06 (+0.001 %) |
| cross.miss@25_after_switch64 | 0.235067 | 0.235036 | -3.15e-05 (-0.013 %) |
| cross.miss@25_steady | 0.210418 | 0.210421 | +3.08e-06 (+0.001 %) |
| avg_miss@20 | 0.267505 | 0.267498 | -7.21e-06 (-0.003 %) |
| avg_miss@25 | 0.193805 | 0.1938 | -5.34e-06 (-0.003 %) |
| dead_experts | 0 | 0 | +0 |
| zero_load_experts | 0 | 0 | +0 |
| load_share_min_over_uniform | 0.25892 | 0.258917 | -3.04e-06 (-0.001 %) |
| load_share_max_over_uniform | 4.69031 | 4.69057 | +2.59e-04 (+0.006 %) |
| load_entropy_norm | 0.964624 | 0.964624 | -2.98e-07 (-0.000 %) |
| per_layer_dead | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | same |
| prose.per_layer_miss@20 max|diff| | — | 4.65e-05 |  |
| prose.per_layer_miss@25 max|diff| | — | 4.79e-05 |  |
| code.per_layer_miss@20 max|diff| | — | 5.36e-05 |  |
| code.per_layer_miss@25 max|diff| | — | 6.72e-05 |  |
| cross.per_layer_miss@20 max|diff| | — | 8.44e-05 |  |
| cross.per_layer_miss@25 max|diff| | — | 1.30e-04 |  |

`eval_fscil_350m_s2_fp32.json`: max |PPL diff| = 0.0027 %, max |miss diff| = 0.00001 (abs), dead experts 0 vs 0, evaluator sha256 identical, data sha256 identical.
