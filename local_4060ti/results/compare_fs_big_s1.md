Reference: `runs/fs_big_s1/eval.json`

| metric | reference (training GPU) | eval_fscil_350m_s1_fp32.json | Δ |
|---|---|---|---|
| prose.val_loss | 3.73193 | 3.73193 | -7.74e-06 (-0.000 %) |
| prose.val_ppl | 41.7598 | 41.7595 | -3.23e-04 (-0.001 %) |
| prose.miss@15 | 0.358065 | 0.358068 | +3.44e-06 (+0.001 %) |
| prose.miss@20 | 0.313952 | 0.31396 | +8.48e-06 (+0.003 %) |
| prose.miss@25 | 0.24355 | 0.243559 | +9.97e-06 (+0.004 %) |
| prose.miss@35 | 0.163984 | 0.163993 | +9.24e-06 (+0.006 %) |
| prose.unique_per_seq | 26.5764 | 26.5775 | +1.10e-03 (+0.004 %) |
| prose.unique_per_128win | 20.5908 | 20.5916 | +7.88e-04 (+0.004 %) |
| prose.switch_rate | 0.866765 | 0.866776 | +1.04e-05 (+0.001 %) |
| code.val_loss | 1.83579 | 1.83578 | -1.47e-05 (-0.001 %) |
| code.val_ppl | 6.27011 | 6.27002 | -9.19e-05 (-0.001 %) |
| code.miss@15 | 0.265725 | 0.265726 | +9.14e-07 (+0.000 %) |
| code.miss@20 | 0.213999 | 0.213995 | -4.67e-06 (-0.002 %) |
| code.miss@25 | 0.13985 | 0.139841 | -9.16e-06 (-0.007 %) |
| code.miss@35 | 0.0792883 | 0.079286 | -2.30e-06 (-0.003 %) |
| code.unique_per_seq | 22.5886 | 22.5889 | +3.66e-04 (+0.002 %) |
| code.unique_per_128win | 15.8134 | 15.8131 | -2.54e-04 (-0.002 %) |
| code.switch_rate | 0.856735 | 0.856738 | +2.56e-06 (+0.000 %) |
| cross.val_loss | 3.26006 | 3.26008 | +1.88e-05 (+0.001 %) |
| cross.val_ppl | 26.0511 | 26.0516 | +4.90e-04 (+0.002 %) |
| cross.miss@15 | 0.341282 | 0.341279 | -3.30e-06 (-0.001 %) |
| cross.miss@20 | 0.293962 | 0.293964 | +2.26e-06 (+0.001 %) |
| cross.miss@25 | 0.22136 | 0.221364 | +3.58e-06 (+0.002 %) |
| cross.miss@35 | 0.147016 | 0.147014 | -2.19e-06 (-0.001 %) |
| cross.unique_per_seq | 30.5077 | 30.5056 | -2.12e-03 (-0.007 %) |
| cross.unique_per_128win | 20.9373 | 20.9377 | +4.18e-04 (+0.002 %) |
| cross.switch_rate | 0.874429 | 0.874415 | -1.40e-05 (-0.002 %) |
| cross.prose_seg_ppl | 47.4292 | 47.4292 | +1.40e-05 (+0.000 %) |
| cross.code_seg_ppl | 7.88699 | 7.88743 | +4.38e-04 (+0.006 %) |
| cross.miss@20_after_switch64 | 0.316859 | 0.316866 | +6.68e-06 (+0.002 %) |
| cross.miss@20_steady | 0.290691 | 0.290692 | +1.64e-06 (+0.001 %) |
| cross.miss@25_after_switch64 | 0.246819 | 0.24682 | +6.41e-07 (+0.000 %) |
| cross.miss@25_steady | 0.217723 | 0.217727 | +3.99e-06 (+0.002 %) |
| avg_miss@20 | 0.273971 | 0.273973 | +2.03e-06 (+0.001 %) |
| avg_miss@25 | 0.201587 | 0.201588 | +1.46e-06 (+0.001 %) |
| dead_experts | 0 | 0 | +0 |
| zero_load_experts | 0 | 0 | +0 |
| load_share_min_over_uniform | 0.288092 | 0.288098 | +6.11e-06 (+0.002 %) |
| load_share_max_over_uniform | 4.22773 | 4.22777 | +4.29e-05 (+0.001 %) |
| load_entropy_norm | 0.96745 | 0.967451 | +8.34e-07 (+0.000 %) |
| per_layer_dead | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | same |
| prose.per_layer_miss@20 max|diff| | — | 6.96e-05 |  |
| prose.per_layer_miss@25 max|diff| | — | 5.10e-05 |  |
| code.per_layer_miss@20 max|diff| | — | 2.74e-05 |  |
| code.per_layer_miss@25 max|diff| | — | 3.96e-05 |  |
| cross.per_layer_miss@20 max|diff| | — | 5.72e-05 |  |
| cross.per_layer_miss@25 max|diff| | — | 5.01e-05 |  |

`eval_fscil_350m_s1_fp32.json`: max |PPL diff| = 0.0019 %, max |miss diff| = 0.00001 (abs), dead experts 0 vs 0, evaluator sha256 identical, data sha256 identical.
