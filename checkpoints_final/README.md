**공개 체크포인트**

가중치 파일은 Git에 넣지 않는다. 9개 모두 Hugging Face Hub에 공개했다.

- [Hugging Face에서 체크포인트 다운로드](https://huggingface.co/js99999/fs-cil-checkpoints/tree/main)

내려받은 파일은 이 폴더에 `checkpoints_final/<label>/model.pt`로 둔다. export 카드(설정, 원 run, 해시, 지표)는 [record/checkpoints_final/](../record/checkpoints_final/)에 있다. 파일은 fp32 `torch.save` 사전 `{config, state_dict, meta}`이며 `torch.load(path, map_location="cpu", weights_only=True)`로 읽는다.

| label | 원 run | 크기 | SHA-256 |
|---|---|---:|---|
| `baseline_350m_s0` | `base_big_s0` | 1.40 GB | `ebed69420d27b9a08936f43c83a4883ed72ff2ec4d9b7a2d65502471bf0ddc40` |
| `baseline_350m_s1` | `base_big_s1` | 1.40 GB | `0b7bc7b368c14beb5a4653f5725f9e6712f2e32d8a6ce5555bee9f3a1800b570` |
| `baseline_350m_s2` | `base_big_s2` | 1.40 GB | `4068536c29f345ef60bef5f98620de1aec77b791b8b1827d166246a99200a1f5` |
| `baseline_small_s0` | `base_s0` | 0.54 GB | `8ba9a24de391435ecca8fffd45454e1cccd92589e891118de93c7669a8d35474` |
| `fscil_350m_s0` | `fs_big_s0` | 1.40 GB | `f3e672b07d8cbae670fdb7433ba4e4b463cb74b75f7acd1b084834f6831d52bf` |
| `fscil_350m_s1` | `fs_big_s1` | 1.40 GB | `03f7b177bc1b6830787fa60cd1675c1bb8bb966ffb9dbffb716ec11f2e7bd17c` |
| `fscil_350m_s2` | `fs_big_s2` | 1.40 GB | `5791254fbb1730ce25570b979a0b6b992a6138c8c9696b6aa7b82f455a283c8c` |
| `fscil_b005_350m_s2` | `fs_b05_big_s2` | 1.40 GB | `f0be8c533ff8c8b4589620c210dc762877f7ee873afded28abd1b74270ddffa0` |
| `fscil_small_s0` | `f1_b1_L17_fl` | 0.54 GB | `b910ec5ae2fe3cae2a7e30ad792988cf9d96c150aef76c292215066b4f31df01` |

아래 명령으로 확인한다. 첫 줄은 위 해시와 export 카드를 대조한다. 다음 두 줄은 고정 평가기로 다시 평가하고 원 run의 기록과 비교한다. RTX 4060 Ti에서는 9개 모두 해시가 일치했고 지표가 재현됐다([로컬 검증](../LOCAL_4060TI_BENCH.md) §2).

```bash
python local_4060ti/verify_integrity.py
python rerun/eval_frozen.py --ckpt checkpoints_final/fscil_350m_s0/model.pt --out my_eval.json --bs 4
python local_4060ti/compare_eval.py record/runs/fs_big_s0/eval.json my_eval.json
```
