**재실험용 수정본**

여기서 새로 학습한 수치는 아직 없다. 원래 수치는 [기록 디렉터리](../record/)에서 확인할 수 있다. 기록만 확인하려면 저장소 최상위에서 `python audit_moe.py`를 실행한다. 데이터 다운로드와 GPU 비용은 발생하지 않는다.

**실행 환경**

원래 학습 일지에는 Linux, RTX PRO 6000 Blackwell 96GB, PyTorch 2.8.0+cu129, Triton 3.4가 기록되어 있다. 이 저장소의 로컬 검증은 RTX 4060 Ti 8GB, Windows 11, PyTorch 2.14.1+cu130에서 했다. 전체 테스트, 공개 체크포인트 평가, 3 step 학습 검사까지 실행했고 재학습은 하지 않았다([로컬 검증](../LOCAL_4060TI_BENCH.md)). 큐 실행기의 `main()`은 Linux 전용이다(`fcntl`). Linux에서 GPU와 호환되는 PyTorch 및 NumPy를 준비한다. 데이터 재구성에는 huggingface_hub, pyarrow, tokenizers도 필요하다. 당시 패키지 전체 버전 및 데이터 revision은 보관되지 않았다. 원래 실험을 비트 단위로 재현할 수 있다는 보장은 없다.

저장소 최상위에서 다음 검사를 먼저 실행한다. GPU가 없어도 기록 및 작업 관리 검사는 가능하다. 실제 CUDA 경로는 BF16을 지원하는 GPU에서 확인한다.

```bash
python -m unittest discover -s tests -v
cd rerun
python eval_frozen.py --selftest
```

**데이터**

아래 명령은 외부 데이터를 내려받고 전체 학습 스트림을 준비하므로 충분한 디스크와 호스트 메모리가 필요하다. 원래의 평가 배열과 train.bin이 있다면 이 단계 대신 data/에 해당 파일을 둔다. 원본 tokenizer.json이 있다면 data/tokenizer/tokenizer.json에 미리 둔다.

```bash
python download_data.py
python prepare_data.py
python check_data.py
```

check_data.py는 4개 평가 입력을 원래 SHA-256과 비교한다. 원 훈련 데이터에는 대응하는 해시가 없다. 원본과 다른 평가셋을 사용한다면 결과도 별도 묶음으로 보고한다. 데이터 파일과 가중치는 Git에서 제외된다.

**135M 실험 한 쌍**

아래 명령은 rerun/에서 실행하며 실제 GPU 학습을 시작한다. 모든 run은 고유한 이름을 사용한다. 학습 및 평가의 전체 출력은 runs/와 ckpt/에 생성된다.

```bash
python train.py --name base_s0 --seed 0 --router_precision legacy
python train.py --name fs_s0 --seed 0 --router_precision legacy --cache_coef 0.1 --cache_kind freemax --cache_free 1 --cache_C 6,8 --cache_margin 0.5 --center --floor_coef 0.05 --floor_tau 0.3 --loc_start 0.1 --loc_ramp 0.2 --layers 1-7
```

기록의 135M FS-CIL seed 0 이름은 f1_b1_L17_fl이었다. 350M으로 바꿀 때는 양쪽 모두에 `--size big --tokens 240e6 --lr 0.0015 --warmup 300 --stat_every 500`을 추가하고 FS-CIL 쪽만 `--layers 1-11`로 변경한다. 각 seed에서 데이터 순서, 규모, 정밀도, 학습 예산을 양쪽에 동일하게 적용한다.

- `legacy`는 이전 autocast 경로다. BF16 autocast 안에서 router GEMM이 bf16으로 계산된다. 보고된 모든 실행이 이 조건이며, RTX 4060 Ti에서 실측했다. `fp32`(별칭 `--router_fp32`)는 router linear를 순전파와 역전파 모두 FP32로 계산하는 별도 실험이다(`model.py`의 `_FP32Linear`). 이 패키지의 첫 버전처럼 autocast만 끄면 순전파는 FP32가 되지만, `torch.compile`에서는 역전파 GEMM이 여전히 bf16으로 계산된다(실측: router weight gradient 100%가 bf16으로 표현 가능). 두 경로 모두 첫 forward의 router 출력 dtype을 기록하고, 역전파 정밀도는 `tests/test_router_fp32.py`가 확인한다. TF32 허용 여부는 기록과 동일하게 유지한다.
- 처리량 로그의 각 줄에는 직전 로그 이후의 step 수가 `win N`으로 남는다. tok/s는 그 구간에 실제로 처리한 토큰 수로 계산한다.
- `eval_frozen.py`의 바이트는 원 코드와 같다. 평가 실패 시 비정상 종료하며, 미완성 JSON은 최종 파일로 게시하지 않는다. 학습까지 완료한 경우 새로 생성된 로컬 체크포인트로 평가만 다시 시도할 수 있다. 아래 예시는 해당 실행에 최종 eval.json이 없을 때 사용한다.

```bash
python -c "from pathlib import Path as P; from run_support import evaluate; evaluate(P.cwd(), P('ckpt/fs_s0/model.pt'), P('runs/fs_s0/eval.json'), print)"
```

공개 체크포인트(저장소 최상위 `checkpoints_final/<label>/model.pt`)는 저장소 최상위에서 평가만 다시 할 수 있다. 8GB GPU에서는 `--bs 4`를 쓴다. batch 크기는 지표에 들어가지 않는다.

```bash
python rerun/eval_frozen.py --ckpt checkpoints_final/fscil_350m_s0/model.pt --out my_eval.json --bs 4
```

**선택 사항**

- `python gate_diag.py base_s0 fs_s0`는 개별 및 동시 hit를 집계한다. `python switch_cost.py base_s0 fs_s0`는 전환 구간별 NLL을 출력한다.
- `python offload_bench.py --ckpt ckpt/fs_s0/model.pt --ratio 0.2`는 MoE 부분만 replay한다. 비교할 때는 baseline에도 같은 인자를 적용한다. 전송량 필드는 MiB_per_token이다.
- 여러 작업을 순차 실행하려면 직접 작성하고 확인한 Bash 명령만 한 줄씩 queue.txt에 넣고 `python queue_runner.py`를 실행한다. 포그라운드 명령의 종료 코드로 판정한다. 실패하면 큐가 중지된다. 다음 실행 전 기존 run을 보존하고 새 이름으로 실패한 줄을 수정한다. 성공한 작업은 행 번호와 명령 해시로 추적하므로 기존 행을 재정렬하지 않는다. 중지하려면 queue_stop 파일을 만든다. 다시 시작할 때는 이 파일을 제거한다. 한 디렉터리의 큐 실행기는 한 개로 제한되며 별도로 실행한 GPU 작업과는 조율하지 않는다.
