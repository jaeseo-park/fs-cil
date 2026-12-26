[English](README.md) | [한국어](README.ko.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)
[![Hardware: RTX 4060 Ti verified](https://img.shields.io/badge/Hardware-RTX%204060%20Ti%20verified-39744b)](LOCAL_4060TI_BENCH.md)
[![Weights: Hugging Face](https://img.shields.io/badge/Weights-Hugging%20Face-ffcc4d)](https://huggingface.co/js99999/fs-cil-checkpoints)

# FS-CIL · 학습 중 LRU 캐시를 시뮬레이션한 MoE 실험

일반 top-2 router로 추론할 때도 expert 재사용이 늘어나도록 학습할 수 있을까? RTX PRO 6000 Blackwell 한 장에서 135M과 350M 모델을 학습해 봤다. 최종 설정은 8쌍 모두에서 캐시 miss율을 절반 이상 줄였다. 350M에서 산문과 코드 PPL의 악화를 각각 1% 이내로 지킨 건 세 쌍 중 한 쌍이었다.

[원 실험](record/)의 코드와 결과를 보존한 저장소다. 아래 수치는 [당시 평가 기록](record/runs)에서 재집계했다. [수정한 코드](rerun/)로 새로 학습한 결과는 없다. 당시 코드와 보고서에서 발견한 문제, 수치에 미친 영향, 재실험 항목은 [정정 내역](ERRATA.md)에 정리했다. 공개 체크포인트 9개는 RTX 4060 Ti 8GB에서 다시 평가해 기록과 일치함을 확인했다. 같은 GPU에서 실제 expert offloading 속도도 측정했다([로컬 검증](LOCAL_4060TI_BENCH.md), 영문).

## 실험 결과

| 모델 | seed 쌍 | 6칸 miss율 변화 | 8칸 miss율 변화 | 산문 PPL 변화 | 코드 PPL 변화 | 전 조건 통과 (동일 seed) |
|---|---:|---:|---:|---:|---:|---:|
| 135M | 5 | −52.44% | −59.67% | +0.04% | +0.38% | 4/5 |
| 350M | 3 | −53.54% | −60.18% | +0.32% | +0.91% | 1/3 |

> **135M 통과 수를 읽는 법** — 이 표의 **4/5**는 각 FS-CIL 실행을 동일 seed의 baseline과 1:1로 비교한 결과다. [로컬 검증 §3.4](LOCAL_4060TI_BENCH.md#34-comparison-group-rows-with-fewer-seeds-vs-the-all-seed-baseline-mean)와 [§5.4](LOCAL_4060TI_BENCH.md#54-differences-from-cacheable-by-design-suram-arxiv260818261-v3-2026-12-15)의 **3/5**는 각 실행을 전체 baseline의 평균과 비교한 결과다. §3.4의 ‘same-seed’ 열도 해당 seed 집합의 평균을 쓴다. 두 방식 모두 miss율 조건을 충족하며, 비교 기준에 따라 코드 PPL의 통과 여부가 달라진다.

- 각 열의 변화율은 FS-CIL 평균을 같은 크기의 baseline 평균으로 나눈 상대 변화다. 통과 횟수는 같은 seed끼리 비교했다. seed마다 초기화를 바꿨고 데이터 순서는 고정했다.
- 각 레이어에 32 experts가 있다. 캐시 20% 조건은 반올림해 6칸(18.75%), 25% 조건은 8칸이다. 1,024 입력 토큰마다 빈 캐시로 시작한다. miss율은 expert 요청 단위이며 산문, 코드, 교차 스트림에 같은 가중치를 부여했다.
- 원 보고서와 로컬 검증 문서의 대표 수치는 교차 스트림 하나의 miss율이다(350M −51.7% / −57.9%). 도메인을 섞지 않은 평가셋에서는 350M 기준으로 산문 −50.9% / −56.6%, 코드 −58.9% / −67.6%다. 산문은 교차 스트림과 비슷하고 코드는 감소 폭이 더 크다.
- 통과 조건은 두 용량에서 각각 miss율 30% 이상 감소, 산문과 코드 각각 PPL 악화 1% 이하, dead expert 0개다. 원래 과제는 여러 seed의 통과 여부를 어떻게 합칠지 지정하지 않았다. 최종 모델 모두 top-2를 유지했고, 전체 평가에서 배정 비율이 균등치의 10% 미만인 expert는 없었다.

![동일 seed의 baseline 대비 산문과 코드 PPL 상대 변화. 점선 오른쪽은 1% 한도 초과.](paired.svg)

350M에서 코드 PPL 변화는 seed 순서대로 −0.055%, +1.573%, +1.222%다. 산문 뒤에 코드 조각을 붙인 별도 평가에서는 코드 구간이 평균 +1.60%였다. 이 구간은 합격 기준과 분리한 진단이다.

## 어떤 방법을 썼나

레이어별로 이전 토큰까지 선택한 expert의 마지막 사용 시점을 추적한다. 캐시 안에서 가장 높은 router logit을 `c1`, 캐시 밖에서 두 번째로 높은 값을 `u2`로 두고 다음 항을 학습에 더한다.

```text
penalty = max(0, u2 - c1 + 0.5)
```

캐시 밖 1등은 이 항이 직접 누르지 않는다. 캐시 안 1등이 바깥 2등을 충분한 차이로 앞서도록 유도한다. 캐시 상태는 이전 토큰까지만 반영한다. 각 학습 step에서 6칸 또는 8칸을 선택한다. 첫 레이어는 locality loss에서 제외하고, expert별 gradient 평균 제거와 사용량이 낮은 expert에 대한 보조 항을 함께 썼다. 평가에서는 기본 top-2를 사용하고 forward가 끝난 뒤 LRU를 채점한다.

350M 교차 스트림에서 128토큰 동안 선택된 고유 expert 수는 레이어당 29.26개에서 20.69개로 줄었다. 1,024토큰 전체에서는 31.97개에서 30.41개로 바뀌었다. 짧은 구간의 재사용이 늘어나는 패턴이다.

## RTX 4060 Ti에서 다시 확인한 것

공개 체크포인트와 평가 데이터로 8GB 소비자 GPU(RTX 4060 Ti, PCIe 4.0 x8, Windows 11)에서 확인했다(2026-12-25). 방법과 전체 표는 [로컬 검증](LOCAL_4060TI_BENCH.md)에 있다. 그 문서의 수치는 모두 `local_4060ti/results/`의 원시 결과에서 생성했다.

- **재현.** 체크포인트 9개의 SHA-256이 export 카드와 일치했다. 수정하지 않은 `eval_frozen.py`로 9개를 모두 다시 평가했다. 350M seed 0 쌍의 bf16 변환 평가까지 포함해 학습 머신의 기록과의 차이는 PPL 최대 0.0067%, miss율 최대 0.00008(절대값)이었다.
- **Router 정밀도.** 학습 중 router는 FP32가 아니라 bf16으로 계산됐다. 보고된 지표에는 영향이 없다. 고정 평가기는 router를 FP32로 계산한다. 재실험용 `--router_fp32`는 `torch.compile`에서도 순전파와 역전파가 모두 FP32다.
- **두 expert의 동시 hit.** 원 보고서의 ‘둘 다 ~75% hit’는 슬롯별 hit율이었다. 6칸에서 두 expert가 함께 캐시에 있는 비율은 FS-CIL 50.8–54.8%, baseline 15.9–17.0%다. 둘 다 miss인 비율은 baseline 37.5–38.5%에서 FS-CIL 4.6%로 줄었다.
- **테스트.** 테스트 29개가 모두 통과했다. GPU가 없어 처음에 건너뛰었던 CUDA 테스트 2개도 포함된다.

### 실제 offloading 속도

350M, seed 0–2 평균이다. expert는 pinned host RAM에 두고, VRAM에는 레이어별 LRU 캐시만 둔다. batch 1로 디코딩한다. 첫 행은 baseline의 전송 바이트를 FS-CIL의 전송 바이트로 나눈 값이고, 나머지 행은 같은 seed의 baseline 대비 속도 향상이다.

| 측정 | 캐시 20% (6칸) | 캐시 25% (8칸) |
|---|---:|---:|
| 토큰당 전송량 감소 | 1.99배 | 2.28배 |
| 원 `offload_bench.py`, MoE만 replay (수정 없음) | 1.35배 | 1.37배 |
| 저오버헤드 엔진, MoE만 replay | 1.69배 | 1.83배 |
| **저오버헤드 엔진, 전체 모델 디코딩** | **1.42배** (2.77 → 1.95 ms/token) | **1.47배** (2.54 → 1.73 ms/token) |
| 호스트 구동 엔진, 전체 모델 디코딩 | 1.28배 | 1.27배 |
| FS-CIL + 캐시 편향 정책(δ = 0.5) vs 일반 baseline | 1.70배 | 1.73배 |

- 저오버헤드 엔진은 LRU를 GPU에서 갱신하고 빠진 expert를 zero-copy로 읽는다. 토큰 하나를 CUDA graph 한 번으로 실행한다. 학습 머신의 1.30배 / 1.32배는 원 `offload_bench.py`를 두 seed로 실행한 결과다.
- expert 전송은 약 12 GB/s로 PCIe 한계에 붙어 있다. 그래서 바이트가 줄어든 만큼 전송 시간도 줄었다. 하지만 토큰마다 offloading과 무관한 계산(attention, LM head, expert GEMV)에 약 1.04 ms가 든다. 그래서 바이트 감소 2.0–2.3배가 속도 2배로 이어지지 않는다.
- 이 350M 모델은 expert 전부(540 MiB)가 8GB에 들어간다. 전부 VRAM에 두면 1.04 ms/token으로 어떤 offloading 설정보다 빠르다. 이 측정은 VRAM에 들어가지 않는 모델의 전송 제한 상황을 작은 모델로 재현한 것이다.
- 캐시 편향 정책은 추론 때만 쓰는 routing 규칙이다. PPL 비용은 [원 보고서](record/REPORT.md) §7에 있다.

### 전환 직후 손실의 원인

원 보고서는 350M 교차 평가에서 코드 첫 16토큰의 PPL이 +14.1% 나빠진 것을 산문에서 코드로 넘어갈 때의 관성으로 해석했다. RTX 4060 Ti에서 한 truncation control의 결과는 다르다. 교차 스트림의 코드 조각은 대부분 파일 중간에서 잘려 있다. 같은 조각 511개의 앞 문맥만 바꾸면 비용은 산문 뒤 +14.1%, 무관한 코드 뒤 +8.8%, 문맥 없이 +13.6%였다. 원래 앞부분 코드를 붙이면 ±0.0%였다. 실제 파일의 첫 줄부터 시작하는 코드 699개에서는 산문 뒤에 와도 +0.8%였고, 이는 코드의 다른 구간과 비슷하다. 따라서 +14.1%는 전환 관성이 아니라 파일 중간 절단 아티팩트다. 표는 [정정 내역](ERRATA.md) §3에 있다.

## 측정 범위

- 원래 실험에서 코딩 에이전트가 [과제](record/PROMPT.md)에 따라 구현과 실험을 진행했다. 학습량은 각각 약 120M, 240M 토큰이다. 데이터는 영어 FineWeb-Edu와 Python codeparrot-clean이다. 방법을 고르면서 동일한 검증셋을 여러 번 사용했다.
- 학습 머신에서는 350M의 두 seed로 host→GPU 복사와 expert FFN만 replay했다. 각각 1.30배, 1.32배 빨라졌다. RTX 4060 Ti에서는 세 seed 모두 전체 모델 생성 속도를 측정했다(위 표). 측정은 batch 1, teacher forcing이다. 실제 NVMe 병목, 여러 요청을 묶는 serving, 한국어 품질은 측정하지 않았다.

## 체크포인트와 평가 데이터

- 체크포인트 9개(fp32, 각 0.54–1.40 GB)는 Git에 넣지 않았다.
  - [Hugging Face에서 체크포인트 다운로드](https://huggingface.co/js99999/fs-cil-checkpoints/tree/main)
  - 받은 파일을 둘 위치와 SHA-256은 [checkpoints_final/README.md](checkpoints_final/README.md)에 있다.
- 평가 데이터도 Git에 넣지 않았다. [재실험 방법](rerun/README.md)대로 다시 만들고 `rerun/check_data.py`로 기록된 해시와 대조한다. 원 훈련 데이터는 해시 기록이 없어 동일성을 확인할 수 없다.

## 결과 확인 방법

### GPU 없이 결과 확인하기

Python 3.9 이상에서 다음 두 명령으로 표를 재집계하고 테스트를 실행할 수 있다. 테스트 29개 중 PyTorch와 BF16 CUDA가 필요한 12개, Bash가 필요한 7개는 환경이 없으면 건너뛴다.

```bash
python audit_moe.py
python -m unittest discover -s tests -v
```

### GPU에서 확인하기

체크포인트와 평가 데이터를 받은 뒤 실행한다. 8GB GPU에서는 `--bs 4`를 쓴다. batch 크기는 지표에 들어가지 않는다.

```bash
python local_4060ti/verify_integrity.py
python rerun/eval_frozen.py --ckpt checkpoints_final/fscil_350m_s0/model.pt --out my_eval.json --bs 4
python local_4060ti/compare_eval.py record/runs/fs_big_s0/eval.json my_eval.json
```

Windows에서는 `PYTHONUTF8=1`을 설정한다. 테스트는 Git Bash에서 실행해야 Bash가 필요한 테스트도 돈다. 로컬 검증 스크립트는 결과를 `local_4060ti/results/`에 덮어쓰므로 `git diff`로 기록과 비교할 수 있다. 속도 측정을 포함한 전체 명령은 [로컬 검증 §6](LOCAL_4060TI_BENCH.md#6-reproduce)에 있다.

## 관련 자료

[검토용 출력](audit_output.txt) · [원 실험 일지](record/experiment_log.md) · [원 보고서](record/REPORT.md) · [정정 내역](ERRATA.md) · [재실험 방법](rerun/README.md) · [로컬 검증](LOCAL_4060TI_BENCH.md) · [체크포인트](checkpoints_final/README.md)

그림은 `python plot_paired.py`로 다시 만들 수 있다. 초기 보고서의 그림은 전체 baseline 평균을 기준으로 하므로 이 페이지의 동일 seed 비교와 다를 수 있다.

## Related Work

Suram의 [*Cacheable by Design?* (arXiv:2608.18261)](https://arxiv.org/abs/2608.18261)에서 보고한 부정적 결과가 이 실험의 출발점이었다. 해당 연구에서는 캐시 miss율이 줄었지만 사전 등록한 miss율과 PPL 기준을 동시에 충족한 설정이 없었다. FS-CIL은 학습 중 캐시 상태를 직접 반영하면 이 관계가 달라지는지 살펴봤다.

논문은 레이어당 expert 16개와 도메인 3개를, FS-CIL은 expert 32개와 도메인 2개를 사용했다. 논문은 인접 토큰의 라우팅 분포가 겹치는 정도를 손실에 반영하고 긴 스트림에서 LRU를 평가했다. FS-CIL은 시뮬레이션한 LRU 상태로 힌지 손실을 계산하고 시퀀스마다 빈 캐시로 평가를 시작했다. 손실과 캐시 평가 방식, 품질 기준이 달라 직접적인 성능 비교와 신규성 판정은 유보한다. 자세한 차이는 [로컬 검증 §5.4 비교표](LOCAL_4060TI_BENCH.md#54-differences-from-cacheable-by-design-suram-arxiv260818261-v3-2026-12-15)에 있다.

- **[solar-tiered-moe](https://github.com/jaeseo-park/solar-tiered-moe)**: 추론 시점에 3계층 캐시(8 GB VRAM / 32 GB RAM / NVMe)와 프리페치로 같은 MoE 오프로딩 병목을 다룬다. Solar-Open-100B를 FS-CIL로 재학습하지 않고 공개된 GGUF 가중치를 그대로 사용한다.

## 라이선스

이 저장소의 코드와 [Hugging Face에 공개한 모든 모델 가중치](https://huggingface.co/js99999/fs-cil-checkpoints/blob/main/LICENSE)에 [MIT 라이선스](LICENSE)를 적용한다. 학습 데이터에는 각 데이터셋의 라이선스와 이용 조건이 적용된다.
