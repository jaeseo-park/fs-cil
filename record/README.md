**원 실험 보관본**

이 디렉터리의 소스와 수치는 당시 버전이다. [정정 내역](../ERRATA.md)을 먼저 확인해 주세요. 실제로 실행할 때는 [재실험 디렉터리](../rerun/)를 사용한다.

- [원 보고서](REPORT.md)와 [일지](experiment_log.md)의 표현과 표는 그대로 유지했다. 정정한 내용은 [공개 요약](../README.md)에 반영했다.
- [과제](PROMPT.md), Python 소스, [평가 결과](runs/), [체크포인트 메타데이터](checkpoints_final/index.json)를 보관한다. 당시 체크포인트 설명서와 인덱스에서 언급한 가중치 파일은 배포물에 없다.
- 원래의 queue.txt와 queue_done.txt는 history/로 옮겼다. 여기 남은 명령은 당시 진행 기록이다. 그대로 실행하면 당시 실험을 대량으로 다시 시작할 수 있다.
- 두 개의 큐 기록에서 임시 세션 디렉터리 이름을 가렸다. 다운로드 오류 로그 하나, 비어 있는 final_runs.out, 시작 시각 보조 파일, 컴파일 캐시는 제외했다. 과거 절대 경로 /workspace/moe_cache_research는 기록의 일부다.
- 원본 압축 SHA-256은 `22c2f9118f5badebbba4da31cd13ceb07a90bb31be0c04dd32f70c49a0edf8c8`이다. [파일별 해시](../record.sha256)는 공개 사본 기준이다. 저장 당시 소스 스냅샷만 있어 48개 실험 각각의 학습 코드 이력을 증명하지 못한다.

Linux에서 저장소 최상위 디렉터리에서 다음 명령으로 공개 보관본의 무결성을 확인할 수 있다.

```bash
sha256sum --check --quiet record.sha256
```
