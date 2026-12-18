# Hadoop 중심 정제·적재 구성 검증 · 2026-11-12

## 결과

HDFS Bronze → Spark 정제 → HDFS Silver → Spark/MapReduce 집계 → HDFS Gold → Python 교차검증을 단일 PC에서 실행했다. 실제 HDFS 파일을 읽고 쓰는 경로에서 7개 검사가 모두 통과했다. 집계·해시·건수만 기록하며 원문 데이터는 이 보고서에 포함하지 않는다.

| 항목 | 결과 |
|---|---|
| 입력 | 공통화된 Parquet 316,571행, 약 64.4MB |
| Spark 단계 무효 제외 | 0행. 출처 파싱 단계에서 먼저 제외한 3건과 별개 |
| 라벨 충돌 그룹 제외 | 1,638행 |
| 동일 문장 중복 병합 | 3,272행 |
| Silver | 311,661행 |
| 출력 키 SHA-256 | `d10cf2e8e2e73fddb36dcc522eae0537d1df7b0279471b6f3bfa7e8395cf9900` |
| 집계 | 27개 키에서 Spark = MapReduce = Python |
| 검증 | 입력 해시, 입력 건수, 정제 키 해시, 집계 3종 대조, 정제 손실 건수: 7/7 |

검증 원본: `/home/kyu/BigDB_Proj/reports/bigdata_pipeline/runs/20261112-hadoop-spark-final/verification.json`. 이 폴더의 `verification.json`은 해당 실행 결과의 사본이다.

## 실제 실행

```bash
BIGDB_RUN_ID=20261112-hadoop-spark-v2 BIGDB_STAGE_TIMEOUT=180 bash bigdata/run_pipeline.sh
BIGDB_RUN_ID=20261112-hadoop-spark-final BIGDB_REDUCERS=2 BIGDB_STAGE_TIMEOUT=180 bash bigdata/run_pipeline.sh
```

- 두 실행 모두 Spark `local[2]`, 출력 파티션 4개, 동시 Map 최대 2개다. 첫 실행은 Reducer 1개, 마지막 실행은 Reducer 2개다.
- 마지막 로그에서 Map 0·1은 `15:59:52.730`에 함께 시작해 `15:59:54.663`에 끝났다. 다음 Map 2·3도 `15:59:54.663`에 함께 시작했다. 이는 로컬 Map 작업 두 개의 동시 실행 근거다.
- Reducer 2개가 만든 모든 `part-*`를 모아 27개 집계값을 검증했다.
- HDFS에도 실행별 `verification.json`을 발행했다. 직접 시작한 데몬은 실행 후 종료했으며 HDFS 저장 데이터는 남겨 뒀다.

## 시간 해석

Java 11, Hadoop 서버 3.4.2, Spark 3.5.7, Python 3.11, 단일 PC·HDFS 복제 1 환경이다. 별도 워밍업을 수행하지 않은 개별 실행이며 파일 시스템 캐시는 통제하지 않았다.

마지막 실행의 Spark 시작은 3.9초, 작업은 29.1초다. 작업 시간에는 정제 감사, HDFS Silver/Gold 쓰기·다시 읽기, 정제 키 수집이 포함된다. MapReduce 명령은 7초이며 클라이언트 시작을 포함한다. 스크립트 기록 74초에는 사전 점검·HDFS 준비·적재·검증이 포함되고 종료 정리는 제외된다.

측정 범위와 파티션 구성이 과거 실험과 다르므로 속도 개선 수치로 사용하지 않는다. 여러 서버의 확장성도 이 실행으로 입증하지 않는다.

## 코드·회귀 검증

- `bash -n bigdata/run_pipeline.sh`, `--check`, 실제 실행, 잘못된 실행 ID·작업 수·파티션 수, 중복 실행 ID 거부를 확인했다.
- `pytest tests/test_bigdata_pipeline.py -q`: 8개 통과.
- 충돌 제외를 제거하면 기준 결과 테스트 1개 실패, 모든 검사 통과 조건을 약화하면 오염된 결과 테스트 4개 실패, 집계 입력 검사를 제거하면 형식·중복 키 테스트 3개 실패함을 확인했다. 변경한 로직은 모두 복구했고 이후 8개가 다시 통과했다.
- Ruff 검사·포맷 검사와 basedpyright CLI 검사에서 변경 Python 파일의 오류·경고가 없다. 기존 LSP는 설치하지 않았다.
- 파일 책임은 실행 제어(`run_pipeline.sh`), Spark 정제·저장(`spark_pipeline.py`), 독립 검증(`verify_pipeline.py`), 단계 간 데이터 계약(`contracts.py`)으로 나눴다. JSON·Parquet 경계에서 타입을 해석하며 타입 무시·캐스트·새 lint 억제를 추가하지 않았다.
- 기존 발표 설명서의 사용자 수정분은 변경하지 않았다. 전체 저장소의 해당 파일에는 기존 trailing whitespace가 있으나 이번 변경 경로의 `git diff --check`는 통과한다.

## 보존·한계

기존 코퍼스 SHA-256 `364854dcf55d310a6965324ab5b91929165cc4a4da0fe44b08eda19c06979d4a`, 모델 A `68cc4e74a4f54487d59cca3a973b8f8528d5437ac671c77a67016acafb018ded`, 모델 B `29720d7b05bac6d668c03fad242ac5bb97577ae651509609930bc6308f04ac97`를 확인했다. 기존 11월 5일 검증 보고서도 보존했다. 모델 재학습, 임계값 변경, 웹 서비스 교체, 호스트 보안 설정 변경은 수행하지 않았다.

Silver는 대표 출처·길이 계산 규칙상 기존 모델용 코퍼스와 차이가 있다. 학습용 연결 그룹·문맥·분할 정보는 기존 Python 경로가 관리하며, 새 Silver가 학습 코퍼스를 자동으로 대체하지 않는다. YARN과 다중 서버 실행은 이번 단일 PC 구성에 포함하지 않는다.
