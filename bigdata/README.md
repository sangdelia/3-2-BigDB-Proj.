# Hadoop 중심 데이터 파이프라인

단일 PC에서 **HDFS Bronze → Spark 정제 → HDFS Silver → Spark/MapReduce 집계 → HDFS Gold → Python 교차검증**을 실행한다. 기존 학습 데이터·모델·서비스와 출력 경로를 분리한다.

## 단계와 저장 구조

| 단계 | 담당 도구 | 입력과 산출물 |
|---|---|---|
| 수집·공통화 | 기존 Python | 출처별 원본을 읽고 공통 라벨·스키마로 만든 `raw_input.parquet` |
| Bronze | Hadoop HDFS | 공통화된 Parquet을 변경 없이 적재, 다시 읽은 SHA-256 비교 |
| Silver | Spark → HDFS | 정규화·라벨 충돌 제외·중복 병합 후 Parquet 저장 |
| Gold | Spark SQL / Hadoop Streaming MapReduce → HDFS | 출처·라벨·출처×라벨·길이별 건수 |
| 검증 | Python / Polars | 정제 키 해시, 집계, 제외 행 수를 독립 계산하고 대조 |

```text
/bigdb/pipeline/runs/<run_id>/
├── bronze/raw_input.parquet
├── silver/corpus/                 # digest, text, label, source, length
├── silver/mr_input/               # source, label, length만 포함하는 JSONL
├── gold/spark_aggregates/         # key, n
├── gold/mapreduce_aggregates/     # Reducer별 part-*
└── verification.json             # 검증이 통과한 실행에만 발행
```

Bronze는 출처별 다운로드 원본 자체가 아니라 **Python에서 공통화한 입력**이다. 기존 원본 316,574건에서 앞 단계의 유효하지 않은 3건을 뺀 316,571행이 현재 입력이다.

## 정제 규칙과 행 수 기록

1. ASCII 공백·탭·개행을 한 칸으로 합치고 앞뒤 공백을 제거한다.
2. 빈 문장, 누락된 문장·라벨·출처, 허용되지 않은 라벨·출처를 제외한다.
3. 정규화 문장의 SHA-256으로 전체 입력을 묶는다. 파티션을 가로질러 같은 문장의 라벨이 충돌하면 해당 그룹의 **모든 행**을 제외한다.
4. 같은 문장·같은 라벨은 한 행으로 병합한다. 대표 출처는 사전순 최솟값으로 고정한다.
5. 정규화 문장의 글자 수를 계산하고 Silver를 지정한 수의 파티션으로 저장한다.

`spark.json`과 `verification.json`의 `audit`에 `bronze_rows`, `invalid_rows`, `conflict_rows`, `duplicate_rows`, `silver_rows`를 기록한다. 제외 항목은 중복되지 않으며 합계는 입력 행 수와 같아야 한다.

현재 데이터: **316,571 − 무효 0 − 충돌 1,638 − 중복 3,272 = 311,661행**. Python 원천 공통화에서 제외한 3건을 Spark 단계의 무효 행 수와 섞지 않는다.

## 실행

Java 11, Hadoop 3.4.2 배포본, Python 3.11 및 `pyspark==3.5.7`, `polars`, `pydantic`, `typer`가 필요하다. 기존 서버 환경은 다음 명령으로 점검한다.

```bash
cd /home/kyu/orca/workspaces/BigDB_Proj/blobfish
BIGDB_ROOT=/home/kyu/BigDB_Proj bash bigdata/run_pipeline.sh --check
BIGDB_ROOT=/home/kyu/BigDB_Proj bash bigdata/run_pipeline.sh
```

모든 실행에 새 ID를 부여한다. ID를 지정할 수도 있지만 이미 존재하는 실행 폴더는 덮어쓰지 않고 실패한다.

```bash
BIGDB_RUN_ID=example-20261112 BIGDB_SPARK_WORKERS=2 BIGDB_PARTITIONS=4 \
  BIGDB_MAP_TASKS=2 BIGDB_REDUCERS=1 bash bigdata/run_pipeline.sh
```

| 환경 변수 | 기본값 | 의미 |
|---|---|---|
| `BIGDB_ROOT` | `/home/kyu/BigDB_Proj` | 입력·실행 환경·런타임 상태·보고서를 보관하는 프로젝트 |
| `BIGDB_HADOOP_RUNTIME` | `/tmp/bigdb-hadoop-20261029/runtime` | Hadoop 3.4.2 배포본. `/tmp`가 정리되면 재지정 필요 |
| `BIGDB_PYTHON` | `$BIGDB_ROOT/.venv/bin/python` | 필요한 라이브러리가 설치된 Python |
| `BIGDB_INPUT` | `$BIGDB_ROOT/data/curated/korean_v2/raw_input.parquet` | `text`, `label`, `source` 열이 있는 Parquet |
| `BIGDB_RUN_ID` | UTC 시각 + PID | 실행별 보존 ID. 영문·숫자·`-`·`_`, 최대 80자 |
| `BIGDB_SPARK_WORKERS` | `2` | Spark `local[N]`의 동시 작업 스레드. 1–8 |
| `BIGDB_PARTITIONS` | `4` | Spark 셔플·출력 파티션 수. 1–64 |
| `BIGDB_MAP_TASKS` | `2` | 로컬 Map 동시 실행 상한. 1–8 |
| `BIGDB_REDUCERS` | `1` | Reducer 개수. 1–8. 검증은 모든 `part-*`를 읽음 |
| `BIGDB_STAGE_TIMEOUT` | `300` | Spark·MapReduce 등 주요 단계 제한 시간(초). 1–3600 |

파티션 개수와 동시 실행 개수는 다르다. 기본 구성은 입력 조각 4개를 최대 2개씩 처리한다. MapReduce는 여전히 `LocalJobRunner`이며 YARN을 사용하지 않는다.

## 결과와 운영

- 로컬 보고서: `$BIGDB_ROOT/reports/bigdata_pipeline/runs/<run_id>/`
- HDFS: `hdfs://127.0.0.1:19310/bigdb/pipeline/runs/<run_id>/`
- `settings.txt`: 입력 경로와 동시 실행 설정.
- `spark.json`: Spark 버전, 저장 경로, 정제 손실 건수, 키 해시, 집계, 시작·작업 시간.
- `mapreduce.json` / `mapreduce.log`: 작업 시간·동시 Map 상한·Reducer 수와 실제 작업 실행 로그.
- `verification.json`: 입력 해시·행 수·정제 키·집계·정제 손실 건수의 대조 결과.
- `failure.txt`: 실패한 단계와 종료 코드. 실패한 실행에도 로그·부분 결과를 남기며 같은 ID로 덮어쓰지 않는다.
- `elapsed.txt`: 사전 점검과 HDFS 준비·적재·계산·검증을 포함한 시간. 종료 정리는 제외.

기존 HDFS가 실행 중이면 재사용하고 종료하지 않는다. 스크립트가 새로 시작한 전용 HDFS 데몬은 실행 종료 시 정리한다. HDFS 데이터는 디스크에 유지된다. 기존 설정과 NameNode 저장소를 재작성·재포맷하지 않는다. 초기 저장소가 없을 때만 새 namespace를 초기화한다.

```bash
bash bigdata/run_pipeline.sh --help
bash bigdata/run_pipeline.sh --stop
```

`--stop`은 이 파이프라인의 전용 HDFS를 명시적으로 종료하는 명령이다. 다른 실행이 사용 중일 때는 호출하지 않는다. 실패 후에는 `failure.txt`와 해당 단계 로그를 먼저 확인한다. JVM 스레드 생성 실패 시 자동 재시도를 반복하거나 호스트 보안·자원 제한을 변경하지 않는다.

## 검증 기록

- 2026-11-05: 기존 연동 구현의 6개 검사 통과. 기존 보고서는 `$BIGDB_ROOT/reports/bigdata_pipeline/`에 보존한다.
- 2026-11-12, `20261112-hadoop-spark-v2`: Spark `local[2]`, 파티션 4, Map 동시 2, Reducer 1. **7개 검사 통과**, 311,661행·27개 키 일치.
- 2026-11-12, `20261112-hadoop-spark-final`: 같은 Spark·Map 설정, Reducer 2. **7개 검사 통과**, 여러 Reducer 출력까지 대조.
- 실제 Map 시작·종료 로그에서 두 작업의 실행 구간이 겹치는 것을 확인했다.

이 기록은 단일 실행의 정확성·병렬 실행 확인이다. 11월 5일과 12일은 정제 감사·파티션·측정 범위가 달라 소요 시간을 속도 향상 비교에 사용하지 않는다.

## 학습·서비스와의 경계

Silver는 기존 Spark 비교 규칙을 유지한다. 기존 모델용 `corpus.parquet`와 행 수·라벨 분포는 같지만 대표 출처와 길이 계산이 다르다. 원래의 연결 그룹·문맥 정보와 train/validation/test 분할을 이 5열 파일이 대신하지 않는다.

모델 학습·평가와 웹 추론은 기존 Python 경로가 담당한다. 새 정제 산출물을 학습에 투입하려면 그룹·출처 메타데이터를 보존하는 학습 데이터 계약을 별도로 연결해야 한다. 이번 변경은 모델 재학습·서비스 교체를 수행하지 않는다.

단일 PC, HDFS 복제 수 1이다. 여러 서버의 처리량·장애 복구·확장성, 분산 처리에 따른 속도 향상, 모델 정확도 향상을 검증한 것은 아니다.
