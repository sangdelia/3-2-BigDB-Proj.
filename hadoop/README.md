# Hadoop EDA 실증

최종 311,661건을 HDFS에 적재하고 Hadoop Streaming MapReduce로 전체·출처·라벨·출처×라벨·문자 길이 구간을 집계한다. 기존 전처리 전체를 Hadoop으로 옮기는 작업은 아니다.

## 실행 환경과 범위

- Apache Hadoop 3.4.2, Java 11, 단일 서버의 NameNode / DataNode.
- `mapreduce.framework.name=local`: MapReduce LocalJobRunner. YARN 및 다중 서버 성능 실험은 하지 않았다.
- HDFS 복제 수 1, 접근 주소는 loopback. 별도 namespace `/bigdb/eda_20261029` 사용.
- 상태 저장소: `data/processed/eda_20261029/hadoop_runtime`.
- 사용자 스레드 한도에 맞춰 JVM CPU 수·GC·서비스 스레드를 제한했다. 시스템 전체 설정은 변경하지 않는다.

## 재실행

공식 Apache 배포본의 SHA-512를 검증한 Hadoop 3.4.2 디렉터리와 Java 11이 필요하다. 이번 런타임은 `/tmp/bigdb-hadoop-20261029/runtime`에 있으며 임시 경로이므로 영구 보존을 가정하지 않는다.

```bash
.venv/bin/python -m bigdb_mvp.experiments.eda_report
BIGDB_HADOOP_RUNTIME=/tmp/bigdb-hadoop-20261029/runtime bash hadoop/run_local_eda.sh
.venv/bin/python -m bigdb_mvp.experiments.eda_report
```

스크립트가 HDFS를 기동하고 파일을 적재한 뒤 Mapper / Combiner / Reducer를 실행한다. 입력 JSONL에는 원문 대신 `source / label / length`만 들어간다. 최종 Parquet·manifest도 로컬 HDFS에 적재해 저장을 검증한다. 실행에는 `.venv`의 Python 의존성이 필요하다.

## 검증 결과

`reports/eda_20261029/hadoop/verification.json`에서 27개 집계 키의 Python 결과 일치와 HDFS Parquet 해시 일치를 확인할 수 있다. 실제 작업 로그는 `job.log`, 원시 집계는 `aggregates.tsv`, 화면에 반영할 실행 상태는 `receipt.json`이다. Hadoop과 기존 Spark 실험은 작업 범위가 달라 시간의 직접 비교를 하지 않는다.

## 종료

재실행하면 데몬은 유지된다. 아래 명령으로 **이번 namespace의 데몬만** 종료한다. 이번 실증이 끝난 뒤에는 이미 종료했다.

```bash
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
export HADOOP_HOME=/tmp/bigdb-hadoop-20261029/runtime
export HADOOP_CONF_DIR="$PWD/data/processed/eda_20261029/hadoop_runtime/conf"
export HADOOP_LOG_DIR="$PWD/data/processed/eda_20261029/hadoop_runtime/logs"
export HADOOP_PID_DIR="$PWD/data/processed/eda_20261029/hadoop_runtime/pids"
export HADOOP_IDENT_STRING=bigdb_eda_20261029
"$HADOOP_HOME/bin/hdfs" --daemon stop datanode
"$HADOOP_HOME/bin/hdfs" --daemon stop namenode
```
