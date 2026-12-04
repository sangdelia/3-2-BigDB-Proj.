# 데이터 보관 정책

이 폴더에는 데이터 자체를 커밋하지 않는다.

- `raw/`: 출처별 원본과 revision, checksum manifest
- `processed/`: 공통 스키마로 정규화한 중간 Parquet
- `curated/`: 중복 제거와 canonical role 배정이 끝난 데이터

원문은 라이선스와 개인정보 문제 때문에 로컬에서만 보관한다. Git에는 출처 URL, revision, 행 수, checksum, 스키마 지문, 집계 통계만 기록한다. 논문 저장소 파일을 심볼릭 링크하지 않고, 추후 수집 명령이 독립적으로 재현하도록 구성한다.

## Full canonical 실행

깨끗한 셸에서 다음처럼 bounded fixture를 먼저 실행할 수 있다.

```bash
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/bigdb-uv-cache}" uv run --no-sync bigdb-mvp data full-build --fixture --seed 42 --output-root data/curated --json
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/bigdb-uv-cache}" uv run --no-sync bigdb-mvp data full-audit --output-root data/curated --json
```

`full-build`는 `data/curated/full_canonical.generations/<logical_digest>/` 아래에 zstd Parquet와 manifest를 원자적으로 만들고, `full_canonical.current.json`과 `full_canonical.trusted-contract.json`을 갱신한다. 재실행은 동일 seed·동일 입력에서 동일 digest를 재사용하며, 이전 generation은 보존한다. `--fixture`를 제거하면 등록된 local/remote/Arrow/Civil adapter를 사용한다. unavailable source, restricted local-only source의 부재, 라이선스·checksum·schema drift는 partial generation을 성공으로 취급하지 않는다.

Research profile은 train/research_index와 검증된 NIKL dev/calibration_query를 포함한다. 확인되지 않은 split은 fabricated pin 없이 blocked inventory로 기록하며, Civil full mode는 승인 shard의 모든 유효 행을 스캔한다. 기존 sampled baseline의 2,500-per-label 동작은 유지한다. 임베딩, FAISS, Top-K와 검색 API는 후속 범위다.

JSON에는 원문을 넣지 않고 source, revision, license 상태, 행 수, 제외 사유, SHA-256과 안전한 집계만 포함한다. canonical Parquet 자체는 로컬 curated 산출물이고 Git 커밋 대상이 아니다. HDFS 경로와 row-count 비교는 HDFS를 실제로 구동하고 접근 가능한 경우에만 조건부로 확인한다.
