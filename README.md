# BigDB Proj

## 현재 수행 주제 (2026-10-10)

**한국어 유해·공격 표현 데이터 전처리 및 분류 웹 페이지**를 현재 주제로 진행한다. 한국어 라벨 6종의 원래 정보를 보존하고, 공통 한국어 분류기·사전 특징·실제 문맥의 효과 및 순차/Spark 전처리를 비교한다.

실행 기준은 [한국어 실험 계획](docs/KOREAN_EXPERIMENT_PLAN.md)이다. 새 실험은 `data/curated/korean_v2/`, `artifacts/korean_v2/`, `reports/korean_v2/`에 분리한다. 아래의 검색 중심 설명·한영 모델·기존 canonical 포인터는 이전 설계와 재사용 자산의 기록이며 현재 실험의 완료 증거가 아니다.

실제로 실행한 한국어 311,661건 전처리·4종 분류 비교·Spark 처리 결과와 PPT 구성은 [실험 결과 및 발표 자료](docs/KOREAN_EXPERIMENT_RESULTS.md)에 정리했다. 한국어 모델 API와 입력·점수·표현 후보·모델 근거를 보여주는 웹 시연을 연결했다. [웹 시연 실행 안내](docs/KOREAN_WEB_DEMO.md), [날짜별 진행 기록](docs/progress/README.md)을 따른다. 문장 임베딩·유사 사례 검색은 후속 작업이다.

```bash
uv run --no-sync python -m bigdb_mvp.korean_web
```

프로젝트 실행 환경에서 `http://127.0.0.1:8086/`에 접속한다. 모델 근거는 실제 문자 특징이며 정확한 혐오 구간이나 유사 사례 검색 결과를 뜻하지 않는다.

## 이전 설계와 자산 기록

전체 사람 라벨 혐오표현 코퍼스에서 입력과 비슷한 사례를 빠르게 검색하고, 이웃의 정답 레이블·유사도·출처를 근거로 `clean|harmful|review`를 판단하는 빅데이터 프로젝트다. 졸업논문 저장소와 실행 환경은 분리하며 논문 쪽 파일을 수정하거나 런타임 의존으로 연결하지 않는다.

현재 재설계의 주 대상은 한국어 6개 데이터셋이다. 혐오 여부와 원천이 제공하는 대상·표현 유형을 분리해 검색 근거로 사용한다. [한국어 세부 유형 재설계](docs/KOREAN_CATEGORY_REDESIGN.md)를 따른다.

현재 구현은 승인된 전체 레이블 데이터를 수집·정규화·중복 감사·역할별로 발행하는 전처리 파이프라인이다. 임베딩, FAISS, Top-K, 검색 API는 후속 로드맵이다.

## 프로젝트 정의

기존 논문의 LLM 판단을 SLM이 학습하는 분류 방식 대신 다음 구조를 목표로 한다.

```text
입력 문장
→ 전체 레이블 코퍼스의 문장 임베딩·벡터 인덱스 검색
→ Top-K 유사 사례의 레이블·유사도·출처 집계
→ clean / harmful / review 판단
→ 검색 근거와 함께 결과 제공
```

현재 9,968건 TF-IDF 로지스틱 회귀 모델은 새 시스템의 주 모델이 아니라 비교 기준선이다. 주 시스템은 기존 2,500건 cell cap을 제거하고 적법하게 사용할 수 있는 전체 데이터를 임베딩·색인한다. 연구 평가에서는 validation/test를 인덱스에서 제외하고, 평가와 정책을 동결한 뒤 운영 인덱스에 전체 승인 데이터를 포함한다.

## 수업 기술 적용

전처리 완료 범위는 zstd Parquet, provenance, 역할/누수 감사와 원자적 publication이다. 검색 인덱스와 Top-K 판단은 이 작업에 포함하지 않는다.

`PDF/117654-01-week-01.pdf`부터 `week-16.pdf`까지의 수업 흐름을 실제 시스템 구성에 연결한다.

- HDFS Bronze/Silver/Gold와 Parquet zstd로 전체 corpus를 저장한다.
- Hadoop Streaming으로 source×label 집계와 lexical 역색인을 만든다.
- Spark DataFrame·SQL로 동일 처리를 구현해 MapReduce와 성능을 비교한다.
- Elasticsearch Nori/ngram 검색과 FAISS dense 검색을 hybrid Top-K로 결합한다.
- Kafka는 corpus 갱신과 사용자 원문이 없는 운영 metric에 사용한다.
- Docker Compose로 전체 개발 스택을 재현하고 Kubernetes로 API·batch job을 배포한다.
- GitHub Actions에서 코드·데이터 품질·이미지 build·승인형 배포를 검증한다.
- Spark MLlib 분류·군집은 검색 시스템의 비교 분석에 사용한다.
- MySQL에는 provenance·artifact 관계 데이터를, MongoDB에는 가변 검색 문서를 저장한다.
- 생성형 AI는 코드·문서 초안에만 사용하며 정적·실행·통계·해석 검증 기록을 남긴다.

## 핵심 수치

- 6개 출처에서 라벨을 확인할 수 있는 감독학습 후보: 최대 **371,907건**
- 그중 라이선스를 문서에서 확인한 공개 데이터: **310,217건**
- 현재 로컬에 존재하는 라벨 데이터: **320,721건**
- 현재 논문 평가 후보: 중복 제거 후 **6,777건**
- 실제 논문 혼합 평가: 후보에서 균형 표집한 **900건**
  - Routing Calibration: 264건
  - Test: 636건
- 선택적 비지도 분석 후보: BEEP unlabeled **2,033,893건**

위 수치는 서로 의미가 다르다. 371,907건은 한국어 감독학습 후보 상한, 320,721건은 현재 디스크의 라벨 레코드, 900건은 기존 논문 평가 표본이다. 새 검색 시스템은 품질·라이선스 검증을 통과한 전체 레이블 코퍼스를 임베딩·색인 대상으로 사용한다.

## 현재 데이터 연결 상태

2026-09-15 기준 `bigdb-mvp data build --seed 42`는 한국어 6개 출처의 train을 현재 분류 기준선용 pool에 연결한다. 이 staging은 cap 없는 전체 검색 corpus의 기반으로 재사용한다.

- NIKL train 2,109건은 허가된 로컬 입력에서 일회성 staging한다.
- UnSmile train 15,005건은 pinned Arrow stream에서 읽고, 라벨이 없는 2건을 제외한 15,003건을 연결한다.
- KOLD published split 40,429건은 `OFF`를 이진 라벨로 변환하고 3,700개 기사 단위로 그룹화한다.
- BEEP train 7,896건은 고정 커밋의 댓글·기사 제목 자산을 함께 검증하고 기사 단위로 그룹화한다.
- K-MHaS train 78,977건과 K-HATERS train 172,158건은 고정 리비전·크기·SHA-256을 검증한다. K-HATERS의 빈 텍스트 1건은 제외 사유로 기록해 172,157건을 연결한다.
- 영어 Civil Comments는 기존 비교 자산으로만 보존하고, 현재 주 학습·평가 경로에서는 제외한다.

현재 생성된 9,968건 데이터와 SHA-256 `021b4b0938f3bcaa1270fca14acee7564a9ca91d8f2a05f612f577c75f00bb2d`는 기존 분류 기준선의 재현 자산으로 유지한다. 새 주 데이터는 언어×라벨당 2,500건 제한이 없는 `full_canonical` corpus가 된다. raw·staging·Parquet·embedding·vector index는 Git에서 제외하고 manifest에는 revision, SHA-256, 행 수와 안전한 집계만 기록한다.

### Full canonical 재현 명령

```bash
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/bigdb-uv-cache}" uv run --no-sync bigdb-mvp data full-build --fixture --seed 42 --output-root data/curated --json
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/bigdb-uv-cache}" uv run --no-sync bigdb-mvp data full-audit --output-root data/curated --json
```

`--fixture`는 8행의 로컬 전용 synthetic QA 입력이며, 같은 seed와 입력은 같은 logical/dataset digest를 만든다. 실제 전체 수집은 `--fixture`를 빼고 실행하며, 누락·제한·checksum drift source는 source-scoped JSON 오류로 fail-closed 처리한다. 산출물은 `full_canonical.generations/<logical_digest>/full_canonical.parquet`, manifest, 현재 generation pointer, trusted source contract이며 원문은 Git에 올리지 않는다. 기존 `data build`와 `data audit`의 sampled 의미는 변하지 않는다. HDFS Bronze/Silver/Gold 검증은 HDFS runtime과 접근 권한이 있을 때만 별도로 수행하며 현재 로컬 명령은 HDFS 성공을 주장하지 않는다.

Research profile은 train/research_index와 검증된 NIKL dev/calibration_query를 포함한다. hidden test와 검증되지 않은 validation/test/unlabeled 자산은 typed blocked inventory로만 기록한다. `--profile production`은 행을 복제하지 않고 별도 output root에 production 역할을 발행한다.

## 폴더 구성

```text
BigDB_Proj/
├── README.md
├── config/
│   └── data_sources.yaml       # 출처별 규모·라이선스·현재 상태
├── PDF/                        # 1~16주차 수업 자료
├── data/
│   ├── README.md               # 데이터 보관 정책
│   ├── raw/                    # 원본, Git 추적 금지
│   ├── processed/              # 정규화 중간 데이터, Git 추적 금지
│   └── curated/                # 역할 분리 완료 데이터, Git 추적 금지
├── docs/
│   ├── PROJECT_PROPOSAL.md     # 현재 상태 기준 전체 프로젝트 기획서
│   ├── PROJECT_PLAN.md         # 검색형 시스템 구현 로드맵
│   └── DATA_INVENTORY.md       # 데이터량·출처·사용 조건 상세 설명
├── reports/                    # 안전한 집계·발표 결과
├── artifacts/                  # 모델·평가 산출물, 기본 Git 추적 금지
├── src/                        # 이후 구현 코드
└── tests/                      # 이후 검증 코드
```

## 문서 읽는 순서

1. [현재 상태 기준 전체 프로젝트 기획서](docs/PROJECT_PROPOSAL.md)
2. [한국어 세부 유형 재설계](docs/KOREAN_CATEGORY_REDESIGN.md)
3. [데이터 목록과 사용 가능량](docs/DATA_INVENTORY.md)
4. [검색형 시스템 구현 로드맵](docs/PROJECT_PLAN.md)
5. [구조화된 출처 레지스트리](config/data_sources.yaml)
6. [데이터 보관 정책](data/README.md)

## 프로젝트 원칙

- 모든 승인된 레이블 데이터를 수집·정규화하고, 임베딩·색인은 후속 로드맵으로 둔다.
- 연구 평가에서는 train index와 calibration/test query를 분리하고, 평가 종료 후 운영용 전체 인덱스를 만든다.
- 최종 판단은 Top-K 이웃의 유사도·레이블·출처 합의를 사용한다.
- 유사도가 낮거나 이웃 레이블이 충돌하면 `review`로 보낸다.
- 라이선스가 확인되지 않은 원문은 로컬 전용으로 처리한다.
- 원문 댓글, embedding, vector index, 사용자 입력, 모델 가중치, 비밀정보는 Git에 올리지 않는다.
- 발표에는 원문 대신 출처별 건수, 라벨 분포, 중복률, 길이 분포 등 안전한 집계만 쓴다.
