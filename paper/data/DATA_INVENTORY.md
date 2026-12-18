# 데이터 목록과 사용 가능량

기준일: 2026-09-15

## 재현 가능한 full-canonical 명령

```bash
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/bigdb-uv-cache}" uv run --no-sync bigdb-mvp data full-build --fixture --seed 42 --output-root data/curated --json
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/bigdb-uv-cache}" uv run --no-sync bigdb-mvp data full-audit --output-root data/curated --json
```

Fixture는 8행 synthetic QA 모드이며 실제 source 라이선스를 대신하지 않는다. 실제 등록 source 전체는 `--fixture` 없이 실행한다. `full-build`의 결과는 generation별 zstd `full_canonical.parquet`, safe manifest, pointer, trusted source contract이고, raw/staging/restricted 원문과 canonical Parquet는 Git에서 제외한다. 같은 입력과 seed의 재실행은 digest가 같고 generation을 원자적으로 교체한다. source가 unavailable이거나 restricted/local-only 입력이 없으면 source-scoped 오류와 nonzero exit를 내며 partial generation을 승인하지 않는다. `data build`/`data audit`는 기존 sampled baseline 명령으로 유지한다. HDFS Bronze/Silver/Gold와 로컬 집계 일치는 HDFS runtime·권한·입력이 제공될 때만 조건부 검증하며 현재 검증 완료로 기록하지 않는다.

## 1. 수량을 구분하는 기준

데이터량은 다음 네 수준으로 나눠야 한다.

1. **원 출처 규모**: 공식 데이터 카드나 저장소가 밝힌 전체 건수
2. **감독학습 후보량**: 현재 공개된 정답 라벨을 확인할 수 있는 건수
3. **현재 로컬 보유량**: 이 컴퓨터에서 실제로 확인한 파일의 행 수
4. **논문 사용량**: 졸업논문에서 학습 또는 최종 평가에 실제로 사용한 수

따라서 “전체 데이터를 활용한다”는 말은 모든 행을 같은 연구 인덱스에 넣고 평가한다는 의미가 아니다. 전체 데이터는 수집·품질 검사·임베딩 대상이며, 연구 평가 중에는 `train` 역할만 검색 인덱스에 넣고 `calibration`과 `test`는 질의로 독립 보존한다. 평가와 정책을 동결한 뒤에는 적법한 전체 레이블 데이터를 운영 인덱스에 포함한다.

## 2. 전체 요약

| 구분 | 건수 | 의미 |
|---|---:|---|
| 감독학습 최대 후보 | **371,907** | 6개 출처에서 현재 정답 라벨을 확인할 수 있는 행의 합, 중복 제거 전 |
| 라이선스 확인 공개 후보 | **310,217** | K-MHaS 109,692 + K-HATERS 192,158 + BEEP 공개 라벨 8,367 |
| 라이선스 확인 제한 후보 | **18,742** | UnSmile 전체. CC BY-NC-ND 4.0에 따라 로컬 비상업 분석만 허용하고 파생 재배포는 차단 |
| 라이선스 추가 확인 필요 | **42,948** | NIKL 라벨 2,519 + KOLD 40,429 |
| 현재 로컬 라벨 데이터 | **320,721** | 공식 train을 연결한 세 원천과 기존 로컬 라벨 행의 합 |
| 현재 로컬 전체 레코드 | **322,378** | 위 수치에 라벨 없는 NIKL test 1,657건 포함 |
| 논문 평가 후보 | **6,777** | 논문용 6개 출처 cache에서 exact 중복 제거 후 수 |
| 논문 최종 혼합 평가 | **900** | 출처별 150건, 적절 75·부적절 75 균형 표집 |
| 논문 Calibration / Test | **264 / 636** | 정책 선택용과 최종 평가용을 분리 |
| 선택적 비지도 후보 | **2,033,893** | BEEP가 별도로 제공하는 unlabeled 댓글, 감독학습 건수에서 제외 |

감독학습 최대 후보 371,907건은 다음 합이다.

```text
NIKL 2,519
+ UnSmile 18,742
+ KOLD 40,429
+ K-MHaS 109,692
+ K-HATERS 192,158
+ BEEP 8,367
= 371,907건
```

이 값은 수집 전 계획 상한이다. K-HATERS에는 이전 연구에서 가져온 댓글 8,041건이 포함되어 있어 BEEP 등과 출처 간 중복이 생길 수 있고, 완전·근사 중복 제거 뒤의 실제 canonical 행 수는 더 작아질 수 있다.

## 3. 출처별 상세

| 데이터셋 | 도메인·라벨 | 원 출처 규모 | 감독학습 후보 | 현재 로컬 | 라이선스·사용 판단 |
|---|---|---:|---:|---:|---|
| NIKL AI말평 2025 | 대화 발화, 적절/부적절 | train 2,109 + dev 410 + test 1,657 | **2,519** | **4,176** | test 1,657건은 라벨이 없어 지도학습·정답 평가에서 제외. 배포 조건이 공개 데이터와 다르므로 허가된 로컬 입력으로만 취급 |
| Korean UnSmile | 온라인 문장, 다중 혐오·악플·clean | train 15,005 + valid 3,737 | **18,742** | **18,742** | 공식 저장소의 데이터 라이선스는 CC BY-NC-ND 4.0. 로컬 비상업 분석용으로만 연결하고 원문·파생 데이터 재배포는 차단 |
| KOLD | 뉴스 댓글과 기사 제목, 공격 여부·대상·span | 단일 공개 split 40,429 | **40,429** | **40,429** | 현재 HF 카드에 명시 라이선스가 없음. 로컬 분석 전용으로 두고 원 저자 조건 확인 후 공개 범위를 결정 |
| K-MHaS | 뉴스 댓글, 8개 혐오 범주와 non-hate | train 78,977 + validation 8,776 + test 21,939 | **109,692** | **78,977** | `CC BY-SA 4.0`. 공식 고정 커밋의 전체 train을 연결했으며 validation/test는 후속 평가 자산으로 분리 |
| K-HATERS | 뉴스 댓글, Normal/Offensive/L1/L2와 대상 | train 172,158 + validation 10,000 + test 10,000 | **192,158** | **172,158** | `CC BY 4.0`. 공식 고정 리비전의 전체 train을 검증했고 빈 텍스트 1건만 제외 |
| BEEP | 연예 뉴스 댓글, none/offensive/hate와 기사 제목 | 인간 주석 9,381 + unlabeled 2,033,893 | **8,367** | **7,896** | `CC BY-SA 4.0`. train 댓글 7,896건과 같은 순서의 기사 제목 7,896건을 함께 고정해 그룹 누수를 차단 |

### 현재 로컬 파일 실측

Polars로 원문 내용을 출력하지 않고 행 수와 라벨 분포만 집계했다.

| 파일 집합 | 행 수 | 비고 |
|---|---:|---|
| NIKL train | 2,109 | appropriate 691, inappropriate 1,418 |
| NIKL dev | 410 | appropriate 139, inappropriate 271 |
| NIKL test | 1,657 | 정답 라벨 없음 |
| UnSmile train + valid | 18,742 | 로컬 HF Arrow cache 전체 |
| KOLD | 40,429 | 로컬 HF Arrow cache 전체 |
| K-MHaS 공식 train | 78,977 | 고정 커밋과 SHA-256 검증 완료 |
| K-HATERS 공식 train | 172,158 | 172,157건 승인, 빈 텍스트 1건 제외 |
| BEEP 공식 train | 7,896 | 댓글과 기사 제목 행 수가 모두 7,896으로 일치 |
| 합계 | **322,378** | 라벨 보유 320,721 + NIKL unlabeled test 1,657 |

새로 고정한 K-MHaS·K-HATERS·BEEP train 원본 4개의 실제 크기는 합계 55,918,528 bytes, 약 53.3 MiB다. 모델 파일과 실험 결과 CSV는 포함하지 않았다.

## 4. 논문에서 실제로 사용한 구조

졸업논문의 최종 모델 학습과 혼합 평가는 서로 다른 데이터 구조다.

### 모델 학습

| 조건 | 사용량 | 역할 |
|---|---:|---|
| NIKL SFT-full | 2,109 | 기본 Fast Gate 학습 |
| NIKL SIB | 2,108 | teacher 응답 성공 건 |
| NIKL SIB-v2 | 1,703 | teacher 최종 라벨이 원 정답과 일치한 건만 사용 |

Mixed-domain 데이터는 현재 논문 모델 가중치 학습에 사용하지 않았다.

### 6개 출처 혼합 평가 후보와 최종 표본

| 출처 | cache 후보 | exact 중복 제거 후 | 논문 선택 | Calibration | Test |
|---|---:|---:|---:|---:|---:|
| NIKL | 410 | 410 | 150 | 44 | 106 |
| UnSmile | 500 | 500 | 150 | 44 | 106 |
| KOLD | 500 | 500 | 150 | 44 | 106 |
| K-MHaS | 2,100 | 2,099 | 150 | 44 | 106 |
| K-HATERS | 2,100 | 2,100 | 150 | 44 | 106 |
| BEEP | 1,171 | 1,168 | 150 | 44 | 106 |
| 합계 | **6,781** | **6,777** | **900** | **264** | **636** |

각 출처에서 적절 75건과 부적절 75건을 고정 seed `20260716`으로 표집했다. 이 900건은 원 데이터 전체를 대표하는 자연 발생 분포가 아니라, 도메인과 라벨 영향을 통제하기 위한 균형 평가 pool이다.

## 5. 전처리 역할과 후속 로드맵

| 단계 | 사용하는 범위 | 목적 |
|---|---|---|
| 수집·원장 | 라이선스가 허용하는 전체 행 | revision, checksum, 행 수, 출처, 라이선스 기록 |
| 정규화·EDA | 합법적으로 처리 가능한 전체 행 | 스키마 통일, 라벨·길이·중복·도메인·맥락 분석 |
| research profile | train 역할 전체와 검증된 NIKL dev query | 역할·누수·중복이 감사된 전처리 산출물 |
| blocked inventory | pin을 증명하지 못한 split | 가짜 receipt·라벨 없이 차단 사유 보존 |
| 최종 평가 | 연구 인덱스에 없는 test 질의 | Recall@K, MRR, F1, FPR, FNR, 지연시간 측정 |
| production profile | 승인된 레이블 행 전체, 행 중복 없음 | 후속 운영 인덱스의 입력 |
| 분류 기준선 | 현재 9,968건 균형 표본 | 검색형 판단과 TF-IDF logistic classifier 비교 |
| 대시보드 | 안전한 이웃 metadata와 집계값 | 유사도·레이블·출처 근거 및 성능 시연 |

K-MHaS train 78,977건, K-HATERS train 172,158건, BEEP train 7,896건은 공식 고정 리비전의 원본 자산을 검증해 staging에 연결한다. 검증되지 않은 validation/test/unlabeled 자산은 typed blocked inventory에만 기록한다. NIKL dev는 검증된 로컬 파일로 calibration_query에 연결하고 hidden test는 unlabeled inventory로 보존한다. 임베딩과 vector index는 후속 범위다.

## 6. 공통 이진 라벨 매핑

| 출처 | appropriate | inappropriate |
|---|---|---|
| NIKL | 원 라벨 appropriate | 원 라벨 inappropriate |
| UnSmile | `clean=1`인 순수 clean 행 | 지원되는 혐오·악플 범주가 있는 행 |
| KOLD | `OFF=false` | `OFF=true` |
| K-MHaS | `[8]` 단독 | `0`부터 `7`까지의 문서화된 라벨 중 하나 이상이며 `8`이 없는 조합 |
| K-HATERS | `normal` | `offensive`, `l1_hate`, `l2_hate` |
| BEEP | `none` | `offensive`, `hate` |

K-HATERS는 반드시 원 `label.strip().lower()` 후 매핑한다. 미지 라벨은 적절로 대체하지 않고 제외 사유로 기록한다. K-MHaS의 `8`과 혐오 라벨이 함께 있거나 문서화되지 않은 값도 fail-closed 제외한다. `review`는 정답 라벨이 아니라 운영 행동이다.

## 7. 발표에서 사용할 권장 문장

> 본 프로젝트는 NIKL, UnSmile, KOLD, K-MHaS, K-HATERS, BEEP의 6개 데이터셋에서 정답 라벨을 확인할 수 있는 최대 371,907건을 전체 검색 코퍼스 대상으로 정의한다. 연구 단계에서는 train 역할을 임베딩·색인하고 calibration/test는 질의로 분리해 검색 품질과 레이블 판단 성능을 측정한다. 평가 후에는 적법한 전체 레이블 데이터를 운영 인덱스에 포함한다. 기존 졸업논문은 이 전체 규모를 사용한 것이 아니라 당시 확보한 6개 출처 후보 6,777건에서 균형 표집한 900건을 독립 평가에 사용했다.

“원 데이터 전체에서 라벨링과 분석을 통해 500개로 제한했다”는 표현은 정확하지 않다. 초기 논문 실험에는 NIKL 200 + UnSmile 200 + KOLD 100으로 구성한 500건 평가셋이 있었지만, 최신 주 평가는 6개 출처 900건이다. 새 빅데이터 프로젝트에서는 “합법적 전체 레이블 데이터를 수집·정규화·임베딩하고, 유사 사례 검색과 레이블 집계로 판단하되 연구 평가에서는 질의 데이터를 인덱스에서 분리한다”라고 설명하는 것이 맞다.

## 8. 근거와 출처

### 공식 출처

- NIKL: AI말평 2025 제공 데이터를 이 컴퓨터의 허가된 로컬 파일로 사용
- UnSmile: https://github.com/smilegate-ai/korean_unsmile_dataset
- KOLD 논문: https://aclanthology.org/2022.emnlp-main.744/
- KOLD 배포본: https://huggingface.co/datasets/nayohan/KOLD
- K-MHaS 데이터 카드: https://huggingface.co/datasets/jeanlee/kmhas_korean_hate_speech
- K-MHaS 논문: https://aclanthology.org/2022.coling-1.311/
- K-HATERS 데이터 카드: https://huggingface.co/datasets/humane-lab/K-HATERS
- K-HATERS 논문: https://aclanthology.org/2023.findings-emnlp.952/
- BEEP 저장소: https://github.com/kocohub/korean-hate-speech
- BEEP 논문: https://aclanthology.org/2020.socialnlp-1.4/

### 로컬 수치 근거

- `/home/kyu/Coulmn/hate-speech-grad-thesis/experiments/data/external/external_manifest.json`
- `/home/kyu/Coulmn/hate-speech-grad-thesis/experiments/data/redefined/mixed_deploy_ext_manifest.json`
- `/home/kyu/Coulmn/hate-speech-grad-thesis/paper/kharc_kiit_draft.md`
- `/home/kyu/Coulmn/hate-speech-sib/experiments/data/nikl_train.json`
- `/home/kyu/Coulmn/hate-speech-sib/experiments/data/nikl_dev.json`
- `/home/kyu/Coulmn/hate-speech-sib/experiments/data/nikl_test.json`
- 로컬 Hugging Face cache의 UnSmile·KOLD `dataset_info.json` 및 Arrow 파일
- BigDB `data/raw/downloads`의 SHA-256 sidecar와 `data/raw/staging/*.receipt.json`
