# 소논문 공개 자료 · 혐오체인 (2조)

**논문 제목:** 다출처 한국어 유해표현 통합 데이터에서 문맥 입력 분류기의 오류 분석: 문장 밖 대상을 겨냥한 공격의 탐지
(Error Analysis of a Context-Aware Classifier on Merged Multi-Source Korean Harmful Speech Data: Detecting Attacks Whose Target Lies Outside the Sentence)  

**저자:** 조규상, 서재철, 윤건호 (국립군산대학교 소프트웨어학과), 김장원 (교신저자)  
**과목:** 2026학년도 2학기 AI기반빅데이터프로젝트

이 폴더는 소논문에 쓰인 데이터 요약·실험 결과·그림·실험 코드 묶음을 모은 곳이다. 저장소의 나머지 폴더(`bigdata/`, `src/`, `experiments/`, `config/`, `data/`, `submission/`)에 있는 코드와 데이터 중 논문에 쓰인 것은 아래 표에 함께 적었다.

## 1. 데이터

| 파일 | 내용 | 논문 사용 위치 |
|---|---|---|
| [`../config/data_sources.yaml`](../config/data_sources.yaml) | 6개 공개 데이터(K-HATERS, K-MHaS, KOLD, Korean UnSmile, BEEP!, 국립국어원 AI말평)의 출처 URL·리비전·라이선스 | 3.1 데이터 통합, 표 1 |
| [`data/DATA_INVENTORY.md`](data/DATA_INVENTORY.md) | 출처별 규모·라벨 체계·라이선스 판단과 재배포 가능 여부 | 3.1, 표 1 |
| [`data/manifest.json`](data/manifest.json) | 정제 코퍼스(311,661문장) 스키마, 분할별 행 수, SHA-256 | 3.1 (학습 249,732 / 검증 30,580 / 시험 31,349) |
| [`../submission/input_sample.csv`](../submission/input_sample.csv) | 재배포가 허용된 3개 출처(K-HATERS·K-MHaS·BEEP!)에서 층화 추출한 5,946행 샘플 | 3.1 입력 형식 예시 |
| [`../data/challenge_20261130/challenge_draft.csv`](../data/challenge_20261130/challenge_draft.csv) | 동음이의어·부정문·인용 반박·우회 표기·짧은 문장 5종 대조 세트 80문장 | 4.1, 4.3 (대조 세트 결과) |
| [`results/hadoop_pipeline_20261112_RESULTS.md`](results/hadoop_pipeline_20261112_RESULTS.md), [`results/hadoop_pipeline_20261112_verification.json`](results/hadoop_pipeline_20261112_verification.json) | HDFS Bronze→Spark Silver→Gold 실행 결과와 Python 독립 집계 대조(7/7 일치) | 3.1, 그림 1 |

**원문 데이터는 올리지 않았다.** UnSmile은 CC BY-NC-ND 4.0이라 파생 재배포가 금지되고, KOLD와 NIKL(AI말평)은 재배포 조건이 명시되어 있지 않다. 정제 코퍼스 `corpus.parquet`(SHA-256 `364854dc…979d4a`)와 APEACH 평가본은 각 출처에서 내려받아 [`../src/bigdb_mvp/data/`](../src/bigdb_mvp/data/)와 [`../bigdata/`](../bigdata/)의 코드로 다시 만든다. 출처 링크는 `config/data_sources.yaml`과 논문 참고문헌 [1]–[6], [9]에 있다.

## 2. 실험 결과와 그림

| 파일 | 내용 | 논문 사용 위치 |
|---|---|---|
| [`figures/fig1_pipeline.png`](figures/fig1_pipeline.png) | 데이터 처리와 모델 구성 | 그림 1 |
| [`results/comparison.json`](results/comparison.json), [`results/seed_baseline_20261201_RESULTS.md`](results/seed_baseline_20261201_RESULTS.md) | 6개 모델의 시험·APEACH·대조 세트 Macro-F1, 시드 평균·표준편차, McNemar, 단일 시드 원인 검증 | 그림 2, 4.2, 표 3, 4.5 |
| [`figures/fig3_subset_accuracy.png`](figures/fig3_subset_accuracy.png), [`results/test_subsets.json`](results/test_subsets.json) | 전체·A 오답·문맥 출처 A 미탐/오탐 부분집합별 정확도 | 그림 3, 4.3, 4.4 |
| [`results/a2_multiseed_20261201_REPORT.md`](results/a2_multiseed_20261201_REPORT.md), [`results/a2_multiseed_20261201_PROTOCOL.md`](results/a2_multiseed_20261201_PROTOCOL.md) | mDeBERTa 3시드 반복 프로토콜과 결과, APEACH 중복 제거(3,768건) 기준 | 4.1, 4.2 |

그림 2(모델별 Macro-F1)는 `comparison.json`의 수치로 그렸으며 그림 파일은 소논문 본문에 삽입된 것을 기준으로 한다.

## 3. 코드

| 파일·폴더 | 목적 | 논문 사용 위치 |
|---|---|---|
| [`../src/bigdb_mvp/data/`](../src/bigdb_mvp/data/) | 출처별 원본 수집·공통 스키마 변환·중복 감사·기사/대화 그룹 분할(`split.py`) | 3.1 |
| [`../bigdata/`](../bigdata/) (`spark_pipeline.py`, `mapper.py`, `reducer.py`, `verify_pipeline.py`, `run_pipeline.sh`) | HDFS 적재, Spark 정제(라벨 충돌 1,638 제외·중복 3,272 병합), Spark SQL·MapReduce 집계, Python 교차검증 | 3.1, 그림 1 |
| [`../src/bigdb_mvp/experiments/classification*.py`](../src/bigdb_mvp/experiments/) | 문자 2–5그램 TF-IDF(20만 차원) + 로지스틱 회귀 모델 A 학습과 기준값 선택 | 3.2 |
| [`../experiments/deberta_train.py`](../experiments/deberta_train.py) | KLUE-RoBERTa·mDeBERTa-v3·KcBERT·KcELECTRA 미세조정, `--context --context-dropout 0.5`로 제안 모델 P 학습 | 3.2, 3.3 |
| [`../experiments/score_split.py`](../experiments/score_split.py), [`../experiments/eval_external.py`](../experiments/eval_external.py), [`../experiments/apeach_full.py`](../experiments/apeach_full.py) | 시험 분할 점수 산출(문맥 포함/문장만), APEACH·대조 세트 외부 평가 | 4.1, 4.2 |
| [`../experiments/compare_all.py`](../experiments/compare_all.py) | 모델별 Macro-F1·오탐률·시드 평균·McNemar 집계 → `comparison.json` | 그림 2, 4.2, 표 3 |
| [`../experiments/test_subsets.py`](../experiments/test_subsets.py), [`../experiments/error_types.py`](../experiments/error_types.py) | A 오답·문맥 출처 부분집합 정확도, 오류 유형 분석 | 그림 3, 4.3, 4.4, 표 2 |
| [`../experiments/noise_candidates.py`](../experiments/noise_candidates.py) | 세 시드가 공통으로 반대한 학습 문장 2,803건 선정(라벨 정제 조건) | 표 3, 4.5 |
| [`../data/challenge_20261130/make_pairs.py`](../data/challenge_20261130/make_pairs.py) | 대조 세트 80문장 초안 생성 | 4.1 |
| [`experiment_bundle/`](experiment_bundle/) | 제출용 실험 코드 묶음(혐오체인_실험코드.zip과 동일). 합성 입력 스모크 테스트와 [`실행방법.md`](experiment_bundle/실행방법.md) 포함 | 재현용 |
| [`../src/bigdb_mvp/korean_web.py`](../src/bigdb_mvp/korean_web.py), [`../src/bigdb_mvp/web/`](../src/bigdb_mvp/web/) | 윤건호 담당 웹 ‘혐오체인’ 시연(제안 모델 P 판정·어절 기여 표시) | 논문 본문 외 시연 |

## 4. 실행 방법

합성 입력으로 비교 코드가 동작하는지 확인하는 가장 짧은 방법이다(Python 3.11).

```bash
cd paper/experiment_bundle
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src" PYTHONUTF8=1
python examples/smoke_compare.py
# 마지막 줄: OK: metrics, package imports, and submitted compare_all.py on synthetic inputs
```

원래 데이터와 점수 파일로 논문 비교표를 다시 계산하는 방법, GPU로 모델을 새로 학습하는 방법은 [`experiment_bundle/실행방법.md`](experiment_bundle/실행방법.md)에 있다. HDFS·Spark 파이프라인은 [`../bigdata/README.md`](../bigdata/README.md), 모델 실험 전체는 [`../experiments/README.md`](../experiments/README.md)를 따른다.

## 5. 팀원별 역할 분담

| 담당 | 논문 장·절 | 그림·표 |
|---|---|---|
| 조규상 (팀장, 모델·실험) | Ⅰ 서론, Ⅲ.3.2 비교 모델, Ⅲ.3.3 제안 모델, Ⅳ.4.2 전체 성능, Ⅳ.4.5 원인 검증과 문맥 생략의 역할 | 그림 2 모델별 Macro-F1, 표 3 단일 시드 원인 검증 |
| 서재철 (데이터·오류 분석) | Ⅱ.2.3 일반화와 오류 진단, Ⅲ.3.1 데이터 통합, Ⅳ.4.3 어려운 문장에서의 효과, Ⅳ.4.4 문맥이 만드는 오류 | 표 1 통합 데이터, 그림 1 데이터 처리와 모델 구성, 표 2 문맥으로 고쳐진 사례 |
| 윤건호 (웹·서비스) | Ⅱ.2.1 한국어 유해표현 데이터, Ⅱ.2.2 탐지 모델, Ⅳ.4.1 실험 설정, 참고문헌, 웹 시연 코드 | 그림 3 부분집합별 정확도 |
| 3인 공동 (결론·활용 범위) | 요약·Abstract, Ⅳ.4.6 평가 범위와 활용 시 주의점, Ⅴ 결론 | — |
