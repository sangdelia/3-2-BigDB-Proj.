# 모델 학습과 평가

## 최종 모델 비교

한국어 공개 데이터 6종을 정제한 311,661문장을 기사·대화 그룹 단위로 나눴다. **학습 249,732문장 · 검증 30,580문장 · 시험 31,349문장**이다. 판정 기준은 검증 Macro-F1로 고르고, 시험에서 성능을 비교했다. 모델 B의 K-HATERS 평점 예측은 별도 과제다.

| 모델 | 내부 시험 Macro-F1 | 외부 APEACH Macro-F1 |
|---|---:|---:|
| A · 문자 TF-IDF + LR | 0.7784 | 0.8219 |
| KLUE-RoBERTa | 0.8103 | 0.8560 |
| A2 · mDeBERTa | 0.8107 | 0.8427 |
| KcBERT | 0.8213 | 0.8513 |
| KcELECTRA | 0.8381 | 0.8839 |
| P · KcELECTRA + 문맥 | 0.8445 | 0.8811 |

P의 내부 시험 점수는 기사 제목 또는 앞 발화를 제공할 수 있는 문장에서 이를 입력한 조건이다. 같은 내부 시험에서 문장만 입력한 P의 Macro-F1은 0.8381이었다. 외부 평가에는 중복을 제거한 참가자 작성 APEACH 예문 3,768건과 문장 입력만 사용했다. A2·KcELECTRA·P의 점수는 시드 3회 평균이다.

문자 모델 A가 놓친 유해 문장 1,000건에서는 문맥 포함 P의 탐지율이 KcELECTRA보다 18.7%p 높았다. A가 오탐한 정상 문장 307건에서는 P의 오탐률도 9.9%p 높았다. 두 값은 문맥을 제공하는 출처의 선별 집단에서 계산했다.

최종 비교 스크립트는 [`compare_all.py`](compare_all.py)다. 저장소 루트에서 `uv run --no-sync python experiments/compare_all.py`를 실행하면 준비된 모델별 결과를 모아 `reports/seed_baseline_20261201/comparison.json`을 생성한다.

## 중간발표 피드백 보완 실험 (2026-11-04)

모두 `/home/kyu/BigDB_Proj`(데이터·`.venv`·모델 파일이 있는 체크아웃)에서 실행한다. 서비스 모델과 기존 결과 파일은 바꾸지 않는다.

| 스크립트 | 내용 | 결과 |
|---|---|---|
| `learning_curve.py` | 모델 A 설정(2–5gram·20만·클래스 가중치) 그대로 train만 5/10/25/50/100%로 줄여 재학습. validation·test 고정. 다수 클래스 기준선도 계산 | `reports/postmidterm_20261105/majority.json`, `learning_curve/lc_*.json` |
| `fp_review.py` | 1차: 단일 조각 보류 규칙만. 실제 욕설(쓰레기·시발)까지 보류해 채택하지 않음 | `fp_review.json` |
| `fp_review2.py` | 2차: 경계 보류(R1) + 단일 조각 보류(R2). 처음 정한 기준(보류 ≤5%, 자동 판정 재현율 ≥ 기존)으로는 어떤 규칙도 선택되지 않음 | `fp_review2.json` |
| `fp_review3.py` | 3차: 기준을 "보류 ≤5%에서 validation Macro-F1 최대"로 바꿔 선택 → test 1회 평가 | `fp_review3.json` |
| `build_deck_v13.py` | 보완본 PPT 생성 스크립트 | `ppts/` |
| `update_slide9_pipeline.py` | HDFS–Spark 파이프라인 실행 결과(2026-11-05)를 PPT 9장에 반영 | `ppts/` |

```bash
cd /home/kyu/BigDB_Proj
POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python <worktree>/experiments/learning_curve.py <out> 0.05 0.1 0.25 0.5 1.0
POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python <worktree>/experiments/fp_review3.py <out>
```

## 주요 결과 (test)

- 다수 클래스(전부 유해) Macro-F1 0.3865 → 모델 A 0.7784
- 학습 곡선 test Macro-F1: 5% 0.7262 · 10% 0.7398 · 25% 0.7582 · 50% 0.7698 · 100% 0.7784
- 보류 규칙(R1: 43 ≤ 점수 < 48, R2: 조각 ≤ 2개·최대 비중 ≥ 60%·점수 < 80): 보류 4.79%, 자동 판정 정상 오탐률 27.86% → 23.64%, 유해 재현율 83.54% → 82.80%, Macro-F1 0.7783 → 0.7920. 보류 1,501건 중 844건은 실제 유해.
- 선택 기준을 결과를 본 뒤 한 번 바꿨으므로(2차 → 3차) 독립 검증으로 보지 않는다. 웹 서비스에는 반영하지 않았다.
