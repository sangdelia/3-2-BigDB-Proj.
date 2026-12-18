# 비교군 · 시드 반복 · 원인 검증 (2026-12-01)

모든 모델은 같은 데이터(`data/curated/korean_v2`)와 그룹 분할을 쓴다. 학습 설정은 3 epoch, lr 2e-5, batch 32, 클래스 가중 CE이고, epoch와 판정 기준은 검증 Macro-F1로 고른다. APEACH는 `reports/a2_multiseed_20261201_d4bffbd893b8/apeach.parquet`의 중복 제거본 3,768건이다. 대조 세트(`data/challenge_20261130`)는 설계 정답이라 진단용으로만 쓴다.

전체 수치: `comparison.json`. 재생성: `uv run --no-sync python experiments/compare_all.py`

## 비교표 (Macro-F1)

| 모델 | 시드 | 시험 | 시험(문장만) | APEACH | 대조 |
|---|---:|---:|---:|---:|---:|
| A: 문자 TF-IDF+LR | 1 | 0.7784 | 0.7784 | 0.8219 | 0.703 |
| KLUE-RoBERTa-base | 1 | 0.8103 | 0.8103 | 0.8560 | 0.821 |
| A2: mDeBERTa-v3-base | 3 | 0.8107 ± 0.0008 | — | 0.8427 ± 0.0042 | 0.810 |
| KcBERT-base | 1 | 0.8213 | 0.8213 | 0.8513 | 0.780 |
| KcELECTRA-base-v2022 | 3 | 0.8381 ± 0.0018 | — | 0.8839 ± 0.0035 | 0.865 |
| **P: KcELECTRA + 문맥 + 문맥 생략 0.5** | 3 | **0.8445 ± 0.0017** | 0.8381 ± 0.0007 | 0.8811 ± 0.0033 | 0.891 |

## 원인 검증 실험 (시드 20261010, 기준 모델 대비)

| 실험 | 시험 | 시험(문장만) | APEACH | 비고 |
|---|---|---|---|---|
| A2 + 라벨 정제 (2,803문장 제거) | 0.8116 → 0.8108 | — | 0.8386 → 0.8511 | 시험 McNemar p=0.74 |
| KcELECTRA + 라벨 정제 | 0.8398 → 0.8390 | — | 0.8800 → 0.8845 | 시험 p=0.24, APEACH p=0.20 |
| A2 + 문맥 | 0.8116 → 0.8196 | 0.8103 | 0.8386 → 0.8296 | 시험 p=4×10⁻¹⁰ |
| KcELECTRA + 문맥 | 0.8398 → 0.8469 | 0.8376 | 0.8800 → 0.8738 | |
| KcELECTRA + 문맥 + 생략 0.5 (P) | 0.8398 → 0.8461 | 0.8389 | 0.8800 → 0.8786 | 시험 p=3×10⁻⁵ |
| 3시드 평균 앙상블 | A2 +0.003, KcELECTRA +0.001 | | | |

- **라벨 정제 후보:** 세 A2 시드가 학습 후에도 |p − y| > 0.9로 반대한 학습 문장이다(`artifacts/deberta_fix_20261201/noise_drop_summary.json`). 결과를 보기 전에 규칙을 고정했다.
- **문맥:** BEEP·KOLD·NIKL의 `context_text`를 첫 번째 segment로 넣었다(최대 192토큰, 문맥 쪽을 먼저 자름).
- **시드 불안정:** 검증 F1이 기준값 0.38–0.50에서 평평하다. 판정이 바뀐 문장의 99.7%(A2)가 평균 점수 0.2–0.8 구간이다.

## 실행 환경 메모
- 학습은 systemd 사용자 유닛으로 실행했다(`experiments/run_seed_baseline.sh`, `run_queue.sh`, `run_ext_watch.sh`).
- `user@1015.service`의 작업 수 한도는 500이고 Orca 데몬과 공유한다. 그래서 CPU 스레드 풀을 4개로 제한했다(OMP/OPENBLAS/MKL/RAYON). 같은 이유로 `bigdb-web`에도 drop-in으로 스레드 제한을 걸었다.
- mDeBERTa 시드 20261203·20261204는 백본을 KcELECTRA로 바꾸기로 하면서 중단했다(`artifacts/deberta_v3_20261201_d4bffbd893b8/_stopped/`).
