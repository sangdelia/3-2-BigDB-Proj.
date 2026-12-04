# BigDB 전처리·EDA 화면

이전 Netflix 결측치 처리 화면의 진단·방법 비교·전후 결과 흐름을 적용했다. Claude CLI가 HTML/CSS/JavaScript 화면을 제작했고, Python으로 생성한 실제 집계 `report.json`을 읽는다. 원문 문장과 행별 주석은 웹 파일에 포함하지 않는다.

프로젝트 루트에서 실행:

```bash
.venv/bin/python -m bigdb_mvp.experiments.eda_report
.venv/bin/python -m http.server 8092 --bind 127.0.0.1 --directory eda_dashboard
```

<http://127.0.0.1:8092/>에서 연다. `file://`로 HTML을 직접 열면 JSON fetch가 차단될 수 있다. 외부 라이브러리·폰트 CDN은 사용하지 않는다. 출처 필터·검색·필터 초기화·명암 테마·집계 JSON 다운로드·오류 재시도를 제공한다.

- 값의 의미와 처리 방식: `../docs/EDA_PREPROCESSING_2026-10-29.md`
- 디자인 기준: `DESIGN.md`
- 집계 원본: `../reports/eda_20261029/report.json`
- 실제 Chrome 캡처: `../reports/eda_20261029/web/`
- 운영 모델 오류 진단: `../reports/validation_audit_20261029/README.md`

선택 항목의 빈 값은 원천 미제공·비해당을 포함한다. 문장·라벨·출처의 필수값 결측과 구분하며 임의 대체하지 않는다. Hadoop 완료 표시는 검증 영수증에 근거하며, 단일 서버 HDFS와 LocalJobRunner 실행을 뜻한다.
