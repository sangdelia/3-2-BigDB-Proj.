# 한국어 데이터 품질·전처리 점검 (EDA dashboard)

## 1. Purpose and scope

BigDB 중간 발표에서 학습 데이터의 EDA와 전처리 과정을 설명하는 정적 화면. `eda_dashboard/report.json`(부모 작업에서 생성하는 안전한 집계)만 읽는다. 원문 문장, 행별 해시, 행별 주석은 브라우저에 오지 않는다. 계정·업로드·저장·외부 요청은 없다. 빌드 과정이 없는 HTML/CSS/JS 세 파일로 구성하고, 외부 CDN·폰트·추적·차트 라이브러리는 쓰지 않는다.

흐름은 Netflix 결측치 점검 페이지(참고 템플릿)의 **진단 → 방법 비교 → 전후 결과 → 상세 표**를 따른다. 그 페이지의 색·폰트·상단 등급 타일·한쪽 컬러 테두리 결정 상자는 가져오지 않는다.

## 2. Visual direction

루트 `DESIGN.md`의 warm editorial utility를 그대로 따른다. 종이색 바탕, 진한 글자, 넓은 여백, 읽기 쉬운 한국어 제목. Layer A는 `minimalist-skill.md`(warm monochrome, 1px 경계선, 색은 의미에만 사용). 이 화면은 내부 발표용 보고서이므로 스크롤 진입 애니메이션, 배경 그라디언트, 그림자 같은 장식은 넣지 않는다. 새 브랜드 연구는 하지 않았다.

## 3. Tokens

루트 `DESIGN.md`의 토큰을 재사용하고, 이 화면에 필요한 토큰만 덧붙인다(＋ 표시).

| Token | Light | Dark | 용도 |
|---|---|---|---|
| canvas | #f7f6f3 | #171b18 | 페이지 바탕 |
| surface | #ffffff | #222823 | 표·패널 바탕 |
| ink | #242822 | #edf0e9 | 본문 |
| muted | #62665e | #b3bdaf | 보조 문구 |
| line | #d9ddd5 | #637160 | 표 행 구분선, 패널 경계 |
| accent | #263f32 | #c1d5b6 | 주 행동 배경, 단일 계열 막대 |
| accent-ink | #ffffff | #192419 | 주 행동 글자 |
| harmful / harmful-wash | #9f2f2d / #fdebec | #ffb8b1 / #512b2a | harmful 라벨 막대·글자 |
| clean / clean-wash | #346538 / #edf3ec | #cae5c0 / #2f4430 | clean 라벨 막대, 완료 상태 |
| focus | #587a52 | #587a52 | focus-visible 링 |
| ＋ accent-hover | #1b2e24 | #d3e3ca | 주 행동 hover/pressed |
| ＋ accent-wash | #e9efe7 | #2d3a2e | 채택된 방법 행 배경(톤 차이로 선택 표현) |
| ＋ track | #ecebe6 | #303830 | 막대의 빈 트랙, 보조 버튼 hover |
| ＋ control-line | #8a8f86 | #8c9a88 | 입력·보조 버튼 경계(3:1 이상) |
| ＋ pending / pending-wash | #7a5200 / #fbf3db | #f0d48a / #423617 | 미실행·대기 상태 글자와 바탕 |

- 색만으로 상태를 전달하지 않는다. 모든 막대 옆에 숫자를, 모든 상태 표시에 글자 라벨을 둔다.
- 글꼴: 시스템 한국어 sans(Apple SD Gothic Neo, Malgun Gothic, Noto Sans CJK KR). 해시와 필드 이름에만 시스템 monospace.
- 글자 크기: 14, 16, 18, 24, 32, 44px. 모바일 본문 17px, 보조 15px. 제목 700, 본문 400–500. 숫자는 `tabular-nums`.
- 간격: 4, 8, 12, 16, 24, 32, 48, 64px. 패널 radius 12px, 컨트롤 6px.
- 깊이: 그림자 없음. 경계는 1px `line` 실선만 쓴다.

## 4. Spacing and layout

Layout: EDA 발표 화면 - 긴 세로 보고서 안에 표·막대 비교를 차례로 읽어 내려가는 구조 -> content-limiter + stack, 두 개씩 놓는 영역은 overflow-safe intrinsic grid(switcher) (StyleGallery: skipped, 이번 작업에서 원격 저장소를 조회하지 않음; 기제는 layout-skill.md §2·§3을 따름); scroll owner: document(`html`); anti-patterns: 결과 영역 안의 중첩 세로 스크롤, 390px에서 표 때문에 생기는 가로 스크롤, 고정 사이드바, 내용 길이에 맞춰 늘어나지 못하는 고정 높이 패널.

- 최대 콘텐츠 폭 1200px, 좌우 여백 24px(모바일 16px). 섹션 사이 64px(모바일 48px).
- 1920px에서도 1200px 폭을 유지해 한 줄 길이를 읽을 수 있게 둔다.
- 나란히 놓는 영역은 `repeat(auto-fit, minmax(min(32rem, 100%), 1fr))`. 브레이크포인트 없이 좁아지면 한 열로 쌓인다.
- 모든 grid/flex 자식은 `min-width: 0`. 해시·필드 이름은 `overflow-wrap: anywhere`. 한국어 문단은 `word-break: keep-all`.
- 640px 이하에서 표는 행마다 "열 이름 / 값" 두 칸 구조로 바뀐다(가로 스크롤 없음).

## 5. Brief and components

### Brief

- **Primary action:** 집계 JSON 내려받기(하나). 테마 전환, 인쇄, 출처 필터·검색, 검색 초기화, 다시 시도는 모두 secondary 스타일이며 크기는 같다.
- **Information priorities:** 1) 원본 몇 행이 어떤 단계를 거쳐 최종 몇 행이 되었는가, 2) 출처별 구성과 결측(필수 결측 vs 원천 미제공 선택 주석), 3) 결측 처리 방법 비교와 실행 환경 상태.
- **Left out on purpose:** 상단 요약 숫자 타일(같은 수치가 처리 흐름 표에 있음), 상태 없는 배지, 한쪽 컬러 테두리 결정 상자, 섹션마다 붙는 부제, 원문 예시 문장, 합성 예시 값, 행 탐색기(원문을 제공하지 않으므로), 스크롤 애니메이션, localStorage 저장.
- **Required content:**
  - 제목 "한국어 데이터 품질·전처리 점검", 집계일(`generated_at`), 데이터 해시(`dataset_sha256`), 원본 해시(`raw_dataset_sha256`), 실행 범위(`scope`).
  - 처리 흐름: 필수값 검사 → 라벨 충돌 제외 → 중복 병합 → 최종 데이터, 단계별 입력/제외/출력 행과 설명(`pipeline`), 요약 수치(`summary`).
  - 출처별 표: 원본, 정제(parsed), 최종, clean, harmful, 문맥 보유, 대상 주석, 표현 주석. source 선택 필터, 출처명 검색, 일치 없음 상태와 초기화.
  - 결측 표: 필수 필드와 선택 주석을 분리. 선택 주석은 "정답 없음"이나 최빈값으로 채우지 않는다는 설명.
  - 라벨 분포, 출처별 라벨 구성, 문자 길이 통계(개수·최소·중앙값·95백분위·최대·평균)와 분포, 출처별 길이, 분할 표와 분할 간 중복(`text_overlap`, `group_overlap`).
  - 대상(`targets`)·표현(`expressions`) 주석 분포와 "원천 접두사가 붙은 주석, 통일된 혐오 유형 아님" 설명.
  - 방법 비교: 선택 주석 보존(채택) vs 선택 필드까지 완전 삭제(비교용), 시작/남는/삭제 행, 이유. "삭제가 많다고 품질이 좋아진 것이 아님" 설명.
  - 실행 환경: Hadoop은 보고서 `status`/`label` 그대로, Spark 시간은 과거 실제 기록임을 표기. 현재 상태와 향후 적용을 분리.
  - `notes` 목록.
- **Data shape → component:** 단계 순서 → 번호 목록(흐름) + 표. 여러 출처 비교 → 필터 가능한 표. 분포 → 가로 막대 목록(숫자 동반). 두 방법 비교 → 표(채택 행은 톤 배경 + "채택" 글자). 실행 상태 → 정의 목록.

### Reusable primitives

| Primitive | 구성 | States |
|---|---|---|
| `btn btn-primary` | accent 배경, accent-ink 글자, 44px 높이, radius 6 | default, hover/pressed(accent-hover), focus-visible(3px focus 링), disabled(`aria-disabled`, 50% 불투명, href 없음) |
| `btn btn-secondary` | surface 배경, 1px control-line 경계 | default, hover/pressed(track 배경), focus-visible, disabled |
| `field` | 보이는 label + select 또는 search input, 44px | default, focus-visible, 값 있음 |
| `data-table` | 1px 행 구분선, 숫자 열 오른쪽 정렬, `caption`은 화면 낭독용 | 일반, 채택 행(`is-selected`: accent-wash + "채택" 글자), 빈 결과 행(`empty-row`: 안내 + 초기화 버튼), 640px 이하 쌓기 |
| `bar` | track 위 fill, `aria-hidden`; 옆에 숫자 텍스트 필수 | 단일(accent), clean, harmful, 0 값(fill 없음) |
| `stack-bar` | clean/harmful 두 구간 + 범례 텍스트 | 일반, 합계 0(트랙만) |
| `bar-list` | 라벨 / 막대 / 값 3열 grid | 일반, 긴 라벨 줄바꿈 |
| `chip` | 상태 값이 있을 때만. 14px, radius 6, wash 배경 + 같은 계열 글자 | done(clean), pending(pending), neutral(track) |
| `flow` | `ol`, 단계 번호·이름·남은 행·제외 행 | 일반 |
| `stat-list` | `dl` 한 줄 나열(타일 아님) | 일반 |
| `status-panel` | live region, 메시지 + 다시 시도 버튼 | loading, error(원인 문구 + 재시도), hidden(성공) |

## 6. Behavior and states

- 첫 화면은 loading 상태: "집계를 불러오는 중입니다." 보고서 영역은 `hidden`, 주 행동은 비활성. 가짜 수치나 골격 숫자를 그리지 않는다.
- 실패(네트워크, HTTP 오류, JSON 구문 오류, `schema_version` 또는 필수 필드 불일치): 원인을 상태 패널에 쓰고 다시 시도 버튼을 보인다. 이전 성공 결과가 없으면 보고서 영역은 계속 숨긴다.
- 성공: 상태 패널을 숨기고 보고서를 보여 준다. 내려받기 링크에 `report.json` href를 연결한다.
- 출처 필터/검색은 출처 표에만 적용한다. 결과 개수를 live region으로 알린다. 일치 없음이면 표 안에 안내와 "필터 초기화" 버튼을 보인다.
- 테마: 기본은 시스템 설정. 버튼은 현재 반대 테마 이름("어두운 화면으로 보기")을 보여 주고 `data-theme`을 바꾼다. 저장하지 않는다.
- 인쇄: 버튼, 목차, 필터, 상태 패널을 숨기고 light 토큰으로 인쇄한다. 표 머리글 반복, 표 행과 막대 목록 항목은 페이지 사이에서 끊지 않는다.
- 외부 문자열은 모두 `textContent`/text node로 넣는다. `innerHTML`을 쓰지 않는다. 렌더링을 지연시키는 타이머·애니메이션 없음.

### Script modules

빌드 과정 없이 `<script type="module" src="app.js">`로 불러오는 ES module. 의존 모듈은 `modulepreload`로 미리 받는다. 각 파일의 순수 코드는 250행 이하로 유지한다. npm 의존성은 없다.

| 파일 | 책임 |
|---|---|
| `format.js` | 숫자·비율·날짜·초 표기, 라벨 이름, 합계. DOM 의존 없음 |
| `dom.js` | `h`/`fill`, 표 셀·행 머리·빈 행, `bar`/`stackBar`/`barItems`, 정의 목록 쌍 |
| `contract.js` | `report.json` 불러오기와 입력 계약 검증. 실패는 `ReportError(kind)`(network, http, json, contract, render) |
| `render-quality.js` | 출처 정보, 처리 흐름, 출처 표와 필터 결과, 결측, 방법 비교, 실행 환경, 참고 사항 |
| `render-distribution.js` | 라벨 분포, 출처별 라벨 구성, 문자 길이, 분할, 선택 주석 분포 |
| `app.js` | 진입점. 로딩·오류·결과 상태, 재시도, 출처 필터 이벤트, 테마, 인쇄, 내려받기 |

## 7. Data meaning rules

- `rate`는 0–1 비율이며 화면에서는 %로 바꾼다.
- 문자 길이는 저장된 원문의 Unicode 코드포인트 수다. 정규화 후 길이와 섞지 않는다.
- `targets`/`expressions`는 원천 접두사가 붙은 주석이다. 하나의 혐오 유형 체계로 합쳐 해석하지 않는다.
- 선택 주석 결측은 "원천에서 제공하지 않음"이다. "정답 없음"이나 최빈값으로 채우지 않는다.
- Hadoop 상태는 보고서의 `label`과 `status`를 그대로 표시한다. `completed`는 done 톤, `pending`과 `failed`는 완료처럼 보이지 않게 pending 톤, 그 밖의 값(Spark의 `historical` 등)은 중립 톤이다. Spark 시간은 과거에 기록된 실제 실행 값으로 표기한다.
- 문자 길이 설명은 `length.unit` 문구를 그대로 기준으로 보여 준다.

## 8. Accessibility and pending evidence

- 랜드마크(header/nav/main/footer), 본문 건너뛰기 링크, 보이는 라벨, focus-visible 링, 44px 컨트롤, AA 대비, 200% 확대 시 한 열 재배치.
- 실제 브라우저 캡처(390/1440/1920, light/dark, 인쇄 미리보기)와 Lighthouse 감사는 부모 작업에서 수행한다. 이 문서는 그 결과를 주장하지 않는다.
