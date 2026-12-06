# 혐오체인 웹 설계

## 목적과 범위

한국어 문장을 입력하면 제안 모델 P의 판정, 판정 기준과 어절별 점수 변화를 보여준다. 모델별 판정과 점수는 별도의 모델 비교 화면에서 확인할 수 있다. 실험에서 P는 기사 제목이나 앞 발화를 사용할 수 있고, 현재 웹 화면의 입력은 문장 한 개다.

## 화면 구성

| 화면 | 주요 내용 |
|---|---|
| 탐지하기 | 문장 입력과 예시, P의 혐오·비혐오 판정, 점수·기준점·기준과의 차이, 어절 제외 전후 점수 |
| 모델 비교 | 동일 입력에 대한 6개 모델의 점수와 판정, 정답 선택 시 오탐·미탐, 문자 모델 A의 상세 근거 |
| 데이터·모델 | 데이터 출처, 통합·분할 방식, 모델별 입력 및 역할 |
| 성능·오류 분석 | 내부 시험과 외부 평가, 미탐·오탐 사례, 문맥 효과 |

‘분석하기’를 누르면 화면에 맞는 분석 요청을 보낸다. 탐지 화면에서는 P만 호출한다. 모델 비교 화면에서는 예시 문장의 정답을 불러오거나 직접 선택할 수 있고, 모델별로 맞음·오탐·놓침을 표시한다. 입력을 바꾸면 이전 결과를 초기화한다.

## 판정과 설명

- 모델 6개 비교에는 A, A2, KcBERT, KLUE-RoBERTa, KcELECTRA, P가 포함된다. 각 점수는 해당 모델의 유해 확률에 100을 곱한 값이고, 판정 기준은 검증 데이터에서 모델별로 정했다.
- P의 어절 강조는 그 어절을 제외했을 때 달라지는 결과를 바탕으로 표시한다. 모델 판단에 대한 설명으로 해석한다. P 결과를 사용할 수 없으면 A의 판정과 문자 조각 근거를 표시한다.
- 모델 B의 K-HATERS 평점은 기본 판정 API의 별도 정보다. 6개 이진 분류 모델 비교에는 포함되지 않는다.
- 문자 모델 A가 학습한 특징을 하나도 인식하지 못하면 판단을 보류한다.

## 화면 스타일과 상호작용

- 차분한 종이색 배경, 진한 글자와 넓은 여백을 사용한다. 밝은 화면의 바탕색은 `#f7f6f3`, 본문은 `#242822`, 강조색은 `#263f32`다.
- 넓은 화면에서는 입력과 결과를 나란히 배치하고, 좁은 화면에서는 세로로 쌓는다. 상태에는 색과 함께 판정 문구를 표시한다.
- 입력은 분석 요청에 사용하며 결과 페이지를 새로고침하면 입력·결과 상태가 초기화된다. 출처가 있는 유사 댓글 검색은 초기 제안에 해당한다.

## 디자인 토큰

- Light: canvas #f7f6f3, surface #ffffff, ink #242822, muted #62665e, line #d9ddd5, accent #263f32, accent ink #ffffff.
- Dark: canvas #171b18, surface #222823, ink #edf0e9, muted #b3bdaf, line #637160, accent #c1d5b6, accent ink #192419.
- Harmful: light ink #9f2f2d / wash #fdebec, dark ink #ffb8b1 / wash #512b2a.
- Clean: light ink #346538 / wash #edf3ec, dark ink #cae5c0 / wash #2f4430.
- Focus: #587a52. Color never carries status without a text label.
- Typography: system Korean sans (Apple SD Gothic Neo, Malgun Gothic, Noto Sans CJK KR); monospace only for model diagnostics if needed.
- Font scale: 14, 16, 18, 24, 32, 44px. Mobile body 17px, secondary 15px. Heading weight 700, body 400–500.
- Space scale: 4, 8, 12, 16, 24, 32, 48, 64px. Panel radius 12px, controls 6px.
- Controls: minimum 44px height, clear focus ring, native disabled state, no decorative motion.

## 접근성과 검증 기준

입력과 버튼은 키보드로 조작할 수 있어야 하며 오류와 로딩 상태는 접근 가능한 텍스트로 제공한다. 좁은 화면, 긴 문장, 이모지, 확대 표시에서 입력·결과 영역을 확인한다.

실행 안내는 [프로젝트 README](README.md), 모델 평가 재현은 [실험 문서](experiments/README.md)를 참고한다.
