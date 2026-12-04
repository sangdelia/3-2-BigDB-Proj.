# Korean message analysis demo

## Purpose and scope

한국어 메시지를 입력하고 실제 모델의 문장 판단, 표현 후보, 점수 변화와 모델 근거를 확인하는 중간 발표용 화면. 연구용 로컬 시연이며 계정·기록·공유·업로드 기능은 없다.

## Visual direction

Warm editorial utility: 차분한 종이색 바탕, 진한 글자, 넓은 여백과 읽기 쉬운 한국어 제목. 기술 식별자 대신 사용자가 이해할 수 있는 판단·근거 문구를 먼저 보여준다. 입력과 결과는 같은 화면에 유지한다.

## Tokens

- Light: canvas #f7f6f3, surface #ffffff, ink #242822, muted #62665e, line #d9ddd5, accent #263f32, accent ink #ffffff.
- Dark: canvas #171b18, surface #222823, ink #edf0e9, muted #b3bdaf, line #637160, accent #c1d5b6, accent ink #192419.
- Harmful: light ink #9f2f2d / wash #fdebec, dark ink #ffb8b1 / wash #512b2a.
- Clean: light ink #346538 / wash #edf3ec, dark ink #cae5c0 / wash #2f4430.
- Focus: #587a52. Color never carries status without a text label.
- Typography: system Korean sans (Apple SD Gothic Neo, Malgun Gothic, Noto Sans CJK KR); monospace only for model diagnostics if needed.
- Font scale: 14, 16, 18, 24, 32, 44px. Mobile body 17px, secondary 15px. Heading weight 700, body 400–500.
- Space scale: 4, 8, 12, 16, 24, 32, 48, 64px. Panel radius 12px, controls 6px.
- Controls: minimum 44px height, clear focus ring, native disabled state, no decorative motion.

## Layout and behavior

Document owns page scroll. Desktop input/result split 5:7 columns, maximum content width 1200px. Below 800px stack input then result. Grid children use min-width:0. Candidate and source text wrap; message preview preserves whitespace. No fixed sidebar or nested scrolling result pane.

StyleGallery is a reference for split/stack composition, not copied content. Its external source is not required for this local prototype; CSS grid mechanics follow the loaded layout reference.

One primary action: 분석하기. Example buttons only populate input; 분석하기 triggers inference. Editing input invalidates old results. Busy state disables submission and examples, indicates progress in a live region. No result survives reset or refresh. System light/dark theme; no localStorage.

## Result meaning

Layout: signed classification evidence - explain the score in reading order → stacked disclosure and wrapping feature lists (skipped: host unreachable); scroll owner: document; anti-patterns: nested result scrolling, contribution values mistaken for probabilities, positive-only explanations.

주말 보강의 주 행동은 여전히 분석하기다. 우선순위는 판정 기준과의 차이 → 점수를 올리고 내리는 특징 → 삭제 비교의 유효성이다. 6종 분류 점수 아래에 기존 details/feature-list 토큰으로 양·음 특징을 한 목록씩 배치한다. 인식 특징이 없는 입력에서는 설명도 숨긴다. 후보 삭제 후 특징이 0이면 비교 점수를 표시하지 않고 보류 사유를 보여준다. 계산 합과 절편은 펼쳐 보는 상세 설명에 둔다.

K-HATERS rating scores are a separate leading section: group-directed Hate score, overall abusiveness and swear-word strength. Each row uses the existing score-row/metric-label primitives and a 24px rating value. All three show their own recognized-feature review state; a missing rating model shows unavailable, never a zero. No colour threshold is assigned to these ordinal expectations. A concise note explains the 0/50/100 source-grade anchors and that the output is an expected grade, not a probability or objective harm measure. Existing six-source classification and candidate evidence follow under explicit labels; candidate removal deltas apply to the six-source score only.

Overall 0–100 model score is distinct from candidate removal score changes. Candidate highlighting requires sentence harmful and positive removal drop. Diagnostic features may exist in clean results but never appear as confirmed harmful spans. Evidence is real model features, not source-case retrieval. Sentence HTML is rendered as text nodes, and Unicode code-point positions are converted using Array.from.

Review state: when no learned features are recognized, show 판단 보류 with the existing neutral text style. Hide the score meter and replace the score with an em dash. Explain the absent evidence; never present the intercept-only value as input analysis. Ordinary results show recognized feature count separately from positive explanation candidates.

## Accessibility and QA

Keyboard-accessible visible labels, semantic landmarks, status live region, errors next to input, aria-busy during request, focus moves to result heading after success. Korean paragraphs and labels keep words together; raw input and feature previews retain their existing overflow handling. Contrast AA in light/dark, 390px phone and desktop, 200% text zoom, long message, emoji, quotes and HTML inputs tested. Empty/error/loading/result states must work. No external fonts, trackers or CDN scripts.

## Accepted scope and pending evidence

Precise learned harmful-span prediction and source-case retrieval are not implemented. Authored demo observations are not measured span accuracy. Visual and functional QA evidence is recorded separately after actual browser execution. No Lighthouse score is asserted without a real audit.
