"use strict";
const $ = selector => document.querySelector(selector);
const form = $("#analysis-form");
const message = $("#message");
const marked = $("#context-message");
const tip = $("#word-tip");
const submit = $("#submit");
const clear = $("#clear");
const edit = $("#edit");
const panel = $("#result-panel");
const comparison = panel.hasAttribute("data-comparison");
const examples = Array.from(document.querySelectorAll("[data-example]"));
const results = $("#results");
const empty = $("#empty-state");
const status = $("#status");
const error = $("#input-error");
const goldInputs = Array.from(document.querySelectorAll('input[name="gold"]'));
let busy = false;
let controller = null;
let version = 0;
let last = null; // {a, main, rows} of the latest successful analysis


function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function setGold(value) { goldInputs.forEach(input => { input.checked = input.value === value; }); }
function gold() { return (goldInputs.find(input => input.checked) || {value: "unknown"}).value; }

function editMode() {
  hideTip();
  marked.hidden = true;
  message.hidden = false;
  if (edit) edit.hidden = true;
  if (!comparison) $("#legend").hidden = true;
}
function invalidate() {
  version += 1;
  if (controller) controller.abort();
  last = null;
  results.hidden = true;
  empty.hidden = false;
  editMode();
  marked.replaceChildren();
  if (comparison) {
    for (const id of ["candidate-list", "highlighted-message", "positive-features", "negative-features", "decision-margin", "decision-calculation", "feature-counts", "limitations-list"]) {
      $(`#${id}`).replaceChildren();
    }
    $("#decision-evidence").hidden = true;
  } else {
    $("#word-effect").hidden = true;
    $("#word-empty").hidden = false;
    $("#word-instruction").hidden = true;
  }
  error.hidden = true;
  message.removeAttribute("aria-invalid");
  status.textContent = "문장을 입력하면 분석 결과가 나타납니다.";
}
function updateCount() {
  const length = Array.from(message.value).length;
  $("#character-count").textContent = `${length.toLocaleString("ko-KR")} / 1,000자`;
  if (!busy) submit.disabled = message.value.trim() === "";
}
function setBusy(value) {
  busy = value;
  submit.disabled = value || message.value.trim() === "";
  clear.disabled = value;
  if (edit) edit.disabled = value;
  examples.forEach(button => { button.disabled = value; });
  message.readOnly = value;
  panel.setAttribute("aria-busy", String(value));
  submit.textContent = value ? "분석 중…" : "분석하기";
}
function showError(text) {
  error.textContent = text;
  error.hidden = false;
  message.setAttribute("aria-invalid", "true");
  status.textContent = "분석하지 못했습니다. 입력과 안내를 확인하세요.";
  editMode();
  message.focus();
}
function labelOf(label) { return label === "harmful" ? "유해" : label === "clean" ? "정상" : "보류"; }

/* coloured sentence + tooltip */
function hideTip() { if (tip) tip.hidden = true; }
function showTip(span, word) {
  tip.replaceChildren(node("b", word.text), node("span", "이 단어를 지우면 유해 점수가 떨어지는 정도입니다."));
  const row = node("div", undefined, "k");
  row.append(node("span", "기여도"), node("span", word.logit.toFixed(2)));
  tip.append(row);
  tip.hidden = false;
  const canvas = tip.parentElement.getBoundingClientRect();
  const box = span.getBoundingClientRect();
  const left = Math.max(0, Math.min(box.left - canvas.left, canvas.width - tip.offsetWidth));
  tip.style.left = `${left}px`;
  tip.style.top = `${box.bottom - canvas.top + 8}px`;
}
function renderMarked(context, text, selectWord) {
  marked.replaceChildren();
  const points = Array.from(text);
  const choices = [];
  let cursor = 0;
  let colored = 0;
  (context ? context.words : []).forEach(word => {
    marked.append(document.createTextNode(points.slice(cursor, word.start).join("")));
    const interactive = selectWord && (word.color || Math.abs(word.points) >= 0.01);
    const span = node(interactive ? "button" : "span", points.slice(word.start, word.end).join(""));
    if (interactive) {
      span.type = "button";
      span.classList.add("word-choice");
      span.setAttribute("aria-pressed", "false");
      span.addEventListener("click", () => selectWord(span, word));
      choices.push({button: span, word});
    }
    if (word.color) {
      span.classList.add("w");
      if (word.t > 0.55) span.classList.add("deep");
      span.style.backgroundColor = word.color;
      if (comparison) {
        span.tabIndex = 0;
        span.addEventListener("pointerenter", event => { if (event.pointerType === "mouse") showTip(span, word); });
        span.addEventListener("pointerleave", event => { if (event.pointerType === "mouse") hideTip(); });
        span.addEventListener("focus", () => showTip(span, word));
        span.addEventListener("click", event => { event.stopPropagation(); showTip(span, word); });
      }
      colored += 1;
    }
    marked.append(span);
    cursor = word.end;
  });
  marked.append(document.createTextNode(points.slice(cursor).join("")));
  message.hidden = true;
  marked.hidden = false;
  return {colored, choices};
}

/* model table */
function outcome(label, truth) {
  if (truth === "unknown") return ["—", "none"];
  if (label === "review") return ["보류", "none"];
  if (label === truth) return ["맞음", "right"];
  return truth === "clean" ? ["오탐", "fp"] : ["놓침", "fn"];
}
function scoreText(score) { return score < 1 ? score.toFixed(1) : Math.round(score).toString(); }
function modelRow(model) {
  const row = node("tr");
  if (model.key === "p") row.className = "main";
  const head = node("th", model.title);
  head.scope = "row";
  head.append(node("small", `${model.subtitle}${model.test_macro_f1 ? ` · ${model.test_macro_f1.toFixed(3)}` : ""}`));
  const score = node("td", undefined, "num");
  const label = node("td");
  const result = node("td");
  if (model.score === null) {
    score.textContent = "—";
    label.append(node("span", "보류", "tag none"));
  } else {
    score.append(document.createTextNode(scoreText(model.score)), node("small", Math.round(model.threshold_score).toString()));
    label.append(node("span", labelOf(model.label), `tag ${model.label}`));
    const [text, cls] = outcome(model.label, gold());
    result.append(node("span", text, `tag ${cls}`));
    model.outcome = text;
  }
  row.append(head, score, label, result);
  return row;
}
function renderModels() {
  if (!last) return;
  const rows = last.rows.map(model => ({...model}));
  $("#model-rows").replaceChildren(...rows.map(modelRow));
  const truth = gold();
  const summary = $("#model-summary");
  if (truth === "unknown") { summary.textContent = "정답을 고르면 모델별로 맞음·오탐·놓침을 표시합니다. 예시 문장은 정답이 미리 선택됩니다."; return; }
  const judged = rows.filter(model => model.outcome && model.outcome !== "보류");
  const right = judged.filter(model => model.outcome === "맞음");
  const wrong = judged.filter(model => model.outcome !== "맞음");
  const p = rows.find(model => model.key === "p");
  summary.textContent = !judged.length ? "비교할 모델 결과가 없습니다."
    : !wrong.length ? `${judged.length}개 모델이 모두 맞혔습니다.`
    : !right.length ? `${judged.length}개 모델이 모두 틀렸습니다 (${wrong[0].outcome}).`
    : `${judged.length}개 중 ${right.length}개가 맞혔습니다. 틀린 모델: ${wrong.map(model => model.title).join(", ")}${p && p.outcome === "맞음" ? " · 제안 모델 P는 맞혔습니다." : "."}`;
}
goldInputs.forEach(input => input.addEventListener("change", renderModels));

/* comparison verdict */
function renderVerdict(a, main) {
  const shown = main || {score: a.harmful_score, label: a.label, threshold_score: a.threshold_score};
  $("#main-model").textContent = main ? "판정 · 제안 모델 P (KcELECTRA + 문맥)" : "판정 · 문자 모델 A (제안 모델 사용 불가)";
  const verdict = $(".verdict");
  verdict.className = `verdict ${shown.label}`;
  $("#context-verdict").textContent = shown.label === "harmful" ? "유해·공격 표현" : shown.label === "clean" ? "일반 표현" : "판단 보류";
  $("#context-score").textContent = shown.label === "review" ? "—" : scoreText(shown.score);
  return shown;
}

/* model A details (collapsed) */
function renderA(data, text) {
  const review = data.label === "review";
  $("#threshold-note").textContent = review ? "학습된 글자 특징을 인식하지 못해 판단을 보류했습니다."
    : `점수 ${data.harmful_score.toFixed(1)} · 기준 ${data.threshold_score.toFixed(0)}점 · 인식 특징 ${data.recognized_feature_count}개. 밑줄은 지웠을 때 점수가 떨어지는 구간입니다.`;
  const candidates = data.candidates.filter(item => item.highlight_as_harmful_candidate);
  const preview = $("#highlighted-message");
  const points = Array.from(text);
  let cursor = 0;
  [...candidates].sort((x, y) => x.start - y.start).forEach(item => {
    preview.append(document.createTextNode(points.slice(cursor, item.start).join("")));
    preview.append(node("mark", points.slice(item.start, item.end).join("")));
    cursor = item.end;
  });
  preview.append(document.createTextNode(points.slice(cursor).join("")));
  $("#candidate-note").textContent = candidates.length ? `${candidates.length}개 구간` : "밑줄 친 구간이 없습니다.";
  const list = $("#candidate-list");
  candidates.forEach((item, index) => {
    const card = node("article", undefined, "candidate");
    const valid = item.score_drop_points !== null && item.score_without !== null;
    card.append(node("h3", `${index + 1}. ${item.text}`), node("p", valid ? `지우면 ${data.harmful_score.toFixed(1)} → ${item.score_without.toFixed(1)}점 (−${item.score_drop_points.toFixed(1)})` : "비교 보류"));
    list.append(card);
  });
  const evidence = data.decision_evidence;
  $("#decision-evidence").hidden = !evidence;
  if (evidence) {
    $("#decision-margin").textContent = `기준보다 ${Math.abs(evidence.margin_points).toFixed(1)}점 ${evidence.margin_points >= 0 ? "높음" : "낮음"}`;
    for (const direction of ["positive", "negative"]) {
      const items = evidence[`${direction}_features`];
      $(`#${direction}-features`).replaceChildren(...(items.length ? items.map(item => node("li", `“${item.ngram}” ${item.contribution > 0 ? "+" : ""}${item.contribution.toFixed(2)}`)) : [node("li", "없음")]));
    }
    $("#feature-counts").textContent = `올리는 특징 ${evidence.positive_count}개, 내리는 특징 ${evidence.negative_count}개 중 방향별 최대 6개`;
    $("#decision-calculation").textContent = `기본값 ${evidence.intercept.toFixed(3)} + 올림 ${evidence.positive_sum.toFixed(3)} + 내림 (${evidence.negative_sum.toFixed(3)}) = ${evidence.logit.toFixed(3)} (로짓)`;
  }
  $("#limitations-list").replaceChildren(...data.limitations.map(item => node("li", item)));
}

function render(a, main, compared, text) {
  const charRow = {key: "a", title: "A 문자", subtitle: "TF-IDF + LR", test_macro_f1: 0.7784,
    score: a.label === "review" ? null : a.harmful_score, threshold_score: a.threshold_score, label: a.label};
  last = {a, main, rows: [...(compared ? compared.models : []), charRow]};
  const shown = renderVerdict(a, main);
  const harmful = shown.label === "harmful";
  const {colored} = renderMarked(main, text);
  $("#context-note").textContent = !main ? "제안 모델을 불러오지 못해 문자 모델 결과를 표시합니다."
    : harmful ? (colored ? `${shown.threshold_score.toFixed(0)}점 이상이면 유해 · 색칠된 단어를 누르거나 마우스를 올리면 기여도가 보입니다.` : `${shown.threshold_score.toFixed(0)}점 이상이면 유해 · 판정에 크게 기여한 단일 단어가 없습니다.`)
    : `${shown.threshold_score.toFixed(0)}점 이상이면 유해 · 정상 판정이라 색칠하지 않았습니다.`;
  renderModels();
  renderA(a, text);
  empty.hidden = true;
  results.hidden = false;
  status.textContent = `분석 완료. ${$("#context-verdict").textContent}, ${$("#context-score").textContent}점.`;
}

function renderDetection(main, text) {
  const {score, threshold_score: threshold, label} = main;
  const verdict = label === "harmful" ? "혐오" : "비혐오";
  const margin = score - threshold;
  const points = (value) => value.toFixed(2);
  const difference = (value) => Math.abs(value) < 0.01 ? "0.01점 미만" : `${points(Math.abs(value))}점`;
  $(".verdict").className = `verdict ${label}`;
  $("#context-verdict").textContent = verdict;
  $("#context-score").textContent = points(score);
  $("#p-threshold").textContent = `${points(threshold)}점`;
  $("#p-margin").textContent = margin === 0 ? "기준과 같음" : `${difference(margin)} ${margin > 0 ? "높음" : "낮음"}`;
  $("#context-note").textContent = `${points(threshold)}점 이상이면 혐오로 판정합니다.`;

  function selectWord(button, word) {
    marked.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-pressed", "true");
    const after = Math.min(100, Math.max(0, score - word.points));
    $("#word-selected").textContent = `‘${word.text}’ 제외`;
    $("#word-before").textContent = points(score);
    $("#word-after").textContent = points(after);
    $("#word-delta").textContent = `${difference(word.points)} ${word.points > 0 ? "감소" : "증가"} · ${after >= threshold ? "혐오" : "비혐오"}`;
    $("#word-effect").hidden = false;
    $("#word-empty").hidden = true;
  }

  const {colored, choices} = renderMarked(main, text, selectWord);
  const best = choices.reduce((largest, item) =>
    !largest || Math.abs(item.word.points) > Math.abs(largest.word.points) ? item : largest, null);
  if (best) selectWord(best.button, best.word);
  $("#word-instruction").hidden = choices.length < 2;
  $("#legend").hidden = colored === 0;
  edit.hidden = false;
  empty.hidden = true;
  results.hidden = false;
  status.textContent = `분석 완료. ${verdict}, ${points(score)}점.`;
}

message.addEventListener("input", () => { invalidate(); setGold("unknown"); examples.forEach(b => b.classList.remove("on")); updateCount(); });
function editSentence() { if (!busy) { editMode(); message.focus(); } }
if (comparison) {
  marked.addEventListener("click", editSentence);
  marked.addEventListener("keydown", event => { if (event.key === "Enter" && event.target === marked) editSentence(); });
  document.addEventListener("click", event => { if (!tip.hidden && !event.target.closest(".w")) hideTip(); });
} else {
  edit.addEventListener("click", editSentence);
}
clear.addEventListener("click", () => {
  if (busy) return;
  message.value = "";
  invalidate(); setGold("unknown"); examples.forEach(b => b.classList.remove("on")); updateCount(); message.focus();
});
examples.forEach(button => button.addEventListener("click", () => {
  if (busy) return;
  message.value = button.dataset.example;
  invalidate();
  setGold(button.dataset.gold || "unknown");
  examples.forEach(b => b.classList.toggle("on", b === button));
  updateCount();
  form.requestSubmit();
}));
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (busy) return;
  const keepGold = gold();
  invalidate();
  setGold(keepGold);
  const text = message.value;
  if (!text.trim() || !/[ᄀ-ᇿ㄰-㆏가-힣]/u.test(text)) { showError("한글이 포함된 문장을 입력하세요."); return; }
  if (Array.from(text).length > 1000) { showError("문장을 1,000자 이내로 줄여주세요."); return; }
  const current = version;
  controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 20000);
  setBusy(true);
  status.textContent = "문장을 분석하고 있습니다.";
  try {
    const options = {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text}), signal: controller.signal, cache: "no-store", credentials: "omit"};
    const optional = path => fetch(path, options).then(r => r.ok ? r.json() : null).catch(() => null);
    const contextRequest = comparison ? optional("/api/korean/highlight") : null;
    const compareRequest = comparison ? optional("/api/korean/compare") : null;
    const response = await fetch(form.action, options);
    if (!response.ok) {
      if (response.status === 503) throw new Error("분석 모델을 사용할 수 없습니다. 서버의 모델 준비 상태를 확인해주세요.");
      if (response.status === 422 || response.status === 413) throw new Error("입력 형식이나 길이를 확인해주세요.");
      throw new Error("분석 요청에 실패했습니다. 잠시 후 다시 시도해주세요.");
    }
    const data = await response.json();
    if (!comparison) {
      if (current === version) renderDetection(data, text);
      return;
    }
    const main = await contextRequest;
    const compared = await compareRequest;
    if (current === version) render(data, main, compared, text);
  } catch (failure) {
    if (current === version) showError(failure.name === "AbortError" ? "응답 시간이 길어 분석을 중단했습니다. 다시 시도해주세요." : failure.message);
  } finally {
    clearTimeout(timeout);
    controller = null;
    setBusy(false);
  }
});
window.addEventListener("pagehide", () => { if (controller) controller.abort(); });
window.addEventListener("pageshow", () => { message.value = ""; invalidate(); setGold("unknown"); updateCount(); setBusy(false); });
