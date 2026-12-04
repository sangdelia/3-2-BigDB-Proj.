"""Render an HTML preview of word-contribution highlighting for model A vs DeBERTa (A2).
Gold K-HATERS offensiveness rationale spans (human) are underlined when the text is unchanged.
Usage: uv run --no-sync --with sentencepiece --with protobuf python experiments/highlight_preview.py OUT.html
"""
import html
import json
import random
import sys

import joblib
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from bigdb_mvp.highlight import FULL_RED_LOGIT, MIN_LOGIT, blend, highlight_many

A = joblib.load("artifacts/korean_short_v1/char_2_5_200000.joblib")
DDIR = "artifacts/deberta_v3_20261130"
DTHR = json.load(open(f"{DDIR}/metrics.json"))["threshold"]
tok = AutoTokenizer.from_pretrained(f"{DDIR}/model")
net = AutoModelForSequenceClassification.from_pretrained(f"{DDIR}/model").to("cuda:0").eval()


def score_a(texts):
    return A.classifier.predict_proba(A.vectorizer.transform(list(texts)))[:, 1]


@torch.no_grad()
def score_d(texts):
    out = []
    for b in range(0, len(texts), 128):
        enc = tok(list(texts[b : b + 128]), truncation=True, max_length=128, padding=True, return_tensors="pt").to("cuda:0")
        out += torch.softmax(net(**enc).logits.float(), -1)[:, 1].tolist()
    return out


CASES = [
    "시래기국 끓여 먹었는데 진짜 맛있더라",
    "저 시래기 같은 놈 또 헛소리하네",
    "쓰레기 분리수거는 화요일이에요",
    "너 같은 쓰레기는 처음 본다",
    "너는 바보가 아니야",
    "너는 바보야",
    "'김치녀'라는 말은 여성 혐오 표현이니 쓰지 맙시다",
    "김치녀들은 진짜 답이 없다",
]
rows = pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "split", "source", "source_labels_json"]).to_pylist()
gold = []
for r in rows:
    if r["split"] != "test" or r["source"] != "khaters" or len(r["text"]) > 70:
        continue
    raw = json.loads(r["source_labels_json"])[0]["raw"]
    if raw.get("offensiveness_rationale") and raw["text"] == r["text"]:
        gold.append((r["text"], [tuple(x) for x in raw["offensiveness_rationale"]]))
random.Random(7).shuffle(gold)
gold = gold[:6]

texts = CASES + [g[0] for g in gold]
spans = [None] * len(CASES) + [g[1] for g in gold]
ha, hd = highlight_many(texts, score_a, A.threshold), highlight_many(texts, score_d, DTHR)


def render(h, gold_spans):
    g = set()
    for s, e in gold_spans or []:
        g.update(range(s, e))
    parts, pos = [], 0
    for w in h.words:
        parts.append(html.escape(h.text[pos : w.start]))
        inner = "".join(
            f'<span class="g">{html.escape(c)}</span>' if (w.start + i) in g else html.escape(c) for i, c in enumerate(w.text)
        )
        title = f"logit {w.logit:+.2f} / 점수 {w.points:+.1f}점"
        if w.color:
            ink = "#fff" if w.t > 0.55 else "#1a1a1a"
            parts.append(f'<span class="w" style="background:{w.color};color:{ink}" title="{title}">{inner}</span>')
        else:
            parts.append(f'<span title="{title}">{inner}</span>')
        pos = w.end
    parts.append(html.escape(h.text[pos:]))
    return "".join(parts)


def verdict(score, thr):
    return f'<b class="{"bad" if score >= thr * 100 else "ok"}">{score:.0f}점 · {"유해" if score >= thr * 100 else "정상"}</b>'


trs = []
for i, (a, d) in enumerate(zip(ha, hd)):
    if i == len(CASES):
        trs.append('<tr><td colspan="2" class="sec">실제 K-HATERS test 문장 — <span class="g">밑줄</span> = 사람이 표시한 공격 표현 구간</td></tr>')
    trs.append(f"<tr><td>{verdict(a.score, A.threshold)}<div class='s'>{render(a, spans[i])}</div></td>"
               f"<td>{verdict(d.score, DTHR)}<div class='s'>{render(d, spans[i])}</div></td></tr>")
legend = "".join(f'<span style="background:{blend(t / 10)}" class="sw"></span>' for t in range(11))
page = f"""<!doctype html><html><head><meta charset="utf-8"><title>기여도 색칠 미리보기</title><style>
body{{font-family:var(--font-sans,system-ui,sans-serif);background:var(--background,#fff);color:var(--foreground,#171717);margin:0;padding:16px;font-size:15px}}
h1{{font-size:18px;margin:0 0 4px}} p{{margin:4px 0 12px;color:var(--muted-foreground,#666);font-size:13px}}
table{{border-collapse:collapse;width:100%;table-layout:fixed}} th,td{{border-bottom:1px solid var(--border,#e5e5e5);padding:10px 8px;vertical-align:top;text-align:left}}
th{{font-size:13px;color:var(--muted-foreground,#666)}} .s{{margin-top:6px;line-height:2;word-break:keep-all}}
.w{{border-radius:4px;padding:2px 3px}} .g{{text-decoration:underline 2px;text-underline-offset:4px}}
.bad{{color:#c62828}} .ok{{color:#2e7d32}} .sec{{background:var(--muted,#f5f5f5);font-size:13px;font-weight:600}}
.sw{{display:inline-block;width:22px;height:12px}} .lg{{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted-foreground,#666);margin-bottom:12px}}
</style></head><body><h1>어절 기여도 색칠: 모델 A vs 문맥 모델(A2)</h1>
<p>기여도 = 그 어절을 지웠을 때 유해 logit이 떨어진 폭. 유해 판정 문장만 색칠, {MIN_LOGIT} 미만은 색칠 안 함, {FULL_RED_LOGIT:.0f} 이상이면 완전한 빨강. 마우스를 올리면 값.</p>
<div class="lg">t = 0 (노랑){legend} t = 1 (빨강)</div>
<table><tr><th>모델 A (문자 조각)</th><th>A2 (mDeBERTa-v3)</th></tr>{''.join(trs)}</table></body></html>"""
open(sys.argv[1], "w", encoding="utf-8").write(page)
print("ok", len(texts))
