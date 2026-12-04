"""Compare word-contribution highlighting with HUMAN offensive-span annotations on the test split.

Gold:  K-HATERS offensiveness_rationale (char offsets) and KOLD OFF_span (text, comma-separated).
Unit:  어절 (whitespace word). A word is gold if it overlaps any gold character.
Only gold-harmful test sentences with at least one gold word are used.
Metrics (sentences the model judged harmful, i.e. where it colours anything):
  word P / R / F1 (macro over sentences), top-1 hit (reddest word is gold), coverage (judged harmful).
Baseline: colour the same number of words at random (expected precision = gold word share).
Usage: uv run --no-sync --with sentencepiece --with protobuf python experiments/highlight_eval.py OUT_DIR [RUN_DIR]
"""
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from bigdb_mvp.highlight import WORD, highlight_many

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
A = joblib.load("artifacts/korean_short_v1/char_2_5_200000.joblib")
DDIR = sys.argv[2] if len(sys.argv) > 2 else "artifacts/deberta_v3_20261130"  # optional: another fine-tuned run dir
DTHR = json.load(open(f"{DDIR}/metrics.json"))["threshold"]
tok = AutoTokenizer.from_pretrained(f"{DDIR}/model")
net = AutoModelForSequenceClassification.from_pretrained(f"{DDIR}/model").to("cuda:0").eval()


def score_a(texts):
    return A.classifier.predict_proba(A.vectorizer.transform(list(texts)))[:, 1]


@torch.no_grad()
def score_d(texts):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros(len(texts))
    for b in range(0, len(order), 512):
        idx = order[b : b + 512]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=128, padding=True, return_tensors="pt").to("cuda:0")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[idx] = torch.softmax(net(**enc).logits.float(), -1)[:, 1].cpu().numpy()
    return out


rows = pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "split", "source", "source_labels_json"]).to_pylist()
items, skipped = [], {"khaters": 0, "kold": 0}
for r in rows:
    if r["split"] != "test" or r["label"] != "harmful" or r["source"] not in ("khaters", "kold"):
        continue
    raw = json.loads(r["source_labels_json"])[0]["raw"]
    text, chars = r["text"], set()
    if r["source"] == "khaters":
        if not raw.get("offensiveness_rationale") or raw.get("text") != text:
            skipped["khaters"] += 1; continue
        for s, e in raw["offensiveness_rationale"]:
            chars.update(range(s, e))
    else:
        span = (raw.get("OFF_span") or "").strip()
        if not span or raw.get("comment", text).strip() != text.strip():
            skipped["kold"] += 1; continue
        for piece in [p.strip() for p in span.split(",") if p.strip()]:
            i = text.find(piece)
            if i >= 0:
                chars.update(range(i, i + len(piece)))
    words = [(m.start(), m.end()) for m in WORD.finditer(text)]
    gold = [any(c in chars for c in range(s, e)) for s, e in words]
    if any(gold) and not all(gold):  # skip sentences where every word is gold (uninformative)
        items.append((r["source"], text, gold))
print("items", len(items), "skipped", skipped, flush=True)

texts = [t for _, t, _ in items]
res = {"n_items": len(items), "skipped": skipped, "by_source": {}}
rng = random.Random(0)
for name, scorer, thr in (("model_a", score_a, A.threshold), ("deberta", score_d, DTHR)):
    hs = highlight_many(texts, scorer, thr)
    agg = {}
    for (src, _, gold), h in zip(items, hs):
        for key in (src, "all"):
            a = agg.setdefault(key, {"n": 0, "harmful": 0, "colored": 0, "p": [], "r": [], "f": [], "top1": [], "rand_p": [], "rand_f": []})
            a["n"] += 1
            if not h.harmful:
                continue
            a["harmful"] += 1
            col = [w.color is not None for w in h.words]
            k = sum(col)
            if k == 0:
                continue
            a["colored"] += 1
            tp = sum(c and g for c, g in zip(col, gold)); ng = sum(gold)
            p, rc = tp / k, tp / ng
            a["p"].append(p); a["r"].append(rc); a["f"].append(2 * p * rc / (p + rc) if tp else 0.0)
            best = max(range(len(h.words)), key=lambda i: h.words[i].logit)
            a["top1"].append(gold[best])
            pick = rng.sample(range(len(gold)), k)
            rtp = sum(gold[i] for i in pick); rp, rr = rtp / k, rtp / ng
            a["rand_p"].append(rp); a["rand_f"].append(2 * rp * rr / (rp + rr) if rtp else 0.0)
    for key, a in agg.items():
        m = lambda v: round(float(np.mean(v)), 4) if v else None
        res["by_source"].setdefault(key, {})[name] = {
            "n": a["n"], "judged_harmful": a["harmful"], "colored": a["colored"],
            "precision": m(a["p"]), "recall": m(a["r"]), "f1": m(a["f"]), "top1_hit": m(a["top1"]),
            "random_precision": m(a["rand_p"]), "random_f1": m(a["rand_f"]),
        }
    print(name, json.dumps(res["by_source"]["all"][name], ensure_ascii=False), flush=True)
(OUT / "highlight_eval.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
for key in ("khaters", "kold"):
    print(key, json.dumps(res["by_source"].get(key), ensure_ascii=False))
