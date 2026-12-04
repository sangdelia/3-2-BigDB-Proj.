"""External test on the FULL APEACH test split (jason9693/APEACH), offline batch scoring.

APEACH pages must be downloaded first (HF datasets-server /rows JSON, 100 rows per file) into PAGES_DIR:
  for o in $(seq 0 100 3800); do curl -s "https://datasets-server.huggingface.co/rows?dataset=jason9693/APEACH&config=default&split=test&offset=$o&length=100" > PAGES_DIR/p_$o.json; done
Texts that also occur in our corpus (whitespace-normalised) are removed.
Reports A vs A2 (recall, FPR, macro-F1, McNemar, 2x2) and an A+A2 probability average whose threshold is
chosen on OUR validation split (never on APEACH or test), evaluated on test and APEACH.
Usage: uv run --no-sync --with sentencepiece --with protobuf python experiments/apeach_full.py PAGES_DIR OUT_DIR
"""
import glob
import json
import math
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from bigdb_mvp.experiments.classification_metrics import metrics

pages, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
DDIR = Path("artifacts/deberta_v3_20261130")
meta = json.loads((DDIR / "metrics.json").read_text())
A = joblib.load("artifacts/korean_short_v1/char_2_5_200000.joblib")
dev = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(DDIR / "model")
net = AutoModelForSequenceClassification.from_pretrained(DDIR / "model").to(dev).eval()
norm = lambda s: re.sub(r"\s+", " ", s).strip()


def score_a(texts):
    return A.classifier.predict_proba(A.vectorizer.transform(list(texts)))[:, 1]


@torch.no_grad()
def score_d(texts):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros(len(texts))
    for b in range(0, len(order), 256):
        idx = order[b:b + 256]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=meta["max_len"], padding=True, return_tensors="pt").to(dev)
        with torch.autocast(dev.split(":")[0], dtype=torch.bfloat16, enabled=dev != "cpu"):
            out[idx] = torch.softmax(net(**enc).logits.float(), -1)[:, 1].cpu().numpy()
    return out


def mcnemar(y, pa, pd_):
    b = int(((pa == y) & (pd_ != y)).sum()); c = int(((pa != y) & (pd_ == y)).sum())
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"a_right_a2_wrong": b, "a_wrong_a2_right": c, "p": p}


def m(y, s, t):
    return metrics(tuple(int(v) for v in y), tuple(float(v) for v in s), t).model_dump()


# corpus splits
corpus = pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "split"]).to_pylist()
seen = {norm(r["text"]) for r in corpus}
val = [r for r in corpus if r["split"] == "validation"]
test = [r for r in corpus if r["split"] == "test"]
yv = np.array([int(r["label"] == "harmful") for r in val]); yt = np.array([int(r["label"] == "harmful") for r in test])
sav, sdv = score_a([r["text"] for r in val]), np.load(DDIR / "val_scores.npy")
sat, sdt = score_a([r["text"] for r in test]), np.load(DDIR / "test_scores.npy")
grid = np.round(np.arange(0.20, 0.801, 0.01), 2)
best = max(grid, key=lambda t: m(yv, (sav + sdv) / 2, t)["macro_f1"])

# APEACH
rows = []
for f in sorted(glob.glob(str(pages / "p_*.json"))):
    rows += [r["row"] for r in json.load(open(f)).get("rows", [])]
uniq = {}
for r in rows:
    t = norm(r["text"])
    if t and t not in seen:
        uniq.setdefault(t, r["class"])
texts = list(uniq); ye = np.array([uniq[t] for t in texts])
sae, sde = score_a(texts), score_d(texts)

res = {"apeach_rows": len(rows), "apeach_used": len(texts), "apeach_removed_overlap_or_dup": len(rows) - len(texts),
       "apeach_harmful": int(ye.sum()), "apeach_clean": int((ye == 0).sum()), "device": dev,
       "ensemble_threshold_from_val": float(best), "results": {}}
for name, y, sa, sd in (("validation", yv, sav, sdv), ("test", yt, sat, sdt), ("apeach", ye, sae, sde)):
    pa, pd_ = (sa >= A.threshold).astype(int), (sd >= meta["threshold"]).astype(int)
    res["results"][name] = {"n": len(y), "model_a": m(y, sa, A.threshold), "a2": m(y, sd, meta["threshold"]),
                            "avg_a_a2": m(y, (sa + sd) / 2, best), "mcnemar_a_vs_a2": mcnemar(y, pa, pd_)}
    r = res["results"][name]
    print(f"{name:10s} n={len(y):6d} | F1 A {r['model_a']['macro_f1']:.4f} A2 {r['a2']['macro_f1']:.4f} avg {r['avg_a_a2']['macro_f1']:.4f} | "
          f"recall {r['model_a']['harmful_recall']:.3f}/{r['a2']['harmful_recall']:.3f}/{r['avg_a_a2']['harmful_recall']:.3f} | "
          f"FPR {r['model_a']['false_positive_rate']:.3f}/{r['a2']['false_positive_rate']:.3f}/{r['avg_a_a2']['false_positive_rate']:.3f} | {r['mcnemar_a_vs_a2']}")
print("ensemble threshold (val):", best, "| apeach used", len(texts), "of", len(rows))
(OUT / "apeach_full.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
np.save(OUT / "apeach_scores_a.npy", sae); np.save(OUT / "apeach_scores_a2.npy", sde)
