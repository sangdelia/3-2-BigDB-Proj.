"""Error-type subsets of the corpus TEST split, scored with ORIGINAL dataset labels (human gold).

Subsets are defined by surface rules only (no label used for selection):
  negation      Korean negation patterns (아니-, -지 않-, 안 + verb-ish)
  short         <= 10 characters
  long          > 200 characters
  lexicon       contains a strong abusive surface form (lexicon below)
  quote         contains quotation marks AND a lexicon word (possible citation / counter-speech)
Reports, per subset, model A vs DeBERTa (A2): counts, macro-F1, harmful recall, clean FPR, McNemar.
Usage: uv run --no-sync python experiments/test_subsets.py DEBERTA_DIR OUT_DIR
"""
import json
import math
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq

from bigdb_mvp.experiments.classification_metrics import metrics

deb, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
A = joblib.load("artifacts/korean_short_v1/char_2_5_200000.joblib")
D = json.loads((deb / "metrics.json").read_text())
rows = [r for r in pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "split", "source"]).to_pylist() if r["split"] == "test"]
y = np.array([int(r["label"] == "harmful") for r in rows])
sa = A.classifier.predict_proba(A.vectorizer.transform([r["text"] for r in rows]))[:, 1]
sd = np.load(deb / "test_scores.npy")
pa, pd_ = (sa >= A.threshold).astype(int), (sd >= D["threshold"]).astype(int)

LEX = ["쓰레기", "쓰래기", "시래기", "병신", "븅신", "시발", "씨발", "ㅅㅂ", "새끼", "미친", "바보", "멍청", "개새", "꺼져", "닥쳐", "또라이", "한남", "김치녀", "틀딱", "짱깨"]
NEG = re.compile(r"(이|가) 아니|아니(야|다|에요|예요|잖|지|라|고|었|던|ㅂ니다|요)|지 ?않|지 ?마|안 (되|해|돼|하|좋)")
QUOTE = re.compile(r"[\"'“”‘’「」『』]")
has_lex = lambda t: any(w in t for w in LEX)
SUBSETS = {
    "all": lambda t: True,
    "negation": lambda t: bool(NEG.search(t)),
    "short_le10": lambda t: len(t) <= 10,
    "long_gt200": lambda t: len(t) > 200,
    "lexicon": has_lex,
    "quote_lexicon": lambda t: bool(QUOTE.search(t)) and has_lex(t),
}


def mcnemar(idx):
    b = int(((pa[idx] == y[idx]) & (pd_[idx] != y[idx])).sum())
    c = int(((pa[idx] != y[idx]) & (pd_[idx] == y[idx])).sum())
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"a_only": b, "d_only": c, "p": p}


res = {}
for name, f in SUBSETS.items():
    idx = np.array([i for i, r in enumerate(rows) if f(r["text"])])
    yy = tuple(int(v) for v in y[idx])
    res[name] = {
        "n": len(idx), "clean": int((y[idx] == 0).sum()), "harmful": int((y[idx] == 1).sum()),
        "model_a": metrics(yy, tuple(float(v) for v in sa[idx]), A.threshold).model_dump(),
        "deberta": metrics(yy, tuple(float(v) for v in sd[idx]), D["threshold"]).model_dump(),
        "mcnemar": mcnemar(idx),
    }
    a, d = res[name]["model_a"], res[name]["deberta"]
    print(f"{name:14s} n={len(idx):6d} (clean {res[name]['clean']:5d}) | F1 {a['macro_f1']:.3f}->{d['macro_f1']:.3f} | "
          f"FPR {a['false_positive_rate']:.3f}->{d['false_positive_rate']:.3f} | rec {a['harmful_recall']:.3f}->{d['harmful_recall']:.3f} | {res[name]['mcnemar']}")
(out / "test_subsets.json").write_text(json.dumps({"lexicon": LEX, "negation_regex": NEG.pattern, "results": res}, indent=2, ensure_ascii=False))
