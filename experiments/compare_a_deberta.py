"""Compare model A (char TF-IDF LR) vs fine-tuned DeBERTa on (1) the corpus test split and
(2) the contrast challenge set. Writes OUT_DIR/compare.json and prints a summary.

Usage: uv run --no-sync --with sentencepiece --with protobuf \
    python experiments/compare_a_deberta.py DEBERTA_DIR CHALLENGE_CSV OUT_DIR [--label-col draft_label]
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from bigdb_mvp.experiments.classification_metrics import metrics

p = argparse.ArgumentParser()
p.add_argument("deberta", type=Path)
p.add_argument("challenge", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--label-col", default="draft_label")
p.add_argument("--model-a", type=Path, default=Path("artifacts/korean_short_v1/char_2_5_200000.joblib"))
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

A = joblib.load(args.model_a)
D = json.loads((args.deberta / "metrics.json").read_text())
tok = AutoTokenizer.from_pretrained(args.deberta / "model")
net = AutoModelForSequenceClassification.from_pretrained(args.deberta / "model").to("cuda:0").eval()


def score_a(texts):
    return A.classifier.predict_proba(A.vectorizer.transform(texts))[:, 1]


@torch.no_grad()
def score_d(texts):
    out = []
    for b in range(0, len(texts), 256):
        enc = tok(texts[b : b + 256], truncation=True, max_length=int(D["max_len"]), padding=True, return_tensors="pt").to("cuda:0")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.softmax(net(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def mcnemar(y, pa, pb):
    """Exact two-sided McNemar on discordant pairs (binomial)."""
    b = sum(1 for t, x, z in zip(y, pa, pb) if x == t and z != t)
    c = sum(1 for t, x, z in zip(y, pa, pb) if x != t and z == t)
    n, k = b + c, min(b, c)
    pval = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"a_only_correct": b, "deberta_only_correct": c, "p_value": pval}


res = {"model_a": str(args.model_a), "model_a_threshold": A.threshold, "deberta_threshold": D["threshold"]}

# (1) corpus test split
rows = [r for r in pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "split", "source"]).to_pylist() if r["split"] == "test"]
y = [int(r["label"] == "harmful") for r in rows]
sa = score_a([r["text"] for r in rows])
sd = np.load(args.deberta / "test_scores.npy")
res["test"] = {
    "model_a": metrics(tuple(y), tuple(sa), A.threshold).model_dump(),
    "deberta": metrics(tuple(y), tuple(sd), D["threshold"]).model_dump(),
    "mcnemar": mcnemar(y, [int(s >= A.threshold) for s in sa], [int(s >= D["threshold"]) for s in sd]),
}

# (2) challenge set
ch = [r for r in csv.DictReader(args.challenge.open(encoding="utf-8")) if r.get(args.label_col) in ("clean", "harmful")]
ca, cd = score_a([r["text"] for r in ch]), score_d([r["text"] for r in ch])
summary = collections.defaultdict(lambda: collections.Counter())
items = []
for r, a, d in zip(ch, ca, cd):
    gold = r[args.label_col] == "harmful"
    items.append({"pair_id": r["pair_id"], "type": r["type"], "text": r["text"], "gold": r[args.label_col],
                  "a_score": round(float(a) * 100, 1), "d_score": round(float(d) * 100, 1),
                  "a_ok": bool((a >= A.threshold) == gold), "d_ok": bool((d >= D["threshold"]) == gold)})
pairs = collections.defaultdict(list)
for it in items:
    pairs[it["pair_id"]].append(it)
for pid, its in pairs.items():
    for t in (its[0]["type"], "ALL"):
        s = summary[t]
        s["pairs"] += 1
        s["a_pair_ok"] += all(i["a_ok"] for i in its)
        s["d_pair_ok"] += all(i["d_ok"] for i in its)
        for i in its:
            s["sent"] += 1; s["a_sent_ok"] += i["a_ok"]; s["d_sent_ok"] += i["d_ok"]
            if i["gold"] == "clean":
                s["clean"] += 1; s["a_fp"] += not i["a_ok"]; s["d_fp"] += not i["d_ok"]
res["challenge"] = {"label_col": args.label_col, "summary": {k: dict(v) for k, v in summary.items()}, "items": items,
                    "mcnemar_sentence": mcnemar([i["gold"] == "harmful" for i in items],
                                                [(i["gold"] == "harmful") == i["a_ok"] for i in items],
                                                [(i["gold"] == "harmful") == i["d_ok"] for i in items])}
(args.out / "compare.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

t = res["test"]
for k in ("model_a", "deberta"):
    m = t[k]
    print(f"TEST {k:8s} macroF1 {m['macro_f1']:.4f} recall {m['harmful_recall']:.4f} fpr {m['false_positive_rate']:.4f}")
print("TEST mcnemar", t["mcnemar"])
for k, s in sorted(summary.items()):
    print(f"CH {k:14s} pairs {s['pairs']:2d} pairAcc A {s['a_pair_ok'] / s['pairs']:.2f} D {s['d_pair_ok'] / s['pairs']:.2f} | "
          f"sentAcc A {s['a_sent_ok'] / s['sent']:.2f} D {s['d_sent_ok'] / s['sent']:.2f} | cleanFP A {s['a_fp']}/{s['clean']} D {s['d_fp']}/{s['clean']}")
