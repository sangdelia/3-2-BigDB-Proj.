"""Source-balancing ablation for model A (char 2-5gram TF-IDF 200k + LR).

Conditions (validation/test fixed, threshold chosen on validation only):
  C0 label        class_weight="balanced" (current production recipe)
  C1 source_sqrt  label balance x sqrt inverse source size (no data dropped)
  C2 source_label within-source 50:50 label balance, source mass unchanged
  C3 source_cap   per-source train cap (data dropped) + label balance

All sample weights are rescaled to mean 1 so the L2 strength (C=1) is comparable.
Usage: uv run --no-sync python experiments/source_balance.py OUT_DIR C0 [C1 ...]
"""
import collections
import json
import random
import sys
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from bigdb_mvp.experiments.classification_contracts import load_rows
from bigdb_mvp.experiments.classification_metrics import metrics, threshold_on_validation

CAP = 20_000
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
rows, digest = load_rows(Path("data/curated/korean_v2"))
split = {s: [r for r in rows if r.split == s] for s in ("train", "validation", "test")}


def y(rs):
    return [int(r.label == "harmful") for r in rs]


def label_weights(rs):
    n, c = len(rs), collections.Counter(r.label for r in rs)
    return [n / (2 * c[r.label]) for r in rs]


def normalize(w):
    m = sum(w) / len(w)
    return [v / m for v in w]


def condition(name):
    train = split["train"]
    if name == "C0":
        return train, None
    if name == "C1":
        n, c = len(train), collections.Counter(r.source for r in train)
        k = len(c)
        sw = [(n / (k * c[r.source])) ** 0.5 for r in train]
        return train, normalize([a * b for a, b in zip(label_weights(train), sw)])
    if name == "C2":
        cs = collections.Counter(r.source for r in train)
        csl = collections.Counter((r.source, r.label) for r in train)
        return train, normalize([cs[r.source] / (2 * csl[(r.source, r.label)]) for r in train])
    if name == "C3":
        rng = random.Random(42)
        by = collections.defaultdict(list)
        for r in train:
            by[r.source].append(r)
        sub = []
        for s in sorted(by):
            g = by[s]
            sub += g if len(g) <= CAP else rng.sample(g, CAP)
        return sub, None
    raise SystemExit(f"unknown condition {name}")


def evaluate(rs, scores, t):
    return metrics(tuple(y(rs)), tuple(scores), t).model_dump()


for name in sys.argv[2:]:
    started = time.time()
    train, weights = condition(name)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, max_features=200_000)
    clf = LogisticRegression(
        class_weight="balanced" if weights is None else None,
        max_iter=1000, random_state=20261010, solver="liblinear",
    )
    with threadpool_limits(limits=2):
        x = vec.fit_transform([r.text for r in train])
        clf.fit(x, y(train), sample_weight=weights)
        sv = list(clf.predict_proba(vec.transform([r.text for r in split["validation"]]))[:, 1])
        st = list(clf.predict_proba(vec.transform([r.text for r in split["test"]]))[:, 1])
    t = threshold_on_validation(tuple(y(split["validation"])), tuple(sv))
    by_source = {}
    for s in sorted({r.source for r in split["test"]}):
        idx = [i for i, r in enumerate(split["test"]) if r.source == s]
        by_source[s] = evaluate([split["test"][i] for i in idx], [st[i] for i in idx], t)
    tc = collections.Counter(r.source for r in train)
    if weights is None:
        mass = dict(tc)
    else:
        mass = collections.Counter()
        for r, w in zip(train, weights):
            mass[r.source] += w
    total = sum(mass.values())
    result = {
        "condition": name, "dataset_sha256": digest, "train_count": len(train),
        "train_by_source": dict(tc),
        "effective_train_share": {s: round(v / total, 4) for s, v in sorted(mass.items())},
        "threshold": t,
        "validation": evaluate(split["validation"], sv, t),
        "test": evaluate(split["test"], st, t),
        "test_by_source": by_source,
        "wall_seconds": round(time.time() - started, 1),
    }
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(name, "thr", t, "test macroF1", round(result["test"]["macro_f1"], 4),
          "rec", round(result["test"]["harmful_recall"], 4),
          "fpr", round(result["test"]["false_positive_rate"], 4), result["wall_seconds"], "s", flush=True)
