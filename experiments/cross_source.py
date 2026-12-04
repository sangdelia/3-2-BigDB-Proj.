"""Cross-source train/test matrix for model A recipe (K-HATERS Sec.5 style size matching).

For each training source: sample N train rows (N = BEEP train size; NIKL uses all 1,693),
fit char 2-5gram TF-IDF + balanced LR, pick threshold on that source's validation split,
then score every source's test split.
Usage: uv run --no-sync python experiments/cross_source.py OUT_DIR
"""
import json
import random
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from bigdb_mvp.experiments.classification_contracts import load_rows
from bigdb_mvp.experiments.classification_metrics import metrics, threshold_on_validation

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
rows, digest = load_rows(Path("data/curated/korean_v2"))
SOURCES = sorted({r.source for r in rows})
part = {(s, sp): [r for r in rows if r.source == s and r.split == sp] for s in SOURCES for sp in ("train", "validation", "test")}
N = len(part[("beep", "train")])
y = lambda rs: tuple(int(r.label == "harmful") for r in rs)

result = {"dataset_sha256": digest, "train_size": N, "matrix": {}}
for src in SOURCES:
    train = part[(src, "train")]
    train = train if len(train) <= N else random.Random(42).sample(train, N)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, max_features=200_000)
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=20261010, solver="liblinear")
    clf.fit(vec.fit_transform([r.text for r in train]), y(train))
    val = part[(src, "validation")]
    thr = threshold_on_validation(y(val), tuple(clf.predict_proba(vec.transform([r.text for r in val]))[:, 1]))
    row = {"train_count": len(train), "threshold": thr, "test": {}}
    for tgt in SOURCES:
        te = part[(tgt, "test")]
        m = metrics(y(te), tuple(clf.predict_proba(vec.transform([r.text for r in te]))[:, 1]), thr).model_dump()
        row["test"][tgt] = m
    result["matrix"][src] = row
    print(src, len(train), thr, {t: round(m["macro_f1"], 3) for t, m in row["test"].items()}, flush=True)
(OUT / "cross_source.json").write_text(json.dumps(result, indent=2))
