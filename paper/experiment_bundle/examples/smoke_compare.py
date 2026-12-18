"""Exercise the submitted comparison with generated fixtures in a temporary folder."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import joblib
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from bigdb_mvp.experiments.classification_metrics import metrics, threshold_on_validation
from bigdb_mvp.experiments.classification_model import Model

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path("reports/seed_baseline_20261201")
APEACH = Path("reports/a2_multiseed_20261201_d4bffbd893b8/apeach.parquet")
CORPUS = Path("data/curated/korean_v2/corpus.parquet")
CHALLENGE = Path("data/challenge_20261130/challenge_draft.csv")
BASELINE = Path("artifacts/korean_short_v1/char_2_5_200000.joblib")


def write_fixtures(path):
    texts = ["blue square", "green square", "red circle", "orange circle"]
    labels = ["clean", "clean", "harmful", "harmful"]
    binary = (0, 0, 1, 1)
    ext = path / REPORT / "ext"
    ext.mkdir(parents=True)
    for rel in (CORPUS, APEACH, CHALLENGE, BASELINE):
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"text": text, "label": label, "split": split}
        for split in ("validation", "test")
        for text, label in zip(texts, labels, strict=True)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path / CORPUS)
    pl.DataFrame({"text": texts, "y": binary}).write_parquet(path / APEACH)
    pl.DataFrame({"text": texts, "draft_label": labels}).write_csv(path / CHALLENGE)

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5))
    matrix = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(random_state=20261010).fit(matrix, binary)
    scores = tuple(classifier.predict_proba(matrix)[:, 1])
    threshold = threshold_on_validation(binary, scores)
    joblib.dump(Model(vectorizer, classifier, None, threshold, False), path / BASELINE)

    runs = (
        ("a2_s20261010", "artifacts/deberta_v3_20261130", [0.1, 0.2, 0.8, 0.9]),
        ("a2_s20261201", "artifacts/deberta_v3_20261201_d4bffbd893b8/seed_20261201",
         [0.2, 0.3, 0.7, 0.8]),
    )
    for name, directory, values in runs:
        run = path / directory
        run.mkdir(parents=True)
        for score_file in ("val_scores.npy", "test_scores.npy"):
            np.save(run / score_file, values)
        for split in ("apeach", "challenge", "test_sentence_only"):
            np.save(ext / f"{name}_{split}_scores.npy", values)
        (ext / f"{name}.json").write_text("{}", encoding="utf-8")


def main():
    labels = (0, 0, 1, 1)
    scores = (0.10, 0.65, 0.90, 0.80)
    threshold = threshold_on_validation(labels, scores)
    assert threshold == 0.66
    result = metrics(labels, scores, threshold)
    assert (result.tp, result.tn, result.fp, result.fn, result.macro_f1) == (2, 2, 0, 0, 1)
    with tempfile.TemporaryDirectory(prefix="hatechain-smoke-") as tmp:
        path = Path(tmp)
        write_fixtures(path)
        subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "experiments" / "compare_all.py")],
            cwd=path,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            check=True,
        )
        report = json.loads((path / REPORT / "comparison.json").read_text(encoding="utf-8"))
        assert report["A_tfidf_lr"]["test"]["macro_f1"] == 1.0
        assert report["a2_single_seed_mean_sd"]["n_seeds"] == 2
        assert report["a2_seed_ensemble_2"]["test"]["macro_f1"] == 1.0
        assert report["mcnemar"]["A_tfidf_lr__vs__a2_s20261010__test"]["p"] == 1.0
    print("OK: metrics, package imports, and submitted compare_all.py on synthetic inputs")


if __name__ == "__main__":
    main()
