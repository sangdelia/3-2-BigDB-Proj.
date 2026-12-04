"""Seed variance and instability analysis for A2 (mDeBERTa) and fine-tuned baselines.

Usage: uv run --no-sync python experiments/seed_analysis.py RUN_DIR [RUN_DIR ...] --out OUT_DIR
Each RUN_DIR holds val_scores.npy / test_scores.npy / metrics.json from deberta_train.py.
"""
import argparse, collections, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from bigdb_mvp.experiments.classification_metrics import metrics, threshold_on_validation

p = argparse.ArgumentParser(); p.add_argument("runs", nargs="+", type=Path); p.add_argument("--out", type=Path, required=True)
a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
rows = pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "source", "split"]).to_pylist()
sp = {s: [r for r in rows if r["split"] == s] for s in ("validation", "test")}
y = {s: np.array([r["label"] == "harmful" for r in v], int) for s, v in sp.items()}
src = np.array([r["source"] for r in sp["test"]])

runs = []
for d in a.runs:
    sv, st = np.load(d / "val_scores.npy"), np.load(d / "test_scores.npy")
    thr = threshold_on_validation(tuple(y["validation"]), tuple(sv))
    runs.append({"name": d.name, "sv": sv, "st": st, "thr": thr, "pred": (st >= thr).astype(int)})

def m(yy, s, t): return metrics(tuple(yy), tuple(s), t).model_dump()
per = [{"run": r["name"], "threshold": r["thr"], **{k: m(y["test"], r["st"], r["thr"])[k] for k in ("macro_f1", "harmful_recall", "false_positive_rate", "fp", "fn")}} for r in runs]
f1 = np.array([q["macro_f1"] for q in per])

P = np.stack([r["pred"] for r in runs])            # seeds x n
correct = (P == y["test"])
n_right = correct.sum(0)
k = len(runs)
groups = {"always_right": n_right == k, "always_wrong": n_right == 0, "unstable": (n_right > 0) & (n_right < k)}
# fixed-threshold sensitivity: score std per example
S = np.stack([r["st"] for r in runs]); sd = S.std(0)

# seed ensemble (mean probability, threshold on validation)
ev = np.mean([r["sv"] for r in runs], 0); et = S.mean(0)
ethr = threshold_on_validation(tuple(y["validation"]), tuple(ev))
ens = m(y["test"], et, ethr)

by_src = {}
for s in sorted(set(src)):
    i = src == s
    by_src[s] = {"n": int(i.sum()), "unstable_rate": float(groups["unstable"][i].mean()), "always_wrong_rate": float(groups["always_wrong"][i].mean()),
                 "seed_f1": [round(m(y["test"][i], r["st"][i], r["thr"])["macro_f1"], 4) for r in runs],
                 "ensemble_f1": round(m(y["test"][i], et[i], ethr)["macro_f1"], 4)}
# always-wrong, confident (all seeds far from threshold) = likely label disagreement
conf_wrong = groups["always_wrong"] & (np.abs(et - ethr) > 0.4)
out = {
    "runs": per, "macro_f1_mean": float(f1.mean()), "macro_f1_std": float(f1.std(ddof=1)) if k > 1 else 0.0,
    "macro_f1_range": [float(f1.min()), float(f1.max())],
    "thresholds": [r["thr"] for r in runs],
    "groups": {g: int(v.sum()) for g, v in groups.items()},
    "unstable_by_true_label": {"clean": int((groups["unstable"] & (y["test"] == 0)).sum()), "harmful": int((groups["unstable"] & (y["test"] == 1)).sum())},
    "always_wrong_confident": int(conf_wrong.sum()),
    "score_std_mean": float(sd.mean()), "score_std_unstable_mean": float(sd[groups["unstable"]].mean()),
    "ensemble": {"threshold": ethr, **{kk: ens[kk] for kk in ("macro_f1", "harmful_recall", "false_positive_rate", "fp", "fn")}},
    "by_source": by_src,
}
(a.out / "seed_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
import csv
with open(a.out / "unstable_sample.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(["source", "gold", "mean_score", "n_seeds_right", "text"])
    idx = np.where(groups["unstable"])[0]; rng = np.random.default_rng(0)
    for i in rng.choice(idx, min(200, len(idx)), replace=False):
        w.writerow([src[i], sp["test"][i]["label"], round(float(et[i]), 3), int(n_right[i]), sp["test"][i]["text"]])
print(json.dumps({kk: out[kk] for kk in ("runs", "macro_f1_mean", "macro_f1_std", "thresholds", "groups", "unstable_by_true_label", "always_wrong_confident", "ensemble")}, indent=1, ensure_ascii=False))
print({s: (v["unstable_rate"].__round__(3), v["always_wrong_rate"].__round__(3), v["seed_f1"], v["ensemble_f1"]) for s, v in by_src.items()})
