"""Pick train rows whose label all three A2 seeds reject with high confidence even after training on them.

Rule fixed before the retraining result is seen: |p_seed - y| > 0.9 for every seed (seed 20261010, 20261201, 20261202).
Those rows are dropped in the 'noise_drop' retraining; nothing else changes. Output: OUT_DIR/noise_drop_idx.npy + summary.
"""
import collections, json, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
S = "artifacts/deberta_v3_20261201_d4bffbd893b8"
runs = ["artifacts/deberta_v3_20261130", f"{S}/seed_20261201", f"{S}/seed_20261202"]
rows = [r for r in pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "source", "split"]).to_pylist() if r["split"] == "train"]
y = np.array([r["label"] == "harmful" for r in rows], int)
P = np.stack([np.load(f"{d}/train_scores.npy") for d in runs])
bad = (np.abs(P - y) > 0.9).all(0)
idx = np.where(bad)[0]
np.save(out / "noise_drop_idx.npy", idx)
src = collections.Counter(rows[i]["source"] for i in idx); tot = collections.Counter(r["source"] for r in rows)
lab = collections.Counter(rows[i]["label"] for i in idx)
summ = {"rule": "all 3 seeds |p - y| > 0.9 on train", "dropped": int(len(idx)), "train": len(rows), "by_label": dict(lab),
        "by_source": {s: {"dropped": src[s], "train": tot[s], "rate": round(src[s] / tot[s], 4)} for s in sorted(tot)}}
(out / "noise_drop_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False))
import csv
with open(out / "noise_drop_sample.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(["source", "gold", "mean_p", "text"])
    for i in np.random.default_rng(0).choice(idx, min(150, len(idx)), replace=False):
        w.writerow([rows[i]["source"], rows[i]["label"], round(float(P[:, i].mean()), 3), rows[i]["text"]])
print(json.dumps(summ, indent=1, ensure_ascii=False))
