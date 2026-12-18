"""Build the model comparison table (internal test / APEACH / challenge draft) from finished runs.

Rows: TF-IDF baseline (A), fine-tuned Korean PLM baselines, mDeBERTa single seeds (mean ± sd), seed ensembles,
and the cause-targeted variants. Ensemble thresholds are chosen on validation only.
Usage: compare_all.py  -> reports/seed_baseline_20261201/comparison.json
"""
import json, math
from pathlib import Path
import joblib, numpy as np, polars as pl, pyarrow.parquet as pq
from bigdb_mvp.experiments.classification_metrics import metrics, threshold_on_validation

R = Path("reports/seed_baseline_20261201"); EXT = R / "ext"
S = "artifacts/deberta_v3_20261201_d4bffbd893b8"
rows = pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "split"]).to_pylist()
y = {s: np.array([r["label"] == "harmful" for r in rows if r["split"] == s], int) for s in ("validation", "test")}
ap = pl.read_parquet("reports/a2_multiseed_20261201_d4bffbd893b8/apeach.parquet"); ch = pl.read_csv("data/challenge_20261130/challenge_draft.csv")
y["test_sentence_only"] = y["test"]; y["apeach"] = np.array(ap["y"].to_list()); y["challenge"] = np.array([int(v == "harmful") for v in ch["draft_label"].to_list()])
KEYS = ("macro_f1", "harmful_recall", "false_positive_rate", "fp", "fn")
def m(split, s, t): d = metrics(tuple(int(v) for v in y[split]), tuple(float(v) for v in s), t).model_dump(); return {k: d[k] for k in KEYS}

def run_scores(run, name):
    so = EXT / f"{name}_test_sentence_only_scores.npy"
    return {"validation": np.load(f"{run}/val_scores.npy"), "test": np.load(f"{run}/test_scores.npy"),
            "test_sentence_only": np.load(so) if so.exists() else np.load(f"{run}/test_scores.npy"),
            "apeach": np.load(EXT / f"{name}_apeach_scores.npy"), "challenge": np.load(EXT / f"{name}_challenge_scores.npy")}

def evaluate(sc, thr=None):
    thr = thr if thr is not None else threshold_on_validation(tuple(y["validation"]), tuple(sc["validation"]))
    return {"threshold": thr, **{sp: m(sp, sc[sp], thr) for sp in ("test", "test_sentence_only", "apeach", "challenge")}}, sc, thr

out, preds = {}, {}
# A: TF-IDF char n-gram + LR
A = joblib.load("artifacts/korean_short_v1/char_2_5_200000.joblib")
pa = lambda t: A.classifier.predict_proba(A.vectorizer.transform(list(t)))[:, 1]
sa = {"validation": pa([r["text"] for r in rows if r["split"] == "validation"]), "test": pa([r["text"] for r in rows if r["split"] == "test"]),
      "apeach": pa(ap["text"].to_list()), "challenge": pa(ch["text"].to_list())}
sa["test_sentence_only"] = sa["test"]
out["A_tfidf_lr"], _, ta = evaluate(sa, A.threshold); preds["A_tfidf_lr"] = (sa, ta)

runs = {"klue_roberta": "artifacts/baselines_20261201/klue_roberta-base",
        "kcbert": "artifacts/baselines_20261201/beomi_kcbert-base",
        "a2_s20261010": "artifacts/deberta_v3_20261130", "a2_s20261201": f"{S}/seed_20261201", "a2_s20261202": f"{S}/seed_20261202",
        "kc_s20261010": "artifacts/baselines_20261201/beomi_KcELECTRA-base-v2022",
        "kc_s20261201": "artifacts/kcelectra_20261201/seed_20261201", "kc_s20261202": "artifacts/kcelectra_20261201/seed_20261202",
        "kc_noise_drop": "artifacts/kcelectra_20261201/noise_drop",
        "kc_ctx_s20261010": "artifacts/kcelectra_20261201/ctx_s20261010",
        "kcctxdrop_s20261010": "artifacts/kcelectra_20261201/ctxdrop_s20261010", "kcctxdrop_s20261201": "artifacts/kcelectra_20261201/ctxdrop_s20261201",
        "kcctxdrop_s20261202": "artifacts/kcelectra_20261201/ctxdrop_s20261202",
        "a2_noise_drop": "artifacts/deberta_fix_20261201/noise_drop", "a2_context": "artifacts/deberta_fix_20261201/context"}
loaded = {}
for k, run in runs.items():
    ek = "kcelectra" if k == "kc_s20261010" else k.replace("kcctxdrop_", "kc_ctxdrop_")
    if (EXT / f"{ek}.json").exists():
        loaded[k] = run_scores(run, ek); out[k], _, t = evaluate(loaded[k]); preds[k] = (loaded[k], t)

for fam in ("a2", "kc", "kcctxdrop"):
    seeds = [k for k in loaded if k.startswith(f"{fam}_s")]
    if not seeds:
        continue
    out[f"{fam}_single_seed_mean_sd"] = {sp: {kk: [float(np.mean([out[s][sp][kk] for s in seeds])), float(np.std([out[s][sp][kk] for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0]
                                          for kk in ("macro_f1", "harmful_recall", "false_positive_rate")} for sp in ("test", "test_sentence_only", "apeach", "challenge")}
    out[f"{fam}_single_seed_mean_sd"]["n_seeds"] = len(seeds)
    ens = {sp: np.mean([loaded[s][sp] for s in seeds], 0) for sp in loaded[seeds[0]]}
    out[f"{fam}_seed_ensemble_{len(seeds)}"], _, t = evaluate(ens); preds[f"{fam}_seed_ensemble_{len(seeds)}"] = (ens, t)
    P = np.stack([(loaded[s]["test"] >= out[s]["threshold"]).astype(int) for s in seeds]); ok = (P == y["test"]).sum(0)
    out[f"{fam}_seed_instability_test"] = {"n_seeds": len(seeds), "always_right": int((ok == len(seeds)).sum()), "always_wrong": int((ok == 0).sum()),
                                       "flips": int(((ok > 0) & (ok < len(seeds))).sum()), "n": int(len(ok))}
    # same check with one fixed threshold (0.5) to separate threshold drift from model disagreement
    P = np.stack([(loaded[s]["test"] >= 0.5).astype(int) for s in seeds]); ok = (P == y["test"]).sum(0)
    out[f"{fam}_seed_instability_test"]["flips_fixed_thr_0.5"] = int(((ok > 0) & (ok < len(seeds))).sum())

def mcnemar(a, b, split):
    (sa_, ta_), (sb_, tb_) = preds[a], preds[b]
    ra, rb = (sa_[split] >= ta_).astype(int) == y[split], (sb_[split] >= tb_).astype(int) == y[split]
    n01, n10 = int((ra & ~rb).sum()), int((~ra & rb).sum()); n, k = n01 + n10, min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"a_only_right": n01, "b_only_right": n10, "p": p}
out["mcnemar"] = {f"{a}__vs__{b}__{sp}": mcnemar(a, b, sp) for a, b in (("A_tfidf_lr", "a2_s20261010"), ("klue_roberta", "a2_s20261010"),
                  ("kc_s20261010", "a2_s20261010"), ("kcbert", "a2_s20261010"), ("a2_s20261010", "a2_noise_drop"), ("a2_s20261010", "a2_context"),
                  ("kc_s20261010", "kc_noise_drop"), ("kc_s20261010", "kcctxdrop_s20261010"), ("klue_roberta", "kc_s20261010"), ("kcbert", "kc_s20261010"))
                  for sp in ("test", "test_sentence_only", "apeach") if a in preds and b in preds}
(R / "comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
for k, v in out.items():
    if "test" in v and "threshold" in v:
        print(f"{k:24s} thr {v['threshold']:.2f} | test F1 {v['test']['macro_f1']:.4f} R {v['test']['harmful_recall']:.3f} FPR {v['test']['false_positive_rate']:.3f} | "
              f"sent-only F1 {v['test_sentence_only']['macro_f1']:.4f} | APEACH F1 {v['apeach']['macro_f1']:.4f} R {v['apeach']['harmful_recall']:.3f} FPR {v['apeach']['false_positive_rate']:.3f} | chal F1 {v['challenge']['macro_f1']:.3f}")
for k in ("a2_single_seed_mean_sd", "a2_seed_instability_test", "kc_single_seed_mean_sd", "kc_seed_instability_test", "mcnemar"):
    if k in out: print(k, json.dumps(out[k], ensure_ascii=False))
