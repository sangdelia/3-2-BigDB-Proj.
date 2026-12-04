"""Score a finished run on APEACH (dedup, pinned) and the 80-sentence challenge draft; frozen validation threshold.

Usage: eval_external.py RUN_DIR NAME   -> reports/seed_baseline_20261201/ext/NAME_{apeach,challenge}_scores.npy + NAME.json
"""
import json, sys
from pathlib import Path
import numpy as np, polars as pl, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from bigdb_mvp.experiments.classification_metrics import metrics
run, name = Path(sys.argv[1]), sys.argv[2]
out = Path("reports/seed_baseline_20261201/ext"); out.mkdir(parents=True, exist_ok=True)
meta = json.loads((run / "metrics.json").read_text())
tok = AutoTokenizer.from_pretrained(run / "model"); net = AutoModelForSequenceClassification.from_pretrained(run / "model").cuda().eval()
ap = pl.read_parquet("reports/a2_multiseed_20261201_d4bffbd893b8/apeach.parquet")
ch = pl.read_csv("data/challenge_20261130/challenge_draft.csv")
res = {"run": str(run), "threshold": meta["threshold"], "test": meta["test"]}
import pyarrow.parquet as pq
tt = [r for r in pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "split"]).to_pylist() if r["split"] == "test"]
for key, texts, y in (("test_sentence_only", [r["text"] for r in tt], [int(r["label"] == "harmful") for r in tt]), ("apeach", ap["text"].to_list(), ap["y"].to_list()),
                      ("challenge", ch["text"].to_list(), [int(v == "harmful") for v in ch["draft_label"].to_list()])):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i])); sc = np.zeros(len(texts))
    with torch.inference_mode():
        for b in range(0, len(order), 256):
            idx = order[b:b + 256]
            enc = tok([texts[i] for i in idx], truncation=True, max_length=int(meta.get("max_len", 128)), padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sc[idx] = torch.softmax(net(**enc).logits.float(), -1)[:, 1].cpu().numpy()
    np.save(out / f"{name}_{key}_scores.npy", sc)
    res[key] = metrics(tuple(int(v) for v in y), tuple(sc), meta["threshold"]).model_dump()
(out / f"{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(name, {k: round(res[k]["macro_f1"], 4) for k in ("test", "test_sentence_only", "apeach", "challenge")})
