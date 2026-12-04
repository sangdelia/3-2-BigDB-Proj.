"""Fine-tune mDeBERTa-v3-base as a binary clean/harmful classifier (model A comparison).

Same data, split, class weighting and threshold rule as model A:
  data      data/curated/korean_v2 corpus (train / validation / test by group split)
  input     sentence text only (no source, no context)
  loss      cross-entropy with class weights N / (2 * N_y)  (= sklearn "balanced")
  threshold validation macro-F1 maximum over 0.05..0.95 (same function as model A)
  selection best epoch by validation macro-F1; test is scored once with that checkpoint

Usage:
  uv run --no-sync --with sentencepiece --with protobuf \
      python experiments/deberta_train.py OUT_DIR [--epochs 3] [--max-len 128] [--limit N]
"""
import argparse
import collections
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from bigdb_mvp.experiments.classification_metrics import metrics, threshold_on_validation

p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("--model", default="microsoft/mdeberta-v3-base")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--max-len", type=int, default=128)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--seed", type=int, default=20261010)
p.add_argument("--limit", type=int, default=0, help="debug: rows per split")
p.add_argument("--context", action="store_true", help="feed context_text (title / previous comment) as the first segment when present")
p.add_argument("--context-dropout", type=float, default=0.0, help="train only: drop the context segment with this probability (robust to sentence-only input)")
p.add_argument("--drop", type=Path, default=None, help="npy of train-split indices to exclude (label-noise filtering)")
p.add_argument("--both-views", action="store_true", help="train only: rows with context appear twice, with and without context")
p.add_argument("--segments", action="store_true", help="feed token_type_ids (context segment 0, sentence segment 1)")
p.add_argument("--select-sentence", action="store_true", help="choose epoch and threshold on sentence-only validation (service input)")
p.add_argument("--source-heads", type=float, default=0.0, help="loss weight of auxiliary per-source heads (0 = off); inference uses the shared head")
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
dev = torch.device("cuda:0")

rows = pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "source", "split", "context_text"]).to_pylist()
split = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
if args.drop:
    bad = set(np.load(args.drop).tolist())
    split["train"] = [r for i, r in enumerate(split["train"]) if i not in bad]
    print(f"dropped {len(bad)} train rows", flush=True)
if args.limit:
    split = {s: v[: args.limit] for s, v in split.items()}
tok = AutoTokenizer.from_pretrained(args.model)


SOURCES = sorted({r["source"] for r in rows})
SRC = {s: i for i, s in enumerate(SOURCES)}


def enc_one(c, text):
    e = tok(c, text, truncation="only_first", max_length=args.max_len) if c else tok(text, truncation=True, max_length=args.max_len)
    return e["input_ids"], e.get("token_type_ids") or [0] * len(e["input_ids"])


def encode(rs, split_name="", use_context=None):
    """Items are (input_ids, token_type_ids, label, source index)."""
    use_context = args.context if use_context is None else use_context
    out = []
    rng = random.Random(args.seed)
    for r in rs:
        y, s = int(r["label"] == "harmful"), SRC[r["source"]]
        c = (r.get("context_text") or "").strip() if use_context else ""
        if use_context and split_name == "train" and args.context_dropout and rng.random() < args.context_dropout:
            c = ""
        out.append((*enc_one(c, r["text"]), y, s))
        if c and split_name == "train" and args.both_views:
            out.append((*enc_one("", r["text"]), y, s))
    return out


def collate(batch):
    n = max(len(b[0]) for b in batch)
    ids = torch.full((len(batch), n), tok.pad_token_id)
    tt = torch.zeros((len(batch), n), dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (x, t, _, _) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        tt[i, : len(t)] = torch.tensor(t)
        mask[i, : len(x)] = 1
    return ids, mask, tt, torch.tensor([b[2] for b in batch]), torch.tensor([b[3] for b in batch])


t0 = time.time()
data = {s: encode(v, s) for s, v in split.items()}
if args.context:
    data["validation_sent"] = encode(split["validation"], "validation", use_context=False)
    data["test_sent"] = encode(split["test"], "test", use_context=False)
SEL = "validation_sent" if args.select_sentence else "validation"
full = tok([r["text"] for r in split["train"]], truncation=False)["input_ids"]
trunc_rate = sum(len(x) > args.max_len for x in full) / len(full)
print(f"tokenized {time.time() - t0:.0f}s, train truncation rate {trunc_rate:.4f}", flush=True)

ytr = [b[2] for b in data["train"]]
cnt = collections.Counter(ytr)
cw = torch.tensor([len(ytr) / (2 * cnt[0]), len(ytr) / (2 * cnt[1])], dtype=torch.float, device=dev)
print(f"train items {len(ytr)}", flush=True)

model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(dev)
H = model.config.hidden_size
# auxiliary per-source heads (Yuan & Rizoiu; Kapil & Ekbal): absorb each dataset's own label definition; not saved
heads = torch.nn.ModuleList(
    torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(H, H), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(H, 2))
    for _ in SOURCES
).to(dev) if args.source_heads else None
g = torch.Generator().manual_seed(args.seed)
train_dl = DataLoader(data["train"], batch_size=args.batch, shuffle=True, collate_fn=collate, generator=g)
params = list(model.parameters()) + (list(heads.parameters()) if heads is not None else [])
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)


def forward(ids, mask, tt, hidden=False):
    kw = {"input_ids": ids.to(dev), "attention_mask": mask.to(dev)}
    if args.segments:
        kw["token_type_ids"] = tt.to(dev)
    return model(**kw, output_hidden_states=hidden)
steps = len(train_dl) * args.epochs
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
lossf = torch.nn.CrossEntropyLoss(weight=cw)


@torch.no_grad()
def score(name):
    model.eval()
    order = sorted(range(len(data[name])), key=lambda i: len(data[name][i][0]))
    out = np.zeros(len(order))
    for b in range(0, len(order), 256):
        idx = order[b : b + 256]
        ids, mask, tt, _, _ = collate([data[name][i] for i in idx])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(ids, mask, tt).logits
        out[idx] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
    model.train()
    return out


def labels(name):
    return tuple(b[2] for b in data[name])


log, best = [], (-1.0, None)
model.train()
step = 0
for ep in range(1, args.epochs + 1):
    t0, run = time.time(), 0.0
    for ids, mask, tt, y, src in train_dl:
        y = y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = forward(ids, mask, tt, hidden=heads is not None)
            if heads is not None:
                cls = out.hidden_states[-1][:, 0]
                per = torch.stack([h(cls) for h in heads], 1)  # [B, n_sources, 2]
                src_logits = per[torch.arange(len(y), device=dev), src.to(dev)]
        loss = lossf(out.logits.float(), y)
        if heads is not None:
            loss = loss + args.source_heads * lossf(src_logits.float(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        run += loss.item(); step += 1
        if step % 500 == 0:
            print(f"ep{ep} step {step}/{steps} loss {run / 500:.4f} {time.time() - t0:.0f}s", flush=True)
            run = 0.0
    sv = score(SEL)
    thr = threshold_on_validation(labels(SEL), tuple(sv))
    vm = metrics(labels(SEL), tuple(sv), thr).model_dump()
    entry = {"epoch": ep, "selection": SEL, "threshold": thr, "validation": vm, "epoch_seconds": round(time.time() - t0)}
    if SEL != "validation":
        svc = score("validation")
        tc = threshold_on_validation(labels("validation"), tuple(svc))
        entry["validation_with_context"] = {"threshold": tc, **metrics(labels("validation"), tuple(svc), tc).model_dump()}
    log.append(entry)
    print(f"epoch {ep} {SEL} macroF1 {vm['macro_f1']:.4f} thr {thr} ({time.time() - t0:.0f}s)", flush=True)
    if vm["macro_f1"] > best[0]:
        best = (vm["macro_f1"], ep)
        model.save_pretrained(args.out / "model"); tok.save_pretrained(args.out / "model")
        np.save(args.out / "val_scores.npy", sv)
        if SEL != "validation":
            np.save(args.out / "val_ctx_scores.npy", svc)
    (args.out / "train_log.json").write_text(json.dumps(log, indent=2))

model = AutoModelForSequenceClassification.from_pretrained(args.out / "model").to(dev)
sv = np.load(args.out / "val_scores.npy")
thr = threshold_on_validation(labels(SEL), tuple(sv))  # service threshold (sentence-only when --select-sentence)


def by_src(name, sc, t):
    out = {}
    for s in sorted({r["source"] for r in split["test"]}):
        idx = [i for i, r in enumerate(split["test"]) if r["source"] == s]
        out[s] = metrics(tuple(labels(name)[i] for i in idx), tuple(sc[i] for i in idx), t).model_dump()
    return out


st = score("test")
np.save(args.out / "test_scores.npy", st)
thr_ctx = thr
if SEL != "validation":  # the with-context condition uses a threshold chosen on with-context validation
    thr_ctx = threshold_on_validation(labels("validation"), tuple(np.load(args.out / "val_ctx_scores.npy")))
result = {
    "model": args.model, "best_epoch": best[1], "threshold": thr, "threshold_with_context": thr_ctx, "max_len": args.max_len,
    "selection": SEL, "train_truncation_rate": trunc_rate, "train_count": len(data["train"]),
    "validation": metrics(labels(SEL), tuple(sv), thr).model_dump(),
    "test": metrics(labels("test"), tuple(st), thr_ctx).model_dump(),
    "test_by_source": by_src("test", st, thr_ctx), "epochs": log,
}
if args.context:
    ss = score("test_sent")
    np.save(args.out / "test_sentence_only_scores.npy", ss)
    result["test_sentence_only"] = metrics(labels("test_sent"), tuple(ss), thr).model_dump()
    result["test_sentence_only_by_source"] = by_src("test_sent", ss, thr)
    print("TEST sentence-only macroF1", round(result["test_sentence_only"]["macro_f1"], 4), flush=True)
(args.out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
print("TEST macroF1", round(result["test"]["macro_f1"], 4), "recall", round(result["test"]["harmful_recall"], 4),
      "fpr", round(result["test"]["false_positive_rate"], 4), "DONE", flush=True)
