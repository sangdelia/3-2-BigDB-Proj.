"""Score one split of the corpus with a fine-tuned classifier. Usage: score_split.py MODEL_DIR SPLIT OUT.npy"""
import sys, numpy as np, pyarrow.parquet as pq, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
mdir, split, out = sys.argv[1:4]
rows = [r["text"] for r in pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "split"]).to_pylist() if r["split"] == split]
tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForSequenceClassification.from_pretrained(mdir).cuda().eval()
enc = tok(rows, truncation=True, max_length=128)["input_ids"]
order = sorted(range(len(enc)), key=lambda i: len(enc[i])); res = np.zeros(len(enc))
with torch.no_grad():
    for b in range(0, len(order), 512):
        idx = order[b:b + 512]; n = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), n), tok.pad_token_id); mask = torch.zeros_like(ids)
        for j, i in enumerate(idx): ids[j, :len(enc[i])] = torch.tensor(enc[i]); mask[j, :len(enc[i])] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits
        res[idx] = torch.softmax(lg.float(), -1)[:, 1].cpu().numpy()
np.save(out, res); print("done", out, len(res))
