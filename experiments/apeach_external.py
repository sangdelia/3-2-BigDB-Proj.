import json, glob, random, sys, re, urllib.request, collections, time
import pyarrow.parquet as pq
d = sys.argv[1]
rows = []
for f in glob.glob(f"{d}/p_*.json"):
    rows += [r["row"] for r in json.load(open(f)).get("rows", [])]
norm = lambda s: re.sub(r"\s+", " ", s).strip()
corpus = {norm(t) for t in pq.read_table("/home/kyu/BigDB_Proj/data/curated/korean_v2/corpus.parquet", columns=["text"]).column(0).to_pylist()}
uniq = {}
for r in rows:
    t = norm(r["text"])
    if 1 <= len(t) <= 1000 and t not in corpus: uniq[t] = r["class"]
print("rows", len(rows), "unique not in corpus", len(uniq), collections.Counter(uniq.values()))
rng = random.Random(20261130)
hate = rng.sample(sorted(t for t, c in uniq.items() if c == 1), 300)
clean = rng.sample(sorted(t for t, c in uniq.items() if c == 0), 300)
def post(path, text):
    req = urllib.request.Request("http://127.0.0.1:8086" + path, json.dumps({"text": text}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))
out = []; t0 = time.time()
for gold, texts in (("harmful", hate), ("clean", clean)):
    for t in texts:
        p = post("/api/korean/predict", t); h = post("/api/korean/highlight", t)
        out.append({"gold": gold, "text": t, "a": p, "a2": h})
print("sec", round(time.time() - t0, 1))
json.dump(out, open(f"{d}/apeach_results.json", "w"), ensure_ascii=False)
