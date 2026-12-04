"""Error-type breakdown on the corpus TEST split: which model-A errors does the context model (A2) fix?

Gold = original dataset labels. Types are assigned by surface rules only (no label/model used for typing),
one primary type per error by fixed priority, plus non-exclusive tags.
  FP (gold clean, A harmful):   quote+lexicon > negation > lexicon > sexual > group > politics > mocking tone > long > other
  FN (gold harmful, A clean):   lexicon > sexual > group (no lexicon) > politics > mocking tone > short > long > other (implicit)
Also: 2x2 agreement table, per-source fix rate, and "both models confidently disagree with gold"
(A and A2 both >= .9 on a clean item, or both <= .1 on a harmful item) as a label-disagreement proxy.
Usage: uv run --no-sync python experiments/error_types.py OUT_DIR
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
DDIR = Path("artifacts/deberta_v3_20261130")
A = joblib.load("artifacts/korean_short_v1/char_2_5_200000.joblib")
DTHR = json.loads((DDIR / "metrics.json").read_text())["threshold"]
rows = [r for r in pq.read_table("data/curated/korean_v2/corpus.parquet", columns=["text", "label", "split", "source"]).to_pylist() if r["split"] == "test"]
texts = [r["text"] for r in rows]
y = np.array([int(r["label"] == "harmful") for r in rows])
sa = A.classifier.predict_proba(A.vectorizer.transform(texts))[:, 1]
sd = np.load(DDIR / "test_scores.npy")
pa, pd_ = (sa >= A.threshold).astype(int), (sd >= DTHR).astype(int)

LEX = ["쓰레기", "쓰래기", "시래기", "병신", "븅신", "시발", "씨발", "ㅅㅂ", "새끼", "미친", "바보", "멍청", "개새", "꺼져", "닥쳐",
       "또라이", "한남", "김치녀", "틀딱", "짱깨", "지랄", "존나", "ㅈㄴ", "좆", "썅", "개돼지", "쪽바리", "홍어", "메갈", "꼴페미", "급식충", "한남충", "맘충", "깜둥"]
GROUP = ["여자", "남자", "여성", "남성", "페미", "노인", "늙은", "전라도", "경상도", "충청도", "조선족", "중국", "일본", "흑인", "백인",
         "동성애", "게이", "레즈", "트랜스", "성소수자", "장애", "난민", "무슬림", "이슬람", "기독교", "개독", "외국인", "다문화", "좌파", "우파", "빨갱이", "보수", "진보"]
POLITICS = ["대통령", "대통", "문통", "정부", "정권", "국회", "의원", "장관", "민주당", "국힘", "국민의힘", "여당", "야당", "정치", "검찰", "기자", "기사", "언론", "총리", "시장", "후보", "#@이름#"]
SEXUAL = ["몸매", "자지", "섹스", "성폭", "강간", "매춘", "창녀", "야동", "꼴리", "따먹"]
MOCK = re.compile(r"ㅋㅋ|ㅉㅉ|ㅎㅎ|\?\s*$|냐[?!.~ ]*$|니[?!.~ ]*$|네[~.ㅋ]*$")
NEG = re.compile(r"(이|가) 아니|아니(야|다|에요|예요|잖|지|라|고|었|던|ㅂ니다|요)|지 ?않|지 ?마|안 (되|해|돼|하|좋)")
QUOTE = re.compile(r"[\"'“”‘’「」『』]")


def tags(t):
    lex = any(w in t for w in LEX)
    return {"lexicon": lex, "group": any(w in t for w in GROUP),
            "politics": any(w in t for w in POLITICS), "sexual": any(w in t for w in SEXUAL), "mock": bool(MOCK.search(t)), "negation": bool(NEG.search(t)),
            "quote_lexicon": bool(QUOTE.search(t)) and lex, "short": len(t) <= 10, "long": len(t) > 200}


FP_ORDER = [("quote_lexicon", "인용 부호 + 비하어"), ("negation", "부정문"), ("lexicon", "비하어 포함"), ("sexual", "성적 단어"), ("group", "집단 지칭어"),
            ("politics", "정치·공인 비판"), ("mock", "조롱·반문 어투"), ("long", "긴 문장(>200자)")]
FN_ORDER = [("lexicon", "비하어 포함(명시적)"), ("sexual", "성적 표현"), ("group", "집단 지칭어, 비하어 없음"), ("politics", "정치·공인 대상"),
            ("mock", "조롱·반문 어투"), ("short", "짧은 문장(≤10자)"), ("long", "긴 문장(>200자)")]


def primary(tg, order, other):
    return next((name for key, name in order if tg[key]), other)


T = [tags(t) for t in texts]
res = {"n_test": len(rows), "thresholds": {"a": A.threshold, "a2": DTHR}}
ra, rd = pa == y, pd_ == y
res["agreement_2x2"] = {"both_right": int((ra & rd).sum()), "a_wrong_a2_right": int((~ra & rd).sum()),
                        "a_right_a2_wrong": int((ra & ~rd).sum()), "both_wrong": int((~ra & ~rd).sum())}

for kind, gold, order, other in (("false_positive", 0, FP_ORDER, "기타"), ("false_negative", 1, FN_ORDER, "기타(우회 표현)")):
    err_a = [i for i in range(len(rows)) if y[i] == gold and pa[i] != gold]
    err_d_new = [i for i in range(len(rows)) if y[i] == gold and pa[i] == gold and pd_[i] != gold]
    ca, fixed, new = Counter(), Counter(), Counter()
    for i in err_a:
        p = primary(T[i], order, other); ca[p] += 1
        if pd_[i] == gold: fixed[p] += 1
    for i in err_d_new:
        new[primary(T[i], order, other)] += 1
    names = [n for _, n in order] + [other]
    table = []
    for n in names:
        table.append({"type": n, "a_errors": ca[n], "a2_fixed": fixed[n], "fix_rate": round(fixed[n] / ca[n], 4) if ca[n] else None,
                      "remaining": ca[n] - fixed[n], "a2_new_errors": new[n]})
    res[kind] = {"gold_count": int((y == gold).sum()), "a_errors": len(err_a), "a2_fixed": int(sum(fixed.values())),
                 "a2_new_errors": len(err_d_new), "by_type": table}
    print(f"\n== {kind}: A errors {len(err_a)}, A2 fixed {sum(fixed.values())}, A2 new {len(err_d_new)}")
    for r in table:
        print(f"  {r['type']:22s} A오류 {r['a_errors']:5d}  A2수정 {r['a2_fixed']:5d} ({(r['fix_rate'] or 0)*100:5.1f}%)  남음 {r['remaining']:5d}  A2신규 {r['a2_new_errors']:4d}")

# per source
src = {}
for s in sorted({r["source"] for r in rows}):
    idx = np.array([i for i, r in enumerate(rows) if r["source"] == s])
    ea = int((~ra[idx]).sum()); fx = int((~ra[idx] & rd[idx]).sum()); nw = int((ra[idx] & ~rd[idx]).sum())
    conf = int((((y[idx] == 0) & (sa[idx] >= .9) & (sd[idx] >= .9)) | ((y[idx] == 1) & (sa[idx] <= .1) & (sd[idx] <= .1))).sum())
    src[s] = {"n": len(idx), "a_errors": ea, "a2_fixed": fx, "fix_rate": round(fx / ea, 4) if ea else None, "a2_new_errors": nw,
              "both_confident_against_gold": conf, "confident_rate": round(conf / len(idx), 4)}
res["by_source"] = src
print("\n== by source")
for s, v in src.items():
    print(f"  {s:8s} n={v['n']:6d} A오류 {v['a_errors']:5d} A2수정 {v['a2_fixed']:5d} ({v['fix_rate']*100:4.1f}%) A2신규 {v['a2_new_errors']:4d}  둘다확신반대 {v['both_confident_against_gold']:4d} ({v['confident_rate']*100:.1f}%)")

# confident disagreement examples (for manual reading, not committed with texts beyond a few)
conf_idx = [i for i in range(len(rows)) if (y[i] == 0 and sa[i] >= .9 and sd[i] >= .9) or (y[i] == 1 and sa[i] <= .1 and sd[i] <= .1)]
res["both_confident_against_gold"] = {"count": len(conf_idx), "gold_clean": sum(y[i] == 0 for i in conf_idx), "gold_harmful": sum(y[i] == 1 for i in conf_idx)}
(OUT / "error_types.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=int))
rng = np.random.default_rng(0)
sample = rng.choice(conf_idx, size=min(40, len(conf_idx)), replace=False)
with open(OUT / "confident_disagreement_sample.tsv", "w") as f:
    f.write("source\tgold\tA\tA2\ttext\n")
    for i in sample:
        f.write(f"{rows[i]['source']}\t{rows[i]['label']}\t{sa[i]:.2f}\t{sd[i]:.2f}\t{texts[i][:200].replace(chr(9), ' ').replace(chr(10), ' ')}\n")
print("\nboth confident against gold:", res["both_confident_against_gold"])
