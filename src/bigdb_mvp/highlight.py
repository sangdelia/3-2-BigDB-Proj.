"""Word(어절)-level contribution highlighting, model-agnostic.

Contribution of a word = logit(full sentence) - logit(sentence without that word).
Logit (not 0-100 points) is used so that saturated scores near 100 still show which words matter.
Only sentences judged harmful (score >= threshold) are coloured, and only words that RAISE harmfulness.
Colour: t = clamp(contribution / FULL_RED_LOGIT, 0, 1), linear RGB blend yellow (t=0) -> red (t=1).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

WORD: Final = re.compile(r"\S+")
MIN_LOGIT: Final = 0.25  # below this the word is left uncoloured
FULL_RED_LOGIT: Final = 3.0  # a drop of 3 logits (or more) is fully red
YELLOW: Final = (255, 214, 10)
RED: Final = (214, 40, 40)
EPS: Final = 1e-6

Scorer = Callable[[Sequence[str]], Sequence[float]]  # texts -> P(harmful) in [0, 1]


@dataclass(frozen=True, slots=True)
class WordContribution:
    start: int  # code-point offset, inclusive
    end: int  # exclusive
    text: str
    logit: float  # logit drop when removed (negative = word lowers harmfulness)
    points: float  # 0-100 score drop when removed (for display)
    t: float | None  # None when not coloured
    color: str | None  # "#rrggbb"


@dataclass(frozen=True, slots=True)
class Highlight:
    text: str
    score: float  # 0-100
    harmful: bool
    words: tuple[WordContribution, ...]


def blend(t: float) -> str:
    r, g, b = (round(y + (rd - y) * t) for y, rd in zip(YELLOW, RED, strict=True))
    return f"#{r:02x}{g:02x}{b:02x}"


def _logit(p: float) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def _without(text: str, start: int, end: int) -> str:
    return re.sub(r"\s{2,}", " ", (text[:start] + text[end:])).strip()


def highlight_many(texts: Sequence[str], scorer: Scorer, threshold: float) -> list[Highlight]:
    """Score every sentence and every one-word-removed variant in one batched call."""
    spans = [[(m.start(), m.end(), m.group()) for m in WORD.finditer(t)] for t in texts]
    batch: list[str] = []
    for text, ws in zip(texts, spans, strict=True):
        batch.append(text)
        batch.extend(_without(text, s, e) or " " for s, e, _ in ws)
    probs = [float(v) for v in scorer(batch)]
    out, k = [], 0
    for text, ws in zip(texts, spans, strict=True):
        full = probs[k]
        k += 1
        harmful = full >= threshold
        words = []
        for s, e, w in ws:
            drop = _logit(full) - _logit(probs[k])
            pts = (full - probs[k]) * 100
            k += 1
            if harmful and drop >= MIN_LOGIT:
                t = min(drop / FULL_RED_LOGIT, 1.0)
                words.append(WordContribution(s, e, w, drop, pts, t, blend(t)))
            else:
                words.append(WordContribution(s, e, w, drop, pts, None, None))
        out.append(Highlight(text, full * 100, harmful, tuple(words)))
    return out
