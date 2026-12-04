"""Fine-tuned transformer classifiers for the web demo.

The proposed model P (KcELECTRA + context input, trained with context dropout) gives the main verdict and the
word-contribution highlighting. The comparison models (KcELECTRA, KcBERT, mDeBERTa-v3 = A2, KLUE-RoBERTa) were
trained on the same data/split/rules and are scored side by side on the same sentence. The web input has no
context field, so every model receives the sentence only.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from bigdb_mvp.highlight import FULL_RED_LOGIT, MIN_LOGIT, highlight_many
from bigdb_mvp.korean_model import ROOT

BATCH: Final = 64


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    title: str
    subtitle: str
    directory: Path


PROPOSED: Final = ModelSpec("p", "P 제안", "KcELECTRA + 문맥", ROOT / "artifacts/kcelectra_20261201/ctxdrop_s20261010")
COMPARISON: Final = (
    ModelSpec("kcelectra", "KcELECTRA", "댓글 사전학습", ROOT / "artifacts/baselines_20261201/beomi_KcELECTRA-base-v2022"),
    ModelSpec("kcbert", "KcBERT", "댓글 사전학습", ROOT / "artifacts/baselines_20261201/beomi_kcbert-base"),
    ModelSpec("a2", "A2 mDeBERTa", "다국어 사전학습", ROOT / "artifacts/deberta_v3_20261130"),
    ModelSpec("klue", "KLUE-RoBERTa", "한국어 일반 사전학습", ROOT / "artifacts/baselines_20261201/klue_roberta-base"),
)
DEFAULT_DIR: Final = PROPOSED.directory


class ContextModel:
    """Loads once; scores sentences and one-word-removed variants in batches."""

    def __init__(self, directory: Path = DEFAULT_DIR, device: str | None = None, spec: ModelSpec | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        meta = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        self.spec = spec or ModelSpec("model", str(meta["model"]), "", directory)
        self.threshold: float = float(meta["threshold"])
        self.max_len: int = int(meta["max_len"])
        self.name: str = str(meta["model"])
        self.test_macro_f1: float = float(meta["test"]["macro_f1"])
        want = device or os.environ.get("BIGDB_CONTEXT_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(want)
        self.tokenizer = AutoTokenizer.from_pretrained(directory / "model")
        self.model = AutoModelForSequenceClassification.from_pretrained(directory / "model").to(self.device).eval()

    def probabilities(self, texts: Sequence[str]) -> list[float]:
        torch = self._torch
        out: list[float] = []
        with torch.inference_mode():
            for b in range(0, len(texts), BATCH):
                enc = self.tokenizer(
                    list(texts[b : b + BATCH]), truncation=True, max_length=self.max_len, padding=True, return_tensors="pt"
                ).to(self.device)
                logits = self.model(**enc).logits.float()
                out += torch.softmax(logits, -1)[:, 1].tolist()
        return out

    def row(self, text: str) -> dict[str, object]:
        """One comparison-table row: score, own threshold, verdict."""
        score = self.probabilities([text])[0] * 100
        return {
            "key": self.spec.key,
            "title": self.spec.title,
            "subtitle": self.spec.subtitle,
            "score": score,
            "threshold_score": self.threshold * 100,
            "label": "harmful" if score >= self.threshold * 100 else "clean",
            "test_macro_f1": self.test_macro_f1,
        }

    def analyze(self, text: str) -> dict[str, object]:
        h = highlight_many([text], self.probabilities, self.threshold)[0]
        return {
            "key": self.spec.key,
            "model": self.name,
            "title": self.spec.title,
            "score": h.score,
            "threshold_score": self.threshold * 100,
            "label": "harmful" if h.harmful else "clean",
            "words": [asdict(w) for w in h.words],
            "color_rule": {"min_logit": MIN_LOGIT, "full_red_logit": FULL_RED_LOGIT},
            "test_macro_f1": self.test_macro_f1,
        }


def _load(spec: ModelSpec) -> ContextModel | None:
    if not (spec.directory / "model").exists() or not (spec.directory / "metrics.json").exists():
        return None
    try:
        return ContextModel(spec.directory, spec=spec)
    except (ImportError, OSError, ValueError, KeyError, RuntimeError):
        return None


def load_context_model(directory: Path = DEFAULT_DIR) -> ContextModel | None:
    """Return None (feature hidden) when the artifact or ML runtime is unavailable."""
    spec = PROPOSED if directory == DEFAULT_DIR else ModelSpec("model", directory.name, "", directory)
    return _load(spec)


class ModelSet:
    """Main (proposed) model plus the comparison models; missing artifacts are simply skipped."""

    def __init__(self, main: ContextModel | None, others: Sequence[ContextModel]) -> None:
        self.main = main
        self.others = tuple(others)

    def compare(self, text: str) -> list[dict[str, object]]:
        models = ([self.main] if self.main is not None else []) + list(self.others)
        return [m.row(text) for m in models]


def load_model_set() -> ModelSet:
    main = _load(PROPOSED)
    return ModelSet(main, [m for m in (_load(s) for s in COMPARISON) if m is not None])
