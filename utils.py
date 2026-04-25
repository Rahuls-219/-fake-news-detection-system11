"""
utils.py
--------
Prediction + explainability helpers for the Fake News Detection System.

Exposes:
    - clean_text(text)            -> normalized string
    - load_artifacts()            -> (model, vectorizer)  [cached]
    - predict_news(text)          -> dict with label, fake_confidence,
                                     keywords, insight
"""

from __future__ import annotations

import os
import re
import pickle
from functools import lru_cache
from typing import Tuple, Dict, List

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")

# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

_NON_ALPHA = re.compile(r"[^a-z\s]+")
_MULTISPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip symbols/numbers, collapse whitespace."""
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = _NON_ALPHA.sub(" ", text)
    text = _MULTISPACE.sub(" ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Artifact loading (cached so model loads only once)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_artifacts() -> Tuple[object, object]:
    """Load trained model + vectorizer from disk exactly once."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        raise FileNotFoundError(
            "model.pkl / vectorizer.pkl not found. "
            "Run `python train_model.py` first."
        )
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------

def _top_keywords(text: str, vectorizer, model, predicted_class: int,
                  k: int = 3) -> List[str]:
    """
    Return up to k tokens from the input text that most pushed the
    decision toward the predicted class.

    Works for MultinomialNB and LogisticRegression (linear models).
    """
    vec = vectorizer.transform([clean_text(text)])
    feature_names = np.array(vectorizer.get_feature_names_out())

    # Linear coefficients per class
    if hasattr(model, "coef_"):
        coefs = model.coef_
        if coefs.shape[0] == 1:
            # binary LR: positive coef -> class 1, negative -> class 0
            class_weights = coefs[0] if predicted_class == 1 else -coefs[0]
        else:
            class_weights = coefs[predicted_class]
    elif hasattr(model, "feature_log_prob_"):
        # MultinomialNB: log P(word | class)
        log_probs = model.feature_log_prob_
        other = 1 - predicted_class
        class_weights = log_probs[predicted_class] - log_probs[other]
    else:
        return []

    present = vec.toarray()[0] > 0
    if not present.any():
        return []

    contributions = class_weights * (vec.toarray()[0] > 0).astype(float)
    top_idx = np.argsort(contributions)[::-1][:k]
    return [feature_names[i] for i in top_idx if contributions[i] > 0][:k]


# ---------------------------------------------------------------------------
# Insight templates
# ---------------------------------------------------------------------------

_INSIGHT_FAKE = (
    "This claim shows patterns of misinformation such as sensational, "
    "unverified, or emotionally charged wording commonly seen in fake news."
)
_INSIGHT_REAL = (
    "This content aligns with structured, factual, and credible news "
    "patterns typical of legitimate reporting."
)


# ---------------------------------------------------------------------------
# Public prediction API
# ---------------------------------------------------------------------------

def predict_news(text: str) -> Dict:
    """
    Classify a piece of news text.

    Returns:
        {
            "label": "FAKE" | "REAL",
            "fake_confidence": float in [0, 100],   # always reported as
                                                    # P(FAKE) for clarity
            "credibility": float in [0, 100],       # 100 - fake_confidence
            "keywords": [str, str, str],
            "insight": str,
        }
    """
    text = (text or "").strip()
    if not text:
        return {
            "label": "REAL",
            "fake_confidence": 0.0,
            "credibility": 100.0,
            "keywords": [],
            "insight": "Please provide some news text to analyze.",
        }

    model, vectorizer = load_artifacts()
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])

    proba = model.predict_proba(vec)[0]
    classes = list(model.classes_)
    fake_idx = classes.index("FAKE") if "FAKE" in classes else 0
    real_idx = 1 - fake_idx

    p_fake = float(proba[fake_idx])
    is_fake = p_fake >= 0.5
    predicted_class = fake_idx if is_fake else real_idx
    label = "FAKE" if is_fake else "REAL"

    # Polarity framing per spec:
    # FAKE -> emphasize high fake %  (e.g. 98.7)
    # REAL -> emphasize low fake %   (e.g. 1.3)
    fake_confidence_pct = round(p_fake * 100, 1)

    keywords = _top_keywords(text, vectorizer, model, predicted_class, k=3)
    insight = _INSIGHT_FAKE if is_fake else _INSIGHT_REAL

    return {
        "label": label,
        "fake_confidence": fake_confidence_pct,
        "credibility": round(100 - fake_confidence_pct, 1),
        "keywords": keywords,
        "insight": insight,
    }
