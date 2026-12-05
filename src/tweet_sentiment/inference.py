"""Predict sentiment for raw tweets with the final model: normalize -> embed -> Logistic Regression."""

import joblib
import pandas as pd

from tweet_sentiment.config import ID2LABEL, MODELS_DIR
from tweet_sentiment.embeddings import embed, load_embedding_model
from tweet_sentiment.preprocessing import normalize

MODEL_PATH = MODELS_DIR / "logreg_qwen3-embedding-0.6b_balanced.joblib"  # written by train_final.py
LABELS = list(ID2LABEL)  # [0, 1, 2]

# Loaded on the first call and reused afterwards.
_embedding_model = None
_classifier = None


def load_models() -> None:
    """Load the embedding model and the saved classifier once (later calls do nothing)."""
    global _embedding_model, _classifier
    if _classifier is None:
        _embedding_model = load_embedding_model()
        _classifier = joblib.load(MODEL_PATH)
        assert list(_classifier.classes_) == LABELS  # predict_proba columns: negative, neutral, positive


def predict(texts: str | list[str]) -> pd.DataFrame:
    """Return text, label and p_negative/p_neutral/p_positive for each raw tweet."""
    if isinstance(texts, str):
        texts = [texts]
    load_models()
    vectors = embed(_embedding_model, [normalize(text) for text in texts])
    proba = _classifier.predict_proba(vectors)
    return pd.DataFrame({
        "text": texts,
        "label": [ID2LABEL[i] for i in proba.argmax(axis=1)],
        "p_negative": proba[:, 0],
        "p_neutral": proba[:, 1],
        "p_positive": proba[:, 2],
    })
