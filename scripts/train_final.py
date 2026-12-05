"""Train the final model (LR on Qwen3 embeddings) on train only and save it to models/."""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from tweet_sentiment.config import EMBEDDINGS_DIR, ID2LABEL, MODELS_DIR, RESULTS_DIR
from tweet_sentiment.data import load_split

# The final model, chosen by validation AvgRec. To change it, edit these constants and re-run.
FEATURES = "qwen3-embedding-0.6b"
C = 1.0
CLASS_WEIGHT = "balanced"
MAX_ITER = 1000

LABELS = list(ID2LABEL)  # [0, 1, 2]
MODEL_PATH = MODELS_DIR / f"logreg_{FEATURES}_{CLASS_WEIGHT}.joblib"
PROBA_COLUMNS = ["p_negative", "p_neutral", "p_positive"]

# 1) Fit on train only.
X_train = np.load(EMBEDDINGS_DIR / FEATURES / "train.npy")
y_train = load_split("train", processed=True)["label"].to_numpy()
assert len(X_train) == len(y_train)
model = LogisticRegression(C=C, max_iter=MAX_ITER, class_weight=CLASS_WEIGHT)
model.fit(X_train, y_train)
assert list(model.classes_) == LABELS  # predict_proba columns: negative, neutral, positive

MODELS_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"n_iter: {int(model.n_iter_[0])}, coef shape: {model.coef_.shape}, "
      f"saved -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.1f} KB)")

# 2) Check: the saved model reproduces the validation predictions from train_logreg_embeddings.py.
loaded = joblib.load(MODEL_PATH)
proba = loaded.predict_proba(np.load(EMBEDDINGS_DIR / FEATURES / "validation.npy"))
saved = pd.read_csv(RESULTS_DIR / "predictions" / f"logreg__{FEATURES}__{CLASS_WEIGHT}__validation.csv")
assert (proba.argmax(axis=1) == saved["pred"].to_numpy()).all()
print(f"validation: pred identical to the saved file, "
      f"max |p diff|: {np.abs(proba - saved[PROBA_COLUMNS].to_numpy()).max():.2e}")
