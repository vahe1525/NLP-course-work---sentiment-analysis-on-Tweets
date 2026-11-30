"""Train Logistic Regression on Qwen3 embeddings and save validation/test predictions."""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from tweet_sentiment.config import EMBEDDINGS_DIR, ID2LABEL, RESULTS_DIR
from tweet_sentiment.data import load_split

# Python shows a repeated warning only once by default; show every ConvergenceWarning.
warnings.simplefilter("always", ConvergenceWarning)

CLASSIFIER = "logreg"
NAME = "qwen3-embedding-0.6b"
MAX_ITER = 1000
CLASS_WEIGHTS = {"none": None, "balanced": "balanced"}
LABELS = list(ID2LABEL)  # [0, 1, 2]

X = {split: np.load(EMBEDDINGS_DIR / NAME / f"{split}.npy") for split in ["train", "validation", "test"]}
y = {split: load_split(split, processed=True)["label"].to_numpy() for split in X}
for split in X:
    assert len(X[split]) == len(y[split]), split  # row i of .npy == row i of the parquet

pred_dir = RESULTS_DIR / "predictions"
pred_dir.mkdir(parents=True, exist_ok=True)

rows = []
for cw_name, class_weight in CLASS_WEIGHTS.items():
    model = LogisticRegression(C=1.0, max_iter=MAX_ITER, class_weight=class_weight)
    start = time.perf_counter()
    model.fit(X["train"], y["train"])
    fit_seconds = round(time.perf_counter() - start, 1)

    assert list(model.classes_) == LABELS  # predict_proba columns: negative, neutral, positive
    n_iter = int(model.n_iter_[0])
    converged = n_iter < MAX_ITER
    print(f"{NAME} | class_weight={cw_name} | n_features: {X['train'].shape[1]}, "
          f"fit: {fit_seconds} s, n_iter: {n_iter}, converged: {converged}")

    row = {"features": NAME, "class_weight": cw_name, "n_features": X["train"].shape[1],
           "n_iter": n_iter, "converged": converged, "fit_seconds": fit_seconds}

    for split in ["validation", "test"]:
        proba = model.predict_proba(X[split])
        pred = proba.argmax(axis=1)  # column index == class id, checked by the assert above
        predictions = pd.DataFrame({
            "label": y[split],
            "pred": pred,
            "p_negative": proba[:, 0],
            "p_neutral": proba[:, 1],
            "p_positive": proba[:, 2],
        })
        predictions.to_csv(pred_dir / f"{CLASSIFIER}__{NAME}__{cw_name}__{split}.csv", index=False)
        for label in LABELS:
            row[f"{split}_pred_{ID2LABEL[label]}"] = int((pred == label).sum())

    rows.append(row)

summary = pd.DataFrame(rows)
path = RESULTS_DIR / "logreg_embeddings_summary.csv"
summary.to_csv(path, index=False)
print()
print(summary.to_string(index=False))
print(f"\nSaved -> {path} and {len(rows) * 2} files in {pred_dir}")
