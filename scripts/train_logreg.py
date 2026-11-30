"""Train Logistic Regression on every vectorizer and save validation/test predictions."""

import time
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from tweet_sentiment.config import ID2LABEL, RESULTS_DIR
from tweet_sentiment.data import load_split
from tweet_sentiment.features import VECTORIZER_NAMES, make_vectorizer

# Python shows a repeated warning only once by default; show every ConvergenceWarning.
warnings.simplefilter("always", ConvergenceWarning)

CLASSIFIER = "logreg"
MAX_ITER = 1000
CLASS_WEIGHTS = {"none": None, "balanced": "balanced"}
LABELS = list(ID2LABEL)  # [0, 1, 2]

data = {split: load_split(split, processed=True) for split in ["train", "validation", "test"]}
pred_dir = RESULTS_DIR / "predictions"
pred_dir.mkdir(parents=True, exist_ok=True)

rows = []
for name in VECTORIZER_NAMES:
    # Fit the vectorizer once on train; both models below reuse these matrices.
    vec = make_vectorizer(name)
    X = {"train": vec.fit_transform(data["train"]["text"])}
    X["validation"] = vec.transform(data["validation"]["text"])
    X["test"] = vec.transform(data["test"]["text"])

    for cw_name, class_weight in CLASS_WEIGHTS.items():
        model = LogisticRegression(C=1.0, max_iter=MAX_ITER, class_weight=class_weight)
        start = time.perf_counter()
        model.fit(X["train"], data["train"]["label"])
        fit_seconds = round(time.perf_counter() - start, 1)

        assert list(model.classes_) == LABELS  # predict_proba columns: negative, neutral, positive
        n_iter = int(model.n_iter_[0])
        converged = n_iter < MAX_ITER
        print(f"{name} | class_weight={cw_name} | n_features: {X['train'].shape[1]}, "
              f"fit: {fit_seconds} s, n_iter: {n_iter}, converged: {converged}")

        row = {"features": name, "class_weight": cw_name, "n_features": X["train"].shape[1],
               "n_iter": n_iter, "converged": converged, "fit_seconds": fit_seconds}

        for split in ["validation", "test"]:
            proba = model.predict_proba(X[split])
            pred = proba.argmax(axis=1)  # column index == class id, checked by the assert above
            predictions = pd.DataFrame({
                "label": data[split]["label"].to_numpy(),
                "pred": pred,
                "p_negative": proba[:, 0],
                "p_neutral": proba[:, 1],
                "p_positive": proba[:, 2],
            })
            predictions.to_csv(pred_dir / f"{CLASSIFIER}__{name}__{cw_name}__{split}.csv", index=False)
            for label in LABELS:
                row[f"{split}_pred_{ID2LABEL[label]}"] = int((pred == label).sum())

        rows.append(row)

summary = pd.DataFrame(rows)
path = RESULTS_DIR / "logreg_summary.csv"
summary.to_csv(path, index=False)
print()
print(summary.to_string(index=False))
print(f"\nSaved -> {path} and {len(rows) * 2} files in {pred_dir}")
