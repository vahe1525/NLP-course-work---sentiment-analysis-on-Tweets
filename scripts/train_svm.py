"""Train a Linear SVM on every feature type and save validation/test decision scores."""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC

from tweet_sentiment.config import EMBEDDINGS_DIR, ID2LABEL, RANDOM_SEED, RESULTS_DIR
from tweet_sentiment.data import load_split
from tweet_sentiment.features import VECTORIZER_NAMES, make_vectorizer

# Python shows a repeated warning only once by default; show every ConvergenceWarning.
warnings.simplefilter("always", ConvergenceWarning)

CLASSIFIER = "svm"
EMBEDDING_NAME = "qwen3-embedding-0.6b"
FEATURES = VECTORIZER_NAMES + [EMBEDDING_NAME]
MAX_ITER = 10000
CLASS_WEIGHTS = {"none": None, "balanced": "balanced"}
LABELS = list(ID2LABEL)  # [0, 1, 2]

data = {split: load_split(split, processed=True) for split in ["train", "validation", "test"]}
pred_dir = RESULTS_DIR / "predictions"
pred_dir.mkdir(parents=True, exist_ok=True)

rows = []
for name in FEATURES:
    if name == EMBEDDING_NAME:
        # Same as train_logreg_embeddings.py: precomputed vectors, row i == row i of the parquet.
        X = {split: np.load(EMBEDDINGS_DIR / name / f"{split}.npy") for split in data}
        for split in data:
            assert len(X[split]) == len(data[split]), split
    else:
        # Same as train_logreg.py: fit the vectorizer once on train.
        vec = make_vectorizer(name)
        X = {"train": vec.fit_transform(data["train"]["text"])}
        X["validation"] = vec.transform(data["validation"]["text"])
        X["test"] = vec.transform(data["test"]["text"])

    for cw_name, class_weight in CLASS_WEIGHTS.items():
        model = LinearSVC(C=1.0, class_weight=class_weight, max_iter=MAX_ITER,
                          random_state=RANDOM_SEED)
        start = time.perf_counter()
        model.fit(X["train"], data["train"]["label"])
        fit_seconds = round(time.perf_counter() - start, 1)

        assert list(model.classes_) == LABELS  # decision_function columns: negative, neutral, positive
        n_iter = int(model.n_iter_)  # the largest number of iterations over the 3 one-vs-rest models
        converged = n_iter < MAX_ITER
        print(f"{name} | class_weight={cw_name} | n_features: {X['train'].shape[1]}, "
              f"fit: {fit_seconds} s, n_iter: {n_iter}, converged: {converged}")

        row = {"features": name, "class_weight": cw_name, "n_features": X["train"].shape[1],
               "n_iter": n_iter, "converged": converged, "fit_seconds": fit_seconds}

        for split in ["validation", "test"]:
            # Scores are signed distances to each class's hyperplane, not probabilities.
            scores = model.decision_function(X[split])
            pred = scores.argmax(axis=1)  # column index == class id, checked by the assert above
            assert (pred == model.predict(X[split])).all()
            predictions = pd.DataFrame({
                "label": data[split]["label"].to_numpy(),
                "pred": pred,
                "score_negative": scores[:, 0],
                "score_neutral": scores[:, 1],
                "score_positive": scores[:, 2],
            })
            predictions.to_csv(pred_dir / f"{CLASSIFIER}__{name}__{cw_name}__{split}.csv", index=False)
            for label in LABELS:
                row[f"{split}_pred_{ID2LABEL[label]}"] = int((pred == label).sum())

        rows.append(row)

summary = pd.DataFrame(rows)
path = RESULTS_DIR / "svm_summary.csv"
summary.to_csv(path, index=False)
print()
print(summary.to_string(index=False))
print(f"\nSaved -> {path} and {len(rows) * 2} files in {pred_dir}")
