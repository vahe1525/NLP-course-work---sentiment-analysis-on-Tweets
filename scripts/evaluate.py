"""Compute evaluation metrics for all saved predictions (every classifier and feature type)."""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, precision_recall_fscore_support, recall_score)

from tweet_sentiment.config import ID2LABEL, RESULTS_DIR
from tweet_sentiment.features import VECTORIZER_NAMES

LABELS = list(ID2LABEL)  # [0, 1, 2]
CLASSIFIERS = ["logreg", "svm"]
FEATURES = VECTORIZER_NAMES + ["qwen3-embedding-0.6b"]  # 5 TF-IDF/BoW vectorizers + embeddings
CLASS_WEIGHTS = ["none", "balanced"]
SPLIT_SIZES = {"validation": 2000, "test": 12284}
PROBA_COLUMNS = ["p_negative", "p_neutral", "p_positive"]
SUMMARY_COLUMNS = ["avgrec", "macro_f1", "f1_pn", "accuracy", "log_loss"]


def compute_metrics(label, pred, proba) -> dict:
    """Return the confusion matrix, overall metrics and per-class recall/precision/F1."""
    precision, recall, f1, _ = precision_recall_fscore_support(label, pred, labels=LABELS)
    metrics = {
        "confusion_matrix": confusion_matrix(label, pred, labels=LABELS),  # rows = true
        "accuracy": accuracy_score(label, pred),
        "avgrec": recall_score(label, pred, average="macro"),
        "macro_f1": f1_score(label, pred, average="macro"),
        "f1_pn": f1_score(label, pred, labels=[0, 2], average="macro"),
        # SVM files have scores, not probabilities: no log loss for them.
        "log_loss": log_loss(label, proba, labels=LABELS) if proba is not None else np.nan,
    }
    # Column order: all recalls, then all precisions, then all F1 scores.
    for metric_name, values in [("recall", recall), ("precision", precision), ("f1", f1)]:
        for i, label_id in enumerate(LABELS):
            metrics[f"{metric_name}_{ID2LABEL[label_id]}"] = values[i]
    return metrics


# 1) Self-check on a hand-made example with known answers.
example_cm = np.array([[12, 6, 2],
                       [4, 40, 6],
                       [1, 7, 22]])
example_label, example_pred = [], []
for i in LABELS:
    for j in LABELS:
        example_label += [i] * example_cm[i, j]
        example_pred += [j] * example_cm[i, j]
example_pred = np.array(example_pred)
example_proba = np.full((len(example_pred), 3), 0.1)
example_proba[np.arange(len(example_pred)), example_pred] = 0.8

m = compute_metrics(example_label, example_pred, example_proba)
assert np.array_equal(m["confusion_matrix"], example_cm)
expected = {"accuracy": 0.740, "avgrec": 0.711, "macro_f1": 0.720, "f1_pn": 0.691, "log_loss": 0.764}
for key, value in expected.items():
    assert abs(m[key] - value) < 1e-3, f"{key}: {m[key]:.4f} != {value}"
print("Self-check passed\n")

# 2) Metrics for every saved prediction file.
pred_dir = RESULTS_DIR / "predictions"
metrics_rows, cm_rows, matrices = [], [], {}
for classifier in CLASSIFIERS:
    for features in FEATURES:
        for cw in CLASS_WEIGHTS:
            for split, size in SPLIT_SIZES.items():
                df = pd.read_csv(pred_dir / f"{classifier}__{features}__{cw}__{split}.csv")
                assert len(df) == size, f"{classifier} {features} {cw} {split}: {len(df)} rows"

                proba = df[PROBA_COLUMNS].to_numpy() if set(PROBA_COLUMNS) <= set(df.columns) else None
                m = compute_metrics(df["label"], df["pred"], proba)
                assert np.isclose(m["avgrec"], balanced_accuracy_score(df["label"], df["pred"]))

                cm = m.pop("confusion_matrix")
                matrices[(classifier, features, cw, split)] = cm
                key_columns = {"classifier": classifier, "features": features,
                               "class_weight": cw, "split": split}
                metrics_rows.append({**key_columns, **m})

                cm_row = dict(key_columns)
                for i, true_id in enumerate(LABELS):
                    for j, pred_id in enumerate(LABELS):
                        cm_row[f"true_{ID2LABEL[true_id]}__pred_{ID2LABEL[pred_id]}"] = int(cm[i, j])
                cm_rows.append(cm_row)

# 3) Save both tables.
metrics = pd.DataFrame(metrics_rows)
metrics_path = RESULTS_DIR / "metrics.csv"
metrics.to_csv(metrics_path, index=False)
cm_path = RESULTS_DIR / "confusion_matrices.csv"
pd.DataFrame(cm_rows).to_csv(cm_path, index=False)
print(f"All {len(metrics_rows)} files passed the asserts.")
print(f"Saved -> {metrics_path}")
print(f"Saved -> {cm_path}\n")

# 4) One row per model: validation metrics, then test metrics; sorted by validation avgrec.
keys = ["classifier", "features", "class_weight"]
val = metrics[metrics["split"] == "validation"][keys + SUMMARY_COLUMNS]
test = metrics[metrics["split"] == "test"][keys + SUMMARY_COLUMNS]
table = val.merge(test, on=keys, suffixes=("_val", "_test"))
table = table.sort_values("avgrec_val", ascending=False, kind="stable")
print(table.to_string(index=False, float_format="%.3f"))

# 5) Best model, chosen by validation avgrec only.
best = table.iloc[0]
print(f"\nBest model by validation avgrec: {best['classifier']} | {best['features']} | "
      f"class_weight={best['class_weight']}")
for split in SPLIT_SIZES:
    cm = pd.DataFrame(matrices[(best["classifier"], best["features"], best["class_weight"], split)],
                      index=[f"true {ID2LABEL[i]}" for i in LABELS],
                      columns=[f"pred {ID2LABEL[i]}" for i in LABELS])
    print(f"\n{split} confusion matrix:")
    print(cm.to_string())

# 6) LR vs SVM with the features fixed: one row per (features, class_weight).
lookup = metrics.set_index(["classifier", "features", "class_weight", "split"])
rows = []
for features in FEATURES:
    for cw in CLASS_WEIGHTS:
        row = {"features": features, "class_weight": cw}
        for metric, split, short in [("avgrec", "validation", "val"), ("avgrec", "test", "test"),
                                     ("macro_f1", "test", "test")]:
            for classifier in CLASSIFIERS:
                row[f"{metric}_{short}_{classifier}"] = lookup.loc[(classifier, features, cw, split), metric]
        rows.append(row)
print("\nLR vs SVM:")
print(pd.DataFrame(rows).to_string(index=False, float_format="%.3f"))
