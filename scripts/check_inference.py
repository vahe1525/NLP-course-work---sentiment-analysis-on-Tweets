"""Check that predict() on raw tweets reproduces the saved evaluation predictions of the final model."""

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

from tweet_sentiment.config import RESULTS_DIR
from tweet_sentiment.data import load_split
from tweet_sentiment.inference import predict

sys.stdout.reconfigure(encoding="utf-8")  # tweets contain emoji; the Windows console may not be utf-8

FEATURES = "qwen3-embedding-0.6b"
CLASS_WEIGHT = "balanced"
PROBA_COLUMNS = ["p_negative", "p_neutral", "p_positive"]
MAX_EXAMPLES = 10

metrics = pd.read_csv(RESULTS_DIR / "metrics.csv")
for split in ["validation", "test"]:
    raw = load_split(split, processed=False)  # raw text: predict() normalizes it itself
    out = predict(raw["text"].tolist())
    saved = pd.read_csv(RESULTS_DIR / "predictions" / f"logreg__{FEATURES}__{CLASS_WEIGHT}__{split}.csv")

    pipeline_pred = out[PROBA_COLUMNS].to_numpy().argmax(axis=1)
    disagree = pipeline_pred != saved["pred"].to_numpy()
    agreement = (1 - disagree.mean()) * 100
    p_diff = np.abs(out[PROBA_COLUMNS].to_numpy() - saved[PROBA_COLUMNS].to_numpy()).max()
    avgrec_pipeline = recall_score(raw["label"], pipeline_pred, average="macro")
    avgrec_saved = metrics.loc[(metrics["classifier"] == "logreg") & (metrics["features"] == FEATURES)
                               & (metrics["class_weight"] == CLASS_WEIGHT) & (metrics["split"] == split),
                               "avgrec"].item()

    print(f"=== {split} ({len(raw)} tweets) ===")
    print(f"  agreement: {agreement:.3f}% | disagreeing tweets: {int(disagree.sum())} | "
          f"max |p diff|: {p_diff:.2e}")
    print(f"  AvgRec pipeline: {avgrec_pipeline:.6f} | AvgRec in metrics.csv: {avgrec_saved:.6f}")
    for i in np.flatnonzero(disagree)[:MAX_EXAMPLES]:
        new_p = " / ".join(f"{p:.3f}" for p in out.loc[i, PROBA_COLUMNS])
        old_p = " / ".join(f"{p:.3f}" for p in saved.loc[i, PROBA_COLUMNS])
        print(f"  [{i}] {raw['text'][i]!r}\n      pipeline: {new_p} | saved: {old_p}")
    assert agreement >= 99, f"{split}: agreement {agreement:.2f}% < 99%"
    print()
