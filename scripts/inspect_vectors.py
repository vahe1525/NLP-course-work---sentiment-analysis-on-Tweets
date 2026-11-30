"""Fit every vectorizer on train, inspect the vectors and save a summary to results/."""

import time

import pandas as pd

from tweet_sentiment.config import RESULTS_DIR
from tweet_sentiment.data import load_split
from tweet_sentiment.features import VECTORIZER_NAMES, make_vectorizer

SENTENCE = "I can't wait for tomorrow!! :D"
SPLITS = ["train", "validation", "test"]

texts = {split: load_split(split, processed=True)["text"] for split in SPLITS}

rows = []
for name in VECTORIZER_NAMES:
    vec = make_vectorizer(name)
    start = time.perf_counter()
    X = {"train": vec.fit_transform(texts["train"])}  # fit on train only
    X["validation"] = vec.transform(texts["validation"])
    X["test"] = vec.transform(texts["test"])
    seconds = time.perf_counter() - start

    row = {"vectorizer": name, "n_features": X["train"].shape[1]}
    for split in SPLITS:
        nnz = X[split].getnnz(axis=1)  # number of non-zero values in each tweet's vector
        row[f"nnz_{split}"] = round(float(nnz.mean()), 1)
        if split != "train":
            row[f"zero_pct_{split}"] = round(float((nnz == 0).mean() * 100), 3)
    row["seconds"] = round(seconds, 1)
    rows.append(row)

    print(f"=== {name} ===")
    for key, value in row.items():
        print(f"  {key}: {value}")

    if name == "tfidf_word_1":
        idf = pd.Series(vec.idf_, index=vec.get_feature_names_out())
        print("\n  15 tokens with the lowest idf:")
        print(idf.sort_values().head(15).round(3).to_string())

    if name in ["bow_word_1", "tfidf_word_1", "tfidf_word_1-2"]:
        vector = vec.transform([SENTENCE])
        features = vec.get_feature_names_out()[vector.indices]
        values = pd.Series(vector.data, index=features).sort_values(ascending=False)
        print(f"\n  Non-zero features of {SENTENCE!r}:")
        print(values.round(3).to_string())

    if name == "tfidf_char_2-5":
        ngrams = vec.build_analyzer()("goooood")
        print(f"\n  Char n-grams of 'goooood' ({len(ngrams)}): {ngrams}")
    print()

summary = pd.DataFrame(rows)
path = RESULTS_DIR / "vectorization_summary.csv"
summary.to_csv(path, index=False)
print(summary.to_string(index=False))
print(f"\nSaved -> {path}")
