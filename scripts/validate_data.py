"""Check the raw TweetEval sentiment splits against the expected numbers."""

from tweet_sentiment.data import load_split

EXPECTED_ROWS = {"train": 45615, "validation": 2000, "test": 12284}
EXPECTED_CLASSES = {  # negative, neutral, positive
    "train": [7093, 20673, 17849],
    "validation": [312, 869, 819],
    "test": [3972, 5937, 2375],
}
ESCAPED_UNICODE = r"\\u[0-9a-fA-F]{4}"  # a literal backslash, "u" and 4 hex digits

failures = 0


def check(name: str, ok: bool) -> None:
    """Print PASS/FAIL for one check and count failures."""
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        failures += 1


splits = {split: load_split(split) for split in EXPECTED_ROWS}

for split, df in splits.items():
    print(f"\n=== {split} ===")
    check(f"rows: {len(df)} (expected {EXPECTED_ROWS[split]})", len(df) == EXPECTED_ROWS[split])

    counts = [int((df["label"] == label).sum()) for label in (0, 1, 2)]
    check(f"class counts: {counts} (expected {EXPECTED_CLASSES[split]})", counts == EXPECTED_CLASSES[split])

    no_empty = df["text"].notna().all() and (df["text"].str.strip() != "").all()
    check("no empty texts", bool(no_empty))
    check("labels only 0/1/2", bool(df["label"].isin([0, 1, 2]).all()))

    escaped_pct = df["text"].str.contains(ESCAPED_UNICODE, regex=True).mean() * 100
    amp_pct = df["text"].str.contains("&amp;", regex=False).mean() * 100
    print(f"[INFO] rows with literal escaped unicode (e.g. \\u2019): {escaped_pct:.1f}%")
    print(f"[INFO] rows with '&amp;': {amp_pct:.1f}%")
    print(f"[INFO] duplicate texts: {df['text'].duplicated().sum()}")

overlap = set(splits["train"]["text"]) & set(splits["test"]["text"])
print(f"\n[INFO] exact text overlap train vs test: {len(overlap)}")

print("\nALL CHECKS PASSED" if failures == 0 else f"\n{failures} CHECK(S) FAILED")
