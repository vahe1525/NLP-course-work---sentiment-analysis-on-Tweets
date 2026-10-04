"""Loading the raw TweetEval sentiment splits."""

import pandas as pd

from tweet_sentiment.config import ID2LABEL, RAW_DATA_DIR


def load_split(split: str) -> pd.DataFrame:
    """Load a raw split as a DataFrame with columns text, label, label_name."""
    path = RAW_DATA_DIR / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: .venv/Scripts/python.exe scripts/download_data.py"
        )
    df = pd.read_parquet(path)
    df["label_name"] = df["label"].map(ID2LABEL)
    return df[["text", "label", "label_name"]]
