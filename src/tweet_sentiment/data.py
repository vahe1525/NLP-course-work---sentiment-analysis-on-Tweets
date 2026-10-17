"""Loading the raw and processed TweetEval sentiment splits."""

import pandas as pd

from tweet_sentiment.config import ID2LABEL, PROCESSED_DATA_DIR, RAW_DATA_DIR


def load_split(split: str, processed: bool = False) -> pd.DataFrame:
    """Load a raw (default) or processed split with columns text, label, label_name."""
    folder = PROCESSED_DATA_DIR if processed else RAW_DATA_DIR
    script = "preprocess_data.py" if processed else "download_data.py"
    path = folder / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: .venv/Scripts/python.exe scripts/{script}"
        )
    df = pd.read_parquet(path)
    df["label_name"] = df["label"].map(ID2LABEL)
    return df[["text", "label", "label_name"]]
