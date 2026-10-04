"""Download TweetEval sentiment and save each split to data/raw/<split>.parquet as received."""

from datasets import load_dataset

from tweet_sentiment.config import DATASET_CONFIG, DATASET_NAME, DATASET_REVISION, RAW_DATA_DIR

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, revision=DATASET_REVISION)

for split in ["train", "validation", "test"]:
    path = RAW_DATA_DIR / f"{split}.parquet"
    if path.exists():
        print(f"{path.name} already exists, skipping")
        continue
    dataset[split].to_pandas().to_parquet(path, index=False)
    print(f"Saved {split}: {len(dataset[split])} rows -> {path}")
