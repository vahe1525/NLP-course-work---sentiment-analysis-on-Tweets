"""Central project configuration: paths, labels, dataset and model identifiers, seed."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]  # src/tweet_sentiment/config.py -> root

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
MODELS_DIR: Path = PROJECT_ROOT / "models"  # final trained classifier (small, committed)
FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"

DATASET_NAME: str = "cardiffnlp/tweet_eval"
DATASET_CONFIG: str = "sentiment"
DATASET_REVISION: str = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"  # Hub commit SHA

EMBEDDING_MODEL: str = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_MODEL_REVISION: str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"  # Hub commit SHA

ID2LABEL: dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}

RANDOM_SEED: int = 42
