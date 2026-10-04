"""Central project configuration: paths, labels, dataset identifiers, seed."""

from pathlib import Path

_ROOT_MARKER = "pyproject.toml"


def find_project_root(start: Path | None = None) -> Path:
    """Return the first directory at or above `start` that contains pyproject.toml.

    Defaults to the location of this file, so the result does not depend on the
    current working directory.
    """
    start = (start or Path(__file__)).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / _ROOT_MARKER).is_file():
            return candidate
    raise RuntimeError(
        f"Project root not found above {start}. "
        "Install the package in editable mode: `pip install -e .`"
    )


PROJECT_ROOT: Path = find_project_root()

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
MODELS_DIR: Path = RESULTS_DIR / "models"  # model files; ignored by git
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

DATASET_NAME: str = "cardiffnlp/tweet_eval"
DATASET_CONFIG: str = "sentiment"
DATASET_REVISION: str = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"  # Hub commit SHA

ID2LABEL: dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID: dict[str, int] = {label: idx for idx, label in ID2LABEL.items()}
NUM_LABELS: int = len(ID2LABEL)

RANDOM_SEED: int = 42


def ensure_dirs() -> None:
    """Create all data/output directories if they are missing (idempotent)."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        RESULTS_DIR,
        MODELS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
