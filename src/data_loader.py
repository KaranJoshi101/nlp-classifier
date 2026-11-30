"""Dataset loading and validation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TRAIN_COLUMNS = {"id", "keyword", "location", "text", "target"}
TEST_COLUMNS = {"id", "keyword", "location", "text"}


@dataclass(frozen=True)
class DatasetPaths:
    """Locations of the three files distributed by the Kaggle competition."""

    train: Path
    test: Path
    sample_submission: Path

    @classmethod
    def from_directory(cls, directory: str | Path) -> "DatasetPaths":
        root = Path(directory)
        return cls(
            train=root / "train.csv",
            test=root / "test.csv",
            sample_submission=root / "sample_submission.csv",
        )


def _read_csv(path: Path, description: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"{description} was not found at '{path}'. "
            "Download the Kaggle files and place them in the data directory."
        )
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read {description} at '{path}': {exc}") from exc


def _validate_columns(
    frame: pd.DataFrame, required: set[str], description: str
) -> None:
    missing = required.difference(frame.columns)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"{description} is missing required columns: {names}")


def load_train_data(path: str | Path) -> pd.DataFrame:
    """Load and validate the labeled training data."""

    frame = _read_csv(Path(path), "Training data")
    _validate_columns(frame, TRAIN_COLUMNS, "Training data")
    return frame


def load_test_data(path: str | Path) -> pd.DataFrame:
    """Load and validate the unlabeled competition test data."""

    frame = _read_csv(Path(path), "Test data")
    _validate_columns(frame, TEST_COLUMNS, "Test data")
    return frame


def load_sample_submission(path: str | Path) -> pd.DataFrame:
    """Load and validate the expected Kaggle submission format."""

    frame = _read_csv(Path(path), "Sample submission")
    _validate_columns(frame, {"id", "target"}, "Sample submission")
    return frame


def load_dataset(paths: DatasetPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all competition files in a consistent order."""

    return (
        load_train_data(paths.train),
        load_test_data(paths.test),
        load_sample_submission(paths.sample_submission),
    )
