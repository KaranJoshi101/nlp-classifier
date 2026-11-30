"""Run the first-stage EDA against manually downloaded Kaggle files."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import DatasetPaths, load_dataset
from src.eda import class_summary, save_eda_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("nlp-getting-started"),
        help="Directory containing train.csv, test.csv, and sample_submission.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Directory for generated EDA figures.",
    )
    args = parser.parse_args()

    train, test, sample = load_dataset(DatasetPaths.from_directory(args.data_dir))
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    print(f"Sample submission shape: {sample.shape}")
    print("\nMissing values in train:")
    print(train.isna().sum())
    print("\nDuplicate rows in train:", train.duplicated().sum())
    print("\nTarget summary:")
    print(class_summary(train))
    print("\nSaved figures:")
    for path in save_eda_figures(train, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
