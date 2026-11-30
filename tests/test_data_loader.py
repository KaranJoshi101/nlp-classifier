import pandas as pd
import pytest

from src.data_loader import load_train_data


def test_load_train_data_validates_required_columns(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame({"id": [1], "text": ["x"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_train_data(path)


def test_load_train_data_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Training data was not found"):
        load_train_data(tmp_path / "missing.csv")
