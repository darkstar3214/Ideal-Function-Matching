"""Unit tests for :mod:`data_loader`."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_loader import (  # noqa: E402
    CSVDataLoader,
    IdealFunctionLoader,
    TestDataLoader,
    TrainingDataLoader,
)
from exceptions import DataValidationError  # noqa: E402


@pytest.fixture
def tmp_csv(tmp_path):
    """Factory fixture: write a DataFrame to a temp CSV and return its path."""

    def _write(df: pd.DataFrame, name: str = "data.csv") -> Path:
        path = tmp_path / name
        df.to_csv(path, index=False)
        return path

    return _write


class TestCSVDataLoaderBase:
    """Tests for the shared base-class behaviour."""

    def test_missing_file_raises_file_not_found(self, tmp_path):
        loader = CSVDataLoader(tmp_path / "does_not_exist.csv")
        with pytest.raises(FileNotFoundError):
            loader.load()

    def test_empty_file_raises_data_validation_error(self, tmp_path):
        path = tmp_path / "empty.csv"
        path.write_text("")
        with pytest.raises(DataValidationError):
            CSVDataLoader(path).load()

    def test_missing_x_column_raises_data_validation_error(self, tmp_csv):
        path = tmp_csv(pd.DataFrame({"a": [1, 2], "b": [3, 4]}))
        with pytest.raises(DataValidationError):
            CSVDataLoader(path).load()

    def test_valid_file_is_sorted_by_x(self, tmp_csv):
        path = tmp_csv(pd.DataFrame({"x": [2, 1], "y": [20, 10]}))
        df = CSVDataLoader(path).load()
        assert list(df["x"]) == [1, 2]
        assert list(df["y"]) == [10, 20]


class TestTrainingDataLoader:
    def test_accepts_four_y_columns(self, tmp_csv):
        df_in = pd.DataFrame(
            {"x": [1, 2], "y1": [1, 2], "y2": [1, 2], "y3": [1, 2], "y4": [1, 2]}
        )
        path = tmp_csv(df_in)
        df = TrainingDataLoader(path).load()
        assert len(df) == 2

    def test_rejects_wrong_number_of_y_columns(self, tmp_csv):
        path = tmp_csv(pd.DataFrame({"x": [1, 2], "y1": [1, 2]}))
        with pytest.raises(DataValidationError):
            TrainingDataLoader(path).load()


class TestIdealFunctionLoader:
    def test_rejects_wrong_number_of_y_columns(self, tmp_csv):
        path = tmp_csv(pd.DataFrame({"x": [1, 2], "y1": [1, 2]}))
        with pytest.raises(DataValidationError):
            IdealFunctionLoader(path).load()

    def test_accepts_fifty_y_columns(self, tmp_csv):
        data = {"x": [1, 2, 3]}
        for i in range(1, 51):
            data[f"y{i}"] = [1, 2, 3]
        path = tmp_csv(pd.DataFrame(data))
        df = IdealFunctionLoader(path).load()
        assert len(df.columns) == 51


class TestTestDataLoader:
    def test_accepts_single_y_column(self, tmp_csv):
        path = tmp_csv(pd.DataFrame({"x": [1, 2], "y": [1, 2]}))
        df = TestDataLoader(path).load()
        assert list(df.columns) == ["x", "y"]

    def test_rejects_multiple_y_columns(self, tmp_csv):
        path = tmp_csv(pd.DataFrame({"x": [1, 2], "y": [1, 2], "y2": [1, 2]}))
        with pytest.raises(DataValidationError):
            TestDataLoader(path).load()
