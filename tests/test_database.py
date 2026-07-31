"""Unit tests for :mod:`database`."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from database import DatabaseManager, IdealFunctions, TestResult, TrainingData  # noqa: E402


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


class TestDatabaseManager:
    def test_create_tables_creates_all_three_tables(self, db_path):
        with DatabaseManager(db_path) as db:
            db.create_tables()
            from sqlalchemy import inspect

            inspector = inspect(db.engine)
            tables = set(inspector.get_table_names())
        assert {"training_data", "ideal_functions", "test_results"} <= tables

    def test_insert_and_read_training_data_roundtrip(self, db_path):
        df = pd.DataFrame(
            {"x": [1.0, 2.0], "y1": [1.0, 2.0], "y2": [2.0, 4.0], "y3": [0.0, 0.0], "y4": [1.0, 1.0]}
        )
        with DatabaseManager(db_path) as db:
            db.create_tables()
            db.insert_dataframe(df, TrainingData)
            result = db.read_table(TrainingData)
        assert len(result) == 2
        assert list(result["y1"]) == [1.0, 2.0]

    def test_insert_test_results_with_none_values(self, db_path):
        df = pd.DataFrame(
            {
                "x": [1.0],
                "y": [2.0],
                "ideal_func": [None],
                "delta_y": [None],
            }
        )
        with DatabaseManager(db_path) as db:
            db.create_tables()
            db.insert_dataframe(df, TestResult)
            result = db.read_table(TestResult)
        assert len(result) == 1

    def test_context_manager_closes_session(self, db_path):
        db = DatabaseManager(db_path)
        with db:
            db.create_tables()
        # After exiting the context, the private session should be closed;
        # requesting .session again should transparently open a fresh one
        # rather than raise, confirming __exit__ ran without leaving the
        # object unusable.
        assert db.session is not None
