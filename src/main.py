"""End-to-end pipeline: load data, pick ideal functions, map test data,
persist everything to SQLite, and render a Bokeh visualization report.

Run with::

    python main.py

Expects ``data/train.csv``, ``data/ideal.csv``, and ``data/test.csv``
relative to the current working directory (adjust the constants below if
your layout differs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from data_loader import IdealFunctionLoader, TestDataLoader, TrainingDataLoader
from database import DatabaseManager, IdealFunctions, TestResult, TrainingData
from exceptions import IdealFunctionError
from mapper import TestDataMapper
from selector import IdealFunctionSelector
from visualizer import Visualizer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"

TRAIN_CSV = DATA_DIR / "train.csv"
IDEAL_CSV = DATA_DIR / "ideal.csv"
TEST_CSV = DATA_DIR / "test.csv"

DB_PATH = OUTPUT_DIR / "ideal_functions.db"
REPORT_PATH = OUTPUT_DIR / "visualization.html"


def run_pipeline() -> None:
    """Execute the full load -> select -> map -> persist -> visualize pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading CSV data ...")
    train_df = TrainingDataLoader(TRAIN_CSV).load()
    ideal_df = IdealFunctionLoader(IDEAL_CSV).load()
    test_df = TestDataLoader(TEST_CSV).load()

    print("Selecting the four best-fitting ideal functions (least squares) ...")
    selector = IdealFunctionSelector(train_df, ideal_df)
    selections = selector.select_best_functions()
    for sel in selections:
        print(
            f"  {sel.training_column} -> {sel.ideal_column} "
            f"(SSE={sel.sse:.2f}, max_dev={sel.max_deviation:.4f})"
        )

    print("Mapping test data onto the chosen ideal functions ...")
    mapper = TestDataMapper(ideal_df, selections)
    test_results = mapper.map_test_data(test_df)
    n_assigned = test_results["ideal_func"].notna().sum()
    print(f"  {n_assigned}/{len(test_results)} test points were assigned.")

    print(f"Writing everything to SQLite database at {DB_PATH} ...")
    if DB_PATH.exists():
        DB_PATH.unlink()  # start from a clean database on every run

    with DatabaseManager(DB_PATH) as db:
        db.create_tables()
        db.insert_dataframe(train_df, TrainingData)
        db.insert_dataframe(ideal_df, IdealFunctions)

        results_for_db = test_results.rename(
            columns={"ideal_func": "ideal_func", "delta_y": "delta_y"}
        )
        db.insert_dataframe(results_for_db, TestResult)

    print(f"Building visualization report at {REPORT_PATH} ...")
    Visualizer(REPORT_PATH).build_report(train_df, ideal_df, selections, test_results)

    print("Done.")


def main() -> int:
    """CLI entry point with top-level error handling."""
    try:
        run_pipeline()
    except IdealFunctionError as exc:
        print(f"Pipeline failed (domain error): {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"Pipeline failed (missing file): {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - top-level safety net
        print(f"Pipeline failed (unexpected error): {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
