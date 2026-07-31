"""SQLite persistence layer built on SQLAlchemy.

Defines the three required tables:

* ``training_data``    - x, y1..y4               (Table 1 of the assignment)
* ``ideal_functions``  - x, y1..y50               (Table 2 of the assignment)
* ``test_results``     - x, y, ideal_func, delta_y (Table 3 of the assignment)

``DatabaseManager`` wraps the SQLAlchemy engine/session and is used as a
context manager so the underlying connection is always closed cleanly,
even if an exception is raised while working with the database.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Type

import pandas as pd
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Session

from exceptions import DatabaseOperationError


class Base(DeclarativeBase):
    """Declarative base class shared by all ORM models in this module."""


class TrainingData(Base):
    """ORM model for Table 1: the four training datasets (x, y1..y4)."""

    __tablename__ = "training_data"

    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float, nullable=False)
    y1 = Column(Float)
    y2 = Column(Float)
    y3 = Column(Float)
    y4 = Column(Float)


def _build_ideal_functions_model() -> Type[Base]:
    """Dynamically build the ``IdealFunctions`` ORM model.

    The ideal-function table has 50 y-columns (y1..y50). Writing all 50
    ``Column(Float)`` attributes out by hand would be repetitive and easy
    to get wrong, so the class is generated programmatically with
    :func:`type`, which is exactly what the ``class`` statement does under
    the hood. The result is a normal SQLAlchemy declarative model.
    """
    attrs = {
        "__tablename__": "ideal_functions",
        "id": Column(Integer, primary_key=True, autoincrement=True),
        "x": Column(Float, nullable=False),
    }
    for i in range(1, 51):
        attrs[f"y{i}"] = Column(Float)
    return type("IdealFunctions", (Base,), attrs)


IdealFunctions = _build_ideal_functions_model()


class TestResult(Base):
    """ORM model for Table 3: mapped test results.

    Columns follow the assignment's Table 3 specification: the original
    x/y of the test point, the name of the ideal function it was mapped
    to (``NULL`` if no function qualified), and the resulting deviation.
    """

    __tablename__ = "test_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column("X (test func)", Float, nullable=False)
    y = Column("Y (test func)", Float, nullable=False)
    ideal_func = Column("No. of ideal func", String, nullable=True)
    delta_y = Column("Delta Y (test func)", Float, nullable=True)


class DatabaseManager:
    """Owns the SQLAlchemy engine/session and provides simple CRUD helpers.

    Used as a context manager::

        with DatabaseManager("sqlite:///ideal_functions.db") as db:
            db.create_tables()
            db.insert_dataframe(df, TrainingData)
    """

    def __init__(self, db_path: str | Path = "ideal_functions.db") -> None:
        self.db_url = f"sqlite:///{Path(db_path)}"
        self.engine = create_engine(self.db_url)
        self._session: Optional[Session] = None

    def __enter__(self) -> "DatabaseManager":
        self._session = Session(self.engine)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._session is not None:
            self._session.close()

    @property
    def session(self) -> Session:
        """Return the active session, opening one if used outside ``with``."""
        if self._session is None:
            self._session = Session(self.engine)
        return self._session

    def create_tables(self) -> None:
        """Create all tables defined on :class:`Base` if they don't exist."""
        try:
            Base.metadata.create_all(self.engine)
        except Exception as exc:  # noqa: BLE001 - wrap any backend error
            raise DatabaseOperationError(f"Failed to create tables: {exc}") from exc

    def insert_dataframe(self, df: pd.DataFrame, model) -> None:
        """Bulk-insert a DataFrame's rows into the table for ``model``.

        Parameters
        ----------
        df:
            Data to insert. Column names must match attribute names of the
            ORM model (e.g. ``x``, ``y1``, ...) - NOT necessarily the SQL
            column names, since some models remap those (see
            :class:`TestResult`).
        model:
            The SQLAlchemy declarative model class to insert rows into.
        """
        try:
            records = df.to_dict(orient="records")
            self.session.bulk_insert_mappings(model, records)
            self.session.commit()
        except Exception as exc:  # noqa: BLE001
            self.session.rollback()
            raise DatabaseOperationError(
                f"Failed to insert data into '{model.__tablename__}': {exc}"
            ) from exc

    def read_table(self, model) -> pd.DataFrame:
        """Read an entire table back into a DataFrame using pandas+engine."""
        try:
            return pd.read_sql_table(model.__tablename__, self.engine)
        except Exception as exc:  # noqa: BLE001
            raise DatabaseOperationError(
                f"Failed to read table '{model.__tablename__}': {exc}"
            ) from exc
