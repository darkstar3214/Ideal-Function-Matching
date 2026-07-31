# Ideal Function Matching

Selects the four best-fitting "ideal" functions (out of fifty candidates)
for a set of training datasets using least squares, maps test data onto
those four functions under a deviation criterion, persists everything to
a SQLite database via SQLAlchemy, and produces an interactive Bokeh
visualization.

## Project layout

```
project/
├── data/
│   ├── train.csv     # x, y1..y4  (4 training functions)
│   ├── ideal.csv     # x, y1..y50 (50 candidate ideal functions)
│   └── test.csv      # x, y       (test data points)
├── src/
│   ├── exceptions.py   # custom exception hierarchy
│   ├── data_loader.py  # CSVDataLoader base class + 3 subclasses (inheritance)
│   ├── database.py     # SQLAlchemy ORM models + DatabaseManager
│   ├── selector.py     # least-squares ideal-function selection
│   ├── mapper.py        # test-data -> ideal-function mapping
│   ├── visualizer.py    # Bokeh report generation
│   └── main.py          # pipeline entry point
├── tests/                # pytest unit tests for every module
├── output/               # generated: ideal_functions.db, visualization.html
├── requirements.txt
└── pytest.ini
```

## How it works

1. **Load** (`data_loader.py`): `TrainingDataLoader`, `IdealFunctionLoader`,
   and `TestDataLoader` all inherit from `CSVDataLoader`, which handles
   file reading and generic validation; each subclass overrides
   `_validate()` to check its expected column shape (4 / 50 / 1 y-columns).

2. **Select** (`selector.py`): `IdealFunctionSelector` compares each of the
   4 training y-columns against all 50 ideal-function y-columns and picks
   the one that **minimizes the sum of squared deviations** (least
   squares). It also records the **maximum absolute deviation** observed
   for that best match - this becomes the tolerance basis for step 3.

3. **Map** (`mapper.py`): `TestDataMapper` walks through every test point
   and checks, for each of the 4 chosen ideal functions, whether

   ```
   |y_test - y_ideal(x)| <= max_deviation_from_training * sqrt(2)
   ```

   If one or more functions qualify, the point is assigned to the
   qualifying function with the smallest deviation; otherwise it is
   recorded as unassigned (`ideal_func = NULL`).

4. **Persist** (`database.py`): `DatabaseManager` (a context manager)
   creates three tables via SQLAlchemy's declarative ORM:
   - `training_data` (x, y1..y4)
   - `ideal_functions` (x, y1..y50, generated dynamically with `type()`)
   - `test_results` (X (test func), Y (test func), No. of ideal func, Delta Y (test func))

5. **Visualize** (`visualizer.py`): Builds a single HTML report (Bokeh)
   with one panel per chosen ideal function (training points, ideal curve,
   tolerance band), a combined panel showing every test point colour-coded
   by assignment, and a deviation bar chart.

## Running the pipeline

```bash
pip install -r requirements.txt
cd src
python main.py
```

Outputs are written to `../output/ideal_functions.db` and
`../output/visualization.html`.

## Running the tests

```bash
pip install -r requirements.txt
python -m pytest
```

## Error handling

- Standard exceptions (`FileNotFoundError`, etc.) are used where they are
  the natural fit.
- Domain-specific problems raise a custom hierarchy rooted at
  `IdealFunctionError` (see `exceptions.py`): `DataValidationError`,
  `ColumnMismatchError`, `NoIdealFunctionSelectedError`, `MappingError`,
  `DatabaseOperationError`.
- `main.py` catches these at the top level and reports a clean error
  message with a non-zero exit code instead of an unhandled traceback.
