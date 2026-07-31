"""Custom exception hierarchy for the ideal-function matching package.

Defining a dedicated exception hierarchy (rather than raising bare
``Exception`` / ``ValueError`` everywhere) lets calling code distinguish
between *expected* domain problems (bad CSV shape, no ideal function found,
...) and genuine programming errors, while still allowing a single
``except IdealFunctionError`` to catch every domain-specific failure.
"""

from __future__ import annotations


class IdealFunctionError(Exception):
    """Base class for all custom errors raised by this package.

    Every other exception in this module inherits from this class, so
    application code that wants to catch "anything that went wrong in
    *our* code" (as opposed to unrelated standard-library errors) can do::

        try:
            ...
        except IdealFunctionError as exc:
            log.error(exc)
    """


class DataValidationError(IdealFunctionError):
    """Raised when a loaded dataset does not have the expected shape.

    Examples of triggers: a required ``x`` column is missing, a CSV file
    is empty, or the number of ``y`` columns does not match what the
    caller expected (e.g. 4 for training data, 50 for ideal functions).
    """


class ColumnMismatchError(DataValidationError):
    """Raised when two datasets that are supposed to be aligned on ``x``
    do not actually share the same ``x`` grid (different length or
    different values), which would make a point-wise comparison invalid.
    """


class NoIdealFunctionSelectedError(IdealFunctionError):
    """Raised when the least-squares selection step cannot determine a
    best-fitting ideal function for a given training column (for example
    because the ideal-function table is empty).
    """


class MappingError(IdealFunctionError):
    """Raised when a test data point cannot be processed during the
    mapping stage due to a data problem (e.g. an x value that does not
    exist in the ideal-function table at all).

    Note: a test point that simply does *not* satisfy the deviation
    criterion is **not** an error - it is a valid, expected outcome
    (the point is recorded as "unassigned"). This exception is reserved
    for actual data problems.
    """


class DatabaseOperationError(IdealFunctionError):
    """Raised when a database operation (create/insert/query) fails in a
    way that is specific to this application, wrapping the lower-level
    SQLAlchemy exception with more context.
    """
