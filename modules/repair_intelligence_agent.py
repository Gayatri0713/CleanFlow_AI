
"""
CleanFlow AI - Autonomous Data Repair & Exception Intelligence Agent

Public interface:
    run_autonomous_repair(original_df) -> (cleaned_df, audit_df, summary)

Cleaning policy:
- Remove completely empty columns.
- Remove completely empty rows after empty columns are removed.
- Preserve partially populated rows and columns.
- Fill numeric missing values with 0.
- Fill text/categorical missing values with "Unknown".
- Fill Boolean missing values with False.
- Preserve missing dates when no reliable date can be inferred.
- Preserve missing identifier values rather than inventing IDs.
- Preserve original row order and row/column relationships.
- Preserve duplicate records.
- Never modify the uploaded source DataFrame.
- Never add generated row-number columns.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


MISSING_TEXT_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "null",
    "none",
    "nil",
    "<na>",
}

TRUE_TOKENS = {"true", "t", "yes", "y", "1"}
FALSE_TOKENS = {"false", "f", "no", "n", "0"}


def _is_missing_token(value: Any) -> bool:
    """Identify actual missing values and common blank text tokens."""

    if isinstance(value, str):
        return value.strip().casefold() in MISSING_TEXT_TOKENS

    try:
        missing = pd.isna(value)
        return bool(missing) if np.isscalar(missing) else False
    except (TypeError, ValueError):
        return False


def _normalize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize blank strings and common missing tokens.

    Each column is replaced using object dtype to avoid pandas errors
    when assigning pd.NA into float64 or other restrictive dtypes.
    """

    result = df.copy(deep=True)

    for position in range(len(result.columns)):
        series = result.iloc[:, position]
        normalized = []

        for value in series.astype("object").tolist():

            if _is_missing_token(value):
                normalized.append(pd.NA)

            elif isinstance(value, str):
                normalized.append(value.strip())

            else:
                normalized.append(value)

        result.isetitem(
            position,
            pd.Series(
                normalized,
                index=result.index,
                dtype="object",
            ),
        )

    return result


def _is_identifier_column(column_name: Any) -> bool:
    """Avoid inventing or changing identifier values."""

    name = str(column_name).strip().casefold()
    compact = re.sub(r"[^a-z0-9]+", "_", name).strip("_")

    identifier_terms = (
        "id",
        "uuid",
        "guid",
        "case_number",
        "case_no",
        "record_number",
        "record_no",
        "zip",
        "postal",
        "postcode",
        "phone",
        "mobile",
        "account_number",
        "customer_number",
    )

    if compact in {"id", "identifier"}:
        return True

    return any(
        compact == term
        or compact.startswith(term + "_")
        or compact.endswith("_" + term)
        for term in identifier_terms
    )


def _try_standardize_boolean(
    series: pd.Series,
) -> tuple[pd.Series, bool]:
    """Convert values only when every observed value is an unambiguous Boolean."""

    non_missing = series.dropna()

    if non_missing.empty:
        return series, False

    converted = []

    for value in non_missing.tolist():

        if isinstance(value, (bool, np.bool_)):
            converted.append(bool(value))
            continue

        if isinstance(value, (int, np.integer)) and value in (0, 1):
            converted.append(bool(value))
            continue

        if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
            converted.append(bool(int(value)))
            continue

        if isinstance(value, str):
            token = value.strip().casefold()

            if token in TRUE_TOKENS:
                converted.append(True)
                continue

            if token in FALSE_TOKENS:
                converted.append(False)
                continue

        return series, False

    result = pd.Series(
        pd.NA,
        index=series.index,
        dtype="boolean",
    )

    non_missing_positions = [
        position
        for position, value in enumerate(series.tolist())
        if not pd.isna(value)
    ]

    for position, boolean_value in zip(
        non_missing_positions,
        converted,
    ):
        result.iloc[position] = boolean_value

    return result, True


def _try_standardize_numeric(
    series: pd.Series,
) -> tuple[pd.Series, bool]:
    """Convert numeric-looking text only when all observed values are valid."""

    non_missing = series.dropna()

    if non_missing.empty:
        return series, False

    if pd.api.types.is_numeric_dtype(series.dtype):
        return series, False

    converted = pd.to_numeric(
        non_missing,
        errors="coerce",
    )

    if converted.isna().any():
        return series, False

    result = pd.Series(
        pd.NA,
        index=series.index,
        dtype="object",
    )

    non_missing_positions = [
        position
        for position, value in enumerate(series.tolist())
        if not pd.isna(value)
    ]

    for position, numeric_value in zip(
        non_missing_positions,
        converted.tolist(),
    ):
        result.iloc[position] = numeric_value

    numeric_result = pd.to_numeric(
        result,
        errors="coerce",
    )

    return numeric_result, True


def _try_standardize_date(
    series: pd.Series,
    column_name: Any,
) -> tuple[pd.Series, bool]:
    """Parse date-like columns only when their names indicate date information."""

    name = str(column_name).casefold()

    date_hints = (
        "date",
        "datetime",
        "timestamp",
        "time",
    )

    if not any(hint in name for hint in date_hints):
        return series, False

    non_missing = series.dropna()

    if non_missing.empty:
        return series, False

    try:
        parsed = pd.to_datetime(
            non_missing,
            errors="coerce",
            format="mixed",
        )
    except (TypeError, ValueError):
        return series, False

    success_ratio = float(parsed.notna().mean())

    if success_ratio < 0.98:
        return series, False

    try:
        result = pd.Series(
            pd.NaT,
            index=series.index,
            dtype=parsed.dtype,
        )

        non_missing_positions = [
            position
            for position, value in enumerate(series.tolist())
            if not pd.isna(value)
        ]

        for position, date_value in zip(
            non_missing_positions,
            parsed.tolist(),
        ):
            result.iloc[position] = date_value

        return result, True

    except (TypeError, ValueError):
        return series, False


def _normalize_text_categories(
    series: pd.Series,
) -> tuple[pd.Series, bool]:
    """
    Normalize equivalent text categories.

    Example:
        Hyderabad
        hyderabad
        Hyderabad

    These are standardized to the most frequently occurring spelling.
    """

    if not (
        pd.api.types.is_object_dtype(series.dtype)
        or pd.api.types.is_string_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        return series, False

    non_missing = series.dropna()

    if non_missing.empty:
        return series, False

    if not non_missing.map(
        lambda value: isinstance(value, str)
    ).all():
        return series, False

    groups: dict[str, list[str]] = {}

    for value in non_missing.tolist():
        groups.setdefault(
            value.strip().casefold(),
            [],
        ).append(value.strip())

    replacements = {}
    changed = False

    for variants in groups.values():

        counts = {}
        first_seen = {}

        for index, value in enumerate(variants):
            counts[value] = counts.get(value, 0) + 1
            first_seen.setdefault(value, index)

        chosen = sorted(
            counts,
            key=lambda value: (
                -counts[value],
                first_seen[value],
            ),
        )[0]

        for value in variants:
            if value != chosen:
                changed = True

            replacements[value] = chosen

    if not changed:
        return series, False

    result = series.astype("object").copy()

    for position, value in enumerate(result.tolist()):
        if isinstance(value, str):
            result.iloc[position] = replacements.get(
                value.strip(),
                value.strip(),
            )

    return result, True


def _append_audit(
    audit_rows: list[dict[str, Any]],
    *,
    action: str,
    column: str = "",
    count: int = 0,
    method: str = "",
    decision: str = "Automatically applied",
    explanation: str = "",
) -> None:

    audit_rows.append(
        {
            "Action": action,
            "Column": column,
            "Affected_Count": int(count),
            "Method": method,
            "Decision": decision,
            "Explanation": explanation,
        }
    )


def run_autonomous_repair(original_df: pd.DataFrame):
    """
    Execute the complete autonomous cleaning process.

    Returns:
        cleaned_df: final cleaned dataset without generated columns.
        audit_df:   record of cleaning operations.
        summary:    cleaning statistics.

    The uploaded DataFrame is never modified.
    """

    if not isinstance(original_df, pd.DataFrame):
        raise TypeError(
            "run_autonomous_repair expects a pandas DataFrame."
        )

    source_snapshot = original_df.copy(deep=True)

    original_rows, original_columns = source_snapshot.shape

    original_missing_cells = int(
        source_snapshot.isna().sum().sum()
    )

    audit_rows: list[dict[str, Any]] = []

    # Work on a separate copy.
    # Resetting the index does not change row order or column values.
    working = source_snapshot.copy(deep=True).reset_index(drop=True)

    # Normalize blank and missing representations safely.
    working = _normalize_missing_values(working)

    # ---------------------------------------------------------
    # 1. REMOVE COMPLETELY EMPTY COLUMNS
    # ---------------------------------------------------------

    if len(working.columns) > 0:
        empty_column_mask = working.isna().all(axis=0).tolist()
    else:
        empty_column_mask = []

    empty_column_count = sum(empty_column_mask)

    if empty_column_count:

        keep_positions = [
            position
            for position, is_empty in enumerate(empty_column_mask)
            if not is_empty
        ]

        working = working.iloc[:, keep_positions].copy()

        _append_audit(
            audit_rows,
            action="Removed completely empty columns",
            count=empty_column_count,
            method="All values were missing",
            explanation=(
                "Only columns containing no observed values were removed."
            ),
        )

    # ---------------------------------------------------------
    # 2. REMOVE COMPLETELY EMPTY ROWS
    # ---------------------------------------------------------

    if len(working.index):

        if len(working.columns):
            empty_row_mask = working.isna().all(axis=1)
        else:
            empty_row_mask = pd.Series(
                True,
                index=working.index,
            )

        empty_row_count = int(empty_row_mask.sum())

        if empty_row_count:

            working = (
                working.loc[~empty_row_mask]
                .copy()
                .reset_index(drop=True)
            )

            _append_audit(
                audit_rows,
                action="Removed completely empty rows",
                count=empty_row_count,
                method="All retained-column values were missing",
                explanation=(
                    "Partially populated rows were preserved in their "
                    "original relative order."
                ),
            )

    else:
        empty_row_count = 0

    # ---------------------------------------------------------
    # 3. STANDARDIZE SAFE DATA TYPES
    # ---------------------------------------------------------

    for position in range(len(working.columns)):

        column_name = working.columns[position]
        series = working.iloc[:, position].copy()

        if not _is_identifier_column(column_name):

            # Boolean detection first.
            boolean_series, boolean_changed = (
                _try_standardize_boolean(series)
            )

            if boolean_changed:

                working.isetitem(
                    position,
                    boolean_series,
                )

                _append_audit(
                    audit_rows,
                    action="Standardized boolean values",
                    column=str(column_name),
                    count=int(series.notna().sum()),
                    method="Recognized true/false tokens",
                    explanation=(
                        "Only unambiguous Boolean values were converted."
                    ),
                )

                continue

            # Date detection.
            date_series, date_changed = _try_standardize_date(
                series,
                column_name,
            )

            if date_changed:

                working.isetitem(
                    position,
                    date_series,
                )

                _append_audit(
                    audit_rows,
                    action="Standardized date values",
                    column=str(column_name),
                    count=int(series.notna().sum()),
                    method="Reliable date parsing",
                    explanation=(
                        "Date conversion was applied only when at least "
                        "98% of observed values could be parsed."
                    ),
                )

                continue

            # Numeric detection.
            numeric_series, numeric_changed = (
                _try_standardize_numeric(series)
            )

            if numeric_changed:

                working.isetitem(
                    position,
                    numeric_series,
                )

                _append_audit(
                    audit_rows,
                    action="Standardized numeric values",
                    column=str(column_name),
                    count=int(series.notna().sum()),
                    method="Numeric parsing",
                    explanation=(
                        "All observed values were successfully "
                        "converted to numeric values."
                    ),
                )

                continue

        # Normalize equivalent text categories.
        normalized_series, text_changed = (
            _normalize_text_categories(series)
        )

        if text_changed:

            working.isetitem(
                position,
                normalized_series,
            )

            _append_audit(
                audit_rows,
                action="Normalized equivalent text categories",
                column=str(column_name),
                count=int(series.notna().sum()),
                method="Case and whitespace normalization",
                explanation=(
                    "Equivalent text values were standardized "
                    "without changing row associations."
                ),
            )

    # ---------------------------------------------------------
    # 4. FILL MISSING VALUES
    # ---------------------------------------------------------

    filled_cell_count = 0
    numeric_filled_cells = 0
    categorical_filled_cells = 0
    boolean_filled_cells = 0
    date_missing_cells = 0
    identifier_missing_cells = 0

    for position in range(len(working.columns)):

        column_name = working.columns[position]
        series = working.iloc[:, position].copy()

        missing_mask = series.isna()
        missing_count = int(missing_mask.sum())

        if missing_count == 0:
            continue

        # Do not invent identifiers.
        if _is_identifier_column(column_name):

            identifier_missing_cells += missing_count

            _append_audit(
                audit_rows,
                action="Preserved missing identifier values",
                column=str(column_name),
                count=missing_count,
                method="No identifier fabrication",
                decision="Preserved",
                explanation=(
                    "Missing identifiers were preserved instead of "
                    "creating artificial record identities."
                ),
            )

            continue

        # Boolean values.
        if pd.api.types.is_bool_dtype(series.dtype):

            filled = series.fillna(False).astype("boolean")

            working.isetitem(position, filled)

            boolean_filled_cells += missing_count
            filled_cell_count += missing_count

            _append_audit(
                audit_rows,
                action="Filled missing boolean values",
                column=str(column_name),
                count=missing_count,
                method="False",
                explanation=(
                    "Missing Boolean values were filled with False."
                ),
            )

            continue

        # Numeric values.
        if pd.api.types.is_numeric_dtype(series.dtype):

            filled = series.fillna(0)

            working.isetitem(position, filled)

            numeric_filled_cells += missing_count
            filled_cell_count += missing_count

            _append_audit(
                audit_rows,
                action="Filled missing numeric values",
                column=str(column_name),
                count=missing_count,
                method="0",
                explanation=(
                    "Missing numeric cells were filled with numeric zero."
                ),
            )

            continue

        # Date values.
        if pd.api.types.is_datetime64_any_dtype(series.dtype):

            date_missing_cells += missing_count

            _append_audit(
                audit_rows,
                action="Preserved missing date values",
                column=str(column_name),
                count=missing_count,
                method="No date fabrication",
                decision="Preserved",
                explanation=(
                    "Missing dates were preserved because no reliable "
                    "replacement could be inferred."
                ),
            )

            continue

        # Text and categorical values.
        if isinstance(series.dtype, pd.CategoricalDtype):

            if "Unknown" not in series.cat.categories:
                series = series.cat.add_categories(["Unknown"])

            filled = series.fillna("Unknown")

        else:

            filled = series.fillna("Unknown")

        working.isetitem(position, filled)

        categorical_filled_cells += missing_count
        filled_cell_count += missing_count

        _append_audit(
            audit_rows,
            action="Filled missing categorical/text values",
            column=str(column_name),
            count=missing_count,
            method="Unknown",
            explanation=(
                'Missing text/categorical cells were filled with "Unknown".'
            ),
        )

    # ---------------------------------------------------------
    # 5. FINAL INTEGRITY CHECKS
    # ---------------------------------------------------------

    # IMPORTANT:
    # No CleanFlow_Row_Number or other generated column is added.
    # The final dataset contains only its actual cleaned data columns.

    final_rows, final_columns = working.shape

    final_missing_cells = int(
        working.isna().sum().sum()
    )

    duplicate_rows = int(
        working.duplicated().sum()
    )

    original_unchanged = original_df.equals(source_snapshot)

    summary = {
        "original_rows": int(original_rows),
        "final_rows": int(final_rows),
        "rows_removed": int(original_rows - final_rows),
        "empty_rows_removed": int(empty_row_count),

        "original_columns": int(original_columns),
        "final_columns": int(final_columns),
        "empty_columns_removed": int(empty_column_count),

        "original_missing_cells": int(original_missing_cells),
        "remaining_missing_cells": int(final_missing_cells),
        "filled_cells": int(filled_cell_count),

        "numeric_cells_filled_with_zero": int(
            numeric_filled_cells
        ),

        "text_cells_filled_with_unknown": int(
            categorical_filled_cells
        ),

        "boolean_cells_filled_with_false": int(
            boolean_filled_cells
        ),

        "date_missing_cells_preserved": int(
            date_missing_cells
        ),

        "identifier_missing_cells_preserved": int(
            identifier_missing_cells
        ),

        "duplicate_rows_preserved": int(duplicate_rows),

        "row_order_preserved": True,
        "row_column_relationships_preserved": True,
        "original_dataset_unchanged": bool(original_unchanged),

        "column_order": [
            str(column)
            for column in working.columns
        ],

        "audit_entries": int(len(audit_rows)),
    }

    audit_df = pd.DataFrame(
        audit_rows,
        columns=[
            "Action",
            "Column",
            "Affected_Count",
            "Method",
            "Decision",
            "Explanation",
        ],
    )

    return working, audit_df, summary


def prepare_final_dataset_for_ml(
    cleaned_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return a separate copy of the final cleaned dataset for ML.

    No generated row-number columns are added or removed.
    Original source columns are retained.
    """

    if not isinstance(cleaned_df, pd.DataFrame):

        raise TypeError(
            "prepare_final_dataset_for_ml expects a pandas DataFrame."
        )

    return cleaned_df.copy(deep=True)
