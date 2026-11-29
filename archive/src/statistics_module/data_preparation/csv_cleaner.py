"""Utilities for preparing generated CSV files for database imports."""

from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path


class CsvCleaner:
    """Clean CSV values while preserving columns that contain real decimals."""

    @staticmethod
    def clean_integer_columns(path: Path) -> int:
        """Rewrite whole-number floats as integers and return the cells changed.

        A column is converted only when every non-blank value is a whole number.
        For example, ``61000000.0`` becomes ``61000000`` for a PostgreSQL
        ``bigint`` import, while a mixed rating column such as ``7.61`` remains
        unchanged. Blank values stay blank.
        """
        with path.open(newline="", encoding="utf-8") as csv_file:
            rows = list(csv.reader(csv_file))

        if not rows:
            return 0

        header, data_rows = rows[0], rows[1:]
        integer_like = [True] * len(header)

        for row in data_rows:
            for index, cell in enumerate(row):
                value = cell.strip()
                if value and not CsvCleaner._is_whole_number(value):
                    integer_like[index] = False

        changed = 0
        for row in data_rows:
            for index, cell in enumerate(row):
                value = cell.strip()
                if not value or not integer_like[index]:
                    continue

                normalized_value = str(int(Decimal(value)))
                if normalized_value != cell:
                    row[index] = normalized_value
                    changed += 1

        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(header)
            writer.writerows(data_rows)

        return changed

    @staticmethod
    def _is_whole_number(value: str) -> bool:
        try:
            decimal_value = Decimal(value)
        except InvalidOperation:
            return False

        return decimal_value.is_finite() and decimal_value == decimal_value.to_integral_value()
