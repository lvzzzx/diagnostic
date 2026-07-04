"""Cross-sectional panel walk-forward splitter.

This splitter is for multi-entity panels keyed by a date/session column, such
as daily stock cross-sections. It splits unique dates first, then expands those
date splits back to row indices so a single date is never split across folds.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl

from ml4t.diagnostic.splitters.base import BaseSplitter

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class CrossSectionalWalkForwardFold:
    """One train/validation/test split for a date-keyed panel."""

    fold: int
    train_idx: NDArray[np.intp]
    valid_idx: NDArray[np.intp]
    test_idx: NDArray[np.intp]
    train_start: Any
    train_end: Any
    valid_start: Any
    valid_end: Any
    test_start: Any
    test_end: Any


class CrossSectionalWalkForwardCV(BaseSplitter):
    """Walk-forward cross-validator for date-keyed cross-sectional panels.

    Parameters are interpreted in unique-date/session units, not row units.
    Each split keeps all rows for a date together and returns integer row
    positions compatible with pandas, Polars, NumPy, and sklearn-style loops.

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds to generate.
    date_col : str, default="date"
        Column containing the panel date/session key.
    entity_col : str or None, default="symbol"
        Optional entity column used for validation and fold summaries. It does
        not isolate entities across folds; the same entity may appear in train
        and test on different dates, which is expected for cross-sectional
        ranking workflows.
    test_size : int, float, or None, optional
        Test window size in unique dates. If float, interpreted as a proportion
        of unique dates. If None, uses ``n_dates // (n_splits + 1)``.
    train_size : int, float, or None, optional
        Rolling train window size in unique dates. If None, uses all available
        history before the test window.
    gap : int, default=0
        Date/session gap between train and test windows.
    label_horizon : int, default=0
        Forward-looking label horizon in date/session units. Training dates
        whose labels could overlap the test window are purged.
    expanding : bool, default=True
        If True, training starts at the first available date. If False, use a
        rolling train window controlled by ``train_size`` when provided.
    consecutive : bool, default=False
        If True, test windows are back-to-back. If False, test windows are spread
        across the available date range.
    """

    def __init__(
        self,
        *,
        n_splits: int = 5,
        date_col: str = "date",
        entity_col: str | None = "symbol",
        test_size: int | float | None = None,
        train_size: int | float | None = None,
        gap: int = 0,
        label_horizon: int = 0,
        embargo_size: int | None = None,
        expanding: bool = True,
        consecutive: bool = False,
    ) -> None:
        if n_splits <= 0:
            raise ValueError("n_splits must be greater than 0")
        if gap < 0:
            raise ValueError("gap must be greater than or equal to 0")
        if label_horizon < 0:
            raise ValueError("label_horizon must be greater than or equal to 0")
        if embargo_size is not None and embargo_size < 0:
            raise ValueError("embargo_size must be greater than or equal to 0")

        self.n_splits = n_splits
        self.date_col = date_col
        self.entity_col = entity_col
        self.test_size = test_size
        self.train_size = train_size
        self.gap = gap
        self.label_horizon = label_horizon
        self.embargo_size = embargo_size
        self.expanding = expanding
        self.consecutive = consecutive

    def split(
        self,
        X: pl.DataFrame | pd.DataFrame | NDArray[Any],
        y: pl.Series | pd.Series | NDArray[Any] | None = None,
        groups: pl.Series | pd.Series | NDArray[Any] | None = None,
    ) -> Generator[tuple[NDArray[np.intp], NDArray[np.intp]], None, None]:
        """Generate train/test row indices without splitting dates."""
        del groups
        self._validate_data(X, y)
        date_values = self._extract_column(X, self.date_col)
        entity_values = (
            self._extract_column(X, self.entity_col) if self.entity_col is not None else None
        )
        unique_dates = self._unique_sorted_values(date_values, self.date_col)
        n_dates = len(unique_dates)
        if n_dates == 0:
            raise ValueError("No dates found in panel")

        date_positions = self._date_positions(date_values, unique_dates)
        test_size = self._parse_size(
            self.test_size,
            n_dates,
            "test_size",
            default_divisor=self.n_splits + 1,
        )
        train_size = (
            self._parse_size(self.train_size, n_dates, "train_size")
            if self.train_size is not None
            else None
        )
        first_test_start, step_size = self._split_geometry(n_dates, test_size, train_size)

        self._fold_records: list[dict[str, Any]] = []
        for fold_i in range(self.n_splits):
            test_start = first_test_start + fold_i * step_size
            test_end = min(test_start + test_size, n_dates)
            if fold_i == self.n_splits - 1 and self.test_size is None:
                test_end = n_dates
            if test_start >= test_end or test_start >= n_dates:
                break

            train_start = self._train_start(test_start, train_size)
            train_end = max(0, test_start - self.gap)
            if self.label_horizon > 0:
                train_end = min(train_end, max(0, test_start - self.label_horizon))

            train_idx = np.flatnonzero(
                (date_positions >= train_start) & (date_positions < train_end)
            ).astype(np.intp)
            test_idx = np.flatnonzero(
                (date_positions >= test_start) & (date_positions < test_end)
            ).astype(np.intp)

            self._record_fold(
                fold_i=fold_i,
                train_idx=train_idx,
                test_idx=test_idx,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                unique_dates=unique_dates,
                entity_values=entity_values,
            )
            yield train_idx, test_idx

    def get_n_splits(
        self,
        X: pl.DataFrame | pd.DataFrame | NDArray[Any] | None = None,
        y: pl.Series | pd.Series | NDArray[Any] | None = None,
        groups: pl.Series | pd.Series | NDArray[Any] | None = None,
    ) -> int:
        """Return the configured number of splits."""
        del X, y, groups
        return self.n_splits

    @property
    def fold_summary_(self) -> pd.DataFrame:
        """Per-fold summary with row, date, and optional entity counts."""
        if not hasattr(self, "_fold_records") or not self._fold_records:
            raise ValueError("fold_summary_ not available. Call split() first.")
        return pd.DataFrame(self._fold_records)

    def fold_summary_to_csv(self, path: str) -> None:
        """Write fold summary to CSV."""
        self.fold_summary_.to_csv(path, index=False)

    def _split_geometry(
        self,
        n_dates: int,
        test_size: int,
        train_size: int | None,
    ) -> tuple[int, int]:
        if self.consecutive:
            step_size = test_size
            if train_size is not None and not self.expanding:
                first_test_start = train_size
            elif self.expanding:
                first_test_start = train_size if train_size is not None else test_size
            else:
                first_test_start = test_size

            total_required = first_test_start + self.n_splits * test_size
            if total_required > n_dates:
                raise ValueError(
                    "Insufficient dates for consecutive splits: "
                    f"need {total_required}, but only have {n_dates}"
                )
            return first_test_start, step_size

        available = n_dates - test_size
        if available <= 0:
            raise ValueError(
                f"Insufficient dates: test_size={test_size} leaves no training history"
            )
        step_size = available // self.n_splits
        if step_size <= 0:
            raise ValueError(
                f"Insufficient dates for {self.n_splits} folds with test_size={test_size}"
            )
        return test_size, step_size

    def _train_start(self, test_start: int, train_size: int | None) -> int:
        if self.expanding:
            return 0
        if train_size is not None:
            return max(0, test_start - self.gap - train_size)
        return 0

    @staticmethod
    def _parse_size(
        size: int | float | None,
        n_dates: int,
        name: str,
        *,
        default_divisor: int = 1,
    ) -> int:
        if size is None:
            parsed = n_dates // default_divisor
        elif isinstance(size, float):
            if not 0 < size < 1:
                raise ValueError(f"{name} as a float must be between 0 and 1")
            parsed = int(n_dates * size)
        elif isinstance(size, int):
            parsed = size
        else:
            raise TypeError(f"{name} must be int, float, or None")

        if parsed <= 0:
            raise ValueError(f"{name} must resolve to at least 1 date")
        return parsed

    @staticmethod
    def _extract_column(
        X: pl.DataFrame | pd.DataFrame | NDArray[Any],
        column: str,
    ) -> list[Any]:
        if isinstance(X, pl.DataFrame):
            if column not in X.columns:
                raise ValueError(f"Missing required column: {column!r}")
            return X.get_column(column).to_list()
        if isinstance(X, pd.DataFrame):
            if column not in X.columns:
                raise ValueError(f"Missing required column: {column!r}")
            return X[column].to_list()
        raise TypeError(
            "CrossSectionalWalkForwardCV requires a pandas or Polars DataFrame "
            f"with a date column; got {type(X).__name__}"
        )

    @staticmethod
    def _unique_sorted_values(values: Sequence[Any], name: str) -> pd.Index:
        series = pd.Series(values)
        if series.isna().any():
            raise ValueError(f"{name} must not contain null values")
        return pd.Index(series.drop_duplicates()).sort_values()

    @staticmethod
    def _date_positions(values: Sequence[Any], unique_dates: pd.Index) -> NDArray[np.int_]:
        date_to_pos = {value: pos for pos, value in enumerate(unique_dates)}
        return np.asarray([date_to_pos[value] for value in values], dtype=int)

    def _record_fold(
        self,
        *,
        fold_i: int,
        train_idx: NDArray[np.intp],
        test_idx: NDArray[np.intp],
        train_start: int,
        train_end: int,
        test_start: int,
        test_end: int,
        unique_dates: pd.Index,
        entity_values: Sequence[Any] | None,
    ) -> None:
        record: dict[str, Any] = {
            "fold": fold_i,
            "train_rows": len(train_idx),
            "val_rows": len(test_idx),
            "train_dates": max(0, train_end - train_start),
            "val_dates": max(0, test_end - test_start),
        }
        if train_end > train_start:
            record["train_start"] = unique_dates[train_start]
            record["train_end"] = unique_dates[train_end - 1]
        if test_end > test_start:
            record["val_start"] = unique_dates[test_start]
            record["val_end"] = unique_dates[test_end - 1]
        if train_end > 0:
            record["buffer_gap_dates"] = max(0, test_start - train_end)
        if entity_values is not None:
            entities = np.asarray(entity_values, dtype=object)
            record["train_entities"] = len(pd.unique(entities[train_idx]))
            record["val_entities"] = len(pd.unique(entities[test_idx]))
        self._fold_records.append(record)


class CrossSectionalWalkForwardSplit(BaseSplitter):
    """Three-way walk-forward splitter for cross-sectional research protocols.

    The splitter is for panel data with many entities per date/session. It
    splits unique dates first, then expands those date windows back to row
    positions. Each yielded fold has separate train, validation, and test
    indices so model fitting, model selection, and final out-of-sample
    diagnostics can remain distinct.

    Parameters
    ----------
    n_splits : int, default=5
        Number of train/validation/test folds to generate.
    date_col : str, default="date"
        Column containing the panel date/session key.
    entity_col : str or None, default="symbol"
        Optional entity column used for fold summaries. Entities are not
        isolated across folds.
    train_size : int or float
        Number of unique dates in each returned training window. If float,
        interpreted as a proportion of all unique dates. With
        ``expanding=True``, this is the minimum first-fold train size.
    valid_size : int or float
        Number of unique dates in each returned validation window.
    test_size : int or float
        Number of unique dates in each returned test window.
    step_size : int, float, or None, optional
        Number of unique dates to move the protocol forward between folds.
        Defaults to ``test_size``.
    gap : int, default=0
        Minimum date/session buffer between train and validation, and between
        validation and test.
    label_horizon : int, default=0
        Forward-looking label horizon in date/session units. The effective
        boundary buffer is ``max(gap, label_horizon)``.
    expanding : bool, default=False
        If True, training starts at the first available date and expands each
        fold. If False, use a fixed rolling training window.
    """

    def __init__(
        self,
        *,
        n_splits: int = 5,
        date_col: str = "date",
        entity_col: str | None = "symbol",
        train_size: int | float,
        valid_size: int | float,
        test_size: int | float,
        step_size: int | float | None = None,
        gap: int = 0,
        label_horizon: int = 0,
        expanding: bool = False,
    ) -> None:
        if n_splits <= 0:
            raise ValueError("n_splits must be greater than 0")
        if gap < 0:
            raise ValueError("gap must be greater than or equal to 0")
        if label_horizon < 0:
            raise ValueError("label_horizon must be greater than or equal to 0")

        self.n_splits = n_splits
        self.date_col = date_col
        self.entity_col = entity_col
        self.train_size = train_size
        self.valid_size = valid_size
        self.test_size = test_size
        self.step_size = step_size
        self.gap = gap
        self.label_horizon = label_horizon
        self.expanding = expanding

    def split(
        self,
        X: pl.DataFrame | pd.DataFrame | NDArray[Any],
        y: pl.Series | pd.Series | NDArray[Any] | None = None,
        groups: pl.Series | pd.Series | NDArray[Any] | None = None,
    ) -> Generator[CrossSectionalWalkForwardFold, None, None]:
        """Generate train/validation/test folds without splitting dates."""
        del groups
        self._validate_data(X, y)
        date_values = CrossSectionalWalkForwardCV._extract_column(X, self.date_col)
        entity_values = (
            CrossSectionalWalkForwardCV._extract_column(X, self.entity_col)
            if self.entity_col is not None
            else None
        )
        unique_dates = CrossSectionalWalkForwardCV._unique_sorted_values(
            date_values,
            self.date_col,
        )
        n_dates = len(unique_dates)
        if n_dates == 0:
            raise ValueError("No dates found in panel")

        date_positions = CrossSectionalWalkForwardCV._date_positions(
            date_values,
            unique_dates,
        )
        train_size = CrossSectionalWalkForwardCV._parse_size(
            self.train_size,
            n_dates,
            "train_size",
        )
        valid_size = CrossSectionalWalkForwardCV._parse_size(
            self.valid_size,
            n_dates,
            "valid_size",
        )
        test_size = CrossSectionalWalkForwardCV._parse_size(
            self.test_size,
            n_dates,
            "test_size",
        )
        step_size = (
            CrossSectionalWalkForwardCV._parse_size(
                self.step_size,
                n_dates,
                "step_size",
            )
            if self.step_size is not None
            else test_size
        )
        boundary_buffer = max(self.gap, self.label_horizon)

        self._validate_geometry(
            n_dates=n_dates,
            train_size=train_size,
            valid_size=valid_size,
            test_size=test_size,
            step_size=step_size,
            boundary_buffer=boundary_buffer,
        )

        self._fold_records: list[dict[str, Any]] = []
        for fold_i in range(self.n_splits):
            valid_start = train_size + boundary_buffer + fold_i * step_size
            train_end = valid_start - boundary_buffer
            train_start = 0 if self.expanding else train_end - train_size
            valid_end = valid_start + valid_size
            test_start = valid_end + boundary_buffer
            test_end = test_start + test_size

            train_idx = self._indices_for_window(date_positions, train_start, train_end)
            valid_idx = self._indices_for_window(date_positions, valid_start, valid_end)
            test_idx = self._indices_for_window(date_positions, test_start, test_end)

            fold = CrossSectionalWalkForwardFold(
                fold=fold_i,
                train_idx=train_idx,
                valid_idx=valid_idx,
                test_idx=test_idx,
                train_start=unique_dates[train_start],
                train_end=unique_dates[train_end - 1],
                valid_start=unique_dates[valid_start],
                valid_end=unique_dates[valid_end - 1],
                test_start=unique_dates[test_start],
                test_end=unique_dates[test_end - 1],
            )
            self._record_protocol_fold(
                fold=fold,
                train_dates=train_end - train_start,
                valid_dates=valid_end - valid_start,
                test_dates=test_end - test_start,
                boundary_buffer=boundary_buffer,
                entity_values=entity_values,
            )
            yield fold

    def get_n_splits(
        self,
        X: pl.DataFrame | pd.DataFrame | NDArray[Any] | None = None,
        y: pl.Series | pd.Series | NDArray[Any] | None = None,
        groups: pl.Series | pd.Series | NDArray[Any] | None = None,
    ) -> int:
        """Return the configured number of train/validation/test folds."""
        del X, y, groups
        return self.n_splits

    @property
    def fold_summary_(self) -> pd.DataFrame:
        """Per-fold summary with train, validation, and test counts."""
        if not hasattr(self, "_fold_records") or not self._fold_records:
            raise ValueError("fold_summary_ not available. Call split() first.")
        return pd.DataFrame(self._fold_records)

    def fold_summary_to_csv(self, path: str) -> None:
        """Write fold summary to CSV."""
        self.fold_summary_.to_csv(path, index=False)

    def _validate_geometry(
        self,
        *,
        n_dates: int,
        train_size: int,
        valid_size: int,
        test_size: int,
        step_size: int,
        boundary_buffer: int,
    ) -> None:
        last_valid_start = train_size + boundary_buffer + (self.n_splits - 1) * step_size
        required_dates = last_valid_start + valid_size + boundary_buffer + test_size
        if required_dates > n_dates:
            raise ValueError(
                "Insufficient dates for cross-sectional walk-forward protocol: "
                f"need {required_dates}, but only have {n_dates}"
            )

    @staticmethod
    def _indices_for_window(
        date_positions: NDArray[np.int_],
        start: int,
        end: int,
    ) -> NDArray[np.intp]:
        return np.flatnonzero((date_positions >= start) & (date_positions < end)).astype(
            np.intp,
        )

    def _record_protocol_fold(
        self,
        *,
        fold: CrossSectionalWalkForwardFold,
        train_dates: int,
        valid_dates: int,
        test_dates: int,
        boundary_buffer: int,
        entity_values: Sequence[Any] | None,
    ) -> None:
        record: dict[str, Any] = {
            "fold": fold.fold,
            "train_rows": len(fold.train_idx),
            "valid_rows": len(fold.valid_idx),
            "test_rows": len(fold.test_idx),
            "train_dates": train_dates,
            "valid_dates": valid_dates,
            "test_dates": test_dates,
            "train_start": fold.train_start,
            "train_end": fold.train_end,
            "valid_start": fold.valid_start,
            "valid_end": fold.valid_end,
            "test_start": fold.test_start,
            "test_end": fold.test_end,
            "boundary_buffer_dates": boundary_buffer,
        }
        if entity_values is not None:
            entities = np.asarray(entity_values, dtype=object)
            record["train_entities"] = len(pd.unique(entities[fold.train_idx]))
            record["valid_entities"] = len(pd.unique(entities[fold.valid_idx]))
            record["test_entities"] = len(pd.unique(entities[fold.test_idx]))
        self._fold_records.append(record)


__all__ = [
    "CrossSectionalWalkForwardCV",
    "CrossSectionalWalkForwardFold",
    "CrossSectionalWalkForwardSplit",
]
