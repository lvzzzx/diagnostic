"""Tests for CrossSectionalWalkForwardCV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ml4t.diagnostic.splitters import CrossSectionalWalkForwardCV


def _panel(n_dates: int = 12, n_entities: int = 3) -> pl.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B").date
    return pl.DataFrame(
        {
            "date": [date for date in dates for _ in range(n_entities)],
            "symbol": [f"s{i}" for _ in dates for i in range(n_entities)],
            "feature": np.arange(n_dates * n_entities),
        }
    )


def test_test_size_counts_dates_not_rows() -> None:
    panel = _panel(n_dates=12, n_entities=4)
    cv = CrossSectionalWalkForwardCV(n_splits=2, test_size=3)

    splits = list(cv.split(panel))

    assert len(splits) == 2
    for _, test_idx in splits:
        test = panel[test_idx]
        assert test.select("date").n_unique() == 3
        assert test.height == 12


def test_does_not_split_a_date_across_train_and_test() -> None:
    panel = _panel(n_dates=10, n_entities=5)
    cv = CrossSectionalWalkForwardCV(n_splits=2, test_size=2)

    for train_idx, test_idx in cv.split(panel):
        train_dates = set(panel[train_idx].get_column("date").to_list())
        test_dates = set(panel[test_idx].get_column("date").to_list())
        assert train_dates.isdisjoint(test_dates)
        for date_value in test_dates:
            assert panel[test_idx].filter(pl.col("date") == date_value).height == 5


def test_label_horizon_purges_training_dates_before_test() -> None:
    panel = _panel(n_dates=12, n_entities=2)
    cv = CrossSectionalWalkForwardCV(n_splits=2, test_size=2, label_horizon=2)
    train_idx, test_idx = list(cv.split(panel))[0]

    train_dates = panel[train_idx].get_column("date").unique().sort().to_list()
    test_dates = panel[test_idx].get_column("date").unique().sort().to_list()
    all_dates = panel.get_column("date").unique().sort().to_list()

    test_start_pos = all_dates.index(test_dates[0])
    purged_dates = set(all_dates[test_start_pos - 2 : test_start_pos])
    assert purged_dates.isdisjoint(train_dates)


def test_rolling_train_size_counts_dates() -> None:
    panel = _panel(n_dates=15, n_entities=3)
    cv = CrossSectionalWalkForwardCV(
        n_splits=2,
        test_size=3,
        train_size=4,
        expanding=False,
    )

    for train_idx, _ in cv.split(panel):
        train = panel[train_idx]
        assert train.select("date").n_unique() <= 4
        assert train.height <= 12


def test_works_with_pandas_dataframe() -> None:
    panel = _panel(n_dates=9, n_entities=2).to_pandas()
    cv = CrossSectionalWalkForwardCV(n_splits=2, test_size=2)

    splits = list(cv.split(panel))

    assert len(splits) == 2
    assert len(splits[0][1]) == 4


def test_fold_summary_includes_date_and_entity_counts() -> None:
    panel = _panel(n_dates=12, n_entities=3)
    cv = CrossSectionalWalkForwardCV(n_splits=2, test_size=2, label_horizon=1)
    splits = list(cv.split(panel))

    summary = cv.fold_summary_

    assert len(summary) == len(splits)
    assert {
        "train_rows",
        "val_rows",
        "train_dates",
        "val_dates",
        "train_entities",
        "val_entities",
        "buffer_gap_dates",
    }.issubset(summary.columns)
    assert summary.iloc[0]["val_entities"] == 3
    assert summary.iloc[0]["buffer_gap_dates"] >= 1


def test_fold_summary_raises_before_split() -> None:
    cv = CrossSectionalWalkForwardCV(n_splits=2)

    with pytest.raises(ValueError, match="not available"):
        _ = cv.fold_summary_


def test_missing_date_column_raises() -> None:
    panel = _panel().drop("date")
    cv = CrossSectionalWalkForwardCV(n_splits=2)

    with pytest.raises(ValueError, match="Missing required column"):
        list(cv.split(panel))


def test_numpy_input_raises_clear_error() -> None:
    cv = CrossSectionalWalkForwardCV(n_splits=2)

    with pytest.raises(TypeError, match="requires a pandas or Polars DataFrame"):
        list(cv.split(np.arange(20).reshape(10, 2)))
