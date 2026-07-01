from __future__ import annotations

import numpy as np
import polars as pl

from ml4t.diagnostic.exposure import (
    analyze_exposure_adjusted_signal,
    compute_cross_sectional_exposure,
    compute_portfolio_exposure,
    neutralize_cross_sectional,
)


def _sample_panel() -> pl.DataFrame:
    rows = []
    for day in range(6):
        date = f"2024-01-{day + 1:02d}"
        for i in range(20):
            industry = "tech" if i < 10 else "energy"
            size = (i - 9.5) / 10.0
            beta = ((i % 5) - 2) / 5.0
            industry_effect = 2.0 if industry == "tech" else -1.0
            stock_signal = ((i * 7 + day) % 11) / 10.0
            prediction = 0.7 * size + industry_effect + 0.3 * stock_signal
            forward_return = 0.05 * stock_signal + 0.01 * day
            rows.append(
                {
                    "date": date,
                    "symbol": f"S{i:03d}",
                    "industry": industry,
                    "size": size,
                    "beta": beta,
                    "prediction": prediction,
                    "momentum_20d": prediction,
                    "forward_return": forward_return,
                    "weight": 0.01 if i < 10 else -0.005,
                }
            )
    return pl.DataFrame(rows)


def test_compute_cross_sectional_exposure_residualizes_style_and_category() -> None:
    df = _sample_panel()

    result = compute_cross_sectional_exposure(
        df,
        target_col="prediction",
        date_col="date",
        entity_col="symbol",
        style_cols=["size"],
        category_cols=["industry"],
    )

    assert result.exposures_by_date.height == 6
    assert "size" in result.exposure_summary["term"].to_list()
    assert "industry_tech" in result.exposures_by_date.columns
    assert result.residuals.height == df.height
    assert result.r2_by_date["r2"].mean() > 0.95
    assert result.diagnostics.filter(pl.col("status") == "ok").height == 6


def test_neutralize_cross_sectional_supports_single_factor_target_col() -> None:
    df = _sample_panel()

    result = neutralize_cross_sectional(
        df,
        target_col="momentum_20d",
        date_col="date",
        entity_col="symbol",
        style_cols=["size"],
        category_cols=["industry"],
        output_col="momentum_20d_neutralized",
    )

    assert "momentum_20d_neutralized" in result.data.columns
    residual_means = result.data.group_by("date").agg(
        pl.col("momentum_20d_neutralized").mean().alias("residual_mean")
    )
    assert np.allclose(residual_means["residual_mean"].to_numpy(), 0.0, atol=1e-12)


def test_neutralize_cross_sectional_without_entity_col_preserves_row_count() -> None:
    df = _sample_panel().select(["date", "size", "industry", "prediction"])

    result = neutralize_cross_sectional(
        df,
        target_col="prediction",
        date_col="date",
        entity_col=None,
        style_cols=["size"],
        category_cols=["industry"],
    )

    assert result.data.height == df.height
    assert "prediction_neutralized" in result.data.columns


def test_compute_portfolio_exposure_reports_weighted_styles_and_categories() -> None:
    df = _sample_panel()

    result = compute_portfolio_exposure(
        df,
        weight_col="weight",
        date_col="date",
        entity_col="symbol",
        style_cols=["size", "beta"],
        category_cols=["industry"],
    )

    assert result.exposures_by_date.height == 6
    assert {"size", "beta", "net_weight", "gross_weight"}.issubset(
        set(result.exposures_by_date.columns)
    )
    assert result.category_weights.filter(pl.col("category_col") == "industry").height == 12


def test_analyze_exposure_adjusted_signal_returns_raw_and_neutralized_diagnostics() -> None:
    df = _sample_panel()

    result = analyze_exposure_adjusted_signal(
        df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="date",
        entity_col="symbol",
        style_cols=["size"],
        category_cols=["industry"],
        quantiles=5,
        min_obs=5,
    )

    assert result.raw_ic["n_periods"] == 6
    assert result.neutralized_ic["n_periods"] == 6
    assert result.raw_ic_series.height == 6
    assert result.neutralized_ic_series.height == 6
    assert result.raw_quantile_returns.height > 0
    assert result.neutralized_quantile_returns.height > 0
    assert result.label_exposure is not None
