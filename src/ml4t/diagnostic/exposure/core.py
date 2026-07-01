"""Cross-sectional exposure and neutralization utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ml4t.diagnostic.exposure.results import (
    CrossSectionalExposureResult,
    ExposureAdjustedSignalResult,
    NeutralizationResult,
    PortfolioExposureResult,
)
from ml4t.diagnostic.metrics.ic import cross_sectional_ic, cross_sectional_ic_series

_ROW_ID_COL = "__ml4t_exposure_row_id"


def compute_cross_sectional_exposure(
    data: pl.DataFrame | pd.DataFrame,
    target_col: str = "prediction",
    date_col: str = "date",
    entity_col: str | None = "symbol",
    style_cols: list[str] | tuple[str, ...] | None = None,
    category_cols: list[str] | tuple[str, ...] | None = None,
    weight_col: str | None = None,
    standardize: bool = True,
    add_intercept: bool = True,
    min_obs: int | None = None,
) -> CrossSectionalExposureResult:
    """Estimate per-date exposure of a target to style and category descriptors.

    The regression is run independently for each date:
    ``target ~ styles + category dummies``. Style descriptors are optionally
    z-scored within each date. Category columns are encoded as global one-hot
    dummies with one baseline category omitted per category column.
    """
    style_names = tuple(style_cols or ())
    category_names = tuple(category_cols or ())
    df = _to_pandas(data)
    if entity_col is None:
        df[_ROW_ID_COL] = np.arange(len(df))
    _require_columns(df, [target_col, date_col, *style_names, *category_names])
    if entity_col is not None:
        _require_columns(df, [entity_col])
    if weight_col is not None:
        _require_columns(df, [weight_col])

    design_df, term_cols = _build_design_frame(
        df=df,
        style_cols=style_names,
        category_cols=category_names,
        date_col=date_col,
        standardize=standardize,
        add_intercept=add_intercept,
    )
    required_obs = min_obs or max(3, len(term_cols) + 1)

    exposure_rows: list[dict[str, Any]] = []
    r2_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []

    for date_value, idx in df.groupby(date_col, sort=True).groups.items():
        idx_list = list(idx)
        target = pd.to_numeric(df.loc[idx_list, target_col], errors="coerce").to_numpy(float)
        x = design_df.loc[idx_list, term_cols].to_numpy(float)
        valid = np.isfinite(target) & np.isfinite(x).all(axis=1)
        if weight_col is not None:
            weights = pd.to_numeric(df.loc[idx_list, weight_col], errors="coerce").to_numpy(float)
            valid &= np.isfinite(weights) & (weights > 0)
        else:
            weights = np.ones(len(idx_list), dtype=float)

        n_obs = int(valid.sum())
        row_base = {date_col: date_value, "n_obs": n_obs}
        if n_obs < required_obs:
            exposure_rows.append(row_base | dict.fromkeys(term_cols, np.nan))
            r2_rows.append(row_base | {"r2": np.nan, "rank": 0, "n_terms": len(term_cols)})
            diagnostic_rows.append(
                row_base
                | {
                    "status": "skipped",
                    "message": f"insufficient observations: {n_obs} < {required_obs}",
                }
            )
            _append_nan_residuals(
                residual_rows, df.loc[idx_list], target_col, date_col, entity_col
            )
            continue

        x_valid = x[valid]
        y_valid = target[valid]
        w_valid = weights[valid]
        sqrt_w = np.sqrt(w_valid / np.nanmean(w_valid))
        x_w = x_valid * sqrt_w[:, None]
        y_w = y_valid * sqrt_w
        coef, *_ = np.linalg.lstsq(x_w, y_w, rcond=None)
        fitted = x_valid @ coef
        resid = y_valid - fitted
        r2 = _weighted_r2(y_valid, fitted, w_valid)
        rank = int(np.linalg.matrix_rank(x_w))
        status = "ok" if rank == len(term_cols) else "rank_deficient"

        exposure_rows.append(row_base | dict(zip(term_cols, coef, strict=True)))
        r2_rows.append(row_base | {"r2": r2, "rank": rank, "n_terms": len(term_cols)})
        diagnostic_rows.append(row_base | {"status": status, "message": ""})

        residual_values = np.full(len(idx_list), np.nan, dtype=float)
        residual_values[np.flatnonzero(valid)] = resid
        _append_residuals(
            residual_rows,
            df.loc[idx_list],
            target_col,
            date_col,
            entity_col,
            residual_values,
        )

    exposures = pl.from_pandas(pd.DataFrame(exposure_rows))
    r2_by_date = pl.from_pandas(pd.DataFrame(r2_rows))
    residuals = pl.from_pandas(pd.DataFrame(residual_rows))
    diagnostics = pl.from_pandas(pd.DataFrame(diagnostic_rows))
    exposure_summary = _summarize_exposures(exposures, date_col=date_col)

    return CrossSectionalExposureResult(
        exposures_by_date=exposures,
        exposure_summary=exposure_summary,
        r2_by_date=r2_by_date,
        residuals=residuals,
        diagnostics=diagnostics,
        target_col=target_col,
        date_col=date_col,
        entity_col=entity_col,
        style_cols=style_names,
        category_cols=category_names,
        n_dates=df[date_col].nunique(dropna=False),
        n_obs=len(df),
    )


def neutralize_cross_sectional(
    data: pl.DataFrame | pd.DataFrame,
    target_col: str = "prediction",
    date_col: str = "date",
    entity_col: str | None = "symbol",
    style_cols: list[str] | tuple[str, ...] | None = None,
    category_cols: list[str] | tuple[str, ...] | None = None,
    weight_col: str | None = None,
    output_col: str | None = None,
    standardize: bool = True,
    add_intercept: bool = True,
    min_obs: int | None = None,
) -> NeutralizationResult:
    """Residualize a target against cross-sectional styles/categories by date."""
    output_name = output_col or f"{target_col}_neutralized"
    data_for_fit = _to_pandas(data)
    fit_entity_col = entity_col
    if fit_entity_col is None:
        fit_entity_col = _ROW_ID_COL
        data_for_fit[_ROW_ID_COL] = np.arange(len(data_for_fit))

    exposure_result = compute_cross_sectional_exposure(
        data=data_for_fit,
        target_col=target_col,
        date_col=date_col,
        entity_col=fit_entity_col,
        style_cols=style_cols,
        category_cols=category_cols,
        weight_col=weight_col,
        standardize=standardize,
        add_intercept=add_intercept,
        min_obs=min_obs,
    )

    df_pl = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    if entity_col is None:
        df_pl = df_pl.with_row_index(_ROW_ID_COL)
    residual_col = f"{target_col}_residual"
    join_cols = [date_col, fit_entity_col]
    neutralized = df_pl.join(
        exposure_result.residuals.select([*join_cols, residual_col]),
        on=join_cols,
        how="left",
    ).rename({residual_col: output_name})
    if entity_col is None:
        neutralized = neutralized.drop(_ROW_ID_COL)
    return NeutralizationResult(
        data=neutralized,
        exposure_result=exposure_result,
        target_col=target_col,
        output_col=output_name,
    )


def compute_portfolio_exposure(
    data: pl.DataFrame | pd.DataFrame,
    weight_col: str = "weight",
    date_col: str = "date",
    entity_col: str | None = "symbol",
    style_cols: list[str] | tuple[str, ...] | None = None,
    category_cols: list[str] | tuple[str, ...] | None = None,
    standardize: bool = True,
) -> PortfolioExposureResult:
    """Compute weighted style exposure and category weights by date."""
    style_names = tuple(style_cols or ())
    category_names = tuple(category_cols or ())
    df = _to_pandas(data)
    _require_columns(df, [weight_col, date_col, *style_names, *category_names])
    if entity_col is not None:
        _require_columns(df, [entity_col])

    if style_names and standardize:
        df_styles = _standardize_by_date(df, style_names, date_col)
    else:
        df_styles = df

    exposure_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    for date_value, group in df_styles.groupby(date_col, sort=True):
        weights = pd.to_numeric(group[weight_col], errors="coerce")
        valid_w = weights.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        row: dict[str, Any] = {
            date_col: date_value,
            "n_obs": int(len(group)),
            "net_weight": float(valid_w.sum()),
            "gross_weight": float(valid_w.abs().sum()),
        }
        for col in style_names:
            values = pd.to_numeric(group[col], errors="coerce")
            row[col] = float((valid_w * values).sum())
        exposure_rows.append(row)

        for cat_col in category_names:
            for cat_value, cat_group in group.groupby(cat_col, dropna=False):
                cat_weights = valid_w.loc[cat_group.index]
                category_rows.append(
                    {
                        date_col: date_value,
                        "category_col": cat_col,
                        "category": str(cat_value),
                        "weight": float(cat_weights.sum()),
                        "abs_weight": float(cat_weights.abs().sum()),
                        "n_obs": int(len(cat_group)),
                    }
                )
        diagnostic_rows.append({date_col: date_value, "status": "ok", "message": ""})

    return PortfolioExposureResult(
        exposures_by_date=pl.from_pandas(pd.DataFrame(exposure_rows)),
        category_weights=pl.from_pandas(pd.DataFrame(category_rows)),
        diagnostics=pl.from_pandas(pd.DataFrame(diagnostic_rows)),
        weight_col=weight_col,
        date_col=date_col,
        entity_col=entity_col,
        style_cols=style_names,
        category_cols=category_names,
    )


def analyze_exposure_adjusted_signal(
    data: pl.DataFrame | pd.DataFrame,
    pred_col: str = "prediction",
    ret_col: str = "forward_return",
    date_col: str = "date",
    entity_col: str = "symbol",
    style_cols: list[str] | tuple[str, ...] | None = None,
    category_cols: list[str] | tuple[str, ...] | None = None,
    weight_col: str | None = None,
    neutralized_pred_col: str | None = None,
    quantiles: int = 5,
    method: str = "spearman",
    min_obs: int = 10,
) -> ExposureAdjustedSignalResult:
    """Compare raw and exposure-neutralized predictive diagnostics."""
    neutral_name = neutralized_pred_col or f"{pred_col}_neutralized"
    neutralized = neutralize_cross_sectional(
        data=data,
        target_col=pred_col,
        date_col=date_col,
        entity_col=entity_col,
        style_cols=style_cols,
        category_cols=category_cols,
        weight_col=weight_col,
        output_col=neutral_name,
    )
    df = neutralized.data
    pred_df = df.select([date_col, entity_col, pred_col])
    neutral_pred_df = df.select([date_col, entity_col, neutral_name])
    ret_df = df.select([date_col, entity_col, ret_col])

    raw_ic_series = _as_polars(
        cross_sectional_ic_series(
            predictions=pred_df,
            returns=ret_df,
            pred_col=pred_col,
            ret_col=ret_col,
            date_col=date_col,
            entity_col=entity_col,
            method=method,
            min_obs=min_obs,
        )
    )
    neutral_ic_series = _as_polars(
        cross_sectional_ic_series(
            predictions=neutral_pred_df,
            returns=ret_df,
            pred_col=neutral_name,
            ret_col=ret_col,
            date_col=date_col,
            entity_col=entity_col,
            method=method,
            min_obs=min_obs,
        )
    )
    raw_ic = cross_sectional_ic(
        pred_df,
        ret_df,
        pred_col=pred_col,
        ret_col=ret_col,
        date_col=date_col,
        entity_col=entity_col,
        method=method,
        min_obs=min_obs,
    )
    neutralized_ic = cross_sectional_ic(
        neutral_pred_df,
        ret_df,
        pred_col=neutral_name,
        ret_col=ret_col,
        date_col=date_col,
        entity_col=entity_col,
        method=method,
        min_obs=min_obs,
    )
    label_exposure = None
    if style_cols or category_cols:
        label_exposure = compute_cross_sectional_exposure(
            data=df,
            target_col=ret_col,
            date_col=date_col,
            entity_col=entity_col,
            style_cols=style_cols,
            category_cols=category_cols,
        )

    flags: list[str] = []
    non_ok = neutralized.exposure_result.diagnostics.filter(pl.col("status") != "ok")
    if non_ok.height:
        flags.append(f"{non_ok.height} dates had exposure regression diagnostics")

    return ExposureAdjustedSignalResult(
        raw_ic=raw_ic,
        neutralized_ic=neutralized_ic,
        raw_ic_series=raw_ic_series,
        neutralized_ic_series=neutral_ic_series,
        raw_quantile_returns=_compute_quantile_returns(df, pred_col, ret_col, date_col, quantiles),
        neutralized_quantile_returns=_compute_quantile_returns(
            df, neutral_name, ret_col, date_col, quantiles
        ),
        prediction_exposure=neutralized.exposure_result,
        label_exposure=label_exposure,
        neutralized_data=df,
        flags=flags,
    )


def _to_pandas(data: pl.DataFrame | pd.DataFrame) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, pl.DataFrame):
        return data.to_pandas()
    raise TypeError("data must be a pandas or polars DataFrame")


def _as_polars(data: pl.DataFrame | pd.DataFrame) -> pl.DataFrame:
    return data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _standardize_by_date(
    df: pd.DataFrame, style_cols: tuple[str, ...], date_col: str
) -> pd.DataFrame:
    out = df.copy()
    for col in style_cols:
        values = pd.to_numeric(out[col], errors="coerce")
        means = values.groupby(out[date_col]).transform("mean")
        stds = values.groupby(out[date_col]).transform("std").replace(0.0, np.nan)
        out[col] = ((values - means) / stds).fillna(0.0)
    return out


def _build_design_frame(
    df: pd.DataFrame,
    style_cols: tuple[str, ...],
    category_cols: tuple[str, ...],
    date_col: str,
    standardize: bool,
    add_intercept: bool,
) -> tuple[pd.DataFrame, list[str]]:
    design = pd.DataFrame(index=df.index)
    if add_intercept:
        design["intercept"] = 1.0
    style_source = _standardize_by_date(df, style_cols, date_col) if standardize else df
    for col in style_cols:
        design[col] = pd.to_numeric(style_source[col], errors="coerce")
    for col in category_cols:
        dummies = pd.get_dummies(df[col].astype("category"), prefix=col, dummy_na=False)
        if dummies.shape[1] > 1:
            dummies = dummies.iloc[:, 1:]
        for dummy_col in dummies.columns:
            design[str(dummy_col)] = dummies[dummy_col].astype(float)
    term_cols = list(design.columns)
    if not term_cols:
        raise ValueError("At least one style or category column is required")
    return design, term_cols


def _weighted_r2(y: np.ndarray, fitted: np.ndarray, weights: np.ndarray) -> float:
    y_bar = float(np.average(y, weights=weights))
    ss_tot = float(np.sum(weights * (y - y_bar) ** 2))
    if ss_tot <= 0:
        return np.nan
    ss_res = float(np.sum(weights * (y - fitted) ** 2))
    return float(1.0 - ss_res / ss_tot)


def _append_nan_residuals(
    rows: list[dict[str, Any]],
    group: pd.DataFrame,
    target_col: str,
    date_col: str,
    entity_col: str | None,
) -> None:
    _append_residuals(rows, group, target_col, date_col, entity_col, np.full(len(group), np.nan))


def _append_residuals(
    rows: list[dict[str, Any]],
    group: pd.DataFrame,
    target_col: str,
    date_col: str,
    entity_col: str | None,
    residuals: np.ndarray,
) -> None:
    for i, (_, item) in enumerate(group.iterrows()):
        row = {
            date_col: item[date_col],
            f"{target_col}_residual": float(residuals[i]) if np.isfinite(residuals[i]) else np.nan,
        }
        if entity_col is not None:
            row[entity_col] = item[entity_col]
        rows.append(row)


def _summarize_exposures(exposures: pl.DataFrame, date_col: str) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for col in exposures.columns:
        if col in {date_col, "n_obs"}:
            continue
        values = exposures[col].drop_nulls().to_numpy()
        values = values[np.isfinite(values)]
        n = len(values)
        mean = float(np.mean(values)) if n else np.nan
        std = float(np.std(values, ddof=1)) if n > 1 else np.nan
        t_stat = float(mean / (std / np.sqrt(n))) if n > 1 and std > 0 else np.nan
        rows.append(
            {
                "term": col,
                "mean": mean,
                "std": std,
                "t_stat": t_stat,
                "pct_positive": float(np.mean(values > 0)) if n else np.nan,
                "n_periods": n,
            }
        )
    return pl.DataFrame(rows)


def _compute_quantile_returns(
    df_pl: pl.DataFrame,
    pred_col: str,
    ret_col: str,
    date_col: str,
    quantiles: int,
) -> pl.DataFrame:
    df = df_pl.select([date_col, pred_col, ret_col]).to_pandas()
    rows: list[dict[str, Any]] = []
    for date_value, group in df.groupby(date_col, sort=True):
        valid = group[[pred_col, ret_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < quantiles:
            continue
        try:
            buckets = pd.qcut(valid[pred_col], q=quantiles, labels=False, duplicates="drop")
        except ValueError:
            continue
        valid = valid.assign(quantile=buckets.astype(float) + 1)
        for q_value, q_group in valid.groupby("quantile"):
            rows.append(
                {
                    date_col: date_value,
                    "quantile": int(q_value),
                    "mean_return": float(q_group[ret_col].mean()),
                    "n_obs": int(len(q_group)),
                }
            )
    if not rows:
        return pl.DataFrame(
            schema={date_col: pl.Utf8, "quantile": pl.Int64, "mean_return": pl.Float64, "n_obs": pl.Int64}
        )
    by_date = pl.from_pandas(pd.DataFrame(rows))
    return (
        by_date.group_by("quantile")
        .agg(
            [
                pl.col("mean_return").mean().alias("mean_return"),
                pl.col("mean_return").std().alias("std_return"),
                pl.col("n_obs").sum().alias("n_obs"),
            ]
        )
        .sort("quantile")
    )
