"""Result containers for cross-sectional exposure diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import polars as pl


@dataclass(frozen=True)
class CrossSectionalExposureResult:
    """Per-date cross-sectional exposure regression result."""

    exposures_by_date: pl.DataFrame
    exposure_summary: pl.DataFrame
    r2_by_date: pl.DataFrame
    residuals: pl.DataFrame
    diagnostics: pl.DataFrame
    target_col: str
    date_col: str
    entity_col: str | None
    style_cols: tuple[str, ...] = ()
    category_cols: tuple[str, ...] = ()
    n_dates: int = 0
    n_obs: int = 0

    def summary(self) -> str:
        """Human-readable summary."""
        mean_r2 = None
        if "r2" in self.r2_by_date.columns and self.r2_by_date.height > 0:
            mean_r2 = self.r2_by_date.select(pl.col("r2").mean()).item()
        mean_r2_s = "nan" if mean_r2 is None or mean_r2 != mean_r2 else f"{mean_r2:.3f}"
        return (
            f"Cross-sectional exposure: target={self.target_col}, "
            f"dates={self.n_dates}, observations={self.n_obs}, mean R2={mean_r2_s}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to Python dictionaries."""
        return {
            "exposures_by_date": self.exposures_by_date.to_dicts(),
            "exposure_summary": self.exposure_summary.to_dicts(),
            "r2_by_date": self.r2_by_date.to_dicts(),
            "residuals": self.residuals.to_dicts(),
            "diagnostics": self.diagnostics.to_dicts(),
            "target_col": self.target_col,
            "date_col": self.date_col,
            "entity_col": self.entity_col,
            "style_cols": list(self.style_cols),
            "category_cols": list(self.category_cols),
            "n_dates": self.n_dates,
            "n_obs": self.n_obs,
        }


@dataclass(frozen=True)
class NeutralizationResult:
    """Cross-sectional neutralization output."""

    data: pl.DataFrame
    exposure_result: CrossSectionalExposureResult
    target_col: str
    output_col: str

    @property
    def residuals(self) -> pl.DataFrame:
        """Residual panel with date/entity columns and residual value."""
        return self.exposure_result.residuals

    def summary(self) -> str:
        """Human-readable summary."""
        return (
            f"Neutralized {self.target_col!r} into {self.output_col!r}; "
            f"{self.exposure_result.summary()}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to Python dictionaries."""
        return {
            "data": self.data.to_dicts(),
            "exposure_result": self.exposure_result.to_dict(),
            "target_col": self.target_col,
            "output_col": self.output_col,
        }


@dataclass(frozen=True)
class PortfolioExposureResult:
    """Weighted portfolio exposure by date."""

    exposures_by_date: pl.DataFrame
    category_weights: pl.DataFrame
    diagnostics: pl.DataFrame
    weight_col: str
    date_col: str
    entity_col: str | None
    style_cols: tuple[str, ...] = ()
    category_cols: tuple[str, ...] = ()

    def summary(self) -> str:
        """Human-readable summary."""
        return (
            f"Portfolio exposure: dates={self.exposures_by_date.height}, "
            f"styles={len(self.style_cols)}, categories={len(self.category_cols)}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to Python dictionaries."""
        return {
            "exposures_by_date": self.exposures_by_date.to_dicts(),
            "category_weights": self.category_weights.to_dicts(),
            "diagnostics": self.diagnostics.to_dicts(),
            "weight_col": self.weight_col,
            "date_col": self.date_col,
            "entity_col": self.entity_col,
            "style_cols": list(self.style_cols),
            "category_cols": list(self.category_cols),
        }


@dataclass(frozen=True)
class ExposureAdjustedSignalResult:
    """Predictive diagnostics before and after cross-sectional neutralization."""

    raw_ic: dict[str, float | int]
    neutralized_ic: dict[str, float | int]
    raw_ic_series: pl.DataFrame
    neutralized_ic_series: pl.DataFrame
    raw_quantile_returns: pl.DataFrame
    neutralized_quantile_returns: pl.DataFrame
    prediction_exposure: CrossSectionalExposureResult
    label_exposure: CrossSectionalExposureResult | None = None
    neutralized_data: pl.DataFrame = field(default_factory=pl.DataFrame)
    flags: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Human-readable summary."""
        raw = self.raw_ic.get("ic_mean", float("nan"))
        neutral = self.neutralized_ic.get("ic_mean", float("nan"))
        return f"Exposure-adjusted signal: raw IC={raw:+.4f}, neutralized IC={neutral:+.4f}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to Python dictionaries."""
        return {
            "raw_ic": self.raw_ic,
            "neutralized_ic": self.neutralized_ic,
            "raw_ic_series": self.raw_ic_series.to_dicts(),
            "neutralized_ic_series": self.neutralized_ic_series.to_dicts(),
            "raw_quantile_returns": self.raw_quantile_returns.to_dicts(),
            "neutralized_quantile_returns": self.neutralized_quantile_returns.to_dicts(),
            "prediction_exposure": self.prediction_exposure.to_dict(),
            "label_exposure": None if self.label_exposure is None else self.label_exposure.to_dict(),
            "neutralized_data": self.neutralized_data.to_dicts(),
            "flags": list(self.flags),
        }
