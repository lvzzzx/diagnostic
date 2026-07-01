# exposure - Cross-Sectional Exposure Diagnostics

## Purpose

Use this package for per-date cross-sectional exposure analysis and
neutralization of predictions, single factors, labels, or portfolio weights.

This is distinct from `evaluation/factor/`, which handles time-series factor
attribution of realized portfolio returns.

## Entry Points

- `compute_cross_sectional_exposure()` estimates `target ~ styles + categories`
  independently for each date.
- `neutralize_cross_sectional()` residualizes a target by date and appends the
  neutralized column to the original panel.
- `compute_portfolio_exposure()` computes weighted style exposure and category
  weights by date.
- `analyze_exposure_adjusted_signal()` compares raw and neutralized predictive
  diagnostics against an existing return/label column.

## Naming

- Low-level exposure functions use `target_col`, `date_col`, and `entity_col`.
- Predictive wrappers use `pred_col`, `ret_col`, `date_col`, and `entity_col`.
- Keep neutralization per-date and cross-sectional; do not use full-sample
  regressions for this layer.
