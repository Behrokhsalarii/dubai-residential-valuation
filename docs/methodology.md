# Methodology and experiment protocol

## Business objective and estimand

Estimate the **registered nominal sale amount in AED** for the eligible population of completed, residential Dubai `Unit`/`Villa` transactions. This is a conditional prediction task, not a causal model and not the counterfactual value of an individual property. The practical decision is triage: identify cases where an analyst should request a professional valuation or additional property-level information.

## Cohort, label and features

See [`data_card.md`](data_card.md). The target is `price_aed`. Model inputs are area (m²), rooms bucket, parking flag, community, property type and date-derived year/month seasonality. Excluded as features: transaction ID, observed sale price per area, procedure-derived price fields, project/building names, and any post-sale information. For reproducibility and safety, category vocabularies are fitted on train only; unseen categories at prediction time are rejected by the API.

The pinned source is required to have unique, non-empty transaction IDs; duplicates cause a hard failure rather than silent removal. Eligible rows are sorted by registration date, and cumulative row-count cutoffs create the chronological partitions. All same-day transactions stay in the same partition.

## Split and selection protocol

- Training: earliest approximately 70% of eligible transaction rows.
- Calibration: next approximately 15% of rows.
- Locked test: final approximately 15% of rows.
- The exact cutoff dates can shift by one busy registration day because a date is never split across partitions.
- Date boundaries and exact sample counts are recorded in `metrics.json`.
- There is no random row split, no preprocessing fit on test, and no model/threshold selection based on test results.
- The reference baseline is the training-only median per community × property type, falling back to the training global median.
- Primary model: LightGBM regressor trained on `log1p(price_aed)` with fixed documented parameters and random seed 42; predictions are transformed back using `expm1`.

A single temporal holdout is a baseline study, not enough for release approval. A next-stage study should add multiple expanding-window origins, compare stability by origin, and use time-block bootstrap intervals for metric uncertainty.

## Metrics

- WAPE = sum(abs(y - yhat)) / sum(abs(y)); money-weighted aggregate error.
- MAE and median absolute error (AED); typical absolute error.
- RMSE (AED); penalises large misses.
- MdAPE; typical relative error, with zero labels excluded (not expected under cohort policy).
- R²; descriptive fit, not the business acceptance criterion.
- 80% split-conformal interval: empirical test coverage and mean/median width. The calibration quantile is the finite-sample order statistic of absolute residuals from the chronological calibration block.
- Subgroup WAPE/MAE/coverage by community × type, only shown where test `n >= 30`.

No universal success threshold is hardcoded. Business acceptance requires a stakeholder-defined cost of error, baseline improvement, subgroup tolerances, interval calibration, and manual-review capacity. An accurate average can still be unacceptable for a smaller, high-impact group.

## Statistical uncertainty and interpretation

The reported holdout metrics are estimates over the particular last-time window; they are not population constants. WAPE and MAE are affected by temporal and geographic composition. A three-month moving-block bootstrap (1,000 replicates) resamples consecutive calendar-month blocks to preserve short-range temporal dependence better than row-wise iid resampling; its intervals remain descriptive because there are few time blocks and regimes can shift. Conformal prediction's marginal coverage argument relies on exchangeability; serial dependence, regime changes and selection shift can invalidate it. An 80% nominal level is not an 80% probability that a particular home's true value lies in the range.

Feature effects are predictive associations. Do not explain them causally. A feature-importance report is not evidence that changing a property feature changes its market price.

## Sensitivity analyses recommended before any business pilot

1. Vary the start-date and upstream quality-flag rule; publish cohort counts and errors.
2. Report errors for Ready vs Off-Plan as distinct tasks, not pooled.
3. Compare an area-only baseline, area×type median, robust log-linear model and LightGBM.
4. Add rolling-origin backtests over multiple market periods and block-bootstrap confidence intervals.
5. Evaluate known-community vs unseen-community separately; do not use category models outside their supported geography.
6. Assess interval coverage and width by price decile, property type and sufficiently large community group.
7. Compare nominal versus real price only if a sourceable, licensed AED CPI series is added; record series vintage, base period and formula.

## Acceptance gates

No production recommendation until: all data and model gates pass; source licensing is verified; time-ordered performance beats the business baseline by a pre-agreed margin; subgroup errors and uncertainty are acceptable; a qualified human workflow and appeal exist; operational monitoring, rollback, security and legal review are complete. An unmet gate results in **no-go / continue research**, not a fabricated pass.
