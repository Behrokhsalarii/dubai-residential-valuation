# Dubai DLD rolling-origin evaluation — December 2026

**Status: research evidence only; not a release approval.** This evaluation supersedes the earlier recommendation to rely on a single chronological holdout when describing temporal performance. It does not erase or replace the earlier one-shot benchmark, because that benchmark used different cut dates and an independent fit/calibration/test split.

## Protocol and scope

- Dataset: pinned third-party DLD-derived snapshot, revision `b677d16f302ae0c262102ebc73b3b1e152830e05`; SHA-256 `369fcac2ea1cca0fc9075a87eb116082718a6a8c4f7e6fc3800d7bf869810601`.
- Population: the existing eligible Dubai cohort only (residential Ready Unit/Villa transactions passing the project quality filters); target is registered transaction price in AED.
- Three **expanding-window** origins. For each, train through the date shown, calibrate split-conformal absolute residuals on the next six-month block, and evaluate on a later six-month block. No test-period observations enter fitting or calibration. Model configuration and feature set are unchanged; these are repeated temporal evaluations, not hyperparameter searches.
- Baseline: training-only median price by community × property type with the existing global-median fallback.
- Point-estimate metrics aggregate every test row for comparability. The API separately rejects any community/type pair unseen in training, so supported-pair metrics are also tabulated. Community-level aggregates are emitted only for communities with at least 100 test transactions.
- Uncertainty ranges: 1,000 moving-block bootstrap replicates, three-month consecutive calendar blocks. Each test window contains only six calendar months, so these are descriptive and fragile—not a claim of independent draws or a future guarantee.

## Results

| Origin (fit ends) | Calibration rows | Test window / rows | Baseline WAPE | Model WAPE (all) | Model WAPE (API-supported pairs) | MAE (AED) | PI80 coverage (all / supported) | Unsupported-pair share |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 2023-12-29 | 22,812 | 2024-07-01–2024-12-31 / 25,266 | 41.68% | **22.80%** | 22.78% | 414,570 | 81.90% / 81.92% | 0.087% (22 rows) |
| 2024-12-31 | 24,884 | 2025-07-01–2025-12-31 / 25,069 | 44.44% | **20.89%** | 20.83% | 397,016 | 81.75% / 81.75% | 0.303% (76 rows) |
| 2025-12-31 | 17,875 | 2026-07-01–2026-12-07 / 14,403 | 45.37% | **23.94%** | 23.85% | 415,820 | 82.09% / 82.25% | 0.201% (29 rows) |

All three test blocks beat the simple baseline materially, and all three **overall** empirical PI80 coverages exceeded 80%. Relative WAPE improvements were 45.30%, 53.00%, and 47.24% respectively. The latest test's final observed transaction date is **7 December 2026**, not 31 December: the pinned source has incomplete December coverage, and the result must not be described as a full-month/full-year test.

### Descriptive moving-block intervals

| Test origin | 95% bootstrap interval for WAPE | 95% interval for PI80 coverage | 95% interval for WAPE improvement vs baseline |
|---|---:|---:|---:|
| 2023 origin | 22.02%–23.52% | 81.23%–82.59% | 44.65%–46.03% |
| 2024 origin | 20.67%–20.93% | 81.26%–82.60% | 51.54%–54.82% |
| 2025 origin | 22.86%–24.72% | 80.65%–84.06% | 45.98%–48.99% |

These ranges condition on the test months observed and this particular block-resampling scheme. Six months is a very small number of temporal blocks; the ranges do not capture uncertainty from source coverage, future regime changes, model choices, or shifts in the eligible population.

## Geographic and support diagnostics

Overall calibration does not imply reliable intervals for every community. In the latest 2026 test, among reported communities with at least 100 rows, PI80 coverage was only **46.6% for Marsa Dubai (n=1,074)**, **39.5% for Palm Jumeirah (n=243)**, **65.4% for Al Thanyah First (n=104)**, and **69.0% for Al Thanyah Fifth (n=509)**. Those communities also had high WAPE (33.8%, 30.0%, 39.7%, and 37.4%, respectively). By contrast, several other communities were substantially better. These differences are decision-relevant and rule out treating the overall PI80 as a universal per-area guarantee.

Unsupported community/type pairs comprised 0.087%–0.303% of test rows and are rejected by the API. Their offline point metrics and intervals are reported separately in `reports/backtest/rolling_backtest.json`; they must not be used to imply that the service supports those combinations. Even among supported pairs, the geographic variation above persists.

## Interpretation and decision

**What is now supported:** on this one pinned Dubai cohort, with the documented predictors and fixed LightGBM setup, three non-overlapping future test blocks show lower WAPE than the community/type median baseline. Overall PI80 coverage was close to and slightly above nominal in each block. This is materially stronger temporal evidence than the previous single holdout.

**What remains unproven / failed:** (1) the older 2025–2026 final holdout still recorded 77.28% PI80 coverage and 26.27% WAPE and is not retrospectively “fixed” by this different protocol; (2) several important community slices in the newest test block are severely under-covered; (3) the newest 2026 block has uneven source volume and ends on December 7; (4) no calibrated per-community guarantee, independent external replication, prospective shadow test, human valuation study, decision-utility study, data-rights approval for commercial use, production security or operational acceptance has been demonstrated.

**Decision:** retain `research_only`, preserve API fail-closed defaults and abstention for unsupported pairs, and do **not** claim production readiness or certified property valuation. Before any decision-support pilot, investigate community-specific error and calibration (including coverage-aware abstention), run a complete future window after data stabilizes, and obtain an independent domain review. All claims remain Dubai-only; nothing here validates the US or any other national market.

## Reproduction

From the repository root after downloading the pinned snapshot:

```bash
uv run realestate-backtest \
  --input data/raw/dld_sales_transactions.parquet \
  --output-dir reports/backtest \
  --bootstrap-replicates 1000
```

Generated aggregate-only outputs: `rolling_backtest.json` (full origin metrics, subgroup/support diagnostics, bootstrap intervals and hashes), `rolling_backtest.csv` (origin summary), and `community_backtest.csv` (community aggregates with minimum test count 100). No row-level predictions or prices are written.

- Source-code SHA-256 recorded by run: `875b3571023aa93a48a9c432174f51180c66a88d5f9f95e818a9034b85c1c0a4`.
- Runtime: Python 3.11.18, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.1, LightGBM 4.7.0, joblib 1.6.0.
- JSON records the exact eligible row counts and cutoffs. This research run does not include or package the raw dataset or a deployable model artifact.
