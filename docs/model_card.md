# Model card — Dubai DLD ready-residential benchmark

## Identity

- **Model:** LightGBM regression on log-transformed registered price.
- **Task:** estimate a historical registered sale amount in nominal AED.
- **Versioning:** run-specific model version is a 16-character prefix of a SHA-256 over the pinned data hash, package source hash, package version, runtime versions, model parameters, training cutoff and feature contract. Inspect `reports/run/metrics.json` for full provenance. The API also checks the serialized NumPy, pandas, scikit-learn, LightGBM and joblib versions at load time; Python is recorded but not required to match exactly.
- **Owner:** open-source demonstration; no operational owner or SLA is implied.

## Intended use

Exploratory research, portfolio-level analysis and prioritisation for human review on the explicitly defined DLD-derived Dubai residential Ready cohort. This artifact is not a certified appraisal and has no evidence of suitability for mortgage, credit, tax, legal, insurance, tenant, automated offer or other consequential decisions.

## Out-of-scope use

- U.S. or any non-Dubai market.
- Rentals, listings/asking prices, Off-Plan, commercial units, land, whole buildings, or communities and community/type combinations unseen during training.
- A binding property value or guarantee of sale price.
- Automated high-impact decisions or discrimination.

## Evaluation

The latest temporal block is held out after earlier training and calibration windows; cutoffs are approximately 70/15/15 by eligible rows and never split one registration date. The checked-in [`reports/real_data_benchmark_2026-12.md`](../reports/real_data_benchmark_2026-12.md) records the executed pinned-snapshot result; a fresh run writes `reports/run/run_summary.md`. Results apply only to that data revision and code fingerprint. Required comparison: training-only community × property-type median. Metrics include WAPE, MAE, RMSE, median absolute error, MdAPE, R², empirical PI80 coverage and interval width. Subgroup results are emitted only for groups with at least 30 test rows. The generated artifact is tagged `research_only`; API prediction serving is disabled unless an operator explicitly opts into a research demonstration.

## Uncertainty

A split-conformal interval uses an absolute residual quantile from the next chronological block. Marginal coverage may fail under serial dependence, market drift or changing selection. Coverage observed on one holdout is finite-sample evidence, not a per-property guarantee or confidence interval for true market value.

## Known risks

Limited condition and unit-level data; missing bedroom attributes; regional/price mix imbalance; market drift; small-group instability; unseen-community and unseen community/type-pair extrapolation; geography may act as a sensitive proxy; third-party curation and upstream label/data errors. Human review and the ability to abstain are necessary.

## Monitoring and release gates

Track source freshness, schema changes, cohort composition, WAPE/MAE, calibration/coverage, subgroup performance, unknown-category/abstention rates and feedback/appeals. Recalibration or retraining requires a new time-based evaluation and signed review. Roll back on material deterioration or schema/provenance failure. No model version is production-approved by this card.
