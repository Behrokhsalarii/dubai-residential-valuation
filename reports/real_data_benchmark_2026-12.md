# Real-data benchmark — pinned Dubai transaction snapshot

**Decision: NO-GO for production; research-only.** This report was generated from the pinned file described below. It records a real executed experiment, including the calibration failure and operational restriction. It is not an official DLD valuation or an independent audit of the source publisher.

## Provenance and data-quality evidence

- **Original authority:** Dubai Land Department (DLD) registered transaction data. The DLD open-data catalogue describes transactions including sales, mortgages and gifts; only registered sale records from the curated release are used as sale labels. [DLD/Dubai Pulse catalogue](https://www.dubaipulse.gov.ae/data/dld-transactions/dld_transactions-open)
- **Snapshot:** `dubairealestatedata/dubai-real-estate-sales-transactions`, revision `b677d16f302ae0c262102ebc73b3b1e152830e05`, file `dld_sales_transactions.parquet`. The release card describes the file as DLD-derived and notes the distinct sale/mortgage/gift populations. [Dataset card and terms](https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions)
- **Snapshot end:** 7 December 2026, per the upstream dataset card.
- **Integrity:** 22,991,355 bytes; 1,394,567 source records; SHA-256 `369fcac2ea1cca0fc9075a87eb116082718a6a8c4f7e6fc3800d7bf869810601`.
- **Experiment artifact:** model version `8f69731461811e73`; package `1.1.0`; source-code SHA-256 `4b1ec014c091a66a533f82e48e540e2b498fe3b8ba83cedb16a14a821c76faeb`.
- **Runtime:** Python 3.11.18; NumPy 2.4.6; pandas 2.3.3; scikit-learn 1.9.1; LightGBM 4.7.0; joblib 1.6.0.
- **Eligible cohort:** 296,288 rows after explicit source-integrity and cohort checks. IDs are unique/non-empty; no duplicates were silently dropped. The full sequential filter counts are written to `reports/run/data_quality.json` after a run.
- **Cohort:** valid non-future registration date; named community; `quality_flags == 0`; residential; Ready; Unit/Villa; area 20–1,000 m²; price above AED 10,000; room bucket missing or integer 0–5; parking flag boolean or missing; registration date on/after 2016-01-01.
- **Partition:** train 207,692 (2016-01-04 to 2024-11-11); calibration 44,175 (2024-11-12 to 2025-10-07); final test 44,421 (2025-10-08 to 2026-12-07). Cutoffs approximate 70/15/15 by eligible rows, with all same-day transactions kept together.

The repository pins and checksum-verifies this third-party processed snapshot; it does not redistribute raw data. Refer to the original authority for authoritative records and verify commercial rights before business reuse.

## Held-out results

| Model | WAPE | MAE (AED) | RMSE (AED) | Median absolute error (AED) | MdAPE | R² |
|---|---:|---:|---:|---:|---:|---:|
| Community × property-type median baseline | 46.46% | 843,682 | 1,828,119 | 385,000 | 34.0% | 0.168 |
| LightGBM on log-price | **26.27%** | **477,098** | **1,101,822** | **226,636** | **19.7%** | **0.698** |

The model reduced WAPE by **43.5% relative to the baseline** on this one locked forward-time test. A 1,000-replicate, three-month moving-block bootstrap gives 95% descriptive intervals of **24.62%–28.66%** for test WAPE and **38.24%–46.83%** for relative WAPE improvement. The confidence intervals summarize variation across a small set of observed time blocks; they do not guarantee future-market performance.

## Uncertainty: release gate failed

The nominal 80% split-conformal interval covered **77.28%** of final-test transactions; its moving-block-bootstrap 95% interval is **74.27%–79.14%**. Mean interval width is **AED 1,031,095** (calibration residual quantile AED 525,889). The observed coverage and the upper confidence bound are below the 80% target. Therefore, these ranges are not valid as reliable PI80 output and the artifact is not approved for operational decisions.

Coverage also varies materially by subgroup:

| Community (Unit) | Test n | WAPE | PI80 empirical coverage |
|---|---:|---:|---:|
| Al Barsha South Fourth | 4,980 | 27.5% | 87.7% |
| Marsa Dubai | 3,056 | 33.6% | 51.3% |
| Burj Khalifa | 1,952 | 30.8% | 47.4% |
| Al Warsan First | 1,541 | 21.6% | 98.5% |

The global residual interval is plainly not calibrated across all communities. A single “accuracy” number obscures this. Group metrics are emitted only when test `n >= 30`; no row-level actual/prediction file is written.

## Geographic support and production boundary

The training set covers 113 communities; the test contains 91. **113 test rows (0.25%) from four communities were unseen during training.** Their offline WAPE is 66.8% and PI80 coverage is 61.1% (`n=113`).

The training data covered 150 community/type pairs; the test contains 123. **Seven test pairs (131 rows, 0.295%) were not represented in training.** For those unsupported pairs, offline WAPE is 67.7% and PI80 coverage is 52.7%; seen-pair WAPE is 26.13%. The API now abstains on both unseen communities and unseen community/type pairs. Headline offline metrics include unsupported rows, so they are not identical to the API-supported population.

Training ends **11 November 2024**, while the held-out test continues through December 2026. The temporal result cannot be treated as a live December 2026 valuation model. The API enforces the fitted date range. The model artifact is tagged `research_only`; `/predict` returns HTTP 503 unless a user explicitly opts into a local research demonstration. That switch is not release approval.

## Conclusion

- **Research finding:** LightGBM beats the transparent median baseline for this specific DLD-derived, Dubai Ready-residential cohort on one chronological holdout.
- **Uncertainty gate:** **FAIL** — nominal PI80 coverage is below target overall and widely uneven by area.
- **Operational gate:** **NO-GO** — stale training horizon, no multi-origin validation, no UAT, no production security/monitoring, and commercial source rights still require confirmation.
- **Next experiment:** multiple recent rolling-origin tests; improve conditional calibration; preserve unseen-community and unseen-pair abstention; obtain domain/user/legal sign-off; add a separately rights-cleared US adapter only as its own market study.

This is intentionally an evidence-led portfolio benchmark, not a claim of universal accuracy or a certified property valuation.
