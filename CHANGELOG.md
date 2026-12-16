# Changelog

## Unreleased — rolling-origin evidence and report update

- Added an expanding-window backtest CLI with three sequential train/calibration/test origins, training-only median comparison, split-conformal calibration, supported/unsupported pair evaluation, and community aggregates.
- Added descriptive three-month moving-block uncertainty intervals, machine-readable JSON/CSV output, source fingerprints, and synthetic tests for window integrity and output behavior.
- Ran the full pinned-data backtest: overall WAPE 20.89%–23.94%, overall PI80 coverage 81.75%–82.09%; large-community undercoverage and partial December 2026 source coverage remain explicit no-go considerations.
- Updated the assessor-style rubric to portfolio/project quality 70/100 and production readiness 33/100; research-only API defaults remain unchanged.

## 1.1.0 — audit and hardening

- Added immutable snapshot byte-count, row-count and SHA-256 verification before training; downloads are staged and atomically installed.
- Added sequential data-quality/filter counts and fail-closed duplicate-ID handling; removed silent deduplication.
- Added row-count-based chronological cutoffs while keeping all same-day transactions in one partition.
- Replaced month-wise independent resampling with a 3-month moving-block bootstrap; report limits remain explicit.
- Added stricter training-cohort invariants, calendar-day split normalization, feature/input validation and bounded LightGBM threading.
- Added a source/data/runtime/parameter-aware model version and runtime compatibility checks when loading artifacts.
- Added a streaming download size cap, stale-run artifact cleanup, a completion manifest, and fail-closed checks for unsupported community/type pairs.
- Removed row-level predictions from generated reports; write only subgroup aggregates with a minimum group size.
- Marked generated artifacts `research_only`; API prediction is disabled by default and requires explicit local opt-in. API binds to loopback by default.
- Added input artifact compatibility checks, strict request validation and tests for failure/abstention paths.
- Refreshed the real-data experiment report and added data-quality evidence.

## 1.0.0 — initial benchmark

- End-to-end Dubai DLD-derived snapshot ingestion, temporal model benchmark, API skeleton, tests and documentation.
