# Final project review and scorecard

**Review date:** 16 December 2026  
**Scope:** repository, checked-in single-holdout benchmark, three completed rolling-origin fits/tests on the pinned snapshot, local test results, and generated run artifacts.  
**Reviewer status:** evidence-based internal assessment; not an independent audit, employer rating, legal opinion, or production certification. See [`../reports/rolling_origin_backtest_2026-12.md`](../reports/rolling_origin_backtest_2026-12.md) for the newest temporal evidence and its limits.

## Headline scores

- **Portfolio / project quality: 70/100.** A credible, reproducible Dubai-market portfolio project with real data, careful engineering and now three expanding-window evaluations. Important community-level calibration and market-transfer gaps remain.
- **Production readiness: 33/100.** **No-go.** Overall PI80 was above nominal in three six-month rolling tests, but the earlier single holdout failed (77.28%), the latest source window is incomplete, several large communities are severely under-covered, and security, operational validation, legal review and user acceptance are incomplete.
- These scores are separate. WAPE, interval coverage, or passing engineering gates is not the project score and does not imply that estimates are safe for business use.

## Portfolio score by dimension

| Dimension | Available | Score | Evidence supporting the score | Main deductions / remaining work |
|---|---:|---:|---|---|
| Business problem and decision framing | 10 | **8** | Registered sale-price target, explicit triage/human-review scope, clear non-claims and no-go framing. | No validated user workflow, decision-cost threshold, or measured business benefit. |
| Real data, provenance and rights | 10 | **7** | Real DLD-derived transaction snapshot pinned to a revision and SHA-256; cohort and sequential filter counts are documented. | The ingested file is a curated third-party release, not the authoritative DLD record; rights/terms for any commercial reuse still need formal confirmation. |
| Scientific design and cohort | 15 | **13** | Explicit eligibility rules, leakage-aware features, same-day-safe chronological splits, training-only baseline, and three expanding-window train/calibration/test origins with no test-based tuning. | Fixed model/configuration only; three six-month tests, incomplete latest-month source coverage, and no sensitivity or independent replication. |
| Evaluation and uncertainty | 15 | **11** | WAPE, MAE, RMSE, MdAPE, R², community-level errors, supported/unsupported-pair reporting, split-conformal intervals and moving-block bootstrap across three origins. | PI80 passed overall in these tests but the previous single holdout failed; substantial community undercoverage remains and bootstrap inference is limited by six months per test. |
| Engineering quality and testability | 15 | **12** | Pinned/checksummed ingestion, fail-closed cohort validation/API, compatibility fingerprints, atomic writes, and 29 passing local tests. | GitHub CI, Docker build/runtime, security, dependency scanning, load, and live integration tests were not verified. |
| Reproducibility and documentation | 10 | **9** | `uv.lock`, pinned data revision/hash, documented CLI to reproduce the rolling-origin run, source/data fingerprints, and machine-readable and human-readable reports. | Hosted CI is unrun; users must download the external snapshot; no independent reproduction by another reviewer. |
| Production readiness and governance | 10 | **3** | Research-only status, disabled-by-default predictions, abstention policy, health endpoint and operational guidance reduce accidental misuse. | No production security controls, accountable operator, live monitoring, SLA, tested rollback, legal sign-off, or human UAT. |
| US and Arab-market relevance | 10 | **3** | A real Dubai case is relevant to one Arab-region market, and the architecture explains market-specific adaptation. | UAE/Dubai only; no US dataset/model/evaluation, no cross-market validation, and no evidence supporting generalization to other Arab countries. |
| Communication and presentation | 5 | **4** | Clear English documentation, decision-focused reporting, explicit limitations and negative calibration result. | The technical package and reports are strong, but evidence remains one-market, and the repeated tests cover only six months per origin. |
| **Total** | **100** | **70** | **Strong portfolio prototype with substantial real-data, engineering and repeated temporal evaluation work.** | **Not a validated valuation product or production system.** |

## Production-readiness score by gate

| Production gate | Available | Score | Current evidence and reason for deduction |
|---|---:|---:|---|
| Temporal validity and refresh | 20 | **10** | Three non-overlapping six-month rolling test windows with expanding training cutoffs beat a training-only baseline; newest test ends 7 December 2026. Latest source coverage is incomplete and this is not a prospective deployed refresh. |
| Calibration and error tolerance | 20 | **6** | Rolling PI80 coverage was 81.75%–82.09% overall, but the prior holdout covered only 77.28%; several large communities in the latest window were covered only 39.5%–69.0%. No per-community guarantee. |
| Security, privacy and access control | 15 | **3** | Request validation and safe default are implemented, but there is no authentication, authorization, rate limiting, audit store, TLS policy, or security test. |
| Operations, monitoring and rollback | 15 | **4** | Runbook and health endpoint are present; no live monitoring, alert thresholds, incident exercise, SLA, or tested rollback. |
| Data rights and governance | 10 | **4** | Provenance, attribution and upstream license are documented; no formal rights review for intended commercial use or accountable governance owner. |
| Human workflow and user acceptance | 10 | **2** | Human review is specified as a constraint, but no domain-expert/business UAT, appeal exercise, or impact assessment is complete. |
| Deployment and reliability validation | 10 | **4** | A container definition and fail-closed API exist, but Docker was unavailable for a build test; no load or deployed-environment integration testing. |
| **Total** | **100** | **33** | **No-go for production. Research demonstration only.** |

## Results that inform—but do not determine—the score

- Pinned snapshot SHA-256: `369fcac2ea1cca0fc9075a87eb116082718a6a8c4f7e6fc3800d7bf869810601`.
- Earlier single-holdout eligible cohort: **296,288** transactions; final test: **44,421** transactions, dated 8 October 2025–7 December 2026.
- Earlier single-holdout LightGBM WAPE: **26.27%**; median-by-community/type baseline: **46.46%**; relative WAPE improvement: **43.45%** (three-month block-bootstrap descriptive 95% interval **38.24%–46.83%**). This result remains a separate historical benchmark, not a result from the new rolling-origin protocol.
- New rolling-origin test WAPEs: **22.80%**, **20.89%**, and **23.94%** across 2024 H2, 2025 H2, and 2026 H2 through **7 December**; corresponding median-baseline WAPEs **41.68%**, **44.44%**, and **45.37%**. Rolling PI80 coverages: **81.90%**, **81.75%**, and **82.09%** overall. Supported-pair results and exact cutoffs are in `reports/rolling_origin_backtest_2026-12.md` and `reports/backtest/rolling_backtest.json`.
- In the newest test, despite overall PI80 coverage of 82.09%, Marsa Dubai (n=1,074) had 46.6% coverage and Palm Jumeirah (n=243) 39.5%; this precludes a universal community-level coverage claim.
- Nominal PI80 test coverage: **77.28%** (descriptive block-bootstrap 95% interval **74.27%–79.14%**); this fails the stated 80% gate.
- The artifact is tagged `research_only`; `/predict` returns HTTP 503 unless an operator explicitly opts into a research demonstration. That opt-in is not a release approval.
- The test set includes **131 rows (0.295%)** from seven community/type pairs absent in training; their offline WAPE is 67.7% and PI80 coverage is 52.7%. The API rejects these unsupported pairs, but the headline offline score includes them.
- The benchmark is **Dubai-only**. It does not validate a US model or any other country's housing market.

## What would raise the score materially

1. **Completed in this review:** run three expanding-window origins and compare model/baseline stability; next, repeat on a later complete source window and have an independent reviewer reproduce it.
2. Rework interval calibration and demonstrate acceptable overall and community-level coverage on untouched future windows; retain abstention where evidence is insufficient. The current marginal pass does not address observed community undercoverage.
3. Fit and evaluate a refreshed artifact with a recent training cutoff before considering current-date use; no rolling-backtest model is packaged as a release artifact.
4. Obtain a written data-rights review for the intended use and commercial context.
5. Complete domain-expert and business-user UAT, including human override, appeal and adverse-impact review.
6. Add and independently test authentication/authorization, rate limits, audit policy, privacy controls, monitoring, alerting, rollback, dependency/container scans and load behavior.
7. Treat US or other Arab markets as separate projects with separately licensed data, local targets, baselines, temporal tests and uncertainty gates.
8. Have another engineer reproduce the locked run and confirm GitHub Actions and Docker behavior in their target environments.

## Interpretation

A score of 70/100 describes the **project as a portfolio artifact**, not the accuracy of a particular estimate and not the owner's ability. The separate 33/100 production score is intentionally low and evidence-based: three rolling-origin tests support good overall benchmark performance, but the earlier holdout failed interval coverage, important community slices remain under-covered, and operating controls have not been proven. Do not present the model as a certified appraisal, current-market valuation, US model, or production-ready service.
