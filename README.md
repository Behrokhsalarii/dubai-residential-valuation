# Market-Specific Residential Valuation — Dubai DLD

**A reproducible, time-aware property-price benchmarking and decision-support system built on registered Dubai sale transactions.**

> **What this is:** a research-grade, end-to-end demonstration of how a real-estate analytics team can turn government-recorded sales into a tested, uncertainty-aware estimate and a reviewable API.  
> **What this is not:** an appraisal, a live-market guarantee, investment advice, or a model validated for the United States or any market outside the stated Dubai population.

**CI:** GitHub Actions on push and pull request (`.github/workflows/ci.yml`).

## The business question

For **completed, residential apartments and villas registered in Dubai**, how well can a model estimate the registered sale price (AED) using only fields available in the transaction record—and how does that error change across time, communities and property types? The intended use is **triage and portfolio-level decision support** (e.g., prioritising human review), not setting a binding offer or replacing a licensed valuer.

This is deliberately **market-specific**. A US sale price and a Dubai DLD transaction are not interchangeable labels: currency, legal process, property definitions, geography, disclosure, and price formation differ. Data acquisition and modeling are separated to make a future market adapter possible, but **only the Dubai source and population are implemented and evaluated in this release**. The US section in the roadmap describes a separately licensed/verified extension; it is not a claim of US model performance.

## Why this dataset is meaningfully real

The project uses registered transactions derived from the Dubai Land Department (DLD), not simulated prices or scraped asking prices. The source release contains one row per registered sale and includes dates, community, property category, registered area, price in AED and quality flags. Mortgages and gifts are not sale prices and are not used as labels. Data is downloaded on demand; no large third-party data file is committed.

- **Original authority:** Dubai Land Department, Real Estate Data / open-data records: <https://dubailand.gov.ae/en/open-data/real-estate-data/>
- **Reproducible snapshot used by the downloader:** `dubairealestatedata/dubai-real-estate-sales-transactions`, Parquet release pinned by revision in `src/realestate/data.py` (a curated, documented release derived from DLD data).
- **Attribution:** Dubai Real Estate Data, based on Dubai Land Department open data. See [DATA_LICENSE.md](DATA_LICENSE.md) and the upstream [dataset card](https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions).
- This derived snapshot is **not the DLD's official record**. Use DLD for authoritative verification. Its field definitions, refresh date and known limitations are documented upstream and in `docs/data_card.md`.

## Research design at a glance

| Design choice | Rationale |
|---|---|
| Target: `price_aed` | The registered transaction amount is a real outcome; not an asking-price proxy. |
| Population: valid IDs/dates, named community, residential `Unit` / `Villa`, `Ready`, `quality_flags == 0` | Excludes ambiguous identifiers, unusable geography, other property types, off-plan procedure and flagged records. |
| Predictors: registered area, DLD community, property type, rooms bucket, parking, calendar features | Keeps the model aligned to fields present in the source; no target-derived feature, transaction ID, project/building name, or post-sale information. |
| Chronological train / calibration / test, plus three expanding-window backtest origins | Prevents random future leakage and tests stability across three later six-month windows with each model/calibrator frozen before its test block. |
| Baseline: historical median by community × type, with training-only fallback | Tests whether the learned model adds value beyond a simple, auditable benchmark. |
| Model: LightGBM on log-price | Nonlinear tree baseline suitable for mixed tabular data; log target reduces domination by extreme price scale. |
| Uncertainty: split-conformal absolute-residual interval | Calibrated only on the time-ordered calibration window; empirical test coverage and interval width are reported, not assumed. |
| Reporting: WAPE, MAE, RMSE, MdAPE, R², interval coverage/width and subgroup errors | Captures money-weighted business error, typical error, fit, calibration and unequal subgroup performance. |

All preprocessing and cutoffs are explicit. The existing single-holdout benchmark is at `reports/real_data_benchmark_2026-12.md`; the new three-origin walk-forward results and interpretation are at `reports/rolling_origin_backtest_2026-12.md`. Reproduce the benchmark with `realestate-backtest`; it writes aggregate-only origin and community metrics under `reports/backtest/`, including data/source fingerprints, cut dates and software versions.

## Quickstart

Python 3.11+ and the `uv` package manager are required. Install `uv` using the method for your operating system in the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/), then from the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
# Exact dependency resolution via committed uv.lock
uv sync --locked --extra dev

# Download the pinned real-data snapshot (about 23 MB; needs internet)
uv run realestate-data

# Run tests, the three-origin temporal backtest, then the final single-holdout experiment
uv run pytest
uv run realestate-backtest --input data/raw/dld_sales_transactions.parquet --output-dir reports/backtest --bootstrap-replicates 1000
uv run realestate-train --input data/raw/dld_sales_transactions.parquet --output-dir reports/run

# Launch the model API after training
uv run realestate-serve --model reports/run/model.joblib --host 127.0.0.1 --port 8000 --allow-research
```

The model fails the nominal 80% interval-calibration gate, so `/predict` is **disabled by default** and returns HTTP 503. `--allow-research` is an explicit opt-in for a local demonstration only; it does not convert the artifact into an approved model. `/health` exposes `model_status` and prediction availability. Interactive OpenAPI docs: `http://localhost:8000/docs`.

Container build/run (mount the reviewed artifact read-only):

```bash
docker build -t dubai-valuation:local .
docker run --rm -p 8000:8000 \\
  -v "$PWD/reports/run/model.joblib:/app/model.joblib:ro" \\
  dubai-valuation:local realestate-serve --model /app/model.joblib --host 0.0.0.0 --port 8000 --allow-research
```

`--allow-research` is required only to demo the research artifact; omit it for a deployment, where the API will correctly refuse predictions until a separately approved artifact is implemented.

Example request (values are illustrative input only, not a claimed valuation):

```bash
curl -X POST http://localhost:8000/predict \\
  -H 'Content-Type: application/json' \\
  -d '{"area_sqm": 110, "area_name_en": "Business Bay", "property_type_label": "Unit", "rooms_bucket": 2, "has_parking": true, "instance_date": "2023-06-15"}'
```

The example date is deliberately within the benchmark model's fitted horizon; dates after the train cutoff are rejected until a newly evaluated model is produced. The API returns AED point estimate, an empirical prediction interval, model/data metadata, and a clear human-review disclaimer. It refuses dates outside the fitted range, unseen communities or community/type combinations, unsupported categories and implausible area inputs rather than silently guessing.

**Current verification:** the locked Python 3.11.18 environment passed `ruff check`, explicit `E501` checks and **29 tests**; both the final training pipeline and three-origin backtest ran against the pinned real-data snapshot. The backtest measured WAPE of 20.89%–23.94% and overall PI80 coverage of 81.75%–82.09%, while some large communities remained far below 80% coverage. This does not mean GitHub-hosted CI has run or approve the model for production.

## Publish to GitHub

The ZIP intentionally excludes the raw transaction file and locally generated model artifacts. After extracting it, create an empty repository on GitHub (do not add a second README/license there), then:

```bash
cd property-valuation
git init
git add .
git status --short  # confirm no data/raw/*.parquet, model.joblib, secrets or personal data
git commit -m "Build reproducible Dubai residential valuation benchmark"
git branch -M main
git remote add origin https://github.com/<your-account>/market-specific-residential-valuation.git
git push -u origin main
```

Replace the remote URL with your own repository. In the GitHub repository, confirm the Actions workflow runs before sharing; the local workspace cannot run GitHub-hosted CI on your behalf.

## Repository map

```text
src/realestate/        ingestion, validation, feature contract, training, API, CLI
 tests/                 deterministic unit and API contract tests
 docs/                  data card, methodology, model card, deployment/runbook
 reports/               checked-in benchmark plus generated local outputs
 .github/workflows/     CI quality gates
 Dockerfile             non-root container for API
 pyproject.toml         pinned-compatible package/dependency metadata
```

## What a real run writes

`reports/run/` contains:

- `data_quality.json`: sequential row counts at each cohort filter and source-duplicate checks;
- `metrics.json`: held-out metrics, cutoff dates, sample sizes, data fingerprint, versions and model settings;
- `subgroup_metrics.csv`: error by community and property type, with small-group suppression;
- `monthly_subgroup_metrics.csv`: month × community × property-type error aggregates, emitted only for groups with at least 30 transactions; no row-level prices or predictions are written to disk;
- `model.joblib`: fitted model plus conformal calibration quantile and input schema;
- `run_summary.md`: a concise evidence-led report including limitations;
- `run_manifest.json`: written last as a completion marker with SHA-256 hashes for the run outputs; absence means the run did not finish cleanly.

Generated model/data files are excluded from Git by `.gitignore`. The separate rolling-origin command writes aggregate-only files to `reports/backtest/`: `rolling_backtest.json`, `rolling_backtest.csv`, and `community_backtest.csv` (communities with at least 100 test rows). Keep a model artifact in a versioned artifact store or GitHub Release only after reviewing data licensing, reproducibility, model card and release gates. The single-holdout benchmark and new [December 2026 rolling-origin report](reports/rolling_origin_backtest_2026-12.md) record distinct protocols; the older holdout's calibration failure remains part of the evidence.

## Final project review

See [`docs/assessment.md`](docs/assessment.md) for the evidence-based scorecard by dimension, a separate production-readiness score, and the reasons this artifact remains research-only. Current scores: portfolio/project quality **70/100**; production readiness **33/100 (no-go)**.

## Reproducibility and quality gates

- Fixed seeds and pinned upstream revision; SHA-256 for the downloaded file.
- UTC timestamps and explicit date cutoffs.
- Split by registered transaction date; preprocessing mappings are learned from training data only.
- `pytest`, `ruff`, and GitHub Actions on Python 3.11/3.12.
- No network access is required by unit tests; data access is an explicit, separate command.
- Input validation, API health checks, a model card, a data card and an operational runbook.

For an exact run, save the console output, `metrics.json`, `pip freeze`, Python version, source revision and the downloaded file hash. Upstream data may be refreshed; a new snapshot is a new experiment, not a reproduction of an old result.

## Known limitations / production boundary

1. **Coverage:** Dubai only, one source release, and only DLD-recorded, completed residential unit/villa transactions passing upstream quality flags.
2. **Selection:** excluded rows are not random; the model does not describe off-plan, land, whole buildings, commercial property, unregistered sales, rentals or asking prices.
3. **Missing property details:** condition, renovation, view, floor, exact unit identity and verified built-up area are not reliably represented. Area/community medians can hide substantial within-area differences.
4. **Temporal drift:** Dubai prices and procedure mixes change. Historical holdout performance is not a forward guarantee. Monitor monthly and retrain only under review.
5. **Geographic leakage/generalisation:** communities or community/type pairs seen in training do not establish performance for unsupported pairs. The API abstains on either; offline headline metrics still include unsupported test rows, which are separately reported.
6. **Uncertainty:** split-conformal coverage is marginal under exchangeability; time dependence and drift can break it. Empirical coverage on one holdout is noisy. This interval is not a confidence interval for a property's true value.
7. **Fairness and harm:** geography can proxy for protected or socioeconomic groups. No individual credit, housing access, tenant screening, or automated buying/selling decisions. Human review, appeal and local legal review are mandatory before any consequential use.
8. **US market:** no US data or US model evaluation is included. Add a distinct, rights-cleared source adapter, currency/units, target definition and temporal validation before claiming US readiness.

## Roadmap (honest, gated)

- [ ] Add official DLD source API adapter when access terms, schema and stable pagination are verified.
- [ ] Add US source adapter only after data rights and transaction-vs-index target are established (e.g. a public county assessor extract with explicit reuse rights); train and validate a separate US model.
- [x] Three-origin walk-forward evaluation and moving-block bootstrap uncertainty (research evidence; six months per test).
- [ ] Repeat on a later complete source window and conduct independent reproduction.
- [ ] Community-aware calibration/abstention and monitoring for data freshness, population shift, subgroup error and abstention rates.
- [ ] Human-review workflow, audit trail, access controls, model registry and rollback.
- [ ] Container scan, load test, and cloud deployment after a real operational owner and SLA are defined.

## Citation

> Dubai Real Estate Data (dubairealestatedata.com), based on Dubai Land Department open data. Snapshot and file hash are recorded in each run report. See `DATA_LICENSE.md` for license and attribution details.

## License

Code: MIT, see [LICENSE](LICENSE). Dataset: separately licensed; see [DATA_LICENSE.md](DATA_LICENSE.md). Code license does not grant rights to source data.
