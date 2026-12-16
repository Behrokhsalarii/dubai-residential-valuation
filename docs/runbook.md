# Operational runbook

## Local research run

1. Install `uv`, then create the locked environment with `uv sync --locked --extra dev`.
2. Run `realestate-data`; retain the printed revision and SHA-256. Inspect file size and terms.
3. Run `pytest` and `ruff check .` before training.
4. Run `realestate-train --input ... --output-dir reports/run`.
5. Confirm `run_manifest.json` exists and says `status: complete`; verify its artifact hashes before relying on the run. Inspect the summary, metrics, subgroup coverage, cutoffs, row counts and unknown categories. Compare against baseline and check that test dates are strictly later than training/calibration.
6. Do not deploy if any business-defined acceptance gate is unmet. Make the report visible to the model owner, property subject-matter expert, privacy/security and legal reviewers.

## API

The current artifact is tagged `research_only`, so prediction serving is disabled unless a local user explicitly supplies `realestate-serve --model reports/run/model.joblib --allow-research`. This opt-in is for demonstration, not deployment approval. `GET /health` exposes the model status and whether prediction is enabled; health is liveness only and does not establish model quality. `POST /predict` rejects unseen categories, unseen community/type pairs and dates outside the fitted horizon. A 422 is an intentional abstention, not a service error. The endpoint rejects invalid input rather than clamping or silently imputing.

The Docker image does not embed a trained model. After a local research run, build and mount the trusted artifact read-only:

```sh
docker build -t residential-valuation:research .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/reports/run/model.joblib:/app/model.joblib:ro" \
  residential-valuation:research
```

Predictions remain disabled in that container unless the explicit `--allow-research` flag is added to the container command; doing so is only for a local demonstration. Docker engine/image build and container behavior have not been validated in this workspace.

## Monitoring (production extension)

Log only approved, minimal fields: model/data version, request timestamp, schema validation status, prediction and interval, area/type bucket, latency and abstention reason. Do not log raw identifiers or precise property details unless separately approved. Once outcome labels mature, monitor monthly:

- data freshness and data/schema quality;
- categorical and numeric distribution shift;
- delayed-label WAPE, MAE and baseline-relative performance;
- PI80 empirical coverage and width overall and for large approved groups;
- unknown-category and abstention rates;
- human override, complaint and appeal rates.

Thresholds must be set with the business owner before deployment. A PSI warning alone does not prove model harm or failure; investigate cause and label quality.

## Incident / rollback

1. Stop automated downstream use; leave the model as read-only only if the incident owner approves.
2. Preserve artifact hash, logs, data snapshot revision, monitoring charts and the affected model version.
3. Check source schema, data freshness, unseen geography, target mix, temporal drift, calibration and API validation.
4. Route affected cases to the established professional human process; inform users when policy requires.
5. Roll back to the last reviewed artifact or disable predictions. Never silently substitute a new model.
6. Document root cause, impact, corrective action, owner, due date and review; require a fresh acceptance review before resuming.

## Security boundary

The bundled API is a local demonstration: no authentication, authorisation, rate limits, audit storage, TLS termination, PII policy, secrets management or production observability. Do not expose it to the public internet without implementing and independently reviewing these controls.
