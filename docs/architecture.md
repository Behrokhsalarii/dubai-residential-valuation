# Architecture

```text
Pinned public snapshot (Parquet)
        │ downloader: byte count + SHA-256 + schema/row-count verification
        ▼
Source validation → sequential quality audit → explicit eligibility cohort
        │                 IDs validated for uniqueness; never used as features
        ▼
Chronological ~70/15/15 row cutoffs; same-day records never cross partitions
        ├── audit baseline: training-only community × property-type median
        └── LightGBM(log-price) → conformal calibration on next chronological block
                                      │
                        metrics + moving-block CIs + aggregated subgroup errors
                                      │
        research-only, code/data-fingerprinted artifact (atomic replacement)
                                      ▼
                FastAPI /health + schema/support validation + abstention
                 /predict returns 503 unless explicit research opt-in
```

Data acquisition is separated from modeling to enable future source adapters. A future market adapter must map its source into an explicit canonical contract (`date`, `price`, `currency`, `area`, `property_type`, `location`, quality metadata) and define its own target/cohort. **No US source adapter exists in this release.** A different market must not reuse the Dubai fit, thresholds, model weights or performance claims; it needs a separate source/license review, unit conversion, baseline, time-based evaluation, calibration and acceptance gate.

The API loads a local joblib artifact, which is executable pickle content. Only load artifacts from a trusted, reviewed build; the source-code fingerprint is a compatibility check, not a signature or security boundary. The demo has no authentication, persistence, access control, TLS termination or cloud controls and is not internet-ready. Research-mode predictions are disabled by default because the benchmark did not pass the interval-calibration gate.
