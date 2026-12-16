import json

import joblib
import pandas as pd
import pytest

from realestate.api import create_app
from realestate.model import (
    package_source_sha256,
    render_summary,
    runtime_versions,
    train_experiment,
)


def test_trained_artifact_matches_api_contract_and_is_research_only(tmp_path):
    n = 1_200
    dates = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    frame = pd.DataFrame(
        {
            "transaction_id": [f"train-{i}" for i in range(n)],
            "instance_date": dates,
            "price_aed": [600_000 + (i % 90) * 8_000 for i in range(n)],
            "area_sqm": [60 + (i % 120) for i in range(n)],
            "rooms_bucket": [i % 6 for i in range(n)],
            "has_parking": [bool(i % 2) for i in range(n)],
            "area_name_en": ["Community A" if i % 2 else "Community B" for i in range(n)],
            "property_type_label": ["Unit" if i % 3 else "Villa" for i in range(n)],
            "usage_label": "Residential",
            "reg_type_label": "Ready",
            "quality_flags": 0,
        }
    )
    malformed = frame.copy()
    malformed["rooms_bucket"] = malformed["rooms_bucket"].astype(object)
    malformed.loc[0, "rooms_bucket"] = "unknown"
    with pytest.raises(ValueError, match="Room buckets"):
        train_experiment(malformed, tmp_path / "invalid-run", "a" * 64)

    too_early = frame.copy()
    too_early.loc[0, "instance_date"] = pd.Timestamp("2015-12-31", tz="UTC")
    with pytest.raises(ValueError, match="allowed range"):
        train_experiment(too_early, tmp_path / "early-run", "a" * 64)

    output = tmp_path / "run"
    output.mkdir()
    (output / "predictions.csv").write_text("stale,private,row-level,export\n", encoding="utf-8")
    (output / "metrics.json").write_text("stale metrics", encoding="utf-8")
    (output / "run_manifest.json").write_text('{"status":"complete"}', encoding="utf-8")
    train_experiment(frame, output, "a" * 64, data_quality={"source_rows": n})

    with (output / "metrics.json").open(encoding="utf-8") as stream:
        metrics = json.load(stream)
    with (output / "data_quality.json").open(encoding="utf-8") as stream:
        data_quality = json.load(stream)
    with (output / "run_manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    assert metrics["data_sha256"] == "a" * 64
    assert data_quality["source_rows"] == n
    assert manifest["status"] == "complete"
    assert manifest["model_version"] == metrics["model_version"]
    assert "model.joblib" in manifest["artifacts"]
    no_bootstrap = json.loads(json.dumps(metrics))
    no_bootstrap["uncertainty"]["moving_block_bootstrap_95ci"] = {
        "status": "not_computed",
        "reason": "test fixture",
    }
    summary = render_summary(no_bootstrap)
    assert "Bootstrap intervals not computed: test fixture." in summary
    assert "nan" not in summary.lower()

    zero_baseline = json.loads(json.dumps(metrics))
    zero_baseline["models"]["community_type_median_baseline"]["wape"] = 0.0
    zero_baseline["uncertainty"]["moving_block_bootstrap_95ci"]["intervals"] = {
        "wape": [0.2, 0.3],
        "wape_improvement_vs_baseline": None,
    }
    zero_baseline_summary = render_summary(zero_baseline)
    assert "Relative WAPE improvement is undefined" in zero_baseline_summary
    assert "nan" not in zero_baseline_summary.lower()

    bundle = joblib.load(output / "model.joblib")
    assert bundle["metadata"]["package_version"] == "1.1.0"
    assert bundle["metadata"]["source_code_sha256"] == package_source_sha256()
    assert bundle["metadata"]["runtime_versions"] == runtime_versions()
    assert bundle["metadata"]["release_status"] == "research_only"
    assert bundle["supported_area_type_pairs"]
    assert not (output / "predictions.csv").exists()
    assert (output / "monthly_subgroup_metrics.csv").exists()

    app = create_app(output / "model.joblib")
    assert app.title.startswith("Dubai Residential")
