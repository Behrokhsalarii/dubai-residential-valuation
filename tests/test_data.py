import io

import pandas as pd
import pytest

from realestate.data import (
    REQUIRED_COLUMNS,
    download_dataset,
    population_audit,
    prepare_population,
    read_source,
    sha256_file,
    verify_snapshot,
)
from realestate.model import (
    build_features,
    chronological_split,
    metrics,
    moving_block_bootstrap,
    wape,
)


def sample_rows(n=1200):
    dates = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "transaction_id": [f"tx-{i}" for i in range(n)],
            "instance_date": dates,
            "reg_type_label": "Ready",
            "area_name_en": ["Community A" if i % 2 else "Community B" for i in range(n)],
            "property_type_label": ["Unit" if i % 3 else "Villa" for i in range(n)],
            "usage_label": "Residential",
            "rooms_bucket": [i % 5 for i in range(n)],
            "has_parking": [bool(i % 2) for i in range(n)],
            "area_sqm": [70 + i % 80 for i in range(n)],
            "price_aed": [500_000 + i * 100 for i in range(n)],
            "quality_flags": 0,
        }
    )


def test_schema_has_expected_nonempty_contract():
    assert "price_aed" in REQUIRED_COLUMNS
    assert "transaction_id" in REQUIRED_COLUMNS


def test_population_filters_and_sorts_without_leaking_ids_to_features():
    frame = sample_rows(1200)
    frame.loc[0, "quality_flags"] = 4
    frame.loc[1, "usage_label"] = "Commercial"
    frame.loc[2, "reg_type_label"] = "Off-Plan"
    frame.loc[3, "area_sqm"] = 2
    population = prepare_population(frame)
    assert len(population) == 1196
    assert population.instance_date.is_monotonic_increasing
    features = build_features(population.head(5))
    assert "transaction_id" not in features
    assert "price_aed" not in features
    assert features.area_sqm.notna().all()


def test_read_source_preserves_malformed_room_value_for_audit(tmp_path):
    frame = sample_rows(20)
    frame["rooms_bucket"] = frame["rooms_bucket"].astype("string")
    frame.loc[0, "rooms_bucket"] = "unknown"
    path = tmp_path / "mixed-schema.parquet"
    frame.to_parquet(path, index=False)
    loaded = read_source(path)
    assert population_audit(loaded)["after_valid_rooms_bucket"] == 19


def test_population_excludes_malformed_rooms_and_non_boolean_parking():
    frame = sample_rows(20)
    frame["rooms_bucket"] = frame["rooms_bucket"].astype(object)
    frame["has_parking"] = frame["has_parking"].astype(object)
    frame.loc[0, "rooms_bucket"] = "not-a-room-count"
    frame.loc[1, "has_parking"] = 1
    audit = population_audit(frame)
    assert audit["eligible_rows"] == 18
    assert audit["after_valid_rooms_bucket"] == 19
    assert audit["after_valid_parking_flag"] == 18


def test_population_audit_is_sequential_and_duplicate_ids_fail():
    frame = sample_rows(20)
    frame.loc[0, "quality_flags"] = 1
    audit = population_audit(frame)
    assert audit["source_rows"] == 20
    assert audit["eligible_rows"] == 19
    assert audit["excluded_rows"] == 1
    frame.loc[1, "transaction_id"] = frame.loc[2, "transaction_id"]
    with pytest.raises(ValueError, match="duplicate transaction IDs"):
        population_audit(frame)


def test_snapshot_integrity_is_checked(tmp_path, monkeypatch):
    import realestate.data as data_module

    path = tmp_path / "snapshot.parquet"
    sample_rows(2).to_parquet(path, index=False)
    monkeypatch.setattr(data_module, "EXPECTED_BYTES", path.stat().st_size)
    monkeypatch.setattr(data_module, "EXPECTED_ROWS", 2)
    monkeypatch.setattr(data_module, "EXPECTED_SHA256", sha256_file(path))
    verified = verify_snapshot(path)
    assert verified["rows"] == 2
    assert verified["sha256"] == sha256_file(path)
    monkeypatch.setattr(data_module, "EXPECTED_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_snapshot(path)


def test_download_is_atomic_and_refuses_checksum_mismatch(tmp_path, monkeypatch):
    import realestate.data as data_module

    source = io.BytesIO()
    sample_rows(2).to_parquet(source, index=False)
    payload = source.getvalue()
    destination = tmp_path / "snapshot.parquet"
    destination.write_bytes(b"old verified file")

    class FakeResponse:
        headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield payload

    monkeypatch.setattr(data_module, "EXPECTED_BYTES", len(payload))
    monkeypatch.setattr(data_module, "EXPECTED_ROWS", 2)
    monkeypatch.setattr(data_module, "EXPECTED_SHA256", "0" * 64)
    monkeypatch.setattr(data_module.requests, "get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_dataset(destination)
    assert destination.read_bytes() == b"old verified file"
    assert list(tmp_path.glob("*.part")) == []


def test_download_stops_if_stream_exceeds_pinned_size(tmp_path, monkeypatch):
    import realestate.data as data_module

    destination = tmp_path / "snapshot.parquet"
    destination.write_bytes(b"existing-file")

    class OversizedResponse:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield b"x" * 101

    monkeypatch.setattr(data_module, "EXPECTED_BYTES", 100)
    monkeypatch.setattr(data_module.requests, "get", lambda *args, **kwargs: OversizedResponse())
    with pytest.raises(ValueError, match="exceeded the pinned snapshot size"):
        download_dataset(destination)
    assert destination.read_bytes() == b"existing-file"
    assert list(tmp_path.glob("*.part")) == []


def test_split_is_temporal_and_non_overlapping():
    split = chronological_split(sample_rows(1200))
    assert split.train.instance_date.max() < split.calibration.instance_date.min()
    assert split.calibration.instance_date.max() < split.test.instance_date.min()
    assert len(split.train) + len(split.calibration) + len(split.test) == 1200
    assert len(split.train) / 1200 == pytest.approx(0.70, abs=0.01)
    assert len(split.calibration) / 1200 == pytest.approx(0.15, abs=0.01)


def test_split_keeps_intraday_transactions_on_one_calendar_date_together():
    frame = sample_rows(1_200)
    target_day = frame.loc[839, "instance_date"].normalize()
    frame.loc[839, "instance_date"] = target_day + pd.Timedelta(hours=1)
    duplicate = frame.loc[[839]].copy()
    duplicate.loc[:, "transaction_id"] = "same-day-extra"
    duplicate.loc[:, "instance_date"] = target_day + pd.Timedelta(hours=23)
    frame = pd.concat([frame, duplicate], ignore_index=True)

    split = chronological_split(frame)
    per_partition = [
        int((part.instance_date.dt.normalize() == target_day).sum())
        for part in (split.train, split.calibration, split.test)
    ]
    assert sorted(per_partition) == [0, 0, 2]


def test_monthly_block_bootstrap_reports_interval():
    dates = pd.Series(pd.date_range("2024-01-01", periods=240, freq="D", tz="UTC"))
    actual = pd.Series(range(100_000, 100_240), dtype=float).to_numpy()
    predicted = actual * 1.05
    interval = moving_block_bootstrap(
        actual,
        predicted,
        predicted - 10_000,
        predicted + 10_000,
        dates,
        actual * 1.10,
        replicates=30,
    )
    assert interval["status"] == "computed"
    assert interval["number_of_test_months"] == 8
    assert interval["intervals"]["wape"][0] <= interval["intervals"]["wape"][1]

    perfect_baseline = moving_block_bootstrap(
        actual,
        predicted,
        predicted - 10_000,
        predicted + 10_000,
        dates,
        actual,
        replicates=30,
    )
    assert perfect_baseline["intervals"]["wape_improvement_vs_baseline"] is None


def test_metrics_are_finite_and_wape_definition():
    actual = [100.0, 200.0]
    predicted = [90.0, 220.0]
    assert wape(actual, predicted) == pytest.approx(30 / 300)
    out = metrics(actual, predicted, [80, 190], [100, 230])
    assert out["n"] == 2
    assert out["pi_80_empirical_coverage"] == 1.0
    assert out["mae_aed"] == 15.0
