import pandas as pd
import pytest

from realestate.backtest import rolling_origin_backtest


def _backtest_frame():
    n = 1_800
    dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "instance_date": dates,
            "price_aed": [650_000 + (i % 90) * 7_000 + (i // 365) * 20_000 for i in range(n)],
            "area_sqm": [60 + (i % 120) for i in range(n)],
            "rooms_bucket": [i % 6 for i in range(n)],
            "has_parking": [bool(i % 2) for i in range(n)],
            "area_name_en": ["Community A" if i % 2 else "Community B" for i in range(n)],
            "property_type_label": ["Unit" if i % 3 else "Villa" for i in range(n)],
        }
    )


def test_expanding_backtest_writes_auditable_aggregates(tmp_path):
    frame = _backtest_frame()
    result = rolling_origin_backtest(
        frame,
        "a" * 64,
        tmp_path,
        origins=(
            {
                "name": "small_test",
                "train_end": "2022-12-31",
                "calibration_end": "2023-06-30",
                "test_end": "2023-12-31",
            },
        ),
        bootstrap_replicates=10,
    )
    assert result["status"] == "research_only"
    origin = result["origins"][0]
    assert origin["train_n"] > origin["calibration_n"] > 100
    assert origin["test_n"] > 100
    assert origin["model_metrics"]["n"] == origin["test_n"]
    assert origin["conformal_quantile_aed"] >= 0
    assert (tmp_path / "rolling_backtest.json").is_file()
    assert (tmp_path / "rolling_backtest.csv").is_file()
    assert "predicted" not in (tmp_path / "rolling_backtest.csv").read_text()


def test_expanding_backtest_rejects_overlapping_or_small_windows(tmp_path):
    frame = _backtest_frame()
    with pytest.raises(ValueError, match="strictly increasing"):
        rolling_origin_backtest(
            frame,
            "a" * 64,
            tmp_path,
            origins=(
                {
                    "name": "invalid",
                    "train_end": "2023-06-30",
                    "calibration_end": "2023-06-30",
                    "test_end": "2023-12-31",
                },
            ),
        )
    with pytest.raises(ValueError, match="at least 100 rows"):
        rolling_origin_backtest(
            frame,
            "a" * 64,
            tmp_path,
            origins=(
                {
                    "name": "too_late",
                    "train_end": "2024-12-31",
                    "calibration_end": "2025-01-31",
                    "test_end": "2025-02-28",
                },
            ),
        )
