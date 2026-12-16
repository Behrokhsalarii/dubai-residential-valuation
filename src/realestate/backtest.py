"""Expanding-window backtests for evaluating temporal stability across market periods."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .model import (
    CATEGORICAL,
    _atomic_write_text,
    _baseline_predict,
    build_features,
    make_model,
    metrics,
    moving_block_bootstrap,
    package_source_sha256,
    runtime_versions,
    wape,
)

DEFAULT_ORIGINS = (
    {
        "name": "origin_2023",
        "train_end": "2023-12-31",
        "calibration_end": "2024-06-30",
        "test_end": "2024-12-31",
    },
    {
        "name": "origin_2024",
        "train_end": "2024-12-31",
        "calibration_end": "2025-06-30",
        "test_end": "2025-12-31",
    },
    {
        "name": "origin_2025",
        "train_end": "2025-12-31",
        "calibration_end": "2026-06-30",
        "test_end": "2026-12-31",
    },
)


def rolling_origin_backtest(
    frame: pd.DataFrame,
    data_hash: str,
    output_dir: str | Path,
    *,
    origins: tuple[dict[str, str], ...] = DEFAULT_ORIGINS,
    bootstrap_replicates: int = 1_000,
) -> dict:
    """Fit separate models at fixed historical cutoffs; never tune on a future block.

    Each origin trains on all eligible observations through ``train_end``, calibrates
    on the next block through ``calibration_end``, and evaluates only the subsequent
    test block through ``test_end``. Outputs contain aggregates, never row-level data.
    """
    if (
        not isinstance(data_hash, str)
        or len(data_hash) != 64
        or any(character not in "0123456789abcdef" for character in data_hash)
    ):
        raise ValueError("data_hash must be a lowercase SHA-256 hex digest")
    if frame.empty:
        raise ValueError("Backtest frame must not be empty")
    if not origins:
        raise ValueError("At least one rolling origin is required")
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be a positive integer")
    required = {
        "instance_date",
        "price_aed",
        "area_sqm",
        "rooms_bucket",
        "has_parking",
        "area_name_en",
        "property_type_label",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Backtest frame is missing required columns: {sorted(missing)}")

    data = frame.copy()
    data["instance_date"] = pd.to_datetime(data["instance_date"], errors="coerce", utc=True)
    data["price_aed"] = pd.to_numeric(data["price_aed"], errors="coerce")
    data["instance_date"] = data["instance_date"].dt.normalize()
    if data["instance_date"].isna().any() or data["price_aed"].isna().any():
        raise ValueError("Backtest dates and targets must be valid and non-missing")
    if (data["price_aed"] <= 0).any() or not np.isfinite(data["price_aed"]).all():
        raise ValueError("Backtest targets must be finite, positive registered prices")

    normalized_origins = []
    prior_test_end = None
    for origin in origins:
        if set(origin) != {"name", "train_end", "calibration_end", "test_end"}:
            raise ValueError(
                "Each origin must define exactly name/train_end/calibration_end/test_end"
            )
        if not isinstance(origin["name"], str) or not origin["name"].strip():
            raise ValueError("Each rolling origin requires a non-empty name")
        train_end, calibration_end, test_end = [
            pd.to_datetime(origin[key], errors="coerce", utc=True).normalize()
            for key in ("train_end", "calibration_end", "test_end")
        ]
        if pd.isna(train_end) or pd.isna(calibration_end) or pd.isna(test_end):
            raise ValueError(f"Origin {origin['name']} contains an invalid cutoff date")
        if not train_end < calibration_end < test_end:
            raise ValueError(f"Origin {origin['name']} cutoffs must be strictly increasing")
        if prior_test_end is not None and train_end < prior_test_end:
            raise ValueError("Rolling origins overlap or are not ordered chronologically")
        normalized_origins.append((origin["name"], train_end, calibration_end, test_end))
        prior_test_end = test_end

    results = []
    for name, train_end, calibration_end, test_end in normalized_origins:
        train = data.loc[data.instance_date <= train_end].copy()
        calibration = data.loc[
            (data.instance_date > train_end) & (data.instance_date <= calibration_end)
        ].copy()
        test = data.loc[
            (data.instance_date > calibration_end) & (data.instance_date <= test_end)
        ].copy()
        if min(len(train), len(calibration), len(test)) < 100:
            raise ValueError(
                f"Origin {name} requires at least 100 rows in train, calibration, and test"
            )
        if train.instance_date.max() >= calibration.instance_date.min() or (
            calibration.instance_date.max() >= test.instance_date.min()
        ):
            raise ValueError(f"Origin {name} has overlapping date partitions")

        x_train, x_calibration, x_test = (
            build_features(part) for part in (train, calibration, test)
        )
        category_levels = {
            column: [str(value) for value in x_train[column].cat.categories]
            for column in CATEGORICAL
        }
        for matrix in (x_calibration, x_test):
            for column in CATEGORICAL:
                matrix[column] = pd.Categorical(
                    matrix[column].astype(str), categories=category_levels[column]
                )

        y_train = train.price_aed.to_numpy(dtype=float)
        y_calibration = calibration.price_aed.to_numpy(dtype=float)
        y_test = test.price_aed.to_numpy(dtype=float)
        model = make_model()
        model.fit(x_train, np.log1p(y_train), categorical_feature=CATEGORICAL)
        with np.errstate(over="ignore", invalid="ignore"):
            calibration_prediction = np.expm1(model.predict(x_calibration))
            prediction = np.expm1(model.predict(x_test))
        if not np.isfinite(calibration_prediction).all() or not np.isfinite(prediction).all():
            raise ValueError(f"Origin {name} produced non-finite price predictions")
        calibration_prediction = np.maximum(0, calibration_prediction)
        prediction = np.maximum(0, prediction)
        residuals = np.abs(y_calibration - calibration_prediction)
        rank = min(len(residuals), int(np.ceil((len(residuals) + 1) * 0.80)))
        conformal_quantile = float(np.partition(residuals, rank - 1)[rank - 1])
        lower = np.maximum(0, prediction - conformal_quantile)
        upper = prediction + conformal_quantile
        baseline = _baseline_predict(train, test)
        test_metrics = metrics(y_test, prediction, lower, upper)
        baseline_metrics = metrics(y_test, baseline)
        baseline_wape = baseline_metrics["wape"]
        improvement = (
            100 * (baseline_wape - test_metrics["wape"]) / baseline_wape if baseline_wape else None
        )
        bootstrap = moving_block_bootstrap(
            y_test,
            prediction,
            lower,
            upper,
            test.instance_date,
            baseline,
            replicates=bootstrap_replicates,
        )

        supported_pairs = set(
            zip(
                train.area_name_en.astype(str),
                train.property_type_label.astype(str),
                strict=True,
            )
        )
        test_pairs = list(
            zip(
                test.area_name_en.astype(str),
                test.property_type_label.astype(str),
                strict=True,
            )
        )
        supported_mask = np.array([pair in supported_pairs for pair in test_pairs], dtype=bool)
        unsupported_count = int((~supported_mask).sum())
        unsupported_metrics = (
            metrics(
                y_test[~supported_mask],
                prediction[~supported_mask],
                lower[~supported_mask],
                upper[~supported_mask],
            )
            if unsupported_count >= 2
            else None
        )
        supported_metrics = (
            metrics(
                y_test[supported_mask],
                prediction[supported_mask],
                lower[supported_mask],
                upper[supported_mask],
            )
            if int(supported_mask.sum()) >= 2
            else None
        )
        community_rows = []
        for community, indexes in test.groupby("area_name_en", sort=True).groups.items():
            positions = test.index.get_indexer(indexes)
            if len(positions) < 100:
                continue
            community_rows.append(
                {
                    "community": str(community),
                    "n": int(len(positions)),
                    "baseline_wape": wape(y_test[positions], baseline[positions]),
                    "model_metrics": metrics(
                        y_test[positions], prediction[positions], lower[positions], upper[positions]
                    ),
                }
            )
        results.append(
            {
                "name": name,
                "train_start": train.instance_date.min().date().isoformat(),
                "train_end": train.instance_date.max().date().isoformat(),
                "calibration_start": calibration.instance_date.min().date().isoformat(),
                "calibration_end": calibration.instance_date.max().date().isoformat(),
                "test_start": test.instance_date.min().date().isoformat(),
                "test_end": test.instance_date.max().date().isoformat(),
                "train_n": len(train),
                "calibration_n": len(calibration),
                "test_n": len(test),
                "baseline_metrics": baseline_metrics,
                "model_metrics": test_metrics,
                "relative_wape_improvement_percent": improvement,
                "conformal_quantile_aed": conformal_quantile,
                "unsupported_area_type_rows": unsupported_count,
                "unsupported_area_type_fraction": float((~supported_mask).mean()),
                "unsupported_area_type_metrics": unsupported_metrics,
                "supported_area_type_metrics": supported_metrics,
                "community_metrics_min_100_rows": community_rows,
                "moving_block_bootstrap_95ci": bootstrap,
            }
        )

    source_hash = package_source_sha256()
    result = {
        "project": "Market-Specific Residential Valuation — Dubai DLD",
        "status": "research_only",
        "dataset_revision": "b677d16f302ae0c262102ebc73b3b1e152830e05",
        "data_sha256": data_hash,
        "source_code_sha256": source_hash,
        "package_version": __import__("realestate").__version__,
        "runtime_versions": runtime_versions(),
        "method": (
            "Expanding-window train / next-block calibration / subsequent locked test; "
            "no test-based tuning"
        ),
        "origins": results,
        "caveat": (
            "Historical rolling-origin evidence is not a guarantee under future market "
            "or policy changes."
        ),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        output_dir / "rolling_backtest.json",
        json.dumps(result, indent=2, allow_nan=False) + "\n",
    )
    summary_rows = [
        {
            "origin": row["name"],
            "train_end": row["train_end"],
            "test_start": row["test_start"],
            "test_end": row["test_end"],
            "train_n": row["train_n"],
            "calibration_n": row["calibration_n"],
            "test_n": row["test_n"],
            "baseline_wape": row["baseline_metrics"]["wape"],
            "model_wape": row["model_metrics"]["wape"],
            "model_mae_aed": row["model_metrics"]["mae_aed"],
            "model_pi80_coverage": row["model_metrics"]["pi_80_empirical_coverage"],
            "supported_pair_wape": row["supported_area_type_metrics"]["wape"],
            "supported_pair_pi80_coverage": row["supported_area_type_metrics"][
                "pi_80_empirical_coverage"
            ],
            "unsupported_pair_rows": row["unsupported_area_type_rows"],
            "unsupported_pair_fraction": row["unsupported_area_type_fraction"],
        }
        for row in results
    ]
    _atomic_write_text(
        output_dir / "rolling_backtest.csv",
        pd.DataFrame(summary_rows).to_csv(index=False),
    )
    community_summary = [
        {
            "origin": row["name"],
            "community": community["community"],
            "n": community["n"],
            "baseline_wape": community["baseline_wape"],
            "model_wape": community["model_metrics"]["wape"],
            "model_mae_aed": community["model_metrics"]["mae_aed"],
            "model_pi80_coverage": community["model_metrics"]["pi_80_empirical_coverage"],
        }
        for row in results
        for community in row["community_metrics_min_100_rows"]
    ]
    _atomic_write_text(
        output_dir / "community_backtest.csv",
        pd.DataFrame(community_summary).to_csv(index=False),
    )
    return result
