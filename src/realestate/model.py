"""Chronological modeling, auditable benchmark, and split-conformal intervals."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import __version__

NUMERIC = ["area_sqm", "rooms_bucket", "has_parking", "year", "month_sin", "month_cos"]
CATEGORICAL = ["area_name_en", "property_type_label"]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42


def runtime_versions() -> dict[str, str]:
    """Return versions of the runtime used to train and serialize the estimator."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "joblib": joblib.__version__,
    }


def package_source_sha256() -> str:
    """Fingerprint every Python module that can affect this package's model/API behavior."""
    digest = hashlib.sha256()
    for source_path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source_path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass
class PreparedSplit:
    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    train_cutoff: str
    calibration_cutoff: str


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=frame.index)
    dates = pd.to_datetime(frame["instance_date"], utc=True)
    x["area_sqm"] = pd.to_numeric(frame["area_sqm"], errors="coerce")
    x["rooms_bucket"] = pd.to_numeric(frame["rooms_bucket"], errors="coerce")
    x["has_parking"] = frame["has_parking"].map({True: 1.0, False: 0.0})
    x["year"] = dates.dt.year.astype(float)
    month = dates.dt.month
    x["month_sin"] = np.sin(2 * np.pi * month / 12)
    x["month_cos"] = np.cos(2 * np.pi * month / 12)
    x["area_name_en"] = frame["area_name_en"].fillna("Unknown").astype(str)
    x["property_type_label"] = frame["property_type_label"].fillna("Unknown").astype(str)
    for col in CATEGORICAL:
        x[col] = x[col].astype("category")
    return x[FEATURES]


def chronological_split(frame: pd.DataFrame) -> PreparedSplit:
    if "instance_date" not in frame:
        raise ValueError("Chronological split requires an instance_date column")
    data = frame.copy()
    data["instance_date"] = pd.to_datetime(data["instance_date"], errors="coerce", utc=True)
    if data["instance_date"].isna().any():
        raise ValueError("Chronological split requires valid transaction dates")
    data["instance_date"] = data["instance_date"].dt.normalize()
    data = data.sort_values("instance_date", kind="stable").reset_index(drop=True)
    daily_counts = data.groupby("instance_date", sort=True, observed=True).size()
    if len(daily_counts) < 10:
        raise ValueError("Insufficient unique transaction dates for a chronological split.")
    cumulative_counts = daily_counts.cumsum().to_numpy()
    train_boundary_idx = int(np.searchsorted(cumulative_counts, len(data) * 0.70, side="left"))
    calibration_boundary_idx = int(
        np.searchsorted(cumulative_counts, len(data) * 0.85, side="left")
    )
    train_end = daily_counts.index[train_boundary_idx]
    calibration_end = daily_counts.index[calibration_boundary_idx]
    train = data.loc[data.instance_date <= train_end].copy()
    calibration = data.loc[
        (data.instance_date > train_end) & (data.instance_date <= calibration_end)
    ].copy()
    test = data.loc[data.instance_date > calibration_end].copy()
    if min(len(train), len(calibration), len(test)) < 100:
        raise ValueError("Insufficient rows for chronological train/calibration/test windows.")
    if train.instance_date.max() >= calibration.instance_date.min():
        raise ValueError("Training/calibration dates overlap; inspect source timestamp resolution.")
    if calibration.instance_date.max() >= test.instance_date.min():
        raise ValueError("Calibration/test dates overlap; inspect source timestamp resolution.")
    return PreparedSplit(
        train=train,
        calibration=calibration,
        test=test,
        train_cutoff=train.instance_date.max().isoformat(),
        calibration_cutoff=calibration.instance_date.max().isoformat(),
    )


def make_model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=80,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        random_state=SEED,
        n_jobs=min(8, os.cpu_count() or 1),
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denom = np.abs(actual).sum()
    return float(np.abs(actual - predicted).sum() / denom) if denom else float("nan")


def metrics(actual: np.ndarray, predicted: np.ndarray, lower=None, upper=None) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1 or len(actual) != len(predicted):
        raise ValueError("actual and predicted must be one-dimensional arrays of equal length")
    if len(actual) < 2 or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("metrics require at least two finite actual/predicted pairs")
    nonzero = np.abs(actual) > 0
    if not nonzero.any():
        raise ValueError("MdAPE is undefined when all actual values are zero")
    result = {
        "n": int(len(actual)),
        "mae_aed": float(mean_absolute_error(actual, predicted)),
        "rmse_aed": float(np.sqrt(mean_squared_error(actual, predicted))),
        "wape": wape(actual, predicted),
        "median_absolute_error_aed": float(np.median(np.abs(actual - predicted))),
        "mdape": float(np.median(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero]))),
        "r2": float(r2_score(actual, predicted)),
    }
    if (lower is None) != (upper is None):
        raise ValueError("lower and upper interval bounds must be provided together")
    if lower is not None and upper is not None:
        lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if lo.shape != actual.shape or hi.shape != actual.shape:
            raise ValueError("prediction interval bounds must match actual/predicted shape")
        if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi):
            raise ValueError("prediction intervals must be finite and ordered")
        result.update(
            {
                "pi_80_empirical_coverage": float(np.mean((actual >= lo) & (actual <= hi))),
                "pi_80_mean_width_aed": float(np.mean(hi - lo)),
                "pi_80_median_width_aed": float(np.median(hi - lo)),
            }
        )
    return result


def moving_block_bootstrap(
    actual: np.ndarray,
    predicted: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    dates: pd.Series,
    baseline: np.ndarray,
    replicates: int = 1_000,
    seed: int = SEED,
    block_length_months: int = 3,
) -> dict:
    """Moving-block bootstrap over consecutive calendar months.

    Resampling contiguous month blocks preserves within-month dependence and some
    short-range serial dependence. The result is still descriptive, especially
    when the number of test months is small or the market changes regime.
    """
    arrays = [
        np.asarray(values, dtype=float) for values in (actual, predicted, lower, upper, baseline)
    ]
    if any(values.ndim != 1 for values in arrays) or len({len(values) for values in arrays}) != 1:
        raise ValueError("Bootstrap inputs must be one-dimensional arrays of equal length.")
    if len(arrays[0]) == 0 or not all(np.isfinite(values).all() for values in arrays):
        raise ValueError("Bootstrap inputs must be non-empty and finite.")
    if (
        not isinstance(replicates, int)
        or isinstance(replicates, bool)
        or not isinstance(block_length_months, int)
        or isinstance(block_length_months, bool)
        or replicates < 1
        or block_length_months < 1
    ):
        raise ValueError("replicates and block_length_months must be positive integers")
    if np.abs(arrays[0]).sum() == 0:
        raise ValueError("Bootstrap WAPE is undefined when all actual values are zero")
    date_values = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    if len(date_values) != len(arrays[0]) or date_values.isna().any():
        raise ValueError("Bootstrap dates must be present and match the metric arrays.")
    month_index = date_values.tz_convert(None).to_period("M")
    frame = pd.DataFrame(
        {
            "actual": arrays[0],
            "predicted": arrays[1],
            "lower": arrays[2],
            "upper": arrays[3],
            "baseline": arrays[4],
            "month": month_index,
        }
    )
    observed_months = frame.month.nunique()
    if observed_months < 6:
        return {"status": "not_computed", "reason": "fewer than six test months"}

    month_range = pd.period_range(frame.month.min(), frame.month.max(), freq="M")
    by_month = {period: group for period, group in frame.groupby("month", sort=True)}
    blocks = []
    last_start = len(month_range) - block_length_months
    for start in range(last_start + 1):
        block = [
            by_month.get(period) for period in month_range[start : start + block_length_months]
        ]
        if all(group is not None for group in block):
            blocks.append(block)
    if not blocks:
        return {
            "status": "not_computed",
            "reason": "not enough consecutive months for block length",
        }

    rng = np.random.default_rng(seed)
    samples = {
        key: [] for key in ["wape", "mae_aed", "pi80_coverage", "wape_improvement_vs_baseline"]
    }
    target_month_count = int(observed_months)
    blocks_per_draw = int(np.ceil(target_month_count / block_length_months))
    for _ in range(replicates):
        starts = rng.integers(0, len(blocks), size=blocks_per_draw)
        chosen_groups = [
            group for block_idx in starts for group in blocks[block_idx] if group is not None
        ]
        draw = pd.concat(chosen_groups, ignore_index=True)
        # Trim whole months only; exact row-count equality is not required for cluster bootstrap.
        y = draw.actual.to_numpy()
        pred = draw.predicted.to_numpy()
        base = draw.baseline.to_numpy()
        samples["wape"].append(wape(y, pred))
        samples["mae_aed"].append(float(np.mean(np.abs(y - pred))))
        samples["pi80_coverage"].append(float(np.mean((y >= draw.lower) & (y <= draw.upper))))
        base_wape = wape(y, base)
        samples["wape_improvement_vs_baseline"].append(
            100 * (base_wape - wape(y, pred)) / base_wape if base_wape else float("nan")
        )
    intervals = {}
    for name, values in samples.items():
        finite_values = np.asarray(values, dtype=float)
        finite_values = finite_values[np.isfinite(finite_values)]
        intervals[name] = (
            [
                float(np.quantile(finite_values, 0.025)),
                float(np.quantile(finite_values, 0.975)),
            ]
            if len(finite_values)
            else None
        )
    return {
        "status": "computed",
        "method": "moving-block bootstrap over consecutive calendar months",
        "replicates": replicates,
        "number_of_test_months": int(observed_months),
        "block_length_months": block_length_months,
        "interval_level": 0.95,
        "intervals": intervals,
        "caveat": (
            "Intervals are descriptive; few time blocks, missing months, "
            "and regime changes limit inference."
        ),
    }


def _baseline_predict(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Training-only community × type median; fallback to training global median."""
    keys = ["area_name_en", "property_type_label"]
    medians = train.groupby(keys, observed=True)["price_aed"].median()
    global_median = float(train.price_aed.median())
    return np.array(
        [
            float(medians.get((row.area_name_en, row.property_type_label), global_median))
            for row in rows.itertuples()
        ]
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(destination: Path, content: str) -> None:
    """Write UTF-8 text through a same-directory temporary file and atomic replace."""
    destination = Path(destination)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_joblib_dump(bundle: dict, destination: Path) -> None:
    """Write a trusted model artifact to a temporary file, then atomically replace it."""
    destination = Path(destination)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        with temporary_path.open("rb") as artifact:
            os.fsync(artifact.fileno())
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def train_experiment(
    frame: pd.DataFrame,
    output_dir: Path,
    data_hash: str,
    *,
    data_quality: dict | None = None,
    start_date: str = "2016-01-01",
) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", data_hash):
        raise ValueError("data_hash must be a lowercase SHA-256 hex digest")
    if frame.empty:
        raise ValueError("Training frame must not be empty")
    required = {
        "transaction_id",
        "instance_date",
        "price_aed",
        "area_sqm",
        "rooms_bucket",
        "has_parking",
        "area_name_en",
        "property_type_label",
        "usage_label",
        "reg_type_label",
        "quality_flags",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Training frame is missing required columns: {sorted(missing)}")
    target = pd.to_numeric(frame["price_aed"], errors="coerce").to_numpy(dtype=float)
    area = pd.to_numeric(frame["area_sqm"], errors="coerce").to_numpy(dtype=float)
    dates = pd.to_datetime(frame["instance_date"], errors="coerce", utc=True)
    start_cutoff = pd.to_datetime(start_date, errors="coerce", utc=True)
    if pd.isna(start_cutoff):
        raise ValueError("start_date must be a valid date")
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Training target must contain only finite positive prices")
    if (
        not np.isfinite(area).all()
        or not pd.Series(area).between(20, 1_000).all()
        or dates.isna().any()
        or dates.lt(start_cutoff).any()
        or dates.gt(pd.Timestamp.now(tz="UTC")).any()
    ):
        raise ValueError(
            "Training rows must have finite areas in [20, 1000] sqm "
            "and dates within the allowed range"
        )
    identifiers = frame["transaction_id"].astype("string").str.strip()
    if identifiers.isna().any() or identifiers.eq("").any() or identifiers.duplicated().any():
        raise ValueError("Training rows must have unique, non-empty transaction IDs")
    if (target <= 10_000).any():
        raise ValueError("Training prices must be above the pre-registered AED 10,000 floor")
    if not frame["quality_flags"].eq(0).all():
        raise ValueError("Training rows must satisfy quality_flags == 0")
    if not frame["usage_label"].eq("Residential").all():
        raise ValueError("Training rows must be residential")
    if not frame["property_type_label"].isin(["Unit", "Villa"]).all():
        raise ValueError("Training rows must be Unit or Villa records")
    if not frame["reg_type_label"].eq("Ready").all():
        raise ValueError("Training rows must be Ready transactions")
    raw_rooms = frame["rooms_bucket"]
    room_values = pd.to_numeric(raw_rooms, errors="coerce")
    valid_rooms = raw_rooms.isna() | (
        room_values.notna() & room_values.between(0, 5) & room_values.mod(1).eq(0)
    )
    if not valid_rooms.all():
        raise ValueError("Room buckets must be missing or integer values in [0, 5]")
    parking_values = frame["has_parking"]
    valid_parking = parking_values.isna() | parking_values.map(
        lambda value: isinstance(value, (bool, np.bool_))
    )
    if not valid_parking.all():
        raise ValueError("Parking values must be boolean or missing")
    community_names = frame["area_name_en"].astype("string").str.strip()
    if community_names.isna().any() or community_names.eq("").any():
        raise ValueError("Training rows must have a non-empty community name")
    frame = frame.copy()
    frame["instance_date"] = dates.dt.normalize()
    frame["price_aed"] = target
    frame["area_sqm"] = area
    frame["transaction_id"] = identifiers
    frame["area_name_en"] = community_names
    frame["rooms_bucket"] = room_values
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Clear prior run products so a failed rerun cannot leave stale metrics/model artifacts.
    for filename in (
        "predictions.csv",
        "metrics.json",
        "data_quality.json",
        "run_summary.md",
        "subgroup_metrics.csv",
        "monthly_subgroup_metrics.csv",
        "model.joblib",
        "run_manifest.json",
    ):
        (output_dir / filename).unlink(missing_ok=True)
    split = chronological_split(frame)
    x_train, x_cal, x_test = (
        build_features(part) for part in (split.train, split.calibration, split.test)
    )
    category_levels = {
        col: [str(value) for value in x_train[col].cat.categories] for col in CATEGORICAL
    }
    supported_area_type_pairs = sorted(
        {
            (str(area), str(property_type))
            for area, property_type in zip(
                split.train["area_name_en"], split.train["property_type_label"], strict=True
            )
        }
    )
    for matrix in (x_cal, x_test):
        for col in CATEGORICAL:
            matrix[col] = pd.Categorical(matrix[col].astype(str), categories=category_levels[col])
    y_train = split.train.price_aed.to_numpy(dtype=float)
    y_cal = split.calibration.price_aed.to_numpy(dtype=float)
    y_test = split.test.price_aed.to_numpy(dtype=float)

    model = make_model()
    model.fit(x_train, np.log1p(y_train), categorical_feature=CATEGORICAL)
    with np.errstate(over="ignore", invalid="ignore"):
        cal_pred = np.expm1(model.predict(x_cal))
        test_pred = np.expm1(model.predict(x_test))
    if not np.isfinite(cal_pred).all() or not np.isfinite(test_pred).all():
        raise ValueError(
            "Fitted model produced non-finite price predictions; artifact not written."
        )
    cal_pred = np.maximum(0, cal_pred)
    test_pred = np.maximum(0, test_pred)
    # Finite-sample split-conformal quantile of absolute residuals (not fitted on test).
    cal_resid = np.abs(y_cal - cal_pred)
    alpha = 0.20
    rank = min(len(cal_resid), int(np.ceil((len(cal_resid) + 1) * (1 - alpha))))
    q = float(np.partition(cal_resid, rank - 1)[rank - 1])
    lower, upper = np.maximum(0, test_pred - q), test_pred + q

    baseline_pred = _baseline_predict(split.train, split.test)
    bootstrap = moving_block_bootstrap(
        y_test, test_pred, lower, upper, split.test.instance_date, baseline_pred
    )
    seen_area = split.test.area_name_en.astype(str).isin(category_levels["area_name_en"]).to_numpy()
    test_area_type_pairs = list(
        zip(
            split.test["area_name_en"].astype(str),
            split.test["property_type_label"].astype(str),
            strict=True,
        )
    )
    supported_area_type_set = set(supported_area_type_pairs)
    seen_area_type = np.array(
        [pair in supported_area_type_set for pair in test_area_type_pairs], dtype=bool
    )
    source_code_sha256 = package_source_sha256()
    versions = runtime_versions()
    version_payload = {
        "data_sha256": data_hash,
        "source_code_sha256": source_code_sha256,
        "package_version": __version__,
        "runtime_versions": versions,
        "parameters": model.get_params(),
        "train_cutoff": split.train_cutoff,
        "features": FEATURES,
    }
    model_version = hashlib.sha256(
        json.dumps(version_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    result = {
        "project": "Market-Specific Residential Valuation — Dubai DLD",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "data_sha256": data_hash,
        "source_code_sha256": source_code_sha256,
        "model_version": model_version,
        "package_version": __version__,
        "dataset_revision": "b677d16f302ae0c262102ebc73b3b1e152830e05",
        "runtime_versions": versions,
        "python": versions["python"],
        "pandas": versions["pandas"],
        "scikit_learn": versions["scikit_learn"],
        "lightgbm": versions["lightgbm"],
        "seed": SEED,
        "population": (
            "Pinned DLD-derived cohort; unique non-empty transaction IDs and community; "
            "valid non-future dates; quality_flags=0; Residential; Unit/Villa; Ready; "
            "room bucket null or integer 0-5; parking boolean or null; "
            f"start_date>={start_cutoff.date().isoformat()}; area 20-1000 sqm; "
            "price>10,000 AED"
        ),
        "data_quality": data_quality or {},
        "split": {
            "method": (
                "Chronological approximately 70/15/15 by row-count cutoffs; "
                "all same-day transactions stay together"
            ),
            "train_n": len(split.train),
            "calibration_n": len(split.calibration),
            "test_n": len(split.test),
            "train_start": split.train.instance_date.min().isoformat(),
            "train_end": split.train_cutoff,
            "calibration_start": split.calibration.instance_date.min().isoformat(),
            "calibration_end": split.calibration_cutoff,
            "test_start": split.test.instance_date.min().isoformat(),
            "test_end": split.test.instance_date.max().isoformat(),
        },
        "target": "price_aed",
        "features": FEATURES,
        "models": {
            "community_type_median_baseline": metrics(y_test, baseline_pred),
            "lightgbm_log_price": metrics(y_test, test_pred, lower, upper),
        },
        "geographic_support": {
            "train_unique_communities": int(split.train.area_name_en.nunique()),
            "test_unique_communities": int(split.test.area_name_en.nunique()),
            "train_unique_area_type_pairs": len(supported_area_type_set),
            "test_unique_area_type_pairs": len(set(test_area_type_pairs)),
            "unseen_community_rows": int((~seen_area).sum()),
            "unseen_community_fraction": float((~seen_area).mean()),
            "unseen_community_names": sorted(
                split.test.loc[~seen_area, "area_name_en"].dropna().astype(str).unique().tolist()
            ),
            "unseen_area_type_pair_rows": int((~seen_area_type).sum()),
            "unseen_area_type_pair_fraction": float((~seen_area_type).mean()),
            "unseen_area_type_pairs": [
                {"area_name_en": area, "property_type_label": kind}
                for area, kind in sorted(set(test_area_type_pairs) - supported_area_type_set)
            ],
            "seen_area_type_metrics": metrics(
                y_test[seen_area_type],
                test_pred[seen_area_type],
                lower[seen_area_type],
                upper[seen_area_type],
            )
            if seen_area_type.sum() >= 2
            else None,
            "unseen_area_type_metrics": metrics(
                y_test[~seen_area_type],
                test_pred[~seen_area_type],
                lower[~seen_area_type],
                upper[~seen_area_type],
            )
            if (~seen_area_type).sum() >= 2
            else None,
            "seen_community_metrics": metrics(
                y_test[seen_area], test_pred[seen_area], lower[seen_area], upper[seen_area]
            )
            if seen_area.sum() >= 2
            else None,
            "unseen_community_metrics": metrics(
                y_test[~seen_area], test_pred[~seen_area], lower[~seen_area], upper[~seen_area]
            )
            if (~seen_area).sum() >= 2
            else None,
            "policy": (
                "API abstains on unseen communities and unseen community/type pairs; "
                "overall offline metrics include unsupported rows."
            ),
        },
        "uncertainty": {
            "method": "split conformal absolute residual on next chronological calibration block",
            "nominal_coverage": 0.80,
            "calibration_n": len(cal_resid),
            "absolute_residual_quantile_aed": q,
            "caveat": (
                "Marginal empirical coverage assumes exchangeability; "
                "time drift can invalidate the guarantee."
            ),
            "moving_block_bootstrap_95ci": bootstrap,
        },
        "parameters": model.get_params(),
    }
    # Keep row-level outcomes/predictions in memory only; write aggregate error evidence.
    test_out = pd.DataFrame(
        {
            "instance_date": split.test["instance_date"].to_numpy(),
            "area_name_en": split.test["area_name_en"]
            .astype("string")
            .fillna("Unknown")
            .to_numpy(),
            "property_type_label": split.test["property_type_label"].to_numpy(),
            "price_aed": y_test,
            "prediction_aed": test_pred,
            "pi80_lower_aed": lower,
            "pi80_upper_aed": upper,
        }
    )
    subgroup = []
    for (area, kind), indices in test_out.groupby(
        ["area_name_en", "property_type_label"], observed=True
    ).groups.items():
        subset = test_out.loc[indices]
        if len(subset) >= 30:
            subgroup.append(
                {
                    "area_name_en": area,
                    "property_type_label": kind,
                    "n": len(subset),
                    "wape": wape(subset.price_aed.to_numpy(), subset.prediction_aed.to_numpy()),
                    "mae_aed": float(np.mean(np.abs(subset.price_aed - subset.prediction_aed))),
                    "pi80_coverage": float(
                        (
                            (subset.price_aed >= subset.pi80_lower_aed)
                            & (subset.price_aed <= subset.pi80_upper_aed)
                        ).mean()
                    ),
                }
            )
    subgroup_columns = [
        "area_name_en",
        "property_type_label",
        "n",
        "wape",
        "mae_aed",
        "pi80_coverage",
    ]
    subgroup_frame = pd.DataFrame(subgroup, columns=subgroup_columns).sort_values(
        "n", ascending=False
    )
    _atomic_write_text(output_dir / "subgroup_metrics.csv", subgroup_frame.to_csv(index=False))
    test_out["month"] = pd.to_datetime(test_out.instance_date, utc=True).dt.strftime("%Y-%m")
    monthly_rows = []
    for keys, indices in test_out.groupby(
        ["month", "area_name_en", "property_type_label"], observed=True
    ).groups.items():
        subset = test_out.loc[indices]
        if len(subset) >= 30:
            monthly_rows.append(
                {
                    "month": keys[0],
                    "area_name_en": keys[1],
                    "property_type_label": keys[2],
                    "n": len(subset),
                    "wape": wape(subset.price_aed, subset.prediction_aed),
                    "mae_aed": float(np.mean(np.abs(subset.price_aed - subset.prediction_aed))),
                    "pi80_coverage": float(
                        (
                            (subset.price_aed >= subset.pi80_lower_aed)
                            & (subset.price_aed <= subset.pi80_upper_aed)
                        ).mean()
                    ),
                }
            )
    monthly_columns = [
        "month",
        "area_name_en",
        "property_type_label",
        "n",
        "wape",
        "mae_aed",
        "pi80_coverage",
    ]
    monthly_frame = pd.DataFrame(monthly_rows, columns=monthly_columns)
    _atomic_write_text(
        output_dir / "monthly_subgroup_metrics.csv", monthly_frame.to_csv(index=False)
    )
    bundle = {
        "model": model,
        "conformal_q_aed": q,
        "features": FEATURES,
        "category_levels": category_levels,
        "supported_area_type_pairs": [list(pair) for pair in supported_area_type_pairs],
        "min_supported_date": split.train.instance_date.min().date().isoformat(),
        "max_supported_date": split.train.instance_date.max().date().isoformat(),
        "metadata": {
            "currency": "AED",
            "market": "Dubai, UAE",
            "target": "registered sale price",
            "seed": SEED,
            "model_version": model_version,
            "package_version": __version__,
            "source_code_sha256": source_code_sha256,
            "runtime_versions": versions,
            "dataset_revision": "b677d16f302ae0c262102ebc73b3b1e152830e05",
            "trained_through": split.train.instance_date.max().date().isoformat(),
            "release_status": "research_only",
            "holdout_pi80_coverage": result["models"]["lightgbm_log_price"][
                "pi_80_empirical_coverage"
            ],
        },
    }
    _atomic_write_text(
        output_dir / "metrics.json",
        json.dumps(result, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write_text(
        output_dir / "data_quality.json",
        json.dumps(data_quality or {}, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write_text(output_dir / "run_summary.md", render_summary(result))
    _atomic_joblib_dump(bundle, output_dir / "model.joblib")
    artifact_names = [
        "data_quality.json",
        "metrics.json",
        "model.joblib",
        "monthly_subgroup_metrics.csv",
        "run_summary.md",
        "subgroup_metrics.csv",
    ]
    manifest = {
        "status": "complete",
        "model_version": model_version,
        "data_sha256": data_hash,
        "source_code_sha256": source_code_sha256,
        "artifacts": {name: _file_sha256(output_dir / name) for name in artifact_names},
    }
    _atomic_write_text(
        output_dir / "run_manifest.json",
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
    )
    return result


def render_summary(result: dict) -> str:
    baseline = result["models"]["community_type_median_baseline"]
    learned = result["models"]["lightgbm_log_price"]
    baseline_wape = baseline["wape"]
    improvement = 100 * (baseline_wape - learned["wape"]) / baseline_wape if baseline_wape else None
    ci = result["uncertainty"]["moving_block_bootstrap_95ci"]
    geo = result["geographic_support"]
    intervals = ci.get("intervals", {})
    split = result["split"]
    if ci.get("status") == "computed":
        wape_ci = intervals.get("wape")
        improvement_ci = intervals.get("wape_improvement_vs_baseline")
        if improvement_ci is None:
            bootstrap_improvement_line = "Baseline-relative bootstrap interval unavailable."
        else:
            bootstrap_improvement_line = (
                f"Three-month moving-block bootstrap 95% interval: "
                f"{improvement_ci[0]:.1f}% to {improvement_ci[1]:.1f}%."
            )
        if wape_ci is None:
            bootstrap_wape_line = "No moving-block bootstrap interval is available for test WAPE."
        else:
            bootstrap_wape_line = (
                f"Three-month moving-block bootstrap 95% interval for test WAPE: "
                f"**{wape_ci[0]:.3f} to {wape_ci[1]:.3f}** across "
                f"{ci['number_of_test_months']} observed test months."
            )
    else:
        reason = ci.get("reason", "bootstrap intervals unavailable")
        bootstrap_improvement_line = f"Bootstrap intervals not computed: {reason}."
        bootstrap_wape_line = "No moving-block bootstrap interval is available for test WAPE."
    if improvement is None:
        improvement_line = "Relative WAPE improvement is undefined because baseline WAPE is zero."
    else:
        improvement_line = (
            f"WAPE improvement over baseline: **{improvement:.1f}%** {bootstrap_improvement_line}"
        )
    seen_metrics = geo.get("seen_community_metrics")
    seen_wape_line = (
        f"Seen-community-only WAPE: {seen_metrics['wape']:.3f}."
        if seen_metrics is not None
        else "Seen-community-only metrics unavailable: fewer than two test rows."
    )

    def metric_row(label: str, values: dict) -> str:
        cells = [
            f"{values['wape']:.3f}",
            f"{values['mae_aed']:,.0f}",
            f"{values['rmse_aed']:,.0f}",
            f"{values['median_absolute_error_aed']:,.0f}",
            f"{values['r2']:.3f}",
        ]
        return f"| {label} | " + " | ".join(cells) + " |"

    lines = [
        "# Experiment summary — Dubai residential sale-price decision support",
        "",
        "## Scope and evaluation",
        "",
        f"- **Dataset SHA-256:** `{result['data_sha256']}`",
        f"- **Eligible cohort:** {result['population']}",
        f"- **Train window:** `{split['train_start']}` to `{split['train_end']}`.",
        (
            f"- **Calibration window:** `{split['calibration_start']}` "
            f"to `{split['calibration_end']}`."
        ),
        f"- **Final test window:** `{split['test_start']}` to `{split['test_end']}`.",
        (
            f"- **Rows:** train {split['train_n']:,}; calibration "
            f"{split['calibration_n']:,}; test {split['test_n']:,}."
        ),
        "",
        "## Held-out result (AED)",
        "",
        "| Model | WAPE | MAE | RMSE | Median absolute error | R² |",
        "|---|---:|---:|---:|---:|---:|",
        metric_row("Community × property-type median", baseline),
        metric_row("LightGBM, log-price", learned),
        "",
        improvement_line,
        bootstrap_wape_line,
        "These intervals are descriptive and do not guarantee future performance.",
        "",
        "## Uncertainty and interpretation",
        "",
        (
            f"Nominal 80% split-conformal interval: observed test coverage "
            f"{learned['pi_80_empirical_coverage']:.3f}; mean width AED "
            f"{learned['pi_80_mean_width_aed']:,.0f}; calibration residual quantile AED "
            f"{result['uncertainty']['absolute_residual_quantile_aed']:,.0f}."
        ),
        "This single holdout is not proof of reliable coverage under market drift.",
        "",
        "## Geographic support",
        "",
        (
            f"Training covered {geo['train_unique_communities']} communities; test contains "
            f"{geo['test_unique_communities']}. Unseen-community rows: "
            f"{geo['unseen_community_rows']} ({geo['unseen_community_fraction']:.2%})."
        ),
        (
            f"Training covered {geo['train_unique_area_type_pairs']} community/type pairs; "
            f"test contains {geo['test_unique_area_type_pairs']}. Unsupported pairs: "
            f"{geo['unseen_area_type_pair_rows']} rows "
            f"({geo['unseen_area_type_pair_fraction']:.2%})."
        ),
        seen_wape_line,
        "The API abstains on unseen communities and unsupported community/type pairs.",
        "",
        "## Decision",
        "",
        "This is a **historical benchmark**, not a production approval.",
        "Review subgroup errors, interval coverage, source age, data terms and model card.",
        "If errors are not acceptable, do not deploy; route cases to qualified human review.",
        "Predictive feature associations are not causal effects or property-value explanations.",
        "",
    ]
    return "\n".join(lines)
