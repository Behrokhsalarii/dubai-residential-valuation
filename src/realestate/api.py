"""Small, fail-closed FastAPI interface for a reviewed local model artifact."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from . import __version__
from .model import CATEGORICAL, FEATURES, build_features, package_source_sha256, runtime_versions


class ValuationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    area_sqm: float = Field(ge=20, le=1_000, description="DLD registered area in square metres")
    area_name_en: str = Field(min_length=2, max_length=100)
    property_type_label: Literal["Unit", "Villa"]
    rooms_bucket: StrictInt | None = Field(
        default=None, ge=0, le=5, description="0=studio; 5=5+ bedrooms"
    )
    has_parking: StrictBool | None
    instance_date: date


class PredictionResponse(BaseModel):
    currency: Literal["AED"] = "AED"
    point_estimate_aed: float
    prediction_interval_80_aed: list[float]
    market: Literal["Dubai, UAE"] = "Dubai, UAE"
    intended_use: str = "Decision support only; requires qualified human review."
    model_version: str
    dataset_revision: str
    trained_through: date
    model_status: Literal["research_only"]
    holdout_pi80_coverage: float


def create_app(model_path: str | Path, *, allow_research: bool = False) -> FastAPI:
    """Load a trusted research artifact; require explicit opt-in before serving predictions."""
    bundle = joblib.load(model_path)
    required_keys = {
        "model",
        "category_levels",
        "supported_area_type_pairs",
        "features",
        "min_supported_date",
        "max_supported_date",
        "conformal_q_aed",
        "metadata",
    }
    missing = required_keys - set(bundle) if isinstance(bundle, dict) else required_keys
    if missing:
        raise ValueError(f"Invalid model artifact; missing keys: {sorted(missing)}")
    model = bundle["model"]
    if not callable(getattr(model, "predict", None)):
        raise ValueError("Invalid model artifact; model object has no callable predict method.")
    if bundle["features"] != FEATURES:
        raise ValueError(
            "Artifact feature contract does not match this API version; retrain and revalidate."
        )
    metadata = bundle["metadata"]
    required_metadata = {
        "release_status",
        "model_version",
        "package_version",
        "source_code_sha256",
        "runtime_versions",
        "dataset_revision",
        "trained_through",
        "holdout_pi80_coverage",
    }
    missing_metadata = (
        required_metadata - set(metadata) if isinstance(metadata, dict) else required_metadata
    )
    if missing_metadata:
        raise ValueError(f"Invalid model metadata; missing keys: {sorted(missing_metadata)}")
    if metadata["release_status"] != "research_only":
        raise ValueError("Unsupported release_status in model artifact.")
    current_model_source_hash = package_source_sha256()
    if (
        metadata["package_version"] != __version__
        or metadata["source_code_sha256"] != current_model_source_hash
    ):
        raise ValueError("Model artifact was built with different code; retrain and revalidate it.")
    artifact_versions = metadata["runtime_versions"]
    current_versions = runtime_versions()
    compatibility_keys = set(current_versions) - {"python"}
    if (
        not isinstance(artifact_versions, dict)
        or set(current_versions) - set(artifact_versions)
        or any(not isinstance(artifact_versions[key], str) for key in current_versions)
        or any(artifact_versions[key] != current_versions[key] for key in compatibility_keys)
    ):
        raise ValueError("Model artifact runtime dependencies differ; retrain and revalidate it.")
    coverage = float(metadata["holdout_pi80_coverage"])
    if not np.isfinite(coverage) or not 0 <= coverage <= 1:
        raise ValueError("Model artifact has invalid holdout coverage metadata.")
    vocab = bundle["category_levels"]
    if not isinstance(vocab, dict) or any(
        not isinstance(vocab.get(col), list)
        or not vocab[col]
        or not all(isinstance(value, str) for value in vocab[col])
        for col in CATEGORICAL
    ):
        raise ValueError("Model artifact has an invalid categorical vocabulary.")
    raw_pairs = bundle["supported_area_type_pairs"]
    if (
        not isinstance(raw_pairs, list)
        or not raw_pairs
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(value, str) for value in pair)
            for pair in raw_pairs
        )
        or len({tuple(pair) for pair in raw_pairs}) != len(raw_pairs)
    ):
        raise ValueError("Model artifact has invalid area/type support metadata.")
    supported_area_type_pairs = {tuple(pair) for pair in raw_pairs}
    min_supported_date = pd.Timestamp(bundle["min_supported_date"], tz="UTC")
    max_supported_date = pd.Timestamp(bundle["max_supported_date"], tz="UTC")
    conformal_q = float(bundle["conformal_q_aed"])
    trained_through = pd.Timestamp(metadata["trained_through"], tz="UTC")
    if (
        min_supported_date > max_supported_date
        or trained_through != max_supported_date
        or not np.isfinite(conformal_q)
        or conformal_q < 0
    ):
        raise ValueError(
            "Model artifact has inconsistent training dates or invalid calibration quantile."
        )
    app = FastAPI(
        title="Dubai Residential Transaction Price — Decision Support API",
        version=__version__,
        description="Historical benchmark model. Not an appraisal or an automated decision system.",
    )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "market": "Dubai, UAE",
            "target": "registered sale price in AED",
            "model_status": metadata["release_status"],
            "predictions_enabled": allow_research,
            "trained_through": metadata["trained_through"],
            "holdout_pi80_coverage": metadata["holdout_pi80_coverage"],
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: ValuationRequest):
        if not allow_research:
            raise HTTPException(
                status_code=503,
                detail=(
                    "This artifact is research-only and failed the release gates; "
                    "prediction serving is disabled."
                ),
            )
        date_ts = pd.Timestamp(payload.instance_date, tz="UTC")
        if date_ts < min_supported_date or date_ts > max_supported_date:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Prediction date falls outside the training range "
                    f"({min_supported_date.date()} to {max_supported_date.date()}); abstain."
                ),
            )
        row = pd.DataFrame(
            [
                {
                    "instance_date": date_ts,
                    "area_sqm": payload.area_sqm,
                    "area_name_en": payload.area_name_en,
                    "property_type_label": payload.property_type_label,
                    "rooms_bucket": payload.rooms_bucket,
                    "has_parking": payload.has_parking,
                }
            ]
        )
        for col in CATEGORICAL:
            if str(row.loc[0, col]) not in vocab[col]:
                raise HTTPException(
                    status_code=422,
                    detail=f"Unsupported/unseen {col}; abstain rather than extrapolate.",
                )
        area_type_pair = (payload.area_name_en, payload.property_type_label)
        if area_type_pair not in supported_area_type_pairs:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Unsupported area/property-type combination; abstain rather than extrapolate."
                ),
            )
        x = build_features(row)
        for col in CATEGORICAL:
            x[col] = pd.Categorical(x[col].astype(str), categories=vocab[col])
        try:
            model_output = np.asarray(model.predict(x), dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(
                status_code=503, detail="Model output could not be interpreted; prediction aborted."
            ) from None
        if model_output.shape != (1,):
            raise HTTPException(
                status_code=503,
                detail="Model returned an invalid output shape; prediction aborted.",
            )
        log_price = float(model_output[0])
        max_safe_log = float(np.log(np.finfo(np.float64).max))
        if not np.isfinite(log_price) or log_price > max_safe_log:
            raise HTTPException(
                status_code=503, detail="Model output was invalid; prediction aborted."
            )
        estimate = max(0.0, float(np.expm1(log_price)))
        low, high = max(0.0, estimate - conformal_q), estimate + conformal_q
        if not np.isfinite([estimate, low, high]).all():
            raise HTTPException(
                status_code=503, detail="Prediction interval was invalid; prediction aborted."
            )
        return PredictionResponse(
            point_estimate_aed=round(estimate, 2),
            prediction_interval_80_aed=[round(low, 2), round(high, 2)],
            model_version=bundle["metadata"]["model_version"],
            dataset_revision=bundle["metadata"]["dataset_revision"],
            trained_through=metadata["trained_through"],
            model_status=metadata["release_status"],
            holdout_pi80_coverage=metadata["holdout_pi80_coverage"],
        )

    return app
