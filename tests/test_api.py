import asyncio

import httpx
import joblib
import numpy as np
import pytest
from fastapi import FastAPI

from realestate import __version__
from realestate.api import create_app
from realestate.model import FEATURES, package_source_sha256, runtime_versions


class ConstantModel:
    def predict(self, frame):
        return np.array([np.log1p(1_000_000.0)])


class InvalidModel:
    def predict(self, frame):
        return np.array([10_000.0])


class BadShapeModel:
    def predict(self, frame):
        return np.array([0.0, 1.0])


class SyncASGIClient:
    """Synchronous test wrapper around HTTPX's supported in-process ASGI transport."""

    def __init__(self, app: FastAPI):
        self.app = app

    async def _request(self, method: str, path: str, **kwargs):
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, **kwargs)

    def get(self, path: str):
        return asyncio.run(self._request("GET", path))

    def post(self, path: str, **kwargs):
        return asyncio.run(self._request("POST", path, **kwargs))


def artifact_bundle():
    return {
        "model": ConstantModel(),
        "category_levels": {
            "area_name_en": ["Business Bay"],
            "property_type_label": ["Unit", "Villa"],
        },
        "supported_area_type_pairs": [["Business Bay", "Unit"]],
        "features": FEATURES,
        "min_supported_date": "2022-01-01",
        "max_supported_date": "2023-01-01",
        "conformal_q_aed": 100_000,
        "metadata": {
            "model_version": "test-version",
            "package_version": __version__,
            "source_code_sha256": package_source_sha256(),
            "runtime_versions": runtime_versions(),
            "dataset_revision": "revision-test",
            "trained_through": "2023-01-01",
            "release_status": "research_only",
            "holdout_pi80_coverage": 0.75,
        },
    }


def client(tmp_path, *, allow_research=True):
    path = tmp_path / "stub.joblib"
    joblib.dump(artifact_bundle(), path)
    return SyncASGIClient(create_app(path, allow_research=allow_research))


def valid_request():
    return {
        "area_sqm": 100,
        "area_name_en": "Business Bay",
        "property_type_label": "Unit",
        "rooms_bucket": 2,
        "has_parking": True,
        "instance_date": "2022-12-01",
    }


def test_artifact_without_predict_method_is_rejected(tmp_path):
    bundle = artifact_bundle()
    bundle["model"] = object()
    path = tmp_path / "missing-predict.joblib"
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="no callable predict"):
        create_app(path, allow_research=True)


def test_incompatible_artifact_code_fingerprint_is_rejected(tmp_path):
    bundle = artifact_bundle()
    bundle["metadata"]["source_code_sha256"] = "0" * 64
    path = tmp_path / "incompatible.joblib"
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="different code"):
        create_app(path, allow_research=True)


def test_incompatible_runtime_dependency_is_rejected(tmp_path):
    bundle = artifact_bundle()
    bundle["metadata"]["runtime_versions"]["lightgbm"] = "0.0.0"
    path = tmp_path / "incompatible-runtime.joblib"
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="runtime dependencies differ"):
        create_app(path, allow_research=True)


def test_health_and_prediction_contract(tmp_path):
    api = client(tmp_path)
    assert api.get("/health").status_code == 200
    response = api.post("/predict", json=valid_request())
    assert response.status_code == 200
    body = response.json()
    assert body["currency"] == "AED"
    assert body["prediction_interval_80_aed"] == [900_000.0, 1_100_000.0]
    assert body["model_version"] == "test-version"
    assert body["dataset_revision"] == "revision-test"
    assert body["trained_through"] == "2023-01-01"
    assert body["model_status"] == "research_only"
    assert body["holdout_pi80_coverage"] == 0.75


def test_non_finite_or_overflowing_model_output_fails_closed(tmp_path):
    bundle = artifact_bundle()
    bundle["model"] = InvalidModel()
    path = tmp_path / "invalid-output.joblib"
    joblib.dump(bundle, path)
    api = SyncASGIClient(create_app(path, allow_research=True))
    response = api.post("/predict", json=valid_request())
    assert response.status_code == 503


def test_wrong_shape_model_output_fails_closed(tmp_path):
    bundle = artifact_bundle()
    bundle["model"] = BadShapeModel()
    path = tmp_path / "bad-shape.joblib"
    joblib.dump(bundle, path)
    api = SyncASGIClient(create_app(path, allow_research=True))
    response = api.post("/predict", json=valid_request())
    assert response.status_code == 503


def test_missing_parking_value_is_supported(tmp_path):
    api = client(tmp_path)
    response = api.post("/predict", json=valid_request() | {"has_parking": None})
    assert response.status_code == 200


def test_research_predictions_are_disabled_by_default(tmp_path):
    api = client(tmp_path, allow_research=False)
    assert api.get("/health").json()["predictions_enabled"] is False
    response = api.post("/predict", json=valid_request())
    assert response.status_code == 503


def test_unknown_community_is_rejected(tmp_path):
    api = client(tmp_path)
    body = valid_request() | {"area_name_en": "Unseen District"}
    assert api.post("/predict", json=body).status_code == 422


def test_unseen_area_property_type_pair_is_rejected(tmp_path):
    api = client(tmp_path)
    body = valid_request() | {"property_type_label": "Villa"}
    assert api.post("/predict", json=body).status_code == 422


def test_future_beyond_training_horizon_is_rejected(tmp_path):
    api = client(tmp_path)
    body = valid_request() | {"instance_date": "2024-01-01"}
    assert api.post("/predict", json=body).status_code == 422


def test_date_before_training_range_is_rejected(tmp_path):
    api = client(tmp_path)
    body = valid_request() | {"instance_date": "2021-12-31"}
    assert api.post("/predict", json=body).status_code == 422


def test_bad_area_extra_fields_and_non_boolean_parking_rejected(tmp_path):
    api = client(tmp_path)
    assert api.post("/predict", json=valid_request() | {"area_sqm": 0}).status_code == 422
    assert api.post("/predict", json=valid_request() | {"area_sqm": True}).status_code == 422
    assert api.post("/predict", json=valid_request() | {"rooms_bucket": True}).status_code == 422
    assert api.post("/predict", json=valid_request() | {"price_aed": 50_000}).status_code == 422
    assert api.post("/predict", json=valid_request() | {"has_parking": "yes"}).status_code == 422


def test_nan_area_is_rejected(tmp_path):
    api = client(tmp_path)
    assert api.post("/predict", json=valid_request() | {"area_sqm": "NaN"}).status_code == 422
