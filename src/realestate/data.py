"""Pinned snapshot ingestion, integrity checks, and auditable cohort construction."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

DATASET = "dubairealestatedata/dubai-real-estate-sales-transactions"
REVISION = "b677d16f302ae0c262102ebc73b3b1e152830e05"
PARQUET_PATH = "dld_sales_transactions.parquet"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{PARQUET_PATH}"
EXPECTED_SHA256 = "369fcac2ea1cca0fc9075a87eb116082718a6a8c4f7e6fc3800d7bf869810601"
EXPECTED_BYTES = 22_991_355
EXPECTED_ROWS = 1_394_567
REQUIRED_COLUMNS = {
    "transaction_id",
    "instance_date",
    "reg_type_label",
    "area_name_en",
    "property_type_label",
    "usage_label",
    "rooms_bucket",
    "has_parking",
    "area_sqm",
    "price_aed",
    "quality_flags",
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the lowercase SHA-256 digest of a file using bounded memory."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot(path: Path) -> dict[str, Any]:
    """Verify exact pinned bytes, checksum, Parquet structure and row count."""
    path = Path(path)
    actual_bytes = path.stat().st_size
    if actual_bytes != EXPECTED_BYTES:
        raise ValueError(
            f"Snapshot byte count mismatch: expected {EXPECTED_BYTES}, got {actual_bytes}."
        )
    actual_hash = sha256_file(path)
    if actual_hash != EXPECTED_SHA256:
        raise ValueError("Snapshot SHA-256 mismatch; refusing to use unverified data.")
    parquet = pq.ParquetFile(path)
    names = set(parquet.schema_arrow.names)
    missing = REQUIRED_COLUMNS - names
    if missing:
        raise ValueError(f"Snapshot schema is missing required columns: {sorted(missing)}")
    if parquet.metadata.num_rows != EXPECTED_ROWS:
        raise ValueError(
            f"Snapshot row count mismatch: expected {EXPECTED_ROWS}, "
            f"got {parquet.metadata.num_rows}."
        )
    return {
        "source_dataset": DATASET,
        "revision": REVISION,
        "source_url": URL,
        "bytes": actual_bytes,
        "rows": parquet.metadata.num_rows,
        "sha256": actual_hash,
    }


def download_dataset(destination: Path, timeout_seconds: int = 120) -> dict[str, Any]:
    """Download, verify and atomically install the immutable, checksummed snapshot."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    destination = Path(destination)
    if destination.exists() and destination.is_dir():
        raise ValueError(f"Destination must be a file path, not a directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        with requests.get(URL, stream=True, timeout=(10, timeout_seconds)) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) != EXPECTED_BYTES:
                raise ValueError(
                    f"Unexpected Content-Length: expected {EXPECTED_BYTES}, got {content_length}."
                )
            bytes_written = 0
            with temporary_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        bytes_written += len(chunk)
                        if bytes_written > EXPECTED_BYTES:
                            raise ValueError(
                                "Download exceeded the pinned snapshot size; aborting."
                            )
                        output.write(chunk)
                if bytes_written != EXPECTED_BYTES:
                    raise ValueError(
                        f"Download size mismatch: expected {EXPECTED_BYTES}, got {bytes_written}."
                    )
                output.flush()
                os.fsync(output.fileno())
        metadata = verify_snapshot(temporary_path)
        os.replace(temporary_path, destination)
        return {**metadata, "path": str(destination)}
    finally:
        temporary_path.unlink(missing_ok=True)


def read_source(path: Path) -> pd.DataFrame:
    """Read a Parquet source only after confirming it is structurally readable."""
    path = Path(path)
    parquet = pq.ParquetFile(path)
    missing = REQUIRED_COLUMNS - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Source schema is missing required columns: {sorted(missing)}")
    frame = pd.read_parquet(path)
    frame["instance_date"] = pd.to_datetime(frame["instance_date"], errors="coerce", utc=True)
    for column in ("price_aed", "area_sqm", "quality_flags"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _normalized_start_date(start_date: str | pd.Timestamp) -> pd.Timestamp:
    start = pd.Timestamp(start_date)
    if pd.isna(start):
        raise ValueError("start_date must be a valid date")
    if start.tzinfo is None:
        return start.tz_localize("UTC")
    return start.tz_convert("UTC")


def _cohort_conditions(frame: pd.DataFrame, start_date: str | pd.Timestamp) -> dict[str, pd.Series]:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Input frame is missing required columns: {sorted(missing)}")
    date = pd.to_datetime(frame["instance_date"], errors="coerce", utc=True)
    price = pd.to_numeric(frame["price_aed"], errors="coerce")
    area = pd.to_numeric(frame["area_sqm"], errors="coerce")
    quality = pd.to_numeric(frame["quality_flags"], errors="coerce")
    transaction_id = frame["transaction_id"].astype("string").str.strip()
    area_name = frame["area_name_en"].astype("string").str.strip()
    raw_rooms = frame["rooms_bucket"]
    rooms = pd.to_numeric(raw_rooms, errors="coerce")
    parking = frame["has_parking"]
    valid_rooms = raw_rooms.isna() | (rooms.notna() & rooms.between(0, 5) & rooms.mod(1).eq(0))
    valid_parking = parking.isna() | parking.map(lambda value: isinstance(value, (bool, np.bool_)))
    return {
        "valid_transaction_id": transaction_id.notna() & transaction_id.ne(""),
        "valid_area_name": area_name.notna() & area_name.ne(""),
        "valid_rooms_bucket": valid_rooms,
        "valid_parking_flag": valid_parking,
        "valid_registration_date": date.notna() & date.le(pd.Timestamp.now(tz="UTC")),
        "date_on_or_after_start": date.ge(_normalized_start_date(start_date)),
        "quality_flags_zero": quality.eq(0),
        "residential_usage": frame["usage_label"].eq("Residential"),
        "unit_or_villa": frame["property_type_label"].isin(["Unit", "Villa"]),
        "ready_registration": frame["reg_type_label"].eq("Ready"),
        "finite_price_above_floor": pd.Series(
            np.isfinite(price.to_numpy(dtype=float, na_value=np.nan)) & price.gt(10_000).to_numpy(),
            index=frame.index,
        ),
        "finite_area_in_range": pd.Series(
            np.isfinite(area.to_numpy(dtype=float, na_value=np.nan))
            & area.between(20, 1_000, inclusive="both").to_numpy(),
            index=frame.index,
        ),
    }


def _validate_transaction_ids(frame: pd.DataFrame) -> None:
    ids = frame["transaction_id"].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError(
            "Source contains missing transaction IDs; resolve source integrity before fitting."
        )
    duplicate_count = int(ids.duplicated(keep=False).sum())
    if duplicate_count:
        raise ValueError(
            f"Source contains {duplicate_count} rows with duplicate transaction IDs; "
            "refusing silent deduplication."
        )


def population_audit(frame: pd.DataFrame, start_date: str = "2016-01-01") -> dict[str, Any]:
    """Return sequential filter counts and fail on missing or duplicate transaction keys."""
    conditions = _cohort_conditions(frame, start_date)
    _validate_transaction_ids(frame)
    surviving = pd.Series(True, index=frame.index)
    counts: dict[str, Any] = {"source_rows": int(len(frame)), "duplicate_transaction_rows": 0}
    for name, condition in conditions.items():
        surviving &= condition.fillna(False)
        counts[f"after_{name}"] = int(surviving.sum())
    counts["eligible_rows"] = int(surviving.sum())
    counts["excluded_rows"] = int(len(frame) - surviving.sum())
    counts["filter_counts_are_sequential"] = True
    counts["start_date_utc"] = _normalized_start_date(start_date).isoformat()
    return counts


def prepare_population(frame: pd.DataFrame, start_date: str = "2016-01-01") -> pd.DataFrame:
    """Apply the pre-registered cohort and reject ambiguous duplicate transaction IDs."""
    conditions = _cohort_conditions(frame, start_date)
    _validate_transaction_ids(frame)
    mask = pd.Series(True, index=frame.index)
    for condition in conditions.values():
        mask &= condition.fillna(False)
    eligible_rows = int(mask.sum())
    data = frame.loc[mask].copy()
    data["instance_date"] = pd.to_datetime(data["instance_date"], errors="coerce", utc=True)
    data["rooms_bucket"] = pd.to_numeric(data["rooms_bucket"], errors="coerce")
    data["area_name_en"] = data["area_name_en"].astype("string").str.strip()
    data = data.sort_values(["instance_date", "transaction_id"], kind="stable").reset_index(
        drop=True
    )
    if eligible_rows < 1_000:
        raise ValueError(
            f"Only {eligible_rows} eligible rows; refusing an underpowered training run."
        )
    return data
