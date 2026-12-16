"""Command-line entry points."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

from .backtest import DEFAULT_ORIGINS, rolling_origin_backtest
from .data import (
    download_dataset,
    population_audit,
    prepare_population,
    read_source,
    verify_snapshot,
)
from .model import train_experiment


def download_main() -> None:
    parser = argparse.ArgumentParser(description="Download pinned Dubai DLD-derived sales snapshot")
    parser.add_argument(
        "--output", type=Path, default=Path("data/raw/dld_sales_transactions.parquet")
    )
    args = parser.parse_args()
    try:
        metadata = download_dataset(args.output)
    except (OSError, ValueError, requests.RequestException) as exc:
        parser.error(f"Snapshot download or verification failed: {exc}")
    print(json.dumps(metadata, indent=2))


def train_main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the reproducible chronological Dubai valuation experiment"
    )
    parser.add_argument(
        "--input", type=Path, default=Path("data/raw/dld_sales_transactions.parquet")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/run"))
    parser.add_argument("--start-date", default="2016-01-01")
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"Input file not found: {args.input}. Run `realestate-data` first.")
    try:
        source_metadata = verify_snapshot(args.input)
    except (OSError, ValueError) as exc:
        parser.error(f"Input is not the verified pinned dataset snapshot: {exc}")
    try:
        raw = read_source(args.input)
        data_quality = population_audit(raw, start_date=args.start_date)
        eligible = prepare_population(raw, start_date=args.start_date)
        result = train_experiment(
            eligible,
            args.output_dir,
            source_metadata["sha256"],
            data_quality=data_quality,
            start_date=args.start_date,
        )
    except (OSError, ValueError) as exc:
        parser.error(f"Training input or experiment validation failed: {exc}")
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "model_version": result["model_version"],
                "data_sha256": result["data_sha256"],
                "release_status": "research_only",
                "test_metrics": result["models"]["lightgbm_log_price"],
            },
            indent=2,
        )
    )


def backtest_main() -> None:
    parser = argparse.ArgumentParser(
        description="Run preregistered expanding-window backtests for Dubai DLD valuation"
    )
    parser.add_argument(
        "--input", type=Path, default=Path("data/raw/dld_sales_transactions.parquet")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/backtest"))
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--bootstrap-replicates", type=int, default=1_000)
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"Input file not found: {args.input}. Run `realestate-data` first.")
    try:
        source_metadata = verify_snapshot(args.input)
        raw = read_source(args.input)
        eligible = prepare_population(raw, start_date=args.start_date)
        result = rolling_origin_backtest(
            eligible,
            source_metadata["sha256"],
            args.output_dir,
            origins=DEFAULT_ORIGINS,
            bootstrap_replicates=args.bootstrap_replicates,
        )
    except (OSError, ValueError) as exc:
        parser.error(f"Backtest input or experiment validation failed: {exc}")
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "status": result["status"],
                "origins": [
                    {
                        "name": row["name"],
                        "n": row["test_n"],
                        "baseline_wape": row["baseline_metrics"]["wape"],
                        "model_wape": row["model_metrics"]["wape"],
                        "pi80_coverage": row["model_metrics"]["pi_80_empirical_coverage"],
                    }
                    for row in result["origins"]
                ],
            },
            indent=2,
        )
    )


def serve_main() -> None:
    parser = argparse.ArgumentParser(description="Serve the local reviewed valuation artifact")
    parser.add_argument("--model", type=Path, default=Path("reports/run/model.joblib"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--allow-research",
        action="store_true",
        help=(
            "Explicitly enable predictions from a research-only artifact; never use for production."
        ),
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65_535:
        parser.error("--port must be between 1 and 65535")
    if not args.model.exists():
        parser.error(f"Model artifact not found: {args.model}. Run `realestate-train` first.")
    import uvicorn

    from .api import create_app

    if args.allow_research:
        print(
            "WARNING: research-only model failed release gates; not for production.",
            file=sys.stderr,
        )
    uvicorn.run(
        create_app(args.model, allow_research=args.allow_research),
        host=args.host,
        port=args.port,
    )
