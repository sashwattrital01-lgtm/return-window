"""Rebuild compact price evidence, walk-forward forecasts, and EDA artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from .features import FEATURE_COLUMNS, MIN_TRAIN_ROWS, MODEL_SEED, walk_forward_predictions
from .ingest import SYMBOLS, fetch_prices

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _load_prices(refresh: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    price_path = DATA_DIR / "prices.csv"
    manifest_path = DATA_DIR / "manifest.json"
    if refresh:
        prices, sources = fetch_prices(raw_dir=DATA_DIR / "raw")
        fallbacks = [
            symbol for symbol, source in sources.items() if source["retrieval"] != "network"
        ]
        if fallbacks:
            print(
                "Warning: refreshed using validated cached Yahoo responses for "
                f"{', '.join(fallbacks)}.",
                file=sys.stderr,
            )
    elif price_path.exists():
        prices = pd.read_csv(price_path)
        old_manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        )
        sources = old_manifest.get("sources", {})
    else:
        raise FileNotFoundError(
            "data/prices.csv is missing; run "
            "`python -m engine.build --refresh` to ingest public data"
        )

    expected = set(SYMBOLS)
    actual = set(prices["symbol"].unique())
    if actual != expected:
        raise ValueError(
            f"price snapshot symbols must be {sorted(expected)}, found {sorted(actual)}"
        )
    prices["date"] = pd.to_datetime(prices["date"], errors="raise").dt.strftime("%Y-%m-%d")
    prices["adj_close"] = pd.to_numeric(prices["adj_close"], errors="raise")
    if prices.duplicated(["symbol", "date"]).any():
        raise ValueError("price snapshot contains duplicate symbol/date rows")
    if not np.isfinite(prices["adj_close"].to_numpy()).all() or (prices["adj_close"] <= 0).any():
        raise ValueError("adjusted close values must be finite and positive")
    for symbol, group in prices.groupby("symbol"):
        if len(group) < 1000:
            raise ValueError(
                f"{symbol} has only {len(group)} price observations; expected at least 1000"
            )
        if not group["date"].is_monotonic_increasing:
            raise ValueError(f"{symbol} price dates must be sorted")
    return prices.sort_values(["date", "symbol"]).reset_index(drop=True), sources


def _eda(prices: pd.DataFrame) -> dict[str, Any]:
    summaries = []
    for symbol, group in prices.groupby("symbol", sort=True):
        close = group.sort_values("date")["adj_close"].astype(float)
        returns = close.pct_change(fill_method=None).dropna()
        summaries.append(
            {
                "symbol": symbol,
                "observations": len(group),
                "first_date": group["date"].iloc[0],
                "last_date": group["date"].iloc[-1],
                "first_adjusted_close": float(close.iloc[0]),
                "last_adjusted_close": float(close.iloc[-1]),
                "daily_return_mean": float(returns.mean()),
                "daily_return_std": float(returns.std(ddof=1)),
                "daily_return_min": float(returns.min()),
                "daily_return_max": float(returns.max()),
                "annualized_return_volatility": float(returns.std(ddof=1) * np.sqrt(252)),
            }
        )
    return {
        "description": (
            "Descriptive statistics on observed adjusted closes and close-to-close "
            "returns; no imputation."
        ),
        "symbols": summaries,
    }


def build(*, refresh: bool = False) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prices, sources = _load_prices(refresh)
    prices = prices.loc[:, ["date", "symbol", "adj_close"]]
    predictions = walk_forward_predictions(prices)
    eda = _eda(prices)

    price_path = DATA_DIR / "prices.csv"
    prediction_path = DATA_DIR / "predictions.csv"
    eda_path = DATA_DIR / "eda.json"
    if refresh or not price_path.exists():
        temporary_prices = price_path.with_suffix(".csv.part")
        prices.to_csv(temporary_prices, index=False, float_format="%.10f")
        temporary_prices.replace(price_path)
    temporary_predictions = prediction_path.with_suffix(".csv.part")
    predictions.to_csv(temporary_predictions, index=False, float_format="%.12g")
    temporary_predictions.replace(prediction_path)
    _write_json(eda_path, eda)

    manifest: dict[str, Any] = {
        "format_version": 1,
        "built_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "Yahoo Finance chart API (daily adjusted close)",
        "source_url_template": "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
        "sources": sources,
        "symbols": list(SYMBOLS),
        "prices": {
            "first_date": prices["date"].min(),
            "last_date": prices["date"].max(),
            "observations": int(len(prices)),
            "sha256": _digest(price_path),
        },
        "predictions": {
            "first_signal_date": predictions["signal_date"].min(),
            "last_signal_date": predictions["signal_date"].max(),
            "observations": int(len(predictions)),
            "sha256": _digest(prediction_path),
        },
        "eda_sha256": _digest(eda_path),
        "model": {
            "name": "RandomForestRegressor",
            "n_estimators": 80,
            "max_depth": 5,
            "min_samples_leaf": 10,
            "random_state": MODEL_SEED,
            "monthly_refit": True,
            "minimum_training_rows": MIN_TRAIN_ROWS,
            "feature_columns": list(FEATURE_COLUMNS),
            "target": "adjusted_close[t+2] / adjusted_close[t+1] - 1",
            "signal_execution": "signal at close t, execute close t+1, hold t+1 to t+2",
        },
        "runtime": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
    }
    _write_json(DATA_DIR / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="download current Yahoo Finance adjusted-close history before rebuilding artifacts",
    )
    arguments = parser.parse_args()
    manifest = build(refresh=arguments.refresh)
    print(
        "Built "
        f"{manifest['prices']['observations']} prices and "
        f"{manifest['predictions']['observations']} walk-forward predictions "
        f"({manifest['predictions']['first_signal_date']} to "
        f"{manifest['predictions']['last_signal_date']})."
    )


if __name__ == "__main__":
    main()
