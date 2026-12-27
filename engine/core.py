"""Offline catalog and scenario analysis over committed walk-forward evidence."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BOOTSTRAP_SEED = 20251227
DEFAULT_START = "2020-01-01"
ROW_LIMIT = 500
CHART_LIMIT = 500


@lru_cache(maxsize=1)
def _snapshot() -> tuple[pd.DataFrame, dict[str, Any]]:
    predictions = pd.read_csv(
        DATA_DIR / "predictions.csv",
        parse_dates=["signal_date", "execution_date", "outcome_date", "training_label_end_date"],
    )
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    if predictions.empty:
        raise RuntimeError("committed prediction snapshot is empty")
    return predictions, manifest


def _controls(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    predictions, _ = _snapshot()
    earliest = predictions["signal_date"].min().date().isoformat()
    latest = predictions["signal_date"].max().date().isoformat()
    start = min(max(DEFAULT_START, earliest), latest)
    return [
        {
            "key": "asset",
            "label": "Asset",
            "type": "select",
            "default": "basket",
            "options": [
                {"value": "basket", "label": "Equal-weight basket (AAPL, MSFT, SPY)"},
                {"value": "AAPL", "label": "Apple (AAPL)"},
                {"value": "MSFT", "label": "Microsoft (MSFT)"},
                {"value": "SPY", "label": "S&P 500 ETF (SPY)"},
            ],
        },
        {
            "key": "start_date",
            "label": "Signal start date",
            "type": "date",
            "min": earliest,
            "max": latest,
            "default": start,
        },
        {
            "key": "end_date",
            "label": "Signal end date",
            "type": "date",
            "min": earliest,
            "max": latest,
            "default": latest,
        },
        {
            "key": "fee_bps",
            "label": "Trading fee",
            "type": "range",
            "min": 0,
            "max": 50,
            "step": 1,
            "default": 5,
            "unit": "bps per unit turnover",
        },
        {
            "key": "threshold_bps",
            "label": "Signal threshold",
            "type": "range",
            "min": 0,
            "max": 100,
            "step": 5,
            "default": 0,
            "unit": "bps",
        },
        {
            "key": "bootstrap_paths",
            "label": "Bootstrap paths",
            "type": "range",
            "min": 200,
            "max": 2000,
            "step": 100,
            "default": 500,
        },
    ]


def catalog() -> dict[str, Any]:
    predictions, manifest = _snapshot()
    prices = manifest["prices"]
    eval_dates = predictions["signal_date"]
    return {
        "title": "Return Window",
        "description": (
            "Causal daily-return forecasts with walk-forward trading and uncertainty analysis."
        ),
        "source": "Yahoo Finance chart API; adjusted close prices",
        "source_url": "https://query1.finance.yahoo.com/v8/finance/chart/AAPL",
        "snapshot": (
            f"Adjusted-close observations {prices['first_date']} to {prices['last_date']} "
            f"({', '.join(manifest['symbols'])}); held-out signal dates "
            f"{eval_dates.min().date().isoformat()} to {eval_dates.max().date().isoformat()}."
        ),
        "methods": [
            (
                "A random forest is refit monthly using only labels whose outcomes "
                "are known by the refit date; a trailing historical-mean forecast "
                "is the comparison."
            ),
            (
                "Signals are formed after close t, executed at close t+1, and earn "
                "the t+1-to-t+2 adjusted-close return. Fees use absolute position turnover."
            ),
            (
                "A seeded circular moving-block bootstrap resamples paired daily "
                "outcomes and reports return uncertainty and drawdown."
            ),
            (
                "The fixed AAPL/MSFT/SPY set is not survivorship-bias-free. Shorting "
                "assumes no borrow costs, taxes, market impact, or constraints; "
                "results are research evidence, not investment advice."
            ),
        ],
        "controls": _controls(manifest),
    }


def _number(params: dict[str, Any], key: str, default: int, minimum: int, maximum: int) -> int:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    if value < minimum or value > maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}")
    if not float(value).is_integer():
        raise ValueError(f"{key} must be a whole number")
    return int(value)


def _date(value: Any, key: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{key} must be an ISO date string")
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be an ISO date string") from error
    if parsed.tz is not None or parsed.strftime("%Y-%m-%d") != value:
        raise ValueError(f"{key} must be an ISO date string")
    return value


def _strategy_returns(
    forecasts: pd.DataFrame,
    actuals: pd.DataFrame,
    threshold: float,
    fee_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prediction_values = forecasts.to_numpy(dtype=float)
    actual_values = actuals.to_numpy(dtype=float)
    positions = np.where(
        prediction_values > threshold,
        1.0,
        np.where(prediction_values < -threshold, -1.0, 0.0),
    )
    turnover = np.abs(np.diff(np.vstack((np.zeros((1, positions.shape[1])), positions)), axis=0))
    net = positions * actual_values - turnover * fee_rate
    return net.mean(axis=1), positions.mean(axis=1), turnover.mean(axis=1)


def _equity(returns: np.ndarray) -> np.ndarray:
    if not len(returns):
        return np.array([], dtype=float)
    return np.cumprod(1.0 + returns)


def _max_drawdown(returns: np.ndarray) -> float:
    equity = _equity(returns)
    if not len(equity):
        return math.nan
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    return float(np.min(equity / peaks - 1.0))


def _block_bootstrap(
    returns: np.ndarray, *, paths: int, block_length: int = 5, seed: int = BOOTSTRAP_SEED
) -> dict[str, Any]:
    observations = np.asarray(returns, dtype=float)
    if observations.ndim == 1:
        observations = observations[:, None]
    if observations.ndim != 2 or observations.shape[0] == 0:
        raise ValueError("bootstrap requires at least one daily return")
    if not np.isfinite(observations).all():
        raise ValueError("bootstrap returns must be finite")
    rng = np.random.default_rng(seed)
    count = observations.shape[0]
    block_count = math.ceil(count / block_length)
    starts = rng.integers(0, count, size=(paths, block_count))
    offsets = np.arange(block_length)
    indices = (starts[:, :, None] + offsets[None, None, :]) % count
    sampled_indices = indices.reshape(paths, -1)[:, :count]
    sampled = observations[sampled_indices]
    ending = np.prod(1.0 + sampled, axis=1) - 1.0
    equity = np.cumprod(1.0 + sampled, axis=1)
    initial_peaks = np.ones((paths, 1, observations.shape[1]))
    peaks = np.maximum.accumulate(np.concatenate((initial_peaks, equity), axis=1), axis=1)[:, 1:]
    drawdowns = np.min(equity / peaks - 1.0, axis=1)[:, 0]
    comparison_probabilities = {}
    if observations.shape[1] > 1:
        comparison_probabilities = {
            "strategy_beats_historical_mean": float(np.mean(ending[:, 0] > ending[:, 1])),
        }
    if observations.shape[1] > 2:
        comparison_probabilities["strategy_beats_buy_and_hold"] = float(
            np.mean(ending[:, 0] > ending[:, 2])
        )
    return {
        "paths": int(paths),
        "seed": seed,
        "block_length_sessions": block_length,
        "probability_positive_return": float(np.mean(ending[:, 0] > 0)),
        "return_percentiles": {
            "p05": float(np.percentile(ending[:, 0], 5) * 100),
            "p50": float(np.percentile(ending[:, 0], 50) * 100),
            "p95": float(np.percentile(ending[:, 0], 95) * 100),
        },
        "max_drawdown_percentiles": {
            "p05": float(np.percentile(drawdowns, 5) * 100),
            "p50": float(np.percentile(drawdowns, 50) * 100),
            "p95": float(np.percentile(drawdowns, 95) * 100),
        },
        "paired_comparison_probabilities": comparison_probabilities,
    }


def _chart_indices(first: np.ndarray, second: np.ndarray, limit: int) -> np.ndarray:
    count = len(first)
    if count <= limit:
        return np.arange(count)
    bucket_size = math.ceil(count / max(1, (limit - 2) // 2))
    selected = {0, count - 1}
    for start in range(0, count, bucket_size):
        stop = min(start + bucket_size, count)
        for values in (first, second):
            segment = values[start:stop]
            selected.add(start + int(np.argmin(segment)))
            selected.add(start + int(np.argmax(segment)))
    if len(selected) > limit:
        ordered = sorted(selected)
        positions = np.linspace(0, len(ordered) - 1, limit, dtype=int)
        selected = {ordered[position] for position in positions}
        selected.update((0, count - 1))
    return np.array(sorted(selected))


def _empty_result(reason: str, asset: str, start: str, end: str) -> dict[str, Any]:
    labels = (
        "Random-forest strategy return",
        "Buy-and-hold return",
        "Random-forest forecast MAE",
        "Bootstrap probability of positive return",
    )
    units = ("%", "%", "bps", "%")
    return {
        "metrics": [
            {"label": label, "value": None, "unit": unit, "detail": reason}
            for label, unit in zip(labels, units, strict=True)
        ],
        "chart": {
            "title": "Held-out equity curves",
            "unit": "growth of $1",
            "a": "Random forest",
            "b": "Historical mean",
            "points": [],
        },
        "rows": [],
        "note": reason,
        "extra": {"asset": asset, "start_date": start, "end_date": end, "observations": 0},
    }


def analyze(params: dict[str, Any]) -> dict[str, Any]:
    """Analyze committed evidence; performs no network access and fits no model."""
    if not isinstance(params, dict):
        raise ValueError("params must be a dictionary")
    allowed = {"asset", "start_date", "end_date", "fee_bps", "threshold_bps", "bootstrap_paths"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"unknown parameters: {', '.join(sorted(unknown))}")
    predictions, manifest = _snapshot()
    defaults = {control["key"]: control["default"] for control in _controls(manifest)}
    values = {**defaults, **params}
    asset = values["asset"]
    if not isinstance(asset, str):
        raise ValueError("asset must be basket or one of the catalog symbols")
    if asset not in {"basket", *manifest["symbols"]}:
        raise ValueError("asset must be basket or one of the catalog symbols")
    start = _date(values["start_date"], "start_date")
    end = _date(values["end_date"], "end_date")
    minimum = predictions["signal_date"].min().date().isoformat()
    maximum = predictions["signal_date"].max().date().isoformat()
    if start > end:
        raise ValueError("start_date must not be after end_date")
    if start < minimum or end > maximum:
        raise ValueError(f"date range must be within available signal dates {minimum} to {maximum}")
    fee_bps = _number(values, "fee_bps", 5, 0, 50)
    threshold_bps = _number(values, "threshold_bps", 0, 0, 100)
    bootstrap_paths = _number(values, "bootstrap_paths", 500, 200, 2000)
    if threshold_bps % 5:
        raise ValueError("threshold_bps must use 5 bps increments")
    if (bootstrap_paths - 200) % 100:
        raise ValueError("bootstrap_paths must use 100-path increments")

    selected_symbols = manifest["symbols"] if asset == "basket" else [asset]
    selected = predictions[
        predictions["symbol"].isin(selected_symbols)
        & predictions["signal_date"].between(start, end)
    ].copy()
    if selected.empty:
        return _empty_result(
            "No walk-forward prediction dates fall inside the selected signal-date window.",
            asset,
            start,
            end,
        )

    wide = selected.pivot(
        index="signal_date",
        columns="symbol",
        values=["predicted_return", "historical_mean", "actual_return"],
    )
    complete = wide.dropna()
    excluded = len(wide) - len(complete)
    if complete.empty:
        return _empty_result(
            "No dates have complete predictions and realized returns for every selected asset.",
            asset,
            start,
            end,
        )
    ledger = pd.DataFrame(index=complete.index)
    for key in ("predicted_return", "historical_mean", "actual_return"):
        ledger[key] = complete[key].mean(axis=1)
    forecasts = complete["predicted_return"]
    mean_forecasts = complete["historical_mean"]
    actuals = complete["actual_return"]
    dates = complete.index
    date_by_signal = selected.drop_duplicates("signal_date").set_index("signal_date")
    ledger["execution_date"] = date_by_signal.loc[dates, "execution_date"]
    ledger["outcome_date"] = date_by_signal.loc[dates, "outcome_date"]
    ledger["training_label_end_date"] = date_by_signal.loc[dates, "training_label_end_date"]
    if (pd.to_datetime(ledger["training_label_end_date"]) > pd.to_datetime(dates)).any():
        raise RuntimeError("prediction artifact violates the training-label timing contract")

    fee_rate = fee_bps / 10000
    threshold = threshold_bps / 10000
    rf_returns, rf_positions, rf_turnover = _strategy_returns(
        forecasts, actuals, threshold, fee_rate
    )
    mean_returns, mean_positions, mean_turnover = _strategy_returns(
        mean_forecasts, actuals, threshold, fee_rate
    )
    benchmark_turnover = np.zeros(len(ledger))
    benchmark_turnover[0] = 1.0
    buy_hold_returns = ledger["actual_return"].to_numpy(dtype=float) - benchmark_turnover * fee_rate
    rf_equity = _equity(rf_returns)
    mean_equity = _equity(mean_returns)
    buy_hold_equity = _equity(buy_hold_returns)
    paired_returns = np.column_stack((rf_returns, mean_returns, buy_hold_returns))
    boot = _block_bootstrap(paired_returns, paths=bootstrap_paths)
    mae = float(np.mean(np.abs(forecasts.to_numpy() - actuals.to_numpy())))
    mean_mae = float(np.mean(np.abs(mean_forecasts.to_numpy() - actuals.to_numpy())))
    strategy_return = float(rf_equity[-1] - 1)
    mean_return = float(mean_equity[-1] - 1)
    benchmark_return = float(buy_hold_equity[-1] - 1)
    bootstrap_probability = boot["probability_positive_return"] * 100
    mae_gap_bps = abs(mae - mean_mae) * 10000
    mae_comparison = "below" if mae < mean_mae else "above"

    points = []
    for index in _chart_indices(rf_equity, mean_equity, CHART_LIMIT):
        points.append(
            {
                "x": pd.Timestamp(ledger["outcome_date"].iloc[index]).date().isoformat(),
                "a": float(rf_equity[index]),
                "b": float(mean_equity[index]),
            }
        )
    rows = []
    for index in range(max(0, len(ledger) - ROW_LIMIT), len(ledger)):
        rows.append(
            {
                "signal_date": pd.Timestamp(dates[index]).date().isoformat(),
                "execution_date": pd.Timestamp(ledger["execution_date"].iloc[index])
                .date()
                .isoformat(),
                "outcome_date": pd.Timestamp(ledger["outcome_date"].iloc[index]).date().isoformat(),
                "random_forest_prediction_bps": float(
                    ledger["predicted_return"].iloc[index] * 10000
                ),
                "historical_mean_prediction_bps": float(
                    ledger["historical_mean"].iloc[index] * 10000
                ),
                "realized_return_percent": float(ledger["actual_return"].iloc[index] * 100),
                "random_forest_position": float(rf_positions[index]),
                "historical_mean_position": float(mean_positions[index]),
                "random_forest_net_return_percent": float(rf_returns[index] * 100),
                "historical_mean_net_return_percent": float(mean_returns[index] * 100),
                "buy_and_hold_net_return_percent": float(buy_hold_returns[index] * 100),
                "random_forest_turnover": float(rf_turnover[index]),
                "random_forest_equity": float(rf_equity[index]),
            }
        )
    strategy_delta = (strategy_return - mean_return) * 100
    return {
        "metrics": [
            {
                "label": "Random-forest strategy return",
                "value": round(strategy_return * 100, 2),
                "unit": "%",
                "detail": (
                    f"Net of fees; {strategy_delta:+.2f} percentage points vs "
                    f"historical-mean policy. Max drawdown "
                    f"{_max_drawdown(rf_returns) * 100:.2f}%."
                ),
            },
            {
                "label": "Buy-and-hold return",
                "value": round(benchmark_return * 100, 2),
                "unit": "%",
                "detail": (
                    "Equal-weight long-only benchmark on the same holding dates, "
                    "including initial entry fee; strategy difference "
                    f"{(strategy_return - benchmark_return) * 100:+.2f} percentage points."
                ),
            },
            {
                "label": "Random-forest forecast MAE",
                "value": round(mae * 10000, 2),
                "unit": "bps",
                "detail": (
                    f"Out-of-sample MAE {mae * 10000:.2f} bps; historical-mean "
                    f"forecast MAE {mean_mae * 10000:.2f} bps "
                    f"(random forest is {mae_gap_bps:.2f} bps {mae_comparison})."
                ),
            },
            {
                "label": "Bootstrap probability of positive return",
                "value": round(bootstrap_probability, 2),
                "unit": "%",
                "detail": (
                    f"Seeded paired circular block bootstrap; {bootstrap_paths} paths, "
                    "5-session blocks; p05/p50/p95 ending returns "
                    f"{boot['return_percentiles']['p05']:.2f}/"
                    f"{boot['return_percentiles']['p50']:.2f}/"
                    f"{boot['return_percentiles']['p95']:.2f}%."
                ),
            },
        ],
        "chart": {
            "title": "Held-out net equity curves",
            "unit": "growth of $1",
            "a": "Random forest",
            "b": "Historical mean",
            "points": points,
        },
        "rows": rows,
        "note": (
            "Adjusted-close returns; signal after close t, execute at close t+1, "
            "hold through close t+2. Fees are bps per unit notional turnover; "
            "short positions omit borrow costs and financing. "
            f"Excluded {excluded} incomplete cross-asset dates; rows show the latest "
            f"{min(len(rows), ROW_LIMIT)} of {len(ledger)} sessions. "
            "The fixed asset set has survivorship limitations; not investment advice."
        ),
        "extra": {
            "asset": asset,
            "symbols": selected_symbols,
            "signal_date_start": pd.Timestamp(dates.min()).date().isoformat(),
            "signal_date_end": pd.Timestamp(dates.max()).date().isoformat(),
            "paired_sessions": len(ledger),
            "excluded_incomplete_dates": excluded,
            "mean_policy_return_percent": mean_return * 100,
            "mean_policy_mae_bps": mean_mae * 10000,
            "mean_policy_max_drawdown_percent": _max_drawdown(mean_returns) * 100,
            "random_forest_max_drawdown_percent": _max_drawdown(rf_returns) * 100,
            "buy_and_hold_turnover": float(benchmark_turnover.sum()),
            "random_forest_turnover": float(rf_turnover.sum()),
            "bootstrap": boot,
            "assumptions": {
                "execution": "next available adjusted close after signal",
                "holding_period": "one daily close-to-close interval after execution",
                "shorting": "symmetric daily returns; no borrow or financing costs",
                "position_sizing": "equal weight, one-unit long, short, or cash per selected asset",
                "fee_application": "fee_bps * absolute position change / 10000",
            },
        },
    }
