import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import analyze, catalog
from engine.core import _block_bootstrap
from engine.features import walk_forward_predictions

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def test_committed_snapshot_integrity_and_provenance():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for name, record in (
        ("prices.csv", manifest["prices"]),
        ("predictions.csv", manifest["predictions"]),
    ):
        digest = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        assert digest == record["sha256"]

    prices = pd.read_csv(DATA / "prices.csv")
    assert set(prices["symbol"]) == set(manifest["symbols"])
    assert prices.groupby("symbol")["date"].apply(lambda dates: dates.is_monotonic_increasing).all()
    assert prices.groupby("symbol")["date"].nunique().eq(prices.groupby("symbol").size()).all()
    assert np.isfinite(prices["adj_close"]).all()
    assert (prices["adj_close"] > 0).all()
    assert (prices.groupby("symbol").size() > 1000).all()
    assert all(
        "query1.finance.yahoo.com" in source["url"] for source in manifest["sources"].values()
    )
    eda = json.loads((DATA / "eda.json").read_text(encoding="utf-8"))
    assert {summary["symbol"] for summary in eda["symbols"]} == set(manifest["symbols"])
    assert all(np.isfinite(summary["daily_return_std"]) for summary in eda["symbols"])


def test_prediction_targets_and_training_are_strictly_causal():
    predictions = pd.read_csv(
        DATA / "predictions.csv",
        parse_dates=["signal_date", "execution_date", "outcome_date", "training_label_end_date"],
    )
    prices = pd.read_csv(DATA / "prices.csv", parse_dates=["date"])
    assert (predictions["training_label_end_date"] <= predictions["signal_date"]).all()
    assert (predictions["signal_date"] < predictions["execution_date"]).all()
    assert (predictions["execution_date"] < predictions["outcome_date"]).all()
    assert (predictions["training_rows"] >= 252).all()

    sampled = predictions.iloc[:: max(1, len(predictions) // 50)]
    for row in sampled.itertuples():
        asset = prices[prices["symbol"] == row.symbol].set_index("date")["adj_close"]
        expected = asset.loc[row.outcome_date] / asset.loc[row.execution_date] - 1
        assert row.actual_return == pytest.approx(expected, abs=2e-9)


def test_walk_forward_fit_excludes_unmatured_labels():
    dates = pd.bdate_range("2020-01-01", periods=360)
    rng = np.random.default_rng(91)
    returns = rng.normal(0.0002, 0.01, len(dates))
    prices = pd.DataFrame(
        {
            "date": dates,
            "symbol": "TEST",
            "adj_close": 100 * np.cumprod(1 + returns),
        }
    )
    predictions = walk_forward_predictions(prices, min_train_rows=80, n_estimators=5)
    assert len(predictions) > 0
    assert (
        pd.to_datetime(predictions["training_label_end_date"])
        <= pd.to_datetime(predictions["signal_date"])
    ).all()
    assert (
        (pd.to_datetime(predictions["execution_date"]) - pd.to_datetime(predictions["signal_date"]))
        .dt.days.gt(0)
        .all()
    )
    assert (
        (
            pd.to_datetime(predictions["outcome_date"])
            - pd.to_datetime(predictions["execution_date"])
        )
        .dt.days.gt(0)
        .all()
    )
    signal = predictions.iloc[50]
    changed_prices = prices.copy()
    execution_date = pd.Timestamp(signal["execution_date"])
    changed_prices.loc[changed_prices["date"] == execution_date, "adj_close"] *= 1.25
    changed_predictions = walk_forward_predictions(
        changed_prices, min_train_rows=80, n_estimators=5
    )
    changed_signal = changed_predictions.loc[
        changed_predictions["signal_date"] == signal["signal_date"]
    ].iloc[0]
    assert changed_signal["predicted_return"] == pytest.approx(signal["predicted_return"])
    assert changed_signal["actual_return"] != pytest.approx(signal["actual_return"])


def test_catalog_and_analysis_contract_are_json_safe_and_deterministic():
    listing = catalog()
    assert set(listing) == {
        "title",
        "description",
        "source",
        "source_url",
        "snapshot",
        "methods",
        "controls",
    }
    assert 3 <= len(listing["controls"]) <= 6
    assert listing["source_url"].startswith("https://")

    first = analyze({})
    second = analyze({})
    json.dumps(first, allow_nan=False)
    assert first == second
    assert set(first) == {"metrics", "chart", "rows", "note", "extra"}
    assert len(first["metrics"]) == 4
    assert all(set(metric) == {"label", "value", "unit", "detail"} for metric in first["metrics"])
    assert first["chart"]["a"] != first["chart"]["b"]
    assert len(first["chart"]["points"]) <= 500
    assert len(first["rows"]) <= 500
    assert all(
        np.isfinite(point["a"]) and np.isfinite(point["b"]) for point in first["chart"]["points"]
    )


def test_inputs_change_scenarios_and_invalid_inputs_are_rejected():
    baseline = analyze({"bootstrap_paths": 200})
    costly = analyze({"bootstrap_paths": 200, "fee_bps": 50})
    assert costly["metrics"][0]["value"] <= baseline["metrics"][0]["value"]
    assert costly["extra"]["random_forest_turnover"] == baseline["extra"]["random_forest_turnover"]

    thresholded = analyze({"bootstrap_paths": 200, "threshold_bps": 100})
    assert (
        thresholded["extra"]["random_forest_turnover"]
        <= baseline["extra"]["random_forest_turnover"]
    )
    with pytest.raises(ValueError, match="unknown parameters"):
        analyze({"lookahead": True})
    with pytest.raises(ValueError, match="start_date must not be after"):
        analyze({"start_date": "2022-01-01", "end_date": "2021-01-01"})
    with pytest.raises(ValueError, match="fee_bps must be between"):
        analyze({"fee_bps": 51})
    with pytest.raises(ValueError, match="whole number"):
        analyze({"bootstrap_paths": 250.5})
    with pytest.raises(ValueError, match="5 bps increments"):
        analyze({"threshold_bps": 7})


def test_window_without_any_signal_returns_explained_empty_result():
    date_controls = {control["key"]: control for control in catalog()["controls"]}
    start = pd.Timestamp(date_controls["start_date"]["min"])
    end = pd.Timestamp(date_controls["start_date"]["max"])
    weekend = next(
        date.date().isoformat() for date in pd.date_range(start, end) if date.weekday() >= 5
    )
    result = analyze({"start_date": weekend, "end_date": weekend, "bootstrap_paths": 200})
    assert result["rows"] == []
    assert all(metric["value"] is None for metric in result["metrics"])
    assert "No walk-forward prediction dates" in result["note"]


def test_block_bootstrap_is_seeded_and_reports_drawdown():
    returns = np.array([0.01, -0.02, 0.003, 0.015, -0.005, 0.004])
    first = _block_bootstrap(returns, paths=200)
    second = _block_bootstrap(returns, paths=200)
    assert first == second
    assert 0 <= first["probability_positive_return"] <= 1
    assert first["return_percentiles"]["p05"] <= first["return_percentiles"]["p50"]
    assert first["max_drawdown_percentiles"]["p50"] <= 0
    paired = _block_bootstrap(np.column_stack((returns, returns / 2, returns)), paths=200)
    comparisons = paired["paired_comparison_probabilities"]
    assert set(comparisons) == {
        "strategy_beats_historical_mean",
        "strategy_beats_buy_and_hold",
    }
    assert all(0 <= probability <= 1 for probability in comparisons.values())
