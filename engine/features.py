"""Causal feature construction and expanding-window prediction generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

FEATURE_COLUMNS = (
    "return_1",
    "return_2",
    "return_5",
    "return_10",
    "mean_return_5",
    "mean_return_20",
    "volatility_20",
    "price_vs_mean_20",
)
MIN_TRAIN_ROWS = 252
MODEL_SEED = 2025


def make_features(prices: pd.Series) -> pd.DataFrame:
    """Create close-of-day features; each value uses only prices through that date."""
    returns = prices.pct_change(fill_method=None)
    features = pd.DataFrame(index=prices.index)
    features["return_1"] = returns
    features["return_2"] = prices.pct_change(2, fill_method=None)
    features["return_5"] = prices.pct_change(5, fill_method=None)
    features["return_10"] = prices.pct_change(10, fill_method=None)
    features["mean_return_5"] = returns.rolling(5, min_periods=5).mean()
    features["mean_return_20"] = returns.rolling(20, min_periods=20).mean()
    features["volatility_20"] = returns.rolling(20, min_periods=20).std(ddof=1)
    features["price_vs_mean_20"] = prices / prices.rolling(20, min_periods=20).mean() - 1
    return features.loc[:, FEATURE_COLUMNS]


def make_labels(prices: pd.Series) -> pd.Series:
    """Return the close-to-close return after next-close execution."""
    return prices.shift(-2) / prices.shift(-1) - 1


def walk_forward_predictions(
    prices: pd.DataFrame,
    *,
    min_train_rows: int = MIN_TRAIN_ROWS,
    n_estimators: int = 80,
) -> pd.DataFrame:
    """Fit once per calendar month using only fully matured labels.

    A feature at close t is traded at close t+1 and evaluated close t+1 to t+2.
    Thus a training label is eligible at t only when its outcome is known by t.
    """
    required = {"date", "symbol", "adj_close"}
    if not required.issubset(prices.columns):
        raise ValueError(f"prices must contain {sorted(required)}")
    if min_train_rows < 1 or n_estimators < 1:
        raise ValueError("training row and tree counts must be positive")

    results: list[dict[str, object]] = []
    for symbol, group in prices.groupby("symbol", sort=True):
        ordered = group.sort_values("date").reset_index(drop=True)
        dates = pd.to_datetime(ordered["date"], errors="raise").dt.normalize()
        close = pd.Series(ordered["adj_close"].to_numpy(dtype=float), index=dates)
        if close.index.has_duplicates or not close.index.is_monotonic_increasing:
            raise ValueError(f"{symbol} dates must be unique and increasing")
        if not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
            raise ValueError(f"{symbol} adjusted closes must be finite and positive")

        features = make_features(close)
        labels = make_labels(close)
        valid_features = np.isfinite(features.to_numpy()).all(axis=1)
        valid_labels = np.isfinite(labels.to_numpy())
        valid = valid_features & valid_labels
        month_keys = dates.dt.to_period("M")
        fitted_month: pd.Period | None = None
        model: RandomForestRegressor | None = None
        historical_mean = 0.0
        training_count = 0
        label_end_date: pd.Timestamp | None = None

        for index, signal_date in enumerate(dates):
            month = month_keys.iloc[index]
            if fitted_month != month:
                matured_limit = index - 2
                training_indices = np.flatnonzero(valid[: max(0, matured_limit + 1)])
                if len(training_indices) < min_train_rows:
                    fitted_month = month
                    model = None
                    continue
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=5,
                    min_samples_leaf=10,
                    max_features=1.0,
                    random_state=MODEL_SEED,
                    n_jobs=1,
                )
                model.fit(
                    features.iloc[training_indices].to_numpy(),
                    labels.iloc[training_indices].to_numpy(),
                )
                historical_mean = float(labels.iloc[training_indices].mean())
                training_count = len(training_indices)
                label_end_date = dates.iloc[int(training_indices[-1]) + 2]
                fitted_month = month

            if model is None or not valid_features[index] or index + 2 >= len(dates):
                continue
            prediction = float(model.predict(features.iloc[[index]].to_numpy())[0])
            actual = float(labels.iloc[index])
            if not np.isfinite([prediction, historical_mean, actual]).all():
                raise ValueError(f"non-finite prediction encountered for {symbol} on {signal_date}")
            assert label_end_date is not None
            if label_end_date > signal_date:
                raise ValueError("walk-forward training included an unmatured label")
            results.append(
                {
                    "symbol": str(symbol),
                    "signal_date": signal_date.date().isoformat(),
                    "execution_date": dates.iloc[index + 1].date().isoformat(),
                    "outcome_date": dates.iloc[index + 2].date().isoformat(),
                    "predicted_return": prediction,
                    "historical_mean": historical_mean,
                    "actual_return": actual,
                    "training_label_end_date": label_end_date.date().isoformat(),
                    "training_rows": training_count,
                }
            )

    if not results:
        raise ValueError("insufficient history to produce held-out predictions")
    return pd.DataFrame(results).sort_values(["signal_date", "symbol"]).reset_index(drop=True)
