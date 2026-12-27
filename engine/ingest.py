"""Yahoo Finance chart API ingestion with retries and validated cache recovery."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

SYMBOLS = ("AAPL", "MSFT", "SPY")
SOURCE_TEMPLATE = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
START_EPOCH = 1420070400  # 2015-01-01 UTC


def _parse_chart(payload: dict[str, Any], symbol: str) -> pd.DataFrame:
    try:
        result = payload["chart"]["result"][0]
        metadata_symbol = result["meta"]["symbol"]
        timestamps = result["timestamp"]
        quote = result["indicators"]["quote"][0]
        adjusted = result["indicators"]["adjclose"][0]["adjclose"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(
            f"Yahoo response for {symbol} lacks adjusted daily observations"
        ) from error
    if metadata_symbol.upper() != symbol.upper():
        raise ValueError(
            f"Yahoo response symbol mismatch: requested {symbol}, received {metadata_symbol}"
        )
    if not (len(timestamps) == len(quote["close"]) == len(adjusted)):
        raise ValueError(f"Yahoo response has inconsistent array lengths for {symbol}")

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps, unit="s", utc=True).date.astype(str),
            "adj_close": adjusted,
            "close": quote["close"],
        }
    )
    frame = frame.dropna(subset=["adj_close"]).sort_values("date").reset_index(drop=True)
    if frame.empty or frame["date"].duplicated().any():
        raise ValueError(f"Yahoo response for {symbol} has no unique adjusted closes")
    values = frame["adj_close"].to_numpy(dtype=float)
    if not (values > 0).all() or not pd.Series(values).map(pd.notna).all():
        raise ValueError(f"Yahoo response for {symbol} contains invalid adjusted closes")
    if len(frame) < 1000:
        raise ValueError(f"Yahoo response for {symbol} unexpectedly has only {len(frame)} rows")
    frame.insert(1, "symbol", symbol)
    return frame


def _request_chart(symbol: str, timeout: float = 25.0) -> dict[str, Any]:
    params = {
        "period1": START_EPOCH,
        "period2": int(time.time()) + 86400,
        "interval": "1d",
        "events": "history",
    }
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = httpx.get(
                SOURCE_TEMPLATE.format(symbol=symbol),
                params=params,
                timeout=timeout,
                headers={"User-Agent": "return-window-research/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Yahoo chart response is not a JSON object")
            return payload
        except (httpx.HTTPError, ValueError) as error:
            last_error = error
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(
        f"failed to retrieve {symbol} after 3 attempts: {last_error}"
    ) from last_error


def fetch_prices(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    raw_dir: Path = Path("data/raw"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download all symbols; use a validated cached response if a source is unavailable."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    source_records: dict[str, Any] = {}
    for symbol in symbols:
        raw_path = raw_dir / f"{symbol.lower()}-chart.json"
        try:
            payload = _request_chart(symbol)
            frame = _parse_chart(payload, symbol)
            temporary = raw_path.with_suffix(".json.part")
            temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(temporary, raw_path)
            retrieval = "network"
        except (RuntimeError, ValueError) as network_error:
            if not raw_path.exists():
                raise RuntimeError(
                    f"cannot refresh {symbol}; no cached response is available"
                ) from network_error
            try:
                payload = json.loads(raw_path.read_text(encoding="utf-8"))
                frame = _parse_chart(payload, symbol)
            except (OSError, json.JSONDecodeError, ValueError) as cache_error:
                raise RuntimeError(
                    f"cannot refresh {symbol}; cached response is invalid"
                ) from cache_error
            retrieval = "validated-cache-fallback"
        frames.append(frame)
        source_records[symbol] = {
            "url": SOURCE_TEMPLATE.format(symbol=symbol),
            "retrieval": retrieval,
            "rows": len(frame),
            "first_date": frame["date"].iloc[0],
            "last_date": frame["date"].iloc[-1],
        }
    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(["symbol", "date"]).any():
        raise ValueError("ingested prices contain duplicate symbol/date observations")
    return combined.sort_values(["date", "symbol"]).reset_index(drop=True), source_records
