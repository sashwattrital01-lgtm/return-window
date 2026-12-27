# Methods and reproducibility

## Data and terms

The committed `data/prices.csv` contains daily adjusted-close observations for
AAPL, MSFT, and SPY from Yahoo Finance's chart API:

`https://query1.finance.yahoo.com/v8/finance/chart/{symbol}`

The snapshot is compact, derived market data; it contains no credentials or
raw response payload. `data/manifest.json` records the actual per-symbol source
dates, row counts, build versions, and SHA-256 hashes. `data/eda.json` is
generated from those observed prices without filling missing sessions.

Yahoo Finance data is subject to Yahoo's [Terms of Service](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html)
and is provided for personal, non-commercial use; consult the terms before
redistributing or commercial use. This repository's compact snapshot is
provided for reproducible local analysis, not as an official Yahoo data feed.
The fixed AAPL/MSFT/SPY set has survivorship and selection bias. AAPL and MSFT
are individual equities; SPY is an ETF proxy for the S&P 500, not the index
itself.

## Forecast and execution timing

For adjusted close \(P_t\), features at close \(t\) use only returns, rolling
means, volatility, and moving-average distance computed through \(P_t\).
The target associated with those features is

\[
y_t = P_{t+2}/P_{t+1} - 1.
\]

The forecast is made after close \(t\), the position is entered at close
\(t+1\), and the realized one-session holding return is from close \(t+1\) to
close \(t+2\). Monthly model fits use only labels whose outcome date is on or
before the fit date. The included prediction rows record the latest training
label outcome date and count so this can be checked directly.

The model is an 80-tree `RandomForestRegressor`, maximum depth 5, minimum leaf
size 10, seed 2025. It is retrained monthly per symbol with an expanding window
after at least 252 valid training rows. The comparison forecast is the mean of
those same matured training labels. No prediction-time network or model fit
occurs: analysis loads the precomputed evidence.

## Trading and evaluation

Each selected asset takes a unit long position when its forecast exceeds the
threshold, a unit short position when it is below the negative threshold, and
otherwise stays in cash. Basket returns and positions are equal-weighted across
symbols on complete paired dates. Daily net return is

\[
r_t^{net}=w_t r_t - c |w_t-w_{t-1}|,
\]

where \(c\) is fee basis points divided by 10,000; the initial move from cash
incurs a fee. The buy-and-hold comparator is equal-weight long-only on the same
dates and includes an initial entry fee. Forecast MAE is reported in basis
points. Returns and chart equity are compounded from the same held-out
one-session observations; chart points retain local maxima and minima when
downsampled.

The uncertainty estimate uses a seeded circular moving-block bootstrap
(default seed 20251227, 5-session blocks) over the paired daily strategy
returns. It reports the positive-ending-return fraction, ending-return
percentiles, and maximum-drawdown percentiles. This is a historical resampling
summary, not a guarantee or a calibrated probability of future profit.

## Limitations

Adjusted closes avoid known split and dividend discontinuities where supplied
by the source, but historical constituents and delisted securities are absent.
Daily adjusted closes do not model intraday fills, bid/ask spreads, market
impact, borrow availability/costs, financing, taxes, or capacity. Short returns
are symmetric arithmetic returns with no borrow charge. The use of daily
closes, one fixed universe, a single model family, and historical tuning creates
material model and market-regime risk. Results are educational research, not
investment advice.

## Rebuild

Python 3.11 and `uv` are required. The checked-in price snapshot makes the
default rebuild offline:

```powershell
uv sync --python 3.11
uv run --locked python -m engine.build
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Refresh actual history from Yahoo before rebuilding:

```powershell
uv run --locked python -m engine.build --refresh
```

Refresh uses request timeouts, three retries with backoff, schema/date/value
validation, atomic raw-cache writes under ignored `data/raw/`, and cached
response recovery if a fresh source request fails. Cached fallback is reported
to stderr. The raw responses are intentionally not committed. Artifact hashes
and observation windows are regenerated in `data/manifest.json`.

## Python API

`engine.catalog()` returns the required catalog metadata and controls.
`engine.analyze(params)` merges catalog defaults and returns exactly four
metrics, a pair of comparable equity series, a daily evidence ledger (latest
500 rows maximum), a limitations/exclusions note, and project-specific bootstrap
and assumption details. Inputs are `asset`, `start_date`, `end_date`,
`fee_bps`, `threshold_bps`, and `bootstrap_paths`. Missing values use catalog
defaults; unknown or invalid values raise `ValueError`. Analysis does not call
the network or fit a model.
