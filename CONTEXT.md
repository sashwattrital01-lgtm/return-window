# Return Window

## Decision and scope

Stock return predictor. Use real historical stock prices, e.g. AAPL, MSFT or diversified fixed stock set with adjusted prices and proven dates. Train a random forest vs historical mean for next-day returns from lagged returns, averages and volatility. Require execution lag after observing close, no hindsight price. Walk-forward held-out long/short vs buy-and-hold with turnover, fees and shorting assumptions. Include seeded paired block-bootstrap Monte Carlo for uncertainty and max drawdown. Expose fee, signal threshold and date window, show equity paths and per-day ledger. Clearly explain survivorship, data terms, no recommendations.

## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.

## Module log

The design is approved. The analytical branch owns the next entry.

### Analytics implementation handoff - 2026-12-27

- **Modules:** `engine/__init__.py` exports `catalog()` and `analyze(params)`; `engine/core.py` validates controls, builds the JSON-safe evidence contract, computes trading returns, and runs paired block bootstrap; `engine/features.py` creates lagged features and monthly expanding-window random-forest predictions; `engine/ingest.py` downloads and validates Yahoo adjusted closes with retries and an ignored raw-response cache; `engine/build.py` rebuilds prices, predictions, EDA, and provenance.
- **Data:** Public Yahoo Finance chart API adjusted closes for AAPL, MSFT, and SPY, 2015-01-02 through 2026-12-24 (3,013 observations per symbol, 9,039 total). Held-out signal dates span 2016-03-01 through 2026-12-22 (8,160 predictions). `data/manifest.json` records source URLs, dates, hashes, model parameters, and runtime; `data/prices.csv`, `data/predictions.csv`, and `data/eda.json` are compact reproducible artifacts. Raw API payloads remain ignored in `data/raw/`.
- **Default scenario:** 2020-01-02 through 2026-12-22, equal-weight AAPL/MSFT/SPY basket, 5 bps turnover fee, zero signal threshold, 500 bootstrap paths. 1,753 paired held-out sessions; net random-forest strategy return **55.32%**, buy-and-hold **257.27%**, random-forest MAE **118.16 bps** versus historical-mean MAE **117.31 bps**, and bootstrap positive-return probability **82.20%**. Strategy maximum drawdown was **-28.76%**; bootstrap ending-return p05/p50/p95 were **-26.28% / 48.90% / 230.62%**. These are historical outputs, not recommendations.
- **API:** `catalog()` returns title, description, source, source URL, snapshot, methods, and six controls: asset, start/end signal dates, fee bps, threshold bps, and bootstrap paths. `analyze(params)` merges defaults and returns exactly four metrics, a two-series net-equity chart (max 500 points), a latest-500-row daily ledger, exclusions/limitations note, and structured assumptions/bootstrap evidence. Invalid parameters raise `ValueError`; supported empty windows return an explained empty result. Analysis performs no network requests or model fitting.
- **Rebuild:** `uv sync --python 3.11`; offline `uv run --locked python -m engine.build`; refresh with `uv run --locked python -m engine.build --refresh`. The refresh path uses request timeouts, three attempts with backoff, response validation, atomic raw-cache writes, and validated cached-response recovery.
- **Verification:** `uv run --locked pytest -q` — **7 passed**; `uv run --locked ruff check .` — passed; `uv run --locked ruff format --check .` — passed. `engine.catalog()` and `engine.analyze({})` were exercised and serialized with `allow_nan=False`.
- **Limitations:** Fixed liquid-symbol selection creates survivorship/selection bias. Daily close-only evidence omits spreads, market impact, intraday fills, borrow availability/cost, financing, taxes, and capacity; short returns are symmetric. Yahoo terms apply; read `docs/methods.md`. No UI, service integration, recommendation, or publication work is included.

## Service integration

Verified cb033db with the FastAPI service on 27 December 2026. The 20 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. `Experience.tsx` implements the strategy returns view. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 20 Python tests and 4 browser tests, including all 6 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
