# Return Window

**A walk-forward equity return strategy with costs**

Examine whether a forecast translates into an implementable position. Change the asset, threshold, fees or evaluation dates and inspect the resampled range of returns and drawdowns.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md)

![Return Window dashboard showing strategy returns for the default scenario](docs/desktop.png)

## What the default run shows

The default strategy earns a positive cumulative return while materially trailing the long-only comparison. Resampling past trades cannot resolve asset selection bias or promise a future profit.

| Measure | Result |
| --- | ---: |
| Random-forest strategy return | 55.32% |
| Buy-and-hold return | 257.27% |
| Random-forest forecast MAE | 118.16 bps |
| Bootstrap probability of positive return | 82.2% |

`asset=basket` · `start_date=2020-01-01` · `end_date=2026-12-22` · `fee_bps=5` · `threshold_bps=0` · `bootstrap_paths=500`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/return-window.git
cd return-window
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t return-window .
docker run --rm -p 127.0.0.1:8000:8000 return-window
```

## Method and scope

Refit a random forest monthly using outcomes already observed. A signal at close t is executed at close t+1 and earns the next adjusted-close return. Net return equals position × realized return − fee rate × absolute change in position. A paired block bootstrap preserves short sequences. The evidence table shows a bounded tail of sessions. Aggregate metrics use the complete selected sample.

**Data** · [Yahoo Finance chart data for AAPL, MSFT and SPY](https://query1.finance.yahoo.com/v8/finance/chart/AAPL)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

## How the pieces connect

```mermaid
flowchart LR
    A["Daily equities"] --> B["Validate and prepare"]
    B --> C["Strategy returns"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **20 Python tests** and **4 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
