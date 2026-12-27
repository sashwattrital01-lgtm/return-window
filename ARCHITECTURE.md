# Return Window architecture

## Decision

Stock return predictor. Use real historical stock prices, e.g. AAPL, MSFT or diversified fixed stock set with adjusted prices and proven dates. Train a random forest vs historical mean for next-day returns from lagged returns, averages and volatility. Require execution lag after observing close, no hindsight price. Walk-forward held-out long/short vs buy-and-hold with turnover, fees and shorting assumptions. Include seeded paired block-bootstrap Monte Carlo for uncertainty and max drawdown. Expose fee, signal threshold and date window, show equity paths and per-day ledger. Clearly explain survivorship, data terms, no recommendations.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
