# `alfa.rs` Public Examples

These self-contained examples demonstrate the end-to-end `alfa.rs` quantitative workflow using only **public benchmark factors** and **simple, transparent strategies**.

## Data Modes (Zero Redistribution Copyright Risk)

No third-party market quotes are bundled in git. Choose either mode:

1. **Live public A-share ETF bars via [`akshare`](https://github.com/akfamily/akshare)** (no API token required):
   ```bash
   uv sync --project py-alfars --extra interop --extra demo
   uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py
   ```
   Downloads daily OHLCV bars for a liquid basket of broad index/asset-class ETFs into the gitignored directory `examples/.sample_data/etf_daily.parquet`.

2. **Offline deterministic synthetic fixture** (explicitly labeled synthetic mathematical data for offline runs and CI):
   ```bash
   uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py --synthetic
   ```
   Writes `examples/.sample_data/synthetic_daily.parquet`.

## Examples

| Script | What It Demonstrates |
|---|---|
| `01_public_factor_research.py` | Declarative `DataSpec` loading, durable research `cutoff` epoch, public benchmark expressions (momentum, low-volatility, volume-price correlation, Alpha101-style signal), cross-sectional IC / Rank-IC / quantile diagnostics. |
| `02_simple_etf_rotation_strategy.py` | End-to-end `Pipeline`: multi-factor expressions → rank-average `BlendSpec` → Clarabel QP `BookSpec` (long-only, weight caps, turnover penalty, periodic rebalance) → T+1 account-level `ExecutionSpec` backtest & tearsheet metrics. |

### Quick Run (Offline Synthetic)

```bash
uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py --synthetic
uv run --project py-alfars --no-sync python examples/01_public_factor_research.py --synthetic
uv run --project py-alfars --no-sync python examples/02_simple_etf_rotation_strategy.py --synthetic
```

### Quick Run (Live Public ETF Data via AkShare)

```bash
uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py
uv run --project py-alfars --no-sync python examples/01_public_factor_research.py
uv run --project py-alfars --no-sync python examples/02_simple_etf_rotation_strategy.py
```

> **Disclaimer**: All examples are strictly for engineering and educational demonstration and do not constitute investment advice.
