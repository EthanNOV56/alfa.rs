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
| `02_simple_etf_rotation_strategy.py` | End-to-end `Pipeline`: multi-factor expressions → rank-average `BlendSpec` → Clarabel QP `BookSpec` (long-only, weight caps, turnover penalty, periodic rebalance) → Tier-2 (`tier="t2"`, compounding NAV) account-level `ExecutionSpec` backtest & PM tearsheet metrics. |
| `03_akshare_alpha_zoo_e2e.py` | Full open-source Alpha Zoo (`alfars.alpha_zoo`: 158 Alpha158 + 101 Alpha101 + 191 Alpha191 = 450 factors) over a local pure-Rust AkShare Hive lake (`.data/akshare` via `AkShareLake` & `AlfarsLab.from_config` parity) or offline `--synthetic` panel, optional `--verify-oracle` numerical parity against zero-`alfars` NumPy/Clarabel oracles, equal-weight & rank-average Clarabel QP Tier-2 (`tier="t2"`, compounding NAV) suspension-safe backtests (plus Tier-1 `tier="t1"` oracle parity), and `lab.audit_truncation(..., tol=0.0)` causality certification. |

### Pure-Rust AkShare Hive Lake Ingestion (`fetch-akshare` CLI)

Ingest live public CN daily bars (raw + backward-adjusted `hfq`) into a local gitignored `.data/akshare` Hive lake with zero Python dependencies:

```bash
# Built-in 30-stock CSI 300 blue-chip basket + 000300.SH benchmark index
cargo run --release -p alfars-cli --bin fetch-akshare -- \
    --preset small --start 20230101 --save-dir .data/akshare --write-config .data/akshare/config.toml

# Custom universe from a newline-delimited canonical ts_code file (e.g. full CSI 300)
cargo run --release -p alfars-cli --bin fetch-akshare -- \
    --product stock --symbols-file my_symbols.txt --start 20230101 --save-dir .data/akshare_custom
```

### Quick Run (Offline Synthetic)

```bash
uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py --synthetic
uv run --project py-alfars --no-sync python examples/01_public_factor_research.py --synthetic
uv run --project py-alfars --no-sync python examples/02_simple_etf_rotation_strategy.py --synthetic
uv run --project py-alfars --no-sync python examples/03_akshare_alpha_zoo_e2e.py --synthetic
```

### Quick Run (Live Public Data via AkShare)

```bash
uv run --project py-alfars --no-sync python examples/fetch_public_etfs.py
uv run --project py-alfars --no-sync python examples/01_public_factor_research.py
uv run --project py-alfars --no-sync python examples/02_simple_etf_rotation_strategy.py
uv run --project py-alfars --no-sync python examples/03_akshare_alpha_zoo_e2e.py --lake .data/akshare --verify-oracle
```

> **Disclaimer**: All examples are strictly for engineering and educational demonstration and do not constitute investment advice.
