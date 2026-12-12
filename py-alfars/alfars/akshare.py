"""Thin Python convenience helper over the pure-Rust `.data/akshare` Hive lake.

All market data ingestion (`fetch-akshare`) and read-only L1 scanning
(`SourceKind::AkShare`, `DataSpec`) run natively in Rust. This module provides:

- ``AkShareLake``: zero-friction ``TableSource``, ``DataSpec``, and ``config.toml``
  builders targeting the exact same ``.data/akshare`` Hive directory layout.
- Optional ``akshare``-powered helpers for CSI 300/500 constituent lists and
  dated PIT-safe EastMoney industry/valuation snapshots (``hive/industry_snapshot``).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import alfars as al

_SAFE_SYMBOL_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_VALID_BAR_PRODUCTS = ("stock", "etf", "index")
_PRODUCT_TABLES: dict[str, str] = {
    "stock": "stock_daily",
    "etf": "etf_daily",
    "index": "index_daily",
    "industry_snapshot": "industry_snapshot",
}


def _escape_toml_string(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _pit_observed_at() -> str:
    now = dt.datetime.now(tz=dt.UTC)
    return now.strftime("%Y%m%dT%H%M%S%f000Z")


_CN_TZ = dt.timezone(dt.timedelta(hours=8))


def _normalize_yyyymmdd(value: str | dt.date | None) -> str:
    if value is None:
        return dt.datetime.now(tz=_CN_TZ).date().strftime("%Y%m%d")
    if isinstance(value, dt.datetime):
        return value.date().strftime("%Y%m%d")
    if isinstance(value, dt.date):
        return value.strftime("%Y%m%d")
    cleaned = value.strip().replace("-", "")
    if len(cleaned) != 8 or not cleaned.isdigit():
        raise ValueError(f"Expected YYYYMMDD or YYYY-MM-DD date, got {value!r}")
    dt.date(int(cleaned[:4]), int(cleaned[4:6]), int(cleaned[6:8]))
    return cleaned


def _normalize_cn_ts_code(raw_code: str, exchange: str | None = None) -> str:
    text = str(raw_code).strip().upper()
    if "." in text:
        digits, suffix = text.split(".", 1)
        if len(digits) == 6 and digits.isdigit() and suffix in ("SH", "SZ", "BJ"):
            return f"{digits}.{suffix}"
        raise ValueError(f"Unsupported canonical ts_code {raw_code!r}")
    digits = text.zfill(6)
    if len(digits) != 6 or not digits.isdigit():
        raise ValueError(f"Expected 6-digit CN security code, got {raw_code!r}")
    exch_text = (exchange or "").strip().upper()
    if any(tok in exch_text for tok in ("SH", "SHANGHAI", "上海", "上交所", "SSE")):
        suffix = "SH"
    elif any(tok in exch_text for tok in ("SZ", "SHENZHEN", "深圳", "深交所", "SZSE")):
        suffix = "SZ"
    elif any(tok in exch_text for tok in ("BJ", "BEIJING", "北京", "北交所", "BSE")):
        suffix = "BJ"
    elif digits.startswith(("6", "5", "9")):
        suffix = "SH"
    elif digits.startswith(("0", "1", "2", "3")):
        suffix = "SZ"
    elif digits.startswith(("4", "8")):
        suffix = "BJ"
    else:
        raise ValueError(f"Cannot infer exchange suffix for CN code {raw_code!r}")
    return f"{digits}.{suffix}"


def _import_akshare() -> Any:
    try:
        import akshare as ak  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Optional dependency `akshare` is not installed. Install with:\n"
            "  uv sync --extra interop --extra demo"
        ) from exc
    return ak


class AkShareLake:
    """Ergonomic Python facade over the canonical pure-Rust `.data/akshare` Hive lake."""

    def __init__(self, root: str | PathLike[str] = ".data/akshare") -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def hive_dir(self) -> Path:
        return self._root / "hive"

    @property
    def state_path(self) -> Path:
        return self._root / "_akshare_state.json"

    @property
    def trade_cal_path(self) -> Path:
        return self.hive_dir / "trade_cal" / "trade_cal.parquet"

    @property
    def stock_basic_path(self) -> Path:
        return self.hive_dir / "stock_basic" / "stock_basic.parquet"

    def table_source(self, product: str = "stock") -> al.TableSource:
        """Build a native Rust ``TableSource`` pointing at one table in this lake."""
        if product in _PRODUCT_TABLES:
            table_dir = self.hive_dir / _PRODUCT_TABLES[product]
            return al.TableSource(
                table_dir,
                key="ts_code",
                date_col="trade_date",
                partition_keys=("trade_date",),
            )
        if product == "calendar":
            return al.TableSource(self.trade_cal_path, key="cal_date", date_col="cal_date")
        if product == "stock_basic":
            return al.TableSource(self.stock_basic_path, key="ts_code", date_col="snapshot_date")
        raise ValueError(
            f"Unsupported AkShareLake product {product!r} "
            "(expected stock|etf|index|industry_snapshot|calendar|stock_basic)"
        )

    def data_spec(
        self,
        product: str = "stock",
        *,
        benchmark_index: str | None = None,
        benchmark_lag: int = 0,
        include_industry_asof: bool = False,
        include_static_meta: bool = False,
        symbols: Sequence[str] | None = None,
        universes: Sequence[al.UniverseSpec] = (),
        derived: Mapping[str, str] | None = None,
    ) -> al.DataSpec:
        """Build a PIT-safe ``DataSpec`` over this ``.data/akshare`` lake.

        - Automatically attaches ``hive/trade_cal/trade_cal.parquet`` when present.
        - Derives canonical ``vwap = amount / volume`` (when ``volume > 0``, else ``nan``)
          matching L1 ``SourceKind::AkShare`` with ``derive = ["vwap"]`` bit-for-bit.
        - When ``benchmark_index`` (e.g. ``"000300.SH"``) is supplied, attaches
          ``hive/index_daily`` via a causal ``DateAsofJoin`` exposing ``benchmark_close``
          and ``benchmark_open`` for cross-market/Alpha191 expressions, delayed by
          ``benchmark_lag`` calendar days (default ``0`` for same-exchange indices).
        - When ``include_industry_asof=True``, attaches ``hive/industry_snapshot`` via a
          causal ``AsofJoin`` (never leaking future industry/valuation snapshots).
        """
        if product not in _VALID_BAR_PRODUCTS:
            raise ValueError(
                f"data_spec requires a daily bar product (stock|etf|index), got {product!r}"
            )
        if isinstance(benchmark_lag, bool) or not isinstance(benchmark_lag, int) or benchmark_lag < 0:
            raise ValueError(f"benchmark_lag must be an integer >= 0, got {benchmark_lag!r}")
        joins: list[Any] = []
        if benchmark_index is not None:
            idx_code = benchmark_index.strip().upper()
            if not _SAFE_SYMBOL_RE.match(idx_code):
                raise ValueError(f"Invalid benchmark_index {benchmark_index!r}")
            joins.append(
                al.DateAsofJoin(
                    source=self.table_source("index"),
                    event_date="trade_date",
                    filter=f"eq(ts_code, '{idx_code}')",
                    fields={"close": "benchmark_close", "open": "benchmark_open"},
                    date_offset_days=benchmark_lag,
                )
            )
        if include_industry_asof:
            joins.append(
                al.AsofJoin(
                    source=self.table_source("industry_snapshot"),
                    by="ts_code",
                    event_date="trade_date",
                )
            )
        if include_static_meta:
            joins.append(
                al.StaticJoin(
                    source=self.stock_basic_path,
                    on="ts_code",
                    fields=["name", "exchange", "industry"],
                )
            )

        merged_derived: dict[str, str] = {
            "vwap": "where(gt(volume, 0.0), div(amount, volume), nan)",
        }
        if derived:
            merged_derived.update(derived)

        calendar_ref: Path | None = self.trade_cal_path if self.trade_cal_path.is_file() else None
        return al.DataSpec(
            primary=self.table_source(product),
            calendar=calendar_ref,
            joins=joins,
            derived=merged_derived,
            universes=list(universes),
            symbols=list(symbols) if symbols is not None else None,
        )

    def render_config_toml(
        self,
        product: str = "stock",
        *,
        symbols: Sequence[str] | None = None,
        dataset: str | None = None,
        include_valuations: bool = False,
        derive_vwap: bool = True,
        scope: str = "research",
    ) -> str:
        """Render a fail-closed ``version = 1`` TOML config for ``AlfarsLab.from_config``."""
        if product not in _VALID_BAR_PRODUCTS:
            raise ValueError(
                f"render_config_toml requires product in {_VALID_BAR_PRODUCTS}, got {product!r}"
            )
        if scope not in ("research", "production"):
            raise ValueError(f"scope must be 'research' or 'production', got {scope!r}")
        if include_valuations and product != "stock":
            raise ValueError("include_valuations=True is only supported for product='stock'")

        dataset_name = dataset or f"{product}_1d"
        source_name = f"akshare_{product}"
        root_posix = _escape_toml_string(self._root.as_posix())

        rename_pairs: list[tuple[str, str]] = [
            ("ts_code", "symbol"),
            ("trade_date", "trade_date"),
            ("open", "open"),
            ("high", "high"),
            ("low", "low"),
            ("close", "close"),
            ("prev_close", "prev_close"),
            ("volume", "volume"),
            ("amount", "amount"),
            ("adj_factor", "adj_factor"),
            ("turnover_rate", "turnover_rate"),
        ]
        if include_valuations:
            rename_pairs.extend(
                [
                    ("pe_ttm", "pe_ttm"),
                    ("pb", "pb"),
                    ("total_mv", "total_mv"),
                    ("circ_mv", "circ_mv"),
                ]
            )
        rename_inline = ", ".join(f'{phys} = "{canon}"' for phys, canon in rename_pairs)

        lines: list[str] = [
            "version = 1",
            "",
            "[env]",
            f'scope = "{scope}"',
            "",
        ]
        if symbols:
            lines.append("[instrument]")
            lines.append("symbols = [")
            for sym in symbols:
                lines.append(f'    "{_escape_toml_string(sym)}",')
            lines.append("]")
            lines.append("")

        lines.extend(
            [
                "[data]",
                'calendar_source = "akshare_cal"',
                "",
                "[data.routes]",
                f'"1d" = "{_escape_toml_string(dataset_name)}"',
                "",
                "[[data.market_inputs]]",
                'market = "CN"',
                'frequency = "1d"',
                f'dataset = "{_escape_toml_string(dataset_name)}"',
                "",
                "[[data.sources]]",
                'name = "akshare_cal"',
                'kind = "akshare"',
                'transport = "FileScan"',
                f'params = {{ root = "{root_posix}", product = "calendar" }}',
                "",
                "[[data.sources]]",
                f'name = "{_escape_toml_string(source_name)}"',
                'kind = "akshare"',
                'transport = "FileScan"',
                f'params = {{ root = "{root_posix}", product = "{product}" }}',
                f"rename = {{ {rename_inline} }}",
            ]
        )
        if derive_vwap:
            lines.append('derive = ["vwap"]')
        lines.extend(
            [
                "",
                "[[data.datasets]]",
                f'name = "{_escape_toml_string(dataset_name)}"',
                f'source = "{_escape_toml_string(source_name)}"',
                'frequency = "1d"',
                "",
            ]
        )
        return "\n".join(lines)

    def write_config_toml(
        self,
        path: str | PathLike[str],
        product: str = "stock",
        *,
        symbols: Sequence[str] | None = None,
        dataset: str | None = None,
        include_valuations: bool = False,
        derive_vwap: bool = True,
        scope: str = "research",
    ) -> Path:
        """Atomically write a ready-to-run ``AlfarsLab.from_config`` TOML file."""
        target = Path(path)
        text = self.render_config_toml(
            product=product,
            symbols=symbols,
            dataset=dataset,
            include_valuations=include_valuations,
            derive_vwap=derive_vwap,
            scope=scope,
        )
        _atomic_write_bytes(target, text.encode("utf-8"))
        return target

    def fetch_csindex_constituents(
        self,
        index_code: str = "000300",
        *,
        symbols_out: str | PathLike[str] | None = None,
        write_stock_basic: bool = False,
    ) -> list[str]:
        """Fetch CSI index constituents via optional ``akshare`` (`index_stock_cons_csindex`).

        Returns deduplicated canonical ``ts_code`` strings (e.g. ``["600519.SH", ...]``).
        Optionally writes a newline-delimited symbols file (for ``fetch-akshare --symbols-file``)
        and/or ``hive/stock_basic/stock_basic.parquet``.
        """
        ak = _import_akshare()
        code_6 = index_code.split(".", 1)[0].strip().zfill(6)
        df = ak.index_stock_cons_csindex(symbol=code_6)
        if df is None or df.empty:
            raise RuntimeError(f"No constituents returned for CSI index {code_6}")

        codes_col = "成分券代码" if "成分券代码" in df.columns else df.columns[4]
        names_col = "成分券名称" if "成分券名称" in df.columns else None
        exch_col = "交易所" if "交易所" in df.columns else None
        date_col = "日期" if "日期" in df.columns else None

        seen: set[str] = set()
        ts_codes: list[str] = []
        basic_rows: list[dict[str, object]] = []
        default_snap = dt.datetime.now(tz=_CN_TZ).date().strftime("%Y%m%d")

        for _, row in df.iterrows():
            exch = str(row[exch_col]) if exch_col is not None else None
            ts_code = _normalize_cn_ts_code(str(row[codes_col]), exch)
            if ts_code in seen:
                continue
            seen.add(ts_code)
            ts_codes.append(ts_code)
            if write_stock_basic:
                snap_val = default_snap
                if date_col is not None and row[date_col] is not None:
                    try:
                        snap_val = _normalize_yyyymmdd(row[date_col])
                    except ValueError:
                        snap_val = default_snap
                basic_rows.append(
                    {
                        "ts_code": ts_code,
                        "name": str(row[names_col]) if names_col is not None else "",
                        "exchange": ts_code.split(".", 1)[1],
                        "industry": "",
                        "total_mv": float("nan"),
                        "circ_mv": float("nan"),
                        "snapshot_date": snap_val,
                    }
                )

        if symbols_out is not None:
            out_path = Path(symbols_out)
            payload = "".join(f"{code}\n" for code in ts_codes).encode("utf-8")
            _atomic_write_bytes(out_path, payload)

        if write_stock_basic and basic_rows:
            import pandas as pd

            basic_df = pd.DataFrame(basic_rows)
            self.stock_basic_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(self.stock_basic_path, basic_df.to_parquet(index=False))

        return ts_codes

    def sync_industry_snapshot(
        self,
        snapshot_date: str | dt.date | None = None,
        *,
        symbols: Sequence[str] | None = None,
        include_board_industry: bool = False,
    ) -> Path:
        """Fetch a dated EastMoney valuation/industry snapshot via optional ``akshare``
        and persist ``hive/industry_snapshot/trade_date=YYYYMMDD/YYYYMMDD.parquet``.

        Strictly dated by ``snapshot_date`` so downstream ``AsofJoin`` / ``SourceKind::AkShare``
        reads remain point-in-time safe (never backfilling future classifications).
        """
        import numpy as np
        import pandas as pd

        ak = _import_akshare()
        snap_ymd = _normalize_yyyymmdd(snapshot_date)
        spot = ak.stock_zh_a_spot_em()
        if spot is None or spot.empty:
            raise RuntimeError("akshare.stock_zh_a_spot_em() returned no rows")

        industry_by_code: dict[str, str] = {}
        if include_board_industry:
            boards = ak.stock_board_industry_name_em()
            if boards is not None and not boards.empty and "板块名称" in boards.columns:
                for board_name in boards["板块名称"].dropna().astype(str).tolist():
                    cons = ak.stock_board_industry_cons_em(symbol=board_name)
                    if cons is None or cons.empty or "代码" not in cons.columns:
                        continue
                    for raw_c in cons["代码"].dropna().astype(str).tolist():
                        try:
                            industry_by_code.setdefault(_normalize_cn_ts_code(raw_c), board_name)
                        except ValueError:
                            continue

        allowed = {s.strip().upper() for s in symbols} if symbols is not None else None
        rows: list[dict[str, object]] = []
        for _, row in spot.iterrows():
            raw_c = str(row.get("代码", "")).strip()
            if not raw_c:
                continue
            try:
                ts_code = _normalize_cn_ts_code(raw_c)
            except ValueError:
                continue
            if allowed is not None and ts_code not in allowed:
                continue

            def _to_f64(val: object) -> float:
                num = pd.to_numeric(val, errors="coerce")
                return float(num) if pd.notna(num) and np.isfinite(num) else float("nan")

            rows.append(
                {
                    "ts_code": ts_code,
                    "trade_date": snap_ymd,
                    "industry": industry_by_code.get(ts_code, ""),
                    "pe_ttm": _to_f64(row.get("市盈率-动态")),
                    "pb": _to_f64(row.get("市净率")),
                    "total_mv": _to_f64(row.get("总市值")),
                    "circ_mv": _to_f64(row.get("流通市值")),
                }
            )

        if not rows:
            raise RuntimeError("No matching A-share rows produced for industry snapshot")

        out_df = pd.DataFrame(rows).drop_duplicates(subset=["ts_code"]).sort_values("ts_code")
        part_path = (
            self.hive_dir
            / "industry_snapshot"
            / f"trade_date={snap_ymd}"
            / f"{snap_ymd}.parquet"
        )
        _atomic_write_bytes(part_path, out_df.to_parquet(index=False))
        self._update_state_table("industry_snapshot", snap_ymd)
        return part_path

    def _update_state_table(self, table: str, snap_ymd: str) -> None:
        state: dict[str, Any] = {"version": 1, "tables": {}}
        if self.state_path.is_file():
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state = loaded
                state.setdefault("version", 1)
                state.setdefault("tables", {})
        tables = state["tables"]
        entry = dict(tables.get(table, {}))
        entry.pop("pending_run", None)
        entry["last_observed_at"] = _pit_observed_at()
        prev_min = entry.get("min_date")
        prev_max = entry.get("max_date")
        entry["min_date"] = min(prev_min, snap_ymd) if isinstance(prev_min, str) else snap_ymd
        entry["max_date"] = max(prev_max, snap_ymd) if isinstance(prev_max, str) else snap_ymd
        tables[table] = entry
        payload = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode("utf-8")
        _atomic_write_bytes(self.state_path, payload)
