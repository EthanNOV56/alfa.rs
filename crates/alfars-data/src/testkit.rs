//! cr-052: shared test fixtures for the tick data face — the full
//! tick+snapshot contract and a registered (source, dataset, feed) triple.
//! Test-construction only (DEBT-048 authorized); used by executor/lab
//! tests so the fixture exists in exactly one place.

use super::*;
use crate::storage::sources;
use crate::storage::sources::tushare::source as tushare_source;
use alfars_core::time::{
    Date, DateRange, ResearchCtx, ResearchCutoff, Timestamp, TradingDate, VisibilityCtx,
};
use std::sync::Arc;

/// Contract covering the real tick + snapshot columns (cr-050/051):
/// scalar tick columns, destructured level columns (natural names), and
/// the injected partition columns. Zone = ExchangeLocal (timezone ruling
/// B: sync rebases to true UTC via the market metadata channel).
pub fn tick_contract() -> DataContract {
    let base: Vec<(&str, FieldDType, &str)> = vec![
        ("time_ms", FieldDType::Count, "ms"),
        ("price", FieldDType::Price, "1e-4 CNY"),
        ("volume", FieldDType::Volume, "shares"),
        ("trade_id", FieldDType::Count, "id"),
        ("trade_code", FieldDType::Text, "code"),
        ("trade_date", FieldDType::Count, "yyyymmdd"),
        ("symbol", FieldDType::Text, "code"),
        ("amount", FieldDType::Amount, "CNY"),
        ("high", FieldDType::Price, "1e-4 CNY"),
        ("low", FieldDType::Price, "1e-4 CNY"),
        ("open", FieldDType::Price, "1e-4 CNY"),
        ("prev_close", FieldDType::Price, "1e-4 CNY"),
        ("event_kind", FieldDType::Text, "kind"),
    ];
    let mut specs: Vec<FieldSpec> = base
        .iter()
        .map(|(n, d, u)| FieldSpec {
            name: FieldName::new(n.to_string()),
            dtype: d.clone(),
            unit: u.to_string(),
            range: None,
        })
        .collect();
    for i in 1..=10 {
        for side in ["bid", "ask"] {
            specs.push(FieldSpec {
                name: FieldName::new(format!("{side}_prices_{i}")),
                dtype: FieldDType::Price,
                unit: "1e-4 CNY".to_string(),
                range: None,
            });
            specs.push(FieldSpec {
                name: FieldName::new(format!("{side}_vols_{i}")),
                dtype: FieldDType::Volume,
                unit: "shares".to_string(),
                range: None,
            });
        }
    }
    DataContract {
        fields: specs,
        timestamp: TimestampSemantics {
            zone: ZoneBasis::ExchangeLocal,
            bar_endpoint: BarEndpoint::Close,
            precision: Precision::Micro,
        },
        missing: MissingDecl {
            three_state: true,
            max_consecutive_missing: 3,
            min_coverage: 0.9,
        },
        cross_rules: vec![],
        bar_composition: BarCompositionRule {
            default_components: vec![TradePhase::Continuous],
            allow_auction: false,
            allow_after_hours: false,
            block_isolated: true,
        },
        frequency_source: FrequencySource::Direct,
        coverage: CoverageDecl {
            start: None,
            end: None,
            gaps: vec![],
        },
        rounding: RoundingRule {
            method: RoundMethod::HalfUp,
            digits: 2,
        },
        supply: SupplyStatus::Active,
        price_basis: PriceBasisDecl {
            day_price: DayPriceKind::Close,
            limit_benchmark: LimitBenchmark::PrevClose,
        },
    }
}

/// A registered tick data face: feed (with event archive) + symbol-bound
/// source + dataset. Call `feed.sync(&pool, &fixture.source,
/// &fixture.dataset, SyncMode::FullBaseline, Some(window))` (cr-057beta:
/// sync carries the Pool) to populate the archive.
pub struct TickFeedFixture {
    pub feed: Feed,
    pub source: SourceId,
    pub dataset: DatasetHandle,
    pub instrument: InstrumentId,
}

fn testkit_err(detail: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: detail.into(),
    }
}

/// Write a synthetic zip archive from in-memory `(entry_name, bytes)` pairs (test-support only,
/// keeps `zip` ownership strictly inside `alfars-data` so `alfars-cli` tests need zero `zip` dep).
pub fn write_test_zip_archive(
    zip_path: &std::path::Path,
    entries: &[(&str, &[u8])],
) -> Result<(), DataError> {
    use std::io::Write;
    let file = std::fs::File::create(zip_path)
        .map_err(|e| testkit_err(format!("create test zip {}: {e}", zip_path.display())))?;
    let mut writer = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for &(name, bytes) in entries {
        writer
            .start_file(name, options)
            .map_err(|e| testkit_err(format!("start zip entry {name:?}: {e}")))?;
        writer
            .write_all(bytes)
            .map_err(|e| testkit_err(format!("write zip entry {name:?}: {e}")))?;
    }
    writer
        .finish()
        .map_err(|e| testkit_err(format!("finish test zip {}: {e}", zip_path.display())))?;
    Ok(())
}

/// Write a synthetic zip archive from existing files on disk (test-support only).
pub fn write_test_zip_files(
    zip_path: &std::path::Path,
    files: &[std::path::PathBuf],
) -> Result<(), DataError> {
    let file = std::fs::File::create(zip_path)
        .map_err(|e| testkit_err(format!("create test zip {}: {e}", zip_path.display())))?;
    let mut writer = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for src in files {
        let name = src
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| testkit_err(format!("non-UTF-8 file name {}", src.display())))?;
        writer
            .start_file(name, options)
            .map_err(|e| testkit_err(format!("start zip entry {name:?}: {e}")))?;
        let mut input = std::fs::File::open(src)
            .map_err(|e| testkit_err(format!("open {} for zip: {e}", src.display())))?;
        std::io::copy(&mut input, &mut writer)
            .map_err(|e| testkit_err(format!("copy {} into zip: {e}", src.display())))?;
    }
    writer
        .finish()
        .map_err(|e| testkit_err(format!("finish test zip {}: {e}", zip_path.display())))?;
    Ok(())
}

pub fn tick_feed(root: &str, symbol: &str) -> Result<TickFeedFixture, DataError> {
    let store = Store::new();
    let archive = Archive::new(&store);
    let mut reg = DatasetRegistry::new();
    let desc = DatasetDescriptor {
        name: format!("tick-{symbol}"),
        market: "CN".to_string(),
        asset_class: AssetClass::Equity,
        contract: tick_contract(),
        caliber: CaliberDecl { entries: vec![] },
        disclosure: DisclosureDecl {
            ready_by: "18:00".to_string(),
            pit_rule: PitRule::EarliestKnowable,
        },
        frequency: alfars_core::time::Frequency::D1,
        source: SourceId(1),
        storage: StorageHandle(1),
    };
    let dataset = reg.register(desc)?;
    let gateway = Gateway::new();
    let mut feed = Feed::new(&reg, &gateway).with_archive(archive);
    let source = feed.register_source(Box::new(
        sources::ParquetFileSource::new(SourceId(1), root).with_symbol(symbol),
    ))?;
    Ok(TickFeedFixture {
        feed,
        source,
        dataset,
        instrument: sources::stable_instrument_id(symbol),
    })
}

fn env_data_root(var: &str, source_desc: &str) -> Result<std::path::PathBuf, DataError> {
    let raw = std::env::var(var).map_err(|_| {
        testkit_err(format!(
            "real-data fixture requires explicit env var {var} (data source: {source_desc})"
        ))
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(testkit_err(format!(
            "real-data fixture env var {var} is empty (data source: {source_desc})"
        )));
    }
    Ok(std::path::PathBuf::from(trimmed))
}

/// Real tick parquet root, explicitly gated behind `ALFARS_TEST_TICK_ROOT`.
pub fn tick_root() -> Result<std::path::PathBuf, DataError> {
    env_data_root("ALFARS_TEST_TICK_ROOT", "real tick parquet tree")
}

/// Real GBK tick CSV root, explicitly gated behind `ALFARS_TEST_CSV_ROOT`.
pub fn csv_root() -> Result<std::path::PathBuf, DataError> {
    env_data_root("ALFARS_TEST_CSV_ROOT", "real GBK tick CSV tree")
}

/// Fail-closed root verification naming the anchor, path, and data source.
pub fn require_root(
    anchor: &str,
    root: &std::path::Path,
    source_desc: &str,
) -> Result<(), DataError> {
    if !root.is_dir() {
        return Err(testkit_err(format!(
            "{anchor}: real data root missing at {root:?} (data source: {source_desc})"
        )));
    }
    Ok(())
}

/// `require_root` over `ALFARS_TEST_TICK_ROOT`; returns the verified root on success.
pub fn require_tick_root(anchor: &str) -> Result<std::path::PathBuf, DataError> {
    let root = tick_root()?;
    require_root(
        anchor,
        &root,
        "real tick parquet tree (env: ALFARS_TEST_TICK_ROOT)",
    )?;
    Ok(root)
}

/// `require_root` over `ALFARS_TEST_CSV_ROOT`; returns the verified root on success.
pub fn require_csv_root(anchor: &str) -> Result<std::path::PathBuf, DataError> {
    let root = csv_root()?;
    require_root(
        anchor,
        &root,
        "real GBK tick CSV tree (env: ALFARS_TEST_CSV_ROOT)",
    )?;
    Ok(root)
}

// ---------------------------------------------------------------------------
// cr-060: one real daily fixture shared by data/expr/executor/lab anchors.
// Values and versions are always produced by Tushare -> Feed::sync ->
// Archive/Pool. This helper only centralizes the real source declaration and
// the authoritative trade_cal projection; it never fabricates market rows.
// ---------------------------------------------------------------------------

pub struct TushareDailyFixture {
    pub env: AssembledDataEnv,
    pub source: SourceId,
    /// cr-064: ONE mixed market table (date × instrument rows); the
    /// consumption axis is `symbols` below — never dataset positions.
    pub table: (String, DatasetHandle),
    /// The mixed factor table (same axis semantics).
    pub factor_table: (String, DatasetHandle),
    /// Declared instrument supply (declaration order) — the fixture axis.
    pub symbols: Vec<String>,
    pub window: DateRange,
    pub calendar: Arc<BoundCalendar>,
    pub as_of: Timestamp,
}

/// Real Tushare lake root, explicitly gated behind `ALFARS_TEST_TUSHARE_ROOT`.
pub fn tushare_root() -> Result<std::path::PathBuf, DataError> {
    env_data_root("ALFARS_TEST_TUSHARE_ROOT", "real Tushare lake")
}

pub fn require_tushare_root(anchor: &str) -> Result<std::path::PathBuf, DataError> {
    let root = tushare_root()?;
    require_root(
        anchor,
        &root,
        "real Tushare lake (env: ALFARS_TEST_TUSHARE_ROOT)",
    )?;
    Ok(root)
}

fn civil_date(year: i32, month: u8, day: u8) -> Result<Date, DataError> {
    Date::from_civil(year, month, day).ok_or_else(|| {
        testkit_err(format!(
            "invalid fixture date {year:04}-{month:02}-{day:02}"
        ))
    })
}

pub fn tushare_daily_two_symbols_three_days(
    anchor: &str,
) -> Result<TushareDailyFixture, DataError> {
    tushare_daily_two_symbols_window(
        anchor,
        civil_date(2024, 6, 12)?,
        civil_date(2024, 6, 14)?,
        Some(3),
    )
}

/// Opt in to the existing raw high/low columns for reference arithmetic.
/// Other fixtures retain their original source schema and version inputs.
pub fn tushare_daily_ohlc_two_symbols_three_days(
    anchor: &str,
) -> Result<TushareDailyFixture, DataError> {
    tushare_daily_symbols_window_with_extrema(
        anchor,
        civil_date(2024, 6, 12)?,
        civil_date(2024, 6, 14)?,
        Some(3),
        &["000001.SZ", "000002.SZ"],
        true,
    )
}

/// Existing raw OHLC admission over a caller-selected real two-symbol window.
pub fn tushare_daily_ohlc_two_symbols_window(
    anchor: &str,
    start: Date,
    end: Date,
    expected_sessions: Option<usize>,
) -> Result<TushareDailyFixture, DataError> {
    tushare_daily_symbols_window_with_extrema(
        anchor,
        start,
        end,
        expected_sessions,
        &["000001.SZ", "000002.SZ"],
        true,
    )
}

/// Existing raw OHLC fixture with caller-selected genuine symbol declarations.
pub fn tushare_daily_ohlc_symbols_window(
    anchor: &str,
    start: Date,
    end: Date,
    symbols: &[&str],
) -> Result<TushareDailyFixture, DataError> {
    tushare_daily_symbols_window_with_extrema(anchor, start, end, None, symbols, true)
}

/// The same real two-symbol Tushare fixture over a caller-selected window.
/// Chronological factor-test anchors use this longer form so every value,
/// calendar session, and version still comes from the configured lake.
pub fn tushare_daily_two_symbols_window(
    anchor: &str,
    start: Date,
    end: Date,
    expected_sessions: Option<usize>,
) -> Result<TushareDailyFixture, DataError> {
    tushare_daily_symbols_window(
        anchor,
        start,
        end,
        expected_sessions,
        &["000001.SZ", "000002.SZ"],
    )
}

pub fn tushare_daily_symbols_window(
    anchor: &str,
    start: Date,
    end: Date,
    expected_sessions: Option<usize>,
    symbols: &[&str],
) -> Result<TushareDailyFixture, DataError> {
    tushare_daily_symbols_window_with_extrema(anchor, start, end, expected_sessions, symbols, false)
}

fn tushare_daily_symbols_window_with_extrema(
    anchor: &str,
    start: Date,
    end: Date,
    expected_sessions: Option<usize>,
    symbols: &[&str],
    include_extrema: bool,
) -> Result<TushareDailyFixture, DataError> {
    tushare_daily_symbols_window_with_scope(
        anchor,
        start,
        end,
        expected_sessions,
        symbols,
        include_extrema,
        true,
    )
}

/// Use CR-066 whole-table supply for genuine historical symbols omitted by
/// current stock_basic. This supplies no listing or terminal metadata.
pub fn tushare_daily_historical_symbols_window(
    anchor: &str,
    start: Date,
    end: Date,
    expected_sessions: Option<usize>,
    symbols: &[&str],
) -> Result<TushareDailyFixture, DataError> {
    tushare_daily_symbols_window_with_scope(
        anchor,
        start,
        end,
        expected_sessions,
        symbols,
        false,
        false,
    )
}

fn tushare_daily_symbols_window_with_scope(
    anchor: &str,
    start: Date,
    end: Date,
    expected_sessions: Option<usize>,
    symbols: &[&str],
    include_extrema: bool,
    declare_symbols: bool,
) -> Result<TushareDailyFixture, DataError> {
    if symbols.is_empty() {
        return Err(testkit_err(format!("{anchor}: real symbol axis is empty")));
    }
    let root = require_tushare_root(anchor)?;
    let root_text = root
        .to_str()
        .ok_or_else(|| testkit_err(format!("{anchor}: Tushare root must be UTF-8")))?
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let rule_root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/rules/cn_cash_equity_v1");
    let rule_root_text = rule_root
        .to_str()
        .ok_or_else(|| testkit_err(format!("{anchor}: repository rule root must be UTF-8")))?
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let instrument_declarations = symbols
        .iter()
        .filter(|_| declare_symbols)
        .map(|symbol| {
            format!("[[instrument.symbols]]\nsymbol = \"{symbol}\"\nasset_class = \"equity\"\n")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let extrema_rename = if include_extrema {
        "high = \"high\", low = \"low\", "
    } else {
        ""
    };
    let config = format!(
        r#"
version = 1

[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

{instrument_declarations}

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{root_text}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", close = "close", {extrema_rename}pre_close = "prev_close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }}
derive = ["vwap"]

# cr-064: mixed standard tables (date × instrument rows, no symbol key);
# one (market, frequency) market input names one table.
[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"

[[data.datasets]]
name = "factor_1d"
source = "tushare_daily"
frequency = "1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_1d"

[[data.rule_catalogs]]
name = "cn_cash_equity_v1"
root = "{rule_root_text}"
format = "alfars-cn-cash-equity-rules-v1"
relative_path = "cn_cash_equity_v1.csv"

[[data.rule_catalogs.documents]]
url = "https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/c_20250612_10824490.shtml"
sha256 = "b727db65ec036fd36a4564a10c1edb996629418055991c131d49c39413e22526"
relative_path = "documents/sse_rules_2023_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml"
sha256 = "497a836e6fee440b13865c648290fe55d708d2f8fb6ebcdfc4429e7c4afc4030"
relative_path = "documents/sse_rules_2026_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://docs.static.szse.cn/www/lawrules/rule/repeal/rules/W020230217564423808793.pdf"
sha256 = "bb259bc453218c3a88cbe07d17dabe64dfd2cc00c39c08a11ae2cd8b05076263"
relative_path = "documents/szse_rules_2023_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://docs.static.szse.cn/www/lawrules/rule/trade/current/W020260424690713155663.pdf"
sha256 = "9c55c2d77406fa0e06dbee05412c7a25626fdb981634b76bad457dc31944031c"
relative_path = "documents/szse_rules_2026_citation.txt"
"#
    );
    let parsed = crate::storage::config::parse_config(&config)
        .map_err(|error| testkit_err(format!("{anchor}: real Tushare config failed: {error:?}")))?;
    let mut env = assemble(&parsed).map_err(|error| {
        testkit_err(format!("{anchor}: real Tushare assembly failed: {error:?}"))
    })?;
    let source = env
        .sources
        .iter()
        .find(|(name, _)| name == "tushare_daily")
        .map(|(_, id)| *id)
        .ok_or_else(|| testkit_err(format!("{anchor}: Tushare source was not assembled")))?;
    let resolve_table = |name: &str| -> Result<(String, DatasetHandle), DataError> {
        env.datasets
            .iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, handle)| (name.to_string(), *handle))
            .ok_or_else(|| testkit_err(format!("{anchor}: dataset {name:?} was not assembled")))
    };
    let table = resolve_table("stock_1d")?;
    let factor_table = resolve_table("factor_1d")?;
    let symbols = if declare_symbols {
        env.instruments
            .iter()
            .map(|declared| declared.symbol.clone())
            .collect::<Vec<_>>()
    } else {
        let bindings = symbols
            .iter()
            .map(|symbol| {
                (
                    sources::stable_instrument_id(symbol).as_u64(),
                    symbol.to_string(),
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        if bindings.len() != symbols.len() {
            return Err(testkit_err(format!(
                "{anchor}: historical symbol IDs collide"
            )));
        }
        if !bindings
            .iter()
            .all(|(id, symbol)| env.symbol_ids.get(id).is_none_or(|prior| prior == symbol))
        {
            return Err(testkit_err(format!(
                "{anchor}: historical symbol conflicts with existing binding"
            )));
        }
        env.symbol_ids.extend(bindings);
        symbols.iter().map(|symbol| symbol.to_string()).collect()
    };
    let window = DateRange::new(start, end).ok_or_else(|| {
        testkit_err(format!(
            "{anchor}: invalid fixture window {start:?}..{end:?}"
        ))
    })?;
    let (dates, _, as_of) = tushare_source::real_calendar_snapshot(&root, window)
        .map_err(|error| testkit_err(format!("{anchor}: real trade_cal read failed: {error:?}")))?;
    if let Some(expected) = expected_sessions {
        if dates.len() != expected {
            return Err(testkit_err(format!(
                "{anchor}: real trade_cal session count {} != expected {expected}",
                dates.len()
            )));
        }
    } else if dates.is_empty() {
        return Err(testkit_err(format!("{anchor}: real trade_cal is empty")));
    }

    let calendar = env
        .bound_calendar()
        .map_err(|error| testkit_err(format!("{anchor}: real bound calendar failed: {error:?}")))?;
    let expected_days = dates
        .into_iter()
        .map(|date| TradingDate::from_days(date.days() as u64))
        .collect::<Vec<_>>();
    if calendar.semantics().trading_days_in(window) != expected_days {
        return Err(testkit_err(format!(
            "{anchor}: BoundCalendar days must come from the same real trade_cal observation"
        )));
    }

    Ok(TushareDailyFixture {
        env,
        source,
        table,
        factor_table,
        symbols,
        window,
        calendar,
        as_of,
    })
}

pub fn tushare_daily_two_symbols_returns(
    anchor: &str,
) -> Result<crate::storage::sources::tushare::DailyReturnSnapshot, DataError> {
    tushare_daily_two_symbols_returns_with_expected(anchor).map(|(owner, _)| owner)
}

pub fn tushare_daily_two_symbols_returns_with_expected(
    anchor: &str,
) -> Result<
    (
        crate::storage::sources::tushare::DailyReturnSnapshot,
        Vec<f64>,
    ),
    DataError,
> {
    let mut fixture = tushare_daily_two_symbols_window(
        anchor,
        civil_date(2024, 1, 2)?,
        civil_date(2024, 6, 14)?,
        None,
    )?;
    let master = Master::new(&fixture.env.archive, &fixture.env.registry);
    let pool = fixture.env.pool(&master);
    fixture
        .env
        .feed
        .sync(
            &pool,
            &fixture.source,
            &fixture.table.1,
            SyncMode::FullBaseline,
            Some(fixture.window),
        )
        .map_err(|error| testkit_err(format!("{anchor}: real Tushare sync failed: {error:?}")))?;
    let mut axis: Vec<u64> = fixture
        .symbols
        .iter()
        .map(|symbol| crate::storage::sources::stable_instrument_id(symbol).as_u64())
        .collect();
    axis.sort_unstable();
    let at = Timestamp::from_civil_utc(2024, 6, 17, 7, 0, 0, 0)
        .ok_or_else(|| testkit_err("invalid 2024-06-17 15:00 Asia/Shanghai timestamp"))?;
    let cutoff_micros = at
        .micros()
        .checked_add(1)
        .ok_or_else(|| testkit_err("successor cutoff overflow"))?;
    let owner = pool
        .daily_simple_returns_for_axis(
            &VisibilityCtx::Research(ResearchCtx::new(
                ResearchCutoff::at(Timestamp::from_micros(cutoff_micros)),
                0,
            )),
            &fixture.table.1,
            &axis,
            "real-tushare-two-symbol-owner",
            at,
            100,
            20,
        )
        .map_err(|error| testkit_err(format!("{anchor}: Data return owner failed: {error:?}")))?;
    let close_field = FieldName::new("close");
    let adjustment_field = FieldName::new("adj_factor");
    let mut adjusted = std::collections::BTreeMap::new();
    for (date, instrument, fields, missing) in pool.column_rows(&fixture.table.1)? {
        if axis.binary_search(&instrument.as_u64()).is_err()
            || missing
                .iter()
                .any(|(field, _)| field == &close_field || field == &adjustment_field)
        {
            continue;
        }
        let close = fields
            .iter()
            .find_map(|(field, value)| (field == &close_field).then_some(*value));
        let adjustment = fields
            .iter()
            .find_map(|(field, value)| (field == &adjustment_field).then_some(*value));
        if let (Some(close), Some(adjustment)) = (close, adjustment) {
            adjusted.insert((date, instrument.as_u64()), close * adjustment);
        }
    }
    let first_td = owner
        .dates()
        .first()
        .copied()
        .ok_or_else(|| testkit_err("daily return owner has no trading dates"))?;
    let first = Date::try_from(first_td)
        .map_err(|error| testkit_err(format!("invalid trading date: {error}")))?;
    let previous = adjusted
        .keys()
        .filter_map(|(date, asset)| {
            (axis.binary_search(asset).is_ok() && *date < first).then_some(*date)
        })
        .max()
        .ok_or_else(|| testkit_err("real adjusted-close predecessor missing"))?;
    let mut expected = Vec::with_capacity(owner.values().len());
    let mut previous_date = previous;
    for &date in owner.dates() {
        let civil_date = Date::try_from(date)
            .map_err(|error| testkit_err(format!("invalid trading date: {error}")))?;
        for asset in &axis {
            let prior = adjusted.get(&(previous_date, *asset)).ok_or_else(|| {
                testkit_err(format!(
                    "missing prior adjusted close for {asset} on {previous_date:?}"
                ))
            })?;
            let current = adjusted.get(&(civil_date, *asset)).ok_or_else(|| {
                testkit_err(format!(
                    "missing adjusted close for {asset} on {civil_date:?}"
                ))
            })?;
            expected.push(current / prior - 1.0);
        }
        previous_date = civil_date;
    }
    Ok((owner, expected))
}

#[cfg(test)]
mod seam_tests {
    use super::*;
    use crate::storage::sources::{CsvFileSource, ParquetFileSource};
    use crate::{DataSource, DatasetHandle, SourceId};
    use alfars_core::time::{Date, DateRange};

    fn window() -> DateRange {
        DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap()
    }

    /// A path guaranteed nonexistent (under target/tmp, never created).
    fn bogus_root() -> std::path::PathBuf {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp/cr057beta_batch6_guaranteed_nonexistent_root");
        assert!(
            !p.exists(),
            "negative seam path must be guaranteed nonexistent: {p:?}"
        );
        p
    }

    /// review-1 T-5 negative anchor: the hard-fail gate panics on a
    /// guaranteed-nonexistent root, naming the anchor + the data source —
    /// the real roots are never renamed for negatives.
    #[test]
    fn require_root_missing_path_hard_fails() {
        let bogus = bogus_root();
        let err = require_root(
            "require_root_missing_path_hard_fails",
            &bogus,
            "negative seam probe (no real data expected)",
        )
        .expect_err("a missing root must hard-fail, never skip");
        let msg = err.to_string();
        assert!(
            msg.contains("require_root_missing_path_hard_fails"),
            "the error names the anchor: {msg}"
        );
        assert!(
            msg.contains("data source"),
            "the error names the data source: {msg}"
        );
        assert!(
            msg.contains("cr057beta_batch6_guaranteed_nonexistent_root"),
            "the error names the expected real data path: {msg}"
        );
    }

    /// Negative: a parquet source pointed at a guaranteed-nonexistent
    /// root fails closed (hard error), never an empty batch.
    #[test]
    fn parquet_source_missing_root_fails_closed() {
        let bogus = bogus_root();
        let mut src =
            ParquetFileSource::new(SourceId(1), bogus.to_str().expect("bogus root is utf-8"))
                .with_symbol("600731.SH");
        let err = src
            .pull_batch(&DatasetHandle(1), Some(window()), None)
            .expect_err("missing root = hard error, never an empty batch");
        assert!(
            matches!(err, crate::DataError::Transport { .. }),
            "missing root = Transport error, got {err:?}"
        );
    }

    /// Negative: a csv source pointed at a guaranteed-nonexistent root
    /// fails closed (hard error), never an empty batch.
    #[test]
    fn csv_source_missing_root_fails_closed() {
        let bogus = bogus_root();
        let mut src = CsvFileSource::new(SourceId(1), bogus.to_str().expect("bogus root is utf-8"));
        let err = src
            .pull_batch(&DatasetHandle(1), Some(window()), None)
            .expect_err("missing root = hard error, never an empty batch");
        assert!(
            matches!(err, crate::DataError::Transport { .. }),
            "missing root = Transport error, got {err:?}"
        );
    }
}

// CR-107: measured calibration evidence has observation ordinals, not market axes.
const NORRIS_BODY_LIMIT: u64 = 128 * 1024;
const NORRIS_ORIENTATION: &str =
    "response_y=customer_ozone;predictor_x=NIST_ozone;ordinal=source_observation_order";
const NORRIS_RESPONSES: [(&str, &str); 5] = [
    (
        "Norris.dat",
        "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Norris.dat",
    ),
    (
        "Norris.html",
        "https://www.itl.nist.gov/div898/strd/lls/data/Norris.shtml",
    ),
    (
        "certificate.html",
        "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/v-Norris.shtml",
    ),
    (
        "method.html",
        "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/c-Norris.shtml",
    ),
    (
        "provenance.html",
        "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/i-Norris.shtml",
    ),
];

#[derive(Debug, serde::Serialize, serde::Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MeasuredPairIdentity {
    ordinal: usize,
    response_decimal: String,
    predictor_decimal: String,
}

#[derive(Debug, serde::Serialize)]
pub struct MeasuredPairObservation {
    pub ordinal: usize,
    pub response_decimal: String,
    pub predictor_decimal: String,
    pub response: f64,
    pub predictor: f64,
    pub response_f64_bits: String,
    pub predictor_f64_bits: String,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredResponseReceipt {
    pub filename: String,
    pub url: String,
    pub retrieved_utc: String,
    pub status: u16,
    pub byte_count: usize,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasuredPairAcquisition {
    schema: String,
    orientation: String,
    observation_count: usize,
    responses: Vec<MeasuredResponseReceipt>,
    ordered_observation_identity: Vec<MeasuredPairIdentity>,
}

#[derive(Debug, serde::Serialize)]
pub struct MeasuredPairFixture {
    pub schema: String,
    pub orientation: String,
    pub source_bytes: Vec<u8>,
    pub provenance_bytes: std::collections::BTreeMap<String, Vec<u8>>,
    pub acquisition: Vec<MeasuredResponseReceipt>,
    pub intercept_certificate_decimal: String,
    pub slope_certificate_decimal: String,
    pub observations: Vec<MeasuredPairObservation>,
}

fn norris_fixed_parent() -> Result<std::path::PathBuf, String> {
    let project = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .canonicalize()
        .map_err(|e| format!("Norris project path: {e}"))?;
    let parent = project.join("tests/golden/math_dossier");
    let resolved = parent
        .canonicalize()
        .map_err(|e| format!("Norris fixture parent: {e}"))?;
    if resolved != parent || !resolved.starts_with(&project) {
        return Err("Norris fixture parent escaped its fixed workspace location".into());
    }
    Ok(resolved)
}

fn norris_bounded_file(path: &std::path::Path) -> Result<Vec<u8>, String> {
    crate::storage::fs_read::read_regular_nofollow(path, NORRIS_BODY_LIMIT as usize)
        .map_err(|e| format!("Norris file {path:?}: {e}"))
}

fn norris_decimal(token: &str) -> Result<f64, String> {
    let unsigned = token.strip_prefix('-').unwrap_or(token);
    let Some((whole, fractional)) = unsigned.split_once('.') else {
        return Err(format!(
            "Norris observation is not a decimal token: {token}"
        ));
    };
    if whole.is_empty()
        || fractional.is_empty()
        || !whole
            .bytes()
            .chain(fractional.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return Err(format!("Norris malformed decimal token: {token}"));
    }
    let value: f64 = token
        .parse()
        .map_err(|e| format!("Norris decimal conversion: {e}"))?;
    if !value.is_finite() {
        return Err("Norris nonfinite observation".into());
    }
    Ok(value)
}

fn norris_source_observations(raw: &[u8]) -> Result<Vec<MeasuredPairIdentity>, String> {
    let text = std::str::from_utf8(raw).map_err(|e| format!("Norris source encoding: {e}"))?;
    if !text.is_ascii() {
        return Err("Norris source is not original ASCII".into());
    }
    for marker in [
        "NIST/ITL StRD",
        "Norris (Norris.dat)",
        "36 Observations",
        "Observed Data",
        "y = B0 + B1*x + e",
    ] {
        if !text.contains(marker) {
            return Err(format!("Norris source header missing {marker}"));
        }
    }
    let headers: Vec<_> = text
        .lines()
        .enumerate()
        .filter(|(_, line)| line.split_whitespace().eq(["Data:", "y", "x"]))
        .collect();
    if headers.len() != 1 {
        return Err("Norris source requires exactly one response-first data header".into());
    }
    let mut observations = Vec::new();
    for line in text
        .lines()
        .skip(headers[0].0 + 1)
        .filter(|line| !line.trim().is_empty())
    {
        let tokens: Vec<_> = line.split_whitespace().collect();
        if tokens.len() != 2 {
            return Err("Norris observation requires two decimal columns".into());
        }
        norris_decimal(tokens[0])?;
        norris_decimal(tokens[1])?;
        observations.push(MeasuredPairIdentity {
            ordinal: observations.len() + 1,
            response_decimal: tokens[0].to_owned(),
            predictor_decimal: tokens[1].to_owned(),
        });
    }
    if observations.len() != 36 {
        return Err(format!(
            "Norris requires 36 observed pairs, found {}",
            observations.len()
        ));
    }
    Ok(observations)
}

fn norris_validate_evidence(
    mut bodies: std::collections::BTreeMap<String, Vec<u8>>,
    receipt: MeasuredPairAcquisition,
) -> Result<MeasuredPairFixture, String> {
    if receipt.schema != "nist-norris-observed-acquisition-v1"
        || receipt.orientation != NORRIS_ORIENTATION
        || receipt.observation_count != 36
        || receipt.responses.len() != NORRIS_RESPONSES.len()
        || bodies.len() != NORRIS_RESPONSES.len()
    {
        return Err("Norris acquisition schema/count/orientation differs".into());
    }
    for ((name, url), recorded) in NORRIS_RESPONSES.iter().zip(&receipt.responses) {
        let raw = bodies
            .get(*name)
            .ok_or_else(|| format!("Norris missing response {name}"))?;
        let stamp = chrono::DateTime::parse_from_rfc3339(&recorded.retrieved_utc)
            .map_err(|e| format!("Norris acquisition timestamp: {e}"))?;
        if recorded.filename != *name
            || recorded.url != *url
            || recorded.status != 200
            || recorded.byte_count != raw.len()
            || raw.len() as u64 > NORRIS_BODY_LIMIT
            || stamp.offset().local_minus_utc() != 0
        {
            return Err(format!("Norris response receipt differs: {name}"));
        }
        std::str::from_utf8(raw).map_err(|e| format!("Norris {name} encoding: {e}"))?;
    }
    let source_bytes = bodies.remove("Norris.dat").ok_or("Norris source absent")?;
    let identities = norris_source_observations(&source_bytes)?;
    if identities != receipt.ordered_observation_identity {
        return Err("Norris source observation identity/order differs from acquisition".into());
    }
    let source_text = std::str::from_utf8(&source_bytes).map_err(|e| e.to_string())?;
    let certificate = |label: &str, expected: &str| -> Result<String, String> {
        let rows: Vec<Vec<&str>> = source_text
            .lines()
            .map(|line| line.split_whitespace().collect())
            .filter(|tokens: &Vec<&str>| tokens.first() == Some(&label))
            .collect();
        if rows.len() != 1 || rows[0].len() != 3 || rows[0][1] != expected {
            return Err(format!("Norris certified {label} token differs"));
        }
        Ok(rows[0][1].to_owned())
    };
    let intercept = certificate("B0", "-0.262323073774029")?;
    let slope = certificate("B1", "1.00211681802045")?;
    for (name, markers) in [
        (
            "Norris.html",
            vec!["Norris", "Observed Data", "36 Observations"],
        ),
        (
            "certificate.html",
            vec!["Norris", intercept.as_str(), slope.as_str()],
        ),
        ("method.html", vec!["500", "fifteen"]),
        (
            "provenance.html",
            vec!["Norris", "ozone", "customer", "NIST"],
        ),
    ] {
        let text = std::str::from_utf8(&bodies[name]).map_err(|e| e.to_string())?;
        for marker in markers {
            if !text.contains(marker) {
                return Err(format!(
                    "Norris supporting response {name} missing {marker}"
                ));
            }
        }
    }
    let observations = identities
        .into_iter()
        .map(|row| {
            let response = norris_decimal(&row.response_decimal)?;
            let predictor = norris_decimal(&row.predictor_decimal)?;
            Ok(MeasuredPairObservation {
                ordinal: row.ordinal,
                response_decimal: row.response_decimal,
                predictor_decimal: row.predictor_decimal,
                response,
                predictor,
                response_f64_bits: format!("{:016x}", response.to_bits()),
                predictor_f64_bits: format!("{:016x}", predictor.to_bits()),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(MeasuredPairFixture {
        schema: "nist-norris-observed-fixture-v1".into(),
        orientation: receipt.orientation,
        source_bytes,
        provenance_bytes: bodies,
        acquisition: receipt.responses,
        intercept_certificate_decimal: intercept,
        slope_certificate_decimal: slope,
        observations,
    })
}

fn norris_read_directory(path: &std::path::Path) -> Result<MeasuredPairFixture, String> {
    let expected: std::collections::BTreeSet<_> = NORRIS_RESPONSES
        .iter()
        .map(|(name, _)| name.to_string())
        .chain(std::iter::once("acquisition.json".into()))
        .collect();
    let names = std::fs::read_dir(path)
        .map_err(|e| format!("Norris fixture absent: {e}"))?
        .map(|entry| {
            entry.map_err(|e| e.to_string()).and_then(|e| {
                e.file_name()
                    .into_string()
                    .map_err(|_| "Norris non-UTF8 filename".into())
            })
        })
        .collect::<Result<std::collections::BTreeSet<_>, String>>()?;
    if names != expected {
        return Err("Norris fixture has missing/unexpected files".into());
    }
    let receipt = serde_json::from_slice(&norris_bounded_file(&path.join("acquisition.json"))?)
        .map_err(|e| format!("Norris receipt schema: {e}"))?;
    let bodies = NORRIS_RESPONSES
        .iter()
        .map(|(name, _)| Ok((name.to_string(), norris_bounded_file(&path.join(name))?)))
        .collect::<Result<std::collections::BTreeMap<_, _>, String>>()?;
    norris_validate_evidence(bodies, receipt)
}

/// Offline, fixed-location observed-data evidence. Missing evidence is an error.
pub fn nist_norris_fixture() -> Result<MeasuredPairFixture, String> {
    let parent = norris_fixed_parent()?;
    let path = parent.join("nist_norris_observed_v1");
    let resolved = path
        .canonicalize()
        .map_err(|e| format!("Norris fixture absent: {e}"))?;
    if resolved != path || resolved.parent() != Some(parent.as_path()) {
        return Err("Norris fixture escaped its fixed parent".into());
    }
    norris_read_directory(&resolved)
}

#[cfg(test)]
mod norris_tests {
    use super::*;

    #[test]
    #[ignore = "Explicit CR-107 acquisition of fixed NIST observed evidence; ordinary tests are offline"]
    fn acquire_nist_norris_fixture() -> Result<(), String> {
        use std::io::{Read, Write};
        let parent = norris_fixed_parent()?;
        let destination = parent.join("nist_norris_observed_v1");
        if destination.try_exists().map_err(|e| e.to_string())? {
            return Err("Never overwrite a published Norris fixture".into());
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos();
        let staging = parent.join(format!(".nist_norris_observed_v1-staging-{nonce}"));
        std::fs::create_dir(&staging).map_err(|e| e.to_string())?;
        let resolved = staging.canonicalize().map_err(|e| e.to_string())?;
        if resolved != staging || resolved.parent() != Some(parent.as_path()) {
            return Err("Norris staging escaped its verified parent".into());
        }
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(40))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| e.to_string())?;
        let mut responses = Vec::new();
        for (name, url) in NORRIS_RESPONSES {
            let response = client
                .get(url)
                .send()
                .map_err(|e| format!("Norris {url}: {e}"))?;
            let status = response.status().as_u16();
            if status != 200 || response.url().as_str() != url {
                return Err(format!(
                    "Norris response status/URL differs: {url} status={status}"
                ));
            }
            if response
                .content_length()
                .is_some_and(|size| size > NORRIS_BODY_LIMIT)
            {
                return Err(format!("Norris response exceeds bound: {url}"));
            }
            let mut raw = Vec::new();
            response
                .take(NORRIS_BODY_LIMIT + 1)
                .read_to_end(&mut raw)
                .map_err(|e| e.to_string())?;
            if raw.len() as u64 > NORRIS_BODY_LIMIT {
                return Err(format!("Norris response exceeds bound: {url}"));
            }
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(staging.join(name))
                .map_err(|e| e.to_string())?
                .write_all(&raw)
                .map_err(|e| e.to_string())?;
            responses.push(MeasuredResponseReceipt {
                filename: name.into(),
                url: url.into(),
                status,
                byte_count: raw.len(),
                retrieved_utc: chrono::Utc::now()
                    .to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            });
        }
        let source = norris_bounded_file(&staging.join("Norris.dat"))?;
        let receipt = MeasuredPairAcquisition {
            schema: "nist-norris-observed-acquisition-v1".into(),
            orientation: NORRIS_ORIENTATION.into(),
            observation_count: 36,
            responses,
            ordered_observation_identity: norris_source_observations(&source)?,
        };
        let raw = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
        if raw.len() as u64 > NORRIS_BODY_LIMIT {
            return Err("Norris acquisition receipt exceeds bound".into());
        }
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(staging.join("acquisition.json"))
            .map_err(|e| e.to_string())?
            .write_all(&raw)
            .map_err(|e| e.to_string())?;
        let validated = norris_read_directory(&staging)?;
        if destination.try_exists().map_err(|e| e.to_string())? {
            return Err("Norris fixture appeared during acquisition; staging retained".into());
        }
        std::fs::rename(&staging, &destination).map_err(|e| e.to_string())?;
        let reopened = nist_norris_fixture()?;
        assert_eq!(validated.source_bytes, reopened.source_bytes);
        println!(
            "NIST_NORRIS_ACQUIRED={} observations={}",
            destination.display(),
            reopened.observations.len()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local NIST Norris golden fixture"]
    fn export_nist_norris_fixture() {
        let fixture =
            nist_norris_fixture().expect("CR-107 measured evidence must be acquired explicitly");
        println!(
            "NIST_NORRIS_FIXTURE_JSON={}",
            serde_json::to_string(&fixture).expect("finite observed evidence")
        );
    }

    #[test]
    #[ignore = "requires local NIST Norris golden fixture"]
    fn nist_norris_fixture_rejects_corrupt_evidence() {
        let fixture = nist_norris_fixture().expect("CR-107 observed fixture");
        let mut bodies = fixture.provenance_bytes;
        bodies.insert("Norris.dat".into(), fixture.source_bytes);
        let receipt_bytes = norris_bounded_file(
            &norris_fixed_parent()
                .unwrap()
                .join("nist_norris_observed_v1/acquisition.json"),
        )
        .unwrap();
        let receipt = || serde_json::from_slice::<MeasuredPairAcquisition>(&receipt_bytes).unwrap();
        let mut duplicated = receipt();
        duplicated.ordered_observation_identity[1].ordinal = 1;
        assert!(
            norris_validate_evidence(bodies.clone(), duplicated)
                .unwrap_err()
                .contains("identity/order")
        );
        let mut swapped = receipt();
        swapped.ordered_observation_identity.swap(0, 1);
        assert!(
            norris_validate_evidence(bodies.clone(), swapped)
                .unwrap_err()
                .contains("identity/order")
        );
        let mut reversed_roles = receipt();
        reversed_roles.orientation = "response_x;predictor_y".into();
        assert!(
            norris_validate_evidence(bodies.clone(), reversed_roles)
                .unwrap_err()
                .contains("orientation")
        );
        let mut corrupt = bodies.clone();
        corrupt.get_mut("Norris.dat").unwrap().pop();
        assert!(
            norris_validate_evidence(corrupt, receipt())
                .unwrap_err()
                .contains("receipt differs")
        );
        let mut changed = receipt();
        changed.ordered_observation_identity[0].response_decimal = "NaN".into();
        assert!(
            norris_validate_evidence(bodies.clone(), changed)
                .unwrap_err()
                .contains("identity/order")
        );
        let admitted = norris_validate_evidence(bodies, receipt()).unwrap();
        assert_eq!(admitted.observations.len(), 36);
        // Equal predictor values in the actual observations keep distinct source ordinals.
        assert!(
            admitted
                .observations
                .windows(2)
                .any(|pair| pair[0].predictor == pair[1].predictor
                    && pair[0].ordinal != pair[1].ordinal)
        );
    }
}
