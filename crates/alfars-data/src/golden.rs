//! cr-057alpha batch 5: REAL-DATA golden anchors for composite stitching
//! (synthetic data forbidden). Two sources of record:
//! - the migrated hive parquet lake `1d_price_hive/` (batch-4 migration
//!   output; `trade_date=YYYYMMDD/` single level);
//! - the real ClickHouse `stock_1d` table (.env credentials, symbol-filtered
//!   supply scope).
//! Hard-fail gates (acceptance re-review T-1): a missing lake / unreachable
//! CH is a `panic!` naming the absent prerequisite, the anchor, and the data
//! source — a green run proves the real-data path actually executed; a
//! silent early return would read as `passed` without running anything.
//!
//! Window (bounded, real axis asymmetry — recon 2026-08-11): the lake has
//! NO partitions between 2025-12-31 and 2026-07-27 while CH covers the
//! market through 2026-05-08, so 2025-12-31..2026-01-07 gives
//! - lake axis (600731.SH): {2025-12-31} — the 2026-01-05..07 partitions
//!   genuinely do not exist in the migrated lake;
//! - CH axis (600731.SH): {2025-12-31, 2026-01-05, 2026-01-06, 2026-01-07}
//!   (2026-01-01..04 are non-trading days — CH has no market rows either).
//! The CH-only days exercise the row-axis union + field-level missing on
//! the parquet-authoritative fields with real data.
//!
//! Stitch loading honesty note: `Feed::sync` does not load the Pool (that
//! wiring is the DataSync station, cr-057beta per §E). The golden therefore
//! drives the ingest pipeline steps sync performs — `pull_batch` →
//! `apply_schema_map` with the config-assembled `SourceSchemaMap` — and
//! loads the Pool through the same `insert_row` channel stitch itself uses,
//! with member versions appended from the same real rows.

use super::archive::{Archive, apply_schema_map};
use super::config::{self, SourceDecl, SourceKind, assemble_schema_map, derive_dataset_contract};
use super::feed::Feed;
use super::gateway::Gateway;
use super::master::Master;
use super::pool::Pool;
use super::registry::{CompositeDatasetDecl, CompositeField, DatasetRegistry};
use super::sources::{ClickHouseBatchSource, ParquetFileSource, stable_instrument_id};
use super::store::Store;
use super::types::*;
use alfars_core::temporal::{Date, DateRange, ProdCtx, Timestamp, VisibilityCtx};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn sy() -> crate::types::InstrumentId {
    crate::sources::stable_instrument_id("600731.SH")
}

const SYM: &str = "600731.SH";

/// Parquet-authoritative fields (§C sample: OHLC + prev_close + vwap).
const PQ_FIELDS: [&str; 6] = ["open", "high", "low", "close", "prev_close", "vwap"];
/// CH-authoritative fields (§C sample: volume/amount/adj_factor/pe/pb).
const CH_FIELDS: [&str; 5] = ["volume", "amount", "adj_factor", "pe", "pb"];

fn window() -> DateRange {
    DateRange::new(
        Date::from_civil(2025, 12, 31).unwrap(),
        Date::from_civil(2026, 1, 7).unwrap(),
    )
    .unwrap()
}

/// The real migrated hive lake (batch-4 output). Absent = hard failure
/// (T-1): both goldens anchor on this lake, so a green run must prove the
/// lake was actually read.
fn lake_root() -> PathBuf {
    let root = std::env::var("ALFARS_TEST_HIVE_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("data/daily_1d_hive"));
    assert!(
        root.join("trade_date=20251231").is_dir(),
        "real hive lake missing at {root:?} (set ALFARS_TEST_HIVE_ROOT)"
    );
    root
}

fn prod() -> VisibilityCtx {
    VisibilityCtx::Prod(ProdCtx)
}

fn micros_of(d: Date) -> u64 {
    d.days() as u64 * 86_400_000_000
}

fn date_of_yyyymmdd(v: i64) -> Date {
    Date::from_civil((v / 10000) as i32, ((v / 100) % 100) as u8, (v % 100) as u8).unwrap()
}

fn rename_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// The §C rename increments (both sides `code/date/vol`, parquet adds
/// `pre_close → prev_close`).
fn pq_rename() -> BTreeMap<String, String> {
    rename_map(&[
        ("code", "symbol"),
        ("date", "trade_date"),
        ("vol", "volume"),
        ("pre_close", "prev_close"),
    ])
}

fn ch_rename() -> BTreeMap<String, String> {
    rename_map(&[
        ("code", "symbol"),
        ("date", "trade_date"),
        ("vol", "volume"),
    ])
}

fn source_decl(name: &str, kind: SourceKind, rename: BTreeMap<String, String>) -> SourceDecl {
    SourceDecl {
        name: name.to_string(),
        kind,
        transport: match kind {
            SourceKind::ClickHouse => Capability::BatchPull,
            _ => Capability::FileScan,
        },
        params: std::collections::HashMap::new(),
        rename,
        derive: vec![],
    }
}

/// Catalog-derived member contracts + config-assembled schema maps — the
/// exact functions `config::assemble` runs (no second derivation channel).
fn member_contracts(
    catalog: &super::canonical::CanonicalFieldCatalog,
) -> (DataContract, DataContract, SourceSchemaMap, SourceSchemaMap) {
    let pq_contract = derive_dataset_contract(
        catalog,
        "1d",
        pq_rename().values().map(String::as_str),
        std::iter::empty(),
        PQ_FIELDS.into_iter(),
    )
    .unwrap();
    let ch_contract = derive_dataset_contract(
        catalog,
        "1d",
        ch_rename().values().map(String::as_str),
        std::iter::empty(),
        CH_FIELDS.into_iter(),
    )
    .unwrap();
    let pq_map = assemble_schema_map(
        &source_decl("pq_1d", SourceKind::Parquet, pq_rename()),
        &[&pq_contract],
    );
    let ch_map = assemble_schema_map(
        &source_decl("ch_main", SourceKind::ClickHouse, ch_rename()),
        &[&ch_contract],
    );
    (pq_contract, ch_contract, pq_map, ch_map)
}

/// Typed raw rows → Pool columnar rows (the ingest projection output):
/// date = the trade_date dimension (Day from CH, yyyymmdd Integer from the
/// hive partition injection — the renamed `date` Text column is NOT the
/// axis), numeric business fields as f64, and a per-row assertion that the
/// symbol dimension is the supply-scope symbol (the row filters are part of
/// what this golden pins).
fn pool_rows_of(rows: &[TypedRawRow]) -> Vec<(Date, Vec<(FieldName, f64)>)> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let mut date = None;
        let mut fields = Vec::new();
        for (f, v) in &row.values {
            match v {
                TypedValue::Day(d) if f.as_str() == "trade_date" => date = Some(*d),
                TypedValue::Integer(i) if f.as_str() == "trade_date" => {
                    date = Some(date_of_yyyymmdd(*i))
                }
                TypedValue::Text(t) if f.as_str() == "symbol" => {
                    assert_eq!(t, SYM, "supply-scope/row filter leaked another symbol")
                }
                TypedValue::Number(n) => fields.push((f.clone(), *n)),
                TypedValue::Integer(i) => fields.push((f.clone(), *i as f64)),
                _ => {}
            }
        }
        out.push((date.expect("trade_date dimension"), fields));
    }
    out
}

/// Pull one member through the ingest projection steps (`pull_batch` →
/// `apply_schema_map` with the config-assembled map — the steps `Feed::sync`
/// performs; the gateway/pool-load wiring is cr-057beta, see module note).
fn pull_member_rows(
    source: &mut dyn DataSource,
    handle: &DatasetHandle,
    contract: &DataContract,
    map: &SourceSchemaMap,
    win: DateRange,
) -> Result<Vec<(Date, Vec<(FieldName, f64)>)>, DataError> {
    let raw = source.pull_batch(handle, Some(win), None)?;
    let mapped = apply_schema_map(raw, contract, map)?;
    let RawRows::Typed(rows) = mapped.rows else {
        panic!("both real sources use the typed channel");
    };
    Ok(pool_rows_of(&rows))
}

/// Version-bearing member batch built from the same real rows (fingerprint
/// store: identical content = identical fingerprint, so the stale lane
/// appends a genuinely different real batch).
fn member_batch(
    handle: DatasetHandle,
    source: SourceId,
    rows: &[(Date, Vec<(FieldName, f64)>)],
) -> CleanBatch {
    let at = rows.iter().map(|(d, _)| micros_of(*d)).max().unwrap_or(0);
    CleanBatch {
        raw_version: DataVersion::new(handle, "", Timestamp::from_micros(at)),
        rows: CleanRows::Numeric(
            rows.iter()
                .map(|(_, fields)| CleanRow {
                    instrument: stable_instrument_id(SYM),
                    fields: fields.clone(),
                    missing: None,
                })
                .collect(),
        ),
        marks: vec![QualityMark {
            rule: "member-sync".to_string(),
            disposition: Disposition::Pass,
            missing: None,
            source,
            at: Timestamp::from_micros(at),
        }],
        verdict: Disposition::Pass,
    }
}

// ---------------------------------------------------------------------------
// Independent direct reads (golden references — NOT the ingest path)
// ---------------------------------------------------------------------------

/// Parquet reference: the parquet crate reads the in-window lake day files
/// directly (no DataFusion, no schema map), code-filtered; keys are the
/// canonical field names (post-rename equivalents).
fn parquet_reference(lake: &Path, win: DateRange) -> BTreeMap<Date, BTreeMap<String, f64>> {
    use arrow::array::Array as _;
    let mut out = BTreeMap::new();
    let start = win.start.as_naive().format("%Y%m%d").to_string();
    let end = win.end.as_naive().format("%Y%m%d").to_string();
    for entry in std::fs::read_dir(lake).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(day) = name.strip_prefix("trade_date=") else {
            continue;
        };
        if day < start.as_str() || day > end.as_str() {
            continue;
        }
        let file = entry.path().join(format!("{day}.parquet"));
        let file = std::fs::File::open(&file).unwrap();
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let names: Vec<String> = batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().to_string())
                .collect();
            let col = |n: &str| {
                let idx = names.iter().position(|x| x == n).unwrap();
                batch.column(idx).clone()
            };
            let codes = col("code");
            let codes = codes
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .expect("code is Utf8 in the real lake files");
            let f64_at = |n: &str, r: usize| -> f64 {
                col(n)
                    .as_any()
                    .downcast_ref::<arrow::array::Float64Array>()
                    .unwrap_or_else(|| panic!("{n} is Float64 in the real lake files"))
                    .value(r)
            };
            for r in 0..batch.num_rows() {
                if codes.is_null(r) || codes.value(r) != SYM {
                    continue;
                }
                let date = date_of_yyyymmdd(day.parse().unwrap());
                let values = [
                    ("open", f64_at("open", r)),
                    ("high", f64_at("high", r)),
                    ("low", f64_at("low", r)),
                    ("close", f64_at("close", r)),
                    ("prev_close", f64_at("pre_close", r)),
                    ("vwap", f64_at("vwap", r)),
                ]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
                assert!(
                    out.insert(date, values).is_none(),
                    "duplicate {SYM} row at {day} in the real lake"
                );
            }
        }
    }
    out
}

/// CH reference row (independent of the ingest `Stock1dRow` projection —
/// explicit column list, decoded by the same pinned crate validation).
#[derive(Debug, clickhouse::Row, serde::Deserialize)]
struct ChRefRow {
    date: u16,
    code: String,
    vol: i64,
    amount: f64,
    adj_factor: f64,
    pe: f64,
    pb: f64,
}

/// CH reference: explicit SQL through `query_rows` (never the ingest
/// `?fields` pull), canonical field names as keys.
fn ch_reference(win: DateRange) -> BTreeMap<Date, BTreeMap<String, f64>> {
    let mut src = ClickHouseBatchSource::new(SourceId(93), "stock_1d").unwrap_or_else(|e| {
        panic!(
            "ch_reference: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials; the golden value-level reference anchors on it)"
        )
    });
    let sql = format!(
        "SELECT date, code, vol, amount, adj_factor, pe, pb FROM stock_1d \
         WHERE date >= '{}' AND date <= '{}' AND code = '{}' ORDER BY date",
        win.start.as_naive().format("%Y-%m-%d"),
        win.end.as_naive().format("%Y-%m-%d"),
        SYM
    );
    let rows = src.query_rows::<ChRefRow>(&sql).unwrap_or_else(|e| {
        panic!(
            "ch_reference: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials; the golden value-level reference anchors on it)"
        )
    });
    let mut out = BTreeMap::new();
    for row in rows {
        assert_eq!(row.code, SYM);
        let date = Date::from_days(u32::from(row.date));
        let values = [
            ("volume", row.vol as f64),
            ("amount", row.amount),
            ("adj_factor", row.adj_factor),
            ("pe", row.pe),
            ("pb", row.pb),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        assert!(out.insert(date, values).is_none(), "duplicate CH row");
    }
    out
}

// ---------------------------------------------------------------------------
// The shared golden assertion: stitched slice vs independent references
// ---------------------------------------------------------------------------

fn assert_slice_golden(
    slice: &ColumnSlice,
    pq_ref: &BTreeMap<Date, BTreeMap<String, f64>>,
    ch_ref: &BTreeMap<Date, BTreeMap<String, f64>>,
) {
    // Row-axis union: slice rows == sorted union of the two member axes
    // (each from its independent reference read).
    let expected: BTreeSet<u64> = pq_ref
        .keys()
        .chain(ch_ref.keys())
        .map(|d| d.days() as u64)
        .collect();
    let got: Vec<u64> = slice.rows.iter().map(|t| t.days()).collect();
    assert_eq!(
        got,
        expected.into_iter().collect::<Vec<_>>(),
        "row axis must be the member-axis union"
    );
    // Field-level value equality + field-level missing (§A-bis shape):
    // present = exact f64 from the authoritative member's direct read;
    // absent = NaN + the three-state reason slot.
    for (i, td) in slice.rows.iter().enumerate() {
        let date = Date::from_days(td.days() as u32);
        for (c, (name, values)) in slice.columns.iter().enumerate() {
            let field = name.as_str();
            let reference = if PQ_FIELDS.contains(&field) {
                pq_ref.get(&date).and_then(|m| m.get(field))
            } else {
                ch_ref.get(&date).and_then(|m| m.get(field))
            };
            let missing = &slice.missing[c].1;
            match reference {
                Some(want) => {
                    assert_eq!(
                        values[i], *want,
                        "field {field} at {date:?} must equal the authoritative source value"
                    );
                    assert_eq!(missing[i], None, "present field carries no reason");
                }
                None => {
                    assert!(
                        values[i].is_nan(),
                        "authoritative member absent at {date:?}: {field} must be NaN"
                    );
                    assert_eq!(
                        missing[i],
                        Some(MissingReason::Missing),
                        "absent field carries the field-level reason"
                    );
                }
            }
        }
    }
}

/// Register both members + the §C composite against the catalog-derived
/// contracts; returns (registry, pq, ch, composite).
fn register_all(
    pq_contract: &DataContract,
    ch_contract: &DataContract,
) -> (DatasetRegistry, DatasetHandle, DatasetHandle, DatasetHandle) {
    let mut reg = DatasetRegistry::new();
    let descriptor = |name: &str, contract: &DataContract, source: SourceId, storage: u64| {
        DatasetDescriptor {
            name: name.to_string(),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract: contract.clone(),
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: alfars_core::temporal::Frequency::D1,
            source,
            storage: StorageHandle::new(storage), // 1d daily-mixed full-market layout (config shape)
        }
    };
    let pq = reg
        .register(descriptor("stock_1d_pq", pq_contract, SourceId(90), 90))
        .unwrap();
    let ch = reg
        .register(descriptor("stock_1d_ch", ch_contract, SourceId(91), 91))
        .unwrap();
    let catalog = reg.catalog().clone();
    let mut fields = Vec::new();
    let mut specs = Vec::new();
    for (field, member) in PQ_FIELDS
        .into_iter()
        .map(|f| (f, pq))
        .chain(CH_FIELDS.into_iter().map(|f| (f, ch)))
    {
        fields.push(CompositeField {
            field: FieldName::new(field),
            from: member,
        });
        specs.push(catalog.lookup("1d", field).unwrap().clone());
    }
    let composite = reg
        .register_composite(CompositeDatasetDecl {
            name: "stock_1d".to_string(),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract: config::default_contract(specs),
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: alfars_core::temporal::Frequency::D1,
            fields,
            rule_version: "v1".to_string(),
        })
        .unwrap();
    (reg, pq, ch, composite)
}

fn all_columns() -> Vec<FieldName> {
    PQ_FIELDS
        .into_iter()
        .chain(CH_FIELDS)
        .map(FieldName::new)
        .collect()
}

/// cr-057alpha batch 5 stitch golden: real hive parquet + real CH (symbol
/// supply scope), bounded window — field-level value equality vs
/// independent direct reads, row-axis union over a REAL asymmetric window,
/// field-level missing on the parquet-absent days, plus the
/// stale/unmaterialized fail-closed lanes re-verified under real data.
#[test]
fn composite_stitch_real_data_golden() {
    let lake = lake_root();
    let win = window();
    let reg_probe = DatasetRegistry::new();
    let (pq_contract, ch_contract, pq_map, ch_map) = member_contracts(reg_probe.catalog());
    drop(reg_probe);
    let (reg, pq, ch, composite) = register_all(&pq_contract, &ch_contract);

    // Real member pulls through the ingest projection (the CH pull is the
    // batch-5 contract-projection lane: pre-fix it hard-errored in
    // apply_schema_map on the contract-external stock_1d columns).
    let pq_apply = pq_map.clone();
    let mut pq_source = ParquetFileSource::new(SourceId(90), lake.to_string_lossy().to_string())
        .with_partition_keys(&["trade_date".to_string()])
        .unwrap()
        .with_symbol(SYM)
        .with_schema_map(pq_map);
    let pq_rows = pull_member_rows(&mut pq_source, &pq, &pq_contract, &pq_apply, win).unwrap();
    let ch_apply = ch_map.clone();
    let mut ch_source = ClickHouseBatchSource::new(SourceId(91), "stock_1d")
        .unwrap_or_else(|e| {
            panic!(
                "composite_stitch_real_data_golden: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        })
        .with_symbols(vec![SYM.to_string()])
        .with_schema_map(ch_map);
    let ch_rows = pull_member_rows(&mut ch_source, &ch, &ch_contract, &ch_apply, win)
        .unwrap_or_else(|e| {
            panic!(
                "composite_stitch_real_data_golden: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
    // The real axes (sanity-pin of the recon, still derived from the pulls,
    // not hardcoded): the parquet member covers strictly fewer days than CH
    // inside the window — the union/missing semantics are genuinely at play.
    let pq_axis: BTreeSet<Date> = pq_rows.iter().map(|(d, _)| *d).collect();
    let ch_axis: BTreeSet<Date> = ch_rows.iter().map(|(d, _)| *d).collect();
    assert!(!pq_axis.is_empty() && !ch_axis.is_empty());
    assert!(
        pq_axis.len() < ch_axis.len() && pq_axis.is_subset(&ch_axis),
        "recon: lake gap 2026-01-05..07 vs CH coverage — axes must differ for real"
    );

    // Feed/Pool wiring (fingerprint store: version identity drives the
    // idempotency/staleness comparisons).
    let store = Store::with_fingerprint_enabled(true);
    let mut feed = Feed::new(&reg, &Gateway::new()).with_archive(Archive::new(&store));
    let archive = feed.archive_arc().unwrap();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    // T-3: `Pool::new` pre-marked the registered composite — the pre-stitch
    // query is Unmaterialized, not an empty slice, with no mark call.
    let columns = all_columns();
    assert!(matches!(
        pool.slice(&prod(), &composite, sy(), win, &columns)
            .unwrap_err(),
        DataError::Unmaterialized { .. }
    ));

    // Load members + publish member versions from the same real rows.
    for (date, fields) in &pq_rows {
        pool.insert_row(pq, *date, sy(), fields.clone(), vec![]);
    }
    for (date, fields) in &ch_rows {
        pool.insert_row(ch, *date, sy(), fields.clone(), vec![]);
    }
    archive
        .append(member_batch(pq, SourceId(90), &pq_rows))
        .unwrap();
    archive
        .append(member_batch(ch, SourceId(91), &ch_rows))
        .unwrap();

    // Stitch → slice; assert against the independent direct reads.
    let receipt = feed.stitch_composite(&pool, &composite, Some(win)).unwrap();
    let lineage = archive.lineage(&receipt.version);
    assert_eq!(lineage.steps.len(), 2, "one stitch step per member version");
    let slice = pool
        .slice(&prod(), &composite, sy(), win, &columns)
        .unwrap();
    assert_eq!(
        slice.version, receipt.version,
        "composite slice carries the materialized version"
    );
    let pq_ref = parquet_reference(&lake, win);
    let ch_ref = ch_reference(win);
    assert_slice_golden(&slice, &pq_ref, &ch_ref);

    // Stale lane (real data): a genuinely different real member batch (an
    // extra real out-of-window day) re-versions the parquet member → the
    // composite query is StaleComposite, no stale slice leaves the face.
    let stale_win = DateRange::new(
        Date::from_civil(2025, 12, 30).unwrap(),
        Date::from_civil(2025, 12, 31).unwrap(),
    )
    .unwrap();
    let pq_rows_v2 =
        pull_member_rows(&mut pq_source, &pq, &pq_contract, &pq_apply, stale_win).unwrap();
    assert!(
        pq_rows_v2.len() > pq_rows.len(),
        "the v2 batch must carry an extra real day (2025-12-30)"
    );
    archive
        .append(member_batch(pq, SourceId(90), &pq_rows_v2))
        .unwrap();
    assert!(matches!(
        pool.slice(&prod(), &composite, sy(), win, &columns)
            .unwrap_err(),
        DataError::StaleComposite { .. }
    ));
    // Re-materialization restores readability; the golden equality still holds.
    feed.stitch_composite(&pool, &composite, Some(win)).unwrap();
    let slice = pool
        .slice(&prod(), &composite, sy(), win, &columns)
        .unwrap();
    assert_slice_golden(&slice, &pq_ref, &ch_ref);
}

/// cr-057alpha batch 5 config end-to-end golden: the spec §C sample adapted
/// to real paths (real hive lake root, real CH endpoint from .env-derived
/// params) → `from_config` → assembly correct + composite marked
/// (Unmaterialized pre-stitch) → stitch → slice value equality (same
/// assertion as the stitch golden). Member data is pulled through the
/// config-assembled schema maps (`load_config` + the same
/// `derive_dataset_contract`/`assemble_schema_map` functions `assemble`
/// runs) because `Feed::sync` does not load the Pool (cr-057beta wiring).
#[test]
fn config_from_config_real_data_end_to_end() {
    let lake = lake_root();
    let win = window();
    dotenv::dotenv().ok();
    let host = std::env::var("CLICKHOUSE_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port = std::env::var("CLICKHOUSE_PORT").unwrap_or_else(|_| "8123".to_string());
    let database = std::env::var("CLICKHOUSE_DATABASE").unwrap_or_else(|_| "default".to_string());
    // The §C sample shape (single-line inline tables, TOML 1.0) with real
    // paths/endpoint substituted; credentials never enter the file (I-14).
    let text = format!(
        r##"version = 1

[env]
scope = "research"

[instrument]
master_source = "ch_main"

[[instrument.symbols]]
symbol = "{SYM}"
asset_class = "equity"

[data.routes]
"1d" = "stock_1d"

[[data.sources]]
name = "ch_main"
kind = "clickhouse"
transport = "BatchPull"
params = {{ host = "{host}", port = "{port}", database = "{database}", table = "stock_1d" }}
rename = {{ code = "symbol", date = "trade_date", vol = "volume" }}

[[data.sources]]
name = "pq_1d"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{root}" }}
rename = {{ code = "symbol", date = "trade_date", vol = "volume", pre_close = "prev_close" }}

[[data.datasets]]
name = "stock_1d_ch"
source = "ch_main"
frequency = "1d"

[[data.datasets]]
name = "stock_1d_pq"
source = "pq_1d"
frequency = "1d"
partition_keys = ["trade_date"]

[[data.composites]]
name = "stock_1d"
frequency = "1d"
rule_version = "v1"
fields = {{ close = "stock_1d_pq", open = "stock_1d_pq", high = "stock_1d_pq", low = "stock_1d_pq", prev_close = "stock_1d_pq", vwap = "stock_1d_pq", volume = "stock_1d_ch", amount = "stock_1d_ch", adj_factor = "stock_1d_ch", pe = "stock_1d_ch", pb = "stock_1d_ch" }}
"##,
        root = lake.to_string_lossy()
    );
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/tmp/cr057alpha_golden");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config_real.toml");
    std::fs::write(&path, &text).unwrap();
    let config::AssembledDataEnv {
        scope,
        registry,
        mut feed,
        archive,
        routes,
        master_source,
        instruments,
        sources,
        datasets,
        composites,
        partition_keys,
        ..
    } = config::from_config(&path).unwrap();

    // Assembly assertions: sources/datasets/composite registered through
    // the same verbs, routes stored, composite pre-marked via `Pool::new`
    // (T-3 — no explicit mark call anywhere in this golden).
    assert_eq!(scope, "research");
    assert_eq!(sources.len(), 2);
    assert_eq!(datasets.len(), 2);
    assert_eq!(composites.len(), 1);
    assert_eq!(routes.get("1d").map(String::as_str), Some("stock_1d"));
    assert_eq!(instruments.len(), 1);
    assert_eq!(instruments[0].symbol, SYM);
    assert_eq!(master_source.as_deref(), Some("ch_main"));
    assert_eq!(
        partition_keys.get("stock_1d_pq").map(Vec::as_slice),
        Some(&["trade_date".to_string()][..])
    );
    let composite = composites[0].1;
    let master = Master::new(&archive, &registry);
    let pool = Pool::new(archive.clone(), &master, &registry);
    let columns = all_columns();
    let err = pool
        .slice(&prod(), &composite, sy(), win, &columns)
        .unwrap_err();
    assert!(
        matches!(err, DataError::Unmaterialized { .. }),
        "a declared-but-never-stitched composite is Unmaterialized"
    );

    // The assembled registry contracts equal the catalog-derived contracts
    // this golden pulls with (one derivation channel, config's own code).
    let (pq_contract, ch_contract, pq_map, ch_map) = member_contracts(registry.catalog());
    let pq = datasets.iter().find(|(n, _)| n == "stock_1d_pq").unwrap().1;
    let ch = datasets.iter().find(|(n, _)| n == "stock_1d_ch").unwrap().1;
    assert_eq!(registry.descriptor(&pq).contract, pq_contract);
    assert_eq!(registry.descriptor(&ch).contract, ch_contract);

    // Member pulls through the config-assembled schema maps (the §C rename
    // increments exactly as the TOML declares them).
    let pq_apply = pq_map.clone();
    let mut pq_source = ParquetFileSource::new(SourceId(90), lake.to_string_lossy().to_string())
        .with_partition_keys(&["trade_date".to_string()])
        .unwrap()
        .with_symbol(SYM)
        .with_schema_map(pq_map);
    let pq_rows = pull_member_rows(&mut pq_source, &pq, &pq_contract, &pq_apply, win).unwrap();
    let ch_apply = ch_map.clone();
    let mut ch_source = ClickHouseBatchSource::new(SourceId(91), "stock_1d")
        .unwrap_or_else(|e| {
            panic!(
                "config_from_config_real_data_end_to_end: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        })
        .with_symbols(vec![SYM.to_string()])
        .with_schema_map(ch_map);
    let ch_rows = pull_member_rows(&mut ch_source, &ch, &ch_contract, &ch_apply, win)
        .unwrap_or_else(|e| {
            panic!(
                "config_from_config_real_data_end_to_end: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
    for (date, fields) in &pq_rows {
        pool.insert_row(pq, *date, sy(), fields.clone(), vec![]);
    }
    for (date, fields) in &ch_rows {
        pool.insert_row(ch, *date, sy(), fields.clone(), vec![]);
    }
    archive
        .append(member_batch(pq, SourceId(90), &pq_rows))
        .unwrap();
    archive
        .append(member_batch(ch, SourceId(91), &ch_rows))
        .unwrap();

    // Stitch through the assembled Feed → slice value equality (same
    // golden assertion as the stitch anchor).
    feed.stitch_composite(&pool, &composite, Some(win)).unwrap();
    let slice = pool
        .slice(&prod(), &composite, sy(), win, &columns)
        .unwrap();
    let pq_ref = parquet_reference(&lake, win);
    let ch_ref = ch_reference(win);
    assert_slice_golden(&slice, &pq_ref, &ch_ref);
}
