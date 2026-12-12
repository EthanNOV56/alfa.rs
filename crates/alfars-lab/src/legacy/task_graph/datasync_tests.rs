//! cr-057beta §B: DataSync station dispatch-arm tests (batch 2). A separate
//! file because the §J negative zero-direct-IO anchor (data-surface §3.8
//! topology, in force) greps `lab/scheduler.rs` for the `fn pull_batch`
//! code shape — the fixture source below necessarily implements that verb
//! (a test fixture, not station IO; the anchor's target is station
//! production code, and the checker is a line-level regex that does not
//! exempt comments or test modules).

use super::lab_methods::{LegacyLabTaskGraphExt, Report, load_graph};
use super::records::FactorTagStore;
use super::scheduler::{
    FactorEvidenceJson, LabDataEnv, TaskId, TaskKind, materialize_on_demand_for_test,
    run_data_sync, run_factor_register, run_factor_run, run_node, sync_dataset,
};
use crate::error::LabError;
use crate::session::AlfarsLab;
use alfars_core::ids::{DatasetHandle, SourceId, StorageHandle};
use alfars_core::time::{
    Clock, Date, DateRange, Frequency, FrozenClock, ProdCtx, ResearchCtx, ResearchCutoff,
    Timestamp, VisibilityCtx,
};
use alfars_data::{
    Archive, AssembledDataEnv, AssetClass, CaliberDecl, Capability, ColumnSlice,
    CompositeDatasetDecl, CompositeField, DataError, DataSource, DatasetDescriptor,
    DatasetRegistry, DisclosureDecl, Feed, FeedStream, FieldDType, FieldName, FieldSpec, Gateway,
    PitRule, RawBatch, RawRows, SourceCapabilities, SourceSchemaMap, SubscriptionList, SyncCursor,
    SyncMode, TypedRawRow, TypedValue,
};
use alfars_expr::legacy::registry::{DependencyGraph, FactorRegistry};
use arrow::array::Array;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Fixture source (the data/tests.rs FakeSource pattern — test
/// construction, not market data): serves one fixed typed batch of
/// symbol-bound 1d rows; the mechanics legs use it, the review F-1
/// real-data golden legs close each anchor's tail.
/// §I test knobs: `pulls` counts pull invocations (the retry-once
/// observation), `fail` injects a pull failure (the sync-failure
/// propagation branch), `correction` is served from the second pull on
/// (the member-version-advance / StaleComposite branch — a content-hash
/// fingerprint only advances when the rows change).
struct FixtureSource {
    id: SourceId,
    rows: Vec<TypedRawRow>,
    pulls: Arc<AtomicUsize>,
    fail: bool,
    correction: Option<Vec<TypedRawRow>>,
}

fn research_ctx(clock: &dyn Clock) -> ResearchCtx {
    ResearchCtx::new(ResearchCutoff::Instant(clock.now()), 0)
}

impl DataSource for FixtureSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            source: self.id,
            capabilities: vec![Capability::BatchPull],
            schema_map: SourceSchemaMap { entries: vec![] },
            derived_fields: vec![],
        }
    }

    fn subscribe(&mut self, _list: &SubscriptionList) -> Result<FeedStream, DataError> {
        Ok(FeedStream::new())
    }

    fn pull_batch(
        &mut self,
        _dataset: &DatasetHandle,
        _window: Option<DateRange>,
        _cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        let pull = self.pulls.fetch_add(1, Ordering::SeqCst);
        if self.fail {
            return Err(DataError::Internal {
                reason: "fixture pull failure".to_string(),
            });
        }
        let rows = match &self.correction {
            Some(corrected) if pull > 0 => corrected.clone(),
            _ => self.rows.clone(),
        };
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Typed(rows),
            received_at: Timestamp::from_civil_utc(2024, 1, 3, 15, 0, 0, 0).unwrap(),
            encoding_applied: true,
        })
    }

    fn cursor(&self, _dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError> {
        Ok(None)
    }

    fn ack(&mut self, _dataset: &DatasetHandle, _cursor: &SyncCursor) -> Result<(), DataError> {
        Ok(())
    }

    fn validate(&self) -> Result<(), DataError> {
        // Test fixture: no layout contract; explicit no-op.
        Ok(())
    }
}

fn field(name: &str, dtype: FieldDType, unit: &str) -> FieldSpec {
    FieldSpec {
        name: FieldName::new(name),
        dtype,
        unit: unit.to_string(),
        range: None,
    }
}

fn descriptor(
    name: &str,
    source: SourceId,
    _symbol: Option<&str>,
    fields: Vec<FieldSpec>,
) -> DatasetDescriptor {
    DatasetDescriptor {
        name: name.to_string(),
        market: "CN".to_string(),
        asset_class: AssetClass::Equity,
        contract: alfars_data::default_contract(fields),
        caliber: CaliberDecl { entries: vec![] },
        disclosure: DisclosureDecl {
            ready_by: "18:00".to_string(),
            pit_rule: PitRule::EarliestKnowable,
        },
        frequency: Frequency::D1,
        source,
        storage: StorageHandle::new(1),
    }
}

fn dim_fields() -> Vec<FieldSpec> {
    vec![
        field("symbol", FieldDType::Text, "code"),
        field("trade_date", FieldDType::Count, "yyyymmdd"),
    ]
}

/// Mixed-table rows for the cr-064 full-market fixture: two symbols ×
/// two days carrying one business field (the (date, instrument) axis).
fn mixed_rows(business: &str, v: f64) -> Vec<TypedRawRow> {
    ["000001.SZ", "000002.SZ"]
        .into_iter()
        .flat_map(|sym| {
            [(20240102i64, v), (20240103i64, v + 1.0)]
                .into_iter()
                .map(move |(day, val)| TypedRawRow {
                    values: vec![
                        (FieldName::new("symbol"), TypedValue::Text(sym.to_string())),
                        (FieldName::new("trade_date"), TypedValue::Integer(day)),
                        (FieldName::new(business), TypedValue::Number(val)),
                    ],
                })
        })
        .collect()
}

/// Two symbol-bound 1d rows (2024-01-02 / 2024-01-03) carrying one
/// business field.
fn rows(business: &str, v1: f64, v2: f64) -> Vec<TypedRawRow> {
    [(20240102i64, v1), (20240103i64, v2)]
        .into_iter()
        .map(|(day, v)| TypedRawRow {
            values: vec![
                (
                    FieldName::new("symbol"),
                    TypedValue::Text("600731.SH".to_string()),
                ),
                (FieldName::new("trade_date"), TypedValue::Integer(day)),
                (FieldName::new(business), TypedValue::Number(v)),
            ],
        })
        .collect()
}

struct Handles {
    solo: DatasetHandle,
    a: DatasetHandle,
    b: DatasetHandle,
    mkt: DatasetHandle,
    comp: DatasetHandle,
    bad: DatasetHandle,
    comp_bad: DatasetHandle,
    pulls_solo: Arc<AtomicUsize>,
    pulls_a: Arc<AtomicUsize>,
    pulls_bad: Arc<AtomicUsize>,
}

/// The fixture-backed lab data environment: `mem_solo` (no dependent
/// composite — the clean happy path), `mem_a`/`mem_b` with the `comp`
/// composite over them (the cascade), `mkt` (symbol = None — the §A-bis
/// gate case), and `mem_bad` (a failing source — the §I
/// materialization-impossible branch) with the single-member `comp_bad`
/// composite over it (references only `mem_bad`, so the batch-2 cascade
/// expectations are untouched). `mem_a`'s source carries a correction
/// payload (second pull = corrected rows) for the StaleComposite branch.
fn fixture_env() -> (LabDataEnv, Handles) {
    let mut reg = DatasetRegistry::new();
    let mut close_fields = dim_fields();
    close_fields.push(field("close", FieldDType::Price, "CNY"));
    let mut volume_fields = dim_fields();
    volume_fields.push(field("volume", FieldDType::Volume, "shares"));
    let solo = reg
        .register(descriptor(
            "mem_solo",
            SourceId(1),
            Some("600731.SH"),
            close_fields.clone(),
        ))
        .unwrap();
    let a = reg
        .register(descriptor(
            "mem_a",
            SourceId(2),
            Some("600731.SH"),
            close_fields.clone(),
        ))
        .unwrap();
    let b = reg
        .register(descriptor(
            "mem_b",
            SourceId(3),
            Some("600731.SH"),
            volume_fields,
        ))
        .unwrap();
    let mut mkt_fields = dim_fields();
    mkt_fields.push(field("close", FieldDType::Price, "CNY"));
    let mkt = reg
        .register(descriptor("mkt", SourceId(5), None, mkt_fields))
        .unwrap();
    let bad = reg
        .register(descriptor(
            "mem_bad",
            SourceId(4),
            Some("600731.SH"),
            close_fields,
        ))
        .unwrap();
    let comp = reg
        .register_composite(CompositeDatasetDecl {
            name: "comp".to_string(),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract: alfars_data::default_contract(vec![
                field("close", FieldDType::Price, "CNY"),
                field("volume", FieldDType::Volume, "shares"),
            ]),
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            fields: vec![
                CompositeField {
                    field: FieldName::new("close"),
                    from: a,
                },
                CompositeField {
                    field: FieldName::new("volume"),
                    from: b,
                },
            ],
            rule_version: "v1".to_string(),
        })
        .unwrap();
    let comp_bad = reg
        .register_composite(CompositeDatasetDecl {
            name: "comp_bad".to_string(),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract: alfars_data::default_contract(vec![field("close", FieldDType::Price, "CNY")]),
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            fields: vec![CompositeField {
                field: FieldName::new("close"),
                from: bad,
            }],
            rule_version: "v1".to_string(),
        })
        .unwrap();
    let store = alfars_data::Store::with_fingerprint_enabled(true);
    let mut feed = Feed::new(&reg, &Gateway::new()).with_archive(Archive::new(&store));
    let archive = feed.archive_arc().unwrap();
    let pulls_solo = Arc::new(AtomicUsize::new(0));
    let pulls_a = Arc::new(AtomicUsize::new(0));
    let pulls_bad = Arc::new(AtomicUsize::new(0));
    feed.register_source(Box::new(FixtureSource {
        id: SourceId(1),
        rows: rows("close", 1.0, 2.0),
        pulls: pulls_solo.clone(),
        fail: false,
        correction: None,
    }))
    .unwrap();
    feed.register_source(Box::new(FixtureSource {
        id: SourceId(2),
        rows: rows("close", 10.0, 11.0),
        pulls: pulls_a.clone(),
        fail: false,
        correction: Some(rows("close", 10.0, 12.0)),
    }))
    .unwrap();
    feed.register_source(Box::new(FixtureSource {
        id: SourceId(3),
        rows: rows("volume", 100.0, 200.0),
        pulls: Arc::new(AtomicUsize::new(0)),
        fail: false,
        correction: None,
    }))
    .unwrap();
    feed.register_source(Box::new(FixtureSource {
        id: SourceId(4),
        rows: vec![],
        pulls: pulls_bad.clone(),
        fail: true,
        correction: None,
    }))
    .unwrap();
    feed.register_source(Box::new(FixtureSource {
        id: SourceId(5),
        rows: mixed_rows("close", 5.0),
        pulls: Arc::new(AtomicUsize::new(0)),
        fail: false,
        correction: None,
    }))
    .unwrap();
    let mut env = AssembledDataEnv::legacy_test_parts(reg, feed, archive);
    // cr-064: stable instrument ids are the single authority.
    env.symbol_ids = BTreeMap::from([(
        alfars_data::storage::sources::stable_instrument_id("600731.SH").as_u64(),
        "600731.SH".to_string(),
    )]);
    env.scope = "test".to_string();
    env.sources = vec![
        ("s1".to_string(), SourceId(1)),
        ("s2".to_string(), SourceId(2)),
        ("s3".to_string(), SourceId(3)),
        ("s4".to_string(), SourceId(4)),
        ("s5".to_string(), SourceId(5)),
    ];
    env.datasets = vec![
        ("mem_solo".to_string(), solo),
        ("mem_a".to_string(), a),
        ("mem_b".to_string(), b),
        ("mkt".to_string(), mkt),
        ("mem_bad".to_string(), bad),
    ];
    env.dataset_sources = BTreeMap::from([
        ("mem_solo".to_string(), "s1".to_string()),
        ("mem_a".to_string(), "s2".to_string()),
        ("mem_b".to_string(), "s3".to_string()),
        ("mkt".to_string(), "s4".to_string()),
        ("mem_bad".to_string(), "s5".to_string()),
    ]);
    env.composites = vec![
        ("comp".to_string(), comp),
        ("comp_bad".to_string(), comp_bad),
    ];
    (
        LabDataEnv::new(env),
        Handles {
            solo,
            a,
            b,
            mkt,
            comp,
            bad,
            comp_bad,
            pulls_solo,
            pulls_a,
            pulls_bad,
        },
    )
}

fn inputs(dataset: &str, start: &str, end: &str, mode: &str) -> Vec<String> {
    vec![
        dataset.to_string(),
        start.to_string(),
        end.to_string(),
        mode.to_string(),
    ]
}

/// cr-057beta §B anchor (batch 2 mechanics legs on the FixtureSource; the
/// review F-1 real-data golden leg closes the tail — REAL 1d_price hive
/// fixture, cross-engine value-level comparison): the 4-tuple happy path
/// (pool load + version publish + `sync:` artifact), every explicit-Err
/// branch (unknown dataset / composite name / symbol = None / bad mode /
/// inverted, malformed and half-empty windows / no env), the full-coverage
/// window (empty pair = None), and the dependent-composite cascade — stitch
/// failure is a station Err with the member version advance NOT rolled
/// back, and the follow-up member sync stitches the composite.
#[test]
#[ignore = "requires local parquet lake zip (ALFARS_TEST_LAKE_ZIP)"]
fn datasync_dispatch_wired() {
    let (mut env, h) = fixture_env();

    // Happy path: standalone symbol-bound dataset.
    let art = run_data_sync(
        &inputs("mem_solo", "2024-01-02", "2024-01-03", "full"),
        Some(&mut env),
    )
    .expect("happy-path sync");
    assert!(art.starts_with("sync:"), "artifact = {art}");
    assert!(art.contains("\"dataset\":\"mem_solo\""), "artifact = {art}");
    assert_eq!(
        env.pool.column_rows(&h.solo).len(),
        2,
        "the gated rows are loaded into the Pool"
    );
    assert!(
        env.env.archive.try_current_version(&h.solo).is_some(),
        "the version is published"
    );

    // Full-coverage window: two empty strings = None (legal here — the
    // dataset is symbol-bound).
    run_data_sync(&inputs("mem_solo", "", "", "incremental"), Some(&mut env))
        .expect("full-coverage window sync");
    assert_eq!(env.pool.column_rows(&h.solo).len(), 2);

    // Unknown dataset = explicit Err.
    let err = run_data_sync(
        &inputs("nope", "2024-01-02", "2024-01-03", "full"),
        Some(&mut env),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("not registered"),
        "err = {err:?}"
    );

    // A composite name = explicit Err (stitch, not sync).
    let err = run_data_sync(
        &inputs("comp", "2024-01-02", "2024-01-03", "full"),
        Some(&mut env),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("composites materialize via stitch"),
        "err = {err:?}"
    );

    // cr-064: full-market (mixed) tables sync legitimately — the §A-bis
    // symbol-bound Err is retired; the mkt table loads its rows whole.
    run_data_sync(
        &inputs("mkt", "2024-01-02", "2024-01-03", "full"),
        Some(&mut env),
    )
    .expect("mixed table sync");
    assert_eq!(env.pool.column_rows(&h.mkt).len(), 4); // two symbols × two days

    // Mode is a closed vocabulary.
    let err = run_data_sync(
        &inputs("mem_solo", "2024-01-02", "2024-01-03", "delta"),
        Some(&mut env),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("DataSync mode must be"),
        "err = {err:?}"
    );

    // Inverted / malformed / half-empty windows = explicit Err.
    let err = run_data_sync(
        &inputs("mem_solo", "2024-01-03", "2024-01-02", "full"),
        Some(&mut env),
    )
    .unwrap_err();
    assert!(format!("{err:?}").contains("start > end"), "err = {err:?}");
    let err = run_data_sync(
        &inputs("mem_solo", "2024/01/02", "2024-01-03", "full"),
        Some(&mut env),
    )
    .unwrap_err();
    assert!(format!("{err:?}").contains("invalid date"), "err = {err:?}");
    let err = run_data_sync(
        &inputs("mem_solo", "", "2024-01-03", "full"),
        Some(&mut env),
    )
    .unwrap_err();
    assert!(format!("{err:?}").contains("both empty"), "err = {err:?}");

    // No env (lab built without from_config) = explicit Err.
    let err = run_data_sync(&inputs("mem_solo", "", "", "full"), None).unwrap_err();
    assert!(
        format!("{err:?}").contains("config-assembled data environment"),
        "err = {err:?}"
    );

    // Cascade stitch failure state: mem_a syncs (version advance is a
    // fact), the comp stitch fails (mem_b never materialized) and the
    // station errs — the member version is NOT rolled back and no
    // half-made composite version exists.
    let err = run_data_sync(
        &inputs("mem_a", "2024-01-02", "2024-01-03", "full"),
        Some(&mut env),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("cascade stitch failed"),
        "err = {err:?}"
    );
    assert!(
        env.env.archive.try_current_version(&h.a).is_some(),
        "the member version advance is not rolled back"
    );
    assert!(
        env.env.archive.try_current_version(&h.comp).is_none(),
        "no composite version on stitch failure"
    );

    // Cascade stitch success: with both members materialized the mem_b
    // sync re-materializes comp (2 stitched dates).
    run_data_sync(
        &inputs("mem_b", "2024-01-02", "2024-01-03", "incremental"),
        Some(&mut env),
    )
    .expect("cascade stitch success");
    assert!(env.env.archive.try_current_version(&h.comp).is_some());
    assert_eq!(env.pool.column_rows(&h.comp).len(), 2);

    // -----------------------------------------------------------------
    // review F-1 real-data golden leg (the approved CR's anchors are
    // all-real-data golden): the same 4-tuple happy path over the REAL
    // 1d_price hive fixture — the Pool slice is value-level compared
    // against the cross-engine (parquet crate) direct read, and the
    // receipt artifact carries the published version. The single-member
    // composite also exercises the cascade stitch on real values.
    // -----------------------------------------------------------------
    const ANCHOR: &str = "datasync_dispatch_wired";
    let root = real_hive_fixture(ANCHOR, "dispatch");
    let mut real_env = LabDataEnv::new(boot_real(ANCHOR, "dispatch", &real_toml(&root)));
    let art = run_data_sync(
        &inputs("stock_1d_pq", "2011-01-04", "2011-01-07", "full"),
        Some(&mut real_env),
    )
    .unwrap_or_else(|e| {
        panic!(
            "{ANCHOR}: real-fixture sync failed: {e:?} (data source: real 1d_price hive fixture)"
        )
    });
    assert!(art.starts_with("sync:"), "artifact = {art}");
    assert!(
        art.contains("\"dataset\":\"stock_1d_pq\""),
        "artifact = {art}"
    );
    let handle = real_env
        .env
        .registry
        .resolve("stock_1d_pq")
        .expect("stock_1d_pq registered");
    let version = real_env.env.archive.current_version(&handle);
    assert!(
        art.contains(&format!("\"fingerprint\":\"{}\"", version.fingerprint)),
        "the receipt artifact carries the published version; artifact = {art}"
    );
    let fields: Vec<FieldName> = [
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "vwap",
        "volume",
    ]
    .into_iter()
    .map(FieldName::new)
    .collect();
    let slice = real_env
        .pool
        .slice(
            &VisibilityCtx::Prod(ProdCtx),
            &handle,
            alfars_data::storage::sources::stable_instrument_id("600731.SH"),
            real_window(),
            &fields,
        )
        .unwrap();
    assert_eq!(
        slice.version, version,
        "{ANCHOR}: slice binds the published version"
    );
    let reference = pq_reference(
        ANCHOR,
        &root,
        &REAL_DAYS,
        REAL_SYMBOL,
        &[
            ("open", "open"),
            ("high", "high"),
            ("low", "low"),
            ("close", "close"),
            ("prev_close", "pre_close"),
            ("vwap", "vwap"),
            ("volume", "vol"),
        ],
    );
    assert_slice_eq_reference(
        ANCHOR,
        "real 1d_price parquet hive fixture",
        &slice,
        &reference,
    );
}

/// The dispatch arm itself: `run_node` routes TaskKind::DataSync to the
/// station (not the DEBT-047 catch-all), with and without an env.
#[test]
fn datasync_dispatch_arm_routes_through_run_node() {
    let (mut env, h) = fixture_env();
    let clock = FrozenClock::new(Timestamp::from_micros(1_000_000));
    let mut audit = alfars_audit::AuditEngine::new(
        &clock,
        alfars_audit::SignerHandle::new(),
        StorageHandle::new(1),
    );
    let mut registry = FactorRegistry::new(
        &DependencyGraph::new(),
        &alfars_expr::OperatorRegistry::platform(),
    );
    let mut tags = FactorTagStore::new();
    let persistence = alfars_persistence::PersistenceStore::new(
        StorageHandle::new(1),
        "datasync-dispatch".into(),
    );
    let out = run_node(
        &TaskKind::DataSync,
        &TaskId::new("g-datasync"),
        &TaskId::new("t-datasync"),
        clock.now().micros(),
        &inputs("mem_solo", "2024-01-02", "2024-01-03", "full"),
        &[],
        &mut audit,
        &mut registry,
        &clock,
        None,
        &mut tags,
        Some(&mut env),
        &persistence,
    )
    .expect("dispatched sync");
    assert!(
        out.artifacts[0].starts_with("sync:"),
        "artifacts = {:?}",
        out.artifacts
    );
    assert!(env.env.archive.try_current_version(&h.solo).is_some());

    let err = run_node(
        &TaskKind::DataSync,
        &TaskId::new("g-datasync"),
        &TaskId::new("t-datasync"),
        clock.now().micros(),
        &inputs("mem_solo", "", "", "full"),
        &[],
        &mut audit,
        &mut registry,
        &clock,
        None,
        &mut tags,
        None,
        &persistence,
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("config-assembled data environment"),
        "err = {err:?}"
    );
}

// ---------------------------------------------------------------------------
// cr-057beta §E/§I anchor (batch 3): factor_run_pool_ref_sliced
// ---------------------------------------------------------------------------

fn factor_evidence_json() -> String {
    serde_json::to_string(&FactorEvidenceJson {
        definition_doc: "doc".into(),
        inspection_report: "report".into(),
        code_id: "code".into(),
        dependency_data: vec![1],
        version: "v1".into(),
        author: "tester".into(),
    })
    .expect("evidence json")
}

fn fixture_days() -> (u32, u32) {
    (
        alfars_core::time::Date::from_civil(2024, 1, 2)
            .unwrap()
            .days(),
        alfars_core::time::Date::from_civil(2024, 1, 3)
            .unwrap()
            .days(),
    )
}

/// data refs JSON with PoolRef inputs over the fixture window. The declared
/// top-level `data_version` envelope is OMITTED (spec §3.8: pure pool-ref
/// inputs single-source the version from the Pool slice — no dual caliber).
fn pool_ref_json(inputs: &[(&str, &str, &[&str])]) -> String {
    // cr-064: a pool ref names the instrument it reads on the mixed table.
    let inputs: Vec<serde_json::Value> = inputs
        .iter()
        .map(|(dataset, instrument, columns)| {
            serde_json::json!({
                "pool": {
                    "dataset": dataset,
                    "instrument": instrument,
                    "window": ["2024-01-02", "2024-01-03"],
                    "columns": columns,
                }
            })
        })
        .collect();
    serde_json::json!({ "inputs": inputs }).to_string()
}

/// The inline-form golden twin: one ColumnRef over the fixture window with
/// the given (name, values) business columns.
fn inline_json(columns: &[(&str, [f64; 2])], fingerprint: &str) -> String {
    let (d1, d2) = fixture_days();
    let cols: Vec<serde_json::Value> = columns
        .iter()
        .map(|(name, values)| {
            serde_json::json!({ "name": name, "values": values, "missing": [null, null] })
        })
        .collect();
    serde_json::json!({
        "data_version": {
            "dataset": 1, "schema_major": 1, "schema_minor": 0,
            "fingerprint": fingerprint, "created_at": 0, "supersedes": null,
        },
        "inputs": [{
            "dataset": 1,
            "window_start": d1,
            "window_end": d2,
            "rows": [d1, d2],
            "columns": cols,
            "version": null,
        }],
    })
    .to_string()
}

/// The §I audit-trail labels recorded so far (the append channel's
/// `AuditPayload::Other` shape, data-domain kind DataConfigChange).
fn materialization_labels(audit: &alfars_audit::AuditEngine) -> Vec<String> {
    audit
        .query(&alfars_audit::query::AuditQuery {
            period: None,
            kinds: vec![alfars_audit::AuditEventKind::DataConfigChange],
            actor: None,
            subject: None,
            archive_id: None,
            limit: None,
        })
        .events
        .into_iter()
        .filter_map(|e| match e.payload {
            alfars_audit::AuditPayload::Other(label) => Some(label),
            _ => None,
        })
        .collect()
}

/// cr-057beta §E/§I anchor (batch 3 mechanics legs on the FixtureSource;
/// the review F-1 real-data golden leg closes the tail — REAL 1d_price
/// hive values, pool-ref vs inline twin + cross-engine direct read): pool-ref vs inline same-value golden on the symbol-bound
/// fixture dataset; version binding = the slice-returned version; the
/// negative branches as explicit assertions — (a) two pool-ref inputs with
/// unequal slice versions = Err (cross-dataset DataVersions carry the
/// dataset handle and are never equal: cross-dataset I-26 semantics are a
/// separate CR, §G — fail-closed here), plus the cross-form (inline vs
/// pool-ref) mismatch; (b) a never-stitched composite auto-materializes
/// (members sync on demand in registration order, then stitch, then ONE
/// slice retry), a sync failure propagates verbatim, and a member version
/// advance (correction reload) fails StaleComposite and re-stitches; (c)
/// declared columns missing an expression dependency = explicit Err. §I:
/// unmaterialized auto-sync then same value, exactly one materialization
/// (no loop), and the audit trail carries (trigger task id, dataset,
/// window, published version).
#[test]
#[ignore = "requires local Tushare lake"]
fn factor_run_pool_ref_sliced() {
    let (mut env, h) = fixture_env();
    let calendar_fixture = alfars_data::testkit::tushare_daily_two_symbols_three_days(
        "factor_run_pool_ref_sliced_calendar",
    );
    env.env.bound_calendar = Some(calendar_fixture.calendar);
    // The station slice ctx is the research lane with the evaluation
    // instant as cutoff. The authoritative calendar was first observed in
    // 2026, so the cutoff must be later than that observation; both 2024
    // fixture day rows are then visible without backdating provenance.
    let clock = FrozenClock::new(Timestamp::from_micros(
        calendar_fixture
            .as_of
            .micros()
            .checked_add(1)
            .expect("real calendar observation admits a successor instant"),
    ));
    let mut audit = alfars_audit::AuditEngine::new(
        &clock,
        alfars_audit::SignerHandle::new(),
        StorageHandle::new(1),
    );
    let mut registry = FactorRegistry::new(
        &DependencyGraph::new(),
        &alfars_expr::OperatorRegistry::platform(),
    );
    let mut tags = FactorTagStore::new();
    let task_id = TaskId::new("t-poolref");
    let (d1, d2) = fixture_days();
    let window = DateRange::new(
        alfars_core::time::Date::from_civil(2024, 1, 2).unwrap(),
        alfars_core::time::Date::from_civil(2024, 1, 3).unwrap(),
    )
    .unwrap();

    let art = run_factor_register(
        &[
            "x = close; x".into(),
            factor_evidence_json(),
            "CN".into(),
            "[]".into(),
        ],
        &mut registry,
        &mut tags,
    )
    .expect("register close factor");
    let fid_close = art["factor:".len()..].to_string();
    let art = run_factor_register(
        &[
            "x = close + volume; x".into(),
            factor_evidence_json(),
            "CN".into(),
            "[]".into(),
        ],
        &mut registry,
        &mut tags,
    )
    .expect("register sum factor");
    let fid_sum = art["factor:".len()..].to_string();
    let record = |artifact: &str| -> super::records::FactorValueRecord {
        serde_json::from_str(&artifact["factorvalue:".len()..]).expect("factorvalue json")
    };

    // Fresh inline submission is retired; the same fixture-shaped request
    // is rejected instead of bypassing canonical Pool::panel assembly.
    // mem_solo is unmaterialized → §I auto-materialization (one bounded
    // Incremental sync = the in-window baseline load) precedes the slice.
    let inline_err = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            inline_json(&[("close", [1.0, 2.0])], "inline-v1"),
        ],
        &registry,
        None,
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{inline_err:?}").contains("data refs json invalid"),
        "err = {inline_err:?}"
    );
    let pooled = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            pool_ref_json(&[("mem_solo", "600731.SH", &["close"])]),
        ],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .expect("pool-ref run (auto-materialized)");
    let pool_rec = record(&pooled);
    assert_eq!(pool_rec.values(), &[None, Some(1.0)]);
    // Version binding = the slice-returned (archive) version (pure pool-ref
    // inputs omit the declared envelope, spec §3.8).
    let solo_version = env
        .env
        .archive
        .try_current_version(&h.solo)
        .expect("the auto-materialization published a version")
        .fingerprint;
    assert_eq!(
        pool_rec.data_versions().get("mem_solo"),
        Some(&solo_version)
    );
    // §I: materialized exactly once, one slice retry — no loop.
    assert_eq!(
        h.pulls_solo.load(Ordering::SeqCst),
        1,
        "one bounded sync, no re-pull loop"
    );
    // §I audit trail: (trigger task id, dataset, window, published version).
    let labels = materialization_labels(&audit);
    let expected = format!("ondemand-materialize:t-poolref:mem_solo:{d1}..{d2}:{solo_version}");
    assert!(
        labels.contains(&expected),
        "audit trail carries task id + dataset + window + version; labels = {labels:?}"
    );

    // (c) declared columns missing an expression dependency = explicit Err.
    let err = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            pool_ref_json(&[("mem_solo", "600731.SH", &["volume"])]),
        ],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("miss expression dependency"),
        "err = {err:?}"
    );

    // Unknown dataset / symbol = None / no env = explicit Err.
    let err = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            pool_ref_json(&[("nope", "600731.SH", &["close"])]),
        ],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("not registered"),
        "err = {err:?}"
    );
    // cr-064: a ref naming an instrument outside the declared supply is an
    // explicit Err (row-level scope discipline; the dataset-level
    // symbol-bound gate is retired).
    let err = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            pool_ref_json(&[("mkt", "000001.SZ", &["close"])]),
        ],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("UnknownReference"),
        "err = {err:?}"
    );
    // cr-064: mkt itself was legitimately synced earlier in this test
    // (mixed-table arm); the out-of-supply instrument Err is a spec-level
    // rejection that triggers no additional materialization.

    let err = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            pool_ref_json(&[("mem_solo", "600731.SH", &["close"])]),
        ],
        &registry,
        None,
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("config-assembled data environment"),
        "err = {err:?}"
    );

    // F-2 negative: a fresh inline input is rejected regardless of whether
    // it carries the retired top-level envelope.
    let bare_inline = serde_json::json!({
        "inputs": [{
            "dataset": 1,
            "window_start": d1,
            "window_end": d2,
            "rows": [d1, d2],
            "columns": [{"name": "close", "values": [1.0, 2.0], "missing": [null, null]}],
            "version": null,
        }],
    })
    .to_string();
    let err = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            bare_inline,
        ],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("data refs json invalid"),
        "err = {err:?}"
    );

    // (a) two pool-ref inputs claiming the same instrument/field authority
    // are rejected after mem_a auto-materializes (a side effect the
    // composite branch below relies on). Different datasets may carry
    // different versions; the conflict is the duplicate semantic cell.
    let err = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            pool_ref_json(&[
                ("mem_solo", "600731.SH", &["close"]),
                ("mem_a", "600731.SH", &["close"]),
            ]),
        ],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("duplicate Panel authority"),
        "err = {err:?}"
    );
    assert_eq!(h.pulls_a.load(Ordering::SeqCst), 1);

    // Cross-form submission is retired: any fresh request containing an
    // inline leg rejects before Pool::panel assembly.
    let mixed = serde_json::json!({
        "data_version": {
            "dataset": 1, "schema_major": 1, "schema_minor": 0,
            "fingerprint": "inline-v1", "created_at": 0, "supersedes": null,
        },
        "inputs": [
            {
                "dataset": 1,
                "window_start": d1,
                "window_end": d2,
                "rows": [d1, d2],
                "columns": [{"name": "close", "values": [1.0, 2.0], "missing": [null, null]}],
                "version": null,
            },
            { "dataset": "mem_solo", "window": ["2024-01-02", "2024-01-03"], "columns": ["close"] },
        ],
    })
    .to_string();
    let err = run_factor_run(
        &[fid_close.clone(), "x = close; x".into(), "CN".into(), mixed],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("data refs json invalid"),
        "err = {err:?}"
    );

    // (b) composite never stitched: Unmaterialized → members sync on demand
    // (mem_a already versioned — only mem_b is pulled), then stitch, then
    // one slice retry → same value as the inline golden.
    let pooled_comp = run_factor_run(
        &[
            fid_sum.clone(),
            "x = close + volume; x".into(),
            "CN".into(),
            pool_ref_json(&[("comp", "600731.SH", &["close", "volume"])]),
        ],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .expect("composite auto-materialization");
    let comp_rec = record(&pooled_comp);
    assert_eq!(comp_rec.values(), &[None, Some(110.0)]);
    let inline_comp_err = run_factor_run(
        &[
            fid_sum.clone(),
            "x = close + volume; x".into(),
            "CN".into(),
            inline_json(
                &[("close", [10.0, 11.0]), ("volume", [100.0, 200.0])],
                "inline-comp",
            ),
        ],
        &registry,
        None,
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{inline_comp_err:?}").contains("data refs json invalid"),
        "err = {inline_comp_err:?}"
    );
    assert_eq!(
        h.pulls_a.load(Ordering::SeqCst),
        1,
        "a versioned member is not re-pulled"
    );
    assert!(
        env.env.archive.try_current_version(&h.b).is_some(),
        "the on-demand member sync published its version"
    );
    let labels = materialization_labels(&audit);
    assert!(
        labels.iter().any(|l| l.contains(":mem_b:")),
        "the member sync is audit-trailed; labels = {labels:?}"
    );
    assert!(
        labels
            .iter()
            .any(|l| l.contains("t-poolref") && l.contains(":comp:")),
        "the composite stitch is audit-trailed; labels = {labels:?}"
    );

    // (b) materialization impossible: the failing member's sync error
    // propagates verbatim (no swallowing), attempted exactly once.
    let err = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            pool_ref_json(&[("comp_bad", "600731.SH", &["close"])]),
        ],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("fixture pull failure"),
        "the sync failure propagates verbatim; err = {err:?}"
    );
    assert_eq!(
        h.pulls_bad.load(Ordering::SeqCst),
        1,
        "no retry loop after a sync failure"
    );
    assert!(
        env.env.archive.try_current_version(&h.bad).is_none()
            && env.env.archive.try_current_version(&h.comp_bad).is_none(),
        "a failed materialization leaves no half-published state"
    );

    // (b) member version advanced (correction reload, §A-ter): the composite
    // query fails StaleComposite → members keep their versions (no re-pull)
    // → re-stitch → one retry → the corrected value flows through.
    sync_dataset(&mut env, "mem_a", Some(window), SyncMode::Incremental)
        .expect("correction reload");
    assert_eq!(h.pulls_a.load(Ordering::SeqCst), 2);
    let restitched = run_factor_run(
        &[
            fid_sum.clone(),
            "x = close + volume; x".into(),
            "CN".into(),
            pool_ref_json(&[("comp", "600731.SH", &["close", "volume"])]),
        ],
        &registry,
        Some(&mut env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .expect("StaleComposite re-stitch");
    let restitched_record = record(&restitched);
    assert_eq!(
        restitched_record.values(),
        &[None, Some(110.0)],
        "the one-session lag exposes only the preceding raw row"
    );
    assert_ne!(
        restitched_record.raw_factor_fingerprint(),
        comp_rec.raw_factor_fingerprint(),
        "the corrected composite revision still creates a distinct raw-factor identity"
    );
    assert_eq!(
        h.pulls_a.load(Ordering::SeqCst),
        2,
        "StaleComposite re-materializes via stitch, not member re-pulls"
    );

    // -----------------------------------------------------------------
    // review F-1 real-data golden (the approved CR's anchors are
    // all-real-data golden — the FixtureSource legs above are mechanics):
    // pool-ref → §I on-demand materialization → slice → EvalEngine over
    // REAL 1d_price hive values, twinned against the inline form carrying
    // the cross-engine (parquet crate) direct-read values, and against
    // the direct read itself (to_bits).
    // -----------------------------------------------------------------
    const ANCHOR: &str = "factor_run_pool_ref_sliced";
    let root = real_hive_fixture(ANCHOR, "poolref");
    let mut real_env = LabDataEnv::new(boot_real(ANCHOR, "poolref", &real_toml(&root)));
    let reference = pq_reference(
        ANCHOR,
        &root,
        &REAL_DAYS,
        REAL_SYMBOL,
        &[("close", "close")],
    );
    let real_days: Vec<u64> = reference.keys().map(|d| d.days() as u64).collect();
    let real_closes: Vec<f64> = reference
        .values()
        .map(|row| {
            row.iter()
                .find(|(f, _)| f == "close")
                .map(|(_, v)| *v)
                .expect("close in the real reference")
        })
        .collect();
    let pool_ref_real = serde_json::json!({
        "inputs": [{
            "pool": {
                "dataset": "stock_1d_pq",
                "instrument": "600731.SH",
                "window": ["2011-01-04", "2011-01-07"],
                "columns": ["close"],
            }
        }],
    })
    .to_string();
    let pooled = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            pool_ref_real,
        ],
        &registry,
        Some(&mut real_env),
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_or_else(|e| {
        panic!(
            "{ANCHOR}: real pool-ref run failed: {e:?} (data source: real 1d_price hive fixture)"
        )
    });
    let pool_rec = record(&pooled);
    assert_eq!(
        pool_rec.values().len(),
        real_closes.len(),
        "{ANCHOR}: row axis = the real trading days"
    );
    for (i, got) in pool_rec.values().iter().enumerate() {
        let want = i.checked_sub(1).map(|source| real_closes[source].to_bits());
        assert_eq!(
            got.map(f64::to_bits),
            want,
            "{ANCHOR}: close diverges at row {i} (data source: real 1d_price hive fixture)"
        );
    }
    // Version binding = the slice-returned (archive) version.
    let real_handle = real_env
        .env
        .registry
        .resolve("stock_1d_pq")
        .expect("stock_1d_pq registered");
    let real_version = real_env
        .env
        .archive
        .current_version(&real_handle)
        .fingerprint;
    assert_eq!(
        pool_rec.data_versions().get("stock_1d_pq"),
        Some(&real_version),
        "{ANCHOR}: pool-ref version binds the materialized archive version"
    );
    // The direct-read inline twin remains useful only as a retired-form
    // rejection probe; fresh FactorRun accepts canonical Pool refs only.
    let missing_nulls: Vec<serde_json::Value> = real_closes
        .iter()
        .map(|_| serde_json::Value::Null)
        .collect();
    let inline_real = serde_json::json!({
        "data_version": {
            "dataset": 1, "schema_major": 1, "schema_minor": 0,
            "fingerprint": "real-inline", "created_at": 0, "supersedes": null,
        },
        "inputs": [{
            "dataset": 1,
            "window_start": real_days[0] as u32,
            "window_end": *real_days.last().unwrap() as u32,
            "rows": real_days,
            "columns": [{ "name": "close", "values": real_closes, "missing": missing_nulls }],
            "version": null,
        }],
    })
    .to_string();
    let inline_err = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            inline_real,
        ],
        &registry,
        None,
        &mut audit,
        &task_id,
        research_ctx(&clock),
    )
    .unwrap_err();
    assert!(
        format!("{inline_err:?}").contains("data refs json invalid"),
        "err = {inline_err:?}"
    );

    // -----------------------------------------------------------------
    // RESTORED by the cr-064 as_of fix: the calendar is day-capped, not
    // publication-gated (a fresh lake republishes trade_cal today; a 2011
    // research as_of must still work — see panel.rs PanelSpec note), so the
    // frozen-clock boundary ruling runs against the REAL lake again.
    // Boundary anchor (pinned
    // on the REAL window, not fixture dates): the pool-ref slice ctx is
    // Research(Instant(clock.now())) and a day row is visible only once
    // its day has FULLY passed (admits_day substitutes the day's last
    // decidable instant) — "today" is NEVER visible at day granularity.
    // The clock sits midday ON the real window's last day (2011-01-07),
    // so the station slice returns the first three real days only.
    // -----------------------------------------------------------------
    let midday = FrozenClock::new(Timestamp::from_civil_utc(2011, 1, 7, 10, 0, 0, 0).unwrap());
    let mut midday_audit = alfars_audit::AuditEngine::new(
        &midday,
        alfars_audit::SignerHandle::new(),
        StorageHandle::new(1),
    );
    let pool_ref_boundary = serde_json::json!({
        "inputs": [{
            "pool": {
                "dataset": "stock_1d_pq",
                "instrument": "600731.SH",
                "window": ["2011-01-04", "2011-01-07"],
                "columns": ["close"],
            }
        }],
    })
    .to_string();
    let boundary = run_factor_run(
        &[
            fid_close.clone(),
            "x = close; x".into(),
            "CN".into(),
            pool_ref_boundary,
        ],
        &registry,
        Some(&mut real_env),
        &mut midday_audit,
        &task_id,
        research_ctx(&midday),
    )
    .expect("today-boundary run");
    let boundary_rec = record(&boundary);
    assert_eq!(
        boundary_rec.values().len(),
        3,
        "ruling 1(a): today (2011-01-07) is not visible at day granularity — only the three fully-past day rows are sliced"
    );
    let boundary_raw = reference
        .values()
        .take(2)
        .map(|row| {
            row.iter()
                .find(|(field, _)| field == "close")
                .map(|(_, value)| *value)
                .expect("close in the real reference")
        })
        .collect::<Vec<_>>();
    for (i, got) in boundary_rec.values().iter().enumerate() {
        let want = i
            .checked_sub(1)
            .map(|source| boundary_raw[source].to_bits());
        assert_eq!(
            got.map(f64::to_bits),
            want,
            "ruling 1(a): boundary row {i} diverges (data source: real 1d_price hive fixture)"
        );
    }
}

// ---------------------------------------------------------------------------
// cr-057beta §F journey (batch 5, real data): submit -> DataSync -> result
// ---------------------------------------------------------------------------

/// §F journey anchor (real-data cargo side — the pytest env has no
/// config-assembled data env, so the live journey is locked here): a
/// DataSync task over the REAL 1d_price hive fixture (copies of the 2011
/// lake, never synthesized) submits, syncs through the lab-held data env,
/// and `result()` surfaces the `sync:` artifact as `Report::Sync` — the
/// batch-4 leftover d1 ("task has no report artifact") is closed.
#[test]
#[ignore = "requires local parquet lake zip (ALFARS_TEST_LAKE_ZIP)"]
fn datasync_result_surfaces_sync_report() {
    const ANCHOR: &str = "datasync_result_surfaces_sync_report";
    // Hive fixture: REAL 2011 lake day files copied into `trade_date=…/`
    // partition dirs (the feed.rs batch-5 anchor pattern — real lake zip
    // extraction shared with the cr-057alpha batch-3 config anchor).
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/tmp/cr057beta_datasync_journey");
    let root = dir.join("fixture");
    std::fs::create_dir_all(&root).unwrap();
    let lake = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/tmp/cr057alpha_config_anchor/lake");
    assert!(
        lake.join("20110104.parquet").is_file(),
        "{ANCHOR}: real 2011 lake missing: {lake:?} (set ALFARS_TEST_LAKE_ZIP)"
    );
    for day in ["20110104", "20110105", "20110106", "20110107"] {
        let part = root.join(format!("trade_date={day}"));
        std::fs::create_dir_all(&part).unwrap();
        std::fs::copy(
            lake.join(format!("{day}.parquet")),
            part.join(format!("{day}.parquet")),
        )
        .unwrap();
    }
    let toml = format!(
        r##"
version = 1

[env]
scope = "research"

[[instrument.symbols]]
symbol = "600731.SH"
asset_class = "equity"

[[data.sources]]
name = "pq_1d"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{}" }}
rename = {{ code = "symbol", date = "trade_date", vol = "volume" }}

[[data.datasets]]
name = "stock_1d_pq"
source = "pq_1d"
frequency = "1d"
partition_keys = ["trade_date"]
"##,
        root.display()
    );
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("journey.toml");
    std::fs::write(&path, &toml).unwrap();
    let env = alfars_data::from_config(&path).unwrap_or_else(|e| {
        panic!(
            "{ANCHOR}: config boot failed: {e:?} (data source: real 1d_price parquet lake fixture)"
        )
    });

    let clock = FrozenClock::new(Timestamp::from_micros(1_000_000));
    let audit = alfars_audit::AuditEngine::new(
        &clock,
        alfars_audit::SignerHandle::new(),
        StorageHandle::new(1),
    );
    let mut lab = AlfarsLab::new(
        Box::new(clock),
        alfars_persistence::PersistenceStore::new(
            StorageHandle::new(1),
            "lab-datasync-journey".into(),
        ),
        audit,
    );
    // cr-061: the cutoff day must cover the data_range start (mutual
    // validation) — 2011-02-01 covers the 2011-01 window.
    lab.set_cutoff(Timestamp::from_civil_utc(2011, 2, 1, 0, 0, 0, 0).unwrap())
        .unwrap();
    lab.set_data_range(
        DateRange::new(
            alfars_core::time::Date::from_civil(2011, 1, 3).unwrap(),
            alfars_core::time::Date::from_civil(2011, 1, 31).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    lab.bind_data_env(env);

    let spec = super::scheduler::TaskSpec {
        id: TaskId::new("ds1"),
        kind: TaskKind::DataSync,
        inputs: vec![
            "stock_1d_pq".into(),
            "2011-01-04".into(),
            "2011-01-07".into(),
            "full".into(),
        ],
        outputs: vec!["sync-receipt".into()],
        retry: super::scheduler::RetryPolicy {
            error_class: super::scheduler::ErrorClass::NonRetryable,
            max_attempts: 0,
            backoff: alfars_core::time::Duration::from_micros(0),
        },
        depends_on: vec![],
    };
    let id = lab
        .submit(&super::scheduler::TaskGraph {
            tasks: vec![spec],
            edges: vec![],
            version: "v1".into(),
            concurrency_rules: vec![],
        })
        .unwrap();
    let stored = load_graph(&mut lab, &id).unwrap();
    assert_eq!(
        stored.nodes[0].state,
        super::scheduler::TaskState::Succeeded,
        "node error: {:?}",
        stored.nodes[0].error
    );
    let report = lab.result(&TaskId::new(id.as_str())).unwrap();
    let Report::Sync(receipt) = &report else {
        panic!("{ANCHOR}: expected Report::Sync, got {report:?}");
    };
    assert_eq!(receipt.dataset, "stock_1d_pq");
    assert!(!receipt.fingerprint.is_empty());
    assert_eq!(receipt.schema, "1.0");
}

// ---------------------------------------------------------------------------
// review F-1 (2026-08-12): real-data golden legs. The helpers mirror the
// feed.rs sync-anchor fixture family (real 2011 lake → hive-layout copies;
// cross-engine parquet-crate reference reads) — extracting a shared home
// is deferred (the feed anchors predate this reuse; one sentence in the
// report's debt notes).
// ---------------------------------------------------------------------------

const REAL_DAYS: [&str; 4] = ["20110104", "20110105", "20110106", "20110107"];
const REAL_SYMBOL: &str = "600731.SH";

fn real_anchor_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp/cr057beta_lab_anchor")
}

/// The REAL 2011 parquet lake (the extraction the feed/config anchors
/// perform, shared read-only; extracted here when absent). A missing
/// prerequisite panics naming the anchor + the data source (T-1/T-6).
fn real_lake(anchor: &str) -> std::path::PathBuf {
    let lake = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/tmp/cr057alpha_config_anchor/lake");
    if lake.join("20110104.parquet").is_file() {
        return lake;
    }
    std::fs::create_dir_all(&lake).unwrap();
    let zip = std::env::var("ALFARS_TEST_LAKE_ZIP")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from("data/daily_1d/2011.zip"));
    assert!(
        zip.is_file(),
        "{anchor}: real parquet lake zip missing: {zip:?} (set ALFARS_TEST_LAKE_ZIP)"
    );
    let status = std::process::Command::new("unzip")
        .args(["-q", "-o"])
        .arg(&zip)
        .arg("-d")
        .arg(&lake)
        .status()
        .unwrap();
    assert!(status.success(), "{anchor}: unzip failed for {zip:?}");
    lake
}

/// Hive-layout fixture root: REAL lake day files copied into
/// `trade_date=YYYYMMDD/` partition dirs (copies of real data, never
/// synthesized values — the feed-anchor fixture form).
fn real_hive_fixture(anchor: &str, tag: &str) -> std::path::PathBuf {
    let root = real_anchor_dir().join(tag);
    let lake = real_lake(anchor);
    for day in REAL_DAYS {
        let dir = root.join(format!("trade_date={day}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(
            lake.join(format!("{day}.parquet")),
            dir.join(format!("{day}.parquet")),
        )
        .unwrap();
    }
    root
}

/// The pq-only symbol-bound shape: one hive parquet source, one physical
/// dataset, one single-member composite (the composite declaration is what
/// puts the business fields into the derived contract — the config catalog
/// derivation, no second channel).
fn real_toml(pq_root: &std::path::Path) -> String {
    // cr-064 fix: the cr-060 panel calendar requirement (I-47) needs an
    // explicit [data].calendar_source over a real Tushare source — this
    // fixture predated it and failed on every branch since (the documented
    // "pre-existing" factor_run_pool_ref_sliced failure).
    let tushare_root = alfars_data::testkit::require_tushare_root("factor_run_pool_ref_sliced");
    let tushare_root = tushare_root
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    format!(
        r##"
version = 1

[env]
scope = "research"

[[instrument.symbols]]
symbol = "600731.SH"
asset_class = "equity"

[data]
calendar_source = "tushare_daily"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{tushare_root}" }}

[[data.sources]]
name = "pq_1d"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{}" }}
rename = {{ code = "symbol", date = "trade_date", vol = "volume", pre_close = "prev_close" }}

[[data.datasets]]
name = "stock_1d_pq"
source = "pq_1d"
frequency = "1d"
partition_keys = ["trade_date"]

[[data.composites]]
name = "stock_1d"
frequency = "1d"
rule_version = "v1"
fields = {{ close = "stock_1d_pq", open = "stock_1d_pq", high = "stock_1d_pq", low = "stock_1d_pq", prev_close = "stock_1d_pq", vwap = "stock_1d_pq", volume = "stock_1d_pq" }}
"##,
        pq_root.display()
    )
}

/// Boot through the real assembly path (`from_config`); a boot failure is a
/// hard fail with the anchor name (T-6).
fn boot_real(anchor: &str, tag: &str, toml: &str) -> AssembledDataEnv {
    let dir = real_anchor_dir();
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{tag}.toml"));
    std::fs::write(&path, toml).unwrap();
    alfars_data::from_config(&path).unwrap_or_else(|e| {
        panic!("{anchor}: config boot failed: {e:?} (data source: real 1d_price parquet lake hive fixture)")
    })
}

fn real_window() -> DateRange {
    DateRange::new(
        Date::from_civil(2011, 1, 4).unwrap(),
        Date::from_civil(2011, 1, 7).unwrap(),
    )
    .unwrap()
}

fn real_string_column(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<String>> {
    let idx = batch.schema().index_of(name).unwrap();
    let col = batch.column(idx);
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::StringArray>() {
        (0..a.len())
            .map(|i| (!a.is_null(i)).then(|| a.value(i).to_string()))
            .collect()
    } else if let Some(a) = col
        .as_any()
        .downcast_ref::<arrow::array::LargeStringArray>()
    {
        (0..a.len())
            .map(|i| (!a.is_null(i)).then(|| a.value(i).to_string()))
            .collect()
    } else {
        panic!("column {name} is not a string array")
    }
}

fn real_f64_column(
    batch: &arrow::record_batch::RecordBatch,
    name: &str,
    row: usize,
) -> Option<f64> {
    let idx = batch.schema().index_of(name).unwrap();
    let col = batch.column(idx);
    let a = col
        .as_any()
        .downcast_ref::<arrow::array::Float64Array>()
        .unwrap_or_else(|| panic!("column {name} is not Float64"));
    (!a.is_null(row)).then(|| a.value(row))
}

/// The cross-engine reference (parquet crate, no DataFusion — the feed
/// anchor's `pq_reference` form): the bound symbol's single row per fixture
/// day, `fields` pairing (canonical, physical file column); nulls absent.
fn pq_reference(
    anchor: &str,
    root: &std::path::Path,
    days: &[&str],
    symbol: &str,
    fields: &[(&str, &str)],
) -> BTreeMap<Date, Vec<(String, f64)>> {
    let mut out = BTreeMap::new();
    for day in days {
        let path = root.join(format!("trade_date={day}/{day}.parquet"));
        let file = std::fs::File::open(&path).unwrap_or_else(|e| {
            panic!("{anchor}: fixture day file unreadable {}: {e} (data source: real 1d_price lake copy)", path.display())
        });
        let builder =
            parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let reader = builder.build().unwrap();
        let mut found: Option<Vec<(String, f64)>> = None;
        for batch in reader {
            let batch = batch.unwrap();
            let codes = real_string_column(&batch, "code");
            for r in 0..batch.num_rows() {
                if codes[r].as_deref() == Some(symbol) {
                    assert!(
                        found.is_none(),
                        "{anchor}: duplicate {symbol} row in real day file {day}"
                    );
                    let mut values = Vec::new();
                    for (canonical, physical) in fields {
                        if let Some(v) = real_f64_column(&batch, physical, r) {
                            values.push(((*canonical).to_string(), v));
                        }
                    }
                    found = Some(values);
                }
            }
        }
        let values = found.unwrap_or_else(|| {
            panic!("{anchor}: {symbol} not in real day file {day} (data source: real 1d_price lake copy)")
        });
        let date = Date::from_civil(
            day[..4].parse().unwrap(),
            day[4..6].parse().unwrap(),
            day[6..8].parse().unwrap(),
        )
        .unwrap();
        out.insert(date, values);
    }
    out
}

/// The feed anchor's value-level assertion (T-1): the slice row axis is
/// exactly the reference's real trading days and every requested column is
/// bit-identical to the cross-engine direct read.
fn assert_slice_eq_reference(
    anchor: &str,
    source_desc: &str,
    slice: &ColumnSlice,
    reference: &BTreeMap<Date, Vec<(String, f64)>>,
) {
    let days: Vec<Date> = slice
        .rows
        .iter()
        .map(|t| Date::try_from(*t).unwrap())
        .collect();
    let expected: Vec<Date> = reference.keys().copied().collect();
    assert_eq!(
        days, expected,
        "{anchor}: slice row axis != real trading days ({source_desc})"
    );
    for (field, values) in &slice.columns {
        let missing = slice
            .missing
            .iter()
            .find(|(f, _)| f == field)
            .map(|(_, m)| m)
            .unwrap_or_else(|| panic!("{anchor}: no missing vector for {}", field.as_str()));
        for (i, day) in days.iter().enumerate() {
            let ref_row = &reference[day];
            match ref_row.iter().find(|(f, _)| f == field.as_str()) {
                Some((_, want)) => {
                    assert_eq!(
                        values[i].to_bits(),
                        want.to_bits(),
                        "{anchor}: {} diverges at {day:?} ({source_desc})",
                        field.as_str()
                    );
                    assert!(
                        missing[i].is_none(),
                        "{anchor}: unexpected missing for {} at {day:?}",
                        field.as_str()
                    );
                }
                None => {
                    assert!(
                        values[i].is_nan() && missing[i].is_some(),
                        "{anchor}: {} at {day:?} should be missing ({source_desc})",
                        field.as_str()
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires local Tushare lake"]
fn on_demand_chunking_equivalence_and_cap_rollback() {
    let window = DateRange::new(
        alfars_core::time::Date::from_civil(2024, 1, 2).unwrap(),
        alfars_core::time::Date::from_civil(2024, 1, 3).unwrap(),
    )
    .unwrap();
    let clock = FrozenClock::new(Timestamp::from_micros(1_000_000));
    let task_id = TaskId::new("t-chunk");

    // (a) chunked materialization must leave the exact same Pool rows as the
    // one-shot sync (incremental per-date replacement is order independent).
    let calendar_fixture =
        alfars_data::testkit::tushare_daily_two_symbols_three_days("on_demand_chunking");
    let (mut chunked, hc) = fixture_env();
    chunked.env.bound_calendar = Some(calendar_fixture.calendar.clone());
    let (mut full, hf) = fixture_env();
    full.env.bound_calendar = Some(calendar_fixture.calendar.clone());
    let mut audit = alfars_audit::AuditEngine::new(
        &clock,
        alfars_audit::SignerHandle::new(),
        StorageHandle::new(1),
    );
    materialize_on_demand_for_test(
        &mut chunked,
        &hc.solo,
        window,
        &mut audit,
        &task_id,
        None,
        1,
    )
    .expect("chunked on-demand materialization");
    sync_dataset(&mut full, "mem_solo", Some(window), SyncMode::Incremental)
        .expect("one-shot sync");
    assert_eq!(
        chunked.pool.column_rows(&hc.solo),
        full.pool.column_rows(&hf.solo),
        "chunking must preserve exact Pool values"
    );
    assert_eq!(
        hc.pulls_solo.load(Ordering::SeqCst),
        2,
        "a two-day window with chunk=1 issues two bounded syncs"
    );
    let version = chunked
        .env
        .archive
        .try_current_version(&hc.solo)
        .expect("chunked materialization publishes a final version");
    assert!(
        version.supersedes.is_some(),
        "the chunk chain is retained with a supersedes link"
    );

    // (b) a cap below the materialization charge fails closed with the Data
    // stage named, and leaves the dataset unmaterialized (not half-loaded).
    let (mut capped, h) = fixture_env();
    capped.env.bound_calendar = Some(calendar_fixture.calendar);
    let mut audit = alfars_audit::AuditEngine::new(
        &clock,
        alfars_audit::SignerHandle::new(),
        StorageHandle::new(1),
    );
    let err = materialize_on_demand_for_test(
        &mut capped,
        &h.solo,
        window,
        &mut audit,
        &task_id,
        Some(1),
        1,
    )
    .unwrap_err();
    assert!(
        matches!(err, LabError::ResourceLimit { .. }),
        "cap rejection is a ResourceLimit: {err:?}"
    );
    let text = format!("{err:?}");
    assert!(
        text.contains("on-demand Data materialization")
            && text.contains("max_task_allocation_bytes is 1"),
        "cap rejection names the Data stage and cap: {text}"
    );
    assert!(capped.env.archive.try_current_version(&h.solo).is_none());
    assert!(capped.pool.column_rows(&h.solo).is_empty());
}
