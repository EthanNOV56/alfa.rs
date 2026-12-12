//! Unified streaming and historical-replay `Feed` & `MarketFeed` surface (L1).
//!
//! Thin facade over [`replay`] and [`sync`].

mod replay;
mod sync;

pub use crate::schema::types::event_timestamp;
pub use replay::{Feed, MarketFeed, clean_rows_to_trade_events};

impl Feed {
    #[expect(
        clippy::todo,
        reason = "DEBT-038: placeholder explicit-fail until B5 Feed::subscription_states wiring lands"
    )]
    pub fn subscription_states(&self) -> Vec<crate::schema::types::SubscriptionState> {
        todo!(
            "DEBT-038: Feed::subscription_states not wired (only Active, no lifecycle updates); full wiring belongs to B5"
        )
    }

    #[expect(
        clippy::todo,
        reason = "DEBT-038: placeholder explicit-fail until B5 Feed::input_view G20 alignment wiring lands"
    )]
    pub fn input_view(
        &self,
        _at: alfars_core::time::Timestamp,
        _tolerance: Option<alfars_core::time::Duration>,
    ) -> crate::schema::types::InputView {
        todo!(
            "DEBT-038: Feed::input_view not wired (lagging always empty); full wiring belongs to B5"
        )
    }
}

#[cfg(test)]
use crate::feed::pool::Pool;
#[cfg(test)]
use crate::schema::gateway::Gateway;
#[cfg(test)]
use crate::schema::registry::DatasetRegistry;
#[cfg(test)]
use crate::schema::types::*;
#[cfg(test)]
use crate::storage::archive::Archive;
#[cfg(test)]
use alfars_core::time::{Date, DateRange, Timestamp, VisibilityCtx};
#[cfg(test)]
use chrono::Datelike;
#[cfg(test)]
use std::collections::BTreeMap;
#[cfg(test)]
use std::sync::Arc;

// ---------------------------------------------------------------------------
// tests (cr-057alpha I-43 anchor)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    fn sy() -> crate::schema::types::InstrumentId {
        crate::storage::sources::stable_instrument_id("600731.SH")
    }

    use super::*;
    use crate::schema::master::Master;
    use crate::schema::registry::CompositeDatasetDecl;
    use crate::schema::registry::CompositeField;
    use crate::storage::store::Store;
    use alfars_core::time::Frequency;

    fn d(day: u8) -> Date {
        Date::from_civil(2024, 1, day).unwrap()
    }

    fn d1_contract(fields: &[(&str, FieldDType, &str)]) -> DataContract {
        DataContract {
            fields: fields
                .iter()
                .map(|(n, dt, u)| FieldSpec {
                    name: FieldName::new(*n),
                    dtype: dt.clone(),
                    unit: (*u).to_string(),
                    range: None,
                })
                .collect(),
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

    fn descriptor(name: &str, contract: DataContract) -> DatasetDescriptor {
        DatasetDescriptor {
            name: name.to_string(),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract,
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            source: SourceId(1),
            storage: StorageHandle(1),
        }
    }

    fn composite_decl(pq: DatasetHandle, ch: DatasetHandle) -> CompositeDatasetDecl {
        CompositeDatasetDecl {
            name: "stock_1d".to_string(),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract: d1_contract(&[
                ("open", FieldDType::Price, "CNY"),
                ("close", FieldDType::Price, "CNY"),
                ("volume", FieldDType::Volume, "shares"),
                ("amount", FieldDType::Amount, "CNY"),
            ]),
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            fields: vec![
                CompositeField {
                    field: FieldName::new("open"),
                    from: pq,
                },
                CompositeField {
                    field: FieldName::new("close"),
                    from: pq,
                },
                CompositeField {
                    field: FieldName::new("volume"),
                    from: ch,
                },
                CompositeField {
                    field: FieldName::new("amount"),
                    from: ch,
                },
            ],
            rule_version: "v1".to_string(),
        }
    }

    fn member_batch(dataset: DatasetHandle, tag: f64) -> CleanBatch {
        CleanBatch {
            raw_version: DataVersion::new(dataset, "", Timestamp::from_micros(0)),
            rows: CleanRows::Numeric(vec![CleanRow {
                instrument: InstrumentId(1),
                fields: vec![(FieldName::new("close"), tag)],
                missing: None,
            }]),
            marks: vec![QualityMark {
                rule: "member".to_string(),
                disposition: Disposition::Pass,
                missing: None,
                source: SourceId(1),
                at: Timestamp::from_micros(100),
            }],
            verdict: Disposition::Pass,
        }
    }

    /// cr-057alpha I-43 anchor: stitch is idempotent on an unchanged member
    /// version combination, versions chain via supersedes + stitch lineage
    /// steps when a member re-versions, the row axis is the union with
    /// field-level missing (never a secondary-member fill), and
    /// unregistered/non-composite handles are explicit Errs.
    #[test]
    fn stitch_composite_idempotent_versioned() {
        // Fingerprint-enabled store: member re-versioning must yield
        // distinct version fingerprints (the placeholder fingerprint would
        // collapse the idempotency/staleness comparisons).
        let store = Store::with_fingerprint_enabled(true);
        let mut reg = DatasetRegistry::new();
        let pq = reg
            .register(descriptor(
                "stock_1d_pq",
                d1_contract(&[
                    ("open", FieldDType::Price, "CNY"),
                    ("close", FieldDType::Price, "CNY"),
                ]),
            ))
            .unwrap();
        let ch = reg
            .register(descriptor(
                "stock_1d_ch",
                d1_contract(&[
                    ("volume", FieldDType::Volume, "shares"),
                    ("amount", FieldDType::Amount, "CNY"),
                ]),
            ))
            .unwrap();
        let composite = reg.register_composite(composite_decl(pq, ch)).unwrap();
        let gateway = Gateway::new();
        let mut feed = Feed::new(&reg, &gateway).with_archive(Archive::new(&store));
        let archive = feed.archive_arc().unwrap();
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        // Member rows: pq covers 01-02/01-03, ch covers 01-03/01-04 → the
        // union axis is 01-02..01-04 with per-field missing on the gaps.
        pool.insert_row(
            pq,
            d(2),
            sy(),
            vec![
                (FieldName::new("open"), 1.0),
                (FieldName::new("close"), 2.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            pq,
            d(3),
            sy(),
            vec![
                (FieldName::new("open"), 3.0),
                (FieldName::new("close"), 4.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            ch,
            d(3),
            sy(),
            vec![
                (FieldName::new("volume"), 100.0),
                (FieldName::new("amount"), 1000.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            ch,
            d(4),
            sy(),
            vec![
                (FieldName::new("volume"), 200.0),
                (FieldName::new("amount"), 2000.0),
            ],
            vec![],
        )
        .unwrap();
        // Member versions (stitch inputs).
        archive.append(member_batch(pq, 1.0)).unwrap();
        archive.append(member_batch(ch, 2.0)).unwrap();

        // First stitch: a version is published, one stitch lineage step per
        // member, and the stitched rows are in the Pool.
        let r1 = feed.stitch_composite(&pool, &composite, None).unwrap();
        assert_eq!(r1.version.dataset, composite);
        let lineage = archive.lineage(&r1.version).unwrap();
        assert_eq!(lineage.steps.len(), 2);
        assert!(lineage.steps.iter().all(|s| s.stage == "stitch"));
        let rows = pool.column_rows(&composite).unwrap();
        assert_eq!(rows.len(), 3);
        let (day2, _inst, fields2, missing2) = &rows[0];
        assert_eq!(*day2, d(2));
        assert_eq!(fields2.len(), 2); // open/close only
        assert_eq!(missing2.len(), 2); // volume/amount: authoritative member absent
        assert!(missing2.iter().all(|(_, r)| *r == MissingReason::Missing));
        let (_, _inst, fields4, missing4) = &rows[2];
        assert_eq!(fields4.len(), 2); // volume/amount only
        assert_eq!(missing4.len(), 2); // open/close missing

        // Idempotent: the same member version combination returns the
        // existing version and mints no new one.
        let r2 = feed.stitch_composite(&pool, &composite, None).unwrap();
        assert_eq!(r2.version.fingerprint, r1.version.fingerprint);
        assert_eq!(archive.current_version(&composite).unwrap(), r1.version);

        // Reload (acceptance F-4): the version exists but the Pool holds no
        // composite rows (process-restart semantics) — re-running stitch
        // reloads the rows and returns the same version, minting nothing.
        pool.clear_rows(&composite).unwrap();
        assert!(pool.column_rows(&composite).unwrap().is_empty());
        let r3 = feed.stitch_composite(&pool, &composite, None).unwrap();
        assert_eq!(r3.version.fingerprint, r1.version.fingerprint);
        assert_eq!(archive.current_version(&composite).unwrap(), r1.version);
        assert_eq!(pool.column_rows(&composite).unwrap().len(), 3);

        // A member re-versions → re-materialization mints a new version
        // that supersedes the old one, with the new member version as a
        // lineage input.
        archive.append(member_batch(ch, 3.0)).unwrap();
        let r3 = feed.stitch_composite(&pool, &composite, None).unwrap();
        assert_ne!(r3.version.fingerprint, r1.version.fingerprint);
        assert_eq!(
            r3.version
                .supersedes
                .as_ref()
                .map(|v| v.fingerprint.as_str()),
            Some(r1.version.fingerprint.as_str())
        );
        let inputs: Vec<DataVersion> = archive
            .lineage(&r3.version)
            .unwrap()
            .steps
            .iter()
            .filter_map(|s| s.input.clone())
            .collect();
        assert_eq!(inputs.len(), 2);
        assert!(inputs.iter().any(|v| v.dataset == ch
            && v.fingerprint == archive.current_version(&ch).unwrap().fingerprint));

        // Unregistered handle = UnknownReference; a registered but physical
        // (non-composite) handle = explicit Err.
        assert!(matches!(
            feed.stitch_composite(&pool, &DatasetHandle(999), None),
            Err(DataError::UnknownReference { .. })
        ));
        assert!(matches!(
            feed.stitch_composite(&pool, &pq, None),
            Err(DataError::Internal { .. })
        ));
    }

    /// Shared stitch fixture (T-2/T-4 anchors): fingerprint-enabled store,
    /// both members registered, the composite declared, the feed owning the
    /// archive. Master/adjustment/pool are built at the call site (borrow
    /// chain). The Store handle is returned so the append-failure anchor
    /// can drive the test-only put hook (its Arc reaches the Archive's
    /// internal clone).
    fn stitch_setup() -> (
        Store,
        DatasetRegistry,
        DatasetHandle,
        DatasetHandle,
        DatasetHandle,
        Feed,
        Arc<Archive>,
    ) {
        let store = Store::with_fingerprint_enabled(true);
        let mut reg = DatasetRegistry::new();
        let pq = reg
            .register(descriptor(
                "stock_1d_pq",
                d1_contract(&[
                    ("open", FieldDType::Price, "CNY"),
                    ("close", FieldDType::Price, "CNY"),
                ]),
            ))
            .unwrap();
        let ch = reg
            .register(descriptor(
                "stock_1d_ch",
                d1_contract(&[
                    ("volume", FieldDType::Volume, "shares"),
                    ("amount", FieldDType::Amount, "CNY"),
                ]),
            ))
            .unwrap();
        let composite = reg.register_composite(composite_decl(pq, ch)).unwrap();
        let feed = Feed::new(&reg, &Gateway::new()).with_archive(Archive::new(&store));
        let archive = feed.archive_arc().unwrap();
        (store, reg, pq, ch, composite, feed, archive)
    }

    /// cr-057alpha I-43 anchor (acceptance re-review T-2): a member without
    /// a materialized version makes stitch an explicit `Unmaterialized` Err
    /// BEFORE any mutation — no Pool rows loaded, no version published.
    #[test]
    fn stitch_composite_unmaterialized_member_fail_closed() {
        let (_store, reg, pq, ch, composite, mut feed, archive) = stitch_setup();
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        // Both members carry Pool rows, but only pq has an archive version —
        // ch was never materialized.
        pool.insert_row(
            pq,
            d(2),
            sy(),
            vec![
                (FieldName::new("open"), 1.0),
                (FieldName::new("close"), 2.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            ch,
            d(3),
            sy(),
            vec![
                (FieldName::new("volume"), 100.0),
                (FieldName::new("amount"), 1000.0),
            ],
            vec![],
        )
        .unwrap();
        archive.append(member_batch(pq, 1.0)).unwrap();
        let err = feed.stitch_composite(&pool, &composite, None).unwrap_err();
        assert!(matches!(err, DataError::Unmaterialized { .. }));
        assert!(
            pool.column_rows(&composite).unwrap().is_empty(),
            "the member-version read fails before any Pool mutation"
        );
        assert!(
            archive.try_current_version(&composite).is_none(),
            "no composite version published"
        );
    }

    /// cr-057alpha I-43 anchor (T-2): the stitch window filter — member
    /// rows outside the window never enter the stitched axis (the real-data
    /// golden's window happens to contain every member row, so only this
    /// constructed case exercises the filter branch).
    #[test]
    fn stitch_composite_window_filter_excludes_out_of_window_rows() {
        let (_store, reg, pq, ch, composite, mut feed, archive) = stitch_setup();
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        // pq: d(2) in-window + d(10) out; ch: d(3) in-window + d(11) out.
        pool.insert_row(
            pq,
            d(2),
            sy(),
            vec![
                (FieldName::new("open"), 1.0),
                (FieldName::new("close"), 2.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            pq,
            d(10),
            sy(),
            vec![
                (FieldName::new("open"), 10.0),
                (FieldName::new("close"), 20.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            ch,
            d(3),
            sy(),
            vec![
                (FieldName::new("volume"), 100.0),
                (FieldName::new("amount"), 1000.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            ch,
            d(11),
            sy(),
            vec![
                (FieldName::new("volume"), 1100.0),
                (FieldName::new("amount"), 11000.0),
            ],
            vec![],
        )
        .unwrap();
        archive.append(member_batch(pq, 1.0)).unwrap();
        archive.append(member_batch(ch, 2.0)).unwrap();
        let win = DateRange::new(d(1), d(5)).unwrap();
        feed.stitch_composite(&pool, &composite, Some(win)).unwrap();
        let dates: Vec<Date> = pool
            .column_rows(&composite)
            .unwrap()
            .iter()
            .map(|(dt, _, _, _)| *dt)
            .collect();
        assert_eq!(
            dates,
            vec![d(2), d(3)],
            "out-of-window member rows must never enter the stitched axis"
        );
    }

    /// cr-057alpha I-43 anchor (T-2): an `append_derived` failure rolls the
    /// Pool load back to the prior rows and publishes nothing — no "version
    /// published but Pool empty/half-loaded" state. Failure injection: the
    /// Store's #[cfg(test)] put hook — the in-memory put never fails on its
    /// own, and the hook sits on its real failure surface (fallible write
    /// preceding any index mutation).
    #[test]
    fn stitch_composite_append_failure_rolls_back_pool() {
        let (store, reg, pq, ch, composite, mut feed, archive) = stitch_setup();
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        pool.insert_row(
            pq,
            d(2),
            sy(),
            vec![
                (FieldName::new("open"), 1.0),
                (FieldName::new("close"), 2.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            pq,
            d(3),
            sy(),
            vec![
                (FieldName::new("open"), 3.0),
                (FieldName::new("close"), 4.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            ch,
            d(3),
            sy(),
            vec![
                (FieldName::new("volume"), 100.0),
                (FieldName::new("amount"), 1000.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            ch,
            d(4),
            sy(),
            vec![
                (FieldName::new("volume"), 200.0),
                (FieldName::new("amount"), 2000.0),
            ],
            vec![],
        )
        .unwrap();
        archive.append(member_batch(pq, 1.0)).unwrap();
        archive.append(member_batch(ch, 2.0)).unwrap();
        let v1 = feed
            .stitch_composite(&pool, &composite, None)
            .unwrap()
            .version;
        let prior = pool.column_rows(&composite).unwrap();
        assert_eq!(prior.len(), 3);
        // A member re-version forces re-materialization (new fingerprint);
        // the injected put failure then breaks the publish mid-stitch.
        archive.append(member_batch(ch, 3.0)).unwrap();
        store.set_fail_puts(true);
        let err = feed.stitch_composite(&pool, &composite, None).unwrap_err();
        store.set_fail_puts(false);
        assert!(matches!(err, DataError::Storage { .. }));
        assert_eq!(
            archive.try_current_version(&composite),
            Some(v1.clone()),
            "a failed publish leaves the version chain untouched"
        );
        assert_eq!(
            pool.column_rows(&composite).unwrap(),
            prior,
            "the Pool load is rolled back to the prior rows"
        );
        // Recovery: with the hook cleared, re-materialization succeeds and
        // mints the superseding version.
        let v2 = feed
            .stitch_composite(&pool, &composite, None)
            .unwrap()
            .version;
        assert_ne!(v2.fingerprint, v1.fingerprint);
    }

    /// cr-057alpha §1.8 anchor (T-4): the declarative fingerprint covers
    /// rule_version — an identical member version combination with a
    /// changed rule_version mints a DIFFERENT version, no content change
    /// required. (The registry has no decl-update verb, so the anchor
    /// registers a second composite over the SAME members with only
    /// rule_version changed — the closest constructible form of the §1.8
    /// semantics. Both composites register up front: Feed clones the
    /// registry at construction.)
    #[test]
    fn stitch_composite_rule_version_changes_fingerprint() {
        let store = Store::with_fingerprint_enabled(true);
        let mut reg = DatasetRegistry::new();
        let pq = reg
            .register(descriptor(
                "stock_1d_pq",
                d1_contract(&[
                    ("open", FieldDType::Price, "CNY"),
                    ("close", FieldDType::Price, "CNY"),
                ]),
            ))
            .unwrap();
        let ch = reg
            .register(descriptor(
                "stock_1d_ch",
                d1_contract(&[
                    ("volume", FieldDType::Volume, "shares"),
                    ("amount", FieldDType::Amount, "CNY"),
                ]),
            ))
            .unwrap();
        let composite = reg.register_composite(composite_decl(pq, ch)).unwrap();
        // Same members — only rule_version changes.
        let mut decl_v2 = composite_decl(pq, ch);
        decl_v2.name = "stock_1d_v2".to_string();
        decl_v2.rule_version = "v2".to_string();
        let composite_v2 = reg.register_composite(decl_v2).unwrap();
        let mut feed = Feed::new(&reg, &Gateway::new()).with_archive(Archive::new(&store));
        let archive = feed.archive_arc().unwrap();
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        pool.insert_row(
            pq,
            d(2),
            sy(),
            vec![
                (FieldName::new("open"), 1.0),
                (FieldName::new("close"), 2.0),
            ],
            vec![],
        )
        .unwrap();
        pool.insert_row(
            ch,
            d(3),
            sy(),
            vec![
                (FieldName::new("volume"), 100.0),
                (FieldName::new("amount"), 1000.0),
            ],
            vec![],
        )
        .unwrap();
        archive.append(member_batch(pq, 1.0)).unwrap();
        archive.append(member_batch(ch, 2.0)).unwrap();
        let r1 = feed.stitch_composite(&pool, &composite, None).unwrap();
        let r2 = feed.stitch_composite(&pool, &composite_v2, None).unwrap();
        assert_ne!(
            r2.version.fingerprint, r1.version.fingerprint,
            "rule_version enters the declarative fingerprint (§1.8)"
        );
    }

    // ---------------------------------------------------------------------
    // cr-057beta batch 5: real-data golden anchors for the sync row-face
    // pipeline. T-6 hard-fail discipline: a missing prerequisite panics with
    // the anchor name + the data source — no skip form, no synthetic data.
    // Sources: the REAL 2011 1d_price parquet lake (day files copied into
    // hive-layout fixture roots, never synthesized — the cr-057alpha batch-5
    // fixture form) and the real ClickHouse `stock_1d` table (.env
    // credentials). Every read is window-bounded (OOM discipline: stock_1d
    // is a 13.8M-row table — never full-table).
    // ---------------------------------------------------------------------

    use crate::storage::config::{AssembledDataEnv, from_config};
    use crate::storage::sources::{ClickHouseBatchSource, ParquetFileSource};
    use alfars_core::time::ProdCtx;
    use arrow::array::Array;

    /// The anchor window: four real trading days present in BOTH the 2011
    /// lake files and the CH stock_1d rows of the bound symbol (verified
    /// against the real sources).
    const ANCHOR_DAYS: [&str; 4] = ["20110104", "20110105", "20110106", "20110107"];
    const ANCHOR_SYMBOL: &str = "600731.SH";

    fn anchor_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp/cr057beta_feed_anchor")
    }

    /// The 2011 parquet lake archive (configured via `ALFARS_TEST_LAKE_ZIP`).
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
    /// synthesized values — the cr-057alpha batch-5 fixture form). Always
    /// refreshed from the lake: tampering anchors mutate the copies in
    /// place, so a cached fixture could carry a previous run's tamper.
    fn hive_fixture(anchor: &str, tag: &str) -> std::path::PathBuf {
        let root = anchor_dir().join(tag);
        let lake = real_lake(anchor);
        for day in ANCHOR_DAYS {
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

    /// The spec §C finalized-sample shape (both real sources, both datasets
    /// symbol-bound, the composite declared) with the parquet root pointed
    /// at the hive fixture; CH connection params come from `.env` (the
    /// sample's pinned host is a documentation value — credentials and the
    /// reachable endpoint are `.env`-only, I-14).
    fn toml_standard(pq_root: &std::path::Path) -> String {
        format!(
            r##"
version = 1

[env]
scope = "research"

[[instrument.symbols]]
symbol = "600731.SH"
asset_class = "equity"

[[data.sources]]
name = "ch_main"
kind = "clickhouse"
transport = "BatchPull"
params = {{ table = "stock_1d" }}
rename = {{ code = "symbol", date = "trade_date", vol = "volume" }}

[[data.sources]]
name = "pq_1d"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{}" }}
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
            pq_root.display()
        )
    }

    /// Partition-only shape (§D single-sided branch): the pq rename carries
    /// NO `date -> trade_date` entry, so the file's `date` column is never
    /// scanned (contract projection) and rows carry only the partition-
    /// injected `trade_date` Integer.
    fn toml_pq_partition_only(pq_root: &std::path::Path) -> String {
        format!(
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
rename = {{ code = "symbol", vol = "volume", pre_close = "prev_close" }}

[[data.datasets]]
name = "stock_1d_pq"
source = "pq_1d"
frequency = "1d"
partition_keys = ["trade_date"]
"##,
            pq_root.display()
        )
    }

    /// Boot a config fixture through the real assembly path (from_config);
    /// a boot failure is a hard fail with the anchor name (T-6).
    fn boot_anchor(anchor: &str, tag: &str, toml: &str) -> AssembledDataEnv {
        let dir = anchor_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{tag}.toml"));
        std::fs::write(&path, toml).unwrap();
        from_config(&path).unwrap_or_else(|e| {
            panic!("{anchor}: config boot failed: {e:?} (data sources: real ClickHouse stock_1d via .env + real 1d_price parquet lake fixture)")
        })
    }

    fn anchor_window(start: &str, end: &str) -> DateRange {
        let parse = |s: &str| {
            let mut it = s.split('-');
            Date::from_civil(
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
            )
            .unwrap()
        };
        DateRange::new(parse(start), parse(end)).unwrap()
    }

    fn anchor_env_pool(env: &AssembledDataEnv) -> Pool {
        let master = Master::new(&env.archive, &env.registry);
        env.pool(&master)
    }

    fn anchor_handle(
        env: &AssembledDataEnv,
        source: &str,
        dataset: &str,
    ) -> (SourceId, DatasetHandle) {
        let source = env
            .sources
            .iter()
            .find(|(n, _)| n == source)
            .unwrap_or_else(|| panic!("source {source} not assembled"))
            .1;
        let dataset = env
            .datasets
            .iter()
            .find(|(n, _)| n == dataset)
            .unwrap_or_else(|| panic!("dataset {dataset} not assembled"))
            .1;
        (source, dataset)
    }

    /// yyyymmdd of a Pool row key (the pipeline's own encoding — anchors
    /// compare it against independently-derived references).
    fn yyyymmdd_of(date: Date) -> i64 {
        let n = chrono::NaiveDate::try_from(date).unwrap();
        n.year() as i64 * 10000 + n.month() as i64 * 100 + n.day() as i64
    }

    fn map_entry(source: &str, field: &str, dtype: FieldDType) -> SchemaMapEntry {
        SchemaMapEntry {
            source_column: source.to_string(),
            field: FieldName::new(field),
            dtype,
            unit_from: None,
            tz_from: None,
        }
    }

    /// The CH-side direct read: a bounded, symbol-filtered SELECT through a
    /// fresh source instance (same crate, independent of the sync path —
    /// the CR's "source-side direct read" reference).
    #[derive(Debug, clickhouse::Row, serde::Deserialize)]
    struct ChDirectRow {
        date: u16,
        vol: i64,
        amount: f64,
        adj_factor: f64,
        pe: f64,
        pb: f64,
    }

    fn ch_direct(anchor: &str, symbol: &str, start: &str, end: &str) -> Vec<ChDirectRow> {
        let db = std::env::var("CLICKHOUSE_DATABASE").unwrap_or_else(|_| "default".to_string());
        let mut src = ClickHouseBatchSource::new(SourceId(90), "stock_1d").unwrap_or_else(|e| {
            panic!("{anchor}: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)")
        });
        src.query_rows(&format!(
            "SELECT date, vol, amount, adj_factor, pe, pb FROM {db}.stock_1d \
             WHERE code = '{symbol}' AND date >= '{start}' AND date <= '{end}' ORDER BY date"
        ))
        .unwrap_or_else(|e| {
            panic!("{anchor}: clickhouse direct read failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)")
        })
    }

    /// The CH reference as date -> canonical field values (vol -> volume).
    fn ch_reference(
        anchor: &str,
        symbol: &str,
        start: &str,
        end: &str,
    ) -> BTreeMap<Date, Vec<(String, f64)>> {
        let rows = ch_direct(anchor, symbol, start, end);
        assert!(
            !rows.is_empty(),
            "{anchor}: real CH stock_1d has no {symbol} rows in {start}..{end}"
        );
        let mut out = BTreeMap::new();
        for row in rows {
            let date = Date::from_days(u32::from(row.date));
            let values = vec![
                ("volume".to_string(), row.vol as f64),
                ("amount".to_string(), row.amount),
                ("adj_factor".to_string(), row.adj_factor),
                ("pe".to_string(), row.pe),
                ("pb".to_string(), row.pb),
            ];
            assert!(
                out.insert(date, values).is_none(),
                "{anchor}: duplicate CH row for {symbol} at {date:?} (one row/day premise)"
            );
        }
        out
    }

    fn string_column(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<String>> {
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

    fn f64_column(batch: &arrow::record_batch::RecordBatch, name: &str, row: usize) -> Option<f64> {
        let idx = batch.schema().index_of(name).unwrap();
        let col = batch.column(idx);
        let a = col
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap_or_else(|| panic!("column {name} is not Float64"));
        (!a.is_null(row)).then(|| a.value(row))
    }

    /// The parquet-side reference: cross-engine direct read (parquet crate,
    /// no DataFusion — the sources.rs `reference_days` pattern) of the
    /// fixture day files, the bound symbol's single row per day. `fields`
    /// pairs (canonical, physical file column); nulls stay absent.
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
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .unwrap();
            let reader = builder.build().unwrap();
            let mut found: Option<Vec<(String, f64)>> = None;
            for batch in reader {
                let batch = batch.unwrap();
                let codes = string_column(&batch, "code");
                for r in 0..batch.num_rows() {
                    if codes[r].as_deref() == Some(symbol) {
                        assert!(
                            found.is_none(),
                            "{anchor}: duplicate {symbol} row in real day file {day}"
                        );
                        let mut values = Vec::new();
                        for (canonical, physical) in fields {
                            if let Some(v) = f64_column(&batch, physical, r) {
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

    /// Shared value-level assertion (T-1): the slice row axis is exactly the
    /// reference's real trading days and every requested column is
    /// bit-identical to the source-side direct read (a NaN only where the
    /// source value is absent, mirrored by a missing reason).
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

    /// Rewrite one FIXTURE COPY day file (never the lake), applying `mutate`
    /// to every record batch — the sanctioned correction/mismatch injection
    /// form (the dedup anchor's tamper branch, §D).
    fn rewrite_fixture_file(
        anchor: &str,
        src: &std::path::Path,
        dst: &std::path::Path,
        mutate: impl Fn(&arrow::record_batch::RecordBatch) -> arrow::record_batch::RecordBatch,
    ) {
        let file = std::fs::File::open(src)
            .unwrap_or_else(|e| panic!("{anchor}: fixture file unreadable {}: {e}", src.display()));
        let builder =
            parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let schema = builder.schema().clone();
        let reader = builder.build().unwrap();
        // Buffer before writing: src == dst for the in-place tamper, and the
        // reader is lazy — creating the writer first would truncate the file
        // under the pending reads.
        let batches: Vec<arrow::record_batch::RecordBatch> =
            reader.map(|b| mutate(&b.unwrap())).collect();
        let out = std::fs::File::create(dst).unwrap();
        let mut writer = parquet::arrow::ArrowWriter::try_new(out, schema, None).unwrap();
        for batch in batches {
            writer.write(&batch).unwrap();
        }
        writer.close().unwrap();
    }

    /// cr-057beta §A anchor (batch 5, T-1): after sync, `Pool::slice` is
    /// value-level EQUAL to the source-side direct read — comparison key =
    /// `trade_date` (single-symbol filtered, one row/day), row axis = the
    /// real trading days of the window, on BOTH real sources (the parquet
    /// 1d_price hive fixture and the real CH stock_1d rows under the same
    /// symbol filter). The published version is `Archive::current_version`,
    /// and the slice binds exactly it (review-3 N-9 reroute).
    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn sync_loads_pool_and_publishes_version() {
        const ANCHOR: &str = "sync_loads_pool_and_publishes_version";
        let root = hive_fixture(ANCHOR, "golden");
        let mut env = boot_anchor(ANCHOR, "golden", &toml_standard(&root));
        let pool = anchor_env_pool(&env);
        let window = anchor_window("2011-01-04", "2011-01-07");
        let ctx = VisibilityCtx::Prod(ProdCtx);

        // Parquet side: sync, then slice vs the cross-engine direct read.
        let (pq_src, pq) = anchor_handle(&env, "pq_1d", "stock_1d_pq");
        let receipt = env
            .feed
            .sync(&pool, &pq_src, &pq, SyncMode::FullBaseline, Some(window))
            .unwrap_or_else(|e| {
                panic!("{ANCHOR}: pq sync failed: {e:?} (data source: real 1d_price hive fixture)")
            });
        let pq_fields: Vec<FieldName> = [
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
        let slice = pool.slice(&ctx, &pq, sy(), window, &pq_fields).unwrap();
        let reference = pq_reference(
            ANCHOR,
            &root,
            &ANCHOR_DAYS,
            ANCHOR_SYMBOL,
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
        let version = env.archive.current_version(&pq).unwrap();
        assert_eq!(
            receipt.receipt.version, version,
            "{ANCHOR}: receipt version"
        );
        assert_eq!(
            slice.version, version,
            "{ANCHOR}: slice version binds Archive::current_version"
        );
        assert_ne!(
            version.fingerprint, "placeholder",
            "{ANCHOR}: fingerprinting is enabled"
        );

        // CH side: sync, then slice vs the real stock_1d direct read.
        let (ch_src, ch) = anchor_handle(&env, "ch_main", "stock_1d_ch");
        let receipt = env
            .feed
            .sync(&pool, &ch_src, &ch, SyncMode::FullBaseline, Some(window))
            .unwrap_or_else(|e| {
                panic!("{ANCHOR}: ch sync failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)")
            });
        let ch_fields: Vec<FieldName> = ["volume", "amount", "adj_factor", "pe", "pb"]
            .into_iter()
            .map(FieldName::new)
            .collect();
        let slice = pool.slice(&ctx, &ch, sy(), window, &ch_fields).unwrap();
        let reference = ch_reference(ANCHOR, ANCHOR_SYMBOL, "2011-01-04", "2011-01-07");
        assert_slice_eq_reference(ANCHOR, "real ClickHouse stock_1d", &slice, &reference);
        let version = env.archive.current_version(&ch).unwrap();
        assert_eq!(
            receipt.receipt.version, version,
            "{ANCHOR}: receipt version"
        );
        assert_eq!(
            slice.version, version,
            "{ANCHOR}: slice version binds Archive::current_version"
        );
    }

    /// cr-057beta §C anchor (batch 5): the CH `Date` column arrives as
    /// `TypedValue::Day` (dtype fidelity) and the Day→Count(yyyymmdd)
    /// normalization is digit-exact against an independent (chrono-derived)
    /// reference — including the window boundary days.
    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn sync_trade_date_day_to_count_lossless() {
        const ANCHOR: &str = "sync_trade_date_day_to_count_lossless";
        let root = hive_fixture(ANCHOR, "daycount");
        let mut env = boot_anchor(ANCHOR, "daycount", &toml_standard(&root));
        let pool = anchor_env_pool(&env);
        let window = anchor_window("2011-01-04", "2011-01-07");
        let (ch_src, ch) = anchor_handle(&env, "ch_main", "stock_1d_ch");
        env.feed
            .sync(&pool, &ch_src, &ch, SyncMode::FullBaseline, Some(window))
            .unwrap_or_else(|e| {
                panic!("{ANCHOR}: ch sync failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)")
            });

        // Independent reference: chrono date arithmetic over the raw CH
        // `Date` (u16 days since epoch) from the direct read.
        let direct = ch_direct(ANCHOR, ANCHOR_SYMBOL, "2011-01-04", "2011-01-07");
        assert!(!direct.is_empty(), "{ANCHOR}: empty real CH window");
        let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
        let expected: Vec<String> = direct
            .iter()
            .map(|row| {
                (epoch + chrono::Duration::days(i64::from(row.date)))
                    .format("%Y%m%d")
                    .to_string()
            })
            .collect();

        let mut keys: Vec<i64> = pool
            .column_rows(&ch)
            .unwrap()
            .iter()
            .map(|(date, _, _, _)| yyyymmdd_of(*date))
            .collect();
        keys.sort_unstable();
        let got: Vec<String> = keys.iter().map(|k| format!("{k:08}")).collect();
        assert_eq!(
            got, expected,
            "{ANCHOR}: Day→Count(yyyymmdd) normalization is digit-exact"
        );
        // Window boundary days are present and exact (no off-by-one at the
        // window edges).
        assert_eq!(got.first().map(String::as_str), Some("20110104"));
        assert_eq!(got.last().map(String::as_str), Some("20110107"));
    }

    /// cr-057beta §D anchor (batch 5, T-4): the same-name double-value dedup
    /// is fail-closed — (1) file column == partition value dedups and loads;
    /// (2) a tampered fixture COPY (file `date` rewritten to disagree with
    /// the partition dir) is a DataError, no silent side-picking; (3) the
    /// single-sided source-column form (CH `Day` — no partition injection)
    /// goes through §C normalization without triggering dedup; (4) the
    /// single-sided partition-only form (no `date` rename — the file column
    /// is never scanned) passes as the injected Integer.
    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn sync_hive_trade_date_dedup_fail_closed() {
        const ANCHOR: &str = "sync_hive_trade_date_dedup_fail_closed";
        let day1 = anchor_window("2011-01-04", "2011-01-04");

        // (1) file column == partition value: dedup passes, rows load.
        let root = hive_fixture(ANCHOR, "dedup");
        let mut env = boot_anchor(ANCHOR, "dedup", &toml_standard(&root));
        let pool = anchor_env_pool(&env);
        let (pq_src, pq) = anchor_handle(&env, "pq_1d", "stock_1d_pq");
        env.feed
            .sync(&pool, &pq_src, &pq, SyncMode::FullBaseline, Some(day1))
            .unwrap_or_else(|e| panic!("{ANCHOR}: (1) equal-values dedup must pass: {e:?}"));
        let rows = pool.column_rows(&pq).unwrap();
        // cr-064: supply scope — one row for the declared supply symbol.
        assert_eq!(rows.len(), 1, "{ANCHOR}: (1) one row for the supply symbol");
        assert_eq!(yyyymmdd_of(rows[0].0), 20110104);
        assert!(
            env.archive.try_current_version(&pq).is_some(),
            "{ANCHOR}: (1) version published"
        );

        // (3) single-sided source column (CH Day -> §C Day→Count, no dedup).
        let (ch_src, ch) = anchor_handle(&env, "ch_main", "stock_1d_ch");
        env.feed
            .sync(&pool, &ch_src, &ch, SyncMode::FullBaseline, Some(day1))
            .unwrap_or_else(|e| {
                panic!("{ANCHOR}: (3) single-sided Day normalization must pass: {e:?} (data source: real ClickHouse stock_1d)")
            });
        let rows = pool.column_rows(&ch).unwrap();
        // cr-064: supply scope — one row for the declared supply symbol.
        assert_eq!(rows.len(), 1, "{ANCHOR}: (3) one row for the supply symbol");
        assert_eq!(yyyymmdd_of(rows[0].0), 20110104);

        // (2) tampered fixture copy: file `date` rewritten to 20110105 while
        // the partition dir stays trade_date=20110104 — a value-level
        // disagreement, never silently resolved.
        let tampered = hive_fixture(ANCHOR, "dedup_tampered");
        rewrite_fixture_file(
            ANCHOR,
            &tampered.join("trade_date=20110104/20110104.parquet"),
            &tampered.join("trade_date=20110104/20110104.parquet"),
            |batch| {
                let schema = batch.schema();
                let idx = schema.index_of("date").unwrap();
                let mut cols: Vec<arrow::array::ArrayRef> = batch.columns().to_vec();
                cols[idx] =
                    std::sync::Arc::new(arrow::array::StringArray::from(vec![
                        "20110105";
                        batch.num_rows()
                    ]));
                arrow::record_batch::RecordBatch::try_new(schema, cols).unwrap()
            },
        );
        let mut env = boot_anchor(ANCHOR, "dedup_tampered", &toml_standard(&tampered));
        let pool = anchor_env_pool(&env);
        let (pq_src, pq) = anchor_handle(&env, "pq_1d", "stock_1d_pq");
        let err = env
            .feed
            .sync(&pool, &pq_src, &pq, SyncMode::FullBaseline, Some(day1))
            .unwrap_err();
        assert!(
            matches!(err, DataError::Internal { .. }) && format!("{err:?}").contains("disagree"),
            "{ANCHOR}: (2) tampered double value = DataError, got {err:?}"
        );
        assert!(
            env.archive.try_current_version(&pq).is_none(),
            "{ANCHOR}: (2) no version published on the dedup failure"
        );
        assert!(
            pool.column_rows(&pq).unwrap().is_empty(),
            "{ANCHOR}: (2) no rows loaded on the dedup failure"
        );

        // (4) single-sided partition injection (no date rename — the file
        // column is never scanned): the injected Integer passes through.
        let root = hive_fixture(ANCHOR, "dedup_partition_only");
        let mut env = boot_anchor(
            ANCHOR,
            "dedup_partition_only",
            &toml_pq_partition_only(&root),
        );
        let pool = anchor_env_pool(&env);
        let (pq_src, pq) = anchor_handle(&env, "pq_1d", "stock_1d_pq");
        env.feed
            .sync(&pool, &pq_src, &pq, SyncMode::FullBaseline, Some(day1))
            .unwrap_or_else(|e| {
                panic!("{ANCHOR}: (4) partition-only passthrough must succeed: {e:?}")
            });
        let rows = pool.column_rows(&pq).unwrap();
        // cr-064: supply scope — one row for the declared supply symbol.
        assert_eq!(rows.len(), 1, "{ANCHOR}: (4) one row for the supply symbol");
        assert_eq!(yyyymmdd_of(rows[0].0), 20110104);
    }

    /// cr-057beta §A anchor (batch 5, T-2 — atomicity): an `Archive::append`
    /// failure mid-sync rolls the Pool load back to the pre-load rows and
    /// publishes nothing — no "version published but Pool empty" and no
    /// "Pool loaded but no version" half-state. Failure injection = the
    /// test-only Store fail-on-write switch (cr-057alpha I-43 precedent; the
    /// in-memory put never fails on its own, and the hook sits on its real
    /// failure surface, before any index mutation). The data is REAL (the
    /// hive fixture); the env is hand-assembled because the config assembly
    /// keeps its Store internal.
    fn synthetic_sync_hive_fixture() -> tempfile::TempDir {
        use arrow::array::{Float64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;

        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("code", DataType::Utf8, false),
            Field::new("date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("vol", DataType::Float64, false),
        ]));
        for (i, day) in ANCHOR_DAYS.iter().enumerate() {
            let p = 10.0 + i as f64;
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec![ANCHOR_SYMBOL, "000001.SZ"])),
                    Arc::new(StringArray::from(vec![*day, *day])),
                    Arc::new(Float64Array::from(vec![p, p + 5.0])),
                    Arc::new(Float64Array::from(vec![1000.0, 2000.0])),
                ],
            )
            .unwrap();
            let path = dir.path().join(format!("trade_date={day}/{day}.parquet"));
            crate::storage::sources::tushare::hive::write_parquet(&path, &batch).unwrap();
        }
        dir
    }

    #[test]
    fn sync_pool_load_append_rollback() {
        const ANCHOR: &str = "sync_pool_load_append_rollback";
        let root_dir = synthetic_sync_hive_fixture();
        let root = root_dir.path().to_path_buf();
        let store = Store::with_fingerprint_enabled(true);
        let mut reg = DatasetRegistry::new();
        let pq = reg
            .register(descriptor(
                "stock_1d_pq",
                d1_contract(&[
                    ("symbol", FieldDType::Text, "code"),
                    ("trade_date", FieldDType::Count, "yyyymmdd"),
                    ("close", FieldDType::Price, "CNY"),
                    ("volume", FieldDType::Volume, "shares"),
                ]),
            ))
            .unwrap();
        let mut feed = Feed::new(&reg, &Gateway::new())
            .with_archive(Archive::new(&store))
            .with_supply_scope(vec!["600731.SH".to_string()]);
        let archive = feed.archive_arc().unwrap();
        let schema_map = SourceSchemaMap {
            entries: vec![
                map_entry("code", "symbol", FieldDType::Text),
                map_entry("date", "trade_date", FieldDType::Count),
                map_entry("close", "close", FieldDType::Price),
                map_entry("vol", "volume", FieldDType::Volume),
            ],
        };
        feed.register_source(Box::new(
            ParquetFileSource::new(SourceId(1), root.to_string_lossy().to_string())
                .with_schema_map(schema_map)
                .with_partition_keys(&["trade_date".to_string()])
                .unwrap(),
        ))
        .unwrap();
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        let small = anchor_window("2011-01-04", "2011-01-05");
        let full = anchor_window("2011-01-04", "2011-01-07");
        feed.sync(
            &pool,
            &SourceId(1),
            &pq,
            SyncMode::FullBaseline,
            Some(small),
        )
        .unwrap_or_else(|e| {
            panic!("{ANCHOR}: initial sync failed: {e:?} (data source: real 1d_price hive fixture)")
        });
        let prior = pool.column_rows(&pq).unwrap();
        // cr-064: supply scope — two days × the declared supply symbol.
        assert_eq!(
            prior.len(),
            2,
            "{ANCHOR}: pre-load state = the small window"
        );
        let v1 = archive.current_version(&pq).unwrap();

        // Injected put failure breaks the publish mid-sync (full mode
        // cleared + reloaded the Pool first — the rollback must restore it).
        store.set_fail_puts(true);
        let err = feed
            .sync(&pool, &SourceId(1), &pq, SyncMode::FullBaseline, Some(full))
            .unwrap_err();
        store.set_fail_puts(false);
        assert!(
            matches!(err, DataError::Storage { .. }),
            "{ANCHOR}: the injected put failure surfaces as Storage, got {err:?}"
        );
        assert_eq!(
            pool.column_rows(&pq).unwrap(),
            prior,
            "{ANCHOR}: the Pool load is rolled back to the pre-load rows"
        );
        assert_eq!(
            archive.current_version(&pq).unwrap(),
            v1,
            "{ANCHOR}: the version did not advance"
        );

        // Recovery: with the hook cleared, the reload succeeds.
        feed.sync(&pool, &SourceId(1), &pq, SyncMode::FullBaseline, Some(full))
            .unwrap_or_else(|e| panic!("{ANCHOR}: recovery sync failed: {e:?}"));
        assert_eq!(
            pool.column_rows(&pq).unwrap().len(),
            4,
            "{ANCHOR}: recovery loads the full window"
        );
    }

    /// cr-057beta §A-ter anchor (batch 5, F-4 + review-3 F-8): reload
    /// replacement semantics on real data — a same-window re-sync is an
    /// idempotent replace (no accumulation); a corrected value (tampered
    /// fixture copy) takes effect with a version-chain append; full mode
    /// clears and then holds only the window; CH full re-pull ignores the
    /// cursor watermark (the window is NOT clipped); a CH early-window
    /// incremental re-run behind the cursor pulls an empty set and leaves
    /// the existing rows untouched.
    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn sync_reload_replaces_window() {
        const ANCHOR: &str = "sync_reload_replaces_window";
        let root = hive_fixture(ANCHOR, "reload");
        let mut env = boot_anchor(ANCHOR, "reload", &toml_standard(&root));
        let pool = anchor_env_pool(&env);
        let (pq_src, pq) = anchor_handle(&env, "pq_1d", "stock_1d_pq");

        // Parquet side: same-window re-sync = idempotent replace.
        let w1 = anchor_window("2011-01-04", "2011-01-06");
        env.feed
            .sync(&pool, &pq_src, &pq, SyncMode::FullBaseline, Some(w1))
            .unwrap_or_else(|e| panic!("{ANCHOR}: pq sync failed: {e:?}"));
        let mut first = pool.column_rows(&pq).unwrap();
        first.sort_by_key(|(dt, _, _, _)| *dt);
        // cr-064: supply scope — 3 days × the declared supply symbol.
        assert_eq!(
            first.len(),
            3,
            "{ANCHOR}: 3 real trading days in the window"
        );
        env.feed
            .sync(&pool, &pq_src, &pq, SyncMode::Incremental, Some(w1))
            .unwrap_or_else(|e| panic!("{ANCHOR}: pq re-sync failed: {e:?}"));
        let mut second = pool.column_rows(&pq).unwrap();
        second.sort_by_key(|(dt, _, _, _)| *dt);
        assert_eq!(
            second, first,
            "{ANCHOR}: same-window re-sync is an idempotent replace (no accumulation)"
        );

        // Full mode clears and then holds ONLY the new window.
        let w2 = anchor_window("2011-01-06", "2011-01-07");
        env.feed
            .sync(&pool, &pq_src, &pq, SyncMode::FullBaseline, Some(w2))
            .unwrap_or_else(|e| panic!("{ANCHOR}: pq full re-window failed: {e:?}"));
        let mut dates: Vec<i64> = pool
            .column_rows(&pq)
            .unwrap()
            .iter()
            .map(|(dt, _, _, _)| yyyymmdd_of(*dt))
            .collect();
        dates.sort_unstable();
        assert_eq!(
            dates,
            vec![20110106, 20110107],
            "{ANCHOR}: full = clear then only-this-window"
        );

        // Correction reload: tamper the fixture COPY (600731.SH close :=
        // its real high of the day) and re-sync — the corrected value takes
        // effect, still without accumulation, with a version-chain append.
        let before_tamper = pq_reference(
            ANCHOR,
            &root,
            &["20110106"],
            ANCHOR_SYMBOL,
            &[("close", "close"), ("high", "high")],
        );
        let day6 = Date::from_civil(2011, 1, 6).unwrap();
        let orig = &before_tamper[&day6];
        let orig_close = orig.iter().find(|(f, _)| f == "close").unwrap().1;
        let orig_high = orig.iter().find(|(f, _)| f == "high").unwrap().1;
        assert_ne!(
            orig_close.to_bits(),
            orig_high.to_bits(),
            "{ANCHOR}: the correction must change the value"
        );
        let pre_correction_version = env.archive.current_version(&pq).unwrap();
        rewrite_fixture_file(
            ANCHOR,
            &root.join("trade_date=20110106/20110106.parquet"),
            &root.join("trade_date=20110106/20110106.parquet"),
            |batch| {
                let schema = batch.schema();
                let close_idx = schema.index_of("close").unwrap();
                let codes = string_column(batch, "code");
                let mut close: Vec<f64> = Vec::with_capacity(batch.num_rows());
                for r in 0..batch.num_rows() {
                    let v = if codes[r].as_deref() == Some("600731.SH") {
                        f64_column(batch, "high", r).unwrap()
                    } else {
                        f64_column(batch, "close", r).unwrap()
                    };
                    close.push(v);
                }
                let mut cols: Vec<arrow::array::ArrayRef> = batch.columns().to_vec();
                cols[close_idx] = std::sync::Arc::new(arrow::array::Float64Array::from(close));
                arrow::record_batch::RecordBatch::try_new(schema, cols).unwrap()
            },
        );
        env.feed
            .sync(&pool, &pq_src, &pq, SyncMode::FullBaseline, Some(w2))
            .unwrap_or_else(|e| panic!("{ANCHOR}: correction reload failed: {e:?}"));
        let rows = pool.column_rows(&pq).unwrap();
        // cr-064: supply scope — the correction window holds the symbol.
        assert_eq!(
            rows.len(),
            2,
            "{ANCHOR}: the correction replaces, never accumulates"
        );
        let corrected = rows
            .iter()
            .find(|(dt, _, _, _)| *dt == day6)
            .and_then(|(_, _, fields, _)| fields.iter().find(|(f, _)| f.as_str() == "close"))
            .map(|(_, v)| *v)
            .unwrap_or_else(|| panic!("{ANCHOR}: corrected close missing"));
        assert_eq!(
            corrected.to_bits(),
            orig_high.to_bits(),
            "{ANCHOR}: the corrected value takes effect"
        );
        assert_ne!(
            env.archive.current_version(&pq).unwrap().fingerprint,
            pre_correction_version.fingerprint,
            "{ANCHOR}: the correction reload appends to the version chain (I-06)"
        );

        // CH side (review-3 F-8, hand-assembled env — the watermark cursor
        // must be PRE-SEEDED: through `Feed::sync` alone the CH cursor is
        // never set (the query only stores a cursor when a watermark
        // already existed, sources.rs:1675-1687), so the F-8 scenario is
        // constructed by seeding the watermark through the source's own
        // pull/ack verbs — the lane1 resume test's cursor construction).
        // (a) full re-pull with the cursor at 01-05 must ignore the
        // watermark and load the whole window (a cursor-carrying full pull
        // would silently drop the in-window history after the clear).
        let store = Store::with_fingerprint_enabled(true);
        let mut reg = DatasetRegistry::new();
        let ch = reg
            .register(descriptor(
                "stock_1d_ch",
                d1_contract(&[
                    ("symbol", FieldDType::Text, "code"),
                    ("trade_date", FieldDType::Count, "yyyymmdd"),
                    ("volume", FieldDType::Volume, "shares"),
                ]),
            ))
            .unwrap();
        let mut feed = Feed::new(&reg, &Gateway::new()).with_archive(Archive::new(&store));
        let archive = feed.archive_arc().unwrap();
        let schema_map = SourceSchemaMap {
            entries: vec![
                map_entry("code", "symbol", FieldDType::Text),
                map_entry("date", "trade_date", FieldDType::Count),
                map_entry("vol", "volume", FieldDType::Volume),
            ],
        };
        let mut src = ClickHouseBatchSource::new(SourceId(1), "stock_1d")
            .unwrap_or_else(|e| {
                panic!("{ANCHOR}: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)")
            })
            .with_schema_map(schema_map)
            .with_symbols(vec![ANCHOR_SYMBOL.to_string()]);
        // The prior incremental's high-water mark: a bounded real pull
        // happened, then the watermark (max pulled date) was acked.
        let seeded_pull = src
            .pull_batch(&ch, Some(anchor_window("2011-01-04", "2011-01-05")), None)
            .unwrap_or_else(|e| {
                panic!("{ANCHOR}: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials)")
            });
        assert!(
            match &seeded_pull.rows {
                RawRows::Typed(r) => !r.is_empty(),
                RawRows::Text(r) => !r.is_empty(),
            },
            "{ANCHOR}: the cursor-seeding pull must return real rows"
        );
        src.ack(
            &ch,
            &SyncCursor {
                source: SourceId(1),
                dataset: ch,
                position: CursorPosition::TimeWatermark(
                    Timestamp::from_civil_utc(2011, 1, 5, 0, 0, 0, 0).unwrap(),
                ),
                updated_at: Timestamp::from_civil_utc(2011, 1, 5, 0, 0, 0, 0).unwrap(),
            },
        )
        .unwrap();
        feed.register_source(Box::new(src)).unwrap();
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        let w4 = anchor_window("2011-01-04", "2011-01-07");
        feed.sync(&pool, &SourceId(1), &ch, SyncMode::FullBaseline, Some(w4))
            .unwrap_or_else(|e| panic!("{ANCHOR}: ch full re-pull failed: {e:?}"));
        let mut dates: Vec<i64> = pool
            .column_rows(&ch)
            .unwrap()
            .iter()
            .map(|(dt, _, _, _)| yyyymmdd_of(*dt))
            .collect();
        dates.sort_unstable();
        assert_eq!(
            dates,
            vec![20110104, 20110105, 20110106, 20110107],
            "{ANCHOR}: (a) the CH full re-pull is NOT clipped by the cursor watermark"
        );

        // (b) early-window incremental behind the cursor (watermark 01-05,
        // window [01-04..01-04]): the pull returns an empty set and the
        // existing rows stay untouched; no new version is published.
        let version_before = archive.current_version(&ch).unwrap();
        let mut rows_before = pool.column_rows(&ch).unwrap();
        rows_before.sort_by_key(|(dt, _, _, _)| *dt);
        feed.sync(
            &pool,
            &SourceId(1),
            &ch,
            SyncMode::Incremental,
            Some(anchor_window("2011-01-04", "2011-01-04")),
        )
        .unwrap_or_else(|e| panic!("{ANCHOR}: ch early-window re-run failed: {e:?}"));
        let mut rows_after = pool.column_rows(&ch).unwrap();
        rows_after.sort_by_key(|(dt, _, _, _)| *dt);
        assert_eq!(
            rows_after, rows_before,
            "{ANCHOR}: (b) an empty early-window re-pull leaves existing rows untouched"
        );
        assert_eq!(
            archive.current_version(&ch).unwrap(),
            version_before,
            "{ANCHOR}: (b) an empty re-pull publishes nothing"
        );
    }

    /// cr-064 repurpose (the cr-057beta §A-bis filter anchor retired with
    /// the symbol binding): the dataset-level `symbol` key is now a config
    /// error with migration guidance — mixed tables carry the instrument
    /// axis per row; same-name checker kept for the docs [[checks]] grep.
    #[test]
    fn sync_symbol_filter_fail_closed() {
        const ANCHOR: &str = "sync_symbol_filter_fail_closed";
        let toml = |symbol_key: bool| {
            format!(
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
params = {{ root = "/tmp/cr064-nonexistent-lake" }}
rename = {{ code = "symbol", date = "trade_date" }}

[[data.datasets]]
name = "stock_1d_pq"
source = "pq_1d"
frequency = "1d"
{}
partition_keys = ["trade_date"]
"##,
                if symbol_key {
                    "symbol = \"600731.SH\""
                } else {
                    ""
                }
            )
        };
        // The retired key = parse-time Err naming `symbol` (migration guidance).
        let err = crate::storage::config::parse_config(&toml(true))
            .expect_err("{ANCHOR}: dataset symbol key must be rejected");
        assert!(
            format!("{err:?}").contains("symbol"),
            "{ANCHOR}: rejection must name the retired key, got {err:?}"
        );
        // The table form parses cleanly.
        crate::storage::config::parse_config(&toml(false))
            .unwrap_or_else(|e| panic!("{ANCHOR}: table form must parse: {e:?}"));
    }
}
