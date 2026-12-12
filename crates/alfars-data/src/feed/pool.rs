//! Working in-memory market data `Pool` (L1).
//!
//! Thin facade over [`columnar`], [`store`], and [`query`].

mod columnar;
mod query;
mod store;

pub use crate::schema::types::pool_contract_fingerprint;
pub use store::{Pool, ResolvedExplicitUniverseSelection, apply_panel_price_basis};

#[cfg(test)]
use crate::schema::master::Master;
#[cfg(test)]
use crate::schema::types::*;
#[cfg(test)]
use crate::storage::archive::Archive;
#[cfg(test)]
use alfars_core::time::{Date, DateRange, Timestamp, VisibilityCtx};
#[cfg(test)]
use std::sync::Arc;

// ---------------------------------------------------------------------------
// tests (cr-057alpha I-44 anchors)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    fn sy() -> crate::schema::types::InstrumentId {
        crate::storage::sources::stable_instrument_id("600731.SH")
    }

    use super::*;
    use crate::Gateway;
    use crate::feed::Feed;
    use crate::schema::registry::{CompositeDatasetDecl, CompositeField, DatasetRegistry};
    use crate::storage::store::Store;
    use alfars_core::time::Frequency;

    fn d(day: u8) -> Date {
        Date::from_civil(2024, 1, day).unwrap()
    }

    fn wide_window() -> DateRange {
        DateRange::new(
            Date::from_civil(2024, 1, 1).unwrap(),
            Date::from_civil(2024, 12, 31).unwrap(),
        )
        .unwrap()
    }

    fn no_boundary() -> VisibilityCtx {
        VisibilityCtx::Prod(alfars_core::time::ProdCtx)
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

    /// (registry, pq, ch, composite) with both members registered and the
    /// composite declared — nothing materialized yet.
    fn composite_registry() -> (DatasetRegistry, DatasetHandle, DatasetHandle, DatasetHandle) {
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
        (reg, pq, ch, composite)
    }

    /// cr-057alpha I-44 anchor: once any member's current version diverges
    /// from the materialized lineage inputs, the composite query is an
    /// explicit `StaleComposite` Err — a stale slice never leaves the query
    /// face. Before the divergence the slice carries the materialized
    /// archive version (never `default_version`).
    #[test]
    fn composite_stale_read_fail_closed() {
        let store = Store::with_fingerprint_enabled(true);
        let (reg, pq, ch, composite) = composite_registry();
        let gateway = Gateway::new();
        let mut feed = Feed::new(&reg, &gateway).with_archive(Archive::new(&store));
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
        let receipt = feed.stitch_composite(&pool, &composite, None).unwrap();

        // Fresh read: data from the in-memory columnar store, version = the
        // materialized archive version; the authoritative member's absent
        // day is a field-level missing per §A-bis.
        let cols = [FieldName::new("open"), FieldName::new("volume")];
        let slice = pool
            .slice(&no_boundary(), &composite, sy(), wide_window(), &cols)
            .unwrap();
        assert_eq!(slice.version, receipt.version);
        assert_ne!(slice.version, pool.default_version);
        assert_eq!(slice.rows.len(), 2);
        let open_missing = &slice.missing[0].1;
        let volume_missing = &slice.missing[1].1;
        assert_eq!(open_missing, &vec![None, Some(MissingReason::Missing)]);
        assert_eq!(volume_missing, &vec![Some(MissingReason::Missing), None]);

        // A member re-versions → the composite is stale → explicit Err, no
        // stale slice.
        archive.append(member_batch(ch, 3.0)).unwrap();
        let err = pool
            .slice(&no_boundary(), &composite, sy(), wide_window(), &cols)
            .unwrap_err();
        assert!(matches!(err, DataError::StaleComposite { .. }));

        // Re-materialization restores readability with the new version.
        let receipt2 = feed.stitch_composite(&pool, &composite, None).unwrap();
        let slice = pool
            .slice(&no_boundary(), &composite, sy(), wide_window(), &cols)
            .unwrap();
        assert_eq!(slice.version, receipt2.version);

        // Non-composite datasets are untouched: no archive version, no
        // stale check, `default_version` as before.
        let physical = DatasetHandle(77);
        pool.insert_row(
            physical,
            d(2),
            sy(),
            vec![(FieldName::new("open"), 9.0)],
            vec![],
        )
        .unwrap();
        let slice = pool
            .slice(&no_boundary(), &physical, sy(), wide_window(), &cols)
            .unwrap();
        assert_eq!(slice.version, pool.default_version);
    }

    /// cr-057alpha I-44 anchor (N-13/N-18 + acceptance re-review T-3): a
    /// composite handle that was never stitched answers queries with an
    /// explicit `Unmaterialized` Err — never a panic (`Archive::current_version`
    /// panics on versionless datasets, so the composite branch goes through
    /// `try_current_version`). T-3: the guarantee is STRUCTURAL — this test
    /// never calls `mark_composite`; `Pool::new` pre-marks every composite
    /// the registry holds at construction, so a registered-but-never-stitched
    /// composite can no longer fall through to the empty physical branch.
    #[test]
    fn composite_unmaterialized_read_fail_closed() {
        let store = Store::with_fingerprint_enabled(true);
        let (reg, _pq, _ch, composite) = composite_registry();
        let archive = Arc::new(Archive::new(&store));
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        // No mark_composite call anywhere: registration + Pool construction
        // alone must route the query to the composite branch.
        let cols = [FieldName::new("open")];
        let err = pool
            .slice(&no_boundary(), &composite, sy(), wide_window(), &cols)
            .unwrap_err();
        assert!(matches!(err, DataError::Unmaterialized { .. }));

        // A physical dataset with no version still reads as before
        // (`default_version`), proving `Unmaterialized` is composite-only.
        let physical = DatasetHandle(77);
        let slice = pool
            .slice(&no_boundary(), &physical, sy(), wide_window(), &cols)
            .unwrap();
        assert_eq!(slice.version, pool.default_version);
    }

    #[test]
    fn data_explicit_universe_selection_capability_owner() {
        let store = Store::new();
        let registry = DatasetRegistry::new();
        let archive = Arc::new(Archive::new(&store));
        let master = Master::new(&archive, &registry);
        let pool = Pool::new(archive, &master, &registry);
        let contract = PoolContract {
            base: PoolBase::Explicit(vec![InstrumentId::new(2), InstrumentId::new(1)]),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        let resolved = pool.resolve_explicit_selection(&contract).unwrap();
        assert_eq!(
            resolved.contract_fingerprint(),
            pool_contract_fingerprint(&contract).unwrap()
        );
        let named = PoolContract {
            base: PoolBase::AllListed,
            ..contract
        };
        assert!(pool.resolve_explicit_selection(&named).is_err());
    }
}
