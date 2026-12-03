use super::canonical::CanonicalFieldCatalog;
use super::types::*;
use alfars_core::temporal::{Frequency, Timestamp};
use std::collections::{BTreeSet, HashMap, HashSet};

/// cr-057alpha §A: field → single authoritative member mapping. Dimension
/// columns (`symbol`/`trade_date`) are member-injected row-axis keys
/// (sources.rs:792-795) and never enter this map (N-19) — `fields` maps
/// business fields only.
#[derive(Debug, Clone, PartialEq)]
pub struct CompositeField {
    pub field: FieldName,
    pub from: DatasetHandle,
}

/// cr-057alpha §A: same-frequency cross-source composite dataset
/// declaration. The physical dataset:source 1:1 discipline is untouched —
/// a composite is a sibling type referencing already-registered physical
/// handles through the authoritative field map. `rule_version` versions the
/// mapping itself and rides the declarative fingerprint (§1.8 version
/// semantics: `hash(rule_version + member fingerprints in order)`).
#[derive(Debug, Clone, PartialEq)]
pub struct CompositeDatasetDecl {
    pub name: String,
    pub market: String,
    pub asset_class: AssetClass,
    pub contract: DataContract,
    pub caliber: CaliberDecl,
    pub disclosure: DisclosureDecl,
    pub frequency: Frequency,
    pub fields: Vec<CompositeField>,
    pub rule_version: String,
}

/// cr-057alpha §A (N-1): a registered composite plus the member-contract
/// snapshots of its authoritative fields, recorded at registration. Stitch
/// re-checks every snapshot — a member contract that no longer declares an
/// authoritative field (SupplyChange::FieldDiscontinued) or whose FieldSpec
/// drifted is an explicit Err, never a silent re-derivation.
#[derive(Debug, Clone, PartialEq)]
pub struct CompositeRegistration {
    pub decl: CompositeDatasetDecl,
    pub snapshots: Vec<(DatasetHandle, FieldName, FieldSpec)>,
}

pub struct PanelDatasetMetadata<'a> {
    pub name: &'a str,
    pub market: &'a str,
    pub frequency: Frequency,
    pub contract: &'a DataContract,
}

#[derive(Clone)]
#[allow(dead_code)] // DEBT-038: field pending wiring (enabled when B5 wiring lands)
pub struct DatasetRegistry {
    next: u64,
    descriptors: HashMap<DatasetHandle, DatasetDescriptor>,
    composites: HashMap<DatasetHandle, CompositeRegistration>,
    changes: Vec<SupplyChange>,
    /// cr-057alpha §A-ter: canonical contract catalog, seeded at
    /// construction so every startup path (`from_env`/`from_config`)
    /// registers the same code-level seed; contract derivation looks up
    /// `(frequency, field)` here and a miss is a registration-time Err.
    catalog: CanonicalFieldCatalog,
    research_only_sources: BTreeSet<SourceId>,
    /// Derived D1 as-of datasets projected from a flat Q1 PIT panel (lead
    /// ruling 2026-11-15). Marked at assembly so the panel face can dispatch
    /// the Data-owned projection instead of a Feed/Pool row read; the
    /// descriptor itself is an ordinary `D1` dataset whose contract carries
    /// only `1d:<field>_asof` fields.
    q1_asof: HashSet<DatasetHandle>,
}

// ---------------------------------------------------------------------------
// §2 constructors
// ---------------------------------------------------------------------------

impl Default for DatasetRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DatasetRegistry {
    pub fn new() -> Self {
        Self {
            next: 1,
            descriptors: HashMap::new(),
            composites: HashMap::new(),
            changes: Vec::new(),
            catalog: CanonicalFieldCatalog::seed(),
            research_only_sources: BTreeSet::new(),
            q1_asof: HashSet::new(),
        }
    }

    /// CR-201/lead ruling: mark a registered D1 descriptor as the derived
    /// as-of projection of a flat Q1 panel. Idempotent; the handle must
    /// already exist (an unregistered marker would be an unreachable dataset
    /// that the panel face could never dispatch).
    pub fn mark_q1_asof(&mut self, handle: DatasetHandle) -> Result<(), DataError> {
        if !self.descriptors.contains_key(&handle) {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                key: format!("{handle:?}"),
            });
        }
        self.q1_asof.insert(handle);
        Ok(())
    }

    /// `true` only for the derived D1 as-of projection datasets; every
    /// physical/composite dataset keeps `false` (D1 paths unchanged).
    pub fn is_q1_asof(&self, handle: &DatasetHandle) -> bool {
        self.q1_asof.contains(handle)
    }

    /// The registered derived D1 as-of projection datasets in registration
    /// order. The `FactorRun` ref injector reads their contracts to map
    /// `1d:<field>_asof` expression leaves onto the derived dataset that
    /// supplies them, so Python users never hand-build the ref (lead ruling
    /// 2026-11-15).
    pub fn q1_asof_handles(&self) -> Vec<DatasetHandle> {
        let mut handles: Vec<DatasetHandle> = self.q1_asof.iter().copied().collect();
        handles.sort_by_key(|handle| handle.0);
        handles
    }

    /// Assembly binds authenticated source restrictions before Feed snapshots
    /// this registry. Clones retain them; no caller can clear them.
    pub fn restrict_to_bounded_research(&mut self, sources: BTreeSet<SourceId>) {
        self.research_only_sources.extend(sources);
    }

    pub fn research_only_sources(&self) -> &BTreeSet<SourceId> {
        &self.research_only_sources
    }
}

// ---------------------------------------------------------------------------
// §3.9 DatasetRegistry
// ---------------------------------------------------------------------------

impl DatasetRegistry {
    pub fn register(&mut self, descriptor: DatasetDescriptor) -> Result<DatasetHandle, DataError> {
        if descriptor.market != "CN" {
            return Err(DataError::Internal {
                reason: format!(
                    "dataset {} market must be \"CN\"; {:?} is not an alias",
                    descriptor.name, descriptor.market
                ),
            });
        }
        if self
            .descriptors
            .values()
            .any(|d| d.name == descriptor.name && d.market == descriptor.market)
        {
            return Err(DataError::Internal {
                reason: format!("duplicate dataset registration: {}", descriptor.name),
            });
        }
        let handle = DatasetHandle(self.next);
        self.next += 1;
        self.descriptors.insert(handle, descriptor);
        Ok(handle)
    }

    /// cr-057alpha §A/§3.9: register a composite dataset declaration.
    /// Registration-time validation is fail-closed on every branch: empty
    /// field map / unregistered member (`UnknownReference`, same :183
    /// discipline) / cross-frequency member / member contract missing the
    /// field (:137) / member FieldSpec (dtype/unit/range) not identical to
    /// the composite contract's same-field spec (F-3 — no numeric
    /// conversion channel exists) / duplicate field / nested composite
    /// (one level cap) / dimension column in the field map (N-19) /
    /// disagreeing member dimension columns (symbol binding). No data is
    /// materialized here; no default-source fallback exists.
    pub fn register_composite(
        &mut self,
        decl: CompositeDatasetDecl,
    ) -> Result<DatasetHandle, DataError> {
        if decl.market != "CN" {
            return Err(DataError::Internal {
                reason: format!(
                    "composite {} market must be \"CN\"; {:?} is not an alias",
                    decl.name, decl.market
                ),
            });
        }
        if decl.fields.is_empty() {
            return Err(DataError::Internal {
                reason: format!("composite {} declares no fields", decl.name),
            });
        }
        if self
            .descriptors
            .values()
            .any(|d| d.name == decl.name && d.market == decl.market)
            || self
                .composites
                .values()
                .any(|c| c.decl.name == decl.name && c.decl.market == decl.market)
        {
            return Err(DataError::Internal {
                reason: format!("duplicate dataset registration: {}", decl.name),
            });
        }
        let mut seen: HashSet<&FieldName> = HashSet::new();
        let mut snapshots: Vec<(DatasetHandle, FieldName, FieldSpec)> = Vec::new();
        for cf in &decl.fields {
            if !seen.insert(&cf.field) {
                return Err(DataError::Internal {
                    reason: format!(
                        "composite {} maps field {} twice (authority must be picked once)",
                        decl.name,
                        cf.field.as_str()
                    ),
                });
            }
            // N-19: dimension columns are member-injected row-axis keys,
            // never authoritative-map entries.
            if cf.field.as_str() == "symbol" || cf.field.as_str() == "trade_date" {
                return Err(DataError::Internal {
                    reason: format!(
                        "composite {} maps dimension column {} (dimension columns never enter the field map)",
                        decl.name,
                        cf.field.as_str()
                    ),
                });
            }
            if self.composites.contains_key(&cf.from) {
                return Err(DataError::Internal {
                    reason: format!(
                        "composite {} nests composite member {:?} (one level cap)",
                        decl.name, cf.from
                    ),
                });
            }
            let member =
                self.descriptors
                    .get(&cf.from)
                    .ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Dataset,
                        key: format!("{:?}", cf.from),
                    })?;
            if member.frequency != decl.frequency {
                return Err(DataError::Internal {
                    reason: format!(
                        "composite {} frequency {:?} != member {:?} frequency {:?} (cross-frequency stitch rejected)",
                        decl.name, decl.frequency, cf.from, member.frequency
                    ),
                });
            }
            let member_spec = member
                .contract
                .fields
                .iter()
                .find(|f| f.name == cf.field)
                .ok_or_else(|| DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!("{} on member {:?}", cf.field.as_str(), cf.from),
                })?;
            let composite_spec = decl
                .contract
                .fields
                .iter()
                .find(|f| f.name == cf.field)
                .ok_or_else(|| DataError::Internal {
                    reason: format!(
                        "composite {} contract does not declare mapped field {}",
                        decl.name,
                        cf.field.as_str()
                    ),
                })?;
            if member_spec.dtype != composite_spec.dtype
                || member_spec.unit != composite_spec.unit
                || member_spec.range != composite_spec.range
            {
                return Err(DataError::Internal {
                    reason: format!(
                        "composite {} field {} FieldSpec mismatch (member {:?} vs composite {:?}; no conversion channel exists)",
                        decl.name,
                        cf.field.as_str(),
                        (member_spec.dtype.clone(), member_spec.unit.clone()),
                        (composite_spec.dtype.clone(), composite_spec.unit.clone()),
                    ),
                });
            }
            snapshots.push((cf.from, cf.field.clone(), member_spec.clone()));
        }
        // cr-064: the same-symbol member constraint is retired — composites
        // compose field-level authority across same-table-family members;
        // member column-contract consistency is enforced by the schema map.
        let handle = DatasetHandle(self.next);
        self.next += 1;
        self.composites
            .insert(handle, CompositeRegistration { decl, snapshots });
        Ok(handle)
    }

    /// cr-057alpha: composite lookup for stitch — `None` means the handle is
    /// either unregistered or a physical dataset (callers distinguish via
    /// `has`).
    pub fn composite(&self, handle: &DatasetHandle) -> Option<&CompositeRegistration> {
        self.composites.get(handle)
    }

    /// cr-057alpha (acceptance re-review T-3): every registered composite
    /// handle — `Pool::new` pre-marks them, so the `Unmaterialized`
    /// fail-closed guarantee is structural (registration alone suffices),
    /// never dependent on the caller remembering `mark_composite`.
    pub fn composite_handles(&self) -> Vec<DatasetHandle> {
        self.composites.keys().copied().collect()
    }

    /// cr-057alpha §A-ter: the registered canonical contract catalog.
    pub fn catalog(&self) -> &CanonicalFieldCatalog {
        &self.catalog
    }

    /// Register an explicitly declared user custom field on this registry's catalog.
    pub fn register_custom_field(&mut self, frequency: &str, field: &str, spec: FieldSpec) {
        self.catalog.register_custom(frequency, field, spec);
    }

    pub fn panel_metadata(
        &self,
        handle: &DatasetHandle,
    ) -> Result<PanelDatasetMetadata<'_>, DataError> {
        if let Some(descriptor) = self.descriptors.get(handle) {
            return Ok(PanelDatasetMetadata {
                name: descriptor.name.as_str(),
                market: descriptor.market.as_str(),
                frequency: descriptor.frequency,
                contract: &descriptor.contract,
            });
        }
        let registration =
            self.composites
                .get(handle)
                .ok_or_else(|| DataError::UnknownReference {
                    kind: ReferenceKind::Dataset,
                    key: format!("{handle:?}"),
                })?;
        Ok(PanelDatasetMetadata {
            name: registration.decl.name.as_str(),
            market: registration.decl.market.as_str(),
            frequency: registration.decl.frequency,
            contract: &registration.decl.contract,
        })
    }

    /// cr-057beta (review-3 N-8): by-name resolution — physical descriptors
    /// and composite decls share one name discipline (name+market
    /// uniqueness is enforced at registration for both), so a name resolves
    /// to at most one handle; an unknown name is an explicit Err. Callers
    /// (the DataSync station, pool-ref resolution) must use this verb, never
    /// ad-hoc name maps.
    pub fn resolve(&self, name: &str) -> Result<DatasetHandle, DataError> {
        if let Some((handle, _)) = self.descriptors.iter().find(|(_, d)| d.name == name) {
            return Ok(*handle);
        }
        if let Some((handle, _)) = self.composites.iter().find(|(_, c)| c.decl.name == name) {
            return Ok(*handle);
        }
        Err(DataError::UnknownReference {
            kind: ReferenceKind::Dataset,
            key: name.to_string(),
        })
    }

    pub fn descriptor(&self, handle: &DatasetHandle) -> &DatasetDescriptor {
        self.descriptors
            .get(handle)
            .expect("unknown dataset handle; prefer DatasetRegistry::find") // prod-check: allow-expect
    }

    /// Non-panicking lookup (cr-054): query-time dispatch must turn an
    /// unregistered handle into an explicit `DataError`, not a panic.
    pub fn find(&self, handle: &DatasetHandle) -> Option<&DatasetDescriptor> {
        self.descriptors.get(handle)
    }

    #[expect(
        clippy::todo,
        reason = "DEBT-038: placeholder explicit-fail until B5 supply_changes wiring lands; never return fake empty vec"
    )]
    pub fn supply_changes(&self, _since: Timestamp) -> Vec<SupplyChange> {
        todo!(
            "DEBT-038: DatasetRegistry::supply_changes not wired (always empty, register records no changes); full wiring belongs to B5"
        )
    }

    pub fn has(&self, handle: &DatasetHandle) -> bool {
        self.descriptors.contains_key(handle)
    }
}

// ---------------------------------------------------------------------------
// tests (cr-057alpha I-42 anchor)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn d1_contract(fields: &[(&str, FieldDType, &str)]) -> DataContract {
        DataContract {
            fields: fields
                .iter()
                .map(|(n, d, u)| FieldSpec {
                    name: FieldName::new(*n),
                    dtype: d.clone(),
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

    fn descriptor(
        name: &str,
        contract: DataContract,
        // cr-064: the dataset symbol binding is retired; the parameter
        // stays (callers read it as fixture documentation) but is unused.
        _symbol: Option<&str>,
        frequency: Frequency,
    ) -> DatasetDescriptor {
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
            frequency,
            source: SourceId(1),
            storage: StorageHandle(1),
        }
    }

    /// Two registered physical members sharing one symbol binding: `pq`
    /// (open/close) and `ch` (volume/amount).
    fn base_registry() -> (DatasetRegistry, DatasetHandle, DatasetHandle) {
        let mut reg = DatasetRegistry::new();
        let pq = reg
            .register(descriptor(
                "stock_1d_pq",
                d1_contract(&[
                    ("open", FieldDType::Price, "CNY"),
                    ("close", FieldDType::Price, "CNY"),
                ]),
                Some("600731.SH"),
                Frequency::D1,
            ))
            .unwrap();
        let ch = reg
            .register(descriptor(
                "stock_1d_ch",
                d1_contract(&[
                    ("volume", FieldDType::Volume, "shares"),
                    ("amount", FieldDType::Amount, "CNY"),
                ]),
                Some("600731.SH"),
                Frequency::D1,
            ))
            .unwrap();
        (reg, pq, ch)
    }

    fn full_contract() -> DataContract {
        d1_contract(&[
            ("open", FieldDType::Price, "CNY"),
            ("close", FieldDType::Price, "CNY"),
            ("volume", FieldDType::Volume, "shares"),
            ("amount", FieldDType::Amount, "CNY"),
        ])
    }

    fn full_fields(pq: DatasetHandle, ch: DatasetHandle) -> Vec<CompositeField> {
        vec![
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
        ]
    }

    fn decl(fields: Vec<CompositeField>, contract: DataContract) -> CompositeDatasetDecl {
        CompositeDatasetDecl {
            name: "stock_1d".to_string(),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract,
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            fields,
            rule_version: "v1".to_string(),
        }
    }

    /// cr-057alpha I-42 anchor: every fail-closed registration branch is an
    /// explicit Err — no silent pass; the happy path records the member
    /// field snapshots (N-1).
    #[test]
    fn composite_register_fail_closed() {
        // Happy path: registers, and the authoritative-field snapshots are
        // recorded for the stitch-time re-check.
        let (mut reg, pq, ch) = base_registry();
        let composite = reg
            .register_composite(decl(full_fields(pq, ch), full_contract()))
            .unwrap();
        let registration = reg.composite(&composite).unwrap();
        assert_eq!(registration.snapshots.len(), 4);
        assert!(
            registration
                .snapshots
                .iter()
                .any(|(m, f, spec)| *m == ch && f.as_str() == "volume" && spec.unit == "shares")
        );

        // Empty field map.
        let (mut reg, _, _) = base_registry();
        assert!(matches!(
            reg.register_composite(decl(vec![], full_contract())),
            Err(DataError::Internal { .. })
        ));

        // Duplicate field (authority must be picked once).
        let (mut reg, pq, ch) = base_registry();
        let mut fields = full_fields(pq, ch);
        fields.push(CompositeField {
            field: FieldName::new("open"),
            from: ch,
        });
        assert!(matches!(
            reg.register_composite(decl(fields, full_contract())),
            Err(DataError::Internal { .. })
        ));

        // Unregistered member = UnknownReference (:183 discipline).
        let (mut reg, _, _) = base_registry();
        let fields = vec![CompositeField {
            field: FieldName::new("open"),
            from: DatasetHandle(999),
        }];
        assert!(matches!(
            reg.register_composite(decl(fields, full_contract())),
            Err(DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                ..
            })
        ));

        // Member contract does not declare the field (:137 discipline).
        let (mut reg, _, ch) = base_registry();
        let fields = vec![CompositeField {
            field: FieldName::new("close"),
            from: ch,
        }];
        assert!(matches!(
            reg.register_composite(decl(fields, full_contract())),
            Err(DataError::UnknownReference {
                kind: ReferenceKind::Field,
                ..
            })
        ));

        // FieldSpec (dtype/unit/range) mismatch member vs composite — no
        // conversion channel exists (review-1 F-3).
        let (mut reg, pq, ch) = base_registry();
        let mismatched = d1_contract(&[
            ("open", FieldDType::Price, "CNY"),
            ("close", FieldDType::Price, "CNY"),
            ("volume", FieldDType::Volume, "lots"),
            ("amount", FieldDType::Amount, "CNY"),
        ]);
        assert!(matches!(
            reg.register_composite(decl(full_fields(pq, ch), mismatched)),
            Err(DataError::Internal { .. })
        ));

        // Cross-frequency member.
        let (mut reg, pq, _) = base_registry();
        let m5 = reg
            .register(descriptor(
                "stock_5m",
                d1_contract(&[("volume", FieldDType::Volume, "shares")]),
                Some("600731.SH"),
                Frequency::M5,
            ))
            .unwrap();
        let fields = vec![
            CompositeField {
                field: FieldName::new("open"),
                from: pq,
            },
            CompositeField {
                field: FieldName::new("volume"),
                from: m5,
            },
        ];
        assert!(matches!(
            reg.register_composite(decl(fields, full_contract())),
            Err(DataError::Internal { .. })
        ));

        // Nested composite (one level cap).
        let (mut reg, pq, ch) = base_registry();
        let inner = reg
            .register_composite(decl(full_fields(pq, ch), full_contract()))
            .unwrap();
        let fields = vec![CompositeField {
            field: FieldName::new("open"),
            from: inner,
        }];
        assert!(matches!(
            reg.register_composite(decl(fields, full_contract())),
            Err(DataError::Internal { .. })
        ));

        // Dimension column in the field map (N-19: symbol/trade_date are
        // member-injected row-axis keys, never authoritative-map entries).
        let (mut reg, pq, _) = base_registry();
        let fields = vec![CompositeField {
            field: FieldName::new("symbol"),
            from: pq,
        }];
        assert!(matches!(
            reg.register_composite(decl(fields, full_contract())),
            Err(DataError::Internal { .. })
        ));

        // Composite contract does not declare a mapped field.
        let (mut reg, pq, ch) = base_registry();
        let partial = d1_contract(&[("open", FieldDType::Price, "CNY")]);
        assert!(matches!(
            reg.register_composite(decl(full_fields(pq, ch), partial)),
            Err(DataError::Internal { .. })
        ));

        // cr-064: the same-symbol member constraint is retired — field-level
        // authority composition across mixed-table members registers (the
        // byte-exact symbol-match family moved to the ingest axis; see
        // sync_dataset_symbol_key_rejected).
        let (mut reg, pq, _) = base_registry();
        let other = reg
            .register(descriptor(
                "stock_1d_other",
                d1_contract(&[("volume", FieldDType::Volume, "shares")]),
                None,
                Frequency::D1,
            ))
            .unwrap();
        let fields = vec![
            CompositeField {
                field: FieldName::new("open"),
                from: pq,
            },
            CompositeField {
                field: FieldName::new("volume"),
                from: other,
            },
        ];
        assert!(
            reg.register_composite(decl(fields, full_contract()))
                .is_ok(),
            "cr-064: mixed-table field composition registers"
        );
    }

    /// cr-057alpha anchor (acceptance re-review T-4): a composite whose
    /// name+market collides with an existing dataset — physical OR an
    /// already-registered composite — is an explicit registration Err, never
    /// a shadowing.
    #[test]
    fn composite_register_name_conflict_fail_closed() {
        // Collision with an existing PHYSICAL dataset (same name, same market).
        let (mut reg, pq, ch) = base_registry();
        reg.register(descriptor(
            "stock_1d",
            d1_contract(&[("open", FieldDType::Price, "CNY")]),
            Some("600731.SH"),
            Frequency::D1,
        ))
        .unwrap();
        assert!(matches!(
            reg.register_composite(decl(full_fields(pq, ch), full_contract())),
            Err(DataError::Internal { .. })
        ));

        // Collision with an existing COMPOSITE (same name, same market).
        let (mut reg, pq, ch) = base_registry();
        reg.register_composite(decl(full_fields(pq, ch), full_contract()))
            .unwrap();
        assert!(matches!(
            reg.register_composite(decl(full_fields(pq, ch), full_contract())),
            Err(DataError::Internal { .. })
        ));
    }
}
