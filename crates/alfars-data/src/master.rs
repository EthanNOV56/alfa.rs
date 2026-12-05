use super::archive::Archive;
use super::registry::DatasetRegistry;
use super::types::*;
use alfars_core::time::{
    Date, DateRange, Frequency, TemporalError, Timestamp, TradingDate, VisibilityCtx,
};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, PoisonError, RwLock, RwLockWriteGuard};

fn write_infallible<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(PoisonError::into_inner) // prod-check: allow-poison-recover
}

pub struct Master {
    identities: RwLock<HashMap<InstrumentId, IdentityChain>>,
    params: RwLock<HashMap<(InstrumentId, ParamKey), Vec<TimeVaryingParam>>>,
    tradability: RwLock<HashMap<InstrumentId, TradabilityView>>,
    #[allow(dead_code)] // DEBT-038: field pending wiring (enabled when B5 wiring lands)
    corrections: RwLock<Vec<CorrectionTicket>>,
    default_identity: IdentityChain,
    default_profile: SourceProfile,
    default_continuous: ContinuousRule,
    default_spread: SpreadDecl,
    default_benchmark: BenchmarkDecl,
}

pub struct CalendarService {
    facts: RwLock<HashMap<(CalendarKind, String, CalendarVersion), Arc<CalendarFacts>>>,
    #[allow(dead_code)] // DEBT-038: field pending wiring (enabled when B5 wiring lands)
    changes: RwLock<Vec<CalendarChange>>,
}

pub struct Adjustment {
    factors: RwLock<HashMap<InstrumentId, Vec<FactorPoint>>>,
    reference_prices: RwLock<HashMap<(InstrumentId, Date), f64>>,
    #[allow(dead_code)] // DEBT-038: field pending wiring (enabled when B5 wiring lands)
    disclosures: RwLock<HashMap<InstrumentId, Vec<DisclosureEvent>>>,
}

pub struct Pit<'a> {
    facts: RwLock<HashMap<DatasetHandle, Vec<DatedFact>>>,
    // cr-054: query-time pit_rule dispatch needs the dataset descriptor —
    // the registry is no longer discarded (was `_registry`, DEBT-040 placeholder).
    registry: &'a DatasetRegistry,
}

impl Master {
    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn new(_archive: &Archive, _registry: &DatasetRegistry) -> Self {
        Self {
            identities: RwLock::new(HashMap::new()),
            params: RwLock::new(HashMap::new()),
            tradability: RwLock::new(HashMap::new()),
            corrections: RwLock::new(Vec::new()),
            default_identity: IdentityChain {
                current: InstrumentId(0),
                aliases: vec![],
                issuer: IssuerId(0),
            },
            default_profile: SourceProfile {
                source: SourceId(0),
                semantics: vec![],
                error_rate: 0.0,
                latency_ms_p50: 0.0,
                missing_rate: 0.0,
                last_reviewed: Timestamp::from_micros(0),
            },
            default_continuous: ContinuousRule {
                stitch: StitchRule::Plain,
                switch: SwitchRule::VolumeLead,
            },
            default_spread: SpreadDecl {
                kind: SpreadKind::Spread,
                legs: (LegSelector::FrontMonth, LegSelector::BackMonth),
                roll: RollRule::IndependentRoll,
                sign: SignConvention::Leg1MinusLeg2,
                unit: "point".to_string(),
                rule_version: DataVersion {
                    dataset: DatasetHandle(0),
                    schema: SchemaVersion { major: 1, minor: 0 },
                    fingerprint: String::new(),
                    created_at: Timestamp::from_micros(0),
                    supersedes: None,
                },
            },
            default_benchmark: BenchmarkDecl {
                return_kind: BenchmarkReturnKind::PriceIndex,
                weighting: WeightingKind::FreeFloatCap,
                rebalance: Frequency::D1,
                methodology: MethodologyVersion {
                    version: DataVersion {
                        dataset: DatasetHandle(0),
                        schema: SchemaVersion { major: 1, minor: 0 },
                        fingerprint: String::new(),
                        created_at: Timestamp::from_micros(0),
                        supersedes: None,
                    },
                    effective_from: Date::from_days(0),
                },
                tradable: false,
            },
        }
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_identity(&self, chain: IdentityChain) {
        write_infallible(&self.identities).insert(chain.current, chain);
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_param(&self, id: InstrumentId, param: TimeVaryingParam) {
        write_infallible(&self.params)
            .entry((id, param.key))
            .or_default()
            .push(param);
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_tradability(&self, id: InstrumentId, view: TradabilityView) {
        write_infallible(&self.tradability).insert(id, view);
    }
}

impl CalendarService {
    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn new(_archive: &Archive) -> Self {
        Self {
            facts: RwLock::new(HashMap::new()),
            changes: RwLock::new(Vec::new()),
        }
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_facts(&self, facts: Arc<CalendarFacts>) {
        write_infallible(&self.facts).insert(
            (facts.kind.clone(), facts.market.clone(), facts.version),
            facts,
        );
    }
}

impl Adjustment {
    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn new(_archive: &Archive, _master: &Master) -> Self {
        Self {
            factors: RwLock::new(HashMap::new()),
            reference_prices: RwLock::new(HashMap::new()),
            disclosures: RwLock::new(HashMap::new()),
        }
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_factor(&self, id: InstrumentId, date: Date, factor: f64, knowable_at: Timestamp) {
        write_infallible(&self.factors)
            .entry(id)
            .or_default()
            .push(FactorPoint {
                date,
                factor,
                knowable_at,
            });
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_reference_price(&self, id: InstrumentId, date: Date, price: f64) {
        write_infallible(&self.reference_prices).insert((id, date), price);
    }
}

impl<'a> Pit<'a> {
    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn new(_archive: &Archive, registry: &'a DatasetRegistry) -> Self {
        Self {
            facts: RwLock::new(HashMap::new()),
            registry,
        }
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_fact(&self, fact: DatedFact) {
        write_infallible(&self.facts)
            .entry(fact.dataset)
            .or_default()
            .push(fact);
    }
}

// ---------------------------------------------------------------------------
// §3.3 Master
// ---------------------------------------------------------------------------

impl Master {
    pub fn resolve(&self, code: &SourceCode, at: Timestamp) -> Option<InstrumentId> {
        self.identities
            .read()
            .ok()?
            .iter()
            .find(|(_, chain)| {
                chain.aliases.iter().any(|a| {
                    a.code == *code
                        && a.valid_from.micros() <= at.micros()
                        && a.valid_to
                            .map(|t| t.micros() >= at.micros())
                            .unwrap_or(true)
                })
            })
            .map(|(id, _)| *id)
    }

    pub fn identity_chain(&self, _id: &InstrumentId) -> &IdentityChain {
        &self.default_identity
    }

    pub fn param(&self, id: &InstrumentId, key: &ParamKey, at: Timestamp) -> Option<ParamValue> {
        self.params
            .read()
            .ok()?
            .get(&(*id, *key))
            .and_then(|params| {
                params
                    .iter()
                    .filter(|p| p.effective_at.micros() <= at.micros())
                    .max_by_key(|p| p.effective_at.micros())
                    .map(|p| p.value.clone())
            })
    }

    pub fn account_execution_rule_at<'a>(
        id: &InstrumentId,
        at: Timestamp,
        rules: &'a super::AccountRuleSnapshot,
    ) -> Result<&'a super::AccountExecutionRule, DataError> {
        const DAY_MICROS: u64 = 86_400_000_000;
        let date = TradingDate::from_days(at.micros() / DAY_MICROS);
        let date_index = rules
            .dates
            .binary_search(&date)
            .map_err(|_| DataError::Internal {
                reason: "account rule query date is absent from the frozen owner".into(),
            })?;
        let asset_index = rules
            .instruments
            .binary_search(id)
            .map_err(|_| DataError::Internal {
                reason: "account rule query instrument is absent from the frozen owner".into(),
            })?;
        rules.rule_at(date_index, asset_index)
    }

    pub fn tradability(&self, id: &InstrumentId, _at: Timestamp) -> TradabilityView {
        let Ok(tradability) = self.tradability.read() else {
            return TradabilityView {
                permission: Permission::Forbidden,
                qualifications: vec![],
            };
        };
        tradability.get(id).cloned().unwrap_or(TradabilityView {
            // DEBT-038: unknown instrument must not default to Full tradability
            permission: Permission::Full,
            qualifications: vec![],
        })
    }

    #[expect(
        clippy::todo,
        reason = "DEBT-038: placeholder explicit-fail until B5 review flow and cascade invalidation land"
    )]
    pub fn submit_correction(&self, _req: CorrectionRequest) -> CorrectionTicket {
        todo!(
            "DEBT-038: Master::submit_correction not wired (only issues a ticket, no review flow/cascade invalidation); full wiring belongs to B5"
        )
    }

    pub fn source_profile(&self, _source: &SourceId) -> &SourceProfile {
        &self.default_profile
    }

    pub fn continuous_rule(&self, _id: &InstrumentId) -> &ContinuousRule {
        &self.default_continuous
    }

    pub fn option_chain(&self, underlying: &InstrumentId, _date: Date) -> OptionChainSnap {
        OptionChainSnap {
            underlying: *underlying,
            as_of: _date,
            contracts: vec![],
            version: DataVersion {
                dataset: DatasetHandle(0),
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: String::new(),
                created_at: Timestamp::from_micros(0),
                supersedes: None,
            },
        }
    }

    pub fn spread_decl(&self, _id: &InstrumentId) -> &SpreadDecl {
        &self.default_spread
    }

    pub fn taxonomy(&self, scheme: &TaxonomyScheme, _at: Timestamp) -> IndustryTaxonomy {
        IndustryTaxonomy {
            scheme: scheme.clone(),
            version: DataVersion {
                dataset: DatasetHandle(0),
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: String::new(),
                created_at: Timestamp::from_micros(0),
                supersedes: None,
            },
            effective_from: Date::from_days(0),
            effective_to: None,
        }
    }

    pub fn benchmark_decl(&self, _id: &InstrumentId) -> &BenchmarkDecl {
        &self.default_benchmark
    }

    pub fn index_events(
        &self,
        _index: &InstrumentId,
        _window: DateRange,
    ) -> Vec<IndexConstituentEvent> {
        vec![]
    }
}

// ---------------------------------------------------------------------------
// §3.4 CalendarService
// ---------------------------------------------------------------------------

impl CalendarService {
    pub fn calendar(
        &self,
        kind: CalendarKind,
        market: &str,
        version: CalendarVersion,
    ) -> Result<Arc<CalendarFacts>, DataError> {
        self.facts
            .read()
            .map_err(|_| DataError::Internal {
                reason: "calendar facts lock poisoned".to_string(),
            })?
            .get(&(kind.clone(), market.to_string(), version))
            .cloned()
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Calendar,
                key: format!("{kind:?}:{market}:{version:?}"),
            })
    }

    #[expect(
        clippy::todo,
        reason = "DEBT-038: placeholder explicit-fail until B5 CalendarService::changes wiring lands"
    )]
    pub fn changes(&self, _market: &str, _since: Timestamp) -> Vec<CalendarChange> {
        todo!(
            "DEBT-038: CalendarService::changes not wired (always empty, no insert_changes entry); full wiring belongs to B5"
        )
    }
}

/// Market → UTC offset metadata channel (cr-050 timezone ruling B,
/// timezone policy): the ONLY place exchange-local wall clocks are
/// re-based to true UTC (A15 — no scattered hardcoded offsets). Entries
/// are versioned market-calendar facts (exchange_calendars analogue:
/// each exchange calendar owns its IANA timezone); DST-aware resolution
/// rides the session-table evolution (DEBT-057).
/// Returns None for unknown markets — callers must fail-closed.
pub fn market_utc_offset_micros(market: &str) -> Option<i64> {
    // CN (SSE/SZSE/CFFEX/SHFE/...): Asia/Shanghai, UTC+8, no DST since 1991.
    const CN_OFFSET_MICROS: i64 = 8 * 3600 * 1_000_000;
    match market {
        "CN" => Some(CN_OFFSET_MICROS),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// §3.5 Adjustment
// ---------------------------------------------------------------------------

impl Adjustment {
    /// cr-057 day-granularity query-point composition (spec §3.10): the
    /// landing day (`factor_series.window.end` / `reference_price.date`)
    /// must lie within the ctx's visible upper bound — beyond = explicit
    /// Err (fail-closed; no intersection, no silent clamp). Research → the
    /// cr-053 `admits_research_date` ruling; PseudoProd → the cr-057 day-row
    /// rule `day < water.date()`; Prod → no boundary.
    fn check_day_landing(ctx: &VisibilityCtx, day: Date, what: &str) -> Result<(), DataError> {
        let ok = match ctx {
            VisibilityCtx::Research(rc) => rc
                .cutoff()
                .admits_research_date(TradingDate::from_days(day.days() as u64)),
            VisibilityCtx::PseudoProd(pp) => pp
                .water()
                .date_in(alfars_core::time::MarketTz::Utc)
                .is_ok_and(|water_date| day < water_date),
            VisibilityCtx::Prod(_) => true,
        };
        if ok {
            Ok(())
        } else {
            Err(DataError::VisibilityBreach {
                reason: format!(
                    "{what}: {:?}",
                    TemporalError::QueryPointBeyondCtx {
                        at: Timestamp::from_micros(day.days() as u64 * 86_400_000_000),
                    }
                ),
            })
        }
    }

    pub fn factor_series(
        &self,
        ctx: &VisibilityCtx,
        id: &InstrumentId,
        window: DateRange,
        usage: Usage,
    ) -> Result<AdjustmentSeries, DataError> {
        // cr-057 (spec §3.5/I-41): `window.end` beyond the ctx = explicit
        // Err; then window filter → `knowable_at ≤ ctx visible upper bound`
        // mechanical filter → per-(instrument, date) merge (latest
        // knowable_at wins, same-knowable_at tie = Err) → usage dispatch
        // (`Execution` = unit-factor sequence on the same merged date set,
        // knowable_at retained).
        Self::check_day_landing(ctx, window.end(), "factor_series.window.end")?;
        let visible: Vec<FactorPoint> = self
            .factors
            .read()
            .map_err(|_| DataError::Internal {
                reason: "adjustment factors lock poisoned".to_string(),
            })?
            .get(id)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|p| p.date >= window.start() && p.date <= window.end())
            .filter(|p| ctx.admits(p.knowable_at))
            .collect();
        let mut factors = merge_factor_points(visible)?;
        if usage == Usage::Execution {
            for p in &mut factors {
                p.factor = 1.0;
            }
        }
        Ok(AdjustmentSeries {
            instrument: *id,
            usage,
            factors,
            version: DataVersion {
                dataset: DatasetHandle(0),
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: String::new(),
                created_at: Timestamp::from_micros(0),
                supersedes: None,
            },
            last_event: CorporateActionEventId(0),
        })
    }

    pub fn reference_price(
        &self,
        ctx: &VisibilityCtx,
        id: &InstrumentId,
        date: Date,
    ) -> Result<Option<f64>, DataError> {
        // cr-057 (spec §3.5): `date` beyond the ctx = explicit Err (the
        // signature distinguishes it from `Ok(None)` = genuinely no
        // reference price that day).
        Self::check_day_landing(ctx, date, "reference_price.date")?;
        Ok(self
            .reference_prices
            .read()
            .map_err(|_| DataError::Internal {
                reason: "adjustment reference_prices lock poisoned".to_string(),
            })?
            .get(&(*id, date))
            .copied())
    }

    #[expect(
        clippy::todo,
        reason = "DEBT-038: placeholder explicit-fail until B5 Adjustment::disclosure_chain wiring lands"
    )]
    pub fn disclosure_chain(&self, _id: &InstrumentId, _window: DateRange) -> Vec<DisclosureEvent> {
        todo!(
            "DEBT-038: Adjustment::disclosure_chain not wired (always empty, no insert_disclosure entry); full wiring belongs to B5"
        )
    }
}

/// cr-057 factor merge (spec §3.5/I-41): merge group = the same
/// `(instrument, date)` (the instrument is fixed by the store key) — keep
/// the latest `knowable_at` per group; a same-`knowable_at` tie is an
/// explicit Err (transitional fail-closed — real announcement sources and
/// `chain_version` refinement belong to DEBT-035; same error family as the
/// §3.6 disclosure-chain tie). Merge monotonicity: a later visible upper
/// bound ⇒ a monotonically not-older visible version. Output is
/// date-ascending.
fn merge_factor_points(points: Vec<FactorPoint>) -> Result<Vec<FactorPoint>, DataError> {
    let mut by_date: HashMap<Date, FactorPoint> = HashMap::new();
    for p in points {
        match by_date.get(&p.date) {
            Some(existing) if existing.knowable_at == p.knowable_at => {
                return Err(DataError::Internal {
                    reason: format!(
                        "factor-merge integrity: tied knowable_at {:?} in merge group (date {:?})",
                        p.knowable_at, p.date
                    ),
                });
            }
            Some(existing) if existing.knowable_at > p.knowable_at => {}
            _ => {
                by_date.insert(p.date, p);
            }
        }
    }
    let mut factors: Vec<FactorPoint> = by_date.into_values().collect();
    factors.sort_by_key(|p| p.date);
    Ok(factors)
}

// ---------------------------------------------------------------------------
// §3.6 Pit
// ---------------------------------------------------------------------------

impl Pit<'_> {
    /// §3.6 PIT slice (cr-054): dispatch on the dataset's declared `pit_rule` —
    /// `DisclosureChain` = time filter + disclosure-chain merge;
    /// `EarliestKnowable` = time filter only. An unregistered handle is an
    /// explicit `Err(UnknownReference{Dataset})` (fail-closed; replaces the
    /// old implicit-empty `unwrap_or_default` behavior).
    pub fn facts(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        as_of: Timestamp,
    ) -> Result<Vec<DatedFact>, DataError> {
        // cr-055: query point ≤ ctx visible upper bound (fail-closed, no
        // silent clamp); the `knowable_at ≤ as_of` row filter below then
        // implies `knowable_at ≤ bound`, so no separate row pass is needed.
        ctx.check_query_point(as_of)
            .map_err(|e| DataError::VisibilityBreach {
                reason: format!("facts.as_of: {e}"),
            })?;
        let descriptor =
            self.registry
                .find(dataset)
                .ok_or_else(|| DataError::UnknownReference {
                    kind: ReferenceKind::Dataset,
                    key: format!("{dataset:?}"),
                })?;
        let visible: Vec<DatedFact> = self
            .facts
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pit facts lock poisoned".to_string(),
            })?
            .get(dataset)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|f| f.knowable_at.micros() <= as_of.micros())
            .collect();
        match descriptor.disclosure.pit_rule {
            PitRule::EarliestKnowable => Ok(visible),
            PitRule::DisclosureChain => merge_disclosure_chain(visible),
        }
    }
}

/// Disclosure family of a stage: the financial-report chain
/// (`Forecast < Express < Final`) and the macro chain (`Initial < Revised`)
/// are independently ordered and never inter-compared (spec §3.6 boundary).
/// Returns (family, rank within family).
fn stage_order(stage: &DisclosureStage) -> (u8, u8) {
    match stage {
        DisclosureStage::Forecast => (0, 0),
        DisclosureStage::Express => (0, 1),
        DisclosureStage::Final => (0, 2),
        DisclosureStage::Initial => (1, 0),
        DisclosureStage::Revised => (1, 1),
    }
}

/// §3.6 disclosure-chain merge (cr-054): group by `(entity, fact_date)` — one
/// version's payload is the group's whole-package snapshot — keep the max
/// `chain_version` per group (stage order, then revision). Data-integrity
/// violations are explicit errors, never silent picks: a same-stage
/// same-revision tie (payload-equal or not) or mixed families in one group.
fn merge_disclosure_chain(facts: Vec<DatedFact>) -> Result<Vec<DatedFact>, DataError> {
    let mut groups: Vec<Vec<DatedFact>> = Vec::new();
    let mut index: HashMap<(FactEntity, Date), usize> = HashMap::new();
    for fact in facts {
        let key = (fact.entity.clone(), fact.fact_date);
        match index.get(&key) {
            Some(&i) => groups[i].push(fact),
            None => {
                index.insert(key, groups.len());
                groups.push(vec![fact]);
            }
        }
    }
    groups.into_iter().map(latest_disclosed).collect()
}

fn latest_disclosed(group: Vec<DatedFact>) -> Result<DatedFact, DataError> {
    let mut family: Option<u8> = None;
    let mut seen: HashSet<(u8, u32)> = HashSet::new();
    let mut best: Option<DatedFact> = None;
    for fact in group {
        let (fact_family, fact_rank) = stage_order(&fact.chain_version.stage);
        match family {
            None => family = Some(fact_family),
            Some(f) if f == fact_family => {}
            Some(_) => {
                return Err(DataError::Internal {
                    reason: format!(
                        "disclosure-chain integrity: mixed stage families in merge group ({:?}, {:?})",
                        fact.entity, fact.fact_date
                    ),
                });
            }
        }
        if !seen.insert((fact_rank, fact.chain_version.revision)) {
            return Err(DataError::Internal {
                reason: format!(
                    "disclosure-chain integrity: tied chain_version {:?} in merge group ({:?}, {:?})",
                    fact.chain_version, fact.entity, fact.fact_date
                ),
            });
        }
        let newer = match &best {
            None => true,
            Some(b) => {
                let (_, best_rank) = stage_order(&b.chain_version.stage);
                (fact_rank, fact.chain_version.revision) > (best_rank, b.chain_version.revision)
            }
        };
        if newer {
            best = Some(fact);
        }
    }
    Ok(best.expect("merge groups are non-empty by construction"))
}
