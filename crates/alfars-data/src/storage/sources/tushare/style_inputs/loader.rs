//! Bounded style-input materialization into versioned `Panel` owners (L1).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use alfars_core::time::{Date, DateRange, Timestamp, TradingDate, VisibilityCtx};

use super::super::pit_helpers::FetchLock;
use super::super::research_index::{ResearchIndexClose, read_index_close};
use super::super::security_code_history::{
    SNAPSHOT_OWNER_MAX_BYTES, SecurityCodeHistorySnapshot, inclusive_research_cutoff,
    validate_context_symbols,
};
use super::super::source::TushareHiveSource;
use super::super::universe::types::{UniverseLake, ranked_members_budget};
use super::types::{StyleCoverage, input_err, verify_style_coverage_under_lease};
use crate::{
    AssembledDataEnv, CleanRows, DataError, DataVersion, DatasetRegistry, FieldName, InstrumentId,
    MissingReason, Panel, PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, Permission,
    PoolBase, PoolContract, PoolSnapshotVersion, SchemaVersion,
};

fn charge(cells: usize, fields: usize, extra: u64, cap: u64) -> Result<u64, DataError> {
    let bytes = cells
        .checked_mul(fields)
        .and_then(|n| {
            n.checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>())
        })
        .and_then(|n| (n as u64).checked_add(extra))
        .ok_or_else(|| input_err("allocation size overflow"))?;
    if bytes > cap {
        return Err(DataError::ResourceLimit {
            detail: format!("bounded factor inputs require {bytes} bytes; grant {cap}"),
        });
    }
    Ok(bytes)
}

fn style_input_allocation(
    dates: usize,
    instruments: usize,
    fields: usize,
    membership_entries: usize,
    cap: u64,
) -> Result<u64, DataError> {
    let cells = dates
        .checked_mul(instruments)
        .ok_or_else(|| input_err("axis size overflow"))?;
    let extra = dates
        .checked_mul(256)
        .and_then(|n| n.checked_add(membership_entries.checked_mul(128)?))
        .and_then(|n| {
            n.checked_add(
                instruments.checked_mul(2048usize.checked_add(fields.checked_mul(128)?)?)?,
            )
        })
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| input_err("axis accounting overflow"))?;
    charge(cells, fields, extra, cap)
}

struct StyleInputScope {
    first: usize,
    end: usize,
    instruments: Vec<InstrumentId>,
    columns: Vec<usize>,
    pub(crate) mask_fingerprint: String,
}

pub(crate) struct AcquiredStyleInputs {
    raw: Panel,
    resolved_base: String,
    resolved_excludes: Vec<String>,
    source_version: DataVersion,
    participation: Vec<BTreeSet<InstrumentId>>,
    pub(crate) mask_fingerprint: String,
    pub(crate) observation_fingerprint: String,
    pub(crate) retained_allocation_bytes: u64,
    read_lease: FetchLock,
    security_code_history: Option<SecurityCodeHistorySnapshot>,
}

impl AcquiredStyleInputs {
    pub(crate) fn security_code_history(&self) -> Option<&SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }

    pub(crate) fn dates(&self) -> &[TradingDate] {
        self.raw.dates()
    }

    pub(crate) fn instruments(&self) -> &[InstrumentId] {
        self.raw.instruments()
    }

    pub(crate) fn listing_lake(
        &self,
        env: &AssembledDataEnv,
        coverage: &StyleCoverage,
        cap: usize,
    ) -> Result<UniverseLake, DataError> {
        if self.security_code_history != coverage.security_code_history
            || self.security_code_history
                != env.code_history_snapshot(&coverage.source, coverage.research_as_of())?
        {
            return Err(input_err(
                "listing acquisition code-history context differs",
            ));
        }
        let lake = env.universe_lake_as_of(coverage.research_as_of())?;
        match &coverage.listing_source {
            None => Ok(lake),
            Some(source) => {
                let lake = lake
                    .with_listing_cutoff_under_lease(source.as_of, cap, &self.read_lease)
                    .map_err(|e| input_err(e.to_string()))?;
                if lake.listing_source() != Some(source) {
                    return Err(input_err("listing source changed"));
                }
                Ok(lake)
            }
        }
    }

    fn full_scope(&self) -> StyleInputScope {
        StyleInputScope {
            first: 0,
            end: self.dates().len(),
            instruments: self.instruments().to_vec(),
            columns: (0..self.instruments().len()).collect(),
            mask_fingerprint: self.mask_fingerprint.clone(),
        }
    }

    fn window_scope(
        &self,
        symbols: &BTreeMap<u64, String>,
        window: DateRange,
    ) -> Result<StyleInputScope, DataError> {
        let first = self
            .dates()
            .iter()
            .position(|&d| d == TradingDate::from(window.start()))
            .ok_or_else(|| input_err("window start is off the calculation axis"))?;
        let end = self
            .dates()
            .iter()
            .position(|&d| d == TradingDate::from(window.end()))
            .map(|i| i + 1)
            .filter(|end| *end > first)
            .ok_or_else(|| input_err("window end is off the calculation axis"))?;
        if first == 0 && end == self.dates().len() {
            return Ok(self.full_scope());
        }
        let instruments = self.participation[first..end]
            .iter()
            .flat_map(|members| members.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        if instruments.is_empty() {
            return Err(input_err("execution membership union is empty"));
        }
        let columns = instruments
            .iter()
            .map(|id| {
                self.instruments()
                    .binary_search(id)
                    .map_err(|_| input_err("execution member is absent from calculation union"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let symbol_by_id = instruments
            .iter()
            .map(|id| {
                symbols
                    .get(&id.as_u64())
                    .map(|symbol| (*id, symbol.as_str()))
                    .ok_or_else(|| input_err("execution symbol identity is absent"))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let participation = self.dates()[first..end]
            .iter()
            .zip(&self.participation[first..end])
            .map(|(date, members)| {
                let civil = Date::try_from(*date)
                    .map_err(|e| input_err(format!("invalid calculation trading date: {e}")))?;
                let mut symbols = members
                    .iter()
                    .map(|id| symbol_by_id[id])
                    .collect::<Vec<_>>();
                symbols.sort_unstable();
                Ok((civil, symbols))
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let mask_fingerprint = UniverseLake::participation_fingerprint_rows(
            &self.resolved_base,
            &self.resolved_excludes,
            participation,
        );
        Ok(StyleInputScope {
            first,
            end,
            instruments,
            columns,
            mask_fingerprint,
        })
    }

    fn bound_scope(
        &self,
        symbols: &BTreeMap<u64, String>,
        window: DateRange,
    ) -> Result<StyleInputScope, DataError> {
        if self.dates().last().copied() != Some(TradingDate::from(window.end())) {
            return Err(input_err(
                "execution window must be a nonempty calculation suffix",
            ));
        }
        self.window_scope(symbols, window)
    }

    fn project_channel(
        &self,
        values: &[f64],
        missing: &[Option<MissingReason>],
        scope: &StyleInputScope,
    ) -> (Vec<f64>, Vec<Option<MissingReason>>) {
        let cells = (scope.end - scope.first) * scope.columns.len();
        let mut selected_values = Vec::with_capacity(cells);
        let mut selected_missing = Vec::with_capacity(cells);
        for row in scope.first..scope.end {
            for column in &scope.columns {
                let i = row * self.instruments().len() + column;
                selected_values.push(values[i]);
                selected_missing.push(missing[i].clone());
            }
        }
        (selected_values, selected_missing)
    }

    fn version(
        &self,
        registry: &DatasetRegistry,
        fields: Vec<FieldName>,
        input_fields: Vec<FieldName>,
        basis: PanelPriceBasis,
        with_universe: bool,
        scope: &StyleInputScope,
    ) -> Result<PanelVersion, DataError> {
        let universe = if with_universe {
            Some(PoolSnapshotVersion::ExplicitContract {
                fingerprint: crate::feed::pool::pool_contract_fingerprint(&PoolContract {
                    base: PoolBase::Explicit(scope.instruments.clone()),
                    include_delisted: false,
                    permission_floor: Permission::Full,
                    mask_fingerprint: Some(scope.mask_fingerprint.clone()),
                })?,
            })
        } else {
            None
        };
        let lineages = scope
            .instruments
            .iter()
            .map(|id| {
                PanelInputLineage::new(*id, input_fields.clone(), self.source_version.clone())
            })
            .collect();
        PanelVersion::try_new_for_axes_with_code_history(
            registry,
            fields,
            lineages,
            self.raw.version().as_of(),
            self.raw.version().calendar().clone(),
            universe,
            basis,
            &self.dates()[scope.first..scope.end],
            &scope.instruments,
            self.security_code_history.clone(),
        )
    }

    fn panel_scope(
        &self,
        registry: &DatasetRegistry,
        output_fields: &[FieldName],
        basis: PanelPriceBasis,
        with_universe: bool,
        max_allocation_bytes: u64,
        scope: &StyleInputScope,
    ) -> Result<Panel, DataError> {
        let _source_lease = &self.read_lease;
        let mut fields = output_fields.to_vec();
        fields.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        fields.dedup();
        if fields.is_empty() || fields.len() != output_fields.len() {
            return Err(input_err("empty or duplicate output fields"));
        }
        let input_fields = crate::panel::required_physical_input_fields(&fields, basis);
        let dates = &self.dates()[scope.first..scope.end];
        let cells = dates
            .len()
            .checked_mul(scope.instruments.len())
            .ok_or_else(|| input_err("axis overflow"))?;
        let simultaneous_fields = input_fields.len()
            + if basis == PanelPriceBasis::Raw {
                0
            } else {
                fields.len()
            };
        charge(
            cells,
            simultaneous_fields + 1,
            1024 * (dates.len() + scope.instruments.len()) as u64
                + if self.security_code_history.is_some() {
                    SNAPSHOT_OWNER_MAX_BYTES as u64
                } else {
                    0
                },
            max_allocation_bytes,
        )?;
        let mut values = Vec::with_capacity(cells * input_fields.len());
        let mut missing = Vec::with_capacity(cells * input_fields.len());
        for field in &input_fields {
            let (field_values, field_missing) = self.project_channel(
                self.raw.field_values(field)?,
                self.raw.field_missing(field)?,
                scope,
            );
            values.extend(field_values);
            missing.extend(field_missing);
        }
        let (values, missing) = crate::feed::pool::apply_panel_price_basis(
            &input_fields,
            &fields,
            dates,
            &scope.instruments,
            basis,
            values,
            missing,
        )?;
        let core = PanelCore::try_new(
            fields.len(),
            dates.to_vec(),
            scope.instruments.clone(),
            values,
            missing,
        )?;
        let version = self.version(registry, fields, input_fields, basis, with_universe, scope)?;
        Panel::try_new(core, self.raw.marks().to_vec(), version)
    }

    pub(crate) fn research_execution_panel(
        &self,
        env: &AssembledDataEnv,
        fields: &[FieldName],
        basis: PanelPriceBasis,
        window: DateRange,
        instruments: &[InstrumentId],
        cap: u64,
    ) -> Result<Panel, DataError> {
        let mut scope = self.bound_scope(&env.symbol_ids, window)?;
        if instruments.is_empty() || instruments.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(input_err(
                "research execution instruments must be ordered and nonempty",
            ));
        }
        scope.columns = instruments
            .iter()
            .map(|id| {
                self.instruments().binary_search(id).map_err(|_| {
                    input_err("execution dependency absent from genuine calculation inputs")
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        scope.instruments = instruments.to_vec();
        self.panel_scope(&env.registry, fields, basis, false, cap, &scope)
    }

    pub(crate) fn research_window_panel(
        &self,
        env: &AssembledDataEnv,
        fields: &[FieldName],
        basis: PanelPriceBasis,
        window: DateRange,
        instruments: &[InstrumentId],
        cap: u64,
    ) -> Result<Panel, DataError> {
        let mut scope = self.window_scope(&env.symbol_ids, window)?;
        if instruments.is_empty() || instruments.windows(2).any(|p| p[0] >= p[1]) {
            return Err(input_err(
                "history instruments must be ordered and nonempty",
            ));
        }
        scope.columns = instruments
            .iter()
            .map(|id| {
                self.instruments()
                    .binary_search(id)
                    .map_err(|_| input_err("history dependency absent from leased inputs"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        scope.instruments = instruments.to_vec();
        self.panel_scope(&env.registry, fields, basis, false, cap, &scope)
    }

    pub(crate) fn research_index_close(
        &self,
        env: &AssembledDataEnv,
        source: &str,
        dates: &[TradingDate],
        cap: u64,
    ) -> Result<ResearchIndexClose, DataError> {
        if self.raw.version().calendar().source() != source {
            return Err(input_err(
                "benchmark source differs from leased market source",
            ));
        }
        if self.security_code_history
            != env.code_history_snapshot(source, Some(self.raw.version().as_of()))?
        {
            return Err(input_err("benchmark code-history context differs"));
        }
        read_index_close(env, source, dates, self.raw.version().as_of(), cap)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "bounded style materialization takes explicit coverage, window, cutoff, visibility, cap, and successor axis"
)]
pub(crate) fn materialize_style_inputs(
    env: &mut AssembledDataEnv,
    coverage: &StyleCoverage,
    required: &BTreeMap<String, String>,
    window: DateRange,
    as_of: Timestamp,
    visibility: &VisibilityCtx,
    max_allocation_bytes: u64,
    successors: &BTreeSet<String>,
) -> Result<AcquiredStyleInputs, DataError> {
    visibility
        .check_query_point(as_of)
        .map_err(|e| input_err(format!("visibility: {e}")))?;
    let context_budget = env.code_history_budget(&coverage.source, 5, max_allocation_bytes)?;
    let max_allocation_bytes = max_allocation_bytes - context_budget;
    let security_code_history = env.code_history_snapshot(&coverage.source, Some(as_of))?;
    if security_code_history != coverage.security_code_history {
        return Err(input_err(
            "input code-history context differs from admitted coverage",
        ));
    }
    if security_code_history.is_some() && inclusive_research_cutoff(visibility)? != as_of {
        return Err(input_err(
            "code-history visibility differs from inclusive input cutoff",
        ));
    }
    let root = PathBuf::from(
        env.tushare_roots
            .get(&coverage.source)
            .ok_or_else(|| input_err("configured source is absent"))?,
    );
    let read_lease =
        FetchLock::acquire(&root).map_err(|e| input_err(format!("source is busy: {e}")))?;
    let calendar = env.bound_calendar()?;
    let as_of_day = calendar
        .semantics()
        .trading_date_of(as_of)
        .map_err(|e| input_err(format!("calendar cutoff: {e}")))?;
    if calendar.lineage().source() != coverage.source || TradingDate::from(window.end()) > as_of_day
    {
        return Err(input_err("calendar or observation cutoff differs"));
    }
    let dates = calendar
        .semantics()
        .trading_days_in(window)
        .iter()
        .copied()
        .filter(|date| visibility.admits_day(*date))
        .collect::<Vec<_>>();
    if dates.is_empty() {
        return Err(input_err("empty calculation axis"));
    }
    let (Some(&(first_day, _)), Some(&(last_day, _))) =
        (coverage.days.first(), coverage.days.last())
    else {
        return Err(input_err("empty coverage"));
    };
    let coverage_window =
        DateRange::new(first_day, last_day).ok_or_else(|| input_err("coverage range"))?;
    let mut admitted_members = 0usize;
    for date in &dates {
        let day = coverage
            .days
            .binary_search_by_key(date, |(d, _)| TradingDate::from(*d))
            .ok()
            .map(|i| coverage.days[i])
            .ok_or_else(|| input_err("calculation date is outside admitted coverage"))?;
        admitted_members = admitted_members
            .checked_add(day.1)
            .ok_or_else(|| input_err("admitted membership overflow"))?;
    }
    let admitted_symbols = coverage
        .symbols
        .iter()
        .chain(successors.iter())
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let _ = style_input_allocation(
        dates.len(),
        admitted_symbols.len(),
        required.len(),
        admitted_members,
        max_allocation_bytes,
    )?;
    verify_style_coverage_under_lease(
        env,
        coverage,
        required,
        coverage_window,
        max_allocation_bytes,
        &read_lease,
    )?;
    let lake = env.universe_lake_as_of(Some(as_of))?;
    let selection = lake
        .resolve_selection(&coverage.universe)
        .map_err(|e| input_err(e.to_string()))?;
    let lake = if let Some(source) = &coverage.listing_source {
        if source.as_of != as_of {
            return Err(input_err("listing research cutoff differs"));
        }
        let lake = lake
            .with_listing_cutoff_under_lease(
                as_of,
                (max_allocation_bytes / 8) as usize,
                &read_lease,
            )
            .map_err(|e| input_err(e.to_string()))?;
        if lake.listing_source() != Some(source) {
            return Err(input_err("listing source changed"));
        }
        lake
    } else if selection.sorted_excludes().is_empty() {
        lake
    } else {
        return Err(input_err(
            "age-filtered materialization lacks listing evidence",
        ));
    };
    let resolved_base = selection.resolved_base().to_owned();
    let civil_dates = dates
        .iter()
        .map(|&d| {
            Date::try_from(d).map_err(|e| input_err(format!("calculation date out of range: {e}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if resolved_base == "free_cap_top(4000)" {
        ranked_members_budget(
            &root,
            &civil_dates,
            dates
                .len()
                .checked_mul(4000)
                .ok_or_else(|| input_err("rank axis overflow"))?,
            max_allocation_bytes
                .checked_sub(lake.listing_retained_bytes() as u64)
                .ok_or_else(|| input_err("listing context exceeds participation grant"))?,
        )?;
    }
    let participation = lake
        .participation(&resolved_base, selection.sorted_excludes(), &civil_dates)
        .map_err(|e| input_err(e.to_string()))?;
    let mask_fingerprint = UniverseLake::participation_fingerprint(
        &resolved_base,
        selection.sorted_excludes(),
        &participation,
    );
    drop(lake);
    let mut symbols = participation
        .iter()
        .flat_map(|(_, members)| members.iter().cloned())
        .collect::<BTreeSet<_>>();
    symbols.extend(successors.iter().cloned());
    validate_context_symbols(security_code_history.as_ref(), &symbols)?;
    let instruments = symbols
        .iter()
        .map(|s| crate::storage::sources::stable_instrument_id(s))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let symbol_ids = symbols
        .iter()
        .map(|s| {
            (
                crate::storage::sources::stable_instrument_id(s).as_u64(),
                s.clone(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    if symbol_ids.len() != symbols.len()
        || symbol_ids
            .iter()
            .any(|(id, symbol)| env.symbol_ids.get(id).is_some_and(|prior| prior != symbol))
    {
        return Err(input_err(
            "historical symbols collide with an existing instrument authority",
        ));
    }
    let instrument_index = instruments
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, i))
        .collect::<BTreeMap<_, _>>();
    let fields = required.keys().map(FieldName::new).collect::<Vec<_>>();
    let field_index = fields
        .iter()
        .enumerate()
        .map(|(i, f)| (f.as_str(), i))
        .collect::<BTreeMap<_, _>>();
    let cells = dates
        .len()
        .checked_mul(instruments.len())
        .ok_or_else(|| input_err("axis size overflow"))?;
    let membership_entries = participation.iter().try_fold(0usize, |n, (_, members)| {
        n.checked_add(members.len())
            .ok_or_else(|| input_err("membership size overflow"))
    })?;
    let retained = style_input_allocation(
        dates.len(),
        instruments.len(),
        fields.len(),
        membership_entries,
        max_allocation_bytes,
    )?;
    if retained
        .checked_add(coverage.largest_partition_allocation_bytes)
        .is_none_or(|n| n > max_allocation_bytes)
    {
        return Err(DataError::ResourceLimit {
            detail: "input planes plus one canonical source partition exceed the frozen cap".into(),
        });
    }
    let mut values = vec![f64::NAN; cells * fields.len()];
    let mut missing = vec![Some(MissingReason::Missing); cells * fields.len()];
    let handle = env.registry.resolve(&coverage.dataset)?;
    let descriptor = env.registry.descriptor(&handle)?;
    let capabilities = env.feed.inspect_source_capabilities(descriptor.source)?;
    let source = TushareHiveSource::new(descriptor.source, &root)
        .for_factor_history()
        .with_schema_map(capabilities.schema_map)
        .with_derived_fields(capabilities.derived_fields)
        .with_security_code_history(
            env.security_code_history(&coverage.source).cloned(),
            Some(as_of),
        )?;
    drop(capabilities.capabilities);
    let read = source.begin_bounded_read(window)?;
    let source = source.with_symbols(symbols.into_iter().collect());
    if read.len() != dates.len() {
        return Err(input_err("bounded source date axis differs"));
    }
    for (t, date) in dates.iter().enumerate() {
        let expected_ymd = Date::try_from(*date)
            .and_then(chrono::NaiveDate::try_from)
            .map_err(|e| input_err(format!("invalid bounded source trading date: {e}")))?
            .format("%Y%m%d")
            .to_string();
        if read.date(t) != Some(expected_ymd.as_str()) {
            return Err(input_err("bounded source trading date differs"));
        }
        let clean = env.feed.project_expr_corpus_batch(
            descriptor.source,
            handle,
            source.pull_bounded_date(&read, t)?,
        )?;
        let CleanRows::Numeric(rows) = clean.rows else {
            return Err(input_err("canonical source is not numeric"));
        };
        let mut seen = BTreeSet::new();
        for row in rows {
            let Some(&i) = instrument_index.get(&row.instrument) else {
                return Err(input_err(
                    "source returned an instrument outside its declared union",
                ));
            };
            if !seen.insert(row.instrument) {
                return Err(input_err("duplicate canonical instrument/date"));
            }
            for (field, value) in row.fields {
                if let Some(&f) = field_index.get(field.as_str()) {
                    let offset = f * cells + t * instruments.len() + i;
                    if value.is_infinite() {
                        return Err(input_err("infinite canonical observation"));
                    }
                    values[offset] = value;
                    missing[offset] = if value.is_nan() {
                        Some(row.missing.clone().unwrap_or(MissingReason::Missing))
                    } else {
                        None
                    };
                }
            }
        }
    }
    source.finish_bounded_read(&read)?;
    let received_at = read.received_at();
    drop(read);
    drop(source);
    drop(field_index);
    drop(instrument_index);
    let verification_grant = max_allocation_bytes - retained;
    verify_style_coverage_under_lease(
        env,
        coverage,
        required,
        coverage_window,
        verification_grant,
        &read_lease,
    )?;
    let source_version = DataVersion {
        dataset: handle,
        schema: SchemaVersion { major: 1, minor: 0 },
        fingerprint: coverage.content_fingerprint.clone(),
        created_at: received_at,
        supersedes: None,
    };
    let lineages = instruments
        .iter()
        .map(|id| PanelInputLineage::new(*id, fields.clone(), source_version.clone()))
        .collect();
    let core = PanelCore::try_new(fields.len(), dates, instruments, values, missing)?;
    let version = PanelVersion::try_new_for_axes_with_code_history(
        &env.registry,
        fields,
        lineages,
        as_of,
        calendar.lineage().clone(),
        None,
        PanelPriceBasis::Raw,
        core.dates(),
        core.instruments(),
        security_code_history.clone(),
    )?;
    let raw = Panel::try_new(core, vec![], version)?;
    let participation = participation
        .into_iter()
        .map(|(_, members)| {
            members
                .iter()
                .map(|s| crate::storage::sources::stable_instrument_id(s))
                .collect()
        })
        .collect();
    env.symbol_ids.extend(symbol_ids);
    Ok(AcquiredStyleInputs {
        raw,
        resolved_base,
        resolved_excludes: selection.sorted_excludes().to_vec(),
        source_version,
        participation,
        mask_fingerprint,
        observation_fingerprint: coverage.content_fingerprint.clone(),
        retained_allocation_bytes: retained + context_budget,
        read_lease,
        security_code_history,
    })
}
