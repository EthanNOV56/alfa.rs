//! CR-115 local bounded acquisition. Financial conversions remain in Feed;
//! price adjustment and version construction remain shared Data operations.
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::factor_coverage::DailyFactorCoverage;
use super::tushare::source::TushareHiveSource;
use super::tushare::state::FetchLock;
use super::*;
use alfars_core::temporal::{DateRange, Frequency, Timestamp, TradingDate, VisibilityCtx};

fn invalid(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: format!("bounded factor inputs: {}", reason.into()),
    }
}

#[test]
#[ignore = "requires retained genuine Data-ranked full-history geometry"]
fn data_ranked_history_allocation_real() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(".artifacts/research/full-period/ranked-union-geometry.json");
    let geometry: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let dates = geometry["unique_calendar_dates"].as_u64().unwrap() as usize;
    let assets = geometry["union_symbols"].as_u64().unwrap() as usize;
    let members = geometry["distinct_member_rows"].as_f64().unwrap() as usize;
    assert!(assets > 5000);
    let required =
        daily_factor_input_allocation(dates, assets, 7, members, 16 * 1024 * 1024 * 1024).unwrap();
    assert_eq!(
        daily_factor_input_allocation(dates, assets, 7, members, required).unwrap(),
        required
    );
    assert!(matches!(
        daily_factor_input_allocation(dates, assets, 7, members, required - 1),
        Err(DataError::ResourceLimit { .. })
    ));
    assert!(daily_factor_input_allocation(usize::MAX, assets, 7, members, u64::MAX).is_err());
    println!(
        "RANKED_HISTORY_RESOURCE dates={dates} assets={assets} membership_entries={members} fields=7 logical_bytes={required}; genuine geometry only, no allocated numerical plane"
    );
}

fn charge(cells: usize, fields: usize, extra: u64, cap: u64) -> Result<u64, DataError> {
    let bytes = cells
        .checked_mul(fields)
        .and_then(|n| {
            n.checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>())
        })
        .and_then(|n| (n as u64).checked_add(extra))
        .ok_or_else(|| invalid("allocation size overflow"))?;
    if bytes > cap {
        return Err(DataError::ResourceLimit {
            detail: format!("bounded factor inputs require {bytes} bytes; grant {cap}"),
        });
    }
    Ok(bytes)
}

/// Shared bound for projection scratch, adjusted outputs, and panel lineage.
/// The retained raw input owner is charged separately by the caller.
pub fn daily_factor_panel_allocation(
    dates: usize,
    instruments: usize,
    input_fields: usize,
    output_fields: usize,
    basis: PanelPriceBasis,
    cap: u64,
) -> Result<u64, DataError> {
    let cells = dates
        .checked_mul(instruments)
        .ok_or_else(|| invalid("panel axis overflow"))?;
    let simultaneous_fields = input_fields
        .checked_add(if basis == PanelPriceBasis::Raw {
            0
        } else {
            output_fields
        })
        .and_then(|fields| fields.checked_add(1))
        .ok_or_else(|| invalid("panel field accounting overflow"))?;
    let axes = dates
        .checked_add(instruments)
        .and_then(|count| count.checked_mul(1024))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| invalid("panel axis accounting overflow"))?;
    charge(cells, simultaneous_fields, axes, cap)
}

/// Shared planning/acquisition bound for dense slots and the union/membership
/// owner. Count actual member entries; historical membership is not always 300.
pub fn daily_factor_input_allocation(
    dates: usize,
    instruments: usize,
    fields: usize,
    membership_entries: usize,
    cap: u64,
) -> Result<u64, DataError> {
    let cells = dates
        .checked_mul(instruments)
        .ok_or_else(|| invalid("axis size overflow"))?;
    // Membership strings/trees coexist with the final ID sets at conversion;
    // per-instrument space includes lineage, symbol/index maps and field names.
    let extra = dates
        .checked_mul(256)
        .and_then(|n| n.checked_add(membership_entries.checked_mul(128)?))
        .and_then(|n| {
            n.checked_add(
                instruments.checked_mul(2048usize.checked_add(fields.checked_mul(128)?)?)?,
            )
        })
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| invalid("axis accounting overflow"))?;
    charge(cells, fields, extra, cap)
}

fn input_query_metadata(dates: usize, assets: usize, fields: usize) -> Result<u64, DataError> {
    super::factor_coverage::workspace_sum(&[
        65536,
        (dates as u64)
            .checked_mul(128)
            .ok_or_else(|| invalid("query dates overflow"))?,
        (assets as u64)
            .checked_mul(128)
            .ok_or_else(|| invalid("query union overflow"))?,
        (fields as u64)
            .checked_mul(2048)
            .ok_or_else(|| invalid("query fields overflow"))?,
    ])
}

fn input_workspace_phases(
    plan: &super::factor_coverage::CoverageRecheckPlan,
    input: u64,
    membership: u64,
    metadata: u64,
    partition: u64,
) -> Result<[(&'static str, u64); 5], DataError> {
    let sum = super::factor_coverage::workspace_sum;
    Ok([
        ("opening_coverage", sum(&[metadata, plan.peak])?),
        (
            "participation",
            sum(&[
                metadata,
                membership,
                plan.listing_peak
                    .max(sum(&[plan.listing_retained, plan.rank_peak])?),
            ])?,
        ),
        (
            "canonical_acquisition",
            sum(&[input, metadata, plan.canonical_peak])?.max(sum(&[input, partition])?),
        ),
        ("closing_coverage", sum(&[input, plan.peak])?),
        ("publication", input),
    ])
}

/// Admission for the separate replay membership pass, before dense inputs.
/// Strings/tree slots and the dependency-symbol index can overlap while the
/// dated membership map is consumed. Listing readers receive only the remainder.
pub fn research_membership_allocation(
    coverage: &DailyFactorCoverage,
    window: DateRange,
    cap: usize,
) -> Result<usize, DataError> {
    let (dates, members) = coverage
        .days
        .iter()
        .filter(|day| day.date >= window.start && day.date <= window.end)
        .try_fold((0usize, 0usize), |(dates, members), day| {
            Some((dates.checked_add(1)?, members.checked_add(day.members)?))
        })
        .ok_or_else(|| invalid("replay membership shape overflow"))?;
    let bytes = members
        .checked_mul(256)
        .and_then(|bytes| bytes.checked_add(dates.checked_mul(256)?))
        .and_then(|bytes| bytes.checked_add(coverage.symbols.len().checked_mul(2048)?))
        .ok_or_else(|| invalid("replay membership allowance overflow"))?;
    if bytes > cap {
        return Err(DataError::ResourceLimit {
            detail: format!("replay membership needs {bytes} bytes; grant {cap}"),
        });
    }
    Ok(bytes)
}

/// Immutable process-local owner. Keeping the read lease prevents the fetcher
/// from revising source observations while strict auxiliary roles are built.
pub struct DailyFactorInputs {
    raw: Panel,
    resolved_base: String,
    resolved_excludes: Vec<String>,
    source_version: DataVersion,
    pub participation: Vec<BTreeSet<InstrumentId>>,
    pub mask_fingerprint: String,
    pub observation_fingerprint: String,
    pub retained_allocation_bytes: u64,
    pub max_allocation_bytes: u64,
    read_lease: FetchLock,
    security_code_history: Option<super::SecurityCodeHistorySnapshot>,
}

struct DailyFactorScope {
    first: usize,
    end: usize,
    instruments: Vec<InstrumentId>,
    columns: Vec<usize>,
    mask_fingerprint: String,
}

impl DailyFactorInputs {
    pub fn security_code_history(&self) -> Option<&super::SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }
    pub fn read_lease(&self) -> &FetchLock {
        &self.read_lease
    }

    /// Release dense acquisition owners after their last projection without
    /// opening a revision race during the remaining strict Data validations.
    pub fn into_read_lease(self) -> FetchLock {
        self.read_lease
    }

    pub fn listing_lake(
        &self,
        env: &AssembledDataEnv,
        coverage: &DailyFactorCoverage,
        cap: usize,
    ) -> Result<super::universe::UniverseLake, DataError> {
        if self.security_code_history != coverage.security_code_history
            || self.security_code_history
                != env.code_history_snapshot(&coverage.source, coverage.research_as_of())?
        {
            return Err(invalid("listing acquisition code-history context differs"));
        }
        let lake = env.universe_lake_as_of(coverage.research_as_of())?;
        match &coverage.listing_source {
            None => Ok(lake),
            Some(source) => {
                let lake = lake
                    .with_listing_cutoff_under_lease(source.as_of, cap, &self.read_lease)
                    .map_err(|e| invalid(e.to_string()))?;
                if lake.listing_source() != Some(source) {
                    return Err(invalid("listing source changed"));
                }
                Ok(lake)
            }
        }
    }
    /// Authenticate the admitted historical prefix while retaining the same
    /// source read lease used by the extended feature preparation.
    pub fn verify_admitted_history(
        &self,
        env: &AssembledDataEnv,
        expected: &DailyFactorCoverage,
        cap: u64,
    ) -> Result<(), DataError> {
        if self.security_code_history != expected.security_code_history {
            return Err(invalid("admitted history code-history context differs"));
        }
        let (Some(first), Some(last)) = (expected.days.first(), expected.days.last()) else {
            return Err(invalid("admitted coverage is empty"));
        };
        let window = DateRange::new(first.date, last.date)
            .ok_or_else(|| invalid("admitted coverage window is invalid"))?;
        let required = expected
            .fields
            .iter()
            .map(|(name, field)| (name.clone(), field.unit.clone()))
            .collect();
        env.verify_daily_factor_coverage_planned(
            expected,
            &required,
            window,
            cap,
            &self.read_lease,
            "admitted_history",
        )
    }

    fn scope(
        &self,
        env: &AssembledDataEnv,
        window: DateRange,
    ) -> Result<DailyFactorScope, DataError> {
        self.bound_scope(&env.symbol_ids, window)
    }

    fn bound_scope(
        &self,
        symbols: &BTreeMap<u64, String>,
        window: DateRange,
    ) -> Result<DailyFactorScope, DataError> {
        if self.dates().last().map(|d| d.date()) != Some(window.end) {
            return Err(invalid(
                "execution window must be a nonempty calculation suffix",
            ));
        }
        self.window_scope(symbols, window)
    }

    fn window_scope(
        &self,
        symbols: &BTreeMap<u64, String>,
        window: DateRange,
    ) -> Result<DailyFactorScope, DataError> {
        let first = self
            .dates()
            .iter()
            .position(|d| d.date() == window.start)
            .ok_or_else(|| invalid("window start is off the calculation axis"))?;
        let end = self
            .dates()
            .iter()
            .position(|d| d.date() == window.end)
            .map(|i| i + 1)
            .filter(|end| *end > first)
            .ok_or_else(|| invalid("window end is off the calculation axis"))?;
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
            return Err(invalid("execution membership union is empty"));
        }
        let columns = instruments
            .iter()
            .map(|id| {
                self.instruments()
                    .binary_search(id)
                    .map_err(|_| invalid("execution member is absent from calculation union"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let symbol_by_id = instruments
            .iter()
            .map(|id| {
                symbols
                    .get(&id.as_u64())
                    .map(|symbol| (*id, symbol.as_str()))
                    .ok_or_else(|| invalid("execution symbol identity is absent"))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let participation = self.dates()[first..end]
            .iter()
            .zip(&self.participation[first..end])
            .map(|(date, members)| {
                let mut symbols = members
                    .iter()
                    .map(|id| symbol_by_id[id])
                    .collect::<Vec<_>>();
                symbols.sort_unstable();
                (date.date(), symbols)
            });
        let mask_fingerprint = super::universe::UniverseLake::participation_fingerprint_rows(
            &self.resolved_base,
            &self.resolved_excludes,
            participation,
        );
        Ok(DailyFactorScope {
            first,
            end,
            instruments,
            columns,
            mask_fingerprint,
        })
    }

    /// Exact subset projection while retaining the genuine Data read lease.
    pub fn research_execution_panel(
        &self,
        env: &AssembledDataEnv,
        fields: &[FieldName],
        basis: PanelPriceBasis,
        window: DateRange,
        instruments: &[InstrumentId],
        cap: u64,
    ) -> Result<Panel, DataError> {
        let mut scope = self.scope(env, window)?;
        if instruments.is_empty() || instruments.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "research execution instruments must be ordered and nonempty",
            ));
        }
        // The caller retains all actual inference members and source successors.
        // Every supplied market value still comes from this authenticated input.
        scope.columns = instruments
            .iter()
            .map(|id| {
                self.instruments().binary_search(id).map_err(|_| {
                    invalid("execution dependency absent from genuine calculation inputs")
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        scope.instruments = instruments.to_vec();
        self.panel_scope(&env.registry, fields, basis, false, cap, &scope)
    }

    /// Same genuine lineage as a raw execution panel without numerical planes.
    #[cfg(test)]
    pub fn research_execution_version(
        &self,
        env: &AssembledDataEnv,
        fields: &[FieldName],
        window: DateRange,
        instruments: &[InstrumentId],
        cap: usize,
    ) -> Result<PanelVersion, DataError> {
        // Reserve metadata and scope scratch before constructing either owner.
        // This is a diagnostic accessor, not a numerical panel or score importer.
        let calendar = self.raw.version().calendar();
        let calendar_bytes = alfars_core::resource::live_bytes(&(
            calendar.source(),
            calendar.market(),
            match calendar.kind() {
                CalendarKind::Trading => "trading",
                CalendarKind::Publication => "publication",
                CalendarKind::ConnectChannel => "connect_channel",
            },
            match calendar.version() {
                CalendarVersion::Official => "official",
                CalendarVersion::Forecast => "forecast",
            },
            calendar.published_at().micros(),
            calendar.rule_schema(),
            calendar.content_fingerprint(),
        ))
        .map_err(|error| invalid(error.to_string()))?;
        let required = alfars_core::resource::live_bytes(&(&self.source_version, fields))
            .map_err(|error| invalid(error.to_string()))?
            .checked_mul(self.instruments().len())
            .and_then(|n| n.checked_add(calendar_bytes))
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(self.dates().len().checked_mul(128)?))
            .and_then(|n| n.checked_add(self.instruments().len().checked_mul(4096)?))
            .and_then(|n| n.checked_add(2 * super::SNAPSHOT_OWNER_MAX_BYTES + 65536))
            .ok_or_else(|| invalid("metadata-only execution version overflow"))?;
        if required > cap {
            return Err(DataError::ResourceLimit {
                detail: format!("execution version metadata requires {required}; grant {cap}"),
            });
        }
        let mut scope = self.scope(env, window)?;
        if instruments.is_empty() || instruments.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "research execution instruments must be ordered and nonempty",
            ));
        }
        scope.columns = instruments
            .iter()
            .map(|id| {
                self.instruments().binary_search(id).map_err(|_| {
                    invalid("execution dependency absent from genuine calculation inputs")
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        scope.instruments = instruments.to_vec();
        let mut fields = fields.to_vec();
        let count = fields.len();
        fields.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        fields.dedup();
        if fields.is_empty() || fields.len() != count {
            return Err(invalid("empty or duplicate output fields"));
        }
        for field in &fields {
            self.raw.field_values(field)?;
        }
        self.version(
            &env.registry,
            fields.clone(),
            fields,
            PanelPriceBasis::Raw,
            false,
            &scope,
        )
    }

    /// Execution-only authentic seeds; any intervening hole still needs qualification.
    pub fn research_close_seed_window(
        &self,
        window: DateRange,
        instruments: &[InstrumentId],
    ) -> Result<DateRange, DataError> {
        self.close_seed_window(window, instruments, true)
    }

    /// Future unheld dependencies need no invented pre-listing quote.
    pub fn research_available_close_seed_window(
        &self,
        window: DateRange,
        instruments: &[InstrumentId],
    ) -> Result<DateRange, DataError> {
        self.close_seed_window(window, instruments, false)
    }

    fn close_seed_window(
        &self,
        window: DateRange,
        instruments: &[InstrumentId],
        require_all: bool,
    ) -> Result<DateRange, DataError> {
        let anchor = self
            .dates()
            .iter()
            .position(|d| d.date() == window.start)
            .ok_or_else(|| invalid("execution anchor absent from leased history"))?;
        let close = self.raw.field_values(&FieldName::new("close"))?;
        let missing = self.raw.field_missing(&FieldName::new("close"))?;
        let n = self.instruments().len();
        let mut first = anchor;
        for id in instruments {
            let i = self
                .instruments()
                .binary_search(id)
                .map_err(|_| invalid("execution seed instrument absent"))?;
            let seed = (0..=anchor).rev().find(|t| missing[t * n + i].is_none());
            let Some(seed) = seed else {
                if require_all {
                    return Err(invalid(format!("no authentic prior close seed for {id:?}")));
                }
                continue;
            };
            if !close[seed * n + i].is_finite() || close[seed * n + i] <= 0.0 {
                return Err(invalid(format!(
                    "invalid authentic prior close seed for {id:?}"
                )));
            }
            first = first.min(seed);
        }
        DateRange::new(self.dates()[first].date(), window.end)
            .ok_or_else(|| invalid("invalid seeded execution window"))
    }

    /// CR-147: a leased raw window, adjusted only after its exact projection.
    pub fn research_window_panel(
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
            return Err(invalid("history instruments must be ordered and nonempty"));
        }
        scope.columns = instruments
            .iter()
            .map(|id| {
                self.instruments()
                    .binary_search(id)
                    .map_err(|_| invalid("history dependency absent from leased inputs"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        scope.instruments = instruments.to_vec();
        self.panel_scope(&env.registry, fields, basis, false, cap, &scope)
    }

    pub fn research_index_close(
        &self,
        env: &AssembledDataEnv,
        source: &str,
        dates: &[TradingDate],
        cap: u64,
    ) -> Result<super::ResearchIndexClose, DataError> {
        if self.raw.version().calendar().source() != source {
            return Err(invalid(
                "benchmark source differs from leased market source",
            ));
        }
        if self.security_code_history
            != env.code_history_snapshot(source, Some(self.raw.version().as_of()))?
        {
            return Err(invalid("benchmark code-history context differs"));
        }
        super::research_index::read_index_close(env, source, dates, self.raw.version().as_of(), cap)
    }

    fn full_scope(&self) -> DailyFactorScope {
        DailyFactorScope {
            first: 0,
            end: self.dates().len(),
            instruments: self.instruments().to_vec(),
            columns: (0..self.instruments().len()).collect(),
            mask_fingerprint: self.mask_fingerprint.clone(),
        }
    }

    /// Use the runtime adjustment owner separately for both strict price roles.
    /// Aggregate field availability cannot prove per-instrument anchor validity.
    pub fn validate_execution_prices(
        &self,
        env: &AssembledDataEnv,
        window: DateRange,
    ) -> Result<(), DataError> {
        let scope = self.scope(env, window)?;
        let cap = self
            .max_allocation_bytes
            .checked_sub(self.retained_allocation_bytes)
            .ok_or_else(|| invalid("retained inputs exceed the allocation cap"))?;
        for field in ["close", "vwap"] {
            self.panel_scope(
                &env.registry,
                &[FieldName::new(field)],
                PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::FirstValid,
                },
                false,
                cap,
                &scope,
            )?;
        }
        Ok(())
    }

    /// Project raw Expr output; Lab applies the existing lag only afterwards.
    /// The projected input identity commits the full parent and participation,
    /// including warm-up-only dates and instruments, as a Data-owned contract.
    pub fn project_factor(
        &self,
        env: &AssembledDataEnv,
        raw: &PanelCore,
        parent: &PanelVersion,
        mask: Option<&str>,
        window: DateRange,
        cap: u64,
    ) -> Result<(PanelCore, PanelVersion, String), DataError> {
        self.project_factor_bound(
            &env.registry,
            &env.symbol_ids,
            raw,
            parent,
            mask,
            window,
            cap,
        )
    }

    /// The same projection with immutable authorities, never a shared live Feed.
    #[allow(clippy::too_many_arguments)]
    pub fn project_factor_bound(
        &self,
        registry: &DatasetRegistry,
        symbols: &BTreeMap<u64, String>,
        raw: &PanelCore,
        parent: &PanelVersion,
        mask: Option<&str>,
        window: DateRange,
        cap: u64,
    ) -> Result<(PanelCore, PanelVersion, String), DataError> {
        // Parent comparison constructs one temporary native version; the
        // returned projection owns another. Reserve both before either clone.
        let context_bytes = if self.security_code_history.is_some() {
            2 * super::security_code_history::SNAPSHOT_OWNER_MAX_BYTES as u64
        } else {
            0
        };
        let cap = cap
            .checked_sub(context_bytes)
            .ok_or_else(|| DataError::ResourceLimit {
                detail: "factor projection code-history owners exceed grant".into(),
            })?;
        if raw.shape().0 != 1
            || raw.dates() != self.dates()
            || raw.instruments() != self.instruments()
            || mask != Some(self.mask_fingerprint.as_str())
            || parent
                != &self.version(
                    registry,
                    parent.fields().to_vec(),
                    parent.fields().to_vec(),
                    PanelPriceBasis::Raw,
                    true,
                    &self.full_scope(),
                )?
        {
            return Err(invalid(
                "factor projection parent differs from prepared calculation inputs",
            ));
        }
        let scope = self.bound_scope(symbols, window)?;
        let dates = &self.dates()[scope.first..scope.end];
        let cells = dates
            .len()
            .checked_mul(scope.instruments.len())
            .ok_or_else(|| invalid("projection axis overflow"))?;
        let original_cells = self
            .dates()
            .len()
            .checked_mul(self.instruments().len())
            .and_then(|n| n.checked_add(cells))
            .ok_or_else(|| invalid("projection size overflow"))?;
        charge(
            original_cells,
            1,
            1024 * (self.dates().len() + self.instruments().len()) as u64,
            cap,
        )?;
        let (values, missing) =
            self.project_channel(raw.channel_values(0)?, raw.channel_missing(0)?, &scope);
        let core = PanelCore::try_new(
            1,
            dates.to_vec(),
            scope.instruments.clone(),
            values,
            missing,
        )?;
        let mut hasher = Sha256::new();
        for part in [
            "daily-factor-projection.v1",
            parent.fingerprint(),
            &self.observation_fingerprint,
            &self.mask_fingerprint,
            &scope.mask_fingerprint,
        ] {
            hasher.update((part.len() as u64).to_be_bytes());
            hasher.update(part.as_bytes());
        }
        // PanelVersion also commits the selected axes below; the parent
        // fingerprint already commits full calculation axes and field lineage.
        let universe = Some(PoolSnapshotVersion::ExplicitContract {
            fingerprint: format!("{:x}", hasher.finalize()),
        });
        if parent.security_code_history() != self.security_code_history.as_ref() {
            return Err(invalid("projection parent code-history context differs"));
        }
        let version = PanelVersion::try_new_for_axes_with_code_history(
            registry,
            parent.fields().to_vec(),
            parent
                .inputs()
                .iter()
                .filter(|i| scope.instruments.binary_search(&i.instrument()).is_ok())
                .cloned()
                .collect(),
            parent.as_of(),
            parent.calendar().clone(),
            universe,
            PanelPriceBasis::Raw,
            dates,
            &scope.instruments,
            self.security_code_history.clone(),
        )?;
        Ok((core, version, scope.mask_fingerprint))
    }

    fn project_channel(
        &self,
        values: &[f64],
        missing: &[Option<MissingReason>],
        scope: &DailyFactorScope,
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
        scope: &DailyFactorScope,
    ) -> Result<PanelVersion, DataError> {
        let universe = if with_universe {
            Some(PoolSnapshotVersion::ExplicitContract {
                fingerprint: super::pool::pool_contract_fingerprint(&PoolContract {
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

    pub fn panel_for_spec(
        &self,
        env: &AssembledDataEnv,
        visibility: &VisibilityCtx,
        calendar: &BoundCalendar,
        spec: &PanelSpec,
        cap: u64,
    ) -> Result<Panel, DataError> {
        visibility
            .check_query_point(&spec.as_of)
            .map_err(|e| invalid(format!("panel visibility: {e}")))?;
        let dates = calendar
            .semantics()
            .trading_days_in(spec.window)
            .into_iter()
            .filter(|d| visibility.admits_day(*d))
            .collect::<Vec<_>>();
        let scope = self.scope(env, spec.window)?;
        let ids = spec
            .inputs
            .iter()
            .map(|input| input.instrument())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let requested_fields: BTreeSet<String> =
            super::panel::required_physical_input_fields(&spec.output_fields, spec.price_basis)
                .into_iter()
                .map(|field| field.as_str().to_string())
                .collect();
        if dates != self.dates()[scope.first..scope.end]
            || ids != scope.instruments
            || spec.as_of != self.raw.version().as_of()
            || spec.frequency != Frequency::D1
            || spec.market != "CN"
            || spec.usage != Usage::Research
            || calendar.lineage() != self.raw.version().calendar()
            || spec
                .inputs
                .iter()
                .any(|i| i.dataset() != self.source_version.dataset)
            || spec.inputs.len() != ids.len()
            || spec.inputs.iter().any(|input| {
                input
                    .fields()
                    .iter()
                    .map(|field| field.as_str().to_string())
                    .collect::<BTreeSet<_>>()
                    != requested_fields
            })
        {
            return Err(invalid(
                "requested PanelSpec differs from the prepared Data scope",
            ));
        }
        if let Some(universe) = &spec.universe {
            let expected = PoolContract {
                base: PoolBase::Explicit(ids),
                include_delisted: false,
                permission_floor: Permission::Full,
                mask_fingerprint: Some(scope.mask_fingerprint.clone()),
            };
            if super::pool::pool_contract_fingerprint(universe)?
                != super::pool::pool_contract_fingerprint(&expected)?
            {
                return Err(invalid(
                    "requested universe differs from the prepared Data scope",
                ));
            }
        }
        self.panel_scope(
            &env.registry,
            &spec.output_fields,
            spec.price_basis,
            spec.universe.is_some(),
            cap,
            &scope,
        )
    }

    pub fn dates(&self) -> &[TradingDate] {
        self.raw.dates()
    }
    pub fn research_cache_identity(&self) -> (&str, &str, &str) {
        (
            self.raw.version().fingerprint(),
            &self.observation_fingerprint,
            &self.mask_fingerprint,
        )
    }
    pub fn research_cache_axes(
        &self,
        symbols: &BTreeMap<u64, String>,
        window: DateRange,
    ) -> Result<(Vec<TradingDate>, Vec<InstrumentId>), DataError> {
        let scope = self.bound_scope(symbols, window)?;
        Ok((
            self.dates()[scope.first..scope.end].to_vec(),
            scope.instruments,
        ))
    }
    pub fn instruments(&self) -> &[InstrumentId] {
        self.raw.instruments()
    }

    // The production worker uses panel_bound; only the serial oracle needs
    // the environment-taking adapter now.
    #[cfg(test)]
    pub fn panel(
        &self,
        env: &AssembledDataEnv,
        output_fields: &[FieldName],
        basis: PanelPriceBasis,
        with_universe: bool,
        max_allocation_bytes: u64,
    ) -> Result<Panel, DataError> {
        self.panel_bound(
            &env.registry,
            output_fields,
            basis,
            with_universe,
            max_allocation_bytes,
        )
    }

    /// Prepared Data and its registry can be borrowed without sharing DataSource.
    pub fn panel_bound(
        &self,
        registry: &DatasetRegistry,
        output_fields: &[FieldName],
        basis: PanelPriceBasis,
        with_universe: bool,
        max_allocation_bytes: u64,
    ) -> Result<Panel, DataError> {
        self.panel_scope(
            registry,
            output_fields,
            basis,
            with_universe,
            max_allocation_bytes,
            &self.full_scope(),
        )
    }

    fn panel_scope(
        &self,
        registry: &DatasetRegistry,
        output_fields: &[FieldName],
        basis: PanelPriceBasis,
        with_universe: bool,
        max_allocation_bytes: u64,
        scope: &DailyFactorScope,
    ) -> Result<Panel, DataError> {
        let _source_lease = &self.read_lease;
        let mut fields = output_fields.to_vec();
        fields.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        fields.dedup();
        if fields.is_empty() || fields.len() != output_fields.len() {
            return Err(invalid("empty or duplicate output fields"));
        }
        let input_fields = super::panel::required_physical_input_fields(&fields, basis);
        let dates = &self.dates()[scope.first..scope.end];
        let cells = dates
            .len()
            .checked_mul(scope.instruments.len())
            .ok_or_else(|| invalid("axis overflow"))?;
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
                    super::security_code_history::SNAPSHOT_OWNER_MAX_BYTES as u64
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
        let (values, missing) = super::pool::apply_panel_price_basis(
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
}

impl AssembledDataEnv {
    pub fn materialize_daily_factor_inputs(
        &mut self,
        coverage: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
    ) -> Result<DailyFactorInputs, DataError> {
        self.materialize_research_execution_inputs(
            coverage,
            required,
            window,
            as_of,
            visibility,
            max_allocation_bytes,
            &BTreeSet::new(),
        )
    }

    /// Registered merger dependencies extend the genuine market axis without
    /// joining the historical universe or receiving model predictions.
    #[allow(clippy::too_many_arguments)]
    pub fn materialize_research_execution_inputs(
        &mut self,
        coverage: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
        successors: &BTreeSet<String>,
    ) -> Result<DailyFactorInputs, DataError> {
        self.materialize_research_execution_inputs_with_histories(
            coverage,
            required,
            window,
            as_of,
            visibility,
            max_allocation_bytes,
            successors,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn materialize_research_execution_inputs_with_histories(
        &mut self,
        coverage: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
        successors: &BTreeSet<String>,
        histories: &[&DailyFactorCoverage],
    ) -> Result<DailyFactorInputs, DataError> {
        self.materialize_research_execution_inputs_mode(
            coverage,
            required,
            window,
            as_of,
            visibility,
            max_allocation_bytes,
            successors,
            histories,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_research_execution_inputs_mode(
        &mut self,
        coverage: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
        successors: &BTreeSet<String>,
        histories: &[&DailyFactorCoverage],
        planned: bool,
    ) -> Result<DailyFactorInputs, DataError> {
        visibility
            .check_query_point(&as_of)
            .map_err(|e| invalid(format!("visibility: {e}")))?;
        let total_allocation_bytes = max_allocation_bytes;
        // Coverage recheck, query, validation snapshot, retained inputs owner
        // and retained raw PanelVersion can coexist at publication.
        let context_budget = self.code_history_budget(&coverage.source, 5, max_allocation_bytes)?;
        let max_allocation_bytes = max_allocation_bytes - context_budget;
        let security_code_history = self.code_history_snapshot(&coverage.source, Some(as_of))?;
        if security_code_history != coverage.security_code_history {
            return Err(invalid(
                "input code-history context differs from admitted coverage",
            ));
        }
        if security_code_history.is_some()
            && super::security_code_history::inclusive_research_cutoff(visibility)? != as_of
        {
            return Err(invalid(
                "code-history visibility differs from inclusive input cutoff",
            ));
        }
        let root = Path::new(
            self.tushare_roots
                .get(&coverage.source)
                .ok_or_else(|| invalid("configured source is absent"))?,
        );
        let read_lease =
            FetchLock::acquire(root).map_err(|e| invalid(format!("source is busy: {e}")))?;
        let calendar = self.bound_calendar()?;
        if calendar.lineage().source() != coverage.source
            || window.end > calendar.semantics().trading_date_of(&as_of).date()
        {
            return Err(invalid("calendar or observation cutoff differs"));
        }
        let dates = calendar
            .semantics()
            .trading_days_in(window)
            .into_iter()
            .filter(|date| visibility.admits_day(*date))
            .collect::<Vec<_>>();
        if dates.is_empty() {
            return Err(invalid("empty calculation axis"));
        }
        let (Some(first_day), Some(last_day)) = (coverage.days.first(), coverage.days.last())
        else {
            return Err(invalid("empty coverage"));
        };
        let coverage_window = DateRange::new(first_day.date, last_day.date)
            .ok_or_else(|| invalid("coverage range"))?;
        let mut admitted_members = 0usize;
        for date in &dates {
            let day = coverage
                .days
                .binary_search_by_key(&date.date(), |day| day.date)
                .ok()
                .map(|i| &coverage.days[i])
                .ok_or_else(|| invalid("calculation date is outside admitted coverage"))?;
            admitted_members = admitted_members
                .checked_add(day.members)
                .ok_or_else(|| invalid("admitted membership overflow"))?;
        }
        let admitted_symbols = coverage
            .symbols
            .iter()
            .chain(successors.iter())
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        let input_upper = daily_factor_input_allocation(
            dates.len(),
            admitted_symbols.len(),
            required.len(),
            admitted_members,
            max_allocation_bytes,
        )?;
        let membership_upper = daily_factor_input_allocation(
            dates.len(),
            admitted_symbols.len(),
            0,
            admitted_members,
            max_allocation_bytes,
        )?;
        let query_metadata =
            input_query_metadata(dates.len(), admitted_symbols.len(), required.len())?;
        if planned {
            let planning_grant = max_allocation_bytes
                .checked_sub(query_metadata)
                .ok_or_else(|| invalid("input planning metadata exceeds grant"))?;
            let plan =
                self.coverage_recheck_plan(coverage, required, planning_grant, &read_lease)?;
            let sum = super::factor_coverage::workspace_sum;
            let admit = super::factor_coverage::workspace_admit;
            for (phase, minimum) in input_workspace_phases(
                &plan,
                input_upper,
                membership_upper,
                query_metadata,
                coverage.largest_partition_allocation_bytes,
            )? {
                eprintln!(
                    "INPUT_WORKSPACE phase={phase} total={total_allocation_bytes} outer_context={context_budget} input={input_upper} membership={membership_upper} query_metadata={query_metadata} minimum={minimum} grant={max_allocation_bytes} slack={}",
                    i128::from(max_allocation_bytes) - i128::from(minimum)
                );
                admit(phase, minimum, max_allocation_bytes)?;
            }
            for (ordinal, history) in histories.iter().enumerate() {
                let fields = history
                    .fields
                    .iter()
                    .map(|(name, field)| (name.clone(), field.unit.clone()))
                    .collect();
                let history_plan =
                    self.coverage_recheck_plan(history, &fields, planning_grant, &read_lease)?;
                let minimum = sum(&[input_upper, history_plan.peak])?;
                let phase = match ordinal {
                    0 => "origin_history".to_owned(),
                    1 => "frozen_history".to_owned(),
                    _ => format!("history_{ordinal}"),
                };
                eprintln!(
                    "INPUT_WORKSPACE phase={phase} input={input_upper} nested_context={} minimum={minimum} grant={max_allocation_bytes} slack={}",
                    history_plan.context,
                    i128::from(max_allocation_bytes) - i128::from(minimum)
                );
                admit(&phase, minimum, max_allocation_bytes)?;
            }
            self.verify_daily_factor_coverage_with_plan(
                coverage,
                required,
                coverage_window,
                max_allocation_bytes - query_metadata,
                &read_lease,
                "opening_coverage",
                &plan,
            )?;
        } else {
            self.verify_daily_factor_coverage_under_lease(
                coverage,
                required,
                coverage_window,
                max_allocation_bytes,
                &read_lease,
            )?;
        }
        let lake = self.universe_lake_as_of(Some(as_of))?;
        let selection = lake
            .resolve_selection(&coverage.universe)
            .map_err(|e| invalid(e.to_string()))?;
        let lake = if let Some(source) = &coverage.listing_source {
            if source.as_of != as_of {
                return Err(invalid("listing research cutoff differs"));
            }
            let lake = if planned {
                lake.with_listing_cutoff_planned(
                    as_of,
                    (max_allocation_bytes - membership_upper - query_metadata) as usize,
                    &read_lease,
                )
            } else {
                lake.with_listing_cutoff_under_lease(
                    as_of,
                    (max_allocation_bytes / 8) as usize,
                    &read_lease,
                )
            }
            .map_err(|e| invalid(e.to_string()))?;
            if lake.listing_source() != Some(source) {
                return Err(invalid("listing source changed"));
            }
            lake
        } else if selection.sorted_excludes().is_empty() {
            lake
        } else {
            return Err(invalid(
                "age-filtered materialization lacks listing evidence",
            ));
        };
        let resolved_base = selection.resolved_base().to_owned();
        if resolved_base == "free_cap_top(4000)" {
            super::factor_coverage::ranked_members_budget(
                root,
                &dates.iter().map(|d| d.date()).collect::<Vec<_>>(),
                if planned {
                    0
                } else {
                    dates
                        .len()
                        .checked_mul(4000)
                        .ok_or_else(|| invalid("rank axis overflow"))?
                },
                max_allocation_bytes
                    .checked_sub(lake.listing_retained_bytes() as u64)
                    .and_then(|v| {
                        v.checked_sub(if planned {
                            membership_upper + query_metadata
                        } else {
                            0
                        })
                    })
                    .ok_or_else(|| invalid("listing context exceeds participation grant"))?,
            )?;
        }
        let participation = lake
            .participation(
                &resolved_base,
                selection.sorted_excludes(),
                &dates.iter().map(|d| d.date()).collect::<Vec<_>>(),
            )
            .map_err(|e| invalid(e.to_string()))?;
        let mask_fingerprint = super::universe::UniverseLake::participation_fingerprint(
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
        if planned
            && (symbols
                .iter()
                .any(|symbol| !admitted_symbols.contains(symbol.as_str()))
                || participation
                    .iter()
                    .map(|(_, members)| members.len())
                    .sum::<usize>()
                    > admitted_members)
        {
            return Err(invalid("actual input geometry exceeds admitted coverage"));
        }
        drop(admitted_symbols);
        super::security_code_history::validate_context_symbols(
            security_code_history.as_ref(),
            &symbols,
        )?;
        let instruments = symbols
            .iter()
            .map(|s| super::sources::stable_instrument_id(s))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let symbol_ids = symbols
            .iter()
            .map(|s| (super::sources::stable_instrument_id(s).as_u64(), s.clone()))
            .collect::<BTreeMap<_, _>>();
        if symbol_ids.len() != symbols.len()
            || symbol_ids
                .iter()
                .any(|(id, symbol)| self.symbol_ids.get(id).is_some_and(|prior| prior != symbol))
        {
            return Err(invalid(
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
            .ok_or_else(|| invalid("axis size overflow"))?;
        let membership_entries = participation.iter().try_fold(0usize, |n, (_, members)| {
            n.checked_add(members.len())
                .ok_or_else(|| invalid("membership size overflow"))
        })?;
        let retained = daily_factor_input_allocation(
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
                detail: "input planes plus one canonical source partition exceed the frozen cap"
                    .into(),
            });
        }
        let mut values = vec![f64::NAN; cells * fields.len()];
        let mut missing = vec![Some(MissingReason::Missing); cells * fields.len()];
        let handle = self.registry.resolve(&coverage.dataset)?;
        let descriptor = self.registry.descriptor(&handle);
        let capabilities = self.feed.inspect_source_capabilities(descriptor.source)?;
        let source = TushareHiveSource::new(descriptor.source, root)
            .for_factor_history()
            .with_schema_map(capabilities.schema_map)
            .with_derived_fields(capabilities.derived_fields)
            .with_security_code_history(
                self.security_code_history(&coverage.source).cloned(),
                Some(as_of),
            )?;
        drop(capabilities.capabilities);
        // I-46 permits historical members without lake rows. Match coverage's
        // whole-product validation before applying the historical row filter.
        let read = source.begin_bounded_read(window)?;
        let source = source.with_symbols(symbols.into_iter().collect());
        if read.len() != dates.len() {
            return Err(invalid("bounded source date axis differs"));
        }
        for (t, date) in dates.iter().enumerate() {
            if read.date(t) != Some(date.date().as_naive().format("%Y%m%d").to_string().as_str()) {
                return Err(invalid("bounded source trading date differs"));
            }
            let clean = self.feed.project_expr_corpus_batch(
                descriptor.source,
                handle,
                source.pull_bounded_date(&read, t)?,
            )?;
            let CleanRows::Numeric(rows) = clean.rows else {
                return Err(invalid("canonical source is not numeric"));
            };
            let mut seen = BTreeSet::new();
            for row in rows {
                let Some(&i) = instrument_index.get(&row.instrument) else {
                    return Err(invalid(
                        "source returned an instrument outside its declared union",
                    ));
                };
                if !seen.insert(row.instrument) {
                    return Err(invalid("duplicate canonical instrument/date"));
                }
                for (field, value) in row.fields {
                    if let Some(&f) = field_index.get(field.as_str()) {
                        let offset = f * cells + t * instruments.len() + i;
                        if value.is_infinite() {
                            return Err(invalid("infinite canonical observation"));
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
        // Closing identity checks decode the selected current/PIT index pair.
        // The dense input owner is already live, so only its remaining grant
        // is available to that check.
        let verification_grant = max_allocation_bytes - retained;
        if planned {
            self.verify_daily_factor_coverage_planned(
                coverage,
                required,
                coverage_window,
                verification_grant,
                &read_lease,
                "closing_coverage",
            )?;
        } else {
            self.verify_daily_factor_coverage_under_lease(
                coverage,
                required,
                coverage_window,
                verification_grant,
                &read_lease,
            )?;
        }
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
            &self.registry,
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
                    .map(|s| super::sources::stable_instrument_id(s))
                    .collect()
            })
            .collect();
        self.symbol_ids.extend(symbol_ids);
        Ok(DailyFactorInputs {
            raw,
            resolved_base,
            source_version,
            participation,
            mask_fingerprint,
            observation_fingerprint: coverage.content_fingerprint.clone(),
            retained_allocation_bytes: retained + context_budget,
            max_allocation_bytes: total_allocation_bytes,
            read_lease,
            security_code_history,
            resolved_excludes: selection.sorted_excludes().to_vec(),
        })
    }
}

#[test]
#[ignore = "requires the genuine campaign configuration, code history and retained TuShare sources"]
fn native_coverage_workspace_real() {
    use crate::factor_coverage::tests::REAL_LAKE;
    use crate::universe::UniverseDefinition;
    use alfars_core::temporal::{Date, ResearchCtx, ResearchCutoff};
    let _serial = REAL_LAKE.lock().unwrap();
    let config =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_RANKED_CATALOG_CONFIG").unwrap());
    let mut config = crate::load_config(&config).unwrap();
    assert_eq!(config.sources.len(), 1);
    assert_eq!(config.sources[0].name, "tushare_daily");
    // Same admitted authority as the existing genuine native campaign setup.
    config.sources[0].params.insert(
        "security_code_history".into(),
        std::env::var("ALFARS_CODE_HISTORY_MANIFEST").unwrap(),
    );
    config.sources[0].params.insert(
        "security_code_history_sha256".into(),
        "cb3f466a3e4c9667539f7a9917bf18b082ad21174d26013ee5c8199608afbe29".into(),
    );
    let mut env = crate::assemble(&config).unwrap();
    // Bind the genuine retained campaign cutoff, without a second calendar literal.
    let campaign_path = std::env::var_os("ALFARS_TEST_WORKSPACE_CAMPAIGN_EVIDENCE").unwrap();
    let campaign: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&campaign_path).unwrap()).unwrap();
    let cutoff = Timestamp::from_micros(
        campaign["source_seams"]["exclusive_cutoff_micros"]
            .as_u64()
            .unwrap(),
    );
    let as_of = Timestamp::from_micros(
        campaign["source_seams"]["inclusive_data_cutoff_micros"]
            .as_u64()
            .unwrap(),
    );
    assert_eq!(as_of.micros().checked_add(1), Some(cutoff.micros()));
    let visibility = VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::Instant(cutoff), 0));
    let lake = env.universe_lake_as_of(Some(as_of)).unwrap();
    let universe = UniverseDefinition {
        name: "native-workspace-real".into(),
        base_alias: "free_cap_top(4000)".into(),
        base: "free_cap_top(4000)".into(),
        excludes: vec!["listed_lt:2y".into()],
        axis_fingerprint: lake.axis_fingerprint().unwrap(),
        ingredients: lake.ingredient_fingerprints("free_cap_top(4000)").unwrap(),
    };
    drop(lake);
    let required = BTreeMap::from([
        ("open".into(), "CNY".into()),
        ("close".into(), "CNY".into()),
        ("vwap".into(), "CNY".into()),
        ("adj_factor".into(), "1".into()),
    ]);
    let window = DateRange::new(
        Date::from_civil(2011, 1, 4).unwrap(),
        Date::from_civil(2011, 1, 6).unwrap(),
    )
    .unwrap();
    let origin_window =
        DateRange::new(window.start, Date::from_civil(2011, 1, 7).unwrap()).unwrap();
    let historical_window =
        DateRange::new(window.start, Date::from_civil(2011, 1, 21).unwrap()).unwrap();
    let origin_fields = BTreeMap::from([
        ("close".into(), "CNY".into()),
        ("adj_factor".into(), "1".into()),
    ]);
    let mut historical_fields = required.clone();
    historical_fields.insert("prev_close".into(), "CNY".into());
    let sufficient = 8 * 1024 * 1024 * 1024;
    let coverage = env
        .daily_factor_coverage_as_of(&universe, &required, window, sufficient, as_of)
        .unwrap();
    let origin_history = env
        .daily_factor_coverage_as_of(&universe, &origin_fields, origin_window, sufficient, as_of)
        .unwrap();
    let frozen_history = env
        .daily_factor_coverage_as_of(
            &universe,
            &historical_fields,
            historical_window,
            sufficient,
            as_of,
        )
        .unwrap();
    assert!(
        coverage.security_code_history.is_some(),
        "campaign code-history configuration is required"
    );
    let root = env.strict_tushare_root(&coverage.source).unwrap();
    let lease = FetchLock::acquire(&root).unwrap();
    let outer = env
        .code_history_budget(&coverage.source, 5, sufficient)
        .unwrap();
    let plan = env
        .coverage_recheck_plan(&coverage, &required, sufficient - outer, &lease)
        .unwrap();
    let origin_plan = env
        .coverage_recheck_plan(&origin_history, &origin_fields, sufficient - outer, &lease)
        .unwrap();
    let frozen_plan = env
        .coverage_recheck_plan(
            &frozen_history,
            &historical_fields,
            sufficient - outer,
            &lease,
        )
        .unwrap();
    let members = coverage.days.iter().map(|day| day.members).sum();
    let input = daily_factor_input_allocation(
        coverage.days.len(),
        coverage.symbols.len(),
        required.len(),
        members,
        sufficient,
    )
    .unwrap();
    let membership = daily_factor_input_allocation(
        coverage.days.len(),
        coverage.symbols.len(),
        0,
        members,
        sufficient,
    )
    .unwrap();
    let metadata =
        input_query_metadata(coverage.days.len(), coverage.symbols.len(), required.len()).unwrap();
    let phases = input_workspace_phases(
        &plan,
        input,
        membership,
        metadata,
        coverage.largest_partition_allocation_bytes,
    )
    .unwrap();
    let acquisition_minimum = phases.iter().map(|(_, bytes)| *bytes).max().unwrap();
    let origin_minimum = input + origin_plan.peak;
    let frozen_minimum = input + frozen_plan.peak;
    assert!(
        frozen_minimum > acquisition_minimum.max(origin_minimum),
        "the distinct second history must exercise the late-history limiting phase: {phases:?}, {origin_plan:?}, {frozen_plan:?}"
    );
    let exact = outer + acquisition_minimum.max(origin_minimum).max(frozen_minimum);
    assert!(exact <= sufficient);
    let symbols = coverage.symbols.iter().cloned().collect();
    let execution = super::factor_state::execution_listing_dates(
        &root,
        &coverage.observation_versions["stock_basic"],
        Some(as_of.micros()),
        &coverage.source,
        &symbols,
        plan.execution_peak,
        true,
        env.security_code_history(&coverage.source)
            .map(AsRef::as_ref),
    )
    .unwrap();
    let supplement = execution
        .historical
        .as_ref()
        .expect("genuine primary-missing supplement is required");
    assert!(!supplement.dates.is_empty());
    assert!(execution.retained_bytes <= plan.execution_retained);
    assert!(execution.peak_bytes <= plan.execution_peak);
    println!(
        "NATIVE_WORKSPACE_SUPPLEMENT records={} symbols={:?} retained={} peak={} old_plus_reopen={} snapshot={} window={window:?} source={} cutoff={} observation={}",
        supplement.dates.len(),
        supplement
            .dates
            .iter()
            .map(|d| &d.symbol)
            .collect::<Vec<_>>(),
        execution.retained_bytes,
        execution.peak_bytes,
        execution.retained_bytes + plan.execution_peak,
        supplement.content_fingerprint,
        coverage.content_fingerprint,
        supplement.run_cutoff_micros,
        supplement.latest_observation_micros
    );
    drop(execution);
    // Exact recheck admission executes the actual listing/index open and close.
    env.verify_daily_factor_coverage_planned(
        &coverage,
        &required,
        window,
        plan.peak,
        &lease,
        "focused_exact",
    )
    .unwrap();
    let short = env.verify_daily_factor_coverage_planned(
        &coverage,
        &required,
        window,
        plan.peak - 1,
        &lease,
        "focused_short",
    );
    assert!(matches!(short, Err(DataError::ResourceLimit { .. })));
    drop(lease);

    // These routes share this binary's financial implementation; historical
    // before-source equivalence remains an independent source-review claim.
    let old = env
        .materialize_research_execution_inputs_mode(
            &coverage,
            &required,
            window,
            as_of,
            &visibility,
            sufficient,
            &BTreeSet::new(),
            &[],
            false,
        )
        .unwrap();
    let old_dates = old.dates().to_vec();
    let old_instruments = old.instruments().to_vec();
    let old_version = old.raw.version().fingerprint().to_owned();
    let old_mask = old.mask_fingerprint.clone();
    let old_participation = old.participation.clone();
    let old_values = required
        .keys()
        .map(|name| {
            let field = FieldName::new(name);
            (
                old.raw.field_values(&field).unwrap().to_vec(),
                old.raw.field_missing(&field).unwrap().to_vec(),
            )
        })
        .collect::<Vec<_>>();
    drop(old);
    let short = env.materialize_research_execution_inputs_with_histories(
        &coverage,
        &required,
        window,
        as_of,
        &visibility,
        exact - 1,
        &BTreeSet::new(),
        &[&origin_history, &frozen_history],
    );
    let Err(DataError::ResourceLimit { detail }) = short else {
        panic!("combined one-byte-short admission must fail")
    };
    assert!(detail.contains("frozen_history"), "{detail}");
    // An early failure releases the source lease.
    drop(FetchLock::acquire(&root).unwrap());
    let inputs = env
        .materialize_research_execution_inputs_with_histories(
            &coverage,
            &required,
            window,
            as_of,
            &visibility,
            exact,
            &BTreeSet::new(),
            &[&origin_history, &frozen_history],
        )
        .unwrap();
    assert_eq!(inputs.dates(), old_dates);
    assert_eq!(inputs.instruments(), old_instruments);
    assert_eq!(inputs.raw.version().fingerprint(), old_version);
    assert_eq!(inputs.mask_fingerprint, old_mask);
    assert_eq!(inputs.participation, old_participation);
    assert_eq!(inputs.observation_fingerprint, coverage.content_fingerprint);
    for (name, (values, missing)) in required.keys().zip(old_values) {
        let field = FieldName::new(name);
        assert_eq!(inputs.raw.field_missing(&field).unwrap(), missing);
        for (actual, expected) in inputs.raw.field_values(&field).unwrap().iter().zip(values) {
            assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits());
        }
    }
    inputs
        .verify_admitted_history(
            &env,
            &origin_history,
            exact - inputs.retained_allocation_bytes,
        )
        .unwrap();
    inputs
        .verify_admitted_history(
            &env,
            &frozen_history,
            exact - inputs.retained_allocation_bytes,
        )
        .unwrap();
    println!(
        "NATIVE_COVERAGE_WORKSPACE exact={exact} short={} dates={} assets={} members={members} fields={} values_masks_identities_equal=true early_history_rejection=true rechecks_complete=true source={} origin={} frozen={} limiting_phase=frozen_history acquisition={acquisition_minimum} origin_minimum={origin_minimum} frozen_minimum={frozen_minimum} input_window={window:?} origin_window={origin_window:?} frozen_window={historical_window:?} exclusive_cutoff={} inclusive_cutoff={} cutoff_evidence={campaign_path:?} context={:?}",
        exact - 1,
        inputs.dates().len(),
        inputs.instruments().len(),
        required.len(),
        coverage.content_fingerprint,
        origin_history.content_fingerprint,
        frozen_history.content_fingerprint,
        cutoff.micros(),
        as_of.micros(),
        coverage.security_code_history
    );
}

// CR-183: the private execution-only owner lives beside its leased raw producer.
// Generic Panel and DailyShareScale construction remains strict.
pub use execution_demand::DataExecutionPrices;

mod execution_demand {
    use super::*;
    use alfars_core::resource::{AllocationLedger, BoundedJsonLimits, FixedNodeProbe};
    use serde::ser::SerializeSeq;
    use serde::{Deserialize, Serialize};
    use std::io::Write;

    const MAGIC: &[u8] = b"ALFARS-EXECUTION-PRICES-V1\0";
    const UNAVAILABLE: f64 = f64::from_bits(0x7ff8_0000_0000_0000);
    const SCHEMA: &str = "research-execution-prices.v1";
    const ALGORITHM: &str = "execution-demand.v1";
    const SMALL_SCRATCH: usize = 65536;

    fn limited() -> DataError {
        DataError::ResourceLimit {
            detail: "execution demand allocation grant exhausted or overflowed".into(),
        }
    }
    fn add(a: usize, b: usize) -> Result<usize, DataError> {
        a.checked_add(b).ok_or_else(limited)
    }
    fn mul(a: usize, b: usize) -> Result<usize, DataError> {
        a.checked_mul(b).ok_or_else(limited)
    }
    fn valid(x: f64) -> bool {
        x.is_finite() && x > 0.0
    }
    fn absent(x: f64) -> bool {
        x.to_bits() == UNAVAILABLE.to_bits()
    }
    fn digest(s: &str) -> bool {
        s.len() == 64
            && s.bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    }
    fn charge(ledger: &mut AllocationLedger, bytes: usize) -> Result<(), DataError> {
        ledger
            .charge_capacity("execution demand", bytes)
            .map_err(|_| limited())
    }
    fn reserve<T>(ledger: &mut AllocationLedger, n: usize) -> Result<Vec<T>, DataError> {
        let mut values = Vec::new();
        alfars_core::resource::reserve_vec_exact(ledger, &mut values, n, "execution demand vector")
            .map_err(|_| limited())?;
        Ok(values)
    }
    fn filled<T: Clone>(
        ledger: &mut AllocationLedger,
        n: usize,
        value: T,
    ) -> Result<Vec<T>, DataError> {
        let mut values = reserve(ledger, n)?;
        values.resize(n, value);
        Ok(values)
    }
    fn capacity<T>(v: &Vec<T>) -> Result<usize, DataError> {
        mul(v.capacity(), std::mem::size_of::<T>())
    }
    fn text_bytes(v: &Vec<String>) -> Result<usize, DataError> {
        v.iter().try_fold(capacity(v)?, |n, s| add(n, s.capacity()))
    }
    fn pair_bytes(v: &Vec<(String, String)>) -> Result<usize, DataError> {
        v.iter().try_fold(capacity(v)?, |n, (a, b)| {
            add(add(n, a.capacity())?, b.capacity())
        })
    }
    fn reason(value: &Option<MissingReason>) -> u8 {
        match value {
            None => 0,
            Some(MissingReason::Missing) => 1,
            Some(MissingReason::NotTradable) => 2,
            Some(MissingReason::Zero) => 3,
            Some(MissingReason::NotInUniverse) => 4,
        }
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct CarrySource {
        #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
        source_name: String,
        as_of_micros: u64,
        security_code_history: Option<SecurityCodeHistorySnapshot>,
        #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
        fingerprint: String,
    }
    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Metadata {
        #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
        schema: String,
        #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
        algorithm: String,
        parent_version: StablePanelVersion,
        #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
        parent_payload: String,
        output_start: u64,
        #[serde(deserialize_with = "alfars_core::resource::deserialize_vec_string")]
        symbols: Vec<String>,
        #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
        source_name: String,
        #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
        dataset: String,
        #[serde(deserialize_with = "alfars_core::resource::deserialize_vec_string_pair")]
        observation: Vec<(String, String)>,
        #[serde(deserialize_with = "alfars_core::resource::deserialize_vec_string_pair")]
        partitions: Vec<(String, String)>,
        carry_source: CarrySource,
    }
    #[derive(Debug, Clone, Copy)]
    struct PrefixNode {
        row: usize,
        asset: usize,
        raw: f64,
        adjusted: f64,
        missing: u8,
        whole_day: u8,
        // Derived index only; never serialized or supplied by an importer.
        previous: usize,
    }
    /// Closed evidence, deliberately not Clone/Serialize and with no public fields.
    #[derive(Debug)]
    pub struct DataExecutionPrices {
        metadata: Metadata,
        factors: Vec<f64>,
        close_anchor_rows: Vec<usize>,
        execution_anchor_rows: Vec<usize>,
        anchors: Vec<f64>,
        close_anchor_prices: Vec<f64>,
        execution_anchor_prices: Vec<f64>,
        prefix_nodes: Vec<PrefixNode>,
        prefix_tail: Vec<usize>,
        output_whole_day: Vec<u8>,
        raw_close: Vec<f64>,
        raw_execution: Vec<f64>,
        adjusted_close: Vec<f64>,
        adjusted_execution: Vec<f64>,
        close_missing: Vec<u8>,
        execution_missing: Vec<u8>,
        effective_close: Vec<f64>,
        effective_execution: Vec<f64>,
        close_kind: Vec<u8>,
        execution_kind: Vec<u8>,
        share_scales: Vec<f64>,
        fingerprint: String,
    }

    // Canonical metadata is streamed in recursively sorted key order. These
    // borrowed writers allocate no Value, metadata clone or numerical JSON tree.
    fn json<W: Write, T: Serialize + ?Sized>(w: &mut W, value: &T) -> Result<(), DataError> {
        serde_json::to_writer(w, value).map_err(|e| invalid(e.to_string()))
    }
    fn bytes(w: &mut impl Write, value: &[u8]) -> Result<(), DataError> {
        w.write_all(value).map_err(|e| invalid(e.to_string()))
    }
    fn key(w: &mut impl Write, name: &str, first: bool) -> Result<(), DataError> {
        if !first {
            bytes(w, b",")?;
        }
        json(w, name)?;
        bytes(w, b":")
    }
    macro_rules! field {
        ($w:expr, $name:literal, $value:expr, $first:expr) => {{
            key($w, $name, $first)?;
            json($w, $value)?;
        }};
    }
    fn issuer_snapshot(
        w: &mut impl Write,
        v: &super::super::SecurityCodeHistoryIssuerSnapshot,
    ) -> Result<(), DataError> {
        bytes(w, b"{")?;
        field!(
            w,
            "authority_observed_at_micros",
            &v.authority_observed_at_micros(),
            true
        );
        field!(w, "authority_sha256", &v.authority_sha256(), false);
        field!(w, "authority_url", &v.authority_url(), false);
        field!(w, "canonical_symbol", &v.canonical_symbol(), false);
        field!(w, "content_fingerprint", &v.content_fingerprint(), false);
        field!(w, "effective_date", &v.effective_date(), false);
        field!(w, "listing_date", &v.listing_date(), false);
        field!(w, "manifest_sha256", &v.manifest_sha256(), false);
        field!(w, "previous_symbol", &v.previous_symbol(), false);
        field!(w, "rule_version", &v.rule_version(), false);
        field!(w, "run_cutoff_micros", &v.run_cutoff_micros(), false);
        field!(w, "schema_version", &v.schema_version(), false);
        field!(w, "source_name", &v.source_name(), false);
        bytes(w, b"}")
    }
    fn snapshot(
        w: &mut impl Write,
        value: Option<&SecurityCodeHistorySnapshot>,
    ) -> Result<(), DataError> {
        let Some(v) = value else {
            return bytes(w, b"null");
        };
        match v {
            SecurityCodeHistorySnapshot::Legacy(profile) => issuer_snapshot(w, profile),
            SecurityCodeHistorySnapshot::Pair(_) => {
                bytes(w, b"{")?;
                field!(w, "content_fingerprint", &v.content_fingerprint(), true);
                key(w, "profiles", false)?;
                bytes(w, b"[")?;
                for (index, profile) in v.profiles().iter().enumerate() {
                    if index != 0 {
                        bytes(w, b",")?;
                    }
                    issuer_snapshot(w, profile)?;
                }
                bytes(w, b"]")?;
                field!(w, "run_cutoff_micros", &v.run_cutoff_micros(), false);
                field!(w, "schema_version", &v.schema_version(), false);
                field!(w, "source_name", &v.source_name(), false);
                bytes(w, b"}")
            }
        }
    }
    fn revision(w: &mut impl Write, v: &SourceRevision) -> Result<(), DataError> {
        bytes(w, b"{")?;
        field!(w, "content_fingerprint", &v.content_fingerprint, true);
        field!(w, "created_at_micros", &v.created_at_micros, false);
        field!(w, "dataset_key", &v.dataset_key, false);
        field!(
            w,
            "predecessor_fingerprint",
            &v.predecessor_fingerprint,
            false
        );
        field!(w, "sequence", &v.sequence, false);
        field!(w, "source_schema_major", &v.source_schema_major, false);
        field!(w, "source_schema_minor", &v.source_schema_minor, false);
        bytes(w, b"}")
    }
    fn source_version(w: &mut impl Write, v: &SourceVersion) -> Result<(), DataError> {
        bytes(w, b"{\"current\":")?;
        revision(w, &v.current)?;
        field!(w, "lineage_fingerprint", &v.lineage_fingerprint, false);
        key(w, "predecessors", false)?;
        bytes(w, b"[")?;
        for (i, r) in v.predecessors.iter().enumerate() {
            if i != 0 {
                bytes(w, b",")?;
            }
            revision(w, r)?;
        }
        bytes(w, b"]")?;
        field!(w, "role", &v.role, false);
        bytes(w, b"}")
    }
    fn version(w: &mut impl Write, v: &StablePanelVersion) -> Result<(), DataError> {
        bytes(w, b"{")?;
        field!(w, "as_of_micros", &v.as_of_micros, true);
        key(w, "calendar", false)?;
        let c = &v.calendar;
        bytes(w, b"{")?;
        field!(w, "calendar_kind", &c.calendar_kind, true);
        field!(w, "content_fingerprint", &c.content_fingerprint, false);
        field!(w, "market", &c.market, false);
        field!(w, "published_at_micros", &c.published_at_micros, false);
        field!(w, "rule_schema", &c.rule_schema, false);
        field!(w, "source_name", &c.source_name, false);
        field!(w, "version_code", &c.version_code, false);
        bytes(w, b"}")?;
        field!(w, "dates", &v.dates, false);
        field!(w, "fields", &v.fields, false);
        field!(w, "fingerprint", &v.fingerprint, false);
        field!(w, "frequency_code", &v.frequency_code, false);
        key(w, "inputs", false)?;
        bytes(w, b"[")?;
        for (i, input) in v.inputs.iter().enumerate() {
            if i != 0 {
                bytes(w, b",")?;
            }
            bytes(w, b"{")?;
            field!(w, "fields", &input.fields, true);
            field!(w, "instrument", &input.instrument, false);
            key(w, "source", false)?;
            source_version(w, &input.source)?;
            bytes(w, b"}")?;
        }
        bytes(w, b"]")?;
        field!(w, "instruments", &v.instruments, false);
        field!(w, "market", &v.market, false);
        field!(w, "methodology_version", &v.methodology_version, false);
        field!(
            w,
            "participation_fingerprint",
            &v.participation_fingerprint,
            false
        );
        // This product's stable parent is strictly Raw and has no universe.
        key(w, "price_basis", false)?;
        bytes(w, b"{\"kind\":\"raw\"}")?;
        field!(w, "schema_version", &v.schema_version, false);
        if v.security_code_history.is_some() {
            key(w, "security_code_history", false)?;
            snapshot(w, v.security_code_history.as_ref())?;
        }
        field!(w, "universe", &v.universe, false);
        bytes(w, b"}")
    }
    impl Metadata {
        fn write(&self, w: &mut impl Write) -> Result<(), DataError> {
            bytes(w, b"{")?;
            field!(w, "algorithm", &self.algorithm, true);
            key(w, "carry_source", false)?;
            bytes(w, b"{")?;
            field!(w, "as_of_micros", &self.carry_source.as_of_micros, true);
            field!(w, "fingerprint", &self.carry_source.fingerprint, false);
            key(w, "security_code_history", false)?;
            snapshot(w, self.carry_source.security_code_history.as_ref())?;
            field!(w, "source_name", &self.carry_source.source_name, false);
            bytes(w, b"}")?;
            field!(w, "dataset", &self.dataset, false);
            field!(w, "observation", &self.observation, false);
            field!(w, "output_start", &self.output_start, false);
            field!(w, "parent_payload", &self.parent_payload, false);
            key(w, "parent_version", false)?;
            version(w, &self.parent_version)?;
            field!(w, "partitions", &self.partitions, false);
            field!(w, "schema", &self.schema, false);
            field!(w, "source_name", &self.source_name, false);
            field!(w, "symbols", &self.symbols, false);
            bytes(w, b"}")
        }
        fn encoded_len(&self) -> Result<usize, DataError> {
            let mut sink = alfars_core::resource::Sha256Sink::new();
            self.write(&mut sink)?;
            usize::try_from(sink.finish().0).map_err(|_| limited())
        }
    }

    fn revision_bytes(r: &SourceRevision) -> Result<usize, DataError> {
        add(
            add(r.dataset_key.capacity(), r.content_fingerprint.capacity())?,
            r.predecessor_fingerprint
                .as_ref()
                .map_or(0, String::capacity),
        )
    }
    fn source_bytes(v: &SourceVersion) -> Result<usize, DataError> {
        let mut n = add(
            add(v.role.capacity(), v.lineage_fingerprint.capacity())?,
            revision_bytes(&v.current)?,
        )?;
        n = add(n, capacity(&v.predecessors)?)?;
        for r in &v.predecessors {
            n = add(n, revision_bytes(r)?)?;
        }
        Ok(n)
    }
    fn version_bytes(v: &StablePanelVersion) -> Result<usize, DataError> {
        let mut n = add(
            add(capacity(&v.dates)?, capacity(&v.instruments)?)?,
            text_bytes(&v.fields)?,
        )?;
        n = add(n, capacity(&v.inputs)?)?;
        for input in &v.inputs {
            n = add(
                add(n, text_bytes(&input.fields)?)?,
                source_bytes(&input.source)?,
            )?;
        }
        for s in [
            &v.schema_version,
            &v.market,
            &v.frequency_code,
            &v.fingerprint,
            &v.calendar.source_name,
            &v.calendar.market,
            &v.calendar.calendar_kind,
            &v.calendar.version_code,
            &v.calendar.rule_schema,
            &v.calendar.content_fingerprint,
        ] {
            n = add(n, s.capacity())?;
        }
        for s in [&v.participation_fingerprint, &v.methodology_version]
            .into_iter()
            .flatten()
        {
            n = add(n, s.capacity())?;
        }
        if let Some(c) = &v.security_code_history {
            n = add(
                n,
                c.retained_bytes()
                    .checked_sub(std::mem::size_of::<SecurityCodeHistorySnapshot>())
                    .ok_or_else(limited)?,
            )?;
        }
        // The execution parent cannot own a universe or adjusted-basis string.
        if v.universe.is_some() || !matches!(v.price_basis, StablePriceBasis::Raw) {
            return Err(invalid("execution parent must be Raw without universe"));
        }
        Ok(n)
    }
    impl DataExecutionPrices {
        pub fn dates(&self) -> &[TradingDate] {
            &self.metadata.parent_version.dates[self.output_start()..]
        }
        pub fn instruments(&self) -> &[InstrumentId] {
            &self.metadata.parent_version.instruments
        }
        pub fn symbols(&self) -> &[String] {
            &self.metadata.symbols
        }
        pub fn close(&self) -> &[f64] {
            &self.effective_close
        }
        pub fn execution_price(&self) -> &[f64] {
            &self.effective_execution
        }
        pub fn share_scales(&self) -> &[f64] {
            &self.share_scales
        }
        pub fn scale(&self, row: usize, instrument: usize) -> Option<f64> {
            if instrument >= self.instruments().len() {
                return None;
            }
            let k = row
                .checked_mul(self.instruments().len())?
                .checked_add(instrument)?;
            self.share_scales.get(k).copied().filter(|x| valid(*x))
        }
        pub fn parent_version(&self) -> &StablePanelVersion {
            &self.metadata.parent_version
        }
        pub fn output_start(&self) -> usize {
            // Construction/reopen checks the conversion before exposing Self.
            usize::try_from(self.metadata.output_start).expect("validated execution ordinal")
        }
        pub fn suspension_fingerprint(&self) -> &str {
            &self.metadata.carry_source.fingerprint
        }
        pub fn fingerprint(&self) -> &str {
            &self.fingerprint
        }
        pub fn retained_allocation_bytes(&self) -> Result<usize, DataError> {
            let m = &self.metadata;
            let mut n = std::mem::size_of::<Self>();
            n = add(n, version_bytes(&m.parent_version)?)?;
            n = add(
                add(
                    add(n, text_bytes(&m.symbols)?)?,
                    pair_bytes(&m.observation)?,
                )?,
                pair_bytes(&m.partitions)?,
            )?;
            for s in [
                &m.schema,
                &m.algorithm,
                &m.parent_payload,
                &m.source_name,
                &m.dataset,
                &m.carry_source.source_name,
                &m.carry_source.fingerprint,
                &self.fingerprint,
            ] {
                n = add(n, s.capacity())?;
            }
            if let Some(c) = &m.carry_source.security_code_history {
                n = add(
                    n,
                    c.retained_bytes()
                        .checked_sub(std::mem::size_of::<SecurityCodeHistorySnapshot>())
                        .ok_or_else(limited)?,
                )?;
            }
            for v in [
                &self.factors,
                &self.anchors,
                &self.close_anchor_prices,
                &self.execution_anchor_prices,
                &self.raw_close,
                &self.raw_execution,
                &self.adjusted_close,
                &self.adjusted_execution,
                &self.effective_close,
                &self.effective_execution,
                &self.share_scales,
            ] {
                n = add(n, capacity(v)?)?;
            }
            for v in [
                &self.close_anchor_rows,
                &self.execution_anchor_rows,
                &self.prefix_tail,
            ] {
                n = add(n, capacity(v)?)?;
            }
            for v in [
                &self.output_whole_day,
                &self.close_missing,
                &self.execution_missing,
                &self.close_kind,
                &self.execution_kind,
            ] {
                n = add(n, capacity(v)?)?;
            }
            add(n, capacity(&self.prefix_nodes)?)
        }
        fn wire_len(&self, k: usize) -> Result<usize, DataError> {
            let p = self.parent_version().dates.len();
            let n = self.instruments().len();
            let r = p.checked_sub(self.output_start()).ok_or_else(limited)?;
            let mut total = add(add(MAGIC.len(), 8)?, k)?;
            for term in [
                19 * 8,
                mul(mul(p, n)?, 8)?,
                mul(n, 40)?,
                mul(self.prefix_nodes.len(), 34)?,
                mul(mul(r, n)?, 61)?,
                32,
            ] {
                total = add(total, term)?;
            }
            Ok(total)
        }
        fn write_frame(&self, w: &mut impl Write) -> Result<(), DataError> {
            bytes(w, MAGIC)?;
            word(w, self.metadata.encoded_len()?)?;
            self.metadata.write(w)?;
            floats(w, &self.factors)?;
            ordinals(w, &self.close_anchor_rows)?;
            ordinals(w, &self.execution_anchor_rows)?;
            floats(w, &self.anchors)?;
            floats(w, &self.close_anchor_prices)?;
            floats(w, &self.execution_anchor_prices)?;
            word(w, self.prefix_nodes.len())?;
            for v in &self.prefix_nodes {
                word(w, v.row)?;
                word(w, v.asset)?;
                bytes(w, &v.raw.to_bits().to_le_bytes())?;
                bytes(w, &v.adjusted.to_bits().to_le_bytes())?;
                bytes(w, &[v.missing, v.whole_day])?;
            }
            octets(w, &self.output_whole_day)?;
            floats(w, &self.raw_close)?;
            floats(w, &self.raw_execution)?;
            floats(w, &self.adjusted_close)?;
            floats(w, &self.adjusted_execution)?;
            octets(w, &self.close_missing)?;
            octets(w, &self.execution_missing)?;
            floats(w, &self.effective_close)?;
            floats(w, &self.effective_execution)?;
            octets(w, &self.close_kind)?;
            octets(w, &self.execution_kind)?;
            floats(w, &self.share_scales)
        }
        fn computed_fingerprint(&self) -> Result<String, DataError> {
            let mut sink = alfars_core::resource::Sha256Sink::new();
            self.write_frame(&mut sink)?;
            let (length, hash) = sink.finish();
            if usize::try_from(length).map_err(|_| limited())?
                != self.wire_len(self.metadata.encoded_len()?)? - 32
            {
                return Err(invalid("execution frame length mismatch"));
            }
            Ok(hex_digest(&hash))
        }
        pub fn encode_evidence(
            &self,
            additional_allocation_bytes: usize,
        ) -> Result<Vec<u8>, DataError> {
            let mut ledger = AllocationLedger::new(additional_allocation_bytes);
            // B is already charged by the caller. Hash and serializer scalar
            // scratch coexist with the admitted output, never a cloned owner.
            charge(&mut ledger, SMALL_SCRATCH)?;
            self.validate_integrity()?;
            let length = self.wire_len(self.metadata.encoded_len()?)?;
            let mut encoded = reserve(&mut ledger, length)?;
            self.write_frame(&mut encoded)?;
            let hash = Sha256::digest(&encoded);
            encoded.extend_from_slice(&hash);
            if encoded.len() != length {
                return Err(invalid("execution frame length changed"));
            }
            Ok(encoded)
        }
    }
    fn word(w: &mut impl Write, value: usize) -> Result<(), DataError> {
        bytes(
            w,
            &u64::try_from(value).map_err(|_| limited())?.to_le_bytes(),
        )
    }
    fn floats(w: &mut impl Write, values: &[f64]) -> Result<(), DataError> {
        word(w, values.len())?;
        for value in values {
            bytes(w, &value.to_bits().to_le_bytes())?;
        }
        Ok(())
    }
    fn ordinals(w: &mut impl Write, values: &[usize]) -> Result<(), DataError> {
        word(w, values.len())?;
        for value in values {
            word(w, *value)?;
        }
        Ok(())
    }
    fn octets(w: &mut impl Write, values: &[u8]) -> Result<(), DataError> {
        word(w, values.len())?;
        bytes(w, values)
    }
    fn hex_digest(value: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut text = String::with_capacity(64);
        for byte in value {
            text.push(HEX[(byte >> 4) as usize] as char);
            text.push(HEX[(byte & 15) as usize] as char);
        }
        text
    }

    fn hash_text(h: &mut Sha256, s: &str) {
        h.update((s.len() as u64).to_be_bytes());
        h.update(s.as_bytes());
    }
    fn source_hash_bytes(v: &SourceVersion) -> Result<usize, DataError> {
        let mut n = add(8, v.current.dataset_key.len())?;
        for r in std::iter::once(&v.current).chain(v.predecessors.iter()) {
            n = add(n, add(24, r.content_fingerprint.len())?)?;
        }
        add(n, 8)
    }
    fn hash_source(h: &mut Sha256, v: &SourceVersion) -> Result<(), DataError> {
        h.update(
            u64::try_from(source_hash_bytes(v)?)
                .map_err(|_| limited())?
                .to_be_bytes(),
        );
        hash_text(h, &v.current.dataset_key);
        let r = &v.current;
        h.update(r.source_schema_major.to_be_bytes());
        h.update(r.source_schema_minor.to_be_bytes());
        hash_text(h, &r.content_fingerprint);
        h.update(r.created_at_micros.to_be_bytes());
        h.update((v.predecessors.len() as u64).to_be_bytes());
        for r in &v.predecessors {
            h.update(r.source_schema_major.to_be_bytes());
            h.update(r.source_schema_minor.to_be_bytes());
            hash_text(h, &r.content_fingerprint);
            h.update(r.created_at_micros.to_be_bytes());
        }
        Ok(())
    }
    fn validate_version(v: &StablePanelVersion, dataset: &str) -> Result<(), DataError> {
        v.validate_code_history()?;
        if v.market != "CN"
            || v.frequency_code != "1d"
            || v.fields
                .iter()
                .map(String::as_str)
                .ne(["adj_factor", "close", "vwap"])
            || !matches!(v.price_basis, StablePriceBasis::Raw)
            || v.universe.is_some()
            || v.participation_fingerprint.is_some()
            || v.methodology_version.is_some()
            || v.calendar.market != "CN"
            || v.calendar.calendar_kind != "trading"
            || !matches!(v.calendar.version_code.as_str(), "official" | "forecast")
            || v.calendar.source_name.is_empty()
            || v.calendar.rule_schema != "cn_equity_sessions.v1"
            || v.calendar.content_fingerprint.is_empty()
            || v.inputs.len() != v.instruments.len()
        {
            return Err(invalid("execution raw parent declaration mismatch"));
        }
        let mut h = Sha256::new();
        hash_text(&mut h, "panel-version.v1");
        hash_text(&mut h, "channel_date_instrument_c");
        h.update(v.as_of_micros.to_be_bytes());
        hash_text(&mut h, &v.calendar.source_name);
        hash_text(&mut h, &v.calendar.market);
        h.update([
            0,
            if v.calendar.version_code == "official" {
                1
            } else {
                0
            },
        ]);
        h.update(v.calendar.published_at_micros.to_be_bytes());
        hash_text(&mut h, &v.calendar.rule_schema);
        hash_text(&mut h, &v.calendar.content_fingerprint);
        h.update([0]);
        h.update((v.fields.len() as u64).to_be_bytes());
        for field in &v.fields {
            hash_text(&mut h, field);
        }
        h.update((v.dates.len() as u64).to_be_bytes());
        for date in &v.dates {
            h.update(date.days().to_be_bytes());
        }
        h.update((v.instruments.len() as u64).to_be_bytes());
        for id in &v.instruments {
            h.update(id.as_u64().to_be_bytes());
        }
        h.update((v.inputs.len() as u64).to_be_bytes());
        for (input, id) in v.inputs.iter().zip(&v.instruments) {
            let s = &input.source;
            if input.instrument != *id
                || input.fields != v.fields
                || s.role != "adj_factor+close+vwap"
                || s.current.dataset_key != dataset
                || s.current.content_fingerprint.is_empty()
                || s != &v.inputs[0].source
            {
                return Err(invalid("execution input source/role/axis mismatch"));
            }
            let mut sink = alfars_core::resource::Sha256Sink::new();
            json(&mut sink, &(s.role.as_str(), &s.current, &s.predecessors))?;
            if hex_digest(&sink.finish().1) != s.lineage_fingerprint {
                return Err(invalid("execution source lineage fingerprint mismatch"));
            }
            let mut previous: Option<&SourceRevision> = None;
            for (sequence, r) in s
                .predecessors
                .iter()
                .rev()
                .chain(std::iter::once(&s.current))
                .enumerate()
            {
                if r.dataset_key != dataset
                    || r.sequence != u64::try_from(sequence).map_err(|_| limited())?
                    || r.content_fingerprint.is_empty()
                    || r.predecessor_fingerprint.as_deref()
                        != previous.map(|p| p.content_fingerprint.as_str())
                    || previous.is_some_and(|p| p.created_at_micros > r.created_at_micros)
                {
                    return Err(invalid("execution source revision chain mismatch"));
                }
                previous = Some(r);
            }
            h.update(id.as_u64().to_be_bytes());
            h.update((input.fields.len() as u64).to_be_bytes());
            for field in &input.fields {
                hash_text(&mut h, field);
            }
            hash_source(&mut h, s)?;
        }
        h.update([0]);
        super::super::security_code_history::hash_context(
            &mut h,
            "panel-version-code-history.v1",
            v.security_code_history.as_ref(),
        )?;
        if hex_digest(&h.finalize()) != v.fingerprint {
            return Err(invalid("execution parent version fingerprint mismatch"));
        }
        Ok(())
    }
    fn adjusted(raw: f64, missing: u8, factor: f64, anchor: f64) -> Result<f64, DataError> {
        if missing > 4 {
            return Err(invalid("unknown execution source missing tag"));
        }
        if missing != 0 {
            if !absent(raw) {
                return Err(invalid("noncanonical missing execution quote"));
            }
            return Ok(UNAVAILABLE);
        }
        let value = raw * factor / anchor;
        if !valid(raw) || !valid(factor) || !valid(anchor) || !valid(value) {
            return Err(invalid(
                "invalid demanded execution quote/factor/adjustment",
            ));
        }
        Ok(value)
    }
    fn effective(value: f64, missing: u8, whole_day: u8, row: usize, prior: f64) -> (f64, u8) {
        if missing == 0 {
            (value, 1)
        } else if whole_day == 1 && row != 0 && valid(prior) {
            (prior, 2)
        } else {
            (UNAVAILABLE, 0)
        }
    }
    impl DataExecutionPrices {
        fn rebuild_prefix_index(&mut self) -> Result<(), DataError> {
            self.prefix_tail.fill(usize::MAX);
            let start = self.output_start();
            let n = self.instruments().len();
            let mut previous_key = None;
            for (j, node) in self.prefix_nodes.iter_mut().enumerate() {
                let key = (node.row, node.asset);
                if node.row >= start || node.asset >= n || previous_key.is_some_and(|p| p >= key) {
                    return Err(invalid("execution prefix order or coordinate mismatch"));
                }
                node.previous = self.prefix_tail[node.asset];
                self.prefix_tail[node.asset] = j;
                previous_key = Some(key);
            }
            Ok(())
        }
        fn check_semantics(&self) -> Result<(), DataError> {
            let m = &self.metadata;
            let v = &m.parent_version;
            let p = v.dates.len();
            let n = v.instruments.len();
            let start = usize::try_from(m.output_start).map_err(|_| limited())?;
            let r = p
                .checked_sub(start)
                .ok_or_else(|| invalid("execution output starts after parent"))?;
            let pn = mul(p, n)?;
            let rn = mul(r, n)?;
            if m.schema != SCHEMA
                || m.algorithm != ALGORITHM
                || n == 0
                || r < 2
                || m.source_name.is_empty()
                || m.dataset.is_empty()
                || !digest(&m.parent_payload)
                || v.dates.windows(2).any(|w| w[0] >= w[1])
                || v.instruments.windows(2).any(|w| w[0] >= w[1])
                || m.symbols.len() != n
                || m.symbols.iter().any(String::is_empty)
                || self.factors.len() != pn
                || m.partitions.len() != p
                || self.prefix_nodes.len() > mul(start, n)?
                || self.prefix_tail.len() != n
                || m.observation.is_empty()
                || m.observation
                    .iter()
                    .any(|(a, b)| a.is_empty() || b.is_empty())
                || m.observation.iter().map(|(a, _)| a.as_str()).ne([
                    "stock_basic",
                    "trade_cal",
                    "daily",
                    "adj_factor",
                ])
                || m.carry_source.source_name != m.source_name
                || m.carry_source.as_of_micros != v.as_of_micros
                || m.carry_source.security_code_history != v.security_code_history
                || !digest(&m.carry_source.fingerprint)
            {
                return Err(invalid("execution owner declaration or geometry mismatch"));
            }
            validate_version(v, &m.dataset)?;
            for (id, symbol) in v.instruments.iter().zip(&m.symbols) {
                if *id != super::super::sources::stable_instrument_id(symbol) {
                    return Err(invalid("execution resolved symbol differs from instrument"));
                }
            }
            if let Some(c) = &v.security_code_history {
                c.validate()?;
                super::super::security_code_history::validate_context_symbols(Some(c), &m.symbols)?;
                if c.source_name() != m.source_name
                    || c.run_cutoff_micros() != m.carry_source.as_of_micros
                {
                    return Err(invalid("execution source/cutoff/code-history mismatch"));
                }
            }
            for (date, (path, hash)) in v.dates.iter().zip(&m.partitions) {
                let ymd = date.date().as_naive().format("%Y%m%d");
                if *path != format!("adj_factor/trade_date={ymd}/{ymd}.parquet") || !digest(hash) {
                    return Err(invalid(
                        "execution physical factor partition identity mismatch",
                    ));
                }
            }
            if self.close_anchor_rows.len() != n
                || self.execution_anchor_rows.len() != n
                || self.anchors.len() != n
                || self.close_anchor_prices.len() != n
                || self.execution_anchor_prices.len() != n
            {
                return Err(invalid("execution anchor shapes differ"));
            }
            for values in [
                &self.raw_close,
                &self.raw_execution,
                &self.adjusted_close,
                &self.adjusted_execution,
                &self.effective_close,
                &self.effective_execution,
                &self.share_scales,
            ] {
                if values.len() != rn {
                    return Err(invalid("execution numeric shape differs"));
                }
            }
            for values in [
                &self.output_whole_day,
                &self.close_missing,
                &self.execution_missing,
                &self.close_kind,
                &self.execution_kind,
            ] {
                if values.len() != rn {
                    return Err(invalid("execution tag shape differs"));
                }
            }
            for i in 0..n {
                let a = self.anchors[i];
                if !valid(a) {
                    return Err(invalid("invalid execution common anchor"));
                }
                for (row, raw) in [
                    (self.close_anchor_rows[i], self.close_anchor_prices[i]),
                    (
                        self.execution_anchor_rows[i],
                        self.execution_anchor_prices[i],
                    ),
                ] {
                    if row >= p
                        || !valid(raw)
                        || self.factors[row * n + i].to_bits() != a.to_bits()
                        || !valid(raw * a / a)
                    {
                        return Err(invalid("execution retained anchor witness mismatch"));
                    }
                }
            }
            for (k, factor) in self.factors.iter().copied().enumerate() {
                if !absent(factor) && (!valid(factor) || !valid(factor / self.anchors[k % n])) {
                    return Err(invalid("invalid execution factor or share-scale ratio"));
                }
            }
            // Derived prefix links permit O(H+R*N) validation with constant
            // scratch. Their actual capacities/layout are part of B; wire
            // readers never supply these indexes and the fingerprint omits them.
            let mut prior_key = None;
            for (j, node) in self.prefix_nodes.iter().enumerate() {
                let key = (node.row, node.asset);
                if node.row >= start
                    || node.asset >= n
                    || node.whole_day > 1
                    || prior_key.is_some_and(|k| k >= key)
                {
                    return Err(invalid("invalid execution prefix coordinate/order/tag"));
                }
                if node.previous != usize::MAX {
                    let prev = self
                        .prefix_nodes
                        .get(node.previous)
                        .ok_or_else(|| invalid("invalid prefix link"))?;
                    if node.previous >= j
                        || prev.asset != node.asset
                        || prev.row.checked_add(1) != Some(node.row)
                    {
                        return Err(invalid("non-adjacent execution prefix dependency"));
                    }
                }
                let expected = adjusted(
                    node.raw,
                    node.missing,
                    self.factors[node.row * n + node.asset],
                    self.anchors[node.asset],
                )?;
                if expected.to_bits() != node.adjusted.to_bits() {
                    return Err(invalid("execution prefix adjusted bits differ"));
                }
                self.check_anchor_overlap(node.row, node.asset, true, node.raw, node.missing)?;
                prior_key = Some(key);
            }
            let mut visited = 0usize;
            for i in 0..n {
                let needs_prefix = start != 0
                    && self.output_whole_day[i] == 1
                    && (self.close_missing[i] != 0 || self.execution_missing[i] != 0);
                let mut link = self.prefix_tail[i];
                let mut prior = UNAVAILABLE;
                if needs_prefix {
                    let tail = self
                        .prefix_nodes
                        .get(link)
                        .ok_or_else(|| invalid("missing execution boundary dependency"))?;
                    if tail.row.checked_add(1) != Some(start) || tail.asset != i {
                        return Err(invalid("execution prefix does not reach output"));
                    }
                    loop {
                        let node = self
                            .prefix_nodes
                            .get(link)
                            .ok_or_else(|| invalid("missing execution prefix node"))?;
                        visited = add(visited, 1)?;
                        if node.missing == 0 {
                            if node.previous != usize::MAX {
                                return Err(invalid("extra execution nodes precede genuine reset"));
                            }
                            prior = node.adjusted;
                            break;
                        }
                        if node.whole_day == 0 || node.row == 0 {
                            if node.previous != usize::MAX {
                                return Err(invalid(
                                    "extra execution nodes precede unavailable stop",
                                ));
                            }
                            break;
                        }
                        link = node.previous;
                    }
                } else if link != usize::MAX {
                    return Err(invalid("unrequested execution prefix node"));
                }
                for row in 0..r {
                    let k = row * n + i;
                    let parent_row = start + row;
                    if self.output_whole_day[k] > 1 {
                        return Err(invalid("invalid execution suspension tag"));
                    }
                    self.check_anchor_overlap(
                        parent_row,
                        i,
                        true,
                        self.raw_close[k],
                        self.close_missing[k],
                    )?;
                    self.check_anchor_overlap(
                        parent_row,
                        i,
                        false,
                        self.raw_execution[k],
                        self.execution_missing[k],
                    )?;
                    for (raw, missing, stored) in [
                        (
                            self.raw_close[k],
                            self.close_missing[k],
                            self.adjusted_close[k],
                        ),
                        (
                            self.raw_execution[k],
                            self.execution_missing[k],
                            self.adjusted_execution[k],
                        ),
                    ] {
                        let expected = adjusted(
                            raw,
                            missing,
                            self.factors[parent_row * n + i],
                            self.anchors[i],
                        )?;
                        if expected.to_bits() != stored.to_bits() {
                            return Err(invalid("execution adjusted quote differs"));
                        }
                    }
                    let close = effective(
                        self.adjusted_close[k],
                        self.close_missing[k],
                        self.output_whole_day[k],
                        parent_row,
                        prior,
                    );
                    let execution = effective(
                        self.adjusted_execution[k],
                        self.execution_missing[k],
                        self.output_whole_day[k],
                        parent_row,
                        prior,
                    );
                    if close.0.to_bits() != self.effective_close[k].to_bits()
                        || close.1 != self.close_kind[k]
                        || execution.0.to_bits() != self.effective_execution[k].to_bits()
                        || execution.1 != self.execution_kind[k]
                    {
                        return Err(invalid("execution effective recurrence or kind mismatch"));
                    }
                    let factor = self.factors[parent_row * n + i];
                    let scale = if absent(factor) {
                        UNAVAILABLE
                    } else {
                        factor / self.anchors[i]
                    };
                    if scale.to_bits() != self.share_scales[k].to_bits() {
                        return Err(invalid("execution scale plane differs"));
                    }
                    prior = close.0;
                }
            }
            if visited != self.prefix_nodes.len() {
                return Err(invalid("extra or unvisited execution prefix nodes"));
            }
            Ok(())
        }
        fn check_anchor_overlap(
            &self,
            row: usize,
            asset: usize,
            close: bool,
            raw: f64,
            missing: u8,
        ) -> Result<(), DataError> {
            let (anchor_row, anchor_price) = if close {
                (
                    self.close_anchor_rows[asset],
                    self.close_anchor_prices[asset],
                )
            } else {
                (
                    self.execution_anchor_rows[asset],
                    self.execution_anchor_prices[asset],
                )
            };
            if row == anchor_row && (missing != 0 || raw.to_bits() != anchor_price.to_bits()) {
                return Err(invalid(
                    "execution anchor contradicts retained same-role quote",
                ));
            }
            if row < anchor_row
                && missing == 0
                && valid(self.factors[row * self.instruments().len() + asset])
            {
                return Err(invalid(
                    "retained qualifying quote precedes execution FirstValid witness",
                ));
            }
            Ok(())
        }
        pub fn validate_integrity(&self) -> Result<(), DataError> {
            self.check_semantics()?;
            if !digest(&self.fingerprint) || self.fingerprint != self.computed_fingerprint()? {
                return Err(invalid("execution evidence fingerprint mismatch"));
            }
            Ok(())
        }
    }

    struct CompareWriter<'a> {
        expected: &'a [u8],
        position: usize,
    }
    impl Write for CompareWriter<'_> {
        fn write(&mut self, value: &[u8]) -> std::io::Result<usize> {
            let end = self
                .position
                .checked_add(value.len())
                .ok_or(std::io::ErrorKind::InvalidData)?;
            if self.expected.get(self.position..end) != Some(value) {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            self.position = end;
            Ok(value.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    struct Decoder<'a> {
        bytes: &'a [u8],
        position: usize,
    }
    impl<'a> Decoder<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], DataError> {
            let end = add(self.position, n)?;
            let bytes = self
                .bytes
                .get(self.position..end)
                .ok_or_else(|| invalid("truncated execution frame"))?;
            self.position = end;
            Ok(bytes)
        }
        fn word(&mut self) -> Result<usize, DataError> {
            let raw: [u8; 8] = self
                .take(8)?
                .try_into()
                .map_err(|_| invalid("truncated execution ordinal"))?;
            usize::try_from(u64::from_le_bytes(raw)).map_err(|_| limited())
        }
        fn array(&mut self, n: usize, element_bytes: usize) -> Result<&'a [u8], DataError> {
            if self.word()? != n {
                return Err(invalid("execution array declared length mismatch"));
            }
            self.take(mul(n, element_bytes)?)
        }
        fn floats(
            &mut self,
            n: usize,
            ledger: &mut AllocationLedger,
        ) -> Result<Vec<f64>, DataError> {
            let raw = self.array(n, 8)?;
            let mut values = reserve(ledger, n)?;
            for word in raw.chunks_exact(8) {
                values.push(f64::from_bits(u64::from_le_bytes(
                    word.try_into().map_err(|_| invalid("invalid float word"))?,
                )));
            }
            Ok(values)
        }
        fn ordinals(
            &mut self,
            n: usize,
            ledger: &mut AllocationLedger,
        ) -> Result<Vec<usize>, DataError> {
            let raw = self.array(n, 8)?;
            let mut values = reserve(ledger, n)?;
            for word in raw.chunks_exact(8) {
                values.push(
                    usize::try_from(u64::from_le_bytes(
                        word.try_into()
                            .map_err(|_| invalid("invalid ordinal word"))?,
                    ))
                    .map_err(|_| limited())?,
                );
            }
            Ok(values)
        }
        fn octets(
            &mut self,
            n: usize,
            ledger: &mut AllocationLedger,
        ) -> Result<Vec<u8>, DataError> {
            let raw = self.array(n, 1)?;
            let mut values = reserve(ledger, n)?;
            values.extend_from_slice(raw);
            Ok(values)
        }
    }
    // Generic serde visitors move strings but grow typed Vec carriers outside
    // the proxy ledger. Admit those concrete carriers before consuming the proxy.
    fn metadata_field<'a>(
        value: &'a alfars_core::resource::BoundedJsonValue,
        name: &str,
    ) -> Result<&'a alfars_core::resource::BoundedJsonValue, DataError> {
        let alfars_core::resource::BoundedJsonValue::Object(fields) = value else {
            return Err(invalid("execution metadata object required"));
        };
        fields
            .entries()
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
            .ok_or_else(|| invalid("required execution metadata field absent"))
    }
    fn metadata_array(
        value: &alfars_core::resource::BoundedJsonValue,
    ) -> Result<&[alfars_core::resource::BoundedJsonValue], DataError> {
        let alfars_core::resource::BoundedJsonValue::Array(values) = value else {
            return Err(invalid("execution metadata array required"));
        };
        Ok(values)
    }
    fn typed_vec_capacity<T>(len: usize) -> Result<usize, DataError> {
        // Pinned reserve_owner_slot grows from empty through 1,2,4,...;
        // try_reserve_exact/RawVec retains the requested element capacity.
        let slots = if len == 0 {
            0
        } else {
            len.checked_next_power_of_two().ok_or_else(limited)?
        };
        mul(slots, std::mem::size_of::<T>())
    }
    fn typed_metadata_capacity(
        proxy: &alfars_core::resource::BoundedJsonValue,
    ) -> Result<usize, DataError> {
        use alfars_core::resource::BoundedJsonValue;
        let parent = metadata_field(proxy, "parent_version")?;
        if !matches!(metadata_field(parent, "universe")?, BoundedJsonValue::Null) {
            return Err(invalid("execution parent must be Raw without universe"));
        }
        let basis = metadata_field(parent, "price_basis")?;
        let BoundedJsonValue::Object(fields) = basis else {
            return Err(invalid("execution parent must be Raw without universe"));
        };
        if fields.entries().len() != 1
            || !matches!(metadata_field(basis, "kind")?, BoundedJsonValue::String(kind) if kind == "raw")
        {
            return Err(invalid("execution parent must be Raw without universe"));
        }
        // Tag-only Raw has no retained serde Content collection. All remaining
        // variable carriers in these concrete metadata types are enumerated here.
        let mut total =
            typed_vec_capacity::<String>(metadata_array(metadata_field(proxy, "symbols")?)?.len())?;
        for name in ["observation", "partitions"] {
            total = add(
                total,
                typed_vec_capacity::<(String, String)>(
                    metadata_array(metadata_field(proxy, name)?)?.len(),
                )?,
            )?;
        }
        total = add(
            total,
            typed_vec_capacity::<String>(metadata_array(metadata_field(parent, "fields")?)?.len())?,
        )?;
        total = add(
            total,
            typed_vec_capacity::<TradingDate>(
                metadata_array(metadata_field(parent, "dates")?)?.len(),
            )?,
        )?;
        total = add(
            total,
            typed_vec_capacity::<InstrumentId>(
                metadata_array(metadata_field(parent, "instruments")?)?.len(),
            )?,
        )?;
        let inputs = metadata_array(metadata_field(parent, "inputs")?)?;
        total = add(
            total,
            typed_vec_capacity::<super::super::factor_state::StablePanelInputVersion>(
                inputs.len(),
            )?,
        )?;
        for input in inputs {
            total = add(
                total,
                typed_vec_capacity::<String>(
                    metadata_array(metadata_field(input, "fields")?)?.len(),
                )?,
            )?;
            let source = metadata_field(input, "source")?;
            total = add(
                total,
                typed_vec_capacity::<SourceRevision>(
                    metadata_array(metadata_field(source, "predecessors")?)?.len(),
                )?,
            )?;
        }
        Ok(total)
    }
    fn metadata_vec_bytes(m: &Metadata) -> Result<usize, DataError> {
        let v = &m.parent_version;
        let mut total = add(
            add(capacity(&m.symbols)?, capacity(&m.observation)?)?,
            capacity(&m.partitions)?,
        )?;
        for bytes in [
            capacity(&v.fields)?,
            capacity(&v.dates)?,
            capacity(&v.instruments)?,
            capacity(&v.inputs)?,
        ] {
            total = add(total, bytes)?;
        }
        for input in &v.inputs {
            total = add(
                add(total, capacity(&input.fields)?)?,
                capacity(&input.source.predecessors)?,
            )?;
        }
        Ok(total)
    }
    fn metadata_heap_bytes(m: &Metadata) -> Result<usize, DataError> {
        let mut total = version_bytes(&m.parent_version)?;
        total = add(
            add(
                add(total, text_bytes(&m.symbols)?)?,
                pair_bytes(&m.observation)?,
            )?,
            pair_bytes(&m.partitions)?,
        )?;
        for text in [
            &m.schema,
            &m.algorithm,
            &m.parent_payload,
            &m.source_name,
            &m.dataset,
            &m.carry_source.source_name,
            &m.carry_source.fingerprint,
        ] {
            total = add(total, text.capacity())?;
        }
        if let Some(context) = &m.carry_source.security_code_history {
            total = add(
                total,
                context
                    .retained_bytes()
                    .checked_sub(std::mem::size_of::<SecurityCodeHistorySnapshot>())
                    .ok_or_else(limited)?,
            )?;
        }
        Ok(total)
    }
    fn metadata_fixed_bytes() -> Result<usize, DataError> {
        add(
            std::mem::size_of::<DataExecutionPrices>(),
            add(
                SMALL_SCRATCH,
                mul(4, super::super::SNAPSHOT_OWNER_MAX_BYTES)?,
            )?,
        )
    }
    fn metadata_limits(k: usize) -> BoundedJsonLimits {
        BoundedJsonLimits {
            max_input_bytes: k,
            max_depth: 64,
            max_string_bytes: k,
            max_number_bytes: 32,
            max_container_entries: k,
            max_total_entries: k,
            max_total_values: k,
        }
    }
    fn decode_execution_metadata(
        bytes: &[u8],
        ledger: &mut AllocationLedger,
    ) -> Result<Metadata, DataError> {
        // The caller retains fixed Self/scratch/snapshot owners. Each parser
        // reservation may transiently retain old and new backing allocations.
        let parser_grant = ledger
            .limit()
            .checked_sub(ledger.current())
            .ok_or_else(limited)?
            / 2;
        if parser_grant == 0 {
            return Err(limited());
        }
        let parser_escrow = mul(2, parser_grant)?;
        charge(ledger, parser_escrow)?;
        let mut parser = AllocationLedger::new(parser_grant);
        let proxy = alfars_core::resource::parse_bounded_json(
            bytes,
            metadata_limits(bytes.len()),
            &mut parser,
        )
        .map_err(|error| match error {
            alfars_core::resource::BoundedJsonError::Allocation(_) => limited(),
            other => invalid(other.to_string()),
        })?;
        // Parser stack has dropped; the returned proxy retains P. Keep all of P
        // charged outside serde even when its private ledger releases carriers.
        let proxy_bytes = parser.current();
        ledger.release(parser_escrow);
        charge(ledger, proxy_bytes)?;
        let typed_bytes = typed_metadata_capacity(&proxy)?;
        let moving_bytes = mul(2, typed_bytes)?;
        charge(ledger, moving_bytes)?;
        let phase_bytes = add(proxy_bytes, moving_bytes)?;
        // Isolate serde's logical fixed-node bookkeeping from the outer physical
        // reservation. It cannot free spendable P or typed-growth escrow.
        let mut conversion = AllocationLedger::new(add(metadata_fixed_bytes()?, phase_bytes)?);
        charge(&mut conversion, proxy_bytes)?;
        let metadata: Metadata = proxy
            .deserialize_owned(&mut conversion, &mut FixedNodeProbe::disabled())
            .map_err(|error| match error {
                alfars_core::resource::BoundedJsonDeserializeError::Allocation(_) => limited(),
                other => invalid(other.to_string()),
            })?;
        // No proxy remains. Settle actual typed owners, never conversion.current:
        // generic fallible Vec visitors do not charge their destination vectors.
        let snapshot_bytes = mul(4, super::super::SNAPSHOT_OWNER_MAX_BYTES)?;
        let heap_bytes = metadata_heap_bytes(&metadata)?;
        if metadata_vec_bytes(&metadata)? > typed_bytes
            || heap_bytes > add(add(proxy_bytes, typed_bytes)?, snapshot_bytes)?
        {
            return Err(limited());
        }
        ledger.release(add(phase_bytes, snapshot_bytes)?);
        charge(ledger, heap_bytes)?;
        Ok(metadata)
    }
    impl DataExecutionPrices {
        pub fn reopen_evidence(
            encoded: &[u8],
            additional_allocation_bytes: usize,
        ) -> Result<Self, DataError> {
            let body_len = encoded
                .len()
                .checked_sub(32)
                .ok_or_else(|| invalid("truncated execution evidence"))?;
            let body = &encoded[..body_len];
            let actual = Sha256::digest(body);
            if actual.as_slice() != &encoded[body_len..] {
                return Err(invalid("execution frame checksum mismatch"));
            }
            let mut reader = Decoder {
                bytes: body,
                position: 0,
            };
            if reader.take(MAGIC.len())? != MAGIC {
                return Err(invalid("unsupported execution frame"));
            }
            let k = reader.word()?;
            let metadata_bytes = reader.take(k)?;
            if k == 0 {
                return Err(invalid("empty execution metadata"));
            }
            let mut ledger = AllocationLedger::new(additional_allocation_bytes);
            charge(&mut ledger, metadata_fixed_bytes()?)?;
            let metadata = decode_execution_metadata(metadata_bytes, &mut ledger)?;
            let mut comparison = CompareWriter {
                expected: metadata_bytes,
                position: 0,
            };
            metadata.write(&mut comparison)?;
            if comparison.position != k {
                return Err(invalid("noncanonical execution metadata"));
            }
            let p = metadata.parent_version.dates.len();
            let n = metadata.parent_version.instruments.len();
            let start = usize::try_from(metadata.output_start).map_err(|_| limited())?;
            let r = p
                .checked_sub(start)
                .ok_or_else(|| invalid("execution output start out of range"))?;
            if n == 0 || r < 2 {
                return Err(invalid("empty execution axes"));
            }
            let pn = mul(p, n)?;
            let rn = mul(r, n)?;
            let factors = reader.floats(pn, &mut ledger)?;
            let close_anchor_rows = reader.ordinals(n, &mut ledger)?;
            let execution_anchor_rows = reader.ordinals(n, &mut ledger)?;
            let anchors = reader.floats(n, &mut ledger)?;
            let close_anchor_prices = reader.floats(n, &mut ledger)?;
            let execution_anchor_prices = reader.floats(n, &mut ledger)?;
            let h = reader.word()?;
            if h > mul(start, n)? {
                return Err(invalid("execution prefix length exceeds parent prefix"));
            }
            let prefix_bytes = reader.take(mul(h, 34)?)?;
            let mut prefix_reader = Decoder {
                bytes: prefix_bytes,
                position: 0,
            };
            let mut prefix_nodes = reserve(&mut ledger, h)?;
            for _ in 0..h {
                let row = prefix_reader.word()?;
                let asset = prefix_reader.word()?;
                let raw = f64::from_bits(u64::from_le_bytes(
                    prefix_reader
                        .take(8)?
                        .try_into()
                        .map_err(|_| invalid("prefix raw"))?,
                ));
                let adjusted = f64::from_bits(u64::from_le_bytes(
                    prefix_reader
                        .take(8)?
                        .try_into()
                        .map_err(|_| invalid("prefix adjusted"))?,
                ));
                let missing = prefix_reader.take(1)?[0];
                let whole_day = prefix_reader.take(1)?[0];
                prefix_nodes.push(PrefixNode {
                    row,
                    asset,
                    raw,
                    adjusted,
                    missing,
                    whole_day,
                    previous: usize::MAX,
                });
            }
            let prefix_tail = filled(&mut ledger, n, usize::MAX)?;
            let output_whole_day = reader.octets(rn, &mut ledger)?;
            let raw_close = reader.floats(rn, &mut ledger)?;
            let raw_execution = reader.floats(rn, &mut ledger)?;
            let adjusted_close = reader.floats(rn, &mut ledger)?;
            let adjusted_execution = reader.floats(rn, &mut ledger)?;
            let close_missing = reader.octets(rn, &mut ledger)?;
            let execution_missing = reader.octets(rn, &mut ledger)?;
            let effective_close = reader.floats(rn, &mut ledger)?;
            let effective_execution = reader.floats(rn, &mut ledger)?;
            let close_kind = reader.octets(rn, &mut ledger)?;
            let execution_kind = reader.octets(rn, &mut ledger)?;
            let share_scales = reader.floats(rn, &mut ledger)?;
            if reader.position != body.len() {
                return Err(invalid("trailing execution frame bytes"));
            }
            let mut result = Self {
                metadata,
                factors,
                close_anchor_rows,
                execution_anchor_rows,
                anchors,
                close_anchor_prices,
                execution_anchor_prices,
                prefix_nodes,
                prefix_tail,
                output_whole_day,
                raw_close,
                raw_execution,
                adjusted_close,
                adjusted_execution,
                close_missing,
                execution_missing,
                effective_close,
                effective_execution,
                close_kind,
                execution_kind,
                share_scales,
                fingerprint: hex_digest(&actual),
            };
            result.rebuild_prefix_index()?;
            result.validate_integrity()?;
            if add(result.retained_allocation_bytes()?, SMALL_SCRATCH)?
                > additional_allocation_bytes
            {
                return Err(limited());
            }
            Ok(result)
        }
    }

    struct RawProjection<'a> {
        dates: &'a [TradingDate],
        instruments: &'a [InstrumentId],
        columns: &'a [usize],
        first: usize,
        input_columns: usize,
        values: [&'a [f64]; 3],
        missing: [&'a [Option<MissingReason>]; 3],
    }
    struct RawValues<'a>(&'a RawProjection<'a>);
    struct RawMissing<'a>(&'a RawProjection<'a>);
    impl Serialize for RawValues<'_> {
        fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            let p = self.0;
            let mut sequence = s.serialize_seq(Some(3 * p.dates.len() * p.columns.len()))?;
            for role in 0..3 {
                for row in 0..p.dates.len() {
                    for col in p.columns {
                        let k = (p.first + row) * p.input_columns + col;
                        let value = if p.missing[role][k].is_none() {
                            Some(p.values[role][k])
                        } else {
                            None
                        };
                        sequence.serialize_element(&value)?;
                    }
                }
            }
            sequence.end()
        }
    }
    impl Serialize for RawMissing<'_> {
        fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            let p = self.0;
            let mut sequence = s.serialize_seq(Some(3 * p.dates.len() * p.columns.len()))?;
            for role in 0..3 {
                for row in 0..p.dates.len() {
                    for col in p.columns {
                        sequence.serialize_element(
                            &p.missing[role][(p.first + row) * p.input_columns + col],
                        )?;
                    }
                }
            }
            sequence.end()
        }
    }
    #[derive(Serialize)]
    struct RawWire<'a> {
        schema_version: &'static str,
        layout: &'static str,
        channel_count: usize,
        dates: &'a [TradingDate],
        instruments: &'a [InstrumentId],
        values: RawValues<'a>,
        missing: RawMissing<'a>,
    }
    impl RawProjection<'_> {
        fn fingerprint(&self) -> Result<String, DataError> {
            mul(mul(self.dates.len(), self.columns.len())?, 3)?;
            let wire = RawWire {
                schema_version: "panel.v1",
                layout: "channel_date_instrument_c",
                channel_count: 3,
                dates: self.dates,
                instruments: self.instruments,
                values: RawValues(self),
                missing: RawMissing(self),
            };
            let mut sink = alfars_core::resource::Sha256Sink::new();
            json(&mut sink, &wire)?;
            Ok(hex_digest(&sink.finish().1))
        }
        fn quote(&self, role: usize, row: usize, asset: usize) -> (f64, u8) {
            let k = (self.first + row) * self.input_columns + self.columns[asset];
            let missing = reason(&self.missing[role][k]);
            (
                if missing == 0 {
                    self.values[role][k]
                } else {
                    UNAVAILABLE
                },
                missing,
            )
        }
        fn selected(
            &self,
            role: usize,
            row: usize,
            asset: usize,
            factor: f64,
            anchor: f64,
        ) -> Result<(f64, u8, f64), DataError> {
            let (raw, missing) = self.quote(role, row, asset);
            if missing == 0 {
                let (joined, factor_missing) = self.quote(0, row, asset);
                if factor_missing != 0 || joined.to_bits() != factor.to_bits() {
                    return Err(invalid("execution physical/canonical factor join mismatch"));
                }
            }
            Ok((raw, missing, adjusted(raw, missing, factor, anchor)?))
        }
    }

    impl DailyFactorInputs {
        pub fn research_execution_prices(
            &self,
            env: &AssembledDataEnv,
            window: DateRange,
            instruments: &[InstrumentId],
            additional_allocation_bytes: usize,
        ) -> Result<DataExecutionPrices, DataError> {
            if instruments.is_empty() || instruments.windows(2).any(|w| w[0] >= w[1]) {
                return Err(invalid(
                    "execution request instruments must be nonempty and ordered",
                ));
            }
            let seeded = self.research_available_close_seed_window(window, instruments)?;
            let first = self
                .dates()
                .iter()
                .position(|d| d.date() == seeded.start)
                .ok_or_else(|| invalid("execution seed start absent"))?;
            let end = self
                .dates()
                .iter()
                .position(|d| d.date() == seeded.end)
                .and_then(|i| i.checked_add(1))
                .ok_or_else(|| invalid("execution seed end absent"))?;
            let output = self
                .dates()
                .iter()
                .position(|d| d.date() == window.start)
                .ok_or_else(|| invalid("execution predecessor absent"))?;
            let p = end.checked_sub(first).ok_or_else(limited)?;
            let start = output.checked_sub(first).ok_or_else(limited)?;
            let r = p.checked_sub(start).ok_or_else(limited)?;
            if r < 2 {
                return Err(invalid(
                    "execution suffix needs predecessor and replay sessions",
                ));
            }
            let n = instruments.len();
            let pn = mul(p, n)?;
            let rn = mul(r, n)?;
            let mut ledger = AllocationLedger::new(additional_allocation_bytes);
            // This charge precedes source/version/index ownership. It bounds
            // simultaneous runtime and stable source chains, key buffers, maps,
            // scope vectors, calendar strings, observation snapshots, partition
            // path strings, and metadata serializers. Dense owners are separate.
            let calendar = self.raw.version().calendar();
            let context_budget = usize::try_from(env.code_history_budget(
                calendar.source(),
                8,
                u64::try_from(additional_allocation_bytes).map_err(|_| limited())?,
            )?)
            .map_err(|_| limited())?;
            let source_size =
                alfars_core::resource::live_bytes(&self.source_version).map_err(|_| limited())?;
            // DataVersion stores a handle, not the registry name. Stable source
            // revisions own N*R names; runtime sort keys can retain two names
            // per input at less than twice their encoded length. Two further
            // names cover the current conversion temporary and Metadata.dataset.
            // Hash writers stream and do not retain JSON-sized name copies.
            let dataset_name_bytes = env
                .registry
                .panel_metadata(&self.source_version.dataset)?
                .name
                .len();
            let mut revisions = 0usize;
            let mut revision = Some(&self.source_version);
            while let Some(value) = revision {
                if value.dataset != self.source_version.dataset {
                    return Err(invalid("execution source predecessor crosses dataset"));
                }
                revisions = add(revisions, 1)?;
                revision = value.supersedes.as_deref();
            }
            let dataset_name_copies = add(add(mul(n, revisions)?, mul(n, 4)?)?, 2)?;
            let dataset_name_bound = mul(dataset_name_copies, dataset_name_bytes)?;
            let calendar_size = alfars_core::resource::live_bytes(&(
                calendar.source(),
                calendar.market(),
                calendar.rule_schema(),
                calendar.content_fingerprint(),
            ))
            .map_err(|_| limited())?;
            let mut metadata_bound = add(mul(mul(source_size, n)?, 32)?, mul(calendar_size, 32)?)?;
            metadata_bound = add(metadata_bound, dataset_name_bound)?;
            let symbol_bytes = instruments.iter().try_fold(0usize, |total, id| {
                let symbol = env
                    .symbol_ids
                    .get(&id.as_u64())
                    .ok_or_else(|| invalid("execution instrument has no bound symbol"))?;
                add(total, symbol.len())
            })?;
            metadata_bound = add(metadata_bound, mul(symbol_bytes, 4)?)?;
            for value in [
                mul(n, 8192)?,
                mul(p, 2048)?,
                mul(8, super::super::SNAPSHOT_OWNER_MAX_BYTES)?,
                1024 * 1024,
            ] {
                metadata_bound = add(metadata_bound, value)?;
            }
            metadata_bound = add(metadata_bound, context_budget)?;
            charge(&mut ledger, metadata_bound)?;
            charge(&mut ledger, std::mem::size_of::<DataExecutionPrices>())?;
            let columns = instruments
                .iter()
                .map(|id| {
                    self.instruments().binary_search(id).map_err(|_| {
                        invalid("execution dependency absent from leased calculation axis")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let fields = vec![
                FieldName::new("adj_factor"),
                FieldName::new("close"),
                FieldName::new("vwap"),
            ];
            let scope = DailyFactorScope {
                first,
                end,
                instruments: instruments.to_vec(),
                columns,
                mask_fingerprint: String::new(),
            };
            let runtime = self.version(
                &env.registry,
                fields.clone(),
                fields,
                PanelPriceBasis::Raw,
                false,
                &scope,
            )?;
            let parent_version = StablePanelVersion::from_runtime(
                &runtime,
                &self.dates()[first..end],
                instruments,
                &env.registry,
                "1d",
                None,
                None,
            )?;
            // Authenticate the closed stable declaration against the registry
            // without allocating a raw Panel or numerical wire.
            parent_version.try_into_version_for_axes(
                &parent_version.dates,
                instruments,
                &env.registry,
            )?;
            drop(runtime);
            let dataset = parent_version
                .inputs
                .first()
                .ok_or_else(|| invalid("execution source absent"))?
                .source
                .current
                .dataset_key
                .clone();
            if parent_version
                .inputs
                .iter()
                .any(|i| i.source.current.dataset_key != dataset)
            {
                return Err(invalid("execution roles span datasets"));
            }
            let source_name = env
                .dataset_sources
                .get(&dataset)
                .ok_or_else(|| invalid("execution dataset unbound"))?;
            let root = env
                .tushare_roots
                .get(source_name)
                .ok_or_else(|| invalid("execution dataset not TuShare"))?;
            // The source reader owns a root PathBuf; unusual configured path
            // lengths are measured before that clone, not hidden in a constant.
            charge(&mut ledger, mul(add(root.len(), source_name.len())?, 4)?)?;
            self.read_lease
                .ensure_root(Path::new(root))
                .map_err(|e| invalid(e.to_string()))?;
            let handle = env.registry.resolve(&dataset)?;
            let descriptor = env.registry.descriptor(&handle);
            if !env
                .sources
                .iter()
                .any(|(name, id)| name == source_name && *id == descriptor.source)
            {
                return Err(invalid("execution source/dataset registry handle mismatch"));
            }
            let as_of = Timestamp::from_micros(parent_version.as_of_micros);
            if source_name != &parent_version.calendar.source_name
                && (env.security_code_history(source_name).is_some()
                    || env
                        .security_code_history(&parent_version.calendar.source_name)
                        .is_some())
            {
                return Err(invalid(
                    "execution source differs from calendar context source",
                ));
            }
            let expected_context =
                env.code_history_snapshot(&parent_version.calendar.source_name, Some(as_of))?;
            let context = env.code_history_snapshot(source_name, Some(as_of))?;
            if self.security_code_history != expected_context
                || context != expected_context
                || parent_version.security_code_history != expected_context
            {
                return Err(invalid("execution raw/dataset/calendar context differs"));
            }
            let source = TushareHiveSource::new(descriptor.source, root)
                .with_security_code_history(
                    env.security_code_history(source_name).cloned(),
                    Some(as_of),
                )?;
            let symbols = instruments
                .iter()
                .map(|id| {
                    env.symbol_ids
                        .get(&id.as_u64())
                        .cloned()
                        .ok_or_else(|| invalid("execution instrument has no bound symbol"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let index = symbols
                .iter()
                .enumerate()
                .map(|(i, symbol)| (symbol.clone(), i))
                .collect::<BTreeMap<_, _>>();
            super::super::security_code_history::validate_context_symbols(
                context.as_ref(),
                &symbols,
            )?;
            if index.len() != n {
                return Err(invalid("execution duplicate or previous-code symbol axis"));
            }
            let projection = RawProjection {
                dates: &self.dates()[first..end],
                instruments,
                columns: &scope.columns,
                first,
                input_columns: self.instruments().len(),
                values: [
                    self.raw.field_values(&FieldName::new("adj_factor"))?,
                    self.raw.field_values(&FieldName::new("close"))?,
                    self.raw.field_values(&FieldName::new("vwap"))?,
                ],
                missing: [
                    self.raw.field_missing(&FieldName::new("adj_factor"))?,
                    self.raw.field_missing(&FieldName::new("close"))?,
                    self.raw.field_missing(&FieldName::new("vwap"))?,
                ],
            };
            let parent_payload = projection.fingerprint()?;
            let factors = filled(&mut ledger, pn, UNAVAILABLE)?;
            let close_anchor_rows = filled(&mut ledger, n, usize::MAX)?;
            let execution_anchor_rows = filled(&mut ledger, n, usize::MAX)?;
            let anchors = filled(&mut ledger, n, UNAVAILABLE)?;
            let close_anchor_prices = filled(&mut ledger, n, UNAVAILABLE)?;
            let execution_anchor_prices = filled(&mut ledger, n, UNAVAILABLE)?;
            let prefix_tail = filled(&mut ledger, n, usize::MAX)?;
            // Suffix planes are not needed by either source decoder. Admit them
            // only after the complete suspension support has actually dropped.
            let mut row_factors = filled(&mut ledger, n, None::<f64>)?;
            let partition_budget = ledger
                .limit()
                .checked_sub(ledger.current())
                .ok_or_else(limited)?;
            if partition_budget == 0 {
                return Err(limited());
            }
            let observation = source.bounded_observation_snapshot(partition_budget)?;
            let mut result = DataExecutionPrices {
                metadata: Metadata {
                    schema: SCHEMA.into(),
                    algorithm: ALGORITHM.into(),
                    parent_version,
                    parent_payload,
                    output_start: u64::try_from(start).map_err(|_| limited())?,
                    symbols,
                    source_name: source_name.clone(),
                    dataset,
                    observation,
                    partitions: Vec::with_capacity(p),
                    carry_source: CarrySource {
                        source_name: source_name.clone(),
                        as_of_micros: as_of.micros(),
                        security_code_history: context,
                        fingerprint: String::new(),
                    },
                },
                factors,
                close_anchor_rows,
                execution_anchor_rows,
                anchors,
                close_anchor_prices,
                execution_anchor_prices,
                prefix_nodes: Vec::new(),
                prefix_tail,
                output_whole_day: Vec::new(),
                raw_close: Vec::new(),
                raw_execution: Vec::new(),
                adjusted_close: Vec::new(),
                adjusted_execution: Vec::new(),
                close_missing: Vec::new(),
                execution_missing: Vec::new(),
                effective_close: Vec::new(),
                effective_execution: Vec::new(),
                close_kind: Vec::new(),
                execution_kind: Vec::new(),
                share_scales: Vec::new(),
                fingerprint: String::new(),
            };
            for (row, date) in projection.dates.iter().enumerate() {
                row_factors.fill(None);
                result
                    .metadata
                    .partitions
                    .push(super::super::share_scale::read_factors(
                        Path::new(root),
                        *date,
                        &index,
                        &mut row_factors,
                        partition_budget,
                    )?);
                for (i, factor) in row_factors.iter().enumerate() {
                    result.factors[row * n + i] = factor.unwrap_or(UNAVAILABLE);
                }
            }
            let row_bytes = capacity(&row_factors)?;
            drop(row_factors);
            ledger.release(row_bytes);
            drop(index);
            if result.retained_allocation_bytes()? > ledger.current() {
                return Err(limited());
            }
            for i in 0..n {
                for (role, close) in [(1usize, true), (2usize, false)] {
                    let row = (0..p)
                        .find(|row| {
                            projection.quote(role, *row, i).1 == 0
                                && valid(result.factors[row * n + i])
                        })
                        .ok_or_else(|| invalid("execution FirstValid role anchor absent"))?;
                    let factor = result.factors[row * n + i];
                    let (raw, _, _) = projection.selected(role, row, i, factor, factor)?;
                    if close {
                        result.close_anchor_rows[i] = row;
                        result.close_anchor_prices[i] = raw;
                        result.anchors[i] = factor;
                    } else {
                        if result.anchors[i].to_bits() != factor.to_bits() {
                            return Err(invalid("execution role anchor factors differ"));
                        }
                        result.execution_anchor_rows[i] = row;
                        result.execution_anchor_prices[i] = raw;
                    }
                }
            }
            // Every actual factor keeps the generic share-scale positivity bound,
            // including genuine observations outside the execution quote demand.
            for (k, factor) in result.factors.iter().copied().enumerate() {
                if !absent(factor) && (!valid(factor) || !valid(factor / result.anchors[k % n])) {
                    return Err(invalid("invalid execution parent factor/anchor ratio"));
                }
            }
            // F is gone. Q gets only the remaining grant after the current
            // retained owners and metadata M/J. The helper admits all three masks
            // and source/decode scratch, not merely the retained whole_day mask.
            let support_budget = ledger
                .limit()
                .checked_sub(ledger.current())
                .ok_or_else(limited)?;
            let support = env.daily_style_suspensions(
                source_name,
                projection.dates,
                &result.metadata.symbols,
                as_of,
                support_budget,
            )?;
            charge(&mut ledger, support.retained_bytes())?;
            if support.whole_day.len() != pn
                || support.security_code_history() != expected_context.as_ref()
            {
                return Err(invalid("execution suspension shape or context mismatch"));
            }
            result.metadata.carry_source.fingerprint = support.fingerprint().to_string();
            let mut prefix_first = vec![start; n]; // covered by metadata_bound
            let mut h = 0usize;
            for (i, begin) in prefix_first.iter_mut().enumerate() {
                if start != 0
                    && support.whole_day[start * n + i]
                    && (projection.quote(1, start, i).1 != 0
                        || projection.quote(2, start, i).1 != 0)
                {
                    let mut row = start - 1;
                    loop {
                        h = add(h, 1)?;
                        *begin = row;
                        if projection.quote(1, row, i).1 == 0
                            || !support.whole_day[row * n + i]
                            || row == 0
                        {
                            break;
                        }
                        row -= 1;
                    }
                }
            }
            result.prefix_nodes = reserve(&mut ledger, h)?;
            for row in 0..start {
                for (i, begin) in prefix_first.iter().enumerate() {
                    if row >= *begin {
                        let (raw, missing, adjusted) = projection.selected(
                            1,
                            row,
                            i,
                            result.factors[row * n + i],
                            result.anchors[i],
                        )?;
                        result.prefix_nodes.push(PrefixNode {
                            row,
                            asset: i,
                            raw,
                            adjusted,
                            missing,
                            whole_day: u8::from(support.whole_day[row * n + i]),
                            previous: usize::MAX,
                        });
                    }
                }
            }
            result.rebuild_prefix_index()?;
            result.output_whole_day = filled(&mut ledger, rn, 0u8)?;
            let mut prior_close = filled(&mut ledger, n, UNAVAILABLE)?;
            for i in 0..n {
                let mut prior = UNAVAILABLE;
                if prefix_first[i] < start {
                    for row in prefix_first[i]..start {
                        let (_, missing, value) = projection.selected(
                            1,
                            row,
                            i,
                            result.factors[row * n + i],
                            result.anchors[i],
                        )?;
                        prior = effective(
                            value,
                            missing,
                            u8::from(support.whole_day[row * n + i]),
                            row,
                            prior,
                        )
                        .0;
                    }
                }
                prior_close[i] = prior;
                for row in start..p {
                    result.output_whole_day[(row - start) * n + i] =
                        u8::from(support.whole_day[row * n + i]);
                }
            }
            #[cfg(test)]
            tests::capture_support(&result, &support, source_name, as_of, &mut ledger)?;
            let support_bytes = support.retained_bytes();
            drop(support);
            ledger.release(support_bytes);
            drop(prefix_first);
            result.raw_close = filled(&mut ledger, rn, UNAVAILABLE)?;
            result.raw_execution = filled(&mut ledger, rn, UNAVAILABLE)?;
            result.adjusted_close = filled(&mut ledger, rn, UNAVAILABLE)?;
            result.adjusted_execution = filled(&mut ledger, rn, UNAVAILABLE)?;
            result.close_missing = filled(&mut ledger, rn, 1u8)?;
            result.execution_missing = filled(&mut ledger, rn, 1u8)?;
            result.effective_close = filled(&mut ledger, rn, UNAVAILABLE)?;
            result.effective_execution = filled(&mut ledger, rn, UNAVAILABLE)?;
            result.close_kind = filled(&mut ledger, rn, 0u8)?;
            result.execution_kind = filled(&mut ledger, rn, 0u8)?;
            result.share_scales = filled(&mut ledger, rn, UNAVAILABLE)?;
            for (i, prior) in prior_close.iter().copied().enumerate() {
                let mut prior = prior;
                for row in start..p {
                    let k = (row - start) * n + i;
                    let factor = result.factors[row * n + i];
                    let whole = result.output_whole_day[k];
                    let close = projection.selected(1, row, i, factor, result.anchors[i])?;
                    let execution = projection.selected(2, row, i, factor, result.anchors[i])?;
                    result.raw_close[k] = close.0;
                    result.close_missing[k] = close.1;
                    result.adjusted_close[k] = close.2;
                    result.raw_execution[k] = execution.0;
                    result.execution_missing[k] = execution.1;
                    result.adjusted_execution[k] = execution.2;
                    let effective_close = effective(close.2, close.1, whole, row, prior);
                    let effective_execution =
                        effective(execution.2, execution.1, whole, row, prior);
                    result.effective_close[k] = effective_close.0;
                    result.close_kind[k] = effective_close.1;
                    result.effective_execution[k] = effective_execution.0;
                    result.execution_kind[k] = effective_execution.1;
                    result.share_scales[k] = if absent(factor) {
                        UNAVAILABLE
                    } else {
                        factor / result.anchors[i]
                    };
                    prior = effective_close.0;
                }
            }
            let prior_bytes = capacity(&prior_close)?;
            drop(prior_close);
            ledger.release(prior_bytes);
            // Closing observation/context checks run under the original lease,
            // after Q drops. They share F's remaining serial workspace.
            let closing_budget = ledger
                .limit()
                .checked_sub(ledger.current())
                .ok_or_else(limited)?;
            if source.bounded_observation_snapshot(closing_budget)? != result.metadata.observation
                || env.code_history_snapshot(source_name, Some(as_of))? != expected_context
                || env.code_history_snapshot(
                    &result.parent_version().calendar.source_name,
                    Some(as_of),
                )? != expected_context
            {
                return Err(invalid(
                    "execution source observation or code history changed",
                ));
            }
            result.check_semantics()?;
            result.fingerprint = result.computed_fingerprint()?;
            if add(result.retained_allocation_bytes()?, SMALL_SCRATCH)?
                > additional_allocation_bytes
            {
                return Err(limited());
            }
            // All local scope/source/selection/decoder owners drop on return.
            // Caller still holds D; only the later into_read_lease transition
            // permits releasing D-L, with L measured from the surviving lease.
            Ok(result)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use alfars_core::temporal::Date;

        const CAP: usize = 512 * 1024 * 1024;

        #[test]
        #[ignore = "Genuine admitted legacy/pair metadata writer parity; no market acceptance"]
        fn security_code_history_two_issuer_manual_wire_real() -> Result<(), DataError> {
            use crate::security_code_history::{
                ACQUISITION_MAX_BYTES, SECOND_AUTHORITY_OBSERVED, SECOND_MANIFEST_SHA256,
                authority_test_manifest, authority_test_second_manifest,
                load_security_code_history,
            };
            let original = authority_test_manifest()?;
            let second = authority_test_second_manifest()?;
            let original_digest =
                "cb3f466a3e4c9667539f7a9917bf18b082ad21174d26013ee5c8199608afbe29";
            for second_source in [None, Some((second.as_path(), SECOND_MANIFEST_SHA256))] {
                let owner = load_security_code_history(
                    &original,
                    original_digest,
                    "tushare_daily",
                    second_source,
                    ACQUISITION_MAX_BYTES,
                )?;
                let context = owner.at_cutoff(Timestamp::from_micros(SECOND_AUTHORITY_OBSERVED))?;
                // A fixed writer prevents an unbounded evidence Vec. The
                // snapshot decoder has the central two-profile owner ceiling.
                let mut storage = [0u8; SMALL_SCRATCH];
                let mut writer = std::io::Cursor::new(storage.as_mut_slice());
                snapshot(&mut writer, Some(&context))?;
                let length = usize::try_from(writer.position()).map_err(|_| limited())?;
                let wire = &storage[..length];
                let reopened: SecurityCodeHistorySnapshot =
                    serde_json::from_slice(wire).map_err(|error| invalid(error.to_string()))?;
                assert_eq!(reopened, context);
                assert_eq!(
                    reopened.profiles().len(),
                    if second_source.is_some() { 2 } else { 1 }
                );
                let text = std::str::from_utf8(wire).map_err(|error| invalid(error.to_string()))?;
                if second_source.is_none() {
                    // Preserve the old manual writer's exact thirteen-key order.
                    let mut rest = text;
                    for key in [
                        "\"authority_observed_at_micros\":",
                        "\"authority_sha256\":",
                        "\"authority_url\":",
                        "\"canonical_symbol\":",
                        "\"content_fingerprint\":",
                        "\"effective_date\":",
                        "\"listing_date\":",
                        "\"manifest_sha256\":",
                        "\"previous_symbol\":",
                        "\"rule_version\":",
                        "\"run_cutoff_micros\":",
                        "\"schema_version\":",
                        "\"source_name\":",
                    ] {
                        let offset = rest.find(key).expect("legacy manual key");
                        rest = &rest[offset + key.len()..];
                    }
                    assert!(!text.contains("\"profiles\":"));
                } else {
                    assert_eq!(reopened.profiles()[0].canonical_symbol(), "001872.SZ");
                    assert_eq!(reopened.profiles()[1].canonical_symbol(), "001914.SZ");
                    assert!(text.starts_with("{\"content_fingerprint\":"));
                    assert!(text.contains("\"profiles\":[{"));
                }
            }
            println!(
                "CODE_HISTORY_PAIR_MANUAL_WIRE_OK legacy_order=true complete_pair=true typed_roundtrip=true"
            );
            Ok(())
        }

        std::thread_local! {
            static SUPPORT_CAPTURE_ARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        struct SupportCaptureGuard;

        impl SupportCaptureGuard {
            fn arm() -> Self {
                let requested = [
                    option_env!("ALFARS_TEST_EXECUTION_DATA_CAPTURE_PATH").is_some(),
                    option_env!("ALFARS_TEST_EXECUTION_RAW_CAPTURE_PATH").is_some(),
                    option_env!("ALFARS_TEST_EXECUTION_SUPPORT_CAPTURE_PATH").is_some(),
                ];
                assert!(
                    requested.iter().all(|value| *value) || requested.iter().all(|value| !*value),
                    "the projection golden requires all three capture destinations or none"
                );
                SUPPORT_CAPTURE_ARMED.with(|armed| assert!(!armed.replace(requested[0])));
                Self
            }

            fn finish(self) {
                SUPPORT_CAPTURE_ARMED
                    .with(|armed| assert!(!armed.get(), "support capture hook was not reached"));
            }
        }

        impl Drop for SupportCaptureGuard {
            fn drop(&mut self) {
                SUPPORT_CAPTURE_ARMED.with(|armed| armed.set(false));
            }
        }

        fn capture_path_bytes(destination: &'static str) -> Result<usize, DataError> {
            if !cfg!(all(
                target_os = "windows",
                target_arch = "x86_64",
                target_pointer_width = "64",
                target_feature = "sse2",
                not(miri)
            )) {
                return Err(invalid(
                    "capture source tuple requires Windows x86_64 SSE2 without Miri",
                ));
            }
            let path = Path::new(destination);
            if !path.is_absolute() {
                return Err(invalid("capture destination must be absolute"));
            }
            // Borrowed static path; Windows conversion uses the accepted native
            // path bound. OpenOptions and File are fixed, separately owned state.
            add(
                add(mul(path.as_os_str().as_encoded_bytes().len(), 6)?, 1038)?,
                add(
                    std::mem::size_of::<std::fs::OpenOptions>(),
                    std::mem::size_of::<std::fs::File>(),
                )?,
            )
        }

        pub(super) fn capture_support(
            prices: &DataExecutionPrices,
            support: &super::super::super::daily_styles::DailyStyleSuspensions,
            source: &str,
            as_of: Timestamp,
            ledger: &mut AllocationLedger,
        ) -> Result<(), DataError> {
            use std::io::Write;
            if !SUPPORT_CAPTURE_ARMED.with(|armed| armed.replace(false)) {
                return Ok(());
            }
            let destination = option_env!("ALFARS_TEST_EXECUTION_SUPPORT_CAPTURE_PATH")
                .ok_or_else(|| invalid("armed support capture has no destination"))?;
            // This is an observation of the existing two-symbol golden only.
            // No production/full-market caller can arm this private test state.
            let dates = &prices.parent_version().dates;
            let instruments = prices.instruments();
            if source != "tushare_daily"
                || instruments.len() != 2
                || dates.len() > 2048
                || support.security_code_history().is_some()
                || !prices.symbols().iter().any(|symbol| symbol == "600018.SH")
                || !prices.symbols().iter().any(|symbol| symbol == "000620.SZ")
                || dates.first().map(|day| day.date()) != Date::from_civil(2006, 3, 17)
                || dates.last().map(|day| day.date()) != Date::from_civil(2010, 1, 6)
            {
                return Err(invalid(
                    "support capture differs from the existing golden axes/context",
                ));
            }
            let cells = mul(dates.len(), instruments.len())?;
            if [
                support.whole_day.len(),
                support.before_listing.len(),
                support.known.len(),
            ]
            .into_iter()
            .any(|length| length != cells)
            {
                return Err(invalid("support capture has incomplete mask coverage"));
            }
            // A fixed binary stream avoids a JSON tree or output buffer. Every
            // numeric write owns eight bytes; each mask write owns one byte.
            let scalar = add(
                8,
                add(
                    1,
                    add(std::mem::size_of::<u64>(), std::mem::size_of::<usize>())?,
                )?,
            )?;
            let iterators = add(
                std::mem::size_of::<std::slice::Iter<'_, TradingDate>>(),
                add(
                    std::mem::size_of::<
                        std::iter::Zip<
                            std::slice::Iter<'_, InstrumentId>,
                            std::slice::Iter<'_, String>,
                        >,
                    >(),
                    std::mem::size_of::<std::slice::Iter<'_, bool>>(),
                )?,
            )?;
            let scratch = add(capture_path_bytes(destination)?, add(scalar, iterators)?)?;
            charge(ledger, scratch)?;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(Path::new(destination))
                .map_err(|_| invalid("support capture create failed"))?;
            fn write(file: &mut std::fs::File, bytes: &[u8]) -> Result<(), DataError> {
                file.write_all(bytes)
                    .map_err(|_| invalid("support capture write failed"))
            }
            fn number(file: &mut std::fs::File, value: u64) -> Result<(), DataError> {
                write(file, &value.to_le_bytes())
            }
            fn string(file: &mut std::fs::File, value: &str) -> Result<(), DataError> {
                number(file, u64::try_from(value.len()).map_err(|_| limited())?)?;
                write(file, value.as_bytes())
            }
            fn mask(file: &mut std::fs::File, values: &[bool]) -> Result<(), DataError> {
                number(file, u64::try_from(values.len()).map_err(|_| limited())?)?;
                for value in values {
                    write(file, &[u8::from(*value)])?;
                }
                Ok(())
            }
            write(&mut file, b"ALFARS_EXEC_SUPPORT_V1\0")?;
            string(&mut file, source)?;
            number(&mut file, as_of.micros())?;
            string(&mut file, &prices.metadata.parent_payload)?;
            string(&mut file, support.fingerprint())?;
            write(&mut file, &[0])?; // Actual absent security-code-history context.
            number(
                &mut file,
                u64::try_from(dates.len()).map_err(|_| limited())?,
            )?;
            number(
                &mut file,
                u64::try_from(instruments.len()).map_err(|_| limited())?,
            )?;
            for date in dates {
                number(&mut file, date.days())?;
            }
            for (instrument, symbol) in instruments.iter().zip(prices.symbols()) {
                number(&mut file, instrument.as_u64())?;
                string(&mut file, symbol)?;
            }
            // Each complete date-major/asset-minor mask retains its own explicit
            // coverage length. Unknown is represented by known=false, not zero
            // assumed to mean a known nonsuspension.
            mask(&mut file, &support.whole_day)?;
            mask(&mut file, &support.before_listing)?;
            mask(&mut file, &support.known)?;
            file.sync_all()
                .map_err(|_| invalid("support capture flush failed"))?;
            drop(file);
            ledger.release(scratch);
            // Closing source/context checks and the golden assertions still
            // follow. This file alone is never a successful capture receipt.
            Ok(())
        }

        struct RawCapture<'a> {
            hash: &'a mut alfars_core::resource::Sha256Sink,
            file: &'a mut std::fs::File,
        }

        impl std::io::Write for RawCapture<'_> {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                use std::io::Write;
                self.file.write_all(bytes)?;
                self.hash.write_all(bytes)?;
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                use std::io::Write;
                self.file.flush()
            }
        }

        fn raw_capture_bytes() -> Result<usize, DataError> {
            use std::mem::{align_of, size_of};
            let shared_writer_scratch =
                PanelCore::canonical_wire_shared_scratch_bytes().ok_or_else(limited)?;
            let Some(destination) = option_env!("ALFARS_TEST_EXECUTION_RAW_CAPTURE_PATH") else {
                return Ok(shared_writer_scratch);
            };
            // BorrowedPanelWire has two str references, one usize and five
            // slice references (including the two-field PanelWireValues).
            // Account field layout plus at most one alignment gap per field.
            let borrowed = add(
                add(mul(2, size_of::<&str>())?, size_of::<usize>())?,
                add(
                    mul(5, size_of::<&[u8]>())?,
                    mul(7, align_of::<usize>() - 1)?,
                )?,
            )?;
            let compounds = mul(
                2,
                size_of::<
                    serde_json::ser::Compound<
                        '_,
                        RawCapture<'_>,
                        serde_json::ser::CompactFormatter,
                    >,
                >(),
            )?;
            let iterators = add(
                size_of::<
                    std::iter::Zip<
                        std::slice::Iter<'_, f64>,
                        std::slice::Iter<'_, Option<MissingReason>>,
                    >,
                >(),
                add(
                    size_of::<std::slice::Iter<'_, TradingDate>>(),
                    add(
                        size_of::<std::slice::Iter<'_, InstrumentId>>(),
                        size_of::<std::slice::Iter<'_, Option<MissingReason>>>(),
                    )?,
                )?,
            )?;
            // Installed serde_json 1.0.151 uses itoa 1.0.18's 40-byte buffer,
            // zmij 1.0.23's 24-byte buffer and a six-byte JSON escape. The
            // canonical writer creates no scalar-sized heap allocation.
            let scalar = add(
                40 + 24 + 6,
                add(
                    size_of::<Option<f64>>(),
                    add(
                        mul(4, size_of::<&[u8]>())?,
                        add(
                            size_of::<usize>(),
                            add(2, size_of::<serde_json::ser::CharEscape>())?,
                        )?,
                    )?,
                )?,
            )?;
            // The pinned numeric call paths additionally own 153 named zmij
            // parameter/local/result slots (largest DecDigits<f64> <=32), 31
            // itoa u64/usize slots (<=16), and 39 x86 SIMD expression results
            // (<=16). Count both SSE branches without relying on stack reuse;
            // the 40+24 constructor arrays coexist with their result wrappers.
            // The capture review pins the name-by-name source inventory.
            // zmij's own _MM_SHUFFLE owns four u32 arguments; its
            // _mm_set_epi64x owns two i64 arguments and the [e0,e1] array.
            // Their returned values are already among the 39 result slots.
            let simd_wrappers = add(
                mul(4, size_of::<u32>())?,
                add(mul(2, size_of::<i64>())?, size_of::<[i64; 2]>())?,
            )?;
            let nested_formatters = add(
                mul(153, 32)?,
                add(
                    mul(31, 16)?,
                    add(mul(39, 16)?, add(40 + 24, simd_wrappers)?)?,
                )?,
            )?;
            let serializer = add(
                size_of::<serde_json::Serializer<RawCapture<'_>>>(),
                add(
                    compounds,
                    add(iterators, add(borrowed, add(scalar, nested_formatters)?)?)?,
                )?,
            )?;
            add(
                shared_writer_scratch,
                add(
                    capture_path_bytes(destination)?,
                    add(size_of::<RawCapture<'_>>(), serializer)?,
                )?,
            )
        }

        const FIXTURE_OBSERVATION_TABLES: [&str; 5] = [
            "stock_basic",
            "trade_cal",
            "daily",
            "adj_factor",
            "suspend_d",
        ];

        // Called only while real_inputs owns the continuous FetchLock. Return
        // bounded observations; no parsed state tree survives into bootstrap.
        fn fixture_observation_snapshot(
            root: &Path,
            state_bytes: usize,
        ) -> ([String; 5], Timestamp) {
            let bytes = super::super::super::account_market::read_regular_nofollow(
                root,
                "_fetch_state.json",
                state_bytes,
            )
            .unwrap();
            let state =
                super::super::super::tushare::state::FetchState::from_bytes(&bytes).unwrap();
            let mut observations: [String; 5] = std::array::from_fn(|_| String::new());
            let mut latest = 0_u64;
            for (table, slot) in FIXTURE_OBSERVATION_TABLES.iter().zip(&mut observations) {
                let entry = state
                    .tables
                    .get(*table)
                    .expect("required fixture fetch state");
                assert!(!entry.contains_key("pending_run"));
                let observed = entry
                    .get("last_observed_at")
                    .and_then(serde_json::Value::as_str)
                    .expect("committed fixture observation");
                assert!(
                    observed.len() == 25
                        && observed.bytes().enumerate().all(|(i, byte)| match i {
                            8 => byte == b'T',
                            24 => byte == b'Z',
                            _ => byte.is_ascii_digit(),
                        })
                );
                let parsed = chrono::NaiveDateTime::parse_from_str(observed, "%Y%m%dT%H%M%S%fZ")
                    .unwrap()
                    .and_utc();
                let floor = u64::try_from(parsed.timestamp_micros()).unwrap();
                let ceiling = floor
                    .checked_add(u64::from(parsed.timestamp_subsec_nanos() % 1000 != 0))
                    .unwrap();
                latest = latest.max(ceiling);
                *slot = observed.to_owned();
            }
            drop(state);
            drop(bytes);
            (observations, Timestamp::from_micros(latest))
        }

        fn fixture_partition_bound(root: &Path, date: Option<&str>, grant: usize) -> usize {
            // The existing coverage bound includes Arrow, row projection and
            // canonical Feed copies. Sum companion owners, not their maximum:
            // daily and adj_factor coexist inside rows_for_date.
            let hive = root.join("hive");
            let mut total = 0usize;
            for table in if date.is_some() {
                ["daily", "adj_factor"]
            } else {
                ["stock_basic", "trade_cal"]
            } {
                let path = match date {
                    Some(day) => super::super::super::tushare::hive::checked_partition_file(
                        &hive,
                        table,
                        "trade_date",
                        day,
                    )
                    .unwrap(),
                    None => super::super::super::tushare::hive::checked_full_product(&hive, table)
                        .unwrap(),
                };
                assert!(path.is_file(), "required genuine fixture product is absent");
                let (_, bound) = super::super::super::factor_coverage::file_allocation(
                    &path,
                    table,
                    u64::try_from(grant.checked_sub(total).unwrap()).unwrap(),
                )
                .unwrap();
                total = add(total, usize::try_from(bound).unwrap()).unwrap();
            }
            assert!(total <= grant);
            total
        }

        fn real_inputs() -> (
            AssembledDataEnv,
            DailyFactorInputs,
            DateRange,
            Vec<InstrumentId>,
            usize,
        ) {
            // No membership observation is manufactured. This Data-owned
            // explicit-axis fixture uses the production historical raw reader,
            // canonical Feed mapping and genuine masks. Its source identity is
            // an observed-content hash, never the lost N3 or ranked coverage.
            const STATE_BYTES: usize = 256 * 1024;
            // Three state trees can coexist in real_calendar_snapshot's final
            // observation check. Pinned BTree/Value layouts bound each tree by
            // 128 * STATE_BYTES; 64x covers input, parser and moving/sort scratch.
            // The existing 32MiB fixture reserve remains separate. Total META
            // is 144MiB, leaving 368MiB of CAP for opening/retained/day owners.
            const META: usize = (3 * 128 + 64) * STATE_BYTES + 32 * 1024 * 1024;
            assert_eq!(std::mem::size_of::<usize>(), 8);
            assert_eq!(std::mem::size_of::<String>(), 24);
            assert_eq!(std::mem::size_of::<serde_json::Value>(), 32);
            assert_eq!(std::mem::align_of::<serde_json::Value>(), 8);
            assert_eq!(
                std::mem::size_of::<serde_json::Map<String, serde_json::Value>>(),
                24,
            );
            let root = super::super::super::testkit::require_tushare_root(
                "execution_demand_projection_real",
            );
            assert!(root.as_os_str().len() <= 32768);
            let read_lease = FetchLock::acquire(&root).unwrap();
            // The no-follow preflight and both later observation snapshots use
            // this same fixture-only state ceiling under the held read lease.
            // The session and total allocation caps remain 2048 and 512MiB.
            let (acquisition_observation, execution_as_of) =
                fixture_observation_snapshot(&root, STATE_BYTES);
            let opening = fixture_partition_bound(&root, None, CAP - META);
            assert!(add(opening, META).unwrap() <= CAP);
            let data = super::super::super::testkit::tushare_daily_symbols_window(
                "execution_demand_projection_real",
                Date::from_civil(2006, 3, 17).unwrap(),
                Date::from_civil(2010, 1, 6).unwrap(),
                None,
                &["600018.SH", "000620.SZ"],
            );
            read_lease
                .ensure_root(&data.env.strict_tushare_root("tushare_daily").unwrap())
                .unwrap();
            assert!(
                data.env
                    .code_history_snapshot("tushare_daily", Some(data.as_of))
                    .unwrap()
                    .is_none()
            );
            assert!(execution_as_of >= data.as_of);
            assert!(
                data.env
                    .code_history_snapshot("tushare_daily", Some(execution_as_of))
                    .unwrap()
                    .is_none()
            );
            let dates = data.calendar.semantics().trading_days_in(data.window);
            assert!(!dates.is_empty() && dates.len() <= 2048);
            let mut instruments = data
                .symbols
                .iter()
                .map(|s| super::super::super::sources::stable_instrument_id(s))
                .collect::<Vec<_>>();
            instruments.sort();
            assert_eq!(instruments.len(), 2);
            assert!(instruments.windows(2).all(|pair| pair[0] < pair[1]));
            let fields = ["adj_factor", "close", "vwap"].map(FieldName::new).to_vec();
            let cells = mul(dates.len(), instruments.len()).unwrap();
            let slots = mul(cells, fields.len()).unwrap();
            let lease_bytes = read_lease.retained_allocation_bytes().unwrap();
            let retained = add(
                usize::try_from(
                    daily_factor_input_allocation(dates.len(), instruments.len(), 3, 0, CAP as u64)
                        .unwrap(),
                )
                .unwrap(),
                lease_bytes,
            )
            .unwrap();
            let fixture_metadata = add(
                add(META, opening).unwrap(),
                PanelCore::canonical_wire_shared_scratch_bytes().unwrap(),
            )
            .unwrap();
            // Retain the bootstrap full-product allowance for the assembled
            // calendar/symbol context while a later full-product read overlaps.
            assert!(add(retained, fixture_metadata).unwrap() <= CAP);
            let mut ledger = AllocationLedger::new(CAP);
            charge(&mut ledger, add(fixture_metadata, lease_bytes).unwrap()).unwrap();
            let mut values = filled(&mut ledger, slots, f64::NAN).unwrap();
            let mut missing = filled(&mut ledger, slots, Some(MissingReason::Missing)).unwrap();
            let actual_planes =
                add(capacity(&values).unwrap(), capacity(&missing).unwrap()).unwrap();
            let logical_planes = mul(
                slots,
                add(
                    std::mem::size_of::<f64>(),
                    std::mem::size_of::<Option<MissingReason>>(),
                )
                .unwrap(),
            )
            .unwrap();
            let retained =
                add(retained, actual_planes.checked_sub(logical_planes).unwrap()).unwrap();
            let capabilities = data
                .env
                .feed
                .inspect_source_capabilities(data.source)
                .unwrap();
            let source = TushareHiveSource::new(data.source, &root)
                .for_factor_history()
                .with_schema_map(capabilities.schema_map)
                .with_derived_fields(capabilities.derived_fields)
                .with_security_code_history(None, Some(data.as_of))
                .unwrap()
                .with_symbols(data.symbols.clone());
            drop(capabilities.capabilities);
            let observation = source
                .bounded_observation_snapshot(16 * STATE_BYTES)
                .unwrap();
            assert_eq!(observation.len(), 4);
            for (index, (table, observed)) in observation.iter().enumerate() {
                assert_eq!(table.as_str(), FIXTURE_OBSERVATION_TABLES[index]);
                assert_eq!(observed, &acquisition_observation[index]);
            }
            let admitted_live = add(retained, fixture_metadata)
                .unwrap()
                .max(ledger.current());
            let observation_grant = CAP.checked_sub(admitted_live).unwrap();
            fixture_partition_bound(&root, None, observation_grant);
            let read = source.begin_bounded_read(data.window).unwrap();
            assert_eq!(read.len(), dates.len());
            assert_eq!(read.received_at(), data.as_of);
            for (t, date) in dates.iter().enumerate() {
                let day = date.date().as_naive().format("%Y%m%d").to_string();
                assert_eq!(read.date(t), Some(day.as_str()));
                fixture_partition_bound(&root, Some(&day), observation_grant);
                let clean = data
                    .env
                    .feed
                    .project_expr_corpus_batch(
                        data.source,
                        data.table.1,
                        source.pull_bounded_date(&read, t).unwrap(),
                    )
                    .unwrap();
                // Gateway versions are dataset-agnostic. They are not promoted
                // as a source identity; only their actual rows are copied.
                let CleanRows::Numeric(rows) = clean.rows else {
                    panic!("genuine numeric Data output required")
                };
                let mut seen = [false; 2];
                for row in rows {
                    let i = instruments
                        .binary_search(&row.instrument)
                        .expect("source stayed on explicit fixture axis");
                    assert!(!seen[i], "duplicate genuine instrument/date");
                    seen[i] = true;
                    for (field, value) in row.fields {
                        if let Some(f) = fields.iter().position(|candidate| candidate == &field) {
                            assert!(!value.is_infinite());
                            let k = f * cells + t * instruments.len() + i;
                            values[k] = value;
                            missing[k] = if value.is_nan() {
                                Some(row.missing.clone().unwrap_or(MissingReason::Missing))
                            } else {
                                None
                            };
                        }
                    }
                }
                // Raw/clean rows and both companion batches drop each day.
            }
            source.finish_bounded_read(&read).unwrap();
            assert_eq!(
                observation,
                source
                    .bounded_observation_snapshot(16 * STATE_BYTES)
                    .unwrap()
            );
            let received_at = read.received_at();
            drop(read);
            drop(source);
            let (closing_observation, closing_as_of) =
                fixture_observation_snapshot(&root, STATE_BYTES);
            assert_eq!(acquisition_observation, closing_observation);
            assert_eq!(execution_as_of, closing_as_of);
            drop(closing_observation);
            let core =
                PanelCore::try_new(fields.len(), dates, instruments.clone(), values, missing)
                    .unwrap();
            let mut sink = alfars_core::resource::Sha256Sink::new();
            serde_json::to_writer(
                &mut sink,
                &(
                    "execution-demand-genuine-history-fixture.v2",
                    data.table.0.as_str(),
                    execution_as_of.micros(),
                    received_at.micros(),
                    &observation,
                    &acquisition_observation,
                    ["adj_factor", "close", "vwap"],
                ),
            )
            .unwrap();
            core.write_canonical_wire(&mut sink).unwrap();
            let source_fingerprint = hex_digest(&sink.finish().1);
            let mut observation_sink = alfars_core::resource::Sha256Sink::new();
            serde_json::to_writer(&mut observation_sink, &observation).unwrap();
            let observation_fingerprint = hex_digest(&observation_sink.finish().1);
            let source_version = DataVersion {
                dataset: data.table.1,
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: source_fingerprint,
                created_at: received_at,
                supersedes: None,
            };
            let lineages = instruments
                .iter()
                .map(|id| PanelInputLineage::new(*id, fields.clone(), source_version.clone()))
                .collect();
            let version = PanelVersion::try_new_for_axes_with_code_history(
                &data.env.registry,
                fields,
                lineages,
                execution_as_of,
                data.calendar.lineage().clone(),
                None,
                PanelPriceBasis::Raw,
                core.dates(),
                core.instruments(),
                None,
            )
            .unwrap();
            let raw = Panel::try_new(core, vec![], version).unwrap();
            let inputs = DailyFactorInputs {
                raw,
                resolved_base: "explicit genuine Data fixture".into(),
                resolved_excludes: vec![],
                source_version,
                participation: vec![],
                mask_fingerprint: String::new(),
                observation_fingerprint,
                retained_allocation_bytes: retained as u64,
                max_allocation_bytes: CAP as u64,
                read_lease,
                security_code_history: None,
            };
            let window = DateRange::new(
                Date::from_civil(2009, 12, 31).unwrap(),
                Date::from_civil(2010, 1, 6).unwrap(),
            )
            .unwrap();
            (data.env, inputs, window, instruments, fixture_metadata)
        }

        fn large_capture_roster() -> (Vec<InstrumentId>, Vec<String>, usize) {
            // The accepted carrier supplies identifiers only. No seed prices,
            // anchors, cutoff or observation state enter the new acquisition.
            const SEED_MAX: usize = 512 * 1024;
            let source = option_env!("ALFARS_TEST_EXECUTION_LARGE_SEED_PATH")
                .expect("the genuine large fixture requires its accepted seed carrier");
            let expected = option_env!("ALFARS_TEST_EXECUTION_LARGE_SEED_SHA256")
                .expect("the genuine large fixture requires the accepted seed identity");
            assert!(digest(expected));
            let path = Path::new(source);
            let path_bytes = add(capture_path_bytes(source).unwrap(), SMALL_SCRATCH).unwrap();
            let mut ledger = AllocationLedger::new(CAP);
            charge(&mut ledger, add(SEED_MAX, path_bytes).unwrap()).unwrap();
            let encoded = super::super::super::account_market::read_regular_nofollow(
                path.parent().unwrap(),
                path.file_name().unwrap().to_str().unwrap(),
                SEED_MAX,
            )
            .unwrap();
            assert!(encoded.capacity() <= SEED_MAX);
            assert_eq!(hex_digest(&Sha256::digest(&encoded)), expected);
            let seed = DataExecutionPrices::reopen_evidence(
                &encoded,
                CAP.checked_sub(ledger.current()).unwrap(),
            )
            .unwrap();
            let seed_bytes = seed.retained_allocation_bytes().unwrap();
            charge(&mut ledger, seed_bytes).unwrap();
            assert_eq!(seed.instruments().len(), 316);
            assert_eq!(seed.symbols().len(), 316);
            assert_eq!(seed.metadata.source_name, "tushare_daily");
            assert!(seed.instruments().windows(2).all(|pair| pair[0] < pair[1]));
            let mut instruments = reserve(&mut ledger, 316).unwrap();
            let mut symbols = reserve(&mut ledger, 316).unwrap();
            for (id, symbol) in seed.instruments().iter().zip(seed.symbols()) {
                assert!(!symbol.is_empty() && symbol.len() <= 64);
                assert_eq!(
                    super::super::super::sources::stable_instrument_id(symbol),
                    *id
                );
                assert!(!symbols.iter().any(|prior: &String| prior == symbol));
                instruments.push(*id);
                symbols.push(
                    alfars_core::resource::copy_string(&mut ledger, symbol, "large fixture roster")
                        .unwrap(),
                );
            }
            let roster_bytes = add(
                capacity(&instruments).unwrap(),
                text_bytes(&symbols).unwrap(),
            )
            .unwrap();
            drop(seed);
            drop(encoded);
            // No Data acquisition begins until both complete seed owners drop.
            (instruments, symbols, roster_bytes)
        }

        fn large_capture_inputs(
            output_context: usize,
        ) -> (
            AssembledDataEnv,
            DailyFactorInputs,
            DateRange,
            Vec<InstrumentId>,
            usize,
        ) {
            const STATE_BYTES: usize = 256 * 1024;
            const META: usize = (3 * 128 + 64) * STATE_BYTES + 32 * 1024 * 1024;
            const ASSETS: usize = 316;
            const MAX_DATES: usize = 732;
            let (instruments, symbols, roster_bytes) = large_capture_roster();
            assert_eq!(std::mem::size_of::<usize>(), 8);
            assert_eq!(std::mem::size_of::<String>(), 24);
            assert_eq!(std::mem::size_of::<serde_json::Value>(), 32);
            assert_eq!(std::mem::align_of::<serde_json::Value>(), 8);
            assert_eq!(std::mem::size_of::<BTreeSet<String>>(), 24);
            assert_eq!(
                std::mem::size_of::<serde_json::Map<String, serde_json::Value>>(),
                24,
            );
            // Keep the established 144MiB state/config/parser qualification.
            // The additional explicit-axis context covers three concurrent
            // BTree owners (<= one <=512-byte node per key on the pinned x64
            // BTree layout), six String header/payload copies with <=64-byte
            // symbols, two borrowed-slice copies and the per-date seen vector.
            // The original roster backing is counted at its actual capacity.
            let axis_extra = mul(
                ASSETS,
                3 * 512
                    + 6 * (std::mem::size_of::<String>() + 64)
                    + 2 * std::mem::size_of::<&str>()
                    + 1,
            )
            .unwrap();
            let mut context = add(
                add(META, output_context).unwrap(),
                add(roster_bytes, axis_extra).unwrap(),
            )
            .unwrap();
            assert!(context < CAP);
            let root = super::super::super::testkit::require_tushare_root(
                "execution_demand_large_capture_real",
            );
            assert!(root.as_os_str().len() <= 32768 && root.capacity() <= 65536);
            context = add(context, mul(root.capacity(), 2).unwrap()).unwrap();
            let read_lease = FetchLock::acquire(&root).unwrap();
            let (acquisition_observation, execution_as_of) =
                fixture_observation_snapshot(&root, STATE_BYTES);
            // Preflight full-product decoders before calendar/config assembly.
            // As in the smaller fixture, this bootstrap allowance remains live
            // while later stock_basic/trade_cal decoders overlap it.
            let lease_bytes = read_lease.retained_allocation_bytes().unwrap();
            let opening = fixture_partition_bound(
                &root,
                None,
                CAP.checked_sub(add(context, lease_bytes).unwrap()).unwrap(),
            );
            context = add(
                add(context, opening).unwrap(),
                PanelCore::canonical_wire_shared_scratch_bytes().unwrap(),
            )
            .unwrap();
            assert!(add(context, lease_bytes).unwrap() <= CAP);
            let mut axis_ledger = AllocationLedger::new(axis_extra);
            let mut symbol_refs = reserve(&mut axis_ledger, ASSETS).unwrap();
            symbol_refs.extend(symbols.iter().map(String::as_str));
            let data = super::super::super::testkit::tushare_daily_symbols_window(
                "execution_demand_large_capture_real",
                Date::from_civil(2018, 1, 2).unwrap(),
                Date::from_civil(2019, 12, 31).unwrap(),
                None,
                &symbol_refs,
            );
            drop(symbol_refs);
            read_lease
                .ensure_root(&data.env.strict_tushare_root("tushare_daily").unwrap())
                .unwrap();
            assert_eq!(data.symbols.len(), ASSETS);
            assert!(data.symbols.capacity() <= 2 * ASSETS);
            for (id, symbol) in instruments.iter().zip(&symbols) {
                assert!(symbol.capacity() <= 64);
                assert_eq!(data.env.symbol_ids.get(&id.as_u64()), Some(symbol));
                assert!(data.symbols.iter().any(|candidate| candidate == symbol));
            }
            assert!(data.symbols.iter().all(|symbol| symbol.capacity() <= 64));
            drop(symbols);
            for as_of in [data.as_of, execution_as_of] {
                assert!(
                    data.env
                        .code_history_snapshot("tushare_daily", Some(as_of))
                        .unwrap()
                        .is_none()
                );
            }
            assert!(execution_as_of >= data.as_of);
            let dates = data.calendar.semantics().trading_days_in(data.window);
            assert!((436..=MAX_DATES).contains(&dates.len()));
            assert_eq!(dates.first().unwrap().date(), data.window.start);
            assert_eq!(dates.last().unwrap().date(), data.window.end);
            let fields = ["adj_factor", "close", "vwap"].map(FieldName::new).to_vec();
            let cells = mul(dates.len(), ASSETS).unwrap();
            let slots = mul(cells, fields.len()).unwrap();
            let retained = add(
                usize::try_from(
                    daily_factor_input_allocation(dates.len(), ASSETS, fields.len(), 0, CAP as u64)
                        .unwrap(),
                )
                .unwrap(),
                lease_bytes,
            )
            .unwrap();
            assert!(add(retained, context).unwrap() <= CAP);
            let mut ledger = AllocationLedger::new(CAP);
            charge(&mut ledger, add(context, lease_bytes).unwrap()).unwrap();
            let mut seen = filled(&mut ledger, ASSETS, 0u8).unwrap();
            assert!(capacity(&seen).unwrap() <= ASSETS);
            let mut values = filled(&mut ledger, slots, f64::NAN).unwrap();
            let mut missing = filled(&mut ledger, slots, Some(MissingReason::Missing)).unwrap();
            let actual_planes =
                add(capacity(&values).unwrap(), capacity(&missing).unwrap()).unwrap();
            let logical_planes = mul(
                slots,
                add(
                    std::mem::size_of::<f64>(),
                    std::mem::size_of::<Option<MissingReason>>(),
                )
                .unwrap(),
            )
            .unwrap();
            let retained =
                add(retained, actual_planes.checked_sub(logical_planes).unwrap()).unwrap();
            let capabilities = data
                .env
                .feed
                .inspect_source_capabilities(data.source)
                .unwrap();
            let source = TushareHiveSource::new(data.source, &root)
                .for_factor_history()
                .with_schema_map(capabilities.schema_map)
                .with_derived_fields(capabilities.derived_fields)
                .with_security_code_history(None, Some(data.as_of))
                .unwrap()
                .with_symbols(data.symbols);
            drop(capabilities.capabilities);
            let observation = source
                .bounded_observation_snapshot(16 * STATE_BYTES)
                .unwrap();
            assert_eq!(observation.len(), 4);
            for (index, (table, observed)) in observation.iter().enumerate() {
                assert_eq!(table.as_str(), FIXTURE_OBSERVATION_TABLES[index]);
                assert_eq!(observed, &acquisition_observation[index]);
            }
            let admitted_live = add(retained, context).unwrap().max(ledger.current());
            let observation_grant = CAP.checked_sub(admitted_live).unwrap();
            fixture_partition_bound(&root, None, observation_grant);
            let read = source.begin_bounded_read(data.window).unwrap();
            assert_eq!(read.len(), dates.len());
            assert_eq!(read.received_at(), data.as_of);
            for (t, date) in dates.iter().enumerate() {
                let day = date.date().as_naive().format("%Y%m%d").to_string();
                assert_eq!(read.date(t), Some(day.as_str()));
                fixture_partition_bound(&root, Some(&day), observation_grant);
                let clean = data
                    .env
                    .feed
                    .project_expr_corpus_batch(
                        data.source,
                        data.table.1,
                        source.pull_bounded_date(&read, t).unwrap(),
                    )
                    .unwrap();
                let CleanRows::Numeric(rows) = clean.rows else {
                    panic!("genuine numeric Data output required")
                };
                seen.fill(0);
                for row in rows {
                    let i = instruments
                        .binary_search(&row.instrument)
                        .expect("source stayed on every explicit genuine fixture asset");
                    assert_eq!(seen[i], 0, "duplicate genuine instrument/date");
                    seen[i] = 1;
                    for (field, value) in row.fields {
                        if let Some(f) = fields.iter().position(|candidate| candidate == &field) {
                            assert!(!value.is_infinite());
                            let k = f * cells + t * ASSETS + i;
                            values[k] = value;
                            missing[k] = if value.is_nan() {
                                Some(row.missing.clone().unwrap_or(MissingReason::Missing))
                            } else {
                                None
                            };
                        }
                    }
                }
            }
            source.finish_bounded_read(&read).unwrap();
            assert_eq!(
                observation,
                source
                    .bounded_observation_snapshot(16 * STATE_BYTES)
                    .unwrap()
            );
            let received_at = read.received_at();
            drop(read);
            drop(source);
            drop(seen);
            let (closing_observation, closing_as_of) =
                fixture_observation_snapshot(&root, STATE_BYTES);
            assert_eq!(acquisition_observation, closing_observation);
            assert_eq!(execution_as_of, closing_as_of);
            drop(closing_observation);
            let core =
                PanelCore::try_new(fields.len(), dates, instruments.clone(), values, missing)
                    .unwrap();
            let mut sink = alfars_core::resource::Sha256Sink::new();
            serde_json::to_writer(
                &mut sink,
                &(
                    "execution-demand-genuine-large-fixture.v1",
                    data.table.0.as_str(),
                    execution_as_of.micros(),
                    received_at.micros(),
                    &observation,
                    &acquisition_observation,
                    ["adj_factor", "close", "vwap"],
                ),
            )
            .unwrap();
            core.write_canonical_wire(&mut sink).unwrap();
            let source_fingerprint = hex_digest(&sink.finish().1);
            let mut observation_sink = alfars_core::resource::Sha256Sink::new();
            serde_json::to_writer(&mut observation_sink, &observation).unwrap();
            let source_version = DataVersion {
                dataset: data.table.1,
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: source_fingerprint,
                created_at: received_at,
                supersedes: None,
            };
            let lineages = instruments
                .iter()
                .map(|id| PanelInputLineage::new(*id, fields.clone(), source_version.clone()))
                .collect();
            let version = PanelVersion::try_new_for_axes_with_code_history(
                &data.env.registry,
                fields,
                lineages,
                execution_as_of,
                data.calendar.lineage().clone(),
                None,
                PanelPriceBasis::Raw,
                core.dates(),
                core.instruments(),
                None,
            )
            .unwrap();
            let inputs = DailyFactorInputs {
                raw: Panel::try_new(core, vec![], version).unwrap(),
                resolved_base: "explicit genuine large Data fixture".into(),
                resolved_excludes: vec![],
                source_version,
                participation: vec![],
                mask_fingerprint: String::new(),
                observation_fingerprint: hex_digest(&observation_sink.finish().1),
                retained_allocation_bytes: retained as u64,
                max_allocation_bytes: CAP as u64,
                read_lease,
                security_code_history: None,
            };
            (data.env, inputs, data.window, instruments, context)
        }

        #[test]
        #[ignore = "requires a genuine 316-asset DataAttachment larger than one warehouse chunk and a released bounded Data lane"]
        fn execution_demand_large_capture_real() {
            use std::io::Write;
            const CHUNK: usize = 8 * 1024 * 1024;
            const WIRE_MAX: usize = 128 * 1024 * 1024;
            let _serial = super::super::super::factor_coverage::tests::REAL_LAKE
                .lock()
                .unwrap();
            let destination = option_env!("ALFARS_TEST_EXECUTION_LARGE_CAPTURE_PATH")
                .expect("the genuine large fixture requires a fresh E destination");
            let sidecar = option_env!("ALFARS_TEST_EXECUTION_LARGE_SIDECAR_PATH")
                .expect("the genuine large fixture requires a fresh DataAttachment sidecar");
            assert_ne!(destination, sidecar);
            assert!(!Path::new(destination).exists() && !Path::new(sidecar).exists());
            // Includes both fixed file owners, native paths, borrowed scalar
            // sidecar serialization, stdout/hash scratch and Vec headers.
            let output_context = add(
                add(
                    capture_path_bytes(destination).unwrap(),
                    capture_path_bytes(sidecar).unwrap(),
                )
                .unwrap(),
                SMALL_SCRATCH,
            )
            .unwrap();
            let (env, inputs, window, instruments, context) = large_capture_inputs(output_context);
            let input_bytes = usize::try_from(inputs.retained_allocation_bytes).unwrap();
            let available = CAP.checked_sub(add(context, input_bytes).unwrap()).unwrap();
            // The factory retains its original full-window FirstValid search.
            // Every one of the 316 genuine assets must pass; no smaller roster
            // or shortened window is substituted to manufacture a large frame.
            let prices = inputs
                .research_execution_prices(&env, window, &instruments, available)
                .unwrap();
            assert_eq!(prices.instruments(), instruments.as_slice());
            assert_eq!(prices.instruments().len(), 316);
            assert_eq!(prices.output_start(), 0);
            assert_eq!(prices.parent_version().dates.as_slice(), prices.dates());
            assert_eq!(prices.dates().first().unwrap().date(), window.start);
            assert_eq!(prices.dates().last().unwrap().date(), window.end);
            assert!((436..=732).contains(&prices.dates().len()));
            assert!(prices.prefix_nodes.is_empty());
            for asset in 0..316 {
                for row in [
                    prices.close_anchor_rows[asset],
                    prices.execution_anchor_rows[asset],
                ] {
                    assert!(row < prices.parent_version().dates.len());
                    assert!(valid(prices.factors[row * 316 + asset]));
                }
                assert!(valid(prices.anchors[asset]));
                assert!(valid(prices.close_anchor_prices[asset]));
                assert!(valid(prices.execution_anchor_prices[asset]));
            }
            let owner = prices.retained_allocation_bytes().unwrap();
            assert!(add(add(context, input_bytes).unwrap(), owner).unwrap() <= CAP);
            let wire = prices
                .wire_len(prices.metadata.encoded_len().unwrap())
                .unwrap();
            assert!(wire > CHUNK && wire <= WIRE_MAX && wire % CHUNK != 0);
            // B settles while the dense inputs are still charged. Only now can
            // D-L be dropped; the actual surviving read lease stays charged
            // through encoder, typed reopen and both durable output writes.
            let lease = inputs.into_read_lease();
            let lease_bytes = lease.retained_allocation_bytes().unwrap();
            let retained = add(add(context, lease_bytes).unwrap(), owner).unwrap();
            let encode_grant = CAP.checked_sub(retained).unwrap();
            assert!(add(wire, SMALL_SCRATCH).unwrap() <= encode_grant);
            let encoded = prices.encode_evidence(encode_grant).unwrap();
            assert_eq!(encoded.len(), wire);
            let live = add(retained, encoded.capacity()).unwrap();
            let reopened =
                DataExecutionPrices::reopen_evidence(&encoded, CAP.checked_sub(live).unwrap())
                    .unwrap();
            assert!(add(live, reopened.retained_allocation_bytes().unwrap()).unwrap() <= CAP);
            assert_eq!(reopened.fingerprint(), prices.fingerprint());
            assert_eq!(
                reopened.metadata.encoded_len().unwrap(),
                prices.metadata.encoded_len().unwrap()
            );
            assert_eq!(reopened.parent_version(), prices.parent_version());
            assert_eq!(
                reopened.metadata.parent_payload,
                prices.metadata.parent_payload
            );
            assert_eq!(
                reopened.metadata.carry_source.fingerprint,
                prices.metadata.carry_source.fingerprint
            );
            assert_eq!(reopened.instruments(), prices.instruments());
            assert_eq!(reopened.symbols(), prices.symbols());
            assert_eq!(reopened.dates(), prices.dates());
            assert_eq!(reopened.output_start(), prices.output_start());
            // Compare all 19 canonical arrays without cloned dense planes.
            for (a, b) in [
                (&reopened.factors, &prices.factors),
                (&reopened.anchors, &prices.anchors),
                (&reopened.close_anchor_prices, &prices.close_anchor_prices),
                (
                    &reopened.execution_anchor_prices,
                    &prices.execution_anchor_prices,
                ),
                (&reopened.raw_close, &prices.raw_close),
                (&reopened.raw_execution, &prices.raw_execution),
                (&reopened.adjusted_close, &prices.adjusted_close),
                (&reopened.adjusted_execution, &prices.adjusted_execution),
                (&reopened.effective_close, &prices.effective_close),
                (&reopened.effective_execution, &prices.effective_execution),
                (&reopened.share_scales, &prices.share_scales),
            ] {
                assert_eq!(a.len(), b.len());
                assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
            assert_eq!(reopened.close_anchor_rows, prices.close_anchor_rows);
            assert_eq!(reopened.execution_anchor_rows, prices.execution_anchor_rows);
            assert!(reopened.prefix_nodes.is_empty());
            for (a, b) in [
                (&reopened.output_whole_day, &prices.output_whole_day),
                (&reopened.close_missing, &prices.close_missing),
                (&reopened.execution_missing, &prices.execution_missing),
                (&reopened.close_kind, &prices.close_kind),
                (&reopened.execution_kind, &prices.execution_kind),
            ] {
                assert_eq!(a, b);
            }
            drop(reopened);
            let frame_sha256 = hex_digest(&Sha256::digest(&encoded));
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(destination)
                .expect("fresh bounded large Data capture");
            file.write_all(&encoded).unwrap();
            file.sync_all().unwrap();
            drop(file);
            #[derive(Serialize)]
            struct Capture<'a> {
                schema: &'static str,
                origin: &'static str,
                source_id: &'static str,
                seed_sha256: &'static str,
                payload_sha256: &'a str,
                execution_fingerprint: &'a str,
                parent_payload: &'a str,
                source_name: &'a str,
                as_of_micros: u64,
                bytes: usize,
                chunk_bytes: usize,
                full_chunks: usize,
                remainder_bytes: usize,
                parent_dates: usize,
                output_start: usize,
                output_dates: usize,
                instruments: usize,
                context_bytes: usize,
                input_bytes: usize,
                owner_bytes: usize,
                lease_bytes: usize,
                encoded_capacity: usize,
            }
            let observed = Capture {
                schema: "execution-large-data-capture.v1",
                origin: "data_attachment",
                source_id: alfars_core::build_info::source_build_id(),
                seed_sha256: option_env!("ALFARS_TEST_EXECUTION_LARGE_SEED_SHA256").unwrap(),
                payload_sha256: &frame_sha256,
                execution_fingerprint: prices.fingerprint(),
                parent_payload: &prices.metadata.parent_payload,
                source_name: &prices.metadata.source_name,
                as_of_micros: prices.parent_version().as_of_micros,
                bytes: wire,
                chunk_bytes: CHUNK,
                full_chunks: wire / CHUNK,
                remainder_bytes: wire % CHUNK,
                parent_dates: prices.parent_version().dates.len(),
                output_start: prices.output_start(),
                output_dates: prices.dates().len(),
                instruments: prices.instruments().len(),
                context_bytes: context,
                input_bytes,
                owner_bytes: owner,
                lease_bytes,
                encoded_capacity: encoded.capacity(),
            };
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(sidecar)
                .expect("fresh bounded large Data sidecar");
            serde_json::to_writer(&mut file, &observed).unwrap();
            file.write_all(b"\n").unwrap();
            file.sync_all().unwrap();
            println!(
                "EXECUTION_LARGE_DATA_CAPTURE source_id={} origin=data_attachment bytes={} chunk_bytes={} full_chunks={} remainder={} parent_dates={} output_start={} output_dates={} assets={} input_bytes={} owner_bytes={} lease_bytes={} context_bytes={}",
                alfars_core::build_info::source_build_id(),
                wire,
                CHUNK,
                wire / CHUNK,
                wire % CHUNK,
                prices.parent_version().dates.len(),
                prices.output_start(),
                prices.dates().len(),
                prices.instruments().len(),
                input_bytes,
                owner,
                lease_bytes,
                context,
            );
            drop(file);
            drop(lease);
        }

        fn verify_genuine_prefix_fixture(
            env: &AssembledDataEnv,
            inputs: &DailyFactorInputs,
            fixture_context: usize,
            negative_cases: bool,
        ) {
            // Saved genuine support qualifies March 20-31, 2006. It does not
            // qualify carrying the same raw seed through the 2009 boundary.
            let instrument = inputs
                .instruments()
                .iter()
                .copied()
                .find(|id| env.symbol_ids[&id.as_u64()] == "000620.SZ")
                .unwrap();
            let column = inputs.instruments().binary_search(&instrument).unwrap();
            assert_eq!(
                inputs.dates()[0].date(),
                Date::from_civil(2006, 3, 17).unwrap()
            );
            assert_eq!(
                inputs.raw.field_values(&FieldName::new("close")).unwrap()[column].to_bits(),
                1.17f64.to_bits()
            );
            assert_eq!(
                inputs
                    .raw
                    .field_values(&FieldName::new("adj_factor"))
                    .unwrap()[column]
                    .to_bits(),
                1.974f64.to_bits()
            );
            assert_eq!(
                inputs.raw.field_values(&FieldName::new("vwap")).unwrap()[column].to_bits(),
                1.1459395592078587f64.to_bits()
            );
            for field in ["close", "vwap", "adj_factor"] {
                assert!(
                    inputs.raw.field_missing(&FieldName::new(field)).unwrap()[column].is_none()
                );
            }
            let window = DateRange::new(
                Date::from_civil(2006, 3, 31).unwrap(),
                Date::from_civil(2006, 4, 4).unwrap(),
            )
            .unwrap();
            // Preserve the existing META + opening-product + canonical scratch
            // allowance and borrowed inputs. Drop this case before the primary.
            let available = CAP
                .checked_sub(fixture_context)
                .unwrap()
                .checked_sub(usize::try_from(inputs.retained_allocation_bytes).unwrap())
                .unwrap();
            let prices = inputs
                .research_execution_prices(env, window, &[instrument], available)
                .unwrap();
            assert_eq!(prices.symbols(), &["000620.SZ"]);
            assert_eq!(
                prices.parent_version().dates[0].date(),
                Date::from_civil(2006, 3, 17).unwrap()
            );
            assert_eq!(prices.close_anchor_rows[0], 0);
            assert_eq!(prices.anchors[0].to_bits(), 1.974f64.to_bits());
            let start = prices.output_start();
            assert_eq!(start, 10);
            assert_eq!(prices.prefix_nodes.len(), start);
            for (row, node) in prices.prefix_nodes.iter().enumerate() {
                assert_eq!((node.asset, node.row), (0, row));
                assert_eq!(node.missing == 0, row == 0);
                assert_eq!(node.whole_day, u8::from(row != 0));
            }
            assert_eq!(prices.prefix_nodes[0].raw.to_bits(), 1.17f64.to_bits());
            assert_eq!(prices.output_whole_day[0], 1);
            let carried = 1.17f64 * 1.974 / 1.974;
            assert_eq!(prices.close()[0].to_bits(), carried.to_bits());
            assert_eq!(prices.execution_price()[0].to_bits(), carried.to_bits());
            assert_ne!(prices.close_missing[0], 0);
            assert_ne!(prices.execution_missing[0], 0);
            assert_eq!((prices.close_kind[0], prices.execution_kind[0]), (2, 2));
            let barrier = prices
                .dates()
                .iter()
                .position(|date| date.date() == Date::from_civil(2006, 4, 3).unwrap())
                .unwrap();
            assert_eq!(prices.output_whole_day[barrier], 0);
            assert!(absent(prices.close()[barrier]));
            assert_eq!(prices.close_kind[barrier], 0);
            assert!(absent(prices.execution_price()[barrier]));
            assert_eq!(prices.execution_kind[barrier], 0);
            println!(
                "EXECUTION_GENUINE_CARRY source_id={} as_of={} instrument={} parent_dates={} output_start={} output_dates={} prefix_nodes={} reset_raw_bits={:016x} factor_bits={:016x} carry_close_bits={:016x} carry_execution_bits={:016x} barrier_close_bits={:016x} barrier_execution_bits={:016x}",
                alfars_core::build_info::source_build_id(),
                prices.parent_version().as_of_micros,
                instrument.as_u64(),
                prices.parent_version().dates.len(),
                start,
                prices.dates().len(),
                prices.prefix_nodes.len(),
                prices.prefix_nodes[0].raw.to_bits(),
                prices.anchors[0].to_bits(),
                prices.close()[0].to_bits(),
                prices.execution_price()[0].to_bits(),
                prices.close()[barrier].to_bits(),
                prices.execution_price()[barrier].to_bits(),
            );
            if !negative_cases {
                return;
            }
            let owner_bytes = prices.retained_allocation_bytes().unwrap();
            let encoded = prices
                .encode_evidence(available.checked_sub(owner_bytes).unwrap())
                .unwrap();
            let copy_grant = available
                .checked_sub(owner_bytes)
                .unwrap()
                .checked_sub(encoded.capacity())
                .unwrap();
            let copy = || DataExecutionPrices::reopen_evidence(&encoded, copy_grant).unwrap();
            let reject = |wrong: DataExecutionPrices| {
                let retained = add(owner_bytes, encoded.capacity()).unwrap();
                let retained = add(retained, wrong.retained_allocation_bytes().unwrap()).unwrap();
                let wire = wrong
                    .wire_len(wrong.metadata.encoded_len().unwrap())
                    .unwrap();
                assert!(
                    add(retained, add(mul(4, wire).unwrap(), SMALL_SCRATCH).unwrap()).unwrap()
                        <= available
                );
                let frame = negative_frame(&wrong);
                let grant = available
                    .checked_sub(add(retained, frame.capacity()).unwrap())
                    .unwrap();
                assert!(DataExecutionPrices::reopen_evidence(&frame, grant).is_err());
            };
            let mut wrong = copy();
            wrong.close_anchor_prices[0] =
                f64::from_bits(wrong.close_anchor_prices[0].to_bits() + 1);
            reject(wrong);
            let mut wrong = copy();
            wrong.prefix_nodes.remove(0);
            reject(wrong);
            let mut wrong = copy();
            wrong.prefix_nodes.remove(1);
            reject(wrong);
            let mut wrong = copy();
            wrong.prefix_nodes.insert(0, wrong.prefix_nodes[0]);
            reject(wrong);
            let mut wrong = copy();
            wrong.prefix_nodes[1].whole_day = 0;
            reject(wrong);
        }

        #[test]
        #[ignore = "requires genuine TuShare history, official suspension support and a separately released bounded Data lane"]
        fn execution_demand_projection_real() {
            let _serial = super::super::super::factor_coverage::tests::REAL_LAKE
                .lock()
                .unwrap();
            let (env, inputs, window, instruments, fixture_context) = real_inputs();
            verify_genuine_prefix_fixture(&env, &inputs, fixture_context, false);
            let capture_guard = SupportCaptureGuard::arm();
            let prices = inputs
                .research_execution_prices(&env, window, &instruments, CAP)
                .unwrap();
            capture_guard.finish();
            let target = prices
                .symbols()
                .iter()
                .position(|s| s == "600018.SH")
                .unwrap();
            let seed_owner = prices
                .symbols()
                .iter()
                .position(|s| s == "000620.SZ")
                .unwrap();
            assert_eq!(
                prices.parent_version().dates[0].date(),
                Date::from_civil(2006, 3, 17).unwrap()
            );
            assert_eq!(prices.dates()[0].date(), window.start);
            let raw_target = inputs
                .instruments()
                .binary_search(&instruments[target])
                .unwrap();
            assert_eq!(
                inputs.raw.field_values(&FieldName::new("close")).unwrap()[raw_target].to_bits(),
                11.38f64.to_bits()
            );
            assert!(
                inputs
                    .raw
                    .field_missing(&FieldName::new("adj_factor"))
                    .unwrap()[raw_target]
                    .is_some()
            );
            assert!(absent(prices.factors[target]));
            let expected_anchor = Date::from_civil(2006, 10, 26).unwrap();
            assert_eq!(
                prices.parent_version().dates[prices.close_anchor_rows[target]].date(),
                expected_anchor
            );
            assert_eq!(
                prices.parent_version().dates[prices.execution_anchor_rows[target]].date(),
                expected_anchor
            );
            assert_eq!(prices.anchors[target].to_bits(), 1.0f64.to_bits());
            assert_eq!(
                prices.close_anchor_prices[target].to_bits(),
                3.79f64.to_bits()
            );
            assert_eq!(
                prices.execution_anchor_prices[target].to_bits(),
                3.8114004052870682f64.to_bits()
            );
            assert_eq!(prices.raw_close[target].to_bits(), 5.8f64.to_bits());
            assert_eq!(
                prices.scale(0, target).unwrap().to_bits(),
                1.041f64.to_bits()
            );
            assert_eq!(
                prices.close()[target].to_bits(),
                (5.8f64 * 1.041 / 1.0).to_bits()
            );
            assert_eq!(prices.output_whole_day[seed_owner], 0);
            assert!(
                !prices
                    .prefix_nodes
                    .iter()
                    .any(|node| node.asset == seed_owner)
            );
            assert!(
                !prices
                    .prefix_nodes
                    .iter()
                    .any(|node| node.asset == target && node.row == 0)
            );
            // Internal lower-bound anchor: borrowed parent bytes exactly match
            // the existing canonical raw Panel writer on this bounded fixture.
            let scope = DailyFactorScope {
                first: 0,
                end: inputs.dates().len(),
                instruments: instruments.clone(),
                columns: (0..instruments.len()).collect(),
                mask_fingerprint: String::new(),
            };
            let fields = [
                FieldName::new("adj_factor"),
                FieldName::new("close"),
                FieldName::new("vwap"),
            ];
            let capture_scratch = raw_capture_bytes().unwrap();
            let raw_grant = CAP.checked_sub(capture_scratch).unwrap();
            let raw = inputs
                .panel_scope(
                    &env.registry,
                    &fields,
                    PanelPriceBasis::Raw,
                    false,
                    u64::try_from(raw_grant).unwrap(),
                    &scope,
                )
                .unwrap();
            let mut sink = alfars_core::resource::Sha256Sink::new();
            if let Some(destination) = option_env!("ALFARS_TEST_EXECUTION_RAW_CAPTURE_PATH") {
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(Path::new(destination))
                    .unwrap();
                // Tee the existing canonical hash pass. No second raw owner,
                // requery, dense JSON buffer or changed parent axis is created.
                raw.core()
                    .write_canonical_wire(RawCapture {
                        hash: &mut sink,
                        file: &mut file,
                    })
                    .unwrap();
                file.sync_all().unwrap();
                drop(file);
            } else {
                raw.core().write_canonical_wire(&mut sink).unwrap();
            }
            assert_eq!(prices.metadata.parent_payload, hex_digest(&sink.finish().1));
            assert!(
                inputs
                    .panel_scope(
                        &env.registry,
                        &[FieldName::new("close")],
                        PanelPriceBasis::BackwardAdjusted {
                            anchor: AdjustmentAnchor::FirstValid
                        },
                        false,
                        CAP as u64,
                        &scope
                    )
                    .is_err()
            );
            // Exact wire grant and one-byte-short are resource rejection anchors,
            // not invented market observations or claims that the 10GiB campaign fits.
            let need = prices
                .wire_len(prices.metadata.encoded_len().unwrap())
                .unwrap()
                + SMALL_SCRATCH;
            let encoded = prices.encode_evidence(need).unwrap();
            assert!(prices.encode_evidence(need - 1).is_err());
            let reopened = DataExecutionPrices::reopen_evidence(&encoded, CAP).unwrap();
            assert_eq!(reopened.fingerprint(), prices.fingerprint());
            assert_eq!(
                reopened
                    .close()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                prices
                    .close()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert!(
                inputs
                    .research_execution_prices(&env, window, &[], CAP)
                    .is_err()
            );
            let mut duplicated = instruments.clone();
            duplicated.push(instruments[0]);
            assert!(
                inputs
                    .research_execution_prices(&env, window, &duplicated, CAP)
                    .is_err()
            );
            assert!(mul(usize::MAX, 2).is_err());
            // Optional output of this already-validated complete frame. The
            // launcher pins this compile-time destination in its build receipt;
            // changing it requires a rebuild. Borrowing the literal Path creates
            // no environment String, PathBuf, new source read or second E.
            drop(reopened);
            drop(raw);
            drop(fields);
            drop(scope);
            drop(duplicated);
            drop(instruments);
            drop(inputs);
            drop(env);
            if let Some(destination) = option_env!("ALFARS_TEST_EXECUTION_DATA_CAPTURE_PATH") {
                use std::io::Write;
                let path = Path::new(destination);
                assert!(path.is_absolute());
                let native = mul(path.as_os_str().as_encoded_bytes().len(), 6)
                    .unwrap()
                    .checked_add(1038)
                    .unwrap();
                let capture_io = add(native, std::mem::size_of::<std::fs::File>()).unwrap();
                let available = CAP
                    .checked_sub(prices.retained_allocation_bytes().unwrap())
                    .unwrap()
                    .checked_sub(std::mem::size_of::<Vec<u8>>())
                    .unwrap()
                    .checked_sub(encoded.capacity())
                    .unwrap();
                assert!(capture_io <= available);
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(path)
                    .unwrap();
                file.write_all(&encoded).unwrap();
                drop(file);
                // Test-harness observation only; no role/size or source-review
                // acceptance is minted by this log or by successful capture.
                println!(
                    "EXECUTION_DATA_CAPTURE origin=data_attachment bytes={} fingerprint={} parent_dates={} output_start={} output_dates={} assets={}",
                    encoded.len(),
                    prices.fingerprint(),
                    prices.parent_version().dates.len(),
                    prices.output_start(),
                    prices.dates().len(),
                    prices.instruments().len()
                );
            }
        }

        fn negative_frame(owner: &DataExecutionPrices) -> Vec<u8> {
            // Recompute a checksum for deliberately corrupted copies so rejection
            // exercises the closed semantic/shape checks, not only SHA comparison.
            let mut bytes = Vec::new();
            owner.write_frame(&mut bytes).unwrap();
            let hash = Sha256::digest(&bytes);
            bytes.extend_from_slice(&hash);
            bytes
        }
        fn resign(bytes: &mut [u8]) {
            let end = bytes.len() - 32;
            let hash = Sha256::digest(&bytes[..end]);
            bytes[end..].copy_from_slice(&hash);
        }
        #[test]
        #[ignore = "requires genuine execution projection evidence and a separately released bounded Data lane"]
        fn execution_demand_projection_reopen_real() {
            let _serial = super::super::super::factor_coverage::tests::REAL_LAKE
                .lock()
                .unwrap();
            let (env, inputs, window, instruments, fixture_context) = real_inputs();
            verify_genuine_prefix_fixture(&env, &inputs, fixture_context, true);
            let prices = inputs
                .research_execution_prices(&env, window, &instruments, CAP)
                .unwrap();
            let encoded = prices.encode_evidence(CAP).unwrap();
            // Real frame metadata supplies all sizes and values. Probe the parser
            // plus typed-conversion admission boundary before any dense arrays.
            {
                let metadata_len =
                    u64::from_le_bytes(encoded[MAGIC.len()..MAGIC.len() + 8].try_into().unwrap())
                        as usize;
                let metadata_bytes = &encoded[MAGIC.len() + 8..MAGIC.len() + 8 + metadata_len];
                let mut sizing = AllocationLedger::new(CAP);
                let sublimit = sizing.limit() / 2;
                let overlap = mul(2, sublimit).unwrap();
                charge(&mut sizing, overlap).unwrap();
                let mut probe = AllocationLedger::new(sublimit);
                let proxy = alfars_core::resource::parse_bounded_json(
                    metadata_bytes,
                    metadata_limits(metadata_len),
                    &mut probe,
                )
                .unwrap();
                let typed_bytes = typed_metadata_capacity(&proxy).unwrap();
                let fixed = metadata_fixed_bytes().unwrap();
                let exact = add(fixed, mul(2, probe.peak()).unwrap()).unwrap().max(
                    add(
                        fixed,
                        add(probe.current(), mul(2, typed_bytes).unwrap()).unwrap(),
                    )
                    .unwrap(),
                );
                drop(proxy);
                sizing.release(overlap);
                let mut admitted = AllocationLedger::new(exact);
                charge(&mut admitted, fixed).unwrap();
                let metadata = decode_execution_metadata(metadata_bytes, &mut admitted).unwrap();
                assert_eq!(metadata.parent_version, prices.metadata.parent_version);
                assert_eq!(metadata.symbols, prices.metadata.symbols);
                assert_eq!(
                    admitted.current(),
                    add(
                        add(std::mem::size_of::<DataExecutionPrices>(), SMALL_SCRATCH).unwrap(),
                        metadata_heap_bytes(&metadata).unwrap()
                    )
                    .unwrap()
                );
                drop(metadata);
                let mut short = AllocationLedger::new(exact - 1);
                charge(&mut short, fixed).unwrap();
                assert!(matches!(
                    decode_execution_metadata(metadata_bytes, &mut short),
                    Err(DataError::ResourceLimit { .. })
                ));
                assert!(matches!(
                    typed_vec_capacity::<String>(usize::MAX),
                    Err(DataError::ResourceLimit { .. })
                ));
                println!(
                    "EXECUTION_METADATA_ADMISSION exact={exact} short={} typed_backing={typed_bytes} parser_peak={} genuine_frame=true",
                    exact - 1,
                    probe.peak()
                );
            }
            let copy = || DataExecutionPrices::reopen_evidence(&encoded, CAP).unwrap();
            let reject = |owner: &DataExecutionPrices| {
                assert!(DataExecutionPrices::reopen_evidence(&negative_frame(owner), CAP).is_err())
            };
            let mut wrong = copy();
            wrong.metadata.schema.push('x');
            reject(&wrong);
            let mut wrong = copy();
            wrong.metadata.algorithm.push('x');
            reject(&wrong);
            let mut wrong = copy();
            wrong.metadata.carry_source.as_of_micros += 1;
            reject(&wrong);
            let mut wrong = copy();
            wrong.metadata.parent_version.dates.swap(0, 1);
            reject(&wrong);
            let mut wrong = copy();
            wrong.metadata.symbols.swap(0, 1);
            reject(&wrong);
            let mut wrong = copy();
            wrong.close_missing[0] = 5;
            reject(&wrong);
            let mut wrong = copy();
            wrong.output_whole_day[0] = 2;
            reject(&wrong);
            let mut wrong = copy();
            wrong.close_kind[0] = 3;
            reject(&wrong);
            let mut wrong = copy();
            wrong.share_scales[0] = f64::INFINITY;
            reject(&wrong);
            let mut wrong = copy();
            wrong.raw_close[0] = f64::from_bits(0x7ff8_0000_0000_0001);
            reject(&wrong);
            let mut wrong = copy();
            wrong.factors[0] = -0.0;
            reject(&wrong);
            let mut wrong = copy();
            let demanded = wrong.close_missing.iter().position(|m| *m == 0).unwrap();
            let source_cell = wrong.output_start() * wrong.instruments().len() + demanded;
            wrong.factors[source_cell] = UNAVAILABLE;
            reject(&wrong);
            let mut wrong = copy();
            wrong.anchors[0] = 0.0;
            reject(&wrong);
            let mut wrong = copy();
            wrong.close_anchor_rows[0] = wrong.parent_version().dates.len();
            reject(&wrong);
            let mut wrong = copy();
            let target = wrong
                .symbols()
                .iter()
                .position(|s| s == "600018.SH")
                .unwrap();
            let later = (1..wrong.dates().len())
                .find(|row| {
                    let k = row * wrong.instruments().len() + target;
                    wrong.close_missing[k] == 0 && wrong.execution_missing[k] == 0
                })
                .expect("genuine later close/VWAP witness");
            let k = later * wrong.instruments().len() + target;
            let parent_row = wrong.output_start() + later;
            wrong.close_anchor_rows[target] = parent_row;
            wrong.execution_anchor_rows[target] = parent_row;
            wrong.anchors[target] = wrong.factors[parent_row * wrong.instruments().len() + target];
            wrong.close_anchor_prices[target] = wrong.raw_close[k];
            wrong.execution_anchor_prices[target] = wrong.raw_execution[k];
            assert!(
                format!("{:?}", wrong.check_semantics().unwrap_err())
                    .contains("retained qualifying quote precedes")
            );
            reject(&wrong);
            let mut wrong = encoded.clone();
            let metadata_len =
                u64::from_le_bytes(wrong[MAGIC.len()..MAGIC.len() + 8].try_into().unwrap())
                    as usize;
            let first_array = MAGIC.len() + 8 + metadata_len;
            wrong[first_array..first_array + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            resign(&mut wrong);
            assert!(DataExecutionPrices::reopen_evidence(&wrong, CAP).is_err());
            let mut wrong = encoded.clone();
            wrong.insert(wrong.len() - 32, 0);
            resign(&mut wrong);
            assert!(DataExecutionPrices::reopen_evidence(&wrong, CAP).is_err());
            assert!(DataExecutionPrices::reopen_evidence(&encoded, 0).is_err());
        }
    }
}
