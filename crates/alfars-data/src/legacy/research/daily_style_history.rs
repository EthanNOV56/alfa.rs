//! Leased source reuse; each decision still projects its own untouched window.
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use sha2::{Digest, Sha256};

use super::*;
use crate::legacy::research::LegacyResearchEnvExt;
use crate::legacy::research::factor_inputs::DailyFactorInputs;
use crate::legacy::research::pit_neutral_snapshots::BenchmarkUniverseSnapshot;
use crate::legacy::research::security_code_history::SecurityCodeHistorySnapshot;
use crate::legacy::research::universe::{
    ResolvedUniverseSelection, UniverseLake, shanghai_trading_date,
};
use crate::{AdjustmentAnchor, FieldName, InstrumentId, MissingReason, PanelPriceBasis};
use alfars_core::time::{Date, DateRange, ResearchCutoff, TradingDate};

pub struct DailyStyleHistory<'a> {
    env: &'a AssembledDataEnv,
    pool: &'a Pool,
    visibility: VisibilityCtx,
    lake: UniverseLake,
    selection: ResolvedUniverseSelection,
    inputs: DailyFactorInputs,
    index: super::super::research_index::ResearchIndexClose,
    support: Option<DailyStyleSuspensions>,
    support_instruments: Vec<InstrumentId>,
    times: Vec<Timestamp>,
    windows: Vec<Range<usize>>,
    members: Vec<BTreeSet<String>>,
    shared_bytes: usize,
    report_reserve: usize,
    benchmark_budget: usize,
    projection_dependencies: Option<BTreeSet<InstrumentId>>,
    planned_benchmarks: Vec<String>,
}

fn limited(detail: impl Into<String>) -> DataError {
    DataError::ResourceLimit {
        detail: detail.into(),
    }
}

pub struct ResearchBenchmarkDependencies {
    symbols: BTreeSet<String>,
    fingerprints: Vec<String>,
    retained_bytes: usize,
    security_code_history: Option<SecurityCodeHistorySnapshot>,
}

impl ResearchBenchmarkDependencies {
    pub fn security_code_history(&self) -> Option<&SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }
    pub fn symbols(&self) -> &BTreeSet<String> {
        &self.symbols
    }
    pub fn fingerprint_at(&self, row: usize) -> Option<&str> {
        self.fingerprints.get(row).map(String::as_str)
    }
    pub fn retained_allocation_bytes(&self) -> usize {
        self.retained_bytes
    }
}

// Account for decoded benchmark sources before entering the existing owner
// constructor. Its per-unit membership maps coexist with weights/taxonomy.
pub(super) fn benchmark_budget(
    env: &AssembledDataEnv,
    source: &str,
    as_of: Timestamp,
    dates: &[TradingDate],
    cap: usize,
) -> Result<usize, DataError> {
    use crate::storage::sources::tushare::{PitQuery, hive};
    let root = env.strict_tushare_root(source)?;
    let cutoff = crate::legacy::execution::account_market::compact_cutoff(as_of.micros())?;
    let cfg = crate::legacy::execution::account_market::pit_config(
        root.to_str().ok_or_else(|| invalid("non-UTF8 root"))?,
    );
    // Existing official source has an 8 MiB/100,000-row/four-column bound.
    // Include XLS parser, strings, rows and conversion scratch conservatively.
    let mut budget =
        512 * 1024 * 1024usize + env.code_history_budget(source, 4, cap as u64)? as usize;
    if budget > cap {
        return Err(limited("benchmark source workspace exceeds cap"));
    }
    let mut hash = Sha256::new();
    let mut inspect = |table: &str, logical: std::path::PathBuf| -> Result<(), DataError> {
        let (_, path) = hive::pit_file_as_of(&cfg.join("pit"), table, &logical, &cutoff)
            .map_err(|e| invalid(e.to_string()))?
            .ok_or_else(|| invalid(format!("missing benchmark source {table}/{logical:?}")))?;
        let bound = crate::legacy::research::factor_coverage::inspect_file(
            &path,
            table,
            &mut hash,
            (cap - budget) as u64,
        )?;
        budget = budget
            .checked_add(usize::try_from(bound).map_err(|e| limited(e.to_string()))?)
            .filter(|b| *b <= cap)
            .ok_or_else(|| limited("benchmark source workspace exceeds cap"))?;
        Ok(())
    };
    inspect(
        "index_weight",
        hive::checkpoint_logical_path("000300.SH").map_err(|e| invalid(e.to_string()))?,
    )?;
    let sw2021_cutoff =
        Date::from_civil(2021, 7, 30).ok_or_else(|| invalid("invalid SW2021 cutoff date"))?;
    for (legacy, taxonomy, table, source) in [
        (true, "index_classify_sw2014", "index_member", "SW2014"),
        (false, "index_classify", "index_member_all", "SW2021"),
    ] {
        if !dates
            .iter()
            .any(|day| (*day < TradingDate::from(sw2021_cutoff)) == legacy)
        {
            continue;
        }
        inspect(
            taxonomy,
            hive::full_logical_path(taxonomy).map_err(|e| invalid(e.to_string()))?,
        )?;
        let snapshot = PitQuery::full(taxonomy, &cutoff)
            .map_err(|e| invalid(e.to_string()))?
            .run(&cfg)
            .map_err(|e| invalid(e.to_string()))?
            .ok_or_else(|| invalid("missing taxonomy"))?;
        let level_rows = hive::bucket_indices(&snapshot.batch, "level")
            .map_err(|e| invalid(e.to_string()))?
            .into_iter()
            .filter(|(level, _)| level.eq_ignore_ascii_case("L2"))
            .flat_map(|(_, rows)| rows)
            .collect::<BTreeSet<_>>();
        let source_rows = hive::bucket_indices(&snapshot.batch, "src")
            .map_err(|e| invalid(e.to_string()))?
            .into_iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case(source))
            .flat_map(|(_, rows)| rows)
            .collect::<BTreeSet<_>>();
        let mut codes = BTreeSet::new();
        for (code, rows) in hive::bucket_indices(&snapshot.batch, "index_code")
            .map_err(|e| invalid(e.to_string()))?
        {
            if !rows
                .iter()
                .any(|row| level_rows.contains(row) && source_rows.contains(row))
            {
                continue;
            }
            codes.insert(code);
        }
        if legacy {
            crate::legacy::research::legacy_industry::extend_codes(&mut codes);
        }
        for code in codes {
            for status in ["N", "Y"] {
                inspect(
                    table,
                    hive::checkpoint_logical_path(&format!("l2_{code}_{status}"))
                        .map_err(|e| invalid(e.to_string()))?,
                )?;
            }
        }
    }
    Ok(budget)
}

pub(in crate::legacy::research) trait DailyStyleHistoryEnvImpl {
    fn research_benchmark_dependencies_impl(
        &self,
        visibility: &VisibilityCtx,
        dates: &[TradingDate],
        max_task_allocation_bytes: usize,
    ) -> Result<ResearchBenchmarkDependencies, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn daily_style_history_impl<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        verified_suspensions: bool,
        cap: usize,
    ) -> Result<DailyStyleHistory<'a>, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn daily_style_projection_history_impl<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        dependencies: &[InstrumentId],
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleHistory<'a>, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn style_history_impl<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        verified_suspensions: bool,
        cap: usize,
        dependencies: Option<&[InstrumentId]>,
    ) -> Result<DailyStyleHistory<'a>, DataError>;
}

impl DailyStyleHistoryEnvImpl for AssembledDataEnv {
    fn research_benchmark_dependencies_impl(
        &self,
        visibility: &VisibilityCtx,
        dates: &[TradingDate],
        max_task_allocation_bytes: usize,
    ) -> Result<ResearchBenchmarkDependencies, DataError> {
        let cap = max_task_allocation_bytes;
        if dates.is_empty() || !dates.windows(2).all(|w| w[0] < w[1]) {
            return Err(invalid(
                "benchmark dependency dates must be ordered and nonempty",
            ));
        }
        let as_of = match visibility {
            VisibilityCtx::Research(ctx) => match ctx.cutoff() {
                ResearchCutoff::Instant(bound) => bound
                    .micros()
                    .checked_sub(1)
                    .map(Timestamp::from_micros)
                    .ok_or_else(|| invalid("empty cutoff"))?,
                _ => return Err(invalid("an instant Research cutoff is required")),
            },
            _ => return Err(invalid("Research visibility is required")),
        };
        let calendar = self.bound_calendar()?;
        let root = self.strict_tushare_root(calendar.lineage().source())?;
        let _lease = crate::legacy::research::lake_lock::FetchLock::acquire(&root)
            .map_err(|e| invalid(format!("source is busy: {e}")))?;
        let decode = benchmark_budget(self, calendar.lineage().source(), as_of, dates, cap)?;
        let security_code_history =
            self.code_history_snapshot(calendar.lineage().source(), Some(as_of))?;
        let mut bytes = dates
            .len()
            .checked_mul(128)
            .and_then(|v| v.checked_add(65536))
            .and_then(|v| {
                v.checked_add(super::super::security_code_history::snapshot_bytes(
                    security_code_history.as_ref(),
                ))
            })
            .filter(|v| decode.checked_add(*v).is_some_and(|total| total <= cap))
            .ok_or_else(|| limited("benchmark dependency metadata exceeds cap"))?;
        let lake = self.universe_lake_as_of(Some(as_of))?;
        let mut symbols = BTreeSet::new();
        let mut fingerprints = Vec::with_capacity(dates.len());
        for day in dates {
            let at = day
                .days()
                .checked_mul(86_400_000_000)
                .and_then(|v| v.checked_add(3_600_000_000))
                .map(Timestamp::from_micros)
                .ok_or_else(|| invalid("benchmark date overflow"))?;
            visibility
                .check_query_point(at)
                .map_err(|e| invalid(e.to_string()))?;
            let (benchmark, codes) = lake
                .benchmark_weights_at(visibility, at, "000300.SH")
                .map_err(|e| invalid(e.to_string()))?;
            if benchmark.security_code_history() != security_code_history.as_ref() {
                return Err(invalid("benchmark dependency code-history context differs"));
            }
            for symbol in codes.into_values() {
                if !symbols.contains(&symbol) {
                    bytes = bytes
                        .checked_add(symbol.len())
                        .and_then(|v| v.checked_add(128))
                        .filter(|v| decode.checked_add(*v).is_some_and(|total| total <= cap))
                        .ok_or_else(|| limited("benchmark dependency symbols exceed cap"))?;
                    symbols.insert(symbol);
                }
            }
            fingerprints.push(benchmark.fingerprint().to_owned());
        }
        if security_code_history
            != self.code_history_snapshot(calendar.lineage().source(), Some(as_of))?
        {
            return Err(invalid(
                "benchmark dependency context changed during acquisition",
            ));
        }
        Ok(ResearchBenchmarkDependencies {
            symbols,
            fingerprints,
            retained_bytes: bytes,
            security_code_history,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn daily_style_history_impl<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        verified_suspensions: bool,
        cap: usize,
    ) -> Result<DailyStyleHistory<'a>, DataError> {
        self.style_history_impl(
            pool,
            visibility,
            universe,
            times,
            history_sessions,
            verified_suspensions,
            cap,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn daily_style_projection_history_impl<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        dependencies: &[InstrumentId],
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleHistory<'a>, DataError> {
        if !dependencies.windows(2).all(|w| w[0] < w[1]) {
            return Err(invalid("projection dependencies must be strictly ordered"));
        }
        self.style_history_impl(
            pool,
            visibility,
            universe,
            times,
            history_sessions,
            true,
            max_task_allocation_bytes,
            Some(dependencies),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn style_history_impl<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        verified_suspensions: bool,
        cap: usize,
        dependencies: Option<&[InstrumentId]>,
    ) -> Result<DailyStyleHistory<'a>, DataError> {
        let projected = dependencies.is_some();
        if times.is_empty()
            || (!projected && times.len() > 5000)
            || !(2..=1503).contains(&history_sessions)
        {
            return Err(invalid("invalid history request dimensions"));
        }
        let request_bytes = times
            .len()
            .checked_mul(256)
            .and_then(|v| {
                v.checked_add(
                    dependencies
                        .map_or(0, <[InstrumentId]>::len)
                        .checked_mul(2048)?,
                )
            })
            .filter(|v| *v <= cap)
            .ok_or_else(|| limited("history request metadata exceeds cap"))?;
        if cap < 64 * 1024 * 1024 {
            return Err(limited("daily style history requires at least 64 MiB"));
        }
        let as_of = match visibility {
            VisibilityCtx::Research(ctx) => match ctx.cutoff() {
                ResearchCutoff::Instant(bound) => bound
                    .micros()
                    .checked_sub(1)
                    .map(Timestamp::from_micros)
                    .ok_or_else(|| invalid("empty cutoff"))?,
                _ => return Err(invalid("an instant Research cutoff is required")),
            },
            _ => return Err(invalid("Research visibility is required")),
        };
        let days = times
            .iter()
            .map(|at| {
                visibility
                    .check_query_point(*at)
                    .map_err(|e| invalid(e.to_string()))?;
                shanghai_trading_date(*at).map_err(|e| invalid(e.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if days.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "history dates must be strictly increasing and unique",
            ));
        }
        let calendar = self.bound_calendar()?;
        let last_day = days
            .last()
            .ok_or_else(|| invalid("at least one rebalance date is required"))?;
        let last_day_date = Date::try_from(*last_day).map_err(|e| invalid(e.to_string()))?;
        let all_dates = calendar.semantics().trading_days_in(
            DateRange::new(Date::from_days(0), last_day_date)
                .ok_or_else(|| invalid("invalid rebalance date"))?,
        );
        let mut windows = days
            .iter()
            .map(|day| {
                let end = all_dates
                    .binary_search(day)
                    .map_err(|_| invalid("rebalance date is not a trading session"))?;
                let first = end.saturating_sub(history_sessions);
                if end - first < 2 {
                    return Err(invalid("at least two prior trading dates are required"));
                }
                Ok(first..end)
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let (Some(first_window), Some(last_window)) = (windows.first(), windows.last()) else {
            return Err(invalid("at least one history window is required"));
        };
        let first = first_window.start;
        let end = last_window.end;
        if !projected && end - first > 10000 {
            return Err(limited("style history exceeds 10000 union sessions"));
        }
        let dates = &all_dates[first..end];
        for window in &mut windows {
            window.start -= first;
            window.end -= first;
        }
        let (Some(first_date), Some(last_date)) = (dates.first(), dates.last()) else {
            return Err(invalid("at least two prior trading dates are required"));
        };
        let window = DateRange::new(
            Date::try_from(*first_date).map_err(|e| invalid(e.to_string()))?,
            Date::try_from(*last_date).map_err(|e| invalid(e.to_string()))?,
        )
        .ok_or_else(|| invalid("invalid history date range"))?;
        let context_budget =
            self.code_history_budget(calendar.lineage().source(), 4, cap as u64)? as usize;
        let planning_lake = self.universe_lake_as_of(Some(as_of))?;
        let selection = planning_lake
            .resolve_selection(universe)
            .map_err(|e| invalid(e.to_string()))?;
        let ranked = selection.resolved_base() == "free_cap_top(4000)";
        if !selection.bounded_research_supported() {
            return Err(invalid(
                "requires CSI 300 or free_cap_top(4000) with a supported listing-age exclusion",
            ));
        }
        let ranking_root = self.strict_tushare_root(calendar.lineage().source())?;
        let planning_lease = if ranked || projected {
            Some(
                crate::legacy::research::lake_lock::FetchLock::acquire(&ranking_root)
                    .map_err(|e| invalid(format!("source is busy: {e}")))?,
            )
        } else {
            None
        };
        let planning_lake = if selection.sorted_excludes().is_empty() {
            planning_lake
        } else {
            planning_lake
                .with_listing_cutoff_under_lease(
                    as_of,
                    cap / 8,
                    planning_lease
                        .as_ref()
                        .ok_or_else(|| invalid("missing planning fetch lease"))?,
                )
                .map_err(|e| invalid(e.to_string()))?
        };
        let mut members = Vec::with_capacity(times.len());
        let mut union = BTreeSet::new();
        let mut report_reserve = 0usize;
        let planning_benchmark_budget = if projected {
            benchmark_budget(self, calendar.lineage().source(), as_of, &days, cap)?
        } else {
            0
        };
        let mut planned_benchmarks = Vec::with_capacity(if projected { times.len() } else { 0 });
        let mut metadata = dates
            .len()
            .checked_mul(128)
            .and_then(|v| v.checked_add(request_bytes))
            .and_then(|v| v.checked_add(65536 + planning_lake.listing_retained_bytes()))
            .and_then(|v| v.checked_add(context_budget))
            .filter(|v| *v <= cap)
            .ok_or_else(|| limited("history date metadata exceeds cap"))?;
        for id in dependencies.unwrap_or(&[]) {
            union.insert(self.symbol_ids.get(&id.as_u64()).cloned().ok_or_else(|| {
                invalid(format!(
                    "unregistered projection dependency {}",
                    id.as_u64()
                ))
            })?);
        }
        for (row, day) in days.iter().enumerate() {
            let rank_date =
                Date::try_from(dates[windows[row].end - 1]).map_err(|e| invalid(e.to_string()))?;
            if ranked {
                let remaining = cap
                    .checked_sub(report_reserve)
                    .and_then(|n| n.checked_sub(metadata))
                    .ok_or_else(|| limited("rank planning owners exceed cap"))?;
                super::super::factor_coverage::ranked_members_budget(
                    &ranking_root,
                    &[rank_date],
                    4000,
                    remaining as u64,
                )?;
            }
            let member_date = if ranked {
                rank_date
            } else {
                Date::try_from(*day).map_err(|e| invalid(e.to_string()))?
            };
            let current = planning_lake
                .members(
                    selection.resolved_base(),
                    selection.sorted_excludes(),
                    member_date,
                )
                .map_err(|e| invalid(e.to_string()))?
                .into_iter()
                .collect::<BTreeSet<_>>();
            if current.is_empty() || current.len() > 5000 {
                return Err(invalid("invalid constituent count"));
            }
            // Covers all result fields, strings and Python projection wrappers.
            report_reserve = report_reserve
                .checked_add(current.len() * (7 * 256 + 2048) + 65536)
                .ok_or_else(|| limited("style report allocation overflow"))?;
            metadata = metadata
                .checked_add(current.len() * 512)
                .ok_or_else(|| limited("style membership allocation overflow"))?;
            if report_reserve
                .checked_add(metadata)
                .is_none_or(|bytes| bytes > cap)
            {
                return Err(limited("style history results exceed cap"));
            }
            union.extend(current.iter().cloned());
            if projected {
                // Benchmark is a history dependency, never ranked eligibility.
                metadata
                    .checked_add(report_reserve)
                    .and_then(|v| v.checked_add(planning_benchmark_budget))
                    .filter(|v| *v <= cap)
                    .ok_or_else(|| limited("planning benchmark workspace exceeds cap"))?;
                let (benchmark, codes) = planning_lake
                    .benchmark_weights_at(visibility, times[row], "000300.SH")
                    .map_err(|e| invalid(e.to_string()))?;
                metadata = codes
                    .len()
                    .checked_mul(512)
                    .and_then(|v| metadata.checked_add(v))
                    .filter(|v| *v <= cap)
                    .ok_or_else(|| limited("benchmark dependency metadata exceeds cap"))?;
                union.extend(codes.into_values());
                planned_benchmarks.push(benchmark.fingerprint().to_owned());
            }
            members.push(current);
        }
        let planning_code_history = planning_lake
            .code_history_snapshot()
            .map_err(|e| invalid(e.to_string()))?;
        drop(planning_lake);
        drop(planning_lease);
        if !projected && union.len() > 5000 {
            return Err(limited("style history union exceeds 5000 instruments"));
        }
        metadata = metadata
            .checked_add(union.len() * 2048)
            .ok_or_else(|| limited("style dependency allocation overflow"))?;
        let source_grant = cap
            .checked_sub(report_reserve)
            .and_then(|v| v.checked_sub(metadata))
            .ok_or_else(|| limited("style history metadata exceeds cap"))?;
        let required: BTreeMap<_, _> = [
            ("close", "CNY"),
            ("adj_factor", "1"),
            ("total_mv", "CNY"),
            ("turnover_rate", "1"),
            ("pb", "1"),
        ]
        .into_iter()
        .map(|(f, u)| (f.into(), u.into()))
        .collect();
        let coverage = self.daily_factor_coverage_as_of(
            universe,
            &required,
            window,
            source_grant as u64,
            as_of,
        )?;
        let inputs = self.materialize_research_execution_inputs(
            &coverage,
            &required,
            window,
            as_of,
            visibility,
            source_grant as u64,
            &union,
        )?;
        if inputs.dates() != dates {
            return Err(invalid("history acquisition dates differ"));
        }
        if !projected && inputs.instruments().len() > 5000 {
            return Err(limited("acquired style axis exceeds bound"));
        }
        let mut shared_bytes = metadata
            + usize::try_from(inputs.retained_allocation_bytes)
                .map_err(|e| limited(e.to_string()))?;
        let remaining = |shared: usize| {
            cap.checked_sub(report_reserve)
                .and_then(|v| v.checked_sub(shared))
                .ok_or_else(|| limited("style source owners exceed cap"))
        };
        let index = inputs.research_index_close(
            self,
            &coverage.source,
            dates,
            remaining(shared_bytes)? as u64,
        )?;
        shared_bytes += dates.len() * 64 + 65536;
        let support_instruments = inputs
            .instruments()
            .iter()
            .copied()
            .filter(|id| {
                self.symbol_ids
                    .get(&id.as_u64())
                    .is_some_and(|s| union.contains(s))
            })
            .collect::<Vec<_>>();
        if support_instruments.len() != union.len() {
            return Err(invalid(
                "requested style dependency is absent from leased inputs",
            ));
        }
        let symbols = support_instruments
            .iter()
            .map(|id| {
                self.symbol_ids
                    .get(&id.as_u64())
                    .cloned()
                    .ok_or_else(|| invalid("history symbol absent from Data"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let support = if verified_suspensions {
            let support = self.style_suspension_support(
                &coverage.source,
                dates,
                &symbols,
                as_of,
                remaining(shared_bytes)?,
                projected,
            )?;
            shared_bytes += support.allocation_bytes;
            Some(support)
        } else {
            None
        };
        remaining(shared_bytes)?;
        if support.as_ref().is_some_and(|support| {
            support.security_code_history() != inputs.security_code_history()
        }) || planning_code_history.as_ref() != inputs.security_code_history()
        {
            return Err(invalid(
                "style history owners have different code-history contexts",
            ));
        }
        let benchmark_budget = if ranked && !projected {
            0
        } else {
            benchmark_budget(
                self,
                &coverage.source,
                as_of,
                &days,
                remaining(shared_bytes)?,
            )?
        };
        // This cache lives only inside the acquired source lease.
        let mut lake = inputs.listing_lake(self, &coverage, remaining(shared_bytes)?)?;
        shared_bytes += lake.listing_retained_bytes();
        if projected {
            // The preflight sums every source decoder and leaves conservative
            // workspace headroom; reserve it while Arrow snapshots are cached.
            shared_bytes = shared_bytes
                .checked_add(benchmark_budget)
                .ok_or_else(|| limited("projection cache budget overflow"))?;
            remaining(shared_bytes)?;
            lake.enable_projection_cache();
        }
        remaining(shared_bytes)?;
        Ok(DailyStyleHistory {
            env: self,
            pool,
            visibility: *visibility,
            lake,
            selection,
            inputs,
            index,
            support,
            support_instruments,
            times: times.to_vec(),
            windows,
            members,
            shared_bytes,
            report_reserve,
            benchmark_budget,
            projection_dependencies: dependencies.map(|ids| ids.iter().copied().collect()),
            planned_benchmarks,
        })
    }
}

impl DailyStyleHistory<'_> {
    pub fn projection(
        &self,
        row: usize,
        held: &[InstrumentId],
        cap: usize,
    ) -> Result<DailyStyleProjection, DataError> {
        let dependencies = self
            .projection_dependencies
            .as_ref()
            .ok_or_else(|| invalid("ordinary history cannot produce a book projection"))?;
        if !held.windows(2).all(|w| w[0] < w[1]) || held.iter().any(|id| !dependencies.contains(id))
        {
            return Err(invalid(
                "held axis is unordered or was not reserved at acquisition",
            ));
        }
        if cap < self.benchmark_budget {
            return Err(limited("projection source decode exceeds cap"));
        }
        let at = *self
            .times
            .get(row)
            .ok_or_else(|| invalid("projection row out of bounds"))?;
        let ranking_day = Date::try_from(self.inputs.dates()[self.windows[row].end - 1])
            .map_err(|e| invalid(e.to_string()))?;
        if self.selection.resolved_base() == "free_cap_top(4000)" {
            let root = self
                .env
                .strict_tushare_root(self.env.bound_calendar()?.lineage().source())?;
            super::super::factor_coverage::ranked_members_budget(
                &root,
                &[ranking_day],
                4000,
                cap as u64,
            )?;
        }
        let member_date = if self.selection.resolved_base() == "000300.SH" {
            let td = shanghai_trading_date(at).map_err(|e| invalid(e.to_string()))?;
            Date::try_from(td).map_err(|e| invalid(e.to_string()))?
        } else {
            ranking_day
        };
        let current = self
            .lake
            .members(
                self.selection.resolved_base(),
                self.selection.sorted_excludes(),
                member_date,
            )
            .map_err(|e| invalid(e.to_string()))?
            .into_iter()
            .collect::<BTreeSet<_>>();
        if current != self.members[row] {
            return Err(invalid("projection eligibility changed under acquisition"));
        }
        let definition = UniverseDefinition {
            name: "projection-benchmark".into(),
            base: "000300.SH".into(),
            base_alias: "000300.SH".into(),
            axis_fingerprint: self
                .lake
                .axis_fingerprint()
                .map_err(|e| invalid(e.to_string()))?,
            excludes: Vec::new(),
            ingredients: self
                .lake
                .ingredient_fingerprints("000300.SH")
                .map_err(|e| invalid(e.to_string()))?,
        };
        let selection = self
            .lake
            .resolve_selection(&definition)
            .map_err(|e| invalid(e.to_string()))?;
        let benchmark = self
            .lake
            .historical_benchmark_universe(self.pool, &self.visibility, &selection, at)
            .map_err(|e| invalid(e.to_string()))?;
        if benchmark.benchmark().fingerprint() != self.planned_benchmarks[row] {
            return Err(invalid(
                "benchmark weights or source identity changed during acquisition",
            ));
        }
        let metadata_bound = current
            .len()
            .checked_add(benchmark.pool_snapshot().members.len())
            .and_then(|v| v.checked_add(held.len()))
            .and_then(|v| v.checked_mul(4096))
            .and_then(|v| v.checked_add(benchmark.logical_owner_bytes().ok()?))
            .and_then(|v| v.checked_add(65536))
            .ok_or_else(|| limited("projection axis budget overflow"))?;
        metadata_bound
            .checked_add(self.benchmark_budget)
            .filter(|v| *v <= cap)
            .ok_or_else(|| limited("projection metadata and industry decode exceed cap"))?;
        let mut axis: BTreeSet<_> = self
            .inputs
            .instruments()
            .iter()
            .copied()
            .filter(|id| {
                self.env
                    .symbol_ids
                    .get(&id.as_u64())
                    .is_some_and(|s| current.contains(s))
            })
            .collect();
        if axis.len() != current.len() {
            return Err(invalid("eligible asset absent from acquired Data"));
        }
        axis.extend(benchmark.pool_snapshot().members.iter().copied());
        axis.extend(held.iter().copied());
        let ids: Vec<_> = axis.into_iter().collect();
        let symbols: BTreeMap<_, _> = ids
            .iter()
            .map(|id| {
                self.env
                    .symbol_ids
                    .get(&id.as_u64())
                    .cloned()
                    .map(|s| (id.as_u64(), s))
                    .ok_or_else(|| invalid("projection asset absent from Data registry"))
            })
            .collect::<Result<_, _>>()?;
        let industries = self
            .lake
            .historical_industries(&self.visibility, at, &symbols)
            .map_err(|e| invalid(e.to_string()))?;
        let mut benchmark_weights = vec![0.0; ids.len()];
        for (&key, &weight) in benchmark
            .benchmark()
            .asset_keys()
            .iter()
            .zip(benchmark.benchmark().unit_weights())
        {
            let row = ids
                .binary_search(&InstrumentId::new(key))
                .map_err(|_| invalid("benchmark asset absent"))?;
            benchmark_weights[row] = weight;
            let industry = industries
                .asset_keys()
                .binary_search(&key)
                .map_err(|_| invalid("benchmark industry absent"))?;
            let original = benchmark
                .industries()
                .asset_keys()
                .binary_search(&key)
                .map_err(|_| invalid("benchmark industry axis differs"))?;
            if industries.industries()[industry] != benchmark.industries().industries()[original] {
                return Err(invalid(
                    "benchmark classification differs on projected axis",
                ));
            }
        }
        let held_rows = held
            .iter()
            .map(|id| {
                if industries.asset_keys().binary_search(&id.as_u64()).is_err() {
                    return Err(invalid(format!(
                        "held asset {} lacks dated industry",
                        id.as_u64()
                    )));
                }
                ids.binary_search(id)
                    .map_err(|_| invalid("held asset absent"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let eligible_rows = symbols
            .values()
            .enumerate()
            .filter(|(_, s)| current.contains(*s))
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let industry_rows = industries
            .asset_keys()
            .iter()
            .map(|key| {
                ids.binary_search(&InstrumentId::new(*key))
                    .map_err(|_| invalid("industry asset absent"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let age_members = self
            .lake
            .age_eligible_members(
                &symbols.values().cloned().collect(),
                ranking_day,
                self.selection.sorted_excludes(),
            )
            .map_err(|e| invalid(e.to_string()))?;
        let age_eligible = symbols
            .values()
            .map(|s| age_members.contains(s))
            .collect::<Vec<_>>();
        let metadata = industries
            .logical_owner_bytes()
            .map_err(|e| invalid(e.to_string()))?
            .checked_add(
                benchmark
                    .logical_owner_bytes()
                    .map_err(|e| invalid(e.to_string()))?,
            )
            .and_then(|v| v.checked_add(ids.len().checked_mul(4096)?))
            .and_then(|v| v.checked_add(65536))
            .ok_or_else(|| limited("projection metadata overflow"))?;
        let grant = cap
            .checked_sub(metadata)
            .ok_or_else(|| limited("projection metadata exceeds cap"))?;
        let observations = self.project_axis(row, grant, None, Some(&ids))?;
        let mut hash = Sha256::new();
        hash.update(b"alfars.daily-style-projection.v1\0");
        hash.update(observations.fingerprint().as_bytes());
        hash.update(benchmark.fingerprint().as_bytes());
        hash.update(industries.fingerprint().as_bytes());
        hash.update(
            serde_json::to_vec(&(
                &eligible_rows,
                &held_rows,
                &industry_rows,
                &benchmark_weights,
                &age_eligible,
            ))
            .map_err(|e| invalid(e.to_string()))?,
        );
        if let Some(listing) = self.lake.listing_source() {
            hash.update(listing.fingerprint.as_bytes());
        }
        let estimated_allocation_bytes = metadata
            .checked_add(observations.estimated_allocation_bytes())
            .filter(|v| *v <= cap)
            .ok_or_else(|| limited("projection owners exceed cap"))?;
        if observations.security_code_history() != benchmark.security_code_history()
            || observations.security_code_history() != industries.security_code_history()
        {
            return Err(invalid(
                "style projection components have different code-history contexts",
            ));
        }
        Ok(DailyStyleProjection {
            observations,
            benchmark,
            industries,
            eligible_rows,
            held_rows,
            industry_rows,
            benchmark_weights,
            age_eligible,
            fingerprint: format!("{:x}", hash.finalize()),
            estimated_allocation_bytes,
        })
    }

    pub fn retained_budget(&self) -> usize {
        self.shared_bytes + self.report_reserve
    }

    #[cfg(test)]
    pub fn allocation_geometry(&self) -> serde_json::Value {
        serde_json::json!({
            "history_dates":self.inputs.dates().len(),
            "history_assets":self.inputs.instruments().len(),
            "input_bytes":self.inputs.retained_allocation_bytes,
            "shared_bytes":self.shared_bytes,"report_reserve":self.report_reserve,
            "benchmark_budget":self.benchmark_budget,
            "decision_dates":self.times,
            "eligible_counts":self.members.iter().map(BTreeSet::len).collect::<Vec<_>>(),
            "window_lengths":self.windows.iter().map(|w|w.len()).collect::<Vec<_>>(),
            "observation_fingerprint":self.inputs.observation_fingerprint,
        })
    }

    #[cfg(test)]
    pub fn allocation_industry_axis(
        &self,
        row: usize,
    ) -> Result<IndustryMembershipSnapshot, DataError> {
        let symbols = self
            .projection_dependencies
            .as_ref()
            .ok_or_else(|| invalid("allocation witness requires projected history"))?
            .iter()
            .map(|id| {
                self.env
                    .symbol_ids
                    .get(&id.as_u64())
                    .cloned()
                    .map(|symbol| (id.as_u64(), symbol))
                    .ok_or_else(|| invalid("allocation dependency absent from registry"))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        self.lake
            .historical_industries(&self.visibility, self.times[row], &symbols)
            .map_err(|e| invalid(e.to_string()))
    }

    pub fn input(&self, row: usize, cap: usize) -> Result<DailyStyleInput, DataError> {
        if self.projection_dependencies.is_some() {
            return Err(invalid(
                "projection history requires its dated projection consumer",
            ));
        }
        if self.selection.resolved_base() != "000300.SH" {
            return Err(invalid(
                "complete style inputs require CSI 300 benchmark/industry owners",
            ));
        }
        if cap < self.benchmark_budget {
            return Err(limited("benchmark source workspace exceeds slice grant"));
        }
        let at = *self
            .times
            .get(row)
            .ok_or_else(|| invalid("style history row out of bounds"))?;
        let benchmark_universe = self
            .lake
            .historical_benchmark_universe(self.pool, &self.visibility, &self.selection, at)
            .map_err(|e| invalid(e.to_string()))?;
        let observations = self.project(row, cap, Some(&benchmark_universe))?;
        if observations.security_code_history() != benchmark_universe.security_code_history() {
            return Err(invalid(
                "style input components have different code-history contexts",
            ));
        }
        Ok(DailyStyleInput {
            observations,
            benchmark_universe,
        })
    }

    pub fn observations(
        &self,
        row: usize,
        cap: usize,
    ) -> Result<DailyStyleObservations, DataError> {
        if self.projection_dependencies.is_some() {
            return Err(invalid(
                "projection history requires its dated projection consumer",
            ));
        }
        if self.selection.resolved_base() == "000300.SH" {
            return self.input(row, cap).map(|input| input.observations);
        }
        self.project(row, cap, None)
    }

    fn project(
        &self,
        row: usize,
        cap: usize,
        benchmark: Option<&BenchmarkUniverseSnapshot>,
    ) -> Result<DailyStyleObservations, DataError> {
        self.project_axis(row, cap, benchmark, None)
    }

    fn project_axis(
        &self,
        row: usize,
        cap: usize,
        benchmark: Option<&BenchmarkUniverseSnapshot>,
        axis: Option<&[InstrumentId]>,
    ) -> Result<DailyStyleObservations, DataError> {
        let at = *self
            .times
            .get(row)
            .ok_or_else(|| invalid("style history row out of bounds"))?;
        let range = self.windows[row].clone();
        let dates: &[TradingDate] = &self.inputs.dates()[range.clone()];
        let (Some(first_date), Some(last_date)) = (dates.first(), dates.last()) else {
            return Err(invalid("style history slice window is empty"));
        };
        let ranked_ids;
        let ids = if let Some(axis) = axis {
            axis
        } else if let Some(benchmark) = benchmark {
            &benchmark.pool_snapshot().members
        } else {
            // The current resolver is created under the retained Data lease;
            // no planning-time cache can authenticate changed rank sources.
            let root = self
                .env
                .strict_tushare_root(self.env.bound_calendar()?.lineage().source())?;
            let last_civil = Date::try_from(*last_date).map_err(|e| invalid(e.to_string()))?;
            super::super::factor_coverage::ranked_members_budget(
                &root,
                &[last_civil],
                4000,
                cap as u64,
            )?;
            let current = self
                .lake
                .members(
                    self.selection.resolved_base(),
                    self.selection.sorted_excludes(),
                    last_civil,
                )
                .map_err(|e| invalid(e.to_string()))?
                .into_iter()
                .collect::<BTreeSet<_>>();
            if current != self.members[row] {
                return Err(invalid("rank membership changed during acquisition"));
            }
            ranked_ids = self
                .inputs
                .instruments()
                .iter()
                .copied()
                .filter(|id| {
                    self.env
                        .symbol_ids
                        .get(&id.as_u64())
                        .is_some_and(|s| current.contains(s))
                })
                .collect::<Vec<_>>();
            if ranked_ids.len() != current.len() {
                return Err(invalid("ranked symbol absent from acquired Data"));
            }
            &ranked_ids
        };
        let symbols = ids
            .iter()
            .map(|id| {
                self.env
                    .symbol_ids
                    .get(&id.as_u64())
                    .cloned()
                    .ok_or_else(|| invalid("benchmark symbol absent from Data"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if axis.is_none() && symbols.iter().cloned().collect::<BTreeSet<_>>() != self.members[row] {
            return Err(invalid("style membership changed during acquisition"));
        }
        let metadata = benchmark
            .map(|b| b.logical_owner_bytes())
            .transpose()
            .map_err(|e| invalid(e.to_string()))?
            .unwrap_or(0)
            + symbols
                .iter()
                .map(|s| s.len() + std::mem::size_of::<String>())
                .sum::<usize>()
            + dates.len() * 64
            + ids.len() * 2048
            + 4096
            // Returned observations and their native panel each own a snapshot.
            + 2 * super::super::security_code_history::snapshot_bytes(
                self.inputs.security_code_history(),
            );
        let grant = cap
            .checked_sub(metadata)
            .ok_or_else(|| limited("style slice metadata exceeds cap"))?;
        let slice_range = DateRange::new(
            Date::try_from(*first_date).map_err(|e| invalid(e.to_string()))?,
            Date::try_from(*last_date).map_err(|e| invalid(e.to_string()))?,
        )
        .ok_or_else(|| invalid("invalid style history slice window"))?;
        let panel = self.inputs.research_window_panel(
            self.env,
            &["close", "total_mv", "turnover_rate", "pb"].map(FieldName::new),
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            },
            slice_range,
            ids,
            grant as u64 / 2,
        )?;
        let mut estimated_allocation_bytes = metadata
            + dates.len()
                * ids.len()
                * 4
                * (std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>());
        let support = if let Some(original) = &self.support {
            if original.security_code_history() != self.inputs.security_code_history() {
                return Err(invalid("style support context differs from history"));
            }
            let bytes = dates.len() * ids.len() * 3
                + 4096
                + super::super::security_code_history::snapshot_bytes(
                    original.security_code_history(),
                );
            if estimated_allocation_bytes + bytes > cap {
                return Err(limited("style support slice exceeds cap"));
            }
            let columns = ids
                .iter()
                .map(|id| {
                    self.support_instruments
                        .binary_search(id)
                        .map_err(|_| invalid("suspension column absent"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut whole_day = Vec::with_capacity(dates.len() * ids.len());
            let mut before_listing = Vec::with_capacity(whole_day.capacity());
            let mut known = Vec::with_capacity(whole_day.capacity());
            for t in range.clone() {
                for column in &columns {
                    let i = t * self.support_instruments.len() + column;
                    whole_day.push(original.whole_day[i]);
                    before_listing.push(original.before_listing[i]);
                    known.push(original.known[i]);
                }
            }
            let mut hash = Sha256::new();
            hash.update(original.fingerprint.as_bytes());
            hash.update(panel.version().fingerprint().as_bytes());
            estimated_allocation_bytes += bytes;
            Some(DailyStyleSuspensions {
                whole_day,
                before_listing,
                known,
                fingerprint: format!("{:x}", hash.finalize()),
                allocation_bytes: bytes,
                security_code_history: original.security_code_history.clone(),
            })
        } else {
            None
        };
        let mut hash = Sha256::new();
        if benchmark.is_some() {
            hash.update(b"alfars.daily-style-history-slice.v1\0");
        } else {
            hash.update(b"alfars.ranked-daily-style-observations.v1\0");
            hash.update(
                serde_json::to_vec(&(
                    self.selection.resolved_base(),
                    self.selection.sorted_excludes(),
                    dates.last(),
                    ids,
                    &self.inputs.observation_fingerprint,
                    &self.inputs.mask_fingerprint,
                ))
                .map_err(|e| invalid(e.to_string()))?,
            );
        }
        if benchmark.is_some_and(|benchmark| {
            benchmark.security_code_history() != self.inputs.security_code_history()
        }) {
            return Err(invalid("style benchmark context differs from history"));
        }
        super::super::security_code_history::hash_context(
            &mut hash,
            "style-history-code-history.v1",
            self.inputs.security_code_history(),
        )?;
        hash.update(at.micros().to_le_bytes());
        hash.update(panel.version().fingerprint().as_bytes());
        if let Some(benchmark) = benchmark {
            hash.update(benchmark.fingerprint().as_bytes());
        }
        hash.update(self.index.content_fingerprint.as_bytes());
        if let Some(support) = &support {
            hash.update(support.fingerprint.as_bytes());
        }
        if estimated_allocation_bytes > cap {
            return Err(limited("style slice exceeds cap"));
        }
        Ok(DailyStyleObservations {
            at,
            panel,
            symbols,
            index_close: self.index.close[range].to_vec(),
            fingerprint: format!("{:x}", hash.finalize()),
            estimated_allocation_bytes,
            suspension_support: support,
            security_code_history: self.inputs.security_code_history().cloned(),
        })
    }
}
