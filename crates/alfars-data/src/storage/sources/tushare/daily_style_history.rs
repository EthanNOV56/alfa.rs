//! Leased source reuse for multi-date daily style exposure histories; each
//! decision projects its own untouched window (promoted in ADR-024 Stage 1).
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use sha2::{Digest, Sha256};

use alfars_core::time::{Date, DateRange, ResearchCutoff, Timestamp, TradingDate, VisibilityCtx};

use super::daily_styles::{
    DailyStyleInput, DailyStyleObservations, DailyStyleSuspensions, invalid,
    style_suspension_support,
};
use super::pit_helpers::{FetchLock, compact_cutoff, inspect_file, pit_config};
use super::pit_neutral_snapshots::BenchmarkUniverseSnapshot;
use super::research_index::ResearchIndexClose;
use super::security_code_history::{hash_context, snapshot_bytes};
use super::style_inputs::{
    AcquiredStyleInputs, acquire_style_coverage, materialize_style_inputs, ranked_members_budget,
};
use super::universe::{
    ResolvedUniverseSelection, UniverseDefinition, UniverseLake, shanghai_trading_date,
};
use super::{PitQuery, hive, legacy_industry};
use crate::{
    AdjustmentAnchor, AssembledDataEnv, DataError, FieldName, InstrumentId, MissingReason,
    PanelPriceBasis, Pool,
};

pub struct DailyStyleHistory<'a> {
    env: &'a AssembledDataEnv,
    pool: &'a Pool,
    visibility: VisibilityCtx,
    lake: UniverseLake,
    selection: ResolvedUniverseSelection,
    inputs: AcquiredStyleInputs,
    index: ResearchIndexClose,
    support: Option<DailyStyleSuspensions>,
    support_instruments: Vec<InstrumentId>,
    times: Vec<Timestamp>,
    windows: Vec<Range<usize>>,
    members: Vec<BTreeSet<String>>,
    shared_bytes: usize,
    report_reserve: usize,
    benchmark_budget: usize,
}

fn limited(detail: impl Into<String>) -> DataError {
    DataError::ResourceLimit {
        detail: detail.into(),
    }
}

/// Account for decoded benchmark sources before entering the benchmark owner constructor.
pub(crate) fn benchmark_budget(
    env: &AssembledDataEnv,
    source: &str,
    as_of: Timestamp,
    dates: &[TradingDate],
    cap: usize,
) -> Result<usize, DataError> {
    let root = env.strict_tushare_root(source)?;
    let cutoff = compact_cutoff(as_of.micros())?;
    let cfg = pit_config(root.to_str().ok_or_else(|| invalid("non-UTF8 root"))?);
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
        let bound = inspect_file(&path, table, &mut hash, (cap - budget) as u64)?;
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
    for (is_sw2014, taxonomy, table, src) in [
        (true, "index_classify_sw2014", "index_member", "SW2014"),
        (false, "index_classify", "index_member_all", "SW2021"),
    ] {
        if !dates
            .iter()
            .any(|day| (*day < TradingDate::from(sw2021_cutoff)) == is_sw2014)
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
            .filter(|(name, _)| name.eq_ignore_ascii_case(src))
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
        if is_sw2014 {
            legacy_industry::extend_codes(&mut codes);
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

#[allow(
    clippy::too_many_arguments,
    reason = "daily style history acquisition takes explicit pool, visibility, universe, rebalance times, history window, suspension policy, and cap"
)]
pub(super) fn daily_style_history_impl<'a>(
    env: &'a mut AssembledDataEnv,
    pool: &'a Pool,
    visibility: &VisibilityCtx,
    universe: &UniverseDefinition,
    times: &[Timestamp],
    history_sessions: usize,
    verified_suspensions: bool,
    cap: usize,
) -> Result<DailyStyleHistory<'a>, DataError> {
    if times.is_empty() || times.len() > 5000 || !(2..=1503).contains(&history_sessions) {
        return Err(invalid("invalid history request dimensions"));
    }
    let request_bytes = times
        .len()
        .checked_mul(256)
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
    let calendar = env.bound_calendar()?;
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
    if end - first > 10000 {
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
        env.code_history_budget(calendar.lineage().source(), 4, cap as u64)? as usize;
    let planning_lake = env.universe_lake_as_of(Some(as_of))?;
    let selection = planning_lake
        .resolve_selection(universe)
        .map_err(|e| invalid(e.to_string()))?;
    let ranked = selection.resolved_base() == "free_cap_top(4000)";
    if !selection.bounded_research_supported() {
        return Err(invalid(
            "requires CSI 300 or free_cap_top(4000) with a supported listing-age exclusion",
        ));
    }
    let ranking_root = env.strict_tushare_root(calendar.lineage().source())?;
    let planning_lease = if ranked {
        Some(
            FetchLock::acquire(&ranking_root)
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
    let mut metadata = dates
        .len()
        .checked_mul(128)
        .and_then(|v| v.checked_add(request_bytes))
        .and_then(|v| v.checked_add(65536 + planning_lake.listing_retained_bytes()))
        .and_then(|v| v.checked_add(context_budget))
        .filter(|v| *v <= cap)
        .ok_or_else(|| limited("history date metadata exceeds cap"))?;
    for (row, day) in days.iter().enumerate() {
        let rank_date =
            Date::try_from(dates[windows[row].end - 1]).map_err(|e| invalid(e.to_string()))?;
        if ranked {
            let remaining = cap
                .checked_sub(report_reserve)
                .and_then(|n| n.checked_sub(metadata))
                .ok_or_else(|| limited("rank planning owners exceed cap"))?;
            ranked_members_budget(&ranking_root, &[rank_date], 4000, remaining as u64)?;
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
        members.push(current);
    }
    let planning_code_history = planning_lake
        .code_history_snapshot()
        .map_err(|e| invalid(e.to_string()))?;
    drop(planning_lake);
    drop(planning_lease);
    if union.len() > 5000 {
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
    let coverage =
        acquire_style_coverage(env, universe, &required, window, source_grant as u64, as_of)?;
    let inputs = materialize_style_inputs(
        env,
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
    if inputs.instruments().len() > 5000 {
        return Err(limited("acquired style axis exceeds bound"));
    }
    let mut shared_bytes = metadata
        + usize::try_from(inputs.retained_allocation_bytes).map_err(|e| limited(e.to_string()))?;
    let remaining = |shared: usize| {
        cap.checked_sub(report_reserve)
            .and_then(|v| v.checked_sub(shared))
            .ok_or_else(|| limited("style source owners exceed cap"))
    };
    let index = inputs.research_index_close(
        env,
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
            env.symbol_ids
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
            env.symbol_ids
                .get(&id.as_u64())
                .cloned()
                .ok_or_else(|| invalid("history symbol absent from Data"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let support = if verified_suspensions {
        let support = style_suspension_support(
            env,
            &coverage.source,
            dates,
            &symbols,
            as_of,
            remaining(shared_bytes)?,
            false,
        )?;
        shared_bytes += support.allocation_bytes;
        Some(support)
    } else {
        None
    };
    remaining(shared_bytes)?;
    if support
        .as_ref()
        .is_some_and(|support| support.security_code_history() != inputs.security_code_history())
        || planning_code_history.as_ref() != inputs.security_code_history()
    {
        return Err(invalid(
            "style history owners have different code-history contexts",
        ));
    }
    let benchmark_budget = if ranked {
        0
    } else {
        benchmark_budget(
            env,
            &coverage.source,
            as_of,
            &days,
            remaining(shared_bytes)?,
        )?
    };
    let lake = inputs.listing_lake(env, &coverage, remaining(shared_bytes)?)?;
    shared_bytes += lake.listing_retained_bytes();
    remaining(shared_bytes)?;
    Ok(DailyStyleHistory {
        env,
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
    })
}

impl DailyStyleHistory<'_> {
    pub fn retained_budget(&self) -> usize {
        self.shared_bytes + self.report_reserve
    }

    pub fn input(&self, row: usize, cap: usize) -> Result<DailyStyleInput, DataError> {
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
        let ids = if let Some(benchmark) = benchmark {
            &benchmark.pool_snapshot().members
        } else {
            let root = self
                .env
                .strict_tushare_root(self.env.bound_calendar()?.lineage().source())?;
            let last_civil = Date::try_from(*last_date).map_err(|e| invalid(e.to_string()))?;
            ranked_members_budget(&root, &[last_civil], 4000, cap as u64)?;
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
        if symbols.iter().cloned().collect::<BTreeSet<_>>() != self.members[row] {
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
            + 2 * snapshot_bytes(self.inputs.security_code_history());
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
                + snapshot_bytes(original.security_code_history());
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
        hash_context(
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
