//! Concrete `TushareLegacyHooks` implementation and `LegacyLabDataExt`
//! (`bind_tushare_data_env`) bridging core `AlfarsLab` to Tushare-lake PIT
//! industry, Barra daily styles, fetch-state fencing, and PIT universe masks.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, ResearchCtx, Timestamp, TradingDate, VisibilityCtx};
use alfars_data::AssembledDataEnv;
use alfars_data::legacy::research::lake_lock::{FetchState, get_str};
use alfars_data::legacy::research::universe::{
    ShenwanLevel, UniverseDefinition, UniverseError, UniverseLake,
};
use alfars_data::legacy::research::{
    LegacyResearchEnvExt, MarketTradableState, ParticipationState, StateBenchmark,
    VersionedPanelInput, daily_listing_dates,
};
use alfars_executor::TradableState;
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceError};
use alfars_risk::{
    DailyStyleDeclaration, DailyStyleReport, PureStylePortfolioReport, RiskError, daily_styles,
    daily_styles_from_observations, pure_style_portfolios,
};

use crate::Sha256Hasher as Sha256;
use crate::dataspec::factor_record::{
    LabDataEnv, MarketRolePanel, date_to_ymd_i64, format_ymd, research_panel_query,
};
use crate::error::LabError;
use crate::legacy::task_graph::records::to_legacy_stable_panel_version;
use crate::session::{
    AlfarsLab, CachedParticipationMask, IndustrySpec, PitIndustryPanelResult, TushareLegacyHooks,
};

pub(crate) const UNIVERSES_KEY: &str = "lab.universes";

pub(crate) fn universe_err(e: UniverseError) -> LabError {
    LabError::Universe {
        detail: e.to_string(),
    }
}

pub(crate) fn load_universes_from_store(
    store: impl std::borrow::Borrow<CheckpointStore>,
) -> Result<BTreeMap<String, UniverseDefinition>, LabError> {
    match store.borrow().load(&Checkpoint::new(UNIVERSES_KEY)) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("universe definitions corrupt: {e}"))),
        Err(PersistenceError::NotFound) => Ok(Default::default()),
        Err(e) => Err(LabError::Internal(format!(
            "universe definitions unreadable: {e}"
        ))),
    }
}

pub(crate) fn save_universes_to_store(
    store: impl std::borrow::Borrow<CheckpointStore>,
    universes: &BTreeMap<String, UniverseDefinition>,
) -> Result<(), LabError> {
    let bytes = serde_json::to_vec(universes)
        .map_err(|e| LabError::Internal(format!("universe definitions encode failed: {e}")))?;
    store
        .borrow()
        .save(&Checkpoint::new(UNIVERSES_KEY), &bytes)
        .map_err(|e| LabError::Internal(format!("universe definitions save failed: {e}")))
}

fn configured_universe_lake_from_env(
    env: Option<&LabDataEnv>,
    as_of: Option<Timestamp>,
) -> Result<UniverseLake, LabError> {
    match env {
        Some(env) => env
            .env
            .universe_lake_as_of(as_of)
            .map_err(|error| LabError::Internal(format!("configured universe lake: {error:?}"))),
        None => UniverseLake::from_config_root().map_err(universe_err),
    }
}

pub(crate) fn configured_universe_lake_for_lab(lab: &AlfarsLab) -> Result<UniverseLake, LabError> {
    let as_of = lab
        .research_ctx()
        .map(research_panel_query)
        .transpose()?
        .map(|(as_of, _)| as_of);
    configured_universe_lake_from_env(lab.data_env_ref(), as_of)
}

fn hash_json_hex<T: serde::Serialize>(value: &T) -> Result<String, LabError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| LabError::Internal(format!("factor cache key encode failed: {e}")))?;
    Ok(Sha256::digest_hex(&bytes))
}

struct DefaultTushareLegacyHooks;

impl DefaultTushareLegacyHooks {
    #[allow(
        clippy::too_many_arguments,
        reason = "Barra daily-style helper mirrors TushareLegacyHooks parameters"
    )]
    fn with_daily_style_input<T>(
        env: &mut LabDataEnv,
        checkpoint_store: &CheckpointStore,
        ctx: ResearchCtx,
        universe_name: &str,
        is_field_universe: bool,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
        compute: impl FnOnce(&alfars_data::legacy::research::DailyStyleInput) -> Result<T, RiskError>,
    ) -> Result<T, LabError> {
        let definitions = load_universes_from_store(checkpoint_store)?;
        let universe = match definitions.get(universe_name) {
            Some(u) => u,
            None => {
                if is_field_universe {
                    return Err(LabError::Universe {
                        detail: format!(
                            "daily_styles requires A-share Tushare Barra fields (circ_mv, sw_l1, daily_basic) which are not defined on dynamic field universe {universe_name:?}; pass asset-agnostic styles=[...] directly to lab.opt.optimize(...)"
                        ),
                    });
                }
                return Err(LabError::Universe {
                    detail: format!("unknown universe {universe_name:?}"),
                });
            }
        };
        let history = declaration
            .history_sessions()
            .map_err(|e| LabError::Internal(e.to_string()))?;
        let input = env
            .env
            .daily_style_input(
                &env.pool,
                &VisibilityCtx::Research(ctx),
                universe,
                rebalance_at,
                history,
                declaration.verified_suspensions,
                max_task_allocation_bytes,
            )
            .map_err(|e| match e {
                alfars_data::DataError::ResourceLimit { detail } => {
                    LabError::ResourceLimit { detail }
                }
                other => LabError::Internal(other.to_string()),
            })?;
        compute(&input).map_err(|e| LabError::Internal(e.to_string()))
    }
}

impl TushareLegacyHooks for DefaultTushareLegacyHooks {
    fn pit_shenwan_industry_panel(
        &self,
        env: &LabDataEnv,
        cutoff: Timestamp,
        ctx: ResearchCtx,
        dates: &[TradingDate],
        symbols: &[String],
        spec: IndustrySpec,
    ) -> Result<PitIndustryPanelResult, LabError> {
        let level = match spec {
            IndustrySpec::SwL1 => ShenwanLevel::L1,
            IndustrySpec::SwL2 => ShenwanLevel::L2,
        };
        let lake = env.env.universe_lake_as_of(Some(cutoff)).map_err(|e| {
            LabError::Internal(format!(
                "postprocess universe lake for industry={spec:?}: {e} \
                     (hint: Shenwan industry neutralization requires a configured Tushare lake; \
                     on non-equity or Parquet/DataFrame labs, pass `industry=None, size=None` \
                     and optionally custom `neutralize=[...]`)"
            ))
        })?;
        let vis = VisibilityCtx::Research(ctx);
        let panel = lake
            .pit_shenwan_industry_panel(&vis, dates, symbols, level)
            .map_err(|e| LabError::Internal(format!("postprocess PIT Shenwan industry: {e}")))?;
        Ok(PitIndustryPanelResult {
            codes: panel.codes,
            n_labels: panel.labels.len(),
            source_digest: panel.source_digest,
        })
    }

    fn pit_shenwan_source_digest(
        &self,
        env: &LabDataEnv,
        cutoff: Timestamp,
        ctx: ResearchCtx,
        dates: &[TradingDate],
        spec: IndustrySpec,
    ) -> Result<String, LabError> {
        let level = match spec {
            IndustrySpec::SwL1 => ShenwanLevel::L1,
            IndustrySpec::SwL2 => ShenwanLevel::L2,
        };
        let vis = VisibilityCtx::Research(ctx);
        let lake = env
            .env
            .universe_lake_as_of(Some(cutoff))
            .map_err(|e| LabError::Internal(format!("postprocess universe lake: {e}")))?;
        lake.pit_shenwan_source_digest(&vis, dates, level)
            .map_err(|e| LabError::Internal(format!("postprocess PIT Shenwan industry: {e}")))
    }

    fn tushare_observation_snapshot(
        &self,
        tushare_root: &str,
        prereq_tables: &[&str],
    ) -> Result<BTreeMap<String, String>, LabError> {
        let state_path = Path::new(tushare_root).join("_fetch_state.json");
        let state = FetchState::load(&state_path).map_err(|e| {
            LabError::Internal(format!(
                "Tushare fetch state {} is unavailable: {e:#}",
                state_path.display()
            ))
        })?;
        let mut snapshot = BTreeMap::new();
        for &table in prereq_tables {
            let entry = state.tables.get(table).ok_or_else(|| {
                LabError::Internal(format!("Tushare prerequisite {table} has no fetch state"))
            })?;
            if entry.contains_key("pending_run") {
                return Err(LabError::Internal(format!(
                    "Tushare prerequisite {table} has a durable pending run; reads are blocked until it completes"
                )));
            }
            let observed = get_str(entry, "last_observed_at").ok_or_else(|| {
                LabError::Internal(format!(
                    "Tushare prerequisite {table} has no last_observed_at"
                ))
            })?;
            if observed.trim().is_empty() {
                return Err(LabError::Internal(format!(
                    "Tushare prerequisite {table} has empty last_observed_at"
                )));
            }
            snapshot.insert(table.to_string(), observed);
        }
        Ok(snapshot)
    }

    fn tushare_code_history_tag(
        &self,
        env: &LabDataEnv,
        cal_source: &str,
        cutoff: Timestamp,
    ) -> Result<(Option<String>, Option<String>), LabError> {
        let ch_snap = env
            .env
            .code_history_snapshot(cal_source, Some(cutoff))
            .map_err(|e| LabError::Internal(format!("factor cache code history: {e:?}")))?;
        let ch_digest = match ch_snap {
            Some(snap) => Some(hash_json_hex(&snap)?),
            None => None,
        };
        let ccc_sha = env
            .env
            .code_change_catalog(cal_source)
            .map(|c| c.content_sha256().to_string());
        Ok((ccc_sha, ch_digest))
    }

    fn resolve_tushare_tradable_states(
        &self,
        env: &mut LabDataEnv,
        raw_open: &MarketRolePanel,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        symbols: &[String],
        research_cutoff: Timestamp,
        outside_participation: Option<&[bool]>,
        open_values: &[f64],
        close_values: &[f64],
        state_budget: u64,
    ) -> Result<Vec<u8>, LabError> {
        let n_assets = instruments.len();
        let cells = dates
            .len()
            .checked_mul(n_assets)
            .ok_or_else(|| LabError::Internal("backtest D*N overflow".into()))?;
        let root = env
            .env
            .strict_tushare_root(&raw_open.version.calendar.source_name)
            .map_err(|e| LabError::Internal(format!("backtest source root: {e:?}")))?;
        let compact = alfars_data::legacy::execution::compact_cutoff(research_cutoff.micros())
            .map_err(|e| LabError::Internal(format!("backtest listing cutoff: {e:?}")))?;
        let (listing_dates, _) = daily_listing_dates(&root, &compact, state_budget, false)
            .map_err(|e| LabError::Internal(format!("backtest listing dates: {e:?}")))?;
        let list_delist_ymds: Vec<Option<(i64, Option<i64>)>> = symbols
            .iter()
            .map(|sym| listing_dates.get(sym).copied())
            .collect();
        let mut participation = vec![ParticipationState::InUniverse; cells];
        let outside_mask = outside_participation.filter(|mask| mask.len() == cells);
        for (t, d) in dates.iter().enumerate() {
            let ymd =
                date_to_ymd_i64(Date::try_from(*d).map_err(|_| {
                    LabError::Internal("backtest date out of civil Date range".into())
                })?);
            let row_off = t * n_assets;
            for (i, &ld_opt) in list_delist_ymds.iter().enumerate() {
                let idx = row_off + i;
                let listed_pre_delist_no_bar = ld_opt.is_some_and(|(listed, delist)| {
                    ymd >= listed && delist.is_none_or(|dl| ymd < dl)
                }) && !(open_values[idx].is_finite()
                    && open_values[idx] > 0.0)
                    && !(close_values[idx].is_finite() && close_values[idx] > 0.0);
                if ld_opt.is_some_and(|(listed, _)| ymd < listed)
                    || outside_mask.is_some_and(|mask| mask[idx])
                    || listed_pre_delist_no_bar
                {
                    participation[idx] = ParticipationState::OutsideParticipation;
                }
            }
        }
        let legacy_version = to_legacy_stable_panel_version(&raw_open.version)
            .map_err(|e| LabError::Internal(format!("backtest raw open lineage: {e:?}")))?;
        let versioned_open = VersionedPanelInput {
            core: raw_open.core.clone(),
            version: legacy_version,
        };
        let daily = env
            .env
            .daily_tradable_state(
                &versioned_open,
                &participation,
                StateBenchmark::Open,
                state_budget,
            )
            .map_err(|e| LabError::Internal(format!("backtest tradable state: {e:?}")))?;
        drop(participation);
        if daily.dates != dates || daily.instruments != instruments {
            return Err(LabError::Internal(
                "backtest state axes differ from request".into(),
            ));
        }
        let mut out = Vec::with_capacity(cells);
        for (idx, cell) in daily.cells.iter().enumerate() {
            let t = idx / n_assets;
            let i = idx % n_assets;
            out.push(match (cell.market, cell.participation) {
                (None, ParticipationState::OutsideParticipation) => {
                    let ymd = date_to_ymd_i64(Date::try_from(dates[t]).map_err(|_| {
                        LabError::Internal("backtest date out of civil Date range".into())
                    })?);
                    let listed_pre_delist = list_delist_ymds[i].is_some_and(|(listed, delist)| {
                        ymd >= listed && delist.is_none_or(|d| ymd < d)
                    });
                    let no_bar = !(open_values[idx].is_finite() && open_values[idx] > 0.0)
                        && !(close_values[idx].is_finite() && close_values[idx] > 0.0);
                    if listed_pre_delist && no_bar {
                        TradableState::Suspended as u8
                    } else {
                        TradableState::OutsideParticipation as u8
                    }
                }
                (Some(MarketTradableState::Normal), _) => TradableState::Normal as u8,
                (Some(MarketTradableState::Suspended), _) => TradableState::Suspended as u8,
                (Some(MarketTradableState::LimitUp), _) => TradableState::LimitUp as u8,
                (Some(MarketTradableState::LimitDown), _) => TradableState::LimitDown as u8,
                (Some(MarketTradableState::Delisted), _) => TradableState::Delisted as u8,
                (None, ParticipationState::InUniverse) => {
                    return Err(LabError::Internal(
                        "backtest state market/participation pair invalid".into(),
                    ));
                }
            });
        }
        Ok(out)
    }

    fn daily_style_exposures_many(
        &self,
        env: &mut LabDataEnv,
        checkpoint_store: &CheckpointStore,
        ctx: ResearchCtx,
        universe_name: &str,
        is_field_universe: bool,
        rebalance_at: &[Timestamp],
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<Vec<DailyStyleReport>, LabError> {
        let definitions = load_universes_from_store(checkpoint_store)?;
        let universe = match definitions.get(universe_name) {
            Some(u) => u,
            None => {
                if is_field_universe {
                    return Err(LabError::Universe {
                        detail: format!(
                            "daily_styles requires A-share Tushare Barra fields (circ_mv, sw_l1, daily_basic) which are not defined on dynamic field universe {universe_name:?}; pass asset-agnostic styles=[...] directly to lab.opt.optimize(...)"
                        ),
                    });
                }
                return Err(LabError::Universe {
                    detail: format!("unknown universe {universe_name:?}"),
                });
            }
        };
        let history_sessions = declaration
            .history_sessions()
            .map_err(|e| LabError::Internal(e.to_string()))?;
        let map_data_error = |e| match e {
            alfars_data::DataError::ResourceLimit { detail } => LabError::ResourceLimit { detail },
            other => LabError::Internal(other.to_string()),
        };
        let history = env
            .env
            .daily_style_history(
                &env.pool,
                &VisibilityCtx::Research(ctx),
                universe,
                rebalance_at,
                history_sessions,
                declaration.verified_suspensions,
                max_task_allocation_bytes,
            )
            .map_err(map_data_error)?;
        let grant = max_task_allocation_bytes
            .checked_sub(history.retained_budget())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "style history retained owners exceed cap".into(),
            })?;
        let mut reports = Vec::with_capacity(rebalance_at.len());
        for row in 0..rebalance_at.len() {
            let input = history.observations(row, grant).map_err(map_data_error)?;
            reports.push(
                daily_styles_from_observations(&input, declaration, grant)
                    .map_err(|e| LabError::Internal(e.to_string()))?,
            );
        }
        Ok(reports)
    }

    fn daily_style_exposures(
        &self,
        env: &mut LabDataEnv,
        checkpoint_store: &CheckpointStore,
        ctx: ResearchCtx,
        universe_name: &str,
        is_field_universe: bool,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleReport, LabError> {
        if load_universes_from_store(checkpoint_store)?
            .get(universe_name)
            .is_some_and(|universe| universe.base == "free_cap_top(4000)")
        {
            return self
                .daily_style_exposures_many(
                    env,
                    checkpoint_store,
                    ctx,
                    universe_name,
                    is_field_universe,
                    &[rebalance_at],
                    declaration,
                    max_task_allocation_bytes,
                )?
                .pop()
                .ok_or_else(|| LabError::Internal("empty daily style result".into()));
        }
        Self::with_daily_style_input(
            env,
            checkpoint_store,
            ctx,
            universe_name,
            is_field_universe,
            rebalance_at,
            declaration,
            max_task_allocation_bytes,
            |input| daily_styles(input, declaration, max_task_allocation_bytes),
        )
    }

    fn pure_style_portfolios(
        &self,
        env: &mut LabDataEnv,
        checkpoint_store: &CheckpointStore,
        ctx: ResearchCtx,
        universe_name: &str,
        is_field_universe: bool,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<PureStylePortfolioReport, LabError> {
        Self::with_daily_style_input(
            env,
            checkpoint_store,
            ctx,
            universe_name,
            is_field_universe,
            rebalance_at,
            declaration,
            max_task_allocation_bytes,
            |input| pure_style_portfolios(input, declaration, max_task_allocation_bytes),
        )
    }

    fn universe_members(
        &self,
        env: Option<&LabDataEnv>,
        checkpoint_store: &CheckpointStore,
        ctx: Option<ResearchCtx>,
        name: &str,
        day: Date,
    ) -> Result<Vec<String>, LabError> {
        let defs = load_universes_from_store(checkpoint_store)?;
        let def = defs.get(name).ok_or_else(|| LabError::Universe {
            detail: format!(
                "universe {name:?} not defined (known: {:?})",
                defs.keys().collect::<Vec<_>>()
            ),
        })?;
        let ctx = ctx.ok_or_else(|| LabError::Lookahead {
            detail: "set_cutoff required before universe membership queries".into(),
        })?;
        let td = TradingDate::from_days(day.0 as u64);
        if !ctx.cutoff().admits_research_date(td) {
            return Err(LabError::Lookahead {
                detail: format!(
                    "membership day {} is beyond the research cutoff (fail-closed, no clamp)",
                    day.0
                ),
            });
        }
        let as_of = Some(research_panel_query(ctx)?.0);
        let lake = configured_universe_lake_from_env(env, as_of)?;
        let selection = lake.resolve_selection(def).map_err(universe_err)?;
        let lake = if selection.resolved_base() == "free_cap_top(4000)"
            && !selection.sorted_excludes().is_empty()
            && selection
                .sorted_excludes()
                .iter()
                .all(|e| e.starts_with("listed_lt:"))
        {
            lake.with_listing_cutoff(research_panel_query(ctx)?.0, 512 * 1024 * 1024)
                .map_err(universe_err)?
        } else {
            lake
        };
        lake.members(&def.base, &def.excludes, day)
            .map_err(universe_err)
    }

    fn resolve_pit_universe_mask(
        &self,
        env: &mut LabDataEnv,
        checkpoint_store: &CheckpointStore,
        cutoff: Option<Timestamp>,
        name: &str,
        window_start: Date,
        window_end: Date,
        days: &[Date],
        max_threads: Option<usize>,
        cached: Option<&CachedParticipationMask>,
    ) -> Result<
        (
            serde_json::Value,
            serde_json::Value,
            Option<CachedParticipationMask>,
        ),
        LabError,
    > {
        let defs = load_universes_from_store(checkpoint_store)?;
        let def = defs.get(name).ok_or_else(|| LabError::Universe {
            detail: format!("universe {name:?} is not defined (lab.universe.define first; cr-066)"),
        })?;
        let as_of = cutoff.map(|c| {
            let ctx = ResearchCtx::new(alfars_core::time::ResearchCutoff::at(c), 0);
            research_panel_query(ctx)
        });
        let as_of_ts = match as_of {
            Some(Ok((ts, _))) => Some(ts),
            Some(Err(e)) => return Err(e),
            None => None,
        };
        let lake = configured_universe_lake_from_env(Some(env), as_of_ts)?;
        let selection = lake.resolve_selection(def).map_err(universe_err)?;
        if let Some(hit) = cached.filter(|c| {
            c.universe_name == name
                && c.resolved_base == selection.resolved_base()
                && c.sorted_excludes == selection.sorted_excludes()
                && c.window_start == window_start
                && c.window_end == window_end
                && c.cutoff == cutoff
        }) {
            for symbol in &hit.axis {
                let id = alfars_data::storage::sources::stable_instrument_id(symbol);
                env.env
                    .symbol_ids
                    .entry(id.as_u64())
                    .or_insert_with(|| symbol.clone());
            }
            return Ok((hit.mask.clone(), hit.selection.clone(), None));
        }
        let mask_rows = lake
            .participation_bounded(
                selection.resolved_base(),
                selection.sorted_excludes(),
                days,
                max_threads,
            )
            .map_err(universe_err)?;
        let fingerprint = UniverseLake::participation_fingerprint(
            selection.resolved_base(),
            selection.sorted_excludes(),
            &mask_rows,
        );
        let mut union = BTreeSet::new();
        for (_, members) in &mask_rows {
            union.extend(members.iter().cloned());
        }
        for symbol in &union {
            let id = alfars_data::storage::sources::stable_instrument_id(symbol);
            env.env
                .symbol_ids
                .entry(id.as_u64())
                .or_insert_with(|| symbol.clone());
        }
        let axis: Vec<String> = union.into_iter().collect();
        let member_bits: Vec<String> = mask_rows
            .iter()
            .map(|(_, members)| {
                axis.iter()
                    .map(|s| if members.contains(s) { '1' } else { '0' })
                    .collect()
            })
            .collect();
        let mask_days: Vec<String> = mask_rows.iter().map(|(day, _)| format_ymd(*day)).collect();
        let est_bytes = (axis.iter().map(|s| s.len() + 24).sum::<usize>()
            + member_bits.iter().map(|s| s.len() + 24).sum::<usize>()
            + mask_days.iter().map(|s| s.len() + 24).sum::<usize>()
            + fingerprint.len()) as u64;
        let mask = serde_json::json!({
            "fingerprint": fingerprint,
            "days": mask_days,
            "axis": axis,
            "members": member_bits,
        });
        let selection_json = serde_json::json!({
            "resolved_base": selection.resolved_base(),
            "sorted_excludes": selection.sorted_excludes(),
            "semantics": "published-membership-minus-named-excludes",
        });
        let new_cache = CachedParticipationMask {
            universe_name: name.to_string(),
            resolved_base: selection.resolved_base().to_string(),
            sorted_excludes: selection.sorted_excludes().to_vec(),
            window_start,
            window_end,
            cutoff,
            mask: mask.clone(),
            selection: selection_json.clone(),
            axis,
            bytes: est_bytes,
        };
        Ok((mask, selection_json, Some(new_cache)))
    }
}

pub(crate) fn install_default_tushare_hooks(lab: &mut AlfarsLab) {
    lab.install_tushare_hooks(Arc::new(DefaultTushareLegacyHooks));
}

/// Extension trait for binding Tushare-configured data environments onto
/// `AlfarsLab` with legacy Tushare hooks installed.
pub trait LegacyLabDataExt {
    /// Bind a config-assembled `AssembledDataEnv` and install the legacy Tushare
    /// hooks (Shenwan PIT industry, Barra daily styles, fetch-state fencing, and
    /// PIT universe masks).
    fn bind_tushare_data_env(&mut self, data_env: AssembledDataEnv);
}

impl LegacyLabDataExt for AlfarsLab {
    fn bind_tushare_data_env(&mut self, data_env: AssembledDataEnv) {
        self.bind_data_env(data_env);
        install_default_tushare_hooks(self);
    }
}
