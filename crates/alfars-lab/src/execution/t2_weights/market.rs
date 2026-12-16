//! Market panel loading, backward adjustment, source fingerprinting, binary
//! market cache orchestration, and tradability state decoding.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use alfars_core::time::{
    Date, DateRange, Frequency, ResearchCtx, ResearchCutoff, Timestamp, TradingDate,
};
use alfars_data::PanelPriceBasis;
use alfars_data::storage::sources::tushare::source::TushareProduct;
use alfars_executor::{
    LimitRule, NavSlippageModel, PanelExecutionPriceKind, PanelTradabilityInput, TradableState,
    bar_availability_states, decode_tradable_state_u8, evaluate_panel_tradability,
    resolve_limit_rule_for_schedule,
};
use alfars_strat::StratError;

use super::types::{
    ExplicitExecution, ExplicitWeightsRequest, MARKET_SCHEMA, MarketPanelRequest,
    MarketPanelResult, check_lookahead, hash_json, hex, read_market_binary, write_market_binary,
};
use crate::Sha256Hasher as Sha256;
use crate::data::data_env::{LabDataEnv, date_to_ymd_i64, materialize_dataset_columns_on_demand};
use crate::data::panel_lineage::factor_market_role;
use crate::error::LabError;
use crate::execution::reports::{ContractMultiplierSpec, resolve_contract_multipliers};
use crate::factors::matrix::eval_lagged_expr_aligned;
use crate::session::{AlfarsLab, CachedMarket, SessionCachedMarket};

/// Apply exact `FirstValid` backward adjustment (`raw * adj_factor / first_valid_adj`)
/// for OHLC fields that `Panel::BackwardAdjusted` does not directly emit.
pub(super) fn apply_first_valid_backward_adj(
    raw: &[f64],
    adj_factor: &[f64],
    n_dates: usize,
    n_assets: usize,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_dates * n_assets];
    for i in 0..n_assets {
        let anchor = (0..n_dates)
            .map(|t| adj_factor[t * n_assets + i])
            .find(|v| v.is_finite() && *v > 0.0);
        let Some(anchor) = anchor else {
            continue;
        };
        for t in 0..n_dates {
            let idx = t * n_assets + i;
            let p = raw[idx];
            let f = adj_factor[idx];
            if p.is_finite() && f.is_finite() && f > 0.0 {
                out[idx] = p * (f / anchor);
            }
        }
    }
    out
}

pub(super) const MARKET_FIXED_SLACK_BYTES: u64 = 64 * 1024 * 1024;

pub(super) fn checked_remaining_budget(
    cap: u64,
    already_live: u64,
    stage: &str,
) -> Result<u64, LabError> {
    cap.checked_sub(already_live)
        .filter(|remaining| *remaining > 0)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: format!(
                "{stage}: already-live bytes ({already_live}) exceed max_task_allocation_bytes ({cap})"
            ),
        })
}

pub(crate) fn resolve_market_dataset(
    env: &alfars_data::AssembledDataEnv,
) -> Result<String, LabError> {
    env.market_input("CN", Frequency::D1)
        .map(|b| b.dataset().to_string())
        .or_else(|_| {
            env.routes.get("1d").cloned().ok_or_else(|| {
                LabError::Internal(
                    "backtest requires a 1d dataset binding ([[data.market_inputs]] or [data.routes] \"1d\")"
                        .into(),
                )
            })
        })
}

fn fingerprint_single_file(path: &Path, hasher: &mut Sha256) {
    use std::io::{Read, Seek, SeekFrom};
    use std::time::UNIX_EPOCH;

    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    hasher.update(canonical.to_string_lossy().as_bytes());
    hasher.update([0u8]);
    let Ok(meta) = fs::metadata(&canonical) else {
        hasher.update(b"missing");
        return;
    };
    let len = meta.len();
    hasher.update(len.to_le_bytes());
    let mtime_ns: u128 = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    hasher.update(mtime_ns.to_le_bytes());
    const FULL_HASH_LIMIT: u64 = 4 * 1024 * 1024;
    const EDGE_SAMPLE_BYTES: usize = 64 * 1024;
    if let Ok(mut f) = fs::File::open(&canonical) {
        if len <= FULL_HASH_LIMIT {
            let mut buf = Vec::with_capacity(len as usize);
            if f.read_to_end(&mut buf).is_ok() {
                hasher.update(Sha256::digest(&buf));
            }
        } else {
            let mut head = vec![0u8; EDGE_SAMPLE_BYTES];
            if f.read_exact(&mut head).is_ok() {
                hasher.update(Sha256::digest(&head));
            }
            if f.seek(SeekFrom::End(-(EDGE_SAMPLE_BYTES as i64))).is_ok() {
                let mut tail = vec![0u8; EDGE_SAMPLE_BYTES];
                if f.read_exact(&mut tail).is_ok() {
                    hasher.update(Sha256::digest(&tail));
                }
            }
        }
    }
}

fn collect_parquet_files_sorted(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for child in children {
        if child.is_dir() {
            collect_parquet_files_sorted(&child, out);
        } else if child.extension().and_then(|e| e.to_str()) == Some("parquet") {
            out.push(child);
        }
    }
}

fn fingerprint_source_root(root_str: &str, hasher: &mut Sha256) {
    use std::time::UNIX_EPOCH;

    let path = Path::new(root_str);
    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    hasher.update(canonical.to_string_lossy().as_bytes());
    hasher.update([0u8]);
    let Ok(meta) = fs::metadata(&canonical) else {
        hasher.update(b"missing_root");
        return;
    };
    if meta.is_file() {
        hasher.update(b"file");
        fingerprint_single_file(&canonical, hasher);
        return;
    }
    hasher.update(b"dir");
    // Tushare lake root: fingerprint `_fetch_state.json` + hive top-level metadata
    // to stay O(1) on large lakes while catching every sync/update.
    let fetch_state = canonical.join("_fetch_state.json");
    if fetch_state.is_file() {
        hasher.update(b"tushare_lake");
        fingerprint_single_file(&fetch_state, hasher);
        for sub in [
            "hive/daily",
            "hive/adj_factor",
            "hive/stk_limit",
            "hive/suspend_d",
        ] {
            let sub_path = canonical.join(sub);
            if let Ok(m) = fs::metadata(&sub_path) {
                let ns: u128 = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                hasher.update(sub.as_bytes());
                hasher.update(ns.to_le_bytes());
            }
        }
        for cal_rel in ["hive/trade_cal/trade_cal.parquet", "trade_cal.parquet"] {
            let cal_file = canonical.join(cal_rel);
            if cal_file.is_file() {
                hasher.update(cal_rel.as_bytes());
                fingerprint_single_file(&cal_file, hasher);
            }
        }
        return;
    }
    // Generic Parquet directory (Hive / date-leaf): fingerprint every parquet file's
    // relative path, byte length, and mtime (plus full content digest when small).
    let mut files = Vec::new();
    collect_parquet_files_sorted(&canonical, &mut files);
    hasher.update((files.len() as u64).to_le_bytes());
    let small_dir = files.len() <= 32;
    for f in &files {
        if let Ok(rel) = f.strip_prefix(&canonical) {
            hasher.update(rel.to_string_lossy().as_bytes());
            hasher.update([0u8]);
        }
        if small_dir {
            fingerprint_single_file(f, hasher);
        } else if let Ok(m) = fs::metadata(f) {
            hasher.update(m.len().to_le_bytes());
            let ns: u128 = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            hasher.update(ns.to_le_bytes());
        }
    }
}

pub(super) fn compute_market_source_fingerprint(lab: &AlfarsLab, market_dataset: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"market-source-fp-v1:");
    hasher.update(market_dataset.as_bytes());
    hasher.update([0u8]);
    let Some(env) = lab.data_env() else {
        hasher.update(b"no_env");
        return hex(hasher.finalize());
    };
    if let Some(src_name) = env.env.dataset_sources.get(market_dataset) {
        hasher.update(b"src:");
        hasher.update(src_name.as_bytes());
        hasher.update([0u8]);
        if let Some(root) = env.env.source_roots.get(src_name) {
            fingerprint_source_root(root, &mut hasher);
        }
        if let Some(Some(layout)) = env.env.source_layouts.get(src_name) {
            hasher.update(b"layout:");
            hasher.update(layout.as_bytes());
            hasher.update([0u8]);
        }
        if let Some(derive) = env.env.source_derive.get(src_name) {
            hasher.update(b"derive:");
            for d in derive {
                hasher.update(d.as_bytes());
                hasher.update([0u8]);
            }
        }
    }
    if let Ok(handle) = env.env.registry.resolve(market_dataset)
        && let Ok(meta) = env.env.registry.panel_metadata(&handle)
    {
        hasher.update(b"fields:");
        let mut names: Vec<&str> = meta
            .contract
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        names.sort_unstable();
        for name in names {
            hasher.update(name.as_bytes());
            hasher.update([0u8]);
        }
    }
    if let Some(cal) = env.env.bound_calendar.as_ref() {
        let cal_src = cal.lineage().source();
        hasher.update(b"cal:");
        hasher.update(cal_src.as_bytes());
        hasher.update([0u8]);
        hasher.update(b"cal_fp:");
        hasher.update(cal.lineage().content_fingerprint().as_bytes());
        hasher.update([0u8]);
        if let Some(cal_root) = env.env.source_roots.get(cal_src) {
            fingerprint_source_root(cal_root, &mut hasher);
        } else if let Some(origin) = lab.data_spec_origin()
            && let Some(ref cal_ts) = origin.spec.calendar
            && let Some(files) = cal_ts.source.as_files()
        {
            hasher.update(b"cal_files:");
            hasher.update((files.len() as u64).to_le_bytes());
            for f in files {
                fingerprint_single_file(f, &mut hasher);
            }
        }
    }
    hex(hasher.finalize())
}

pub(crate) fn load_optional_adv_plane(
    lab: &mut AlfarsLab,
    req: &ExplicitWeightsRequest,
) -> Result<Option<Vec<f64>>, LabError> {
    if !matches!(req.slippage_model, NavSlippageModel::SqrtImpact { .. }) {
        return Ok(None);
    }
    let (market_dataset, dataset_fields) = {
        let env = lab
            .data_env_mut()
            .ok_or_else(|| LabError::Internal("adv loading requires configured Data".into()))?;
        let market_dataset = resolve_market_dataset(&env.env)?;
        let dataset_fields: BTreeSet<String> = env
            .env
            .registry
            .resolve(&market_dataset)
            .ok()
            .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
            .map(|meta| {
                meta.contract
                    .fields
                    .iter()
                    .map(|f| f.name.as_str().to_string())
                    .collect()
            })
            .unwrap_or_default();
        (market_dataset, dataset_fields)
    };
    let field_name = if let Some(ref f) = req.adv_field {
        f.clone()
    } else if dataset_fields.contains("cb_adv20_wan") {
        "cb_adv20_wan".to_string()
    } else if dataset_fields.contains("amount") {
        "amount".to_string()
    } else {
        return Ok(None);
    };
    if !dataset_fields.contains(&field_name) {
        // Support Expr DSL strings (e.g. `adv_field="ts_mean(amount, 20)"`),
        // strictly t-1 lagged and cutoff-guarded, matching `BookSpec(adv=...)`.
        let lagged = eval_lagged_expr_aligned(
            lab,
            &req.dates,
            &req.instruments,
            &field_name,
            req.max_task_allocation_bytes,
            req.max_threads,
        )
        .map_err(|e| {
            LabError::Internal(format!(
                "adv_field {field_name:?} not found in dataset {market_dataset:?} and failed Expr evaluation: {e}"
            ))
        })?;
        return Ok(Some(lagged));
    }
    let env = lab
        .data_env_mut()
        .ok_or_else(|| LabError::Internal("adv loading requires configured Data".into()))?;
    let first_civil = Date::try_from(req.dates[0])
        .map_err(|_| LabError::Internal("adv start date out of civil Date range".into()))?;
    let last_civil = Date::try_from(req.dates[req.dates.len() - 1])
        .map_err(|_| LabError::Internal("adv end date out of civil Date range".into()))?;
    let window = DateRange::new(first_civil, last_civil)
        .ok_or_else(|| LabError::Internal("adv window invalid".into()))?;
    materialize_dataset_columns_on_demand(
        env,
        &market_dataset,
        window,
        std::slice::from_ref(&field_name),
        None,
        Some(req.max_task_allocation_bytes),
        req.max_threads,
    )?;
    let calendar = env
        .env
        .bound_calendar()
        .map_err(|e| LabError::Internal(format!("adv calendar: {e:?}")))?
        .clone();
    let ctx = ResearchCtx::new(ResearchCutoff::at(req.research_cutoff), 0);
    let panel = factor_market_role(
        env,
        &calendar,
        ctx,
        &req.dates,
        &req.instruments,
        &field_name,
        PanelPriceBasis::Raw,
        None,
        "explicit-weights-adv.v1",
        req.max_task_allocation_bytes,
    )?;
    let raw = panel
        .core
        .channel_values(0)
        .map_err(|e| LabError::Internal(format!("adv channel: {e:?}")))?;
    // Strictly lag ADV by 1 session (`adv[t]` uses `raw[t-1]`, row 0 = NaN -> adv_floor)
    let n_dates = req.dates.len();
    let n_assets = req.instruments.len();
    let mut lagged = vec![f64::NAN; n_dates * n_assets];
    for t in 1..n_dates {
        let src = (t - 1) * n_assets;
        let dst = t * n_assets;
        lagged[dst..dst + n_assets].copy_from_slice(&raw[src..src + n_assets]);
    }
    Ok(Some(lagged))
}

fn build_market(
    lab: &mut AlfarsLab,
    req: &ExplicitWeightsRequest,
    cache_key: &str,
    caller_live_bytes: u64,
) -> Result<CachedMarket, LabError> {
    let cap = req.max_task_allocation_bytes;
    let cells = req
        .dates
        .len()
        .checked_mul(req.instruments.len())
        .ok_or_else(|| LabError::Internal("backtest D*N overflow".into()))?;
    let plane_bytes = (cells as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "backtest market plane accounting overflow".into(),
        })?;
    let tushare_hooks = lab.tushare_hooks();
    let env: &mut LabDataEnv = lab
        .data_env_mut()
        .ok_or_else(|| LabError::Internal("backtest requires AlfarsLab.from_config".into()))?;
    for (instrument, symbol) in req.instruments.iter().zip(&req.symbols) {
        env.env
            .symbol_ids
            .entry(instrument.as_u64())
            .or_insert_with(|| symbol.clone());
    }
    let first = Date::try_from(req.dates[0])
        .map_err(|_| LabError::Internal("backtest start date out of civil Date range".into()))?;
    let last = Date::try_from(req.dates[req.dates.len() - 1])
        .map_err(|_| LabError::Internal("backtest end date out of civil Date range".into()))?;
    let window = DateRange::new(first, last)
        .ok_or_else(|| LabError::Internal("backtest window invalid".into()))?;
    let market_dataset = resolve_market_dataset(&env.env)?;
    let is_fund = env.env.tushare_dataset_product(&market_dataset) == Some(TushareProduct::Fund);
    let dataset_fields: BTreeSet<String> = env
        .env
        .registry
        .resolve(&market_dataset)
        .ok()
        .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
        .map(|meta| {
            meta.contract
                .fields
                .iter()
                .map(|f| f.name.as_str().to_string())
                .collect()
        })
        .unwrap_or_default();
    let has_adj_factor = dataset_fields.contains("adj_factor");
    let has_vwap = dataset_fields.contains("vwap");
    let has_open = dataset_fields.contains("open");
    let has_volume = dataset_fields.contains("volume");
    let has_amount = dataset_fields.contains("amount");
    let has_up_limit = dataset_fields.contains("up_limit");
    let has_down_limit = dataset_fields.contains("down_limit");
    let has_is_suspended = dataset_fields.contains("is_suspended");
    let has_tradable_col = dataset_fields.contains("tradable");
    let has_high = dataset_fields.contains("high");
    let has_low = dataset_fields.contains("low");
    let has_prev_close = dataset_fields.contains("prev_close");
    let has_pre_close = dataset_fields.contains("pre_close");
    let eff_limit_rule = resolve_limit_rule_for_schedule(req.limit_rule, req.fee_schedule);
    let need_pit_limit_fallback =
        matches!(eff_limit_rule, LimitRule::CnCbPit | LimitRule::CnAsharePit)
            && !has_up_limit
            && !has_down_limit;

    if req.execution == ExplicitExecution::Open && !has_open {
        return Err(LabError::Internal(format!(
            "backtest execution='open' requires 'open' field in dataset {market_dataset:?}"
        )));
    }
    if req.execution == ExplicitExecution::Vwap && !has_vwap && !(has_amount && has_volume) {
        return Err(LabError::Internal(format!(
            "backtest execution='vwap' requires 'vwap' (or 'amount' and 'volume') in dataset {market_dataset:?}"
        )));
    }

    let calendar = env
        .env
        .bound_calendar()
        .map_err(|e| LabError::Internal(format!("backtest calendar: {e:?}")))?
        .clone();
    let is_tushare_stock = env.env.tushare_dataset_product(&market_dataset)
        == Some(TushareProduct::Stock)
        && env
            .env
            .tushare_roots
            .contains_key(calendar.lineage().source());
    let use_panel_tradable = !req.ignore_tradability && !is_fund && !is_tushare_stock;

    // Projected, chunked, parallel materialization bounded by `cap - caller_live`:
    // skips columns already resident in the session Pool (e.g. `close` and
    // `adj_factor` loaded by `lab.factor.eval`) and skips `daily_basic` completely.
    let sync_cap = checked_remaining_budget(
        cap,
        caller_live_bytes.saturating_add(MARKET_FIXED_SLACK_BYTES),
        "build_market sync",
    )?;
    let mut market_cols: Vec<String> = vec!["close".to_string()];
    if has_vwap {
        market_cols.push("vwap".to_string());
    } else if has_amount && has_volume {
        market_cols.push("amount".to_string());
        market_cols.push("volume".to_string());
    }
    if has_open {
        market_cols.push("open".to_string());
    }
    if has_adj_factor {
        market_cols.push("adj_factor".to_string());
    }
    if use_panel_tradable {
        for opt_col in [
            "volume",
            "up_limit",
            "down_limit",
            "is_suspended",
            "tradable",
        ] {
            if dataset_fields.contains(opt_col) && !market_cols.iter().any(|c| c == opt_col) {
                market_cols.push(opt_col.to_string());
            }
        }
        if need_pit_limit_fallback {
            for opt_col in ["high", "low", "prev_close", "pre_close"] {
                if dataset_fields.contains(opt_col) && !market_cols.iter().any(|c| c == opt_col) {
                    market_cols.push(opt_col.to_string());
                }
            }
        }
    }
    materialize_dataset_columns_on_demand(
        env,
        &market_dataset,
        window,
        &market_cols,
        None,
        Some(sync_cap),
        req.max_threads,
    )?;
    let ctx = ResearchCtx::new(ResearchCutoff::at(req.research_cutoff), 0);
    let price_basis = || {
        if has_adj_factor {
            PanelPriceBasis::BackwardAdjusted {
                anchor: alfars_data::AdjustmentAnchor::FirstValid,
            }
        } else {
            PanelPriceBasis::Raw
        }
    };
    let base_live: u64 = env
        .pool
        .retained_data_bytes()
        .saturating_add(caller_live_bytes)
        .saturating_add(MARKET_FIXED_SLACK_BYTES);

    // Extract each f64 plane and immediately drop its VersionedPanelInput so we
    // never hold 4 full Panel objects + their missing-reason planes simultaneously.
    let close_values = {
        let budget = checked_remaining_budget(cap, base_live, "build_market close")?;
        let close = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "close",
            price_basis(),
            None,
            "explicit-weights-close.v1",
            budget,
        )?;
        close
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest close channel: {e:?}")))?
            .to_vec()
    };
    let need_raw_adj = has_adj_factor && (has_open || (!has_vwap && has_amount && has_volume));
    let raw_adj_values = if need_raw_adj {
        let budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes),
            "build_market adj_factor",
        )?;
        let raw_adj = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "adj_factor",
            PanelPriceBasis::Raw,
            None,
            "explicit-weights-adj.v1",
            budget,
        )?;
        Some(
            raw_adj
                .core
                .channel_values(0)
                .map_err(|e| LabError::Internal(format!("backtest adj_factor channel: {e:?}")))?
                .to_vec(),
        )
    } else {
        None
    };
    let vwap_values = if has_vwap {
        let budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes.saturating_mul(2)),
            "build_market vwap",
        )?;
        let vwap = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "vwap",
            price_basis(),
            None,
            "explicit-weights-vwap.v1",
            budget,
        )?;
        vwap.core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest vwap channel: {e:?}")))?
            .to_vec()
    } else if has_amount && has_volume {
        let budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes.saturating_mul(2)),
            "build_market vwap_derive",
        )?;
        let amt = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "amount",
            PanelPriceBasis::Raw,
            None,
            "explicit-weights-amount.v1",
            budget,
        )?;
        let vol = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "volume",
            PanelPriceBasis::Raw,
            None,
            "explicit-weights-volume.v1",
            budget,
        )?;
        let amt_v = amt
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest amount channel: {e:?}")))?;
        let vol_v = vol
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest volume channel: {e:?}")))?;
        let raw_vwap: Vec<f64> = amt_v
            .iter()
            .zip(vol_v.iter())
            .map(|(&a, &v)| {
                if a.is_finite() && a > 0.0 && v.is_finite() && v > 0.0 {
                    a / v
                } else {
                    f64::NAN
                }
            })
            .collect();
        if let Some(adj) = raw_adj_values.as_deref() {
            apply_first_valid_backward_adj(&raw_vwap, adj, req.dates.len(), req.instruments.len())
        } else {
            raw_vwap
        }
    } else {
        vec![f64::NAN; cells]
    };
    let raw_open = if has_open {
        let budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes.saturating_mul(3)),
            "build_market open",
        )?;
        Some(factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "open",
            PanelPriceBasis::Raw,
            None,
            "explicit-weights-open.v1",
            budget,
        )?)
    } else {
        None
    };
    let open_values = if let Some(ref ro) = raw_open {
        let raw_open_values = ro
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest open channel: {e:?}")))?;
        if let Some(adj) = raw_adj_values.as_deref() {
            apply_first_valid_backward_adj(
                raw_open_values,
                adj,
                req.dates.len(),
                req.instruments.len(),
            )
        } else {
            raw_open_values.to_vec()
        }
    } else {
        vec![f64::NAN; cells]
    };
    drop(raw_adj_values);

    let states = if req.ignore_tradability || is_fund {
        drop(raw_open);
        // Fund/ETF sources do not live in A-share stock_basic/stk_limit; bar
        // availability guards against trading missing/suspended sessions.
        let exec_ref = match req.execution {
            ExplicitExecution::Open => &open_values,
            ExplicitExecution::Close => &close_values,
            ExplicitExecution::Vwap => &vwap_values,
        };
        bar_availability_states(&close_values, exec_ref)
            .into_iter()
            .map(|s| s as u8)
            .collect()
    } else if use_panel_tradable {
        // Non-Tushare / Parquet / CB panel-derived tradability (AF-012):
        // strictly row-local on execution day `t`, no Tushare root required.
        let exec_ref = match req.execution {
            ExplicitExecution::Open => &open_values,
            ExplicitExecution::Close => &close_values,
            ExplicitExecution::Vwap => &vwap_values,
        };
        let load_opt_raw = |env: &mut LabDataEnv, field: &str| -> Result<Vec<f64>, LabError> {
            let budget = checked_remaining_budget(
                cap,
                base_live.saturating_add(plane_bytes.saturating_mul(4)),
                "build_market panel_tradable",
            )?;
            let role = factor_market_role(
                env,
                &calendar,
                ctx,
                &req.dates,
                &req.instruments,
                field,
                PanelPriceBasis::Raw,
                None,
                "explicit-weights-tradable.v1",
                budget,
            )?;
            Ok(role
                .core
                .channel_values(0)
                .map_err(|e| LabError::Internal(format!("backtest {field} channel: {e:?}")))?
                .to_vec())
        };
        let vol_col = if has_volume {
            Some(load_opt_raw(env, "volume")?)
        } else {
            None
        };
        let susp_col = if has_is_suspended {
            Some(load_opt_raw(env, "is_suspended")?)
        } else {
            None
        };
        let trad_col = if has_tradable_col {
            Some(load_opt_raw(env, "tradable")?)
        } else {
            None
        };
        let up_col = if eff_limit_rule != LimitRule::None && has_up_limit {
            Some(load_opt_raw(env, "up_limit")?)
        } else {
            None
        };
        let dn_col = if eff_limit_rule != LimitRule::None && has_down_limit {
            Some(load_opt_raw(env, "down_limit")?)
        } else {
            None
        };
        let raw_exec_for_limit = if up_col.is_some()
            || dn_col.is_some()
            || (need_pit_limit_fallback && req.execution != ExplicitExecution::Vwap)
        {
            let raw_field = match req.execution {
                ExplicitExecution::Open if has_open => Some("open"),
                ExplicitExecution::Vwap if has_vwap => Some("vwap"),
                _ => Some("close"),
            };
            match (raw_field, raw_open.as_ref()) {
                (Some("open"), Some(open_panel)) => Some(
                    open_panel
                        .core
                        .channel_values(0)
                        .map_err(|e| LabError::Internal(format!("backtest open channel: {e:?}")))?
                        .to_vec(),
                ),
                (Some(f), _) => Some(load_opt_raw(env, f)?),
                (None, _) => None,
            }
        } else {
            None
        };
        let (pit_prev_close, pit_high, pit_low) = if need_pit_limit_fallback {
            let pc = if has_prev_close {
                Some(load_opt_raw(env, "prev_close")?)
            } else if has_pre_close {
                Some(load_opt_raw(env, "pre_close")?)
            } else {
                let raw_c = load_opt_raw(env, "close")?;
                let n_d = req.dates.len();
                let n_a = req.instruments.len();
                let mut lagged_c = vec![f64::NAN; cells];
                for t in 1..n_d {
                    let src = (t - 1) * n_a;
                    let dst = t * n_a;
                    lagged_c[dst..dst + n_a].copy_from_slice(&raw_c[src..src + n_a]);
                }
                Some(lagged_c)
            };
            let hi = if has_high {
                Some(load_opt_raw(env, "high")?)
            } else {
                None
            };
            let lo = if has_low {
                Some(load_opt_raw(env, "low")?)
            } else {
                None
            };
            (pc, hi, lo)
        } else {
            (None, None, None)
        };
        drop(raw_open);
        let date_ymds: Vec<i64> = req
            .dates
            .iter()
            .map(|d| {
                Date::try_from(*d)
                    .map(date_to_ymd_i64)
                    .map_err(|_| LabError::Internal("backtest date out of civil Date range".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let execution_kind = match req.execution {
            ExplicitExecution::Open => PanelExecutionPriceKind::Open,
            ExplicitExecution::Close => PanelExecutionPriceKind::Close,
            ExplicitExecution::Vwap => PanelExecutionPriceKind::Vwap,
        };
        let evaluated = evaluate_panel_tradability(&PanelTradabilityInput {
            n_dates: req.dates.len(),
            n_assets: req.instruments.len(),
            date_ymds: &date_ymds,
            symbols: &req.symbols,
            close: Some(&close_values),
            exec_price: exec_ref,
            raw_exec_price: raw_exec_for_limit.as_deref(),
            volume: vol_col.as_deref(),
            is_suspended: susp_col.as_deref(),
            tradable_flag: trad_col.as_deref(),
            up_limit: up_col.as_deref(),
            down_limit: dn_col.as_deref(),
            prev_close: pit_prev_close.as_deref(),
            high: pit_high.as_deref(),
            low: pit_low.as_deref(),
            execution_kind,
            effective_limit_rule: eff_limit_rule,
            vwap_fallback_to_exec: false,
        })
        .ok_or_else(|| LabError::Internal("backtest panel tradability shape mismatch".into()))?;
        evaluated.into_iter().map(|s| s as u8).collect()
    } else {
        let raw_open = raw_open.ok_or_else(|| {
            LabError::Internal("Tushare tradable state requires 'open' channel".into())
        })?;
        let state_budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes.saturating_mul(4)),
            "build_market tradable_state",
        )?;
        let hooks = tushare_hooks.as_ref().ok_or_else(|| {
            LabError::Internal(
                "Tushare tradable state requires Tushare legacy hooks (bind via AlfarsLab.from_config)"
                    .into(),
            )
        })?;
        hooks.resolve_tushare_tradable_states(
            env,
            &raw_open,
            &req.dates,
            &req.instruments,
            &req.symbols,
            req.research_cutoff,
            req.outside_participation.as_deref(),
            &open_values,
            &close_values,
            state_budget,
        )?
    };

    let out = CachedMarket {
        open: open_values,
        close: close_values,
        vwap: vwap_values,
        states,
    };
    if let Some(ref dir) = req.cache_dir {
        write_market_binary(&dir.join(format!("market_{cache_key}.bin")), &out)?;
    }
    Ok(out)
}

pub(crate) fn decode_states(bytes: &[u8]) -> Result<Vec<TradableState>, LabError> {
    bytes
        .iter()
        .map(|&b| {
            decode_tradable_state_u8(b).ok_or_else(|| {
                LabError::Internal(format!("explicit weights cached state {b} invalid"))
            })
        })
        .collect()
}

pub(crate) fn select_execution_prices(market: &CachedMarket, exec: ExplicitExecution) -> &[f64] {
    match exec {
        ExplicitExecution::Vwap => &market.vwap,
        ExplicitExecution::Open => &market.open,
        ExplicitExecution::Close => &market.close,
    }
}

pub(crate) fn load_or_build_market(
    lab: &mut AlfarsLab,
    probe_req: &ExplicitWeightsRequest,
    caller_live_bytes: u64,
) -> Result<(String, std::sync::Arc<CachedMarket>, bool), LabError> {
    let dataset_tag = lab
        .data_env()
        .and_then(|env| resolve_market_dataset(&env.env).ok())
        .unwrap_or_default();
    let source_fp = compute_market_source_fingerprint(lab, &dataset_tag);
    let eff_limit = resolve_limit_rule_for_schedule(probe_req.limit_rule, probe_req.fee_schedule);
    let market_key = hash_json(&(
        MARKET_SCHEMA,
        &dataset_tag,
        &source_fp,
        &probe_req.dates,
        &probe_req.instruments,
        probe_req.research_cutoff.micros(),
        probe_req.ignore_tradability,
        probe_req.execution,
        eff_limit,
        probe_req.outside_participation.as_deref().map(|m| {
            hex(Sha256::digest(
                m.iter().map(|&b| u8::from(b)).collect::<Vec<_>>(),
            ))
        }),
    ))?;
    let (market, hit): (std::sync::Arc<CachedMarket>, bool) =
        if let Some(cached) = lab.market_cache().filter(|c| c.key == market_key) {
            (std::sync::Arc::clone(&cached.market), true)
        } else {
            lab.evict_market_cache();
            lab.evict_postprocess_cache();
            let disk_path = probe_req
                .cache_dir
                .as_ref()
                .map(|dir| dir.join(format!("market_{market_key}.bin")));
            let (loaded, disk_hit) = match disk_path.as_ref() {
                Some(path) if path.exists() => (read_market_binary(path)?, true),
                _ => (
                    build_market(lab, probe_req, &market_key, caller_live_bytes)?,
                    false,
                ),
            };
            let arc = std::sync::Arc::new(loaded);
            let bytes = arc.bytes();
            lab.set_market_cache(Some(SessionCachedMarket {
                key: market_key.clone(),
                market: std::sync::Arc::clone(&arc),
                bytes,
            }));
            (arc, disk_hit)
        };
    Ok((market_key, market, hit))
}

/// Load a cutoff-enforced, calendar-aligned market panel directly from `data`.
pub fn load_market_panel(
    lab: &mut AlfarsLab,
    req: &MarketPanelRequest,
) -> Result<MarketPanelResult, LabError> {
    if req.fields.is_empty() {
        return Err(LabError::Internal(
            "panel requires at least one field".into(),
        ));
    }
    if req.max_task_allocation_bytes == 0 {
        return Err(LabError::Internal(
            "panel max_bytes must be positive".into(),
        ));
    }
    let cutoff = match req.research_cutoff {
        Some(ts) => ts,
        None => lab.epoch_snapshot().map(|(ts, _)| ts).ok_or_else(|| {
            LabError::Internal(
                "panel requires a research cutoff (call lab.set_cutoff(...) or pass cutoff=)"
                    .into(),
            )
        })?,
    };
    let window = match req.window {
        Some(w) => w,
        None => lab.data_range().ok_or_else(|| {
            LabError::Internal(
                "panel requires a date window (call lab.set_data_range(...) or pass window=)"
                    .into(),
            )
        })?,
    };
    check_lookahead(window.end(), cutoff)?;

    let env: &mut LabDataEnv = lab.data_env_mut().ok_or_else(|| {
        LabError::Internal(
            "panel requires a configured data environment — construct with \
             AlfarsLab.from_config(toml_path), AlfarsLab.from_parquet(path), or \
             AlfarsLab.from_dataframe(df) (AlfarsLab.from_env() has no bound data sources)"
                .into(),
        )
    })?;

    let caller_codes: Vec<String> = match &req.symbols {
        Some(codes) if !codes.is_empty() => codes.iter().map(|c| c.trim().to_string()).collect(),
        Some(_) => {
            return Err(LabError::Internal(
                "panel codes list cannot be empty".into(),
            ));
        }
        None => {
            let declared: Vec<String> = env
                .env
                .instruments
                .iter()
                .map(|s| s.symbol.clone())
                .collect();
            if declared.is_empty() {
                return Err(LabError::Internal(
                    "panel requires codes (or [[instrument.symbols]] in config)".into(),
                ));
            }
            declared
        }
    };

    let mut code_ids = Vec::with_capacity(caller_codes.len());
    for code in &caller_codes {
        code_ids.push(alfars_data::storage::sources::stable_instrument_id(code));
    }
    let mut order: Vec<usize> = (0..caller_codes.len()).collect();
    order.sort_by_key(|index| code_ids[*index]);
    let mut instruments = Vec::with_capacity(caller_codes.len());
    let mut seen = BTreeSet::new();
    for &idx in &order {
        let id = code_ids[idx];
        if !seen.insert(id) {
            return Err(LabError::Internal(format!(
                "panel codes must be unique (duplicate {})",
                caller_codes[idx]
            )));
        }
        instruments.push(id);
        env.env
            .symbol_ids
            .entry(id.as_u64())
            .or_insert_with(|| caller_codes[idx].clone());
    }

    let market_dataset = env
        .env
        .market_input("CN", Frequency::D1)
        .map(|b| b.dataset().to_string())
        .or_else(|_| {
            env.env.routes.get("1d").cloned().ok_or_else(|| {
                LabError::Internal(
                    "panel requires a 1d dataset binding ([[data.market_inputs]] or [data.routes] \"1d\")"
                        .into(),
                )
            })
        })?;
    let dataset_has_adj_factor = env
        .env
        .registry
        .resolve(&market_dataset)
        .ok()
        .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
        .is_some_and(|meta| {
            meta.contract
                .fields
                .iter()
                .any(|f| f.name.as_str() == "adj_factor")
        });
    let effective_adjusted = req.adjusted && dataset_has_adj_factor;
    let mut sync_cols = req.fields.clone();
    if effective_adjusted && !sync_cols.iter().any(|c| c == "adj_factor") {
        sync_cols.push("adj_factor".to_string());
    }
    materialize_dataset_columns_on_demand(
        env,
        &market_dataset,
        window,
        &sync_cols,
        None,
        Some(req.max_task_allocation_bytes),
        req.max_threads,
    )?;
    let calendar = env
        .env
        .bound_calendar()
        .map_err(|e| LabError::Internal(format!("panel calendar: {e:?}")))?
        .clone();
    let semantics = calendar.semantics();
    let dates: Vec<TradingDate> = (window.start().days()..=window.end().days())
        .map(|d| TradingDate::from_days(u64::from(d)))
        .filter(|&td| !semantics.sessions_of(td).is_empty())
        .collect();
    if dates.is_empty() {
        return Err(LabError::Internal(
            "panel window contains no open trading days".into(),
        ));
    }

    let ctx = ResearchCtx::new(ResearchCutoff::at(cutoff), 0);
    let per_field_budget = (req.max_task_allocation_bytes / (req.fields.len() as u64)).max(1);
    let n_dates = dates.len();
    let n_codes = caller_codes.len();
    // Map sorted instrument index -> caller column index
    let mut sorted_to_caller = vec![0usize; n_codes];
    for (sorted_pos, &caller_pos) in order.iter().enumerate() {
        sorted_to_caller[sorted_pos] = caller_pos;
    }

    let needs_manual_adj = effective_adjusted
        && req
            .fields
            .iter()
            .any(|f| matches!(f.as_str(), "open" | "high" | "low" | "prev_close"));
    let adj_factors = if needs_manual_adj {
        let adj_role = factor_market_role(
            env,
            &calendar,
            ctx,
            &dates,
            &instruments,
            "adj_factor",
            PanelPriceBasis::Raw,
            None,
            "lab-data-panel-adj.v1",
            per_field_budget,
        )?;
        Some(
            adj_role
                .core
                .channel_values(0)
                .map_err(|e| LabError::Internal(format!("panel adj_factor channel: {e:?}")))?
                .to_vec(),
        )
    } else {
        None
    };

    let mut out_fields = Vec::with_capacity(req.fields.len());
    for field in &req.fields {
        let manual_adj =
            effective_adjusted && matches!(field.as_str(), "open" | "high" | "low" | "prev_close");
        let field_basis =
            if effective_adjusted && !manual_adj && matches!(field.as_str(), "close" | "vwap") {
                PanelPriceBasis::BackwardAdjusted {
                    anchor: alfars_data::AdjustmentAnchor::FirstValid,
                }
            } else {
                PanelPriceBasis::Raw
            };
        let role = factor_market_role(
            env,
            &calendar,
            ctx,
            &dates,
            &instruments,
            field,
            field_basis,
            None,
            "lab-data-panel.v1",
            per_field_budget,
        )?;
        let raw = role
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("panel {field} channel: {e:?}")))?;
        let adjusted_buf;
        let source_slice: &[f64] = if manual_adj {
            adjusted_buf = apply_first_valid_backward_adj(
                raw,
                adj_factors.as_deref().ok_or_else(|| {
                    LabError::Internal("adj_factors missing for manual adjustment".into())
                })?,
                n_dates,
                n_codes,
            );
            &adjusted_buf
        } else {
            raw
        };
        let mut reordered = vec![f64::NAN; n_dates * n_codes];
        for t in 0..n_dates {
            for s in 0..n_codes {
                reordered[t * n_codes + sorted_to_caller[s]] = source_slice[t * n_codes + s];
            }
        }
        out_fields.push((field.clone(), reordered));
    }

    Ok(MarketPanelResult {
        dates,
        codes: caller_codes,
        fields: out_fields,
    })
}

impl AlfarsLab {
    /// Resolve per-asset contract multipliers for a backtest request (`AF-119`).
    /// For [`ContractMultiplierSpec::Field`], loads the unadjusted panel field over
    /// `[dates.first(), dates.last()]` bounded by `research_cutoff` and delegates validation
    /// to [`resolve_contract_multipliers`].
    pub fn resolve_contract_multipliers_for_request(
        &mut self,
        spec: &Option<ContractMultiplierSpec>,
        dates: &[TradingDate],
        symbols: &[String],
        research_cutoff: Timestamp,
        max_bytes: u64,
        max_threads: Option<usize>,
    ) -> Result<Option<Vec<f64>>, LabError> {
        let Some(spec_ref) = spec.as_ref() else {
            return Ok(None);
        };
        let invalid = |detail: String| LabError::Strat(StratError::InvalidRequest { detail });
        let field_values: Option<Vec<f64>> = match spec_ref {
            ContractMultiplierSpec::Field(field_name) => {
                let (Some(first_d), Some(last_d)) = (dates.first(), dates.last()) else {
                    return Ok(Some(Vec::new()));
                };
                if symbols.is_empty() {
                    return Ok(Some(Vec::new()));
                }
                let first_civil = Date::try_from(*first_d)
                    .map_err(|e| invalid(format!("contract_multiplier start date invalid: {e}")))?;
                let last_civil = Date::try_from(*last_d)
                    .map_err(|e| invalid(format!("contract_multiplier end date invalid: {e}")))?;
                let window = DateRange::new(first_civil, last_civil)
                    .ok_or_else(|| invalid("contract_multiplier window invalid".into()))?;
                let panel = load_market_panel(
                    self,
                    &MarketPanelRequest {
                        symbols: Some(symbols.to_vec()),
                        fields: vec![field_name.clone()],
                        window: Some(window),
                        research_cutoff: Some(research_cutoff),
                        adjusted: false,
                        max_task_allocation_bytes: max_bytes,
                        max_threads,
                    },
                )?;
                let vals = panel
                    .fields
                    .into_iter()
                    .next()
                    .map(|(_, v)| v)
                    .ok_or_else(|| {
                        invalid(format!(
                            "contract_multiplier field {field_name:?} not found in panel"
                        ))
                    })?;
                Some(vals)
            }
            _ => None,
        };
        resolve_contract_multipliers(spec, symbols, field_values.as_deref()).map_err(invalid)
    }
}
