//! Pure-Rust report summarization, execution spec DTO, comparison tables,
//! and Jupyter HTML renderers (zero PyO3 dependencies).
//!
//! Single source of truth for backtest slice KPIs (delegating directly to
//! `t2_weights::summarize_backtest_series`), underwater drawdown series,
//! `QuantileReportCollection` scoreboards, and `BacktestComparison` tables.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::t2_weights::{BacktestSummary, summarize_backtest_series};

const TRADING_DAYS_PER_YEAR: f64 = 252.0;

fn default_lot_rounding() -> String {
    "floor".to_string()
}

/// Contract multiplier specification for futures/derivatives or scaled instruments (`AF-119`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value")]
pub enum ContractMultiplierSpec {
    /// Uniform scalar multiplier applied to all instruments (must be finite `> 0.0`).
    Scalar(f64),
    /// Panel field name supplying per-instrument multipliers (last finite value per asset).
    Field(String),
    /// Symbol or case-insensitive product-prefix map (e.g. `"IF"` -> `300.0`, `"cu"` -> `5.0`).
    Map(BTreeMap<String, f64>),
}

/// Reusable execution, fee, slippage, and limit-lock specification (mirrors `BookSpec`).
///
/// Portfolio cadence lives exclusively in `BookSpec.rebalance_every` (or signal `rebalance_every`),
/// while drift-dust suppression lives in `min_trade_delta` (`AF-118`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionSpec {
    pub tier: String,
    pub sizing: Option<String>,
    pub execution: String,
    pub fee: Option<f64>,
    pub slippage: Option<f64>,
    pub buy_fee: Option<f64>,
    pub sell_fee: Option<f64>,
    pub buy_slippage: Option<f64>,
    pub sell_slippage: Option<f64>,
    pub fee_schedule: Option<String>,
    pub booksize: f64,
    pub allow_cash: bool,
    pub tradable: bool,
    pub limit_rule: String,
    pub lot_size: Option<i64>,
    #[serde(default = "default_lot_rounding")]
    pub lot_rounding: String,
    #[serde(default)]
    pub extra_lag_sessions: usize,
    pub slippage_model: String,
    pub impact_bps: f64,
    pub adv_floor: f64,
    pub adv_field: Option<String>,
    pub min_trade_delta: f64,
    /// Optional per-instrument contract multiplier specification (`AF-119`).
    #[serde(default)]
    pub contract_multiplier: Option<ContractMultiplierSpec>,
    /// Per-fill brokerage-only minimum commission floor in account currency (`AF-134`).
    #[serde(default)]
    pub min_commission: f64,
}

impl Default for ExecutionSpec {
    fn default() -> Self {
        Self {
            tier: "t2".to_string(),
            sizing: None,
            execution: "vwap".to_string(),
            fee: None,
            slippage: None,
            buy_fee: None,
            sell_fee: None,
            buy_slippage: None,
            sell_slippage: None,
            fee_schedule: None,
            booksize: 1.0,
            allow_cash: false,
            tradable: true,
            limit_rule: "auto".to_string(),
            lot_size: None,
            lot_rounding: default_lot_rounding(),
            extra_lag_sessions: 0,
            slippage_model: "flat".to_string(),
            impact_bps: 0.0,
            adv_floor: 100.0,
            adv_field: None,
            min_trade_delta: 0.0,
            contract_multiplier: None,
            min_commission: 0.0,
        }
    }
}

impl ExecutionSpec {
    /// Deterministic canonical SHA-256 fingerprint (16 hex chars, matching `Pipeline.fingerprint`) (`AF-099`).
    pub fn fingerprint(&self) -> String {
        let payload = serde_json::to_vec(self).unwrap_or_default();
        let mut h = Sha256::new();
        h.update(b"alfars.execution-spec.v1\0");
        h.update(&payload);
        let digest = h.finalize();
        let mut hex = String::with_capacity(16);
        for b in digest.iter().take(8) {
            hex.push_str(&format!("{b:02x}"));
        }
        hex
    }
}

/// Strip optional exchange suffix (`.CFX`, `.SHF`, etc.) and trailing ASCII contract
/// digits to extract the product prefix (e.g. `"cu2405"` -> `"cu"`, `"IF2306.CFX"` -> `"IF"`).
fn extract_product_prefix(code: &str) -> &str {
    let trimmed = code.trim();
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    base.trim_end_matches(|c: char| c.is_ascii_digit())
}

/// Resolve per-asset contract multipliers from a [`ContractMultiplierSpec`] (`AF-119`).
///
/// - `None` -> `Ok(None)`
/// - `Scalar(m)` -> validates `m.is_finite() && m > 0.0`, returns `Ok(Some(vec![m; codes.len()]))`
/// - `Map(map)` -> checks exact match `map.get(code)`, then base symbol (before `.`), then
///   exact/case-insensitive product-prefix match (stripping trailing digits, e.g. `"cu2405"` -> `"cu"`,
///   `"IF2306"` -> `"IF"` / `"if"`). Fails closed if missing, non-finite, or `<= 0.0`.
/// - `Field(name)` -> validates provided `field_values` (accepts per-asset length `N` or row-major
///   `(T * N)` panel taking the last finite value per asset). Fails closed if missing, non-finite,
///   or `<= 0.0`.
pub fn resolve_contract_multipliers(
    spec: &Option<ContractMultiplierSpec>,
    codes: &[String],
    field_values: Option<&[f64]>,
) -> Result<Option<Vec<f64>>, String> {
    let Some(spec) = spec.as_ref() else {
        return Ok(None);
    };
    match spec {
        ContractMultiplierSpec::Scalar(m) => {
            if !m.is_finite() || *m <= 0.0 {
                return Err(format!(
                    "contract_multiplier scalar must be finite positive (got {m})"
                ));
            }
            Ok(Some(vec![*m; codes.len()]))
        }
        ContractMultiplierSpec::Map(map) => {
            for (k, &v) in map {
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!(
                        "contract_multiplier map entry {k:?} must be finite positive (got {v})"
                    ));
                }
            }
            let mut out = Vec::with_capacity(codes.len());
            for code in codes {
                let trimmed = code.trim();
                let base = trimmed.split('.').next().unwrap_or(trimmed);
                let prefix = extract_product_prefix(trimmed);
                let matched = map
                    .get(code)
                    .or_else(|| map.get(trimmed))
                    .or_else(|| map.get(base))
                    .or_else(|| {
                        if prefix.is_empty() {
                            None
                        } else {
                            map.get(prefix).or_else(|| {
                                map.iter()
                                    .find(|(k, _)| k.eq_ignore_ascii_case(prefix))
                                    .map(|(_, v)| v)
                            })
                        }
                    })
                    .copied();
                let Some(val) = matched else {
                    return Err(format!(
                        "contract_multiplier map missing entry for symbol {code:?} (product prefix {prefix:?})"
                    ));
                };
                if !val.is_finite() || val <= 0.0 {
                    return Err(format!(
                        "contract_multiplier for symbol {code:?} must be finite positive (got {val})"
                    ));
                }
                out.push(val);
            }
            Ok(Some(out))
        }
        ContractMultiplierSpec::Field(field_name) => {
            let Some(vals) = field_values else {
                return Err(format!(
                    "contract_multiplier field {field_name:?} values were not provided"
                ));
            };
            let n_assets = codes.len();
            if n_assets == 0 {
                return Ok(Some(Vec::new()));
            }
            if vals.is_empty() || !vals.len().is_multiple_of(n_assets) {
                return Err(format!(
                    "contract_multiplier field {field_name:?} length {} is not a positive multiple of asset count {n_assets}",
                    vals.len()
                ));
            }
            let n_rows = vals.len() / n_assets;
            let mut out = Vec::with_capacity(n_assets);
            for (i, code) in codes.iter().enumerate() {
                let mut found: Option<f64> = None;
                for t in (0..n_rows).rev() {
                    let v = vals[t * n_assets + i];
                    if v.is_finite() {
                        found = Some(v);
                        break;
                    }
                }
                let Some(val) = found else {
                    return Err(format!(
                        "contract_multiplier field {field_name:?} has no finite value for symbol {code:?}"
                    ));
                };
                if val <= 0.0 {
                    return Err(format!(
                        "contract_multiplier field {field_name:?} value for symbol {code:?} must be positive (got {val})"
                    ));
                }
                out.push(val);
            }
            Ok(Some(out))
        }
    }
}

/// Compute underwater drawdown (`nav / running_peak - 1.0`) from a NAV vector.
pub fn compute_drawdown(nav: &[f64]) -> Vec<f64> {
    let mut dd = Vec::with_capacity(nav.len());
    let mut peak = f64::NEG_INFINITY;
    for &v in nav {
        if v > peak {
            peak = v;
        }
        dd.push(if peak > 0.0 { v / peak - 1.0 } else { 0.0 });
    }
    dd
}

/// Output of slicing a backtest result onto `[start_iso, end_iso]`.
#[derive(Debug, Clone)]
pub struct BacktestSliceOutput {
    pub i0: usize,
    pub i1: usize,
    pub dates: Vec<String>,
    pub returns: Vec<f64>,
    pub nav: Vec<f64>,
    pub pnl: Vec<f64>,
    pub turnover: Vec<f64>,
    pub summary: BacktestSummary,
    pub avg_daily_turnover_2way: f64,
    pub avg_daily_turnover_1way: f64,
}

/// Slice NAV/returns/pnl/turnover onto `[start_iso, end_iso]`, re-normalize NAV
/// to `1.0`, and recompute summary KPIs via `t2_weights::summarize_backtest_series`.
#[allow(clippy::too_many_arguments)]
pub fn slice_backtest(
    dates: &[String],
    nav: &[f64],
    returns: &[f64],
    pnl: &[f64],
    turnover: &[f64],
    start_iso: &str,
    end_iso: Option<&str>,
    compound: bool,
) -> Result<BacktestSliceOutput, String> {
    if dates.is_empty() {
        return Err("cannot slice an empty BacktestResult".to_string());
    }
    let eff_end = end_iso.unwrap_or_else(|| dates.last().map(String::as_str).unwrap_or(""));
    if start_iso > eff_end {
        return Err(format!(
            "slice start ({start_iso}) must be <= end ({eff_end})"
        ));
    }

    let mut first_idx: Option<usize> = None;
    let mut last_idx: Option<usize> = None;
    for (i, d) in dates.iter().enumerate() {
        if d.as_str() >= start_iso && d.as_str() <= eff_end {
            if first_idx.is_none() {
                first_idx = Some(i);
            }
            last_idx = Some(i);
        }
    }
    let (Some(i0), Some(i1)) = (first_idx, last_idx) else {
        return Err(format!(
            "BacktestResult has no dates in [{start_iso}, {eff_end}] (available: {}..{})",
            dates.first().map(String::as_str).unwrap_or(""),
            dates.last().map(String::as_str).unwrap_or("")
        ));
    };

    let sub_dates = dates[i0..=i1].to_vec();
    let take_slice = |src: &[f64]| -> Vec<f64> {
        if i0 >= src.len() {
            Vec::new()
        } else {
            src[i0..=(i1.min(src.len() - 1))].to_vec()
        }
    };
    let raw_nav = take_slice(nav);
    let raw_ret = take_slice(returns);
    let raw_pnl = take_slice(pnl);
    let raw_tv = take_slice(turnover);

    let base = raw_nav.first().copied().filter(|&v| v > 0.0).unwrap_or(1.0);
    let norm_nav: Vec<f64> = raw_nav.iter().map(|&v| v / base).collect();
    let sub_ret: Vec<f64> = if raw_ret.len() > 1 {
        let mut v = Vec::with_capacity(raw_ret.len());
        v.push(0.0);
        v.extend_from_slice(&raw_ret[1..]);
        v
    } else {
        vec![0.0]
    };
    let sub_pnl: Vec<f64> = if raw_pnl.len() > 1 {
        let mut v = Vec::with_capacity(raw_pnl.len());
        v.push(0.0);
        v.extend(raw_pnl[1..].iter().map(|&p| p / base));
        v
    } else {
        vec![0.0]
    };

    let warmup_days = if sub_ret.len() > 1 { 1 } else { 0 };
    let summary =
        summarize_backtest_series(1.0, warmup_days, &sub_ret, &norm_nav, &raw_tv, compound);
    let avg_daily_turnover_2way = summary.avg_daily_turnover;
    let avg_daily_turnover_1way = 0.5 * avg_daily_turnover_2way;

    Ok(BacktestSliceOutput {
        i0,
        i1,
        dates: sub_dates,
        returns: sub_ret,
        nav: norm_nav,
        pnl: sub_pnl,
        turnover: raw_tv,
        summary,
        avg_daily_turnover_2way,
        avg_daily_turnover_1way,
    })
}

/// Escape text for safe HTML embedding (matching Python `html.escape`).
pub fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Parsed single-factor metrics extracted from a `QuantileReport`.
#[derive(Debug, Clone)]
pub struct QuantileFactorInput {
    pub factor: String,
    pub mean_ic: Option<f64>,
    pub ann_icir: Option<f64>,
    pub hac_t: Option<f64>,
    pub win_rate: Option<f64>,
    pub has_oos: bool,
    pub is_ic: Option<f64>,
    pub oos_ic: Option<f64>,
    pub ic_decay: BTreeMap<i64, Option<f64>>,
    pub ls_ann_ret: Option<f64>,
    pub ls_sharpe: Option<f64>,
    pub ls_mdd: Option<f64>,
    pub top_ann_ret: Option<f64>,
    pub top_sharpe: Option<f64>,
    pub top_mdd: Option<f64>,
    pub mono: Option<f64>,
    pub has_mr: bool,
    pub mr_pvalue: Option<f64>,
    pub rank_autocorr: Option<f64>,
    pub bh_q_cum: Option<f64>,
    pub by_q_cum: Option<f64>,
}

/// One row of a sorted `QuantileReportCollection` scoreboard.
#[derive(Debug, Clone)]
pub struct QuantileScoreboardRow {
    pub factor: String,
    pub values: HashMap<String, Option<f64>>,
}

/// Columnar scoreboard table for `QuantileReportCollection`.
#[derive(Debug, Clone)]
pub struct QuantileScoreboardTable {
    pub columns: Vec<String>,
    pub rows: Vec<QuantileScoreboardRow>,
}

fn sanitize_opt_f64(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite())
}

fn normal_p_value(t_stat: f64, alternative: &str) -> f64 {
    if !t_stat.is_finite() {
        return f64::NAN;
    }
    let two_sided = alfars_diag::multiple_testing::two_sided_normal_p(t_stat);
    if alternative == "greater" {
        if t_stat >= 0.0 {
            0.5 * two_sided
        } else {
            1.0 - 0.5 * two_sided
        }
    } else {
        two_sided
    }
}

/// Build and sort the `QuantileReportCollection` scoreboard table (`alternative = "two-sided"`).
pub fn build_quantile_scoreboard(
    inputs: &[QuantileFactorInput],
    sort_by: &str,
    ascending: bool,
    by_abs: bool,
) -> Result<QuantileScoreboardTable, String> {
    build_quantile_scoreboard_ext(inputs, sort_by, ascending, by_abs, "two-sided")
}

/// Extended scoreboard builder supporting directional BH-FDR (`alternative = "two-sided" | "greater"`, `AF-098`)
/// and cumulative TrialLedger `bh_q_cum` / `by_q_cum` columns (`AF-099`).
pub fn build_quantile_scoreboard_ext(
    inputs: &[QuantileFactorInput],
    sort_by: &str,
    ascending: bool,
    by_abs: bool,
    alternative: &str,
) -> Result<QuantileScoreboardTable, String> {
    if alternative != "two-sided" && alternative != "greater" {
        return Err(format!(
            "alternative must be 'two-sided' or 'greater' (got {alternative:?})"
        ));
    }
    let has_oos = inputs.iter().any(|x| x.has_oos);
    let has_mr = inputs.iter().any(|x| x.has_mr);
    let has_cum = inputs
        .iter()
        .any(|x| x.bh_q_cum.is_some() || x.by_q_cum.is_some());
    let mut horizons_set = BTreeSet::new();
    for item in inputs {
        for &h in item.ic_decay.keys() {
            horizons_set.insert(h);
        }
    }
    let horizons: Vec<i64> = horizons_set.into_iter().collect();

    let mut columns = vec![
        "factor".to_string(),
        "mean_ic".to_string(),
        "ann_icir".to_string(),
        "hac_t".to_string(),
        "p_value".to_string(),
        "bh_q".to_string(),
    ];
    if has_cum {
        columns.push("bh_q_cum".to_string());
        columns.push("by_q_cum".to_string());
    }
    columns.push("win_rate".to_string());
    if has_oos {
        columns.push("is_ic".to_string());
        columns.push("oos_ic".to_string());
    }
    for &h in &horizons {
        columns.push(format!("ic_h{h}"));
    }
    columns.extend([
        "ls_ann_ret".to_string(),
        "ls_sharpe".to_string(),
        "ls_mdd".to_string(),
        "top_ann_ret".to_string(),
        "top_sharpe".to_string(),
        "top_mdd".to_string(),
        "mono".to_string(),
    ]);
    if has_mr {
        columns.push("mr_pvalue".to_string());
    }
    columns.push("rank_autocorr".to_string());

    if !columns.iter().any(|c| c == sort_by) {
        return Err(format!(
            "unknown sort_by column {sort_by:?}; available: {columns:?}"
        ));
    }

    // AF-048 / AF-098: two-sided or pre-registered directional p-values from Newey-West hac_t and BH-FDR.
    let raw_pvals: Vec<f64> = inputs
        .iter()
        .map(|it| {
            sanitize_opt_f64(it.hac_t)
                .map(|t| normal_p_value(t, alternative))
                .unwrap_or(f64::NAN)
        })
        .collect();
    let bh_qvals = alfars_diag::multiple_testing::bh_fdr_nan_safe(&raw_pvals);

    let mut rows: Vec<QuantileScoreboardRow> = Vec::with_capacity(inputs.len());
    for (idx, item) in inputs.iter().enumerate() {
        let mut values = HashMap::new();
        values.insert("mean_ic".to_string(), sanitize_opt_f64(item.mean_ic));
        values.insert("ann_icir".to_string(), sanitize_opt_f64(item.ann_icir));
        values.insert("hac_t".to_string(), sanitize_opt_f64(item.hac_t));
        values.insert(
            "p_value".to_string(),
            sanitize_opt_f64(Some(raw_pvals[idx])),
        );
        values.insert("bh_q".to_string(), sanitize_opt_f64(Some(bh_qvals[idx])));
        if has_cum {
            values.insert("bh_q_cum".to_string(), sanitize_opt_f64(item.bh_q_cum));
            values.insert("by_q_cum".to_string(), sanitize_opt_f64(item.by_q_cum));
        }
        values.insert("win_rate".to_string(), sanitize_opt_f64(item.win_rate));
        if has_oos {
            values.insert("is_ic".to_string(), sanitize_opt_f64(item.is_ic));
            values.insert("oos_ic".to_string(), sanitize_opt_f64(item.oos_ic));
        }
        for &h in &horizons {
            let v = item.ic_decay.get(&h).copied().flatten();
            values.insert(format!("ic_h{h}"), sanitize_opt_f64(v));
        }
        values.insert("ls_ann_ret".to_string(), sanitize_opt_f64(item.ls_ann_ret));
        values.insert("ls_sharpe".to_string(), sanitize_opt_f64(item.ls_sharpe));
        values.insert("ls_mdd".to_string(), sanitize_opt_f64(item.ls_mdd));
        values.insert(
            "top_ann_ret".to_string(),
            sanitize_opt_f64(item.top_ann_ret),
        );
        values.insert("top_sharpe".to_string(), sanitize_opt_f64(item.top_sharpe));
        values.insert("top_mdd".to_string(), sanitize_opt_f64(item.top_mdd));
        values.insert("mono".to_string(), sanitize_opt_f64(item.mono));
        if has_mr {
            values.insert("mr_pvalue".to_string(), sanitize_opt_f64(item.mr_pvalue));
        }
        values.insert(
            "rank_autocorr".to_string(),
            sanitize_opt_f64(item.rank_autocorr),
        );
        rows.push(QuantileScoreboardRow {
            factor: item.factor.clone(),
            values,
        });
    }

    // Stable sort matching Python `rows.sort(key=_sort_key)`:
    // - `sort_by == "factor"`: lexicographic on factor name
    // - numeric columns: missing/non-finite last; valid sorted by score (abs if by_abs)
    rows.sort_by(|a, b| {
        if sort_by == "factor" {
            return a.factor.cmp(&b.factor);
        }
        let va = a.values.get(sort_by).copied().flatten();
        let vb = b.values.get(sort_by).copied().flatten();
        match (va, vb) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (Some(_), None) => std::cmp::Ordering::Less,
            (Some(fa), Some(fb)) => {
                let sa = if by_abs { fa.abs() } else { fa };
                let sb = if by_abs { fb.abs() } else { fb };
                let ka = if ascending { sa } else { -sa };
                let kb = if ascending { sb } else { -sb };
                ka.total_cmp(&kb)
            }
        }
    });

    Ok(QuantileScoreboardTable { columns, rows })
}

/// Render a `QuantileScoreboardTable` as Jupyter-ready HTML.
pub fn render_quantile_scoreboard_html(table: &QuantileScoreboardTable) -> String {
    if table.rows.is_empty() {
        return "<div><i>Empty QuantileReportCollection</i></div>".to_string();
    }

    let mut th = String::new();
    for c in &table.columns {
        let align = if c == "factor" { "left" } else { "right" };
        th.push_str(&format!(
            "<th style='padding:6px 10px;text-align:{align};border-bottom:2px solid #cbd5e1;background:#f8fafc;'>{}</th>",
            html_escape(c)
        ));
    }

    let mut body = String::new();
    for (i, r) in table.rows.iter().enumerate() {
        let bg = if i % 2 == 0 { "#ffffff" } else { "#f8fafc" };
        body.push_str(&format!("<tr style='background:{bg};'>"));
        for c in &table.columns {
            let align = if c == "factor" { "left" } else { "right" };
            let cell = if c == "factor" {
                format!("<b>{}</b>", html_escape(&r.factor))
            } else {
                match r.values.get(c).copied().flatten() {
                    None => "—".to_string(),
                    Some(f) => {
                        if c == "win_rate" {
                            format!("{:.1}%", f * 100.0)
                        } else if c == "ls_ann_ret" || c == "ls_mdd" {
                            format!("{:+.2}%", f * 100.0)
                        } else if c == "mean_ic"
                            || c == "is_ic"
                            || c == "oos_ic"
                            || c.starts_with("ic_h")
                        {
                            format!("{f:+.4}")
                        } else {
                            format!("{f:.3}")
                        }
                    }
                }
            };
            body.push_str(&format!(
                "<td style='padding:5px 10px;text-align:{align};border-bottom:1px solid #e2e8f0;'>{cell}</td>"
            ));
        }
        body.push_str("</tr>");
    }

    format!(
        "<div style='overflow-x:auto;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;font-size:12.5px;'>\
         <div style='font-weight:700;margin-bottom:4px;color:#0f172a;'>QuantileReportCollection ({} factors)</div>\
         <table style='border-collapse:collapse;border:1px solid #cbd5e1;'><thead><tr>{th}</tr></thead>\
         <tbody>{body}</tbody></table></div>",
        table.rows.len()
    )
}

/// Extracted metrics for one curve in a `BacktestComparison`.
#[derive(Debug, Clone)]
pub struct BacktestCurveMetricsInput {
    pub name: String,
    pub dates: Vec<String>,
    pub returns: Vec<f64>,
    pub active_days: i64,
    pub total_return: Option<f64>,
    pub ann_return: Option<f64>,
    pub ann_vol: Option<f64>,
    pub sharpe: Option<f64>,
    pub max_drawdown: Option<f64>,
    pub calmar: Option<f64>,
    pub avg_daily_turnover_1way: f64,
    pub avg_daily_turnover_2way: f64,
    pub turnover_1way_series: Option<Vec<f64>>,
    pub cash_ratio_series: Option<Vec<f64>>,
    pub n_holdings_series: Option<Vec<f64>>,
    pub n_eff: Option<f64>,
    pub dsr_cum: Option<f64>,
}

/// Optional PM tie-breaker metrics appended when `detail="pm"` (AF-061, AF-099).
#[derive(Debug, Clone, Default)]
pub struct PmComparisonRowMetrics {
    pub monthly_active_win_rate: Option<f64>,
    pub max_underwater_days: Option<f64>,
    pub ex_best_5_sharpe: Option<f64>,
    pub cvar_95: Option<f64>,
    pub skew: Option<f64>,
    pub beta: Option<f64>,
    pub jensen_alpha_ann: Option<f64>,
    pub up_capture: Option<f64>,
    pub down_capture: Option<f64>,
    pub cash_p90: Option<f64>,
    pub ret_per_turnover_bps: Option<f64>,
    pub n_eff: Option<f64>,
    pub dsr_cum: Option<f64>,
}

/// One row of a `BacktestComparison` KPI table.
#[derive(Debug, Clone)]
pub struct BacktestComparisonRow {
    pub strategy: String,
    pub start_date: String,
    pub end_date: String,
    pub active_days: i64,
    pub total_return: Option<f64>,
    pub ann_return: Option<f64>,
    pub ann_vol: Option<f64>,
    pub sharpe: Option<f64>,
    pub dsr: Option<f64>,
    pub max_drawdown: Option<f64>,
    pub calmar: Option<f64>,
    pub avg_daily_turnover_1way: f64,
    pub avg_daily_turnover_2way: f64,
    pub excess_ann_return: Option<f64>,
    pub tracking_error: Option<f64>,
    pub info_ratio: Option<f64>,
    pub pm: Option<PmComparisonRowMetrics>,
}

/// Side-by-side KPI comparison table for `BacktestComparison`.
#[derive(Debug, Clone)]
pub struct BacktestComparisonTable {
    pub has_benchmark: bool,
    pub detail: String,
    pub columns: Vec<String>,
    pub rows: Vec<BacktestComparisonRow>,
}

/// Parse ISO `YYYY-MM-DD` date strings into `chrono::NaiveDate` (falling back to epoch on malformed).
pub fn parse_ymd_dates(dates: &[String]) -> Vec<chrono::NaiveDate> {
    let epoch = chrono::DateTime::UNIX_EPOCH.date_naive();
    dates
        .iter()
        .map(|s| chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap_or(epoch))
        .collect()
}

/// Compute CSCV Probability of Backtest Overfitting (PBO) over date-aligned strategy returns (AF-048).
pub fn compute_backtest_comparison_pbo(
    entries: &[BacktestCurveMetricsInput],
    n_subperiods: usize,
    max_combos: usize,
    seed: u64,
    rf_per_period: &[f64],
    periods_per_year: f64,
) -> alfars_diag::multiple_testing::PboResult {
    if entries.len() < 2 {
        return alfars_diag::multiple_testing::probability_of_backtest_overfitting(
            &[],
            n_subperiods,
            max_combos,
            seed,
            rf_per_period,
            periods_per_year,
        );
    }
    // Intersect dates across all strategies in deterministic chronological order
    let mut common: BTreeSet<&str> = entries[0].dates.iter().map(String::as_str).collect();
    for item in &entries[1..] {
        let s: BTreeSet<&str> = item.dates.iter().map(String::as_str).collect();
        common.retain(|d| s.contains(d));
    }
    let common_dates: Vec<&str> = common.into_iter().collect();
    let mut matrix: Vec<Vec<f64>> = Vec::with_capacity(entries.len());
    for item in entries {
        let map: HashMap<&str, f64> = item
            .dates
            .iter()
            .zip(item.returns.iter())
            .map(|(d, &r)| (d.as_str(), r))
            .collect();
        let aligned: Vec<f64> = common_dates
            .iter()
            .map(|d| map.get(d).copied().unwrap_or(0.0))
            .collect();
        matrix.push(aligned);
    }
    alfars_diag::multiple_testing::probability_of_backtest_overfitting(
        &matrix,
        n_subperiods,
        max_combos,
        seed,
        rf_per_period,
        periods_per_year,
    )
}

/// Build the aligned KPI comparison table, computing date-aligned excess return,
/// tracking error, and information ratio when a benchmark is supplied.
pub fn build_backtest_comparison_table(
    entries: &[BacktestCurveMetricsInput],
    benchmark: Option<(&str, &BacktestCurveMetricsInput)>,
) -> BacktestComparisonTable {
    build_backtest_comparison_table_ext(entries, benchmark, None, &[], "compact")
}

/// Extended comparison table supporting `n_trials`, `rf_per_period`, DSR (AF-048),
/// and `detail="compact" | "pm"` tie-breaker columns (AF-061).
pub fn build_backtest_comparison_table_ext(
    entries: &[BacktestCurveMetricsInput],
    benchmark: Option<(&str, &BacktestCurveMetricsInput)>,
    n_trials: Option<usize>,
    rf_per_period: &[f64],
    detail: &str,
) -> BacktestComparisonTable {
    let has_benchmark = benchmark.is_some();
    let is_pm = detail == "pm";
    let mut columns = vec![
        "strategy".to_string(),
        "start_date".to_string(),
        "end_date".to_string(),
        "active_days".to_string(),
        "total_return".to_string(),
        "ann_return".to_string(),
        "ann_vol".to_string(),
        "sharpe".to_string(),
        "dsr".to_string(),
        "max_drawdown".to_string(),
        "calmar".to_string(),
        "avg_daily_turnover_1way".to_string(),
        "avg_daily_turnover_2way".to_string(),
    ];
    if has_benchmark {
        columns.extend([
            "excess_ann_return".to_string(),
            "tracking_error".to_string(),
            "info_ratio".to_string(),
        ]);
    }
    let has_ledger_cum = is_pm
        && entries
            .iter()
            .any(|e| e.n_eff.is_some() || e.dsr_cum.is_some());
    if is_pm {
        columns.extend([
            "monthly_active_win_rate".to_string(),
            "max_underwater_days".to_string(),
            "ex_best_5_sharpe".to_string(),
            "cvar_95".to_string(),
            "skew".to_string(),
            "beta".to_string(),
            "jensen_alpha_ann".to_string(),
            "up_capture".to_string(),
            "down_capture".to_string(),
            "cash_p90".to_string(),
            "ret_per_turnover_bps".to_string(),
        ]);
        if has_ledger_cum {
            columns.extend(["n_eff".to_string(), "dsr_cum".to_string()]);
        }
    }

    let eff_n_trials = n_trials.unwrap_or_else(|| entries.len().max(1));
    let finite_sharpes: Vec<f64> = entries
        .iter()
        .filter_map(|e| sanitize_opt_f64(e.sharpe))
        .collect();
    let sr_trials_std_ann = if finite_sharpes.len() >= 2 {
        let m = finite_sharpes.iter().sum::<f64>() / (finite_sharpes.len() as f64);
        let var = finite_sharpes.iter().map(|&s| (s - m).powi(2)).sum::<f64>()
            / ((finite_sharpes.len() - 1) as f64);
        let sd = var.max(0.0).sqrt();
        (sd > 1e-12).then_some(sd)
    } else {
        None
    };

    let mut bm_ret_by_date: HashMap<&str, f64> = HashMap::new();
    if let Some((_, bm)) = benchmark {
        for (d, &r) in bm.dates.iter().zip(bm.returns.iter()) {
            bm_ret_by_date.insert(d.as_str(), r);
        }
    }

    let build_row =
        |name: &str, item: &BacktestCurveMetricsInput, is_bm: bool| -> BacktestComparisonRow {
            let start_date = item.dates.first().cloned().unwrap_or_default();
            let end_date = item.dates.last().cloned().unwrap_or_default();
            let dsr_res = alfars_diag::multiple_testing::deflated_sharpe_ratio(
                &item.returns,
                if is_bm { 1 } else { eff_n_trials },
                rf_per_period,
                TRADING_DAYS_PER_YEAR,
                if is_bm { None } else { sr_trials_std_ann },
            );
            let dsr = sanitize_opt_f64(Some(dsr_res.dsr));

            let (excess_ann_return, tracking_error, info_ratio) = if !has_benchmark {
                (None, None, None)
            } else if is_bm {
                (Some(0.0), Some(0.0), Some(0.0))
            } else {
                let mut ex_rets = Vec::new();
                for (i, d) in item.dates.iter().enumerate() {
                    if i == 0 || i >= item.returns.len() {
                        continue;
                    }
                    if let Some(&br) = bm_ret_by_date.get(d.as_str()) {
                        ex_rets.push(item.returns[i] - br);
                    }
                }
                if ex_rets.len() > 1 {
                    let n = ex_rets.len() as f64;
                    let mean_ex = ex_rets.iter().sum::<f64>() / n;
                    let var_ex = ex_rets.iter().map(|&x| (x - mean_ex).powi(2)).sum::<f64>()
                        / ((ex_rets.len() - 1) as f64);
                    let te = var_ex.max(0.0).sqrt() * TRADING_DAYS_PER_YEAR.sqrt();
                    let ex_ann = mean_ex * TRADING_DAYS_PER_YEAR;
                    let ir = if te > 1e-12 { ex_ann / te } else { 0.0 };
                    (Some(ex_ann), Some(te), Some(ir))
                } else {
                    (None, None, None)
                }
            };

            let pm = if is_pm {
                let naive_dates = parse_ymd_dates(&item.dates);
                let bm_aligned: Option<Vec<f64>> = if has_benchmark && !is_bm {
                    Some(
                        item.dates
                            .iter()
                            .map(|d| bm_ret_by_date.get(d.as_str()).copied().unwrap_or(f64::NAN))
                            .collect(),
                    )
                } else {
                    None
                };
                let input = alfars_diag::tearsheet_metrics::BacktestSeriesInput {
                    dates: &naive_dates,
                    returns: &item.returns,
                    turnover_1way: item.turnover_1way_series.as_deref(),
                    cash_ratio: item.cash_ratio_series.as_deref(),
                    n_holdings: item.n_holdings_series.as_deref(),
                };
                let ts = alfars_diag::tearsheet_metrics::compute_pm_tearsheet(
                    &input,
                    bm_aligned.as_deref(),
                    rf_per_period,
                    5,
                    63,
                    TRADING_DAYS_PER_YEAR,
                );
                Some(PmComparisonRowMetrics {
                    monthly_active_win_rate: sanitize_opt_f64(Some(ts.monthly_active_win_rate)),
                    max_underwater_days: Some(ts.max_underwater_days as f64),
                    ex_best_5_sharpe: sanitize_opt_f64(Some(ts.ex_best_n_sharpe)),
                    cvar_95: sanitize_opt_f64(Some(ts.cvar_95)),
                    skew: sanitize_opt_f64(Some(ts.skew)),
                    beta: sanitize_opt_f64(Some(ts.beta)),
                    jensen_alpha_ann: sanitize_opt_f64(Some(ts.jensen_alpha_ann)),
                    up_capture: sanitize_opt_f64(Some(ts.up_capture_monthly)),
                    down_capture: sanitize_opt_f64(Some(ts.down_capture_monthly)),
                    cash_p90: sanitize_opt_f64(Some(ts.cash_p90)),
                    ret_per_turnover_bps: sanitize_opt_f64(Some(ts.ret_per_turnover_bps)),
                    n_eff: if is_bm {
                        None
                    } else {
                        sanitize_opt_f64(item.n_eff)
                    },
                    dsr_cum: if is_bm {
                        None
                    } else {
                        sanitize_opt_f64(item.dsr_cum)
                    },
                })
            } else {
                None
            };

            BacktestComparisonRow {
                strategy: name.to_string(),
                start_date,
                end_date,
                active_days: item.active_days,
                total_return: sanitize_opt_f64(item.total_return),
                ann_return: sanitize_opt_f64(item.ann_return),
                ann_vol: sanitize_opt_f64(item.ann_vol),
                sharpe: sanitize_opt_f64(item.sharpe),
                dsr,
                max_drawdown: sanitize_opt_f64(item.max_drawdown),
                calmar: sanitize_opt_f64(item.calmar),
                avg_daily_turnover_1way: item.avg_daily_turnover_1way,
                avg_daily_turnover_2way: item.avg_daily_turnover_2way,
                excess_ann_return,
                tracking_error,
                info_ratio,
                pm,
            }
        };

    let mut rows = Vec::with_capacity(entries.len() + usize::from(has_benchmark));
    for item in entries {
        rows.push(build_row(&item.name, item, false));
    }
    if let Some((bm_name, bm)) = benchmark {
        rows.push(build_row(bm_name, bm, true));
    }

    BacktestComparisonTable {
        has_benchmark,
        detail: detail.to_string(),
        columns,
        rows,
    }
}

/// Render a `BacktestComparisonTable` as Jupyter-ready HTML.
pub fn render_backtest_comparison_html(table: &BacktestComparisonTable) -> String {
    if table.rows.is_empty() {
        return "<div><i>Empty BacktestComparison</i></div>".to_string();
    }

    let mut th = String::new();
    for c in &table.columns {
        let align = if c == "strategy" { "left" } else { "right" };
        th.push_str(&format!(
            "<th style='padding:6px 10px;text-align:{align};border-bottom:2px solid #cbd5e1;background:#f8fafc;'>{}</th>",
            html_escape(c)
        ));
    }

    let fmt_opt = |col: &str, v: Option<f64>, is_pct: bool| -> String {
        match v.filter(|x| x.is_finite()) {
            None => "—".to_string(),
            Some(f) => {
                if is_pct {
                    if col.contains("return") {
                        format!("{:+.2}%", f * 100.0)
                    } else {
                        format!("{:.2}%", f * 100.0)
                    }
                } else {
                    format!("{f:.3}")
                }
            }
        }
    };

    let mut body = String::new();
    for (i, r) in table.rows.iter().enumerate() {
        let bg = if i % 2 == 0 { "#ffffff" } else { "#f8fafc" };
        body.push_str(&format!("<tr style='background:{bg};'>"));
        for c in &table.columns {
            let align = if c == "strategy" { "left" } else { "right" };
            let cell = match c.as_str() {
                "strategy" => format!("<b>{}</b>", html_escape(&r.strategy)),
                "start_date" => html_escape(&r.start_date),
                "end_date" => html_escape(&r.end_date),
                "active_days" => r.active_days.to_string(),
                "total_return" => fmt_opt(c, r.total_return, true),
                "ann_return" => fmt_opt(c, r.ann_return, true),
                "ann_vol" => fmt_opt(c, r.ann_vol, true),
                "sharpe" => fmt_opt(c, r.sharpe, false),
                "dsr" => fmt_opt(c, r.dsr, false),
                "max_drawdown" => fmt_opt(c, r.max_drawdown, true),
                "calmar" => fmt_opt(c, r.calmar, false),
                "avg_daily_turnover_1way" => fmt_opt(c, Some(r.avg_daily_turnover_1way), true),
                "avg_daily_turnover_2way" => fmt_opt(c, Some(r.avg_daily_turnover_2way), true),
                "excess_ann_return" => fmt_opt(c, r.excess_ann_return, true),
                "tracking_error" => fmt_opt(c, r.tracking_error, true),
                "info_ratio" => fmt_opt(c, r.info_ratio, false),
                "monthly_active_win_rate" => fmt_opt(
                    c,
                    r.pm.as_ref().and_then(|p| p.monthly_active_win_rate),
                    true,
                ),
                "max_underwater_days" => {
                    r.pm.as_ref()
                        .and_then(|p| p.max_underwater_days)
                        .map(|v| format!("{}", v.round() as i64))
                        .unwrap_or_else(|| "—".to_string())
                }
                "ex_best_5_sharpe" => {
                    fmt_opt(c, r.pm.as_ref().and_then(|p| p.ex_best_5_sharpe), false)
                }
                "cvar_95" => fmt_opt(c, r.pm.as_ref().and_then(|p| p.cvar_95), true),
                "skew" => fmt_opt(c, r.pm.as_ref().and_then(|p| p.skew), false),
                "beta" => fmt_opt(c, r.pm.as_ref().and_then(|p| p.beta), false),
                "jensen_alpha_ann" => {
                    fmt_opt(c, r.pm.as_ref().and_then(|p| p.jensen_alpha_ann), true)
                }
                "up_capture" => fmt_opt(c, r.pm.as_ref().and_then(|p| p.up_capture), false),
                "down_capture" => fmt_opt(c, r.pm.as_ref().and_then(|p| p.down_capture), false),
                "cash_p90" => fmt_opt(c, r.pm.as_ref().and_then(|p| p.cash_p90), true),
                "ret_per_turnover_bps" => {
                    fmt_opt(c, r.pm.as_ref().and_then(|p| p.ret_per_turnover_bps), false)
                }
                _ => "—".to_string(),
            };
            body.push_str(&format!(
                "<td style='padding:5px 10px;text-align:{align};border-bottom:1px solid #e2e8f0;'>{cell}</td>"
            ));
        }
        body.push_str("</tr>");
    }

    format!(
        "<div style='overflow-x:auto;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;font-size:12.5px;'>\
         <div style='font-weight:700;margin-bottom:4px;color:#0f172a;'>BacktestComparison ({} curves)</div>\
         <table style='border-collapse:collapse;border:1px solid #cbd5e1;'><thead><tr>{th}</tr></thead>\
         <tbody>{body}</tbody></table></div>",
        table.rows.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_backtest_renormalizes_and_uses_t2_summary() {
        let dates = vec![
            "2024-01-02".to_string(),
            "2024-01-03".to_string(),
            "2024-01-04".to_string(),
            "2024-01-05".to_string(),
        ];
        let nav = vec![1.0, 1.1, 1.21, 1.089];
        let returns = vec![0.0, 0.10, 0.10, -0.10];
        let pnl = vec![0.0, 0.10, 0.11, -0.121];
        let tv = vec![1.0, 0.2, 0.4, 0.3];

        let out = slice_backtest(
            &dates,
            &nav,
            &returns,
            &pnl,
            &tv,
            "2024-01-03",
            Some("2024-01-05"),
            true,
        )
        .expect("slice succeeds");

        assert_eq!(out.dates, vec!["2024-01-03", "2024-01-04", "2024-01-05"]);
        assert!((out.nav[0] - 1.0).abs() < 1e-12);
        assert!((out.nav[1] - 1.1).abs() < 1e-12);
        assert!((out.nav[2] - 0.99).abs() < 1e-12);
        assert_eq!(out.returns, vec![0.0, 0.10, -0.10]);
        assert_eq!(out.summary.active_days, 2);
        assert!((out.summary.total_return - (-0.01)).abs() < 1e-12);
        assert!((out.avg_daily_turnover_2way - 0.35).abs() < 1e-12);
        assert!((out.avg_daily_turnover_1way - 0.175).abs() < 1e-12);
    }

    #[test]
    fn drawdown_series_matches_running_peak() {
        let dd = compute_drawdown(&[1.0, 1.2, 0.9, 1.1, 1.3]);
        assert!((dd[0] - 0.0).abs() < 1e-12);
        assert!((dd[1] - 0.0).abs() < 1e-12);
        assert!((dd[2] - (-0.25)).abs() < 1e-12);
        assert!((dd[3] - (1.1 / 1.2 - 1.0)).abs() < 1e-12);
        assert!((dd[4] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn quantile_scoreboard_sorts_and_renders_html() {
        let mut d1 = BTreeMap::new();
        d1.insert(1, Some(0.05));
        d1.insert(5, Some(0.03));
        let mut d2 = BTreeMap::new();
        d2.insert(1, Some(-0.08));
        d2.insert(5, Some(-0.04));

        let inputs = vec![
            QuantileFactorInput {
                factor: "f_pos".into(),
                mean_ic: Some(0.05),
                ann_icir: Some(1.2),
                hac_t: Some(2.5),
                win_rate: Some(0.6),
                has_oos: true,
                is_ic: Some(0.04),
                oos_ic: Some(0.06),
                ic_decay: d1,
                ls_ann_ret: Some(0.15),
                ls_sharpe: Some(1.5),
                ls_mdd: Some(-0.08),
                top_ann_ret: Some(0.10),
                top_sharpe: Some(1.1),
                top_mdd: Some(-0.05),
                mono: Some(0.9),
                has_mr: false,
                mr_pvalue: None,
                rank_autocorr: Some(0.8),
                bh_q_cum: None,
                by_q_cum: None,
            },
            QuantileFactorInput {
                factor: "f_neg".into(),
                mean_ic: Some(-0.08),
                ann_icir: Some(-2.1),
                hac_t: Some(-3.1),
                win_rate: Some(0.35),
                has_oos: true,
                is_ic: Some(-0.07),
                oos_ic: Some(-0.09),
                ic_decay: d2,
                ls_ann_ret: Some(-0.2),
                ls_sharpe: Some(-1.8),
                ls_mdd: Some(-0.25),
                top_ann_ret: Some(-0.12),
                top_sharpe: Some(-1.2),
                top_mdd: Some(-0.18),
                mono: Some(-0.85),
                has_mr: false,
                mr_pvalue: None,
                rank_autocorr: Some(0.75),
                bh_q_cum: None,
                by_q_cum: None,
            },
        ];

        let tbl = build_quantile_scoreboard(&inputs, "ann_icir", false, false).unwrap();
        assert_eq!(tbl.rows[0].factor, "f_pos");
        assert!(tbl.columns.contains(&"ic_h1".to_string()));
        assert!(tbl.columns.contains(&"is_ic".to_string()));
        let html = render_quantile_scoreboard_html(&tbl);
        assert!(html.contains("<table"));
        assert!(html.contains("f_pos"));

        let tbl_abs = build_quantile_scoreboard(&inputs, "ann_icir", false, true).unwrap();
        assert_eq!(tbl_abs.rows[0].factor, "f_neg");
    }

    #[test]
    fn comparison_table_computes_excess_metrics() {
        let dates = vec![
            "2024-01-02".to_string(),
            "2024-01-03".to_string(),
            "2024-01-04".to_string(),
            "2024-01-05".to_string(),
        ];
        let strat = BacktestCurveMetricsInput {
            name: "s1".into(),
            dates: dates.clone(),
            returns: vec![0.0, 0.02, 0.01, 0.03],
            active_days: 3,
            total_return: Some(0.06),
            ann_return: Some(0.20),
            ann_vol: Some(0.15),
            sharpe: Some(1.33),
            max_drawdown: Some(-0.02),
            calmar: Some(10.0),
            avg_daily_turnover_1way: 0.1,
            avg_daily_turnover_2way: 0.2,
            turnover_1way_series: None,
            cash_ratio_series: None,
            n_holdings_series: None,
            n_eff: None,
            dsr_cum: None,
        };
        let bm = BacktestCurveMetricsInput {
            name: "Benchmark".into(),
            dates,
            returns: vec![0.0, 0.01, 0.01, 0.01],
            active_days: 3,
            total_return: Some(0.03),
            ann_return: Some(0.10),
            ann_vol: Some(0.05),
            sharpe: Some(2.0),
            max_drawdown: Some(0.0),
            calmar: Some(0.0),
            avg_daily_turnover_1way: 0.01,
            avg_daily_turnover_2way: 0.02,
            turnover_1way_series: None,
            cash_ratio_series: None,
            n_holdings_series: None,
            n_eff: None,
            dsr_cum: None,
        };
        let tbl = build_backtest_comparison_table(&[strat], Some(("Benchmark", &bm)));
        assert_eq!(tbl.rows.len(), 2);
        assert!(tbl.rows[0].excess_ann_return.unwrap() > 0.0);
        assert!(tbl.rows[0].tracking_error.unwrap() > 0.0);
        assert!(tbl.rows[0].info_ratio.unwrap() > 0.0);
        assert_eq!(tbl.rows[1].info_ratio, Some(0.0));
        let html = render_backtest_comparison_html(&tbl);
        assert!(html.contains("BacktestComparison (2 curves)"));
    }

    #[test]
    fn execution_spec_fingerprint_tracks_contract_multiplier_and_min_commission() {
        let base = ExecutionSpec::default();
        assert!(base.contract_multiplier.is_none());
        assert_eq!(base.min_commission, 0.0);

        let with_mult = ExecutionSpec {
            contract_multiplier: Some(ContractMultiplierSpec::Scalar(300.0)),
            ..base.clone()
        };
        let with_min_comm = ExecutionSpec {
            min_commission: 5.0,
            ..base.clone()
        };
        assert_ne!(base.fingerprint(), with_mult.fingerprint());
        assert_ne!(base.fingerprint(), with_min_comm.fingerprint());
        assert_ne!(with_mult.fingerprint(), with_min_comm.fingerprint());
    }

    #[test]
    fn resolve_contract_multipliers_handles_scalar_map_field_and_fail_closed() {
        let codes = vec![
            "cu2405".to_string(),
            "IF2306.CFX".to_string(),
            "RB2410".to_string(),
        ];

        assert_eq!(
            resolve_contract_multipliers(&None, &codes, None).unwrap(),
            None
        );

        assert_eq!(
            resolve_contract_multipliers(&Some(ContractMultiplierSpec::Scalar(10.0)), &codes, None)
                .unwrap(),
            Some(vec![10.0, 10.0, 10.0])
        );
        assert!(
            resolve_contract_multipliers(&Some(ContractMultiplierSpec::Scalar(0.0)), &codes, None)
                .is_err()
        );
        assert!(
            resolve_contract_multipliers(
                &Some(ContractMultiplierSpec::Scalar(f64::NAN)),
                &codes,
                None
            )
            .is_err()
        );

        let mut map = BTreeMap::new();
        map.insert("cu".to_string(), 5.0);
        map.insert("if".to_string(), 300.0);
        map.insert("RB2410".to_string(), 10.0);
        let resolved_map = resolve_contract_multipliers(
            &Some(ContractMultiplierSpec::Map(map.clone())),
            &codes,
            None,
        )
        .unwrap();
        assert_eq!(resolved_map, Some(vec![5.0, 300.0, 10.0]));

        // Missing symbol in map fails closed.
        let missing_codes = vec!["cu2405".to_string(), "AU2406".to_string()];
        assert!(
            resolve_contract_multipliers(
                &Some(ContractMultiplierSpec::Map(map)),
                &missing_codes,
                None
            )
            .is_err()
        );

        // Field mode: panel with trailing NaN falls back to last finite value per asset.
        let panel_vals = [
            5.0,
            300.0,
            10.0, // row 0
            f64::NAN,
            300.0,
            12.0, // row 1
        ];
        let resolved_field = resolve_contract_multipliers(
            &Some(ContractMultiplierSpec::Field("multiplier".to_string())),
            &codes,
            Some(&panel_vals),
        )
        .unwrap();
        assert_eq!(resolved_field, Some(vec![5.0, 300.0, 12.0]));

        // Field mode with non-positive or all-NaN fails closed.
        assert!(
            resolve_contract_multipliers(
                &Some(ContractMultiplierSpec::Field("multiplier".to_string())),
                &codes,
                Some(&[5.0, 0.0, 10.0])
            )
            .is_err()
        );
        assert!(
            resolve_contract_multipliers(
                &Some(ContractMultiplierSpec::Field("multiplier".to_string())),
                &codes,
                None
            )
            .is_err()
        );
    }
}
