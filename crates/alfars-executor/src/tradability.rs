//! Pure-leaf discrete instrument tradability & limit-lock rule evaluation (ADR-015).
//!
//! Strictly zero internal crate dependencies (`tradability ⊥ cost`).

pub use alfars_contracts::trading::exec::TradableState;

/// Limit-lock derivation rule for daily bar/panel tradability evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitRule {
    /// Derive the effective rule from the caller's fee/market regime.
    #[default]
    Auto,
    /// Use explicit `up_limit` / `down_limit` columns only (no PIT ratio fallback).
    ColumnsOnly,
    /// CN convertible-bond PIT limit rule (±20% from 2022-08-01; no limit prior).
    CnCbPit,
    /// CN A-share board- and regime-aware PIT limit rule (10% / 20% / 30%).
    CnAsharePit,
    /// Disable all price-limit locks (retain suspension/volume/tradable guards only).
    None,
}

impl LimitRule {
    /// Parse a canonical `snake_case` string literal.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "auto" => Some(Self::Auto),
            "columns_only" => Some(Self::ColumnsOnly),
            "cn_cb_pit" => Some(Self::CnCbPit),
            "cn_ashare_pit" => Some(Self::CnAsharePit),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// Execution price timing convention controlling intraday limit-lock tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelExecutionPriceKind {
    Open,
    Close,
    Vwap,
}

/// Borrowed row-major `(n_dates × n_assets)` market columns for pure panel tradability evaluation.
#[derive(Debug, Clone, Copy)]
pub struct PanelTradabilityInput<'a> {
    pub n_dates: usize,
    pub n_assets: usize,
    /// Per-date civil `YYYYMMDD` integers (length `n_dates`).
    pub date_ymds: &'a [i64],
    /// Canonical instrument symbols (length `n_assets`, e.g. `"688001.SH"`).
    pub symbols: &'a [String],
    /// Close prices (optional when caller validates execution price only, e.g. intraday step).
    pub close: Option<&'a [f64]>,
    /// Execution prices used for trading availability (length `n_dates * n_assets`).
    pub exec_price: &'a [f64],
    /// Raw (unadjusted) execution prices compared against raw `up_limit` / `down_limit` / `prev_close`.
    pub raw_exec_price: Option<&'a [f64]>,
    /// Optional bar volume column (`<= 0` or non-finite marks `Suspended`).
    pub volume: Option<&'a [f64]>,
    /// Optional explicit suspension flag (`finite && != 0.0` marks `Suspended`).
    pub is_suspended: Option<&'a [f64]>,
    /// Optional explicit tradable flag (`finite && == 0.0` marks `Suspended`).
    pub tradable_flag: Option<&'a [f64]>,
    /// Optional explicit exchange upper-limit price column.
    pub up_limit: Option<&'a [f64]>,
    /// Optional explicit exchange lower-limit price column.
    pub down_limit: Option<&'a [f64]>,
    /// Optional prior-session raw close column for PIT ratio fallback.
    pub prev_close: Option<&'a [f64]>,
    /// Optional intraday high column (used for `Vwap` limit-down lock check).
    pub high: Option<&'a [f64]>,
    /// Optional intraday low column (used for `Vwap` limit-up lock check).
    pub low: Option<&'a [f64]>,
    pub execution_kind: PanelExecutionPriceKind,
    /// Effective (non-`Auto`) limit rule resolved before panel evaluation.
    pub effective_limit_rule: LimitRule,
    /// When `true` and `execution_kind == Vwap`, missing/non-positive `low`/`high` cells
    /// fall back to `raw_exec_price`; when `false`, `Vwap` PIT fallback requires finite `low`/`high`.
    pub vwap_fallback_to_exec: bool,
}

/// Pure buy-permission predicate for a discrete [`TradableState`].
pub const fn tradable_state_can_buy(state: TradableState) -> bool {
    matches!(state, TradableState::Normal | TradableState::LimitDown)
}

/// Pure sell-permission predicate for a discrete [`TradableState`].
pub const fn tradable_state_can_sell(state: TradableState) -> bool {
    matches!(state, TradableState::Normal | TradableState::LimitUp)
}

/// Decode a compact `u8` discriminant (`0..=5`) into [`TradableState`].
pub const fn decode_tradable_state_u8(code: u8) -> Option<TradableState> {
    match code {
        0 => Some(TradableState::Normal),
        1 => Some(TradableState::Suspended),
        2 => Some(TradableState::LimitUp),
        3 => Some(TradableState::LimitDown),
        4 => Some(TradableState::OutsideParticipation),
        5 => Some(TradableState::Delisted),
        _ => None,
    }
}

/// Resolve `LimitRule::Auto` against a caller-supplied non-`Auto` default rule while
/// keeping `tradability` strictly orthogonal to `cost` (`0` internal dependencies).
///
/// Callers with a `FeeSchedule` invoke `resolve_limit_rule_for_schedule` in `nav_account`.
pub const fn resolve_effective_limit_rule(rule: LimitRule, auto_default: LimitRule) -> LimitRule {
    match rule {
        LimitRule::Auto => match auto_default {
            LimitRule::Auto => LimitRule::ColumnsOnly,
            other => other,
        },
        other => other,
    }
}

/// Exact PIT CN A-share board price-limit ratio thresholds `(up_ratio, down_ratio)`
/// including the `0.002` rounding tolerance band.
fn ashare_board_limit_thresholds(symbol: &str, ymd: i64) -> (f64, f64) {
    let code = symbol.split('.').next().unwrap_or(symbol);
    if code.starts_with("688")
        || code.starts_with("689")
        || ((code.starts_with("300") || code.starts_with("301")) && ymd >= 20_200_824)
    {
        (1.198, 0.802)
    } else if code.starts_with('8') || code.starts_with('4') || code.starts_with("920") {
        (1.298, 0.702)
    } else {
        (1.098, 0.902)
    }
}

/// Exact PIT CN convertible-bond daily price-limit ratio thresholds (`None` prior to
/// `2022-08-01`; `Some((1.198, 0.802))` on and after `2022-08-01`).
const fn cn_cb_pit_limit_thresholds(ymd: i64) -> Option<(f64, f64)> {
    if ymd >= 20_220_801 {
        Some((1.198, 0.802))
    } else {
        None
    }
}

/// Derive bar-availability tradable states (`Normal` iff both `close[i]` and `exec_price[i]`
/// are finite strictly positive, else `Suspended`).
pub fn bar_availability_states(close: &[f64], exec_price: &[f64]) -> Vec<TradableState> {
    close
        .iter()
        .zip(exec_price.iter())
        .map(|(c, x)| {
            if c.is_finite() && *c > 0.0 && x.is_finite() && *x > 0.0 {
                TradableState::Normal
            } else {
                TradableState::Suspended
            }
        })
        .collect()
}

/// Evaluate row-major `(n_dates × n_assets)` panel tradable states without I/O.
///
/// Returns `None` if `n_dates.checked_mul(n_assets)` overflows or any provided slice has an
/// inconsistent length; callers convert `None` into their domain shape-mismatch error.
pub fn evaluate_panel_tradability(input: &PanelTradabilityInput<'_>) -> Option<Vec<TradableState>> {
    let cells = input.n_dates.checked_mul(input.n_assets)?;
    if input.date_ymds.len() != input.n_dates
        || input.symbols.len() != input.n_assets
        || input.exec_price.len() != cells
    {
        return None;
    }
    for opt_plane in [
        input.close,
        input.raw_exec_price,
        input.volume,
        input.is_suspended,
        input.tradable_flag,
        input.up_limit,
        input.down_limit,
        input.prev_close,
        input.high,
        input.low,
    ] {
        if let Some(plane) = opt_plane
            && plane.len() != cells
        {
            return None;
        }
    }

    let eff_rule = resolve_effective_limit_rule(input.effective_limit_rule, LimitRule::ColumnsOnly);
    let mut out = Vec::with_capacity(cells);

    for t in 0..input.n_dates {
        let ymd = input.date_ymds.get(t).copied()?;
        let row_off = t * input.n_assets;
        for i in 0..input.n_assets {
            let idx = row_off + i;
            let exec_px = input.exec_price.get(idx).copied()?;
            let x_ok = exec_px.is_finite() && exec_px > 0.0;
            let c_ok = input.close.is_none_or(|c| {
                c.get(idx)
                    .copied()
                    .is_some_and(|v| v.is_finite() && v > 0.0)
            });
            if !c_ok || !x_ok {
                out.push(TradableState::Suspended);
                continue;
            }
            if let Some(vol) = input.volume
                && let Some(v) = vol.get(idx).copied()
                && !(v.is_finite() && v > 0.0)
            {
                out.push(TradableState::Suspended);
                continue;
            }
            if let Some(susp) = input.is_suspended
                && let Some(v) = susp.get(idx).copied()
                && v.is_finite()
                && v != 0.0
            {
                out.push(TradableState::Suspended);
                continue;
            }
            if let Some(trad) = input.tradable_flag
                && let Some(v) = trad.get(idx).copied()
                && v.is_finite()
                && v == 0.0
            {
                out.push(TradableState::Suspended);
                continue;
            }
            if eff_rule == LimitRule::None {
                out.push(TradableState::Normal);
                continue;
            }

            let raw_px_opt = input.raw_exec_price.and_then(|r| r.get(idx).copied());
            if let Some(raw_px) = raw_px_opt
                && raw_px.is_finite()
                && raw_px > 0.0
            {
                if let Some(up) = input.up_limit
                    && let Some(u) = up.get(idx).copied()
                    && u.is_finite()
                    && u > 0.0
                    && raw_px >= u - 1e-6
                {
                    out.push(TradableState::LimitUp);
                    continue;
                }
                if let Some(dn) = input.down_limit
                    && let Some(d) = dn.get(idx).copied()
                    && d.is_finite()
                    && d > 0.0
                    && raw_px <= d + 1e-6
                {
                    out.push(TradableState::LimitDown);
                    continue;
                }
            }

            if matches!(eff_rule, LimitRule::CnCbPit | LimitRule::CnAsharePit)
                && let Some(pc_plane) = input.prev_close
                && let Some(pc) = pc_plane.get(idx).copied()
                && pc.is_finite()
                && pc > 0.0
            {
                let thresholds = match eff_rule {
                    LimitRule::CnCbPit => cn_cb_pit_limit_thresholds(ymd),
                    LimitRule::CnAsharePit => {
                        let sym = input.symbols.get(i).map(String::as_str).unwrap_or("");
                        Some(ashare_board_limit_thresholds(sym, ymd))
                    }
                    _ => None,
                };
                if let Some((up_th, dn_th)) = thresholds {
                    let is_up = match input.execution_kind {
                        PanelExecutionPriceKind::Vwap => {
                            if input.vwap_fallback_to_exec {
                                let test_px = input
                                    .low
                                    .and_then(|lo| lo.get(idx).copied())
                                    .filter(|v| v.is_finite() && *v > 0.0)
                                    .or_else(|| raw_px_opt.filter(|v| v.is_finite() && *v > 0.0));
                                test_px.is_some_and(|v| v >= pc * up_th)
                            } else {
                                input
                                    .low
                                    .and_then(|lo| lo.get(idx).copied())
                                    .is_some_and(|v| v.is_finite() && v >= pc * up_th)
                            }
                        }
                        PanelExecutionPriceKind::Open | PanelExecutionPriceKind::Close => {
                            raw_px_opt.is_some_and(|v| v.is_finite() && v >= pc * up_th)
                        }
                    };
                    if is_up {
                        out.push(TradableState::LimitUp);
                        continue;
                    }
                    let is_dn = match input.execution_kind {
                        PanelExecutionPriceKind::Vwap => {
                            if input.vwap_fallback_to_exec {
                                let test_px = input
                                    .high
                                    .and_then(|hi| hi.get(idx).copied())
                                    .filter(|v| v.is_finite() && *v > 0.0)
                                    .or_else(|| raw_px_opt.filter(|v| v.is_finite() && *v > 0.0));
                                test_px.is_some_and(|v| v <= pc * dn_th)
                            } else {
                                input
                                    .high
                                    .and_then(|hi| hi.get(idx).copied())
                                    .is_some_and(|v| v.is_finite() && v > 0.0 && v <= pc * dn_th)
                            }
                        }
                        PanelExecutionPriceKind::Open | PanelExecutionPriceKind::Close => {
                            raw_px_opt.is_some_and(|v| v.is_finite() && v > 0.0 && v <= pc * dn_th)
                        }
                    };
                    if is_dn {
                        out.push(TradableState::LimitDown);
                        continue;
                    }
                }
            }

            out.push(TradableState::Normal);
        }
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_rule_parse_and_resolution() {
        assert_eq!(LimitRule::parse("auto"), Some(LimitRule::Auto));
        assert_eq!(
            LimitRule::parse("columns_only"),
            Some(LimitRule::ColumnsOnly)
        );
        assert_eq!(LimitRule::parse("cn_cb_pit"), Some(LimitRule::CnCbPit));
        assert_eq!(
            LimitRule::parse("cn_ashare_pit"),
            Some(LimitRule::CnAsharePit)
        );
        assert_eq!(LimitRule::parse("none"), Some(LimitRule::None));
        assert_eq!(LimitRule::parse("invalid"), None);

        assert_eq!(
            resolve_effective_limit_rule(LimitRule::Auto, LimitRule::CnAsharePit),
            LimitRule::CnAsharePit
        );
        assert_eq!(
            resolve_effective_limit_rule(LimitRule::Auto, LimitRule::Auto),
            LimitRule::ColumnsOnly
        );
        assert_eq!(
            resolve_effective_limit_rule(LimitRule::None, LimitRule::CnAsharePit),
            LimitRule::None
        );
    }

    #[test]
    fn board_and_cb_pit_limit_thresholds_exact() {
        // Main board 10%
        assert_eq!(
            ashare_board_limit_thresholds("600000.SH", 20_240_102),
            (1.098, 0.902)
        );
        // STAR Market 20%
        assert_eq!(
            ashare_board_limit_thresholds("688001.SH", 20_190_722),
            (1.198, 0.802)
        );
        // ChiNext pre- vs post-2020-08-24 reform
        assert_eq!(
            ashare_board_limit_thresholds("300750.SZ", 20_200_823),
            (1.098, 0.902)
        );
        assert_eq!(
            ashare_board_limit_thresholds("300750.SZ", 20_200_824),
            (1.198, 0.802)
        );
        // BSE 30%
        assert_eq!(
            ashare_board_limit_thresholds("830799.BJ", 20_240_102),
            (1.298, 0.702)
        );
        assert_eq!(
            ashare_board_limit_thresholds("920001.BJ", 20_240_102),
            (1.298, 0.702)
        );

        // CN CB pre- vs post-2022-08-01 reform
        assert_eq!(cn_cb_pit_limit_thresholds(20_220_731), None);
        assert_eq!(cn_cb_pit_limit_thresholds(20_220_801), Some((1.198, 0.802)));
    }

    #[test]
    fn tradable_state_predicates_and_decode() {
        let cases = [
            (0u8, TradableState::Normal, true, true),
            (1, TradableState::Suspended, false, false),
            (2, TradableState::LimitUp, false, true),
            (3, TradableState::LimitDown, true, false),
            (4, TradableState::OutsideParticipation, false, false),
            (5, TradableState::Delisted, false, false),
        ];
        for (code, st, buy, sell) in cases {
            assert_eq!(decode_tradable_state_u8(code), Some(st));
            assert_eq!(tradable_state_can_buy(st), buy);
            assert_eq!(tradable_state_can_sell(st), sell);
        }
        assert_eq!(decode_tradable_state_u8(6), None);

        let avail = bar_availability_states(&[10.0, f64::NAN, 10.0], &[10.0, 10.0, 0.0]);
        assert_eq!(
            avail,
            vec![
                TradableState::Normal,
                TradableState::Suspended,
                TradableState::Suspended
            ]
        );
    }

    #[test]
    fn evaluate_panel_tradability_precedence_and_vwap_fallback() {
        let syms = vec!["600000.SH".to_string(), "300750.SZ".to_string()];
        // Explicit ST 5% up_limit overrides Main board 10% threshold.
        let st_out = evaluate_panel_tradability(&PanelTradabilityInput {
            n_dates: 1,
            n_assets: 2,
            date_ymds: &[20_240_301],
            symbols: &syms,
            close: Some(&[10.50, 100.0]),
            exec_price: &[10.50, 100.0],
            raw_exec_price: Some(&[10.50, 100.0]),
            volume: Some(&[1000.0, 0.0]),
            is_suspended: None,
            tradable_flag: None,
            up_limit: Some(&[10.50, 120.0]),
            down_limit: Some(&[9.50, 80.0]),
            prev_close: Some(&[10.0, 100.0]),
            high: None,
            low: None,
            execution_kind: PanelExecutionPriceKind::Open,
            effective_limit_rule: LimitRule::CnAsharePit,
            vwap_fallback_to_exec: false,
        })
        .unwrap();
        assert_eq!(
            st_out,
            vec![TradableState::LimitUp, TradableState::Suspended]
        );

        // VWAP PIT fallback with missing low/high: false -> Normal, true -> LimitUp.
        let vwap_strict = evaluate_panel_tradability(&PanelTradabilityInput {
            n_dates: 1,
            n_assets: 2,
            date_ymds: &[20_240_301],
            symbols: &syms,
            close: None,
            exec_price: &[11.0, 115.0],
            raw_exec_price: Some(&[11.0, 115.0]),
            volume: None,
            is_suspended: None,
            tradable_flag: None,
            up_limit: None,
            down_limit: None,
            prev_close: Some(&[10.0, 100.0]),
            high: None,
            low: None,
            execution_kind: PanelExecutionPriceKind::Vwap,
            effective_limit_rule: LimitRule::CnAsharePit,
            vwap_fallback_to_exec: false,
        })
        .unwrap();
        assert_eq!(
            vwap_strict,
            vec![TradableState::Normal, TradableState::Normal]
        );

        let vwap_fallback = evaluate_panel_tradability(&PanelTradabilityInput {
            n_dates: 1,
            n_assets: 2,
            date_ymds: &[20_240_301],
            symbols: &syms,
            close: None,
            exec_price: &[11.0, 115.0],
            raw_exec_price: Some(&[11.0, 115.0]),
            volume: None,
            is_suspended: None,
            tradable_flag: None,
            up_limit: None,
            down_limit: None,
            prev_close: Some(&[10.0, 100.0]),
            high: None,
            low: None,
            execution_kind: PanelExecutionPriceKind::Vwap,
            effective_limit_rule: LimitRule::CnAsharePit,
            vwap_fallback_to_exec: true,
        })
        .unwrap();
        // 600000.SH: 11.0 >= 10.0 * 1.098 -> LimitUp; 300750.SZ post-2020: 115 < 119.8 -> Normal.
        assert_eq!(
            vwap_fallback,
            vec![TradableState::LimitUp, TradableState::Normal]
        );

        // Shape mismatch returns None.
        assert!(
            evaluate_panel_tradability(&PanelTradabilityInput {
                n_dates: 2,
                n_assets: 2,
                date_ymds: &[20_240_301],
                symbols: &syms,
                close: None,
                exec_price: &[10.0; 4],
                raw_exec_price: None,
                volume: None,
                is_suspended: None,
                tradable_flag: None,
                up_limit: None,
                down_limit: None,
                prev_close: None,
                high: None,
                low: None,
                execution_kind: PanelExecutionPriceKind::Open,
                effective_limit_rule: LimitRule::None,
                vwap_fallback_to_exec: false,
            })
            .is_none()
        );
    }
}
