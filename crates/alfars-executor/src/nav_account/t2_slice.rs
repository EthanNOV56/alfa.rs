//! Pure stateless date-serial T2 matrix execution slice kernels (ADR-020 Stage 1a).
//!
//! Zero legacy dependencies: consumes flat row-major slices (`w`, `close`,
//! `execution_price`, `tradable_state`), `MatrixCostDecl`, `RebalanceSchedule`,
//! and `TradableState`.

use crate::cost::MatrixCostDecl;
use crate::error::ExecError;
use crate::nav_account::RebalanceSchedule;
use crate::tradability::TradableState;

/// ΣW = 1 assembly tolerance: relative 1e-6 against target 1.
const SIGMA_W_REL_TOL: f64 = 1e-6;

/// Sizing-price timing mode for stateless T2 long-only slice execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum T2SizingMode {
    FixedAtDecision,
    ContinuousSizing,
}

/// T2 kernel output: three series of length `n`. `ret` = daily return per unit
/// invested market value; `pnl` = account-level daily PnL per unit booksize;
/// `turnover` = double-sided daily turnover (full turnover = 2).
#[derive(Debug, Clone, PartialEq)]
pub struct SerialMatrixOutput {
    pub ret: Vec<f64>,
    pub pnl: Vec<f64>,
    pub turnover: Vec<f64>,
}

/// Single-pass gross+net companion output for long-only T2 quantile backtests:
/// `net` is bit-identical to `serial_matrix_t2_slice`, while `gross_ret`/`gross_pnl`
/// are bit-identical to a zero-cost run.
#[derive(Debug, Clone, PartialEq)]
pub struct SerialMatrixGrossNetOutput {
    pub net: SerialMatrixOutput,
    pub gross_ret: Vec<f64>,
    pub gross_pnl: Vec<f64>,
}

/// Strict signed-factor execution-row no-execution reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum NoExecutionReason {
    UpstreamLag,
    FormationWarmup,
}

/// Formation state carried by execution-weight panels; the executor validates
/// it and never infers warmup from numeric weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WeightRowState {
    NoExecution(NoExecutionReason),
    Active,
}

/// Fixed-capital additive return caliber for signed T2 execution.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FixedBooksizeAdditive {
    pub booksize: f64,
}

/// Minimal lossless numeric carrier owned by the signed T2 slice kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct SignedFactorKernelOutput {
    pub normalized_wealth: Vec<f64>,
    pub returns: Vec<f64>,
    pub holding_pnl: Vec<f64>,
    pub trade_pnl: Vec<f64>,
    pub gross_pnl: Vec<f64>,
    pub commission: Vec<f64>,
    pub slippage: Vec<f64>,
    pub net_pnl: Vec<f64>,
    pub executed_turnover: Vec<f64>,
    pub executed_delta: Vec<f64>,
    pub ending_position: Vec<f64>,
    pub target_exposure: Vec<f64>,
    pub realized_exposure: Vec<f64>,
    pub unexecuted_target_residual_exposure: Vec<f64>,
}

fn exec_vec<T>(capacity: usize, name: &str) -> Result<Vec<T>, ExecError> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|_| {
        ExecError::ResourceLimit(format!("{name} allocation failed for {capacity} items"))
    })?;
    Ok(values)
}

fn exec_filled<T: Clone>(length: usize, value: T, name: &str) -> Result<Vec<T>, ExecError> {
    let mut values = exec_vec(length, name)?;
    values.resize(length, value);
    Ok(values)
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal signed-factor validator checks all flat input slices, mode, and shape invariants"
)]
fn validate_signed_factor_inputs_with_mode(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    caliber: FixedBooksizeAdditive,
    strict_sleeves: bool,
) -> Result<usize, ExecError> {
    if n == 0 || n_assets == 0 {
        return Err(ExecError::Internal(
            "serial_matrix signed factor: empty axes".into(),
        ));
    }
    let cells = n
        .checked_mul(n_assets)
        .ok_or_else(|| ExecError::Internal("serial_matrix signed factor: D*N overflow".into()))?;
    for (role, len) in [
        ("weights", w.len()),
        ("close", close.len()),
        ("execution_price", execution_price.len()),
        ("tradable_state", tradable_state.len()),
    ] {
        if len != cells {
            return Err(ExecError::Internal(format!(
                "serial_matrix signed factor: {role} has {len} cells, expected {cells}"
            )));
        }
    }
    if row_states.len() != n {
        return Err(ExecError::Internal(format!(
            "serial_matrix signed factor: row_states has {} rows, expected {n}",
            row_states.len()
        )));
    }
    let booksize = caliber.booksize;
    if !booksize.is_finite() || booksize <= 0.0 {
        return Err(ExecError::Internal(format!(
            "serial_matrix signed factor: booksize must be finite positive (got {booksize})"
        )));
    }
    for (name, value) in [
        ("buy_fee", cost.buy_fee),
        ("sell_fee", cost.sell_fee),
        ("buy_slippage", cost.buy_slippage),
        ("sell_slippage", cost.sell_slippage),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(ExecError::Internal(format!(
                "serial_matrix signed factor: {name} must be finite non-negative (got {value})"
            )));
        }
    }

    if !strict_sleeves {
        for (t, row) in w.chunks_exact(n_assets).enumerate() {
            for (i, value) in row.iter().enumerate() {
                if !value.is_finite() {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed general: weight must be finite (t={t}, i={i})"
                    )));
                }
            }
        }
        return Ok(cells);
    }

    if row_states[0] != WeightRowState::NoExecution(NoExecutionReason::UpstreamLag) {
        return Err(ExecError::Internal(
            "serial_matrix signed factor: row 0 must be UpstreamLag".into(),
        ));
    }
    let mut active_seen = false;
    for (t, (row, state)) in w.chunks_exact(n_assets).zip(row_states.iter()).enumerate() {
        match state {
            WeightRowState::NoExecution(reason) => {
                if active_seen {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: non-active row after first Active (t={t}, reason={reason:?})"
                    )));
                }
                if row.iter().any(|value| *value != 0.0) {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: no-execution row must be exact zero (t={t})"
                    )));
                }
            }
            WeightRowState::Active => {
                active_seen = true;
                let mut positive = 0.0;
                let mut negative = 0.0;
                for (i, value) in row.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(ExecError::Internal(format!(
                            "serial_matrix signed factor: weight must be finite (t={t}, i={i})"
                        )));
                    }
                    if *value > 0.0 {
                        positive += value;
                    } else if *value < 0.0 {
                        negative += value;
                    }
                }
                if (positive - 1.0).abs() > SIGMA_W_REL_TOL
                    || (negative + 1.0).abs() > SIGMA_W_REL_TOL
                {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: active row requires +1/-1 sleeves within 1e-6 (t={t}, positive={positive}, negative={negative})"
                    )));
                }
            }
        }
    }
    if !active_seen {
        return Err(ExecError::Internal(
            "serial_matrix signed factor: at least one Active row is required".into(),
        ));
    }

    Ok(cells)
}

/// Explicit-weights strict signed factor route with optional per-day PIT cost schedule,
/// `RebalanceSchedule`, and `skip_rebalance` cadence mask.
#[allow(
    clippy::too_many_arguments,
    reason = "stateless T2 signed-factor writeoff kernel preserves flat slice-based ABI"
)]
pub fn serial_matrix_signed_factor_writeoff_with_schedule_and_skip(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    schedule: &RebalanceSchedule,
    caliber: FixedBooksizeAdditive,
    skip_rebalance: Option<&[bool]>,
) -> Result<SignedFactorKernelOutput, ExecError> {
    serial_matrix_signed_factor_core(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        schedule,
        caliber,
        true,
        skip_rebalance,
    )
}

/// Generalized signed T2 write-off kernel supporting arbitrary finite gross/net
/// weights, interior flat rows, and an optional `skip_rebalance` cadence mask.
#[allow(
    clippy::too_many_arguments,
    reason = "stateless signed-general writeoff kernel preserves flat slice-based ABI"
)]
pub fn serial_matrix_signed_general_writeoff(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    schedule: &RebalanceSchedule,
    caliber: FixedBooksizeAdditive,
    skip_rebalance: Option<&[bool]>,
) -> Result<SignedFactorKernelOutput, ExecError> {
    serial_matrix_signed_factor_core(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        schedule,
        caliber,
        false,
        skip_rebalance,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal signed-factor serial kernel threads flat market/weight/state slices directly"
)]
fn serial_matrix_signed_factor_core(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    schedule: &RebalanceSchedule,
    caliber: FixedBooksizeAdditive,
    strict_sleeves: bool,
    skip_rebalance: Option<&[bool]>,
) -> Result<SignedFactorKernelOutput, ExecError> {
    if let RebalanceSchedule::Sparse { threshold } = schedule
        && (!threshold.is_finite() || *threshold < 0.0)
    {
        return Err(ExecError::Internal(format!(
            "serial_matrix signed factor: sparse threshold must be finite non-negative (got {threshold})"
        )));
    }
    if let Some(skip) = skip_rebalance
        && skip.len() != n
    {
        return Err(ExecError::Internal(format!(
            "serial_matrix signed factor: skip_rebalance has {} rows, expected {n}",
            skip.len()
        )));
    }
    let cells = validate_signed_factor_inputs_with_mode(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        caliber,
        strict_sleeves,
    )?;
    if let Some(day_schedule) = daily_costs {
        if day_schedule.len() != n {
            return Err(ExecError::Internal(format!(
                "serial_matrix signed factor: daily_costs has {} rows, expected {n}",
                day_schedule.len()
            )));
        }
        for (t, day_cost) in day_schedule.iter().enumerate() {
            for (name, value) in [
                ("buy_fee", day_cost.buy_fee),
                ("sell_fee", day_cost.sell_fee),
                ("buy_slippage", day_cost.buy_slippage),
                ("sell_slippage", day_cost.sell_slippage),
            ] {
                if !value.is_finite() || value < 0.0 {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: daily_costs[{t}].{name} must be finite non-negative (got {value})"
                    )));
                }
            }
        }
    }
    let booksize = caliber.booksize;
    let mut normalized_wealth = exec_filled(n, 1.0, "normalized wealth")?;
    let mut returns = exec_filled(n, 0.0, "returns")?;
    let mut holding_pnl = exec_filled(n, 0.0, "holding PnL")?;
    let mut trade_pnl = exec_filled(n, 0.0, "trade PnL")?;
    let mut gross_pnl = exec_filled(n, 0.0, "gross PnL")?;
    let mut commission = exec_filled(n, 0.0, "commission")?;
    let mut slippage = exec_filled(n, 0.0, "slippage")?;
    let mut net_pnl = exec_filled(n, 0.0, "net PnL")?;
    let mut executed_turnover = exec_filled(n, 0.0, "executed turnover")?;
    let mut executed_delta = exec_filled(cells, 0.0, "executed delta")?;
    let mut ending_position = exec_filled(cells, 0.0, "ending position")?;
    let mut target_exposure = exec_filled(cells, 0.0, "target exposure")?;
    let mut realized_exposure = exec_filled(cells, 0.0, "realized exposure")?;
    let mut residual_exposure = exec_filled(cells, 0.0, "residual exposure")?;
    let mut position = exec_filled(n_assets, 0.0, "position state")?;
    let mut last_real_mark = exec_filled(n_assets, None::<f64>, "last-real marks")?;
    let mut requested_target = exec_filled(n_assets, 0.0, "requested target")?;
    let mut target = exec_filled(n_assets, 0.0, "target state")?;
    let mut blocked = exec_filled(n_assets, false, "blocked state")?;
    let mut cumulative_return = 0.0;
    let mut prev_active_seen = false;

    for t in 0..n {
        let offset = t * n_assets;
        let w_row = &w[offset..offset + n_assets];
        let close_row = &close[offset..offset + n_assets];
        let execution_row = &execution_price[offset..offset + n_assets];
        let state_row = &tradable_state[offset..offset + n_assets];
        let active = row_states[t] == WeightRowState::Active;

        for i in 0..n_assets {
            requested_target[i] = position[i];
            target[i] = position[i];
            blocked[i] = false;
            let current_real = matches!(
                state_row[i],
                TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown
            );
            if current_real {
                if !close_row[i].is_finite() || close_row[i] <= 0.0 {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: current close must be finite positive (t={t}, i={i})"
                    )));
                }
                if !execution_row[i].is_finite() || execution_row[i] <= 0.0 {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: execution price must be finite positive (t={t}, i={i})"
                    )));
                }
            } else if matches!(state_row[i], TradableState::Suspended)
                && position[i] != 0.0
                && last_real_mark[i].is_none()
            {
                return Err(ExecError::Internal(format!(
                    "serial_matrix signed factor: suspended holding has no prior real mark (t={t}, i={i})"
                )));
            } else if matches!(
                state_row[i],
                TradableState::OutsideParticipation | TradableState::Delisted
            ) && (position[i] != 0.0 || w_row[i] != 0.0)
            {
                let writeoff = matches!(state_row[i], TradableState::Delisted)
                    && w_row[i] == 0.0
                    && position[i] != 0.0
                    && last_real_mark[i].is_some();
                if !writeoff {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: inactive/terminal cell requires exact-zero position and target (t={t}, i={i}, state={:?}, position={}, target_weight={})",
                        state_row[i], position[i], w_row[i]
                    )));
                }
            }
        }

        let skip_today = skip_rebalance.is_some_and(|s| s[t]);
        let act = if !active || skip_today {
            false
        } else {
            let should_act = match schedule {
                RebalanceSchedule::Daily => true,
                RebalanceSchedule::Sparse { threshold } => {
                    if !prev_active_seen {
                        true
                    } else {
                        let prev_w_row = &w[offset - n_assets..offset];
                        let mut row_changed = false;
                        let mut est = 0.0;
                        for i in 0..n_assets {
                            if w_row[i] != prev_w_row[i] {
                                row_changed = true;
                            }
                            let mark = match state_row[i] {
                                TradableState::Suspended | TradableState::Delisted => {
                                    last_real_mark[i].unwrap_or(0.0)
                                }
                                TradableState::OutsideParticipation => 0.0,
                                _ => execution_row[i],
                            };
                            let holding_w = position[i] * mark / booksize;
                            est += (w_row[i] - holding_w).abs();
                        }
                        row_changed || est / 2.0 >= *threshold
                    }
                }
            };
            prev_active_seen = true;
            should_act
        };

        if act {
            for i in 0..n_assets {
                if matches!(state_row[i], TradableState::Suspended) {
                    requested_target[i] = position[i];
                    blocked[i] = true;
                    continue;
                }
                if matches!(
                    state_row[i],
                    TradableState::OutsideParticipation | TradableState::Delisted
                ) {
                    requested_target[i] = 0.0;
                    blocked[i] = true;
                    continue;
                }
                requested_target[i] = booksize * w_row[i] / execution_row[i];
                let raw_delta = requested_target[i] - position[i];
                blocked[i] = (matches!(state_row[i], TradableState::LimitUp) && raw_delta > 0.0)
                    || (matches!(state_row[i], TradableState::LimitDown) && raw_delta < 0.0);
            }

            let mut pinned_long = 0.0;
            let mut pinned_short = 0.0;
            let mut unblocked_long_target = 0.0;
            let mut unblocked_short_target = 0.0;
            let mut target_long_budget = 0.0;
            let mut target_short_budget = 0.0;
            for i in 0..n_assets {
                if w_row[i] > 0.0 {
                    target_long_budget += w_row[i];
                } else if w_row[i] < 0.0 {
                    target_short_budget += -w_row[i];
                }
                let mark = if matches!(
                    state_row[i],
                    TradableState::Suspended | TradableState::Delisted
                ) {
                    last_real_mark[i].unwrap_or(0.0)
                } else {
                    execution_row[i]
                };
                if blocked[i] {
                    let exposure =
                        if position[i] == 0.0 || matches!(state_row[i], TradableState::Delisted) {
                            0.0
                        } else {
                            position[i] * mark / booksize
                        };
                    if exposure > 0.0 {
                        pinned_long += exposure;
                    } else {
                        pinned_short += -exposure;
                    }
                } else if w_row[i] > 0.0 {
                    unblocked_long_target += w_row[i];
                } else if w_row[i] < 0.0 {
                    unblocked_short_target += -w_row[i];
                }
            }
            let (long_budget, short_budget) = if strict_sleeves {
                (1.0, 1.0)
            } else {
                (target_long_budget, target_short_budget)
            };
            let remaining_long = (long_budget - pinned_long).max(0.0);
            let remaining_short = (short_budget - pinned_short).max(0.0);
            let long_scale = if unblocked_long_target > 0.0 {
                remaining_long / unblocked_long_target
            } else {
                0.0
            };
            let short_scale = if unblocked_short_target > 0.0 {
                remaining_short / unblocked_short_target
            } else {
                0.0
            };
            for i in 0..n_assets {
                if blocked[i] {
                    target[i] = position[i];
                } else if w_row[i] > 0.0 {
                    target[i] = booksize * w_row[i] * long_scale / execution_row[i];
                } else if w_row[i] < 0.0 {
                    target[i] = booksize * w_row[i] * short_scale / execution_row[i];
                } else {
                    target[i] = 0.0;
                }
            }
        }

        for i in 0..n_assets {
            if matches!(state_row[i], TradableState::Delisted) {
                if position[i] != 0.0 {
                    let mark = last_real_mark[i].ok_or_else(|| {
                        ExecError::Internal(format!(
                            "serial_matrix signed factor: delisted holding has no last real mark (t={t}, i={i})"
                        ))
                    })?;
                    holding_pnl[t] -= position[i] * mark;
                    position[i] = 0.0;
                }
                executed_delta[offset + i] = 0.0;
                ending_position[offset + i] = 0.0;
                target_exposure[offset + i] = 0.0;
                realized_exposure[offset + i] = 0.0;
                residual_exposure[offset + i] = 0.0;
                continue;
            }
            let mut delta = if act { target[i] - position[i] } else { 0.0 };
            match state_row[i] {
                TradableState::Suspended => delta = 0.0,
                TradableState::LimitUp if delta > 0.0 => delta = 0.0,
                TradableState::LimitDown if delta < 0.0 => delta = 0.0,
                _ => {}
            }
            executed_delta[offset + i] = delta;
            let day_cost = daily_costs.map_or(cost, |schedule| &schedule[t]);
            if delta > 0.0 {
                let notional = delta * execution_row[i];
                commission[t] += notional * day_cost.buy_fee;
                slippage[t] += notional * day_cost.buy_slippage;
            } else if delta < 0.0 {
                let notional = -delta * execution_row[i];
                commission[t] += notional * day_cost.sell_fee;
                slippage[t] += notional * day_cost.sell_slippage;
            }
            if matches!(
                state_row[i],
                TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown
            ) {
                if position[i] != 0.0
                    && let Some(previous) = last_real_mark[i]
                {
                    holding_pnl[t] += position[i] * (close_row[i] - previous);
                }
                trade_pnl[t] += delta * (close_row[i] - execution_row[i]);
                if delta != 0.0 {
                    executed_turnover[t] += (delta * execution_row[i]).abs() / booksize;
                }
                last_real_mark[i] = Some(close_row[i]);
            }
            position[i] += delta;
            ending_position[offset + i] = position[i];

            let effective_mark = match state_row[i] {
                TradableState::Suspended => last_real_mark[i].unwrap_or(0.0),
                TradableState::OutsideParticipation | TradableState::Delisted => 0.0,
                _ => execution_row[i],
            };
            let requested_exposure = if act {
                requested_target[i] * effective_mark / booksize
            } else {
                position[i] * effective_mark / booksize
            };
            let actual_exposure = position[i] * effective_mark / booksize;
            target_exposure[offset + i] = requested_exposure;
            realized_exposure[offset + i] = actual_exposure;
            residual_exposure[offset + i] = requested_exposure - actual_exposure;
        }
        gross_pnl[t] = holding_pnl[t] + trade_pnl[t];
        net_pnl[t] = gross_pnl[t] - commission[t] - slippage[t];
        returns[t] = net_pnl[t] / booksize;
        cumulative_return += returns[t];
        normalized_wealth[t] = 1.0 + cumulative_return;
    }

    Ok(SignedFactorKernelOutput {
        normalized_wealth,
        returns,
        holding_pnl,
        trade_pnl,
        gross_pnl,
        commission,
        slippage,
        net_pnl,
        executed_turnover,
        executed_delta,
        ending_position,
        target_exposure,
        realized_exposure,
        unexecuted_target_residual_exposure: residual_exposure,
    })
}

/// Stateless long-only T2 slice kernel with optional per-day PIT cost schedule
/// and `skip_rebalance` mask.
#[allow(
    clippy::too_many_arguments,
    reason = "stateless T2 long-only slice kernel preserves flat slice-based ABI"
)]
pub fn serial_matrix_t2_slice(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    sizing_mode: T2SizingMode,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
    skip_rebalance: Option<&[bool]>,
) -> Result<SerialMatrixOutput, ExecError> {
    serial_matrix_t2_core(
        w,
        close,
        sizing_price,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        sizing_mode,
        schedule,
        warmup_days,
        epsilon,
        sigma_w_waiver,
        same_day_execution_declared,
        None,
        skip_rebalance,
    )
}

/// Single-pass stateless long-only T2 slice kernel emitting exact gross and net
/// series simultaneously, with optional `skip_rebalance` cadence mask.
#[allow(
    clippy::too_many_arguments,
    reason = "stateless T2 gross+net slice kernel preserves flat slice-based ABI"
)]
pub fn serial_matrix_t2_slice_gross(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    sizing_mode: T2SizingMode,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
    skip_rebalance: Option<&[bool]>,
) -> Result<SerialMatrixGrossNetOutput, ExecError> {
    let mut gross_ret = vec![0.0; n];
    let mut gross_pnl = vec![0.0; n];
    let net = serial_matrix_t2_core(
        w,
        close,
        sizing_price,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        sizing_mode,
        schedule,
        warmup_days,
        epsilon,
        sigma_w_waiver,
        same_day_execution_declared,
        Some((&mut gross_ret, &mut gross_pnl)),
        skip_rebalance,
    )?;
    Ok(SerialMatrixGrossNetOutput {
        net,
        gross_ret,
        gross_pnl,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal T2 serial matrix loop threads flat market/weight/cost/skip slices directly"
)]
fn serial_matrix_t2_core(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    sizing_mode: T2SizingMode,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
    mut gross_out: Option<(&mut Vec<f64>, &mut Vec<f64>)>,
    skip_rebalance: Option<&[bool]>,
) -> Result<SerialMatrixOutput, ExecError> {
    if n == 0 || n_assets == 0 {
        return Err(ExecError::Internal(
            "serial_matrix: empty axes (dates/instruments)".into(),
        ));
    }
    if let Some(skip) = skip_rebalance
        && skip.len() != n
    {
        return Err(ExecError::Internal(format!(
            "serial_matrix: skip_rebalance has {} rows, expected {n}",
            skip.len()
        )));
    }
    let cells = n * n_assets;
    for (role, slice) in [
        ("W", w),
        ("close", close),
        ("execution_price", execution_price),
    ] {
        if slice.len() != cells {
            return Err(ExecError::Internal(format!(
                "serial_matrix: {role} must be n_dates × n_instruments (got {} cells, want {cells})",
                slice.len()
            )));
        }
    }
    if tradable_state.len() != cells {
        return Err(ExecError::Internal(format!(
            "serial_matrix: tradable_state must be n_dates × n_instruments (got {} cells, want {cells})",
            tradable_state.len()
        )));
    }
    let continuous = matches!(sizing_mode, T2SizingMode::ContinuousSizing);
    let sizing_price = match (continuous, sizing_price) {
        (false, Some(s)) => {
            if s.len() != cells {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: sizing_price must be n_dates × n_instruments (got {} cells, want {cells})",
                    s.len()
                )));
            }
            Some(s)
        }
        (false, None) => {
            return Err(ExecError::Internal(
                "serial_matrix: sizing_price is required under FixedAtDecision (E-1)".into(),
            ));
        }
        (true, Some(s)) => {
            if s.len() != cells {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: sizing_price must be n_dates × n_instruments (got {} cells, want {cells})",
                    s.len()
                )));
            }
            Some(s)
        }
        (true, None) => None,
    };
    if let RebalanceSchedule::Sparse { threshold } = schedule
        && (!threshold.is_finite() || *threshold < 0.0)
    {
        return Err(ExecError::Internal(format!(
            "serial_matrix: Sparse threshold must be finite non-negative (got {threshold})"
        )));
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(ExecError::Internal(format!(
            "serial_matrix: epsilon must be finite positive (got {epsilon})"
        )));
    }
    for (name, v) in [
        ("buy_fee", cost.buy_fee),
        ("sell_fee", cost.sell_fee),
        ("buy_slippage", cost.buy_slippage),
        ("sell_slippage", cost.sell_slippage),
    ] {
        if !v.is_finite() || v < 0.0 {
            return Err(ExecError::Internal(format!(
                "serial_matrix: {name} must be finite non-negative (got {v})"
            )));
        }
    }
    if let Some(day_schedule) = daily_costs {
        if day_schedule.len() != n {
            return Err(ExecError::Internal(format!(
                "serial_matrix: daily_costs has {} rows, expected {n}",
                day_schedule.len()
            )));
        }
        for (t, day_cost) in day_schedule.iter().enumerate() {
            for (name, v) in [
                ("buy_fee", day_cost.buy_fee),
                ("sell_fee", day_cost.sell_fee),
                ("buy_slippage", day_cost.buy_slippage),
                ("sell_slippage", day_cost.sell_slippage),
            ] {
                if !v.is_finite() || v < 0.0 {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix: daily_costs[{t}].{name} must be finite non-negative (got {v})"
                    )));
                }
            }
        }
    }
    let eff_warmup = if same_day_execution_declared {
        warmup_days
    } else {
        warmup_days.max(1)
    };
    for (t, row) in w.chunks_exact(n_assets).enumerate() {
        let mut sum = 0.0;
        let mut nonzero = 0usize;
        for (i, v) in row.iter().enumerate() {
            if v.is_nan() {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: W missing = Err, never filled (t={t}, i={i})"
                )));
            }
            if !v.is_finite() || *v < 0.0 {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: W must be finite non-negative under long-only (t={t}, i={i}, got {v})"
                )));
            }
            if *v != 0.0 {
                nonzero += 1;
            }
            sum += v;
        }
        if t < eff_warmup {
            if nonzero > 0 {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: nonzero W row inside the no-execution span (t={t}, {nonzero} nonzero cells; exact-0.0 required — unlagged/lookahead-shaped upstream panel, cr-071a R3-c)"
                )));
            }
        } else if !sigma_w_waiver
            && !skip_rebalance.is_some_and(|s| s[t])
            && (sum - 1.0).abs() > SIGMA_W_REL_TOL
        {
            return Err(ExecError::Internal(format!(
                "serial_matrix: ΣW[t] = 1 required within relative 1e-6 (t={t}, ΣW={sum}); a time-varying ΣW requires the declared waiver (E-8)"
            )));
        }
    }
    let close_f = forward_fill(close, close, n, n_assets, "close")?;
    let exec_f = forward_fill(execution_price, close, n, n_assets, "execution_price")?;
    let sizing_f = match sizing_price {
        Some(s) if !continuous => forward_fill(s, close, n, n_assets, "sizing_price")?,
        _ => exec_f.clone(),
    };

    const BOOKSIZE: f64 = 1.0;
    let mut ret = vec![0.0; n];
    let mut pnl = vec![0.0; n];
    let mut turnover = vec![0.0; n];
    let mut position = vec![0.0; n_assets];
    let mut equity_prev = 0.0;
    let mut delta = vec![0.0; n_assets];
    let mut holding_w = vec![0.0; n_assets];
    let mut blocked = vec![false; n_assets];
    for t in 0..n {
        let row = t * n_assets;
        let w_row = &w[row..row + n_assets];
        let s_row = &sizing_f[row..row + n_assets];
        let x_row = &exec_f[row..row + n_assets];
        let c_row = &close_f[row..row + n_assets];
        let st_row = &tradable_state[row..row + n_assets];

        let mut equity_sizing = 0.0;
        for i in 0..n_assets {
            equity_sizing += position[i] * s_row[i];
        }
        if equity_sizing == 0.0 || sigma_w_waiver {
            equity_sizing = BOOKSIZE;
        }
        for i in 0..n_assets {
            holding_w[i] = position[i] * s_row[i] / equity_sizing;
        }

        let skip_today = skip_rebalance.is_some_and(|s| s[t]);
        let act = if skip_today {
            false
        } else {
            match schedule {
                RebalanceSchedule::Daily => true,
                RebalanceSchedule::Sparse { threshold } => {
                    if t == 0 {
                        true
                    } else {
                        let prev_row = &w[row - n_assets..row];
                        let mut row_changed = false;
                        let mut est = 0.0;
                        for i in 0..n_assets {
                            if w_row[i] != prev_row[i] {
                                row_changed = true;
                            }
                            est += (w_row[i] - holding_w[i]).abs();
                        }
                        row_changed || est / 2.0 >= *threshold
                    }
                }
            }
        };

        for d in delta.iter_mut() {
            *d = 0.0;
        }
        if act {
            for i in 0..n_assets {
                let raw_delta = w_row[i] * equity_sizing / s_row[i] - position[i];
                blocked[i] = matches!(st_row[i], TradableState::Suspended)
                    || (matches!(st_row[i], TradableState::LimitUp) && raw_delta > 0.0)
                    || (matches!(st_row[i], TradableState::LimitDown) && raw_delta < 0.0);
            }
            let mut h_b = 0.0;
            let mut sum_w_all = 0.0;
            let mut sum_w_tradable = 0.0;
            for i in 0..n_assets {
                sum_w_all += w_row[i];
                if blocked[i] {
                    h_b += holding_w[i];
                } else {
                    sum_w_tradable += w_row[i];
                }
            }
            if sigma_w_waiver && sum_w_all == 0.0 {
                for i in 0..n_assets {
                    if blocked[i] {
                        continue;
                    }
                    if position[i] != 0.0 {
                        delta[i] = -position[i];
                    }
                }
            } else {
                let scale = (sum_w_all - h_b) / sum_w_tradable;
                if sum_w_tradable != 0.0 && scale > 0.0 {
                    for i in 0..n_assets {
                        if blocked[i] {
                            continue;
                        }
                        let target_shares = w_row[i] * scale * equity_sizing / s_row[i];
                        delta[i] = target_shares - position[i];
                    }
                }
            }
            for i in 0..n_assets {
                match st_row[i] {
                    TradableState::Suspended => delta[i] = 0.0,
                    TradableState::LimitUp if delta[i] > 0.0 => delta[i] = 0.0,
                    TradableState::LimitDown if delta[i] < 0.0 => delta[i] = 0.0,
                    _ => {}
                }
            }
            if t < eff_warmup {
                for d in delta.iter_mut() {
                    *d = 0.0;
                }
            }
        }

        let mut buy_notional = 0.0;
        let mut sell_notional = 0.0;
        for i in 0..n_assets {
            if delta[i] > 0.0 {
                buy_notional += delta[i] * x_row[i];
            } else if delta[i] < 0.0 {
                sell_notional += -delta[i] * x_row[i];
            }
        }
        let day_cost = daily_costs.map_or(cost, |day_schedule| &day_schedule[t]);
        let day_buy_rate = day_cost.buy_fee + day_cost.buy_slippage;
        let day_sell_rate = day_cost.sell_fee + day_cost.sell_slippage;
        let buy_cost = buy_notional * day_buy_rate;
        let sell_cost = sell_notional * day_sell_rate;

        let mut holding_pnl = 0.0;
        if t > 0 {
            let c_prev = &close_f[row - n_assets..row];
            for i in 0..n_assets {
                holding_pnl += position[i] * (c_row[i] - c_prev[i]);
            }
        }
        let mut trade_pnl = 0.0;
        for i in 0..n_assets {
            trade_pnl += delta[i] * (c_row[i] - x_row[i]);
        }
        pnl[t] = holding_pnl + trade_pnl - buy_cost - sell_cost;

        let zero_position = position.iter().all(|p| *p == 0.0);
        let open_asset = if zero_position { BOOKSIZE } else { equity_prev };
        if open_asset < epsilon {
            ret[t] = 0.0;
            turnover[t] = 0.0;
        } else {
            ret[t] = pnl[t] / open_asset;
            let mut traded = 0.0;
            for i in 0..n_assets {
                traded += (delta[i] * x_row[i]).abs();
            }
            turnover[t] = traded / open_asset;
        }

        let mut equity = 0.0;
        for i in 0..n_assets {
            position[i] += delta[i];
            equity += position[i] * c_row[i];
        }
        let gross_pnl_t = holding_pnl + trade_pnl;
        if let Some((gross_ret_buf, gross_pnl_buf)) = gross_out.as_mut() {
            gross_pnl_buf[t] = gross_pnl_t;
            gross_ret_buf[t] = if open_asset < epsilon {
                0.0
            } else {
                gross_pnl_t / open_asset
            };
        }
        equity_prev = equity;
    }
    Ok(SerialMatrixOutput { ret, pnl, turnover })
}

fn forward_fill(
    raw: &[f64],
    close_raw: &[f64],
    n: usize,
    n_assets: usize,
    role: &str,
) -> Result<Vec<f64>, ExecError> {
    let mut out = vec![0.0; n * n_assets];
    for i in 0..n_assets {
        let mut last_close: Option<f64> = None;
        for t in 0..n {
            let o = t * n_assets + i;
            let c = close_raw[o];
            if c.is_nan() {
                // Close gap: the fill source stays at the previous valid close.
            } else if c.is_finite() && c > 0.0 {
                last_close = Some(c);
            } else {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: close must be finite positive when present (t={t}, i={i}, got {c})"
                )));
            }
            let v = raw[o];
            if v.is_nan() {
                out[o] = last_close.ok_or_else(|| {
                    ExecError::Internal(format!(
                        "serial_matrix: {role} gap with no historical close to fill (t={t}, i={i})"
                    ))
                })?;
            } else if v.is_finite() && v > 0.0 {
                out[o] = v;
            } else {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: {role} must be finite positive when present (t={t}, i={i}, got {v})"
                )));
            }
        }
    }
    Ok(out)
}
