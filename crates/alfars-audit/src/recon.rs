//! Post-trade plan-vs-fills gross reconciliation kernel (ADR-017, lab I-31).
//!
//! Consumes L0b [`alfars_contracts::trading::exec::{Fill, FillStatus}`] directly with
//! zero `alfars-executor` or L2 compute dependencies.

use std::collections::{BTreeMap, BTreeSet};

use alfars_contracts::trading::exec::{Fill, FillStatus};
use serde::{Deserialize, Serialize};

use crate::error::AuditError;

/// Plan target reference row required for gross fill reconciliation and fail-closed
/// reference-price slippage computation (`ref_price = value / quantity`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlanTargetRef {
    pub instrument: u64,
    pub quantity: f64,
    pub value: f64,
}

/// Expected fill projection retained verbatim in [`ExecutionReconcileReport`] for
/// `"reconcile:<json>"` wire compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExpectedFill {
    pub instrument: u64,
    pub qty: f64,
}

/// Immutable post-trade plan-vs-fills reconciliation report.
///
/// Field names, order, and types are 100% wire-identical to legacy
/// `alfars_lab::records::ExecutionReconcileReport` and `PyExecutionReconcileReport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionReconcileReport {
    pub plan_id: String,
    pub expected: Vec<ExpectedFill>,
    pub fills: Vec<Fill>,
    pub expected_qty: f64,
    pub actual_qty: f64,
    pub fill_rate: f64,
    pub slippage_bps: f64,
    pub deviation: f64,
    pub format_version: String,
    pub at: u64,
}

/// Reconciles executed `fills` against planned `targets` under gross aggregation and
/// fail-closed reference-price slippage rules (lab I-31).
pub fn reconcile_plan_fills(
    plan_id: impl Into<String>,
    targets: &[PlanTargetRef],
    fills: Vec<Fill>,
    format_version: impl Into<String>,
    at: u64,
) -> Result<ExecutionReconcileReport, AuditError> {
    let mut expected = Vec::with_capacity(targets.len());
    let mut first_target: BTreeMap<u64, PlanTargetRef> = BTreeMap::new();
    let mut exp_map: BTreeMap<u64, f64> = BTreeMap::new();
    let mut expected_qty = 0.0;

    for target in targets {
        if !target.quantity.is_finite() {
            return Err(AuditError::ValidationFailed);
        }
        expected.push(ExpectedFill {
            instrument: target.instrument,
            qty: target.quantity,
        });
        first_target.entry(target.instrument).or_insert(*target);
        *exp_map.entry(target.instrument).or_insert(0.0) += target.quantity;
        expected_qty += target.quantity.abs();
    }

    let mut act_map: BTreeMap<u64, f64> = BTreeMap::new();
    let mut actual_qty = 0.0;
    let mut slip_num = 0.0;
    let mut slip_den = 0.0;

    for fill in &fills {
        if !matches!(fill.status, FillStatus::Filled | FillStatus::Partial { .. }) {
            continue;
        }
        if !fill.filled_qty.is_finite() || !fill.price.is_finite() {
            return Err(AuditError::ValidationFailed);
        }
        let inst = fill.instrument.as_u64();
        let target = first_target
            .get(&inst)
            .ok_or(AuditError::ValidationFailed)?;
        if target.quantity == 0.0 || !target.value.is_finite() {
            return Err(AuditError::ValidationFailed);
        }
        let ref_price = target.value / target.quantity;
        if !ref_price.is_finite() || ref_price <= 0.0 {
            return Err(AuditError::ValidationFailed);
        }

        let abs_qty = fill.filled_qty.abs();
        actual_qty += abs_qty;
        *act_map.entry(inst).or_insert(0.0) += fill.filled_qty;
        slip_num += abs_qty * (fill.price - ref_price);
        slip_den += abs_qty * ref_price;
    }

    let fill_rate = if expected_qty > 0.0 {
        actual_qty / expected_qty
    } else {
        f64::NAN
    };

    let keys: BTreeSet<u64> = exp_map.keys().chain(act_map.keys()).copied().collect();
    let deviation: f64 = keys
        .iter()
        .map(|k| {
            (act_map.get(k).copied().unwrap_or(0.0) - exp_map.get(k).copied().unwrap_or(0.0)).abs()
        })
        .sum();

    let slippage_bps = if slip_den > 0.0 {
        slip_num / slip_den * 10_000.0
    } else {
        f64::NAN
    };

    Ok(ExecutionReconcileReport {
        plan_id: plan_id.into(),
        expected,
        fills,
        expected_qty,
        actual_qty,
        fill_rate,
        slippage_bps,
        deviation,
        format_version: format_version.into(),
        at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_contracts::trading::exec::{OrderId, PartialReason, RejectReason};
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::Timestamp;

    fn mk_fill(inst: u64, qty: f64, price: f64, status: FillStatus) -> Fill {
        Fill {
            order_id: OrderId(0),
            instrument: InstrumentId::new(inst),
            filled_qty: qty,
            price,
            fees: 0.0,
            status,
            at: Timestamp::from_micros(86_400_000_000),
            event_id: None,
        }
    }

    #[test]
    fn gross_aggregation_golden_and_sell_side_raw_price_sign_parity() {
        let targets = vec![
            PlanTargetRef {
                instrument: 1,
                quantity: 100.0,
                value: 1000.0, // ref_price = 10.0
            },
            PlanTargetRef {
                instrument: 2,
                quantity: -50.0,
                value: -1000.0, // ref_price = 20.0
            },
        ];
        let fills = vec![
            mk_fill(1, 80.0, 10.0, FillStatus::Filled),
            mk_fill(2, -50.0, 20.0, FillStatus::Filled),
        ];
        let rep = reconcile_plan_fills("p1", &targets, fills, "v1", 86_400_000_000)
            .expect("golden reconcile");
        assert_eq!(rep.plan_id, "p1");
        assert_eq!(rep.format_version, "v1");
        assert_eq!(rep.at, 86_400_000_000);
        assert_eq!(rep.expected.len(), 2);
        assert!((rep.expected_qty - 150.0).abs() < 1e-12);
        assert!((rep.actual_qty - 130.0).abs() < 1e-12);
        assert!((rep.fill_rate - 130.0 / 150.0).abs() < 1e-12);
        assert!((rep.deviation - 20.0).abs() < 1e-12);
        assert!(rep.slippage_bps.abs() < 1e-12);

        // Lab I-31 parity: unsigned weight |q| * (price - ref_price) on sell leg.
        // inst 2 fills at 20.2 > ref 20.0 => +50 * 0.2 = +10 over denom 1800 => +55.555... bps.
        let fills_slip = vec![
            mk_fill(1, 80.0, 10.0, FillStatus::Filled),
            mk_fill(2, -50.0, 20.2, FillStatus::Filled),
        ];
        let rep_slip = reconcile_plan_fills("p1-slip", &targets, fills_slip, "v1", 1)
            .expect("sell-side slippage");
        let expected_bps = 10_000.0 * (10.0 / 1800.0);
        assert!((rep_slip.slippage_bps - expected_bps).abs() < 1e-12);
    }

    #[test]
    fn partial_fills_included_rejected_excluded_and_signed_net_deviation_exact() {
        let targets = vec![
            PlanTargetRef {
                instrument: 10,
                quantity: 100.0,
                value: 1000.0, // ref = 10.0
            },
            PlanTargetRef {
                instrument: 20,
                quantity: 50.0,
                value: 1000.0, // ref = 20.0
            },
        ];
        let fills = vec![
            // Two partials on inst 10 summing to +70 -> |70 - 100| = 30
            mk_fill(
                10,
                40.0,
                10.1,
                FillStatus::Partial {
                    reason: PartialReason::Liquidity,
                },
            ),
            mk_fill(
                10,
                30.0,
                10.2,
                FillStatus::Partial {
                    reason: PartialReason::ParticipationClamp,
                },
            ),
            // Opposite-side fill on inst 20 (-20 vs +50) -> |-20 - 50| = 70 (NOT |20 - 50| = 30)
            mk_fill(20, -20.0, 20.0, FillStatus::Filled),
            // Rejected fill (even on unknown instrument 999) is preserved in `report.fills`
            // but excluded from qty, deviation, and reference-price checks.
            mk_fill(
                999,
                500.0,
                99.0,
                FillStatus::Rejected {
                    reason: RejectReason::Suspended,
                },
            ),
        ];
        let rep = reconcile_plan_fills("p-partial", &targets, fills, "v1", 42)
            .expect("partial & rejected reconcile");
        assert_eq!(rep.fills.len(), 4);
        assert!((rep.expected_qty - 150.0).abs() < 1e-12);
        // Active gross qty: |40| + |30| + |-20| = 90
        assert!((rep.actual_qty - 90.0).abs() < 1e-12);
        assert!((rep.fill_rate - 90.0 / 150.0).abs() < 1e-12);
        // Signed net L1 deviation: |70 - 100| + |-20 - 50| = 100
        assert!((rep.deviation - 100.0).abs() < 1e-12);
        // Slippage: num = 40*0.1 + 30*0.2 + 20*0 = 10.0; den = 40*10 + 30*10 + 20*20 = 1100
        let expected_bps = 10_000.0 * (10.0 / 1100.0);
        assert!((rep.slippage_bps - expected_bps).abs() < 1e-12);
    }

    #[test]
    fn duplicate_target_uses_first_match_ref_price_and_sums_expected_net_qty() {
        let targets = vec![
            PlanTargetRef {
                instrument: 1,
                quantity: 60.0,
                value: 600.0, // first-match ref_price = 10.0
            },
            PlanTargetRef {
                instrument: 1,
                quantity: 40.0,
                value: 800.0, // second row ref = 20.0 (must NOT override first match)
            },
        ];
        let fills = vec![mk_fill(1, 100.0, 10.5, FillStatus::Filled)];
        let rep =
            reconcile_plan_fills("p-dup", &targets, fills, "v1", 7).expect("duplicate target");
        assert!((rep.expected_qty - 100.0).abs() < 1e-12);
        assert!((rep.deviation - 0.0).abs() < 1e-12);
        // Against first-match ref_price = 10.0 => (10.5 - 10.0) / 10.0 * 10000 = 500 bps
        assert!((rep.slippage_bps - 500.0).abs() < 1e-12);
    }

    #[test]
    fn zero_expected_qty_and_zero_active_fills_yield_nan_ratios() {
        // Empty plan & empty fills => fill_rate = NaN, slippage_bps = NaN
        let empty = reconcile_plan_fills("empty", &[], vec![], "v1", 0).expect("empty");
        assert!(empty.fill_rate.is_nan());
        assert!(empty.slippage_bps.is_nan());
        assert_eq!(empty.expected_qty, 0.0);
        assert_eq!(empty.actual_qty, 0.0);
        assert_eq!(empty.deviation, 0.0);

        // Non-empty plan with only rejected fills => fill_rate = 0.0, slippage_bps = NaN
        let targets = vec![PlanTargetRef {
            instrument: 1,
            quantity: 50.0,
            value: 500.0,
        }];
        let fills = vec![mk_fill(
            1,
            50.0,
            10.0,
            FillStatus::Rejected {
                reason: RejectReason::CannotTrade,
            },
        )];
        let no_act = reconcile_plan_fills("no-act", &targets, fills, "v1", 1).expect("no-act");
        assert_eq!(no_act.actual_qty, 0.0);
        assert_eq!(no_act.fill_rate, 0.0);
        assert!((no_act.deviation - 50.0).abs() < 1e-12);
        assert!(no_act.slippage_bps.is_nan());
    }

    #[test]
    fn fail_closed_validation_rejects_bad_targets_and_fills() {
        let valid_target = vec![PlanTargetRef {
            instrument: 1,
            quantity: 10.0,
            value: 100.0,
        }];
        let valid_fill = vec![mk_fill(1, 10.0, 10.0, FillStatus::Filled)];

        // Unknown instrument fill
        assert_eq!(
            reconcile_plan_fills(
                "unknown-inst",
                &valid_target,
                vec![mk_fill(2, 10.0, 10.0, FillStatus::Filled)],
                "v1",
                1
            ),
            Err(AuditError::ValidationFailed)
        );
        // Zero target quantity
        assert_eq!(
            reconcile_plan_fills(
                "zero-qty",
                &[PlanTargetRef {
                    instrument: 1,
                    quantity: 0.0,
                    value: 0.0,
                }],
                valid_fill.clone(),
                "v1",
                1
            ),
            Err(AuditError::ValidationFailed)
        );
        // Non-finite target quantity
        assert_eq!(
            reconcile_plan_fills(
                "nan-qty",
                &[PlanTargetRef {
                    instrument: 1,
                    quantity: f64::NAN,
                    value: 100.0,
                }],
                vec![],
                "v1",
                1
            ),
            Err(AuditError::ValidationFailed)
        );
        // Non-finite target value
        assert_eq!(
            reconcile_plan_fills(
                "inf-val",
                &[PlanTargetRef {
                    instrument: 1,
                    quantity: 10.0,
                    value: f64::INFINITY,
                }],
                valid_fill.clone(),
                "v1",
                1
            ),
            Err(AuditError::ValidationFailed)
        );
        // Non-positive ref_price (sign mismatch: qty = -10, value = +100 => ref = -10 <= 0)
        assert_eq!(
            reconcile_plan_fills(
                "neg-ref",
                &[PlanTargetRef {
                    instrument: 1,
                    quantity: -10.0,
                    value: 100.0,
                }],
                valid_fill.clone(),
                "v1",
                1
            ),
            Err(AuditError::ValidationFailed)
        );
        // Zero ref_price (value = 0.0, qty = 10.0 => ref = 0.0 <= 0)
        assert_eq!(
            reconcile_plan_fills(
                "zero-ref",
                &[PlanTargetRef {
                    instrument: 1,
                    quantity: 10.0,
                    value: 0.0,
                }],
                valid_fill,
                "v1",
                1
            ),
            Err(AuditError::ValidationFailed)
        );
        // Non-finite active fill qty or price
        assert_eq!(
            reconcile_plan_fills(
                "nan-fill-qty",
                &valid_target,
                vec![mk_fill(1, f64::NAN, 10.0, FillStatus::Filled)],
                "v1",
                1
            ),
            Err(AuditError::ValidationFailed)
        );
        assert_eq!(
            reconcile_plan_fills(
                "inf-fill-price",
                &valid_target,
                vec![mk_fill(1, 10.0, f64::INFINITY, FillStatus::Filled)],
                "v1",
                1
            ),
            Err(AuditError::ValidationFailed)
        );
    }
}
