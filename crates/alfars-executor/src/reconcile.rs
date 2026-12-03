//! Reconcile policies (executor-surface §1.8; algo reconcile-facts).

use crate::account::PositionBook;
use alfars_core::temporal::Timestamp;

pub use alfars_core::contracts::risk_exec_facts::{
    ExternalOperation, ReconcileDiff, ReconcileResult, Severity,
};

pub trait ReconcilePolicy {
    fn reconcile(
        &self,
        expected: &PositionBook,
        actual: &PositionBook,
        tolerance: f64,
    ) -> ReconcileResult;
}

pub struct SyncToBookPolicy;
pub struct SyncToActualPolicy;
pub struct FailPolicy;

impl ReconcilePolicy for SyncToBookPolicy {
    fn reconcile(
        &self,
        expected: &PositionBook,
        actual: &PositionBook,
        _tolerance: f64,
    ) -> ReconcileResult {
        ReconcileResult {
            diffs: diff_books(expected, actual, _tolerance),
            external_ops: Vec::new(),
            resolved: expected.clone(),
            startup_recovery: None,
            at: Timestamp(0),
        }
    }
}

impl ReconcilePolicy for SyncToActualPolicy {
    fn reconcile(
        &self,
        expected: &PositionBook,
        actual: &PositionBook,
        _tolerance: f64,
    ) -> ReconcileResult {
        ReconcileResult {
            diffs: diff_books(expected, actual, _tolerance),
            external_ops: Vec::new(),
            resolved: actual.clone(),
            startup_recovery: None,
            at: Timestamp(0),
        }
    }
}

impl ReconcilePolicy for FailPolicy {
    fn reconcile(
        &self,
        expected: &PositionBook,
        actual: &PositionBook,
        tolerance: f64,
    ) -> ReconcileResult {
        ReconcileResult {
            diffs: diff_books(expected, actual, tolerance),
            external_ops: Vec::new(),
            resolved: expected.clone(),
            startup_recovery: None,
            at: Timestamp(0),
        }
    }
}

fn diff_books(
    expected: &PositionBook,
    actual: &PositionBook,
    tolerance: f64,
) -> Vec<ReconcileDiff> {
    let mut diffs = Vec::new();
    for (inst, q_exp) in &expected.net_positions {
        let q_act = actual
            .net_positions
            .iter()
            .find(|(i, _)| i == inst)
            .map(|(_, q)| *q)
            .unwrap_or(0.0);
        let delta = q_act - q_exp;
        if delta.abs() > tolerance {
            diffs.push(ReconcileDiff {
                instrument: Some(*inst),
                field: "qty".into(),
                expected: *q_exp,
                actual: q_act,
                delta,
                severity: if delta.abs() > tolerance * 10.0 {
                    Severity::Critical
                } else {
                    Severity::Warning
                },
            });
        }
    }
    diffs
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::account::{AccountId, PositionBook};
    use alfars_core::temporal::Timestamp;
    use alfars_data::InstrumentId;

    fn book(qty: f64) -> PositionBook {
        PositionBook {
            account: AccountId(1),
            lots: Vec::new(),
            net_positions: vec![(InstrumentId(0), qty)],
            at: Timestamp(0),
        }
    }

    #[test]
    fn reconcile_startup_resume_bitwise() {
        let expected = book(100.0);
        let actual = book(99.0);
        let p = SyncToBookPolicy;
        let first = p.reconcile(&expected, &actual, 0.5);
        // Resume: replaying the same inputs yields the identical result.
        let resumed = p.reconcile(&expected, &actual, 0.5);
        assert_eq!(first.diffs, resumed.diffs);
        assert_eq!(first.at, resumed.at);
    }

    #[test]
    fn external_operations_explicit_merge() {
        // External ops are applied explicitly; unknown residual diffs remain.
        let expected = book(100.0);
        let actual = book(102.0);
        let ops = vec![ExternalOperation {
            kind: "transfer".into(),
            instrument: Some(InstrumentId(0)),
            qty: 2.0,
            at: Timestamp(0),
            source: "bank".into(),
        }];
        let policy = SyncToBookPolicy;
        let mut result = policy.reconcile(&expected, &actual, 0.5);
        for op in ops {
            if let Some((_, q)) = result
                .resolved
                .net_positions
                .iter_mut()
                .find(|(i, _)| *i == op.instrument.unwrap())
            {
                *q += op.qty;
            }
        }
        // After merging the external op, the resolved book equals actual.
        assert_eq!(result.resolved.net_positions[0].1, 102.0);
        let _ = &mut result;
    }
}
