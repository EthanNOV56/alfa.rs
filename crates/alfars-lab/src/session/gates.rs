//! Gate evaluation (lab-surface §1.4; algo lab-orchestration A-02).

use alfars_core::time::{DateRange, ResearchCtx, Timestamp};
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceStore};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateKind {
    SubmitGate,
    PreFlight,
    ChannelSmoke,
    ParamConsistency,
    CapacityMatch,
    PreMarketSummary,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GateVerdict {
    Pass,
    Block { reason: String },
    Warn { message: String },
}

/// cr-055: no manual timestamp on the request — `evaluate` never consumed
/// it; the report time is always `clock.now()` (GateReport.at).
#[derive(Debug, Clone, PartialEq)]
pub struct GateRequest {
    pub kind: GateKind,
    pub inputs: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GateReport {
    pub request: GateRequest,
    pub verdict: GateVerdict,
    pub checks: Vec<PreflightCheck>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreflightReport {
    pub ok: bool,
    pub checks: Vec<PreflightCheck>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreflightCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

/// Read-only context consumed by the gate evaluator.
pub(crate) struct GateCtx<'a> {
    /// cr-055: the epoch source — the lab-held ResearchCtx (with generation),
    /// replacing the bare `Option<Timestamp>` cutoff.
    pub research_ctx: Option<ResearchCtx>,
    pub data_range: Option<DateRange>,
    /// cr-061: true when the submission is DataSync-only — ingest windows
    /// belong to the dataset itself (full/incremental + own window), not
    /// the research window, so the data_range check is exempt; the cutoff
    /// check is NOT (the epoch must exist before any station runs).
    pub datasync_only: bool,
    pub persistence: &'a PersistenceStore,
    pub at: Timestamp,
    /// cr-055: corrupt/unreadable persisted epoch metadata (fail-closed —
    /// the submit gate blocks with the reason instead of silently starting
    /// a fresh epoch).
    pub epoch_error: Option<&'a str>,
}

fn check(name: &str, status: CheckStatus, detail: String) -> PreflightCheck {
    PreflightCheck {
        name: name.into(),
        status,
        detail,
    }
}

fn checkpoint_exists(ctx: &GateCtx, key: &str) -> bool {
    CheckpointStore::new(ctx.persistence)
        .load(&Checkpoint::new(key))
        .is_ok()
}

/// Deterministic rule table (B4). Unconfigured gate kinds fail closed:
/// no implicit pass. `Warn` never blocks but is returned for the record.
pub(crate) fn evaluate(request: &GateRequest, ctx: &GateCtx) -> GateReport {
    let (verdict, checks) = match request.kind {
        GateKind::SubmitGate => {
            let mut checks = Vec::new();
            // cr-055: upgraded from `cutoff.is_some()` to "holds a valid
            // ResearchCtx (with generation)"; corrupt epoch metadata fails
            // closed with its reason.
            let (cutoff_ok, cutoff_detail) = match ctx.epoch_error {
                Some(e) => (false, format!("research epoch metadata corrupt: {e}")),
                None => (
                    ctx.research_ctx.is_some(),
                    "set_cutoff required before submit".to_string(),
                ),
            };
            checks.push(check(
                "cutoff.configured",
                if cutoff_ok {
                    CheckStatus::Pass
                } else {
                    CheckStatus::Fail
                },
                cutoff_detail,
            ));
            // cr-061: DataSync-only submissions are exempt from the
            // data_range requirement (ingest windows belong to the
            // dataset); every other station still requires it.
            let range_ok = ctx.data_range.is_some() || ctx.datasync_only;
            checks.push(check(
                "data_range.configured",
                if range_ok {
                    CheckStatus::Pass
                } else {
                    CheckStatus::Fail
                },
                if ctx.datasync_only {
                    "exempt: DataSync-only submission (cr-061 — ingest windows \
                     belong to the dataset, not the research window)"
                        .into()
                } else {
                    "set_data_range required before submit".into()
                },
            ));
            if cutoff_ok && range_ok {
                (GateVerdict::Pass, checks)
            } else {
                // cr-055: corrupt epoch metadata fails closed with its
                // reason — never a silent fresh epoch.
                let reason = match ctx.epoch_error {
                    Some(e) => format!("research epoch metadata corrupt: {e}"),
                    None => "submit gate requires cutoff + data_range".to_string(),
                };
                (GateVerdict::Block { reason }, checks)
            }
        }
        GateKind::PreFlight => {
            let mut checks = Vec::new();
            let mut all_pass = true;
            for input in &request.inputs {
                let ok = checkpoint_exists(ctx, input);
                if !ok {
                    all_pass = false;
                }
                checks.push(check(
                    &format!("input:{input}"),
                    if ok {
                        CheckStatus::Pass
                    } else {
                        CheckStatus::Fail
                    },
                    if ok {
                        "input artifact present".into()
                    } else {
                        "input artifact missing (persistence)".into()
                    },
                ));
            }
            if request.inputs.is_empty() {
                all_pass = false;
                checks.push(check(
                    "inputs.nonempty",
                    CheckStatus::Fail,
                    "preflight requires at least one input artifact".into(),
                ));
            }
            if all_pass {
                (GateVerdict::Pass, checks)
            } else {
                (
                    GateVerdict::Block {
                        reason: "preflight failed: missing inputs".into(),
                    },
                    checks,
                )
            }
        }
        GateKind::ChannelSmoke => {
            let ok = request.inputs.len() == 1 && checkpoint_exists(ctx, &request.inputs[0]);
            let checks = vec![check(
                "channel.artifact",
                if ok {
                    CheckStatus::Pass
                } else {
                    CheckStatus::Fail
                },
                "channel smoke requires exactly one existing artifact key".into(),
            )];
            if ok {
                (GateVerdict::Pass, checks)
            } else {
                (
                    GateVerdict::Block {
                        reason: "channel smoke failed".into(),
                    },
                    checks,
                )
            }
        }
        GateKind::ParamConsistency => {
            let mut keys = std::collections::HashSet::new();
            let mut ok = true;
            let mut checks = Vec::new();
            for input in &request.inputs {
                let mut parts = input.splitn(2, '=');
                let valid = matches!((parts.next(), parts.next()), (Some(k), Some(_)) if !k.trim().is_empty() && keys.insert(k.trim().to_string()));
                if !valid {
                    ok = false;
                }
                checks.push(check(
                    &format!("param:{input}"),
                    if valid {
                        CheckStatus::Pass
                    } else {
                        CheckStatus::Fail
                    },
                    "parameter must be unique key=value".into(),
                ));
            }
            if request.inputs.is_empty() {
                ok = false;
                checks.push(check(
                    "params.nonempty",
                    CheckStatus::Fail,
                    "at least one parameter required".into(),
                ));
            }
            if ok {
                (GateVerdict::Pass, checks)
            } else {
                (
                    GateVerdict::Block {
                        reason: "parameter consistency failed".into(),
                    },
                    checks,
                )
            }
        }
        GateKind::CapacityMatch | GateKind::PreMarketSummary => {
            let reason = "gate rule not configured in B4; lands with B5 wiring".to_string();
            (
                GateVerdict::Block {
                    reason: reason.clone(),
                },
                vec![check("rule.configured", CheckStatus::Fail, reason)],
            )
        }
    };
    GateReport {
        request: request.clone(),
        verdict,
        checks,
        at: ctx.at,
    }
}
