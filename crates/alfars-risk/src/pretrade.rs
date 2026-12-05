//! Pre-trade checks (risk-surface §1.3; algo constraints A-02).

use alfars_contracts::governance::risk_exec_facts::AccountId;
use alfars_contracts::trading::exec::OrderId;
use alfars_core::time::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTradeRule {
    Misorder,
    SelfCross,
    RestrictedList,
    PositionLimit,
    ComplianceWindow,
    Margin,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreTradeCheck {
    pub order: OrderId,
    pub account: AccountId,
    pub at: Timestamp,
    pub checks: Vec<PreTradeRule>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PreTradeVerdict {
    Pass,
    Block { rule: PreTradeRule, reason: String },
    Modify { instruction: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfCrossScope {
    SameAccount,
    SameTrader,
    RelatedAccounts,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfCrossMechanism {
    Net,
    TimeSeparation,
    ChannelSeparation,
    DirectionDetect,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelfCrossGuard {
    pub scope: SelfCrossScope,
    pub mechanism: SelfCrossMechanism,
    pub monitor_only: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ComplianceWindow {
    pub calendar: String,
    pub ban_windows: Vec<(Timestamp, Timestamp)>,
    pub rule: String,
}

/// Every order must pass pretrade; there is no bypass channel (I-03).
pub fn run(check: &PreTradeCheck, banned: &[PreTradeRule]) -> PreTradeVerdict {
    for rule in &check.checks {
        if banned.contains(rule) {
            return PreTradeVerdict::Block {
                rule: *rule,
                reason: "rule failed".into(),
            };
        }
    }
    PreTradeVerdict::Pass
}
