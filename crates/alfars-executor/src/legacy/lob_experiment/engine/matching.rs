//! Persistent finite-source snapshot matching (algo:lob-experiment A-08).

use super::super::corpus::{CorpusCase, QuoteRow};
use super::super::native::{
    MatchingFill, MatchingReport, PROFILE_ID, TargetCommand, TargetDisposition, TargetOutcome,
    continuous, error, plus, quote_depth, signed_plus,
};
use super::{
    EngineAssumptions, EngineError, EngineLimits, EngineProvenance, MatchingView, admit,
    admit_diagnostic, assumptions, source_watermark,
};
use crate::OrderSide;
use crate::legacy::portfolio_t4::PortfolioLevelBook;
use alfars_core::time::Timestamp;
use std::collections::{BTreeMap, BTreeSet};

type Result<T> = std::result::Result<T, EngineError>;

/// One immutable finite source and a persistent absolute-target lifecycle.
/// Native reconstruction and offline timing diagnostics never supply liquidity.
pub struct SnapshotMatchEngine<'a> {
    case: &'a CorpusCase,
    limits: EngineLimits,
    provenance: EngineProvenance,
    assumptions: EngineAssumptions,
    source_watermark: Timestamp,
    closed_watermark: Option<Timestamp>,
    next_quote: usize,
    admitted: BTreeMap<String, TargetCommand>,
    pending: BTreeMap<(Timestamp, u64), TargetCommand>,
    state: MatchState,
    poisoned: bool,
}

impl<'a> SnapshotMatchEngine<'a> {
    pub fn try_new(case: &'a CorpusCase, limits: EngineLimits) -> Result<Self> {
        let provenance = admit(case, limits)?;
        Self::from_admitted(case, limits, provenance)
    }

    pub fn try_new_diagnostic(case: &'a CorpusCase, limits: EngineLimits) -> Result<Self> {
        let provenance = admit_diagnostic(case, limits)?;
        Self::from_admitted(case, limits, provenance)
    }

    fn from_admitted(
        case: &'a CorpusCase,
        limits: EngineLimits,
        provenance: EngineProvenance,
    ) -> Result<Self> {
        Ok(Self {
            case,
            limits,
            provenance,
            assumptions: assumptions(),
            source_watermark: source_watermark(case)?,
            closed_watermark: None,
            next_quote: 0,
            admitted: BTreeMap::new(),
            pending: BTreeMap::new(),
            poisoned: false,
            state: MatchState {
                book: PortfolioLevelBook::new(20).map_err(|e| error(e.to_string()))?,
                budget: BTreeMap::new(),
                active: None,
                max_fills: limits.max_fills,
                report: MatchingReport {
                    command_basis: "caller-supplied diagnostic absolute targets; no cash account, fees, T+1 or returns",
                    invariants_ok: true,
                    submitted_commands: 0,
                    duplicate_commands: 0,
                    eligible_quotes: 0,
                    valid_quotes: 0,
                    invalid_quotes: 0,
                    duplicate_quotes: 0,
                    carried_quote_boundaries: 0,
                    signed_position: 0,
                    signed_notional_ticks: 0,
                    signed_terminal_residual: 0,
                    signed_superseded_residual: 0,
                    outcomes: Vec::new(),
                    fills: Vec::new(),
                },
            },
        })
    }

    pub fn assumptions(&self) -> &EngineAssumptions {
        &self.assumptions
    }

    pub fn provenance(&self) -> &EngineProvenance {
        &self.provenance
    }

    fn healthy(&self) -> Result<()> {
        if self.poisoned {
            Err(error("snapshot matching engine is poisoned"))
        } else {
            Ok(())
        }
    }

    pub fn try_submit(&mut self, command: TargetCommand) -> Result<()> {
        self.healthy()?;
        if self.state.report.submitted_commands >= self.limits.command_budget as u64 {
            return Err(error("command input exceeds explicit budget"));
        }
        if command.idempotency_key.is_empty() || command.at > self.source_watermark {
            return Err(error(
                "empty idempotency key or target beyond replay watermark",
            ));
        }
        let duplicate = if let Some(old) = self.admitted.get(&command.idempotency_key) {
            if old != &command {
                return Err(error("idempotency key reused with conflicting payload"));
            }
            true
        } else {
            if self.closed_watermark.is_some_and(|at| command.at <= at) {
                return Err(error("new target is at or before the closed watermark"));
            }
            false
        };
        let submitted =
            plus(self.state.report.submitted_commands, 1).inspect_err(|_| self.poisoned = true)?;
        let duplicates = if duplicate {
            plus(self.state.report.duplicate_commands, 1).inspect_err(|_| self.poisoned = true)?
        } else {
            self.state.report.duplicate_commands
        };
        if !duplicate {
            self.pending.insert(
                (command.at, self.state.report.submitted_commands),
                command.clone(),
            );
            self.admitted
                .insert(command.idempotency_key.clone(), command);
        }
        self.state.report.submitted_commands = submitted;
        self.state.report.duplicate_commands = duplicates;
        Ok(())
    }

    pub fn try_advance_to(&mut self, at: Timestamp) -> Result<MatchingView> {
        self.healthy()?;
        if at > self.source_watermark || self.closed_watermark.is_some_and(|closed| at < closed) {
            return Err(error("advance regresses or exceeds the source watermark"));
        }
        if self.closed_watermark != Some(at) {
            if let Err(error) = self.advance_inner(at) {
                self.poisoned = true;
                return Err(error);
            }
            self.closed_watermark = Some(at);
        }
        self.try_view()
    }

    fn activate_pending(
        &mut self,
        at: Timestamp,
        inclusive: bool,
        executable: Option<usize>,
    ) -> Result<()> {
        while self
            .pending
            .first_key_value()
            .is_some_and(|((time, _), _)| *time < at || (inclusive && *time == at))
        {
            let Some((_, command)) = self.pending.pop_first() else {
                break;
            };
            self.state.activate(&command)?;
            if let Some(index) = executable {
                self.state.sweep(&self.case.quotes[index])?;
            }
        }
        Ok(())
    }

    fn advance_inner(&mut self, watermark: Timestamp) -> Result<()> {
        while self.next_quote < self.case.quotes.len()
            && self.case.quotes[self.next_quote].meta.at <= watermark
        {
            let at = self.case.quotes[self.next_quote].meta.at;
            self.activate_pending(at, false, None)?;
            let mut seen = BTreeSet::<Vec<u8>>::new();
            let mut executable = None;
            while self.next_quote < self.case.quotes.len()
                && self.case.quotes[self.next_quote].meta.at == at
            {
                let quote = &self.case.quotes[self.next_quote];
                if continuous(self.case, quote.meta.time_ms) {
                    self.state.report.eligible_quotes = plus(self.state.report.eligible_quotes, 1)?;
                    let payload = serde_json::to_vec(&(
                        quote.price,
                        quote.volume,
                        quote.previous_close,
                        quote.bids,
                        quote.asks,
                        &quote.trade_flag,
                        &quote.side_code,
                    ))
                    .map_err(|e| error(e.to_string()))?;
                    if !seen.insert(payload) {
                        self.state.report.duplicate_quotes =
                            plus(self.state.report.duplicate_quotes, 1)?;
                    } else if self.state.replace(quote)? {
                        self.state.sweep(quote)?;
                        executable = Some(self.next_quote);
                    } else {
                        executable = None;
                    }
                } else {
                    executable = None;
                }
                self.next_quote += 1;
            }
            self.activate_pending(at, true, executable)?;
            if self.state.active.is_some() && executable.is_some() {
                self.state.report.carried_quote_boundaries =
                    plus(self.state.report.carried_quote_boundaries, 1)?;
            }
        }
        // Targets between observations activate without borrowing cached depth.
        self.activate_pending(watermark, true, None)
    }

    pub fn try_view(&self) -> Result<MatchingView> {
        self.healthy()?;
        let active = self
            .state
            .active
            .map(|index| &self.state.report.outcomes[index]);
        Ok(MatchingView {
            at: self.closed_watermark,
            profile_id: PROFILE_ID,
            selection: self.case.selection.clone(),
            liquidity_basis: "displayed_depth_snapshots_only",
            signed_position: self.state.report.signed_position,
            signed_notional_ticks: self.state.report.signed_notional_ticks,
            active_target: active.map(|outcome| outcome.command.clone()),
            residual_quantity: active.map(|outcome| outcome.residual_quantity),
            processed_quote_rows: self.next_quote as u64,
            eligible_quotes: self.state.report.eligible_quotes,
            valid_quotes: self.state.report.valid_quotes,
            invalid_quotes: self.state.report.invalid_quotes,
            duplicate_quotes: self.state.report.duplicate_quotes,
            submitted_commands: self.state.report.submitted_commands,
            duplicate_commands: self.state.report.duplicate_commands,
            fill_count: self.state.report.fills.len(),
        })
    }

    pub fn try_finish(mut self) -> Result<MatchingReport> {
        self.try_advance_to(self.source_watermark)?;
        self.state.finish()
    }
}

struct MatchState {
    book: PortfolioLevelBook,
    budget: BTreeMap<(bool, i64), u64>,
    report: MatchingReport,
    active: Option<usize>,
    max_fills: usize,
}
impl MatchState {
    fn activate(&mut self, command: &TargetCommand) -> Result<()> {
        if let Some(index) = self.active.take() {
            self.report.outcomes[index].disposition = TargetDisposition::Superseded;
        }
        let delta = command
            .target
            .checked_sub(self.report.signed_position)
            .ok_or_else(|| error("absolute target minus position overflows i64"))?;
        let index = self.report.outcomes.len();
        self.report.outcomes.push(TargetOutcome {
            command: command.clone(),
            requested_delta: delta,
            filled_quantity: 0,
            residual_quantity: delta,
            disposition: if delta == 0 {
                TargetDisposition::Filled
            } else {
                TargetDisposition::SessionEnded
            },
        });
        if delta != 0 {
            self.active = Some(index);
        }
        Ok(())
    }
    fn replace(&mut self, quote: &QuoteRow) -> Result<bool> {
        let Ok((bids, asks)) = quote_depth(quote) else {
            self.report.invalid_quotes = plus(self.report.invalid_quotes, 1)?;
            return Ok(false);
        };
        self.book
            .replace_depth10(&bids, &asks, quote.previous_close)
            .map_err(|e| error(e.to_string()))?;
        self.budget.clear();
        for (buy, levels) in [(true, bids), (false, asks)] {
            for (price, quantity) in levels {
                self.budget.insert((buy, price), quantity);
            }
        }
        self.report.valid_quotes = plus(self.report.valid_quotes, 1)?;
        Ok(true)
    }
    fn sweep(&mut self, quote: &QuoteRow) -> Result<()> {
        let Some(index) = self.active else {
            return Ok(());
        };
        let quantity = self.report.outcomes[index].residual_quantity;
        let side = if quantity > 0 {
            OrderSide::Buy
        } else {
            OrderSide::Sell
        };
        let sign = if quantity > 0 { 1i64 } else { -1 };
        let fills = self
            .book
            .take_marketable(side, quantity.unsigned_abs(), None)
            .map_err(|e| error(e.to_string()))?;
        let next_fill_count = self
            .report
            .fills
            .len()
            .checked_add(fills.len())
            .ok_or_else(|| error("matching fill count overflow"))?;
        if next_fill_count > self.max_fills {
            return Err(error("matching fill output exceeds max_fills"));
        }
        for (price, quantity) in fills {
            let before = self
                .budget
                .get_mut(&(side == OrderSide::Sell, price))
                .ok_or_else(|| error("fill lacks a visible source level"))?;
            let original = *before;
            *before = before
                .checked_sub(quantity)
                .ok_or_else(|| error("fill exceeds visible level budget"))?;
            let signed = i64::try_from(quantity)
                .map_err(|_| error("fill quantity exceeds i64"))?
                .checked_mul(sign)
                .ok_or_else(|| error("signed fill overflow"))?;
            let notional = i128::from(signed)
                .checked_mul(i128::from(price))
                .ok_or_else(|| error("signed notional overflow"))?;
            self.report.signed_position = signed_plus(self.report.signed_position, signed)?;
            self.report.signed_notional_ticks = self
                .report
                .signed_notional_ticks
                .checked_add(notional)
                .ok_or_else(|| error("cumulative signed notional overflow"))?;
            let outcome = &mut self.report.outcomes[index];
            outcome.filled_quantity = signed_plus(outcome.filled_quantity, signed)?;
            outcome.residual_quantity = outcome
                .residual_quantity
                .checked_sub(signed)
                .ok_or_else(|| error("residual overflow"))?;
            self.report.fills.push(MatchingFill {
                idempotency_key: outcome.command.idempotency_key.clone(),
                quote_row: quote.meta.row,
                at: quote.meta.at,
                price_ticks: price,
                signed_quantity: signed,
                signed_notional_ticks: notional,
                visible_level_before: original,
                visible_level_after: *before,
            });
        }
        if self.report.outcomes[index].residual_quantity == 0 {
            self.report.outcomes[index].disposition = TargetDisposition::Filled;
            self.active = None;
        }
        Ok(())
    }
}

impl MatchState {
    fn finish(mut self) -> Result<MatchingReport> {
        let mut sum_fills = 0i64;
        let mut sum_notional = 0i128;
        for fill in &self.report.fills {
            sum_fills = signed_plus(sum_fills, fill.signed_quantity)?;
            sum_notional = sum_notional
                .checked_add(fill.signed_notional_ticks)
                .ok_or_else(|| error("notional invariant overflow"))?;
            self.report.invariants_ok &= fill.signed_quantity.unsigned_abs()
                == fill
                    .visible_level_before
                    .checked_sub(fill.visible_level_after)
                    .ok_or_else(|| error("negative visible fill delta"))?;
        }
        for outcome in &self.report.outcomes {
            self.report.invariants_ok &= outcome.requested_delta
                == signed_plus(outcome.filled_quantity, outcome.residual_quantity)?;
            match outcome.disposition {
                TargetDisposition::SessionEnded => {
                    self.report.signed_terminal_residual = signed_plus(
                        self.report.signed_terminal_residual,
                        outcome.residual_quantity,
                    )?
                }
                TargetDisposition::Superseded => {
                    self.report.signed_superseded_residual = signed_plus(
                        self.report.signed_superseded_residual,
                        outcome.residual_quantity,
                    )?
                }
                TargetDisposition::Filled => {}
            }
        }
        self.report.invariants_ok &= sum_fills == self.report.signed_position
            && sum_notional == self.report.signed_notional_ticks;
        Ok(self.report)
    }
}
