//! Persistent finite-source snapshot matching (algo:lob-experiment A-08).

use super::{
    EngineAssumptions, EngineError, EngineLimits, EngineProvenance, MatchingView, admit,
    admit_diagnostic, assumptions, source_watermark,
};
use crate::lob_experiment::{
    MatchingFill, MatchingReport, PROFILE_ID, TargetCommand, TargetDisposition, TargetOutcome,
    continuous, error, plus, quote_depth, signed_plus,
};
use crate::order::OrderSide;
use crate::portfolio_t4::PortfolioLevelBook;
use alfars_core::time::Timestamp;
use alfars_data::legacy::execution::lob_experiment::{CorpusCase, QuoteRow};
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
            source_watermark: source_watermark(case),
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
            let (_, command) = self.pending.pop_first().expect("pending head exists");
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

    pub fn try_fills(&self) -> Result<&[MatchingFill]> {
        self.healthy()?;
        Ok(&self.state.report.fills)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lob_engine::tests::real_case;
    use crate::lob_experiment::{ExperimentLimits, diagnostic_commands, run_matching};

    fn source_command(case: &CorpusCase, row: u64, key: &str) -> TargetCommand {
        let source = case
            .orders
            .as_ref()
            .unwrap()
            .iter()
            .find(|source| source.meta.row == row)
            .unwrap();
        let quantity = i64::try_from(source.quantity).unwrap();
        TargetCommand {
            idempotency_key: key.into(),
            at: source.meta.at,
            target: match source.side_code.as_str() {
                "B" => quantity,
                "S" => -quantity,
                _ => panic!("source command requires a genuine buy/sell order"),
            },
        }
    }

    fn view_bytes(engine: &SnapshotMatchEngine<'_>) -> Vec<u8> {
        serde_json::to_vec(&engine.try_view().unwrap()).unwrap()
    }

    #[test]
    #[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
    fn lob_core_real_matching_parity() {
        let baseline_path = std::env::var("ALFARS_LOB_ASSUMPTIONS_JSON")
            .expect("set ALFARS_LOB_ASSUMPTIONS_JSON to run real matching parity");
        let accepted: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(baseline_path).unwrap()).unwrap();
        for (year, month, day, date) in [
            (2017, 1, 6, "20170106"),
            (2025, 12, 31, "20251231"),
            (2026, 7, 24, "20260724"),
        ] {
            for symbol in ["000001.SZ", "600000.SH"] {
                let case = real_case(year, month, day, symbol);
                let commands = diagnostic_commands(&case, 256).unwrap();
                let mut whole =
                    SnapshotMatchEngine::try_new(&case, EngineLimits::default()).unwrap();
                for command in &commands {
                    whole.try_submit(command.clone()).unwrap();
                }
                let whole = whole.try_finish().unwrap();
                let expected = accepted["cases"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|entry| entry["date"] == date && entry["symbol"] == symbol)
                    .unwrap();
                // The core labels caller-supplied targets; the historical CLI
                // labels its real-row-derived command selection. All outcome
                // fields remain pinned to the immutable accepted payload.
                assert_eq!(
                    whole.command_basis,
                    "caller-supplied diagnostic absolute targets; no cash account, fees, T+1 or returns"
                );
                assert_eq!(
                    expected["outcome"]["matching"]["command_basis"],
                    "diagnostic absolute targets derived from genuine source orders; no cash account, fees, T+1 or returns"
                );
                let mut value = serde_json::to_value(&whole).unwrap();
                value["command_basis"] = expected["outcome"]["matching"]["command_basis"].clone();
                assert_eq!(value, expected["outcome"]["matching"], "{date} {symbol}");
                assert_eq!(
                    serde_json::to_vec(&whole).unwrap(),
                    serde_json::to_vec(
                        &run_matching(&case, &commands, ExperimentLimits::default()).unwrap()
                    )
                    .unwrap()
                );
                for stride in [97, 251] {
                    let mut stepped =
                        SnapshotMatchEngine::try_new(&case, EngineLimits::default()).unwrap();
                    let mut next_command = 0;
                    for quote in case.quotes.iter().step_by(stride) {
                        while next_command < commands.len()
                            && commands[next_command].at <= quote.meta.at
                        {
                            stepped.try_submit(commands[next_command].clone()).unwrap();
                            next_command += 1;
                        }
                        let first = stepped.try_advance_to(quote.meta.at).unwrap();
                        let repeated = stepped.try_advance_to(quote.meta.at).unwrap();
                        assert_eq!(
                            serde_json::to_vec(&first).unwrap(),
                            serde_json::to_vec(&repeated).unwrap()
                        );
                        for fill in stepped.try_fills().unwrap() {
                            assert!(fill.at <= quote.meta.at);
                            let command = commands
                                .iter()
                                .find(|command| command.idempotency_key == fill.idempotency_key)
                                .unwrap();
                            assert!(fill.at >= command.at);
                        }
                    }
                    for command in &commands[next_command..] {
                        stepped.try_submit(command.clone()).unwrap();
                    }
                    assert_eq!(
                        serde_json::to_vec(&whole).unwrap(),
                        serde_json::to_vec(&stepped.try_finish().unwrap()).unwrap(),
                        "{date} {symbol} stride {stride}",
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
    fn lob_core_real_matching_lifecycle() {
        let case = real_case(2025, 12, 31, "600000.SH");
        let buy = source_command(&case, 5390, "core-source-order-5390");
        let sell = source_command(&case, 8358, "core-source-order-8358");
        assert_eq!((buy.target, sell.target), (200000, -462500));
        let quote_at = |row| {
            case.quotes
                .iter()
                .find(|quote| quote.meta.row == row)
                .unwrap()
                .meta
                .at
        };
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/golden/lob_assumptions_v1.json"
        ))
        .unwrap();
        for name in ["quote_member_sha256", "order_member_sha256"] {
            assert!(
                case.members
                    .iter()
                    .any(|member| Some(member.sha256.as_str()) == golden["carry"][name].as_str())
            );
        }

        let mut engine = SnapshotMatchEngine::try_new(&case, EngineLimits::default()).unwrap();
        let initial = engine.try_view().unwrap();
        assert_eq!(initial.at, None);
        assert_eq!(initial.active_target, None);
        assert_eq!(initial.residual_quantity, None);
        let before = view_bytes(&engine);
        let mut empty_key = buy.clone();
        empty_key.idempotency_key.clear();
        assert!(engine.try_submit(empty_key).is_err());
        assert_eq!(before, view_bytes(&engine));

        engine.try_submit(buy.clone()).unwrap();
        let activated = engine.try_advance_to(buy.at).unwrap();
        assert_eq!(activated.signed_position, 0);
        assert_eq!(activated.active_target, Some(buy.clone()));
        assert_eq!(activated.residual_quantity, Some(200000));
        assert!(engine.try_fills().unwrap().is_empty());
        engine.try_submit(buy.clone()).unwrap();
        assert_eq!(engine.try_view().unwrap().duplicate_commands, 1);
        let before = view_bytes(&engine);
        let mut conflicting = sell.clone();
        conflicting.idempotency_key = buy.idempotency_key.clone();
        assert!(engine.try_submit(conflicting).is_err());
        let mut late_new_key = buy.clone();
        late_new_key.idempotency_key = "late-new-key".into();
        assert!(engine.try_submit(late_new_key).is_err());
        let prior_real_time = case
            .quotes
            .iter()
            .rev()
            .find(|quote| quote.meta.at < buy.at)
            .unwrap()
            .meta
            .at;
        assert!(engine.try_advance_to(prior_real_time).is_err());
        let future_case = real_case(2026, 7, 24, "600000.SH");
        let future_time = future_case.quotes[0].meta.at;
        let future_order = future_case
            .orders
            .as_ref()
            .unwrap()
            .iter()
            .find(|order| {
                order.type_code == "A"
                    && order.quantity > 0
                    && matches!(order.side_code.as_str(), "B" | "S")
            })
            .unwrap();
        let future_command =
            source_command(&future_case, future_order.meta.row, "future-source-order");
        assert!(future_time > source_watermark(&case));
        assert!(future_command.at > source_watermark(&case));
        assert!(engine.try_advance_to(future_time).is_err());
        assert!(engine.try_submit(future_command).is_err());
        assert_eq!(before, view_bytes(&engine));

        let filled = engine.try_advance_to(quote_at(208)).unwrap();
        assert_eq!(filled.signed_position, 200000);
        assert_eq!(filled.active_target, None);
        assert_eq!(filled.residual_quantity, None);
        engine.try_submit(sell.clone()).unwrap();
        let waiting = engine.try_advance_to(sell.at).unwrap();
        assert_eq!(waiting.signed_position, 200000);
        assert_eq!(waiting.residual_quantity, Some(-662500));
        let partial = engine.try_advance_to(quote_at(339)).unwrap();
        assert_eq!(partial.signed_position, -429000);
        assert_eq!(partial.active_target, Some(sell.clone()));
        assert_eq!(partial.residual_quantity, Some(-33500));
        let before = view_bytes(&engine);
        engine.try_advance_to(quote_at(339)).unwrap();
        assert_eq!(before, view_bytes(&engine));
        engine.try_submit(sell.clone()).unwrap();
        let complete = engine.try_advance_to(quote_at(340)).unwrap();
        assert_eq!(complete.signed_position, -462500);
        assert_eq!(complete.active_target, None);
        assert_eq!(complete.residual_quantity, None);
        let report = engine.try_finish().unwrap();
        assert!(report.invariants_ok);
        assert_eq!(report.signed_notional_ticks, -56006368400);
        assert_eq!(report.signed_terminal_residual, 0);
        assert_eq!(report.carried_quote_boundaries, 1);
        assert_eq!(report.duplicate_commands, 2);
        let last = report.fills.last().unwrap();
        assert_eq!(
            (
                last.quote_row,
                last.price_ticks,
                last.signed_quantity,
                last.visible_level_after
            ),
            (340, 122200, -33500, 3800),
        );

        // Submission order may differ from activation time before replay.
        let mut reversed = SnapshotMatchEngine::try_new(&case, EngineLimits::default()).unwrap();
        reversed.try_submit(sell.clone()).unwrap();
        reversed.try_submit(buy.clone()).unwrap();
        let normal = run_matching(
            &case,
            &[buy.clone(), sell.clone()],
            ExperimentLimits::default(),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_vec(&reversed.try_finish().unwrap()).unwrap(),
            serde_json::to_vec(&normal).unwrap()
        );

        // Equal-time genuine commands retain their submission order.
        let tied = case
            .orders
            .as_ref()
            .unwrap()
            .windows(2)
            .find(|pair| {
                pair[0].meta.at == pair[1].meta.at
                    && pair.iter().all(|order| {
                        continuous(&case, order.meta.time_ms)
                            && order.type_code == "A"
                            && order.quantity > 0
                            && matches!(order.side_code.as_str(), "B" | "S")
                    })
            })
            .expect("genuine same-time continuous order pair");
        let first_tied = source_command(&case, tied[0].meta.row, "tie-first-source-order");
        let second_tied = source_command(&case, tied[1].meta.row, "tie-second-source-order");
        let mut tie_engine = SnapshotMatchEngine::try_new(&case, EngineLimits::default()).unwrap();
        tie_engine.try_submit(second_tied.clone()).unwrap();
        tie_engine.try_submit(first_tied.clone()).unwrap();
        let tied_report = tie_engine.try_finish().unwrap();
        assert_eq!(tied_report.outcomes[0].command, second_tied);
        assert_eq!(tied_report.outcomes[1].command, first_tied);

        // A genuine multi-level buy exceeds a positive one-fill output cap.
        let mut poisoned = SnapshotMatchEngine::try_new(
            &case,
            EngineLimits {
                max_fills: 1,
                ..EngineLimits::default()
            },
        )
        .unwrap();
        poisoned.try_submit(buy.clone()).unwrap();
        assert!(
            poisoned
                .try_advance_to(quote_at(208))
                .unwrap_err()
                .0
                .contains("max_fills")
        );
        assert!(poisoned.try_view().is_err());
        assert!(poisoned.try_fills().is_err());
        assert!(poisoned.try_advance_to(quote_at(339)).is_err());
        assert!(poisoned.try_submit(sell.clone()).is_err());
        assert_eq!(poisoned.assumptions().profile_id, PROFILE_ID);
        assert_eq!(poisoned.provenance().selection.symbol, "600000.SH");
        assert!(poisoned.try_finish().is_err());

        let mut limited = SnapshotMatchEngine::try_new(
            &case,
            EngineLimits {
                command_budget: 1,
                ..EngineLimits::default()
            },
        )
        .unwrap();
        limited.try_submit(buy).unwrap();
        let before = view_bytes(&limited);
        let repeat = source_command(&case, 5390, "core-source-order-5390");
        assert!(limited.try_submit(repeat).is_err());
        assert_eq!(before, view_bytes(&limited));
        assert_eq!(
            limited
                .try_advance_to(quote_at(208))
                .unwrap()
                .signed_position,
            200000
        );

        // Real closing-auction source orders produce caller targets after
        // continuous snapshot liquidity ends. Finishing must expose them.
        let last_continuous = case
            .quotes
            .iter()
            .rev()
            .find(|quote| continuous(&case, quote.meta.time_ms))
            .unwrap()
            .meta
            .at;
        let tail = case
            .orders
            .as_ref()
            .unwrap()
            .iter()
            .filter(|order| {
                order.meta.at > last_continuous
                    && !continuous(&case, order.meta.time_ms)
                    && order.type_code == "A"
                    && order.quantity > 0
                    && matches!(order.side_code.as_str(), "B" | "S")
            })
            .take(2)
            .map(|order| {
                source_command(
                    &case,
                    order.meta.row,
                    &format!("tail-source-order-{}", order.meta.row),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(tail.len(), 2, "two genuine closing-auction source commands");
        assert_eq!(
            tail[0],
            source_command(&case, 63508, "tail-source-order-63508")
        );
        assert_eq!(
            tail[1],
            source_command(&case, 63509, "tail-source-order-63509")
        );
        assert_eq!((tail[0].target, tail[1].target), (-700, 1000));
        let mut closing = SnapshotMatchEngine::try_new(&case, EngineLimits::default()).unwrap();
        closing.try_advance_to(last_continuous).unwrap();
        for command in &tail {
            closing.try_submit(command.clone()).unwrap();
        }
        let closed = closing.try_finish().unwrap();
        assert!(closed.fills.is_empty());
        assert_eq!(
            closed.outcomes[0].disposition,
            TargetDisposition::Superseded
        );
        assert_eq!(
            closed.outcomes[1].disposition,
            TargetDisposition::SessionEnded
        );
        assert_eq!(closed.signed_superseded_residual, tail[0].target);
        assert_eq!(closed.signed_terminal_residual, tail[1].target);
    }
}
