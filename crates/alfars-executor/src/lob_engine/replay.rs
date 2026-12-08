//! Finite-source replay over the shared, assumption-labelled native kernel.

use super::{
    EngineAssumptions, EngineError, EngineLimits, EngineProvenance, ReconstructedBook,
    ReconstructionQuality, ReconstructionStatus, admit, assumptions, source_watermark,
};
use crate::lob_experiment::{
    NativeReplayCursor, NativeState, PROFILE_ID, ReconstructionAvailability, ReconstructionReport,
    Variant, continuous, error,
};
use alfars_core::time::Timestamp;
use alfars_data::legacy::execution::lob_experiment::CorpusCase;

/// Incremental native replay of one immutable, admitted finite corpus selection.
pub struct OrderBookReplay<'a> {
    case: &'a CorpusCase,
    assumptions: EngineAssumptions,
    provenance: EngineProvenance,
    state: NativeState,
    cursor: NativeReplayCursor,
    quote_cursor: usize,
    frontier: Option<Timestamp>,
    source_end: Timestamp,
    failure: Option<EngineError>,
}

impl<'a> OrderBookReplay<'a> {
    pub fn try_new(case: &'a CorpusCase, limits: EngineLimits) -> Result<Self, EngineError> {
        let provenance = admit(case, limits)?;
        let mut state = NativeState::new(case, Variant::Default, limits.examples_per_category);
        let cursor = NativeReplayCursor::new(case, &mut state);
        Ok(Self {
            case,
            assumptions: assumptions(),
            provenance,
            state,
            cursor,
            quote_cursor: 0,
            frontier: None,
            source_end: source_watermark(case),
            failure: None,
        })
    }

    pub fn assumptions(&self) -> &EngineAssumptions {
        &self.assumptions
    }

    pub fn provenance(&self) -> &EngineProvenance {
        &self.provenance
    }

    fn healthy(&self) -> Result<(), EngineError> {
        match &self.failure {
            Some(failure) => Err(failure.clone()),
            None => Ok(()),
        }
    }

    pub fn try_advance_to(&mut self, at: Timestamp) -> Result<ReconstructedBook, EngineError> {
        self.healthy()?;
        if at > self.source_end {
            return Err(error("native replay frontier exceeds the source watermark"));
        }
        if self.frontier.is_some_and(|previous| at < previous) {
            return Err(error("native replay frontier regresses"));
        }
        if self.frontier == Some(at) {
            return self.try_view();
        }
        if let Err(failure) = self.advance_source(at) {
            self.failure = Some(failure.clone());
            return Err(failure);
        }
        self.frontier = Some(at);
        self.try_view()
    }

    fn advance_source(&mut self, at: Timestamp) -> Result<(), EngineError> {
        if self.state.report.availability != ReconstructionAvailability::Available {
            return Ok(());
        }
        loop {
            let head = self.cursor.head(self.case, &self.state, Variant::Default);
            let next_at = head.map(|event| self.cursor.at(self.case, event));
            if let Some(quote) = self.case.quotes.get(self.quote_cursor)
                && quote.meta.at <= at
                && next_at.is_none_or(|event_at| event_at > quote.meta.at)
            {
                if continuous(self.case, quote.meta.time_ms) {
                    self.state
                        .compare(quote, self.cursor.is_tie(quote.meta.time_ms))?;
                }
                self.quote_cursor += 1;
                continue;
            }
            match head {
                Some(event) if self.cursor.at(self.case, event) <= at => {
                    self.cursor
                        .advance(self.case, &mut self.state, Variant::Default, event)?;
                }
                _ => return Ok(()),
            }
        }
    }

    pub fn try_view(&self) -> Result<ReconstructedBook, EngineError> {
        self.healthy()?;
        let report = &self.state.report;
        let status = if report.availability != ReconstructionAvailability::Available {
            ReconstructionStatus::Unavailable
        } else if report.consistency_violations > 0 || self.state.observed_unpriced_own_best {
            ReconstructionStatus::KnownIncomplete
        } else {
            ReconstructionStatus::Unverified
        };
        let (bids, asks) = self.state.depth();
        Ok(ReconstructedBook {
            at: self.frontier,
            last_event: self.cursor.previous.clone(),
            profile_id: PROFILE_ID,
            selection: self.case.selection.clone(),
            bids,
            asks,
            cumulative_trade_count: self.cursor.execution_count,
            cumulative_volume: self.cursor.execution_volume,
            quality: ReconstructionQuality {
                status,
                processed_order_rows: report.processed_order_rows,
                processed_trade_rows: report.processed_trade_rows,
                observed_violations: report.consistency_violations,
                unapplied_quantity: self.state.unapplied_quantity,
                unpriced_remaining_quantity: self.state.unpriced_remaining,
                compared_snapshots: report.compared_quotes,
                exact_snapshots: report.exact_quotes,
                source_exhausted: self.frontier == Some(self.source_end),
            },
        })
    }

    pub fn try_finish(mut self) -> Result<ReconstructionReport, EngineError> {
        self.try_advance_to(self.source_end)?;
        if self.state.report.availability != ReconstructionAvailability::Available {
            Ok(self.state.report)
        } else {
            self.state.finish()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lob_engine::tests::real_case;
    use crate::lob_experiment::run_case;
    use std::collections::BTreeSet;

    #[test]
    #[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
    fn lob_core_real_replay_parity() {
        let baseline_path = std::env::var("ALFARS_LOB_RECONSTRUCTION_JSON")
            .expect("set ALFARS_LOB_RECONSTRUCTION_JSON to run real replay parity");
        let baseline: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(baseline_path).unwrap()).unwrap();
        for (case_index, (year, month, day, symbol)) in [
            (2017, 1, 6, "000001.SZ"),
            (2017, 1, 6, "600000.SH"),
            (2025, 12, 31, "000001.SZ"),
            (2025, 12, 31, "600000.SH"),
            (2026, 7, 24, "000001.SZ"),
            (2026, 7, 24, "600000.SH"),
        ]
        .into_iter()
        .enumerate()
        {
            let case = real_case(year, month, day, symbol);
            let expected = &baseline["cases"][case_index]["outcome"];
            // These immutable accepted outputs cover every sensitivity and the
            // offline prefix-visit cadence, independently of public partitions.
            let batch = run_case(&case).unwrap();
            assert_eq!(
                serde_json::to_value(&batch.variants).unwrap(),
                expected["variants"]
            );
            assert_eq!(
                serde_json::to_value(&batch.timing).unwrap(),
                expected["timing"]
            );
            let complete = OrderBookReplay::try_new(&case, EngineLimits::default())
                .unwrap()
                .try_finish()
                .unwrap();
            assert_eq!(
                serde_json::to_value(complete).unwrap(),
                expected["variants"][0]
            );

            let mut stepped = OrderBookReplay::try_new(&case, EngineLimits::default()).unwrap();
            let mut frontiers = case
                .quotes
                .iter()
                .step_by(73)
                .map(|row| row.meta.at)
                .chain(
                    case.orders
                        .iter()
                        .flatten()
                        .step_by(4096)
                        .map(|row| row.meta.at),
                )
                .chain(case.trades.iter().step_by(4096).map(|row| row.meta.at))
                .collect::<BTreeSet<_>>();
            frontiers.insert(source_watermark(&case));
            for at in frontiers {
                let view = stepped.try_advance_to(at).unwrap();
                let repeated = stepped.try_advance_to(at).unwrap();
                assert_eq!(
                    serde_json::to_value(&view).unwrap(),
                    serde_json::to_value(repeated).unwrap()
                );
                if let Some(orders) = &case.orders {
                    assert_eq!(
                        view.quality.processed_order_rows,
                        orders.partition_point(|row| row.meta.at <= at) as u64
                    );
                    assert_eq!(
                        view.quality.processed_trade_rows,
                        case.trades.partition_point(|row| row.meta.at <= at) as u64
                    );
                } else {
                    assert_eq!(view.quality.processed_order_rows, 0);
                    assert_eq!(view.quality.processed_trade_rows, 0);
                }
            }
            let view = stepped.try_view().unwrap();
            assert!(view.quality.source_exhausted);
            assert_eq!(
                view.quality.unpriced_remaining_quantity,
                expected["variants"][0]["unpriced_remaining_quantity"]
                    .as_u64()
                    .unwrap()
            );
            let expected_status = match (year, symbol) {
                (2017, "600000.SH") => ReconstructionStatus::Unavailable,
                (2026, _) => ReconstructionStatus::KnownIncomplete,
                _ => ReconstructionStatus::Unverified,
            };
            assert_eq!(view.quality.status, expected_status);
            assert_eq!(
                serde_json::to_value(stepped.try_finish().unwrap()).unwrap(),
                expected["variants"][0]
            );
        }
    }

    #[test]
    #[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
    fn lob_core_real_quality_transitions() {
        for (symbol, trade_index, missing_id, deficit) in
            [("000001.SZ", 0, 40, 100), ("600000.SH", 285, 517375, 700)]
        {
            let case = real_case(2026, 7, 24, symbol);
            let event = &case.trades[trade_index];
            assert_eq!(event.bid_order_id, missing_id);
            assert_eq!(event.quantity, deficit);
            let mut replay = OrderBookReplay::try_new(&case, EngineLimits::default()).unwrap();
            let before_at = Timestamp::from_micros(event.meta.at.micros() - 1);
            let before = replay.try_advance_to(before_at).unwrap();
            assert_eq!(before.quality.status, ReconstructionStatus::Unverified);
            assert_eq!(before.quality.observed_violations, 0);
            assert_eq!(before.quality.unapplied_quantity, 0);
            let after = replay.try_advance_to(event.meta.at).unwrap();
            assert_eq!(after.quality.status, ReconstructionStatus::KnownIncomplete);
            assert_eq!(after.quality.observed_violations, 1);
            assert_eq!(after.quality.unapplied_quantity, deficit);
            assert_eq!(after.quality.processed_trade_rows, trade_index as u64 + 1);

            // Rejected invocation controls leave the genuine processed state
            // intact and usable; no market rows or evidence are fabricated.
            let stable = serde_json::to_value(replay.try_view().unwrap()).unwrap();
            assert!(replay.try_advance_to(before_at).is_err());
            let beyond = Timestamp::from_micros(source_watermark(&case).micros() + 1);
            assert!(replay.try_advance_to(beyond).is_err());
            assert_eq!(
                serde_json::to_value(replay.try_view().unwrap()).unwrap(),
                stable
            );
            let final_view = replay.try_advance_to(source_watermark(&case)).unwrap();
            assert_eq!(
                final_view.quality.status,
                ReconstructionStatus::KnownIncomplete
            );
            assert!(final_view.quality.source_exhausted);
            assert!(final_view.quality.unapplied_quantity >= deficit);
        }

        let old = real_case(2017, 1, 6, "000001.SZ");
        let market = &old.orders.as_ref().unwrap()[2598];
        assert_eq!(market.type_code, "1");
        assert_eq!(market.exchange_id, 222270);
        let mut market_replay = OrderBookReplay::try_new(&old, EngineLimits::default()).unwrap();
        let first_at = old.quotes[0]
            .meta
            .at
            .min(old.trades[0].meta.at)
            .min(old.orders.as_ref().unwrap()[0].meta.at);
        let empty = market_replay
            .try_advance_to(Timestamp::from_micros(first_at.micros() - 1))
            .unwrap();
        assert!(empty.bids.is_empty() && empty.asks.is_empty());
        assert_eq!(empty.quality.status, ReconstructionStatus::Unverified);
        assert_eq!(empty.quality.processed_order_rows, 0);
        assert_eq!(empty.quality.processed_trade_rows, 0);
        let market_view = market_replay.try_advance_to(market.meta.at).unwrap();
        assert_eq!(market_view.quality.status, ReconstructionStatus::Unverified);
        assert_eq!(market_view.quality.observed_violations, 0);

        let sh = real_case(2025, 12, 31, "600000.SH");
        let dependency = &sh.trades[186];
        assert_eq!(dependency.ask_order_id, 458521);
        let mut same_time = OrderBookReplay::try_new(&sh, EngineLimits::default()).unwrap();
        let dependency_view = same_time.try_advance_to(dependency.meta.at).unwrap();
        assert_eq!(
            dependency_view.quality.status,
            ReconstructionStatus::Unverified
        );
        assert_eq!(dependency_view.quality.observed_violations, 0);
        assert!(same_time.state.report.dependency_order_advances > 0);
        // The literal snapshot mismatch remains separate from source quality.
        assert!(
            dependency_view.quality.compared_snapshots > dependency_view.quality.exact_snapshots
        );

        let unavailable = real_case(2017, 1, 6, "600000.SH");
        let mut unavailable =
            OrderBookReplay::try_new(&unavailable, EngineLimits::default()).unwrap();
        assert!(!unavailable.try_view().unwrap().quality.source_exhausted);
        let end = unavailable.source_end;
        let view = unavailable.try_advance_to(end).unwrap();
        assert_eq!(view.quality.status, ReconstructionStatus::Unavailable);
        assert!(view.quality.source_exhausted);
        assert_eq!(view.quality.processed_trade_rows, 0);
        assert_eq!(view.cumulative_trade_count, 0);
        assert_eq!(view.cumulative_volume, 0);
        assert!(view.last_event.is_none() && view.bids.is_empty() && view.asks.is_empty());
    }
}
