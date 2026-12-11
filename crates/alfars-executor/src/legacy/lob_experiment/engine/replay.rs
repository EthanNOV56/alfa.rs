//! Finite-source replay over the shared, assumption-labelled native kernel.

use super::super::corpus::CorpusCase;
use super::super::native::{
    NativeReplayCursor, NativeState, PROFILE_ID, ReconstructionAvailability, ReconstructionReport,
    Variant, continuous, error,
};
use super::{
    EngineAssumptions, EngineError, EngineLimits, EngineProvenance, ReconstructedBook,
    ReconstructionQuality, ReconstructionStatus, admit, assumptions, source_watermark,
};
use alfars_core::time::Timestamp;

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
            source_end: source_watermark(case)?,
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
            let next_at = head
                .map(|event| self.cursor.at(self.case, event))
                .transpose()?;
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
            match (head, next_at) {
                (Some(event), Some(event_at)) if event_at <= at => {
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
