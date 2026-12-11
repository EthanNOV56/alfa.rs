//! CR-169: owned event state for the shared controlled T2 recurrence.
use super::{
    ExecError, PendingShareExchangeMark, ShareExchangeKernelInputs, ShareExchangeMarkKind,
    ShareExchangeResolution, TradableState, TradingDate,
};
use alfars_core::time::{Date, Timestamp};
use alfars_data::legacy::research::ShareExchangeSnapshot;

fn invalid(s: impl Into<String>) -> ExecError {
    ExecError::OwnerMismatch(format!("controlled exchange: {}", s.into()))
}
fn positive(v: f64) -> bool {
    v.is_finite() && v > 0.0
}
fn real(s: TradableState) -> bool {
    matches!(
        s,
        TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown
    )
}
fn finite(v: f64) -> Result<f64, ExecError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(invalid("nonfinite event arithmetic"))
    }
}

#[derive(Debug)]
pub struct ControlledShareExchangeTrace {
    pub source_fingerprint: String,
    pub position_adjustment: Vec<f64>,
    pub pending_values: Vec<f64>,
    pub pending_marks: Vec<PendingShareExchangeMark>,
    pub resolutions: Vec<ShareExchangeResolution>,
    pub released_locks: Vec<ControlledReleasedLotMark>,
}
#[derive(Debug, Clone)]
pub struct ControlledReleasedLotMark {
    pub event: usize,
    pub row: usize,
    pub successor: usize,
    pub adjusted_quantity: f64,
    pub share_scale: f64,
    pub carrying_value: f64,
    pub mark_kind: ShareExchangeMarkKind,
    pub source_row: usize,
    pub before_trading: bool,
}
#[derive(Clone, Copy)]
struct Mark {
    value: f64,
    scale: f64,
    row: usize,
}
#[derive(Clone)]
struct Claim {
    resolution: usize,
    successor: usize,
    raw: f64,
    value: f64,
    kind: ShareExchangeMarkKind,
    row: usize,
    first_scale: Option<f64>,
}
#[derive(Clone)]
struct Event {
    predecessor: usize,
    next: usize,
    end: usize,
    selected: Option<usize>,
    converted: bool,
    resolution: Option<usize>,
    claim: Option<Claim>,
    lock: Option<ControlledReleasedLotMark>,
}
#[derive(Clone)]
pub(super) struct ControlledExchangeState {
    source: ShareExchangeSnapshot,
    symbols: Vec<String>,
    events: Vec<Event>,
    marks: Vec<Option<Mark>>,
    prior: Vec<Option<f64>>,
    scale_failure: Vec<Option<usize>>,
    retired: Vec<bool>,
    resolutions: Vec<ShareExchangeResolution>,
    initialized: bool,
    final_date: TradingDate,
    reserve: usize,
}

impl ControlledExchangeState {
    pub(super) fn reservation(
        source: &ShareExchangeSnapshot,
        symbols: &[String],
        assets: usize,
    ) -> Result<usize, ExecError> {
        let probe = ShareExchangeKernelInputs {
            dates: &[],
            symbols,
            source,
            share_scales: &[],
            allocation_budget_bytes: u64::MAX,
        };
        // Reuse the existing source serializer's counting sink and conservative
        // source-validation bound; no market plane is allocated by this call.
        Self::allocation(&probe, 0, assets)
    }
    fn allocation(
        input: &ShareExchangeKernelInputs<'_>,
        n: usize,
        assets: usize,
    ) -> Result<usize, ExecError> {
        let base = super::share_exchange::allocation_required(input, n, assets)?;
        input.symbols.iter().try_fold(base, |sum, symbol| {
            sum.checked_add(symbol.len()).ok_or_else(|| {
                ExecError::ResourceLimit("controlled symbol allocation overflow".into())
            })
        })
    }
    pub(super) fn new(
        source: &ShareExchangeSnapshot,
        symbols: &[String],
        calendar: &[TradingDate],
        reserve: usize,
    ) -> Result<Self, ExecError> {
        if symbols
            .iter()
            .enumerate()
            .any(|(i, s)| s.trim().is_empty() || symbols[..i].contains(s))
        {
            return Err(invalid("empty or duplicate symbol"));
        }
        let final_date = *calendar.last().ok_or_else(|| invalid("empty calendar"))?;
        source
            .terms_at("", super::share_exchange::close_cutoff(final_date)?)
            .map_err(|e| invalid(e.to_string()))?;
        let mut events = Vec::with_capacity(source.terms().len());
        let mut start = 0;
        while start < source.terms().len() {
            let first = &source.terms()[start];
            let end = start
                + source.terms()[start..]
                    .iter()
                    .take_while(|t| t.event_id == first.event_id)
                    .count();
            if let Some(predecessor) = symbols.iter().position(|s| *s == first.predecessor) {
                for term in &source.terms()[start..end] {
                    let date = term.recognition_date();
                    let rec_td = TradingDate::from(date);
                    if rec_td >= calendar[0] && rec_td <= final_date && !calendar.contains(&rec_td)
                    {
                        return Err(invalid("recognition date absent from calendar"));
                    }
                }
                events.push(Event {
                    predecessor,
                    next: start,
                    end,
                    selected: None,
                    converted: false,
                    resolution: None,
                    claim: None,
                    lock: None,
                });
            }
            start = end;
        }
        events.sort_by_key(|e| e.predecessor);
        let assets = symbols.len();
        Ok(Self {
            source: source.clone(),
            symbols: symbols.to_vec(),
            events,
            marks: vec![None; assets],
            prior: vec![None; assets],
            scale_failure: vec![None; assets],
            retired: vec![false; assets],
            resolutions: Vec::with_capacity(source.terms().len()),
            initialized: false,
            final_date,
            reserve,
        })
    }
    pub(super) fn retained_bytes(&self) -> usize {
        self.reserve
    }
    pub(super) fn chunk_reservation(
        &self,
        input: &ShareExchangeKernelInputs<'_>,
        n: usize,
    ) -> Result<usize, ExecError> {
        let bytes = Self::allocation(input, n, self.symbols.len())?;
        if input.allocation_budget_bytes
            < u64::try_from(bytes).map_err(|_| invalid("event grant overflow"))?
        {
            return Err(ExecError::ResourceLimit(format!(
                "controlled events need {bytes} bytes"
            )));
        }
        Ok(bytes)
    }
    pub(super) fn validate_shape(
        &self,
        input: &ShareExchangeKernelInputs<'_>,
        dates: &[TradingDate],
    ) -> Result<(), ExecError> {
        if input.symbols != self.symbols
            || input.dates != dates
            || input.source.fingerprint() != self.source.fingerprint()
            || input.share_scales.len()
                != dates
                    .len()
                    .checked_mul(self.symbols.len())
                    .ok_or_else(|| invalid("scale shape overflow"))?
        {
            return Err(invalid("source, symbols, dates or scales differ"));
        }
        Ok(())
    }
    pub(super) fn validate_source(input: &ShareExchangeKernelInputs<'_>) -> Result<(), ExecError> {
        input
            .source
            .terms_at(
                "",
                super::share_exchange::close_cutoff(
                    *input.dates.last().ok_or_else(|| invalid("empty chunk"))?,
                )?,
            )
            .map_err(|e| invalid(e.to_string()))?;
        Ok(())
    }
}

pub(super) struct ControlledExchangeRuntime<'a> {
    state: &'a mut ControlledExchangeState,
    input: &'a ShareExchangeKernelInputs<'a>,
    start: usize,
    pub(super) reference: Vec<f64>,
    pub(super) locked_quantity: Vec<f64>,
    pub(super) locked_value: Vec<f64>,
    pub(super) pending_value: Vec<f64>,
    pub(super) event_pnl: f64,
    trace: ControlledShareExchangeTrace,
}
impl<'a> ControlledExchangeRuntime<'a> {
    pub(super) fn new(
        state: &'a mut ControlledExchangeState,
        input: &'a ShareExchangeKernelInputs<'a>,
        start: usize,
    ) -> Self {
        let n = input.dates.len();
        let m = input.symbols.len();
        let r = state.events.len();
        let trace = ControlledShareExchangeTrace {
            source_fingerprint: state.source.fingerprint().to_owned(),
            position_adjustment: vec![0.0; n * m],
            pending_values: vec![0.0; n * m],
            pending_marks: Vec::with_capacity(n * r),
            resolutions: Vec::new(),
            released_locks: Vec::with_capacity(2 * n * r),
        };
        Self {
            state,
            input,
            start,
            reference: vec![f64::NAN; m],
            locked_quantity: vec![0.0; m],
            locked_value: vec![0.0; m],
            pending_value: vec![0.0; m],
            event_pnl: 0.0,
            trace,
        }
    }
    fn scale(&self, row: usize, asset: usize) -> Result<f64, ExecError> {
        let v = self.input.share_scales[row * self.reference.len() + asset];
        if positive(v) {
            Ok(v)
        } else {
            Err(invalid(format!(
                "required share scale missing at {}/{asset}",
                self.start + row
            )))
        }
    }
    fn advance(&mut self, row: usize, close: bool) -> Result<(), ExecError> {
        let date = self.input.dates[row];
        let cutoff = if close {
            super::share_exchange::close_cutoff(date)?
        } else {
            Timestamp::from_micros(date.days() * 86_400_000_000 + 3_600_000_000)
        };
        for event in &mut self.state.events {
            while event.next < event.end
                && self.state.source.terms()[event.next].visible_from <= cutoff
            {
                if event.resolution.is_some() && self.state.source.schema_version() == 1 {
                    return Err(invalid("economic revision after held conversion"));
                }
                event.selected = Some(event.next);
                event.next += 1;
            }
            if let Some(index) = event.selected {
                let term = &self.state.source.terms()[index];
                let missed = TradingDate::from(term.recognition_date()) < date
                    || (close && term.rights_from.map(TradingDate::from) == Some(date));
                if missed && !event.converted {
                    return Err(invalid("before-trading recognition was missed"));
                }
            }
        }
        Ok(())
    }
    fn recognize(&mut self, e: usize, row: usize, position: &mut [f64]) -> Result<(), ExecError> {
        let selected = self.state.events[e]
            .selected
            .ok_or_else(|| invalid("missing selected event"))?;
        let term = self.state.source.terms()[selected].clone();
        let old = self.state.events[e].predecessor;
        self.state.events[e].converted = true;
        self.state.retired[old] = true;
        let q = position[old];
        if q == 0.0 {
            return Ok(());
        }
        let successor = self
            .state
            .symbols
            .iter()
            .position(|s| *s == term.successor)
            .ok_or_else(|| invalid("held successor outside axis"))?;
        if self.state.source.terms().iter().any(|t| {
            t.predecessor == term.successor
                && TradingDate::from(t.recognition_date()) <= self.state.final_date
        }) {
            return Err(invalid("overlapping exchange chain unsupported"));
        }
        let mark = self.state.marks[old]
            .ok_or_else(|| invalid("conversion lacks genuine predecessor mark"))?;
        if !positive(mark.scale) || self.state.scale_failure[old].is_some() {
            return Err(invalid(format!(
                "predecessor scale proof failed after row {}: {:?}",
                mark.row, self.state.scale_failure[old]
            )));
        }
        let value = finite(q * mark.value)?;
        let raw = finite(q * mark.scale * term.ratio())?;
        if raw <= 0.0 {
            return Err(invalid(
                "nonzero entitlement underflow or negative quantity",
            ));
        }
        let resolution = self.state.resolutions.len();
        self.state.resolutions.push(ShareExchangeResolution {
            terms: term,
            release_terms: None,
            predecessor: old,
            successor,
            conversion_row: self.start + row,
            predecessor_quantity: q,
            predecessor_scale: mark.scale,
            raw_entitlement: raw,
            release_row: None,
            successor_quantity: None,
            successor_scale: None,
        });
        self.state.events[e].resolution = Some(resolution);
        self.state.events[e].claim = Some(Claim {
            resolution,
            successor,
            raw,
            value,
            kind: ShareExchangeMarkKind::PredecessorCarryingValue,
            row: mark.row,
            first_scale: None,
        });
        self.trace.position_adjustment[row * self.reference.len() + old] -= q;
        position[old] = 0.0;
        Ok(())
    }
    fn check_scale(claim: &Claim, scale: f64) -> Result<(), ExecError> {
        if claim
            .first_scale
            .is_some_and(|s| s.to_bits() != scale.to_bits())
        {
            Err(invalid("pending successor scale changed"))
        } else {
            Ok(())
        }
    }
    fn observe(&mut self, row: usize, close: &[f64], states: &[TradableState]) {
        let global = self.start + row;
        for i in 0..close.len() {
            let scale = self.input.share_scales[row * close.len() + i];
            if real(states[i]) && positive(close[i]) {
                self.state.marks[i] = Some(Mark {
                    value: close[i],
                    scale,
                    row: global,
                });
                self.state.scale_failure[i] = None;
                self.state.prior[i] = Some(close[i]);
            } else {
                if let Some(mark) = self.state.marks[i]
                    && (!positive(scale) || mark.scale.to_bits() != scale.to_bits())
                    && self.state.scale_failure[i].is_none()
                {
                    self.state.scale_failure[i] = Some(global);
                }
                self.state.prior[i] = if states[i] == TradableState::Suspended {
                    self.state.prior[i]
                } else {
                    None
                };
            }
        }
    }
    fn frames(&mut self, row: usize, before: bool) -> Result<(), ExecError> {
        self.locked_quantity.fill(0.0);
        self.locked_value.fill(0.0);
        self.pending_value.fill(0.0);
        for event in &self.state.events {
            if let Some(claim) = &event.claim {
                self.pending_value[claim.successor] =
                    finite(self.pending_value[claim.successor] + claim.value)?;
            }
            if let Some(lock) = &event.lock {
                self.locked_quantity[lock.successor] =
                    finite(self.locked_quantity[lock.successor] + lock.adjusted_quantity)?;
                self.locked_value[lock.successor] =
                    finite(self.locked_value[lock.successor] + lock.carrying_value)?;
                let mut record = lock.clone();
                record.row = self.start + row;
                record.before_trading = before;
                self.trace.released_locks.push(record);
            }
        }
        Ok(())
    }
    pub(super) fn begin(
        &mut self,
        row: usize,
        position: &mut [f64],
        close: &[f64],
        states: &[TradableState],
    ) -> Result<(), ExecError> {
        self.event_pnl = 0.0;
        if row == 0 {
            if !self.state.initialized {
                let cutoff = super::share_exchange::close_cutoff(self.input.dates[0])?;
                for event in &mut self.state.events {
                    while event.next < event.end
                        && self.state.source.terms()[event.next].visible_from <= cutoff
                    {
                        event.selected = Some(event.next);
                        event.next += 1;
                    }
                    event.converted = event.selected.is_some_and(|i| {
                        TradingDate::from(self.state.source.terms()[i].recognition_date())
                            <= self.input.dates[0]
                    });
                    self.state.retired[event.predecessor] |= event.converted;
                }
                self.observe(0, close, states);
                // A Data-qualified suspended anchor may carry a genuine earlier
                // quote for initial sizing, but is not a fabricated real-mark
                // coordinate for conversion. A held conversion still needs a
                // genuine mark observed after an actual formation.
                for i in 0..close.len() {
                    if states[i] == TradableState::Suspended && positive(close[i]) {
                        self.state.prior[i] = Some(close[i]);
                    }
                }
                self.state.initialized = true;
            }
        } else {
            // A released lock with yesterday's genuine mark joins ordinary
            // sizing now; it never borrowed that close at yesterday's decision.
            for event in &mut self.state.events {
                if event.lock.as_ref().is_some_and(|l| {
                    matches!(l.mark_kind, ShareExchangeMarkKind::SuccessorClose)
                        && self.state.prior[l.successor].is_some()
                }) {
                    event.lock = None;
                }
            }
            self.advance(row, false)?;
            let date = Date::try_from(self.input.dates[row])
                .map_err(|e| invalid(format!("trading date out of range: {e}")))?;
            for e in 0..self.state.events.len() {
                let event = &self.state.events[e];
                if !event.converted
                    && event
                        .selected
                        .is_some_and(|i| self.state.source.terms()[i].rights_from == Some(date))
                {
                    if states[event.predecessor] != TradableState::Delisted {
                        return Err(invalid("rights require genuine delisted state"));
                    }
                    self.recognize(e, row, position)?;
                }
            }
            for e in 0..self.state.events.len() {
                let Some(claim) = self.state.events[e].claim.clone() else {
                    continue;
                };
                let selected = self.state.events[e]
                    .selected
                    .ok_or_else(|| invalid("claim missing selected terms"))?;
                let term = self.state.source.terms()[selected].clone();
                let state = states[claim.successor];
                if state == TradableState::Delisted
                    || (term.available_from.is_some_and(|d| date >= d)
                        && state == TradableState::OutsideParticipation)
                {
                    return Err(invalid("pending successor terminal or unavailable"));
                }
                let observed = self.input.share_scales[row * position.len() + claim.successor];
                if positive(observed) {
                    Self::check_scale(&claim, observed)?;
                }
                if term.available_from.is_none_or(|d| date < d) || !real(state) {
                    continue;
                }
                let scale = self.scale(row, claim.successor)?;
                Self::check_scale(&claim, scale)?;
                let incoming = finite(claim.raw / scale)?;
                if incoming <= 0.0 {
                    return Err(invalid("release quantity underflow"));
                }
                if let Some(reference) = self.state.prior[claim.successor] {
                    self.event_pnl = finite(self.event_pnl + (incoming * reference - claim.value))?;
                } else {
                    self.state.events[e].lock = Some(ControlledReleasedLotMark {
                        event: claim.resolution,
                        row: self.start + row,
                        successor: claim.successor,
                        adjusted_quantity: incoming,
                        share_scale: scale,
                        carrying_value: claim.value,
                        mark_kind: claim.kind,
                        source_row: claim.row,
                        before_trading: true,
                    });
                }
                position[claim.successor] = finite(position[claim.successor] + incoming)?;
                self.trace.position_adjustment[row * position.len() + claim.successor] += incoming;
                let resolution = &mut self.state.resolutions[claim.resolution];
                resolution.release_row = Some(self.start + row);
                resolution.successor_quantity = Some(incoming);
                resolution.successor_scale = Some(scale);
                if term != resolution.terms {
                    resolution.release_terms = Some(term);
                }
                self.state.events[e].claim = None;
            }
        }
        for (i, reference) in self.reference.iter_mut().enumerate() {
            *reference = self.state.prior[i].unwrap_or(f64::NAN);
        }
        for event in &self.state.events {
            if event.converted && position[event.predecessor] != 0.0 {
                return Err(invalid("converted predecessor reopened"));
            }
        }
        self.frames(row, row != 0)?;
        if row == 0 {
            self.trace.pending_values[..position.len()].copy_from_slice(&self.pending_value);
        }
        Ok(())
    }
    pub(super) fn target_allowed(&self, asset: usize, weight: f64) -> Result<(), ExecError> {
        if weight != 0.0 && self.state.retired[asset] {
            Err(invalid("target reopens converted predecessor"))
        } else {
            Ok(())
        }
    }
    pub(super) fn closing_price(
        &self,
        asset: usize,
        close: f64,
        state: TradableState,
    ) -> Result<f64, ExecError> {
        if real(state) && positive(close) {
            return Ok(close);
        }
        if state == TradableState::Suspended && positive(self.reference[asset]) {
            return Ok(self.reference[asset]);
        }
        Err(invalid(format!(
            "required closing observation unavailable for {asset}"
        )))
    }
    pub(super) fn end(
        &mut self,
        row: usize,
        position: &mut [f64],
        close: &[f64],
        states: &[TradableState],
    ) -> Result<(), ExecError> {
        if row == 0 {
            return Ok(());
        }
        self.observe(row, close, states);
        self.advance(row, true)?;
        let date = Date::try_from(self.input.dates[row])
            .map_err(|e| invalid(format!("trading date out of range: {e}")))?;
        for e in 0..self.state.events.len() {
            let event = &self.state.events[e];
            if !event.converted
                && event.selected.is_some_and(|i| {
                    self.state.source.terms()[i].conversion_after_close == Some(date)
                })
            {
                self.recognize(e, row, position)?;
            }
            if let Some(mut claim) = self.state.events[e].claim.clone() {
                let selected = self.state.events[e]
                    .selected
                    .ok_or_else(|| invalid("claim missing selected terms"))?;
                let term = &self.state.source.terms()[selected];
                let state = states[claim.successor];
                if state == TradableState::Delisted
                    || (term.available_from.is_some_and(|d| date >= d)
                        && state == TradableState::OutsideParticipation)
                {
                    return Err(invalid("pending successor unavailable at close"));
                }
                if real(state) {
                    let scale = self.scale(row, claim.successor)?;
                    Self::check_scale(&claim, scale)?;
                    if !positive(close[claim.successor]) {
                        return Err(invalid("missing pending successor close"));
                    }
                    let value = finite(claim.raw * close[claim.successor] / scale)?;
                    self.event_pnl = finite(self.event_pnl + value - claim.value)?;
                    claim.value = value;
                    claim.kind = ShareExchangeMarkKind::SuccessorClose;
                    claim.row = self.start + row;
                    claim.first_scale.get_or_insert(scale);
                }
                self.trace.pending_marks.push(PendingShareExchangeMark {
                    event: claim.resolution,
                    row: self.start + row,
                    raw_quantity: claim.raw,
                    value: claim.value,
                    kind: claim.kind,
                    source_row: claim.row,
                });
                self.state.events[e].claim = Some(claim);
            }
            if let Some(mut lock) = self.state.events[e].lock.clone() {
                if real(states[lock.successor]) {
                    let scale = self.scale(row, lock.successor)?;
                    if scale.to_bits() != lock.share_scale.to_bits()
                        || !positive(close[lock.successor])
                    {
                        return Err(invalid("released lot lacks matching close coordinate"));
                    }
                    let value = finite(lock.adjusted_quantity * close[lock.successor])?;
                    self.event_pnl = finite(self.event_pnl + value - lock.carrying_value)?;
                    lock.carrying_value = value;
                    lock.mark_kind = ShareExchangeMarkKind::SuccessorClose;
                    lock.source_row = self.start + row;
                } else if states[lock.successor] != TradableState::Suspended {
                    return Err(invalid("released lot has unsupported closing state"));
                }
                self.state.events[e].lock = Some(lock);
            }
        }
        self.frames(row, false)?;
        let m = position.len();
        self.trace.pending_values[row * m..(row + 1) * m].copy_from_slice(&self.pending_value);
        Ok(())
    }
    pub(super) fn finish(mut self) -> ControlledShareExchangeTrace {
        self.trace.resolutions = self.state.resolutions.clone();
        self.trace
    }
}
