//! CR-126 / research-cv A-19: source-aware numeric T2 conversion. This is
//! deliberately not a serialized production backtest or an account ledger.

use std::collections::BTreeMap;

use chrono::Datelike;

use super::{
    ExecError, FixedBooksizeAdditive, MatrixCostDecl, SignedFactorKernelOutput, TradableState,
    WeightRowState, exec_filled, exec_vec, serial_matrix_signed_factor_impl,
};
use alfars_contracts::market::corporate_actions::{CorporateActionEvent, ShareExchangeTerms};
use alfars_core::time::{Date, Timestamp, TradingDate};
use alfars_data::legacy::research::ShareExchangeSnapshot;

#[derive(Debug)]
pub struct ShareExchangeKernelInputs<'a> {
    pub dates: &'a [TradingDate],
    pub symbols: &'a [String],
    pub source: &'a ShareExchangeSnapshot,
    /// Raw-share units per research-share unit, in the common close/VWAP basis.
    pub share_scales: &'a [f64],
    pub allocation_budget_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ShareExchangeMarkKind {
    PredecessorCarryingValue,
    SuccessorClose,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PendingShareExchangeMark {
    pub event: usize,
    pub row: usize,
    pub raw_quantity: f64,
    pub value: f64,
    pub kind: ShareExchangeMarkKind,
    pub source_row: usize,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShareExchangeResolution {
    pub terms: ShareExchangeTerms,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_terms: Option<ShareExchangeTerms>,
    pub predecessor: usize,
    pub successor: usize,
    pub conversion_row: usize,
    pub predecessor_quantity: f64,
    pub predecessor_scale: f64,
    pub raw_entitlement: f64,
    pub release_row: Option<usize>,
    pub successor_quantity: Option<f64>,
    pub successor_scale: Option<f64>,
}

impl ShareExchangeResolution {
    /// Project the recognition-time share-exchange terms as an L0 `CorporateActionEvent`.
    pub fn to_corporate_action_event(&self) -> CorporateActionEvent {
        CorporateActionEvent::from(self.terms.clone())
    }

    /// Project the release-time amended share-exchange terms (if any) as an L0 `CorporateActionEvent`.
    pub fn release_corporate_action_event(&self) -> Option<CorporateActionEvent> {
        self.release_terms.clone().map(CorporateActionEvent::from)
    }
}

/// Validate that a corporate-action event is well-formed and point-in-time visible at `cutoff`.
pub fn validate_corporate_action_visibility(
    event: &CorporateActionEvent,
    cutoff: Timestamp,
) -> Result<(), ExecError> {
    event
        .validate()
        .map_err(|error| invalid(format!("invalid corporate action event: {error}")))?;
    if !event.is_visible_at(cutoff) {
        return Err(ExecError::CutoffViolation);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShareExchangeKernelOutput {
    pub ordinary: SignedFactorKernelOutput,
    pub source_fingerprint: String,
    pub terminal_pnl: Vec<f64>,
    pub position_adjustment: Vec<f64>,
    pub pending_marks: Vec<PendingShareExchangeMark>,
    pub resolutions: Vec<ShareExchangeResolution>,
    pub pending_exposure_before_trading: Vec<[f64; 2]>,
}

fn invalid(detail: impl Into<String>) -> ExecError {
    ExecError::Internal(format!("share exchange: {}", detail.into()))
}

fn finite(value: f64) -> Result<f64, ExecError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid("non-finite arithmetic"))
    }
}

fn current_real(state: TradableState) -> bool {
    matches!(
        state,
        TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown
    )
}

pub(super) fn close_cutoff(date: TradingDate) -> Result<Timestamp, ExecError> {
    let civil = Date::try_from(date).map_err(|_| invalid("date outside supported calendar"))?;
    let Some(upper) = Date::from_civil(9999, 12, 31) else {
        return Err(invalid("date outside supported calendar"));
    };
    if civil > upper {
        return Err(invalid("date outside supported calendar"));
    }
    let date = chrono::NaiveDate::try_from(civil)
        .map_err(|_| invalid("date outside supported calendar"))?;
    Timestamp::from_civil_utc(
        date.year(),
        date.month() as u8,
        date.day() as u8,
        7,
        0,
        0,
        0,
    )
    .ok_or_else(|| invalid("invalid daily close cutoff"))
}

pub fn allocation_required(
    input: &ShareExchangeKernelInputs<'_>,
    n: usize,
    assets: usize,
) -> Result<usize, ExecError> {
    let overflow = || ExecError::ResourceLimit("share exchange allocation overflow".into());
    let cells = n.checked_mul(assets).ok_or_else(overflow)?;
    let revisions = input.source.terms().len();
    // Conservative live bound: common kernel planes and scratch, D*E marks,
    // revision/event bookkeeping, source validation serialization and clones.
    // Count the full private source owner without allocating a serialized copy;
    // an early-cutoff owner can retain document identities but zero visible terms.
    struct ByteCount(usize);
    impl std::io::Write for ByteCount {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len())
                .ok_or_else(|| std::io::Error::other("source size overflow"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut source_bytes = ByteCount(0);
    serde_json::to_writer(&mut source_bytes, input.source).map_err(|_| overflow())?;
    let bytes = cells
        .checked_mul(256)
        .and_then(|v| v.checked_add(n.checked_mul(4096)?))
        .and_then(|v| v.checked_add(assets.checked_mul(2048)?))
        .and_then(|v| v.checked_add(n.checked_mul(revisions)?.checked_mul(256)?))
        .and_then(|v| v.checked_add(revisions.checked_mul(4096)?))
        .and_then(|v| v.checked_add(source_bytes.0.checked_mul(16)?))
        .and_then(|v| v.checked_add(65536))
        .ok_or_else(overflow)?;
    Ok(bytes)
}

#[derive(Clone, Copy)]
struct Claim {
    resolution: usize,
    successor: usize,
    raw_quantity: f64,
    value: f64,
    kind: ShareExchangeMarkKind,
    source_row: usize,
    first_successor_scale: Option<f64>,
}

struct Event<'a> {
    predecessor: usize,
    revisions: &'a [ShareExchangeTerms],
    next_revision: usize,
    selected: Option<&'a ShareExchangeTerms>,
    converted: bool,
    resolution: Option<usize>,
    claim: Option<Claim>,
}

pub(super) struct ShareExchangeState<'a> {
    input: &'a ShareExchangeKernelInputs<'a>,
    close: &'a [f64],
    states: &'a [TradableState],
    symbols: BTreeMap<&'a str, usize>,
    events: Vec<Event<'a>>,
    converted: Vec<bool>,
    last_real_row: Vec<Option<usize>>,
    pub(super) terminal_pnl: Vec<f64>,
    position_adjustment: Vec<f64>,
    pending_marks: Vec<PendingShareExchangeMark>,
    resolutions: Vec<ShareExchangeResolution>,
    pub(super) pending_exposure_before_trading: Vec<[f64; 2]>,
}

impl<'a> ShareExchangeState<'a> {
    fn new(
        input: &'a ShareExchangeKernelInputs<'a>,
        close: &'a [f64],
        states: &'a [TradableState],
        n: usize,
        assets: usize,
    ) -> Result<Self, ExecError> {
        let cells = n
            .checked_mul(assets)
            .ok_or_else(|| invalid("D*N overflow"))?;
        if n == 0
            || assets == 0
            || input.dates.len() != n
            || input.symbols.len() != assets
            || input.share_scales.len() != cells
            || close.len() != cells
            || states.len() != cells
            || input.dates.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid("date/symbol/scale/market axes mismatch"));
        }
        let required = allocation_required(input, n, assets)?;
        if input.allocation_budget_bytes == 0 || required as u64 > input.allocation_budget_bytes {
            return Err(ExecError::ResourceLimit(format!(
                "share exchange requires {required} bytes, grant {}",
                input.allocation_budget_bytes
            )));
        }
        // This checks the owner and the historical run-cutoff boundary once.
        input
            .source
            .terms_at("", close_cutoff(input.dates[n - 1])?)
            .map_err(|error| invalid(format!("source: {error}")))?;
        let mut symbols = BTreeMap::new();
        for (i, symbol) in input.symbols.iter().enumerate() {
            if symbol.trim().is_empty() || symbols.insert(symbol.as_str(), i).is_some() {
                return Err(invalid("empty or duplicate symbol"));
            }
        }
        let mut events = exec_vec(input.source.terms().len(), "share exchange events")?;
        for revisions in input
            .source
            .terms()
            .chunk_by(|a, b| a.event_id == b.event_id)
        {
            if let Some(&predecessor) = symbols.get(revisions[0].predecessor.as_str()) {
                events.push(Event {
                    predecessor,
                    revisions,
                    next_revision: 0,
                    selected: None,
                    converted: false,
                    resolution: None,
                    claim: None,
                });
            }
        }
        events.sort_by_key(|e| e.predecessor);
        let mark_capacity = n
            .checked_mul(events.len())
            .ok_or_else(|| invalid("pending trace overflow"))?;
        let resolutions = exec_vec(events.len(), "share exchange resolutions")?;
        Ok(Self {
            input,
            close,
            states,
            symbols,
            events,
            converted: exec_filled(assets, false, "converted predecessors")?,
            last_real_row: exec_filled(assets, None, "exchange last-real rows")?,
            terminal_pnl: exec_filled(n, 0.0, "exchange terminal PnL")?,
            position_adjustment: exec_filled(cells, 0.0, "exchange non-trade adjustments")?,
            pending_marks: exec_vec(mark_capacity, "pending exchange marks")?,
            resolutions,
            pending_exposure_before_trading: exec_filled(n, [0.0; 2], "pending exposure")?,
        })
    }

    fn scale(&self, row: usize, asset: usize) -> Result<f64, ExecError> {
        let scale = self.input.share_scales[row * self.input.symbols.len() + asset];
        if !scale.is_finite() || scale <= 0.0 {
            return Err(invalid(format!(
                "missing/non-positive share scale at row {row}, {}",
                self.input.symbols[asset]
            )));
        }
        Ok(scale)
    }

    fn quote(&self, row: usize, asset: usize) -> Result<f64, ExecError> {
        let price = self.close[row * self.input.symbols.len() + asset];
        if !price.is_finite() || price <= 0.0 {
            return Err(invalid("required successor close unavailable"));
        }
        Ok(price)
    }

    fn check_claim_scale(&self, claim: &Claim, row: usize) -> Result<f64, ExecError> {
        let scale = self.scale(row, claim.successor)?;
        if claim
            .first_successor_scale
            .is_some_and(|previous| previous.to_bits() != scale.to_bits())
        {
            return Err(invalid(
                "successor adjustment changed while entitlement pending",
            ));
        }
        Ok(scale)
    }

    pub(super) fn converted(&self, asset: usize) -> bool {
        self.converted[asset]
    }

    pub(super) fn start_row(
        &mut self,
        row: usize,
        position: &mut [f64],
        last_mark: &mut [Option<f64>],
    ) -> Result<(), ExecError> {
        let date = Date::try_from(self.input.dates[row])
            .map_err(|e| invalid(format!("trading date out of range: {e}")))?;
        let cutoff = close_cutoff(self.input.dates[row])?;
        let assets = self.input.symbols.len();
        for e in 0..self.events.len() {
            let event = &mut self.events[e];
            while let Some(term) = event.revisions.get(event.next_revision) {
                if term.visible_from > cutoff {
                    break;
                }
                if event.resolution.is_some() && self.input.source.schema_version() == 1 {
                    return Err(invalid(format!(
                        "{} revised after a nonzero conversion; fresh reviewed run required",
                        term.event_id
                    )));
                }
                let rec_td = TradingDate::from(term.recognition_date());
                if rec_td >= self.input.dates[0]
                    && rec_td <= self.input.dates[self.input.dates.len() - 1]
                    && !self.input.dates.contains(&rec_td)
                {
                    return Err(invalid(format!(
                        "{} conversion session absent from axis",
                        term.event_id
                    )));
                }
                event.selected = Some(term);
                event.next_revision += 1;
            }
            let Some(term) = event.selected else {
                continue;
            };
            if !event.converted && term.recognition_date() < date {
                if row != 0 {
                    return Err(invalid(
                        "conversion was missed; cannot retroactively execute",
                    ));
                }
                event.converted = true;
                self.converted[event.predecessor] = true;
            }
        }
        // All before-trading recognition precedes every release and target.
        for e in 0..self.events.len() {
            if self.events[e]
                .selected
                .is_some_and(|t| t.rights_from == Some(date))
                && !self.events[e].converted
            {
                if self.states[row * assets + self.events[e].predecessor] != TradableState::Delisted
                {
                    return Err(invalid(
                        "rights recognition requires genuine delisted state",
                    ));
                }
                self.recognize(e, row, position, last_mark, true)?;
            }
        }
        for e in 0..self.events.len() {
            let event = &self.events[e];
            let Some(term) = event.selected else {
                continue;
            };
            let Some(claim) = event.claim else {
                continue;
            };
            let state = self.states[row * assets + claim.successor];
            if state == TradableState::Delisted
                || (term.available_from.is_some_and(|day| date >= day)
                    && state == TradableState::OutsideParticipation)
            {
                return Err(invalid(
                    "pending successor is terminal or unavailable after share availability",
                ));
            }
            let observed_scale = self.input.share_scales[row * assets + claim.successor];
            if claim.first_successor_scale.is_some()
                && observed_scale.is_finite()
                && observed_scale > 0.0
            {
                self.check_claim_scale(&claim, row)?;
            }
            if term.available_from.is_none_or(|day| date < day) || !current_real(state) {
                continue;
            }
            let scale = self.check_claim_scale(&claim, row)?;
            let incoming = finite(claim.raw_quantity / scale)?;
            if incoming == 0.0 {
                return Err(invalid("nonzero release quantity underflow"));
            }
            let reference = last_mark[claim.successor].unwrap_or(self.quote(row, claim.successor)?);
            self.terminal_pnl[row] =
                finite(self.terminal_pnl[row] + finite(incoming * reference - claim.value)?)?;
            position[claim.successor] = finite(position[claim.successor] + incoming)?;
            last_mark[claim.successor] = Some(reference);
            self.position_adjustment[row * assets + claim.successor] =
                finite(self.position_adjustment[row * assets + claim.successor] + incoming)?;
            let resolution = &mut self.resolutions[claim.resolution];
            resolution.release_row = Some(row);
            resolution.successor_quantity = Some(incoming);
            resolution.successor_scale = Some(scale);
            if term != &resolution.terms {
                resolution.release_terms = Some(term.clone());
            }
            self.events[e].claim = None;
        }
        for (i, quantity) in position.iter().enumerate() {
            if self.converted[i] && *quantity != 0.0 {
                return Err(invalid("converted predecessor has reopened"));
            }
        }
        Ok(())
    }

    pub(super) fn pinned_exposure(&self, booksize: f64) -> Result<(f64, f64), ExecError> {
        let (mut long, mut short) = (0.0, 0.0);
        for event in &self.events {
            if let Some(claim) = event.claim {
                let value = claim.value / booksize;
                if value >= 0.0 {
                    long = finite(long + value)?;
                } else {
                    short = finite(short - value)?;
                }
            }
        }
        Ok((long, short))
    }

    fn recognize(
        &mut self,
        e: usize,
        row: usize,
        position: &mut [f64],
        last_mark: &[Option<f64>],
        before_trading: bool,
    ) -> Result<(), ExecError> {
        let term = self.events[e]
            .selected
            .ok_or_else(|| invalid("missing selected recognition"))?;
        let old = self.events[e].predecessor;
        let assets = self.input.symbols.len();
        self.events[e].converted = true;
        self.converted[old] = true;
        let quantity = position[old];
        if quantity != 0.0 {
            let successor = *self.symbols.get(term.successor.as_str()).ok_or_else(|| {
                invalid(format!(
                    "held {} successor {} is outside supplied axis",
                    term.event_id, term.successor
                ))
            })?;
            if self.events.iter().any(|event| {
                event.predecessor == successor
                    && event.revisions.iter().any(|other| {
                        TradingDate::from(other.recognition_date())
                            <= self.input.dates[self.input.dates.len() - 1]
                    })
            }) {
                return Err(invalid(
                    "overlapping share-exchange chains require a separate policy",
                ));
            }
            let last_row = self.last_real_row[old]
                .ok_or_else(|| invalid("conversion has no real predecessor mark"))?;
            let scale = self.scale(last_row, old)?;
            for t in last_row..if before_trading { row } else { row + 1 } {
                if self.scale(t, old)?.to_bits() != scale.to_bits() {
                    return Err(invalid(
                        "predecessor adjustment changed after its last real mark",
                    ));
                }
            }
            let carrying = finite(
                quantity
                    * last_mark[old].ok_or_else(|| invalid("missing predecessor carrying mark"))?,
            )?;
            let ratio = term.ratio();
            let raw = finite(quantity * scale * ratio)?;
            if raw == 0.0 {
                return Err(invalid("nonzero entitlement underflow"));
            }
            let resolution = self.resolutions.len();
            self.resolutions.push(ShareExchangeResolution {
                terms: term.clone(),
                release_terms: None,
                predecessor: old,
                successor,
                conversion_row: row,
                predecessor_quantity: quantity,
                predecessor_scale: scale,
                raw_entitlement: raw,
                release_row: None,
                successor_quantity: None,
                successor_scale: None,
            });
            self.events[e].resolution = Some(resolution);
            self.events[e].claim = Some(Claim {
                resolution,
                successor,
                raw_quantity: raw,
                value: carrying,
                kind: ShareExchangeMarkKind::PredecessorCarryingValue,
                source_row: last_row,
                first_successor_scale: None,
            });
            self.position_adjustment[row * assets + old] -= quantity;
            position[old] = 0.0;
        }
        Ok(())
    }

    pub(super) fn end_row(
        &mut self,
        row: usize,
        position: &mut [f64],
        last_mark: &[Option<f64>],
    ) -> Result<(), ExecError> {
        let assets = self.input.symbols.len();
        let date = Date::try_from(self.input.dates[row])
            .map_err(|e| invalid(format!("trading date out of range: {e}")))?;
        for i in 0..assets {
            if current_real(self.states[row * assets + i]) && !self.converted[i] {
                self.last_real_row[i] = Some(row);
            }
        }
        for e in 0..self.events.len() {
            let Some(term) = self.events[e].selected else {
                continue;
            };
            if !self.events[e].converted && term.conversion_after_close == Some(date) {
                self.recognize(e, row, position, last_mark, false)?;
            }
            if let Some(mut claim) = self.events[e].claim {
                let state = self.states[row * assets + claim.successor];
                if state == TradableState::Delisted
                    || (term.available_from.is_some_and(|day| date >= day)
                        && state == TradableState::OutsideParticipation)
                {
                    return Err(invalid("pending successor is terminal or unavailable"));
                }
                if current_real(state) {
                    let scale = self.check_claim_scale(&claim, row)?;
                    let value =
                        finite(claim.raw_quantity * self.quote(row, claim.successor)? / scale)?;
                    self.terminal_pnl[row] = finite(self.terminal_pnl[row] + value - claim.value)?;
                    claim.value = value;
                    claim.kind = ShareExchangeMarkKind::SuccessorClose;
                    claim.source_row = row;
                    claim.first_successor_scale.get_or_insert(scale);
                }
                self.pending_marks.push(PendingShareExchangeMark {
                    event: claim.resolution,
                    row,
                    raw_quantity: claim.raw_quantity,
                    value: claim.value,
                    kind: claim.kind,
                    source_row: claim.source_row,
                });
                self.events[e].claim = Some(claim);
            }
        }
        Ok(())
    }
}

/// A whole empty-start T2 numeric replay, never a fold continuation or v1
/// warehouse result. Data-owner authentication remains the strict adapter's job.
#[allow(
    clippy::too_many_arguments,
    reason = "quarantined share-exchange T2 kernel mirrors serial_matrix_signed_factor flat-slice ABI"
)]
pub fn serial_matrix_signed_factor_share_exchange(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    caliber: FixedBooksizeAdditive,
    exchange: &ShareExchangeKernelInputs<'_>,
) -> Result<ShareExchangeKernelOutput, ExecError> {
    super::validate_signed_factor_inputs(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        caliber,
    )?;
    let mut state = ShareExchangeState::new(exchange, close, tradable_state, n, n_assets)?;
    let ordinary = serial_matrix_signed_factor_impl(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        None,
        &crate::nav_account::RebalanceSchedule::Daily,
        caliber,
        Some(&mut state),
        false,
    )?;
    Ok(ShareExchangeKernelOutput {
        ordinary,
        source_fingerprint: exchange.source.fingerprint().into(),
        terminal_pnl: state.terminal_pnl,
        position_adjustment: state.position_adjustment,
        pending_marks: state.pending_marks,
        resolutions: state.resolutions,
        pending_exposure_before_trading: state.pending_exposure_before_trading,
    })
}

#[cfg(test)]
pub(super) mod tests;

#[cfg(test)]
pub use tests::hongyuan_carry_fixture;
