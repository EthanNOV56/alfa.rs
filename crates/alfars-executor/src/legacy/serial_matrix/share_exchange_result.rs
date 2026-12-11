//! Durable evidence for the explicit CR-127 T2 route; no account or T1 state.
use super::*;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShareExchangePriceObservation {
    pub row: usize,
    pub instrument: usize,
    pub price: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShareExchangeEvidence {
    pub source: ShareExchangeSnapshot,
    pub scales: DailyShareScale,
    pub resolutions: Vec<ShareExchangeResolution>,
    pub pending_marks: Vec<PendingShareExchangeMark>,
    pub conversion_marks: Vec<ShareExchangePriceObservation>,
    pub pending_observations: Vec<ShareExchangePriceObservation>,
    pub release_references: Vec<Option<ShareExchangePriceObservation>>,
    pub pending_exposure_before_trading: Vec<[f64; 2]>,
}

type EvidenceEvent<'a> = (
    usize,
    &'a [alfars_contracts::market::corporate_actions::ShareExchangeTerms],
    usize,
    Option<&'a alfars_contracts::market::corporate_actions::ShareExchangeTerms>,
    bool,
);

fn invalid(message: impl Into<String>) -> ExecError {
    ExecError::Internal(format!("share-exchange evidence: {}", message.into()))
}

fn exact(actual: f64, expected: f64, role: &str) -> Result<(), ExecError> {
    if !actual.is_finite() || !expected.is_finite() || actual.to_bits() != expected.to_bits() {
        return Err(invalid(format!("{role} arithmetic mismatch")));
    }
    Ok(())
}

pub(super) fn required_bytes(
    ordinary: usize,
    d: usize,
    n: usize,
    source: &ShareExchangeSnapshot,
    scales: &DailyShareScale,
) -> Result<usize, ExecError> {
    let overflow = || ExecError::ResourceLimit("share-exchange owner allocation overflow".into());
    let kernel = share_exchange::allocation_required(
        &ShareExchangeKernelInputs {
            dates: scales.dates(),
            symbols: scales.symbols(),
            source,
            share_scales: &[],
            allocation_budget_bytes: 0,
        },
        d,
        n,
    )?;
    let owner = alfars_core::codec::canonical_json::canonical_json_exact_len(&(source, scales))
        .map_err(|_| overflow())?;
    ordinary
        .checked_add(kernel)
        .and_then(|v| v.checked_add(owner.checked_mul(8)?))
        .and_then(|v| v.checked_add(d.checked_mul(n)?.checked_mul(8)?))
        .and_then(|v| v.checked_add(d.checked_mul(source.terms().len())?.checked_mul(256)?))
        .ok_or_else(overflow)
}

pub(super) fn validate_inputs(
    source: &ShareExchangeSnapshot,
    scales: &DailyShareScale,
    market: &SerialMarketInputs,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
) -> Result<(), ExecError> {
    source
        .validate_integrity()
        .map_err(|e| invalid(e.to_string()))?;
    scales
        .validate_prices(&market.close, &market.execution_price)
        .map_err(|e| invalid(e.to_string()))?;
    if scales.dates() != dates
        || scales.instruments() != instruments
        || source.run_cutoff().micros() > market.close.version.as_of_micros
        || dates.last().is_none_or(|d| {
            !share_exchange::close_cutoff(*d).is_ok_and(|t| t <= source.run_cutoff())
        })
    {
        return Err(invalid("source cutoff or scale axes do not match market"));
    }
    Ok(())
}

fn real(state: TradableState) -> bool {
    matches!(
        state,
        TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown
    )
}

impl ShareExchangeEvidence {
    pub(super) fn from_output(
        source: &ShareExchangeSnapshot,
        scales: &DailyShareScale,
        close: &[f64],
        states: &[TradableState],
        output: &ShareExchangeKernelOutput,
    ) -> Result<Self, ExecError> {
        let n = scales.instruments().len();
        let quote = |row, instrument| ShareExchangePriceObservation {
            row,
            instrument,
            price: close[row * n + instrument],
        };
        let last = |end, instrument| (0..end).rev().find(|t| real(states[t * n + instrument]));
        let mut conversion_marks = exec_vec(output.resolutions.len(), "conversion marks")?;
        let mut release_references = exec_vec(output.resolutions.len(), "release references")?;
        for r in &output.resolutions {
            let row = last(
                r.conversion_row + usize::from(r.terms.rights_from.is_none()),
                r.predecessor,
            )
            .ok_or_else(|| invalid("no predecessor mark"))?;
            conversion_marks.push(quote(row, r.predecessor));
            release_references.push(
                r.release_row
                    .map(|t| quote(last(t, r.successor).unwrap_or(t), r.successor)),
            );
        }
        let mut pending_observations =
            exec_vec(output.pending_marks.len(), "pending observations")?;
        for mark in &output.pending_marks {
            pending_observations.push(match mark.kind {
                ShareExchangeMarkKind::PredecessorCarryingValue => {
                    conversion_marks[mark.event].clone()
                }
                ShareExchangeMarkKind::SuccessorClose => {
                    quote(mark.source_row, output.resolutions[mark.event].successor)
                }
            });
        }
        Ok(Self {
            source: source.clone(),
            scales: scales.clone(),
            resolutions: output.resolutions.clone(),
            pending_marks: output.pending_marks.clone(),
            conversion_marks,
            pending_observations,
            release_references,
            pending_exposure_before_trading: output.pending_exposure_before_trading.clone(),
        })
    }

    pub(super) fn validate(&self, result: &SerialFactorResult) -> Result<(), ExecError> {
        self.source
            .validate_integrity()
            .map_err(|e| invalid(e.to_string()))?;
        self.scales
            .validate_integrity()
            .map_err(|e| invalid(e.to_string()))?;
        let d = result.dates.len();
        let n = result.instruments.len();
        if self.scales.dates() != result.dates
            || self.scales.instruments() != result.instruments
            || self.scales.close_version() != &result.input_versions.close
            || self.scales.execution_version() != &result.input_versions.execution_price
            || self.source.run_cutoff().micros() > result.input_versions.close.as_of_micros
            || share_exchange::close_cutoff(result.dates[d - 1])? > self.source.run_cutoff()
            || self.conversion_marks.len() != self.resolutions.len()
            || self.release_references.len() != self.resolutions.len()
            || self.pending_observations.len() != self.pending_marks.len()
            || self.pending_exposure_before_trading.len() != d
        {
            return Err(invalid(
                "owner axes, versions, cutoff or trace shape mismatch",
            ));
        }
        let symbols = self.scales.symbols();
        let end_cutoff = share_exchange::close_cutoff(result.dates[d - 1])?;
        let scale = |t, i| {
            self.scales
                .scale(t, i)
                .ok_or_else(|| invalid("unavailable share scale"))
        };
        let check_quote = |q: &ShareExchangePriceObservation, last: usize, asset: usize| {
            if q.row > last || q.instrument != asset || !q.price.is_finite() || q.price <= 0.0 {
                return Err(invalid("invalid price observation coordinates"));
            }
            // When the ordinary owner also uses this observation it must agree.
            let cell = q.row * n + asset;
            if result.valuation_marks.source_dates[cell] == Some(result.dates[q.row])
                && result.valuation_marks.prices[cell]
                    .is_some_and(|p| p.to_bits() != q.price.to_bits())
            {
                return Err(invalid("observation differs from ordinary valuation"));
            }
            Ok(())
        };
        for (event, r) in self.resolutions.iter().enumerate() {
            if r.predecessor >= n
                || r.successor >= n
                || r.predecessor == r.successor
                || r.conversion_row >= d
                || r.predecessor_quantity == 0.0
                || r.terms.predecessor != symbols[r.predecessor]
                || r.terms.successor != symbols[r.successor]
                || r.terms
                    .conversion_after_close
                    .or(r.terms.rights_from)
                    .map(TradingDate::from)
                    != Some(result.dates[r.conversion_row])
                || self.resolutions[..event]
                    .iter()
                    .any(|p| p.terms.event_id == r.terms.event_id)
                || (event > 0
                    && (
                        self.resolutions[event - 1].conversion_row,
                        self.resolutions[event - 1].terms.rights_from.is_none(),
                        self.resolutions[event - 1].predecessor,
                    ) >= (
                        r.conversion_row,
                        r.terms.rights_from.is_none(),
                        r.predecessor,
                    ))
            {
                return Err(invalid("invalid or unordered resolution"));
            }
            let cutoff = share_exchange::close_cutoff(result.dates[r.conversion_row])?;
            let selected = self
                .source
                .terms()
                .iter()
                .rev()
                .find(|term| term.event_id == r.terms.event_id && term.visible_from <= cutoff);
            if selected != Some(&r.terms)
                || (self.source.schema_version() == 1
                    && self.source.terms().iter().any(|term| {
                        term.event_id == r.terms.event_id
                            && term.revision > r.terms.revision
                            && term.visible_from <= end_cutoff
                    }))
            {
                return Err(invalid("unselected terms or post-conversion revision"));
            }
            if self.source.terms().iter().any(|term| {
                term.predecessor == r.terms.successor
                    && TradingDate::from(term.recognition_date()) <= result.dates[d - 1]
            }) {
                return Err(invalid("unsupported overlapping conversion chain"));
            }
            let q = &self.conversion_marks[event];
            let mark_end = r.conversion_row + usize::from(r.terms.rights_from.is_none());
            if mark_end == 0 {
                return Err(invalid("recognition has no prior mark"));
            }
            check_quote(q, mark_end - 1, r.predecessor)?;
            for t in q.row..mark_end {
                exact(
                    r.predecessor_scale,
                    scale(t, r.predecessor)?,
                    "predecessor scale",
                )?;
            }
            let ratio = r.terms.ratio();
            exact(
                r.raw_entitlement,
                r.predecessor_quantity * r.predecessor_scale * ratio,
                "raw entitlement",
            )?;
            if r.raw_entitlement == 0.0 {
                return Err(invalid("entitlement underflow"));
            }
            match (
                r.release_row,
                r.successor_quantity,
                r.successor_scale,
                &self.release_references[event],
            ) {
                (None, None, None, None) if r.release_terms.is_none() => {}
                (Some(t), Some(quantity), Some(s), Some(reference))
                    if t > r.conversion_row && t < d && quantity != 0.0 =>
                {
                    let selected = self.source.terms().iter().rev().find(|term| {
                        term.event_id == r.terms.event_id
                            && term.visible_from
                                <= share_exchange::close_cutoff(result.dates[t])
                                    .expect("validated date")
                    });
                    let release_terms = r.release_terms.as_ref().unwrap_or(&r.terms);
                    if selected != Some(release_terms)
                        || release_terms
                            .available_from
                            .is_none_or(|date| TradingDate::from(date) > result.dates[t])
                        || (r.release_terms.is_some()
                            && (self.source.schema_version() != 2 || release_terms == &r.terms))
                    {
                        return Err(invalid("unselected or premature release terms"));
                    }
                    check_quote(reference, t, r.successor)?;
                    exact(s, scale(t, r.successor)?, "release scale")?;
                    exact(quantity, r.raw_entitlement / s, "release quantity")?;
                }
                _ => return Err(invalid("release fields disagree")),
            }
        }
        // This is an arithmetic trace check, not a target-weight/matching replay.
        // Start-of-row releases must precede ordinary deltas; conversions follow them.
        let mut position = exec_filled(n, 0.0, "evidence positions")?;
        let mut adjustment = exec_filled(n, 0.0, "evidence adjustments")?;
        let mut claims: Vec<Option<(f64, ShareExchangePriceObservation, Option<f64>)>> =
            exec_filled(self.resolutions.len(), None, "evidence claims")?;
        let mut order: Vec<usize> = (0..self.resolutions.len()).collect();
        order.sort_by_key(|e| self.resolutions[*e].predecessor);
        // Walk every registered on-axis event, including zero-quantity events.
        // Otherwise deleting an entire conversion trace could escape detection.
        let mut events = Vec::new();
        for revisions in self
            .source
            .terms()
            .chunk_by(|a, b| a.event_id == b.event_id)
        {
            if let Some(asset) = symbols.iter().position(|s| *s == revisions[0].predecessor) {
                events.push((asset, revisions, 0usize, None, false));
            }
        }
        events.sort_by_key(|event| event.0);
        let mut converted = exec_filled(n, false, "evidence converted instruments")?;
        let mut mark_index = 0;
        for t in 0..d {
            adjustment.fill(0.0);
            let mut terminal = 0.0;
            let cutoff = share_exchange::close_cutoff(result.dates[t])?;
            for (asset, revisions, next, selected, done) in &mut events {
                while *next < revisions.len() && revisions[*next].visible_from <= cutoff {
                    let term = &revisions[*next];
                    let rec_td = TradingDate::from(term.recognition_date());
                    if rec_td >= result.dates[0]
                        && rec_td <= result.dates[d - 1]
                        && !result.dates.contains(&rec_td)
                    {
                        return Err(invalid("conversion session absent from axis"));
                    }
                    *selected = Some(term);
                    *next += 1;
                }
                if !*done
                    && selected.is_some_and(|term| {
                        TradingDate::from(term.recognition_date()) < result.dates[t]
                    })
                {
                    if t != 0 {
                        return Err(invalid("missed conversion"));
                    }
                    *done = true;
                    converted[*asset] = true;
                }
            }
            let recognize =
                |before_trading: bool,
                 events: &mut [EvidenceEvent<'_>],
                 converted: &mut [bool],
                 position: &mut [f64],
                 adjustment: &mut [f64],
                 claims: &mut [Option<(f64, ShareExchangePriceObservation, Option<f64>)>]|
                 -> Result<(), ExecError> {
                    for (asset, _, _, selected, done) in events {
                        if !*done
                            && selected.is_some_and(|term| {
                                TradingDate::from(term.recognition_date()) == result.dates[t]
                                    && term.rights_from.is_some() == before_trading
                            })
                        {
                            let term = selected.expect("selected conversion");
                            let resolution = self
                                .resolutions
                                .iter()
                                .find(|r| r.terms.event_id == term.event_id);
                            if (position[*asset] == 0.0) != resolution.is_none() {
                                return Err(invalid(
                                    "missing nonzero conversion or spurious zero conversion",
                                ));
                            }
                            *done = true;
                            converted[*asset] = true;
                        }
                    }
                    for &event in &order {
                        let r = &self.resolutions[event];
                        if r.conversion_row == t && r.terms.rights_from.is_some() == before_trading
                        {
                            exact(
                                position[r.predecessor],
                                r.predecessor_quantity,
                                "conversion position",
                            )?;
                            adjustment[r.predecessor] -= position[r.predecessor];
                            position[r.predecessor] = 0.0;
                            let q = self.conversion_marks[event].clone();
                            claims[event] = Some((r.predecessor_quantity * q.price, q, None));
                        }
                    }
                    Ok(())
                };
            recognize(
                true,
                &mut events,
                &mut converted,
                &mut position,
                &mut adjustment,
                &mut claims,
            )?;
            for &event in &order {
                let r = &self.resolutions[event];
                if r.release_row == Some(t) {
                    let (value, prior_quote, first_scale) = claims[event]
                        .take()
                        .ok_or_else(|| invalid("release has no pending claim"))?;
                    let quantity = r.successor_quantity.expect("checked release");
                    let reference = self.release_references[event]
                        .as_ref()
                        .expect("checked reference");
                    if prior_quote.instrument == r.successor && reference.row < prior_quote.row {
                        return Err(invalid("release reference predates known successor quote"));
                    }
                    if let Some(s) = first_scale {
                        exact(scale(t, r.successor)?, s, "pending release scale")?;
                    }
                    terminal += quantity * reference.price - value;
                    position[r.successor] += quantity;
                    adjustment[r.successor] += quantity;
                }
            }
            let mut exposure = [0.0; 2];
            for &event in &order {
                if let Some((value, _, _)) = &claims[event] {
                    let value = value / result.caliber.booksize;
                    if value >= 0.0 {
                        exposure[0] += value;
                    } else {
                        exposure[1] -= value;
                    }
                }
            }
            for (actual, expected) in self.pending_exposure_before_trading[t].iter().zip(exposure) {
                exact(*actual, expected, "pending exposure before trading")?;
            }
            for (i, quantity) in position.iter_mut().enumerate() {
                *quantity += result.executed_delta.quantities[t * n + i];
            }
            recognize(
                false,
                &mut events,
                &mut converted,
                &mut position,
                &mut adjustment,
                &mut claims,
            )?;
            for &event in &order {
                let r = &self.resolutions[event];
                if let Some((value, prior, first_scale)) = &mut claims[event] {
                    let mark = self
                        .pending_marks
                        .get(mark_index)
                        .ok_or_else(|| invalid("missing pending mark"))?;
                    let observation = &self.pending_observations[mark_index];
                    if mark.row != t || mark.event != event || mark.source_row != observation.row {
                        return Err(invalid("pending mark order/coordinates differ"));
                    }
                    exact(mark.raw_quantity, r.raw_entitlement, "pending quantity")?;
                    match mark.kind {
                        ShareExchangeMarkKind::PredecessorCarryingValue => {
                            if observation != &self.conversion_marks[event] || prior != observation
                            {
                                return Err(invalid(
                                    "predecessor carry fabricated a successor quote",
                                ));
                            }
                        }
                        ShareExchangeMarkKind::SuccessorClose => {
                            check_quote(observation, t, r.successor)?;
                            if observation.row < r.conversion_row || observation.row < prior.row {
                                return Err(invalid("successor observation predates claim"));
                            }
                            let s = scale(observation.row, r.successor)?;
                            if let Some(first) = first_scale {
                                exact(s, *first, "pending scale")?;
                            }
                            first_scale.get_or_insert(s);
                            if observation.row == t {
                                let next = r.raw_entitlement * observation.price / s;
                                terminal = terminal + next - *value;
                                *value = next;
                            } else if observation != prior {
                                return Err(invalid("no-quote day changed its observation"));
                            }
                        }
                    }
                    if let Some(first) = first_scale
                        && let Some(s) = self.scales.scale(t, r.successor)
                    {
                        exact(s, *first, "pending daily scale")?;
                    }
                    exact(mark.value, *value, "pending value")?;
                    *prior = observation.clone();
                    mark_index += 1;
                }
            }
            for i in 0..n {
                exact(
                    adjustment[i],
                    result.terminal_position_adjustment.quantities[t * n + i],
                    "position adjustment",
                )?;
                exact(
                    position[i],
                    result.ending_position.quantities[t * n + i],
                    "ending position",
                )?;
                if converted[i] && position[i] != 0.0 {
                    return Err(invalid("converted predecessor reopened"));
                }
            }
            exact(terminal, result.terminal_pnl[t], "terminal PnL")?;
        }
        if mark_index != self.pending_marks.len() {
            return Err(invalid("extra pending marks"));
        }
        Ok(())
    }
}
