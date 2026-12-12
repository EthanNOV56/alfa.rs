//! Core panel constants, price-basis field helpers, `BoundCalendar`, and `PanelCore` invariants (L1).

use std::collections::BTreeSet;
use std::sync::Arc;

use alfars_core::time::{CalendarSemantics, CalendarSet, Timestamp, TradingDate};

use crate::Sha256Hasher;
use crate::schema::master::{PANEL_CALENDAR_RULE_SCHEMA, cn_equity_sessions};
use crate::schema::types::{
    AdjustmentAnchor, BoundCalendar, CalendarDay, CalendarFacts, CalendarKind, CalendarVersion,
    DataError, FieldName, InstrumentId, MissingReason, PanelCalendarLineage, PanelCore,
    PanelPriceBasis, PanelWire,
};

pub const PANEL_LAYOUT: &str = "channel_date_instrument_c";
pub const PANEL_WIRE_SCHEMA: &str = "panel.v1";
pub const PANEL_WIRE_MAX_SCALAR_WRITE_BYTES: usize = 64;
pub(super) const PANEL_CALENDAR_CONTENT_SCHEMA: &str = "tushare_trade_cal_projection.v1";

pub(super) fn panel_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

/// CR-202: Underlying physical raw column name for an explicit `raw_*`
/// nominal escape-hatch field, or `None` for ordinary canonical fields.
pub fn raw_escape_hatch_physical_field(field: &str) -> Option<&'static str> {
    match field {
        "raw_open" => Some("open"),
        "raw_high" => Some("high"),
        "raw_low" => Some("low"),
        "raw_close" => Some("close"),
        "raw_prev_close" => Some("prev_close"),
        "raw_vwap" => Some("vwap"),
        "raw_volume" => Some("volume"),
        _ => None,
    }
}

/// CR-202 (Q1=A): Price fields scaled by `* adj_factor(t)` under
/// `PanelPriceBasis::BackwardAdjusted { anchor: AdjustmentAnchor::Cumulative }`.
pub fn is_cumulative_adjusted_price_field(field: &str) -> bool {
    matches!(
        field,
        "open" | "high" | "low" | "close" | "prev_close" | "vwap"
    )
}

/// CR-202 (Q2=A): Volume field scaled by `/ adj_factor(t)` under
/// `PanelPriceBasis::BackwardAdjusted { anchor: AdjustmentAnchor::Cumulative }`.
pub fn is_cumulative_adjusted_volume_field(field: &str) -> bool {
    field == "volume"
}

pub fn is_cumulative_adjusted_field(field: &str) -> bool {
    is_cumulative_adjusted_price_field(field) || is_cumulative_adjusted_volume_field(field)
}

/// CR-202: Physical input column union required to materialize `output_fields`
/// under `price_basis`.
pub fn required_physical_input_fields(
    output_fields: &[FieldName],
    price_basis: PanelPriceBasis,
) -> Vec<FieldName> {
    let mut needed: BTreeSet<String> = BTreeSet::new();
    match price_basis {
        PanelPriceBasis::Raw => {
            for field in output_fields {
                needed.insert(field.as_str().to_string());
            }
        }
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::FirstValid,
        } => {
            for field in output_fields {
                needed.insert(field.as_str().to_string());
            }
            needed.insert("adj_factor".to_string());
        }
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        } => {
            let mut needs_adj = false;
            for field in output_fields {
                if let Some(physical) = raw_escape_hatch_physical_field(field.as_str()) {
                    needed.insert(physical.to_string());
                } else {
                    if is_cumulative_adjusted_field(field.as_str()) {
                        needs_adj = true;
                    }
                    needed.insert(field.as_str().to_string());
                }
            }
            if needs_adj {
                needed.insert("adj_factor".to_string());
            }
        }
    }
    needed.into_iter().map(FieldName::new).collect()
}

pub(super) fn strictly_increasing<T: PartialOrd>(axis: &[T]) -> bool {
    axis.windows(2).all(|pair| pair[0] < pair[1])
}

pub(super) fn digest_hex(hasher: Sha256Hasher) -> String {
    hasher.finalize_hex()
}

pub(super) fn hash_len_prefixed(hasher: &mut Sha256Hasher, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

pub(super) fn calendar_content_fingerprint(days: &[CalendarDay]) -> Result<String, DataError> {
    if days.is_empty() {
        return Err(panel_error("BoundCalendar requires calendar days"));
    }
    if !days.windows(2).all(|pair| pair[0].date < pair[1].date) {
        return Err(panel_error(
            "BoundCalendar dates must be strictly increasing and unique",
        ));
    }
    let mut hasher = Sha256Hasher::new();
    hash_len_prefixed(&mut hasher, PANEL_CALENDAR_CONTENT_SCHEMA.as_bytes());
    hasher.update((days.len() as u64).to_be_bytes());
    for day in days {
        hasher.update(day.date.days().to_be_bytes());
        hasher.update([u8::from(!day.sessions.is_empty())]);
    }
    Ok(digest_hex(hasher))
}

impl BoundCalendar {
    pub fn try_new(source: String, facts: Arc<CalendarFacts>) -> Result<Self, DataError> {
        if source.is_empty() {
            return Err(panel_error("BoundCalendar source must be non-empty"));
        }
        if facts.market != "CN" {
            return Err(panel_error(format!(
                "BoundCalendar market must be \"CN\", got {:?}",
                facts.market
            )));
        }
        if facts.kind != CalendarKind::Trading {
            return Err(panel_error(format!(
                "BoundCalendar requires Trading facts, got {:?}",
                facts.kind
            )));
        }
        if facts.published_at.micros() == 0 {
            return Err(panel_error(
                "BoundCalendar published_at must come from a real observation",
            ));
        }
        for day in &facts.days {
            if !day.sessions.is_empty() && day.sessions != cn_equity_sessions(day.date)? {
                return Err(panel_error(format!(
                    "calendar day {:?} does not match {PANEL_CALENDAR_RULE_SCHEMA}",
                    day.date
                )));
            }
        }
        let content_fingerprint = calendar_content_fingerprint(&facts.days)?;
        let lineage = PanelCalendarLineage {
            source,
            market: facts.market.clone(),
            kind: facts.kind,
            version: facts.version,
            published_at: facts.published_at,
            rule_schema: PANEL_CALENDAR_RULE_SCHEMA.to_string(),
            content_fingerprint,
        };
        let mut set = CalendarSet::new();
        set.insert(facts)
            .map_err(|error| panel_error(format!("cannot insert BoundCalendar facts: {error}")))?;
        let semantics = CalendarSemantics::new(&set).map_err(|error| {
            panel_error(format!("cannot construct BoundCalendar semantics: {error}"))
        })?;
        if semantics.market() != lineage.market {
            return Err(panel_error(
                "BoundCalendar semantics and lineage market disagree",
            ));
        }
        Ok(Self { semantics, lineage })
    }

    pub fn semantics(&self) -> &CalendarSemantics {
        &self.semantics
    }

    pub fn lineage(&self) -> &PanelCalendarLineage {
        &self.lineage
    }
}

impl PanelCalendarLineage {
    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn market(&self) -> &str {
        &self.market
    }

    pub fn kind(&self) -> &CalendarKind {
        &self.kind
    }

    pub fn version(&self) -> CalendarVersion {
        self.version
    }

    pub fn published_at(&self) -> Timestamp {
        self.published_at
    }

    pub fn rule_schema(&self) -> &str {
        &self.rule_schema
    }

    pub fn content_fingerprint(&self) -> &str {
        &self.content_fingerprint
    }
}

impl PanelCore {
    pub fn try_new(
        channel_count: usize,
        dates: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        values: Vec<f64>,
        missing: Vec<Option<MissingReason>>,
    ) -> Result<Self, DataError> {
        if channel_count == 0 {
            return Err(panel_error("PanelCore requires at least one channel"));
        }
        if !strictly_increasing(&dates) {
            return Err(panel_error(
                "PanelCore dates must be strictly increasing and unique",
            ));
        }
        if !strictly_increasing(&instruments) {
            return Err(panel_error(
                "PanelCore instruments must be strictly increasing and unique",
            ));
        }
        let expected = channel_count
            .checked_mul(dates.len())
            .and_then(|n| n.checked_mul(instruments.len()))
            .ok_or_else(|| panel_error("PanelCore shape product overflow"))?;
        if values.len() != expected || missing.len() != expected {
            return Err(panel_error(format!(
                "PanelCore plane length mismatch: expected {expected}, values {}, missing {}",
                values.len(),
                missing.len()
            )));
        }
        if expected >= 500_000 {
            use rayon::prelude::*;
            let bad = values
                .par_chunks(65_536)
                .zip(missing.par_chunks(65_536))
                .enumerate()
                .find_map_first(|(chunk_idx, (vc, mc))| {
                    for (j, (value, reason)) in vc.iter().zip(mc.iter()).enumerate() {
                        let offset = chunk_idx * 65_536 + j;
                        match reason {
                            None if !value.is_finite() => {
                                return Some(format!(
                                    "PanelCore present value at offset {offset} is not finite"
                                ));
                            }
                            Some(_) if !value.is_nan() => {
                                return Some(format!(
                                    "PanelCore missing value at offset {offset} must use a NaN placeholder"
                                ));
                            }
                            _ => {}
                        }
                    }
                    None
                });
            if let Some(msg) = bad {
                return Err(panel_error(msg));
            }
        } else {
            for (offset, (value, reason)) in values.iter().zip(&missing).enumerate() {
                match reason {
                    None if !value.is_finite() => {
                        return Err(panel_error(format!(
                            "PanelCore present value at offset {offset} is not finite"
                        )));
                    }
                    Some(_) if !value.is_nan() => {
                        return Err(panel_error(format!(
                            "PanelCore missing value at offset {offset} must use a NaN placeholder"
                        )));
                    }
                    _ => {}
                }
            }
        }
        Ok(Self {
            channel_count,
            dates,
            instruments,
            values,
            missing,
        })
    }

    pub fn shape(&self) -> (usize, usize, usize) {
        (self.channel_count, self.dates.len(), self.instruments.len())
    }

    pub fn dates(&self) -> &[TradingDate] {
        &self.dates
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        &self.instruments
    }

    pub fn channel_values(&self, channel: usize) -> Result<&[f64], DataError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| panel_error("PanelCore channel size overflow"))?;
        if channel >= self.channel_count {
            return Err(panel_error(format!(
                "PanelCore channel {channel} out of bounds for {} channels",
                self.channel_count
            )));
        }
        let start = channel
            .checked_mul(cells)
            .ok_or_else(|| panel_error("PanelCore channel offset overflow"))?;
        Ok(&self.values[start..start + cells])
    }

    pub fn channel_missing(&self, channel: usize) -> Result<&[Option<MissingReason>], DataError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| panel_error("PanelCore channel size overflow"))?;
        if channel >= self.channel_count {
            return Err(panel_error(format!(
                "PanelCore channel {channel} out of bounds for {} channels",
                self.channel_count
            )));
        }
        let start = channel
            .checked_mul(cells)
            .ok_or_else(|| panel_error("PanelCore channel offset overflow"))?;
        Ok(&self.missing[start..start + cells])
    }

    pub fn to_wire(&self) -> PanelWire {
        PanelWire::from_core(self)
    }
}

impl PartialEq for PanelCore {
    fn eq(&self, other: &Self) -> bool {
        if self.channel_count != other.channel_count
            || self.dates != other.dates
            || self.instruments != other.instruments
            || self.missing != other.missing
            || self.values.len() != other.values.len()
        {
            return false;
        }
        self.values
            .iter()
            .zip(&other.values)
            .zip(&self.missing)
            .all(|((left, right), reason)| reason.is_some() || left.to_bits() == right.to_bits())
    }
}
