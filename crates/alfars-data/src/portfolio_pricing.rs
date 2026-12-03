//! Immutable sizing and mark-price evidence for portfolio execution.

use super::lob_replay::{
    PortfolioMarketEvent, PortfolioMarketEventPayload, PortfolioMarketReplaySnapshot,
};
use crate::{AccountMarketSnapshot, DataError, InstrumentId, PortfolioMarketBoundaryCell};
use alfars_core::contracts::portfolio_t4::{
    PortfolioError, PortfolioMarkPolicy, PortfolioMarketReplayId, PortfolioPriceSnapshotId,
    PortfolioSizingSourceDecl, PortfolioTargetId, PortfolioTargetSnapshot,
};
use alfars_core::temporal::{Timestamp, TradingDate};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Bounded first-pass aggregates retained while Data streams immutable market
/// chunks. This carrier contains no event payloads and is consumed once the
/// final replay manifest id is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum PortfolioSizingPriceProjection {
    PreviousSessionClose,
    HistoricalReplayWithoutVolumeObservation,
    HistoricalReplayVolumeWeightedAll,
    HistoricalReplayVolumeWeightedWindow { start_millis: u32, end_millis: u32 },
}

impl PortfolioSizingPriceProjection {
    pub fn historical_replay_volume_weighted_window(
        start_fraction: f64,
        end_fraction: f64,
    ) -> Result<Self, PortfolioError> {
        let (start_millis, end_millis) =
            exact_benchmark_window_millis(start_fraction, end_fraction)?;
        Ok(Self::HistoricalReplayVolumeWeightedWindow {
            start_millis,
            end_millis,
        })
    }

    fn sizing_source(self) -> PortfolioSizingSourceDecl {
        match self {
            Self::PreviousSessionClose => PortfolioSizingSourceDecl::PreviousSessionCloseV1,
            Self::HistoricalReplayWithoutVolumeObservation
            | Self::HistoricalReplayVolumeWeightedAll
            | Self::HistoricalReplayVolumeWeightedWindow { .. } => {
                PortfolioSizingSourceDecl::HistoricalReplayBenchmarkV1
            }
        }
    }
}

#[derive(Debug, Serialize)]
pub struct PortfolioPriceCapture {
    projection: PortfolioSizingPriceProjection,
    previous_close: BTreeMap<(TradingDate, InstrumentId), (i64, String)>,
    last_trade: BTreeMap<(TradingDate, InstrumentId), (i64, String)>,
    realized_benchmark: BTreeMap<(TradingDate, InstrumentId), (i128, u128)>,
}

pub struct PortfolioPriceBuild {
    pub snapshot: PortfolioPriceSnapshot,
    pub peak_live_bytes: usize,
}

impl PortfolioPriceCapture {
    pub fn new(projection: PortfolioSizingPriceProjection) -> Self {
        Self {
            projection,
            previous_close: BTreeMap::new(),
            last_trade: BTreeMap::new(),
            realized_benchmark: BTreeMap::new(),
        }
    }

    pub fn observe(
        &mut self,
        request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
        event: &PortfolioMarketEvent,
    ) -> Result<(), PortfolioError> {
        let date = TradingDate::from_days(event.at.date().days() as u64);
        let fingerprint = event.deterministic_fingerprint(
            request.max_artifact_bytes(),
            request.max_task_allocation_bytes(),
        )?;
        match &event.payload {
            PortfolioMarketEventPayload::DepthSnapshot(depth) => {
                match self.previous_close.entry((date, depth.instrument)) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert((depth.previous_close_ticks, fingerprint));
                    }
                    std::collections::btree_map::Entry::Occupied(entry)
                        if entry.get().0 != depth.previous_close_ticks =>
                    {
                        return Err(PortfolioError::SourceMismatch {
                            detail: "Portfolio snapshots disagree on previous-close ticks".into(),
                        });
                    }
                    std::collections::btree_map::Entry::Occupied(_) => {}
                }
            }
            PortfolioMarketEventPayload::Trade(trade) => {
                self.last_trade
                    .insert((date, trade.instrument), (trade.price_ticks, fingerprint));
            }
            PortfolioMarketEventPayload::ObservedAuction {
                instrument,
                price_ticks,
                ..
            } => {
                self.last_trade
                    .insert((date, *instrument), (*price_ticks, fingerprint));
            }
            _ => {}
        }
        if let Some((instrument, price_ticks, quantity)) =
            realized_benchmark_observation(self.projection, event)
        {
            let cell = self
                .realized_benchmark
                .entry((date, instrument))
                .or_insert((0, 0));
            let event_notional = i128::from(price_ticks)
                .checked_mul(i128::from(quantity))
                .ok_or_else(|| resource("Portfolio benchmark notional overflow"))?;
            cell.0 = cell
                .0
                .checked_add(event_notional)
                .ok_or_else(|| resource("Portfolio benchmark notional overflow"))?;
            cell.1 = cell
                .1
                .checked_add(u128::from(quantity))
                .ok_or_else(|| resource("Portfolio benchmark quantity overflow"))?;
        }
        Ok(())
    }

    pub fn build_price_snapshot(
        self,
        request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
        target: &PortfolioTargetSnapshot,
        replay: &PortfolioMarketReplaySnapshot,
        daily_market: &AccountMarketSnapshot,
        mark_sessions: Vec<TradingDate>,
    ) -> Result<PortfolioPriceBuild, PortfolioError> {
        replay.validate_owner_bounded(
            request.max_artifact_bytes(),
            request.max_task_allocation_bytes(),
        )?;
        target.validate_owner()?;
        let request_fingerprint = request.deterministic_fingerprint()?;
        if target.request_fingerprint() != request_fingerprint
            || replay.request_fingerprint() != request_fingerprint
        {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio price construction inputs belong to different requests".into(),
            });
        }
        if self.projection.sizing_source() != request.execution().sizing_source() {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio sizing-price projection differs from the request declaration"
                    .into(),
            });
        }
        daily_market
            .validate_owner()
            .map_err(portfolio_data_error)?;
        if request.research_cutoff().micros() != daily_market.research_cutoff_micros
            || request.data().market_dataset() != daily_market.market_dataset.as_str()
            || target.instruments() != daily_market.instruments.as_slice()
            || mark_sessions.as_slice() != daily_market.dates.as_slice()
            || !daily_market.warmup_dates.is_empty()
            || target.calendar_fingerprint()? != daily_market.calendar_fingerprint.as_str()
        {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio daily market owner differs from the request/target/mark axes"
                    .into(),
            });
        }
        target.validate_daily_market_authority(
            daily_market.research_cutoff_micros,
            "CN",
            &daily_market.calendar_fingerprint,
            &daily_market.market_dataset,
            &daily_market.source_name,
            &daily_market.source_configuration_fingerprint,
        )?;
        let daily_market_fingerprint = daily_market.fingerprint().to_string();
        let market_boundary_cells = daily_market
            .portfolio_market_boundary_cells()
            .map_err(portfolio_data_error)?;
        let price_scale = replay.price_scale();

        let target_cells = target
            .dates()
            .len()
            .checked_mul(target.instruments().len())
            .ok_or_else(|| resource("Portfolio sizing-price cell overflow"))?;
        let mark_cells = mark_sessions
            .len()
            .checked_mul(target.instruments().len())
            .ok_or_else(|| resource("Portfolio mark-price cell overflow"))?;
        if target_cells > request.max_target_cells() || mark_cells > request.max_mark_cells() {
            return Err(resource("Portfolio price planes exceed their request caps"));
        }
        let mut sizing = reserved_option_i64(target_cells, "Portfolio sizing prices")?;
        for at in target.dates() {
            let date = TradingDate::from_days(at.date().days() as u64);
            for instrument in target.instruments() {
                let price = match self.projection {
                    PortfolioSizingPriceProjection::PreviousSessionClose => {
                        let cell = daily_market_cell(daily_market, date, *instrument)?;
                        exact_daily_price_ticks(
                            daily_market.previous_close[cell],
                            price_scale,
                            "Portfolio previous-session sizing price",
                        )?
                    }
                    PortfolioSizingPriceProjection::HistoricalReplayWithoutVolumeObservation
                    | PortfolioSizingPriceProjection::HistoricalReplayVolumeWeightedAll
                    | PortfolioSizingPriceProjection::HistoricalReplayVolumeWeightedWindow {
                        ..
                    } => {
                        let (notional, quantity) = self
                            .realized_benchmark
                            .get(&(date, *instrument))
                            .copied()
                            .unwrap_or((0, 0));
                        (quantity > 0)
                            .then(|| rounded_ratio_ticks(notional, quantity))
                            .transpose()?
                    }
                };
                sizing.push(price);
            }
        }
        let mut opening = reserved_option_i64(mark_cells, "Portfolio opening marks")?;
        let mut opening_sources = reserved_option_string(mark_cells, "Portfolio opening evidence")?;
        let mut closing = reserved_option_i64(mark_cells, "Portfolio closing marks")?;
        let mut closing_sources = reserved_option_string(mark_cells, "Portfolio closing evidence")?;
        for (date_ordinal, date) in mark_sessions.iter().enumerate() {
            for (instrument_ordinal, instrument) in target.instruments().iter().enumerate() {
                let cell = date_ordinal
                    .checked_mul(target.instruments().len())
                    .and_then(|base| base.checked_add(instrument_ordinal))
                    .ok_or_else(|| resource("Portfolio daily price cell index overflow"))?;
                let open = exact_daily_price_ticks(
                    daily_market.previous_close[cell],
                    price_scale,
                    "Portfolio daily opening mark",
                )?;
                if let (Some(daily), Some((tick, _))) =
                    (open, self.previous_close.get(&(*date, *instrument)))
                    && daily != *tick
                {
                    return Err(PortfolioError::SourceMismatch {
                        detail: format!(
                            "Portfolio tick and daily previous-close evidence disagree for {instrument:?} on {date:?}"
                        ),
                    });
                }
                opening.push(open);
                opening_sources.push(open.map(|_| daily_market_fingerprint.clone()));
                let close = self.last_trade.get(&(*date, *instrument));
                closing.push(close.map(|(price, _)| *price).or(open));
                closing_sources.push(match close {
                    Some((_, fingerprint)) => Some(fingerprint.clone()),
                    None => open.map(|_| daily_market_fingerprint.clone()),
                });
            }
        }
        let construction_peak = price_live_bytes(
            "Portfolio price construction carriers",
            &(
                request,
                target,
                replay,
                daily_market,
                &self,
                &mark_sessions,
                &sizing,
                &opening,
                &opening_sources,
                &closing,
                &closing_sources,
                &market_boundary_cells,
            ),
        )?;
        let snapshot = PortfolioPriceSnapshot::new(
            request_fingerprint,
            target,
            replay,
            mark_sessions,
            request.execution().sizing_source(),
            sizing,
            opening,
            opening_sources,
            closing,
            closing_sources,
            request.execution().mark_policy(),
            replay.source_product_fingerprints().to_vec(),
            daily_market.source_name.clone(),
            daily_market.market_dataset.clone(),
            daily_market.source_configuration_fingerprint.clone(),
            daily_market.source_product_fingerprints.clone(),
            daily_market.calendar_fingerprint.clone(),
            daily_market.research_cutoff_micros,
            market_boundary_cells,
            request.max_artifact_bytes(),
            request.max_task_allocation_bytes(),
        )?;
        let completed_live = price_live_bytes(
            "Portfolio completed price construction",
            &(request, target, replay, daily_market, &self, &snapshot),
        )?;
        let (_, _, encoder_peak) = alfars_core::owner_wire::canonical_owner_wire_allocation(
            &snapshot,
        )
        .map_err(|error| {
            owner_wire_error(
                "Portfolio completed price construction",
                "allocation profiling",
                error,
            )
        })?;
        let completed_peak = completed_live
            .checked_add(
                usize::try_from(encoder_peak)
                    .map_err(|_| resource("Portfolio price encoder peak exceeds usize"))?,
            )
            .ok_or_else(|| resource("Portfolio price construction peak overflow"))?;
        let peak_live_bytes = construction_peak.max(completed_peak);
        if peak_live_bytes > request.max_task_allocation_bytes() {
            return Err(resource(format!(
                "Portfolio price construction peak {peak_live_bytes} exceeds the task cap {}",
                request.max_task_allocation_bytes()
            )));
        }
        Ok(PortfolioPriceBuild {
            snapshot,
            peak_live_bytes,
        })
    }
}

fn price_live_bytes<T: Serialize + ?Sized>(
    label: &str,
    value: &T,
) -> Result<usize, PortfolioError> {
    alfars_core::resource::live_bytes(value)
        .map_err(|error| resource(format!("{label} live-byte accounting failed: {error}")))
}

fn daily_market_cell(
    market: &AccountMarketSnapshot,
    date: TradingDate,
    instrument: InstrumentId,
) -> Result<usize, PortfolioError> {
    let date_ordinal =
        market
            .dates
            .binary_search(&date)
            .map_err(|_| PortfolioError::SourceMismatch {
                detail: "Portfolio target date is absent from the daily market owner".into(),
            })?;
    let instrument_ordinal = market.instruments.binary_search(&instrument).map_err(|_| {
        PortfolioError::SourceMismatch {
            detail: "Portfolio target instrument is absent from the daily market owner".into(),
        }
    })?;
    date_ordinal
        .checked_mul(market.instruments.len())
        .and_then(|base| base.checked_add(instrument_ordinal))
        .ok_or_else(|| resource("Portfolio daily market cell index overflow"))
}

fn exact_daily_price_ticks(
    value: Option<f64>,
    price_scale: i64,
    label: &str,
) -> Result<Option<i64>, PortfolioError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if !value.is_finite() || value <= 0.0 || price_scale <= 0 {
        return Err(PortfolioError::SourceMismatch {
            detail: format!("{label} is not finite, positive, and scaled"),
        });
    }
    let scaled = value * price_scale as f64;
    if !scaled.is_finite() {
        return Err(resource(format!("{label} scaling overflow")));
    }
    let rounded = scaled.round();
    if rounded < i64::MIN as f64 || rounded > i64::MAX as f64 {
        return Err(resource(format!("{label} exceeds i64 ticks")));
    }
    let ticks = rounded as i64;
    if (ticks as f64 / price_scale as f64).to_bits() != value.to_bits() {
        return Err(PortfolioError::UnsupportedCapability {
            detail: format!("{label} is not exact at the declared replay price scale"),
        });
    }
    Ok(Some(ticks))
}

fn portfolio_data_error(error: DataError) -> PortfolioError {
    match error {
        DataError::ResourceLimit { detail } => PortfolioError::ResourceLimit { detail },
        other => PortfolioError::SourceMismatch {
            detail: format!("Portfolio daily market owner failed validation: {other}"),
        },
    }
}

fn reserved_option_i64(capacity: usize, label: &str) -> Result<Vec<Option<i64>>, PortfolioError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| resource(format!("unable to reserve {label}")))?;
    Ok(values)
}

fn reserved_option_string(
    capacity: usize,
    label: &str,
) -> Result<Vec<Option<String>>, PortfolioError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| resource(format!("unable to reserve {label}")))?;
    Ok(values)
}

fn realized_benchmark_observation(
    projection: PortfolioSizingPriceProjection,
    event: &PortfolioMarketEvent,
) -> Option<(InstrumentId, i64, u64)> {
    let admitted = match projection {
        PortfolioSizingPriceProjection::HistoricalReplayVolumeWeightedAll => true,
        PortfolioSizingPriceProjection::HistoricalReplayVolumeWeightedWindow {
            start_millis,
            end_millis,
        } => {
            let at_ms = local_millis_of_day(event.at);
            start_millis <= at_ms && at_ms <= end_millis
        }
        PortfolioSizingPriceProjection::PreviousSessionClose
        | PortfolioSizingPriceProjection::HistoricalReplayWithoutVolumeObservation => false,
    };
    if !admitted {
        return None;
    }
    match &event.payload {
        PortfolioMarketEventPayload::Trade(trade) => {
            Some((trade.instrument, trade.price_ticks, trade.quantity))
        }
        PortfolioMarketEventPayload::ObservedAuction {
            instrument,
            price_ticks,
            matched_quantity,
            ..
        } => Some((*instrument, *price_ticks, *matched_quantity)),
        _ => None,
    }
}

fn local_millis_of_day(at: Timestamp) -> u32 {
    const MICROS_PER_DAY: u64 = 86_400_000_000;
    const CN_OFFSET_MICROS: u64 = 8 * 3_600_000_000;
    let local_micros = (at.micros() % MICROS_PER_DAY + CN_OFFSET_MICROS) % MICROS_PER_DAY;
    u32::try_from(local_micros / 1_000).expect("local milliseconds fit u32")
}

fn exact_benchmark_window_millis(
    start_fraction: f64,
    end_fraction: f64,
) -> Result<(u32, u32), PortfolioError> {
    const MILLIS_PER_DAY: f64 = 86_400_000.0;
    fn endpoint(value: f64) -> Result<u32, PortfolioError> {
        const MILLIS_PER_DAY: f64 = 86_400_000.0;
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(format_error(
                "Portfolio benchmark endpoint is outside the declared day",
            ));
        }
        let millis = value * MILLIS_PER_DAY;
        if millis.fract() != 0.0 {
            return Err(PortfolioError::UnsupportedCapability {
                detail: "Portfolio benchmark endpoints require exact millisecond representation"
                    .into(),
            });
        }
        let millis = millis as u64;
        u32::try_from(millis)
            .map_err(|_| resource("Portfolio benchmark endpoint milliseconds exceed u32"))
    }
    let start = endpoint(start_fraction)?;
    let end = endpoint(end_fraction)?;
    if start >= end || f64::from(end) > MILLIS_PER_DAY {
        return Err(format_error(
            "Portfolio benchmark window is not a strictly increasing day interval",
        ));
    }
    Ok((start, end))
}

fn rounded_ratio_ticks(notional: i128, quantity: u128) -> Result<i64, PortfolioError> {
    if notional <= 0 || quantity == 0 {
        return Err(format_error("Portfolio realized VWAP is nonpositive"));
    }
    let denominator = i128::try_from(quantity)
        .map_err(|_| resource("Portfolio VWAP denominator exceeds i128"))?;
    let rounded = notional
        .checked_add(denominator / 2)
        .ok_or_else(|| resource("Portfolio VWAP rounding overflow"))?
        / denominator;
    i64::try_from(rounded).map_err(|_| resource("Portfolio VWAP ticks exceed i64"))
}

fn resource(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::ResourceLimit {
        detail: detail.into(),
    }
}

fn format_error(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::UnsupportedFormat {
        found: detail.into(),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioPriceSnapshot {
    id: PortfolioPriceSnapshotId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    request_fingerprint: String,
    target_id: PortfolioTargetId,
    market_replay_id: PortfolioMarketReplayId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    target_dates: Vec<Timestamp>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    mark_sessions: Vec<TradingDate>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    instruments: Vec<InstrumentId>,
    sizing_source: PortfolioSizingSourceDecl,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    sizing_price_ticks: Vec<Option<i64>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    opening_mark_ticks: Vec<Option<i64>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    opening_mark_source_fingerprints: Vec<Option<String>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    closing_mark_ticks: Vec<Option<i64>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    closing_mark_event_fingerprints: Vec<Option<String>>,
    mark_policy: PortfolioMarkPolicy,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec_string_pair")]
    source_product_fingerprints: Vec<(String, String)>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    daily_source_name: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    daily_market_dataset: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    daily_source_configuration_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec_string_pair")]
    daily_source_product_fingerprints: Vec<(String, String)>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    daily_calendar_fingerprint: String,
    daily_research_cutoff_micros: u64,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    market_boundary_cells: Vec<PortfolioMarketBoundaryCell>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct UnsignedPriceSnapshot<'a> {
    request_fingerprint: &'a str,
    target_id: &'a PortfolioTargetId,
    market_replay_id: &'a PortfolioMarketReplayId,
    target_dates: &'a [Timestamp],
    mark_sessions: &'a [TradingDate],
    instruments: &'a [InstrumentId],
    sizing_source: PortfolioSizingSourceDecl,
    sizing_price_ticks: &'a [Option<i64>],
    opening_mark_ticks: &'a [Option<i64>],
    opening_mark_source_fingerprints: &'a [Option<String>],
    closing_mark_ticks: &'a [Option<i64>],
    closing_mark_event_fingerprints: &'a [Option<String>],
    mark_policy: PortfolioMarkPolicy,
    source_product_fingerprints: &'a [(String, String)],
    daily_source_name: &'a str,
    daily_market_dataset: &'a str,
    daily_source_configuration_fingerprint: &'a str,
    daily_source_product_fingerprints: &'a [(String, String)],
    daily_calendar_fingerprint: &'a str,
    daily_research_cutoff_micros: u64,
    market_boundary_cells: &'a [PortfolioMarketBoundaryCell],
}

impl PortfolioPriceSnapshot {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        request_fingerprint: String,
        target: &PortfolioTargetSnapshot,
        replay: &PortfolioMarketReplaySnapshot,
        mark_sessions: Vec<TradingDate>,
        sizing_source: PortfolioSizingSourceDecl,
        sizing_price_ticks: Vec<Option<i64>>,
        opening_mark_ticks: Vec<Option<i64>>,
        opening_mark_source_fingerprints: Vec<Option<String>>,
        closing_mark_ticks: Vec<Option<i64>>,
        closing_mark_event_fingerprints: Vec<Option<String>>,
        mark_policy: PortfolioMarkPolicy,
        source_product_fingerprints: Vec<(String, String)>,
        daily_source_name: String,
        daily_market_dataset: String,
        daily_source_configuration_fingerprint: String,
        daily_source_product_fingerprints: Vec<(String, String)>,
        daily_calendar_fingerprint: String,
        daily_research_cutoff_micros: u64,
        market_boundary_cells: Vec<PortfolioMarketBoundaryCell>,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<Self, PortfolioError> {
        target.validate_owner()?;
        replay.validate_owner_bounded(max_artifact_bytes, max_task_allocation_bytes)?;
        if target.request_fingerprint() != request_fingerprint
            || replay.request_fingerprint() != request_fingerprint
            || replay.instruments() != target.instruments()
        {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio price inputs do not exact-join request/target/replay".into(),
            });
        }
        let mut owner = Self {
            id: PortfolioPriceSnapshotId::from_digest("0".repeat(64)),
            request_fingerprint,
            target_id: target.id().clone(),
            market_replay_id: replay.id().clone(),
            target_dates: target.dates().to_vec(),
            mark_sessions,
            instruments: target.instruments().to_vec(),
            sizing_source,
            sizing_price_ticks,
            opening_mark_ticks,
            opening_mark_source_fingerprints,
            closing_mark_ticks,
            closing_mark_event_fingerprints,
            mark_policy,
            source_product_fingerprints,
            daily_source_name,
            daily_market_dataset,
            daily_source_configuration_fingerprint,
            daily_source_product_fingerprints,
            daily_calendar_fingerprint,
            daily_research_cutoff_micros,
            market_boundary_cells,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        let fingerprint =
            owner.computed_fingerprint_bounded(max_artifact_bytes, max_task_allocation_bytes)?;
        owner.id = PortfolioPriceSnapshotId::from_digest(fingerprint.clone());
        owner.deterministic_fingerprint = fingerprint;
        ensure_owner_budget(
            &owner,
            max_artifact_bytes,
            max_task_allocation_bytes,
            "Portfolio price snapshot",
        )?;
        Ok(owner)
    }

    pub fn id(&self) -> &PortfolioPriceSnapshotId {
        &self.id
    }

    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }

    pub fn target_id(&self) -> &PortfolioTargetId {
        &self.target_id
    }

    pub fn market_replay_id(&self) -> &PortfolioMarketReplayId {
        &self.market_replay_id
    }

    pub fn target_cell_count(&self) -> usize {
        self.sizing_price_ticks.len()
    }

    pub fn mark_session_count(&self) -> usize {
        self.mark_sessions.len()
    }

    pub fn mark_cell_count(&self) -> usize {
        self.opening_mark_ticks.len()
    }

    pub fn mark_sessions(&self) -> &[TradingDate] {
        &self.mark_sessions
    }

    pub fn target_dates(&self) -> &[Timestamp] {
        &self.target_dates
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        &self.instruments
    }

    pub fn validate_daily_market_authority(
        &self,
        request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
        target: &PortfolioTargetSnapshot,
    ) -> Result<(), PortfolioError> {
        if request.research_cutoff().micros() != self.daily_research_cutoff_micros
            || request.data().market_dataset() != self.daily_market_dataset.as_str()
            || target.calendar_fingerprint()? != self.daily_calendar_fingerprint.as_str()
        {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio price owner daily authority differs from its request/target"
                    .into(),
            });
        }
        target.validate_daily_market_authority(
            self.daily_research_cutoff_micros,
            "CN",
            &self.daily_calendar_fingerprint,
            &self.daily_market_dataset,
            &self.daily_source_name,
            &self.daily_source_configuration_fingerprint,
        )
    }

    pub fn market_boundary_at(
        &self,
        session_ordinal: usize,
        instrument_ordinal: usize,
    ) -> Result<PortfolioMarketBoundaryCell, PortfolioError> {
        let index = session_ordinal
            .checked_mul(self.instruments.len())
            .and_then(|base| base.checked_add(instrument_ordinal))
            .ok_or_else(|| PortfolioError::ResourceLimit {
                detail: "Portfolio market-boundary index overflow".into(),
            })?;
        self.market_boundary_cells
            .get(index)
            .copied()
            .ok_or_else(|| PortfolioError::OwnerConflict {
                detail: "Portfolio market-boundary cell is absent".into(),
            })
    }

    pub fn sizing_price_at(
        &self,
        target_ordinal: usize,
        instrument_ordinal: usize,
    ) -> Result<i64, PortfolioError> {
        let index = target_ordinal
            .checked_mul(self.instruments.len())
            .and_then(|base| base.checked_add(instrument_ordinal))
            .ok_or_else(|| PortfolioError::ResourceLimit {
                detail: "Portfolio sizing-price index overflow".into(),
            })?;
        self.sizing_price_ticks
            .get(index)
            .copied()
            .flatten()
            .ok_or_else(|| PortfolioError::PriceUnavailable {
                reason: "Portfolio target has no immutable sizing price".into(),
            })
    }

    pub fn closing_mark_at(
        &self,
        session_ordinal: usize,
        instrument_ordinal: usize,
    ) -> Result<Option<i64>, PortfolioError> {
        let index = session_ordinal
            .checked_mul(self.instruments.len())
            .and_then(|base| base.checked_add(instrument_ordinal))
            .ok_or_else(|| PortfolioError::ResourceLimit {
                detail: "Portfolio closing-mark index overflow".into(),
            })?;
        self.closing_mark_ticks
            .get(index)
            .copied()
            .ok_or_else(|| PortfolioError::OwnerConflict {
                detail: "Portfolio closing-mark cell is absent".into(),
            })
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        let fingerprint = self.computed_fingerprint()?;
        self.validate_fingerprint(&fingerprint)
    }

    pub fn validate_owner_bounded(
        &self,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        ensure_owner_budget(
            self,
            max_artifact_bytes,
            max_task_allocation_bytes,
            "Portfolio price validation",
        )?;
        let fingerprint =
            self.computed_fingerprint_bounded(max_artifact_bytes, max_task_allocation_bytes)?;
        self.validate_fingerprint(&fingerprint)
    }

    fn validate_fingerprint(&self, fingerprint: &str) -> Result<(), PortfolioError> {
        if self.id.as_str() != fingerprint || self.deterministic_fingerprint != fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio price identity differs from its payload".into(),
            });
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        let target_cells = self
            .target_dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| PortfolioError::ResourceLimit {
                detail: "Portfolio sizing-price cell overflow".into(),
            })?;
        let mark_cells = self
            .mark_sessions
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| PortfolioError::ResourceLimit {
                detail: "Portfolio mark cell overflow".into(),
            })?;
        if self.request_fingerprint.is_empty()
            || self.target_dates.is_empty()
            || !self.target_dates.windows(2).all(|pair| pair[0] < pair[1])
            || self.mark_sessions.is_empty()
            || !self.mark_sessions.windows(2).all(|pair| pair[0] < pair[1])
            || self.instruments.is_empty()
            || !self.instruments.windows(2).all(|pair| pair[0] < pair[1])
            || self.sizing_price_ticks.len() != target_cells
            || self.opening_mark_ticks.len() != mark_cells
            || self.opening_mark_source_fingerprints.len() != mark_cells
            || self.closing_mark_ticks.len() != mark_cells
            || self.closing_mark_event_fingerprints.len() != mark_cells
            || self.market_boundary_cells.len() != mark_cells
            || self.source_product_fingerprints.is_empty()
            || !self
                .source_product_fingerprints
                .windows(2)
                .all(|pair| pair[0] < pair[1])
            || self
                .source_product_fingerprints
                .iter()
                .any(|(product, hash)| product.is_empty() || hash.len() != 64)
            || self.daily_source_name.trim().is_empty()
            || self.daily_market_dataset.trim().is_empty()
            || self.daily_source_configuration_fingerprint.len() != 64
            || self.daily_source_product_fingerprints.is_empty()
            || !self
                .daily_source_product_fingerprints
                .windows(2)
                .all(|pair| pair[0] < pair[1])
            || self
                .daily_source_product_fingerprints
                .iter()
                .any(|(product, hash)| product.is_empty() || hash.len() != 64)
            || self.daily_calendar_fingerprint.len() != 64
            || self.daily_research_cutoff_micros == 0
            || self.target_dates.iter().any(|at| {
                !self
                    .mark_sessions
                    .iter()
                    .any(|session| session.date() == at.date())
            })
        {
            return Err(invalid("Portfolio price owner shape/axis is invalid"));
        }
        let bad_price = self
            .sizing_price_ticks
            .iter()
            .chain(&self.opening_mark_ticks)
            .chain(&self.closing_mark_ticks)
            .flatten()
            .any(|price| *price <= 0);
        let bad_opening_source = self
            .opening_mark_ticks
            .iter()
            .zip(&self.opening_mark_source_fingerprints)
            .any(|(price, source)| {
                price.is_some() != source.as_ref().is_some_and(|value| value.len() == 64)
            });
        let bad_closing_source = self
            .closing_mark_ticks
            .iter()
            .zip(&self.closing_mark_event_fingerprints)
            .any(|(price, source)| {
                price.is_some() != source.as_ref().is_some_and(|value| value.len() == 64)
            });
        let bad_boundary = self.market_boundary_cells.iter().any(|cell| {
            [
                cell.previous_adjustment_factor,
                cell.current_adjustment_factor,
            ]
            .into_iter()
            .flatten()
            .any(|factor| !factor.is_finite() || factor <= 0.0)
        });
        if bad_price || bad_opening_source || bad_closing_source || bad_boundary {
            return Err(invalid(
                "Portfolio price cells and source evidence must be positive and paired",
            ));
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        chunk_fingerprint_with_domain(b"alfars.portfolio.price-snapshot\0", &self.unsigned())
    }

    fn computed_fingerprint_bounded(
        &self,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<String, PortfolioError> {
        chunk_fingerprint_with_domain_bounded(
            b"alfars.portfolio.price-snapshot\0",
            &self.unsigned(),
            max_artifact_bytes,
            max_task_allocation_bytes,
            "Portfolio price identity",
        )
    }

    fn unsigned(&self) -> UnsignedPriceSnapshot<'_> {
        UnsignedPriceSnapshot {
            request_fingerprint: &self.request_fingerprint,
            target_id: &self.target_id,
            market_replay_id: &self.market_replay_id,
            target_dates: &self.target_dates,
            mark_sessions: &self.mark_sessions,
            instruments: &self.instruments,
            sizing_source: self.sizing_source,
            sizing_price_ticks: &self.sizing_price_ticks,
            opening_mark_ticks: &self.opening_mark_ticks,
            opening_mark_source_fingerprints: &self.opening_mark_source_fingerprints,
            closing_mark_ticks: &self.closing_mark_ticks,
            closing_mark_event_fingerprints: &self.closing_mark_event_fingerprints,
            mark_policy: self.mark_policy,
            source_product_fingerprints: &self.source_product_fingerprints,
            daily_source_name: &self.daily_source_name,
            daily_market_dataset: &self.daily_market_dataset,
            daily_source_configuration_fingerprint: &self.daily_source_configuration_fingerprint,
            daily_source_product_fingerprints: &self.daily_source_product_fingerprints,
            daily_calendar_fingerprint: &self.daily_calendar_fingerprint,
            daily_research_cutoff_micros: self.daily_research_cutoff_micros,
            market_boundary_cells: &self.market_boundary_cells,
        }
    }
}

fn ensure_owner_budget<T: Serialize + ?Sized>(
    owner: &T,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
    label: &str,
) -> Result<(), PortfolioError> {
    bounded_owner_wire(owner, max_artifact_bytes, max_task_allocation_bytes, label)?;
    Ok(())
}

fn chunk_fingerprint_with_domain<T: Serialize + ?Sized>(
    domain: &[u8],
    value: &T,
) -> Result<String, PortfolioError> {
    let label = "Portfolio price identity";
    let (_, _, peak_bytes) = alfars_core::owner_wire::canonical_owner_wire_allocation(value)
        .map_err(|error| owner_wire_error(label, "allocation profiling", error))?;
    let payload = alfars_core::owner_wire::canonical_owner_wire_bounded(value, peak_bytes)
        .map_err(|error| owner_wire_error(label, "profiled encoding", error))?;
    fingerprint_payload(domain, &payload)
}

fn chunk_fingerprint_with_domain_bounded<T: Serialize + ?Sized>(
    domain: &[u8],
    value: &T,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
    label: &str,
) -> Result<String, PortfolioError> {
    let payload = bounded_owner_wire(value, max_artifact_bytes, max_task_allocation_bytes, label)?;
    fingerprint_payload(domain, &payload)
}

fn fingerprint_payload(domain: &[u8], payload: &[u8]) -> Result<String, PortfolioError> {
    let payload_len = u64::try_from(payload.len()).map_err(|_| PortfolioError::ResourceLimit {
        detail: "Portfolio price identity length exceeds u64".into(),
    })?;
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update(payload_len.to_be_bytes());
    hash.update(payload);
    Ok(format!("{:x}", hash.finalize()))
}

fn bounded_owner_wire<T: Serialize + ?Sized>(
    value: &T,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, PortfolioError> {
    let artifact_cap =
        u64::try_from(max_artifact_bytes).map_err(|_| PortfolioError::ResourceLimit {
            detail: format!("{label} artifact cap exceeds u64"),
        })?;
    let task_cap =
        u64::try_from(max_task_allocation_bytes).map_err(|_| PortfolioError::ResourceLimit {
            detail: format!("{label} task cap exceeds u64"),
        })?;
    let (payload_bytes, _, peak_bytes) =
        alfars_core::owner_wire::canonical_owner_wire_allocation(value)
            .map_err(|error| owner_wire_error(label, "allocation profiling", error))?;
    if payload_bytes > artifact_cap {
        return Err(PortfolioError::ResourceLimit {
            detail: format!("{label} encoding {payload_bytes} exceeds artifact cap {artifact_cap}"),
        });
    }
    if peak_bytes > task_cap {
        return Err(PortfolioError::ResourceLimit {
            detail: format!("{label} encoder peak {peak_bytes} exceeds task cap {task_cap}"),
        });
    }
    alfars_core::owner_wire::canonical_owner_wire_bounded(value, task_cap)
        .map_err(|error| owner_wire_error(label, "bounded encoding", error))
}

fn owner_wire_error(
    label: &str,
    stage: &str,
    error: alfars_core::owner_wire::DiagError,
) -> PortfolioError {
    if matches!(error, alfars_core::owner_wire::DiagError::ResourceLimit) {
        PortfolioError::ResourceLimit {
            detail: format!("{label} {stage} exceeded its allocation bound"),
        }
    } else {
        PortfolioError::Internal {
            reason: format!("{label} {stage} failed: {error:?}"),
        }
    }
}

fn invalid(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::InvalidRequest {
        detail: detail.into(),
    }
}
