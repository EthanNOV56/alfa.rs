//! Immutable market replay, reconstruction, and capture for portfolio execution.

use crate::{DataVersion, DirectionCaliber, InstrumentId, TradingStatusEvent};
use alfars_core::contracts::exec::OrderSide;
use alfars_core::contracts::exec_decls::{AuctionDecl, AuctionPhase};
use alfars_core::contracts::portfolio_t4::{
    PortfolioBookAction, PortfolioBookReconstructionDecl, PortfolioError, PortfolioMarketChunkId,
    PortfolioMarketReplayId, PortfolioReconstructionSegmentDecl, PortfolioTargetSnapshot,
};
use alfars_core::temporal::{DateRange, Timestamp, TradingDate};
use chrono::Datelike;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{Field, Row};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioDepth10 {
    pub instrument: InstrumentId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub bids: Vec<(i64, u64)>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub asks: Vec<(i64, u64)>,
    pub previous_close_ticks: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioTradeEvent {
    pub instrument: InstrumentId,
    pub price_ticks: i64,
    pub quantity: u64,
    pub direction: DirectionCaliber,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PortfolioMarketEventPayload {
    DepthSnapshot(PortfolioDepth10),
    BookDelta {
        instrument: InstrumentId,
        action: PortfolioBookAction,
        side: OrderSide,
        price_ticks: i64,
        quantity: u64,
        channel: u32,
        sequence: u64,
        event_group: u64,
        last_in_group: bool,
    },
    Trade(PortfolioTradeEvent),
    Status(TradingStatusEvent),
    ObservedAuction {
        instrument: InstrumentId,
        phase: AuctionPhase,
        price_ticks: i64,
        matched_quantity: u64,
        amount_cny_bits: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioMarketEvent {
    pub at: Timestamp,
    pub source_ordinal: u64,
    pub payload: PortfolioMarketEventPayload,
}

impl PortfolioMarketEvent {
    pub fn deterministic_fingerprint(
        &self,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<String, PortfolioError> {
        chunk_fingerprint_with_domain_bounded(
            b"alfars.portfolio.market-event\0",
            self,
            max_artifact_bytes,
            max_task_allocation_bytes,
            "market event identity",
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioMarketEventChunk {
    id: PortfolioMarketChunkId,
    ordinal: u32,
    first_at: Timestamp,
    last_at: Timestamp,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    events: Vec<PortfolioMarketEvent>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioMarketChunkRef {
    pub id: PortfolioMarketChunkId,
    pub ordinal: u32,
    pub first_at: Timestamp,
    pub last_at: Timestamp,
    pub event_count: usize,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub deterministic_fingerprint: String,
}

#[derive(Debug)]
pub struct CapturedPortfolioMarketReplay {
    pub snapshot: PortfolioMarketReplaySnapshot,
    pub mark_sessions: Vec<TradingDate>,
    pub resources: PortfolioReplayCaptureResources,
}

#[derive(Debug)]
pub struct PortfolioMarketReplayCapture {
    pub replay: CapturedPortfolioMarketReplay,
    pub pricing: crate::portfolio_pricing::PortfolioPriceCapture,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct PortfolioReplayCaptureResources {
    largest_source_batch_live_bytes: usize,
    largest_chunk_live_bytes: usize,
    largest_chunk_encoded_bytes: usize,
    largest_chunk_publication_peak_bytes: usize,
    replay_capture_peak_bytes: usize,
    price_build_peak_bytes: usize,
    rule_build_peak_bytes: usize,
    reopened_data_capture_peak_bytes: Option<usize>,
}

impl PortfolioReplayCaptureResources {
    pub fn reopened(
        data_capture_peak_bytes: usize,
        largest_chunk_live_bytes: usize,
        largest_chunk_encoded_bytes: usize,
        largest_chunk_publication_peak_bytes: usize,
    ) -> Self {
        Self {
            largest_source_batch_live_bytes: 0,
            largest_chunk_live_bytes,
            largest_chunk_encoded_bytes,
            largest_chunk_publication_peak_bytes,
            replay_capture_peak_bytes: 0,
            price_build_peak_bytes: 0,
            rule_build_peak_bytes: 0,
            reopened_data_capture_peak_bytes: Some(data_capture_peak_bytes),
        }
    }

    fn include_replay_capture_peak_bytes(&mut self, live_bytes: usize) {
        self.replay_capture_peak_bytes = self.replay_capture_peak_bytes.max(live_bytes);
    }

    pub fn include_price_build_peak_bytes(&mut self, live_bytes: usize) {
        self.price_build_peak_bytes = self.price_build_peak_bytes.max(live_bytes);
    }

    pub fn include_rule_build_peak_bytes(&mut self, live_bytes: usize) {
        self.rule_build_peak_bytes = self.rule_build_peak_bytes.max(live_bytes);
    }

    pub fn largest_source_batch_live_bytes(self) -> usize {
        self.largest_source_batch_live_bytes
    }

    pub fn largest_chunk_live_bytes(self) -> usize {
        self.largest_chunk_live_bytes
    }

    pub fn largest_chunk_encoded_bytes(self) -> usize {
        self.largest_chunk_encoded_bytes
    }

    pub fn largest_chunk_publication_peak_bytes(self) -> usize {
        self.largest_chunk_publication_peak_bytes
    }

    pub fn replay_capture_peak_bytes(self) -> usize {
        self.replay_capture_peak_bytes
    }

    pub fn price_build_peak_bytes(self) -> usize {
        self.price_build_peak_bytes
    }

    pub fn rule_build_peak_bytes(self) -> usize {
        self.rule_build_peak_bytes
    }

    pub fn reopened_data_capture_peak_bytes(self) -> Option<usize> {
        self.reopened_data_capture_peak_bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortfolioChunkPublication {
    pub encoded_bytes: usize,
    pub publication_peak_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortfolioIncrementalOrderingKind {
    SnapshotAtomic,
    NativeSequence,
    CompleteFileOrdinal,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioResolvedReconstructionSegment {
    pub window: DateRange,
    pub reconstruction: PortfolioBookReconstructionDecl,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub source_name: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub venue: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub instrument_class: String,
    pub capability_effective_from: TradingDate,
    pub capability_effective_to: Option<TradingDate>,
    pub ordering_contract_kind: PortfolioIncrementalOrderingKind,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub ordering_contract_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_option_string")]
    pub reconciliation_contract_fingerprint: Option<String>,
}

impl PortfolioResolvedReconstructionSegment {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        declared: &PortfolioReconstructionSegmentDecl,
        source_name: String,
        venue: String,
        instrument_class: String,
        capability_effective_from: TradingDate,
        capability_effective_to: Option<TradingDate>,
        ordering_contract_kind: PortfolioIncrementalOrderingKind,
        ordering_contract_fingerprint: String,
        reconciliation_contract_fingerprint: Option<String>,
    ) -> Result<Self, PortfolioError> {
        let reconstruction = declared.reconstruction();
        if matches!(
            reconstruction,
            PortfolioBookReconstructionDecl::DepthSnapshot10
        ) != matches!(
            ordering_contract_kind,
            PortfolioIncrementalOrderingKind::SnapshotAtomic
        ) {
            return Err(PortfolioError::UnsupportedCapability {
                detail: "reconstruction mode differs from the registered ordering capability"
                    .into(),
            });
        }
        if source_name.is_empty()
            || venue.is_empty()
            || instrument_class.is_empty()
            || ordering_contract_fingerprint.is_empty()
        {
            return Err(invalid("reconstruction capability evidence is incomplete"));
        }
        if capability_effective_to.is_some_and(|end| end < capability_effective_from)
            || declared.window().start < capability_effective_from.date()
            || capability_effective_to.is_some_and(|end| declared.window().end > end.date())
        {
            return Err(PortfolioError::UnsupportedCapability {
                detail: "reconstruction segment lies outside its source capability epoch".into(),
            });
        }
        if matches!(
            reconstruction,
            PortfolioBookReconstructionDecl::IncrementalL2
        ) && reconciliation_contract_fingerprint
            .as_deref()
            .is_none_or(str::is_empty)
        {
            return Err(PortfolioError::UnsupportedCapability {
                detail: "incremental reconstruction requires an immutable reconciliation contract"
                    .into(),
            });
        }
        Ok(Self {
            window: declared.window(),
            reconstruction,
            source_name,
            venue,
            instrument_class,
            capability_effective_from,
            capability_effective_to,
            ordering_contract_kind,
            ordering_contract_fingerprint,
            reconciliation_contract_fingerprint,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioMarketReplaySnapshot {
    id: PortfolioMarketReplayId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    request_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    market: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    source_name: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    tick_dataset: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    source_configuration_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    source_product_fingerprints: Vec<(String, String)>,
    data_version: DataVersion,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    calendar_fingerprint: String,
    research_cutoff_micros: u64,
    window: DateRange,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    instruments: Vec<InstrumentId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    reconstruction_segments: Vec<PortfolioResolvedReconstructionSegment>,
    price_scale: i64,
    event_count: usize,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    chunks: Vec<PortfolioMarketChunkRef>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    producer_code_hash: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct UnsignedReplay<'a> {
    request_fingerprint: &'a str,
    market: &'a str,
    source_name: &'a str,
    tick_dataset: &'a str,
    source_configuration_fingerprint: &'a str,
    source_product_fingerprints: &'a [(String, String)],
    data_version: &'a DataVersion,
    calendar_fingerprint: &'a str,
    research_cutoff_micros: u64,
    window: DateRange,
    instruments: &'a [InstrumentId],
    reconstruction_segments: &'a [PortfolioResolvedReconstructionSegment],
    price_scale: i64,
    event_count: usize,
    chunks: &'a [PortfolioMarketChunkRef],
    producer_code_hash: &'a str,
}

impl PortfolioMarketReplaySnapshot {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_chunks(
        request_fingerprint: String,
        source_name: String,
        tick_dataset: String,
        source_configuration_fingerprint: String,
        source_product_fingerprints: Vec<(String, String)>,
        data_version: DataVersion,
        calendar_fingerprint: String,
        research_cutoff_micros: u64,
        window: DateRange,
        instruments: Vec<InstrumentId>,
        reconstruction_segments: Vec<PortfolioResolvedReconstructionSegment>,
        price_scale: i64,
        chunks: &[PortfolioMarketEventChunk],
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<Self, PortfolioError> {
        if chunks.is_empty() {
            return Err(invalid("market replay requires at least one event chunk"));
        }
        for (ordinal, chunk) in chunks.iter().enumerate() {
            chunk.validate_owner_bounded(max_artifact_bytes, max_task_allocation_bytes)?;
            if chunk.ordinal as usize != ordinal {
                return Err(PortfolioError::OwnerConflict {
                    detail: "market chunks must have consecutive zero-based ordinals".into(),
                });
            }
        }
        for pair in chunks.windows(2) {
            let left = pair[0].events.last().expect("validated nonempty chunk");
            let right = pair[1].events.first().expect("validated nonempty chunk");
            if (left.at, left.source_ordinal) >= (right.at, right.source_ordinal) {
                return Err(PortfolioError::OwnerConflict {
                    detail: "market chunk boundaries are not globally event-ordered".into(),
                });
            }
        }
        let event_count = chunks.iter().try_fold(0usize, |sum, chunk| {
            sum.checked_add(chunk.events.len())
                .ok_or_else(|| PortfolioError::ResourceLimit {
                    detail: "market replay event count overflow".into(),
                })
        })?;
        let mut chunk_refs = Vec::new();
        chunk_refs
            .try_reserve_exact(chunks.len())
            .map_err(|_| PortfolioError::ResourceLimit {
                detail: "unable to reserve market replay chunk references".into(),
            })?;
        chunk_refs.extend(chunks.iter().map(PortfolioMarketEventChunk::as_ref));
        Self::from_chunk_refs(
            request_fingerprint,
            source_name,
            tick_dataset,
            source_configuration_fingerprint,
            source_product_fingerprints,
            data_version,
            calendar_fingerprint,
            research_cutoff_micros,
            window,
            instruments,
            reconstruction_segments,
            price_scale,
            event_count,
            chunk_refs,
            max_artifact_bytes,
            max_task_allocation_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_chunk_refs(
        request_fingerprint: String,
        source_name: String,
        tick_dataset: String,
        source_configuration_fingerprint: String,
        source_product_fingerprints: Vec<(String, String)>,
        data_version: DataVersion,
        calendar_fingerprint: String,
        research_cutoff_micros: u64,
        window: DateRange,
        instruments: Vec<InstrumentId>,
        reconstruction_segments: Vec<PortfolioResolvedReconstructionSegment>,
        price_scale: i64,
        event_count: usize,
        chunk_refs: Vec<PortfolioMarketChunkRef>,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<Self, PortfolioError> {
        if chunk_refs.is_empty() || event_count == 0 {
            return Err(invalid("market replay requires at least one event chunk"));
        }
        let producer_code_hash = data_portfolio_producer_code_hash();
        let mut owner = Self {
            id: PortfolioMarketReplayId::from_digest("0".repeat(64)),
            request_fingerprint,
            market: "CN".into(),
            source_name,
            tick_dataset,
            source_configuration_fingerprint,
            source_product_fingerprints,
            data_version,
            calendar_fingerprint,
            research_cutoff_micros,
            window,
            instruments,
            reconstruction_segments,
            price_scale,
            event_count,
            chunks: chunk_refs,
            producer_code_hash,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        let fingerprint =
            owner.computed_fingerprint_bounded(max_artifact_bytes, max_task_allocation_bytes)?;
        owner.id = PortfolioMarketReplayId::from_digest(fingerprint.clone());
        owner.deterministic_fingerprint = fingerprint;
        bounded_owner_wire(
            &owner,
            max_artifact_bytes,
            max_task_allocation_bytes,
            "market replay",
        )?;
        Ok(owner)
    }

    pub fn id(&self) -> &PortfolioMarketReplayId {
        &self.id
    }

    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }

    pub(super) fn instruments(&self) -> &[InstrumentId] {
        &self.instruments
    }

    pub(super) fn source_product_fingerprints(&self) -> &[(String, String)] {
        &self.source_product_fingerprints
    }

    pub fn chunks(&self) -> &[PortfolioMarketChunkRef] {
        &self.chunks
    }

    pub fn event_count(&self) -> usize {
        self.event_count
    }

    pub fn data_version(&self) -> &DataVersion {
        &self.data_version
    }

    pub fn price_scale(&self) -> i64 {
        self.price_scale
    }

    pub fn reconstruction_at(
        &self,
        date: TradingDate,
    ) -> Result<PortfolioBookReconstructionDecl, PortfolioError> {
        let day = date.date();
        self.reconstruction_segments
            .iter()
            .find(|segment| segment.window.start <= day && day <= segment.window.end)
            .map(|segment| segment.reconstruction)
            .ok_or_else(|| PortfolioError::SourceMismatch {
                detail: "Portfolio replay has no reconstruction capability for the event date"
                    .into(),
            })
    }

    pub fn reconstruction_segment_count(&self) -> usize {
        self.reconstruction_segments.len()
    }

    pub fn reconciliation_snapshot_count(&self) -> usize {
        self.reconstruction_segments
            .iter()
            .filter(|segment| segment.reconciliation_contract_fingerprint.is_some())
            .count()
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
        bounded_owner_wire(
            self,
            max_artifact_bytes,
            max_task_allocation_bytes,
            "market replay validation",
        )?;
        let fingerprint =
            self.computed_fingerprint_bounded(max_artifact_bytes, max_task_allocation_bytes)?;
        self.validate_fingerprint(&fingerprint)
    }

    fn validate_fingerprint(&self, fingerprint: &str) -> Result<(), PortfolioError> {
        if self.id.as_str() != fingerprint || self.deterministic_fingerprint != fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "market replay identity differs from its immutable payload".into(),
            });
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        if self.request_fingerprint.is_empty()
            || self.market != "CN"
            || self.source_name.is_empty()
            || self.tick_dataset.is_empty()
            || self.source_configuration_fingerprint.is_empty()
            || self.data_version.fingerprint.is_empty()
            || self.calendar_fingerprint.is_empty()
            || self.research_cutoff_micros == 0
            || self.price_scale <= 0
        {
            return Err(invalid("market replay source identity is incomplete"));
        }
        if self.instruments.is_empty() || !self.instruments.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(invalid(
                "market replay instruments must be nonempty, sorted, and unique",
            ));
        }
        if self.source_product_fingerprints.is_empty()
            || !self
                .source_product_fingerprints
                .windows(2)
                .all(|pair| pair[0].0 < pair[1].0)
            || self
                .source_product_fingerprints
                .iter()
                .any(|(product, hash)| product.is_empty() || hash.len() != 64)
        {
            return Err(invalid(
                "market replay source products must be sorted unique content hashes",
            ));
        }
        let first_segment = self
            .reconstruction_segments
            .first()
            .ok_or_else(|| invalid("market replay has no reconstruction segment"))?;
        let last_segment = self.reconstruction_segments.last().expect("nonempty");
        if first_segment.window.start != self.window.start
            || last_segment.window.end != self.window.end
            || self
                .reconstruction_segments
                .windows(2)
                .any(|pair| pair[0].window.end.add_days(1) != Some(pair[1].window.start))
            || self
                .reconstruction_segments
                .iter()
                .any(|segment| segment.source_name != self.source_name)
        {
            return Err(PortfolioError::SourceMismatch {
                detail: "reconstruction capabilities do not exactly cover the replay window/source"
                    .into(),
            });
        }
        if self.chunks.is_empty()
            || self
                .chunks
                .iter()
                .enumerate()
                .any(|(ordinal, chunk)| chunk.ordinal as usize != ordinal || chunk.event_count == 0)
            || self
                .chunks
                .windows(2)
                .any(|pair| pair[0].last_at > pair[1].first_at)
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "market replay chunk roster is malformed".into(),
            });
        }
        let count = self.chunks.iter().try_fold(0usize, |sum, chunk| {
            sum.checked_add(chunk.event_count)
                .ok_or_else(|| PortfolioError::ResourceLimit {
                    detail: "market replay event count overflow".into(),
                })
        })?;
        if count != self.event_count
            || self
                .chunks
                .iter()
                .any(|chunk| chunk.last_at.micros() > self.research_cutoff_micros)
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "market replay count/cutoff differs from its chunk roster".into(),
            });
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        chunk_fingerprint_with_domain(b"alfars.portfolio.market-replay\0", &self.unsigned())
    }

    fn computed_fingerprint_bounded(
        &self,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<String, PortfolioError> {
        chunk_fingerprint_with_domain_bounded(
            b"alfars.portfolio.market-replay\0",
            &self.unsigned(),
            max_artifact_bytes,
            max_task_allocation_bytes,
            "market replay identity",
        )
    }

    fn unsigned(&self) -> UnsignedReplay<'_> {
        UnsignedReplay {
            request_fingerprint: &self.request_fingerprint,
            market: &self.market,
            source_name: &self.source_name,
            tick_dataset: &self.tick_dataset,
            source_configuration_fingerprint: &self.source_configuration_fingerprint,
            source_product_fingerprints: &self.source_product_fingerprints,
            data_version: &self.data_version,
            calendar_fingerprint: &self.calendar_fingerprint,
            research_cutoff_micros: self.research_cutoff_micros,
            window: self.window,
            instruments: &self.instruments,
            reconstruction_segments: &self.reconstruction_segments,
            price_scale: self.price_scale,
            event_count: self.event_count,
            chunks: &self.chunks,
            producer_code_hash: &self.producer_code_hash,
        }
    }
}

#[derive(Debug, Serialize)]
struct PendingMarketEvent {
    at: Timestamp,
    instrument: InstrumentId,
    ordering_major: u64,
    ordering_minor: u64,
    payload: PortfolioMarketEventPayload,
}

struct PortfolioChunkWriter<'a> {
    request: &'a alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
    sink: &'a mut dyn FnMut(
        &PortfolioMarketEventChunk,
    ) -> Result<PortfolioChunkPublication, PortfolioError>,
    events: Vec<PortfolioMarketEvent>,
    chunk_refs: Vec<PortfolioMarketChunkRef>,
    pricing: crate::portfolio_pricing::PortfolioPriceCapture,
    resources: PortfolioReplayCaptureResources,
    event_count: usize,
    last_ordering_key: Option<(Timestamp, InstrumentId, u64, u64)>,
    capture_context_live_bytes: usize,
    active_source_batch_live_bytes: usize,
}

impl<'a> PortfolioChunkWriter<'a> {
    fn new(
        request: &'a alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
        price_projection: crate::portfolio_pricing::PortfolioSizingPriceProjection,
        sink: &'a mut dyn FnMut(
            &PortfolioMarketEventChunk,
        ) -> Result<PortfolioChunkPublication, PortfolioError>,
    ) -> Result<Self, PortfolioError> {
        let planned_live = planned_chunk_writer_live_bytes(request, price_projection)?;
        if planned_live > request.max_task_allocation_bytes() {
            return Err(resource(format!(
                "Portfolio reserved replay writer requires {planned_live} bytes, task cap is {}",
                request.max_task_allocation_bytes()
            )));
        }
        let mut events = Vec::new();
        events
            .try_reserve_exact(request.max_events_per_chunk())
            .map_err(|_| resource("unable to reserve one Portfolio market chunk"))?;
        let mut chunk_refs = Vec::new();
        chunk_refs
            .try_reserve_exact(request.max_event_chunks())
            .map_err(|_| resource("unable to reserve Portfolio market chunk references"))?;
        Ok(Self {
            request,
            sink,
            events,
            chunk_refs,
            pricing: crate::portfolio_pricing::PortfolioPriceCapture::new(price_projection),
            resources: PortfolioReplayCaptureResources::default(),
            event_count: 0,
            last_ordering_key: None,
            capture_context_live_bytes: 0,
            active_source_batch_live_bytes: 0,
        })
    }

    fn observe_capture_context_live_bytes(&mut self, live: usize) -> Result<(), PortfolioError> {
        self.capture_context_live_bytes = live;
        self.observe_replay_capture_stage(0)
    }

    fn observe_source_batch(
        &mut self,
        backing_capacity: usize,
        remaining: &[PendingMarketEvent],
    ) -> Result<(), PortfolioError> {
        let live = pending_source_iterator_live_bytes(backing_capacity, remaining)?;
        self.active_source_batch_live_bytes = live;
        self.observe_source_stage_live_bytes(live)
    }

    fn set_source_batch_remaining(
        &mut self,
        backing_capacity: usize,
        remaining: &[PendingMarketEvent],
    ) -> Result<(), PortfolioError> {
        let live = pending_source_iterator_live_bytes(backing_capacity, remaining)?;
        if live > self.request.max_task_allocation_bytes() {
            return Err(resource(format!(
                "Portfolio remaining source batch requires {live} bytes, task cap is {}",
                self.request.max_task_allocation_bytes()
            )));
        }
        self.active_source_batch_live_bytes = live;
        Ok(())
    }

    fn finish_source_batch(&mut self) -> Result<(), PortfolioError> {
        self.active_source_batch_live_bytes = 0;
        self.observe_replay_capture_stage(0)
    }

    fn observe_source_stage_live_bytes(&mut self, live: usize) -> Result<(), PortfolioError> {
        self.resources.largest_source_batch_live_bytes =
            self.resources.largest_source_batch_live_bytes.max(live);
        if live > self.request.max_task_allocation_bytes() {
            return Err(resource(format!(
                "Portfolio source batch requires {live} bytes, task cap is {}",
                self.request.max_task_allocation_bytes()
            )));
        }
        self.observe_replay_capture_stage(live)
    }

    fn retained_live_bytes(&self) -> Result<usize, PortfolioError> {
        let events = portfolio_event_vec_allocation_live_bytes(
            "Portfolio active event chunk",
            &self.events,
        )?;
        let chunk_refs =
            vec_allocation_live_bytes("Portfolio chunk-reference roster", &self.chunk_refs)?;
        let pricing = alfars_core::resource::live_bytes(&self.pricing).map_err(|error| {
            resource(format!(
                "Portfolio price-capture accounting failed: {error}"
            ))
        })?;
        let scalar = alfars_core::resource::live_bytes(&(self.event_count, self.last_ordering_key))
            .map_err(|error| resource(format!("Portfolio writer accounting failed: {error}")))?;
        checked_source_live_add(
            "Portfolio retained replay writer",
            checked_source_live_add("Portfolio retained replay writer", events, chunk_refs)?,
            checked_source_live_add("Portfolio retained replay writer", pricing, scalar)?,
        )
    }

    fn observe_replay_capture_stage(&mut self, transient: usize) -> Result<(), PortfolioError> {
        let live = checked_source_live_add(
            "Portfolio replay capture stage",
            self.capture_context_live_bytes,
            checked_source_live_add(
                "Portfolio replay capture stage",
                self.retained_live_bytes()?,
                transient,
            )?,
        )?;
        if live > self.request.max_task_allocation_bytes() {
            return Err(resource(format!(
                "Portfolio replay capture stage requires {live} bytes, task cap is {}",
                self.request.max_task_allocation_bytes()
            )));
        }
        self.resources.include_replay_capture_peak_bytes(live);
        Ok(())
    }

    fn push(&mut self, pending: PendingMarketEvent) -> Result<(), PortfolioError> {
        let key = pending.ordering_key();
        if self.last_ordering_key.is_some_and(|last| last >= key) {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio streamed events are duplicated or not globally ordered".into(),
            });
        }
        if self.event_count >= self.request.max_market_events() {
            return Err(resource("Portfolio market event count exceeds its cap"));
        }
        let source_ordinal = u64::try_from(
            self.event_count
                .checked_add(1)
                .ok_or_else(|| resource("Portfolio source ordinal overflow"))?,
        )
        .map_err(|_| resource("Portfolio source ordinal exceeds u64"))?;
        let event = PortfolioMarketEvent {
            at: pending.at,
            source_ordinal,
            payload: pending.payload,
        };
        self.pricing.observe(self.request, &event)?;
        let event_in_transit = portfolio_event_in_transit_live_bytes(&event)?;
        let source_in_transit = checked_source_live_add(
            "Portfolio source event in transit",
            self.active_source_batch_live_bytes,
            event_in_transit,
        )?;
        self.observe_source_stage_live_bytes(source_in_transit)?;
        self.events.push(event);
        self.event_count = self
            .event_count
            .checked_add(1)
            .ok_or_else(|| resource("Portfolio market event count overflow"))?;
        self.last_ordering_key = Some(key);
        if self.events.len() == self.request.max_events_per_chunk() {
            self.flush()?;
        }
        self.observe_replay_capture_stage(self.active_source_batch_live_bytes)
    }

    fn flush(&mut self) -> Result<(), PortfolioError> {
        if self.events.is_empty() {
            return Ok(());
        }
        if self.chunk_refs.len() >= self.request.max_event_chunks() {
            return Err(resource("Portfolio market chunk count exceeds its cap"));
        }
        let mut next_events = Vec::new();
        next_events
            .try_reserve_exact(self.request.max_events_per_chunk())
            .map_err(|_| resource("unable to reserve the next Portfolio market chunk"))?;
        let events = std::mem::replace(&mut self.events, next_events);
        let ordinal = u32::try_from(self.chunk_refs.len())
            .map_err(|_| resource("Portfolio market chunk ordinal exceeds u32"))?;
        let chunk = PortfolioMarketEventChunk::new(
            ordinal,
            events,
            self.request.max_events_per_chunk(),
            self.request.max_artifact_bytes(),
            self.request.max_task_allocation_bytes(),
        )?;
        let chunk_live = chunk.allocation_live_bytes()?;
        let publication = (self.sink)(&chunk)?;
        if publication.encoded_bytes == 0
            || publication.encoded_bytes > self.request.max_artifact_bytes()
            || publication.publication_peak_bytes
                < chunk_live
                    .checked_add(publication.encoded_bytes)
                    .ok_or_else(|| resource("Portfolio chunk publication peak overflow"))?
            || publication.publication_peak_bytes > self.request.max_task_allocation_bytes()
        {
            return Err(resource(
                "Portfolio chunk publication measurement differs from request bounds",
            ));
        }
        self.resources.largest_chunk_live_bytes =
            self.resources.largest_chunk_live_bytes.max(chunk_live);
        self.resources.largest_chunk_encoded_bytes = self
            .resources
            .largest_chunk_encoded_bytes
            .max(publication.encoded_bytes);
        self.resources.largest_chunk_publication_peak_bytes = self
            .resources
            .largest_chunk_publication_peak_bytes
            .max(publication.publication_peak_bytes);
        let publication_with_source = checked_source_live_add(
            "Portfolio source-batch chunk publication",
            self.active_source_batch_live_bytes,
            publication.publication_peak_bytes,
        )?;
        self.observe_replay_capture_stage(publication_with_source)?;
        self.chunk_refs.push(chunk.as_ref());
        self.observe_replay_capture_stage(self.active_source_batch_live_bytes)?;
        Ok(())
    }

    fn finish(
        mut self,
    ) -> Result<
        (
            Vec<PortfolioMarketChunkRef>,
            usize,
            crate::portfolio_pricing::PortfolioPriceCapture,
            PortfolioReplayCaptureResources,
        ),
        PortfolioError,
    > {
        self.flush()?;
        if self.event_count == 0 || self.chunk_refs.is_empty() {
            return Err(PortfolioError::UnsupportedCapability {
                detail: "registered market products contain no eligible replay events".into(),
            });
        }
        Ok((
            self.chunk_refs,
            self.event_count,
            self.pricing,
            self.resources,
        ))
    }
}

impl PendingMarketEvent {
    fn ordering_key(&self) -> (Timestamp, InstrumentId, u64, u64) {
        (
            self.at,
            self.instrument,
            self.ordering_major,
            self.ordering_minor,
        )
    }
}

impl super::AssembledDataEnv {
    /// Resolve and capture a registered owner-valid T4 replay path.
    /// Raw order-flow is never promoted to IncrementalL2: that path requires
    /// its own complete-file authority manifest, normalized deltas, and
    /// ordinal-bound independent reconciliation snapshots.
    pub fn capture_portfolio_market_replay(
        &self,
        request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
        target: &PortfolioTargetSnapshot,
        symbols: Vec<(InstrumentId, String)>,
        price_projection: crate::portfolio_pricing::PortfolioSizingPriceProjection,
        chunk_sink: &mut dyn FnMut(
            &PortfolioMarketEventChunk,
        ) -> Result<PortfolioChunkPublication, PortfolioError>,
    ) -> Result<PortfolioMarketReplayCapture, PortfolioError> {
        target.validate_owner()?;
        if target.request_fingerprint() != request.deterministic_fingerprint()? {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio target belongs to a different request".into(),
            });
        }
        let (include_open_auction, include_close_auction) =
            match &request.execution().matching().auction_inclusion {
                AuctionDecl::Exclude => (false, false),
                AuctionDecl::Include { phases } => (
                    phases.contains(&AuctionPhase::OpenAuction),
                    phases.contains(&AuctionPhase::CloseAuction),
                ),
            };
        let requires_incremental = request
            .data()
            .reconstruction_segments()
            .iter()
            .any(|segment| {
                matches!(
                    segment.reconstruction(),
                    PortfolioBookReconstructionDecl::IncrementalL2
                )
            });

        let tick_dataset = request.data().tick_dataset();
        let dataset = self.registry.resolve(tick_dataset).map_err(|error| {
            PortfolioError::SourceMismatch {
                detail: format!("tick dataset {tick_dataset:?} is not registered: {error}"),
            }
        })?;
        let descriptor =
            self.registry
                .find(&dataset)
                .ok_or_else(|| PortfolioError::SourceMismatch {
                    detail: "Portfolio T4 requires one physical tick descriptor, not a composite"
                        .into(),
                })?;
        if descriptor.market != "CN"
            || !matches!(
                descriptor.contract.timestamp.zone,
                super::ZoneBasis::ExchangeLocal
            )
            || !matches!(
                descriptor.contract.timestamp.precision,
                super::Precision::Milli | super::Precision::Micro
            )
            || !descriptor
                .contract
                .fields
                .iter()
                .any(|field| field.name.as_str() == "event_kind")
        {
            return Err(PortfolioError::UnsupportedCapability {
                detail: "tick descriptor is not the CN exchange-local event-time contract".into(),
            });
        }
        let source_name = self.dataset_sources.get(tick_dataset).ok_or_else(|| {
            PortfolioError::SourceMismatch {
                detail: "tick dataset has no exact dataset-to-source binding".into(),
            }
        })?;
        let source_id = self
            .sources
            .iter()
            .find(|(name, _)| name == source_name)
            .map(|(_, id)| *id)
            .ok_or_else(|| PortfolioError::SourceMismatch {
                detail: "tick dataset source is not registered in the assembled environment".into(),
            })?;
        if descriptor.source != source_id {
            return Err(PortfolioError::SourceMismatch {
                detail: "tick descriptor source differs from the declared dataset binding".into(),
            });
        }
        let root =
            self.source_roots
                .get(source_name)
                .ok_or_else(|| PortfolioError::SourceMismatch {
                    detail: "tick source has no registered filesystem root".into(),
                })?;
        let root = checked_directory(Path::new(root), "tick source root")?;

        let calendar = self
            .bound_calendar()
            .map_err(|error| PortfolioError::SourceMismatch {
                detail: format!("Portfolio replay has no registered calendar: {error}"),
            })?;
        if calendar.lineage().content_fingerprint() != target.calendar_fingerprint()? {
            return Err(PortfolioError::SourceMismatch {
                detail: "tick replay calendar differs from the committed Opt/Strat calendar".into(),
            });
        }
        let dates = calendar.semantics().trading_days_in(request.window());
        if dates.is_empty() {
            return Err(invalid("Portfolio replay window has no trading sessions"));
        }

        if symbols.len() != target.instruments().len() {
            return Err(PortfolioError::SourceMismatch {
                detail: "PIT symbol roster differs from the target instrument axis".into(),
            });
        }
        for (ordinal, (instrument, symbol)) in symbols.iter().enumerate() {
            if *instrument != target.instruments()[ordinal]
                || super::sources::stable_instrument_id(symbol) != *instrument
                || !valid_cn_equity_source_symbol(symbol)
            {
                return Err(PortfolioError::SourceMismatch {
                    detail: format!(
                        "PIT symbol binding {instrument:?}/{symbol:?} differs from target axis ordinal {ordinal}"
                    ),
                });
            }
        }

        if requires_incremental {
            return capture_complete_file_incremental(
                root,
                &dates,
                &symbols,
                request,
                target,
                dataset,
                source_name,
                &descriptor.name,
                &descriptor.market,
                price_projection,
                chunk_sink,
            );
        }

        let source_product_count = dates
            .len()
            .checked_mul(symbols.len())
            .and_then(|count| count.checked_mul(2))
            .ok_or_else(|| resource("snapshot source product count overflow"))?;
        let source_product_roster_bytes =
            vec_backing_live_bytes::<(String, String)>(source_product_count)?;
        let snapshot_capture_base = checked_source_live_add(
            "Portfolio snapshot capture preflight",
            replay_capture_live_bytes(
                "Portfolio snapshot capture base",
                &(request, target, dates.as_slice(), symbols.as_slice()),
            )?,
            capture_path_carriers_live_bytes(&root, None, &[])?,
        )?;
        enforce_capture_preflight(
            "Portfolio snapshot capture preflight",
            &[
                snapshot_capture_base,
                source_product_roster_bytes,
                planned_chunk_writer_live_bytes(request, price_projection)?,
            ],
            request.max_task_allocation_bytes(),
        )?;
        let mut source_products = Vec::new();
        source_products
            .try_reserve_exact(source_product_count)
            .map_err(|_| resource("unable to reserve snapshot source-product roster"))?;
        let mut chunk_writer = PortfolioChunkWriter::new(request, price_projection, chunk_sink)?;
        chunk_writer.observe_capture_context_live_bytes(snapshot_capture_context_live_bytes(
            request,
            target,
            &root,
            &dates,
            &symbols,
            None,
            &source_products,
            &[],
        )?)?;
        let declared_sessions = &request.execution().matching().sessions.continuous;
        for date in &dates {
            let mut pending = Vec::new();
            let date_context = snapshot_capture_context_live_bytes(
                request,
                target,
                &root,
                &dates,
                &symbols,
                None,
                &source_products,
                &[],
            )?;
            chunk_writer.observe_capture_context_live_bytes(checked_source_live_add(
                "Portfolio snapshot date construction",
                date_context,
                std::mem::size_of::<String>() + 8,
            )?)?;
            let date_text = trading_date_text(*date)?;
            chunk_writer.observe_capture_context_live_bytes(
                snapshot_capture_context_live_bytes(
                    request,
                    target,
                    &root,
                    &dates,
                    &symbols,
                    Some(&date_text),
                    &source_products,
                    &[],
                )?,
            )?;
            for (instrument, symbol) in &symbols {
                let sessions = snapshot_continuous_sessions(
                    symbol,
                    *date,
                    include_close_auction,
                    declared_sessions,
                )?;
                let current_context = snapshot_capture_context_live_bytes(
                    request,
                    target,
                    &root,
                    &dates,
                    &symbols,
                    Some(&date_text),
                    &source_products,
                    &[],
                )?;
                chunk_writer.observe_capture_context_live_bytes(checked_source_live_add(
                    "Portfolio snapshot source construction",
                    current_context,
                    planned_snapshot_source_addition_bytes(&root, &date_text, symbol)?,
                )?)?;
                let snapshot_path = checked_snapshot_product_path(
                    &root,
                    &date_text,
                    symbol,
                    "snapshots.parquet",
                    "depth snapshot product",
                )?;
                let trade_path = checked_snapshot_product_path(
                    &root,
                    &date_text,
                    symbol,
                    "trades.parquet",
                    "trade product",
                )?;
                let snapshot_product =
                    source_product_path(&date_text, symbol, "snapshots.parquet")?;
                let snapshot_digest = sha256_file(&snapshot_path)?;
                push_source_product(&mut source_products, (snapshot_product, snapshot_digest))?;
                let trade_product = source_product_path(&date_text, symbol, "trades.parquet")?;
                let trade_digest = sha256_file(&trade_path)?;
                push_source_product(&mut source_products, (trade_product, trade_digest))?;
                chunk_writer.observe_capture_context_live_bytes(
                    snapshot_capture_context_live_bytes(
                        request,
                        target,
                        &root,
                        &dates,
                        &symbols,
                        Some(&date_text),
                        &source_products,
                        &[&snapshot_path, &trade_path],
                    )?,
                )?;
                if include_open_auction {
                    read_observed_open_auction_event(
                        &snapshot_path,
                        *date,
                        *instrument,
                        request.research_cutoff(),
                        request.max_market_events(),
                        &mut pending,
                    )?;
                }
                if include_close_auction {
                    read_observed_close_auction_event(
                        &snapshot_path,
                        *date,
                        *instrument,
                        request.research_cutoff(),
                        request.max_market_events(),
                        &mut pending,
                    )?;
                }
                read_snapshot_events(
                    &snapshot_path,
                    *date,
                    *instrument,
                    sessions,
                    request.research_cutoff(),
                    request.max_market_events(),
                    &mut pending,
                )?;
                read_trade_events(
                    &trade_path,
                    *date,
                    *instrument,
                    sessions,
                    request.research_cutoff(),
                    request.max_market_events(),
                    &mut pending,
                )?;
            }
            chunk_writer.observe_capture_context_live_bytes(
                snapshot_capture_context_live_bytes(
                    request,
                    target,
                    &root,
                    &dates,
                    &symbols,
                    Some(&date_text),
                    &source_products,
                    &[],
                )?,
            )?;
            if !pending.is_empty() {
                stream_sorted_pending(pending, &mut chunk_writer, "Portfolio snapshot replay")?;
            }
        }
        chunk_writer.observe_capture_context_live_bytes(snapshot_capture_context_live_bytes(
            request,
            target,
            &root,
            &dates,
            &symbols,
            None,
            &source_products,
            &[],
        )?)?;
        if source_products.len() != source_product_count {
            return Err(PortfolioError::Internal {
                reason: "snapshot source-product roster differs from its exact preflight".into(),
            });
        }
        let (chunk_refs, event_count, pricing, mut resources) = chunk_writer.finish()?;
        source_products.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        if source_products
            .windows(2)
            .any(|pair| pair[0].0 == pair[1].0)
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio replay source product roster contains duplicates".into(),
            });
        }
        let source_configuration_fingerprint = request_owner_fingerprint(
            request,
            b"alfars.portfolio.snapshot-source-config\0",
            &(
                source_name.as_str(),
                tick_dataset,
                descriptor.name.as_str(),
                descriptor.market.as_str(),
                root.to_string_lossy().as_ref(),
                "parquet-depth10+trades+optional-observed-open-close-auction/exchange-local-ms/half-open-continuous/merge-at-instrument-kind-row/v3",
            ),
            "snapshot source configuration",
        )?;
        let combined_content_fingerprint = request_owner_fingerprint(
            request,
            b"alfars.portfolio.market-products\0",
            &source_products,
            "snapshot source products",
        )?;
        let data_version = DataVersion::new(
            dataset,
            &combined_content_fingerprint,
            request.research_cutoff(),
        );
        let venue = resolved_venue(&symbols)?;
        let ordering_contract_fingerprint = request_owner_fingerprint(
            request,
            b"alfars.portfolio.snapshot-ordering-contract\0",
            &(
                source_configuration_fingerprint.as_str(),
                venue.as_str(),
                "atomic-complete-depth10; observed-open-close-auctions-are-price-taking; half-open-continuous-sessions; trades-do-not-mutate-book; stable-physical-merge-v3",
            ),
            "snapshot ordering contract",
        )?;
        let mut segments = Vec::new();
        segments
            .try_reserve_exact(request.data().reconstruction_segments().len())
            .map_err(|_| resource("unable to reserve resolved reconstruction segments"))?;
        for declared in request.data().reconstruction_segments() {
            segments.push(PortfolioResolvedReconstructionSegment::new(
                declared,
                source_name.clone(),
                venue.clone(),
                "CN-cash-equity".into(),
                TradingDate::from_days(declared.window().start.days() as u64),
                Some(TradingDate::from_days(declared.window().end.days() as u64)),
                PortfolioIncrementalOrderingKind::SnapshotAtomic,
                ordering_contract_fingerprint.clone(),
                None,
            )?);
        }
        let snapshot = PortfolioMarketReplaySnapshot::from_chunk_refs(
            request.deterministic_fingerprint()?,
            source_name.clone(),
            tick_dataset.to_string(),
            source_configuration_fingerprint,
            source_products,
            data_version,
            target.calendar_fingerprint()?.to_string(),
            request.research_cutoff().micros(),
            request.window(),
            target.instruments().to_vec(),
            segments,
            10_000,
            event_count,
            chunk_refs,
            request.max_artifact_bytes(),
            request.max_task_allocation_bytes(),
        )?;
        let final_replay_capture_peak = replay_capture_live_bytes(
            "Portfolio completed snapshot capture",
            &(
                request, target, &root, &dates, &symbols, &snapshot, &pricing,
            ),
        )?;
        if final_replay_capture_peak > request.max_task_allocation_bytes() {
            return Err(resource(
                "Portfolio completed snapshot capture exceeds the task cap",
            ));
        }
        resources.include_replay_capture_peak_bytes(final_replay_capture_peak);
        Ok(PortfolioMarketReplayCapture {
            replay: CapturedPortfolioMarketReplay {
                snapshot,
                mark_sessions: dates,
                resources,
            },
            pricing,
        })
    }
}

const COMPLETE_FILE_INCREMENTAL_MANIFEST: &str = "incremental_l2_authority.json";
const COMPLETE_FILE_DELTA_PRODUCT: &str = "book_deltas.parquet";
const COMPLETE_FILE_RECONCILIATION_PRODUCT: &str = "reconciliation_snapshots.parquet";
const COMPLETE_FILE_TRADE_PRODUCT: &str = "trades.parquet";
const MAX_INCREMENTAL_MANIFEST_BYTES: u64 = 64 * 1024;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompleteFileIncrementalAuthority {
    format: String,
    market: String,
    venue: String,
    symbol: String,
    trading_date: String,
    ordering: String,
    ordering_contract_fingerprint: String,
    reconciliation_contract_fingerprint: String,
    authority_uri: String,
    authority_sha256: String,
    delta_sha256: String,
    trade_sha256: String,
    reconciliation_sha256: String,
}

#[derive(Debug, Serialize)]
struct ResolvedCompleteFileIncrementalSource {
    date: TradingDate,
    instrument: InstrumentId,
    symbol: String,
    venue: String,
    manifest: PathBuf,
    deltas: PathBuf,
    trades: PathBuf,
    reconciliation: PathBuf,
    ordering_contract_fingerprint: String,
    reconciliation_contract_fingerprint: String,
}

#[derive(Debug, Serialize)]
struct CompleteFileDecodedEvent {
    at: Timestamp,
    event_ordinal: u64,
    kind_ordinal: u8,
    payload: PortfolioMarketEventPayload,
}

#[derive(Debug, Serialize)]
struct CompleteFileReconciliationPoint {
    at: Timestamp,
    through_event_ordinal: u64,
    depth: PortfolioDepth10,
}

#[derive(Debug, Clone, Copy)]
struct CompleteFileSourceRowPlan {
    delta_rows: usize,
    trade_rows: usize,
    reconciliation_rows: usize,
}

impl CompleteFileSourceRowPlan {
    fn inspect(
        source: &ResolvedCompleteFileIncrementalSource,
        remaining_event_cap: usize,
        remaining_reconciliation_cap: usize,
    ) -> Result<Self, PortfolioError> {
        let delta_rows = bounded_parquet_rows(
            &source.deltas,
            "complete-file MBP delta",
            remaining_event_cap,
        )?;
        let trade_rows =
            bounded_parquet_rows(&source.trades, "complete-file trade", remaining_event_cap)?;
        let event_rows = delta_rows
            .checked_add(trade_rows)
            .ok_or_else(|| resource("complete-file source event row count overflow"))?;
        if event_rows == 0
            || event_rows
                .checked_add(1)
                .is_none_or(|anchored| anchored > remaining_event_cap)
        {
            return Err(resource(
                "complete-file source events and initial anchor exceed the remaining event cap",
            ));
        }
        let reconciliation_rows = bounded_parquet_rows(
            &source.reconciliation,
            "complete-file reconciliation",
            remaining_reconciliation_cap,
        )?;
        if reconciliation_rows < 2 {
            return Err(PortfolioError::SourceMismatch {
                detail: "complete-file IncrementalL2 requires aligned initial and terminal reconciliation snapshots"
                    .into(),
            });
        }
        Ok(Self {
            delta_rows,
            trade_rows,
            reconciliation_rows,
        })
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
struct CompleteFileLevelDelta {
    action: PortfolioBookAction,
    side: OrderSide,
    price_ticks: i64,
    quantity: u64,
}

#[derive(Debug)]
struct CompleteFileDeltaGroup {
    id: u64,
    at: Timestamp,
    channel: u32,
    deltas: Vec<CompleteFileLevelDelta>,
}

#[derive(Debug, Default)]
struct CompleteFileReconstructionBook {
    bids: Vec<(i64, u64)>,
    asks: Vec<(i64, u64)>,
    previous_close_ticks: Option<i64>,
}

#[derive(Debug, Default)]
struct CompleteFileReconstructionScratch {
    bids: Vec<(i64, u64)>,
    asks: Vec<(i64, u64)>,
}

#[derive(Debug, Clone, Copy)]
struct CompleteFileDecodeResult {
    reconciliation_count: usize,
    peak_live_bytes: usize,
}

struct CompleteFileDecoderCarriers<'a> {
    output: &'a Vec<PendingMarketEvent>,
    events: Option<&'a Vec<CompleteFileDecodedEvent>>,
    retained_event_backing_capacity: Option<usize>,
    trades: &'a Vec<CompleteFileDecodedEvent>,
    reconciliations: Option<&'a Vec<CompleteFileReconciliationPoint>>,
    book: Option<&'a CompleteFileReconstructionBook>,
    scratch: Option<&'a CompleteFileReconstructionScratch>,
    pending_group: Option<&'a CompleteFileDeltaGroup>,
}

impl CompleteFileDecoderCarriers<'_> {
    fn live_bytes(&self) -> Result<usize, PortfolioError> {
        let mut carriers = vec_allocation_live_bytes("complete-file output", self.output)?;
        if let Some(events) = self.events {
            carriers = checked_source_live_add(
                "complete-file decoded-event carriers",
                carriers,
                vec_allocation_live_bytes("complete-file decoded events", events)?,
            )?;
        }
        if let Some(capacity) = self.retained_event_backing_capacity {
            carriers = checked_source_live_add(
                "complete-file retained decoded-event backing",
                carriers,
                vec_backing_live_bytes::<CompleteFileDecodedEvent>(capacity)?,
            )?;
        }
        carriers = checked_source_live_add(
            "complete-file trade carriers",
            carriers,
            vec_allocation_live_bytes("complete-file decoded trades", self.trades)?,
        )?;
        if let Some(reconciliations) = self.reconciliations {
            carriers = checked_source_live_add(
                "complete-file reconciliation carriers",
                carriers,
                vec_allocation_live_bytes("complete-file reconciliation points", reconciliations)?,
            )?;
        }
        if let Some(book) = self.book {
            carriers = checked_source_live_add(
                "complete-file reconstruction book carriers",
                carriers,
                complete_file_book_live_bytes(book)?,
            )?;
        }
        if let Some(scratch) = self.scratch {
            carriers = checked_source_live_add(
                "complete-file reconstruction scratch carriers",
                carriers,
                complete_file_scratch_live_bytes(scratch)?,
            )?;
        }
        if let Some(group) = self.pending_group {
            carriers = checked_source_live_add(
                "complete-file pending-group carriers",
                carriers,
                complete_file_group_live_bytes(group)?,
            )?;
        }
        Ok(carriers)
    }
}

fn checked_source_live_add(
    label: &str,
    left: usize,
    right: usize,
) -> Result<usize, PortfolioError> {
    left.checked_add(right)
        .ok_or_else(|| resource(format!("{label} live-byte accounting overflow")))
}

fn replay_capture_live_bytes<T: Serialize + ?Sized>(
    label: &str,
    value: &T,
) -> Result<usize, PortfolioError> {
    alfars_core::resource::live_bytes(value)
        .map_err(|error| resource(format!("{label} live-byte accounting failed: {error}")))
}

fn vec_backing_live_bytes<T>(capacity: usize) -> Result<usize, PortfolioError> {
    capacity
        .checked_mul(std::mem::size_of::<T>())
        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<Vec<T>>()))
        .ok_or_else(|| resource("source Vec backing-byte accounting overflow"))
}

fn pending_source_iterator_live_bytes(
    backing_capacity: usize,
    remaining: &[PendingMarketEvent],
) -> Result<usize, PortfolioError> {
    let mut live = vec_backing_live_bytes::<PendingMarketEvent>(backing_capacity)?;
    for event in remaining {
        if let PortfolioMarketEventPayload::DepthSnapshot(depth) = &event.payload {
            for levels in [&depth.bids, &depth.asks] {
                let nested = levels
                    .capacity()
                    .checked_mul(std::mem::size_of::<(i64, u64)>())
                    .ok_or_else(|| resource("source Depth10 backing-byte accounting overflow"))?;
                live = checked_source_live_add(
                    "Portfolio source iterator Depth10 carriers",
                    live,
                    nested,
                )?;
            }
        }
    }
    Ok(live)
}

fn vec_allocation_live_bytes<T: Serialize>(
    label: &str,
    values: &Vec<T>,
) -> Result<usize, PortfolioError> {
    let populated = alfars_core::resource::live_bytes(values)
        .map_err(|error| resource(format!("{label} live-byte accounting failed: {error}")))?;
    let spare = values
        .capacity()
        .checked_sub(values.len())
        .and_then(|slots| slots.checked_mul(std::mem::size_of::<T>()))
        .ok_or_else(|| resource(format!("{label} spare-capacity accounting overflow")))?;
    checked_source_live_add(label, populated, spare)
}

fn string_allocation_live_bytes(value: &String) -> Result<usize, PortfolioError> {
    value
        .capacity()
        .checked_add(std::mem::size_of::<String>())
        .ok_or_else(|| resource("String allocation-byte accounting overflow"))
}

fn path_allocation_live_bytes(value: &PathBuf) -> Result<usize, PortfolioError> {
    value
        .capacity()
        .checked_add(std::mem::size_of::<PathBuf>())
        .ok_or_else(|| resource("PathBuf allocation-byte accounting overflow"))
}

fn depth_nested_allocation_live_bytes(
    payload: &PortfolioMarketEventPayload,
) -> Result<usize, PortfolioError> {
    let PortfolioMarketEventPayload::DepthSnapshot(depth) = payload else {
        return Ok(0);
    };
    [&depth.bids, &depth.asks]
        .into_iter()
        .try_fold(0usize, |live, levels| {
            let nested = levels
                .capacity()
                .checked_mul(std::mem::size_of::<(i64, u64)>())
                .ok_or_else(|| resource("Depth10 backing-byte accounting overflow"))?;
            checked_source_live_add("Depth10 backing carriers", live, nested)
        })
}

fn depth_nested_spare_live_bytes(
    payload: &PortfolioMarketEventPayload,
) -> Result<usize, PortfolioError> {
    let PortfolioMarketEventPayload::DepthSnapshot(depth) = payload else {
        return Ok(0);
    };
    [&depth.bids, &depth.asks]
        .into_iter()
        .try_fold(0usize, |live, levels| {
            let spare = levels
                .capacity()
                .checked_sub(levels.len())
                .and_then(|slots| slots.checked_mul(std::mem::size_of::<(i64, u64)>()))
                .ok_or_else(|| resource("Depth10 spare-capacity accounting overflow"))?;
            checked_source_live_add("Depth10 spare carriers", live, spare)
        })
}

fn portfolio_event_in_transit_live_bytes(
    event: &PortfolioMarketEvent,
) -> Result<usize, PortfolioError> {
    checked_source_live_add(
        "Portfolio event in transit",
        std::mem::size_of::<PortfolioMarketEvent>(),
        depth_nested_allocation_live_bytes(&event.payload)?,
    )
}

fn portfolio_event_vec_allocation_live_bytes(
    label: &str,
    events: &Vec<PortfolioMarketEvent>,
) -> Result<usize, PortfolioError> {
    let mut live = vec_allocation_live_bytes(label, events)?;
    for event in events {
        live =
            checked_source_live_add(label, live, depth_nested_spare_live_bytes(&event.payload)?)?;
    }
    Ok(live)
}

fn source_product_roster_live_bytes(
    values: &Vec<(String, String)>,
) -> Result<usize, PortfolioError> {
    let mut live = vec_allocation_live_bytes("Portfolio source-product roster", values)?;
    for (path, digest) in values {
        let spare = path
            .capacity()
            .checked_sub(path.len())
            .and_then(|bytes| bytes.checked_add(digest.capacity().checked_sub(digest.len())?))
            .ok_or_else(|| resource("source-product String spare-capacity accounting overflow"))?;
        live = checked_source_live_add("Portfolio source-product roster", live, spare)?;
    }
    Ok(live)
}

fn push_source_product(
    values: &mut Vec<(String, String)>,
    entry: (String, String),
) -> Result<(), PortfolioError> {
    if values.len() >= values.capacity() {
        return Err(resource(
            "Portfolio source-product roster exceeded its exact reservation",
        ));
    }
    values.push(entry);
    Ok(())
}

fn contract_roster_live_bytes(
    values: &Vec<(String, String, String, String, String)>,
) -> Result<usize, PortfolioError> {
    let mut live = vec_allocation_live_bytes("Portfolio reconstruction contract roster", values)?;
    for (date, symbol, venue, ordering, reconciliation) in values {
        for value in [date, symbol, venue, ordering, reconciliation] {
            let spare = value
                .capacity()
                .checked_sub(value.len())
                .ok_or_else(|| resource("contract String spare-capacity accounting underflow"))?;
            live =
                checked_source_live_add("Portfolio reconstruction contract roster", live, spare)?;
        }
    }
    Ok(live)
}

fn push_contract_binding(
    values: &mut Vec<(String, String, String, String, String)>,
    entry: (String, String, String, String, String),
) -> Result<(), PortfolioError> {
    if values.len() >= values.capacity() {
        return Err(resource(
            "Portfolio reconstruction contract roster exceeded its exact reservation",
        ));
    }
    values.push(entry);
    Ok(())
}

fn resolved_source_roster_live_bytes(
    values: &Vec<ResolvedCompleteFileIncrementalSource>,
) -> Result<usize, PortfolioError> {
    let mut live = vec_allocation_live_bytes("Portfolio resolved source roster", values)?;
    for source in values {
        for value in [
            &source.symbol,
            &source.venue,
            &source.ordering_contract_fingerprint,
            &source.reconciliation_contract_fingerprint,
        ] {
            let spare = value
                .capacity()
                .checked_sub(value.len())
                .ok_or_else(|| resource("resolved-source String capacity underflow"))?;
            live = checked_source_live_add("Portfolio resolved source roster", live, spare)?;
        }
        for path in [
            &source.manifest,
            &source.deltas,
            &source.trades,
            &source.reconciliation,
        ] {
            let spare = path
                .capacity()
                .checked_sub(path.as_os_str().as_encoded_bytes().len())
                .ok_or_else(|| resource("resolved-source PathBuf capacity underflow"))?;
            live = checked_source_live_add("Portfolio resolved source roster", live, spare)?;
        }
    }
    Ok(live)
}

fn capture_path_carriers_live_bytes(
    root: &PathBuf,
    date_text: Option<&String>,
    active_paths: &[&PathBuf],
) -> Result<usize, PortfolioError> {
    let mut live = path_allocation_live_bytes(root)?;
    if let Some(date_text) = date_text {
        live = checked_source_live_add(
            "Portfolio capture path carriers",
            live,
            string_allocation_live_bytes(date_text)?,
        )?;
    }
    for path in active_paths {
        live = checked_source_live_add(
            "Portfolio capture path carriers",
            live,
            path_allocation_live_bytes(path)?,
        )?;
    }
    Ok(live)
}

#[allow(clippy::too_many_arguments)]
fn snapshot_capture_context_live_bytes(
    request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
    target: &PortfolioTargetSnapshot,
    root: &PathBuf,
    dates: &[TradingDate],
    symbols: &[(InstrumentId, String)],
    date_text: Option<&String>,
    source_products: &Vec<(String, String)>,
    active_paths: &[&PathBuf],
) -> Result<usize, PortfolioError> {
    let base = replay_capture_live_bytes(
        "Portfolio snapshot capture base",
        &(request, target, dates, symbols),
    )?;
    checked_source_live_add(
        "Portfolio snapshot capture context",
        checked_source_live_add(
            "Portfolio snapshot capture context",
            base,
            capture_path_carriers_live_bytes(root, date_text, active_paths)?,
        )?,
        source_product_roster_live_bytes(source_products)?,
    )
}

#[allow(clippy::too_many_arguments)]
fn segmented_capture_context_live_bytes(
    request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
    target: &PortfolioTargetSnapshot,
    root: &PathBuf,
    dates: &[TradingDate],
    symbols: &[(InstrumentId, String)],
    admitted: &Vec<ResolvedCompleteFileIncrementalSource>,
    date_text: Option<&String>,
    source_products: &Vec<(String, String)>,
    contract_roster: &Vec<(String, String, String, String, String)>,
    reconciliation_count: usize,
    active_paths: &[&PathBuf],
) -> Result<usize, PortfolioError> {
    let base = replay_capture_live_bytes(
        "Portfolio segmented capture base",
        &(request, target, dates, symbols, reconciliation_count),
    )?;
    let base = checked_source_live_add(
        "Portfolio segmented capture context",
        base,
        checked_source_live_add(
            "Portfolio segmented capture context",
            resolved_source_roster_live_bytes(admitted)?,
            capture_path_carriers_live_bytes(root, date_text, active_paths)?,
        )?,
    )?;
    checked_source_live_add(
        "Portfolio segmented capture context",
        checked_source_live_add(
            "Portfolio segmented capture context",
            base,
            source_product_roster_live_bytes(source_products)?,
        )?,
        contract_roster_live_bytes(contract_roster)?,
    )
}

fn planned_chunk_writer_live_bytes(
    request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
    price_projection: crate::portfolio_pricing::PortfolioSizingPriceProjection,
) -> Result<usize, PortfolioError> {
    let events = vec_backing_live_bytes::<PortfolioMarketEvent>(request.max_events_per_chunk())?;
    let chunk_refs = vec_backing_live_bytes::<PortfolioMarketChunkRef>(request.max_event_chunks())?;
    let pricing = replay_capture_live_bytes(
        "Portfolio empty price-capture carrier",
        &crate::portfolio_pricing::PortfolioPriceCapture::new(price_projection),
    )?;
    let scalar = replay_capture_live_bytes(
        "Portfolio empty writer scalar carriers",
        &(0usize, Option::<(Timestamp, InstrumentId, u64, u64)>::None),
    )?;
    checked_source_live_add(
        "Portfolio reserved replay writer",
        checked_source_live_add("Portfolio reserved replay writer", events, chunk_refs)?,
        checked_source_live_add("Portfolio reserved replay writer", pricing, scalar)?,
    )
}

fn enforce_capture_preflight(
    label: &str,
    terms: &[usize],
    max_task_allocation_bytes: usize,
) -> Result<(), PortfolioError> {
    let live = terms.iter().try_fold(0usize, |sum, term| {
        checked_source_live_add(label, sum, *term)
    })?;
    if live > max_task_allocation_bytes {
        return Err(resource(format!(
            "{label} requires {live} bytes, task cap is {max_task_allocation_bytes}"
        )));
    }
    Ok(())
}

fn complete_file_book_live_bytes(
    book: &CompleteFileReconstructionBook,
) -> Result<usize, PortfolioError> {
    let levels = checked_source_live_add(
        "complete-file reconstruction book levels",
        vec_allocation_live_bytes("complete-file reconstruction bids", &book.bids)?,
        vec_allocation_live_bytes("complete-file reconstruction asks", &book.asks)?,
    )?;
    let previous_close =
        alfars_core::resource::live_bytes(&book.previous_close_ticks).map_err(|error| {
            resource(format!(
                "complete-file previous-close accounting failed: {error}"
            ))
        })?;
    checked_source_live_add("complete-file reconstruction book", levels, previous_close)
}

fn complete_file_scratch_live_bytes(
    scratch: &CompleteFileReconstructionScratch,
) -> Result<usize, PortfolioError> {
    checked_source_live_add(
        "complete-file reconstruction scratch",
        vec_allocation_live_bytes("complete-file scratch bids", &scratch.bids)?,
        vec_allocation_live_bytes("complete-file scratch asks", &scratch.asks)?,
    )
}

fn complete_file_group_live_bytes(group: &CompleteFileDeltaGroup) -> Result<usize, PortfolioError> {
    let header = alfars_core::resource::live_bytes(&(group.id, group.at, group.channel))
        .map_err(|error| resource(format!("complete-file group accounting failed: {error}")))?;
    checked_source_live_add(
        "complete-file pending group",
        header,
        vec_allocation_live_bytes("complete-file pending-group deltas", &group.deltas)?,
    )
}

fn observe_complete_file_stage(
    peak_live_bytes: &mut usize,
    carriers: CompleteFileDecoderCarriers<'_>,
    max_task_allocation_bytes: usize,
) -> Result<(), PortfolioError> {
    let live_bytes = carriers.live_bytes()?;
    if live_bytes > max_task_allocation_bytes {
        return Err(resource(format!(
            "complete-file decoder stage requires {live_bytes} bytes, task cap is {max_task_allocation_bytes}"
        )));
    }
    *peak_live_bytes = (*peak_live_bytes).max(live_bytes);
    Ok(())
}

fn reconstruction_for_date(
    request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
    date: TradingDate,
) -> Result<PortfolioBookReconstructionDecl, PortfolioError> {
    let day = date.date();
    request
        .data()
        .reconstruction_segments()
        .iter()
        .find(|segment| segment.window().start <= day && day <= segment.window().end)
        .map(PortfolioReconstructionSegmentDecl::reconstruction)
        .ok_or_else(|| PortfolioError::SourceMismatch {
            detail: "Portfolio reconstruction roster has no capability for a trading date".into(),
        })
}

#[allow(clippy::too_many_arguments)]
fn capture_complete_file_incremental(
    root: PathBuf,
    dates: &[TradingDate],
    symbols: &[(InstrumentId, String)],
    request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
    target: &PortfolioTargetSnapshot,
    dataset: crate::DatasetHandle,
    source_name: &str,
    descriptor_name: &str,
    descriptor_market: &str,
    price_projection: crate::portfolio_pricing::PortfolioSizingPriceProjection,
    chunk_sink: &mut dyn FnMut(
        &PortfolioMarketEventChunk,
    ) -> Result<PortfolioChunkPublication, PortfolioError>,
) -> Result<PortfolioMarketReplayCapture, PortfolioError> {
    let mut incremental_dates = Vec::new();
    incremental_dates
        .try_reserve_exact(dates.len())
        .map_err(|_| resource("unable to reserve incremental date roster"))?;
    for date in dates {
        if matches!(
            reconstruction_for_date(request, *date)?,
            PortfolioBookReconstructionDecl::IncrementalL2
        ) {
            incremental_dates.push(*date);
        }
    }
    let admitted = resolve_complete_file_incremental_sources(&root, &incremental_dates, symbols)?;
    drop(incremental_dates);
    build_complete_file_incremental_replay(
        admitted,
        root,
        dates,
        symbols,
        request,
        target,
        dataset,
        source_name,
        descriptor_name,
        descriptor_market,
        price_projection,
        chunk_sink,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_complete_file_incremental_replay(
    admitted: Vec<ResolvedCompleteFileIncrementalSource>,
    root: PathBuf,
    dates: &[TradingDate],
    symbols: &[(InstrumentId, String)],
    request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
    target: &PortfolioTargetSnapshot,
    dataset: crate::DatasetHandle,
    source_name: &str,
    descriptor_name: &str,
    descriptor_market: &str,
    price_projection: crate::portfolio_pricing::PortfolioSizingPriceProjection,
    chunk_sink: &mut dyn FnMut(
        &PortfolioMarketEventChunk,
    ) -> Result<PortfolioChunkPublication, PortfolioError>,
) -> Result<PortfolioMarketReplayCapture, PortfolioError> {
    if admitted.is_empty() {
        return Err(PortfolioError::UnsupportedCapability {
            detail: "complete-file IncrementalL2 admission resolved no sources".into(),
        });
    }
    let incremental_date_count = dates.iter().try_fold(0usize, |count, date| {
        if matches!(
            reconstruction_for_date(request, *date)?,
            PortfolioBookReconstructionDecl::IncrementalL2
        ) {
            count
                .checked_add(1)
                .ok_or_else(|| resource("incremental trading-date count overflow"))
        } else {
            Ok(count)
        }
    })?;
    let expected_sources = incremental_date_count
        .checked_mul(symbols.len())
        .ok_or_else(|| resource("complete-file IncrementalL2 source count overflow"))?;
    if admitted.len() != expected_sources {
        return Err(PortfolioError::OwnerConflict {
            detail: "complete-file IncrementalL2 source roster is incomplete".into(),
        });
    }

    let mut source_products = Vec::new();
    let snapshot_date_count = dates
        .len()
        .checked_sub(incremental_date_count)
        .ok_or_else(|| resource("snapshot trading-date count underflow"))?;
    let incremental_products = admitted
        .len()
        .checked_mul(4)
        .ok_or_else(|| resource("complete-file source product count overflow"))?;
    let snapshot_products = snapshot_date_count
        .checked_mul(symbols.len())
        .and_then(|count| count.checked_mul(2))
        .ok_or_else(|| resource("snapshot source product count overflow"))?;
    let source_product_count = incremental_products
        .checked_add(snapshot_products)
        .ok_or_else(|| resource("segmented source product count overflow"))?;
    let source_product_backing = vec_backing_live_bytes::<(String, String)>(source_product_count)?;
    let contract_roster_backing =
        vec_backing_live_bytes::<(String, String, String, String, String)>(admitted.len())?;
    let segmented_capture_base = checked_source_live_add(
        "Portfolio segmented capture preflight",
        checked_source_live_add(
            "Portfolio segmented capture preflight",
            replay_capture_live_bytes(
                "Portfolio segmented capture base",
                &(request, target, dates, symbols, 0usize),
            )?,
            resolved_source_roster_live_bytes(&admitted)?,
        )?,
        capture_path_carriers_live_bytes(&root, None, &[])?,
    )?;
    enforce_capture_preflight(
        "Portfolio segmented capture preflight",
        &[
            segmented_capture_base,
            source_product_backing,
            contract_roster_backing,
            planned_chunk_writer_live_bytes(request, price_projection)?,
        ],
        request.max_task_allocation_bytes(),
    )?;
    source_products
        .try_reserve_exact(source_product_count)
        .map_err(|_| resource("unable to reserve segmented source products"))?;
    let mut contract_roster = Vec::new();
    contract_roster
        .try_reserve_exact(admitted.len())
        .map_err(|_| resource("unable to reserve complete-file contract roster"))?;
    let mut reconciliation_count = 0usize;
    let mut chunk_writer = PortfolioChunkWriter::new(request, price_projection, chunk_sink)?;
    chunk_writer.observe_capture_context_live_bytes(segmented_capture_context_live_bytes(
        request,
        target,
        &root,
        dates,
        symbols,
        &admitted,
        None,
        &source_products,
        &contract_roster,
        reconciliation_count,
        &[],
    )?)?;
    let sessions = &request.execution().matching().sessions.continuous;
    for date in dates {
        let mut pending = Vec::new();
        let date_context = segmented_capture_context_live_bytes(
            request,
            target,
            &root,
            dates,
            symbols,
            &admitted,
            None,
            &source_products,
            &contract_roster,
            reconciliation_count,
            &[],
        )?;
        chunk_writer.observe_capture_context_live_bytes(checked_source_live_add(
            "Portfolio segmented date construction",
            date_context,
            std::mem::size_of::<String>() + 8,
        )?)?;
        let date_text = trading_date_text(*date)?;
        chunk_writer.observe_capture_context_live_bytes(segmented_capture_context_live_bytes(
            request,
            target,
            &root,
            dates,
            symbols,
            &admitted,
            Some(&date_text),
            &source_products,
            &contract_roster,
            reconciliation_count,
            &[],
        )?)?;
        match reconstruction_for_date(request, *date)? {
            PortfolioBookReconstructionDecl::DepthSnapshot10 => {
                for (instrument, symbol) in symbols {
                    let current_context = segmented_capture_context_live_bytes(
                        request,
                        target,
                        &root,
                        dates,
                        symbols,
                        &admitted,
                        Some(&date_text),
                        &source_products,
                        &contract_roster,
                        reconciliation_count,
                        &[],
                    )?;
                    chunk_writer.observe_capture_context_live_bytes(checked_source_live_add(
                        "Portfolio segmented snapshot source construction",
                        current_context,
                        planned_snapshot_source_addition_bytes(&root, &date_text, symbol)?,
                    )?)?;
                    let snapshot_path = checked_snapshot_product_path(
                        &root,
                        &date_text,
                        symbol,
                        "snapshots.parquet",
                        "depth snapshot product",
                    )?;
                    let trade_path = checked_snapshot_product_path(
                        &root,
                        &date_text,
                        symbol,
                        "trades.parquet",
                        "trade product",
                    )?;
                    let snapshot_product =
                        source_product_path(&date_text, symbol, "snapshots.parquet")?;
                    let snapshot_digest = sha256_file(&snapshot_path)?;
                    push_source_product(&mut source_products, (snapshot_product, snapshot_digest))?;
                    let trade_product = source_product_path(&date_text, symbol, "trades.parquet")?;
                    let trade_digest = sha256_file(&trade_path)?;
                    push_source_product(&mut source_products, (trade_product, trade_digest))?;
                    chunk_writer.observe_capture_context_live_bytes(
                        segmented_capture_context_live_bytes(
                            request,
                            target,
                            &root,
                            dates,
                            symbols,
                            &admitted,
                            Some(&date_text),
                            &source_products,
                            &contract_roster,
                            reconciliation_count,
                            &[&snapshot_path, &trade_path],
                        )?,
                    )?;
                    read_snapshot_events(
                        &snapshot_path,
                        *date,
                        *instrument,
                        sessions,
                        request.research_cutoff(),
                        request.max_market_events(),
                        &mut pending,
                    )?;
                    read_trade_events(
                        &trade_path,
                        *date,
                        *instrument,
                        sessions,
                        request.research_cutoff(),
                        request.max_market_events(),
                        &mut pending,
                    )?;
                }
            }
            PortfolioBookReconstructionDecl::IncrementalL2 => {
                for source in admitted.iter().filter(|source| source.date == *date) {
                    let current_context = segmented_capture_context_live_bytes(
                        request,
                        target,
                        &root,
                        dates,
                        symbols,
                        &admitted,
                        Some(&date_text),
                        &source_products,
                        &contract_roster,
                        reconciliation_count,
                        &[],
                    )?;
                    let source_product_addition = planned_source_roster_nested_bytes(
                        &date_text,
                        &source.symbol,
                        &[
                            COMPLETE_FILE_INCREMENTAL_MANIFEST,
                            COMPLETE_FILE_DELTA_PRODUCT,
                            COMPLETE_FILE_TRADE_PRODUCT,
                            COMPLETE_FILE_RECONCILIATION_PRODUCT,
                        ],
                    )?;
                    let contract_heap = [
                        date_text.len(),
                        source.symbol.len(),
                        source.venue.len(),
                        source.ordering_contract_fingerprint.len(),
                        source.reconciliation_contract_fingerprint.len(),
                    ]
                    .into_iter()
                    .try_fold(0usize, |sum, length| {
                        checked_source_live_add(
                            "Portfolio contract nested String carriers",
                            sum,
                            length,
                        )
                    })?;
                    let contract_addition = checked_source_live_add(
                        "Portfolio contract binding in transit",
                        contract_heap,
                        std::mem::size_of::<(String, String, String, String, String)>(),
                    )?;
                    chunk_writer.observe_capture_context_live_bytes(checked_source_live_add(
                        "Portfolio incremental source construction",
                        current_context,
                        checked_source_live_add(
                            "Portfolio incremental source construction",
                            source_product_addition,
                            contract_addition,
                        )?,
                    )?)?;
                    for (name, path) in [
                        (COMPLETE_FILE_INCREMENTAL_MANIFEST, &source.manifest),
                        (COMPLETE_FILE_DELTA_PRODUCT, &source.deltas),
                        (COMPLETE_FILE_TRADE_PRODUCT, &source.trades),
                        (COMPLETE_FILE_RECONCILIATION_PRODUCT, &source.reconciliation),
                    ] {
                        push_source_product(
                            &mut source_products,
                            (
                                source_product_path(&date_text, &source.symbol, name)?,
                                sha256_file(path)?,
                            ),
                        )?;
                    }
                    push_contract_binding(
                        &mut contract_roster,
                        (
                            fallible_string_copy(&date_text, "contract trading date")?,
                            fallible_string_copy(&source.symbol, "contract symbol")?,
                            fallible_string_copy(&source.venue, "contract venue")?,
                            fallible_string_copy(
                                &source.ordering_contract_fingerprint,
                                "ordering contract fingerprint",
                            )?,
                            fallible_string_copy(
                                &source.reconciliation_contract_fingerprint,
                                "reconciliation contract fingerprint",
                            )?,
                        ),
                    )?;
                    let remaining_reconciliations = request
                        .max_reconciliation_snapshots()
                        .checked_sub(reconciliation_count)
                        .ok_or_else(|| resource("IncrementalL2 reconciliation count underflow"))?;
                    chunk_writer.observe_capture_context_live_bytes(
                        segmented_capture_context_live_bytes(
                            request,
                            target,
                            &root,
                            dates,
                            symbols,
                            &admitted,
                            Some(&date_text),
                            &source_products,
                            &contract_roster,
                            reconciliation_count,
                            &[],
                        )?,
                    )?;
                    let decoded = decode_complete_file_incremental_source(
                        source,
                        sessions,
                        request,
                        remaining_reconciliations,
                        &mut pending,
                    )?;
                    chunk_writer.observe_source_stage_live_bytes(decoded.peak_live_bytes)?;
                    reconciliation_count = reconciliation_count
                        .checked_add(decoded.reconciliation_count)
                        .ok_or_else(|| resource("IncrementalL2 reconciliation count overflow"))?;
                    if reconciliation_count > request.max_reconciliation_snapshots() {
                        return Err(resource(
                            "IncrementalL2 reconciliation snapshots exceed the request cap",
                        ));
                    }
                }
            }
        }
        chunk_writer.observe_capture_context_live_bytes(segmented_capture_context_live_bytes(
            request,
            target,
            &root,
            dates,
            symbols,
            &admitted,
            Some(&date_text),
            &source_products,
            &contract_roster,
            reconciliation_count,
            &[],
        )?)?;
        if !pending.is_empty() {
            stream_sorted_pending(
                pending,
                &mut chunk_writer,
                "complete-file IncrementalL2 replay",
            )?;
        }
    }
    chunk_writer.observe_capture_context_live_bytes(segmented_capture_context_live_bytes(
        request,
        target,
        &root,
        dates,
        symbols,
        &admitted,
        None,
        &source_products,
        &contract_roster,
        reconciliation_count,
        &[],
    )?)?;
    if source_products.len() != source_product_count || contract_roster.len() != admitted.len() {
        return Err(PortfolioError::Internal {
            reason: "segmented source/contract rosters differ from exact preflight".into(),
        });
    }
    let (chunk_refs, event_count, pricing, mut resources) = chunk_writer.finish()?;

    source_products.sort_unstable_by(|left, right| left.0.cmp(&right.0));
    if source_products
        .windows(2)
        .any(|pair| pair[0].0 == pair[1].0)
    {
        return Err(PortfolioError::OwnerConflict {
            detail: "complete-file source product roster contains duplicates".into(),
        });
    }
    contract_roster.sort_unstable();
    let source_configuration_fingerprint = request_owner_fingerprint(
        request,
        b"alfars.portfolio.segmented-market-source-config\0",
        &(
            source_name,
            request.data().tick_dataset(),
            descriptor_name,
            descriptor_market,
            root.to_string_lossy().as_ref(),
            request.data().reconstruction_segments(),
            "depth10+trades or alfars-complete-file-mbp-v1/event-ordinal+atomic-groups+independent-depth10/v1",
            &contract_roster,
        ),
        "segmented market source configuration",
    )?;
    let combined_content_fingerprint = request_owner_fingerprint(
        request,
        b"alfars.portfolio.market-products\0",
        &source_products,
        "segmented market source products",
    )?;
    let data_version = DataVersion::new(
        dataset,
        &combined_content_fingerprint,
        request.research_cutoff(),
    );
    let venue = resolved_venue(symbols)?;
    let mut segments = Vec::new();
    segments
        .try_reserve_exact(request.data().reconstruction_segments().len())
        .map_err(|_| resource("unable to reserve resolved reconstruction segments"))?;
    for declared in request.data().reconstruction_segments() {
        let (ordering_kind, ordering_fingerprint, reconciliation_fingerprint) = match declared
            .reconstruction()
        {
            PortfolioBookReconstructionDecl::DepthSnapshot10 => (
                PortfolioIncrementalOrderingKind::SnapshotAtomic,
                request_owner_fingerprint(
                    request,
                    b"alfars.portfolio.snapshot-ordering-contract\0",
                    &(
                        source_configuration_fingerprint.as_str(),
                        venue.as_str(),
                        declared.window(),
                        "atomic-complete-depth10; trades-do-not-mutate-book; stable-physical-merge-v1",
                    ),
                    "segmented snapshot ordering contract",
                )?,
                None,
            ),
            PortfolioBookReconstructionDecl::IncrementalL2 => {
                let segment_contracts = admitted
                    .iter()
                    .filter(|source| {
                        let day = source.date.date();
                        declared.window().start <= day && day <= declared.window().end
                    })
                    .map(|source| {
                        (
                            source.date,
                            source.instrument,
                            source.venue.as_str(),
                            source.ordering_contract_fingerprint.as_str(),
                            source.reconciliation_contract_fingerprint.as_str(),
                        )
                    })
                    .collect::<Vec<_>>();
                if segment_contracts.is_empty() {
                    return Err(PortfolioError::SourceMismatch {
                            detail: "incremental reconstruction segment has no admitted complete-file authority"
                                .into(),
                        });
                }
                let ordering = request_owner_fingerprint(
                    request,
                    b"alfars.portfolio.complete-file-ordering-contract\0",
                    &(
                        source_configuration_fingerprint.as_str(),
                        declared.window(),
                        &segment_contracts,
                        "content-hashed-complete-file; contiguous-cross-stream-event-ordinal; atomic-groups/v1",
                    ),
                    "complete-file ordering contract",
                )?;
                let reconciliation = request_owner_fingerprint(
                    request,
                    b"alfars.portfolio.complete-file-reconciliation-contract\0",
                    &(
                        source_configuration_fingerprint.as_str(),
                        declared.window(),
                        &segment_contracts,
                        "aligned-initial+ordinal-bound-independent-depth10+terminal/v1",
                    ),
                    "complete-file reconciliation contract",
                )?;
                (
                    PortfolioIncrementalOrderingKind::CompleteFileOrdinal,
                    ordering,
                    Some(reconciliation),
                )
            }
        };
        segments.push(PortfolioResolvedReconstructionSegment::new(
            declared,
            source_name.to_string(),
            venue.clone(),
            "CN-cash-equity".into(),
            TradingDate::from_days(declared.window().start.days() as u64),
            Some(TradingDate::from_days(declared.window().end.days() as u64)),
            ordering_kind,
            ordering_fingerprint,
            reconciliation_fingerprint,
        )?);
    }
    let snapshot = PortfolioMarketReplaySnapshot::from_chunk_refs(
        request.deterministic_fingerprint()?,
        source_name.to_string(),
        request.data().tick_dataset().to_string(),
        source_configuration_fingerprint,
        source_products,
        data_version,
        target.calendar_fingerprint()?.to_string(),
        request.research_cutoff().micros(),
        request.window(),
        target.instruments().to_vec(),
        segments,
        10_000,
        event_count,
        chunk_refs,
        request.max_artifact_bytes(),
        request.max_task_allocation_bytes(),
    )?;
    let final_replay_capture_peak = replay_capture_live_bytes(
        "Portfolio completed segmented capture",
        &(
            request,
            target,
            &root,
            dates,
            symbols,
            &admitted,
            &contract_roster,
            &snapshot,
            &pricing,
        ),
    )?;
    if final_replay_capture_peak > request.max_task_allocation_bytes() {
        return Err(resource(
            "Portfolio completed segmented capture exceeds the task cap",
        ));
    }
    resources.include_replay_capture_peak_bytes(final_replay_capture_peak);
    Ok(PortfolioMarketReplayCapture {
        replay: CapturedPortfolioMarketReplay {
            snapshot,
            mark_sessions: dates.to_vec(),
            resources,
        },
        pricing,
    })
}

fn decode_complete_file_incremental_source(
    source: &ResolvedCompleteFileIncrementalSource,
    sessions: &[(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
    request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
    max_reconciliations: usize,
    output: &mut Vec<PendingMarketEvent>,
) -> Result<CompleteFileDecodeResult, PortfolioError> {
    let cutoff = request.research_cutoff();
    let max_events = request.max_market_events();
    let max_book_levels = request.max_book_levels();
    let max_task_allocation_bytes = request.max_task_allocation_bytes();
    let book_workspace_bytes = max_book_levels
        .checked_mul(std::mem::size_of::<(i64, u64)>())
        .and_then(|bytes| bytes.checked_mul(4))
        .ok_or_else(|| resource("complete-file book workspace size overflow"))?;
    if book_workspace_bytes > max_task_allocation_bytes {
        return Err(resource(format!(
            "complete-file book workspace {book_workspace_bytes} exceeds task allocation cap {max_task_allocation_bytes}"
        )));
    }
    let remaining_events = max_events
        .checked_sub(output.len())
        .ok_or_else(|| resource("complete-file event budget is already exhausted"))?;
    let row_plan =
        CompleteFileSourceRowPlan::inspect(source, remaining_events, max_reconciliations)?;
    let mut peak_live_bytes = 0usize;
    let mut events =
        read_complete_file_delta_events(source, sessions, cutoff, row_plan.delta_rows)?;
    let mut trades =
        read_complete_file_trade_events(source, sessions, cutoff, row_plan.trade_rows)?;
    observe_complete_file_stage(
        &mut peak_live_bytes,
        CompleteFileDecoderCarriers {
            output,
            events: Some(&events),
            retained_event_backing_capacity: None,
            trades: &trades,
            reconciliations: None,
            book: None,
            scratch: None,
            pending_group: None,
        },
        max_task_allocation_bytes,
    )?;
    let event_count = events
        .len()
        .checked_add(trades.len())
        .ok_or_else(|| resource("complete-file event count overflow"))?;
    if event_count == 0
        || event_count
            .checked_add(1)
            .is_none_or(|anchored| anchored > remaining_events)
    {
        return Err(resource(
            "complete-file IncrementalL2 source is empty or cannot fit its initial anchor",
        ));
    }
    events
        .try_reserve_exact(trades.len())
        .map_err(|_| resource("unable to merge complete-file event streams"))?;
    events.append(&mut trades);
    events.sort_unstable_by_key(|event| event.event_ordinal);
    for (offset, event) in events.iter().enumerate() {
        let expected = u64::try_from(offset + 1)
            .map_err(|_| resource("complete-file expected event ordinal overflow"))?;
        validate_complete_file_physical_ordinal(
            event.event_ordinal,
            expected,
            source.symbol.as_str(),
        )?;
    }
    validate_complete_file_time_order(
        events.windows(2).any(|pair| pair[0].at > pair[1].at),
        source.symbol.as_str(),
    )?;

    let reconciliations =
        read_complete_file_reconciliations(source, sessions, cutoff, row_plan.reconciliation_rows)?;
    let initial = reconciliations
        .first()
        .ok_or_else(|| PortfolioError::SourceMismatch {
            detail: "complete-file IncrementalL2 source has no aligned initial snapshot".into(),
        })?;
    if initial.through_event_ordinal != 0 || initial.at > events.first().expect("nonempty").at {
        return Err(PortfolioError::SourceMismatch {
            detail: format!(
                "complete-file {} initial snapshot is not aligned before physical event ordinal 1",
                source.symbol
            ),
        });
    }
    let terminal_ordinal = events.last().expect("nonempty").event_ordinal;
    if reconciliations
        .last()
        .is_none_or(|point| point.through_event_ordinal != terminal_ordinal)
    {
        return Err(PortfolioError::SourceMismatch {
            detail: format!(
                "complete-file {} has no terminal reconciliation through event ordinal {terminal_ordinal}",
                source.symbol
            ),
        });
    }
    if reconciliations.windows(2).any(|pair| {
        pair[0].through_event_ordinal >= pair[1].through_event_ordinal || pair[0].at > pair[1].at
    }) {
        return Err(PortfolioError::SourceMismatch {
            detail: format!(
                "complete-file {} reconciliation ordinals/times are not strictly monotone",
                source.symbol
            ),
        });
    }

    let mut book = CompleteFileReconstructionBook::from_depth(&initial.depth, max_book_levels)?;
    let mut book_scratch = CompleteFileReconstructionScratch::reserved(max_book_levels)?;
    let mut pending_group: Option<CompleteFileDeltaGroup> = None;
    observe_complete_file_stage(
        &mut peak_live_bytes,
        CompleteFileDecoderCarriers {
            output,
            events: Some(&events),
            retained_event_backing_capacity: None,
            trades: &trades,
            reconciliations: Some(&reconciliations),
            book: Some(&book),
            scratch: Some(&book_scratch),
            pending_group: None,
        },
        max_task_allocation_bytes,
    )?;
    let mut last_complete_group = 0u64;
    let mut reconciliation_ordinal = 1usize;
    for event in &events {
        match &event.payload {
            PortfolioMarketEventPayload::BookDelta {
                action,
                side,
                price_ticks,
                quantity,
                channel,
                event_group,
                last_in_group,
                ..
            } => {
                if *event_group == 0 {
                    return Err(format_error(
                        "complete-file IncrementalL2 event_group must be positive",
                    ));
                }
                if pending_group.is_none() {
                    if *event_group <= last_complete_group {
                        return Err(PortfolioError::SourceMismatch {
                            detail: "complete-file IncrementalL2 event groups are reused or non-monotone"
                                .into(),
                        });
                    }
                    pending_group = Some(CompleteFileDeltaGroup {
                        id: *event_group,
                        at: event.at,
                        channel: *channel,
                        deltas: Vec::new(),
                    });
                }
                {
                    let group = pending_group.as_mut().expect("group inserted");
                    if group.id != *event_group || group.at != event.at || group.channel != *channel
                    {
                        return Err(PortfolioError::SourceMismatch {
                            detail: "complete-file IncrementalL2 group overlaps, crosses timestamps, or changes channel"
                                .into(),
                        });
                    }
                    group
                        .deltas
                        .try_reserve(1)
                        .map_err(|_| resource("unable to reserve one IncrementalL2 group delta"))?;
                    group.deltas.push(CompleteFileLevelDelta {
                        action: *action,
                        side: *side,
                        price_ticks: *price_ticks,
                        quantity: *quantity,
                    });
                }
                observe_complete_file_stage(
                    &mut peak_live_bytes,
                    CompleteFileDecoderCarriers {
                        output,
                        events: Some(&events),
                        retained_event_backing_capacity: None,
                        trades: &trades,
                        reconciliations: Some(&reconciliations),
                        book: Some(&book),
                        scratch: Some(&book_scratch),
                        pending_group: pending_group.as_ref(),
                    },
                    max_task_allocation_bytes,
                )?;
                if *last_in_group {
                    let complete = pending_group.take().expect("group exists");
                    book.apply_group(&complete.deltas, max_book_levels, &mut book_scratch)?;
                    last_complete_group = complete.id;
                    observe_complete_file_stage(
                        &mut peak_live_bytes,
                        CompleteFileDecoderCarriers {
                            output,
                            events: Some(&events),
                            retained_event_backing_capacity: None,
                            trades: &trades,
                            reconciliations: Some(&reconciliations),
                            book: Some(&book),
                            scratch: Some(&book_scratch),
                            pending_group: None,
                        },
                        max_task_allocation_bytes,
                    )?;
                }
            }
            PortfolioMarketEventPayload::Trade(_) => {
                if pending_group.is_some() {
                    return Err(PortfolioError::SourceMismatch {
                        detail: "complete-file trade interrupts an unfinished IncrementalL2 group"
                            .into(),
                    });
                }
            }
            _ => {
                return Err(PortfolioError::Internal {
                    reason: "complete-file decoder produced an impossible event kind".into(),
                });
            }
        }
        while let Some(point) = reconciliations.get(reconciliation_ordinal) {
            if point.through_event_ordinal > event.event_ordinal {
                break;
            }
            if point.through_event_ordinal < event.event_ordinal
                || point.at != event.at
                || pending_group.is_some()
            {
                return Err(PortfolioError::SourceMismatch {
                    detail: format!(
                        "complete-file {} reconciliation is not aligned to a complete event boundary",
                        source.symbol
                    ),
                });
            }
            book.reconcile(&point.depth)?;
            reconciliation_ordinal = reconciliation_ordinal
                .checked_add(1)
                .ok_or_else(|| resource("reconciliation cursor overflow"))?;
        }
    }
    if pending_group.is_some() {
        return Err(PortfolioError::SourceMismatch {
            detail: format!(
                "complete-file {} ends inside an IncrementalL2 event group",
                source.symbol
            ),
        });
    }
    if reconciliation_ordinal != reconciliations.len() {
        return Err(PortfolioError::SourceMismatch {
            detail: format!(
                "complete-file {} reconciliation roster exceeds the event coverage",
                source.symbol
            ),
        });
    }

    let added = events
        .len()
        .checked_add(1)
        .ok_or_else(|| resource("complete-file anchored event count overflow"))?;
    if output
        .len()
        .checked_add(added)
        .is_none_or(|count| count > max_events)
    {
        return Err(resource(
            "complete-file IncrementalL2 events exceed the request cap",
        ));
    }
    output
        .try_reserve_exact(added)
        .map_err(|_| resource("unable to reserve complete-file replay events"))?;
    output.push(PendingMarketEvent {
        at: initial.at,
        instrument: source.instrument,
        ordering_major: 0,
        ordering_minor: 0,
        payload: PortfolioMarketEventPayload::DepthSnapshot(initial.depth.clone()),
    });
    let retained_event_backing_capacity = events.capacity();
    let mut events = events.into_iter();
    for event in events.by_ref() {
        output.push(PendingMarketEvent {
            at: event.at,
            instrument: source.instrument,
            ordering_major: event.event_ordinal,
            ordering_minor: u64::from(event.kind_ordinal),
            payload: event.payload,
        });
    }
    observe_complete_file_stage(
        &mut peak_live_bytes,
        CompleteFileDecoderCarriers {
            output,
            events: None,
            retained_event_backing_capacity: Some(retained_event_backing_capacity),
            trades: &trades,
            reconciliations: Some(&reconciliations),
            book: Some(&book),
            scratch: Some(&book_scratch),
            pending_group: None,
        },
        max_task_allocation_bytes,
    )?;
    Ok(CompleteFileDecodeResult {
        reconciliation_count: reconciliations.len(),
        peak_live_bytes,
    })
}

fn read_complete_file_delta_events(
    source: &ResolvedCompleteFileIncrementalSource,
    sessions: &[(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
    cutoff: Timestamp,
    planned_rows: usize,
) -> Result<Vec<CompleteFileDecodedEvent>, PortfolioError> {
    let reader = open_bounded_parquet(&source.deltas, "complete-file MBP delta", planned_rows)?;
    let expected_rows = parquet_row_count(&reader, "complete-file MBP delta", planned_rows)?;
    if expected_rows != planned_rows {
        return Err(PortfolioError::SourceMismatch {
            detail: "complete-file MBP delta row count changed after resource planning".into(),
        });
    }
    let rows = reader
        .get_row_iter(None)
        .map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!(
                "complete-file MBP delta rows {}: {error}",
                source.deltas.display()
            ),
        })?;
    let mut events = Vec::new();
    events
        .try_reserve_exact(expected_rows)
        .map_err(|_| resource("unable to reserve complete-file MBP deltas"))?;
    let mut previous_ordinal = 0u64;
    for (row_offset, row) in rows.enumerate() {
        let row = row.map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!("complete-file MBP delta row {}: {error}", row_offset + 1),
        })?;
        let event_ordinal = required_u64(&row, "event_ordinal")?;
        if event_ordinal == 0 || event_ordinal <= previous_ordinal {
            return Err(PortfolioError::SourceMismatch {
                detail:
                    "complete-file MBP delta physical ordinals are zero, duplicated, or reordered"
                        .into(),
            });
        }
        previous_ordinal = event_ordinal;
        let time_ms = required_i64(&row, "time_ms")?;
        let at = complete_file_event_time(source.date, time_ms, sessions, cutoff, "MBP delta")?;
        let action = complete_file_book_action(required_bounded_str(&row, "action", 6)?)?;
        let side = complete_file_side(required_i64(&row, "side")?, "MBP delta")?;
        let price_ticks = required_i64(&row, "price_ticks")?;
        let quantity = required_u64(&row, "quantity")?;
        match action {
            PortfolioBookAction::Clear if price_ticks == 0 && quantity == 0 => {}
            PortfolioBookAction::Add | PortfolioBookAction::Update
                if price_ticks > 0 && quantity > 0 => {}
            PortfolioBookAction::Delete if price_ticks > 0 && quantity == 0 => {}
            _ => {
                return Err(format_error(
                    "complete-file MBP delta action has invalid price/quantity semantics",
                ));
            }
        }
        let channel = u32::try_from(required_u64(&row, "channel")?)
            .map_err(|_| format_error("complete-file MBP delta channel exceeds u32"))?;
        let event_group = required_u64(&row, "event_group")?;
        let last_in_group = required_bool(&row, "last_in_group")?;
        events.push(CompleteFileDecodedEvent {
            at,
            event_ordinal,
            kind_ordinal: 1,
            payload: PortfolioMarketEventPayload::BookDelta {
                instrument: source.instrument,
                action,
                side,
                price_ticks,
                quantity,
                channel,
                sequence: event_ordinal,
                event_group,
                last_in_group,
            },
        });
    }
    if events.len() != expected_rows {
        return Err(PortfolioError::SourceMismatch {
            detail: "complete-file MBP delta row count differs from parquet metadata".into(),
        });
    }
    Ok(events)
}

fn read_complete_file_trade_events(
    source: &ResolvedCompleteFileIncrementalSource,
    sessions: &[(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
    cutoff: Timestamp,
    planned_rows: usize,
) -> Result<Vec<CompleteFileDecodedEvent>, PortfolioError> {
    let reader = open_bounded_parquet(&source.trades, "complete-file trade", planned_rows)?;
    let expected_rows = parquet_row_count(&reader, "complete-file trade", planned_rows)?;
    if expected_rows != planned_rows {
        return Err(PortfolioError::SourceMismatch {
            detail: "complete-file trade row count changed after resource planning".into(),
        });
    }
    let rows = reader
        .get_row_iter(None)
        .map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!(
                "complete-file trade rows {}: {error}",
                source.trades.display()
            ),
        })?;
    let mut events = Vec::new();
    events
        .try_reserve_exact(expected_rows)
        .map_err(|_| resource("unable to reserve complete-file trades"))?;
    let mut previous_ordinal = 0u64;
    for (row_offset, row) in rows.enumerate() {
        let row = row.map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!("complete-file trade row {}: {error}", row_offset + 1),
        })?;
        let event_ordinal = required_u64(&row, "event_ordinal")?;
        if event_ordinal == 0 || event_ordinal <= previous_ordinal {
            return Err(PortfolioError::SourceMismatch {
                detail: "complete-file trade physical ordinals are zero, duplicated, or reordered"
                    .into(),
            });
        }
        previous_ordinal = event_ordinal;
        let at = complete_file_event_time(
            source.date,
            required_i64(&row, "time_ms")?,
            sessions,
            cutoff,
            "trade",
        )?;
        let price_ticks = required_i64(&row, "price")?;
        let quantity = required_u64(&row, "volume")?;
        let signed_side = required_i64(&row, "side")?;
        let _side = complete_file_side(signed_side, "trade")?;
        if price_ticks <= 0 || quantity == 0 {
            return Err(format_error(
                "complete-file trade price/quantity must be positive",
            ));
        }
        events.push(CompleteFileDecodedEvent {
            at,
            event_ordinal,
            kind_ordinal: 2,
            payload: PortfolioMarketEventPayload::Trade(PortfolioTradeEvent {
                instrument: source.instrument,
                price_ticks,
                quantity,
                direction: DirectionCaliber(if signed_side < 0 { 1 } else { 2 }),
            }),
        });
    }
    if events.len() != expected_rows {
        return Err(PortfolioError::SourceMismatch {
            detail: "complete-file trade row count differs from parquet metadata".into(),
        });
    }
    Ok(events)
}

fn read_complete_file_reconciliations(
    source: &ResolvedCompleteFileIncrementalSource,
    sessions: &[(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
    cutoff: Timestamp,
    planned_rows: usize,
) -> Result<Vec<CompleteFileReconciliationPoint>, PortfolioError> {
    let reader = open_bounded_parquet(
        &source.reconciliation,
        "complete-file reconciliation",
        planned_rows,
    )?;
    let expected_rows = parquet_row_count(&reader, "complete-file reconciliation", planned_rows)?;
    if expected_rows != planned_rows {
        return Err(PortfolioError::SourceMismatch {
            detail: "complete-file reconciliation row count changed after resource planning".into(),
        });
    }
    if expected_rows < 2 {
        return Err(PortfolioError::SourceMismatch {
            detail: "complete-file IncrementalL2 requires aligned initial and terminal reconciliation snapshots"
                .into(),
        });
    }
    let rows = reader
        .get_row_iter(None)
        .map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!(
                "complete-file reconciliation rows {}: {error}",
                source.reconciliation.display()
            ),
        })?;
    let mut points = Vec::new();
    points
        .try_reserve_exact(expected_rows)
        .map_err(|_| resource("unable to reserve complete-file reconciliations"))?;
    for (row_offset, row) in rows.enumerate() {
        let row = row.map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!(
                "complete-file reconciliation row {}: {error}",
                row_offset + 1
            ),
        })?;
        let at = complete_file_event_time(
            source.date,
            required_i64(&row, "time_ms")?,
            sessions,
            cutoff,
            "reconciliation",
        )?;
        let previous_close_ticks = required_i64(&row, "prev_close")?;
        let bids = normalized_depth(
            &required_i64_list_exact(&row, "bid_prices", 10)?,
            &required_i64_list_exact(&row, "bid_vols", 10)?,
            OrderSide::Buy,
        )?;
        let asks = normalized_depth(
            &required_i64_list_exact(&row, "ask_prices", 10)?,
            &required_i64_list_exact(&row, "ask_vols", 10)?,
            OrderSide::Sell,
        )?;
        if previous_close_ticks <= 0
            || bids.is_empty()
            || asks.is_empty()
            || bids.first().expect("nonempty").0 >= asks.first().expect("nonempty").0
        {
            return Err(format_error(
                "complete-file reconciliation snapshot is empty, crossed, or has invalid previous close",
            ));
        }
        points.push(CompleteFileReconciliationPoint {
            at,
            through_event_ordinal: required_u64(&row, "through_event_ordinal")?,
            depth: PortfolioDepth10 {
                instrument: source.instrument,
                bids,
                asks,
                previous_close_ticks,
            },
        });
    }
    if points.len() != expected_rows {
        return Err(PortfolioError::SourceMismatch {
            detail: "complete-file reconciliation row count differs from parquet metadata".into(),
        });
    }
    Ok(points)
}

fn open_bounded_parquet(
    path: &Path,
    label: &str,
    max_rows: usize,
) -> Result<SerializedFileReader<File>, PortfolioError> {
    let reader = SerializedFileReader::new(File::open(path).map_err(|error| {
        PortfolioError::SourceMismatch {
            detail: format!("{label} {} cannot be opened: {error}", path.display()),
        }
    })?)
    .map_err(|error| PortfolioError::UnsupportedFormat {
        found: format!("{label} parquet {}: {error}", path.display()),
    })?;
    parquet_row_count(&reader, label, max_rows)?;
    Ok(reader)
}

fn bounded_parquet_rows(
    path: &Path,
    label: &str,
    max_rows: usize,
) -> Result<usize, PortfolioError> {
    let reader = open_bounded_parquet(path, label, max_rows)?;
    parquet_row_count(&reader, label, max_rows)
}

fn parquet_row_count(
    reader: &SerializedFileReader<File>,
    label: &str,
    max_rows: usize,
) -> Result<usize, PortfolioError> {
    let rows = usize::try_from(reader.metadata().file_metadata().num_rows()).map_err(|_| {
        PortfolioError::UnsupportedFormat {
            found: format!("{label} parquet has a negative or unaddressable row count"),
        }
    })?;
    if rows > max_rows {
        return Err(resource(format!(
            "{label} parquet row count {rows} exceeds cap {max_rows}"
        )));
    }
    Ok(rows)
}

fn complete_file_event_time(
    date: TradingDate,
    time_ms: i64,
    sessions: &[(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
    cutoff: Timestamp,
    label: &str,
) -> Result<Timestamp, PortfolioError> {
    if !in_continuous_session(time_ms, sessions)? {
        return Err(PortfolioError::SourceMismatch {
            detail: format!(
                "complete-file {label} lies outside the declared continuous-session coverage"
            ),
        });
    }
    let at = local_ms_to_utc(date, time_ms)?;
    if at > cutoff {
        return Err(PortfolioError::SourceMismatch {
            detail: format!("complete-file {label} lies after the immutable research cutoff"),
        });
    }
    Ok(at)
}

fn complete_file_book_action(value: &str) -> Result<PortfolioBookAction, PortfolioError> {
    match value {
        "Clear" => Ok(PortfolioBookAction::Clear),
        "Add" => Ok(PortfolioBookAction::Add),
        "Update" => Ok(PortfolioBookAction::Update),
        "Delete" => Ok(PortfolioBookAction::Delete),
        _ => Err(format_error("unknown complete-file MBP action token")),
    }
}

fn complete_file_side(value: i64, label: &str) -> Result<OrderSide, PortfolioError> {
    match value {
        1 => Ok(OrderSide::Buy),
        -1 => Ok(OrderSide::Sell),
        _ => Err(PortfolioError::UnsupportedFormat {
            found: format!("complete-file {label} side must be exact signed 1/-1"),
        }),
    }
}

impl CompleteFileReconstructionScratch {
    fn reserved(max_book_levels: usize) -> Result<Self, PortfolioError> {
        Ok(Self {
            bids: reserved_book_levels(max_book_levels, "bid reconstruction scratch")?,
            asks: reserved_book_levels(max_book_levels, "ask reconstruction scratch")?,
        })
    }

    fn load_from(
        &mut self,
        book: &CompleteFileReconstructionBook,
        max_book_levels: usize,
    ) -> Result<(), PortfolioError> {
        if self.bids.capacity() < max_book_levels
            || self.asks.capacity() < max_book_levels
            || book
                .bids
                .len()
                .checked_add(book.asks.len())
                .is_none_or(|levels| levels > max_book_levels)
        {
            return Err(PortfolioError::Internal {
                reason: "complete-file reconstruction scratch differs from its planned capacity"
                    .into(),
            });
        }
        self.bids.clear();
        self.asks.clear();
        self.bids.extend_from_slice(&book.bids);
        self.asks.extend_from_slice(&book.asks);
        Ok(())
    }
}

impl CompleteFileReconstructionBook {
    fn from_depth(
        depth: &PortfolioDepth10,
        max_book_levels: usize,
    ) -> Result<Self, PortfolioError> {
        validate_complete_file_depth(depth)?;
        let observed_levels = depth
            .bids
            .len()
            .checked_add(depth.asks.len())
            .ok_or_else(|| resource("complete-file initial book level count overflow"))?;
        if observed_levels > max_book_levels {
            return Err(resource(
                "complete-file initial Depth10 anchor exceeds max_book_levels",
            ));
        }
        let mut bids = reserved_book_levels(max_book_levels, "bid reconstruction book")?;
        let mut asks = reserved_book_levels(max_book_levels, "ask reconstruction book")?;
        bids.extend_from_slice(&depth.bids);
        asks.extend_from_slice(&depth.asks);
        Ok(Self {
            bids,
            asks,
            previous_close_ticks: Some(depth.previous_close_ticks),
        })
    }

    fn apply_group(
        &mut self,
        deltas: &[CompleteFileLevelDelta],
        max_book_levels: usize,
        scratch: &mut CompleteFileReconstructionScratch,
    ) -> Result<(), PortfolioError> {
        if deltas.is_empty()
            || deltas
                .iter()
                .skip(1)
                .any(|delta| delta.action == PortfolioBookAction::Clear)
        {
            return Err(format_error(
                "complete-file IncrementalL2 group is empty or has a non-leading Clear",
            ));
        }
        scratch.load_from(self, max_book_levels)?;
        for (ordinal, delta) in deltas.iter().enumerate() {
            if delta.action == PortfolioBookAction::Clear {
                if ordinal != 0 || delta.price_ticks != 0 || delta.quantity != 0 {
                    return Err(format_error(
                        "complete-file Clear must be the zero-valued first group delta",
                    ));
                }
                scratch.bids.clear();
                scratch.asks.clear();
                continue;
            }
            if delta.price_ticks <= 0 {
                return Err(format_error(
                    "complete-file level delta price must be positive",
                ));
            }
            let total_levels = scratch
                .bids
                .len()
                .checked_add(scratch.asks.len())
                .ok_or_else(|| resource("complete-file reconstructed level count overflow"))?;
            match delta.side {
                OrderSide::Buy => apply_complete_file_level(
                    &mut scratch.bids,
                    delta.price_ticks,
                    true,
                    delta.action,
                    delta.quantity,
                    total_levels,
                    max_book_levels,
                )?,
                OrderSide::Sell => apply_complete_file_level(
                    &mut scratch.asks,
                    delta.price_ticks,
                    false,
                    delta.action,
                    delta.quantity,
                    total_levels,
                    max_book_levels,
                )?,
            }
        }
        if let (Some((best_bid, _)), Some((best_ask, _))) =
            (scratch.bids.first(), scratch.asks.first())
            && best_bid >= best_ask
        {
            return Err(format_error(
                "complete-file IncrementalL2 group produces a locked or crossed book",
            ));
        }
        std::mem::swap(&mut self.bids, &mut scratch.bids);
        std::mem::swap(&mut self.asks, &mut scratch.asks);
        Ok(())
    }

    fn reconcile(&self, depth: &PortfolioDepth10) -> Result<(), PortfolioError> {
        validate_complete_file_depth(depth)?;
        self.reconcile_levels(&depth.bids, &depth.asks, false)?;
        if self.previous_close_ticks != Some(depth.previous_close_ticks) {
            return Err(PortfolioError::SourceMismatch {
                detail: "complete-file IncrementalL2 reconstruction differs from its independent Depth10 boundary"
                    .into(),
            });
        }
        Ok(())
    }

    fn reconcile_levels(
        &self,
        bids: &[(i64, u64)],
        asks: &[(i64, u64)],
        exact_depth: bool,
    ) -> Result<(), PortfolioError> {
        let bids_match = if exact_depth {
            self.bids.as_slice() == bids
        } else {
            self.bids.iter().take(10).eq(bids.iter())
        };
        let asks_match = if exact_depth {
            self.asks.as_slice() == asks
        } else {
            self.asks.iter().take(10).eq(asks.iter())
        };
        if !bids_match || !asks_match {
            return Err(PortfolioError::SourceMismatch {
                detail: "complete-file IncrementalL2 reconstruction differs from its independent boundary"
                    .into(),
            });
        }
        Ok(())
    }
}

fn validate_complete_file_physical_ordinal(
    actual: u64,
    expected: u64,
    label: &str,
) -> Result<(), PortfolioError> {
    if actual != expected {
        return Err(PortfolioError::SourceMismatch {
            detail: format!(
                "complete-file {label} event ordinal {actual} differs from contiguous physical ordinal {expected}"
            ),
        });
    }
    Ok(())
}

fn validate_complete_file_time_order(reversed: bool, label: &str) -> Result<(), PortfolioError> {
    if reversed {
        return Err(PortfolioError::SourceMismatch {
            detail: format!(
                "complete-file {label} event time reverses relative to physical ordinal"
            ),
        });
    }
    Ok(())
}

fn validate_complete_file_depth(depth: &PortfolioDepth10) -> Result<(), PortfolioError> {
    if depth.previous_close_ticks <= 0
        || depth.bids.is_empty()
        || depth.asks.is_empty()
        || depth.bids.len() > 10
        || depth.asks.len() > 10
        || depth
            .bids
            .iter()
            .chain(&depth.asks)
            .any(|(price, quantity)| *price <= 0 || *quantity == 0)
        || !depth.bids.windows(2).all(|pair| pair[0].0 > pair[1].0)
        || !depth.asks.windows(2).all(|pair| pair[0].0 < pair[1].0)
        || depth.bids.first().expect("nonempty").0 >= depth.asks.first().expect("nonempty").0
    {
        return Err(format_error(
            "complete-file initial Depth10 anchor is malformed or crossed",
        ));
    }
    Ok(())
}

fn reserved_book_levels(
    max_book_levels: usize,
    label: &str,
) -> Result<Vec<(i64, u64)>, PortfolioError> {
    let mut levels = Vec::new();
    levels
        .try_reserve_exact(max_book_levels)
        .map_err(|_| resource(format!("unable to reserve {label}")))?;
    Ok(levels)
}

fn apply_complete_file_level(
    levels: &mut Vec<(i64, u64)>,
    price_ticks: i64,
    descending: bool,
    action: PortfolioBookAction,
    quantity: u64,
    total_levels: usize,
    max_book_levels: usize,
) -> Result<(), PortfolioError> {
    if levels.capacity() < max_book_levels {
        return Err(PortfolioError::Internal {
            reason: "complete-file reconstruction book lost its planned capacity".into(),
        });
    }
    let position = levels.binary_search_by(|(price, _)| {
        let ordering = price.cmp(&price_ticks);
        if descending {
            ordering.reverse()
        } else {
            ordering
        }
    });
    match (action, position) {
        (PortfolioBookAction::Add, Err(index))
            if quantity > 0 && total_levels < max_book_levels =>
        {
            levels.insert(index, (price_ticks, quantity));
        }
        (PortfolioBookAction::Update, Ok(index)) if quantity > 0 => {
            levels[index].1 = quantity;
        }
        (PortfolioBookAction::Delete, Ok(index)) if quantity == 0 => {
            levels.remove(index);
        }
        (PortfolioBookAction::Add, Err(_)) if total_levels >= max_book_levels => {
            return Err(resource(
                "complete-file IncrementalL2 Add exceeds max_book_levels",
            ));
        }
        (PortfolioBookAction::Add, _) => {
            return Err(format_error(
                "complete-file Add targets an existing level or zero quantity",
            ));
        }
        (PortfolioBookAction::Update, _) => {
            return Err(format_error(
                "complete-file Update targets an absent level or zero quantity",
            ));
        }
        (PortfolioBookAction::Delete, _) => {
            return Err(format_error(
                "complete-file Delete targets an absent level or nonzero quantity",
            ));
        }
        (PortfolioBookAction::Clear, _) => {
            return Err(PortfolioError::Internal {
                reason: "complete-file Clear reached a level operation".into(),
            });
        }
    }
    Ok(())
}

fn resolve_complete_file_incremental_sources(
    root: &Path,
    dates: &[TradingDate],
    symbols: &[(InstrumentId, String)],
) -> Result<Vec<ResolvedCompleteFileIncrementalSource>, PortfolioError> {
    let mut admitted = Vec::new();
    admitted
        .try_reserve_exact(
            dates
                .len()
                .checked_mul(symbols.len())
                .ok_or_else(|| resource("complete-file IncrementalL2 source count overflow"))?,
        )
        .map_err(|_| resource("unable to reserve complete-file IncrementalL2 sources"))?;
    for date in dates {
        let date_text = trading_date_text(*date)?;
        for (instrument, symbol) in symbols {
            let venue = symbol_venue(symbol)?;
            let manifest =
                source_file_path(root, &date_text, symbol, COMPLETE_FILE_INCREMENTAL_MANIFEST)?;
            let deltas = source_file_path(root, &date_text, symbol, COMPLETE_FILE_DELTA_PRODUCT)?;
            let trades = source_file_path(root, &date_text, symbol, COMPLETE_FILE_TRADE_PRODUCT)?;
            let reconciliation = source_file_path(
                root,
                &date_text,
                symbol,
                COMPLETE_FILE_RECONCILIATION_PRODUCT,
            )?;
            let raw_orders = source_file_path(root, &date_text, symbol, "orders.parquet")?;
            let raw_snapshots = source_file_path(root, &date_text, symbol, "snapshots.parquet")?;
            let has_raw_orders = no_follow_regular_file(&raw_orders);
            let has_raw_snapshots = no_follow_regular_file(&raw_snapshots);
            let missing = [
                (!no_follow_regular_file(&manifest)).then_some(COMPLETE_FILE_INCREMENTAL_MANIFEST),
                (!no_follow_regular_file(&deltas)).then_some(COMPLETE_FILE_DELTA_PRODUCT),
                (!no_follow_regular_file(&trades)).then_some(COMPLETE_FILE_TRADE_PRODUCT),
                (!no_follow_regular_file(&reconciliation))
                    .then_some(COMPLETE_FILE_RECONCILIATION_PRODUCT),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
            if !missing.is_empty() {
                let epoch = if venue == "SSE" && !has_raw_orders && has_raw_snapshots {
                    "this local SSE epoch is snapshot-only"
                } else if has_raw_orders && has_raw_snapshots {
                    "the local corpus contains raw orders and snapshots"
                } else {
                    "the local corpus has no complete incremental authority"
                };
                return Err(PortfolioError::UnsupportedCapability {
                    detail: format!(
                        "IncrementalL2 admission failed for {date_text}/{symbol}: {epoch}; missing {}. orders.parquet is order-flow, not normalized MBP: it has no source-authoritative cross-stream total ordinal, Clear/Add/Update/Delete delta contract, or snapshot through-event ordinal, so it cannot be relabeled IncrementalL2",
                        missing.join(", ")
                    ),
                });
            }
            validate_regular_file(&manifest, "IncrementalL2 authority manifest")?;
            validate_regular_file(&deltas, "IncrementalL2 delta product")?;
            validate_regular_file(&trades, "IncrementalL2 trade product")?;
            validate_regular_file(&reconciliation, "IncrementalL2 reconciliation product")?;
            let authority = read_complete_file_incremental_authority(&manifest)?;
            validate_complete_file_incremental_authority(
                &authority,
                venue,
                symbol,
                &date_text,
                &deltas,
                &trades,
                &reconciliation,
            )?;
            require_parquet_columns(
                &deltas,
                &[
                    "event_ordinal",
                    "time_ms",
                    "action",
                    "side",
                    "price_ticks",
                    "quantity",
                    "channel",
                    "event_group",
                    "last_in_group",
                ],
                "complete-file MBP delta",
            )?;
            require_parquet_columns(
                &trades,
                &["event_ordinal", "time_ms", "price", "volume", "side"],
                "complete-file trade",
            )?;
            require_parquet_columns(
                &reconciliation,
                &[
                    "time_ms",
                    "through_event_ordinal",
                    "prev_close",
                    "bid_prices",
                    "bid_vols",
                    "ask_prices",
                    "ask_vols",
                ],
                "independent IncrementalL2 reconciliation",
            )?;
            admitted.push(ResolvedCompleteFileIncrementalSource {
                date: *date,
                instrument: *instrument,
                symbol: (*symbol).to_string(),
                venue: venue.to_string(),
                manifest,
                deltas,
                trades,
                reconciliation,
                ordering_contract_fingerprint: authority.ordering_contract_fingerprint,
                reconciliation_contract_fingerprint: authority.reconciliation_contract_fingerprint,
            });
        }
    }
    Ok(admitted)
}

fn symbol_venue(symbol: &str) -> Result<&'static str, PortfolioError> {
    if symbol.ends_with(".SH") {
        Ok("SSE")
    } else if symbol.ends_with(".SZ") {
        Ok("SZSE")
    } else {
        Err(PortfolioError::UnsupportedCapability {
            detail: format!(
                "IncrementalL2 source {symbol:?} is not a CN SSE/SZSE symbol; foreign corpora cannot be relabeled CN"
            ),
        })
    }
}

fn no_follow_regular_file(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .ok()
        .is_some_and(|metadata| metadata.is_file() && !metadata.file_type().is_symlink())
}

fn read_complete_file_incremental_authority(
    path: &Path,
) -> Result<CompleteFileIncrementalAuthority, PortfolioError> {
    let metadata = std::fs::metadata(path).map_err(|error| PortfolioError::SourceMismatch {
        detail: format!(
            "IncrementalL2 authority manifest {} cannot be inspected: {error}",
            path.display()
        ),
    })?;
    if metadata.len() == 0 || metadata.len() > MAX_INCREMENTAL_MANIFEST_BYTES {
        return Err(format_error(format!(
            "IncrementalL2 authority manifest size {} is outside 1..={MAX_INCREMENTAL_MANIFEST_BYTES}",
            metadata.len()
        )));
    }
    let bytes = std::fs::read(path).map_err(|error| PortfolioError::SourceMismatch {
        detail: format!(
            "IncrementalL2 authority manifest {} cannot be read: {error}",
            path.display()
        ),
    })?;
    serde_json::from_slice(&bytes).map_err(|error| PortfolioError::UnsupportedFormat {
        found: format!(
            "IncrementalL2 authority manifest {}: {error}",
            path.display()
        ),
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_complete_file_incremental_authority(
    authority: &CompleteFileIncrementalAuthority,
    venue: &str,
    symbol: &str,
    date_text: &str,
    deltas: &Path,
    trades: &Path,
    reconciliation: &Path,
) -> Result<(), PortfolioError> {
    if authority.format != "alfars-complete-file-mbp-v1"
        || authority.market != "CN"
        || authority.venue != venue
        || authority.symbol != symbol
        || authority.trading_date != date_text
        || authority.ordering != "physical-row-ordinal"
        || authority.authority_uri.is_empty()
        || !sha256_text(&authority.authority_sha256)
        || !sha256_text(&authority.ordering_contract_fingerprint)
        || !sha256_text(&authority.reconciliation_contract_fingerprint)
    {
        return Err(PortfolioError::SourceMismatch {
            detail: format!(
                "IncrementalL2 authority does not exact-bind CN/{venue}/{symbol}/{date_text}, its external authority, physical-row ordering, and independent reconciliation contract"
            ),
        });
    }
    for (label, path, expected) in [
        ("delta", deltas, authority.delta_sha256.as_str()),
        ("trade", trades, authority.trade_sha256.as_str()),
        (
            "reconciliation",
            reconciliation,
            authority.reconciliation_sha256.as_str(),
        ),
    ] {
        let actual = sha256_file(path)?;
        validate_source_product_sha256(
            actual.as_str(),
            expected,
            format!("IncrementalL2 {label}").as_str(),
        )?;
    }
    Ok(())
}

fn validate_source_product_sha256(
    actual: &str,
    expected: &str,
    label: &str,
) -> Result<(), PortfolioError> {
    if !sha256_text(actual) || !sha256_text(expected) || actual != expected {
        return Err(PortfolioError::SourceMismatch {
            detail: format!("{label} product differs from its authority-manifest hash"),
        });
    }
    Ok(())
}

fn sha256_text(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn require_parquet_columns(
    path: &Path,
    required: &[&str],
    label: &str,
) -> Result<(), PortfolioError> {
    let reader = SerializedFileReader::new(File::open(path).map_err(|error| {
        PortfolioError::SourceMismatch {
            detail: format!("{label} {} cannot be opened: {error}", path.display()),
        }
    })?)
    .map_err(|error| PortfolioError::UnsupportedFormat {
        found: format!("{label} parquet {}: {error}", path.display()),
    })?;
    let columns = reader
        .metadata()
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .map(|column| column.name().to_string())
        .collect::<BTreeSet<_>>();
    let missing = required
        .iter()
        .filter(|name| !columns.contains(**name))
        .copied()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(PortfolioError::UnsupportedFormat {
            found: format!(
                "{label} {} lacks required columns {}",
                path.display(),
                missing.join(", ")
            ),
        });
    }
    Ok(())
}

fn checked_directory(path: &Path, label: &str) -> Result<PathBuf, PortfolioError> {
    let metadata =
        std::fs::symlink_metadata(path).map_err(|error| PortfolioError::SourceMismatch {
            detail: format!("{label} {} cannot be opened: {error}", path.display()),
        })?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(PortfolioError::SourceMismatch {
            detail: format!("{label} {} is not a regular directory", path.display()),
        });
    }
    fallible_path_copy(path, label)
}

fn validate_regular_file(path: &Path, label: &str) -> Result<(), PortfolioError> {
    let metadata =
        std::fs::symlink_metadata(path).map_err(|error| PortfolioError::SourceMismatch {
            detail: format!("{label} {} cannot be opened: {error}", path.display()),
        })?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(PortfolioError::SourceMismatch {
            detail: format!("{label} {} is not a regular file", path.display()),
        });
    }
    Ok(())
}

fn fallible_path_copy(path: &Path, label: &str) -> Result<PathBuf, PortfolioError> {
    let capacity = path.as_os_str().as_encoded_bytes().len();
    let mut owned = PathBuf::new();
    owned
        .try_reserve_exact(capacity)
        .map_err(|_| resource(format!("unable to reserve {label} path")))?;
    owned.push(path);
    Ok(owned)
}

fn valid_source_symbol(symbol: &str) -> bool {
    !symbol.is_empty()
        && symbol.len() <= 32
        && symbol
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
}

fn trading_date_text(date: TradingDate) -> Result<String, PortfolioError> {
    let value = date.date().as_naive();
    let year = u32::try_from(value.year())
        .ok()
        .filter(|year| *year <= 9_999)
        .ok_or_else(|| format_error("Portfolio trading date year is outside YYYYMMDD"))?;
    let mut output = String::new();
    output
        .try_reserve_exact(8)
        .map_err(|_| resource("unable to reserve Portfolio YYYYMMDD date"))?;
    for (value, divisor) in [
        (year, 1_000),
        (year, 100),
        (year, 10),
        (year, 1),
        (value.month(), 10),
        (value.month(), 1),
        (value.day(), 10),
        (value.day(), 1),
    ] {
        let digit = (value / divisor) % 10;
        output.push(char::from_digit(digit, 10).expect("decimal digit"));
    }
    Ok(output)
}

fn source_product_path_capacity(
    date_text: &str,
    symbol: &str,
    product_name: &str,
) -> Result<usize, PortfolioError> {
    const MAX_PRODUCT_NAME_BYTES: usize = 64;
    if date_text.len() != 8
        || !date_text.bytes().all(|byte| byte.is_ascii_digit())
        || !valid_cn_equity_source_symbol(symbol)
        || product_name.is_empty()
        || product_name.len() > MAX_PRODUCT_NAME_BYTES
        || !valid_source_symbol(product_name)
    {
        return Err(format_error(
            "Portfolio source-product path components are malformed or unbounded",
        ));
    }
    date_text
        .len()
        .checked_add(1)
        .and_then(|length| length.checked_add(symbol.len()))
        .and_then(|length| length.checked_add(1))
        .and_then(|length| length.checked_add(product_name.len()))
        .ok_or_else(|| resource("Portfolio source-product path length overflow"))
}

fn source_product_path(
    date_text: &str,
    symbol: &str,
    product_name: &str,
) -> Result<String, PortfolioError> {
    let capacity = source_product_path_capacity(date_text, symbol, product_name)?;
    let mut path = String::new();
    path.try_reserve_exact(capacity)
        .map_err(|_| resource("unable to reserve Portfolio source-product path"))?;
    path.push_str(date_text);
    path.push('/');
    path.push_str(symbol);
    path.push('/');
    path.push_str(product_name);
    Ok(path)
}

fn checked_snapshot_product_path(
    root: &Path,
    date_text: &str,
    symbol: &str,
    product_name: &str,
    label: &str,
) -> Result<PathBuf, PortfolioError> {
    let path = source_file_path(root, date_text, symbol, product_name)?;
    validate_regular_file(&path, label)?;
    Ok(path)
}

fn source_file_path_capacity(
    root: &Path,
    date_text: &str,
    symbol: &str,
    product_name: &str,
) -> Result<usize, PortfolioError> {
    source_product_path_capacity(date_text, symbol, product_name)?;
    root.as_os_str()
        .as_encoded_bytes()
        .len()
        .checked_add(date_text.len())
        .and_then(|length| length.checked_add(symbol.len()))
        .and_then(|length| length.checked_add(product_name.len()))
        .and_then(|length| length.checked_add(3))
        .ok_or_else(|| resource("Portfolio source file path length overflow"))
}

fn planned_source_roster_nested_bytes(
    date_text: &str,
    symbol: &str,
    product_names: &[&str],
) -> Result<usize, PortfolioError> {
    product_names.iter().try_fold(0usize, |live, product_name| {
        let nested = source_product_path_capacity(date_text, symbol, product_name)?
            .checked_add(64)
            .ok_or_else(|| resource("source-product nested String bytes overflow"))?;
        checked_source_live_add("source-product nested String carriers", live, nested)
    })
}

fn planned_snapshot_source_addition_bytes(
    root: &Path,
    date_text: &str,
    symbol: &str,
) -> Result<usize, PortfolioError> {
    let products = ["snapshots.parquet", "trades.parquet"];
    let paths = products.iter().try_fold(0usize, |live, product_name| {
        let path = source_file_path_capacity(root, date_text, symbol, product_name)?
            .checked_add(std::mem::size_of::<PathBuf>())
            .ok_or_else(|| resource("source PathBuf carrier bytes overflow"))?;
        checked_source_live_add("snapshot source PathBuf carriers", live, path)
    })?;
    checked_source_live_add(
        "snapshot source additions",
        checked_source_live_add(
            "snapshot source additions",
            paths,
            planned_source_roster_nested_bytes(date_text, symbol, &products)?,
        )?,
        std::mem::size_of::<(String, String)>(),
    )
}

fn source_file_path(
    root: &Path,
    date_text: &str,
    symbol: &str,
    product_name: &str,
) -> Result<PathBuf, PortfolioError> {
    let capacity = source_file_path_capacity(root, date_text, symbol, product_name)?;
    let mut path = PathBuf::new();
    path.try_reserve_exact(capacity)
        .map_err(|_| resource("unable to reserve Portfolio source file path"))?;
    path.push(root);
    path.push(date_text);
    path.push(symbol);
    path.push(product_name);
    Ok(path)
}

fn fallible_string_copy(value: &str, label: &str) -> Result<String, PortfolioError> {
    let mut owned = String::new();
    owned
        .try_reserve_exact(value.len())
        .map_err(|_| resource(format!("unable to reserve {label}")))?;
    owned.push_str(value);
    Ok(owned)
}

fn resolved_venue(symbols: &[(InstrumentId, String)]) -> Result<String, PortfolioError> {
    let mut venues = symbols
        .iter()
        .map(|(_, symbol)| {
            if symbol.ends_with(".SH") {
                Ok("SSE")
            } else if symbol.ends_with(".SZ") {
                Ok("SZSE")
            } else {
                Err(PortfolioError::UnsupportedCapability {
                    detail: format!("symbol {symbol:?} has no supported CN venue suffix"),
                })
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    venues.sort_unstable();
    venues.dedup();
    Ok(venues.join("+"))
}

fn valid_cn_equity_source_symbol(symbol: &str) -> bool {
    let bytes = symbol.as_bytes();
    bytes.len() == 9
        && bytes[..6].iter().all(u8::is_ascii_digit)
        && bytes[6] == b'.'
        && bytes[7] == b'S'
        && matches!(bytes[8], b'H' | b'Z')
        && valid_source_symbol(symbol)
}

fn sha256_file(path: &Path) -> Result<String, PortfolioError> {
    let mut file = File::open(path).map_err(|error| PortfolioError::SourceMismatch {
        detail: format!(
            "source product {} cannot be opened: {error}",
            path.display()
        ),
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| PortfolioError::SourceMismatch {
                detail: format!("source product {} cannot be read: {error}", path.display()),
            })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    sha256_hex(&hasher.finalize())
}

fn sha256_hex(digest: &[u8]) -> Result<String, PortfolioError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let capacity = digest
        .len()
        .checked_mul(2)
        .ok_or_else(|| resource("SHA-256 hex length overflow"))?;
    let mut output = String::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|_| resource("unable to reserve SHA-256 hex digest"))?;
    for byte in digest {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    Ok(output)
}

#[cfg(test)]
pub fn test_source_sha256(path: &Path) -> Result<String, PortfolioError> {
    sha256_file(path)
}

const CN_OPEN_AUCTION_BOUNDARY_MS: i64 = 9 * 60 * 60 * 1_000 + 25 * 60 * 1_000;
const CN_CLOSE_AUCTION_START_MS: u32 = (14 * 60 * 60 + 57 * 60) * 1_000;
const CN_CLOSE_AUCTION_BOUNDARY_MS: i64 = 15 * 60 * 60 * 1_000;

fn snapshot_continuous_sessions<'a>(
    symbol: &str,
    date: TradingDate,
    include_close_auction: bool,
    declared: &'a [(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
) -> Result<
    &'a [(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
    PortfolioError,
> {
    if !include_close_auction {
        return Ok(declared);
    }
    let observed_profile_date =
        alfars_core::temporal::Date::from_civil(2025, 12, 31).expect("valid observed profile date");
    if !symbol.ends_with(".SZ") || date.date() != observed_profile_date {
        return Err(PortfolioError::UnsupportedCapability {
            detail: format!(
                "observed closing-auction replay has no registered date-effective phase profile for {symbol} on {}",
                date.date().as_naive()
            ),
        });
    }
    if !declared
        .iter()
        .any(|(_, end)| end.0 == CN_CLOSE_AUCTION_START_MS)
        || declared.iter().any(|(start, end)| {
            start.0 < CN_CLOSE_AUCTION_START_MS && end.0 > CN_CLOSE_AUCTION_START_MS
        })
    {
        return Err(PortfolioError::UnsupportedCapability {
            detail: "SZSE snapshot replay requires an exact half-open continuous-session boundary at 14:57 before the closing call auction"
                .into(),
        });
    }
    Ok(declared)
}

fn read_observed_auction_event(
    path: &Path,
    date: TradingDate,
    instrument: InstrumentId,
    cutoff: Timestamp,
    max_events: usize,
    output: &mut Vec<PendingMarketEvent>,
    phase: AuctionPhase,
) -> Result<(), PortfolioError> {
    let (boundary_ms, label, missing_detail) = match phase {
        AuctionPhase::OpenAuction => (
            CN_OPEN_AUCTION_BOUNDARY_MS,
            "opening-auction",
            "snapshot product has no exact 09:25 observed opening-auction boundary",
        ),
        AuctionPhase::CloseAuction => (
            CN_CLOSE_AUCTION_BOUNDARY_MS,
            "closing-auction",
            "snapshot product has no exact 15:00 observed closing-auction boundary",
        ),
        AuctionPhase::ReopenAuction | AuctionPhase::AfterHours => {
            return Err(PortfolioError::UnsupportedCapability {
                detail: "the snapshot adapter has no observed ReopenAuction/AfterHours authority"
                    .into(),
            });
        }
    };
    let reader = SerializedFileReader::new(File::open(path).map_err(|error| {
        PortfolioError::SourceMismatch {
            detail: format!(
                "{label} snapshot product {} cannot be opened: {error}",
                path.display()
            ),
        }
    })?)
    .map_err(|error| PortfolioError::UnsupportedFormat {
        found: format!("{label} snapshot parquet {}: {error}", path.display()),
    })?;
    let rows = reader
        .get_row_iter(None)
        .map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!("{label} snapshot parquet rows {}: {error}", path.display()),
        })?;
    let mut observed = None;
    for (row_offset, row) in rows.enumerate() {
        let row = row.map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!("{label} snapshot row {}: {error}", row_offset + 1),
        })?;
        if required_i64(&row, "time_ms")? != boundary_ms {
            continue;
        }
        if observed.is_some() {
            return Err(PortfolioError::OwnerConflict {
                detail: format!("{label} snapshot product has duplicate exact boundaries"),
            });
        }
        let at = local_ms_to_utc(date, boundary_ms)?;
        if at > cutoff {
            return Err(PortfolioError::UnsupportedCapability {
                detail: format!("{label} boundary lies after the research cutoff"),
            });
        }
        let price_ticks = required_i64(&row, "price")?;
        let matched_quantity = required_u64(&row, "volume")?;
        let amount_cny = required_f64(&row, "amount")?;
        let open_ticks = required_i64(&row, "open")?;
        let high_ticks = required_i64(&row, "high")?;
        let low_ticks = required_i64(&row, "low")?;
        let previous_close_ticks = required_i64(&row, "prev_close")?;
        let valid_price_evidence = match phase {
            AuctionPhase::OpenAuction => {
                open_ticks == price_ticks && high_ticks == price_ticks && low_ticks == price_ticks
            }
            AuctionPhase::CloseAuction => {
                low_ticks > 0
                    && low_ticks <= price_ticks
                    && price_ticks <= high_ticks
                    && low_ticks <= open_ticks
                    && open_ticks <= high_ticks
            }
            AuctionPhase::ReopenAuction | AuctionPhase::AfterHours => unreachable!(),
        };
        if price_ticks <= 0
            || matched_quantity == 0
            || !amount_cny.is_finite()
            || amount_cny <= 0.0
            || !valid_price_evidence
            || previous_close_ticks <= 0
            || !observed_auction_amount_matches(price_ticks, matched_quantity, amount_cny)
        {
            return Err(format_error(format!(
                "{label} boundary lacks exact positive price/quantity/whole-CNY amount/open/high/low/previous-close evidence"
            )));
        }
        observed = Some(PendingMarketEvent {
            at,
            instrument,
            ordering_major: 0,
            ordering_minor: u64::try_from(row_offset + 1)
                .map_err(|_| resource("opening-auction physical row ordinal overflow"))?,
            payload: PortfolioMarketEventPayload::ObservedAuction {
                instrument,
                phase,
                price_ticks,
                matched_quantity,
                amount_cny_bits: amount_cny.to_bits(),
            },
        });
    }
    let observed = observed.ok_or_else(|| PortfolioError::UnsupportedCapability {
        detail: missing_detail.into(),
    })?;
    push_pending(output, max_events, observed)
}

fn observed_auction_amount_matches(
    price_ticks: i64,
    matched_quantity: u64,
    amount_cny: f64,
) -> bool {
    if price_ticks <= 0 || matched_quantity == 0 || !amount_cny.is_finite() || amount_cny <= 0.0 {
        return false;
    }
    let Some(numerator) = (price_ticks as u128).checked_mul(matched_quantity as u128) else {
        return false;
    };
    let exact_amount = numerator as f64 / 10_000.0;
    if amount_cny.to_bits() == exact_amount.to_bits() {
        return true;
    }

    // This vendor snapshot product also publishes whole-CNY truncation.  The
    // alternative is exact floor semantics, not a generic numeric tolerance.
    let whole_cny = numerator / 10_000;
    whole_cny <= (1_u128 << f64::MANTISSA_DIGITS)
        && amount_cny.fract() == 0.0
        && amount_cny == whole_cny as f64
}

fn read_observed_open_auction_event(
    path: &Path,
    date: TradingDate,
    instrument: InstrumentId,
    cutoff: Timestamp,
    max_events: usize,
    output: &mut Vec<PendingMarketEvent>,
) -> Result<(), PortfolioError> {
    read_observed_auction_event(
        path,
        date,
        instrument,
        cutoff,
        max_events,
        output,
        AuctionPhase::OpenAuction,
    )
}

fn read_observed_close_auction_event(
    path: &Path,
    date: TradingDate,
    instrument: InstrumentId,
    cutoff: Timestamp,
    max_events: usize,
    output: &mut Vec<PendingMarketEvent>,
) -> Result<(), PortfolioError> {
    read_observed_auction_event(
        path,
        date,
        instrument,
        cutoff,
        max_events,
        output,
        AuctionPhase::CloseAuction,
    )
}

#[cfg(test)]
pub fn test_observed_open_auction_event(
    path: &Path,
    date: TradingDate,
    instrument: InstrumentId,
    cutoff: Timestamp,
) -> Result<PortfolioMarketEvent, PortfolioError> {
    let mut pending = Vec::new();
    read_observed_open_auction_event(path, date, instrument, cutoff, 1, &mut pending)?;
    let observed = pending.pop().ok_or_else(|| PortfolioError::Internal {
        reason: "opening-auction test adapter returned no event".into(),
    })?;
    Ok(PortfolioMarketEvent {
        at: observed.at,
        source_ordinal: 1,
        payload: observed.payload,
    })
}

#[cfg(test)]
pub fn test_observed_close_auction_event(
    path: &Path,
    date: TradingDate,
    instrument: InstrumentId,
    cutoff: Timestamp,
) -> Result<PortfolioMarketEvent, PortfolioError> {
    let mut pending = Vec::new();
    read_observed_close_auction_event(path, date, instrument, cutoff, 1, &mut pending)?;
    let observed = pending.pop().ok_or_else(|| PortfolioError::Internal {
        reason: "closing-auction test adapter returned no event".into(),
    })?;
    Ok(PortfolioMarketEvent {
        at: observed.at,
        source_ordinal: 1,
        payload: observed.payload,
    })
}

fn read_snapshot_events(
    path: &Path,
    date: TradingDate,
    instrument: InstrumentId,
    sessions: &[(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
    cutoff: Timestamp,
    max_events: usize,
    output: &mut Vec<PendingMarketEvent>,
) -> Result<(), PortfolioError> {
    let reader = SerializedFileReader::new(File::open(path).map_err(|error| {
        PortfolioError::SourceMismatch {
            detail: format!(
                "snapshot product {} cannot be opened: {error}",
                path.display()
            ),
        }
    })?)
    .map_err(|error| PortfolioError::UnsupportedFormat {
        found: format!("snapshot parquet {}: {error}", path.display()),
    })?;
    let rows = reader
        .get_row_iter(None)
        .map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!("snapshot parquet rows {}: {error}", path.display()),
        })?;
    for (row_offset, row) in rows.enumerate() {
        let row = row.map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!("snapshot row {}: {error}", row_offset + 1),
        })?;
        let time_ms = required_i64(&row, "time_ms")?;
        if !in_continuous_session(time_ms, sessions)? {
            continue;
        }
        let at = local_ms_to_utc(date, time_ms)?;
        if at > cutoff {
            continue;
        }
        let previous_close_ticks = required_i64(&row, "prev_close")?;
        if previous_close_ticks <= 0 {
            return Err(format_error("snapshot previous close must be positive"));
        }
        let bid_prices = required_i64_list_exact(&row, "bid_prices", 10)?;
        let bid_volumes = required_i64_list_exact(&row, "bid_vols", 10)?;
        let ask_prices = required_i64_list_exact(&row, "ask_prices", 10)?;
        let ask_volumes = required_i64_list_exact(&row, "ask_vols", 10)?;
        let bids = normalized_depth(&bid_prices, &bid_volumes, OrderSide::Buy)?;
        let asks = normalized_depth(&ask_prices, &ask_volumes, OrderSide::Sell)?;
        if bids.is_empty()
            || asks.is_empty()
            || bids.first().expect("nonempty").0 >= asks.first().expect("nonempty").0
        {
            return Err(format_error("snapshot book is empty, locked, or crossed"));
        }
        push_pending(
            output,
            max_events,
            PendingMarketEvent {
                at,
                instrument,
                ordering_major: 0,
                ordering_minor: u64::try_from(row_offset + 1)
                    .map_err(|_| resource("snapshot physical row ordinal overflow"))?,
                payload: PortfolioMarketEventPayload::DepthSnapshot(PortfolioDepth10 {
                    instrument,
                    bids,
                    asks,
                    previous_close_ticks,
                }),
            },
        )?;
    }
    Ok(())
}

fn read_trade_events(
    path: &Path,
    date: TradingDate,
    instrument: InstrumentId,
    sessions: &[(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
    cutoff: Timestamp,
    max_events: usize,
    output: &mut Vec<PendingMarketEvent>,
) -> Result<(), PortfolioError> {
    let reader = SerializedFileReader::new(File::open(path).map_err(|error| {
        PortfolioError::SourceMismatch {
            detail: format!("trade product {} cannot be opened: {error}", path.display()),
        }
    })?)
    .map_err(|error| PortfolioError::UnsupportedFormat {
        found: format!("trade parquet {}: {error}", path.display()),
    })?;
    let rows = reader
        .get_row_iter(None)
        .map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!("trade parquet rows {}: {error}", path.display()),
        })?;
    for (row_offset, row) in rows.enumerate() {
        let row = row.map_err(|error| PortfolioError::UnsupportedFormat {
            found: format!("trade row {}: {error}", row_offset + 1),
        })?;
        let time_ms = required_i64(&row, "time_ms")?;
        if !in_continuous_session(time_ms, sessions)? {
            continue;
        }
        let at = local_ms_to_utc(date, time_ms)?;
        if at > cutoff {
            continue;
        }
        let price_ticks = required_i64(&row, "price")?;
        let quantity = required_i64(&row, "volume")?;
        let side = required_i64(&row, "side")?;
        if price_ticks <= 0 || quantity <= 0 || !matches!(side, -1 | 1) {
            return Err(format_error(
                "trade requires positive price/quantity and an exact signed side",
            ));
        }
        push_pending(
            output,
            max_events,
            PendingMarketEvent {
                at,
                instrument,
                ordering_major: 1,
                ordering_minor: u64::try_from(row_offset + 1)
                    .map_err(|_| resource("trade physical row ordinal overflow"))?,
                payload: PortfolioMarketEventPayload::Trade(PortfolioTradeEvent {
                    instrument,
                    price_ticks,
                    quantity: u64::try_from(quantity)
                        .map_err(|_| format_error("trade quantity exceeds u64"))?,
                    // Adapter contract: 1 = seller-initiated, 2 = buyer-initiated.
                    direction: DirectionCaliber(if side < 0 { 1 } else { 2 }),
                }),
            },
        )?;
    }
    Ok(())
}

fn push_pending(
    output: &mut Vec<PendingMarketEvent>,
    max_events: usize,
    event: PendingMarketEvent,
) -> Result<(), PortfolioError> {
    if output.len() >= max_events {
        return Err(resource("Portfolio market event count exceeds its cap"));
    }
    output
        .try_reserve(1)
        .map_err(|_| resource("unable to reserve a Portfolio market event"))?;
    output.push(event);
    Ok(())
}

fn stream_sorted_pending(
    mut pending: Vec<PendingMarketEvent>,
    chunk_writer: &mut PortfolioChunkWriter<'_>,
    label: &str,
) -> Result<(), PortfolioError> {
    if pending.is_empty() || pending.len() > chunk_writer.request.max_market_events() {
        return Err(resource(format!(
            "{label} is empty or exceeds its market-event cap"
        )));
    }
    pending.sort_unstable_by_key(|event| event.ordering_key());
    if pending
        .windows(2)
        .any(|pair| pair[0].ordering_key() == pair[1].ordering_key())
    {
        return Err(PortfolioError::OwnerConflict {
            detail: format!("{label} contains duplicate physical event identities"),
        });
    }
    let backing_capacity = pending.capacity();
    let mut pending = pending.into_iter();
    chunk_writer.observe_source_batch(backing_capacity, pending.as_slice())?;
    while let Some(event) = pending.next() {
        chunk_writer.set_source_batch_remaining(backing_capacity, pending.as_slice())?;
        chunk_writer.push(event)?;
    }
    chunk_writer.finish_source_batch()
}

fn in_continuous_session(
    time_ms: i64,
    sessions: &[(
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
        alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay,
    )],
) -> Result<bool, PortfolioError> {
    let time_ms = u32::try_from(time_ms)
        .ok()
        .filter(|value| {
            *value <= alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay::MAX_MS_OF_DAY
        })
        .ok_or_else(|| format_error("event time_ms lies outside one exchange-local day"))?;
    Ok(sessions
        .iter()
        .any(|(start, end)| start.0 <= time_ms && time_ms < end.0))
}

fn local_ms_to_utc(date: TradingDate, time_ms: i64) -> Result<Timestamp, PortfolioError> {
    let day_micros = i128::from(date.days()) * 86_400_000_000i128;
    let local_micros = i128::from(time_ms)
        .checked_mul(1_000)
        .and_then(|time| day_micros.checked_add(time))
        .ok_or_else(|| format_error("exchange-local timestamp arithmetic overflow"))?;
    let offset = i128::from(super::market_utc_offset_micros("CN").ok_or_else(|| {
        PortfolioError::UnsupportedCapability {
            detail: "CN timezone metadata is unavailable".into(),
        }
    })?);
    let utc = local_micros
        .checked_sub(offset)
        .and_then(|value| u64::try_from(value).ok())
        .ok_or_else(|| format_error("exchange-local timestamp cannot map to UTC"))?;
    Ok(Timestamp::from_micros(utc))
}

fn normalized_depth(
    prices: &[i64],
    quantities: &[i64],
    side: OrderSide,
) -> Result<Vec<(i64, u64)>, PortfolioError> {
    if prices.len() != 10 || quantities.len() != 10 {
        return Err(format_error("depth snapshot must carry exactly ten levels"));
    }
    let mut levels = Vec::new();
    levels
        .try_reserve_exact(10)
        .map_err(|_| resource("unable to reserve depth levels"))?;
    for (&price, &quantity) in prices.iter().zip(quantities) {
        if price == 0 && quantity == 0 {
            continue;
        }
        if price <= 0 || quantity <= 0 {
            return Err(format_error(
                "depth price and quantity must both be positive or both zero",
            ));
        }
        levels.push((
            price,
            u64::try_from(quantity).map_err(|_| format_error("depth quantity exceeds u64"))?,
        ));
    }
    let ordered = match side {
        OrderSide::Buy => levels.windows(2).all(|pair| pair[0].0 > pair[1].0),
        OrderSide::Sell => levels.windows(2).all(|pair| pair[0].0 < pair[1].0),
    };
    if !ordered {
        return Err(format_error(
            "depth levels are duplicated or not price-priority ordered",
        ));
    }
    Ok(levels)
}

fn required_i64(row: &Row, name: &str) -> Result<i64, PortfolioError> {
    let field = row
        .get_column_iter()
        .find(|(column, _)| column.as_str() == name)
        .map(|(_, field)| field)
        .ok_or_else(|| format_error(format!("missing parquet column {name}")))?;
    match field {
        Field::Byte(value) => Ok(i64::from(*value)),
        Field::Short(value) => Ok(i64::from(*value)),
        Field::Int(value) => Ok(i64::from(*value)),
        Field::Long(value) => Ok(*value),
        Field::UByte(value) => Ok(i64::from(*value)),
        Field::UShort(value) => Ok(i64::from(*value)),
        Field::UInt(value) => Ok(i64::from(*value)),
        Field::ULong(value) => i64::try_from(*value)
            .map_err(|_| format_error(format!("parquet column {name} exceeds i64"))),
        other => Err(format_error(format!(
            "parquet column {name} has non-integer value {other:?}"
        ))),
    }
}

fn required_u64(row: &Row, name: &str) -> Result<u64, PortfolioError> {
    let field = row
        .get_column_iter()
        .find(|(column, _)| column.as_str() == name)
        .map(|(_, field)| field)
        .ok_or_else(|| format_error(format!("missing parquet column {name}")))?;
    match field {
        Field::Byte(value) => u64::try_from(*value)
            .map_err(|_| format_error(format!("parquet column {name} is negative"))),
        Field::Short(value) => u64::try_from(*value)
            .map_err(|_| format_error(format!("parquet column {name} is negative"))),
        Field::Int(value) => u64::try_from(*value)
            .map_err(|_| format_error(format!("parquet column {name} is negative"))),
        Field::Long(value) => u64::try_from(*value)
            .map_err(|_| format_error(format!("parquet column {name} is negative"))),
        Field::UByte(value) => Ok(u64::from(*value)),
        Field::UShort(value) => Ok(u64::from(*value)),
        Field::UInt(value) => Ok(u64::from(*value)),
        Field::ULong(value) => Ok(*value),
        other => Err(format_error(format!(
            "parquet column {name} has non-integer value {other:?}"
        ))),
    }
}

fn required_f64(row: &Row, name: &str) -> Result<f64, PortfolioError> {
    let field = row
        .get_column_iter()
        .find(|(column, _)| column.as_str() == name)
        .map(|(_, field)| field)
        .ok_or_else(|| format_error(format!("missing parquet column {name}")))?;
    match field {
        Field::Float(value) => Ok(f64::from(*value)),
        Field::Double(value) => Ok(*value),
        other => Err(format_error(format!(
            "parquet column {name} has non-floating value {other:?}"
        ))),
    }
}

fn required_bool(row: &Row, name: &str) -> Result<bool, PortfolioError> {
    let field = row
        .get_column_iter()
        .find(|(column, _)| column.as_str() == name)
        .map(|(_, field)| field)
        .ok_or_else(|| format_error(format!("missing parquet column {name}")))?;
    match field {
        Field::Bool(value) => Ok(*value),
        other => Err(format_error(format!(
            "parquet column {name} has non-boolean value {other:?}"
        ))),
    }
}

fn required_bounded_str<'a>(
    row: &'a Row,
    name: &str,
    max_bytes: usize,
) -> Result<&'a str, PortfolioError> {
    let field = row
        .get_column_iter()
        .find(|(column, _)| column.as_str() == name)
        .map(|(_, field)| field)
        .ok_or_else(|| format_error(format!("missing parquet column {name}")))?;
    match field {
        Field::Str(value) if !value.is_empty() && value.len() <= max_bytes => Ok(value.as_str()),
        Field::Str(_) => Err(format_error(format!(
            "parquet column {name} exceeds its {max_bytes}-byte token bound"
        ))),
        _ => Err(format_error(format!(
            "parquet column {name} has a non-string token"
        ))),
    }
}

fn required_i64_list_exact(
    row: &Row,
    name: &str,
    expected_len: usize,
) -> Result<Vec<i64>, PortfolioError> {
    let field = row
        .get_column_iter()
        .find(|(column, _)| column.as_str() == name)
        .map(|(_, field)| field)
        .ok_or_else(|| format_error(format!("missing parquet column {name}")))?;
    let Field::ListInternal(list) = field else {
        return Err(format_error(format!(
            "parquet column {name} is not an integer list"
        )));
    };
    if list.len() != expected_len {
        return Err(format_error(format!(
            "parquet depth list {name} has length {}, expected {expected_len}",
            list.len()
        )));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(expected_len)
        .map_err(|_| resource("unable to reserve parquet depth list"))?;
    for field in list.elements() {
        let value = match field {
            Field::Byte(value) => i64::from(*value),
            Field::Short(value) => i64::from(*value),
            Field::Int(value) => i64::from(*value),
            Field::Long(value) => *value,
            Field::UByte(value) => i64::from(*value),
            Field::UShort(value) => i64::from(*value),
            Field::UInt(value) => i64::from(*value),
            Field::ULong(value) => i64::try_from(*value)
                .map_err(|_| format_error(format!("parquet list {name} exceeds i64")))?,
            other => {
                return Err(format_error(format!(
                    "parquet list {name} contains non-integer value {other:?}"
                )));
            }
        };
        values.push(value);
    }
    Ok(values)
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

fn data_portfolio_producer_code_hash() -> String {
    let mut hash = Sha256::new();
    hash.update(b"alfars.portfolio.data-producer\0");
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    hash.update(alfars_core::build_info::git_hash().as_bytes());
    format!("{:x}", hash.finalize())
}

#[derive(Serialize)]
struct UnsignedChunk<'a> {
    ordinal: u32,
    first_at: Timestamp,
    last_at: Timestamp,
    events: &'a [PortfolioMarketEvent],
}

impl PortfolioMarketEventChunk {
    pub fn new(
        ordinal: u32,
        events: Vec<PortfolioMarketEvent>,
        max_events: usize,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<Self, PortfolioError> {
        if events.is_empty() || events.len() > max_events {
            return Err(invalid(
                "market-event chunk is empty or exceeds its event cap",
            ));
        }
        if events.iter().any(|event| event.source_ordinal == 0)
            || !events.windows(2).all(|pair| {
                (pair[0].at, pair[0].source_ordinal) < (pair[1].at, pair[1].source_ordinal)
            })
        {
            return Err(invalid(
                "market events must be strictly ordered by (at, source_ordinal)",
            ));
        }
        let first_at = events.first().expect("nonempty").at;
        let last_at = events.last().expect("nonempty").at;
        let unsigned = UnsignedChunk {
            ordinal,
            first_at,
            last_at,
            events: &events,
        };
        let deterministic_fingerprint =
            chunk_fingerprint_bounded(&unsigned, max_artifact_bytes, max_task_allocation_bytes)?;
        let id = PortfolioMarketChunkId::from_digest(deterministic_fingerprint.clone());
        let chunk = Self {
            id,
            ordinal,
            first_at,
            last_at,
            events,
            deterministic_fingerprint,
        };
        let chunk_live = chunk.allocation_live_bytes()?;
        if chunk_live > max_task_allocation_bytes {
            return Err(resource(format!(
                "market-event chunk requires {chunk_live} bytes, task cap is {max_task_allocation_bytes}"
            )));
        }
        bounded_owner_wire(
            &chunk,
            max_artifact_bytes,
            max_task_allocation_bytes,
            "market-event chunk",
        )?;
        Ok(chunk)
    }

    pub fn id(&self) -> &PortfolioMarketChunkId {
        &self.id
    }
    pub fn events(&self) -> &[PortfolioMarketEvent] {
        &self.events
    }
    pub fn allocation_live_bytes(&self) -> Result<usize, PortfolioError> {
        let populated = replay_capture_live_bytes("Portfolio market chunk", self)?;
        let outer_spare = self
            .events
            .capacity()
            .checked_sub(self.events.len())
            .and_then(|slots| slots.checked_mul(std::mem::size_of::<PortfolioMarketEvent>()))
            .ok_or_else(|| resource("Portfolio chunk outer spare-capacity accounting overflow"))?;
        let mut live =
            checked_source_live_add("Portfolio market chunk allocation", populated, outer_spare)?;
        for event in &self.events {
            live = checked_source_live_add(
                "Portfolio market chunk allocation",
                live,
                depth_nested_spare_live_bytes(&event.payload)?,
            )?;
        }
        Ok(live)
    }
    pub fn as_ref(&self) -> PortfolioMarketChunkRef {
        PortfolioMarketChunkRef {
            id: self.id.clone(),
            ordinal: self.ordinal,
            first_at: self.first_at,
            last_at: self.last_at,
            event_count: self.events.len(),
            deterministic_fingerprint: self.deterministic_fingerprint.clone(),
        }
    }

    #[cfg(test)]
    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        let fingerprint =
            chunk_fingerprint_with_domain(b"alfars.portfolio.market-chunk\0", &self.unsigned())?;
        self.validate_fingerprint(&fingerprint)
    }

    pub fn validate_owner_bounded(
        &self,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        let chunk_live = self.allocation_live_bytes()?;
        if chunk_live > max_task_allocation_bytes {
            return Err(resource(format!(
                "market-event chunk validation requires {chunk_live} bytes, task cap is {max_task_allocation_bytes}"
            )));
        }
        bounded_owner_wire(
            self,
            max_artifact_bytes,
            max_task_allocation_bytes,
            "market-event chunk validation",
        )?;
        let fingerprint = chunk_fingerprint_bounded(
            &self.unsigned(),
            max_artifact_bytes,
            max_task_allocation_bytes,
        )?;
        self.validate_fingerprint(&fingerprint)
    }

    fn unsigned(&self) -> UnsignedChunk<'_> {
        UnsignedChunk {
            ordinal: self.ordinal,
            first_at: self.first_at,
            last_at: self.last_at,
            events: &self.events,
        }
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        if self.events.is_empty()
            || self.events.iter().any(|event| event.source_ordinal == 0)
            || !self.events.windows(2).all(|pair| {
                (pair[0].at, pair[0].source_ordinal) < (pair[1].at, pair[1].source_ordinal)
            })
            || self
                .events
                .first()
                .is_none_or(|event| event.at != self.first_at)
            || self
                .events
                .last()
                .is_none_or(|event| event.at != self.last_at)
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "market-event chunk shape differs from its payload".into(),
            });
        }
        Ok(())
    }

    fn validate_fingerprint(&self, fingerprint: &str) -> Result<(), PortfolioError> {
        if self.id.as_str() != fingerprint || self.deterministic_fingerprint != fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "market-event chunk identity differs from its payload".into(),
            });
        }
        Ok(())
    }
}

fn chunk_fingerprint_bounded<T: Serialize + ?Sized>(
    value: &T,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
) -> Result<String, PortfolioError> {
    chunk_fingerprint_with_domain_bounded(
        b"alfars.portfolio.market-chunk\0",
        value,
        max_artifact_bytes,
        max_task_allocation_bytes,
        "market chunk identity",
    )
}

fn chunk_fingerprint_with_domain<T: Serialize + ?Sized>(
    domain: &[u8],
    value: &T,
) -> Result<String, PortfolioError> {
    let payload = profiled_owner_wire(value, "market owner identity")?;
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

fn request_owner_fingerprint<T: Serialize + ?Sized>(
    request: &alfars_core::contracts::portfolio_t4::PortfolioRunRequest,
    domain: &[u8],
    value: &T,
    label: &str,
) -> Result<String, PortfolioError> {
    chunk_fingerprint_with_domain_bounded(
        domain,
        value,
        request.max_artifact_bytes(),
        request.max_task_allocation_bytes(),
        label,
    )
}

fn fingerprint_payload(domain: &[u8], payload: &[u8]) -> Result<String, PortfolioError> {
    let payload_len = u64::try_from(payload.len())
        .map_err(|_| resource("market owner identity length exceeds u64"))?;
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
    let max_artifact_bytes = u64::try_from(max_artifact_bytes)
        .map_err(|_| resource(format!("{label} artifact cap exceeds u64")))?;
    let max_task_allocation_bytes = u64::try_from(max_task_allocation_bytes)
        .map_err(|_| resource(format!("{label} task cap exceeds u64")))?;
    let (payload_bytes, _, peak_bytes) =
        alfars_core::owner_wire::canonical_owner_wire_allocation(value)
            .map_err(|error| owner_wire_error(label, "allocation profiling", error))?;
    if payload_bytes > max_artifact_bytes {
        return Err(resource(format!(
            "{label} encoding {payload_bytes} exceeds artifact cap {max_artifact_bytes}"
        )));
    }
    if peak_bytes > max_task_allocation_bytes {
        return Err(resource(format!(
            "{label} encoder peak {peak_bytes} exceeds task cap {max_task_allocation_bytes}"
        )));
    }
    alfars_core::owner_wire::canonical_owner_wire_bounded(value, max_task_allocation_bytes)
        .map_err(|error| owner_wire_error(label, "bounded encoding", error))
}

fn profiled_owner_wire<T: Serialize + ?Sized>(
    value: &T,
    label: &str,
) -> Result<Vec<u8>, PortfolioError> {
    let (_, _, peak_bytes) = alfars_core::owner_wire::canonical_owner_wire_allocation(value)
        .map_err(|error| owner_wire_error(label, "allocation profiling", error))?;
    alfars_core::owner_wire::canonical_owner_wire_bounded(value, peak_bytes)
        .map_err(|error| owner_wire_error(label, "profiled encoding", error))
}

fn owner_wire_error(
    label: &str,
    stage: &str,
    error: alfars_core::owner_wire::DiagError,
) -> PortfolioError {
    if matches!(error, alfars_core::owner_wire::DiagError::ResourceLimit) {
        resource(format!("{label} {stage} exceeded its allocation bound"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DatasetHandle;
    use crate::executor::portfolio_t4::PortfolioReplayEngine;
    use alfars_core::contracts::exec_decls::MatchingLocalTimeOfDay;
    use alfars_core::temporal::Date;

    fn xml_tag_values<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
        let open = format!("<{tag}>");
        let close = format!("</{tag}>");
        let mut values = Vec::new();
        let mut cursor = 0_usize;
        while let Some(relative_start) = xml[cursor..].find(&open) {
            let start = cursor + relative_start + open.len();
            let relative_end = xml[start..].find(&close).unwrap();
            let end = start + relative_end;
            values.push(&xml[start..end]);
            cursor = end + close.len();
        }
        values
    }

    fn xlsx_member(path: &Path, member: &str, max_bytes: u64) -> String {
        let file = std::fs::File::open(path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        let mut entry = archive.by_name(member).unwrap();
        assert!(entry.size() <= max_bytes);
        let mut bytes = String::new();
        entry.read_to_string(&mut bytes).unwrap();
        bytes
    }

    const TARDIS_EXCHANGE: &str = "deribit";
    const TARDIS_SYMBOL: &str = "XRP_USDC-7AUG26-1D18-C";

    #[derive(Debug, Clone)]
    struct TardisIncrementalRow {
        source_ordinal: u64,
        exchange_at: u64,
        local_at: u64,
        is_snapshot: bool,
        side: OrderSide,
        price_ticks: i64,
        quantity: u64,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct TardisSnapshotBoundary {
        exchange_at: u64,
        local_at: u64,
        bids: Vec<(i64, u64)>,
        asks: Vec<(i64, u64)>,
    }

    fn parse_tardis_price_ticks(value: &str) -> i64 {
        let (whole, fraction) = value.split_once('.').unwrap_or((value, ""));
        assert!(!whole.is_empty() && whole.bytes().all(|byte| byte.is_ascii_digit()));
        assert!(
            fraction.len() <= 4 && fraction.bytes().all(|byte| byte.is_ascii_digit()),
            "Tardis price exceeds the pinned 1e-4 exact scale"
        );
        let fraction_value = if fraction.is_empty() {
            0
        } else {
            fraction.parse::<u64>().unwrap()
        };
        let padding = u32::try_from(4 - fraction.len()).unwrap();
        let ticks = whole
            .parse::<u64>()
            .unwrap()
            .checked_mul(10_000)
            .and_then(|base| base.checked_add(fraction_value * 10_u64.pow(padding)))
            .unwrap();
        i64::try_from(ticks).unwrap()
    }

    fn tardis_csv_reader(path: &Path) -> csv::Reader<flate2::read::GzDecoder<std::fs::File>> {
        let compressed = std::fs::File::open(path).unwrap();
        csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(flate2::read::GzDecoder::new(compressed))
    }

    fn read_tardis_incremental(path: &Path) -> Vec<TardisIncrementalRow> {
        let mut reader = tardis_csv_reader(path);
        assert_eq!(
            reader.headers().unwrap(),
            &csv::StringRecord::from(vec![
                "exchange",
                "symbol",
                "timestamp",
                "local_timestamp",
                "is_snapshot",
                "side",
                "price",
                "amount",
            ])
        );
        let mut rows = Vec::with_capacity(9_279);
        let mut previous = None;
        for record in reader.records() {
            assert!(
                rows.len() < 9_279,
                "incremental capture exceeds pinned rows"
            );
            let record = record.unwrap();
            assert_eq!(record.len(), 8);
            assert_eq!(&record[0], TARDIS_EXCHANGE);
            assert_eq!(&record[1], TARDIS_SYMBOL);
            let exchange_at = record[2].parse::<u64>().unwrap();
            let local_at = record[3].parse::<u64>().unwrap();
            if let Some((previous_exchange, previous_local)) = previous {
                assert!(exchange_at >= previous_exchange);
                assert!(local_at >= previous_local);
            }
            previous = Some((exchange_at, local_at));
            let is_snapshot = match &record[4] {
                "true" => true,
                "false" => false,
                other => panic!("unexpected Tardis is_snapshot token {other:?}"),
            };
            let side = match &record[5] {
                "bid" => OrderSide::Buy,
                "ask" => OrderSide::Sell,
                other => panic!("unexpected Tardis side token {other:?}"),
            };
            let price_ticks = parse_tardis_price_ticks(&record[6]);
            let quantity = record[7].parse::<u64>().unwrap();
            assert!(price_ticks > 0);
            assert!(!is_snapshot || quantity > 0);
            rows.push(TardisIncrementalRow {
                source_ordinal: u64::try_from(rows.len() + 1).unwrap(),
                exchange_at,
                local_at,
                is_snapshot,
                side,
                price_ticks,
                quantity,
            });
        }
        assert_eq!(rows.len(), 9_279);
        rows
    }

    fn validate_tardis_complete_file_contract(
        rows: &[TardisIncrementalRow],
        actual_sha256: &str,
    ) -> Result<(), PortfolioError> {
        validate_source_product_sha256(
            actual_sha256,
            "be13c8facf2f619c262da5628fcbf140cbe3fa482e79cc8cd6127bbd38ffde10",
            "Tardis CompleteFileOrdinal",
        )?;
        if rows.len() != 9_279 {
            return Err(PortfolioError::SourceMismatch {
                detail: format!(
                    "Tardis CompleteFileOrdinal row count {} differs from pinned 9279",
                    rows.len()
                ),
            });
        }
        let first = rows.first().ok_or_else(|| PortfolioError::SourceMismatch {
            detail: "Tardis CompleteFileOrdinal has no initial snapshot".into(),
        })?;
        let last = rows.last().expect("nonempty");
        if (
            first.exchange_at,
            first.local_at,
            last.exchange_at,
            last.local_at,
        ) != (
            1_785_542_395_570_000,
            1_785_542_402_488_527,
            1_785_628_789_243_000,
            1_785_628_789_249_401,
        ) {
            return Err(PortfolioError::SourceMismatch {
                detail: "Tardis CompleteFileOrdinal timestamp coverage differs from the pinned complete file"
                    .into(),
            });
        }
        if !first.is_snapshot {
            return Err(PortfolioError::SourceMismatch {
                detail: "Tardis CompleteFileOrdinal does not begin with an aligned snapshot".into(),
            });
        }
        for (offset, row) in rows.iter().enumerate() {
            validate_complete_file_physical_ordinal(
                row.source_ordinal,
                u64::try_from(offset + 1)
                    .map_err(|_| resource("Tardis physical ordinal exceeds u64"))?,
                TARDIS_SYMBOL,
            )?;
        }
        validate_complete_file_time_order(
            rows.windows(2).any(|pair| {
                pair[0].exchange_at > pair[1].exchange_at || pair[0].local_at > pair[1].local_at
            }),
            TARDIS_SYMBOL,
        )?;

        let mut offset = 0_usize;
        while offset < rows.len() {
            let key = (rows[offset].exchange_at, rows[offset].local_at);
            let mut end = offset + 1;
            while end < rows.len() && (rows[end].exchange_at, rows[end].local_at) == key {
                end += 1;
            }
            let group = &rows[offset..end];
            let snapshot = group[0].is_snapshot;
            let mut levels = BTreeSet::new();
            if group.iter().any(|row| row.is_snapshot != snapshot)
                || group.iter().any(|row| {
                    row.price_ticks <= 0
                        || (row.is_snapshot && row.quantity == 0)
                        || !levels.insert((matches!(row.side, OrderSide::Sell), row.price_ticks))
                })
            {
                return Err(PortfolioError::UnsupportedFormat {
                    found: "Tardis CompleteFileOrdinal group mixes snapshot/delta rows or has invalid absolute-size levels"
                        .into(),
                });
            }
            offset = end;
        }
        Ok(())
    }

    fn read_tardis_snapshot_boundaries(path: &Path) -> Vec<TardisSnapshotBoundary> {
        let mut reader = tardis_csv_reader(path);
        let mut expected_header = csv::StringRecord::new();
        for field in ["exchange", "symbol", "timestamp", "local_timestamp"] {
            expected_header.push_field(field);
        }
        for level in 0..25 {
            expected_header.push_field(&format!("asks[{level}].price"));
            expected_header.push_field(&format!("asks[{level}].amount"));
            expected_header.push_field(&format!("bids[{level}].price"));
            expected_header.push_field(&format!("bids[{level}].amount"));
        }
        assert_eq!(reader.headers().unwrap(), &expected_header);

        let mut boundaries = Vec::with_capacity(6_986);
        let mut previous = None;
        for record in reader.records() {
            assert!(
                boundaries.len() < 6_986,
                "snapshot capture exceeds pinned rows"
            );
            let record = record.unwrap();
            assert_eq!(record.len(), 104);
            assert_eq!(&record[0], TARDIS_EXCHANGE);
            assert_eq!(&record[1], TARDIS_SYMBOL);
            let exchange_at = record[2].parse::<u64>().unwrap();
            let local_at = record[3].parse::<u64>().unwrap();
            if let Some((previous_exchange, previous_local)) = previous {
                assert!(exchange_at >= previous_exchange);
                assert!(local_at >= previous_local);
            }
            previous = Some((exchange_at, local_at));

            let mut bids = Vec::with_capacity(25);
            let mut asks = Vec::with_capacity(25);
            let mut bid_tail = false;
            let mut ask_tail = false;
            for level in 0..25 {
                let base = 4 + level * 4;
                for (price_column, amount_column, levels, tail) in [
                    (base, base + 1, &mut asks, &mut ask_tail),
                    (base + 2, base + 3, &mut bids, &mut bid_tail),
                ] {
                    let price = &record[price_column];
                    let amount = &record[amount_column];
                    if price.is_empty() || amount.is_empty() {
                        assert!(price.is_empty() && amount.is_empty());
                        *tail = true;
                        continue;
                    }
                    assert!(!*tail, "Tardis snapshot depth has a non-prefix level");
                    let price_ticks = parse_tardis_price_ticks(price);
                    let quantity = amount.parse::<u64>().unwrap();
                    assert!(price_ticks > 0 && quantity > 0);
                    levels.push((price_ticks, quantity));
                }
            }
            assert!(!bids.is_empty() && !asks.is_empty());
            assert!(bids.windows(2).all(|pair| pair[0].0 > pair[1].0));
            assert!(asks.windows(2).all(|pair| pair[0].0 < pair[1].0));
            assert!(bids[0].0 < asks[0].0);
            boundaries.push(TardisSnapshotBoundary {
                exchange_at,
                local_at,
                bids,
                asks,
            });
        }
        assert_eq!(boundaries.len(), 6_986);
        boundaries
    }

    #[test]
    fn portfolio_t4_real_continuous_lob_partial_fifo_exact() {
        let root = crate::testkit::require_tick_root(
            "portfolio_t4_real_continuous_lob_partial_fifo_exact",
        );
        let base = root.join("20170103/600000.SH");
        let snapshot_path = base.join("snapshots.parquet");
        let trade_path = base.join("trades.parquet");
        assert!(!base.join("orders.parquet").exists());
        assert_eq!(
            sha256_file(&snapshot_path).unwrap(),
            "f865e396d46077fcdf4aac41559fae7d7f67fe8ef4dd6a253020aa396175b46e"
        );
        assert_eq!(
            sha256_file(&trade_path).unwrap(),
            "aacfdfb750333de44cb5e792fdea6fcf41c8363bdd88cbfc906d6983fdec078c"
        );
        let snapshot_reader =
            SerializedFileReader::new(std::fs::File::open(&snapshot_path).unwrap()).unwrap();
        let trade_reader =
            SerializedFileReader::new(std::fs::File::open(&trade_path).unwrap()).unwrap();
        assert_eq!(snapshot_reader.metadata().file_metadata().num_rows(), 4_575);
        assert_eq!(trade_reader.metadata().file_metadata().num_rows(), 11_348);

        let date = TradingDate::from_days(Date::from_civil(2017, 1, 3).unwrap().days() as u64);
        let instrument = InstrumentId::new(1);
        let sessions = vec![
            (
                LocalTimeOfDay::from_hms(9, 30, 0),
                LocalTimeOfDay::from_hms(11, 30, 0),
            ),
            (
                LocalTimeOfDay::from_hms(13, 0, 0),
                LocalTimeOfDay::from_hms(15, 0, 0),
            ),
        ];
        let cutoff = Timestamp::from_civil_utc(2017, 1, 4, 0, 0, 0, 0).unwrap();
        let mut events = Vec::new();
        read_snapshot_events(
            &snapshot_path,
            date,
            instrument,
            &sessions,
            cutoff,
            20_000,
            &mut events,
        )
        .unwrap();
        let snapshot_count = events.len();
        assert!(
            snapshot_count > 1_000,
            "real continuous snapshot rows required"
        );
        read_trade_events(
            &trade_path,
            date,
            instrument,
            &sessions,
            cutoff,
            20_000,
            &mut events,
        )
        .unwrap();
        assert!(events.len() > snapshot_count);
        assert!(events.iter().all(|event| event.at <= cutoff));
        events.sort_unstable_by(|left, right| left.ordering_key().cmp(&right.ordering_key()));

        let first_at = local_ms_to_utc(date, 34_201_000).unwrap();
        let trade_at = local_ms_to_utc(date, 34_201_230).unwrap();
        let second_at = local_ms_to_utc(date, 34_204_000).unwrap();
        let event_at = |at, is_snapshot: bool| {
            let (offset, pending) = events
                .iter()
                .enumerate()
                .find(|(_, pending)| {
                    pending.at == at
                        && (matches!(
                            &pending.payload,
                            PortfolioMarketEventPayload::DepthSnapshot(_)
                        ) == is_snapshot)
                })
                .unwrap();
            PortfolioMarketEvent {
                at: pending.at,
                source_ordinal: u64::try_from(offset + 1).unwrap(),
                payload: pending.payload.clone(),
            }
        };
        let first = event_at(first_at, true);
        let observed_trade = event_at(trade_at, false);
        let second = event_at(second_at, true);
        let first_bids = vec![
            (162_100, 33_485),
            (162_000, 100),
            (161_800, 500),
            (161_600, 100),
            (161_500, 1_800),
            (161_400, 7_500),
            (161_300, 300),
            (161_200, 18_000),
            (161_100, 23_100),
            (161_000, 32_100),
        ];
        let first_asks = vec![
            (162_200, 20_020),
            (162_300, 600),
            (162_400, 17_800),
            (162_500, 8_200),
            (162_600, 22_000),
            (162_700, 11_500),
            (162_800, 84_170),
            (162_900, 31_600),
            (163_000, 18_300),
            (163_100, 49_800),
        ];
        let mut engine = PortfolioReplayEngine::new(20).unwrap();
        assert_eq!(
            engine.apply_event(&first).unwrap(),
            crate::executor::portfolio_t4::PortfolioReplayBoundary::DepthSnapshot { instrument }
        );
        assert_eq!(
            engine.book(instrument).unwrap().top_ten().unwrap(),
            (first_bids.clone(), first_asks.clone())
        );

        let mut displayed = engine
            .book(instrument)
            .unwrap()
            .participation_view(1.0)
            .unwrap();
        assert_eq!(
            displayed
                .take_marketable(OrderSide::Buy, 20_050, None)
                .unwrap(),
            vec![(162_200, 20_020), (162_300, 30)],
            "the earlier FIFO child receives displayed depth first"
        );
        assert_eq!(
            displayed
                .take_marketable(OrderSide::Buy, 1_000, None)
                .unwrap(),
            vec![(162_300, 570), (162_400, 430)],
            "the later FIFO child sees only the earlier child's residual"
        );
        assert_eq!(displayed.top_ten().unwrap().1[0], (162_400, 17_370));

        let total_displayed_asks = first_asks
            .iter()
            .try_fold(0_u64, |sum, (_, quantity)| sum.checked_add(*quantity))
            .unwrap();
        let mut overfill_probe = engine
            .book(instrument)
            .unwrap()
            .participation_view(1.0)
            .unwrap();
        let swept = overfill_probe
            .take_marketable(OrderSide::Buy, u64::MAX, None)
            .unwrap();
        assert_eq!(
            swept.iter().map(|(_, quantity)| *quantity).sum::<u64>(),
            total_displayed_asks
        );
        assert!(overfill_probe.top_ten().unwrap().1.is_empty());

        engine.apply_event(&observed_trade).unwrap();
        assert_eq!(
            engine.book(instrument).unwrap().top_ten().unwrap(),
            (first_bids, first_asks),
            "a real trade between snapshots never invents a source-book mutation"
        );
        engine.apply_event(&second).unwrap();
        assert_eq!(
            engine.book(instrument).unwrap().top_ten().unwrap(),
            (
                vec![
                    (162_300, 4_360),
                    (162_200, 8_800),
                    (162_100, 35_685),
                    (162_000, 1_500),
                    (161_800, 1_100),
                    (161_600, 900),
                    (161_500, 21_900),
                    (161_400, 28_700),
                    (161_300, 5_300),
                    (161_200, 18_000),
                ],
                vec![
                    (162_400, 17_800),
                    (162_500, 10_700),
                    (162_600, 24_000),
                    (162_700, 21_500),
                    (162_800, 89_370),
                    (162_900, 44_400),
                    (163_000, 18_400),
                    (163_100, 24_000),
                    (163_200, 14_100),
                    (163_300, 15_800),
                ],
            ),
            "the next real snapshot atomically replaces the prior boundary"
        );
    }

    #[test]
    fn portfolio_t4_incremental_l2_real_reconstruction_exact() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join(".data/tardis");
        let incremental =
            root.join("deribit_incremental_book_L2_2026-08-01_XRP_USDC-7AUG26-1D18-C.csv.gz");
        let snapshots =
            root.join("deribit_book_snapshot_25_2026-08-01_XRP_USDC-7AUG26-1D18-C.csv.gz");
        let incremental_sha256 = sha256_file(&incremental).unwrap();
        let snapshot_sha256 = sha256_file(&snapshots).unwrap();
        assert_eq!(
            incremental_sha256,
            "be13c8facf2f619c262da5628fcbf140cbe3fa482e79cc8cd6127bbd38ffde10"
        );
        assert_eq!(
            snapshot_sha256,
            "8740f86ea53af6755cd19cb9ade782f7bc0e4f060a6fc70d990e21aa1d6f7776"
        );
        assert!(matches!(
            PortfolioIncrementalOrderingKind::CompleteFileOrdinal,
            PortfolioIncrementalOrderingKind::CompleteFileOrdinal
        ));

        let rows = read_tardis_incremental(&incremental);
        validate_tardis_complete_file_contract(&rows, &incremental_sha256).unwrap();
        assert!(matches!(
            validate_tardis_complete_file_contract(&rows, &snapshot_sha256),
            Err(PortfolioError::SourceMismatch { detail })
                if detail.contains("authority-manifest hash")
        ));
        let mut coverage_tamper = rows.clone();
        coverage_tamper.last_mut().unwrap().local_at -= 1;
        assert!(matches!(
            validate_tardis_complete_file_contract(&coverage_tamper, &incremental_sha256),
            Err(PortfolioError::SourceMismatch { detail })
                if detail.contains("timestamp coverage")
        ));
        let mut initial_snapshot_tamper = rows.clone();
        initial_snapshot_tamper[0].is_snapshot = false;
        assert!(matches!(
            validate_tardis_complete_file_contract(
                &initial_snapshot_tamper,
                &incremental_sha256,
            ),
            Err(PortfolioError::SourceMismatch { detail })
                if detail.contains("aligned snapshot")
        ));
        let mut row_deletion_tamper = rows.clone();
        row_deletion_tamper.remove(100);
        assert!(matches!(
            validate_tardis_complete_file_contract(&row_deletion_tamper, &incremental_sha256),
            Err(PortfolioError::SourceMismatch { detail }) if detail.contains("row count")
        ));
        let mut row_reorder_tamper = rows.clone();
        row_reorder_tamper.swap(0, 1);
        assert!(matches!(
            validate_tardis_complete_file_contract(&row_reorder_tamper, &incremental_sha256),
            Err(PortfolioError::SourceMismatch { detail })
                if detail.contains("physical ordinal")
        ));
        let mut timestamp_tamper = rows.clone();
        timestamp_tamper[100].local_at = timestamp_tamper[99].local_at - 1;
        assert!(matches!(
            validate_tardis_complete_file_contract(&timestamp_tamper, &incremental_sha256),
            Err(PortfolioError::SourceMismatch { detail }) if detail.contains("time reverses")
        ));
        assert_eq!(rows.iter().filter(|row| row.is_snapshot).count(), 70);
        assert_eq!(rows.iter().filter(|row| !row.is_snapshot).count(), 9_209);
        assert_eq!(
            (
                rows.first().unwrap().exchange_at,
                rows.first().unwrap().local_at,
                rows.last().unwrap().exchange_at,
                rows.last().unwrap().local_at,
            ),
            (
                1_785_542_395_570_000,
                1_785_542_402_488_527,
                1_785_628_789_243_000,
                1_785_628_789_249_401,
            )
        );

        let snapshot_rows = read_tardis_snapshot_boundaries(&snapshots);
        assert_eq!(
            (
                snapshot_rows.first().unwrap().exchange_at,
                snapshot_rows.first().unwrap().local_at,
                snapshot_rows.last().unwrap().exchange_at,
                snapshot_rows.last().unwrap().local_at,
            ),
            (
                1_785_542_395_570_000,
                1_785_542_402_488_527,
                1_785_628_789_243_000,
                1_785_628_789_249_401,
            )
        );
        let mut independent = std::collections::BTreeMap::new();
        let mut duplicate_states = Vec::new();
        for boundary in snapshot_rows {
            let key = (boundary.exchange_at, boundary.local_at);
            let final_bids = boundary.bids.clone();
            let final_asks = boundary.asks.clone();
            if let Some(intermediate) = independent.insert(key, boundary) {
                duplicate_states.push((
                    key,
                    intermediate.bids,
                    intermediate.asks,
                    final_bids,
                    final_asks,
                ));
            }
        }
        assert_eq!(independent.len(), 6_984);
        assert_eq!(
            duplicate_states,
            vec![
                (
                    (1_785_567_361_708_000, 1_785_567_361_716_291),
                    vec![(5, 60_000)],
                    vec![(20, 60_000), (40, 10_000)],
                    vec![(5, 60_000)],
                    vec![(20, 60_000)],
                ),
                (
                    (1_785_603_642_470_000, 1_785_603_642_476_725),
                    vec![(10, 25_000), (5, 103_000)],
                    vec![(20, 60_000), (25, 25_000)],
                    vec![(10, 25_000), (5, 103_000)],
                    vec![(20, 60_000), (25, 25_000), (40, 10_000)],
                ),
            ],
            "the independent source has two same-key intermediate states; the last is the atomic group boundary"
        );

        let max_book_levels = 50;
        let mut book = CompleteFileReconstructionBook {
            bids: reserved_book_levels(max_book_levels, "Tardis bid book").unwrap(),
            asks: reserved_book_levels(max_book_levels, "Tardis ask book").unwrap(),
            previous_close_ticks: None,
        };
        let mut scratch = CompleteFileReconstructionScratch::reserved(max_book_levels).unwrap();
        let mut offset = 0_usize;
        let mut group_count = 0_usize;
        let mut snapshot_group_count = 0_usize;
        let mut add_count = 0_usize;
        let mut update_count = 0_usize;
        let mut delete_count = 0_usize;
        let mut reconciled = 0_usize;
        let mut max_live_levels = 0_usize;
        let mut missing_boundaries = Vec::new();
        while offset < rows.len() {
            let key = (rows[offset].exchange_at, rows[offset].local_at);
            let mut end = offset + 1;
            while end < rows.len() && (rows[end].exchange_at, rows[end].local_at) == key {
                end += 1;
            }
            let group = &rows[offset..end];
            let is_snapshot = group[0].is_snapshot;
            assert!(group.iter().all(|row| row.is_snapshot == is_snapshot));
            let mut touched_levels = BTreeSet::new();
            assert!(group.iter().all(|row| {
                touched_levels.insert((matches!(row.side, OrderSide::Sell), row.price_ticks))
            }));
            let mut deltas = Vec::with_capacity(group.len() + usize::from(is_snapshot));
            if is_snapshot {
                snapshot_group_count += 1;
                deltas.push(CompleteFileLevelDelta {
                    action: PortfolioBookAction::Clear,
                    side: OrderSide::Buy,
                    price_ticks: 0,
                    quantity: 0,
                });
            }
            for row in group {
                let level_exists = match row.side {
                    OrderSide::Buy => book.bids.iter().any(|(price, _)| *price == row.price_ticks),
                    OrderSide::Sell => book.asks.iter().any(|(price, _)| *price == row.price_ticks),
                };
                let action = if is_snapshot {
                    PortfolioBookAction::Add
                } else if row.quantity == 0 {
                    PortfolioBookAction::Delete
                } else if level_exists {
                    PortfolioBookAction::Update
                } else {
                    PortfolioBookAction::Add
                };
                match action {
                    PortfolioBookAction::Add => add_count += 1,
                    PortfolioBookAction::Update => update_count += 1,
                    PortfolioBookAction::Delete => delete_count += 1,
                    PortfolioBookAction::Clear => unreachable!(),
                }
                deltas.push(CompleteFileLevelDelta {
                    action,
                    side: row.side,
                    price_ticks: row.price_ticks,
                    quantity: row.quantity,
                });
            }
            book.apply_group(&deltas, max_book_levels, &mut scratch)
                .unwrap();
            group_count += 1;
            max_live_levels = max_live_levels.max(book.bids.len() + book.asks.len());
            if group_count == 1 {
                assert_eq!(book.bids, vec![(10, 73_000), (5, 50_000)]);
                assert_eq!(book.asks, vec![(20, 154_000), (25, 25_000), (40, 10_000)]);
            }
            if let Some(boundary) = independent.remove(&key) {
                assert_eq!(book.bids, boundary.bids, "bid mismatch at {key:?}");
                assert_eq!(book.asks, boundary.asks, "ask mismatch at {key:?}");
                reconciled += 1;
            } else {
                missing_boundaries.push((key, book.bids.clone(), book.asks.clone()));
            }
            offset = end;
        }

        assert!(independent.is_empty());
        assert_eq!(group_count, 6_985);
        assert_eq!(snapshot_group_count, 17);
        assert_eq!(
            (add_count, update_count, delete_count),
            (1_539, 6_270, 1_470)
        );
        assert_eq!(max_live_levels, 6);
        assert_eq!(reconciled, 6_984);
        assert_eq!(
            missing_boundaries,
            vec![(
                (1_785_609_903_901_000, 1_785_609_903_944_776),
                vec![(10, 25_000), (5, 103_000)],
                vec![(15, 10_000), (20, 50_000), (25, 25_000)],
            )],
            "the independent snapshot source omits exactly one real incremental boundary"
        );
        assert_eq!(book.bids, vec![(10, 51_000), (5, 60_000)]);
        assert_eq!(book.asks, vec![(20, 60_000), (25, 25_000), (40, 10_000)]);
        let mut absolute_size_tamper = rows.last().unwrap().clone();
        absolute_size_tamper.quantity += 1_000;
        book.apply_group(
            &[CompleteFileLevelDelta {
                action: PortfolioBookAction::Update,
                side: absolute_size_tamper.side,
                price_ticks: absolute_size_tamper.price_ticks,
                quantity: absolute_size_tamper.quantity,
            }],
            max_book_levels,
            &mut scratch,
        )
        .unwrap();
        assert!(matches!(
            book.reconcile_levels(
                &[(10, 51_000), (5, 60_000)],
                &[(20, 60_000), (25, 25_000), (40, 10_000)],
                true,
            ),
            Err(PortfolioError::SourceMismatch { detail })
                if detail.contains("independent boundary")
        ));
    }

    #[test]
    fn portfolio_t4_incomplete_cn_tick_source_reject() {
        let root =
            crate::testkit::require_tick_root("portfolio_t4_incomplete_cn_tick_source_reject");
        let early_date =
            TradingDate::from_days(Date::from_civil(2017, 1, 3).unwrap().days() as u64);

        let early_sse = root.join("20170103/600731.SH");
        assert!(early_sse.join("snapshots.parquet").is_file());
        assert!(early_sse.join("trades.parquet").is_file());
        assert!(!early_sse.join("orders.parquet").exists());
        let error = resolve_complete_file_incremental_sources(
            &root,
            &[early_date],
            &[(InstrumentId::new(1), "600731.SH".to_string())],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            PortfolioError::UnsupportedCapability { detail }
                if detail.contains("local SSE epoch is snapshot-only")
                    && detail.contains(COMPLETE_FILE_DELTA_PRODUCT)
                    && detail.contains(COMPLETE_FILE_RECONCILIATION_PRODUCT)
        ));

        let date = TradingDate::from_days(Date::from_civil(2025, 12, 31).unwrap().days() as u64);
        let szse = root.join("20251231/000001.SZ");
        assert!(szse.join("orders.parquet").is_file());
        assert!(szse.join("snapshots.parquet").is_file());
        assert!(szse.join("trades.parquet").is_file());
        assert_eq!(
            sha256_file(&szse.join("orders.parquet")).unwrap(),
            "1fcd65afc3662a4a9270fd32412974288c5d2f5c8c3aeab18f9c21a46b76b7af"
        );
        assert_eq!(
            sha256_file(&szse.join("trades.parquet")).unwrap(),
            "c792da91dc3ade2286db6b156d123c58ed4860c27d83f11fbda1c13ac5c70d42"
        );

        let order_reader =
            SerializedFileReader::new(std::fs::File::open(szse.join("orders.parquet")).unwrap())
                .unwrap();
        assert_eq!(order_reader.metadata().file_metadata().num_rows(), 78_039);
        let mut limit_orders = 0_usize;
        let mut market_orders = 0_usize;
        let mut own_best_orders = 0_usize;
        for row in order_reader.get_row_iter(None).unwrap() {
            let row = row.unwrap();
            assert_eq!(required_i64(&row, "order_id").unwrap(), 0);
            match required_bounded_str(&row, "order_type", 1).unwrap() {
                "0" => limit_orders += 1,
                "1" => market_orders += 1,
                "U" => own_best_orders += 1,
                other => panic!("unexpected real order_type {other:?}"),
            }
        }
        assert_eq!(
            (limit_orders, market_orders, own_best_orders),
            (77_584, 379, 76)
        );

        let trade_reader =
            SerializedFileReader::new(std::fs::File::open(szse.join("trades.parquet")).unwrap())
                .unwrap();
        assert_eq!(trade_reader.metadata().file_metadata().num_rows(), 68_336);
        let mut fills = 0_usize;
        let mut cancels = 0_usize;
        for row in trade_reader.get_row_iter(None).unwrap() {
            let row = row.unwrap();
            assert!(
                row.get_column_iter()
                    .all(|(column, _)| column.as_str() != "order_id"),
                "the real cancellation stream has no usable order-link column"
            );
            match required_bounded_str(&row, "trade_code", 1).unwrap() {
                "0" => {
                    fills += 1;
                    assert!(required_i64(&row, "price").unwrap() > 0);
                }
                "C" => {
                    cancels += 1;
                    assert_eq!(required_i64(&row, "price").unwrap(), 0);
                    assert!(required_i64(&row, "volume").unwrap() > 0);
                }
                other => panic!("unexpected real trade_code {other:?}"),
            }
        }
        assert_eq!((fills, cancels), (49_939, 18_397));

        let ciis =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(".data/ciis/20240704_Sample_StockTick.xlsx");
        assert_eq!(
            sha256_file(&ciis).unwrap(),
            "55794aea5741d5845ca80852ad70f8d1d66afcdf5099fb128bec6c181ec15090"
        );
        let shared_xml = xlsx_member(&ciis, "xl/sharedStrings.xml", 16 * 1024);
        let shared = xml_tag_values(&shared_xml, "t");
        assert_eq!(shared, vec!["D", "B", "T", "A", "S"]);
        let sheet = xlsx_member(&ciis, "xl/worksheets/sheet1.xml", 512 * 1024);
        let mut cursor = 0_usize;
        let mut row_count = 0_usize;
        let mut add_count = 0_usize;
        let mut delete_count = 0_usize;
        let mut trade_count = 0_usize;
        let mut status_count = 0_usize;
        let mut known_deletes = 0_usize;
        let mut unknown_deletes = 0_usize;
        let mut first_delete = None;
        let mut seen_adds = std::collections::BTreeSet::<(u64, u64)>::new();
        let mut securities = std::collections::BTreeSet::<u64>::new();
        let mut first_time = u64::MAX;
        let mut last_time = 0_u64;
        let mut channel_2 = (u64::MAX, 0_u64, 0_usize);
        let mut channel_3 = (u64::MAX, 0_u64, 0_usize);
        let mut quantity_conversion_witness = false;
        while let Some(relative_start) = sheet[cursor..].find("<row ") {
            let row_start = cursor + relative_start;
            let content_start = row_start + sheet[row_start..].find('>').unwrap() + 1;
            let content_end = content_start + sheet[content_start..].find("</row>").unwrap();
            let cells = xml_tag_values(&sheet[content_start..content_end], "v");
            assert_eq!(cells.len(), 12, "official StockTick row must carry A:L");
            row_count += 1;

            let security = cells[0].parse::<u64>().unwrap();
            securities.insert(security);
            let time = cells[1].parse::<u64>().unwrap();
            first_time = first_time.min(time);
            last_time = last_time.max(time);
            let action = shared[cells[2].parse::<usize>().unwrap()];
            let buy_order = cells[3].parse::<u64>().unwrap();
            let sell_order = cells[4].parse::<u64>().unwrap();
            let raw_quantity = cells[6].parse::<u64>().unwrap();
            let quantity_shares = raw_quantity.checked_mul(100).unwrap();
            let tick_index = cells[9].parse::<u64>().unwrap();
            let channel = cells[10].parse::<u64>().unwrap();
            let channel_bounds = match channel {
                2 => &mut channel_2,
                3 => &mut channel_3,
                other => panic!("unexpected official StockTick channel {other}"),
            };
            channel_bounds.0 = channel_bounds.0.min(tick_index);
            channel_bounds.1 = channel_bounds.1.max(tick_index);
            channel_bounds.2 += 1;

            let order = if buy_order != 0 {
                buy_order
            } else {
                sell_order
            };
            match action {
                "A" => {
                    add_count += 1;
                    assert!(order > 0 && seen_adds.insert((security, order)));
                }
                "D" => {
                    delete_count += 1;
                    first_delete.get_or_insert((security, order, raw_quantity, quantity_shares));
                    if seen_adds.contains(&(security, order)) {
                        known_deletes += 1;
                    } else {
                        unknown_deletes += 1;
                    }
                }
                "T" => {
                    trade_count += 1;
                    if !quantity_conversion_witness {
                        let price = cells[5].parse::<f64>().unwrap();
                        let raw_amount = cells[7].parse::<f64>().unwrap();
                        let converted_amount_cny = raw_amount * 100.0;
                        let expected = price * quantity_shares as f64;
                        assert!(
                            (converted_amount_cny - expected).abs()
                                <= expected.abs().max(1.0) * 1e-12
                        );
                        assert!(
                            (converted_amount_cny - price * raw_quantity as f64).abs() > 1.0,
                            "treating the official hundred-share quantity unit as one share must fail"
                        );
                        quantity_conversion_witness = true;
                    }
                }
                "S" => status_count += 1,
                other => panic!("unexpected official StockTick action {other:?}"),
            }
            cursor = content_end + "</row>".len();
        }
        assert_eq!(row_count, 1_001);
        assert_eq!(securities.len(), 317);
        assert_eq!(
            (add_count, delete_count, trade_count, status_count),
            (459, 173, 369, 0)
        );
        assert_eq!((known_deletes, unknown_deletes), (4, 169));
        assert_eq!(first_delete, Some((601_868, 681_621, 1_800, 180_000)));
        assert_eq!(
            (first_time, last_time),
            (20_240_704_093_305_00, 20_240_704_093_305_30)
        );
        assert_eq!(channel_2, (963_883, 964_422, 540));
        assert_eq!(channel_3, (821_560, 822_020, 461));
        assert!(quantity_conversion_witness);

        let error = resolve_complete_file_incremental_sources(
            &root,
            &[date],
            &[(InstrumentId::new(2), "000001.SZ".to_string())],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            PortfolioError::UnsupportedCapability { detail }
                if detail.contains("raw orders and snapshots")
                    && detail.contains("source-authoritative cross-stream total ordinal")
                    && detail.contains("cannot be relabeled IncrementalL2")
        ));

        let sessions = vec![
            (
                LocalTimeOfDay::from_hms(9, 30, 0),
                LocalTimeOfDay::from_hms(11, 30, 0),
            ),
            (
                LocalTimeOfDay::from_hms(13, 0, 0),
                LocalTimeOfDay::from_hms(15, 0, 0),
            ),
        ];
        let mut snapshots = Vec::new();
        read_snapshot_events(
            &early_sse.join("snapshots.parquet"),
            early_date,
            InstrumentId::new(1),
            &sessions,
            Timestamp::from_civil_utc(2017, 1, 4, 0, 0, 0, 0).unwrap(),
            10_000,
            &mut snapshots,
        )
        .unwrap();
        assert!(
            snapshots.len() > 1_000,
            "the same registered bytes remain admitted as DepthSnapshot10"
        );
    }

    #[test]
    fn portfolio_t4_observed_auction_not_reconstructed_orderflow() {
        let root = crate::testkit::require_tick_root(
            "portfolio_t4_observed_auction_not_reconstructed_orderflow",
        );
        let source = root.join("20251231/000001.SZ/snapshots.parquet");
        assert_eq!(
            sha256_file(&source).unwrap(),
            "dc890773571c48e040a6bce5f4e13eb734729dd6d366e83e3fb652179b676e6a"
        );
        let date = TradingDate::from_days(Date::from_civil(2025, 12, 31).unwrap().days() as u64);
        let instrument = InstrumentId::new(7);
        let close = test_observed_close_auction_event(
            &source,
            date,
            instrument,
            Timestamp::from_civil_utc(2026, 1, 1, 0, 0, 0, 0).unwrap(),
        )
        .unwrap();
        assert_eq!(
            close.at,
            Timestamp::from_civil_utc(2025, 12, 31, 7, 0, 0, 0).unwrap()
        );
        assert!(matches!(
            &close.payload,
            PortfolioMarketEventPayload::ObservedAuction {
                instrument: observed_instrument,
                phase: AuctionPhase::CloseAuction,
                price_ticks: 114_100,
                matched_quantity: 1_102_480,
                amount_cny_bits,
            } if *observed_instrument == instrument
                && *amount_cny_bits == 12_579_296.0_f64.to_bits()
        ));
        assert!(observed_auction_amount_matches(
            114_100,
            1_102_480,
            12_579_296.8,
        ));
        assert!(observed_auction_amount_matches(
            114_100,
            1_102_480,
            12_579_296.0,
        ));
        assert!(!observed_auction_amount_matches(
            114_100,
            1_102_480,
            12_579_295.0,
        ));
        assert!(!observed_auction_amount_matches(
            114_100,
            1_102_480,
            12_579_296.01,
        ));

        let sessions = vec![
            (
                LocalTimeOfDay::from_hms(9, 30, 0),
                LocalTimeOfDay::from_hms(11, 30, 0),
            ),
            (
                LocalTimeOfDay::from_hms(13, 0, 0),
                LocalTimeOfDay::from_hms(14, 57, 0),
            ),
        ];
        assert_eq!(
            snapshot_continuous_sessions("000001.SZ", date, true, &sessions).unwrap(),
            sessions
        );
        assert!(in_continuous_session(53_819_999, &sessions).unwrap());
        assert!(!in_continuous_session(53_820_000, &sessions).unwrap());

        let wrong_sessions = vec![
            (
                LocalTimeOfDay::from_hms(9, 30, 0),
                LocalTimeOfDay::from_hms(11, 30, 0),
            ),
            (
                LocalTimeOfDay::from_hms(13, 0, 0),
                LocalTimeOfDay::from_hms(15, 0, 0),
            ),
        ];
        assert!(matches!(
            snapshot_continuous_sessions("000001.SZ", date, true, &wrong_sessions),
            Err(PortfolioError::UnsupportedCapability { detail })
                if detail.contains("half-open") && detail.contains("14:57")
        ));
        let historical_date =
            TradingDate::from_days(Date::from_civil(2017, 1, 3).unwrap().days() as u64);
        assert_eq!(
            snapshot_continuous_sessions("000001.SZ", historical_date, false, &wrong_sessions,)
                .unwrap(),
            wrong_sessions
        );
        assert!(matches!(
            snapshot_continuous_sessions(
                "000001.SZ",
                historical_date,
                true,
                &wrong_sessions,
            ),
            Err(PortfolioError::UnsupportedCapability { detail })
                if detail.contains("date-effective phase profile")
                    && detail.contains("2017-01-03")
        ));

        let mut continuous = Vec::new();
        read_snapshot_events(
            &source,
            date,
            instrument,
            &sessions,
            Timestamp::from_civil_utc(2026, 1, 1, 0, 0, 0, 0).unwrap(),
            10_000,
            &mut continuous,
        )
        .unwrap();
        assert!(continuous.len() > 1_000);
        assert!(continuous.iter().all(|event| {
            event.at < close.at
                && matches!(
                    &event.payload,
                    PortfolioMarketEventPayload::DepthSnapshot(_)
                )
        }));

        let raw = root.join("20251231/000001.SZ");
        assert!(!raw.join(COMPLETE_FILE_INCREMENTAL_MANIFEST).exists());
        assert!(matches!(
            resolve_complete_file_incremental_sources(
                &root,
                &[date],
                &[(instrument, "000001.SZ".to_string())],
            ),
            Err(PortfolioError::UnsupportedCapability { detail })
                if detail.contains("cannot be relabeled IncrementalL2")
        ));
    }

    #[test]
    fn portfolio_t4_market_chunk_content_addressed_exact() {
        let events = vec![
            PortfolioMarketEvent {
                at: Timestamp::from_micros(1),
                source_ordinal: 1,
                payload: PortfolioMarketEventPayload::DepthSnapshot(PortfolioDepth10 {
                    instrument: InstrumentId::new(1),
                    bids: vec![(10_000, 100)],
                    asks: vec![(10_100, 200)],
                    previous_close_ticks: 9_900,
                }),
            },
            PortfolioMarketEvent {
                at: Timestamp::from_micros(2),
                source_ordinal: 2,
                payload: PortfolioMarketEventPayload::Trade(PortfolioTradeEvent {
                    instrument: InstrumentId::new(1),
                    price_ticks: 10_100,
                    quantity: 100,
                    direction: DirectionCaliber(0),
                }),
            },
        ];
        let chunk =
            PortfolioMarketEventChunk::new(0, events.clone(), 2, 1_000_000, 1_000_000).unwrap();
        chunk.validate_owner().unwrap();
        assert_eq!(chunk.as_ref().event_count, 2);
        assert_eq!(
            chunk.id(),
            PortfolioMarketEventChunk::new(0, events, 2, 1_000_000, 1_000_000)
                .unwrap()
                .id()
        );
        assert!(
            PortfolioMarketEventChunk::new(
                0,
                vec![
                    PortfolioMarketEvent {
                        at: Timestamp::from_micros(2),
                        source_ordinal: 2,
                        payload: PortfolioMarketEventPayload::Trade(PortfolioTradeEvent {
                            instrument: InstrumentId::new(1),
                            price_ticks: 10_100,
                            quantity: 1,
                            direction: DirectionCaliber(0),
                        }),
                    },
                    PortfolioMarketEvent {
                        at: Timestamp::from_micros(1),
                        source_ordinal: 1,
                        payload: PortfolioMarketEventPayload::Trade(PortfolioTradeEvent {
                            instrument: InstrumentId::new(1),
                            price_ticks: 10_100,
                            quantity: 1,
                            direction: DirectionCaliber(0),
                        }),
                    },
                ],
                2,
                1_000_000,
                1_000_000,
            )
            .is_err()
        );
    }

    #[test]
    fn portfolio_t4_market_manifest_capability_and_chunk_roster_exact() {
        let at = Timestamp::from_micros(1);
        let date = Date::from_timestamp(&at);
        let window = DateRange::new(date, date).unwrap();
        let declared = PortfolioReconstructionSegmentDecl::new(
            window,
            PortfolioBookReconstructionDecl::DepthSnapshot10,
        )
        .unwrap();
        let trading_date = TradingDate::from_days(date.days() as u64);
        let resolved = PortfolioResolvedReconstructionSegment::new(
            &declared,
            "local-cn-tick".into(),
            "SSE".into(),
            "equity".into(),
            trading_date,
            Some(trading_date),
            PortfolioIncrementalOrderingKind::SnapshotAtomic,
            "s".repeat(64),
            None,
        )
        .unwrap();
        let chunk = PortfolioMarketEventChunk::new(
            0,
            vec![PortfolioMarketEvent {
                at,
                source_ordinal: 1,
                payload: PortfolioMarketEventPayload::DepthSnapshot(PortfolioDepth10 {
                    instrument: InstrumentId::new(1),
                    bids: vec![(10_000, 100)],
                    asks: vec![(10_100, 100)],
                    previous_close_ticks: 9_900,
                }),
            }],
            1,
            1_000_000,
            1_000_000,
        )
        .unwrap();
        let owner = PortfolioMarketReplaySnapshot::from_chunks(
            "q".repeat(64),
            "local-cn-tick".into(),
            "cn-tick".into(),
            "c".repeat(64),
            vec![(
                "20170101/600000.SH/snapshots.parquet".into(),
                "p".repeat(64),
            )],
            DataVersion::new(DatasetHandle::new(1), &"d".repeat(64), at),
            "k".repeat(64),
            2,
            window,
            vec![InstrumentId::new(1)],
            vec![resolved],
            10_000,
            &[chunk],
            1_000_000,
            1_000_000,
        )
        .unwrap();
        owner.validate_owner().unwrap();
        assert_eq!(owner.event_count(), 1);
        assert_eq!(owner.chunks().len(), 1);
        assert_eq!(owner.id().as_str(), owner.deterministic_fingerprint());

        let incremental = PortfolioReconstructionSegmentDecl::new(
            window,
            PortfolioBookReconstructionDecl::IncrementalL2,
        )
        .unwrap();
        assert!(
            PortfolioResolvedReconstructionSegment::new(
                &incremental,
                "local-cn-tick".into(),
                "SSE".into(),
                "equity".into(),
                trading_date,
                Some(trading_date),
                PortfolioIncrementalOrderingKind::SnapshotAtomic,
                "s".repeat(64),
                Some("r".repeat(64)),
            )
            .is_err(),
            "snapshot-only epochs cannot be relabeled incremental"
        );
        PortfolioResolvedReconstructionSegment::new(
            &incremental,
            "complete-file-mbp".into(),
            "GENERIC".into(),
            "perpetual".into(),
            trading_date,
            Some(trading_date),
            PortfolioIncrementalOrderingKind::CompleteFileOrdinal,
            "s".repeat(64),
            Some("r".repeat(64)),
        )
        .unwrap();
    }
}
