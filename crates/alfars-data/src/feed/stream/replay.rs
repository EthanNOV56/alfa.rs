//! `Feed` container, `MarketFeed` trait, subscription/replay lifecycle, and event decoding (L1).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

use alfars_core::time::{DateRange, Timestamp, VisibilityCtx};

use crate::panel::dataspec::spec_types::SessionClock;
use crate::schema::gateway::Gateway;
use crate::schema::registry::DatasetRegistry;
use crate::schema::types::*;
use crate::storage::archive::Archive;

// ---------------------------------------------------------------------------
// §1.1 handles
// ---------------------------------------------------------------------------

pub struct Feed {
    pub(super) registry: DatasetRegistry,
    pub(super) gateway: Gateway,
    pub(super) sources: HashMap<SourceId, Box<dyn DataSource>>,
    pub(super) next_source: u64,
    /// cr-064: ingest supply scope (the declared [[instrument.symbols]]
    /// set) — row-level membership filter on the symbol column, the
    /// generalized form of the retired cr-057beta single-symbol binding
    /// filter. None/empty = no scope (whole-table loads).
    pub(super) supply: Option<HashSet<String>>,
    pub events: RwLock<Vec<(DatasetHandle, FeedEvent)>>,
    pub(super) states: RwLock<Vec<SubscriptionState>>,
    pub(super) manual: Option<SourceId>,
    /// cr-050: event-face archive (None until assembled via `with_archive`);
    /// replay storage branch reads through it. cr-057alpha: held shared
    /// (`Arc`) — the Pool borrows the same archive while the Feed owns it,
    /// so `stitch_composite` wiring keeps both in one scope.
    pub(super) archive: Option<Arc<Archive>>,
    /// Optional exchange session clock for session-window visibility gating.
    pub(super) session_clock: Option<SessionClock>,
}

/// Unified streaming and historical-replay market-feed port.
///
/// Implemented by `Feed` (and live/paper adapters) so research replay,
/// pseudo-prod watermark streaming, and prod ingestion share one contract.
pub trait MarketFeed: Send {
    fn subscribe(&mut self, list: &SubscriptionList) -> Result<FeedStream, DataError>;
    fn replay(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        window: DateRange,
    ) -> Result<FeedStream, DataError>;
    fn session_clock(&self) -> Option<&SessionClock>;
}

impl Feed {
    pub fn new(registry: &DatasetRegistry, gateway: &Gateway) -> Self {
        Self {
            registry: registry.clone(),
            gateway: gateway.clone(),
            sources: HashMap::new(),
            next_source: 1,
            supply: None,
            events: RwLock::new(Vec::new()),
            states: RwLock::new(Vec::new()),
            manual: None,
            archive: None,
            session_clock: None,
        }
    }

    /// Attach an exchange `SessionClock` to this feed for session-window visibility checks.
    pub fn with_session_clock(mut self, clock: SessionClock) -> Self {
        self.session_clock = Some(clock);
        self
    }

    /// Return the configured exchange `SessionClock`, if any.
    pub fn session_clock(&self) -> Option<&SessionClock> {
        self.session_clock.as_ref()
    }

    /// cr-050: bind the event-face archive for replay/event streaming.
    pub fn with_archive(mut self, archive: Archive) -> Self {
        self.archive = Some(Arc::new(archive));
        self
    }

    /// cr-064: declare the ingest supply scope (whole-table sources load
    /// only the declared symbols' rows; byte-exact membership, no
    /// normalization — the retired single-binding filter generalized).
    pub fn with_supply_scope(mut self, symbols: Vec<String>) -> Self {
        self.supply = Some(symbols.into_iter().collect());
        self
    }

    /// cr-052: the event-archive current version for a dataset (None when
    /// no event archive exists — the single-source version for I-30
    /// bindings; callers fail-closed on None).
    pub fn archive_current_version(&self, dataset: &DatasetHandle) -> Option<DataVersion> {
        self.archive
            .as_ref()
            .and_then(|a| a.try_current_version(dataset))
    }

    /// cr-057alpha: shared archive handle — the Pool borrows the archive
    /// while the Feed owns it, so stitch wiring (pool + feed in one scope)
    /// works off an `Arc` copy; also lets stitch tests re-version members
    /// after the feed owns the archive. The production consumer is the
    /// batch-3 from_config assembly (Pool built off the same Arc as the
    /// Feed).
    pub fn archive_arc(&self) -> Option<Arc<Archive>> {
        self.archive.clone()
    }

    pub fn source_is_single_file_panel(&self, source: &SourceId) -> bool {
        self.sources
            .get(source)
            .is_some_and(|s| s.is_single_file_panel())
    }
}

// ---------------------------------------------------------------------------
// §3.1 Feed
// ---------------------------------------------------------------------------

impl Feed {
    pub fn subscribe(&mut self, list: &SubscriptionList) -> Result<FeedStream, DataError> {
        let Some((_, src)) = self.sources.iter_mut().find(|(_, src)| {
            src.capabilities()
                .capabilities
                .contains(&Capability::Stream)
        }) else {
            return Err(DataError::UnsupportedCapability {
                source: SourceId(0),
                capability: Capability::Stream,
            });
        };
        let stream = src.subscribe(list)?;
        let mut states = self.states.write().map_err(|_| DataError::Internal {
            reason: "feed subscription states lock poisoned".to_string(),
        })?;
        for instrument in &list.entries {
            states.push(SubscriptionState {
                instrument: *instrument,
                state: SubState::Active,
                at: Timestamp::from_micros(0),
            });
        }
        Ok(stream)
    }

    /// cr-055: replay is a pub data egress — the visibility ctx is mandatory
    /// and is threaded through to `Archive::event_stream` (supply chain:
    /// ingest → replay → event_stream, all three carry the ctx); the memory
    /// fallback branch applies the same mechanical filter.
    pub fn replay(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        window: DateRange,
    ) -> Result<FeedStream, DataError> {
        // cr-050 storage branch: event-face archive (already-gated events);
        // datasets without an event archive fall back to the memory path.
        if let Some(archive) = &self.archive
            && archive.has_event_archive(dataset)
        {
            return archive.event_stream(ctx, dataset, window);
        }
        let events = self.events.read().map_err(|_| DataError::Internal {
            reason: "feed events lock poisoned".to_string(),
        })?;
        let stream = FeedStream::new();
        // Source-order contract (cr-050 v12): no re-sorting — assert
        // non-decreasing `at`, out of order = DataError.
        let mut prev_at: Option<u64> = None;
        for (ds, event) in events.iter() {
            if ds != dataset {
                continue;
            }
            if let FeedEvent::Bar { bar, .. } = event
                && !bar.closed
            {
                continue;
            }
            let at = event_timestamp(event);
            if let Some(p) = prev_at
                && at.micros() < p
            {
                return Err(DataError::Storage {
                    stage: "replay-order".to_string(),
                    reason: "events out of order (corrupt or tampered)".to_string(),
                });
            }
            prev_at = Some(at.micros());
            if !ctx.admits(at) {
                continue;
            }
            let Ok(date) = at.date_in(alfars_core::time::MarketTz::Utc) else {
                continue;
            };
            if date >= window.start() && date <= window.end() {
                stream.push(event.clone());
            }
        }
        Ok(stream)
    }

    pub fn import_manual(&mut self, batch: ManualBatch) -> Result<IngestReceipt, DataError> {
        let Some(source) = self.manual else {
            return Err(DataError::UnsupportedCapability {
                source: SourceId(0),
                capability: Capability::ManualEntry,
            });
        };
        let raw = RawBatch {
            source,
            rows: RawRows::Text(
                batch
                    .rows
                    .iter()
                    .map(|r| RawRow {
                        fields: r.fields.clone(),
                    })
                    .collect(),
            ),
            received_at: batch.imported_at,
            encoding_applied: true,
        };
        let calendar = CalendarFacts {
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            market: "CN".to_string(),
            days: vec![],
            published_at: batch.imported_at,
        };
        let outcome = self.gateway.check(&raw, &batch.schema, &calendar);
        if outcome.verdict == Disposition::Rejected {
            return Err(DataError::Internal {
                reason: "gateway rejected manual batch".to_string(),
            });
        }
        Ok(IngestReceipt {
            version: DataVersion {
                dataset: DatasetHandle(0),
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: String::new(),
                created_at: batch.imported_at,
                supersedes: None,
            },
            marks: outcome.marks,
        })
    }

    pub fn register_source(&mut self, source: Box<dyn DataSource>) -> Result<SourceId, DataError> {
        let caps = source.capabilities();
        if caps.capabilities.is_empty() {
            return Err(DataError::Internal {
                reason: "source declares no capabilities".to_string(),
            });
        }
        // cr-050: file-based sources validate their layout contract here
        // (fail-fast; no scan/guess fallback).
        source.validate()?;
        let id = SourceId(self.next_source);
        self.next_source += 1;
        if caps.capabilities.contains(&Capability::ManualEntry) {
            self.manual = Some(id);
        }
        self.sources.insert(id, source);
        Ok(id)
    }

    /// Read-only, crate-internal projection used by the corpus carrier to
    /// prove that a stable source roster describes the source that was
    /// actually registered.  It deliberately exposes neither the source map
    /// nor a mutation channel.
    pub fn inspect_source_capabilities(
        &self,
        source: SourceId,
    ) -> Result<SourceCapabilities, DataError> {
        self.sources
            .get(&source)
            .map(|registered| registered.capabilities())
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                key: format!("{source:?}"),
            })
    }

    /// True if `source` retains an intact string column addressable by `col_name` (AF-130).
    pub fn has_string_column(&self, source: SourceId, col_name: &str) -> bool {
        self.sources
            .get(&source)
            .is_some_and(|registered| registered.has_string_column(col_name))
    }

    /// String column names retained by `source` (AF-130).
    pub fn string_column_names(&self, source: SourceId) -> Vec<String> {
        self.sources
            .get(&source)
            .map(|registered| registered.string_column_names())
            .unwrap_or_default()
    }

    /// Look up exact original string values for `(date, symbol)` pairs on `source` (AF-130).
    pub fn string_column_panel(
        &self,
        source: SourceId,
        col_name: &str,
        dates: &[chrono::NaiveDate],
        codes: &[String],
    ) -> Result<Vec<Option<String>>, DataError> {
        let registered = self
            .sources
            .get(&source)
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                key: format!("{source:?}"),
            })?;
        registered.string_column_panel(col_name, dates, codes)
    }
}

impl MarketFeed for Feed {
    fn subscribe(&mut self, list: &SubscriptionList) -> Result<FeedStream, DataError> {
        Feed::subscribe(self, list)
    }

    fn replay(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        window: DateRange,
    ) -> Result<FeedStream, DataError> {
        Feed::replay(self, ctx, dataset, window)
    }

    fn session_clock(&self) -> Option<&SessionClock> {
        Feed::session_clock(self)
    }
}

use crate::schema::types::event_timestamp;

pub(super) fn clean_batch_to_events(
    dataset: &DatasetHandle,
    batch: &CleanBatch,
) -> Vec<(DatasetHandle, FeedEvent)> {
    let at = batch
        .marks
        .first()
        .map(|m| m.at)
        .unwrap_or(Timestamp::from_micros(0));
    let rows = match &batch.rows {
        CleanRows::Numeric(rows) => rows.clone(),
        CleanRows::Typed(rows) => rows
            .iter()
            .map(|r| CleanRow {
                instrument: r.instrument.unwrap_or(InstrumentId(0)), // DEBT-038: instrument resolution must hard-error (DEBT-037/038)
                fields: r
                    .values
                    .iter()
                    .filter_map(|(f, v)| match v {
                        TypedValue::Number(n) => Some((f.clone(), *n)),
                        TypedValue::Integer(i) => Some((f.clone(), *i as f64)),
                        _ => None,
                    })
                    .collect(),
                missing: r.missing.clone(),
            })
            .collect(),
    };
    rows.into_iter()
        .map(|row| {
            let close = row
                .fields
                .iter()
                .find(|(f, _)| f.as_str().ends_with("close") || f.as_str().ends_with("last"))
                .map(|(_, v)| *v)
                .unwrap_or(f64::NAN);
            let bar = Bar {
                instrument: row.instrument,
                open: close,
                high: close,
                low: close,
                close,
                volume: 0.0, // DEBT-038: bar volume/amount must not be fabricated as 0.0
                amount: 0.0,
                open_at: at,
                close_at: at,
                components: vec![TradePhase::Continuous],
                closed: true,
                mark: None,
            };
            (
                *dataset,
                FeedEvent::Bar {
                    bar,
                    source: SourceId(0),
                    mark: None,
                },
            )
        })
        .collect()
}

/// cr-050 F-11: CleanRows::Typed → FeedEvent::Trade (tick archive write path).
/// Field picks mirror `raw_batch_to_trade_events`; instrument resolution is
/// a hard error (DEBT-037/038 — never falls back to InstrumentId(0)).
pub fn clean_rows_to_trade_events(
    batch: &CleanBatch,
    source: SourceId,
    exchange_offset_micros: Option<i64>,
) -> Result<Vec<FeedEvent>, DataError> {
    let CleanRows::Typed(rows) = &batch.rows else {
        return Err(DataError::Internal {
            reason: "trade archive conversion requires typed rows".to_string(),
        });
    };
    let pick = |needle: &str, row: &TypedCleanRow| -> Result<(String, f64), DataError> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str().to_lowercase().contains(needle))
            .and_then(|(f, v)| match v {
                TypedValue::Number(n) => Some((f.as_str().to_string(), *n)),
                TypedValue::Integer(i) => Some((f.as_str().to_string(), *i as f64)),
                _ => None,
            })
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: needle.to_string(),
            })
    };
    let pick_exact_text = |name: &str, row: &TypedCleanRow| -> Option<String> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str() == name)
            .and_then(|(_, v)| match v {
                TypedValue::Text(t) => Some(t.clone()),
                _ => None,
            })
    };
    let mut events = Vec::with_capacity(rows.len());
    for row in rows {
        let (_, price) = pick("price", row)?;
        let (_, volume) = pick("volume", row)?;
        let (_, time) = pick("time", row)?;
        // Instrument resolution mirrors raw_batch_to_trade_events
        // (DEBT-037/038 G3): explicit row instrument, else partition
        // `symbol` / exact `code` column; `trade_code` is a cancel marker,
        // never an instrument; unresolvable = hard error.
        let code = pick_exact_text("symbol", row)
            .or_else(|| pick_exact_text("code", row))
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: "symbol/code (instrument)".to_string(),
            })?;
        // Time caliber mirrors raw_batch_to_trade_events (cr-050 N-18):
        // epoch micros/millis/seconds are self-contained true UTC;
        // time-of-day (ms) combines with the partition `trade_date` and
        // re-bases to true UTC by the declared market offset (A15).
        // DEBT-057: night sessions need the session table.
        let micros = if time >= 1e15 {
            time as u64
        } else if time >= 1e12 {
            (time * 1e3) as u64
        } else if time >= 1e9 {
            (time * 1e6) as u64
        } else {
            let (_, date) = pick("trade_date", row)?;
            let yyyymmdd = date as i64;
            let midnight = Timestamp::from_civil_utc(
                (yyyymmdd / 10000) as i32,
                ((yyyymmdd / 100) % 100) as u8,
                (yyyymmdd % 100) as u8,
                0,
                0,
                0,
                0,
            )
            .ok_or_else(|| DataError::Internal {
                reason: format!("unparseable trade_date {yyyymmdd}"),
            })?;
            let naive = midnight.micros() as i64 + (time * 1e3) as i64;
            (naive - exchange_offset_micros.unwrap_or(0)) as u64
        };
        // DEBT-037/038: resolution must hard-error, never default to 0.
        let instrument = row
            .instrument
            .unwrap_or_else(|| crate::storage::sources::stable_instrument_id(&code));
        events.push(FeedEvent::Trade {
            tick: TradeTick {
                instrument,
                price,
                volume,
                at: Timestamp::from_micros(micros),
                direction: DirectionCaliber(0),
                bust: false,
            },
            source,
            mark: None,
        });
    }
    Ok(events)
}
