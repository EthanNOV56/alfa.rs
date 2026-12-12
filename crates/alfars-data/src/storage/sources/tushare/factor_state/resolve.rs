//! Daily tradable-state axis validation, suspension/limit decoders, and listing-date loaders (L1).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

use alfars_core::time::{Date, TradingDate};
use arrow::array::{Array, Float64Array, Int64Array, LargeStringArray, StringArray};
use arrow::record_batch::RecordBatch;
use chrono::Datelike;

use super::super::pit_helpers;
use super::types::{
    DailyTradableState, HistoricalListingDate, HistoricalListingSnapshot, MarketTradableState,
    ParticipationState, PublishedLimitObservation, PublishedLimitSide, PublishedLimitSnapshot,
    StateBenchmark, TerminalEvidenceSource, TerminalEvidenceUnavailableReason, payload_hash,
    state_error, state_resource, state_vec,
};
use crate::storage::sources::tushare::hive::{partition_file, read_parquet};
use crate::{DataError, Sha256Hasher};

impl DailyTradableState {
    pub fn validate_axes(&self) -> Result<(), DataError> {
        self.input_version.validate_code_history()?;
        if self.security_code_history != self.input_version.security_code_history {
            return Err(state_error(
                "daily state/input code-history context differs",
            ));
        }
        if self.schema_version != "daily-tradable-state.v1"
            || !matches!(
                self.state_rule_version.as_str(),
                "cn-listed-stock-state.v1"
                    | "cn-listed-stock-state.v2"
                    | "cn-listed-stock-state.v3"
                    | "cn-listed-stock-state.v4"
                    | "cn-listed-stock-state.v5"
                    | "cn-listed-stock-state.v6"
            )
            || self.market != "CN"
            || self.frequency_code != "1d"
        {
            return Err(state_error("unsupported daily tradable-state declaration"));
        }
        match (
            &self.security_code_history,
            self.state_rule_version.as_str(),
        ) {
            (Some(context), "cn-listed-stock-state.v6") => {
                context.validate()?;
                if context.source_name() != self.input_version.calendar.source_name
                    || context.run_cutoff_micros() != self.input_version.as_of_micros
                    || context.source_name() != self.limit_source.source_name
                    || context.run_cutoff_micros() != self.limit_source.run_cutoff_micros
                    || context.profiles().iter().any(|profile| {
                        self.instruments
                            .contains(&crate::storage::sources::stable_instrument_id(
                                profile.previous_symbol(),
                            ))
                    })
                {
                    return Err(state_error("daily state code-history context/axis differs"));
                }
            }
            (None, version) if version != "cn-listed-stock-state.v6" => {}
            _ => {
                return Err(state_error(
                    "code-history evidence does not match state rule",
                ));
            }
        }
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| state_error("daily tradable-state D*N overflow"))?;
        if self.cells.len() != cells
            || self.published_limits.len() != cells
            || self.decision_cutoffs.len() != self.dates.len()
        {
            return Err(state_error("daily tradable-state axis/shape mismatch"));
        }
        if !self.dates.windows(2).all(|pair| pair[0] < pair[1])
            || !self.instruments.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(state_error("daily tradable-state axes must be canonical"));
        }
        for cell in &self.cells {
            if cell.market.is_none()
                && cell.participation != ParticipationState::OutsideParticipation
            {
                return Err(state_error(
                    "missing market state is legal only outside participation",
                ));
            }
        }
        if self.limit_source.source_name.trim().is_empty()
            || self.limit_source.product != "stk_limit"
            || self.limit_source.content_fingerprint.trim().is_empty()
            || self.limit_source.run_cutoff_micros == 0
            || self.limit_source.source_configuration_fingerprint
                != source_configuration_fingerprint(
                    &self.limit_source.source_name,
                    self.limit_source.source_schema_major,
                    self.limit_source.source_schema_minor,
                )?
        {
            return Err(state_error("published-limit snapshot is invalid"));
        }
        match (&self.listing_source, self.state_rule_version.as_str()) {
            (
                Some(source),
                "cn-listed-stock-state.v3"
                | "cn-listed-stock-state.v4"
                | "cn-listed-stock-state.v5"
                | "cn-listed-stock-state.v6",
            ) => {
                let observed = pit_helpers::observed_at_micros(&source.observed_at)?;
                let cutoff = pit_helpers::compact_cutoff(source.run_cutoff_micros)?;
                if source.source_name != self.limit_source.source_name
                    || source.source_name != self.input_version.calendar.source_name
                    || source.run_cutoff_micros != self.input_version.as_of_micros
                    || source.run_cutoff_micros != self.limit_source.run_cutoff_micros
                    || source.observed_at.len() != 25
                    || observed == 0
                    || source.observed_at > cutoff
                    || source.content_fingerprint.len() != 64
                    || !source
                        .content_fingerprint
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    return Err(state_error("PIT listing snapshot is invalid"));
                }
            }
            (None, "cn-listed-stock-state.v1" | "cn-listed-stock-state.v2") => {}
            _ => {
                return Err(state_error(
                    "listing snapshot does not match state rule version",
                ));
            }
        }
        match (
            &self.historical_listing_source,
            self.state_rule_version.as_str(),
        ) {
            (Some(source), "cn-listed-stock-state.v5" | "cn-listed-stock-state.v6") => {
                let observed = i64::try_from(source.latest_observation_micros)
                    .ok()
                    .and_then(chrono::DateTime::from_timestamp_micros)
                    .ok_or_else(|| state_error("historical listing observation is invalid"))?;
                if source.source_name != self.limit_source.source_name
                    || source.product != "bak_basic"
                    || source.run_cutoff_micros != self.input_version.as_of_micros
                    || source.latest_observation_micros == 0
                    || source.latest_observation_micros > source.run_cutoff_micros
                    || source.content_fingerprint.len() != 64
                    || !source
                        .content_fingerprint
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                    || source.dates.is_empty()
                    || !source
                        .dates
                        .windows(2)
                        .all(|w| w[0].instrument < w[1].instrument)
                {
                    return Err(state_error("historical listing snapshot is invalid"));
                }
                let mut symbols = BTreeSet::new();
                for record in &source.dates {
                    let listed = chrono::NaiveDate::from_ymd_opt(1970, 1, 1)
                        .and_then(|epoch| {
                            epoch.checked_add_days(chrono::Days::new(
                                record.listing_date.days() as u64
                            ))
                        })
                        .ok_or_else(|| state_error("historical listing civil date is invalid"))?;
                    let column =
                        self.instruments
                            .binary_search(&record.instrument)
                            .map_err(|_| {
                                state_error("historical listing instrument is outside state axis")
                            })?;
                    if listed > observed.date_naive()
                        || record.symbol.len() != 9
                        || !record.symbol.as_bytes()[..6].iter().all(u8::is_ascii_digit)
                        || ![".SH", ".SZ", ".BJ"]
                            .iter()
                            .any(|suffix| record.symbol.ends_with(suffix))
                        || crate::storage::sources::stable_instrument_id(&record.symbol)
                            != record.instrument
                        || !symbols.insert(&record.symbol)
                    {
                        return Err(state_error(
                            "historical listing date/symbol binding is invalid",
                        ));
                    }
                    for (row, date) in self.dates.iter().enumerate() {
                        let index = row * self.instruments.len() + column;
                        let cell = &self.cells[index];
                        if cell.market == Some(MarketTradableState::Delisted)
                            || matches!(
                                self.published_limits[index].observation,
                                PublishedLimitObservation::NotRequiredDelisted { .. }
                            )
                            || (*date < TradingDate::from(record.listing_date)
                                && (cell.participation != ParticipationState::OutsideParticipation
                                    || cell.market.is_some()))
                        {
                            return Err(state_error(
                                "historical listing cannot establish terminal or pre-listing participation",
                            ));
                        }
                    }
                }
            }
            (None, version) if version != "cn-listed-stock-state.v5" => {}
            _ => {
                return Err(state_error(
                    "historical listing snapshot does not match state rule version",
                ));
            }
        }
        if !matches!(
            self.mandatory_exit_source,
            TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ) || !matches!(
            self.terminal_recovery_source,
            TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ) || !self.delisting_evidence.is_empty()
        {
            return Err(state_error(
                "Phase-One terminal sources must be fixed unavailable with empty evidence",
            ));
        }
        for (index, cell) in self.published_limits.iter().enumerate() {
            let expected_date = self.dates[index / self.instruments.len()];
            let expected_instrument = self.instruments[index % self.instruments.len()];
            if cell.date != expected_date || cell.instrument != expected_instrument {
                return Err(state_error(
                    "daily tradable-state published-limit cell axis mismatch",
                ));
            }
            match &cell.observation {
                PublishedLimitObservation::Published { up, down } => {
                    up.validate()?;
                    down.validate()?;
                    if let (Some(up), Some(down)) = (up.bound(), down.bound())
                        && down >= up
                    {
                        return Err(state_error("published positive bounds are unordered"));
                    }
                }
                PublishedLimitObservation::NotRequiredOutsideParticipation
                    if self.cells[index].participation
                        == ParticipationState::OutsideParticipation => {}
                PublishedLimitObservation::NotRequiredOutsideParticipation => {
                    return Err(state_error(
                        "missing published limits are legal only outside participation",
                    ));
                }
                PublishedLimitObservation::NotRequiredDelisted { delist_date } => {
                    let valid_date = chrono::NaiveDate::from_ymd_opt(1970, 1, 1)
                        .and_then(|epoch| {
                            epoch.checked_add_days(chrono::Days::new(delist_date.days() as u64))
                        })
                        .is_some();
                    if !matches!(
                        self.state_rule_version.as_str(),
                        "cn-listed-stock-state.v3"
                            | "cn-listed-stock-state.v4"
                            | "cn-listed-stock-state.v5"
                            | "cn-listed-stock-state.v6"
                    ) || self.cells[index].market != Some(MarketTradableState::Delisted)
                        || !valid_date
                        || TradingDate::from(*delist_date) > expected_date
                    {
                        return Err(state_error(
                            "terminal limit absence lacks effective Delisted state",
                        ));
                    }
                }
                PublishedLimitObservation::NotRequiredSuspended => {
                    if !matches!(
                        self.state_rule_version.as_str(),
                        "cn-listed-stock-state.v4"
                            | "cn-listed-stock-state.v5"
                            | "cn-listed-stock-state.v6"
                    ) || self.cells[index].market != Some(MarketTradableState::Suspended)
                    {
                        return Err(state_error(
                            "suspended limit absence requires V4 Suspended state",
                        ));
                    }
                }
            }
        }
        if self.computed_payload_fingerprint()? != self.payload_fingerprint {
            return Err(state_error("daily tradable-state fingerprint mismatch"));
        }
        Ok(())
    }
}

pub(super) fn cell_str<'a>(batch: &'a RecordBatch, name: &str, row: usize) -> Option<&'a str> {
    let column = batch.column_by_name(name)?;
    if column.is_null(row) {
        return None;
    }
    if let Some(values) = column.as_any().downcast_ref::<StringArray>() {
        return Some(values.value(row));
    }
    column
        .as_any()
        .downcast_ref::<LargeStringArray>()
        .map(|values| values.value(row))
}

pub(super) fn cell_f64(batch: &RecordBatch, name: &str, row: usize) -> Option<f64> {
    let column = batch.column_by_name(name)?;
    if column.is_null(row) {
        return None;
    }
    column
        .as_any()
        .downcast_ref::<Float64Array>()
        .map(|values| values.value(row))
}

pub(super) fn cell_i64(batch: &RecordBatch, name: &str, row: usize) -> Option<i64> {
    let column = batch.column_by_name(name)?;
    if column.is_null(row) {
        return None;
    }
    column
        .as_any()
        .downcast_ref::<Int64Array>()
        .map(|values| values.value(row))
}

pub(super) fn parquet(path: &std::path::Path, role: &str) -> Result<RecordBatch, DataError> {
    read_parquet(path).map_err(|error| {
        state_error(format!(
            "{role} parquet read failed at {}: {error}",
            path.display()
        ))
    })
}

pub(super) fn update_file_hash(
    hasher: &mut Sha256Hasher,
    path: &Path,
    role: &str,
) -> Result<(), DataError> {
    hasher.update(role.as_bytes());
    if !path.exists() {
        return Err(state_error(format!(
            "required {role} partition is missing at {}",
            path.display()
        )));
    }
    let mut file = std::fs::File::open(path).map_err(|error| {
        state_error(format!(
            "cannot open {role} authority file {}: {error}",
            path.display()
        ))
    })?;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(|error| {
            state_error(format!(
                "cannot hash {role} authority file {}: {error}",
                path.display()
            ))
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(())
}

pub(super) fn source_configuration_fingerprint(
    source_name: &str,
    source_schema_major: u32,
    source_schema_minor: u32,
) -> Result<String, DataError> {
    payload_hash(&(
        "tushare-source-config.v1",
        source_name,
        "tushare",
        "stk_limit",
        source_schema_major,
        source_schema_minor,
    ))
}

pub(super) fn published_limit_snapshot(
    root: &Path,
    source_name: &str,
    dates: &[TradingDate],
    run_cutoff_micros: u64,
) -> Result<PublishedLimitSnapshot, DataError> {
    const SOURCE_SCHEMA_MAJOR: u32 = 1;
    const SOURCE_SCHEMA_MINOR: u32 = 0;
    if source_name.trim().is_empty() || run_cutoff_micros == 0 {
        return Err(state_error(
            "published-limit snapshot requires source name and positive run cutoff",
        ));
    }
    let mut hasher = Sha256Hasher::new();
    hasher.update(b"published-limit-snapshot.v1");
    hasher.update(source_name.as_bytes());
    hasher.update(b"stk_limit");
    let hive = root.join("hive");
    for date in dates {
        let naive = alfars_core::time::Date::try_from(*date)
            .and_then(chrono::NaiveDate::try_from)
            .map_err(|e| state_error(e.to_string()))?;
        let ymd = format!("{:04}{:02}{:02}", naive.year(), naive.month(), naive.day());
        hasher.update(ymd.as_bytes());
        let limit_path = partition_file(&hive, "stk_limit", "trade_date", &ymd)
            .map_err(|e| state_error(e.to_string()))?;
        update_file_hash(&mut hasher, &limit_path, "stk_limit")?;
    }
    Ok(PublishedLimitSnapshot {
        source_name: source_name.to_string(),
        source_configuration_fingerprint: source_configuration_fingerprint(
            source_name,
            SOURCE_SCHEMA_MAJOR,
            SOURCE_SCHEMA_MINOR,
        )?,
        product: "stk_limit".into(),
        source_schema_major: SOURCE_SCHEMA_MAJOR,
        source_schema_minor: SOURCE_SCHEMA_MINOR,
        run_cutoff_micros,
        content_fingerprint: hasher.finalize_hex(),
    })
}

pub(super) fn trading_day_micros(
    date: TradingDate,
    hour: u64,
    minute: u64,
) -> Result<u64, DataError> {
    const DAY_MICROS: u64 = 86_400_000_000;
    const HOUR_MICROS: u64 = 3_600_000_000;
    const MINUTE_MICROS: u64 = 60_000_000;
    date.days()
        .checked_mul(DAY_MICROS)
        .and_then(|base| base.checked_add(hour.checked_mul(HOUR_MICROS)?))
        .and_then(|base| base.checked_add(minute.checked_mul(MINUTE_MICROS)?))
        .ok_or_else(|| state_error("daily publication/cutoff timestamp overflow"))
}

pub(super) fn published_observation(
    up: f64,
    down: f64,
) -> Result<PublishedLimitObservation, DataError> {
    let up = PublishedLimitSide::from_source(up)?;
    let down = PublishedLimitSide::from_source(down)?;
    if let (Some(up), Some(down)) = (up.bound(), down.bound())
        && down >= up
    {
        return Err(state_error("published positive bounds are unordered"));
    }
    Ok(PublishedLimitObservation::Published { up, down })
}

pub(super) fn clock_seconds(value: &str) -> Result<u32, DataError> {
    let parts = value.split(':').collect::<Vec<_>>();
    if !(2..=3).contains(&parts.len()) {
        return Err(state_error(format!(
            "invalid suspend_timing clock {value:?}"
        )));
    }
    let hour = parts[0]
        .parse::<u32>()
        .map_err(|error| state_error(format!("invalid suspend hour {value:?}: {error}")))?;
    let minute = parts[1]
        .parse::<u32>()
        .map_err(|error| state_error(format!("invalid suspend minute {value:?}: {error}")))?;
    let second = if parts.len() == 3 {
        parts[2]
            .parse::<u32>()
            .map_err(|error| state_error(format!("invalid suspend second {value:?}: {error}")))?
    } else {
        0
    };
    if hour > 23 || minute > 59 || second > 59 {
        return Err(state_error(format!(
            "out-of-range suspend_timing clock {value:?}"
        )));
    }
    Ok(hour * 3_600 + minute * 60 + second)
}

pub(super) fn timing_blocks_benchmark(
    timing: &str,
    state_benchmark: StateBenchmark,
) -> Result<bool, DataError> {
    const OPEN_BENCHMARK: u32 = 9 * 3_600 + 30 * 60;
    const CLOSE_BENCHMARK: u32 = 15 * 3_600;
    let benchmark = match state_benchmark {
        StateBenchmark::Open => OPEN_BENCHMARK,
        StateBenchmark::Close => CLOSE_BENCHMARK,
    };
    let mut blocked = false;
    for interval in timing.split(',') {
        let (start_raw, end_raw) = interval
            .split_once('-')
            .ok_or_else(|| state_error(format!("invalid suspend_timing interval {interval:?}")))?;
        let start = clock_seconds(start_raw)?;
        if end_raw.is_empty() {
            // CR-203: open-ended intraday suspension ("HH:MM-" / "HH:MM:SS-"),
            // e.g. 000078.SZ 20150320 "10:30:00-", 000979.SZ 20180828 "10:37-".
            // Covers [start, end-of-day] on the starting session.
            blocked |= start <= benchmark;
            continue;
        }
        let end = clock_seconds(end_raw)?;
        if start > end {
            // CR-203: overnight session-to-next-open suspension (e.g. 603056.SH
            // 20260109 "13:00-9:30"): starts at/before today's close (<= 15:00)
            // and ends at/before next trading day's open (<= 09:30). Covers
            // [start, end-of-day] on the starting session. Post-close reversals
            // (e.g. "15:30-09:30") and ambiguous intraday swaps (end > 09:30)
            // continue to fail closed.
            if start <= CLOSE_BENCHMARK && end <= OPEN_BENCHMARK {
                blocked |= start <= benchmark;
                continue;
            }
            return Err(state_error(format!(
                "reversed suspend_timing interval {interval:?}"
            )));
        }
        blocked |= start <= benchmark && benchmark <= end;
    }
    Ok(blocked)
}

pub(crate) fn suspension_row_blocks_benchmark(
    suspend_type: Option<&str>,
    timing: Option<&str>,
    code: &str,
    ymd: &str,
    state_benchmark: StateBenchmark,
) -> Result<bool, DataError> {
    match suspend_type {
        Some("S") => timing
            .map(|value| timing_blocks_benchmark(value, state_benchmark))
            .transpose()
            .map(|blocked| blocked.unwrap_or(true)),
        Some("R") if timing.is_none() => Ok(false),
        Some("R") => Err(state_error(format!(
            "timed resumption is ambiguous for {code} on {ymd}"
        ))),
        Some(other) => Err(state_error(format!(
            "unknown suspend_type {other:?} for {code} on {ymd}"
        ))),
        None => Err(state_error(format!(
            "missing suspend_type for {code} on {ymd}"
        ))),
    }
}

pub(crate) fn suspension_sets(
    batch: &RecordBatch,
    symbols: &BTreeSet<String>,
    ymd: &str,
    state_benchmark: StateBenchmark,
) -> Result<(BTreeSet<String>, BTreeSet<String>), DataError> {
    let mut suspended = BTreeSet::new();
    let mut resumed = BTreeSet::new();
    for row in 0..batch.num_rows() {
        let Some(code) = cell_str(batch, "ts_code", row) else {
            continue;
        };
        if !symbols.contains(code) {
            continue;
        }
        let timing = cell_str(batch, "suspend_timing", row);
        let suspend_type = cell_str(batch, "suspend_type", row);
        if suspension_row_blocks_benchmark(suspend_type, timing, code, ymd, state_benchmark)? {
            suspended.insert(code.to_string());
        }
        if suspend_type == Some("R") {
            resumed.insert(code.to_string());
        }
    }
    Ok((suspended, resumed))
}

// Called after the shared S/R decoder has validated all selected source rows.
// Only an actual untimed S row establishes whole-day suspension; timed-only
// intervals cannot excuse an absent published price-limit observation.
pub(crate) fn whole_day_suspensions(
    batch: &RecordBatch,
    symbols: &BTreeSet<String>,
) -> BTreeSet<String> {
    let Some(timing) = batch.column_by_name("suspend_timing").filter(|array| {
        matches!(
            array.data_type(),
            arrow::datatypes::DataType::Null
                | arrow::datatypes::DataType::Utf8
                | arrow::datatypes::DataType::LargeUtf8
        )
    }) else {
        return BTreeSet::new();
    };
    (0..batch.num_rows())
        .filter_map(|row| {
            let code = cell_str(batch, "ts_code", row)?;
            (symbols.contains(code)
                && cell_str(batch, "suspend_type", row) == Some("S")
                // Arrow's all-null layout has no physical validity bitmap.
                && (timing.data_type() == &arrow::datatypes::DataType::Null
                    || timing.is_null(row)))
            .then(|| code.to_string())
        })
        .collect()
}

pub(super) fn published_limit_map(
    batch: &RecordBatch,
    symbols: &BTreeSet<String>,
    ymd: &str,
) -> Result<BTreeMap<String, PublishedLimitObservation>, DataError> {
    let mut limits = BTreeMap::new();
    for row in 0..batch.num_rows() {
        let Some(code) = cell_str(batch, "ts_code", row) else {
            return Err(state_error(format!(
                "stk_limit row {row} lacks ts_code on {ymd}"
            )));
        };
        if !symbols.contains(code) {
            continue;
        }
        let up = cell_f64(batch, "up_limit", row)
            .ok_or_else(|| state_error(format!("stk_limit lacks up_limit for {code} on {ymd}")))?;
        let down = cell_f64(batch, "down_limit", row).ok_or_else(|| {
            state_error(format!("stk_limit lacks down_limit for {code} on {ymd}"))
        })?;
        let observation = published_observation(up, down)?;
        if limits.insert(code.to_string(), observation).is_some() {
            return Err(state_error(format!(
                "duplicate stk_limit row for {code} on {ymd}"
            )));
        }
    }
    Ok(limits)
}

pub(super) fn published_limit_for_cell(
    limits: &BTreeMap<String, PublishedLimitObservation>,
    symbol: &str,
    participation: ParticipationState,
    ymd: &str,
) -> Result<PublishedLimitObservation, DataError> {
    match limits.get(symbol) {
        Some(observation) => Ok(observation.clone()),
        None if participation == ParticipationState::OutsideParticipation => {
            Ok(PublishedLimitObservation::NotRequiredOutsideParticipation)
        }
        None => Err(state_error(format!(
            "stk_limit lacks authoritative row for {symbol} on {ymd}"
        ))),
    }
}

pub(super) fn published_limit_with_listing(
    limits: &BTreeMap<String, PublishedLimitObservation>,
    symbol: &str,
    participation: ParticipationState,
    ymd: &str,
    listing: &BTreeMap<String, (i64, Option<i64>)>,
    whole_day_suspended: bool,
) -> Result<PublishedLimitObservation, DataError> {
    if !limits.contains_key(symbol)
        && let Some((_, Some(delisted))) = listing.get(symbol)
        && is_delisted_on(
            ymd.parse()
                .map_err(|error| state_error(format!("invalid trading date: {error}")))?,
            Some(*delisted),
        )
    {
        return Ok(PublishedLimitObservation::NotRequiredDelisted {
            delist_date: listing_civil_date(*delisted)?,
        });
    }
    if !limits.contains_key(symbol)
        && participation == ParticipationState::InUniverse
        && whole_day_suspended
    {
        return Ok(PublishedLimitObservation::NotRequiredSuspended);
    }
    published_limit_for_cell(limits, symbol, participation, ymd)
}

pub fn is_delisted_on(day: i64, delist_date: Option<i64>) -> bool {
    delist_date.is_some_and(|date| day >= date)
}

pub(super) fn listing_civil_date(value: i64) -> Result<Date, DataError> {
    if !(19700101..=99991231).contains(&value) {
        return Err(state_error("listing date is outside supported civil range"));
    }
    Date::from_civil(
        (value / 10_000) as i32,
        ((value / 100) % 100) as u8,
        (value % 100) as u8,
    )
    .ok_or_else(|| state_error("invalid civil listing date"))
}

pub(super) type ListingDates = BTreeMap<String, (i64, Option<i64>)>;

pub(crate) struct ExecutionListings {
    pub dates: ListingDates,
    pub primary_identity: (String, String),
    pub historical: Option<HistoricalListingSnapshot>,
    pub retained_bytes: u64,
    pub peak_bytes: u64,
}

// The supplement is retained twice: entries in the complete listing map and
// records in its immutable source snapshot. The original workspace separately
// covers the missing-symbol set; the scan's found map is a construction owner.
pub(crate) fn execution_listing_supplement_bytes<'a>(
    source_name: &str,
    symbols: impl Iterator<Item = &'a String>,
) -> Result<(u64, u64), DataError> {
    let mut retained = (std::mem::size_of::<HistoricalListingSnapshot>() as u64)
        .checked_add(source_name.len() as u64)
        .and_then(|v| v.checked_add("bak_basic".len() as u64 + 64))
        .ok_or_else(|| state_resource("historical listing snapshot overflow"))?;
    let mut found = 0_u64;
    for symbol in symbols {
        retained = retained
            .checked_add(512 + std::mem::size_of::<HistoricalListingDate>() as u64)
            .and_then(|v| v.checked_add((symbol.len() as u64).checked_mul(3)?))
            .ok_or_else(|| state_resource("historical listing supplement overflow"))?;
        found = found
            .checked_add(512)
            .ok_or_else(|| state_resource("historical listing found-map overflow"))?;
    }
    Ok((retained, found))
}

pub(super) fn execution_listing_primary_bytes(dates: &ListingDates) -> Result<u64, DataError> {
    dates
        .iter()
        .try_fold(256_u64, |sum, (symbol, _)| {
            sum.checked_add(512)?
                .checked_add((symbol.len() as u64).checked_mul(2)?)
        })
        .ok_or_else(|| state_resource("execution listing map overflow"))
}

/// CR-178: the primary cutoff may be its captured fetch observation in coverage;
/// a supplement additionally needs the independently retained research cutoff.
pub(crate) fn execution_listing_dates(
    root: &Path,
    (primary_cutoff, research_cutoff): (&str, Option<u64>),
    source_name: &str,
    symbols: &BTreeSet<String>,
    cap: u64,
    require_current_match: bool,
    code_history: Option<&super::super::security_code_history::SecurityCodeHistory>,
) -> Result<ExecutionListings, DataError> {
    let workspace = (symbols.len() as u64)
        .checked_mul(2048)
        .and_then(|v| v.checked_add(65536))
        .and_then(|v| v.checked_add((source_name.len() as u64).checked_mul(4)?))
        .ok_or_else(|| state_resource("execution listing workspace overflow"))?;
    let grant = cap
        .checked_sub(workspace)
        .ok_or_else(|| state_resource("execution listing workspace exceeds grant"))?;
    let logical = crate::storage::sources::tushare::hive::full_logical_path("stock_basic")
        .map_err(|e| state_error(e.to_string()))?;
    let (_, selected) = crate::storage::sources::tushare::hive::pit_file_as_of(
        &root.join("pit"),
        "stock_basic",
        &logical,
        primary_cutoff,
    )
    .map_err(|e| state_error(e.to_string()))?
    .ok_or_else(|| state_error("stock_basic not observed by execution cutoff"))?;
    let mut staging_hash = Sha256Hasher::new();
    let primary_bound = pit_helpers::inspect_file(
        &selected,
        "execution listing primary PIT",
        &mut staging_hash,
        grant,
    )?;
    // Keep the decoder bound and a separate equally conservative row/map bound
    // live together; current-match equality additionally retains a second batch.
    let mut primary_peak = primary_bound
        .checked_mul(2)
        .ok_or_else(|| state_resource("execution primary listing bound overflow"))?;
    if require_current_match {
        let stock_basic_path =
            crate::storage::sources::tushare::hive::full_product(&root.join("hive"), "stock_basic")
                .map_err(|e| state_error(e.to_string()))?;
        primary_peak = primary_peak
            .checked_add(pit_helpers::inspect_file(
                &stock_basic_path,
                "execution listing current primary",
                &mut staging_hash,
                grant,
            )?)
            .ok_or_else(|| state_resource("execution primary pair bound overflow"))?;
    }
    if primary_peak > grant {
        return Err(state_resource(format!(
            "execution primary listing staging needs {primary_peak}; grant {grant}"
        )));
    }
    let (mut dates, primary_identity) =
        daily_listing_dates(root, primary_cutoff, primary_bound, require_current_match)?;
    if let Some(context) = code_history {
        context.validate_primary_listing_dates(&dates)?;
    }
    let primary_retained = execution_listing_primary_bytes(&dates)?;
    let mut retained = workspace
        .checked_add(primary_retained)
        .ok_or_else(|| state_resource("execution listing retained overflow"))?;
    if retained > cap {
        return Err(state_resource(
            "execution listing retained map exceeds grant",
        ));
    }
    let mut peak_bytes = workspace
        .checked_add(primary_peak)
        .ok_or_else(|| state_resource("execution listing peak overflow"))?;
    let missing: BTreeSet<_> = symbols
        .iter()
        .filter(|s| !dates.contains_key(*s))
        .cloned()
        .collect();
    let historical = if let Some(cutoff_micros) = research_cutoff.filter(|_| !missing.is_empty()) {
        let cutoff = pit_helpers::compact_cutoff(cutoff_micros)?;
        let (supplement_bytes, found_bytes) =
            execution_listing_supplement_bytes(source_name, missing.iter())?;
        let construction = retained
            .checked_add(supplement_bytes)
            .and_then(|v| v.checked_add(found_bytes))
            .ok_or_else(|| state_resource("historical listing construction overflow"))?;
        if construction > cap {
            return Err(state_resource(format!(
                "historical listing construction needs {construction}; grant {cap}"
            )));
        }
        let available = usize::try_from(cap - retained)
            .map_err(|_| state_resource("historical listing grant exceeds usize"))?;
        let (found, content_fingerprint, backup_peak, latest_observation_micros) =
            super::super::backup_listings::scan_listing_dates(root, &cutoff, available, |s| {
                missing.contains(s)
            })?;
        if latest_observation_micros == 0 || latest_observation_micros > cutoff_micros {
            return Err(state_error(
                "historical listing observation exceeds research cutoff or is absent",
            ));
        }
        peak_bytes = peak_bytes.max(
            retained
                .checked_add(backup_peak as u64)
                .ok_or_else(|| state_resource("historical listing peak overflow"))?,
        );
        peak_bytes = peak_bytes.max(construction);
        let mut records = state_vec(missing.len(), "historical listing records")?;
        if records.capacity() > missing.len() {
            return Err(state_resource(
                "historical listing record capacity exceeds admission",
            ));
        }
        for symbol in missing {
            let listed = found.get(&symbol).copied().ok_or_else(|| {
                state_error(format!(
                    "stock_basic and bak_basic lack listing date for {symbol}"
                ))
            })?;
            records.push(HistoricalListingDate {
                instrument: crate::storage::sources::stable_instrument_id(&symbol),
                symbol: symbol.clone(),
                listing_date: listing_civil_date(listed)?,
            });
            dates.insert(symbol, (listed, None));
        }
        records.sort_unstable_by_key(|record| record.instrument);
        retained = retained
            .checked_add(supplement_bytes)
            .ok_or_else(|| state_resource("historical listing retained overflow"))?;
        Some(HistoricalListingSnapshot {
            source_name: source_name.to_owned(),
            product: "bak_basic".into(),
            run_cutoff_micros: cutoff_micros,
            latest_observation_micros,
            content_fingerprint,
            dates: records,
        })
    } else {
        None
    };
    Ok(ExecutionListings {
        dates,
        primary_identity,
        historical,
        retained_bytes: retained,
        peak_bytes,
    })
}

pub fn daily_listing_dates(
    root: &Path,
    cutoff: &str,
    allocation_budget_bytes: u64,
    require_current_match: bool,
) -> Result<(ListingDates, (String, String)), DataError> {
    let current_path =
        crate::storage::sources::tushare::hive::full_product(&root.join("hive"), "stock_basic")
            .map_err(|e| state_error(e.to_string()))?;
    let root = root
        .to_str()
        .ok_or_else(|| state_error("source root is not UTF-8"))?;
    let (stock_basic, identity, observed) =
        pit_helpers::full_pit_snapshot("stock_basic", cutoff, &pit_helpers::pit_config(root))?;
    if observed > pit_helpers::observed_at_micros(cutoff)? {
        return Err(state_error("listing observation is after cutoff"));
    }
    if require_current_match && parquet(&current_path, "stock_basic")? != stock_basic {
        return Err(state_error(
            "committed stock_basic PIT differs from current product; repair source publication",
        ));
    }
    let mut listing = BTreeMap::new();
    let mut retained_bytes = std::mem::size_of::<ListingDates>() as u64;
    for row in 0..stock_basic.num_rows() {
        let code = cell_str(&stock_basic, "ts_code", row)
            .ok_or_else(|| state_error("stock_basic row lacks ts_code"))?;
        let list_date = cell_i64(&stock_basic, "list_date", row)
            .ok_or_else(|| state_error(format!("stock_basic lacks listing date for {code}")))?;
        {
            listing_civil_date(list_date)?;
            let delist_date = cell_i64(&stock_basic, "delist_date", row);
            if delist_date.is_none()
                && stock_basic
                    .column_by_name("delist_date")
                    .is_some_and(|column| !column.is_null(row))
            {
                return Err(state_error(format!(
                    "invalid delisting date type for {code}"
                )));
            }
            if let Some(date) = delist_date {
                listing_civil_date(date)?;
                if date < list_date {
                    return Err(state_error(format!(
                        "delisting predates listing for {code}"
                    )));
                }
            }
            // Conservative allowance for occupied/spare BTree node slots and pointers.
            retained_bytes = retained_bytes
                .checked_add(256)
                .and_then(|value| value.checked_add(code.len() as u64))
                .ok_or_else(|| state_resource("listing staging allocation overflow"))?;
            if retained_bytes > allocation_budget_bytes {
                return Err(state_resource(
                    "listing staging exceeds its Data allocation grant",
                ));
            }
            if listing
                .insert(code.to_string(), (list_date, delist_date))
                .is_some()
            {
                return Err(state_error(format!(
                    "duplicate listing metadata for {code}"
                )));
            }
        }
    }
    Ok((listing, identity))
}
