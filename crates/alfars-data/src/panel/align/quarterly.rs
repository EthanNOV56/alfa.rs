//! CR-201 Q1 PIT panel projection (data layer, Phase 1).
//!
//! The Q1 dataset is a flat, single-file PIT panel: every announced version of
//! every report period is a row, and `visible_date` is the sole visibility
//! gate. This module owns the cutoff-time projection the daily `Pool` panel
//! cannot express:
//!
//! * the axis is the calendar quarter-end grid (a period *label* axis, never a
//!   trading-day axis and never a decision key);
//! * for every `(instrument, end_date)` the selected row is the one with
//!   `max(announced_on)` among rows with `visible_date <= decision_day`, where
//!   `decision_day` is the last *admitted* trading day of the visibility
//!   context — a cutoff exactly on the announcement day excludes;
//! * a same-announcement pair with differing projected values fails closed
//!   (no row-order pick), and a grid cell with no visible report stays a
//!   `Missing` cell instead of disappearing from the axis.
//!
//! The reader is a Data-owned query-time projection, not `Feed::sync` +
//! `Pool::panel`: the panel file carries multiple versions of one
//! `(instrument, end_date)` and the Pool row face rejects duplicate
//! authorities (CR-201 plan §4.9).
//!
//! P1 lands this Data owner before its consumer: P2 dispatches
//! `LabDataEnv::factor_panel` here. Until that call site exists the public
//! entry has no in-tree non-test caller, hence the module-level dead-code
//! allowance (the tests below exercise every branch).
#![allow(dead_code)]

use crate::schema::registry::DatasetRegistry;
use crate::schema::types::*;
use crate::storage::config::AssembledDataEnv;
use crate::{DataVersion, DatasetHandle, InstrumentId, MissingReason};
use alfars_core::time::{
    Date, DateRange, DayKind, Frequency, Timestamp, TradingDate, VisibilityCtx,
};
use arrow::array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::DataType;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::Path;
use std::time::UNIX_EPOCH;

pub const Q1_VISIBILITY_POLICY: &str = "visible_row_only_v1";
pub const Q1_RESTATEMENT_POLICY: &str = "latest_visible_v1";
/// Audit columns the reader always projects; their absence is a contract
/// error, never silently inferred.
const Q1_AUDIT_FIELDS: [&str; 5] = [
    "end_date",
    "announced_on",
    "visible_date",
    "report_type",
    "comp_type",
];
/// CR-201 §3.5: the resolved cumulative report classes admitted by v1.
const Q1_REPORT_TYPES: [f64; 3] = [1.0, 4.0, 5.0];
const Q1_BATCH_ROWS: usize = 16_384;

fn q1_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: format!("q1 panel: {}", reason.into()),
    }
}

fn q1_source_error(source: SourceId, reason: impl Into<String>) -> DataError {
    DataError::Transport {
        source,
        reason: format!("q1 panel: {}", reason.into()),
    }
}

fn missing_field(field: &str, context: &str) -> DataError {
    DataError::UnknownReference {
        kind: ReferenceKind::Field,
        key: format!("{field} ({context})"),
    }
}

fn trading_date(date: Date) -> TradingDate {
    TradingDate::from_days(date.days() as u64)
}

/// One admitted version row, already detached from the parquet batch.
/// `values` are the requested output fields in `PanelSpec::output_fields`
/// order; `None` is a genuine NaN source field (a missing cell, never a fill).
#[derive(Debug, Clone, PartialEq)]
struct Q1SelectedRow {
    announced_on: Date,
    visible_date: Date,
    report_type: Option<f64>,
    values: Vec<Option<f64>>,
}

/// CR-201 §3.1: one stable `DataVersion` per panel-file identity. The file is
/// a fixed artifact (no Feed sync), so `(path, length, mtime)` is the honest
/// version identity; `created_at` is the file mtime. A future `params.sha256`
/// can replace the stat triple without changing the panel contract.
fn q1_file_version(
    source: SourceId,
    dataset: DatasetHandle,
    path: &Path,
) -> Result<DataVersion, DataError> {
    let metadata = std::fs::symlink_metadata(path).map_err(|error| {
        q1_source_error(source, format!("panel file {}: {error}", path.display()))
    })?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(DataError::UnsupportedLayout {
            source,
            layout: format!(
                "{}: panel_file layout requires one regular (non-symlink) parquet file",
                path.display()
            ),
        });
    }
    let canonical = std::fs::canonicalize(path).map_err(|error| {
        q1_source_error(source, format!("panel file {}: {error}", path.display()))
    })?;
    let modified = metadata
        .modified()
        .map_err(|error| q1_source_error(source, format!("panel file mtime: {error}")))?;
    let since_epoch = modified
        .duration_since(UNIX_EPOCH)
        .map_err(|_| q1_source_error(source, "panel file mtime precedes the Unix epoch"))?;
    let micros = u64::try_from(since_epoch.as_micros())
        .map_err(|_| q1_source_error(source, "panel file mtime overflows micros"))?;
    let fingerprint = format!(
        "panel_file_stat_v1:{}:{}:{}",
        canonical.display(),
        metadata.len(),
        since_epoch.as_nanos()
    );
    Ok(DataVersion::new(
        dataset,
        &fingerprint,
        Timestamp::from_micros(micros),
    ))
}

/// One-place allocation arithmetic for the Q1 projection (CR-201 plan §7.8).
/// The current FactorRun face is uncapped, so the assembler passes `None`;
/// keeping the formula here lets Phase 5 admit a grant without re-deriving
/// the shape accounting.
fn q1_panel_allocation_bytes(
    dates: usize,
    instruments: usize,
    output_fields: usize,
    cap: Option<u64>,
) -> Result<u64, DataError> {
    let cells = dates
        .checked_mul(instruments)
        .ok_or_else(|| q1_error("panel axis overflow"))?;
    let planes = output_fields
        .checked_add(1)
        .ok_or_else(|| q1_error("panel field accounting overflow"))?;
    let matrix = cells
        .checked_mul(planes)
        .ok_or_else(|| q1_error("panel cell accounting overflow"))?;
    // 8-byte values + the per-cell missing marker and layout slack.
    let matrix_bytes = u64::try_from(matrix)
        .map_err(|_| q1_error("panel cell accounting overflow"))?
        .checked_mul(32)
        .ok_or_else(|| q1_error("panel cell accounting overflow"))?;
    let axis_bytes = u64::try_from(dates.saturating_add(instruments))
        .map_err(|_| q1_error("panel axis accounting overflow"))?
        .saturating_mul(2048);
    let bytes = matrix_bytes
        .checked_add(axis_bytes)
        .and_then(|bytes| bytes.checked_add(65_536))
        .ok_or_else(|| q1_error("panel allocation accounting overflow"))?;
    if let Some(cap) = cap
        && bytes > cap
    {
        return Err(DataError::ResourceLimit {
            detail: format!("Q1 panel projection requires {bytes} bytes; grant {cap}"),
        });
    }
    Ok(bytes)
}

fn physical_column<'a>(schema_map: &'a SourceSchemaMap, field: &str) -> Result<&'a str, DataError> {
    let mut hits = schema_map
        .entries
        .iter()
        .filter(|entry| entry.field.as_str() == field);
    let first = hits
        .next()
        .ok_or_else(|| missing_field(field, "Q1 dataset schema map"))?;
    if hits.next().is_some() {
        return Err(q1_error(format!(
            "canonical field {field:?} maps to more than one physical column"
        )));
    }
    Ok(&first.source_column)
}

fn parse_yyyymmdd(text: &str, role: &str) -> Result<Date, DataError> {
    let bytes = text.as_bytes();
    if bytes.len() != 8 || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(q1_error(format!("{role} {text:?} is not yyyymmdd")));
    }
    let invalid = || q1_error(format!("{role} {text:?} is not a civil date"));
    let year: i32 = text[0..4].parse().map_err(|_| invalid())?;
    let month: u8 = text[4..6].parse().map_err(|_| invalid())?;
    let day: u8 = text[6..8].parse().map_err(|_| invalid())?;
    Date::from_civil(year, month, day).ok_or_else(invalid)
}

fn text_at<'a>(array: &'a dyn Array, row: usize) -> Result<Option<&'a str>, DataError> {
    if array.is_null(row) {
        return Ok(None);
    }
    if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
        Ok(Some(values.value(row)))
    } else if let Some(values) = array.as_any().downcast_ref::<LargeStringArray>() {
        Ok(Some(values.value(row)))
    } else {
        Err(q1_error(format!(
            "expected a utf8 column, found {:?}",
            array.data_type()
        )))
    }
}

fn number_at(array: &dyn Array, row: usize) -> Result<Option<f64>, DataError> {
    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::Float64 => array
            .as_any()
            .downcast_ref::<Float64Array>()
            .map(|values| values.value(row)),
        DataType::Float32 => array
            .as_any()
            .downcast_ref::<Float32Array>()
            .map(|values| f64::from(values.value(row))),
        DataType::Int64 => array
            .as_any()
            .downcast_ref::<Int64Array>()
            .map(|values| values.value(row) as f64),
        DataType::Int32 => array
            .as_any()
            .downcast_ref::<Int32Array>()
            .map(|values| f64::from(values.value(row))),
        DataType::UInt32 => array
            .as_any()
            .downcast_ref::<UInt32Array>()
            .map(|values| f64::from(values.value(row))),
        DataType::UInt64 => array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .map(|values| values.value(row) as f64),
        other => {
            return Err(q1_error(format!(
                "expected a numeric column, found {other:?}"
            )));
        }
    }
    .ok_or_else(|| q1_error("numeric column downcast failed"))?;
    Ok(Some(value))
}

/// CR-201 §3.2 version selection for one `(instrument, end_date)`: keep the
/// greatest `announced_on` visible at the decision day. Two visible versions
/// with the same announcement but different content are ambiguous PIT state
/// and fail closed (no row-order or file-order pick).
fn admit_candidate(
    selected: &mut BTreeMap<(InstrumentId, Date), Q1SelectedRow>,
    instrument: InstrumentId,
    end_date: Date,
    candidate: Q1SelectedRow,
    decision_day: TradingDate,
) -> Result<(), DataError> {
    if TradingDate::from(candidate.visible_date) > decision_day {
        return Ok(());
    }
    match selected.entry((instrument, end_date)) {
        std::collections::btree_map::Entry::Vacant(slot) => {
            slot.insert(candidate);
        }
        std::collections::btree_map::Entry::Occupied(mut slot) => {
            match candidate.announced_on.cmp(&slot.get().announced_on) {
                Ordering::Greater => {
                    slot.insert(candidate);
                }
                Ordering::Equal => {
                    if slot.get() != &candidate {
                        return Err(q1_error(format!(
                            "conflicting versions for instrument {:?} end_date {:?} announced_on {:?}",
                            instrument, end_date, candidate.announced_on
                        )));
                    }
                }
                Ordering::Less => {}
            }
        }
    }
    Ok(())
}

/// CR-201 §3.2 visibility integrity for every committed row: the period label
/// is a calendar quarter end (it is on the grid by construction), the report
/// was announced strictly before the session it became visible on, that
/// session is a bound-calendar trading day, and the resolved `report_type`
/// is one of the v1 cumulative classes. Any violation fails closed.
fn validate_selected_row(
    calendar: &BoundCalendar,
    decision_day: TradingDate,
    end_date: Date,
    row: &Q1SelectedRow,
) -> Result<(), DataError> {
    if TradingDate::from(row.visible_date) > decision_day {
        return Err(q1_error(format!(
            "selected row end_date {:?} is not visible at decision day {:?}",
            end_date, decision_day
        )));
    }
    if row.visible_date <= row.announced_on {
        return Err(q1_error(format!(
            "row end_date {:?} visible_date {:?} is not after announced_on {:?}",
            end_date, row.visible_date, row.announced_on
        )));
    }
    let visible_day = trading_date(row.visible_date);
    if calendar.semantics().day_kind(visible_day) == DayKind::Closed {
        return Err(q1_error(format!(
            "row end_date {:?} visible_date {:?} is not a bound-calendar trading day",
            end_date, row.visible_date
        )));
    }
    let Some(report_type) = row.report_type else {
        return Err(q1_error(format!(
            "row end_date {:?} has no report_type",
            end_date
        )));
    };
    if !Q1_REPORT_TYPES.contains(&report_type) {
        return Err(q1_error(format!(
            "row end_date {:?} has unsupported report_type {report_type}",
            end_date
        )));
    }
    Ok(())
}

/// CR-201 §3.3: project the Q1 PIT panel at one research cutoff.
pub fn assemble_q1_panel(
    env: &AssembledDataEnv,
    spec: &PanelSpec,
    visibility: &VisibilityCtx,
    calendar: &BoundCalendar,
) -> Result<Panel, DataError> {
    if spec.frequency != Frequency::Q1 {
        return Err(DataError::UnsupportedFrequency {
            reference: format!("{:?}", spec.frequency),
        });
    }
    if spec.usage != Usage::Research {
        return Err(q1_error("Q1 panel is research only"));
    }
    if spec.price_basis != PanelPriceBasis::Raw {
        return Err(q1_error("Q1 panel is raw price basis only"));
    }
    if spec.market != "CN"
        || calendar.semantics().market() != spec.market
        || calendar.lineage().market() != spec.market
        || calendar.lineage().kind() != &CalendarKind::Trading
    {
        return Err(q1_error(format!(
            "PanelSpec market {:?} does not match the bound CN trading calendar",
            spec.market
        )));
    }
    visibility
        .check_query_point(spec.as_of)
        .map_err(|error| DataError::VisibilityBreach {
            reason: format!("q1 panel.as_of: {error}"),
        })?;
    // CR-201 §3.2/§2 D20: the decision day is the last ADMITTED trading day.
    // The cutoff's own day is not admitted for an intraday instant cutoff, so
    // a report visible on the cutoff day cannot leak.
    let decision_day = calendar
        .semantics()
        .admitted_trading_day(*visibility)
        .ok_or_else(|| DataError::VisibilityBreach {
            reason: "Q1 panel requires a bounded visibility cutoff with an admitted trading day"
                .to_string(),
        })?;

    let dataset = spec
        .inputs
        .first()
        .ok_or_else(|| q1_error("PanelSpec requires at least one input"))?
        .dataset;
    if spec.inputs.iter().any(|input| input.dataset != dataset) {
        return Err(q1_error(
            "Q1 panel projection requires exactly one input dataset",
        ));
    }
    let dataset_name = env
        .datasets
        .iter()
        .find(|(_, handle)| *handle == dataset)
        .map(|(name, _)| name.clone())
        .ok_or_else(|| DataError::UnknownReference {
            kind: ReferenceKind::Dataset,
            key: format!("{dataset:?}"),
        })?;
    let descriptor = env
        .registry
        .find(&dataset)
        .ok_or_else(|| q1_error("Q1 panel projection does not support composite datasets"))?;
    if descriptor.frequency != Frequency::Q1 || descriptor.market != "CN" {
        return Err(q1_error(format!(
            "dataset {:?} is not a CN Q1 dataset",
            dataset_name
        )));
    }
    let source_name = env
        .dataset_sources
        .get(&dataset_name)
        .cloned()
        .ok_or_else(|| DataError::UnknownReference {
            kind: ReferenceKind::Dataset,
            key: format!("{dataset_name} source"),
        })?;
    let source_id = env
        .sources
        .iter()
        .find(|(name, _)| name == &source_name)
        .map(|(_, id)| *id)
        .ok_or_else(|| q1_error(format!("source {:?} is not registered", source_name)))?;
    if descriptor.source != source_id {
        return Err(q1_error(format!(
            "dataset {:?} source binding disagrees with the assembled env",
            dataset_name
        )));
    }
    let schema_map = env.source_schema_maps.get(&source_name).ok_or_else(|| {
        q1_error(format!(
            "source {:?} has no retained schema map",
            source_name
        ))
    })?;
    let root = env
        .source_roots
        .get(&source_name)
        .cloned()
        .ok_or_else(|| q1_error(format!("source {:?} has no registered root", source_name)))?;

    // Resolve every projected column through the retained canonical→physical
    // map (symbol -> ts_code is the axis rename) and fail closed on a
    // contract/schema mismatch before touching the file.
    let symbol_column = physical_column(schema_map, "symbol")?.to_string();
    let mut audit_columns = BTreeMap::new();
    let mut projection_columns = vec![symbol_column.clone()];
    for field in Q1_AUDIT_FIELDS {
        if !descriptor
            .contract
            .fields
            .iter()
            .any(|spec| spec.name.as_str() == field)
        {
            return Err(missing_field(field, "Q1 dataset contract"));
        }
        let physical = physical_column(schema_map, field)?.to_string();
        audit_columns.insert(field, physical.clone());
        projection_columns.push(physical);
    }
    let mut output_physical = Vec::with_capacity(spec.output_fields.len());
    for field in &spec.output_fields {
        let physical = physical_column(schema_map, field.as_str())?.to_string();
        output_physical.push(physical.clone());
        projection_columns.push(physical);
    }
    let mut seen = BTreeSet::new();
    projection_columns.retain(|column| seen.insert(column.clone()));
    let projection_index: BTreeMap<&str, usize> = projection_columns
        .iter()
        .enumerate()
        .map(|(index, column)| (column.as_str(), index))
        .collect();
    let symbol_position = projection_index[symbol_column.as_str()];
    let audit_positions: BTreeMap<&str, usize> = Q1_AUDIT_FIELDS
        .iter()
        .map(|field| (*field, projection_index[audit_columns[*field].as_str()]))
        .collect();
    let output_positions: Vec<usize> = output_physical
        .iter()
        .map(|column| projection_index[column.as_str()])
        .collect();

    // CR-201 §3.2 axis: the calendar quarter-end grid up to the decision day.
    // An empty grid is an error (no silent empty panel); the grid date is a
    // report-period label and is never consulted as a visibility key.
    let decision_civil = Date::try_from(decision_day).map_err(|_| {
        q1_error(format!(
            "decision day {:?} is outside civil Date range",
            decision_day
        ))
    })?;
    let grid_end = std::cmp::min(spec.window.end(), decision_civil);
    let grid_range = DateRange::new(spec.window.start(), grid_end)
        .ok_or_else(|| q1_error("Q1 window starts after the decision day"))?;
    let grid = alfars_core::time::quarter_ends_in(grid_range);
    if grid.is_empty() {
        return Err(q1_error(format!(
            "Q1 window {:?}..{:?} contains no calendar quarter end",
            spec.window.start(),
            grid_end
        )));
    }
    let panel_dates: Vec<TradingDate> = grid.iter().map(|date| trading_date(*date)).collect();
    let grid_index: BTreeMap<Date, usize> = grid
        .iter()
        .copied()
        .enumerate()
        .map(|(index, date)| (date, index))
        .collect();

    let mut instruments: Vec<InstrumentId> =
        spec.inputs.iter().map(|input| input.instrument).collect();
    instruments.sort();
    instruments.dedup();
    let mut instrument_index = BTreeMap::new();
    let mut symbol_to_instrument = HashMap::new();
    for (index, instrument) in instruments.iter().enumerate() {
        let symbol = env
            .symbol_ids
            .get(&instrument.as_u64())
            .cloned()
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                key: format!("{instrument:?}"),
            })?;
        if symbol_to_instrument.insert(symbol, *instrument).is_some() {
            return Err(q1_error(
                "duplicate symbol binding on the Q1 instrument axis",
            ));
        }
        instrument_index.insert(*instrument, index);
    }

    let cells = grid
        .len()
        .checked_mul(instruments.len())
        .ok_or_else(|| q1_error("panel shape overflow"))?;
    let scalar_cells = cells
        .checked_mul(spec.output_fields.len())
        .ok_or_else(|| q1_error("panel shape overflow"))?;
    let _allocation = q1_panel_allocation_bytes(
        grid.len(),
        instruments.len(),
        spec.output_fields.len(),
        None,
    )?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(scalar_cells)
        .map_err(|error| q1_error(format!("panel value allocation failed: {error}")))?;
    values.resize(scalar_cells, f64::NAN);
    let mut missing = Vec::new();
    missing
        .try_reserve_exact(scalar_cells)
        .map_err(|error| q1_error(format!("panel missing allocation failed: {error}")))?;
    missing.resize(scalar_cells, Some(MissingReason::Missing));

    let file_version = q1_file_version(source_id, dataset, Path::new(&root))?;
    let file = File::open(&root)
        .map_err(|error| q1_source_error(source_id, format!("panel file {root}: {error}")))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| q1_source_error(source_id, format!("panel file {root}: {error}")))?;
    // ProjectionMask::roots selects the flat panel's top-level columns in
    // footer order; the batch position lookup below never assumes an order.
    let root_indices: Vec<usize> = {
        let columns = builder.parquet_schema().columns();
        projection_columns
            .iter()
            .map(|name| {
                columns
                    .iter()
                    .position(|column| column.name() == name.as_str())
                    .ok_or_else(|| missing_field(name, "panel file footer"))
            })
            .collect::<Result<_, _>>()?
    };
    let projection = ProjectionMask::roots(builder.parquet_schema(), root_indices);
    let reader = builder
        .with_projection(projection)
        .with_batch_size(Q1_BATCH_ROWS)
        .build()
        .map_err(|error| q1_source_error(source_id, format!("panel file reader: {error}")))?;

    let mut selected: BTreeMap<(InstrumentId, Date), Q1SelectedRow> = BTreeMap::new();
    for batch in reader {
        let batch = batch
            .map_err(|error| q1_source_error(source_id, format!("panel batch read: {error}")))?;
        let schema = batch.schema().clone();
        let mut positions = HashMap::with_capacity(projection_columns.len());
        for (index, field) in schema.fields().iter().enumerate() {
            positions.insert(field.name().as_str(), index);
        }
        let position = |index: usize| -> Result<usize, DataError> {
            positions
                .get(projection_columns[index].as_str())
                .copied()
                .ok_or_else(|| missing_field(&projection_columns[index], "panel batch"))
        };
        let symbol_array = batch.column(position(symbol_position)?).as_ref();
        let end_date_array = batch
            .column(position(audit_positions["end_date"])?)
            .as_ref();
        let announced_array = batch
            .column(position(audit_positions["announced_on"])?)
            .as_ref();
        let visible_array = batch
            .column(position(audit_positions["visible_date"])?)
            .as_ref();
        let report_type_array = batch
            .column(position(audit_positions["report_type"])?)
            .as_ref();
        let comp_type_array = batch
            .column(position(audit_positions["comp_type"])?)
            .as_ref();
        let output_arrays = output_positions
            .iter()
            .map(|index| position(*index).map(|position| batch.column(position).as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        for row in 0..batch.num_rows() {
            let Some(symbol) = text_at(symbol_array, row)? else {
                return Err(q1_error("panel row has no symbol"));
            };
            let Some(instrument) = symbol_to_instrument.get(symbol).copied() else {
                continue;
            };
            let Some(end_text) = text_at(end_date_array, row)? else {
                return Err(q1_error(format!(
                    "instrument {symbol:?} row has no end_date"
                )));
            };
            let end_date = parse_yyyymmdd(end_text, "end_date")?;
            // The grid is the only admitted period axis: a report period off
            // the calendar quarter-end grid never enters this projection.
            if !grid_index.contains_key(&end_date) {
                continue;
            }
            // CR-201 §3.5 step 0: consolidated-company rows only. A missing
            // comp_type cannot prove the caliber, so it fails closed.
            let Some(comp_type) = number_at(comp_type_array, row)? else {
                return Err(q1_error(format!(
                    "instrument {symbol:?} end_date {:?} has no comp_type",
                    end_date
                )));
            };
            if comp_type != 1.0 {
                continue;
            }
            let Some(announced_text) = text_at(announced_array, row)? else {
                return Err(q1_error(format!(
                    "instrument {symbol:?} end_date {:?} has no announced_on",
                    end_date
                )));
            };
            let Some(visible_text) = text_at(visible_array, row)? else {
                return Err(q1_error(format!(
                    "instrument {symbol:?} end_date {:?} has no visible_date",
                    end_date
                )));
            };
            let announced_on = parse_yyyymmdd(announced_text, "announced_on")?;
            let visible_date = parse_yyyymmdd(visible_text, "visible_date")?;
            // The sole visibility gate. `end_date` above is never consulted.
            if TradingDate::from(visible_date) > decision_day {
                continue;
            }
            let report_type = number_at(report_type_array, row)?;
            let mut row_values = Vec::with_capacity(output_arrays.len());
            for (field, array) in output_arrays.iter().enumerate() {
                match number_at(*array, row)? {
                    None => row_values.push(None),
                    // A NaN source field is a Missing cell (CR §3.4), never
                    // a fabricated value; infinities are contract violations.
                    Some(value) if value.is_nan() => row_values.push(None),
                    Some(value) if value.is_finite() => row_values.push(Some(value)),
                    Some(_) => {
                        return Err(q1_error(format!(
                            "instrument {symbol:?} end_date {:?} field {:?} is non-finite",
                            end_date, spec.output_fields[field]
                        )));
                    }
                }
            }
            admit_candidate(
                &mut selected,
                instrument,
                end_date,
                Q1SelectedRow {
                    announced_on,
                    visible_date,
                    report_type,
                    values: row_values,
                },
                decision_day,
            )?;
        }
    }

    let instrument_width = instruments.len();
    let mut last_report_periods = BTreeMap::new();
    let mut last_report_age_days = BTreeMap::new();
    for ((instrument, end_date), row) in &selected {
        validate_selected_row(calendar, decision_day, *end_date, row)?;
        let date_index = grid_index[end_date];
        let instrument_slot = instrument_index[instrument];
        for (channel, value) in row.values.iter().enumerate() {
            let Some(value) = value else {
                continue;
            };
            let offset = channel * cells + date_index * instrument_width + instrument_slot;
            values[offset] = *value;
            missing[offset] = None;
        }
        // CR-201 Q7: record staleness, never truncate the instrument.
        let latest = last_report_periods
            .entry(*instrument)
            .or_insert((*end_date, row.announced_on));
        if row.announced_on > latest.1 || (row.announced_on == latest.1 && *end_date > latest.0) {
            *latest = (*end_date, row.announced_on);
        }
    }
    for (instrument, (end_date, _announced_on)) in &last_report_periods {
        let age = decision_civil
            .days()
            .checked_sub(end_date.days())
            .ok_or_else(|| {
                q1_error(format!(
                    "report period {:?} is later than decision day {:?}",
                    end_date, decision_day
                ))
            })?;
        last_report_age_days.insert(*instrument, age);
    }
    let last_report_periods = last_report_periods
        .into_iter()
        .map(|(instrument, (end_date, _))| (instrument, trading_date(end_date)))
        .collect();

    let universe = match &spec.universe {
        Some(contract) => Some(PoolSnapshotVersion::ExplicitContract {
            fingerprint: crate::schema::types::pool_contract_fingerprint(contract)?,
        }),
        None => None,
    };
    let lineages: Vec<PanelInputLineage> = instruments
        .iter()
        .map(|instrument| {
            PanelInputLineage::new(
                *instrument,
                spec.output_fields.clone(),
                file_version.clone(),
            )
        })
        .collect();
    let mut version = PanelVersion::try_new_for_axes_with_code_history(
        &env.registry,
        spec.output_fields.clone(),
        lineages,
        spec.as_of,
        calendar.lineage().clone(),
        universe,
        spec.price_basis,
        &panel_dates,
        &instruments,
        None,
    )?;
    version.set_q1_audit(Q1PanelAudit {
        cutoff_day: decision_day,
        visibility_policy: Q1_VISIBILITY_POLICY.to_string(),
        restatement_policy: Q1_RESTATEMENT_POLICY.to_string(),
        last_report_age_days,
        last_report_periods,
        source_version: file_version,
    })?;
    let core = PanelCore::try_new(
        spec.output_fields.len(),
        panel_dates,
        instruments,
        values,
        missing,
    )?;
    Panel::try_new(core, Vec::new(), version)
}

/// Lead ruling 2026-11-15: the derived D1 as-of rule. It is committed in the
/// derived DataVersion fingerprint together with the flat source panel file
/// identity and the bound calendar content fingerprint, so a rule/calendar
/// change produces a different data version instead of silently
/// reinterpreting a cached panel.
pub const Q1_ASOF_RULE: &str = "q1_asof_visible_row_v1";
/// One admitted visible Q1 version row for the daily as-of projection.
#[derive(Debug, Clone, PartialEq)]
struct Q1AsofRow {
    announced_on: Date,
    visible_date: Date,
    end_date: Date,
    report_type: Option<f64>,
    values: Vec<Option<f64>>,
}

/// CR-201 §3.4 (lead ruling 2026-11-15): project the flat Q1 PIT panel onto
/// the trading-day × instrument grid.
///
/// For every trading day `d` and instrument, the selected row is the latest
/// announced row with `visible_date <= d` (strictly after its announcement:
/// an announcement-day cutoff excludes it). `end_date` is a report-period
/// label and never a visibility key. The selected row's missing cell stays
/// missing — no older value is silently substituted — and an instrument with
/// no visible row stays missing until its first announcement becomes visible.
///
/// This is a Data-owned derived panel: its `PanelVersion` is a normal D1
/// version whose input lineages are the derived dataset's `DataVersion`. That
/// version fingerprint commits `Q1_ASOF_RULE` + the source panel file
/// identity + the bound calendar content; no expression-layer `align` node is
/// involved.
pub fn assemble_q1_asof_d1_panel(
    env: &AssembledDataEnv,
    spec: &PanelSpec,
    visibility: &VisibilityCtx,
    calendar: &BoundCalendar,
) -> Result<Panel, DataError> {
    if spec.frequency != Frequency::D1 {
        return Err(DataError::UnsupportedFrequency {
            reference: format!("{:?}", spec.frequency),
        });
    }
    if spec.usage != Usage::Research {
        return Err(q1_error("q1 as-of panel is research only"));
    }
    if spec.price_basis != PanelPriceBasis::Raw {
        return Err(q1_error("q1 as-of panel is raw price basis only"));
    }
    if spec.market != "CN"
        || calendar.semantics().market() != spec.market
        || calendar.lineage().market() != spec.market
        || calendar.lineage().kind() != &CalendarKind::Trading
    {
        return Err(q1_error(format!(
            "PanelSpec market {:?} does not match the bound CN trading calendar",
            spec.market
        )));
    }
    visibility
        .check_query_point(spec.as_of)
        .map_err(|error| DataError::VisibilityBreach {
            reason: format!("q1 as-of panel.as_of: {error}"),
        })?;
    let decision_day = calendar
        .semantics()
        .admitted_trading_day(*visibility)
        .ok_or_else(|| DataError::VisibilityBreach {
            reason:
                "q1 as-of panel requires a bounded visibility cutoff with an admitted trading day"
                    .to_string(),
        })?;

    let first = spec
        .inputs
        .first()
        .ok_or_else(|| q1_error("q1 as-of PanelSpec requires at least one input"))?;
    let dataset = first.dataset;
    if spec.inputs.iter().any(|input| input.dataset != dataset) {
        return Err(q1_error(
            "q1 as-of PanelSpec requires exactly one derived dataset",
        ));
    }
    let (dataset_name, dataset_frequency) = {
        let metadata = env.registry.panel_metadata(&dataset)?;
        (metadata.name.to_string(), metadata.frequency)
    };
    if dataset_frequency != Frequency::D1 || !env.registry.is_q1_asof(&dataset) {
        return Err(q1_error(format!(
            "dataset {dataset_name:?} is not a derived 1d q1_asof dataset"
        )));
    }
    if spec.output_fields.is_empty() {
        return Err(q1_error("q1 as-of PanelSpec requires output fields"));
    }
    for field in &spec.output_fields {
        if !field.as_str().ends_with("_asof") {
            return Err(q1_error(format!(
                "q1 as-of field {:?} must end with _asof",
                field.as_str()
            )));
        }
    }
    let source_name = env
        .dataset_sources
        .get(&dataset_name)
        .cloned()
        .ok_or_else(|| DataError::UnknownReference {
            kind: ReferenceKind::Dataset,
            key: format!("{dataset_name:?} source"),
        })?;
    let source_id = env
        .sources
        .iter()
        .find(|(name, _)| name == &source_name)
        .map(|(_, id)| *id)
        .ok_or_else(|| q1_error(format!("source {source_name:?} is not registered")))?;
    let schema_map = env
        .source_schema_maps
        .get(&source_name)
        .ok_or_else(|| q1_error(format!("source {source_name:?} has no retained schema map")))?;
    let root = env
        .source_roots
        .get(&source_name)
        .cloned()
        .ok_or_else(|| q1_error(format!("source {source_name:?} has no registered root")))?;

    let symbol_column = physical_column(schema_map, "symbol")?.to_string();
    let mut projection_columns = vec![symbol_column.clone()];
    let mut audit_positions = BTreeMap::new();
    for field in Q1_AUDIT_FIELDS {
        let physical = physical_column(schema_map, field)?.to_string();
        audit_positions.insert(field, physical.clone());
        projection_columns.push(physical);
    }
    let output_physical: Vec<String> = spec
        .output_fields
        .iter()
        .map(|field| physical_column(schema_map, field.as_str()).map(str::to_string))
        .collect::<Result<_, _>>()?;
    projection_columns.extend(output_physical.iter().cloned());
    let mut seen_columns = BTreeSet::new();
    projection_columns.retain(|column| seen_columns.insert(column.clone()));
    let projection_index: BTreeMap<&str, usize> = projection_columns
        .iter()
        .enumerate()
        .map(|(index, column)| (column.as_str(), index))
        .collect();
    let symbol_position = projection_index[symbol_column.as_str()];
    let output_positions: Vec<usize> = output_physical
        .iter()
        .map(|column| projection_index[column.as_str()])
        .collect();

    let mut instruments: Vec<InstrumentId> =
        spec.inputs.iter().map(|input| input.instrument).collect();
    instruments.sort();
    instruments.dedup();
    // Keep the derived axis identical to the daily Pool panel's universe
    // scoping. A named PIT universe needs the Pool snapshot resolver, which
    // this Data-owned file projection intentionally does not hold; fail
    // closed instead of leaking off-universe instruments (v1 gap).
    if let Some(contract) = &spec.universe {
        match &contract.base {
            PoolBase::Explicit(members) => {
                instruments.retain(|instrument| members.contains(instrument));
                if instruments.is_empty() {
                    return Err(q1_error(
                        "q1 as-of projection has no universe member on its input axis",
                    ));
                }
            }
            _ => {
                return Err(q1_error(
                    "q1 as-of projection supports explicit universes only (named PIT universe resolution is not wired)",
                ));
            }
        }
    }
    let mut instrument_index = BTreeMap::new();
    let mut symbol_to_instrument = HashMap::new();
    for (index, instrument) in instruments.iter().enumerate() {
        let symbol = env
            .symbol_ids
            .get(&instrument.as_u64())
            .cloned()
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                key: format!("{instrument:?}"),
            })?;
        if symbol_to_instrument.insert(symbol, *instrument).is_some() {
            return Err(q1_error(
                "duplicate symbol binding on the q1 as-of instrument axis",
            ));
        }
        instrument_index.insert(*instrument, index);
    }

    let decision_civil = Date::try_from(decision_day).map_err(|_| {
        q1_error(format!(
            "decision day {:?} is outside civil Date range",
            decision_day
        ))
    })?;
    let grid_end = std::cmp::min(spec.window.end(), decision_civil);
    let file_version = q1_file_version(source_id, dataset, Path::new(&root))?;
    let file = File::open(&root)
        .map_err(|error| q1_source_error(source_id, format!("panel file {root}: {error}")))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| q1_source_error(source_id, format!("panel file {root}: {error}")))?;
    let root_indices: Vec<usize> = {
        let columns = builder.parquet_schema().columns();
        projection_columns
            .iter()
            .map(|name| {
                columns
                    .iter()
                    .position(|column| column.name() == name.as_str())
                    .ok_or_else(|| missing_field(name, "panel file footer"))
            })
            .collect::<Result<_, _>>()?
    };
    let projection = ProjectionMask::roots(builder.parquet_schema(), root_indices);
    let reader = builder
        .with_projection(projection)
        .with_batch_size(Q1_BATCH_ROWS)
        .build()
        .map_err(|error| q1_source_error(source_id, format!("panel file reader: {error}")))?;

    // (instrument, end_date, announced_on) is the source version key. Two
    // rows for one key with differing content are ambiguous PIT state and fail
    // closed (same discipline as the Q1 grid selector); an exact duplicate is
    // collapsed.
    let mut selected: BTreeMap<(InstrumentId, Date, Date), Q1AsofRow> = BTreeMap::new();
    for batch in reader {
        let batch = batch
            .map_err(|error| q1_source_error(source_id, format!("panel batch read: {error}")))?;
        let schema = batch.schema().clone();
        let mut positions = HashMap::with_capacity(projection_columns.len());
        for (index, field) in schema.fields().iter().enumerate() {
            positions.insert(field.name().as_str(), index);
        }
        let position = |index: usize| -> Result<usize, DataError> {
            positions
                .get(projection_columns[index].as_str())
                .copied()
                .ok_or_else(|| missing_field(&projection_columns[index], "panel batch"))
        };
        let symbol_array = batch.column(position(symbol_position)?).as_ref();
        let end_date_array = batch
            .column(position(
                projection_index[audit_positions["end_date"].as_str()],
            )?)
            .as_ref();
        let announced_array = batch
            .column(position(
                projection_index[audit_positions["announced_on"].as_str()],
            )?)
            .as_ref();
        let visible_array = batch
            .column(position(
                projection_index[audit_positions["visible_date"].as_str()],
            )?)
            .as_ref();
        let report_type_array = batch
            .column(position(
                projection_index[audit_positions["report_type"].as_str()],
            )?)
            .as_ref();
        let comp_type_array = batch
            .column(position(
                projection_index[audit_positions["comp_type"].as_str()],
            )?)
            .as_ref();
        let output_arrays = output_positions
            .iter()
            .map(|index| position(*index).map(|position| batch.column(position).as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        for row in 0..batch.num_rows() {
            let Some(symbol) = text_at(symbol_array, row)? else {
                return Err(q1_error("q1 as-of row has no symbol"));
            };
            let Some(instrument) = symbol_to_instrument.get(symbol).copied() else {
                continue;
            };
            let Some(end_text) = text_at(end_date_array, row)? else {
                return Err(q1_error(format!(
                    "instrument {symbol:?} row has no end_date"
                )));
            };
            let end_date = parse_yyyymmdd(end_text, "end_date")?;
            // The report-period label must be a calendar quarter end and may
            // not lie after the admitted/requested window end (the label is
            // never a visibility key).
            let period_range = DateRange::new(end_date, end_date)
                .ok_or_else(|| q1_error("q1 as-of end_date range"))?;
            if alfars_core::time::quarter_ends_in(period_range).is_empty() || end_date > grid_end {
                continue;
            }
            // CR-201 §3.5 step 0: consolidated-company rows only; a missing
            // comp_type cannot prove the caliber, so it fails closed.
            let Some(comp_type) = number_at(comp_type_array, row)? else {
                return Err(q1_error(format!(
                    "instrument {symbol:?} end_date {:?} has no comp_type",
                    end_date
                )));
            };
            if comp_type != 1.0 {
                continue;
            }
            let Some(announced_text) = text_at(announced_array, row)? else {
                return Err(q1_error(format!(
                    "instrument {symbol:?} end_date {:?} has no announced_on",
                    end_date
                )));
            };
            let Some(visible_text) = text_at(visible_array, row)? else {
                return Err(q1_error(format!(
                    "instrument {symbol:?} end_date {:?} has no visible_date",
                    end_date
                )));
            };
            let announced_on = parse_yyyymmdd(announced_text, "announced_on")?;
            let visible_date = parse_yyyymmdd(visible_text, "visible_date")?;
            // The sole visibility gate: a row visible after the projection
            // cutoff is not known yet and can never leak backwards.
            if TradingDate::from(visible_date) > decision_day {
                continue;
            }
            if visible_date <= announced_on {
                return Err(q1_error(format!(
                    "instrument {symbol:?} end_date {:?} visible_date {:?} is not after announced_on {:?}",
                    end_date, visible_date, announced_on
                )));
            }
            let visible_day = trading_date(visible_date);
            if calendar.semantics().day_kind(visible_day) == DayKind::Closed {
                return Err(q1_error(format!(
                    "instrument {symbol:?} end_date {:?} visible_date {:?} is not a bound-calendar trading day",
                    end_date, visible_date
                )));
            }
            let report_type = number_at(report_type_array, row)?;
            let mut row_values = Vec::with_capacity(output_arrays.len());
            for array in &output_arrays {
                match number_at(*array, row)? {
                    None => row_values.push(None),
                    // A NaN source field is a Missing cell, never a
                    // fabricated value.
                    Some(value) if value.is_nan() => row_values.push(None),
                    Some(value) if value.is_finite() => row_values.push(Some(value)),
                    Some(_) => {
                        return Err(q1_error(format!(
                            "instrument {symbol:?} end_date {:?} has a non-finite as-of value",
                            end_date
                        )));
                    }
                }
            }
            let candidate = Q1AsofRow {
                announced_on,
                visible_date,
                end_date,
                report_type,
                values: row_values,
            };
            match selected.entry((instrument, end_date, announced_on)) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(candidate);
                }
                std::collections::btree_map::Entry::Occupied(slot) => {
                    if slot.get() != &candidate {
                        return Err(q1_error(format!(
                            "conflicting versions for instrument {symbol:?} end_date {:?} announced_on {:?}",
                            end_date, announced_on
                        )));
                    }
                }
            }
        }
    }

    let mut rows_by_instrument: BTreeMap<InstrumentId, Vec<Q1AsofRow>> = BTreeMap::new();
    for ((instrument, _end_date, _announced_on), row) in selected {
        rows_by_instrument.entry(instrument).or_default().push(row);
    }
    // Latest visible version: visibility first, then the newest announcement,
    // then the newest report period. This is the row-level form of the Q1
    // grid selector's `max(announced_on)` rule (a restatement of an older
    // period visible later is the latest known value).
    for rows in rows_by_instrument.values_mut() {
        rows.sort_by_key(|row| (row.visible_date, row.announced_on, row.end_date));
    }

    let range = DateRange::new(spec.window.start(), grid_end)
        .ok_or_else(|| q1_error("q1 as-of window starts after the decision day"))?;
    let days = calendar.semantics().trading_days_in(range);
    if days.is_empty() {
        return Err(q1_error(format!(
            "q1 as-of window {:?}..{:?} contains no admitted trading day",
            spec.window.start(),
            grid_end
        )));
    }

    let instrument_width = instruments.len();
    let cells = days
        .len()
        .checked_mul(instrument_width)
        .ok_or_else(|| q1_error("q1 as-of panel shape overflow"))?;
    let scalar_cells = cells
        .checked_mul(spec.output_fields.len())
        .ok_or_else(|| q1_error("q1 as-of panel shape overflow"))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(scalar_cells)
        .map_err(|error| q1_error(format!("q1 as-of value allocation failed: {error}")))?;
    values.resize(scalar_cells, f64::NAN);
    let mut missing = Vec::new();
    missing
        .try_reserve_exact(scalar_cells)
        .map_err(|error| q1_error(format!("q1 as-of missing allocation failed: {error}")))?;
    missing.resize(scalar_cells, Some(MissingReason::Missing));
    for (day_index, day) in days.iter().enumerate() {
        for (instrument, rows) in &rows_by_instrument {
            let visible = rows.partition_point(|row| TradingDate::from(row.visible_date) <= *day);
            if visible == 0 {
                continue;
            }
            let row = &rows[visible - 1];
            let Some(report_type) = row.report_type else {
                return Err(q1_error(format!(
                    "instrument {instrument:?} end_date {:?} has no report_type",
                    row.end_date
                )));
            };
            if !Q1_REPORT_TYPES.contains(&report_type) {
                return Err(q1_error(format!(
                    "instrument {instrument:?} end_date {:?} has unsupported report_type {report_type}",
                    row.end_date
                )));
            }
            let instrument_slot = instrument_index[instrument];
            for (channel, value) in row.values.iter().enumerate() {
                let Some(value) = value else {
                    continue;
                };
                let offset = channel * cells + day_index * instrument_width + instrument_slot;
                values[offset] = *value;
                missing[offset] = None;
            }
        }
    }

    let universe = match &spec.universe {
        Some(contract) => Some(PoolSnapshotVersion::ExplicitContract {
            fingerprint: crate::schema::types::pool_contract_fingerprint(contract)?,
        }),
        None => None,
    };
    let derived_version = DataVersion::new(
        dataset,
        &format!(
            "{Q1_ASOF_RULE}:{}:{}",
            file_version.fingerprint,
            calendar.lineage().content_fingerprint()
        ),
        file_version.created_at,
    );
    let lineages: Vec<PanelInputLineage> = instruments
        .iter()
        .map(|instrument| {
            PanelInputLineage::new(
                *instrument,
                spec.output_fields.clone(),
                derived_version.clone(),
            )
        })
        .collect();
    let version = PanelVersion::try_new_for_axes_with_code_history(
        &env.registry,
        spec.output_fields.clone(),
        lineages,
        spec.as_of,
        calendar.lineage().clone(),
        universe,
        spec.price_basis,
        &days,
        &instruments,
        None,
    )?;
    let core = PanelCore::try_new(
        spec.output_fields.len(),
        days.to_vec(),
        instruments,
        values,
        missing,
    )?;
    Panel::try_new(core, Vec::new(), version)
}

/// Merge a base D1 Pool panel and the derived q1-as-of D1 panel into one
/// ordinary D1 panel. The expression layer then sees one panel only: no
/// multi-panel evaluator, no runtime alignment.
///
/// The two panels must agree exactly on the date/instrument axes, calendar,
/// cutoff, universe and raw price basis — a partial overlap is an explicit
/// error, never a silent intersection/union. The merged `PanelVersion` keeps
/// every base lineage and adds the derived lineage (whose fingerprint commits
/// the q1-as-of rule + source panel + calendar), so the resulting panel
/// fingerprint covers both.
pub fn merge_q1_asof_d1_panel(
    registry: &DatasetRegistry,
    base: Panel,
    derived: Panel,
) -> Result<Panel, DataError> {
    let base_version = base.version();
    let derived_version = derived.version();
    if base_version.frequency() != Frequency::D1 || derived_version.frequency() != Frequency::D1 {
        return Err(q1_error("as-of merge requires two D1 panels"));
    }
    if base.dates() != derived.dates() || base.instruments() != derived.instruments() {
        return Err(q1_error(
            "as-of merge requires identical date and instrument axes",
        ));
    }
    if base_version.calendar() != derived_version.calendar()
        || base_version.as_of() != derived_version.as_of()
        || base_version.universe() != derived_version.universe()
    {
        return Err(q1_error(
            "as-of merge requires identical calendar/cutoff/universe",
        ));
    }
    if derived_version.price_basis() != PanelPriceBasis::Raw {
        return Err(q1_error("as-of merge requires raw derived q1_asof panel"));
    }
    if !matches!(
        base_version.price_basis(),
        PanelPriceBasis::Raw
            | PanelPriceBasis::BackwardAdjusted {
                anchor: crate::AdjustmentAnchor::Cumulative,
            }
    ) {
        return Err(q1_error(
            "as-of merge requires raw or cumulative backward-adjusted base D1 panel",
        ));
    }
    let mut fields: Vec<FieldName> = base.fields().to_vec();
    for field in derived.fields() {
        if fields.contains(field) {
            return Err(q1_error(format!(
                "as-of merge field {:?} is provided by both panels",
                field.as_str()
            )));
        }
        fields.push(field.clone());
    }
    fields.sort_by(|left, right| left.as_str().cmp(right.as_str()));
    let cells = base
        .dates()
        .len()
        .checked_mul(base.instruments().len())
        .ok_or_else(|| q1_error("as-of merge shape overflow"))?;
    let mut values = Vec::with_capacity(cells * fields.len());
    let mut missing = Vec::with_capacity(cells * fields.len());
    for field in &fields {
        let (field_values, field_missing) = if base.fields().contains(field) {
            (base.field_values(field)?, base.field_missing(field)?)
        } else {
            (derived.field_values(field)?, derived.field_missing(field)?)
        };
        values.extend_from_slice(field_values);
        missing.extend_from_slice(field_missing);
    }
    let mut lineages = base_version.inputs().to_vec();
    lineages.extend(derived_version.inputs().iter().cloned());
    let version = PanelVersion::try_new_for_axes_with_code_history(
        registry,
        fields.clone(),
        lineages,
        base_version.as_of(),
        base_version.calendar().clone(),
        base_version.universe().cloned(),
        base_version.price_basis(),
        base.dates(),
        base.instruments(),
        None,
    )?;
    let mut marks = base.marks().to_vec();
    marks.extend(derived.marks().iter().cloned());
    let core = PanelCore::try_new(
        fields.len(),
        base.dates().to_vec(),
        base.instruments().to_vec(),
        values,
        missing,
    )?;
    Panel::try_new(core, marks, version)
}

#[cfg(test)]
mod tests {
    use crate::schema::canonical::CanonicalFieldCatalog;
    use crate::schema::registry::DatasetRegistry;
    use crate::schema::types::*;
    use crate::storage::config::AssembledDataEnv;
    use crate::storage::config::default_contract;
    use crate::storage::sources::stable_instrument_id;
    use crate::testkit;
    use crate::{DataVersion, DatasetHandle, InstrumentId, MissingReason};
    use alfars_core::time::{CalendarFacts, CalendarVersion, ResearchCtx, ResearchCutoff};
    use arrow::array::ArrayRef;
    use arrow::datatypes::{Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    const Q1_FIELDS: [&str; 2] = ["total_assets", "total_hldr_eqy_exc_min_int"];

    fn date(text: &str) -> Date {
        let mut parts = text.split('-');
        Date::from_civil(
            parts.next().unwrap().parse().unwrap(),
            parts.next().unwrap().parse().unwrap(),
            parts.next().unwrap().parse().unwrap(),
        )
        .unwrap()
    }

    fn td(text: &str) -> TradingDate {
        trading_date(date(text))
    }

    fn ts(text: &str) -> Timestamp {
        let (day, time) = text.split_once('T').unwrap();
        let mut d = day.split('-');
        let mut t = time.split(':');
        Timestamp::from_civil_utc(
            d.next().unwrap().parse().unwrap(),
            d.next().unwrap().parse().unwrap(),
            d.next().unwrap().parse().unwrap(),
            t.next().unwrap().parse().unwrap(),
            t.next().unwrap().parse().unwrap(),
            t.next().unwrap().parse().unwrap(),
            0,
        )
        .unwrap()
    }

    fn fixture_calendar() -> Arc<BoundCalendar> {
        let days = [
            "2023-12-29",
            "2024-01-02",
            "2024-03-29",
            "2024-04-01",
            "2024-04-26",
            "2024-04-29",
            "2024-04-30",
            "2024-05-06",
        ]
        .into_iter()
        .map(|text| {
            let day = date(text);
            CalendarDay {
                date: day,
                sessions: crate::panel::cn_equity_sessions(day).unwrap(),
                tags: Vec::new(),
            }
        })
        .collect();
        Arc::new(
            BoundCalendar::try_new(
                "fixture_trade_cal".to_string(),
                Arc::new(CalendarFacts {
                    kind: CalendarKind::Trading,
                    version: CalendarVersion::Official,
                    market: "CN".to_string(),
                    days,
                    published_at: ts("2024-01-01T00:00:00"),
                }),
            )
            .unwrap(),
        )
    }

    fn research_day(text: &str) -> VisibilityCtx {
        VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::on(td(text)), 0))
    }

    fn q1_contract_fields() -> Vec<FieldSpec> {
        let catalog = CanonicalFieldCatalog::seed();
        [
            "symbol",
            "end_date",
            "announced_on",
            "visible_date",
            "report_type",
            "comp_type",
            "total_assets",
            "total_hldr_eqy_exc_min_int",
        ]
        .into_iter()
        .map(|field| catalog.lookup("1q", field).unwrap().clone())
        .collect()
    }

    fn q1_schema_map() -> SourceSchemaMap {
        let mut entries = Vec::new();
        for field in q1_contract_fields() {
            let physical = if field.name.as_str() == "symbol" {
                "ts_code"
            } else {
                field.name.as_str()
            };
            entries.push(SchemaMapEntry {
                source_column: physical.to_string(),
                field: field.name.clone(),
                dtype: field.dtype.clone(),
                unit_from: None,
                tz_from: None,
            });
        }
        SourceSchemaMap { entries }
    }

    fn q1_fixture_registry(name: &str, source: SourceId) -> (DatasetRegistry, DatasetHandle) {
        let mut registry = DatasetRegistry::new();
        let handle = registry
            .register(DatasetDescriptor {
                name: name.to_string(),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: default_contract(q1_contract_fields()),
                caliber: CaliberDecl { entries: vec![] },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::DisclosureChain,
                },
                frequency: Frequency::Q1,
                source,
                storage: StorageHandle::new(1),
            })
            .unwrap();
        (registry, handle)
    }

    fn d1_fixture_registry(name: &str, source: SourceId) -> (DatasetRegistry, DatasetHandle) {
        let mut registry = DatasetRegistry::new();
        let catalog = CanonicalFieldCatalog::seed();
        let fields = vec![
            catalog.lookup("1d", "symbol").unwrap().clone(),
            catalog.lookup("1d", "trade_date").unwrap().clone(),
            catalog.lookup("1d", "close").unwrap().clone(),
        ];
        let handle = registry
            .register(DatasetDescriptor {
                name: name.to_string(),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: default_contract(fields),
                caliber: CaliberDecl { entries: vec![] },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source,
                storage: StorageHandle::new(1),
            })
            .unwrap();
        (registry, handle)
    }

    fn q1_asof_fields(fields: &[&str]) -> Vec<FieldSpec> {
        let catalog = CanonicalFieldCatalog::seed();
        fields
            .iter()
            .map(|field| {
                catalog
                    .lookup("1d", field)
                    .unwrap_or_else(|| panic!("1d:{field} is registered"))
                    .clone()
            })
            .collect()
    }

    fn q1_asof_contract_fields() -> Vec<FieldSpec> {
        q1_asof_fields(&["total_assets_asof", "total_hldr_eqy_exc_min_int_asof"])
    }

    fn q1_asof_schema_map() -> SourceSchemaMap {
        let catalog = CanonicalFieldCatalog::seed();
        let mut entries = Vec::new();
        for field in [
            "symbol",
            "end_date",
            "announced_on",
            "visible_date",
            "report_type",
            "comp_type",
        ] {
            let physical = if field == "symbol" { "ts_code" } else { field };
            let spec = catalog
                .lookup("1q", field)
                .unwrap_or_else(|| panic!("1q:{field} is registered"));
            entries.push(SchemaMapEntry {
                source_column: physical.to_string(),
                field: FieldName::new(field),
                dtype: spec.dtype.clone(),
                unit_from: None,
                tz_from: None,
            });
        }
        for (physical, field) in [
            ("total_assets", "total_assets_asof"),
            (
                "total_hldr_eqy_exc_min_int",
                "total_hldr_eqy_exc_min_int_asof",
            ),
        ] {
            let spec = catalog
                .lookup("1d", field)
                .unwrap_or_else(|| panic!("1d:{field} is registered"));
            entries.push(SchemaMapEntry {
                source_column: physical.to_string(),
                field: FieldName::new(field),
                dtype: spec.dtype.clone(),
                unit_from: None,
                tz_from: None,
            });
        }
        SourceSchemaMap { entries }
    }

    fn q1_asof_fixture_registry(name: &str, source: SourceId) -> (DatasetRegistry, DatasetHandle) {
        let mut registry = DatasetRegistry::new();
        let handle = registry
            .register(DatasetDescriptor {
                name: name.to_string(),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: default_contract(q1_asof_contract_fields()),
                caliber: CaliberDecl { entries: vec![] },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source,
                storage: StorageHandle::new(1),
            })
            .unwrap();
        registry
            .mark_q1_asof(handle)
            .expect("the fixture derived dataset is registered");
        (registry, handle)
    }

    fn q1_asof_fixture_env(
        panel: &Path,
        dataset_name: &str,
        dataset: DatasetHandle,
        symbols: &[&str],
        source: SourceId,
        registry: DatasetRegistry,
        calendar: Arc<BoundCalendar>,
    ) -> AssembledDataEnv {
        let feed = Feed::new(&registry, &Gateway::new());
        let archive = Arc::new(Archive::new(&Store::new()));
        let mut env = AssembledDataEnv::legacy_test_parts(registry, feed, archive);
        let source_name = "q1_asof_panel_fixture".to_string();
        env.datasets.push((dataset_name.to_string(), dataset));
        env.dataset_sources
            .insert(dataset_name.to_string(), source_name.clone());
        env.source_roots
            .insert(source_name.clone(), panel.to_string_lossy().into_owned());
        env.source_schema_maps
            .insert(source_name.clone(), q1_asof_schema_map());
        env.sources.push((source_name, source));
        env.symbol_ids = symbols
            .iter()
            .map(|symbol| (stable_instrument_id(symbol).as_u64(), symbol.to_string()))
            .collect();
        env.bound_calendar = Some(calendar);
        env
    }

    fn q1_asof_spec(
        env: &AssembledDataEnv,
        dataset: DatasetHandle,
        symbols: &[&str],
        fields: &[&str],
        window: DateRange,
        as_of: Timestamp,
    ) -> PanelSpec {
        let output_fields = q1_asof_fields(fields)
            .into_iter()
            .map(|spec| spec.name)
            .collect::<Vec<_>>();
        let inputs = symbols
            .iter()
            .map(|symbol| {
                PanelInput::new(dataset, stable_instrument_id(symbol), output_fields.clone())
            })
            .collect();
        PanelSpec::try_new(
            &env.registry,
            &env.symbol_ids,
            "CN".to_string(),
            inputs,
            output_fields,
            window,
            as_of,
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap()
    }

    fn fixture_env(
        panel: &Path,
        dataset_name: &str,
        dataset: DatasetHandle,
        symbols: &[&str],
        source: SourceId,
        registry: DatasetRegistry,
        calendar: Arc<BoundCalendar>,
    ) -> AssembledDataEnv {
        let feed = Feed::new(&registry, &Gateway::new());
        let archive = Arc::new(Archive::new(&Store::new()));
        let mut env = AssembledDataEnv::legacy_test_parts(registry, feed, archive);
        let source_name = "q1_panel_fixture".to_string();
        env.datasets.push((dataset_name.to_string(), dataset));
        env.dataset_sources
            .insert(dataset_name.to_string(), source_name.clone());
        env.source_roots
            .insert(source_name.clone(), panel.to_string_lossy().into_owned());
        env.source_schema_maps
            .insert(source_name.clone(), q1_schema_map());
        env.sources.push((source_name, source));
        env.symbol_ids = symbols
            .iter()
            .map(|symbol| (stable_instrument_id(symbol).as_u64(), symbol.to_string()))
            .collect();
        env.bound_calendar = Some(calendar);
        env
    }

    fn q1_spec(
        env: &AssembledDataEnv,
        dataset: DatasetHandle,
        symbols: &[&str],
        fields: &[&str],
        window: DateRange,
        as_of: Timestamp,
    ) -> PanelSpec {
        let output_fields: Vec<FieldName> =
            fields.iter().map(|field| FieldName::new(*field)).collect();
        let inputs = symbols
            .iter()
            .map(|symbol| {
                PanelInput::new(dataset, stable_instrument_id(symbol), output_fields.clone())
            })
            .collect();
        PanelSpec::try_new(
            &env.registry,
            &env.symbol_ids,
            "CN".to_string(),
            inputs,
            output_fields,
            window,
            as_of,
            Frequency::Q1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap()
    }

    fn cell(panel: &Panel, field: &str, day: &str, instrument: &str) -> Option<f64> {
        let field_index = panel
            .fields()
            .iter()
            .position(|candidate| candidate.as_str() == field)
            .unwrap();
        let date_index = panel
            .dates()
            .binary_search(&td(day))
            .unwrap_or_else(|_| panic!("{day} is not on the panel axis"));
        let instrument_index = panel
            .instruments()
            .binary_search(&stable_instrument_id(instrument))
            .unwrap();
        let offset = date_index * panel.instruments().len() + instrument_index;
        let values = panel.core().channel_values(field_index).unwrap();
        let missing = panel.core().channel_missing(field_index).unwrap();
        missing[offset].is_none().then_some(values[offset])
    }

    fn ratio(panel: &Panel, day: &str, instrument: &str) -> Option<f64> {
        let numerator = cell(panel, "total_assets", day, instrument)?;
        let denominator = cell(panel, "total_hldr_eqy_exc_min_int", day, instrument)?;
        Some(numerator / denominator)
    }

    struct PanelRow {
        symbol: &'static str,
        end_date: &'static str,
        announced_on: &'static str,
        visible_date: &'static str,
        report_type: Option<f64>,
        comp_type: Option<i64>,
        total_assets: Option<f64>,
        equity: Option<f64>,
    }

    fn write_panel(path: &Path, rows: &[PanelRow]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("end_date", DataType::Utf8, false),
            Field::new("announced_on", DataType::Utf8, false),
            Field::new("visible_date", DataType::Utf8, false),
            Field::new("report_type", DataType::Float64, true),
            Field::new("comp_type", DataType::Int64, true),
            Field::new("total_assets", DataType::Float64, true),
            Field::new("total_hldr_eqy_exc_min_int", DataType::Float64, true),
        ]));
        let strings = |value: fn(&PanelRow) -> &'static str| {
            Arc::new(StringArray::from(
                rows.iter().map(|row| Some(value(row))).collect::<Vec<_>>(),
            )) as ArrayRef
        };
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                strings(|row| row.symbol),
                strings(|row| row.end_date),
                strings(|row| row.announced_on),
                strings(|row| row.visible_date),
                Arc::new(Float64Array::from(
                    rows.iter().map(|row| row.report_type).collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(Int64Array::from(
                    rows.iter().map(|row| row.comp_type).collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(Float64Array::from(
                    rows.iter().map(|row| row.total_assets).collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(Float64Array::from(
                    rows.iter().map(|row| row.equity).collect::<Vec<_>>(),
                )) as ArrayRef,
            ],
        )
        .unwrap();
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn q1_spec_accepts_research_raw_only() {
        let source = SourceId(11);
        let (registry, dataset) = q1_fixture_registry("q1_spec_fixture", source);
        let symbol = "600000.SH";
        let instrument = stable_instrument_id(symbol);
        let symbols = BTreeMap::from([(instrument.as_u64(), symbol.to_string())]);
        let window = DateRange::new(date("2023-10-01"), date("2024-04-26")).unwrap();
        let as_of = ts("2024-04-26T23:59:59");
        let make = |frequency: Frequency,
                    usage: Usage,
                    basis: PanelPriceBasis|
         -> Result<PanelSpec, DataError> {
            PanelSpec::try_new(
                &registry,
                &symbols,
                "CN".to_string(),
                vec![PanelInput::new(
                    dataset,
                    instrument,
                    vec![FieldName::new("total_assets")],
                )],
                vec![FieldName::new("total_assets")],
                window,
                as_of,
                frequency,
                None,
                usage,
                basis,
            )
        };
        make(Frequency::Q1, Usage::Research, PanelPriceBasis::Raw)
            .expect("Q1 research/raw spec is admitted");
        assert!(
            make(Frequency::Q1, Usage::Execution, PanelPriceBasis::Raw).is_err(),
            "Q1 execution panel must be rejected"
        );
        assert!(
            make(
                Frequency::Q1,
                Usage::Research,
                PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::FirstValid,
                },
            )
            .is_err(),
            "Q1 adjusted-price panel must be rejected"
        );
        assert!(
            make(Frequency::D1, Usage::Research, PanelPriceBasis::Raw).is_err(),
            "a Q1 dataset must not satisfy a D1 spec"
        );
        assert!(
            make(Frequency::W1, Usage::Research, PanelPriceBasis::Raw).is_err(),
            "other frequencies stay unsupported"
        );
    }

    fn calendar_lineage() -> PanelCalendarLineage {
        PanelCalendarLineage {
            source: "fixture_trade_cal".to_string(),
            market: "CN".to_string(),
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            published_at: Timestamp::from_micros(1_700_000_000_000_000),
            rule_schema: "cn_equity_sessions.v1".to_string(),
            content_fingerprint: "fixture-calendar-v1".to_string(),
        }
    }

    #[test]
    fn q1_version_rejects_mixed_frequencies_and_defaults_d1() {
        let source = SourceId(12);
        let (mut registry, q1_dataset) = q1_fixture_registry("q1_mixed_fixture", source);
        let d1_dataset = registry
            .register(DatasetDescriptor {
                name: "d1_mixed_fixture".to_string(),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: default_contract(vec![
                    registry.catalog().lookup("1d", "symbol").unwrap().clone(),
                    registry
                        .catalog()
                        .lookup("1d", "trade_date")
                        .unwrap()
                        .clone(),
                    registry.catalog().lookup("1d", "close").unwrap().clone(),
                ]),
                caliber: CaliberDecl { entries: vec![] },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source,
                storage: StorageHandle::new(1),
            })
            .unwrap();
        let instrument = stable_instrument_id("600000.SH");
        let as_of = ts("2024-04-26T23:59:59");
        let dates = [td("2024-04-26")];
        let inputs = [
            PanelInputLineage::new(
                instrument,
                vec![FieldName::new("close")],
                DataVersion::new(d1_dataset, "d1-fixture", Timestamp::from_micros(1)),
            ),
            PanelInputLineage::new(
                instrument,
                vec![FieldName::new("total_assets")],
                DataVersion::new(q1_dataset, "q1-fixture", Timestamp::from_micros(1)),
            ),
        ];
        let mixed = PanelVersion::try_new_for_axes_with_code_history(
            &registry,
            vec![FieldName::new("close"), FieldName::new("total_assets")],
            inputs.to_vec(),
            as_of,
            calendar_lineage(),
            None,
            PanelPriceBasis::Raw,
            &dates,
            &[instrument],
            None,
        );
        assert!(
            mixed.is_err(),
            "mixed-frequency PanelVersion lineage must fail closed"
        );
        // Empty inputs default to D1 (the pre-CR-201 constructor behavior).
        let d1 = PanelVersion::try_new_for_axes_with_code_history(
            &registry,
            vec![FieldName::new("close")],
            vec![],
            as_of,
            calendar_lineage(),
            None,
            PanelPriceBasis::Raw,
            &dates,
            &[],
            None,
        )
        .unwrap();
        assert_eq!(d1.frequency(), Frequency::D1);
        assert!(d1.q1_audit().is_none());
    }

    #[test]
    fn q1_panel_projection_pit_gate_missing_cells_and_audit() {
        let temp = tempfile::tempdir().unwrap();
        let panel_path = temp.path().join("q1.parquet");
        write_panel(
            &panel_path,
            &[
                // Instrument A: the 2023-12-31 report is visible before the
                // cutoff; the 2024-03-31 report is announced on a Saturday
                // but only becomes visible on 2024-05-06.
                PanelRow {
                    symbol: "600000.SH",
                    end_date: "20231231",
                    announced_on: "20240329",
                    visible_date: "20240401",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(100.0),
                    equity: Some(50.0),
                },
                PanelRow {
                    symbol: "600000.SH",
                    end_date: "20231231",
                    announced_on: "20240329",
                    visible_date: "20240401",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(100.0),
                    equity: Some(50.0),
                },
                PanelRow {
                    symbol: "600000.SH",
                    end_date: "20240331",
                    announced_on: "20240427",
                    visible_date: "20240506",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(200.0),
                    equity: Some(80.0),
                },
                // Instrument B: no visible Q1 report; a comp_type=2 row for
                // the same period must be excluded (caliber filter).
                PanelRow {
                    symbol: "000001.SZ",
                    end_date: "20231231",
                    announced_on: "20240329",
                    visible_date: "20240401",
                    report_type: Some(4.0),
                    comp_type: Some(1),
                    total_assets: Some(300.0),
                    equity: Some(100.0),
                },
                PanelRow {
                    symbol: "000001.SZ",
                    end_date: "20240331",
                    announced_on: "20240425",
                    visible_date: "20240426",
                    report_type: Some(1.0),
                    comp_type: Some(2),
                    total_assets: Some(999.0),
                    equity: Some(999.0),
                },
            ],
        );
        let source = SourceId(13);
        let (registry, dataset) = q1_fixture_registry("cn_equity_financials_q1_fixture", source);
        let calendar = fixture_calendar();
        let env = fixture_env(
            &panel_path,
            "cn_equity_financials_q1_fixture",
            dataset,
            &["600000.SH", "000001.SZ"],
            source,
            registry,
            calendar.clone(),
        );
        let window = DateRange::new(date("2023-10-01"), date("2024-04-26")).unwrap();
        let spec = q1_spec(
            &env,
            dataset,
            &["600000.SH", "000001.SZ"],
            &Q1_FIELDS,
            window,
            ts("2024-04-26T23:59:59"),
        );
        let panel = assemble_q1_panel(&env, &spec, &research_day("2024-04-26"), &calendar).unwrap();
        assert_eq!(
            panel.dates(),
            &[td("2023-12-31"), td("2024-03-31")],
            "the Q1 axis is the calendar quarter grid, not trading days"
        );
        assert!(
            panel
                .instruments()
                .contains(&stable_instrument_id("000001.SZ"))
                && panel
                    .instruments()
                    .contains(&stable_instrument_id("600000.SH"))
        );
        let version = panel.version();
        assert_eq!(version.frequency(), Frequency::Q1);
        let audit = version.q1_audit().expect("Q1 panel carries its audit");
        assert_eq!(audit.cutoff_day(), td("2024-04-26"));
        assert_eq!(audit.visibility_policy(), Q1_VISIBILITY_POLICY);
        assert_eq!(audit.restatement_policy(), Q1_RESTATEMENT_POLICY);
        // A duplicate identical same-announcement row is not a conflict.
        assert_eq!(ratio(&panel, "2023-12-31", "600000.SH"), Some(2.0));
        assert_eq!(ratio(&panel, "2023-12-31", "000001.SZ"), Some(3.0));
        // end_date 2024-03-31 is already <= the cutoff, but the row is not
        // visible until 2024-05-06: end_date is never a visibility key.
        assert_eq!(
            cell(&panel, "total_assets", "2024-03-31", "600000.SH"),
            None
        );
        assert_eq!(
            cell(&panel, "total_assets", "2024-03-31", "000001.SZ"),
            None
        );
        // The grid row exists for every instrument: absence of a report is a
        // Missing cell, never an omitted axis row.
        assert_eq!(panel.dates().len(), 2);
        let report_period = |symbol: &str, panel: &Panel| {
            panel
                .version()
                .q1_audit()
                .unwrap()
                .last_report_periods()
                .get(&stable_instrument_id(symbol))
                .copied()
        };
        assert_eq!(report_period("600000.SH", &panel), Some(td("2023-12-31")));
        assert_eq!(report_period("000001.SZ", &panel), Some(td("2023-12-31")));
        let ages = panel.version().q1_audit().unwrap().last_report_age_days();
        assert_eq!(
            ages[&stable_instrument_id("600000.SH")],
            date("2024-04-26").days() - date("2023-12-31").days()
        );

        // After 2024-05-06 the later report becomes visible for A only; B's
        // comp_type=2 row stays out, so the 2024-03-31 cell stays missing.
        let later_window = DateRange::new(date("2023-10-01"), date("2024-05-06")).unwrap();
        let later_spec = q1_spec(
            &env,
            dataset,
            &["600000.SH", "000001.SZ"],
            &Q1_FIELDS,
            later_window,
            ts("2024-05-06T23:59:59"),
        );
        let later =
            assemble_q1_panel(&env, &later_spec, &research_day("2024-05-06"), &calendar).unwrap();
        assert_eq!(ratio(&later, "2024-03-31", "600000.SH"), Some(2.5));
        assert_eq!(
            cell(&later, "total_assets", "2024-03-31", "000001.SZ"),
            None
        );
        assert_eq!(report_period("600000.SH", &later), Some(td("2024-03-31")));
        assert_eq!(report_period("000001.SZ", &later), Some(td("2023-12-31")));
        // The audit never truncates a stale instrument: B keeps its old
        // report and the age is recorded, not zeroed.
        assert_eq!(
            later.version().q1_audit().unwrap().last_report_age_days()
                [&stable_instrument_id("000001.SZ")],
            date("2024-05-06").days() - date("2023-12-31").days()
        );
        // Different cutoffs commit different identities (cutoff instant and
        // selected grid), so the panel version fingerprint moves with them.
        assert_ne!(panel.version().fingerprint(), later.version().fingerprint());
    }

    #[test]
    fn q1_panel_same_announcement_conflict_fails_closed() {
        let temp = tempfile::tempdir().unwrap();
        let panel_path = temp.path().join("q1-conflict.parquet");
        write_panel(
            &panel_path,
            &[
                PanelRow {
                    symbol: "600000.SH",
                    end_date: "20231231",
                    announced_on: "20240329",
                    visible_date: "20240401",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(100.0),
                    equity: Some(50.0),
                },
                PanelRow {
                    symbol: "600000.SH",
                    end_date: "20231231",
                    announced_on: "20240329",
                    visible_date: "20240401",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(101.0),
                    equity: Some(50.0),
                },
            ],
        );
        let source = SourceId(14);
        let (registry, dataset) = q1_fixture_registry("cn_equity_financials_q1_fixture", source);
        let calendar = fixture_calendar();
        let env = fixture_env(
            &panel_path,
            "cn_equity_financials_q1_fixture",
            dataset,
            &["600000.SH"],
            source,
            registry,
            calendar.clone(),
        );
        let window = DateRange::new(date("2023-10-01"), date("2024-04-26")).unwrap();
        let spec = q1_spec(
            &env,
            dataset,
            &["600000.SH"],
            &Q1_FIELDS,
            window,
            ts("2024-04-26T23:59:59"),
        );
        let error = assemble_q1_panel(&env, &spec, &research_day("2024-04-26"), &calendar)
            .expect_err("same-announcement conflicting values must fail closed");
        assert!(
            format!("{error:?}").contains("conflicting versions"),
            "unexpected error: {error:?}"
        );
    }

    /// Lead ruling 2026-11-15: the derived daily as-of projection's visible
    /// gate, version carry and missing behavior. This is a labelled
    /// mathematical fixture (not market evidence): the values are chosen to
    /// pin before/on/after an announcement, a later restatement, a later
    /// report period and a missing source cell.
    #[test]
    fn q1_asof_daily_projection_visible_gate_versions_and_missing() {
        let temp = tempfile::tempdir().unwrap();
        let panel_path = temp.path().join("q1_asof.parquet");
        write_panel(
            &panel_path,
            &[
                // A: annual report visible 2024-04-01, then a restatement of
                // the same period visible 2024-04-26, then the Q1 report
                // visible 2024-04-29 (announced 2024-04-26).
                PanelRow {
                    symbol: "600000.SH",
                    end_date: "20231231",
                    announced_on: "20240329",
                    visible_date: "20240401",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(100.0),
                    equity: Some(50.0),
                },
                PanelRow {
                    symbol: "600000.SH",
                    end_date: "20231231",
                    announced_on: "20240425",
                    visible_date: "20240426",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(120.0),
                    equity: Some(60.0),
                },
                // The latest visible row carries a missing equity cell: the
                // derived panel must stay missing there (no fallback to the
                // older 60.0 even though it is still in the file).
                PanelRow {
                    symbol: "600000.SH",
                    end_date: "20240331",
                    announced_on: "20240426",
                    visible_date: "20240429",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(200.0),
                    equity: None,
                },
                // B: only a missing-equity annual row ever becomes visible.
                PanelRow {
                    symbol: "000001.SZ",
                    end_date: "20231231",
                    announced_on: "20240329",
                    visible_date: "20240401",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(300.0),
                    equity: None,
                },
                // C: announced 2024-04-29, visible 2024-04-30; never known
                // before its visibility row.
                PanelRow {
                    symbol: "000002.SZ",
                    end_date: "20231231",
                    announced_on: "20240429",
                    visible_date: "20240430",
                    report_type: Some(1.0),
                    comp_type: Some(1),
                    total_assets: Some(400.0),
                    equity: Some(80.0),
                },
            ],
        );
        let source = SourceId(15);
        let (registry, dataset) =
            q1_asof_fixture_registry("cn_equity_financials_q1_asof_fixture", source);
        let calendar = fixture_calendar();
        let symbols = ["600000.SH", "000001.SZ", "000002.SZ"];
        let env = q1_asof_fixture_env(
            &panel_path,
            "cn_equity_financials_q1_asof_fixture",
            dataset,
            &symbols,
            source,
            registry,
            calendar.clone(),
        );
        let window = DateRange::new(date("2023-12-29"), date("2024-05-06")).unwrap();
        let spec = q1_asof_spec(
            &env,
            dataset,
            &symbols,
            &["total_assets_asof", "total_hldr_eqy_exc_min_int_asof"],
            window,
            ts("2024-05-06T23:59:59"),
        );
        let panel =
            assemble_q1_asof_d1_panel(&env, &spec, &research_day("2024-05-06"), &calendar).unwrap();
        assert_eq!(
            panel.dates(),
            &[
                td("2023-12-29"),
                td("2024-01-02"),
                td("2024-03-29"),
                td("2024-04-01"),
                td("2024-04-26"),
                td("2024-04-29"),
                td("2024-04-30"),
                td("2024-05-06"),
            ],
            "the as-of axis is the admitted trading-day grid"
        );
        assert_eq!(panel.version().frequency(), Frequency::D1);
        assert!(
            panel.version().q1_audit().is_none(),
            "the derived D1 panel is not a Q1 report-period panel"
        );
        let assets =
            |symbol: &str, day: &str| q1_asof_cell(&panel, "total_assets_asof", day, symbol);
        let equity = |symbol: &str, day: &str| {
            q1_asof_cell(&panel, "total_hldr_eqy_exc_min_int_asof", day, symbol)
        };
        // Before the first visibility row: missing (no back-fill, no leak).
        for day in ["2023-12-29", "2024-01-02", "2024-03-29"] {
            assert_eq!(assets("600000.SH", day), None, "600519 assets {day}");
            assert_eq!(equity("600000.SH", day), None, "600519 equity {day}");
        }
        // On the visibility day the value appears; the announcement day
        // itself (2024-03-29) is excluded above.
        assert_eq!(assets("600000.SH", "2024-04-01"), Some(100.0));
        assert_eq!(equity("600000.SH", "2024-04-01"), Some(50.0));
        // The 2024-04-25 restatement is visible on 2024-04-26 and carries
        // until the newest report period becomes visible.
        assert_eq!(assets("600000.SH", "2024-04-26"), Some(120.0));
        assert_eq!(equity("600000.SH", "2024-04-26"), Some(60.0));
        // 2024-03-31 (announced 2024-04-26) is visible on 2024-04-29; its
        // assets cell is known, its missing equity cell stays missing — the
        // older 60.0 is never substituted.
        assert_eq!(assets("600000.SH", "2024-04-29"), Some(200.0));
        assert_eq!(equity("600000.SH", "2024-04-29"), None);
        assert_eq!(assets("600000.SH", "2024-04-30"), Some(200.0));
        assert_eq!(equity("600000.SH", "2024-04-30"), None);
        assert_eq!(assets("600000.SH", "2024-05-06"), Some(200.0));
        assert_eq!(equity("600000.SH", "2024-05-06"), None);
        // B: a missing source cell stays missing; the known cell carries
        // from its visibility day.
        assert_eq!(assets("000001.SZ", "2024-03-29"), None);
        assert_eq!(assets("000001.SZ", "2024-04-01"), Some(300.0));
        assert_eq!(equity("000001.SZ", "2024-04-01"), None);
        assert_eq!(assets("000001.SZ", "2024-05-06"), Some(300.0));
        // C: announced 2024-04-29, visible 2024-04-30; nothing before.
        assert_eq!(assets("000002.SZ", "2024-04-29"), None);
        assert_eq!(assets("000002.SZ", "2024-04-30"), Some(400.0));
        assert_eq!(equity("000002.SZ", "2024-04-30"), Some(80.0));
        // The derived DataVersion commits the rule, the flat panel file
        // identity and the bound calendar content fingerprint.
        let lineage = &panel.version().inputs()[0].version;
        assert!(
            lineage
                .fingerprint
                .starts_with("q1_asof_visible_row_v1:panel_file_stat_v1:"),
            "unexpected as-of lineage fingerprint {}",
            lineage.fingerprint
        );
        assert!(
            lineage
                .fingerprint
                .ends_with(calendar.lineage().content_fingerprint()),
            "the calendar content fingerprint must ride the derived version: {}",
            lineage.fingerprint
        );

        // An earlier cutoff cannot see the 2024-04-29 visibility row.
        let early_window = DateRange::new(date("2024-04-01"), date("2024-04-26")).unwrap();
        let early_spec = q1_asof_spec(
            &env,
            dataset,
            &symbols,
            &["total_assets_asof", "total_hldr_eqy_exc_min_int_asof"],
            early_window,
            ts("2024-04-26T23:59:59"),
        );
        let early =
            assemble_q1_asof_d1_panel(&env, &early_spec, &research_day("2024-04-26"), &calendar)
                .unwrap();
        assert_eq!(
            early.dates(),
            &[td("2024-04-01"), td("2024-04-26")],
            "the earlier cutoff trims the derived axis"
        );
        assert_eq!(
            q1_asof_cell(&early, "total_assets_asof", "2024-04-01", "600000.SH"),
            Some(100.0)
        );
        assert_eq!(
            q1_asof_cell(&early, "total_assets_asof", "2024-04-26", "600000.SH"),
            Some(120.0)
        );
        assert_eq!(
            q1_asof_cell(&early, "total_assets_asof", "2024-04-26", "000002.SZ"),
            None
        );
    }

    fn q1_asof_cell(panel: &Panel, field: &str, day: &str, symbol: &str) -> Option<f64> {
        let field_index = panel
            .fields()
            .iter()
            .position(|candidate| candidate.as_str() == field)
            .unwrap();
        let date_index = panel
            .dates()
            .binary_search(&td(day))
            .unwrap_or_else(|_| panic!("{day} is not on the panel axis"));
        let instrument_index = panel
            .instruments()
            .binary_search(&stable_instrument_id(symbol))
            .unwrap();
        let offset = date_index * panel.instruments().len() + instrument_index;
        let values = panel.core().channel_values(field_index).unwrap();
        let missing = panel.core().channel_missing(field_index).unwrap();
        missing[offset].is_none().then_some(values[offset])
    }

    #[test]
    fn q1_visibility_and_caliber_integrity_fails_closed() {
        let calendar = fixture_calendar();
        let decision = td("2024-04-26");
        let row = |announced, visible, report_type| Q1SelectedRow {
            announced_on: date(announced),
            visible_date: date(visible),
            report_type,
            values: vec![Some(1.0)],
        };
        validate_selected_row(
            &calendar,
            decision,
            date("2023-12-31"),
            &row("2024-03-29", "2024-04-01", Some(1.0)),
        )
        .unwrap();
        // visible must be strictly after the announcement.
        assert!(
            validate_selected_row(
                &calendar,
                decision,
                date("2023-12-31"),
                &row("2024-04-01", "2024-04-01", Some(1.0)),
            )
            .is_err()
        );
        // visible_date must be a bound-calendar trading day (04-27 is not).
        assert!(
            validate_selected_row(
                &calendar,
                td("2024-04-29"),
                date("2023-12-31"),
                &row("2024-04-25", "2024-04-27", Some(1.0)),
            )
            .is_err()
        );
        // report_type is required and must be one of {1,4,5}.
        assert!(
            validate_selected_row(
                &calendar,
                decision,
                date("2023-12-31"),
                &row("2024-03-29", "2024-04-01", None),
            )
            .is_err()
        );
        assert!(
            validate_selected_row(
                &calendar,
                decision,
                date("2023-12-31"),
                &row("2024-03-29", "2024-04-01", Some(2.0)),
            )
            .is_err()
        );
        // A row after the decision day cannot be committed even by mistake.
        assert!(
            validate_selected_row(
                &calendar,
                decision,
                date("2024-03-31"),
                &row("2024-04-27", "2024-05-06", Some(1.0)),
            )
            .is_err()
        );
    }

    fn real_panel_path() -> std::path::PathBuf {
        std::env::var_os("ALFARS_TEST_Q1_PANEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from("/workspace/alfa.rs/.data/quarterly/financials_q1.parquet")
            })
    }

    fn real_tushare_root() -> std::path::PathBuf {
        std::env::var_os("ALFARS_TEST_TUSHARE_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("/workspace/alfa.rs/.data/tushare"))
    }

    /// CR-201 §3.1: the descriptor-only `config_q1.toml` cannot execute a
    /// panel (no calendar, no instrument supply). The real-data anchor builds
    /// the combined execution config in a tempdir: the real Q1 panel source +
    /// the real Tushare calendar/supply. No market value is fabricated.
    fn real_q1_env() -> (AssembledDataEnv, Arc<BoundCalendar>) {
        let panel = real_panel_path();
        assert!(
            panel.is_file(),
            "real Q1 panel missing: {} (set ALFARS_TEST_Q1_PANEL)",
            panel.display()
        );
        let tushare = real_tushare_root();
        assert!(
            tushare.is_dir(),
            "real Tushare lake missing: {} (set ALFARS_TEST_TUSHARE_ROOT)",
            tushare.display()
        );
        let escape = |path: &Path| {
            path.to_string_lossy()
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
        };
        let config = format!(
            r#"
version = 1

[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

[[instrument.symbols]]
symbol = "600519.SH"
asset_class = "equity"

[[instrument.symbols]]
symbol = "000002.SZ"
asset_class = "equity"

[[instrument.symbols]]
symbol = "000651.SZ"
asset_class = "equity"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{}" }}

[[data.sources]]
name = "q1_panel"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{}", layout = "panel_file" }}

[data.sources.rename]
ts_code = "symbol"
end_date = "end_date"
announced_on = "announced_on"
visible_date = "visible_date"
report_type = "report_type"
comp_type = "comp_type"
total_assets = "total_assets"
total_hldr_eqy_exc_min_int = "total_hldr_eqy_exc_min_int"

[data.routes]
"1q" = "cn_equity_financials_q1"

[[data.datasets]]
name = "cn_equity_financials_q1"
source = "q1_panel"
frequency = "1q"

[[data.market_inputs]]
market = "CN"
frequency = "1q"
dataset = "cn_equity_financials_q1"
"#,
            escape(&tushare),
            escape(&panel)
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config_q1_engine.toml");
        std::fs::write(&path, config).unwrap();
        let env = crate::storage::config::from_config(&path).unwrap_or_else(|error| {
            panic!("combined Q1 execution config must assemble: {error:?}")
        });
        let calendar = env.bound_calendar().unwrap();
        (env, calendar)
    }

    #[test]
    fn q1_real_panel_cutoff_ladder_matches_plan_reference() {
        let _ = testkit::require_tushare_root("q1_real_panel_cutoff_ladder_matches_plan_reference");
        let (env, calendar) = real_q1_env();
        let dataset = env
            .registry
            .resolve("cn_equity_financials_q1")
            .expect("real Q1 dataset resolves");
        let symbols = ["600519.SH", "000002.SZ", "000651.SZ"];
        let window = DateRange::new(date("2023-10-01"), date("2024-06-28")).unwrap();
        let last = |day: &str| -> Panel {
            let spec = q1_spec(
                &env,
                dataset,
                &symbols,
                &Q1_FIELDS,
                window,
                ts(&format!("{day}T23:59:59")),
            );
            let panel = assemble_q1_panel(&env, &spec, &research_day(day), &calendar)
                .unwrap_or_else(|error| panic!("real Q1 projection at {day} failed: {error:?}"));
            assert_eq!(panel.version().frequency(), Frequency::Q1);
            assert_eq!(
                panel.version().q1_audit().unwrap().visibility_policy(),
                Q1_VISIBILITY_POLICY
            );
            panel
        };
        let assert_ratio = |panel: &Panel, instrument: &str, day: &str, expected: f64| {
            let period = panel
                .version()
                .q1_audit()
                .unwrap()
                .last_report_periods()
                .get(&stable_instrument_id(instrument))
                .copied()
                .unwrap_or_else(|| panic!("{instrument} has no selected Q1 report"));
            assert_eq!(
                period,
                td(day),
                "{instrument} selected period at cutoff {:?}",
                panel.version().q1_audit().unwrap().cutoff_day()
            );
            let actual = ratio(panel, day, instrument)
                .unwrap_or_else(|| panic!("{instrument} has no value at {day}"));
            assert!(
                (actual - expected).abs() <= 1e-12,
                "{instrument} book_leverage at {day}: {actual:.12} vs plan {expected:.12}"
            );
        };

        // Plan §8: 2024-04-26 selects the 2023-12-31 reports.
        let panel = last("2024-04-26");
        assert_ratio(&panel, "600519.SH", "2023-12-31", 1.264438569142);
        assert_ratio(&panel, "000002.SZ", "2023-12-31", 6.000568183548);
        // 2024-03-31 is already <= the cutoff, but 600519's report is not
        // visible until 2024-04-29: end_date is not a visibility key.
        assert_eq!(
            cell(&panel, "total_assets", "2024-03-31", "600519.SH"),
            None
        );
        assert_eq!(
            panel.version().q1_audit().unwrap().cutoff_day(),
            td("2024-04-26")
        );
        // A Saturday announcement day (04-27) resolves to Friday 04-26.
        let saturday = last("2024-04-27");
        assert_ratio(&saturday, "600519.SH", "2023-12-31", 1.264438569142);
        // 2024-04-29: 600519 switches exactly on its visible_date.
        let monday = last("2024-04-29");
        assert_ratio(&monday, "600519.SH", "2024-03-31", 1.191016627953);
        assert_ratio(&monday, "000002.SZ", "2023-12-31", 6.000568183548);
        // 2024-04-30: 000002's announcement day is still excluded (visible
        // 2024-05-06), 600519 keeps the Q1 report.
        let april_end = last("2024-04-30");
        assert_ratio(&april_end, "000002.SZ", "2023-12-31", 6.000568183548);
        assert_ratio(&april_end, "600519.SH", "2024-03-31", 1.191016627953);
        // 2024-05-06: 000002 switches on its visible_date.
        let may = last("2024-05-06");
        assert_ratio(&may, "000002.SZ", "2024-03-31", 5.840681551820);
        // 2024-06-28: the full plan §8 three-instrument reference set.
        let june = last("2024-06-28");
        assert_ratio(&june, "600519.SH", "2024-03-31", 1.191016627953);
        assert_ratio(&june, "000002.SZ", "2024-03-31", 5.840681551820);
        assert_ratio(&june, "000651.SZ", "2024-03-31", 3.133491688872);
        let ages = june.version().q1_audit().unwrap().last_report_age_days();
        assert_eq!(
            ages[&stable_instrument_id("600519.SH")],
            (date("2024-06-28").days() - date("2024-03-31").days())
        );
    }
}
