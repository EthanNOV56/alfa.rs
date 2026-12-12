//! Hive/positional Parquet file location, batch scanning, and `DataSource` impl for `ParquetFileSource` (L1).

use crate::schema::types::*;
use alfars_core::time::{DateRange, Timestamp};
use arrow::array::Array;

use super::parquet_layout::{
    FileLayout, ParquetFileSource, ParquetLayout, arrow_str_at, collect_leaf, collect_year,
    date_in_window, discover_hive_leaves, event_kind_of, parse_date_leaf, partition_date_of,
    partition_symbol_of, push_arrow_scalar, sample_hive_schema_from_leaves, validate_1d_panel_file,
    validate_calendar_file, validate_file_layout, validate_hive_layout, validate_panel_file,
};

impl ParquetFileSource {
    /// Resolve the tick file(s) for a dataset+window under the layout
    /// contract (cr-050 A-06): date leaf (dir or file) + optional year/month
    /// parents + per-symbol dir / daily-mixed file. Deterministic output of the
    /// layout validation; replaces the old first-any-file scan.
    pub fn locate(
        &self,
        dataset: &crate::DatasetHandle,
        window: Option<alfars_core::time::DateRange>,
        symbol: Option<&str>,
    ) -> Result<Vec<String>, DataError> {
        validate_file_layout(&self.root, self.id)?;
        let mut out = Vec::new();
        // Walk root entries; classify by layout shape (per-symbol: date/symbol/…;
        // daily-mixed: date file or date dir with files).
        let entries = std::fs::read_dir(&self.root).map_err(|e| DataError::Transport {
            source: self.id,
            reason: format!("read root {}: {e}", self.root),
        })?;
        for entry in entries.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            // Year parent (4-digit) or date leaf (8-digit) or month parent.
            if name.len() == 4 && name.chars().all(|c| c.is_ascii_digit()) && p.is_dir() {
                collect_year(self.id, &p, &name, window, symbol, &mut out);
            } else if let Some(date) = parse_date_leaf(&name, None, None)
                && date_in_window(date, window)
            {
                collect_leaf(self.id, &p, &name, symbol, &mut out);
            }
        }
        out.sort();
        let _ = dataset;
        Ok(out)
    }

    /// Native Arrow/Parquet hive scan (ADR-008 Stage 1a; replaces DataFusion):
    /// deterministic hive partition discovery (`trade_date=YYYYMMDD/` or
    /// `year=YYYY/trade_date=YYYYMMDD/`), lexicographic window pruning before
    /// opening Parquet footers, bounded schema sampling with fail-closed column
    /// projection via `ProjectionMask`, row-level `code` symbol filtering, and
    /// chunked `RecordBatch` streaming (zero DataFusion, zero Tokio runtime).
    pub fn hive_scan(
        &self,
        window: Option<DateRange>,
        fields: Option<&[String]>,
    ) -> Result<Vec<TypedRawRow>, DataError> {
        let transport = |reason: String| DataError::Transport {
            source: self.id,
            reason,
        };
        if self.partition_keys.is_empty() {
            return Err(DataError::Internal {
                reason: "hive_scan without hive partition keys (engine mismatch)".to_string(),
            });
        }
        let bound = match window {
            Some(w) => {
                let start = chrono::NaiveDate::try_from(w.start())
                    .map_err(|e| transport(format!("window start out of range: {e}")))?
                    .format("%Y%m%d")
                    .to_string();
                let end = chrono::NaiveDate::try_from(w.end())
                    .map_err(|e| transport(format!("window end out of range: {e}")))?
                    .format("%Y%m%d")
                    .to_string();
                Some((start, end))
            }
            None => None,
        };

        let leaves = discover_hive_leaves(&self.root, &self.partition_keys, self.id)?;
        // Bounded schema sampling (cr-057alpha batch 5): sample ONE in-window
        // file (or any leaf for empty-window scans) so cross-year Utf8/LargeUtf8
        // drift does not abort schema inspection.
        let file_schema =
            sample_hive_schema_from_leaves(&leaves, bound.as_ref(), &self.root, self.id)?;

        // Fail-closed projection validation (cr-057alpha batch 5): a requested
        // column the file schema does not carry (and that is no partition key)
        // is a hard error, never a silently absent field.
        if let Some(fields) = fields {
            for field in fields {
                if file_schema.field_with_name(field).is_err()
                    && !self.partition_keys.iter().any(|k| k == field)
                {
                    return Err(DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!(
                            "{field} (hive file schema has no such column; contract projection unfulfillable)"
                        ),
                    });
                }
            }
        }
        if self.symbol.is_some() && file_schema.field_with_name("code").is_err() {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: "code (hive symbol row filter)".to_string(),
            });
        }

        let has_trade_date_key = self.partition_keys.iter().any(|k| k == "trade_date");
        let requested_set: Option<std::collections::HashSet<&str>> =
            fields.map(|fs| fs.iter().map(String::as_str).collect());
        let mut rows = Vec::new();

        for (day_str, dir) in &leaves {
            if let Some((start, end)) = &bound
                && (day_str.as_str() < start.as_str() || day_str.as_str() > end.as_str())
            {
                continue;
            }
            let day_i64: i64 = if has_trade_date_key {
                day_str.parse().map_err(|_| {
                    transport(format!(
                        "trade_date partition value {day_str:?} not YYYYMMDD"
                    ))
                })?
            } else {
                0
            };

            let mut parquet_files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
                .map_err(|e| transport(format!("read {}: {e}", dir.display())))?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "parquet"))
                .collect();
            parquet_files.sort();

            for path in parquet_files {
                let file = std::fs::File::open(&path)
                    .map_err(|e| transport(format!("{}: {e}", path.display())))?;
                let builder =
                    parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                        .map_err(|e| transport(format!("{}: {e}", path.display())))?;
                let arrow_schema = builder.schema().clone();

                if self.symbol.is_some() && arrow_schema.field_with_name("code").is_err() {
                    return Err(DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: "code (hive symbol row filter)".to_string(),
                    });
                }

                let reader = if let Some(req) = &requested_set {
                    let mut root_indices = Vec::new();
                    for (idx, field) in arrow_schema.fields().iter().enumerate() {
                        let name = field.name().as_str();
                        let needed_for_output =
                            req.contains(name) && !self.partition_keys.iter().any(|k| k == name);
                        let needed_for_symbol = self.symbol.is_some() && name == "code";
                        if needed_for_output || needed_for_symbol {
                            root_indices.push(idx);
                        }
                    }
                    let mask = parquet::arrow::ProjectionMask::roots(
                        builder.parquet_schema(),
                        root_indices,
                    );
                    builder
                        .with_projection(mask)
                        .with_batch_size(16_384)
                        .build()
                        .map_err(|e| transport(format!("{}: {e}", path.display())))?
                } else {
                    builder
                        .with_batch_size(16_384)
                        .build()
                        .map_err(|e| transport(format!("{}: {e}", path.display())))?
                };

                for batch_res in reader {
                    let batch =
                        batch_res.map_err(|e| transport(format!("{}: {e}", path.display())))?;
                    let batch_schema = batch.schema();
                    let code_col_idx = self
                        .symbol
                        .as_ref()
                        .and_then(|_| batch_schema.index_of("code").ok());
                    let emit_cols: Vec<(usize, String)> = batch_schema
                        .fields()
                        .iter()
                        .enumerate()
                        .filter_map(|(c, f)| {
                            let name = f.name().as_str();
                            if self.partition_keys.iter().any(|k| k == name) {
                                return None;
                            }
                            if let Some(req) = &requested_set
                                && !req.contains(name)
                            {
                                return None;
                            }
                            Some((c, name.to_string()))
                        })
                        .collect();

                    for r in 0..batch.num_rows() {
                        if let Some(sym) = &self.symbol {
                            let Some(ci) = code_col_idx else {
                                return Err(DataError::UnknownReference {
                                    kind: ReferenceKind::Field,
                                    key: "code (hive symbol row filter)".to_string(),
                                });
                            };
                            if arrow_str_at(batch.column(ci).as_ref(), r) != Some(sym.as_str()) {
                                continue;
                            }
                        }
                        let mut values =
                            Vec::with_capacity(emit_cols.len() + usize::from(has_trade_date_key));
                        for (c, name) in &emit_cols {
                            push_arrow_scalar(batch.column(*c).as_ref(), r, name, &mut values);
                        }
                        if has_trade_date_key {
                            values
                                .push((FieldName::new("trade_date"), TypedValue::Integer(day_i64)));
                        }
                        rows.push(TypedRawRow { values });
                    }
                }
            }
        }
        Ok(rows)
    }
}
// (date leaf required, optional year/month parents, layout shapes,
// naming equivalence classes). Fail-fast at register time; deterministic
// file resolution replaces the old first-any-file scan.

impl DataSource for ParquetFileSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            source: self.id,
            capabilities: vec![Capability::FileScan],
            schema_map: self.schema_map.clone(),
            derived_fields: vec![],
        }
    }

    fn validate(&self) -> Result<(), DataError> {
        match self.layout {
            ParquetLayout::PanelFileQ1 => {
                return validate_panel_file(&self.root, &self.schema_map, self.id);
            }
            ParquetLayout::PanelFile1d => {
                return validate_1d_panel_file(&self.root, &self.schema_map, self.id);
            }
            ParquetLayout::CalendarFile => {
                return validate_calendar_file(&self.root, self.id);
            }
            ParquetLayout::DateLeafOrHive => {}
        }
        // Engine by declaration (cr-057alpha §D batch 4): hive-keyed sources
        // validate the hive layout family; the positional family keeps the
        // cr-050 validator during the migration period (dual engine).
        if self.partition_keys.is_empty() {
            validate_file_layout(&self.root, self.id)?;
        } else {
            validate_hive_layout(&self.root, &self.partition_keys, self.id)?;
        }
        Ok(())
    }

    fn subscribe(&mut self, _list: &SubscriptionList) -> Result<FeedStream, DataError> {
        Err(DataError::UnsupportedCapability {
            source: self.id,
            capability: Capability::Stream,
        })
    }

    fn pull_batch(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        self.pull_batch_impl(dataset, window, cursor, None)
    }

    fn pull_batch_projected(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        cursor: Option<&SyncCursor>,
        projected_canonical_fields: Option<&[String]>,
        _max_threads: usize,
    ) -> Result<RawBatch, DataError> {
        self.pull_batch_impl(dataset, window, cursor, projected_canonical_fields)
    }

    fn cursor(&self, _dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError> {
        Ok(None)
    }

    fn ack(&mut self, _dataset: &DatasetHandle, _cursor: &SyncCursor) -> Result<(), DataError> {
        Ok(())
    }

    fn is_single_file_panel(&self) -> bool {
        self.layout == ParquetLayout::PanelFile1d
    }

    fn pull_columnar_projected(
        &mut self,
        _dataset: &DatasetHandle,
        window: Option<DateRange>,
        projected_canonical_fields: Option<&[String]>,
        contract: &DataContract,
        supply: Option<&std::collections::HashSet<String>>,
    ) -> Result<Option<ColumnarBatch>, DataError> {
        if self.layout != ParquetLayout::PanelFile1d
            || !contract.cross_rules.is_empty()
            || self
                .schema_map
                .entries
                .iter()
                .any(|e| e.unit_from.is_some() || e.tz_from.is_some())
        {
            return Ok(None);
        }
        let projection = self.projected_physical_columns(projected_canonical_fields);
        self.scan_1d_panel_columnar(window, projection.as_deref(), contract, supply)
    }
}

impl ParquetFileSource {
    fn pull_batch_impl(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        _cursor: Option<&SyncCursor>,
        projected_canonical_fields: Option<&[String]>,
    ) -> Result<RawBatch, DataError> {
        match self.layout {
            // CR-201 §3.4/§3.7: the flat Q1 panel carries every announced version;
            // selecting the version visible at a cutoff (`visible_date <=
            // cutoff`, the sole gate) is a PIT projection owned by the Q1 panel
            // batch. This batch registers and validates the descriptor only, so
            // an unpinned raw scan fails closed rather than pretending a window
            // or cutoff was applied.
            ParquetLayout::PanelFileQ1 => {
                let _ = (dataset, window);
                return Err(DataError::UnsupportedLayout {
                    source: self.id,
                    layout: "panel_file pull requires the CR-201 Q1 PIT/panel projection (visible_date <= cutoff); descriptor registration only in this batch"
                        .to_string(),
                });
            }
            ParquetLayout::CalendarFile => {
                let _ = (dataset, window);
                return Err(DataError::UnsupportedLayout {
                    source: self.id,
                    layout: "calendar_file source is calendar-only and cannot be synced as a bar dataset"
                        .to_string(),
                });
            }
            ParquetLayout::PanelFile1d => {
                let projection = self.projected_physical_columns(projected_canonical_fields);
                let rows = self.scan_1d_panel_file(window, projection.as_deref())?;
                return Ok(RawBatch {
                    source: self.id,
                    rows: RawRows::Typed(rows),
                    received_at: Timestamp::from_micros(0),
                    encoding_applied: true,
                });
            }
            ParquetLayout::DateLeafOrHive => {}
        }
        // Engine by declaration (cr-057alpha §D batch 4): hive-keyed sources
        // scan through DataFusion (hive partition discovery + predicate
        // pushdown/partition pruning); the positional family keeps the
        // manual scan during the migration period (dual engine).
        let projection = self.projected_physical_columns(projected_canonical_fields);
        if !self.partition_keys.is_empty() {
            // Contract projection (cr-057alpha batch 5): scan only the requested
            // source columns (the trade_date partition key is always kept) so
            // subset queries and contract-external file columns never fail
            // ingest normalization or apply_schema_map.
            let rows = self.hive_scan(window, projection.as_deref())?;
            return Ok(RawBatch {
                source: self.id,
                rows: RawRows::Typed(rows),
                received_at: Timestamp::from_micros(0), // DEBT-038: placeholder zero timestamp must be real
                encoding_applied: true,
            });
        }
        // Layout-aware resolution (cr-050 A-06): deterministic files for
        // dataset+window, replacing the old first-any-file scan. Partition
        // binding is source-level (`with_symbol`); the dataset descriptor
        // mirrors it for sync-side decisions, so `dataset` has no role in
        // file location.
        let layout = validate_file_layout(&self.root, self.id)?;
        let paths = self.locate(dataset, window, self.symbol.as_deref())?;
        // Daily-mixed + bound symbol: row-level filter on the code/symbol
        // column (cr-050 F-20/F-13). Fail-closed when the file carries no
        // code column — never silently leak other symbols' rows.
        let row_filter: Option<&str> = match (layout, self.symbol.as_deref()) {
            (FileLayout::DailyMixed, Some(sym)) => Some(sym),
            _ => None,
        };
        let keep_cols: Option<std::collections::HashSet<&str>> = projection
            .as_deref()
            .map(|cols| cols.iter().map(String::as_str).collect());
        let mut rows = Vec::new();
        for path in &paths {
            // Partition column (cr-050): the layout contract makes the date
            // leaf parseable; tick time columns are time-of-day and combine
            // with this date downstream.
            let (py, pm, pd) = partition_date_of(std::path::Path::new(path)).ok_or_else(|| {
                DataError::Transport {
                    source: self.id,
                    reason: format!("{path}: partition date unparseable"),
                }
            })?;
            let trade_date = (py * 10000 + pm as i32 * 100 + pd as i32) as i64;
            // Partition symbol (DEBT-038 G3): per-symbol layout carries the
            // instrument in the path — inject it so downstream conversion
            // never resolves the instrument from `trade_code` (a cancel
            // marker). Daily-mixed rows carry their own `code` column.
            let part_symbol = match layout {
                FileLayout::PerSymbol => partition_symbol_of(std::path::Path::new(path)),
                FileLayout::DailyMixed => None,
            };
            let file = std::fs::File::open(path).map_err(|e| DataError::Transport {
                source: self.id,
                reason: format!("{path}: {e}"),
            })?;
            let builder =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .map_err(|e| DataError::Transport {
                        source: self.id,
                        reason: format!("{path}: {e}"),
                    })?;
            let builder = if let Some(keep) = &keep_cols {
                let arrow_schema = builder.schema().clone();
                let parquet_schema = builder.parquet_schema().clone();
                let mut indices: Vec<usize> = arrow_schema
                    .fields()
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| {
                        let name = f.name().as_str();
                        keep.contains(name)
                            || (row_filter.is_some()
                                && (name.to_lowercase().contains("code")
                                    || name.to_lowercase().contains("symbol")))
                            || matches!(f.data_type(), arrow::datatypes::DataType::List(_))
                    })
                    .map(|(i, _)| i)
                    .collect();
                indices.sort_unstable();
                indices.dedup();
                if indices.is_empty() {
                    builder
                } else {
                    let mask = parquet::arrow::ProjectionMask::roots(&parquet_schema, indices);
                    builder.with_projection(mask)
                }
            } else {
                builder
            };
            let mut reader = builder.build().map_err(|e| DataError::Transport {
                source: self.id,
                reason: format!("{path}: {e}"),
            })?;
            // Full file: all record batches (cr-050; batch boundary = file).
            for batch in reader.by_ref() {
                let batch = batch.map_err(|e| DataError::Transport {
                    source: self.id,
                    reason: format!("{path}: {e}"),
                })?;
                let names: Vec<String> = batch
                    .schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().to_string())
                    .collect();
                for r in 0..batch.num_rows() {
                    let mut values = Vec::new();
                    for (c, col) in batch.columns().iter().enumerate() {
                        let name = names.get(c).cloned().unwrap_or_else(|| format!("col{c}"));
                        if let Some(a) = col.as_any().downcast_ref::<arrow::array::ListArray>()
                            && !a.is_null(r)
                        {
                            // List column channel (cr-051 F-7): destructure
                            // Int64 lists into scalar per-level fields
                            // (`name_1..N`) — a representation transform
                            // (values untouched), keeping the scalar
                            // TypedValue/gateway channel unchanged.
                            let items = a.value(r);
                            if let Some(ints) =
                                items.as_any().downcast_ref::<arrow::array::Int64Array>()
                            {
                                for i in 0..ints.len() {
                                    if !ints.is_null(i) {
                                        values.push((
                                            FieldName::new(format!("{name}_{}", i + 1)),
                                            TypedValue::Integer(ints.value(i)),
                                        ));
                                    }
                                }
                            }
                        } else {
                            push_arrow_scalar(col.as_ref(), r, &name, &mut values);
                        }
                    }
                    // Event-kind partition column (cr-051): a batch mixes
                    // trades and snapshot rows from the same symbol dir;
                    // converters must not mistake one kind for the other.
                    if let Some(kind) = event_kind_of(std::path::Path::new(path)) {
                        values.push((
                            FieldName::new("event_kind"),
                            TypedValue::Text(kind.to_string()),
                        ));
                    }
                    if let Some(sym) = row_filter {
                        let code = values
                            .iter()
                            .find(|(f, _)| f.as_str().to_lowercase().contains("code"))
                            .or_else(|| {
                                values
                                    .iter()
                                    .find(|(f, _)| f.as_str().to_lowercase().contains("symbol"))
                            })
                            .and_then(|(_, v)| match v {
                                TypedValue::Text(t) => Some(t.as_str()),
                                _ => None,
                            })
                            .ok_or_else(|| DataError::UnknownReference {
                                kind: ReferenceKind::Field,
                                key: "code/symbol (daily-mixed row filter)".to_string(),
                            })?;
                        if code != sym {
                            continue;
                        }
                    }
                    if let Some(sym) = &part_symbol {
                        values.push((FieldName::new("symbol"), TypedValue::Text(sym.clone())));
                    }
                    values.push((
                        FieldName::new("trade_date"),
                        TypedValue::Integer(trade_date),
                    ));
                    rows.push(TypedRawRow { values });
                }
            }
        }
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Typed(rows),
            received_at: Timestamp::from_micros(0), // DEBT-038: placeholder zero timestamp must be real
            encoding_applied: true,
        })
    }
}
