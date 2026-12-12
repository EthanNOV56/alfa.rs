//! Flat 1d-panel and columnar Arrow/Parquet scan fast paths for `ParquetFileSource` (L1).

use crate::schema::master::{stable_category_hash_i64, stable_instrument_id};
use crate::schema::types::*;
use alfars_core::time::{Date, DateRange, Timestamp};
use arrow::array::Array;

use super::parquet_layout::{
    ParquetFileSource, extract_arrow_date, extract_arrow_dict_str, extract_arrow_str,
    parse_flexible_date_str, parse_yyyymmdd_int, push_arrow_scalar,
};

impl ParquetFileSource {
    pub(super) fn projected_physical_columns(
        &self,
        projected_canonical_fields: Option<&[String]>,
    ) -> Option<Vec<String>> {
        match projected_canonical_fields {
            Some(fields) => {
                let mut canonical_keep: std::collections::HashSet<&str> =
                    std::collections::HashSet::with_capacity(fields.len() + 4);
                canonical_keep.insert("symbol");
                canonical_keep.insert("trade_date");
                for name in fields {
                    canonical_keep.insert(name.as_str());
                    if name == "vwap" {
                        canonical_keep.insert("amount");
                        canonical_keep.insert("volume");
                    }
                }
                if self.schema_map.entries.is_empty() {
                    let mut cols: Vec<String> =
                        canonical_keep.into_iter().map(str::to_string).collect();
                    cols.sort();
                    Some(cols)
                } else {
                    let mut cols: Vec<String> = self
                        .schema_map
                        .entries
                        .iter()
                        .filter(|e| canonical_keep.contains(e.field.as_str()))
                        .map(|e| e.source_column.clone())
                        .collect();
                    cols.sort();
                    cols.dedup();
                    Some(cols)
                }
            }
            None => {
                if self.schema_map.entries.is_empty() {
                    None
                } else {
                    Some(
                        self.schema_map
                            .entries
                            .iter()
                            .map(|e| e.source_column.clone())
                            .collect(),
                    )
                }
            }
        }
    }

    pub(super) fn scan_1d_panel_file(
        &self,
        window: Option<DateRange>,
        projection: Option<&[String]>,
    ) -> Result<Vec<TypedRawRow>, DataError> {
        use chrono::Datelike;

        let file = std::fs::File::open(&self.root).map_err(|error| DataError::Transport {
            source: self.id,
            reason: format!("1d_panel file {}: {error}", self.root),
        })?;
        let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;
        let arrow_schema = builder.schema().clone();
        let parquet_schema = builder.parquet_schema().clone();

        let physical_trade_date = self
            .schema_map
            .entries
            .iter()
            .find(|e| e.field.as_str() == "trade_date")
            .map(|e| e.source_column.as_str())
            .unwrap_or("trade_date");
        let physical_symbol = self
            .schema_map
            .entries
            .iter()
            .find(|e| e.field.as_str() == "symbol")
            .map(|e| e.source_column.as_str())
            .unwrap_or("symbol");

        let mut needed_indices: Vec<usize> = Vec::new();
        if let Some(cols) = projection {
            let mut wanted: std::collections::HashSet<&str> =
                cols.iter().map(String::as_str).collect();
            wanted.insert(physical_trade_date);
            if self.symbol.is_some() {
                wanted.insert(physical_symbol);
            }
            for col in &wanted {
                let idx = arrow_schema.index_of(col).map_err(|_| DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!(
                        "{col} (1d_panel file schema has no such column; contract projection unfulfillable)"
                    ),
                })?;
                needed_indices.push(idx);
            }
            needed_indices.sort_unstable();
            needed_indices.dedup();
        }
        let builder = if needed_indices.is_empty() {
            builder
        } else {
            let mask = parquet::arrow::ProjectionMask::roots(&parquet_schema, needed_indices);
            builder.with_projection(mask)
        };
        let reader = builder.build().map_err(|error| DataError::Transport {
            source: self.id,
            reason: format!("1d_panel file {}: {error}", self.root),
        })?;

        let mut rows = Vec::new();
        for batch in reader {
            let batch = batch.map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;
            let names: Vec<FieldName> = batch
                .schema()
                .fields()
                .iter()
                .map(|f| FieldName::new(f.name()))
                .collect();
            let date_col_idx = names
                .iter()
                .position(|n| n.as_str() == physical_trade_date)
                .ok_or_else(|| DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!("{physical_trade_date} (1d_panel trade_date column)"),
                })?;
            let sym_col_idx = names.iter().position(|n| n.as_str() == physical_symbol);
            // Pre-downcast Arrow columns once per RecordBatch to eliminate per-cell
            // dynamic TypeId dispatch across 100k+ rows.
            enum FastCol<'a> {
                F64(&'a arrow::array::Float64Array),
                F32(&'a arrow::array::Float32Array),
                I64(&'a arrow::array::Int64Array),
                I32(&'a arrow::array::Int32Array),
                U64(&'a arrow::array::UInt64Array),
                U32(&'a arrow::array::UInt32Array),
                Utf8(&'a arrow::array::StringArray),
                LargeUtf8(&'a arrow::array::LargeStringArray),
                Utf8View(&'a arrow::array::StringViewArray),
                Bool(&'a arrow::array::BooleanArray),
                Date32(&'a arrow::array::Date32Array),
                Other(&'a dyn Array),
            }
            let cols: Vec<FastCol<'_>> = batch
                .columns()
                .iter()
                .map(|c| {
                    let a = c.as_ref();
                    if let Some(x) = a.as_any().downcast_ref::<arrow::array::Float64Array>() {
                        FastCol::F64(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::Float32Array>()
                    {
                        FastCol::F32(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::Int64Array>() {
                        FastCol::I64(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::Int32Array>() {
                        FastCol::I32(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::UInt64Array>() {
                        FastCol::U64(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::UInt32Array>() {
                        FastCol::U32(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::StringArray>() {
                        FastCol::Utf8(x)
                    } else if let Some(x) =
                        a.as_any().downcast_ref::<arrow::array::LargeStringArray>()
                    {
                        FastCol::LargeUtf8(x)
                    } else if let Some(x) =
                        a.as_any().downcast_ref::<arrow::array::StringViewArray>()
                    {
                        FastCol::Utf8View(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::BooleanArray>()
                    {
                        FastCol::Bool(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::Date32Array>() {
                        FastCol::Date32(x)
                    } else {
                        FastCol::Other(a)
                    }
                })
                .collect();
            rows.reserve(batch.num_rows());
            for r in 0..batch.num_rows() {
                let Some(row_date) =
                    extract_arrow_date(batch.column(date_col_idx).as_ref(), r, self.id)?
                else {
                    continue;
                };
                if let Some(w) = window
                    && (row_date < w.start() || row_date > w.end())
                {
                    continue;
                }
                if let Some(sym_filter) = self.symbol.as_deref() {
                    let sym_idx = sym_col_idx.ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!("{physical_symbol} (1d_panel symbol filter)"),
                    })?;
                    let row_sym = extract_arrow_str(batch.column(sym_idx).as_ref(), r);
                    if row_sym.as_deref() != Some(sym_filter) {
                        continue;
                    }
                }
                let naive =
                    chrono::NaiveDate::try_from(row_date).map_err(|e| DataError::Transport {
                        source: self.id,
                        reason: format!("row date {row_date:?} is outside calendar range: {e}"),
                    })?;
                let yyyymmdd =
                    naive.year() as i64 * 10000 + naive.month() as i64 * 100 + naive.day() as i64;
                let mut values = Vec::with_capacity(names.len());
                for (c, col) in cols.iter().enumerate() {
                    let name = &names[c];
                    if c == date_col_idx {
                        values.push((name.clone(), TypedValue::Integer(yyyymmdd)));
                        continue;
                    }
                    match col {
                        FastCol::F64(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Number(a.value(r))));
                        }
                        FastCol::F32(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Number(f64::from(a.value(r)))));
                        }
                        FastCol::I64(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Integer(a.value(r))));
                        }
                        FastCol::I32(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Integer(i64::from(a.value(r)))));
                        }
                        FastCol::U64(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Integer(a.value(r) as i64)));
                        }
                        FastCol::U32(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Integer(i64::from(a.value(r)))));
                        }
                        FastCol::Utf8(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Text(a.value(r).to_string())));
                        }
                        FastCol::LargeUtf8(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Text(a.value(r).to_string())));
                        }
                        FastCol::Utf8View(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Text(a.value(r).to_string())));
                        }
                        FastCol::Bool(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Flag(a.value(r))));
                        }
                        FastCol::Date32(a) if !a.is_null(r) => {
                            let days = a.value(r);
                            if days >= 0 {
                                values.push((
                                    name.clone(),
                                    TypedValue::Day(Date::from_days(days as u32)),
                                ));
                            }
                        }
                        FastCol::Other(a) => {
                            push_arrow_scalar(*a, r, name.as_str(), &mut values);
                        }
                        _ => {}
                    }
                }
                rows.push(TypedRawRow { values });
            }
        }
        Ok(rows)
    }

    /// Direct columnar Arrow/Parquet scan for `layout = "1d_panel"`:
    /// reads projected numeric columns straight into dense `Vec<f64>` slices
    /// (zero per-cell `FieldName(String)` clones, zero `TypedRawRow`/`CleanRow`
    /// row pivoting), while preserving exact schema-map, date/symbol parsing,
    /// window/supply filtering, and fail-closed dtype contracts.
    pub(super) fn scan_1d_panel_columnar(
        &self,
        window: Option<DateRange>,
        projection: Option<&[String]>,
        contract: &DataContract,
        supply: Option<&std::collections::HashSet<String>>,
    ) -> Result<Option<ColumnarBatch>, DataError> {
        use arrow::array::{
            Array, BooleanArray, Date32Array, Float32Array, Float64Array, Int32Array, Int64Array,
            LargeStringArray, StringArray, StringViewArray, UInt32Array, UInt64Array,
        };
        use arrow::datatypes::DataType;

        let file = std::fs::File::open(&self.root).map_err(|error| DataError::Transport {
            source: self.id,
            reason: format!("1d_panel file {}: {error}", self.root),
        })?;
        let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;
        let est_rows = builder.metadata().file_metadata().num_rows().max(0) as usize;
        let arrow_schema = builder.schema().clone();
        let parquet_schema = builder.parquet_schema().clone();

        let physical_trade_date = self
            .schema_map
            .entries
            .iter()
            .find(|e| e.field.as_str() == "trade_date")
            .map(|e| e.source_column.as_str())
            .unwrap_or("trade_date");
        let physical_symbol = self
            .schema_map
            .entries
            .iter()
            .find(|e| e.field.as_str() == "symbol")
            .map(|e| e.source_column.as_str())
            .unwrap_or("symbol");

        // Build physical -> canonical map once.
        let mut phys_to_canon: std::collections::HashMap<&str, FieldName> =
            std::collections::HashMap::with_capacity(self.schema_map.entries.len());
        for entry in &self.schema_map.entries {
            phys_to_canon.insert(entry.source_column.as_str(), entry.field.clone());
        }
        let contract_dtypes: std::collections::HashMap<&str, &FieldDType> = contract
            .fields
            .iter()
            .map(|f| (f.name.as_str(), &f.dtype))
            .collect();

        let mut needed_indices: Vec<usize> = Vec::new();
        if let Some(cols) = projection {
            let mut wanted: std::collections::HashSet<&str> =
                cols.iter().map(String::as_str).collect();
            wanted.insert(physical_trade_date);
            if arrow_schema.index_of(physical_symbol).is_ok() {
                wanted.insert(physical_symbol);
            } else if self.symbol.is_some() {
                return Err(DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!(
                        "{physical_symbol} (1d_panel file schema has no such column; contract projection unfulfillable)"
                    ),
                });
            }
            for col in &wanted {
                let idx = arrow_schema.index_of(col).map_err(|_| DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!(
                        "{col} (1d_panel file schema has no such column; contract projection unfulfillable)"
                    ),
                })?;
                needed_indices.push(idx);
            }
            needed_indices.sort_unstable();
            needed_indices.dedup();
        } else {
            needed_indices.extend(0..arrow_schema.fields().len());
        }

        // Validate every projected Arrow column against the contract ONCE before scanning.
        // Fall back to row path (`Ok(None)`) for exotic Arrow types or missing contract columns.
        let mut num_col_specs: Vec<(usize, FieldName)> = Vec::new();
        let mut date_pos_in_batch: Option<usize> = None;
        let mut sym_pos_in_batch: Option<usize> = None;
        let mut projected_canon_seen: std::collections::HashSet<String> =
            std::collections::HashSet::new();

        for (batch_col_idx, &schema_idx) in needed_indices.iter().enumerate() {
            let field = arrow_schema.field(schema_idx);
            let phys_name = field.name().as_str();
            let dt = field.data_type();
            if phys_name == physical_trade_date {
                date_pos_in_batch = Some(batch_col_idx);
                if !matches!(
                    dt,
                    DataType::Date32
                        | DataType::Int64
                        | DataType::Int32
                        | DataType::UInt32
                        | DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Utf8View
                ) {
                    return Ok(None);
                }
                continue;
            }
            if phys_name == physical_symbol {
                sym_pos_in_batch = Some(batch_col_idx);
                if !matches!(
                    dt,
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                ) {
                    return Ok(None);
                }
                continue;
            }
            let canon_field = if let Some(mapped) = phys_to_canon.get(phys_name) {
                mapped.clone()
            } else if contract_dtypes.contains_key(phys_name) {
                FieldName::new(phys_name)
            } else {
                return Err(DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: phys_name.to_string(),
                });
            };
            let Some(&contract_dtype) = contract_dtypes.get(canon_field.as_str()) else {
                return Err(DataError::Internal {
                    reason: format!(
                        "ingest normalization: field {} not in contract",
                        canon_field.as_str()
                    ),
                });
            };
            if *contract_dtype == FieldDType::Text {
                if !matches!(
                    dt,
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                ) {
                    return Ok(None);
                }
                continue;
            }
            let is_numeric_or_bool = matches!(
                dt,
                DataType::Float64
                    | DataType::Float32
                    | DataType::Int64
                    | DataType::Int32
                    | DataType::Int16
                    | DataType::Int8
                    | DataType::UInt64
                    | DataType::UInt32
                    | DataType::UInt16
                    | DataType::UInt8
                    | DataType::Boolean
            );
            let is_categorical_str = *contract_dtype == FieldDType::Ratio
                && matches!(
                    dt,
                    DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Utf8View
                        | DataType::Dictionary(_, _)
                );
            if !is_numeric_or_bool && !is_categorical_str {
                return Ok(None);
            }
            if !projected_canon_seen.insert(canon_field.as_str().to_string()) {
                // Duplicate canonical column -> fall back to row dedup path.
                return Ok(None);
            }
            num_col_specs.push((batch_col_idx, canon_field));
        }

        let Some(date_col_idx) = date_pos_in_batch else {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!("{physical_trade_date} (1d_panel trade_date column)"),
            });
        };
        if self.symbol.is_some() && sym_pos_in_batch.is_none() {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!("{physical_symbol} (1d_panel symbol filter)"),
            });
        }
        // If any numeric contract field is absent from the Parquet schema (e.g., a
        // derived field or missing column), defer to the row path for exact semantics.
        for spec in &contract.fields {
            if spec.name.as_str() == "trade_date"
                || spec.name.as_str() == "symbol"
                || spec.dtype == FieldDType::Text
            {
                continue;
            }
            if !projected_canon_seen.contains(spec.name.as_str()) {
                return Ok(None);
            }
        }

        let mask = parquet::arrow::ProjectionMask::roots(&parquet_schema, needed_indices);
        let reader = builder
            .with_projection(mask)
            .with_batch_size(65_536)
            .build()
            .map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;

        let mut out_dates: Vec<Date> = Vec::with_capacity(est_rows);
        let mut out_instruments: Vec<InstrumentId> = Vec::with_capacity(est_rows);
        let mut out_cols: Vec<(FieldName, Vec<f64>)> = num_col_specs
            .iter()
            .map(|(_, name)| (name.clone(), Vec::with_capacity(est_rows)))
            .collect();

        let mut date_str_cache: ahash::AHashMap<String, Date> =
            ahash::AHashMap::with_capacity(1024);
        let mut date_int_cache: ahash::AHashMap<i64, Date> = ahash::AHashMap::with_capacity(1024);
        let mut sym_cache: ahash::AHashMap<String, (InstrumentId, bool)> =
            ahash::AHashMap::with_capacity(2048);

        let sym_filter = self.symbol.as_deref();
        let active_supply = supply.filter(|s| !s.is_empty());
        let mut saw_in_window_row = false;
        let mut keep_rows: Vec<usize> = Vec::with_capacity(65_536);

        enum DateCol<'a> {
            Date32(&'a Date32Array),
            I64(&'a Int64Array),
            I32(&'a Int32Array),
            U32(&'a UInt32Array),
            Utf8(&'a StringArray),
            LargeUtf8(&'a LargeStringArray),
            Utf8View(&'a StringViewArray),
        }
        enum SymCol<'a> {
            Utf8(&'a StringArray),
            LargeUtf8(&'a LargeStringArray),
            Utf8View(&'a StringViewArray),
        }

        for batch in reader {
            let batch = batch.map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;
            let n_rows = batch.num_rows();
            if n_rows == 0 {
                continue;
            }
            let d_any = batch.column(date_col_idx).as_ref().as_any();
            let date_col = if let Some(a) = d_any.downcast_ref::<Date32Array>() {
                DateCol::Date32(a)
            } else if let Some(a) = d_any.downcast_ref::<Int64Array>() {
                DateCol::I64(a)
            } else if let Some(a) = d_any.downcast_ref::<Int32Array>() {
                DateCol::I32(a)
            } else if let Some(a) = d_any.downcast_ref::<UInt32Array>() {
                DateCol::U32(a)
            } else if let Some(a) = d_any.downcast_ref::<StringArray>() {
                DateCol::Utf8(a)
            } else if let Some(a) = d_any.downcast_ref::<LargeStringArray>() {
                DateCol::LargeUtf8(a)
            } else if let Some(a) = d_any.downcast_ref::<StringViewArray>() {
                DateCol::Utf8View(a)
            } else {
                return Ok(None);
            };
            let sym_col = match sym_pos_in_batch {
                Some(idx) => {
                    let s_any = batch.column(idx).as_ref().as_any();
                    if let Some(a) = s_any.downcast_ref::<StringArray>() {
                        Some(SymCol::Utf8(a))
                    } else if let Some(a) = s_any.downcast_ref::<LargeStringArray>() {
                        Some(SymCol::LargeUtf8(a))
                    } else if let Some(a) = s_any.downcast_ref::<StringViewArray>() {
                        Some(SymCol::Utf8View(a))
                    } else {
                        return Ok(None);
                    }
                }
                None => None,
            };

            keep_rows.clear();
            let mut last_date_str: Option<(&str, Date)> = None;
            let mut last_date_int: Option<(i64, Date)> = None;
            let mut last_sym_str: Option<(&str, InstrumentId, bool)> = None;

            for r in 0..n_rows {
                let row_date = match &date_col {
                    DateCol::Date32(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let days = a.value(r);
                        if days < 0 {
                            return Err(DataError::Transport {
                                source: self.id,
                                reason: format!("pre-epoch Date32 {days} is unsupported"),
                            });
                        }
                        Date::from_days(days as u32)
                    }
                    DateCol::I64(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let v = a.value(r);
                        if let Some((lv, ld)) = last_date_int
                            && lv == v
                        {
                            ld
                        } else if let Some(&d) = date_int_cache.get(&v) {
                            last_date_int = Some((v, d));
                            d
                        } else {
                            let d = parse_yyyymmdd_int(v).ok_or_else(|| DataError::Transport {
                                source: self.id,
                                reason: format!("invalid YYYYMMDD integer date {v}"),
                            })?;
                            date_int_cache.insert(v, d);
                            last_date_int = Some((v, d));
                            d
                        }
                    }
                    DateCol::I32(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let v = i64::from(a.value(r));
                        if let Some((lv, ld)) = last_date_int
                            && lv == v
                        {
                            ld
                        } else if let Some(&d) = date_int_cache.get(&v) {
                            last_date_int = Some((v, d));
                            d
                        } else {
                            let d = parse_yyyymmdd_int(v).ok_or_else(|| DataError::Transport {
                                source: self.id,
                                reason: format!("invalid YYYYMMDD integer date {v}"),
                            })?;
                            date_int_cache.insert(v, d);
                            last_date_int = Some((v, d));
                            d
                        }
                    }
                    DateCol::U32(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let v = i64::from(a.value(r));
                        if let Some((lv, ld)) = last_date_int
                            && lv == v
                        {
                            ld
                        } else if let Some(&d) = date_int_cache.get(&v) {
                            last_date_int = Some((v, d));
                            d
                        } else {
                            let d = parse_yyyymmdd_int(v).ok_or_else(|| DataError::Transport {
                                source: self.id,
                                reason: format!("invalid YYYYMMDD integer date {v}"),
                            })?;
                            date_int_cache.insert(v, d);
                            last_date_int = Some((v, d));
                            d
                        }
                    }
                    DateCol::Utf8(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let s = a.value(r);
                        if let Some((ls, ld)) = last_date_str
                            && ls == s
                        {
                            ld
                        } else if let Some(&d) = date_str_cache.get(s) {
                            last_date_str = Some((s, d));
                            d
                        } else {
                            let d =
                                parse_flexible_date_str(s).ok_or_else(|| DataError::Transport {
                                    source: self.id,
                                    reason: format!(
                                        "invalid date string {s:?} (expected YYYYMMDD or YYYY-MM-DD)"
                                    ),
                                })?;
                            date_str_cache.insert(s.to_string(), d);
                            last_date_str = Some((s, d));
                            d
                        }
                    }
                    DateCol::LargeUtf8(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let s = a.value(r);
                        if let Some((ls, ld)) = last_date_str
                            && ls == s
                        {
                            ld
                        } else if let Some(&d) = date_str_cache.get(s) {
                            last_date_str = Some((s, d));
                            d
                        } else {
                            let d =
                                parse_flexible_date_str(s).ok_or_else(|| DataError::Transport {
                                    source: self.id,
                                    reason: format!(
                                        "invalid date string {s:?} (expected YYYYMMDD or YYYY-MM-DD)"
                                    ),
                                })?;
                            date_str_cache.insert(s.to_string(), d);
                            last_date_str = Some((s, d));
                            d
                        }
                    }
                    DateCol::Utf8View(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let s = a.value(r);
                        if let Some((ls, ld)) = last_date_str
                            && ls == s
                        {
                            ld
                        } else if let Some(&d) = date_str_cache.get(s) {
                            last_date_str = Some((s, d));
                            d
                        } else {
                            let d =
                                parse_flexible_date_str(s).ok_or_else(|| DataError::Transport {
                                    source: self.id,
                                    reason: format!(
                                        "invalid date string {s:?} (expected YYYYMMDD or YYYY-MM-DD)"
                                    ),
                                })?;
                            date_str_cache.insert(s.to_string(), d);
                            last_date_str = Some((s, d));
                            d
                        }
                    }
                };
                if let Some(w) = window
                    && (row_date < w.start() || row_date > w.end())
                {
                    continue;
                }
                saw_in_window_row = true;

                let inst = match &sym_col {
                    None => {
                        if active_supply.is_some() {
                            continue;
                        }
                        InstrumentId(0)
                    }
                    Some(sc) => {
                        let s_opt = match sc {
                            SymCol::Utf8(a) => (!a.is_null(r)).then(|| a.value(r)),
                            SymCol::LargeUtf8(a) => (!a.is_null(r)).then(|| a.value(r)),
                            SymCol::Utf8View(a) => (!a.is_null(r)).then(|| a.value(r)),
                        };
                        match s_opt {
                            None => {
                                if sym_filter.is_some() || active_supply.is_some() {
                                    continue;
                                }
                                InstrumentId(0)
                            }
                            Some(s) => {
                                if let Some((ls, li, ok)) = last_sym_str
                                    && ls == s
                                {
                                    if !ok {
                                        continue;
                                    }
                                    li
                                } else if let Some(&(li, ok)) = sym_cache.get(s) {
                                    last_sym_str = Some((s, li, ok));
                                    if !ok {
                                        continue;
                                    }
                                    li
                                } else {
                                    let ok = sym_filter.is_none_or(|f| f == s)
                                        && active_supply.is_none_or(|sup| sup.contains(s));
                                    let li = stable_instrument_id(s);
                                    sym_cache.insert(s.to_string(), (li, ok));
                                    last_sym_str = Some((s, li, ok));
                                    if !ok {
                                        continue;
                                    }
                                    li
                                }
                            }
                        }
                    }
                };

                out_dates.push(row_date);
                out_instruments.push(inst);
                keep_rows.push(r);
            }

            if keep_rows.is_empty() {
                continue;
            }
            let all_kept = keep_rows.len() == n_rows;

            for ((batch_col_idx, _), (_, dst)) in num_col_specs.iter().zip(out_cols.iter_mut()) {
                let col_ref = batch.column(*batch_col_idx).as_ref();
                let col_any = col_ref.as_any();
                if let Some(a) = col_any.downcast_ref::<Float64Array>() {
                    let vals = a.values();
                    if all_kept && a.null_count() == 0 {
                        dst.extend_from_slice(vals);
                    } else if all_kept {
                        dst.reserve(n_rows);
                        for r in 0..n_rows {
                            dst.push(if a.is_null(r) { f64::NAN } else { vals[r] });
                        }
                    } else if a.null_count() == 0 {
                        dst.reserve(keep_rows.len());
                        for &r in &keep_rows {
                            dst.push(vals[r]);
                        }
                    } else {
                        dst.reserve(keep_rows.len());
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) { f64::NAN } else { vals[r] });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<Float32Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(f64::from(vals[r]));
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                f64::from(vals[r])
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<Int64Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(vals[r] as f64);
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                vals[r] as f64
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<Int32Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(f64::from(vals[r]));
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                f64::from(vals[r])
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<UInt64Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(vals[r] as f64);
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                vals[r] as f64
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<UInt32Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(f64::from(vals[r]));
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                f64::from(vals[r])
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<BooleanArray>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else if a.value(r) {
                            1.0
                        } else {
                            0.0
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<arrow::array::Int16Array>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            f64::from(a.value(r))
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<arrow::array::Int8Array>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            f64::from(a.value(r))
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<arrow::array::UInt16Array>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            f64::from(a.value(r))
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<arrow::array::UInt8Array>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            f64::from(a.value(r))
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<StringArray>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            stable_category_hash_i64(a.value(r)) as f64
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<LargeStringArray>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            stable_category_hash_i64(a.value(r)) as f64
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<StringViewArray>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            stable_category_hash_i64(a.value(r)) as f64
                        });
                    }
                } else if matches!(col_ref.data_type(), DataType::Dictionary(_, _)) {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(match extract_arrow_dict_str(col_ref, r) {
                            Some(s) => stable_category_hash_i64(s) as f64,
                            None => f64::NAN,
                        });
                    }
                } else {
                    return Ok(None);
                }
            }
        }

        if active_supply.is_some() && saw_in_window_row && out_dates.is_empty() {
            return Err(DataError::Internal {
                reason: "source window non-empty but the declared supply matched zero rows"
                    .to_string(),
            });
        }

        Ok(Some(ColumnarBatch {
            dates: out_dates,
            instruments: out_instruments,
            columns: out_cols,
            received_at: Timestamp::from_micros(0),
        }))
    }
}
