//! Typed columnar `DataTable` representation for Stage-1 DataSpec assembly (L1).
//!
//! Re-exports core column/table types from `table_types` and implements Arrow
//! `RecordBatch` round-tripping and schema-unifying concatenation over `table_arrow`.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::Array;
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::DataError;
pub use crate::schema::time_util::{
    epoch_days_to_iso, epoch_days_to_naive_date, naive_date_to_epoch_days, naive_date_to_ymd_i64,
    naive_date_to_ymd_str, parse_date_i64, parse_date_literal_str, parse_date_str,
};

use super::table_arrow::concat_column_chunks;
pub(super) use super::table_types::decode_numeric_date_f64;
pub use super::table_types::{ColumnData, ColumnKind, DataTable, unify_column_kinds};

impl DataTable {
    /// Convert from Arrow `RecordBatch`.
    pub fn from_record_batch(batch: &RecordBatch) -> Result<Self, DataError> {
        let schema = batch.schema();
        let mut cols = Vec::with_capacity(batch.num_columns());
        for (i, field) in schema.fields().iter().enumerate() {
            let col = ColumnData::from_arrow_array(batch.column(i).as_ref())?;
            cols.push((field.name().clone(), col));
        }
        Ok(Self {
            columns: cols,
            num_rows: batch.num_rows(),
        })
    }

    /// Convert to Arrow `RecordBatch`.
    pub fn to_record_batch(&self) -> Result<RecordBatch, DataError> {
        let mut fields = Vec::with_capacity(self.columns.len());
        let mut arrays = Vec::with_capacity(self.columns.len());
        for (name, col) in &self.columns {
            let arr = col.to_arrow_array();
            fields.push(Field::new(name, arr.data_type().clone(), true));
            arrays.push(arr);
        }
        let schema = Arc::new(Schema::new(fields));
        if arrays.is_empty() {
            return Ok(RecordBatch::new_empty(schema));
        }
        RecordBatch::try_new(schema, arrays).map_err(|e| DataError::Storage {
            stage: "dataspec.table".into(),
            reason: format!("failed to build RecordBatch: {e}"),
        })
    }

    /// Concatenate multiple `DataTable`s in exact order, safely unifying schemas
    /// (missing columns filled with nulls, `Null`/numeric/date kinds promoted cleanly).
    pub fn concat_tables(tables: Vec<Self>) -> Result<Self, DataError> {
        let mut non_empty: Vec<Self> = tables
            .into_iter()
            .filter(|t| t.num_cols() > 0 && t.num_rows() > 0)
            .collect();
        if non_empty.is_empty() {
            return Ok(Self::empty());
        }
        if non_empty.len() == 1
            && let Some(only) = non_empty.pop()
        {
            return Ok(only);
        }

        // Preserve first-seen column order and unify ColumnKind across non-all-null columns
        let mut col_order: Vec<String> = Vec::new();
        let mut col_kinds: BTreeMap<String, (ColumnKind, bool)> = BTreeMap::new();
        for tbl in &non_empty {
            for (name, col) in tbl.columns() {
                let is_all_null = match col {
                    ColumnData::F64 { valid: Some(v), .. }
                    | ColumnData::I64 { valid: Some(v), .. }
                    | ColumnData::Bool { valid: Some(v), .. }
                    | ColumnData::Date32 { valid: Some(v), .. } => v.iter().all(|&m| m == 0),
                    ColumnData::Str(a) => a.null_count() == a.len(),
                    _ => false,
                };
                match col_kinds.get_mut(name) {
                    None => {
                        col_order.push(name.clone());
                        col_kinds.insert(name.clone(), (col.kind(), is_all_null));
                    }
                    Some((cur_kind, cur_all_null)) => {
                        if *cur_all_null && !is_all_null {
                            *cur_kind = col.kind();
                            *cur_all_null = false;
                        } else if !is_all_null {
                            *cur_kind = unify_column_kinds(*cur_kind, col.kind());
                        }
                    }
                }
            }
        }

        let total_rows: usize = non_empty.iter().map(Self::num_rows).sum();
        let mut out_cols = Vec::with_capacity(col_order.len());

        for name in col_order {
            let target_kind = col_kinds[&name].0;
            let merged = concat_column_chunks(&non_empty, &name, target_kind, total_rows);
            out_cols.push((name, merged));
        }

        Ok(Self {
            columns: out_cols,
            num_rows: total_rows,
        })
    }
}
