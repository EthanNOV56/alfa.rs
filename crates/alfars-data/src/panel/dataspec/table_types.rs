//! Core `ColumnKind`, `ColumnData`, and `DataTable` definitions & non-Arrow operations (L1).
//!
//! Pure leaf inside `panel::dataspec` — `table_arrow` and `table` depend strictly
//! downward on `table_types`, eliminating the `table <-> table_arrow` SCC cycle.

use ahash::AHashMap;
use arrow::array::{Array, StringArray, StringBuilder};

use crate::DataError;
use crate::schema::time_util::{
    epoch_days_to_iso, naive_date_to_epoch_days, parse_date_i64, parse_date_str,
};

/// Decode an integer date encoded either as Gregorian `YYYYMMDD` (`19_000_101..=29_991_231`)
/// or as Arrow `Date32` epoch days since `1970-01-01` (`-719_162..=2_932_896`).
#[inline]
pub(super) fn decode_numeric_date_i64(iv: i64) -> Option<i32> {
    if (19_000_101..=29_991_231).contains(&iv) {
        parse_date_i64(iv).map(naive_date_to_epoch_days)
    } else if (-719_162..=2_932_896).contains(&iv) {
        Some(iv as i32)
    } else {
        None
    }
}

/// Decode a floating-point date encoded as an integer Gregorian `YYYYMMDD` or `Date32` epoch day
/// (within `1e-6` integer tolerance).
#[inline]
pub(super) fn decode_numeric_date_f64(v: f64) -> Option<i32> {
    if !v.is_finite() || v.abs() > 30_000_000.0 {
        return None;
    }
    let rounded = v.round();
    if (v - rounded).abs() > 1e-6 {
        return None;
    }
    decode_numeric_date_i64(rounded as i64)
}

/// Logical scalar kind of a `ColumnData`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColumnKind {
    F64,
    I64,
    Bool,
    Date32,
    Str,
}

/// Typed columnar buffer with explicit nullability.
///
/// Invariant for `F64`: whenever `valid` is `Some(v)` and `v[i] == 0`, `values[i]` is `f64::NAN`.
/// This allows zero-copy `&[f64]` slicing directly into `dense_panel::build_ephemeral_panel`.
#[derive(Debug, Clone)]
pub enum ColumnData {
    F64 {
        values: Vec<f64>,
        valid: Option<Vec<u8>>,
    },
    I64 {
        values: Vec<i64>,
        valid: Option<Vec<u8>>,
    },
    Bool {
        values: Vec<u8>,
        valid: Option<Vec<u8>>,
    },
    Date32 {
        values: Vec<i32>,
        valid: Option<Vec<u8>>,
    },
    Str(StringArray),
}

impl ColumnData {
    pub fn kind(&self) -> ColumnKind {
        match self {
            Self::F64 { .. } => ColumnKind::F64,
            Self::I64 { .. } => ColumnKind::I64,
            Self::Bool { .. } => ColumnKind::Bool,
            Self::Date32 { .. } => ColumnKind::Date32,
            Self::Str(_) => ColumnKind::Str,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F64 { values, .. } => values.len(),
            Self::I64 { values, .. } => values.len(),
            Self::Bool { values, .. } => values.len(),
            Self::Date32 { values, .. } => values.len(),
            Self::Str(arr) => arr.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_null(&self, i: usize) -> bool {
        match self {
            Self::F64 { valid, .. }
            | Self::I64 { valid, .. }
            | Self::Bool { valid, .. }
            | Self::Date32 { valid, .. } => valid.as_ref().is_some_and(|v| v[i] == 0),
            Self::Str(arr) => arr.is_null(i),
        }
    }

    pub fn full_null(kind: ColumnKind, len: usize) -> Self {
        match kind {
            ColumnKind::F64 => Self::F64 {
                values: vec![f64::NAN; len],
                valid: Some(vec![0u8; len]),
            },
            ColumnKind::I64 => Self::I64 {
                values: vec![0i64; len],
                valid: Some(vec![0u8; len]),
            },
            ColumnKind::Bool => Self::Bool {
                values: vec![0u8; len],
                valid: Some(vec![0u8; len]),
            },
            ColumnKind::Date32 => Self::Date32 {
                values: vec![0i32; len],
                valid: Some(vec![0u8; len]),
            },
            ColumnKind::Str => {
                let mut b = StringBuilder::with_capacity(len, 0);
                for _ in 0..len {
                    b.append_null();
                }
                Self::Str(b.finish())
            }
        }
    }

    pub fn f64_non_null(values: Vec<f64>) -> Self {
        Self::F64 {
            values,
            valid: None,
        }
    }

    pub fn f64_nullable(mut values: Vec<f64>, valid: Vec<u8>) -> Self {
        debug_assert_eq!(values.len(), valid.len());
        let mut has_null = false;
        for (val, &m) in values.iter_mut().zip(valid.iter()) {
            if m == 0 {
                *val = f64::NAN;
                has_null = true;
            }
        }
        Self::F64 {
            values,
            valid: if has_null { Some(valid) } else { None },
        }
    }

    pub fn bool_non_null(values: Vec<u8>) -> Self {
        Self::Bool {
            values,
            valid: None,
        }
    }

    pub fn date32_nullable(values: Vec<i32>, valid: Vec<u8>) -> Self {
        let has_null = valid.contains(&0);
        Self::Date32 {
            values,
            valid: if has_null { Some(valid) } else { None },
        }
    }

    /// Gather rows at `indices` (`None` index produces a null cell).
    pub fn take_opt(&self, indices: &[Option<usize>]) -> Self {
        let n = indices.len();
        match self {
            Self::F64 { values, valid } => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                let mut any_null = false;
                for &opt in indices {
                    match opt {
                        Some(idx) if !valid.as_ref().is_some_and(|m| m[idx] == 0) => {
                            out_v.push(values[idx]);
                            out_m.push(1u8);
                        }
                        _ => {
                            out_v.push(f64::NAN);
                            out_m.push(0u8);
                            any_null = true;
                        }
                    }
                }
                Self::F64 {
                    values: out_v,
                    valid: if any_null { Some(out_m) } else { None },
                }
            }
            Self::I64 { values, valid } => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                let mut any_null = false;
                for &opt in indices {
                    match opt {
                        Some(idx) if !valid.as_ref().is_some_and(|m| m[idx] == 0) => {
                            out_v.push(values[idx]);
                            out_m.push(1u8);
                        }
                        _ => {
                            out_v.push(0i64);
                            out_m.push(0u8);
                            any_null = true;
                        }
                    }
                }
                Self::I64 {
                    values: out_v,
                    valid: if any_null { Some(out_m) } else { None },
                }
            }
            Self::Bool { values, valid } => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                let mut any_null = false;
                for &opt in indices {
                    match opt {
                        Some(idx) if !valid.as_ref().is_some_and(|m| m[idx] == 0) => {
                            out_v.push(values[idx]);
                            out_m.push(1u8);
                        }
                        _ => {
                            out_v.push(0u8);
                            out_m.push(0u8);
                            any_null = true;
                        }
                    }
                }
                Self::Bool {
                    values: out_v,
                    valid: if any_null { Some(out_m) } else { None },
                }
            }
            Self::Date32 { values, valid } => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                let mut any_null = false;
                for &opt in indices {
                    match opt {
                        Some(idx) if !valid.as_ref().is_some_and(|m| m[idx] == 0) => {
                            out_v.push(values[idx]);
                            out_m.push(1u8);
                        }
                        _ => {
                            out_v.push(0i32);
                            out_m.push(0u8);
                            any_null = true;
                        }
                    }
                }
                Self::Date32 {
                    values: out_v,
                    valid: if any_null { Some(out_m) } else { None },
                }
            }
            Self::Str(arr) => {
                let mut b = StringBuilder::with_capacity(n, n * 10);
                for &opt in indices {
                    match opt {
                        Some(idx) if !arr.is_null(idx) => b.append_value(arr.value(idx)),
                        _ => b.append_null(),
                    }
                }
                Self::Str(b.finish())
            }
        }
    }

    /// Gather rows at exact `indices`.
    pub fn take(&self, indices: &[usize]) -> Self {
        let n = indices.len();
        match self {
            Self::F64 { values, valid } => {
                let out_v: Vec<f64> = indices.iter().map(|&i| values[i]).collect();
                let out_m = valid
                    .as_ref()
                    .map(|m| indices.iter().map(|&i| m[i]).collect());
                Self::F64 {
                    values: out_v,
                    valid: out_m,
                }
            }
            Self::I64 { values, valid } => {
                let out_v: Vec<i64> = indices.iter().map(|&i| values[i]).collect();
                let out_m = valid
                    .as_ref()
                    .map(|m| indices.iter().map(|&i| m[i]).collect());
                Self::I64 {
                    values: out_v,
                    valid: out_m,
                }
            }
            Self::Bool { values, valid } => {
                let out_v: Vec<u8> = indices.iter().map(|&i| values[i]).collect();
                let out_m = valid
                    .as_ref()
                    .map(|m| indices.iter().map(|&i| m[i]).collect());
                Self::Bool {
                    values: out_v,
                    valid: out_m,
                }
            }
            Self::Date32 { values, valid } => {
                let out_v: Vec<i32> = indices.iter().map(|&i| values[i]).collect();
                let out_m = valid
                    .as_ref()
                    .map(|m| indices.iter().map(|&i| m[i]).collect());
                Self::Date32 {
                    values: out_v,
                    valid: out_m,
                }
            }
            Self::Str(arr) => {
                let mut b = StringBuilder::with_capacity(n, n * 10);
                for &i in indices {
                    if arr.is_null(i) {
                        b.append_null();
                    } else {
                        b.append_value(arr.value(i));
                    }
                }
                Self::Str(b.finish())
            }
        }
    }

    /// Convert any column to `(values: Vec<f64>, valid: Vec<u8>)`.
    /// Note: `Date32` casts to epoch days as `f64`, `Bool` to `0.0/1.0`, `Str` parses float (else null).
    pub fn to_f64_with_valid(&self) -> (Vec<f64>, Vec<u8>) {
        let n = self.len();
        match self {
            Self::F64 { values, valid } => {
                let m = match valid {
                    Some(v) => v.clone(),
                    None => vec![1u8; n],
                };
                (values.clone(), m)
            }
            Self::I64 { values, valid } => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                for i in 0..n {
                    if valid.as_ref().is_some_and(|v| v[i] == 0) {
                        out_v.push(f64::NAN);
                        out_m.push(0u8);
                    } else {
                        out_v.push(values[i] as f64);
                        out_m.push(1u8);
                    }
                }
                (out_v, out_m)
            }
            Self::Bool { values, valid } => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                for i in 0..n {
                    if valid.as_ref().is_some_and(|v| v[i] == 0) {
                        out_v.push(f64::NAN);
                        out_m.push(0u8);
                    } else {
                        out_v.push(if values[i] != 0 { 1.0 } else { 0.0 });
                        out_m.push(1u8);
                    }
                }
                (out_v, out_m)
            }
            Self::Date32 { values, valid } => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                for i in 0..n {
                    if valid.as_ref().is_some_and(|v| v[i] == 0) {
                        out_v.push(f64::NAN);
                        out_m.push(0u8);
                    } else {
                        out_v.push(f64::from(values[i]));
                        out_m.push(1u8);
                    }
                }
                (out_v, out_m)
            }
            Self::Str(arr) => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                for i in 0..n {
                    if arr.is_null(i) {
                        out_v.push(f64::NAN);
                        out_m.push(0u8);
                    } else if let Ok(v) = arr.value(i).trim().parse::<f64>() {
                        out_v.push(v);
                        out_m.push(1u8);
                    } else {
                        out_v.push(f64::NAN);
                        out_m.push(0u8);
                    }
                }
                (out_v, out_m)
            }
        }
    }

    /// Convert any column to a `StringArray`.
    pub fn to_str_array(&self) -> StringArray {
        let n = self.len();
        match self {
            Self::Str(arr) => arr.clone(),
            Self::I64 { values, valid } => {
                let mut b = StringBuilder::with_capacity(n, n * 10);
                for i in 0..n {
                    if valid.as_ref().is_some_and(|v| v[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(values[i].to_string());
                    }
                }
                b.finish()
            }
            Self::F64 { values, valid } => {
                let mut b = StringBuilder::with_capacity(n, n * 10);
                for i in 0..n {
                    if valid.as_ref().is_some_and(|v| v[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(values[i].to_string());
                    }
                }
                b.finish()
            }
            Self::Bool { values, valid } => {
                let mut b = StringBuilder::with_capacity(n, n * 5);
                for i in 0..n {
                    if valid.as_ref().is_some_and(|v| v[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(if values[i] != 0 { "true" } else { "false" });
                    }
                }
                b.finish()
            }
            Self::Date32 { values, valid } => {
                let mut b = StringBuilder::with_capacity(n, n * 10);
                for i in 0..n {
                    if valid.as_ref().is_some_and(|v| v[i] == 0) {
                        b.append_null();
                    } else if let Some(iso) = epoch_days_to_iso(values[i]) {
                        b.append_value(iso);
                    } else {
                        b.append_null();
                    }
                }
                b.finish()
            }
        }
    }

    /// Parse any column as `Date32` epoch days `(values, valid)`, caching unique parses for large tables.
    pub fn to_date32(&self) -> (Vec<i32>, Vec<u8>) {
        let n = self.len();
        match self {
            Self::Date32 { values, valid } => {
                let m = match valid {
                    Some(v) => v.clone(),
                    None => vec![1u8; n],
                };
                (values.clone(), m)
            }
            Self::I64 { values, valid } => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                let mut cache: AHashMap<i64, Option<i32>> = AHashMap::new();
                for (i, &raw) in values.iter().enumerate() {
                    if valid
                        .as_ref()
                        .is_some_and(|v| v.get(i).copied().unwrap_or(0) == 0)
                    {
                        out_v.push(0);
                        out_m.push(0);
                        continue;
                    }
                    let parsed = *cache
                        .entry(raw)
                        .or_insert_with(|| decode_numeric_date_i64(raw));
                    match parsed {
                        Some(d) => {
                            out_v.push(d);
                            out_m.push(1);
                        }
                        None => {
                            out_v.push(0);
                            out_m.push(0);
                        }
                    }
                }
                (out_v, out_m)
            }
            Self::F64 { values, valid } => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                for (i, &f) in values.iter().enumerate() {
                    if valid
                        .as_ref()
                        .is_some_and(|v| v.get(i).copied().unwrap_or(0) == 0)
                    {
                        out_v.push(0);
                        out_m.push(0);
                        continue;
                    }
                    if let Some(d) = decode_numeric_date_f64(f) {
                        out_v.push(d);
                        out_m.push(1);
                    } else {
                        out_v.push(0);
                        out_m.push(0);
                    }
                }
                (out_v, out_m)
            }
            Self::Str(arr) => {
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                let mut cache: AHashMap<&str, Option<i32>> = AHashMap::new();
                for i in 0..n {
                    if arr.is_null(i) {
                        out_v.push(0);
                        out_m.push(0);
                        continue;
                    }
                    let s = arr.value(i);
                    let parsed = *cache
                        .entry(s)
                        .or_insert_with(|| parse_date_str(s).map(naive_date_to_epoch_days));
                    match parsed {
                        Some(d) => {
                            out_v.push(d);
                            out_m.push(1);
                        }
                        None => {
                            out_v.push(0);
                            out_m.push(0);
                        }
                    }
                }
                (out_v, out_m)
            }
            Self::Bool { .. } => (vec![0i32; n], vec![0u8; n]),
        }
    }
}

/// Unify two `ColumnKind`s across Parquet partitions (e.g. `I64` + `F64` -> `F64`).
pub fn unify_column_kinds(a: ColumnKind, b: ColumnKind) -> ColumnKind {
    if a == b {
        return a;
    }
    match (a, b) {
        (ColumnKind::F64, ColumnKind::I64)
        | (ColumnKind::I64, ColumnKind::F64)
        | (ColumnKind::F64, ColumnKind::Bool)
        | (ColumnKind::Bool, ColumnKind::F64)
        | (ColumnKind::I64, ColumnKind::Bool)
        | (ColumnKind::Bool, ColumnKind::I64) => ColumnKind::F64,
        (ColumnKind::Date32, ColumnKind::I64)
        | (ColumnKind::I64, ColumnKind::Date32)
        | (ColumnKind::Date32, ColumnKind::Str)
        | (ColumnKind::Str, ColumnKind::Date32) => ColumnKind::Date32,
        _ => ColumnKind::Str,
    }
}

/// Pure-Rust typed columnar table for Stage-1 DataSpec assembly.
#[derive(Debug, Clone)]
pub struct DataTable {
    pub(super) columns: Vec<(String, ColumnData)>,
    pub(super) num_rows: usize,
}

impl DataTable {
    pub fn empty() -> Self {
        Self {
            columns: Vec::new(),
            num_rows: 0,
        }
    }

    pub fn try_new(columns: Vec<(String, ColumnData)>) -> Result<Self, DataError> {
        if columns.is_empty() {
            return Ok(Self::empty());
        }
        let num_rows = columns[0].1.len();
        for (name, col) in &columns[1..] {
            if col.len() != num_rows {
                return Err(DataError::Contract {
                    detail: format!(
                        "DataTable column {name:?} length {} != expected {num_rows}",
                        col.len()
                    ),
                });
            }
        }
        Ok(Self { columns, num_rows })
    }

    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn num_cols(&self) -> usize {
        self.columns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.num_rows == 0
    }

    pub fn columns(&self) -> &[(String, ColumnData)] {
        &self.columns
    }

    pub fn column_names(&self) -> Vec<String> {
        self.columns.iter().map(|(n, _)| n.clone()).collect()
    }

    pub fn has_column(&self, name: &str) -> bool {
        self.columns.iter().any(|(n, _)| n == name)
    }

    pub fn column(&self, name: &str) -> Option<&ColumnData> {
        self.columns.iter().find(|(n, _)| n == name).map(|(_, c)| c)
    }

    pub fn column_mut(&mut self, name: &str) -> Option<&mut ColumnData> {
        self.columns
            .iter_mut()
            .find(|(n, _)| n == name)
            .map(|(_, c)| c)
    }

    /// Insert or replace a column in-place (preserving position if replacing).
    pub fn set_column(
        &mut self,
        name: impl Into<String>,
        col: ColumnData,
    ) -> Result<(), DataError> {
        let name = name.into();
        if self.columns.is_empty() {
            self.num_rows = col.len();
            self.columns.push((name, col));
            return Ok(());
        }
        if col.len() != self.num_rows {
            return Err(DataError::Contract {
                detail: format!(
                    "DataTable set_column {name:?} length {} != table height {}",
                    col.len(),
                    self.num_rows
                ),
            });
        }
        if let Some((_, existing)) = self.columns.iter_mut().find(|(n, _)| n == &name) {
            *existing = col;
        } else {
            self.columns.push((name, col));
        }
        Ok(())
    }

    pub fn drop_column(&mut self, name: &str) -> Option<ColumnData> {
        self.columns
            .iter()
            .position(|(n, _)| n == name)
            .map(|idx| self.columns.remove(idx).1)
    }

    pub fn rename_column(&mut self, old: &str, new: impl Into<String>) -> bool {
        if let Some((n, _)) = self.columns.iter_mut().find(|(n, _)| n == old) {
            *n = new.into();
            true
        } else {
            false
        }
    }

    pub fn select(&self, names: &[String]) -> Result<Self, DataError> {
        let mut cols = Vec::with_capacity(names.len());
        for nm in names {
            let col = self.column(nm).ok_or_else(|| DataError::Contract {
                detail: format!(
                    "DataTable::select missing column {nm:?} (available: {:?})",
                    self.column_names()
                ),
            })?;
            cols.push((nm.clone(), col.clone()));
        }
        Ok(Self {
            columns: cols,
            num_rows: self.num_rows,
        })
    }

    pub fn filter_mask(&self, keep: &[bool]) -> Self {
        debug_assert_eq!(keep.len(), self.num_rows);
        let indices: Vec<usize> = keep
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| k.then_some(i))
            .collect();
        self.take_indices(&indices)
    }

    pub fn take_indices(&self, indices: &[usize]) -> Self {
        let cols = self
            .columns
            .iter()
            .map(|(n, c)| (n.clone(), c.take(indices)))
            .collect();
        Self {
            columns: cols,
            num_rows: indices.len(),
        }
    }

    /// Stable-sort all rows by `(key_col as string, parsed_date as Date32)` ascending (nulls first).
    pub fn sort_by_key_and_date(
        &self,
        key_col: &str,
        parsed_dates: &[(i32, u8)],
    ) -> Result<(Self, Vec<usize>), DataError> {
        let key_arr = self
            .column(key_col)
            .ok_or_else(|| DataError::Contract {
                detail: format!("sort key column {key_col:?} not found"),
            })?
            .to_str_array();
        let n = self.num_rows;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            let ka = if key_arr.is_null(a) {
                None
            } else {
                Some(key_arr.value(a))
            };
            let kb = if key_arr.is_null(b) {
                None
            } else {
                Some(key_arr.value(b))
            };
            ka.cmp(&kb).then_with(|| {
                let da = (parsed_dates[a].1 != 0).then_some(parsed_dates[a].0);
                let db = (parsed_dates[b].1 != 0).then_some(parsed_dates[b].0);
                da.cmp(&db)
            })
        });
        let sorted = self.take_indices(&order);
        Ok((sorted, order))
    }
}
