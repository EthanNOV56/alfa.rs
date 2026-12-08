//! Typed columnar `DataTable` representation for Stage-1 DataSpec assembly (L1).
//!
//! Provides a lightweight, zero-`unsafe`, Arrow-interoperable columnar table with
//! lossless `RecordBatch` round-tripping, flexible date parsing, filtering,
//! sorting, and schema-unifying concatenation across daily Parquet partitions.

use std::collections::BTreeMap;
use std::sync::Arc;

use ahash::AHashMap;
use arrow::array::{Array, StringArray, StringBuilder};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::{Datelike, NaiveDate};

use crate::DataError;

use super::table_arrow::concat_column_chunks;

/// Days from 0001-01-01 CE to Unix epoch 1970-01-01 (`chrono::Datelike::num_days_from_ce`).
pub const EPOCH_CE_DAYS: i32 = 719_163;

/// Convert a `chrono::NaiveDate` to Arrow `Date32` epoch days (1970-01-01 = 0).
#[inline]
pub fn naive_date_to_epoch_days(d: NaiveDate) -> i32 {
    d.num_days_from_ce() - EPOCH_CE_DAYS
}

/// Convert Arrow `Date32` epoch days back to `chrono::NaiveDate`.
#[inline]
pub fn epoch_days_to_naive_date(days: i32) -> Option<NaiveDate> {
    days.checked_add(EPOCH_CE_DAYS)
        .and_then(NaiveDate::from_num_days_from_ce_opt)
}

/// Format Arrow `Date32` epoch days as ISO `"YYYY-MM-DD"`.
#[inline]
pub fn epoch_days_to_iso(days: i32) -> Option<String> {
    epoch_days_to_naive_date(days).map(|d| d.format("%Y-%m-%d").to_string())
}

/// Format `NaiveDate` as compact `"YYYYMMDD"`.
#[inline]
pub fn naive_date_to_ymd_str(d: NaiveDate) -> String {
    format!("{:04}{:02}{:02}", d.year(), d.month(), d.day())
}

/// Convert `NaiveDate` to integer `YYYYMMDD`.
#[inline]
pub fn naive_date_to_ymd_i64(d: NaiveDate) -> i64 {
    i64::from(d.year()) * 10_000 + i64::from(d.month()) * 100 + i64::from(d.day())
}

/// Parse an integer `YYYYMMDD` into `NaiveDate`.
#[inline]
pub fn parse_date_i64(v: i64) -> Option<NaiveDate> {
    if !(10_000_101..=99_991_231).contains(&v) {
        return None;
    }
    let y = (v / 10_000) as i32;
    let m = ((v / 100) % 100) as u32;
    let d = (v % 100) as u32;
    NaiveDate::from_ymd_opt(y, m, d)
}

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

/// Flexible date string parser matching `_parse_any_date_to_pl_date`:
/// supports canonical `"YYYYMMDD"`, `"YYYY-MM-DD"`, whitespace-trimmed strings,
/// and strings with trailing time components (first 8 digits after stripping `'-'`).
#[inline]
pub fn parse_date_str(s: &str) -> Option<NaiveDate> {
    let b = s.as_bytes();
    // Fast path: exact 8-byte ASCII YYYYMMDD
    if b.len() == 8 && b.iter().all(u8::is_ascii_digit) {
        let y = i32::from(b[0] - b'0') * 1000
            + i32::from(b[1] - b'0') * 100
            + i32::from(b[2] - b'0') * 10
            + i32::from(b[3] - b'0');
        let m = u32::from(b[4] - b'0') * 10 + u32::from(b[5] - b'0');
        let d = u32::from(b[6] - b'0') * 10 + u32::from(b[7] - b'0');
        return NaiveDate::from_ymd_opt(y, m, d);
    }
    // Fast path: exact 10-byte YYYY-MM-DD
    if b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
    {
        let y = i32::from(b[0] - b'0') * 1000
            + i32::from(b[1] - b'0') * 100
            + i32::from(b[2] - b'0') * 10
            + i32::from(b[3] - b'0');
        let m = u32::from(b[5] - b'0') * 10 + u32::from(b[6] - b'0');
        let d = u32::from(b[8] - b'0') * 10 + u32::from(b[9] - b'0');
        return NaiveDate::from_ymd_opt(y, m, d);
    }
    // General fallback: trim whitespace, strip '-', take first 8 chars
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut digits = [0u8; 8];
    let mut n = 0usize;
    for &ch in trimmed.as_bytes() {
        if ch == b'-' {
            continue;
        }
        if !ch.is_ascii_digit() {
            return None;
        }
        digits[n] = ch - b'0';
        n += 1;
        if n == 8 {
            break;
        }
    }
    if n < 8 {
        return None;
    }
    let y = i32::from(digits[0]) * 1000
        + i32::from(digits[1]) * 100
        + i32::from(digits[2]) * 10
        + i32::from(digits[3]);
    let m = u32::from(digits[4]) * 10 + u32::from(digits[5]);
    let d = u32::from(digits[6]) * 10 + u32::from(digits[7]);
    NaiveDate::from_ymd_opt(y, m, d)
}

/// Strict date literal parser for Stage-1 DSL date comparisons (AF-036):
/// accepts `"YYYYMMDD"` or `"YYYY-MM-DD"` (trimmed) without allowing trailing garbage.
pub fn parse_date_literal_str(s: &str) -> Option<NaiveDate> {
    let t = s.trim();
    if t.len() == 8 && t.bytes().all(|b| b.is_ascii_digit()) {
        return parse_date_str(t);
    }
    if t.len() == 10 && t.as_bytes()[4] == b'-' && t.as_bytes()[7] == b'-' {
        return parse_date_str(t);
    }
    None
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
    columns: Vec<(String, ColumnData)>,
    num_rows: usize,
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
