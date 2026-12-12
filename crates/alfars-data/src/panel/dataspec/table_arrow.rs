//! Arrow conversion, type casting, and schema-unifying chunk concatenation for `ColumnData` (L1).

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, BooleanBuilder, Date32Array, Date32Builder, Date64Array,
    Float32Array, Float64Array, Float64Builder, Int8Array, Int16Array, Int32Array, Int64Array,
    Int64Builder, LargeStringArray, StringArray, StringBuilder, StringViewArray,
    Time32MillisecondArray, Time32SecondArray, Time64MicrosecondArray, Time64NanosecondArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, TimeUnit};

use crate::DataError;

use crate::schema::time_util::epoch_days_to_iso;

use super::table_types::{ColumnData, ColumnKind, DataTable};

impl ColumnData {
    /// Convert to an Arrow `ArrayRef`.
    pub fn to_arrow_array(&self) -> ArrayRef {
        let n = self.len();
        match self {
            Self::F64 { values, valid } => match valid {
                None => Arc::new(Float64Array::from(values.clone())),
                Some(m) => {
                    let mut b = Float64Builder::with_capacity(n);
                    for i in 0..n {
                        if m[i] == 0 {
                            b.append_null();
                        } else {
                            b.append_value(values[i]);
                        }
                    }
                    Arc::new(b.finish())
                }
            },
            Self::I64 { values, valid } => match valid {
                None => Arc::new(Int64Array::from(values.clone())),
                Some(m) => {
                    let mut b = Int64Builder::with_capacity(n);
                    for i in 0..n {
                        if m[i] == 0 {
                            b.append_null();
                        } else {
                            b.append_value(values[i]);
                        }
                    }
                    Arc::new(b.finish())
                }
            },
            Self::Bool { values, valid } => {
                let mut b = BooleanBuilder::with_capacity(n);
                for i in 0..n {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        b.append_null();
                    } else {
                        b.append_value(values[i] != 0);
                    }
                }
                Arc::new(b.finish())
            }
            Self::Date32 { values, valid } => match valid {
                None => Arc::new(Date32Array::from(values.clone())),
                Some(m) => {
                    let mut b = Date32Builder::with_capacity(n);
                    for i in 0..n {
                        if m[i] == 0 {
                            b.append_null();
                        } else {
                            b.append_value(values[i]);
                        }
                    }
                    Arc::new(b.finish())
                }
            },
            Self::Str(arr) => Arc::new(arr.clone()),
        }
    }

    /// Convert an Arrow `Array` into `ColumnData`.
    pub fn from_arrow_array(arr: &dyn Array) -> Result<Self, DataError> {
        fn downcast<'a, T: 'static>(
            arr: &'a dyn Array,
            expected: &str,
        ) -> Result<&'a T, DataError> {
            arr.as_any()
                .downcast_ref::<T>()
                .ok_or_else(|| DataError::Storage {
                    stage: "dataspec.table".into(),
                    reason: format!(
                        "Arrow array downcast to {expected} failed for {:?}",
                        arr.data_type()
                    ),
                })
        }

        let n = arr.len();
        match arr.data_type() {
            DataType::Float64 => {
                let a = downcast::<Float64Array>(arr, "Float64Array")?;
                if a.null_count() == 0 {
                    Ok(Self::F64 {
                        values: a.values().to_vec(),
                        valid: None,
                    })
                } else {
                    let mut values = Vec::with_capacity(n);
                    let mut valid = Vec::with_capacity(n);
                    for i in 0..n {
                        if a.is_null(i) {
                            values.push(f64::NAN);
                            valid.push(0);
                        } else {
                            values.push(a.value(i));
                            valid.push(1);
                        }
                    }
                    Ok(Self::F64 {
                        values,
                        valid: Some(valid),
                    })
                }
            }
            DataType::Float32 => {
                let a = downcast::<Float32Array>(arr, "Float32Array")?;
                let mut values = Vec::with_capacity(n);
                let mut valid = if a.null_count() > 0 {
                    Some(Vec::with_capacity(n))
                } else {
                    None
                };
                for i in 0..n {
                    if a.is_null(i) {
                        values.push(f64::NAN);
                        if let Some(m) = valid.as_mut() {
                            m.push(0);
                        }
                    } else {
                        values.push(f64::from(a.value(i)));
                        if let Some(m) = valid.as_mut() {
                            m.push(1);
                        }
                    }
                }
                Ok(Self::F64 { values, valid })
            }
            DataType::Int64 => {
                let a = downcast::<Int64Array>(arr, "Int64Array")?;
                if a.null_count() == 0 {
                    Ok(Self::I64 {
                        values: a.values().to_vec(),
                        valid: None,
                    })
                } else {
                    let mut values = Vec::with_capacity(n);
                    let mut valid = Vec::with_capacity(n);
                    for i in 0..n {
                        if a.is_null(i) {
                            values.push(0);
                            valid.push(0);
                        } else {
                            values.push(a.value(i));
                            valid.push(1);
                        }
                    }
                    Ok(Self::I64 {
                        values,
                        valid: Some(valid),
                    })
                }
            }
            DataType::Int32
            | DataType::Int16
            | DataType::Int8
            | DataType::UInt32
            | DataType::UInt16
            | DataType::UInt8
            | DataType::UInt64 => {
                let mut values = Vec::with_capacity(n);
                let mut valid = if arr.null_count() > 0 {
                    Some(Vec::with_capacity(n))
                } else {
                    None
                };
                macro_rules! read_int {
                    ($ty:ty) => {{
                        let a = downcast::<$ty>(arr, stringify!($ty))?;
                        for i in 0..n {
                            if a.is_null(i) {
                                values.push(0);
                                if let Some(m) = valid.as_mut() {
                                    m.push(0);
                                }
                            } else {
                                values.push(a.value(i) as i64);
                                if let Some(m) = valid.as_mut() {
                                    m.push(1);
                                }
                            }
                        }
                    }};
                }
                match arr.data_type() {
                    DataType::Int32 => read_int!(Int32Array),
                    DataType::Int16 => read_int!(Int16Array),
                    DataType::Int8 => read_int!(Int8Array),
                    DataType::UInt32 => read_int!(UInt32Array),
                    DataType::UInt16 => read_int!(UInt16Array),
                    DataType::UInt8 => read_int!(UInt8Array),
                    DataType::UInt64 => read_int!(UInt64Array),
                    _ => unreachable!(),
                }
                Ok(Self::I64 { values, valid })
            }
            DataType::Boolean => {
                let a = downcast::<BooleanArray>(arr, "BooleanArray")?;
                let mut values = Vec::with_capacity(n);
                let mut valid = if a.null_count() > 0 {
                    Some(Vec::with_capacity(n))
                } else {
                    None
                };
                for i in 0..n {
                    if a.is_null(i) {
                        values.push(0);
                        if let Some(m) = valid.as_mut() {
                            m.push(0);
                        }
                    } else {
                        values.push(u8::from(a.value(i)));
                        if let Some(m) = valid.as_mut() {
                            m.push(1);
                        }
                    }
                }
                Ok(Self::Bool { values, valid })
            }
            DataType::Date32 => {
                let a = downcast::<Date32Array>(arr, "Date32Array")?;
                if a.null_count() == 0 {
                    Ok(Self::Date32 {
                        values: a.values().to_vec(),
                        valid: None,
                    })
                } else {
                    let mut values = Vec::with_capacity(n);
                    let mut valid = Vec::with_capacity(n);
                    for i in 0..n {
                        if a.is_null(i) {
                            values.push(0);
                            valid.push(0);
                        } else {
                            values.push(a.value(i));
                            valid.push(1);
                        }
                    }
                    Ok(Self::Date32 {
                        values,
                        valid: Some(valid),
                    })
                }
            }
            DataType::Date64 => {
                let a = downcast::<Date64Array>(arr, "Date64Array")?;
                let mut values = Vec::with_capacity(n);
                let mut valid = if a.null_count() > 0 {
                    Some(Vec::with_capacity(n))
                } else {
                    None
                };
                for i in 0..n {
                    if a.is_null(i) {
                        values.push(0);
                        if let Some(m) = valid.as_mut() {
                            m.push(0);
                        }
                    } else {
                        values.push(a.value(i).div_euclid(86_400_000) as i32);
                        if let Some(m) = valid.as_mut() {
                            m.push(1);
                        }
                    }
                }
                Ok(Self::Date32 { values, valid })
            }
            DataType::Time32(unit) => {
                fn fmt_sec(sec_total: i64) -> String {
                    let s = sec_total.rem_euclid(86_400);
                    let hh = s / 3600;
                    let mm = (s % 3600) / 60;
                    let ss = s % 60;
                    format!("{hh:02}:{mm:02}:{ss:02}")
                }
                let mut b = StringBuilder::with_capacity(n, n * 8);
                match unit {
                    TimeUnit::Second => {
                        let a = downcast::<Time32SecondArray>(arr, "Time32SecondArray")?;
                        for i in 0..n {
                            if a.is_null(i) {
                                b.append_null();
                            } else {
                                b.append_value(fmt_sec(i64::from(a.value(i))));
                            }
                        }
                    }
                    TimeUnit::Millisecond => {
                        let a = downcast::<Time32MillisecondArray>(arr, "Time32MillisecondArray")?;
                        for i in 0..n {
                            if a.is_null(i) {
                                b.append_null();
                            } else {
                                b.append_value(fmt_sec(i64::from(a.value(i)).div_euclid(1_000)));
                            }
                        }
                    }
                    other => {
                        return Err(DataError::Storage {
                            stage: "dataspec.table".into(),
                            reason: format!("unsupported Time32 unit {other:?}"),
                        });
                    }
                }
                Ok(Self::Str(b.finish()))
            }
            DataType::Time64(unit) => {
                fn fmt_sec(sec_total: i64) -> String {
                    let s = sec_total.rem_euclid(86_400);
                    let hh = s / 3600;
                    let mm = (s % 3600) / 60;
                    let ss = s % 60;
                    format!("{hh:02}:{mm:02}:{ss:02}")
                }
                let mut b = StringBuilder::with_capacity(n, n * 8);
                match unit {
                    TimeUnit::Microsecond => {
                        let a = downcast::<Time64MicrosecondArray>(arr, "Time64MicrosecondArray")?;
                        for i in 0..n {
                            if a.is_null(i) {
                                b.append_null();
                            } else {
                                b.append_value(fmt_sec(a.value(i).div_euclid(1_000_000)));
                            }
                        }
                    }
                    TimeUnit::Nanosecond => {
                        let a = downcast::<Time64NanosecondArray>(arr, "Time64NanosecondArray")?;
                        for i in 0..n {
                            if a.is_null(i) {
                                b.append_null();
                            } else {
                                b.append_value(fmt_sec(a.value(i).div_euclid(1_000_000_000)));
                            }
                        }
                    }
                    other => {
                        return Err(DataError::Storage {
                            stage: "dataspec.table".into(),
                            reason: format!("unsupported Time64 unit {other:?}"),
                        });
                    }
                }
                Ok(Self::Str(b.finish()))
            }
            DataType::Timestamp(unit, _) => {
                let mut days = Vec::with_capacity(n);
                let mut secs = Vec::with_capacity(n);
                let mut valid = if arr.null_count() > 0 {
                    Some(Vec::with_capacity(n))
                } else {
                    None
                };
                let mut any_subdaily = false;
                macro_rules! read_ts {
                    ($ty:ty, $sub_per_sec:expr) => {{
                        let a = downcast::<$ty>(arr, stringify!($ty))?;
                        for i in 0..n {
                            if a.is_null(i) {
                                days.push(0i32);
                                secs.push(0i32);
                                if let Some(m) = valid.as_mut() {
                                    m.push(0);
                                }
                            } else {
                                let whole_secs = a.value(i).div_euclid($sub_per_sec);
                                let d = whole_secs.div_euclid(86_400) as i32;
                                let sod = whole_secs.rem_euclid(86_400) as i32;
                                if sod != 0 {
                                    any_subdaily = true;
                                }
                                days.push(d);
                                secs.push(sod);
                                if let Some(m) = valid.as_mut() {
                                    m.push(1);
                                }
                            }
                        }
                    }};
                }
                match unit {
                    TimeUnit::Second => read_ts!(TimestampSecondArray, 1_i64),
                    TimeUnit::Millisecond => read_ts!(TimestampMillisecondArray, 1_000_i64),
                    TimeUnit::Microsecond => read_ts!(TimestampMicrosecondArray, 1_000_000_i64),
                    TimeUnit::Nanosecond => read_ts!(TimestampNanosecondArray, 1_000_000_000_i64),
                }
                if any_subdaily {
                    let mut b = StringBuilder::with_capacity(n, n * 19);
                    for (idx, (&d, &sod)) in days.iter().zip(secs.iter()).enumerate() {
                        if valid
                            .as_ref()
                            .is_some_and(|m| m.get(idx).copied().unwrap_or(0) == 0)
                        {
                            b.append_null();
                        } else if let Some(iso) = epoch_days_to_iso(d) {
                            let hh = sod / 3600;
                            let mm = (sod % 3600) / 60;
                            let ss = sod % 60;
                            b.append_value(format!("{iso} {hh:02}:{mm:02}:{ss:02}"));
                        } else {
                            b.append_null();
                        }
                    }
                    Ok(Self::Str(b.finish()))
                } else {
                    Ok(Self::Date32 {
                        values: days,
                        valid,
                    })
                }
            }
            DataType::Utf8 => {
                let a = downcast::<StringArray>(arr, "StringArray")?;
                Ok(Self::Str(a.clone()))
            }
            DataType::LargeUtf8 => {
                let a = downcast::<LargeStringArray>(arr, "LargeStringArray")?;
                let mut b = StringBuilder::with_capacity(n, n * 10);
                for i in 0..n {
                    if a.is_null(i) {
                        b.append_null();
                    } else {
                        b.append_value(a.value(i));
                    }
                }
                Ok(Self::Str(b.finish()))
            }
            DataType::Utf8View => {
                let a = downcast::<StringViewArray>(arr, "StringViewArray")?;
                let mut b = StringBuilder::with_capacity(n, n * 10);
                for i in 0..n {
                    if a.is_null(i) {
                        b.append_null();
                    } else {
                        b.append_value(a.value(i));
                    }
                }
                Ok(Self::Str(b.finish()))
            }
            DataType::Dictionary(_, val_ty) => {
                let unpacked =
                    arrow::compute::cast(arr, val_ty.as_ref()).map_err(|e| DataError::Storage {
                        stage: "dataspec.table".into(),
                        reason: format!("failed to unpack dictionary column: {e}"),
                    })?;
                Self::from_arrow_array(unpacked.as_ref())
            }
            DataType::Null => Ok(Self::F64 {
                values: vec![f64::NAN; n],
                valid: Some(vec![0u8; n]),
            }),
            DataType::Float16 | DataType::Decimal128(_, _) | DataType::Decimal256(_, _) => {
                let casted = arrow::compute::cast(arr, &DataType::Float64).map_err(|e| {
                    DataError::Storage {
                        stage: "dataspec.table".into(),
                        reason: format!(
                            "failed to cast numeric column {:?} to Float64: {e}",
                            arr.data_type()
                        ),
                    }
                })?;
                Self::from_arrow_array(casted.as_ref())
            }
            other => {
                let casted =
                    arrow::compute::cast(arr, &DataType::Utf8).map_err(|e| DataError::Storage {
                        stage: "dataspec.table".into(),
                        reason: format!("unsupported Arrow column type {other:?}: {e}"),
                    })?;
                Self::from_arrow_array(casted.as_ref())
            }
        }
    }

    /// Cast this column to `target` kind for multi-file schema unification.
    pub fn cast_to(&self, target: ColumnKind) -> Self {
        if self.kind() == target {
            return self.clone();
        }
        match target {
            ColumnKind::F64 => {
                let (v, m) = self.to_f64_with_valid();
                Self::f64_nullable(v, m)
            }
            ColumnKind::Date32 => {
                let (v, m) = self.to_date32();
                Self::date32_nullable(v, m)
            }
            ColumnKind::Str => Self::Str(self.to_str_array()),
            ColumnKind::I64 => {
                let (fv, fm) = self.to_f64_with_valid();
                let mut out_v = Vec::with_capacity(fv.len());
                let mut out_m = Vec::with_capacity(fv.len());
                let mut any_null = false;
                for i in 0..fv.len() {
                    if fm[i] == 0 || !fv[i].is_finite() {
                        out_v.push(0);
                        out_m.push(0);
                        any_null = true;
                    } else {
                        out_v.push(fv[i] as i64);
                        out_m.push(1);
                    }
                }
                Self::I64 {
                    values: out_v,
                    valid: if any_null { Some(out_m) } else { None },
                }
            }
            ColumnKind::Bool => {
                let (fv, fm) = self.to_f64_with_valid();
                let mut out_v = Vec::with_capacity(fv.len());
                let mut out_m = Vec::with_capacity(fv.len());
                let mut any_null = false;
                for i in 0..fv.len() {
                    if fm[i] == 0 || !fv[i].is_finite() {
                        out_v.push(0);
                        out_m.push(0);
                        any_null = true;
                    } else {
                        out_v.push(u8::from(fv[i] != 0.0));
                        out_m.push(1);
                    }
                }
                Self::Bool {
                    values: out_v,
                    valid: if any_null { Some(out_m) } else { None },
                }
            }
        }
    }
}

pub(super) fn concat_column_chunks(
    tables: &[DataTable],
    name: &str,
    target_kind: ColumnKind,
    total_rows: usize,
) -> ColumnData {
    macro_rules! concat_prim {
        ($kind:ident, $variant:ident, $null_val:expr) => {{
            let mut out_v = Vec::with_capacity(total_rows);
            let mut out_m = Vec::with_capacity(total_rows);
            let mut any_null = false;
            for t in tables {
                match t.column(name) {
                    Some(c) => {
                        let casted = if c.kind() == ColumnKind::$kind {
                            None
                        } else {
                            Some(c.cast_to(ColumnKind::$kind))
                        };
                        let ColumnData::$variant { values, valid } = casted.as_ref().unwrap_or(c)
                        else {
                            unreachable!()
                        };
                        out_v.extend_from_slice(values);
                        match valid {
                            Some(m) => {
                                any_null = true;
                                out_m.extend_from_slice(m);
                            }
                            None => out_m.resize(out_m.len() + values.len(), 1u8),
                        }
                    }
                    None => {
                        any_null = true;
                        out_v.resize(out_v.len() + t.num_rows(), $null_val);
                        out_m.resize(out_m.len() + t.num_rows(), 0u8);
                    }
                }
            }
            ColumnData::$variant {
                values: out_v,
                valid: if any_null { Some(out_m) } else { None },
            }
        }};
    }

    match target_kind {
        ColumnKind::F64 => concat_prim!(F64, F64, f64::NAN),
        ColumnKind::I64 => concat_prim!(I64, I64, 0i64),
        ColumnKind::Bool => concat_prim!(Bool, Bool, 0u8),
        ColumnKind::Date32 => concat_prim!(Date32, Date32, 0i32),
        ColumnKind::Str => {
            let mut b = StringBuilder::with_capacity(total_rows, total_rows * 10);
            for t in tables {
                match t.column(name) {
                    Some(c) => {
                        let arr = c.to_str_array();
                        for i in 0..arr.len() {
                            if arr.is_null(i) {
                                b.append_null();
                            } else {
                                b.append_value(arr.value(i));
                            }
                        }
                    }
                    None => {
                        for _ in 0..t.num_rows() {
                            b.append_null();
                        }
                    }
                }
            }
            ColumnData::Str(b.finish())
        }
    }
}
