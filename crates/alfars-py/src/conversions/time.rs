//! Date, timestamp, trading-day, and window normalization codecs.

use chrono::{Datelike, Timelike, Utc};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDate, PyDateTime, PyDict, PyInt, PyModule, PyTzInfo};

use alfars_core::time::{Date, DateRange, MarketTz, Timestamp, TradingDate};

use crate::LookaheadError;

pub(crate) fn parse_factor_research_date(value: &str) -> PyResult<Date> {
    let parsed = chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d")
        .map_err(|error| PyValueError::new_err(format!("invalid date {value:?}: {error}")))?;
    Date::from_civil(
        Datelike::year(&parsed),
        Datelike::month(&parsed) as u8,
        Datelike::day(&parsed) as u8,
    )
    .ok_or_else(|| PyValueError::new_err(format!("invalid date {value:?}")))
}

pub(crate) fn parse_factor_research_range(value: &(String, String)) -> PyResult<DateRange> {
    DateRange::new(
        parse_factor_research_date(&value.0)?,
        parse_factor_research_date(&value.1)?,
    )
    .ok_or_else(|| PyValueError::new_err("date range start must not follow end"))
}

pub(crate) fn format_factor_research_date(value: Date) -> String {
    chrono::NaiveDate::try_from(value)
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| format!("day-{}", value.days()))
}

pub(crate) fn format_factor_research_range(value: DateRange) -> (String, String) {
    (
        format_factor_research_date(value.start()),
        format_factor_research_date(value.end()),
    )
}

/// Datetime/date single-point conversion (AF-021 / cr-061):
/// - `str` (`"YYYY-MM-DD"` or `"YYYYMMDD"`): civil date at 00:00:00 UTC
/// - `int` in `[10_000_000, 99_999_999]`: YYYYMMDD civil date at 00:00:00 UTC
/// - other non-negative `int`: epoch microseconds
/// - `datetime.datetime`: `.timestamp()` seconds converted to micros
/// - `datetime.date`: civil date at 00:00:00 UTC
pub(crate) fn ts_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Timestamp> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "bool is not a valid date or timestamp",
        ));
    }
    if let Ok(s) = obj.extract::<String>() {
        let d = alfars_lab::data::parse_date(&s)
            .map_err(|e| PyValueError::new_err(format!("invalid date {s:?}: {e:?}")))?;
        let micros = u64::from(d.days())
            .checked_mul(86_400_000_000)
            .ok_or_else(|| PyValueError::new_err("date timestamp overflow"))?;
        return Ok(Timestamp::from_micros(micros));
    }
    if let Ok(val) = obj.extract::<u64>() {
        if (10_000_000..=99_999_999).contains(&val) {
            let year = (val / 10_000) as i32;
            let month = ((val / 100) % 100) as u8;
            let day = (val % 100) as u8;
            let d = Date::from_civil(year, month, day)
                .ok_or_else(|| PyValueError::new_err(format!("invalid YYYYMMDD date: {val}")))?;
            let micros = u64::from(d.days())
                .checked_mul(86_400_000_000)
                .ok_or_else(|| PyValueError::new_err("date timestamp overflow"))?;
            return Ok(Timestamp::from_micros(micros));
        }
        return Ok(Timestamp::from_micros(val));
    }
    if obj.hasattr("timestamp")? {
        let secs: f64 = obj.call_method0("timestamp")?.extract()?;
        let micros_f = secs * 1_000_000.0;
        if !secs.is_finite()
            || !micros_f.is_finite()
            || micros_f < 0.0
            || micros_f >= i64::MAX as f64
        {
            return Err(PyValueError::new_err(
                "timestamp must be a finite non-negative epoch within i64 microsecond range",
            ));
        }
        return Ok(Timestamp::from_micros(micros_f as u64));
    }
    if obj.hasattr("year")? && obj.hasattr("month")? && obj.hasattr("day")? {
        let year: i32 = obj.getattr("year")?.extract()?;
        let month: u8 = obj.getattr("month")?.extract()?;
        let day: u8 = obj.getattr("day")?.extract()?;
        let d = Date::from_civil(year, month, day)
            .ok_or_else(|| PyValueError::new_err("date must be a valid civil date"))?;
        let micros = u64::from(d.days())
            .checked_mul(86_400_000_000)
            .ok_or_else(|| PyValueError::new_err("date timestamp overflow"))?;
        return Ok(Timestamp::from_micros(micros));
    }
    Err(PyTypeError::new_err(
        "expected datetime, date, YYYYMMDD int, epoch micros int, or 'YYYY-MM-DD' string",
    ))
}

pub(crate) fn date_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Date> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("bool is not a valid date"));
    }
    if let Ok(s) = obj.extract::<String>() {
        return alfars_lab::data::parse_date(&s)
            .map_err(|e| PyValueError::new_err(format!("invalid date {s:?}: {e:?}")));
    }
    if let Ok(val) = obj.extract::<u64>() {
        if (10_000_000..=99_999_999).contains(&val) {
            let year = (val / 10_000) as i32;
            let month = ((val / 100) % 100) as u8;
            let day = (val % 100) as u8;
            return Date::from_civil(year, month, day)
                .ok_or_else(|| PyValueError::new_err(format!("invalid YYYYMMDD date: {val}")));
        }
        return Timestamp::from_micros(val)
            .date_in(MarketTz::Utc)
            .map_err(|e| PyValueError::new_err(format!("invalid timestamp date: {e}")));
    }
    if obj.hasattr("timestamp")? {
        return ts_from_py(obj)?
            .date_in(MarketTz::Utc)
            .map_err(|e| PyValueError::new_err(format!("invalid timestamp date: {e}")));
    }
    let year: i32 = obj.getattr("year")?.extract()?;
    let month: u8 = obj.getattr("month")?.extract()?;
    let day: u8 = obj.getattr("day")?.extract()?;
    Date::from_civil(year, month, day)
        .ok_or_else(|| PyValueError::new_err("date must be a valid civil date"))
}

/// Strict date-only normalization (cr-061 semantics matching `alfars.lab.normalize_date`):
/// accepts `datetime.date` (NOT `datetime.datetime`), `int` (`YYYYMMDD`), or
/// `str` (`"YYYY-MM-DD"` or `"YYYYMMDD"`), returning a canonical `chrono::NaiveDate`.
pub(crate) fn normalize_naive_date(
    obj: &Bound<'_, PyAny>,
    arg: &str,
) -> PyResult<chrono::NaiveDate> {
    if obj.is_instance_of::<PyDateTime>() {
        return Err(PyTypeError::new_err(format!(
            "{arg}: datetime is not accepted here (date-only semantics, cr-061) — \
             pass a date, an int YYYYMMDD, or a 'YYYY-MM-DD' string"
        )));
    }
    if obj.is_instance_of::<PyDate>() {
        let year: i32 = obj.getattr("year")?.extract()?;
        let month: u32 = obj.getattr("month")?.extract()?;
        let day: u32 = obj.getattr("day")?.extract()?;
        return chrono::NaiveDate::from_ymd_opt(year, month, day)
            .ok_or_else(|| PyValueError::new_err(format!("{arg}: invalid date")));
    }
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!("{arg}: bool is not a date")));
    }
    if obj.cast::<PyInt>().is_ok() {
        let val: i64 = obj
            .extract()
            .map_err(|_| PyValueError::new_err(format!("{arg}: int dates are YYYYMMDD")))?;
        if !(10_000_000..=99_999_999).contains(&val) {
            return Err(PyValueError::new_err(format!(
                "{arg}: int dates are YYYYMMDD (got {val})"
            )));
        }
        let y = i32::try_from(val / 10_000)
            .map_err(|_| PyValueError::new_err(format!("{arg}: invalid date year {val}")))?;
        let m = u32::try_from((val / 100) % 100)
            .map_err(|_| PyValueError::new_err(format!("{arg}: invalid date month {val}")))?;
        let d = u32::try_from(val % 100)
            .map_err(|_| PyValueError::new_err(format!("{arg}: invalid date day {val}")))?;
        return chrono::NaiveDate::from_ymd_opt(y, m, d)
            .ok_or_else(|| PyValueError::new_err(format!("{arg}: invalid date {val}")));
    }
    if let Ok(s) = obj.extract::<String>() {
        if s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit()) {
            let y: i32 =
                s.get(0..4).unwrap_or_default().parse().map_err(|e| {
                    PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})"))
                })?;
            let m: u32 =
                s.get(4..6).unwrap_or_default().parse().map_err(|e| {
                    PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})"))
                })?;
            let d: u32 =
                s.get(6..8).unwrap_or_default().parse().map_err(|e| {
                    PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})"))
                })?;
            return chrono::NaiveDate::from_ymd_opt(y, m, d)
                .ok_or_else(|| PyValueError::new_err(format!("{arg}: invalid date {s:?}")));
        }
        let parts: Vec<&str> = s.split('-').collect();
        let [p0, p1, p2] = parts.as_slice() else {
            return Err(PyValueError::new_err(format!(
                "{arg}: string dates are 'YYYY-MM-DD' or 'YYYYMMDD' (got {s:?})"
            )));
        };
        let y: i32 = p0
            .parse()
            .map_err(|e| PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})")))?;
        let m: u32 = p1
            .parse()
            .map_err(|e| PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})")))?;
        let d: u32 = p2
            .parse()
            .map_err(|e| PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})")))?;
        return chrono::NaiveDate::from_ymd_opt(y, m, d)
            .ok_or_else(|| PyValueError::new_err(format!("{arg}: invalid date {s:?}")));
    }
    let ty_name = obj
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    Err(PyTypeError::new_err(format!(
        "{arg}: expected date | int(YYYYMMDD) | str('YYYY-MM-DD'), got {ty_name}"
    )))
}

pub(crate) fn normalize_date_iso(obj: &Bound<'_, PyAny>, arg: &str) -> PyResult<String> {
    Ok(normalize_naive_date(obj, arg)?
        .format("%Y-%m-%d")
        .to_string())
}

/// cr-068: trading-day -> YYYY-MM-DD (the established report-face format).
pub(crate) fn fmt_trading_day(d: &TradingDate) -> String {
    Date::try_from(*d)
        .and_then(chrono::NaiveDate::try_from)
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| format!("day-{}", d.days()))
}

pub(crate) fn fmt_date(d: Date) -> String {
    chrono::NaiveDate::try_from(d)
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| format!("day-{}", d.days()))
}

pub(crate) fn trading_date_to_py<'py>(
    py: Python<'py>,
    date: TradingDate,
) -> PyResult<Bound<'py, PyDate>> {
    let value = Date::try_from(date)
        .and_then(chrono::NaiveDate::try_from)
        .map_err(|e| PyValueError::new_err(format!("trading date out of range: {e}")))?;
    PyDate::new(py, value.year(), value.month() as u8, value.day() as u8)
}

pub(crate) fn utc_tzinfo<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyTzInfo>> {
    Ok(PyModule::import(py, "datetime")?
        .getattr("timezone")?
        .getattr("utc")?
        .cast_into::<PyTzInfo>()?)
}

pub(crate) fn timestamp_to_py<'py>(
    py: Python<'py>,
    timestamp: Timestamp,
) -> PyResult<Bound<'py, PyDateTime>> {
    let micros = i64::try_from(timestamp.micros())
        .map_err(|_| PyValueError::new_err("timestamp exceeds Python datetime range"))?;
    let value = chrono::DateTime::<Utc>::from_timestamp_micros(micros)
        .ok_or_else(|| PyValueError::new_err("timestamp exceeds Python datetime range"))?;
    let timezone = utc_tzinfo(py)?;
    PyDateTime::new(
        py,
        value.year(),
        value.month() as u8,
        value.day() as u8,
        value.hour() as u8,
        value.minute() as u8,
        value.second() as u8,
        value.timestamp_subsec_micros(),
        Some(&timezone),
    )
}

pub(crate) fn resolve_backtest_window(
    dates: &[TradingDate],
    window: Option<&(String, String)>,
    research_cutoff: Timestamp,
) -> PyResult<Option<(usize, usize)>> {
    let Some((start_s, end_s)) = window else {
        return Ok(None);
    };
    let start_d = alfars_lab::data::parse_date(start_s)
        .map_err(|e| PyValueError::new_err(format!("window[0]: {e:?}")))?;
    let end_d = alfars_lab::data::parse_date(end_s)
        .map_err(|e| PyValueError::new_err(format!("window[1]: {e:?}")))?;
    if start_d > end_d {
        return Err(PyValueError::new_err(format!(
            "window start ({start_s}) must be <= end ({end_s})"
        )));
    }
    let end_micros = u64::from(end_d.days())
        .checked_mul(86_400_000_000)
        .ok_or_else(|| PyValueError::new_err("window end date overflow"))?;
    if end_micros >= research_cutoff.micros() {
        return Err(LookaheadError::new_err(format!(
            "backtest window end {end_s} exceeds research cutoff"
        )));
    }
    let start_td = TradingDate::from(start_d);
    let end_td = TradingDate::from(end_d);
    let i0 = dates.iter().position(|&d| d >= start_td);
    let i1 = dates.iter().rposition(|&d| d <= end_td);
    match (i0, i1) {
        (Some(a), Some(b)) if b > a => Ok(Some((a, b))),
        _ => Err(PyValueError::new_err(format!(
            "backtest window ({start_s}, {end_s}) contains fewer than 2 trading dates"
        ))),
    }
}

pub(crate) fn parse_py_date_like(obj: &Bound<'_, PyAny>, arg: &str) -> PyResult<Date> {
    let py = obj.py();
    let dt_mod = py.import("datetime")?;
    let datetime_cls = dt_mod.getattr("datetime")?;
    let date_cls = dt_mod.getattr("date")?;
    if obj.is_instance(&datetime_cls)? {
        return Err(PyTypeError::new_err(format!(
            "{arg}: datetime is not accepted here (date-only semantics) — pass date, int YYYYMMDD, or 'YYYY-MM-DD'"
        )));
    }
    if obj.is_instance(&date_cls)? {
        let iso: String = obj.call_method0("isoformat")?.extract()?;
        return alfars_lab::data::parse_date(&iso)
            .map_err(|e| PyValueError::new_err(format!("{arg}: {e:?}")));
    }
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!("{arg}: bool is not a date")));
    }
    if let Ok(iv) = obj.extract::<i64>() {
        if !(10_000_000..=99_999_999).contains(&iv) {
            return Err(PyValueError::new_err(format!(
                "{arg}: int dates are YYYYMMDD (got {iv})"
            )));
        }
        let s = format!("{:04}-{:02}-{:02}", iv / 10_000, (iv / 100) % 100, iv % 100);
        return alfars_lab::data::parse_date(&s)
            .map_err(|e| PyValueError::new_err(format!("{arg}: {e:?}")));
    }
    if let Ok(s) = obj.extract::<String>() {
        let trimmed = s.trim();
        let norm = if trimmed.len() == 8 && trimmed.bytes().all(|b| b.is_ascii_digit()) {
            format!(
                "{}-{}-{}",
                trimmed.get(0..4).unwrap_or_default(),
                trimmed.get(4..6).unwrap_or_default(),
                trimmed.get(6..8).unwrap_or_default()
            )
        } else {
            trimmed.to_string()
        };
        return alfars_lab::data::parse_date(&norm)
            .map_err(|e| PyValueError::new_err(format!("{arg}: {e:?}")));
    }
    Err(PyTypeError::new_err(format!(
        "{arg}: expected date | int(YYYYMMDD) | str('YYYY-MM-DD')"
    )))
}

pub(crate) fn naive_date_to_temporal(d: chrono::NaiveDate) -> PyResult<Date> {
    Date::from_civil(d.year(), d.month() as u8, d.day() as u8)
        .ok_or_else(|| PyValueError::new_err(format!("date out of range: {d}")))
}

pub(crate) fn parse_window_pair(
    window: &Bound<'_, PyAny>,
    arg: &str,
) -> PyResult<(chrono::NaiveDate, chrono::NaiveDate)> {
    let items: Vec<Bound<'_, PyAny>> = window.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let [first, second] = items.as_slice() else {
        return Err(PyValueError::new_err(format!(
            "{arg} must be a (start, end) pair"
        )));
    };
    let s = normalize_naive_date(first, &format!("{arg}[0]"))?;
    let e = normalize_naive_date(second, &format!("{arg}[1]"))?;
    Ok((s, e))
}

/// Normalize a `date | int(YYYYMMDD) | str | datetime` point-in-time argument
/// into a UTC `Timestamp` (matches `OptNS._normalize_at_timestamp`).
pub(crate) fn normalize_at_timestamp(value: &Bound<'_, PyAny>, arg: &str) -> PyResult<Timestamp> {
    if value.is_instance_of::<PyDateTime>() {
        let tzinfo = value.getattr("tzinfo")?;
        if tzinfo.is_none() {
            let utc = PyModule::import(value.py(), "datetime")?.getattr("UTC")?;
            let kwargs = PyDict::new(value.py());
            kwargs.set_item("tzinfo", utc)?;
            let aware = value.call_method("replace", (), Some(&kwargs))?;
            return ts_from_py(&aware);
        }
        return ts_from_py(value);
    }
    let d = normalize_naive_date(value, arg)?;
    let td = naive_date_to_temporal(d)?;
    let micros = u64::from(td.days())
        .checked_mul(86_400_000_000)
        .ok_or_else(|| PyValueError::new_err(format!("{arg}: timestamp overflow")))?;
    Ok(Timestamp::from_micros(micros))
}

/// Strict date-only normalization exposed for Python callers (`alfars._core._normalize_date`).
#[pyfunction]
#[pyo3(signature = (value, *, arg="day"))]
pub(crate) fn _normalize_date<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    arg: &str,
) -> PyResult<Bound<'py, PyDate>> {
    let d = normalize_naive_date(value, arg)?;
    PyDate::new(py, d.year(), d.month() as u8, d.day() as u8)
}
