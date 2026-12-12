//! Shared factor evaluation and custom-matrix helpers backing `FactorNS`,
//! `StratNS`, `OptNS`, and `PyLab`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_core::time::Timestamp;
use alfars_lab::LabError;

use crate::conversions::lab_err;
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};

/// Shared internal helper: evaluate a single Expr DSL expression into a lagged `PyFactor`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_factor_inner(
    lab_ref: &PyLab,
    expression: String,
    direction: &str,
    universe: Option<String>,
    mask: Option<String>,
    market: &str,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
    cache_dir: Option<PathBuf>,
) -> PyResult<PyFactor> {
    alfars_lab::factors::matrix::reject_label_only_ops(&expression).map_err(lab_err)?;
    let mut lab = checked_lab(&lab_ref.inner)?;
    let eff_bytes = max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(8_589_934_592);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let candidate = alfars_lab::factors::matrix::FactorMatrixCandidate {
        key: "eval_0".to_string(),
        aliases: Vec::new(),
        name: "eval_factor".to_string(),
        expression,
        direction: direction.to_string(),
        class: None,
        factor_id: None,
    };
    let candidates = [candidate];
    let request = alfars_lab::factors::matrix::FactorMatrixRequest {
        universe: universe.as_deref(),
        mask: mask.as_deref(),
        frequency: alfars_core::time::Frequency::D1,
        market,
        candidates: &candidates,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: cache_dir.as_deref(),
        caller_retained_bytes: 0,
    };
    let mut records = Vec::with_capacity(1);
    let outcome =
        alfars_lab::factors::matrix::run_factor_matrix(&mut lab, &request, &mut |value| {
            records.push(value.record);
            Ok(())
        })
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;
    if let Some(record) = records.pop() {
        let symbols =
            alfars_lab::execution::t2_weights::resolve_symbols(&lab, record.instruments()).ok();
        Ok(PyFactor {
            inner: record,
            symbols,
        })
    } else {
        let reason = outcome
            .failures
            .first()
            .map(|f| format!("[{}] {}", f.stage, f.message))
            .unwrap_or_else(|| "factor evaluation produced no output".to_string());
        Err(PyRuntimeError::new_err(reason))
    }
}

/// Return `true` when `err` is a Lab-level configuration, precondition, or causality
/// failure that applies to the entire `eval_many` call rather than a single candidate's
/// expression, so it must be raised immediately even when `strict == false` (`AF-138`).
fn is_lab_precondition_error(err: &LabError) -> bool {
    match err {
        LabError::Lookahead { .. }
        | LabError::Universe { .. }
        | LabError::GateBlocked { .. }
        | LabError::RecoveryRequired { .. }
        | LabError::ResourceLimit { .. } => true,
        LabError::Internal(msg) => {
            msg.contains("set_cutoff")
                || msg.contains("research cutoff")
                || msg.contains("research epoch")
                || msg.contains("set_data_range")
                || msg.contains("data_range")
                || msg.contains("N-16")
                || msg.contains("configured data environment")
                || msg.contains("Lab is closed")
                || msg.contains("factor matrix market must be")
                || msg.contains("factor matrix frequency")
                || msg.contains("duplicate candidate key")
                || msg.contains("candidate key must be non-empty")
                || msg.contains("has an empty name")
                || msg.contains("mask expression")
                || msg.contains("window start > end")
        }
        _ => false,
    }
}

fn map_factor_matrix_err(err: LabError) -> PyErr {
    match err {
        LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
        other => lab_err(other),
    }
}

fn strict_eval_many_err(errs: &[(String, String)]) -> PyErr {
    let detail = errs
        .iter()
        .map(|(k, msg)| format!("{k:?}: {msg}"))
        .collect::<Vec<_>>()
        .join("; ");
    PyValueError::new_err(format!(
        "eval_many(strict=True) failed for {} expression(s): {detail}",
        errs.len()
    ))
}

/// Shared internal helper: evaluate many Expr DSL expressions in field-subset chunks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_factors_inner(
    py: Python<'_>,
    inner_arc: Arc<Mutex<alfars_lab::AlfarsLab>>,
    items: Vec<(String, String)>,
    direction: &str,
    universe: Option<String>,
    mask: Option<String>,
    market: &str,
    on_result: Option<Py<PyAny>>,
    batch_size: Option<usize>,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
    cache_dir: Option<PathBuf>,
    strict: bool,
) -> PyResult<Py<PyAny>> {
    if items.is_empty() {
        drop(checked_lab(&inner_arc)?);
        let out = PyDict::new(py);
        if on_result.is_none() {
            out.set_item("factors", PyDict::new(py))?;
        }
        out.set_item("failures", PyDict::new(py))?;
        out.set_item("succeeded", 0usize)?;
        out.set_item("failed", 0usize)?;
        out.set_item("batches", 0usize)?;
        return Ok(out.into_any().unbind());
    }
    for (_, expr) in &items {
        alfars_lab::factors::matrix::reject_label_only_ops(expr).map_err(lab_err)?;
    }
    let (eff_bytes, eff_threads, est_dims) = {
        let lab = checked_lab(&inner_arc)?;
        (
            max_bytes
                .or_else(|| lab.budget_max_bytes())
                .unwrap_or(8_589_934_592),
            max_threads.or_else(|| lab.budget_max_threads()),
            lab.estimated_panel_dims(),
        )
    };
    let candidates: Vec<alfars_lab::factors::matrix::FactorMatrixCandidate> = items
        .into_iter()
        .map(
            |(key, expression)| alfars_lab::factors::matrix::FactorMatrixCandidate {
                name: key.clone(),
                key,
                aliases: Vec::new(),
                expression,
                direction: direction.to_string(),
                class: None,
                factor_id: None,
            },
        )
        .collect();
    let est_cells = (est_dims.0 as u64).saturating_mul(est_dims.1 as u64);
    let max_union_fields = if est_cells > 0 {
        let bytes_per_field = est_cells.saturating_mul(24).max(1);
        let affordable = ((eff_bytes / 4) / bytes_per_field) as usize;
        affordable.clamp(5, 64)
    } else if eff_bytes >= 8_589_934_592 {
        5
    } else {
        3
    };
    let default_chunk = if est_cells > 0 && est_cells <= 1_500_000 {
        128
    } else {
        8
    };
    let chunk_size = batch_size.unwrap_or(default_chunk).clamp(1, 256);
    let chunks =
        alfars_lab::factors::matrix::plan_field_chunks(&candidates, max_union_fields, chunk_size);
    let n_batches = chunks.len();
    let factors_dict = if on_result.is_none() {
        Some(PyDict::new(py))
    } else {
        None
    };
    let failures_dict = PyDict::new(py);
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut retained_in_python_bytes: u64 = 0;

    for chunk in chunks {
        let inner = Arc::clone(&inner_arc);
        let u_ref = universe.as_deref();
        let m_ref = mask.as_deref();
        let c_ref = cache_dir.as_deref();
        type FactorChunkPair = (
            Vec<(String, alfars_lab::FactorValueRecord)>,
            Vec<(String, String)>,
        );
        let chunk_outcome: Result<FactorChunkPair, LabError> =
            py.detach(|| -> PyResult<Result<FactorChunkPair, LabError>> {
                let mut lab = checked_lab(&inner)?;
                let request = alfars_lab::factors::matrix::FactorMatrixRequest {
                    universe: u_ref,
                    mask: m_ref,
                    frequency: alfars_core::time::Frequency::D1,
                    market,
                    candidates: &chunk,
                    max_task_allocation_bytes: eff_bytes,
                    max_threads: eff_threads,
                    cache_dir: c_ref,
                    caller_retained_bytes: retained_in_python_bytes,
                };
                let mut produced = Vec::with_capacity(chunk.len());
                match alfars_lab::factors::matrix::run_factor_matrix(
                    &mut lab,
                    &request,
                    &mut |value| {
                        produced.push((value.meta.key, value.record));
                        Ok(())
                    },
                ) {
                    Ok(outcome) => {
                        let errs = outcome
                            .failures
                            .into_iter()
                            .map(|f| (f.key, format!("[{}] {}", f.stage, f.message)))
                            .collect();
                        Ok(Ok((produced, errs)))
                    }
                    Err(err) => Ok(Err(err)),
                }
            })?;

        let (produced, errs) = match chunk_outcome {
            Ok(pair) => pair,
            Err(err) if is_lab_precondition_error(&err) => {
                return Err(map_factor_matrix_err(err));
            }
            Err(batch_err) if chunk.len() > 1 => {
                let mut single_ok = Vec::new();
                let mut single_err = Vec::new();
                let mut single_ok_bytes: u64 = 0;
                for cand in chunk {
                    let single = [cand];
                    let res = {
                        let mut lab = checked_lab(&inner_arc)?;
                        let request = alfars_lab::factors::matrix::FactorMatrixRequest {
                            universe: universe.as_deref(),
                            mask: mask.as_deref(),
                            frequency: alfars_core::time::Frequency::D1,
                            market,
                            candidates: &single,
                            max_task_allocation_bytes: eff_bytes,
                            max_threads: eff_threads,
                            cache_dir: cache_dir.as_deref(),
                            caller_retained_bytes: retained_in_python_bytes
                                .saturating_add(single_ok_bytes),
                        };
                        let mut out = Vec::with_capacity(1);
                        match alfars_lab::factors::matrix::run_factor_matrix(
                            &mut lab,
                            &request,
                            &mut |value| {
                                out.push((value.meta.key, value.record));
                                Ok(())
                            },
                        ) {
                            Ok(outcome) => {
                                let resolved: Vec<(
                                    String,
                                    alfars_lab::FactorValueRecord,
                                    Option<Vec<String>>,
                                )> = out
                                    .into_iter()
                                    .map(|(k, rec)| {
                                        let syms =
                                            alfars_lab::execution::t2_weights::resolve_symbols(
                                                &lab,
                                                rec.instruments(),
                                            )
                                            .ok();
                                        (k, rec, syms)
                                    })
                                    .collect();
                                Ok((resolved, outcome.failures))
                            }
                            Err(e) => Err(e),
                        }
                    };
                    match res {
                        Ok((mut out, fails)) => {
                            if strict && !fails.is_empty() {
                                let mapped: Vec<(String, String)> = fails
                                    .into_iter()
                                    .map(|f| (f.key, format!("[{}] {}", f.stage, f.message)))
                                    .collect();
                                return Err(strict_eval_many_err(&mapped));
                            }
                            if let Some(cb) = &on_result {
                                for (key, record, syms) in out.drain(..) {
                                    succeeded += 1;
                                    let py_fac = Py::new(
                                        py,
                                        PyFactor {
                                            inner: record,
                                            symbols: syms,
                                        },
                                    )?;
                                    cb.call1(py, (key, py_fac, py.None()))?;
                                }
                            } else {
                                for (_, rec, _) in &out {
                                    single_ok_bytes =
                                        single_ok_bytes.saturating_add(rec.estimated_heap_bytes());
                                }
                                single_ok.extend(out.into_iter().map(|(k, r, _)| (k, r)));
                            }
                            for f in fails {
                                single_err.push((f.key, format!("[{}] {}", f.stage, f.message)));
                            }
                        }
                        Err(e) if is_lab_precondition_error(&e) => {
                            return Err(map_factor_matrix_err(e));
                        }
                        Err(e) => {
                            let key = single.first().map(|c| c.key.clone()).unwrap_or_default();
                            let pair = (key, format!("{e:?}"));
                            if strict {
                                return Err(strict_eval_many_err(&[pair]));
                            }
                            single_err.push(pair);
                        }
                    }
                }
                let _ = batch_err;
                (single_ok, single_err)
            }
            Err(e) => {
                let errs: Vec<(String, String)> = chunk
                    .into_iter()
                    .map(|c| (c.key, format!("{e:?}")))
                    .collect();
                if strict {
                    return Err(strict_eval_many_err(&errs));
                }
                (Vec::new(), errs)
            }
        };

        if strict && !errs.is_empty() {
            return Err(strict_eval_many_err(&errs));
        }

        let resolved_symbols_list: Vec<Option<Vec<String>>> =
            if let Some(first_prod) = produced.first() {
                let lab = checked_lab(&inner_arc)?;
                let first_insts = first_prod.1.instruments();
                let shared_syms =
                    alfars_lab::execution::t2_weights::resolve_symbols(&lab, first_insts).ok();
                produced
                    .iter()
                    .map(|(_, record)| {
                        if record.instruments() == first_insts {
                            shared_syms.clone()
                        } else {
                            alfars_lab::execution::t2_weights::resolve_symbols(
                                &lab,
                                record.instruments(),
                            )
                            .ok()
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
        for ((key, record), syms) in produced.into_iter().zip(resolved_symbols_list) {
            succeeded += 1;
            let rec_bytes = record.estimated_heap_bytes();
            let py_fac = Py::new(
                py,
                PyFactor {
                    inner: record,
                    symbols: syms,
                },
            )?;
            if let Some(cb) = &on_result {
                cb.call1(py, (key, py_fac, py.None()))?;
            } else if let Some(ref dict) = factors_dict {
                retained_in_python_bytes = retained_in_python_bytes.saturating_add(rec_bytes);
                dict.set_item(key, py_fac)?;
            }
        }
        for (key, err_msg) in errs {
            failed += 1;
            failures_dict.set_item(&key, &err_msg)?;
            if let Some(cb) = &on_result {
                cb.call1(py, (key, py.None(), err_msg))?;
            }
        }
    }

    let out = PyDict::new(py);
    if let Some(dict) = factors_dict {
        out.set_item("factors", dict)?;
    }
    out.set_item("failures", failures_dict)?;
    out.set_item("succeeded", succeeded)?;
    out.set_item("failed", failed)?;
    out.set_item("batches", n_batches)?;
    Ok(out.into_any().unbind())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_from_matrix_raw(
    lab_ref: &PyLab,
    date_strs: Vec<String>,
    codes: Vec<String>,
    values: Vec<f64>,
    n_dates: usize,
    n_codes: usize,
    name: &str,
    direction: &str,
    already_lagged: bool,
    market: &str,
) -> PyResult<PyFactor> {
    if date_strs.len() != n_dates || codes.len() != n_codes || values.len() != n_dates * n_codes {
        return Err(PyValueError::new_err(format!(
            "values shape ({n_dates}, {n_codes}) does not match dates({}) x codes({})",
            date_strs.len(),
            codes.len()
        )));
    }
    let raw_dates: Vec<alfars_core::time::TradingDate> = date_strs
        .iter()
        .map(|d| {
            alfars_lab::data::parse_date(d)
                .map(|date| alfars_core::time::TradingDate::from_days(u64::from(date.days())))
                .map_err(|e| PyValueError::new_err(format!("invalid date {d:?}: {e:?}")))
        })
        .collect::<PyResult<_>>()?;
    let raw_instruments: Vec<alfars_core::ids::InstrumentId> = codes
        .iter()
        .map(|c| alfars_data::storage::sources::stable_instrument_id(c))
        .collect();

    let mut row_order: Vec<usize> = (0..n_dates).collect();
    row_order.sort_by_key(|&r| raw_dates.get(r).copied());
    for w in row_order.windows(2) {
        if let [a, b] = w
            && raw_dates.get(*a) == raw_dates.get(*b)
        {
            return Err(PyValueError::new_err("from_matrix dates must be unique"));
        }
    }
    let mut col_order: Vec<usize> = (0..n_codes).collect();
    col_order.sort_by_key(|&c| raw_instruments.get(c).copied());
    for w in col_order.windows(2) {
        if let [a, b] = w
            && raw_instruments.get(*a) == raw_instruments.get(*b)
        {
            return Err(PyValueError::new_err("from_matrix codes must be unique"));
        }
    }
    let trading_dates: Vec<alfars_core::time::TradingDate> = row_order
        .iter()
        .filter_map(|&r| raw_dates.get(r).copied())
        .collect();
    let instruments: Vec<alfars_core::ids::InstrumentId> = col_order
        .iter()
        .filter_map(|&c| raw_instruments.get(c).copied())
        .collect();
    let sorted_codes: Vec<String> = col_order
        .iter()
        .filter_map(|&c| codes.get(c).cloned())
        .collect();
    let mut flat = Vec::with_capacity(n_dates * n_codes);
    for &r in &row_order {
        let row_off = r * n_codes;
        for &c in &col_order {
            flat.push(values.get(row_off + c).copied().unwrap_or(f64::NAN));
        }
    }

    let lab = checked_lab(&lab_ref.inner)?;
    let as_of = if let Some(cut_as_of) = lab.research_as_of().map_err(lab_err)? {
        let cutoff_td = cut_as_of
            .trading_date_in(alfars_core::time::MarketTz::Utc)
            .map_err(|e| PyValueError::new_err(format!("research cutoff out of range: {e}")))?;
        if let Some(last) = trading_dates.last()
            && *last > cutoff_td
        {
            return Err(lab_err(LabError::Lookahead {
                detail: format!(
                    "from_matrix max date {} exceeds Lab research cutoff",
                    crate::conversions::fmt_trading_day(last)
                ),
            }));
        }
        cut_as_of
    } else {
        let last_day = trading_dates
            .last()
            .map_or(0u64, |d| d.days().saturating_add(1));
        Timestamp::from_micros(last_day.saturating_mul(86_400_000_000))
    };
    let calendar =
        lab.bound_calendar_lineage()
            .unwrap_or_else(|| alfars_data::PanelCalendarLineage {
                source: "custom".to_string(),
                market: market.to_string(),
                kind: alfars_core::time::CalendarKind::Trading,
                version: alfars_core::time::CalendarVersion::Official,
                published_at: as_of,
                rule_schema: "custom-matrix-v1".to_string(),
                content_fingerprint: "custom".to_string(),
            });
    let record = alfars_lab::FactorValueRecord::from_custom_matrix(
        trading_dates,
        instruments,
        &flat,
        name.to_string(),
        direction.to_string(),
        market.to_string(),
        !already_lagged,
        as_of,
        &calendar,
    )
    .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(PyFactor {
        inner: record,
        symbols: Some(sorted_codes),
    })
}
