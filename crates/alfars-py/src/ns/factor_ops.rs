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
use crate::lab::{DetachedLabError, PyLab, checked_lab, checked_lab_detached};

pub(crate) struct EvalFactorArgs<'a> {
    pub(crate) lab_ref: &'a PyLab,
    pub(crate) expression: String,
    pub(crate) direction: &'a str,
    pub(crate) universe: Option<String>,
    pub(crate) mask: Option<String>,
    pub(crate) market: &'a str,
    pub(crate) max_bytes: Option<u64>,
    pub(crate) max_threads: Option<usize>,
    pub(crate) cache_dir: Option<PathBuf>,
}

/// Shared internal helper: evaluate a single Expr DSL expression into a lagged `PyFactor`.
pub(crate) fn eval_factor_inner(args: EvalFactorArgs<'_>) -> PyResult<PyFactor> {
    let EvalFactorArgs {
        lab_ref,
        expression,
        direction,
        universe,
        mask,
        market,
        max_bytes,
        max_threads,
        cache_dir,
    } = args;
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

type ChunkedEvalRecord = (String, alfars_lab::FactorValueRecord, Option<Vec<String>>);
type ChunkedEvalBatch = (alfars_lab::ChunkedFactorEvalOutcome, Vec<ChunkedEvalRecord>);

fn map_factor_matrix_err(err: LabError) -> PyErr {
    match err {
        LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
        other => lab_err(other),
    }
}

pub(crate) struct EvalFactorsArgs<'a> {
    pub(crate) inner_arc: Arc<Mutex<alfars_lab::AlfarsLab>>,
    pub(crate) items: Vec<(String, String)>,
    pub(crate) direction: &'a str,
    pub(crate) universe: Option<String>,
    pub(crate) mask: Option<String>,
    pub(crate) market: &'a str,
    pub(crate) on_result: Option<Py<PyAny>>,
    pub(crate) batch_size: Option<usize>,
    pub(crate) max_bytes: Option<u64>,
    pub(crate) max_threads: Option<usize>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) strict: bool,
}

fn emit_stream_batch(
    py: Python<'_>,
    cb: &Py<PyAny>,
    failures_dict: &Bound<'_, PyDict>,
    batch: ChunkedEvalBatch,
    succeeded: &mut usize,
    failed: &mut usize,
) -> PyResult<()> {
    let (chunk_out, produced) = batch;
    for (key, record, syms) in produced {
        *succeeded += 1;
        let py_fac = Py::new(
            py,
            PyFactor {
                inner: record,
                symbols: syms,
            },
        )?;
        cb.call1(py, (key, py_fac, py.None()))?;
    }
    for (key, err_msg) in chunk_out.failures {
        *failed += 1;
        failures_dict.set_item(&key, &err_msg)?;
        cb.call1(py, (key, py.None(), err_msg))?;
    }
    Ok(())
}

/// Shared internal helper: evaluate many Expr DSL expressions in field-subset chunks,
/// delegating budget-aware chunk planning & fault-isolation retry to
/// `AlfarsLab::eval_factors_chunked`.
pub(crate) fn eval_factors_inner(py: Python<'_>, args: EvalFactorsArgs<'_>) -> PyResult<Py<PyAny>> {
    let EvalFactorsArgs {
        inner_arc,
        items,
        direction,
        universe,
        mask,
        market,
        on_result,
        batch_size,
        max_bytes,
        max_threads,
        cache_dir,
        strict,
    } = args;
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
    let (eff_bytes, eff_threads) = {
        let lab = checked_lab(&inner_arc)?;
        (
            max_bytes
                .or_else(|| lab.budget_max_bytes())
                .unwrap_or(8_589_934_592),
            max_threads.or_else(|| lab.budget_max_threads()),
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

    if let Some(cb) = on_result {
        // Streaming callback path: evaluate one budgeted chunk per lock acquisition so
        // `cb` may safely re-enter `lab` (e.g. `lab.backtest_quantiles`) without deadlocking.
        let chunks = {
            let lab = checked_lab(&inner_arc)?;
            lab.plan_budgeted_factor_chunks(&candidates, eff_bytes, batch_size)
        };
        let n_batches = chunks.len();
        let failures_dict = PyDict::new(py);
        let mut succeeded = 0usize;
        let mut failed = 0usize;

        for chunk in chunks {
            let chunk_opts = alfars_lab::ChunkedFactorEvalOptions {
                universe: universe.as_deref(),
                mask: mask.as_deref(),
                market,
                frequency: alfars_core::time::Frequency::D1,
                max_bytes: eff_bytes,
                max_threads: eff_threads,
                cache_dir: cache_dir.as_deref(),
                batch_size: Some(chunk.len()),
                strict,
            };
            let inner = Arc::clone(&inner_arc);
            let chunk_res: Result<ChunkedEvalBatch, DetachedLabError> = py.detach(|| {
                let mut lab = checked_lab_detached(&inner)?;
                let mut records = Vec::with_capacity(chunk.len());
                let out = lab
                    .eval_factors_chunked(&chunk, &chunk_opts, &mut |key, record, syms| {
                        let bytes = record.estimated_heap_bytes();
                        records.push((key, record, syms));
                        Ok(bytes)
                    })
                    .map_err(DetachedLabError::Lab)?;
                Ok((out, records))
            });
            match chunk_res {
                Ok(batch) => {
                    emit_stream_batch(py, &cb, &failures_dict, batch, &mut succeeded, &mut failed)?;
                }
                Err(DetachedLabError::Lab(LabError::ResourceLimit { .. })) if chunk.len() > 1 => {
                    // Multi-candidate streaming chunk exceeded `max_bytes` while buffering the
                    // whole chunk in RAM; stream candidates one-by-one so each `PyFactor` is
                    // released to `cb` before loading the next. If a single candidate still
                    // exceeds `max_bytes`, propagate `MemoryError`.
                    for cand in chunk {
                        let single = [cand];
                        let single_opts = alfars_lab::ChunkedFactorEvalOptions {
                            universe: universe.as_deref(),
                            mask: mask.as_deref(),
                            market,
                            frequency: alfars_core::time::Frequency::D1,
                            max_bytes: eff_bytes,
                            max_threads: eff_threads,
                            cache_dir: cache_dir.as_deref(),
                            batch_size: Some(1),
                            strict,
                        };
                        let inner_one = Arc::clone(&inner_arc);
                        let batch: ChunkedEvalBatch = py
                            .detach(|| {
                                let mut lab = checked_lab_detached(&inner_one)?;
                                let mut records = Vec::with_capacity(1);
                                let out = lab
                                    .eval_factors_chunked(
                                        &single,
                                        &single_opts,
                                        &mut |key, record, syms| {
                                            let bytes = record.estimated_heap_bytes();
                                            records.push((key, record, syms));
                                            Ok(bytes)
                                        },
                                    )
                                    .map_err(DetachedLabError::Lab)?;
                                Ok((out, records))
                            })
                            .map_err(|err: DetachedLabError| {
                                err.into_py_err(map_factor_matrix_err)
                            })?;
                        emit_stream_batch(
                            py,
                            &cb,
                            &failures_dict,
                            batch,
                            &mut succeeded,
                            &mut failed,
                        )?;
                    }
                }
                Err(err) => return Err(err.into_py_err(map_factor_matrix_err)),
            }
        }

        let out = PyDict::new(py);
        out.set_item("failures", failures_dict)?;
        out.set_item("succeeded", succeeded)?;
        out.set_item("failed", failed)?;
        out.set_item("batches", n_batches)?;
        return Ok(out.into_any().unbind());
    }

    let opts = alfars_lab::ChunkedFactorEvalOptions {
        universe: universe.as_deref(),
        mask: mask.as_deref(),
        market,
        frequency: alfars_core::time::Frequency::D1,
        max_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: cache_dir.as_deref(),
        batch_size,
        strict,
    };
    let (outcome, produced): ChunkedEvalBatch = py
        .detach(|| {
            let mut lab = checked_lab_detached(&inner_arc)?;
            let mut records = Vec::with_capacity(candidates.len());
            let out = lab
                .eval_factors_chunked(&candidates, &opts, &mut |key, record, syms| {
                    let bytes = record.estimated_heap_bytes();
                    records.push((key, record, syms));
                    Ok(bytes)
                })
                .map_err(DetachedLabError::Lab)?;
            Ok((out, records))
        })
        .map_err(|err: DetachedLabError| err.into_py_err(map_factor_matrix_err))?;

    let factors_dict = PyDict::new(py);
    for (key, record, syms) in produced {
        let py_fac = Py::new(
            py,
            PyFactor {
                inner: record,
                symbols: syms,
            },
        )?;
        factors_dict.set_item(key, py_fac)?;
    }
    let failures_dict = PyDict::new(py);
    let failed = outcome.failures.len();
    for (key, err_msg) in outcome.failures {
        failures_dict.set_item(key, err_msg)?;
    }

    let out = PyDict::new(py);
    out.set_item("factors", factors_dict)?;
    out.set_item("failures", failures_dict)?;
    out.set_item("succeeded", outcome.succeeded)?;
    out.set_item("failed", failed)?;
    out.set_item("batches", outcome.n_batches)?;
    Ok(out.into_any().unbind())
}

pub(crate) struct FactorFromMatrixArgs<'a> {
    pub(crate) lab_ref: &'a PyLab,
    pub(crate) date_strs: Vec<String>,
    pub(crate) codes: Vec<String>,
    pub(crate) values: Vec<f64>,
    pub(crate) n_dates: usize,
    pub(crate) n_codes: usize,
    pub(crate) name: &'a str,
    pub(crate) direction: &'a str,
    pub(crate) already_lagged: bool,
    pub(crate) market: &'a str,
}

pub(crate) fn factor_from_matrix_raw(args: FactorFromMatrixArgs<'_>) -> PyResult<PyFactor> {
    let FactorFromMatrixArgs {
        lab_ref,
        date_strs,
        codes,
        values,
        n_dates,
        n_codes,
        name,
        direction,
        already_lagged,
        market,
    } = args;
    let cells = n_dates
        .checked_mul(n_codes)
        .ok_or_else(|| PyMemoryError::new_err("from_matrix dimensions overflow address space"))?;
    if date_strs.len() != n_dates || codes.len() != n_codes || values.len() != cells {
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
    let mut flat = Vec::new();
    flat.try_reserve_exact(cells).map_err(|_| {
        PyMemoryError::new_err(format!(
            "from_matrix failed to allocate {cells} cells ({n_dates} x {n_codes})"
        ))
    })?;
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
