//! Budget-aware factor chunk planning and single-candidate fault-isolation retry
//! orchestration (`ADR-020` Stage 2, Cluster #3).

use std::path::Path;

use alfars_core::time::Frequency;
use alfars_strat::StratError;

use super::eval::run_factor_matrix;
use super::raw::plan_field_chunks;
use super::types::{FactorMatrixCandidate, FactorMatrixRequest, reject_label_only_ops};
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::session::{AlfarsLab, resolve_symbols};

/// Configuration for [`AlfarsLab::eval_factors_chunked`].
pub struct ChunkedFactorEvalOptions<'a> {
    pub universe: Option<&'a str>,
    pub mask: Option<&'a str>,
    pub market: &'a str,
    pub frequency: Frequency,
    pub max_bytes: u64,
    pub max_threads: Option<usize>,
    pub cache_dir: Option<&'a Path>,
    pub batch_size: Option<usize>,
    pub strict: bool,
}

/// Summary counters and per-candidate failures returned by [`AlfarsLab::eval_factors_chunked`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkedFactorEvalOutcome {
    pub n_batches: usize,
    pub succeeded: usize,
    pub failures: Vec<(String, String)>,
}

/// Return `true` when `err` is a Lab-level configuration, precondition, or causality
/// failure that applies to the entire batch rather than a single candidate's expression,
/// so it must propagate immediately even when `strict == false` (`AF-138`).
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

fn strict_eval_many_err(errs: &[(String, String)]) -> LabError {
    let detail = errs
        .iter()
        .map(|(k, msg)| format!("{k:?}: {msg}"))
        .collect::<Vec<_>>()
        .join("; ");
    LabError::Strat(StratError::InvalidRequest {
        detail: format!(
            "eval_many(strict=True) failed for {} expression(s): {detail}",
            errs.len()
        ),
    })
}

fn resolve_chunk_symbols(
    lab: &AlfarsLab,
    produced: &[(String, FactorValueRecord)],
) -> Vec<Option<Vec<String>>> {
    let Some(first_prod) = produced.first() else {
        return Vec::new();
    };
    let first_insts = first_prod.1.instruments();
    let shared_syms = resolve_symbols(lab, first_insts).ok();
    produced
        .iter()
        .map(|(_, record)| {
            if record.instruments() == first_insts {
                shared_syms.clone()
            } else {
                resolve_symbols(lab, record.instruments()).ok()
            }
        })
        .collect()
}

impl AlfarsLab {
    /// Plan memory-budgeted field chunks for `candidates` given `max_bytes` and optional
    /// `batch_size`, using `self.estimated_panel_dims()` (`AF-138`).
    pub fn plan_budgeted_factor_chunks(
        &self,
        candidates: &[FactorMatrixCandidate],
        max_bytes: u64,
        batch_size: Option<usize>,
    ) -> Vec<Vec<FactorMatrixCandidate>> {
        let est_dims = self.estimated_panel_dims();
        let est_cells = (est_dims.0 as u64).saturating_mul(est_dims.1 as u64);
        let max_union_fields = if est_cells > 0 {
            let bytes_per_field = est_cells.saturating_mul(24).max(1);
            let affordable = ((max_bytes / 4) / bytes_per_field) as usize;
            affordable.clamp(5, 64)
        } else if max_bytes >= 8_589_934_592 {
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
        plan_field_chunks(candidates, max_union_fields, chunk_size)
    }

    /// Plan memory-budgeted field chunks and evaluate `candidates`, streaming each produced
    /// `(key, FactorValueRecord, resolved_symbols)` into `on_record`. On non-precondition
    /// multi-candidate batch failure, automatically isolates faults by retrying candidates
    /// individually while tracking cumulative retained bytes reported by `on_record`.
    pub fn eval_factors_chunked(
        &mut self,
        candidates: &[FactorMatrixCandidate],
        opts: &ChunkedFactorEvalOptions<'_>,
        on_record: &mut dyn FnMut(
            String,
            FactorValueRecord,
            Option<Vec<String>>,
        ) -> Result<u64, LabError>,
    ) -> Result<ChunkedFactorEvalOutcome, LabError> {
        self.ensure_open()?;
        if candidates.is_empty() {
            return Ok(ChunkedFactorEvalOutcome {
                n_batches: 0,
                succeeded: 0,
                failures: Vec::new(),
            });
        }
        for cand in candidates {
            reject_label_only_ops(&cand.expression)?;
        }

        let chunks = self.plan_budgeted_factor_chunks(candidates, opts.max_bytes, opts.batch_size);
        let n_batches = chunks.len();
        let mut succeeded = 0usize;
        let mut failures: Vec<(String, String)> = Vec::new();
        let mut caller_retained_bytes: u64 = 0;

        for chunk in chunks {
            let request = FactorMatrixRequest {
                universe: opts.universe,
                mask: opts.mask,
                frequency: opts.frequency,
                market: opts.market,
                candidates: &chunk,
                max_task_allocation_bytes: opts.max_bytes,
                max_threads: opts.max_threads,
                cache_dir: opts.cache_dir,
                caller_retained_bytes,
            };
            let mut produced: Vec<(String, FactorValueRecord)> = Vec::with_capacity(chunk.len());
            let chunk_res = run_factor_matrix(self, &request, &mut |value| {
                produced.push((value.meta.key, value.record));
                Ok(())
            });

            type ChunkEvalPair = (Vec<(String, FactorValueRecord)>, Vec<(String, String)>);
            let (chunk_produced, chunk_errs): ChunkEvalPair = match chunk_res {
                Ok(outcome) => {
                    let errs = outcome
                        .failures
                        .into_iter()
                        .map(|f| (f.key, format!("[{}] {}", f.stage, f.message)))
                        .collect();
                    (produced, errs)
                }
                Err(err) if is_lab_precondition_error(&err) => {
                    return Err(err);
                }
                Err(_) if chunk.len() > 1 => {
                    let mut single_ok: Vec<(String, FactorValueRecord)> = Vec::new();
                    let mut single_err: Vec<(String, String)> = Vec::new();
                    let mut single_ok_bytes: u64 = 0;
                    for cand in chunk {
                        let single = [cand];
                        let single_req = FactorMatrixRequest {
                            universe: opts.universe,
                            mask: opts.mask,
                            frequency: opts.frequency,
                            market: opts.market,
                            candidates: &single,
                            max_task_allocation_bytes: opts.max_bytes,
                            max_threads: opts.max_threads,
                            cache_dir: opts.cache_dir,
                            caller_retained_bytes: caller_retained_bytes
                                .saturating_add(single_ok_bytes),
                        };
                        let mut out: Vec<(String, FactorValueRecord)> = Vec::with_capacity(1);
                        match run_factor_matrix(self, &single_req, &mut |value| {
                            out.push((value.meta.key, value.record));
                            Ok(())
                        }) {
                            Ok(outcome) => {
                                if opts.strict && !outcome.failures.is_empty() {
                                    let mapped: Vec<(String, String)> = outcome
                                        .failures
                                        .into_iter()
                                        .map(|f| (f.key, format!("[{}] {}", f.stage, f.message)))
                                        .collect();
                                    return Err(strict_eval_many_err(&mapped));
                                }
                                for (_, rec) in &out {
                                    single_ok_bytes =
                                        single_ok_bytes.saturating_add(rec.estimated_heap_bytes());
                                }
                                single_ok.extend(out);
                                for f in outcome.failures {
                                    single_err
                                        .push((f.key, format!("[{}] {}", f.stage, f.message)));
                                }
                            }
                            Err(e) if is_lab_precondition_error(&e) => {
                                return Err(e);
                            }
                            Err(e) => {
                                let key = single.first().map(|c| c.key.clone()).unwrap_or_default();
                                let pair = (key, format!("{e:?}"));
                                if opts.strict {
                                    return Err(strict_eval_many_err(&[pair]));
                                }
                                single_err.push(pair);
                            }
                        }
                    }
                    (single_ok, single_err)
                }
                Err(e) => {
                    let errs: Vec<(String, String)> = chunk
                        .into_iter()
                        .map(|c| (c.key, format!("{e:?}")))
                        .collect();
                    if opts.strict {
                        return Err(strict_eval_many_err(&errs));
                    }
                    (Vec::new(), errs)
                }
            };

            if opts.strict && !chunk_errs.is_empty() {
                return Err(strict_eval_many_err(&chunk_errs));
            }

            let resolved_syms = resolve_chunk_symbols(self, &chunk_produced);
            for ((key, record), syms) in chunk_produced.into_iter().zip(resolved_syms) {
                let retained_delta = on_record(key, record, syms)?;
                succeeded += 1;
                caller_retained_bytes = caller_retained_bytes.saturating_add(retained_delta);
            }
            failures.extend(chunk_errs);
        }

        Ok(ChunkedFactorEvalOutcome {
            n_batches,
            succeeded,
            failures,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precondition_error_classification_separates_lab_vs_candidate_faults() {
        assert!(is_lab_precondition_error(&LabError::Lookahead {
            detail: "beyond cutoff".into(),
        }));
        assert!(is_lab_precondition_error(&LabError::ResourceLimit {
            detail: "budget exceeded".into(),
        }));
        assert!(is_lab_precondition_error(&LabError::Internal(
            "call set_cutoff first".into(),
        )));
        assert!(is_lab_precondition_error(&LabError::Internal(
            "duplicate candidate key 'f1'".into(),
        )));
        assert!(!is_lab_precondition_error(&LabError::Internal(
            "unknown operator 'foo_bar'".into(),
        )));
    }
}
