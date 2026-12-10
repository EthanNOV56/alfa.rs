//! Direct in-memory ephemeral panel evaluation & parent projection (L3).
//!
//! Evaluates cascading `UniverseSpec` chains and factor expressions over an
//! in-memory `Panel` built via `alfars_data::panel::dense::build_ephemeral_panel`
//! and projects the outputs straight onto parent rows — eliminating temporary
//! Parquet files, TOML configs, `Pool` staging, and full-market matrix transfers
//! across PyO3.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_data::panel::dense::{EphemeralChannel, build_ephemeral_panel};
use alfars_data::raw_escape_hatch_physical_field;
use alfars_expr::eval::{EvalEngine, ExprInput, PreparedEvalRequest};
use alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_program};
use rayon::prelude::*;

use crate::error::LabError;

/// Declarative universe node for ephemeral evaluation.
#[derive(Debug, Clone)]
pub struct EphemeralUniverseSpec {
    pub name: String,
    pub expr: String,
    pub parent: Option<String>,
}

/// Parent-row projected outputs from ephemeral evaluation.
pub struct EphemeralEvalResult {
    /// `(universe_name, parent_len values)` with `1.0`/`0.0` for matched parent rows and `NaN` for unmatched.
    pub projected_universes: Vec<(String, Vec<f64>)>,
    /// `(alias, parent_len values)` projected onto parent rows (`NaN` for missing/unmatched).
    pub projected_fields: Vec<(String, Vec<f64>)>,
}

/// Build an ephemeral `Panel` in memory, evaluate requested cascading universes
/// and factor expressions via `EvalEngine`, and project directly onto parent rows.
#[allow(clippy::too_many_arguments)]
pub fn eval_and_project_ephemeral(
    dates_days: &[i32],
    symbols: &[String],
    row_date_idx: &[i32],
    row_sym_idx: &[i32],
    channels: &[EphemeralChannel<'_>],
    apply_cumulative_adj: bool,
    market: &str,
    universes: &[EphemeralUniverseSpec],
    requested_universes: &[String],
    fields: &[(String, String)],
    parent_date_idx: &[i32],
    parent_sym_idx: &[i32],
) -> Result<EphemeralEvalResult, LabError> {
    eval_and_project_ephemeral_with_calendar(
        dates_days,
        symbols,
        row_date_idx,
        row_sym_idx,
        channels,
        apply_cumulative_adj,
        market,
        universes,
        requested_universes,
        fields,
        parent_date_idx,
        parent_sym_idx,
        None,
    )
}

/// Same as [`eval_and_project_ephemeral`], attaching an optional full static
/// exchange trading calendar (`Arc<[i32]>` epoch days) for `cal_trading_days_between`
/// (AF-066).
#[allow(clippy::too_many_arguments)]
pub fn eval_and_project_ephemeral_with_calendar(
    dates_days: &[i32],
    symbols: &[String],
    row_date_idx: &[i32],
    row_sym_idx: &[i32],
    channels: &[EphemeralChannel<'_>],
    apply_cumulative_adj: bool,
    market: &str,
    universes: &[EphemeralUniverseSpec],
    requested_universes: &[String],
    fields: &[(String, String)],
    parent_date_idx: &[i32],
    parent_sym_idx: &[i32],
    calendar_days: Option<Arc<[i32]>>,
) -> Result<EphemeralEvalResult, LabError> {
    let h_parent = parent_date_idx.len();
    if parent_sym_idx.len() != h_parent {
        return Err(LabError::Internal(format!(
            "ephemeral parent index mismatch: dates {} vs syms {}",
            h_parent,
            parent_sym_idx.len()
        )));
    }
    if requested_universes.is_empty() && fields.is_empty() {
        return Ok(EphemeralEvalResult {
            projected_universes: Vec::new(),
            projected_fields: Vec::new(),
        });
    }

    let operators = OperatorRegistry::platform();

    // 1) Resolve deduplicated topological chain for requested universes
    let univ_by_name: HashMap<&str, &EphemeralUniverseSpec> =
        universes.iter().map(|u| (u.name.as_str(), u)).collect();

    struct ParsedUnivNode {
        name: String,
        expr: String,
        checked: CheckedExpr,
        parent_idx: Option<usize>,
    }

    let mut ordered_univs: Vec<ParsedUnivNode> = Vec::new();
    let mut visited_idx: HashMap<String, usize> = HashMap::new();
    let mut visiting: HashSet<String> = HashSet::new();

    fn resolve_univ(
        name: &str,
        univ_by_name: &HashMap<&str, &EphemeralUniverseSpec>,
        operators: &OperatorRegistry,
        ordered: &mut Vec<ParsedUnivNode>,
        visited_idx: &mut HashMap<String, usize>,
        visiting: &mut HashSet<String>,
    ) -> Result<usize, LabError> {
        if let Some(&idx) = visited_idx.get(name) {
            return Ok(idx);
        }
        if !visiting.insert(name.to_string()) {
            return Err(LabError::Universe {
                detail: format!("cyclic universe parent chain involving {name:?}"),
            });
        }
        let spec = univ_by_name.get(name).ok_or_else(|| LabError::Universe {
            detail: format!("unknown ephemeral universe {name:?}"),
        })?;
        let parent_idx = if let Some(ref p_name) = spec.parent {
            Some(resolve_univ(
                p_name.as_str(),
                univ_by_name,
                operators,
                ordered,
                visited_idx,
                visiting,
            )?)
        } else {
            None
        };
        let checked =
            parse_checked_program(&spec.expr, operators).map_err(|e| LabError::Universe {
                detail: format!("ephemeral universe {name:?} parse failed: {e:?}"),
            })?;
        visiting.remove(name);
        let idx = ordered.len();
        ordered.push(ParsedUnivNode {
            name: spec.name.clone(),
            expr: spec.expr.clone(),
            checked,
            parent_idx,
        });
        visited_idx.insert(name.to_string(), idx);
        Ok(idx)
    }

    let mut req_univ_indices: Vec<(String, usize)> = Vec::with_capacity(requested_universes.len());
    for req_name in requested_universes {
        let idx = resolve_univ(
            req_name.as_str(),
            &univ_by_name,
            &operators,
            &mut ordered_univs,
            &mut visited_idx,
            &mut visiting,
        )?;
        req_univ_indices.push((req_name.clone(), idx));
    }

    // 2) Parse requested field expressions
    let mut parsed_fields: Vec<(String, CheckedExpr)> = Vec::with_capacity(fields.len());
    for (alias, expr_src) in fields {
        let checked = parse_checked_program(expr_src, &operators).map_err(|e| {
            LabError::Internal(format!(
                "ephemeral field {alias:?} ({expr_src:?}) parse failed: {e:?}"
            ))
        })?;
        parsed_fields.push((alias.clone(), checked));
    }

    // Collect any `raw_*` escape-hatch fields referenced across all expressions
    let mut extra_raw_fields: Vec<String> = Vec::new();
    let mut seen_raw: HashSet<String> = HashSet::new();
    for node in &ordered_univs {
        for f in node.checked.referenced_fields() {
            let s = f.as_str();
            if raw_escape_hatch_physical_field(s).is_some() && seen_raw.insert(s.to_string()) {
                extra_raw_fields.push(s.to_string());
            }
        }
    }
    for (_, checked) in &parsed_fields {
        for f in checked.referenced_fields() {
            let s = f.as_str();
            if raw_escape_hatch_physical_field(s).is_some() && seen_raw.insert(s.to_string()) {
                extra_raw_fields.push(s.to_string());
            }
        }
    }

    // 3) Build in-memory Panel directly (zero Parquet, zero Pool!)
    let built = build_ephemeral_panel(
        dates_days,
        symbols,
        row_date_idx,
        row_sym_idx,
        channels,
        &extra_raw_fields,
        apply_cumulative_adj,
        market,
    )
    .map_err(|e| LabError::Internal(format!("ephemeral panel build failed: {e:?}")))?;

    let n_dates = built.panel.dates().len();
    let n_instr = built.panel.instruments().len();
    let total_cells = n_dates * n_instr;
    let orig_sym_to_col = &built.orig_sym_to_col;

    // 4) Precompute parent row -> panel cell index once
    let mut parent_cells: Vec<usize> = vec![usize::MAX; h_parent];
    for r in 0..h_parent {
        let pd = parent_date_idx[r];
        let ps = parent_sym_idx[r];
        if pd >= 0 && (pd as usize) < n_dates && ps >= 0 && (ps as usize) < orig_sym_to_col.len() {
            parent_cells[r] = (pd as usize) * n_instr + orig_sym_to_col[ps as usize];
        }
    }

    let shared: Arc<[ExprInput]> = Arc::from(vec![ExprInput::panel(built.panel)]);
    let engine = EvalEngine::new(&operators);

    // 5) Evaluate cascading universes with dense byte masks (zero BTreeSets)
    let mut node_bits: Vec<(Arc<Vec<u8>>, usize, String)> = Vec::with_capacity(ordered_univs.len());
    for node in &ordered_univs {
        let parent_dense = node.parent_idx.map(|p| node_bits[p].clone());
        let prepared = PreparedEvalRequest::new_shared_with_dense_mask(
            FactorId::unassigned(),
            node.checked.clone(),
            Arc::clone(&shared),
            market.to_string(),
            None,
            parent_dense.clone(),
            &operators,
        )
        .map_err(|e| LabError::Internal(format!("ephemeral universe prepare failed: {e:?}")))?
        .with_calendar_days(calendar_days.clone());
        let mask_vals = engine
            .evaluate_raw_matrix(&prepared)
            .map_err(|e| LabError::Internal(format!("ephemeral universe eval failed: {e:?}")))?;

        let mut cur_bits = vec![0u8; total_cells];
        if let Some((ref pb, _, _)) = parent_dense {
            if total_cells >= 131_072 {
                cur_bits
                    .par_chunks_mut(65_536)
                    .zip(pb.par_chunks(65_536))
                    .zip(mask_vals.par_chunks(65_536))
                    .for_each(|((dst, p), m)| {
                        for j in 0..dst.len() {
                            let v = m[j];
                            if p[j] != 0 && v.is_finite() && v != 0.0 {
                                dst[j] = 1;
                            }
                        }
                    });
            } else {
                for j in 0..total_cells {
                    let v = mask_vals[j];
                    if pb[j] != 0 && v.is_finite() && v != 0.0 {
                        cur_bits[j] = 1;
                    }
                }
            }
        } else if total_cells >= 131_072 {
            cur_bits
                .par_chunks_mut(65_536)
                .zip(mask_vals.par_chunks(65_536))
                .for_each(|(dst, m)| {
                    for j in 0..dst.len() {
                        let v = m[j];
                        if v.is_finite() && v != 0.0 {
                            dst[j] = 1;
                        }
                    }
                });
        } else {
            for j in 0..total_cells {
                let v = mask_vals[j];
                if v.is_finite() && v != 0.0 {
                    cur_bits[j] = 1;
                }
            }
        }
        let fp = format!("ephemeral:{}:{}", node.name, node.expr.len());
        node_bits.push((Arc::new(cur_bits), 0, fp));
    }

    // Project requested universes onto parent rows
    let projected_universes: Vec<(String, Vec<f64>)> = req_univ_indices
        .into_iter()
        .map(|(req_name, n_idx)| {
            let bits = &node_bits[n_idx].0;
            let mut out = vec![f64::NAN; h_parent];
            for r in 0..h_parent {
                let cell = parent_cells[r];
                if cell != usize::MAX {
                    out[r] = if bits[cell] != 0 { 1.0 } else { 0.0 };
                }
            }
            (req_name, out)
        })
        .collect();

    // 6) Evaluate all requested fields in parallel and project straight onto parent rows
    let projected_fields: Result<Vec<(String, Vec<f64>)>, LabError> = parsed_fields
        .into_par_iter()
        .map(|(alias, checked)| {
            let prepared = PreparedEvalRequest::new_shared(
                FactorId::unassigned(),
                checked,
                Arc::clone(&shared),
                market.to_string(),
                None,
                None,
                &operators,
            )
            .map_err(|e| {
                LabError::Internal(format!("ephemeral field {alias:?} prepare failed: {e:?}"))
            })?
            .with_calendar_days(calendar_days.clone());
            let mat = engine.evaluate_raw_matrix(&prepared).map_err(|e| {
                LabError::Internal(format!("ephemeral field {alias:?} eval failed: {e:?}"))
            })?;
            let mut out = vec![f64::NAN; h_parent];
            for r in 0..h_parent {
                let cell = parent_cells[r];
                if cell != usize::MAX {
                    out[r] = mat[cell];
                }
            }
            Ok((alias, out))
        })
        .collect();

    Ok(EphemeralEvalResult {
        projected_universes,
        projected_fields: projected_fields?,
    })
}
