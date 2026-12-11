//! Position-only controlled QP. Orchestration supplies desired and carried books.
use std::collections::BTreeMap;

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, NonnegativeConeT, SolverStatus, ZeroConeT,
};

use super::{ClarabelSolverDeclaration, FeasibilityError, NeutralityInputs};
use alfars_risk::{CompactCovarianceView, CovarianceView, PureStylePortfolioReport};

#[path = "controls_compact.rs"]
mod compact;

#[cfg(test)]
pub use compact::projected_pattern_allocation;

#[path = "controls_projected.rs"]
pub mod projected;

#[derive(Debug, Clone)]
pub struct LongOnlyControls {
    pub max_position: f64,
    pub one_way_turnover_limit: f64,
    pub industry_active_bound: f64,
    pub style_active_bound: f64,
    pub risk_aversion: f64,
    pub position_tracking_penalty: f64,
    pub turnover_penalty: f64,
    pub solver: ClarabelSolverDeclaration,
}

pub struct LongOnlyControlInput<'a> {
    pub asset_keys: &'a [u64],
    pub target_positions: &'a [f64],
    pub previous_weights: Option<&'a [f64]>,
    pub covariance: &'a CovarianceView,
    pub neutrality: NeutralityInputs<'a>,
    pub controls: &'a LongOnlyControls,
    pub max_task_allocation_bytes: usize,
}

pub struct CompactLongOnlyControlInput<'a> {
    pub asset_keys: &'a [u64],
    pub target_positions: &'a [f64],
    pub previous_weights: Option<&'a [f64]>,
    pub covariance: &'a CompactCovarianceView,
    pub neutrality: NeutralityInputs<'a>,
    pub controls: &'a LongOnlyControls,
    pub max_task_allocation_bytes: usize,
}

#[derive(Clone, Copy)]
enum ControlCovariance<'a> {
    Dense(&'a CovarianceView),
    Compact(&'a CompactCovarianceView),
}

impl ControlCovariance<'_> {
    fn asset_keys(&self) -> &[u64] {
        match self {
            Self::Dense(value) => &value.asset_keys,
            Self::Compact(value) => value.asset_keys(),
        }
    }

    fn at(&self) -> alfars_core::time::Timestamp {
        match self {
            Self::Dense(value) => value.at,
            Self::Compact(value) => value.at(),
        }
    }

    fn validate_owner(&self) -> Result<(), alfars_risk::RiskError> {
        match self {
            Self::Dense(value) => value.validate_owner(),
            Self::Compact(value) => value.validate_owner(),
        }
    }
}

struct ControlInput<'a> {
    asset_keys: &'a [u64],
    target_positions: &'a [f64],
    previous_weights: Option<&'a [f64]>,
    covariance: ControlCovariance<'a>,
    neutrality: NeutralityInputs<'a>,
    controls: &'a LongOnlyControls,
    max_task_allocation_bytes: usize,
}

impl<'a> From<&LongOnlyControlInput<'a>> for ControlInput<'a> {
    fn from(input: &LongOnlyControlInput<'a>) -> Self {
        Self {
            asset_keys: input.asset_keys,
            target_positions: input.target_positions,
            previous_weights: input.previous_weights,
            covariance: ControlCovariance::Dense(input.covariance),
            neutrality: NeutralityInputs {
                industries: input.neutrality.industries,
                benchmark: input.neutrality.benchmark,
                styles: input.neutrality.styles,
            },
            controls: input.controls,
            max_task_allocation_bytes: input.max_task_allocation_bytes,
        }
    }
}

#[derive(Debug)]
pub struct LongOnlyControlOutput {
    pub weights: Vec<f64>,
    pub objective: f64,
    pub one_way_turnover: Option<f64>,
    pub industry_active: Vec<(String, f64)>,
    pub style_active: Vec<(String, f64)>,
    pub max_constraint_violation: f64,
    pub numerical_zero_count: usize,
    pub numerical_zero_mass: f64,
    pub iterations: usize,
    pub allocation_bytes: usize,
}

fn invalid(reason: impl Into<String>) -> FeasibilityError {
    FeasibilityError::Declaration {
        reason: reason.into(),
    }
}

fn infeasible(reason: impl Into<String>) -> FeasibilityError {
    FeasibilityError::InfeasibleSet {
        reason: reason.into(),
    }
}

fn validate(input: &ControlInput<'_>, supported: &[usize]) -> Result<(), FeasibilityError> {
    let c = input.controls;
    let n = input.asset_keys.len();
    let styles = input.neutrality.styles;
    if n == 0 || n > 5_000 || styles.names().is_empty() || styles.names().len() > 128 {
        return Err(invalid(
            "controlled Opt dimensions outside the closed bounds",
        ));
    }
    if !input.asset_keys.windows(2).all(|pair| pair[0] < pair[1])
        || input.target_positions.len() != n
        || input
            .target_positions
            .iter()
            .any(|value| !value.is_finite())
        || supported.is_empty()
        || supported.iter().any(|&i| i >= n)
        || !supported.windows(2).all(|p| p[0] < p[1])
        || input.covariance.asset_keys() != styles.asset_keys()
        || input.neutrality.industries.asset_keys() != input.asset_keys
        || input.neutrality.benchmark.asset_keys() != input.asset_keys
        || styles.asset_keys().len() != supported.len()
        || styles
            .asset_keys()
            .iter()
            .zip(supported)
            .any(|(key, &i)| *key != input.asset_keys[i])
        || styles.values().len() != supported.len() * styles.names().len()
        || styles.values().iter().any(|value| !value.is_finite())
    {
        return Err(invalid(
            "controlled Opt positions and Data/Risk axes must match exactly",
        ));
    }
    input
        .covariance
        .validate_owner()
        .map_err(|error| invalid(format!("controlled Opt covariance owner: {error:?}")))?;
    let date = input
        .covariance
        .at()
        .trading_date_in(alfars_core::time::MarketTz::AsiaShanghai)
        .map_err(|error| invalid(error.to_string()))?;
    if styles.at() != date
        || input.neutrality.industries.as_of() != date
        || input.neutrality.benchmark.trade_date() > date
    {
        return Err(invalid("controlled Opt Data/Risk observation dates differ"));
    }
    validate_controls(c, n, input.previous_weights)?;
    if let ControlCovariance::Dense(covariance) = input.covariance {
        for i in 0..supported.len() {
            let diag = covariance
                .covariance
                .get(i, i)
                .ok_or_else(|| invalid("covariance index out of bounds"))?;
            if diag < 0.0 {
                return Err(invalid("negative covariance diagonal"));
            }
            for j in 0..i {
                let cij = covariance
                    .covariance
                    .get(i, j)
                    .ok_or_else(|| invalid("covariance index out of bounds"))?;
                let cji = covariance
                    .covariance
                    .get(j, i)
                    .ok_or_else(|| invalid("covariance index out of bounds"))?;
                if (cij - cji).abs() > c.solver.tolerance {
                    return Err(invalid("asymmetric covariance"));
                }
            }
        }
    }
    Ok(())
}

fn validate_controls(
    c: &LongOnlyControls,
    n: usize,
    previous: Option<&[f64]>,
) -> Result<(), FeasibilityError> {
    for (name, value) in [
        ("max_position", c.max_position),
        ("risk_aversion", c.risk_aversion),
        ("position_tracking_penalty", c.position_tracking_penalty),
        ("solver tolerance", c.solver.tolerance),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(invalid(format!("{name} must be finite positive")));
        }
    }
    for (name, value) in [
        ("turnover limit", c.one_way_turnover_limit),
        ("industry bound", c.industry_active_bound),
        ("style bound", c.style_active_bound),
        ("turnover penalty", c.turnover_penalty),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(invalid(format!("{name} must be finite nonnegative")));
        }
    }
    if c.max_position > 1.0
        || c.one_way_turnover_limit > 1.0
        || c.industry_active_bound > 1.0
        || c.solver.tolerance > 1e-4
        || c.solver.max_iterations == 0
        || c.solver.max_iterations > 1_000_000
    {
        return Err(invalid(
            "controlled Opt declaration outside the supported range",
        ));
    }
    if n as f64 * c.max_position < 1.0 {
        return Err(infeasible(
            "stock cap cannot support a fully invested portfolio",
        ));
    }
    if let Some(previous) = previous {
        if previous.len() != n
            || previous
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            || previous.iter().sum::<f64>() > 1.0 + c.solver.tolerance
        {
            return Err(invalid(
                "carried weights must be finite, nonnegative and sum to at most one",
            ));
        }
        if (1.0 - previous.iter().sum::<f64>()).abs()
            > c.one_way_turnover_limit + c.solver.tolerance
        {
            return Err(infeasible(
                "cash deployment exceeds the one-way turnover limit",
            ));
        }
    }
    Ok(())
}

fn allocation_plan(input: &ControlInput<'_>, groups: usize) -> Result<usize, FeasibilityError> {
    let cap = input.max_task_allocation_bytes;
    let error = || FeasibilityError::ResourceLimit {
        requested: usize::MAX,
        limit: cap,
        stage: "controlled Opt allocation overflow".into(),
    };
    let n = input.asset_keys.len();
    let k = input.neutrality.styles.names().len();
    let previous = usize::from(input.previous_weights.is_some());
    let variables = n * (1 + previous);
    let rows = 1 + 2 * n + 2 * groups + 2 * k + previous * (2 * n + 1);
    // Conservative dense KKT fill allowance plus sparse problem, borrowed
    // numeric inputs, output and string backing. This is not an RSS promise.
    let scalar_cells = (variables + rows)
        .checked_mul(variables + rows)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_add(4 * n * n + 16 * n * (k + 10) + 32 * rows))
        .ok_or_else(error)?;
    let strings = input
        .neutrality
        .styles
        .names()
        .iter()
        .chain(input.neutrality.styles.source_fingerprints())
        .try_fold(0usize, |sum, value| {
            sum.checked_add(value.len()).ok_or_else(error)
        })?;
    let industry_bytes = input
        .neutrality
        .industries
        .logical_owner_bytes()
        .map_err(|e| invalid(e.to_string()))?;
    let benchmark_bytes = input
        .neutrality
        .benchmark
        .logical_owner_bytes()
        .map_err(|e| invalid(e.to_string()))?;
    let bytes = scalar_cells
        .checked_mul(8)
        .and_then(|v| v.checked_add(size_of::<usize>() + size_of::<f64>()))
        .and_then(|v| v.checked_add(strings))
        .and_then(|v| v.checked_add(industry_bytes))
        .and_then(|v| v.checked_add(benchmark_bytes))
        .ok_or_else(error)?;
    if bytes > cap {
        return Err(FeasibilityError::ResourceLimit {
            requested: bytes,
            limit: cap,
            stage: "controlled Opt inputs/problem/workspace/output".into(),
        });
    }
    Ok(bytes)
}

pub fn solve_long_only_controls(
    input: &LongOnlyControlInput<'_>,
) -> Result<LongOnlyControlOutput, FeasibilityError> {
    solve_long_only_controls_with_pins(input, None)
}

pub fn solve_long_only_controls_with_pins(
    input: &LongOnlyControlInput<'_>,
    support: Option<&PureStylePortfolioReport>,
) -> Result<LongOnlyControlOutput, FeasibilityError> {
    solve_controls(&ControlInput::from(input), support)
}

pub fn solve_compact_long_only_controls(
    input: &CompactLongOnlyControlInput<'_>,
    support: Option<&PureStylePortfolioReport>,
) -> Result<LongOnlyControlOutput, FeasibilityError> {
    solve_controls(
        &ControlInput {
            asset_keys: input.asset_keys,
            target_positions: input.target_positions,
            previous_weights: input.previous_weights,
            covariance: ControlCovariance::Compact(input.covariance),
            neutrality: NeutralityInputs {
                industries: input.neutrality.industries,
                benchmark: input.neutrality.benchmark,
                styles: input.neutrality.styles,
            },
            controls: input.controls,
            max_task_allocation_bytes: input.max_task_allocation_bytes,
        },
        support,
    )
}

fn solve_controls(
    input: &ControlInput<'_>,
    support: Option<&PureStylePortfolioReport>,
) -> Result<LongOnlyControlOutput, FeasibilityError> {
    if input.asset_keys.is_empty() || input.asset_keys.len() > 5000 {
        return Err(invalid(
            "controlled Opt dimensions outside the closed bounds",
        ));
    }
    let mapping_bytes = input.asset_keys.len() * 2 * size_of::<usize>();
    if mapping_bytes > input.max_task_allocation_bytes {
        return Err(FeasibilityError::ResourceLimit {
            requested: mapping_bytes,
            limit: input.max_task_allocation_bytes,
            stage: "controlled Opt axis mappings".into(),
        });
    }
    let support_bytes = support.map_or(0, |p| p.estimated_allocation_bytes());
    let support_reserve = support_bytes
        .checked_add(input.asset_keys.len() * 7 * 128 + 16384)
        .ok_or_else(|| invalid("controlled Opt support reserve overflow"))?;
    if support.is_some() && support_reserve > input.max_task_allocation_bytes {
        return Err(FeasibilityError::ResourceLimit {
            requested: support_reserve,
            limit: input.max_task_allocation_bytes,
            stage: "controlled Opt supported exposure owner".into(),
        });
    }
    // Admit the compact owners and projection scratch before copying support
    // or validating owners (validation can allocate fingerprint workspaces).
    let industries = input.neutrality.industries.industries();
    let group_count = industries
        .iter()
        .enumerate()
        .filter(|(index, name)| !industries[..*index].contains(name))
        .count();
    if group_count > 512 {
        return Err(invalid("controlled Opt supports at most 512 industries"));
    }
    let compact_owner = match input.covariance {
        ControlCovariance::Compact(value) => Some(value),
        ControlCovariance::Dense(_) => None,
    };
    let compact_plan = compact_owner
        .map(|owner| {
            compact::Plan::new(
                input,
                owner,
                group_count,
                support.map(|_| support_reserve).unwrap_or(0),
            )
        })
        .transpose()?;
    let supported = if let Some(owner) = support {
        if owner.styles().asset_keys() != input.asset_keys
            || owner.industry_fingerprint() != input.neutrality.industries.fingerprint()
            || owner
                .supported_exposures()
                .map_err(|e| invalid(e.to_string()))?
                != *input.neutrality.styles
        {
            return Err(invalid("controlled Opt pinned support owner differs"));
        }
        owner.supported_rows().to_vec()
    } else {
        (0..input.asset_keys.len()).collect()
    };
    validate(input, &supported)?;
    let c = input.controls;
    let n = supported.len();
    let styles = input.neutrality.styles;
    let mut allocation_bytes = if let Some(plan) = &compact_plan {
        plan.before_factorization(0)?
    } else {
        allocation_plan(input, group_count)?
            .checked_add(if support.is_some() {
                support_reserve
            } else {
                0
            })
            .ok_or_else(|| invalid("controlled Opt support allocation overflow"))?
    };
    if allocation_bytes > input.max_task_allocation_bytes {
        return Err(FeasibilityError::ResourceLimit {
            requested: allocation_bytes,
            limit: input.max_task_allocation_bytes,
            stage: "controlled Opt full and compact owners".into(),
        });
    }
    let groups: BTreeMap<&str, usize> = industries
        .iter()
        .map(String::as_str)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .enumerate()
        .map(|(index, name)| (name, index))
        .collect();
    let k = styles.names().len();
    let benchmark = input.neutrality.benchmark.unit_weights();
    let previous = input.previous_weights;
    let pinned: Vec<_> = (0..input.asset_keys.len())
        .filter(|i| supported.binary_search(i).is_err())
        .collect();
    if pinned.iter().any(|&i| benchmark[i] > c.max_position) {
        return Err(infeasible("benchmark pin exceeds stock cap"));
    }
    // Zero permitted turnover leaves only the actual previous book. Validate
    // that singleton against all original constraints without changing it.
    if c.one_way_turnover_limit == 0.0
        && let Some(previous) = previous
    {
        return finalize_weights(input, &supported, previous.to_vec(), 0, allocation_bytes);
    }
    let pinned_budget: f64 = pinned.iter().map(|&i| benchmark[i]).sum();
    let pinned_trades: f64 = previous.map_or(0.0, |h| {
        pinned.iter().map(|&i| (benchmark[i] - h[i]).abs()).sum()
    });
    let ordinary_variables = if previous.is_some() { 2 * n } else { n };
    let return_rows = compact_owner.map_or(0, |owner| owner.rows());
    let variables = ordinary_variables + return_rows;
    let lower = 1 + return_rows;
    let upper = lower + n;
    let industry_start = upper + n;
    let style_start = industry_start + 2 * group_count;
    let absolute_start = style_start + 2 * k;
    let rows = absolute_start + if previous.is_some() { 2 * n + 1 } else { 0 };
    let mut p_ptr = Vec::with_capacity(variables + 1);
    let mut p_rows = Vec::with_capacity(if compact_owner.is_some() {
        n + return_rows
    } else {
        n * (n + 1) / 2
    });
    let mut p_values = Vec::with_capacity(p_rows.capacity());
    p_ptr.push(0);
    for column in 0..variables {
        if let Some(owner) = compact_owner {
            if column < n || column >= ordinary_variables {
                p_rows.push(column);
                p_values.push(if column < n {
                    c.risk_aversion * owner.diagonal() + c.position_tracking_penalty
                } else {
                    c.risk_aversion * owner.scale()
                });
            }
        } else if column < n {
            let ControlCovariance::Dense(covariance) = input.covariance else {
                unreachable!()
            };
            for row in 0..=column {
                let entry = covariance
                    .covariance
                    .get(row, column)
                    .ok_or_else(|| invalid("covariance index out of bounds"))?;
                p_rows.push(row);
                p_values.push(
                    c.risk_aversion * entry
                        + if row == column {
                            c.position_tracking_penalty
                        } else {
                            0.0
                        },
                );
            }
        }
        p_ptr.push(p_rows.len());
    }
    let mut q = vec![c.turnover_penalty; variables];
    q[ordinary_variables..].fill(0.0);
    for i in 0..n {
        let product = match input.covariance {
            ControlCovariance::Dense(covariance) => {
                let mut acc = 0.0;
                for j in 0..n {
                    let entry = covariance
                        .covariance
                        .get(i, j)
                        .ok_or_else(|| invalid("covariance index out of bounds"))?;
                    acc += entry * benchmark[supported[j]];
                }
                acc
            }
            ControlCovariance::Compact(owner) => owner.diagonal() * benchmark[supported[i]],
        };
        q[i] = -c.risk_aversion * product
            - c.position_tracking_penalty * input.target_positions[supported[i]];
    }
    let mut rhs = vec![0.0; rows];
    rhs[0] = 1.0 - pinned_budget;
    if let Some(owner) = compact_owner {
        for (t, row) in owner.centered().chunks_exact(n).enumerate() {
            rhs[t + 1] = row
                .iter()
                .zip(&supported)
                .map(|(x, &i)| x * benchmark[i])
                .sum();
        }
    }
    rhs[upper..upper + n].fill(c.max_position);
    for (name, index) in &groups {
        let weight: f64 = supported
            .iter()
            .copied()
            .filter(|i| industries[*i] == *name)
            .map(|i| benchmark[i])
            .sum();
        rhs[industry_start + 2 * index] = weight + c.industry_active_bound;
        rhs[industry_start + 2 * index + 1] = -weight + c.industry_active_bound;
    }
    for j in 0..k {
        let exposure: f64 = (0..n)
            .map(|i| benchmark[supported[i]] * styles.values()[i * k + j])
            .sum();
        rhs[style_start + 2 * j] = exposure + c.style_active_bound;
        rhs[style_start + 2 * j + 1] = -exposure + c.style_active_bound;
    }
    if let Some(h) = previous {
        for i in 0..n {
            rhs[absolute_start + 2 * i] = h[supported[i]];
            rhs[absolute_start + 2 * i + 1] = -h[supported[i]];
        }
        rhs[rows - 1] =
            2.0 * c.one_way_turnover_limit - (1.0 - h.iter().sum::<f64>()).abs() - pinned_trades;
        // Convert the declared one-way tolerance to this L1 budget's units.
        // Leave the original RHS and final feasibility checks unchanged.
        if rhs[rows - 1] < -2.0 * c.solver.tolerance {
            return Err(infeasible(
                "benchmark pin trades exceed the turnover budget",
            ));
        }
    }
    let mut a_ptr = Vec::with_capacity(variables + 1);
    let mut a_rows = Vec::with_capacity(n * (10 + 2 * k + return_rows) + return_rows);
    let mut a_values = Vec::with_capacity(a_rows.capacity());
    a_ptr.push(0);
    for column in 0..variables {
        let mut push = |row, value| {
            a_rows.push(row);
            a_values.push(value);
        };
        if column < n {
            push(0, 1.0);
            if let Some(owner) = compact_owner {
                for t in 0..return_rows {
                    push(t + 1, owner.centered()[t * n + column]);
                }
            }
            push(lower + column, -1.0);
            push(upper + column, 1.0);
            let group = groups[industries[supported[column]].as_str()];
            push(industry_start + 2 * group, 1.0);
            push(industry_start + 2 * group + 1, -1.0);
            for j in 0..k {
                push(style_start + 2 * j, styles.values()[column * k + j]);
                push(style_start + 2 * j + 1, -styles.values()[column * k + j]);
            }
            if previous.is_some() {
                push(absolute_start + 2 * column, 1.0);
                push(absolute_start + 2 * column + 1, -1.0);
            }
        } else if column < ordinary_variables {
            let asset = column - n;
            push(absolute_start + 2 * asset, -1.0);
            push(absolute_start + 2 * asset + 1, -1.0);
            push(rows - 1, 1.0);
        } else {
            push(column - ordinary_variables + 1, -1.0);
        }
        a_ptr.push(a_rows.len());
    }
    if p_values
        .iter()
        .chain(&q)
        .chain(&rhs)
        .chain(&a_values)
        .any(|value| !value.is_finite())
    {
        return Err(invalid(
            "controlled Opt constructed a nonfinite coefficient",
        ));
    }
    let p = CscMatrix::new(variables, variables, p_ptr, p_rows, p_values);
    let a = CscMatrix::new(rows, variables, a_ptr, a_rows, a_values);
    let cones = [ZeroConeT(lower), NonnegativeConeT(rows - lower)];
    let sparse_bound = compact_plan
        .as_ref()
        .map(|plan| plan.factorization(&p, &a))
        .transpose()?;
    if let Some(bound) = &sparse_bound {
        allocation_bytes = bound.bytes;
    }
    // Aggregate L1 turnover can exceed an individual solver residual. Leave
    // an internal accuracy margin; independent public acceptance is unchanged.
    let internal_tolerance = c.solver.tolerance * 0.01;
    // Feasibility alone does not bound weight error near an active constraint.
    // Keep a tighter optimality gap for the independently checked 1e-6 weights.
    let optimality_tolerance = internal_tolerance.min(1e-13);
    let mut settings = DefaultSettingsBuilder::<f64>::default()
        .max_iter(c.solver.max_iterations as u32)
        .verbose(false)
        .tol_feas(internal_tolerance)
        .tol_gap_abs(optimality_tolerance)
        .tol_gap_rel(optimality_tolerance)
        .max_threads(1)
        .direct_solve_method("qdldl".into())
        .presolve_enable(compact_owner.is_none())
        .input_sparse_dropzeros(false)
        // Retain compact conditioning and its verified sparse factorization.
        .static_regularization_constant(1e-10)
        .build()
        .map_err(|error| invalid(error.to_string()))?;
    if compact_owner.is_none() {
        // Fixed dense conditioning resolves the genuine binding-turnover
        // residual floor without changing P/q/A/b or convergence tolerances.
        settings.equilibrate_enable = false;
        settings.static_regularization_constant = 1e-12;
        settings.iterative_refinement_abstol = 1e-15;
        settings.iterative_refinement_reltol = 1e-15;
    }
    let mut solver = DefaultSolver::new(&p, &q, &a, &rhs, &cones, settings)
        .map_err(|error| invalid(format!("controlled Opt solver construction: {error}")))?;
    if let Some(bound) = sparse_bound {
        #[cfg(test)]
        eprintln!(
            "CR161 sparse allocation: assets={n} variables={variables} rows={rows} KKT={} L_bound={} L_actual={} bytes={}",
            bound.kkt_entries, bound.factor_entries, solver.info.linsolver.nnzL, bound.bytes
        );
        if solver.info.linsolver.nnzA != bound.kkt_entries
            || solver.info.linsolver.nnzL > bound.factor_entries
        {
            return Err(invalid(
                "compact Opt factorization disagrees with pinned preflight",
            ));
        }
    }
    solver.solve();
    if solver.solution.status != SolverStatus::Solved {
        return Err(infeasible(format!(
            "controlled Opt solver status: {:?}; iterations={}; primal_residual={}; dual_residual={}; primal_objective={}; dual_objective={}",
            solver.solution.status,
            solver.solution.iterations,
            solver.solution.r_prim,
            solver.solution.r_dual,
            solver.solution.obj_val,
            solver.solution.obj_val_dual
        )));
    }
    let mut weights = benchmark.to_vec();
    for (row, &i) in supported.iter().enumerate() {
        weights[i] = solver.solution.x[row];
    }
    finalize_weights(
        input,
        &supported,
        weights,
        solver.solution.iterations as usize,
        allocation_bytes,
    )
}

fn numerical_zero(weights: &mut [f64], tolerance: f64) -> Result<(usize, f64), FeasibilityError> {
    let mut count = 0;
    let mut mass = 0.0;
    for &weight in weights.iter() {
        if weight < 0.0 {
            count += 1;
            mass += -weight;
        }
    }
    if !mass.is_finite() || mass > tolerance.min(1e-12) {
        return Err(infeasible(format!(
            "controlled Opt negative weight mass {mass}"
        )));
    }
    for weight in weights {
        if *weight < 0.0 {
            *weight = 0.0;
        }
    }
    Ok((count, mass))
}

fn finalize_weights(
    input: &ControlInput<'_>,
    supported: &[usize],
    weights: Vec<f64>,
    iterations: usize,
    allocation_bytes: usize,
) -> Result<LongOnlyControlOutput, FeasibilityError> {
    // Validate the raw vector before changing any entry. Discard its report
    // before allocating the effective report, preserving the allocation bound.
    let LongOnlyControlOutput { mut weights, .. } = weight_report(
        input,
        supported,
        weights,
        iterations,
        allocation_bytes,
        "raw",
    )?;
    let (count, mass) = numerical_zero(&mut weights, input.controls.solver.tolerance)?;
    let mut result = weight_report(
        input,
        supported,
        weights,
        iterations,
        allocation_bytes,
        "effective",
    )?;
    result.numerical_zero_count = count;
    result.numerical_zero_mass = mass;
    Ok(result)
}

#[cfg(test)]
pub fn test_numerical_zero(
    weights: &mut [f64],
    tolerance: f64,
) -> Result<(usize, f64), FeasibilityError> {
    numerical_zero(weights, tolerance)
}

#[cfg(test)]
pub fn test_finalize_controlled_weights(
    input: &LongOnlyControlInput<'_>,
    weights: Vec<f64>,
) -> Result<LongOnlyControlOutput, FeasibilityError> {
    let input = &ControlInput::from(input);
    let supported: Vec<_> = (0..input.asset_keys.len()).collect();
    validate(input, &supported)?;
    let groups = input
        .neutrality
        .industries
        .industries()
        .iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    finalize_weights(
        input,
        &supported,
        weights,
        0,
        allocation_plan(input, groups)?,
    )
}

fn weight_report(
    input: &ControlInput<'_>,
    supported: &[usize],
    weights: Vec<f64>,
    iterations: usize,
    allocation_bytes: usize,
    stage: &str,
) -> Result<LongOnlyControlOutput, FeasibilityError> {
    let c = input.controls;
    let n = input.asset_keys.len();
    let styles = input.neutrality.styles;
    let k = styles.names().len();
    let industries = input.neutrality.industries.industries();
    let groups: std::collections::BTreeSet<_> = industries.iter().map(String::as_str).collect();
    let benchmark = input.neutrality.benchmark.unit_weights();
    let previous = input.previous_weights;
    if weights.len() != n || weights.iter().any(|value| !value.is_finite()) {
        return Err(infeasible(
            "controlled Opt returned invalid weight shape or values",
        ));
    }
    let active: Vec<f64> = weights.iter().zip(benchmark).map(|(w, b)| w - b).collect();
    if (0..n).any(|i| {
        supported.binary_search(&i).is_err() && weights[i].to_bits() != benchmark[i].to_bits()
    }) {
        return Err(infeasible("controlled Opt benchmark pin changed"));
    }
    let industry_active: Vec<(String, f64)> = groups
        .iter()
        .map(|name| {
            (
                (*name).to_string(),
                (0..n)
                    .filter(|i| industries[*i] == *name)
                    .map(|i| active[i])
                    .sum(),
            )
        })
        .collect();
    let style_active: Vec<(String, f64)> = styles
        .names()
        .iter()
        .enumerate()
        .map(|(j, name)| {
            (
                name.clone(),
                supported
                    .iter()
                    .enumerate()
                    .map(|(row, &i)| styles.values()[row * k + j] * active[i])
                    .sum(),
            )
        })
        .collect();
    let traded = previous.map(|h| {
        weights
            .iter()
            .zip(h)
            .map(|(w, h)| (w - h).abs())
            .sum::<f64>()
    });
    let one_way_turnover = previous
        .zip(traded)
        .map(|(h, traded)| 0.5 * (traded + (1.0 - h.iter().sum::<f64>()).abs()));
    let mut violation = (weights.iter().sum::<f64>() - 1.0).abs();
    for w in &weights {
        violation = violation.max(-w).max(w - c.max_position);
    }
    for (_, exposure) in &industry_active {
        violation = violation.max(exposure.abs() - c.industry_active_bound);
    }
    for (_, exposure) in &style_active {
        violation = violation.max(exposure.abs() - c.style_active_bound);
    }
    if let Some(turnover) = one_way_turnover {
        violation = violation.max(turnover - c.one_way_turnover_limit);
    }
    if violation > c.solver.tolerance {
        return Err(infeasible(format!(
            "controlled Opt {stage} independently recomputed violation {violation}"
        )));
    }
    let variance: f64 = match input.covariance {
        ControlCovariance::Compact(owner) => {
            let compact_active: Vec<_> = supported.iter().map(|&i| active[i]).collect();
            owner
                .quadratic(&compact_active)
                .map_err(|e| invalid(e.to_string()))?
        }
        ControlCovariance::Dense(covariance) => {
            let mut acc = 0.0;
            for (row, &i) in supported.iter().enumerate() {
                let mut inner = 0.0;
                for (column, &j) in supported.iter().enumerate() {
                    let entry = covariance
                        .covariance
                        .get(row, column)
                        .ok_or_else(|| invalid("covariance index out of bounds"))?;
                    inner += entry * active[j];
                }
                acc += active[i] * inner;
            }
            acc
        }
    };
    let objective = 0.5 * c.risk_aversion * variance
        + 0.5
            * c.position_tracking_penalty
            * weights
                .iter()
                .zip(input.target_positions)
                .map(|(w, p)| (w - p).powi(2))
                .sum::<f64>()
        + c.turnover_penalty * traded.unwrap_or(0.0);
    if !objective.is_finite() {
        return Err(infeasible("controlled Opt objective is nonfinite"));
    }
    Ok(LongOnlyControlOutput {
        weights,
        objective,
        one_way_turnover,
        industry_active,
        style_active,
        max_constraint_violation: violation,
        numerical_zero_count: 0,
        numerical_zero_mass: 0.0,
        iterations,
        allocation_bytes,
    })
}

#[cfg(test)]
#[path = "controls_compact_tests.rs"]
mod compact_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::time::{
        Date, MarketTz, ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx,
    };
    use alfars_data::legacy::research::BenchmarkUniverseSnapshot;
    use alfars_data::legacy::research::universe::{UniverseDefinition, UniverseLake};
    use alfars_data::{Master, SyncMode};
    use alfars_risk::{
        CovarianceMatrix, ExposurePreprocessDeclaration, LedoitWolfDeclaration, StyleExposureInput,
        StyleExposureView, ledoit_wolf_from_view, pure_style_portfolios_with_pins, style_exposures,
    };
    use std::io::Write as _;
    use std::process::{Command, Stdio};
    use std::sync::OnceLock;

    pub(crate) fn pinning_reference(request: &serde_json::Value, name: &str) {
        let folder = std::path::Path::new(".artifacts/verification/style-benchmark-pinning");
        std::fs::create_dir_all(folder).unwrap();
        let bytes = serde_json::to_vec(request).unwrap();
        std::fs::write(folder.join(format!("{name}-inputs.json")), &bytes).unwrap();
        let mut child = Command::new(std::env::var("PYO3_PYTHON").unwrap())
            .arg("tests/oracles/benchmark_pinning_reference.py")
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        std::fs::write(
            folder.join(format!("{name}-reference.json")),
            &output.stdout,
        )
        .unwrap();
        println!("{name}: {}", String::from_utf8_lossy(&output.stdout));
    }

    #[test]
    fn opt_benchmark_pinning_real_reference() {
        use alfars_data::legacy::research::daily_styles::tests::{
            CAP, real_input, suspension_input,
        };
        use alfars_risk::DailyStyleDeclaration;
        let data = suspension_input();
        let declaration = DailyStyleDeclaration {
            verified_suspensions: true,
            ..Default::default()
        };
        let support = pure_style_portfolios_with_pins(data, &declaration, CAP).unwrap();
        let styles = support.supported_exposures().unwrap();
        let returns = data
            .daily_returns_for_assets(styles.asset_keys(), 60, 60, CAP)
            .unwrap();
        assert_eq!(returns.asset_keys(), styles.asset_keys());
        let covariance = ledoit_wolf_from_view(
            &LedoitWolfDeclaration {
                lookback_sessions: 60,
                minimum_observations: 60,
            },
            &returns,
            data.at(),
        )
        .unwrap();
        let scores: Vec<_> = support
            .styles()
            .values()
            .chunks_exact(7)
            .map(|row| row[0].unwrap())
            .collect();
        let scores = tests::positions(&scores);
        let universe = data.benchmark_universe();
        let benchmark = universe.benchmark().unit_weights();
        // A labelled portfolio-input scenario, not observed execution: 90%
        // authentic benchmark and 10% the genuine Risk root-cap portfolio.
        let carried: Vec<_> = benchmark
            .iter()
            .zip(support.regression_weights())
            .map(|(b, q)| 0.9 * b + 0.1 * q)
            .collect();
        let mut c = controls();
        c.solver.tolerance = 1e-8;
        for (name, previous) in [
            ("opt-initial", None),
            ("opt-carried", Some(carried.as_slice())),
        ] {
            let input = LongOnlyControlInput {
                asset_keys: support.styles().asset_keys(),
                target_positions: &scores,
                previous_weights: previous,
                covariance: &covariance,
                neutrality: NeutralityInputs {
                    industries: universe.industries(),
                    benchmark: universe.benchmark(),
                    styles: &styles,
                },
                controls: &c,
                max_task_allocation_bytes: CAP,
            };
            assert!(
                solve_long_only_controls(&input).is_err(),
                "strict solve must reject a compact owner"
            );
            let out = solve_long_only_controls_with_pins(&input, Some(&support)).unwrap();
            for i in 0..scores.len() {
                if !support.supported_rows().contains(&i) {
                    assert_eq!(out.weights[i].to_bits(), benchmark[i].to_bits());
                }
            }
            let request = serde_json::json!({
                "kind":"opt", "portfolio_scenario":name,
                "carried_construction":"0.9 * authentic benchmark + 0.1 * genuine root-cap portfolio; not observed execution",
                "asset_keys":input.asset_keys, "symbols":support.styles().symbols(),
                "z":support.styles().values(), "missing_reasons":support.styles().missing_reasons(),
                "supported":support.supported_rows(), "industry":support.industries(), "benchmark":benchmark,
                "target_positions":scores, "covariance":covariance.covariance.as_slice(),
                "source":support.styles().input_fingerprint(), "support_fingerprint":support.fingerprint(),
                "returns_fingerprint":returns.fingerprint(), "returns_parent":returns.parent_fingerprint(),
                "return_dates":returns.dates(), "covariance_fingerprint":covariance.version,
                "previous":previous, "weights":out.weights, "objective":out.objective, "one_way_turnover":out.one_way_turnover,
                "upper":c.max_position, "turnover":c.one_way_turnover_limit, "industry_bound":c.industry_active_bound,
                "style_bound":c.style_active_bound, "risk":c.risk_aversion,
                "rho":c.position_tracking_penalty, "penalty":c.turnover_penalty,
            });
            pinning_reference(&request, &format!("cr170-positions-{name}"));
            let low = LongOnlyControlInput {
                max_task_allocation_bytes: out.allocation_bytes - 1,
                ..input
            };
            assert!(matches!(
                solve_long_only_controls_with_pins(&low, Some(&support)),
                Err(FeasibilityError::ResourceLimit { .. })
            ));
        }
        let mut tight = c.clone();
        tight.one_way_turnover_limit = 0.0;
        let input = LongOnlyControlInput {
            asset_keys: support.styles().asset_keys(),
            target_positions: &scores,
            previous_weights: Some(&carried),
            covariance: &covariance,
            neutrality: NeutralityInputs {
                industries: universe.industries(),
                benchmark: universe.benchmark(),
                styles: &styles,
            },
            controls: &tight,
            max_task_allocation_bytes: CAP,
        };
        assert!(matches!(
            solve_long_only_controls_with_pins(&input, Some(&support)),
            Err(FeasibilityError::InfeasibleSet { .. })
        ));
        assert!(
            data.daily_returns_for_assets(support.styles().asset_keys(), 252, 252, CAP)
                .is_err()
        );
        assert!(data.daily_returns_for_assets(&[], 60, 60, CAP).is_err());
        assert!(
            data.daily_returns_for_assets(&[styles.asset_keys()[0]; 2], 60, 60, CAP)
                .is_err()
        );
        let complete = real_input();
        let full = complete.daily_returns(2, 2, CAP).unwrap();
        let projected = complete
            .daily_returns_for_assets(full.asset_keys(), 2, 2, CAP)
            .unwrap();
        assert_eq!(full.fingerprint(), projected.fingerprint());
        assert_eq!(full.values(), projected.values());
        let complete_support =
            pure_style_portfolios_with_pins(complete, &DailyStyleDeclaration::default(), CAP)
                .unwrap();
        assert!(solve_long_only_controls_with_pins(&input, Some(&complete_support)).is_err());
        let mut capped = c.clone();
        capped.max_position = benchmark
            .iter()
            .enumerate()
            .filter(|(i, _)| !support.supported_rows().contains(i))
            .map(|(_, &b)| b)
            .fold(0.0, f64::max)
            * 0.5;
        let cap_input = LongOnlyControlInput {
            controls: &capped,
            ..input
        };
        let cap_error = solve_long_only_controls_with_pins(&cap_input, Some(&support)).unwrap_err();
        assert!(matches!(cap_error, FeasibilityError::InfeasibleSet { .. }));
        println!("Actual half-pin cap rejection: {cap_error:?}");
        let complete_styles = complete_support.supported_exposures().unwrap();
        let complete_covariance = ledoit_wolf_from_view(
            &LedoitWolfDeclaration {
                lookback_sessions: 2,
                minimum_observations: 2,
            },
            &full,
            complete.at(),
        )
        .unwrap();
        let complete_scores: Vec<_> = complete_support
            .styles()
            .values()
            .chunks_exact(7)
            .map(|row| row[0].unwrap())
            .collect();
        let complete_scores = tests::positions(&complete_scores);
        let complete_input = LongOnlyControlInput {
            asset_keys: complete_support.styles().asset_keys(),
            target_positions: &complete_scores,
            previous_weights: None,
            covariance: &complete_covariance,
            neutrality: NeutralityInputs {
                industries: complete.benchmark_universe().industries(),
                benchmark: complete.benchmark_universe().benchmark(),
                styles: &complete_styles,
            },
            controls: &c,
            max_task_allocation_bytes: CAP,
        };
        let strict_result = solve_long_only_controls(&complete_input).unwrap();
        let pinned_result =
            solve_long_only_controls_with_pins(&complete_input, Some(&complete_support)).unwrap();
        assert_eq!(strict_result.weights, pinned_result.weights);
        assert_eq!(strict_result.objective, pinned_result.objective);
        println!(
            "Complete-support Opt parity: {} exact weights; infeasible cap/turnover and mismatched support rejected",
            strict_result.weights.len()
        );
    }

    struct RealInputs {
        universe: BenchmarkUniverseSnapshot,
        covariance: CovarianceView,
        styles: StyleExposureView,
        scores: Vec<f64>,
        target_positions: Vec<f64>,
    }

    fn real() -> &'static RealInputs {
        static INPUTS: OnceLock<RealInputs> = OnceLock::new();
        INPUTS.get_or_init(|| {
            let root = alfars_data::testkit::require_tushare_root("opt_long_only_controls");
            let lake = UniverseLake::from_root(root);
            let day = Date::from_civil(2024, 6, 17).unwrap();
            let symbols = lake
                .members("000300.SH", &[], day)
                .expect("real CSI300 members");
            let mut fixture = alfars_data::testkit::tushare_daily_symbols_window(
                "opt_long_only_controls",
                Date::from_civil(2024, 6, 10).unwrap(),
                Date::from_civil(2024, 6, 14).unwrap(),
                None,
                &symbols.iter().map(String::as_str).collect::<Vec<_>>(),
            );
            let master = Master::new(&fixture.env.archive, &fixture.env.registry);
            let pool = fixture.env.pool(&master);
            fixture
                .env
                .feed
                .sync(
                    &pool,
                    &fixture.source,
                    &fixture.table.1,
                    SyncMode::FullBaseline,
                    Some(fixture.window),
                )
                .expect("genuine daily Data sync");
            let at = Timestamp::from_civil_utc(2024, 6, 17, 7, 0, 0, 0).unwrap();
            let visibility = VisibilityCtx::Research(ResearchCtx::new(
                ResearchCutoff::at(Timestamp::from_civil_utc(2026, 9, 30, 0, 0, 0, 0).unwrap()),
                0,
            ));
            let selection = lake
                .resolve_selection(&UniverseDefinition {
                    name: "cr142-real-hs300".into(),
                    base_alias: "hs300".into(),
                    base: "000300.SH".into(),
                    excludes: Vec::new(),
                    axis_fingerprint: String::new(),
                    ingredients: BTreeMap::new(),
                })
                .expect("real selection");
            let universe = lake
                .benchmark_universe(&pool, &visibility, &selection, at)
                .expect("real industry and benchmark owners");
            let returns = pool
                .daily_simple_returns(&visibility, &fixture.table.1, &universe, at, 2, 2)
                .expect("complete genuine return suffix; no covariance substitute");
            let covariance = ledoit_wolf_from_view(
                &LedoitWolfDeclaration {
                    lookback_sessions: 2,
                    minimum_observations: 2,
                },
                &returns,
                at,
            )
            .expect("Risk covariance from genuine returns");
            let n = returns.asset_keys().len();
            let scores = returns.values()[returns.values().len() - n..].to_vec();
            let styles = style_exposures(
                StyleExposureInput::from_owner_values(
                    alfars_data::legacy::research::universe::shanghai_trading_date(at).unwrap(),
                    returns.asset_keys().to_vec(),
                    vec!["real_last_return_plumbing_probe".into()],
                    scores.clone(),
                    vec![true; n],
                    vec![returns.fingerprint().to_string()],
                    vec![ExposurePreprocessDeclaration {
                        winsorize_quantile: None,
                        standardize: true,
                    }],
                )
                .expect("real style projection"),
                at,
                MarketTz::AsiaShanghai,
            )
            .expect("standardized real style");
            RealInputs {
                universe,
                covariance,
                styles,
                target_positions: positions(&scores),
                scores,
            }
        })
    }

    pub(super) fn positions(scores: &[f64]) -> Vec<f64> {
        let raw: Vec<_> = scores.iter().copied().map(Some).collect();
        let labels = alfars_expr::kernels::cs::cs_qcut(&raw, 5).unwrap();
        assert!((0..5).all(|bin| labels.contains(&Some(bin))));
        let labels: Vec<_> = labels.into_iter().map(|v| v.map(|v| v as u32)).collect();
        let mut positions = vec![0.0; scores.len()];
        alfars_expr::legacy::qcut::signed_top_bottom_row(&labels, &mut positions, 4, 0).unwrap();
        positions
    }

    pub(super) fn controls() -> LongOnlyControls {
        LongOnlyControls {
            max_position: 0.05,
            one_way_turnover_limit: 0.1,
            industry_active_bound: 0.02,
            style_active_bound: 0.1,
            risk_aversion: 1.0,
            position_tracking_penalty: 0.1,
            turnover_penalty: 0.0,
            solver: ClarabelSolverDeclaration {
                tolerance: 1e-11,
                max_iterations: 500,
            },
        }
    }

    fn input<'a>(
        real: &'a RealInputs,
        controls: &'a LongOnlyControls,
        h: Option<&'a [f64]>,
    ) -> LongOnlyControlInput<'a> {
        LongOnlyControlInput {
            asset_keys: real.covariance.asset_keys.as_slice(),
            target_positions: &real.target_positions,
            previous_weights: h,
            covariance: &real.covariance,
            neutrality: NeutralityInputs {
                industries: real.universe.industries(),
                benchmark: real.universe.benchmark(),
                styles: &real.styles,
            },
            controls,
            max_task_allocation_bytes: 256 * 1024 * 1024,
        }
    }

    fn reference_request(input: &LongOnlyControlInput<'_>) -> serde_json::Value {
        let c = input.controls;
        serde_json::json!({"target_positions":input.target_positions,"covariance":input.covariance.covariance.as_slice(),
            "benchmark":input.neutrality.benchmark.unit_weights(), "industries":input.neutrality.industries.industries(),
            "styles":input.neutrality.styles.values(),"style_count":input.neutrality.styles.names().len(),
            "previous":input.previous_weights,"upper":c.max_position,"turnover":c.one_way_turnover_limit,
            "industry_bound":c.industry_active_bound,"style_bound":c.style_active_bound,
            "risk":c.risk_aversion,"rho":c.position_tracking_penalty,"penalty":c.turnover_penalty})
    }

    fn scipy_reference(input: &LongOnlyControlInput<'_>) -> serde_json::Value {
        let request = reference_request(input);
        // Independently assembled dense SLSQP constraints, not a native matrix
        // export and not the native Clarabel solver family.
        std::fs::create_dir_all(".artifacts/verification/full-period-opt-consumer").unwrap();
        std::fs::write(
            ".artifacts/verification/full-period-opt-consumer/positions-reference-last.json",
            serde_json::to_vec(&request).unwrap(),
        )
        .unwrap();

        let mut child =
            Command::new(std::env::var("PYO3_PYTHON").expect("repository Python oracle"))
                .arg("tests/oracles/position_controls_reference.py")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("SciPy oracle process");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(request.to_string().as_bytes())
            .unwrap();
        let result = child.wait_with_output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        serde_json::from_slice(&result.stdout).expect("SciPy golden result")
    }

    #[test]
    fn opt_positions_real_reference() {
        let real = real();
        let controls = controls();
        let zero = vec![0.0; real.target_positions.len()];
        for positions in [&real.target_positions[..], &zero[..]] {
            let mut request = input(real, &controls, None);
            request.target_positions = positions;
            let before = positions.to_vec();
            let actual = solve_long_only_controls(&request).unwrap();
            let expected = scipy_reference(&request);
            assert_eq!(positions, before, "Opt must not transform its input book");
            for (w, reference) in actual
                .weights
                .iter()
                .zip(expected["weights"].as_array().unwrap())
            {
                assert!((w - reference.as_f64().unwrap()).abs() <= 1e-6);
            }
            assert!((actual.objective - expected["objective"].as_f64().unwrap()).abs() <= 1e-8);
            assert!(actual.max_constraint_violation <= controls.solver.tolerance);
        }
        assert!(real.target_positions.iter().any(|p| *p < 0.0));
        assert!(real.target_positions.iter().any(|p| *p > 0.0));
    }

    #[test]
    fn opt_positions_input_real() {
        let real = real();
        let controls = controls();
        let mut request = input(real, &controls, None);
        request.target_positions = &real.target_positions[1..];
        assert!(matches!(
            solve_long_only_controls(&request),
            Err(FeasibilityError::Declaration { .. })
        ));
        let mut nonfinite = real.target_positions.clone();
        nonfinite[0] = f64::NAN;
        request.target_positions = &nonfinite;
        assert!(matches!(
            solve_long_only_controls(&request),
            Err(FeasibilityError::Declaration { .. })
        ));
    }

    #[test]
    fn opt_long_only_controls_real_data_parity() {
        let real = real();
        let controls = controls();
        // Exercise CR-083's unchanged numeric profile on this genuine Data /
        // Risk input. The internal projection is not a committed Strat run.
        let declaration = super::super::OptRunRequest {
            strat_fingerprint: real.universe.fingerprint().to_string(),
            rebalance_at: real.covariance.at,
            previous_run: None,
            universe_name: "cr142-real-hs300".into(),
            return_dataset_name: "stock_1d".into(),
            style_set: super::super::ChinaStyleExposureSet {
                dimensions: vec![super::super::ChinaStyleExposureDimension {
                    name: real.styles.names()[0].clone(),
                    release_id: alfars_contracts::domain_ids::expr::FactorReleaseId::parse(
                        real.styles.fingerprint().to_string(),
                    )
                    .unwrap(),
                    preprocess: real.styles.preprocessing()[0].clone(),
                }],
            },
            covariance: real.covariance.declaration.clone(),
            objective: super::super::NeutralObjectiveDeclaration {
                risk_aversion: 1.0,
                turnover_l2: 0.0,
                regularization_l2: 0.1,
            },
            solver: controls.solver.clone(),
            constraints: super::super::NeutralConstraintDeclaration {
                max_position: None,
                industry_neutral: true,
                style_neutral: true,
            },
            max_task_allocation_bytes: 256 * 1024 * 1024,
        };
        let legacy = super::super::NeutralOptInput::from_owner_projection(
            declaration,
            real.covariance.asset_keys.clone(),
            real.scores.clone(),
            real.styles.fingerprint().to_string(),
        )
        .unwrap();
        let plan = super::super::benchmark_neutral_qp::tests::direct_resource_plan(
            &legacy,
            real.universe.industries(),
            &real.styles,
        )
        .unwrap();
        let old = super::super::Optimizer::new()
            .optimize_neutral(
                &legacy,
                None,
                &real.covariance,
                &NeutralityInputs {
                    industries: real.universe.industries(),
                    benchmark: real.universe.benchmark(),
                    styles: &real.styles,
                },
                &plan,
            )
            .expect("unchanged CR083 capability on genuine return covariance");
        assert!(old.evidence().max_industry_residual() <= controls.solver.tolerance);
        assert!(old.evidence().max_style_residual() <= controls.solver.tolerance);
        let previous = real.universe.benchmark().unit_weights();
        for h in [None, Some(previous)] {
            let request = input(real, &controls, h);
            let actual = solve_long_only_controls(&request).expect("genuine controlled solve");
            let expected = scipy_reference(&request);
            for (actual, expected) in actual
                .weights
                .iter()
                .zip(expected["weights"].as_array().unwrap())
            {
                assert!(
                    (actual - expected.as_f64().unwrap()).abs() <= 1e-6,
                    "weight {actual} versus {expected}"
                );
            }
            assert!((actual.objective - expected["objective"].as_f64().unwrap()).abs() <= 1e-8);
            assert!(actual.max_constraint_violation <= controls.solver.tolerance);
            assert!(actual.industry_active.iter().all(
                |(_, v)| v.abs() <= controls.industry_active_bound + controls.solver.tolerance
            ));
            assert!(
                actual.style_active.iter().all(
                    |(_, v)| v.abs() <= controls.style_active_bound + controls.solver.tolerance
                )
            );
            assert!(actual.iterations > 0);
            println!(
                "CR142 genuine 2024-06-17 {} assets; initialized={}; SciPy objective={}; native objective={}; turnover={:?}; residual={}",
                previous.len(),
                h.is_some(),
                expected["objective"],
                actual.objective,
                actual.one_way_turnover,
                actual.max_constraint_violation
            );
        }
    }

    #[test]
    fn opt_long_only_controls_turnover_and_infeasibility() {
        let real = real();
        let mut controls = controls();
        let initial = solve_long_only_controls(&input(real, &controls, None)).unwrap();
        let previous_book = initial.weights.as_slice();
        controls.one_way_turnover_limit = 0.0;
        eprintln!(
            "zero-turnover prior sum={:.17e}, cash={:.17e}, native tolerance={:.17e}, initial violation={:.17e}",
            previous_book.iter().sum::<f64>(),
            (1.0 - previous_book.iter().sum::<f64>()).abs(),
            controls.solver.tolerance,
            initial.max_constraint_violation
        );
        let request = input(real, &controls, Some(previous_book));
        std::fs::create_dir_all(".artifacts/verification/full-period-opt-consumer").unwrap();
        std::fs::write(
            ".artifacts/verification/full-period-opt-consumer/zero-turnover-request.json",
            serde_json::to_vec(&reference_request(&request)).unwrap(),
        )
        .unwrap();
        let actual = solve_long_only_controls(&request)
            .expect("zero turnover retains the prior feasible portfolio");
        for (w, h) in actual.weights.iter().zip(previous_book) {
            assert_eq!(w.to_bits(), h.to_bits());
        }
        assert_eq!(actual.iterations, 0);
        assert!(actual.one_way_turnover.unwrap() <= controls.solver.tolerance);
        let zero_positions = vec![0.0; previous_book.len()];
        for positions in [real.universe.benchmark().unit_weights(), &zero_positions] {
            let mut changed = input(real, &controls, Some(previous_book));
            changed.target_positions = positions;
            let retained = solve_long_only_controls(&changed).unwrap();
            assert_eq!(retained.iterations, 0);
            assert!(
                retained
                    .weights
                    .iter()
                    .zip(previous_book)
                    .all(|(w, h)| w.to_bits() == h.to_bits())
            );
            assert_ne!(retained.objective.to_bits(), actual.objective.to_bits());
        }
        assert!(matches!(
            solve_long_only_controls(&input(real, &controls, Some(&zero_positions))),
            Err(FeasibilityError::InfeasibleSet { .. })
        ));
        let deployment = solve_long_only_controls(&input(real, &controls, None)).unwrap();
        assert!(deployment.iterations > 0);
        assert_eq!(deployment.weights, initial.weights);
        assert!(initial.style_active[0].1.abs() > 1e-6);
        controls.style_active_bound = 0.0;
        assert!(matches!(
            solve_long_only_controls(&input(real, &controls, Some(previous_book))),
            Err(FeasibilityError::InfeasibleSet { .. })
        ));
        controls.style_active_bound = 0.1;
        // Allocation scenarios use unchanged genuine observations and real
        // owner-derived holdings; only the declared cash allocation varies.
        let cash_held: Vec<f64> = previous_book.iter().map(|v| 0.9 * v).collect();
        controls.one_way_turnover_limit = 0.101;
        let actual = solve_long_only_controls(&input(real, &controls, Some(&cash_held)))
            .expect("cash-funded rebalance");
        assert!(actual.one_way_turnover.unwrap() >= 0.1 - 1e-10);
        assert!(actual.one_way_turnover.unwrap() <= 0.101 + controls.solver.tolerance);
        controls.one_way_turnover_limit = 0.075;
        assert!(matches!(
            solve_long_only_controls(&input(real, &controls, Some(&cash_held))),
            Err(FeasibilityError::InfeasibleSet { .. })
        ));
        controls.one_way_turnover_limit = 0.01;
        controls.position_tracking_penalty = 10.0;
        let mut changing = input(real, &controls, Some(previous_book));
        changing.target_positions = real.universe.benchmark().unit_weights();
        let capped = solve_long_only_controls(&changing).expect("binding hard turnover cap");
        assert!(capped.one_way_turnover.unwrap() > 0.0099);
        assert!(capped.one_way_turnover.unwrap() <= 0.01 + controls.solver.tolerance);
        let expected = scipy_reference(&changing);
        let weight_error = capped
            .weights
            .iter()
            .zip(expected["weights"].as_array().unwrap())
            .map(|(w, r)| (w - r.as_f64().unwrap()).abs())
            .fold(0.0, f64::max);
        let objective_error = (capped.objective - expected["objective"].as_f64().unwrap()).abs();
        assert!(weight_error <= 1e-6);
        assert!(objective_error <= 1e-8);
        std::fs::write(
            ".artifacts/verification/full-period-opt-consumer/binding-turnover-native.json",
            serde_json::to_vec(&serde_json::json!({"input":reference_request(&changing),
                "weights":capped.weights,"objective":capped.objective,
                "one_way_turnover":capped.one_way_turnover,"iterations":capped.iterations,
                "native_residual":capped.max_constraint_violation,"reference":expected,
                "weight_error":weight_error,"objective_error":objective_error}))
            .unwrap(),
        )
        .unwrap();
        controls.max_position = 0.5 / previous_book.len() as f64;
        assert!(matches!(
            solve_long_only_controls(&input(real, &controls, None)),
            Err(FeasibilityError::InfeasibleSet { .. })
        ));
    }

    #[test]
    fn opt_positions_retained_turnover_real() {
        let real = real();
        let saved: serde_json::Value = serde_json::from_slice(
            &std::fs::read(".artifacts/verification/full-period-opt-consumer/binding-turnover-original-prior.json")
                .expect("retained genuine failing request"),
        ).unwrap();
        let previous: Vec<f64> = saved["previous"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let mut c = controls();
        c.one_way_turnover_limit = 0.0;
        // Reacquire all Data/Risk owners. The archive supplies only the old
        // solved book; authenticate its complete ordered numerical basis.
        assert_eq!(reference_request(&input(real, &c, Some(&previous))), saved);
        c.one_way_turnover_limit = 0.01;
        c.position_tracking_penalty = 10.0;
        let mut request = input(real, &c, Some(&previous));
        request.target_positions = real.universe.benchmark().unit_weights();
        let actual = solve_long_only_controls(&request).expect("original binding-turnover request");
        let expected = scipy_reference(&request);
        let weight_error = actual
            .weights
            .iter()
            .zip(expected["weights"].as_array().unwrap())
            .map(|(w, r)| (w - r.as_f64().unwrap()).abs())
            .fold(0.0, f64::max);
        let objective_error = (actual.objective - expected["objective"].as_f64().unwrap()).abs();
        assert!(weight_error <= 1e-6);
        assert!(objective_error <= 1e-8);
        assert!(actual.one_way_turnover.unwrap() > 0.0099);
        assert!(actual.one_way_turnover.unwrap() <= 0.01 + c.solver.tolerance);
        std::fs::write(
            ".artifacts/verification/full-period-opt-consumer/binding-turnover-retained-native.json",
            serde_json::to_vec(&serde_json::json!({"input":reference_request(&request),
                "weights":actual.weights,"objective":actual.objective,
                "one_way_turnover":actual.one_way_turnover,"iterations":actual.iterations,
                "native_residual":actual.max_constraint_violation,"reference":expected,
                "weight_error":weight_error,"objective_error":objective_error})).unwrap(),
        ).unwrap();
    }

    #[test]
    fn opt_long_only_controls_owner_and_resource_rejection() {
        let real = real();
        let controls = controls();
        let mut request = input(real, &controls, None);
        let actual = solve_long_only_controls(&request).unwrap();
        request.max_task_allocation_bytes = actual.allocation_bytes;
        assert!(solve_long_only_controls(&request).is_ok());
        request.max_task_allocation_bytes -= 1;
        assert!(matches!(
            solve_long_only_controls(&request),
            Err(FeasibilityError::ResourceLimit { .. })
        ));
        request.max_task_allocation_bytes = 256 * 1024 * 1024;
        let mut foreign = real.covariance.clone();
        let mut mutated = foreign.covariance.as_slice().to_vec();
        mutated[0] += 0.01;
        foreign.covariance = CovarianceMatrix::try_new(foreign.covariance.dim(), mutated).unwrap();
        request.covariance = &foreign;
        assert!(solve_long_only_controls(&request).is_err());
        request.covariance = &real.covariance;
        let mut reversed = request.asset_keys.to_vec();
        reversed.reverse();
        request.asset_keys = &reversed;
        assert!(solve_long_only_controls(&request).is_err());
        request.asset_keys = &real.covariance.asset_keys;
        let mut corrupt_scores = real.scores.clone();
        corrupt_scores[0] = f64::NAN;
        request.target_positions = &corrupt_scores;
        assert!(matches!(
            solve_long_only_controls(&request),
            Err(FeasibilityError::Declaration { .. })
        ));
    }
}
