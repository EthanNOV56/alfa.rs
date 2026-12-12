//! Projected long-only active-risk, tracking, and L1-turnover controlled QP (ADR-013).
//!
//! Solves over the sealed E/B/H projection using compact factorized covariance,
//! pre-allocation `amd` factorization fill bounds, and the
//! shared linearly constrained convex QP runner in `crate::qp`.

use std::collections::BTreeSet;

use clarabel::algebra::CscMatrix;
use clarabel::solver::SolverStatus;

use alfars_contracts::market::data_views::{
    DailyReturnView, DailyStyleProjectionView, TerminationNoticeView,
};
use alfars_risk::{CompactCovarianceView, DailyStyleReport};

use crate::error::FeasibilityError;
use crate::numerics::clean_numerical_zero_weights;
use crate::qp::{
    ClarabelSolverDeclaration, LinearQpSettings, SparseFactorCheck, build_linear_cones,
    solve_linear_qp,
};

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

pub struct ProjectedLongOnlyControlInput<'a> {
    pub termination_notices: Option<&'a dyn TerminationNoticeView>,
    pub projection: &'a dyn DailyStyleProjectionView,
    pub styles: &'a DailyStyleReport,
    pub covariance_source: &'a dyn DailyReturnView,
    pub covariance: &'a CompactCovarianceView,
    pub target_positions: &'a [f64],
    pub previous_weights: Option<&'a [f64]>,
    pub controls: &'a LongOnlyControls,
    pub max_task_allocation_bytes: usize,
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

struct Layout {
    covariance_rows: Vec<usize>,
    covariance_index: Vec<usize>,
    variable: Vec<usize>,
    fixed: Vec<Option<f64>>,
    group: Vec<Option<usize>>,
    groups: Vec<String>,
    owners: usize,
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

fn add(a: usize, b: usize) -> Result<usize, FeasibilityError> {
    a.checked_add(b)
        .ok_or_else(|| invalid("projected Opt allocation overflow"))
}

fn mul(a: usize, b: usize) -> Result<usize, FeasibilityError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("projected Opt allocation overflow"))
}

fn admit(bytes: usize, cap: usize) -> Result<usize, FeasibilityError> {
    if bytes > cap {
        return Err(FeasibilityError::ResourceLimit {
            requested: bytes,
            limit: cap,
            stage: "projected Opt owners and mappings".into(),
        });
    }
    Ok(bytes)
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
    c.solver.validate()?;
    if c.max_position > 1.0 || c.one_way_turnover_limit > 1.0 || c.industry_active_bound > 1.0 {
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

fn prepare(input: &ProjectedLongOnlyControlInput<'_>) -> Result<Layout, FeasibilityError> {
    let projection = input.projection;
    let styles = input.styles;
    let covariance = input.covariance;
    let returns = input.covariance_source;
    let n = styles.asset_keys().len();
    let k = styles.style_names().len();
    if n == 0 || k == 0 || k > 128 || projection.eligible_rows().len() < 2 {
        return Err(invalid(
            "projected Opt requires a nonempty style owner (1 <= k <= 128) and eligible population",
        ));
    }
    if styles.declaration().descriptors.len() != k {
        return Err(invalid(
            "projected Opt style declaration descriptor count differs from style names",
        ));
    }
    let mut owners = add(
        projection.estimated_allocation_bytes(),
        styles.estimated_allocation_bytes(),
    )?;
    if let Some(source) = input.termination_notices {
        owners = add(owners, source.estimated_allocation_bytes())?;
    }
    for bytes in [
        returns
            .logical_owner_bytes()
            .map_err(|e| invalid(e.to_string()))?,
        covariance
            .logical_owner_bytes()
            .map_err(|e| invalid(e.to_string()))?,
        // Borrowed desired/carried holdings, masks/maps, both reporting vectors and
        // group/style coefficient workspaces coexist with the sparse solver.
        mul(n, add(mul(k, 32)?, 512)?)?,
        mul(covariance.rows(), 32)?,
        16384,
    ] {
        owners = add(owners, bytes)?;
    }
    for label in projection
        .industries_view()
        .industries()
        .iter()
        .chain(styles.style_names())
    {
        owners = add(owners, add(mul(label.len(), 4)?, 128)?)?;
    }
    admit(owners, input.max_task_allocation_bytes)?;
    if let Some(source) = input.termination_notices {
        source.validate().map_err(|e| invalid(e.to_string()))?;
    }
    let as_of_day = covariance
        .at()
        .trading_date_in(styles.declaration().market_tz)
        .map_err(|e| invalid(e.to_string()))?;
    let covariance_rows = styles
        .covariance_rows(projection)
        .map_err(|e| invalid(e.to_string()))?;
    if covariance_rows.is_empty()
        || projection.industries_view().as_of() != as_of_day
        || returns.parent_fingerprint() != Some(projection.fingerprint())
        || returns.rebalance_at() != styles.at()
        || covariance.at() != styles.at()
        || returns.dates().last().copied() != Some(styles.observation_end())
        || covariance.input_fingerprint() != returns.fingerprint()
        || covariance.rows() != returns.dates().len()
        || returns.asset_keys() != covariance.asset_keys()
        || returns
            .asset_keys()
            .iter()
            .copied()
            .ne(covariance_rows.iter().map(|&i| styles.asset_keys()[i]))
        || projection.benchmark_weights().len() != n
        || projection.age_eligible().len() != n
        || input.target_positions.len() != n
    {
        return Err(invalid(
            "projected Opt Data/Risk parent, date or ordered axis differs",
        ));
    }
    returns
        .validate_owner()
        .map_err(|e| invalid(e.to_string()))?;
    covariance
        .validate_owner()
        .map_err(|e| invalid(e.to_string()))?;
    validate_controls(input.controls, n, input.previous_weights)?;
    if let Some(h) = input.previous_weights {
        if h.iter()
            .enumerate()
            .filter_map(|(i, &w)| (w != 0.0).then_some(i))
            .ne(projection.held_rows().iter().copied())
        {
            return Err(invalid(
                "projected Opt carried weights differ from held dependency support",
            ));
        }
    } else if !projection.held_rows().is_empty() {
        return Err(invalid(
            "projected Opt initial deployment requires an empty held set",
        ));
    }
    for (i, &position) in input.target_positions.iter().enumerate() {
        let eligible = projection.eligible_rows().binary_search(&i).is_ok();
        if !position.is_finite() || (!eligible && position != 0.0) {
            return Err(invalid(
                "projected Opt positions must be finite and zero outside eligibility",
            ));
        }
    }
    let industries = projection.industries_view().industries();
    if industries.len() != projection.industry_rows().len() {
        return Err(invalid("projected Opt industry row map differs"));
    }
    let groups: Vec<_> = industries
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if groups.len() > 512 {
        return Err(invalid("controlled Opt supports at most 512 industries"));
    }
    let mut group = vec![None; n];
    for (&row, industry) in projection.industry_rows().iter().zip(industries) {
        let slot = group
            .get_mut(row)
            .ok_or_else(|| invalid("projected Opt industry row index out of bounds"))?;
        *slot = Some(
            groups
                .binary_search(industry)
                .map_err(|_| invalid("projected industry mapping differs"))?,
        );
    }
    let mut covariance_index = vec![usize::MAX; n];
    for (j, &i) in covariance_rows.iter().enumerate() {
        covariance_index[i] = j;
    }
    let mut fixed = vec![None; n];
    let mut variable = Vec::new();
    let benchmark = projection.benchmark_weights();
    for i in 0..n {
        let eligible =
            projection.eligible_rows().binary_search(&i).is_ok() && projection.age_eligible()[i];
        let complete = covariance_index[i] != usize::MAX;
        let restricted = input
            .termination_notices
            .map(|source| {
                source.blocks(
                    &projection.observations_view().symbols()[i],
                    projection.observations_view().at(),
                )
            })
            .transpose()
            .map_err(|e| invalid(e.to_string()))?
            .unwrap_or(false);
        if group[i].is_none() {
            if benchmark[i] != 0.0 || input.previous_weights.is_some_and(|h| h[i] != 0.0) {
                return Err(invalid(
                    "projected Opt benchmark or holding has no dated industry",
                ));
            }
            fixed[i] = Some(0.0);
        } else if restricted || !eligible {
            fixed[i] = Some(0.0);
        } else if !complete {
            fixed[i] = Some(benchmark[i]);
        } else {
            variable.push(i);
        }
        if !complete && fixed[i] != Some(benchmark[i]) {
            return Err(invalid(
                "projected Opt unavailable style has nonzero fixed active exposure",
            ));
        }
        if fixed[i].is_some_and(|w| w > input.controls.max_position) {
            return Err(infeasible("projected Opt fixed target exceeds stock cap"));
        }
    }
    Ok(Layout {
        covariance_rows,
        covariance_index,
        variable,
        fixed,
        group,
        groups,
        owners,
    })
}

/// Solve the projected long-only active-risk + tracking + L1-turnover linearly constrained
/// convex QP over the sealed E/B/H projection using compact factorized covariance and
/// pre-allocation `amd` QDLDL factorization fill bounds.
pub fn solve_projected_long_only_controls(
    input: &ProjectedLongOnlyControlInput<'_>,
) -> Result<LongOnlyControlOutput, FeasibilityError> {
    let layout = prepare(input)?;
    if input.controls.one_way_turnover_limit == 0.0
        && let Some(previous) = input.previous_weights
    {
        return report(input, &layout, previous.to_vec(), 0, layout.owners);
    }
    if layout.variable.is_empty() {
        let weights = layout
            .fixed
            .iter()
            .map(|w| w.ok_or_else(|| invalid("projected Opt fully fixed axis missing target")))
            .collect::<Result<Vec<_>, _>>()?;
        return report(input, &layout, weights, 0, layout.owners);
    }
    let n = layout.variable.len();
    let t = input.covariance.rows();
    let nc = layout.covariance_rows.len();
    let k = input.styles.style_names().len();
    let g = layout.groups.len();
    let previous = input.previous_weights;
    let controls = input.controls;
    let owner = input.covariance;
    let benchmark = input.projection.benchmark_weights();
    let p = usize::from(previous.is_some());
    let plan = fill_bound::Plan::projected(
        [n, t, k, g, p],
        layout.owners,
        input.max_task_allocation_bytes,
    )?;
    let ordinary = n * (1 + p);
    let variables = ordinary + t;
    let lower = 1 + t;
    let upper = lower + n;
    let industry_start = upper + n;
    let style_start = industry_start + 2 * g;
    let absolute_start = style_start + 2 * k;
    let rows = absolute_start + p * (2 * n + 1);
    let mut p_ptr = Vec::with_capacity(variables + 1);
    let mut p_rows = Vec::with_capacity(n + t);
    let mut p_values = Vec::with_capacity(n + t);
    p_ptr.push(0);
    for j in 0..variables {
        if j < n || j >= ordinary {
            p_rows.push(j);
            p_values.push(if j < n {
                controls.risk_aversion * owner.diagonal() + controls.position_tracking_penalty
            } else {
                controls.risk_aversion * owner.scale()
            });
        }
        p_ptr.push(p_rows.len());
    }
    let mut q = vec![controls.turnover_penalty; variables];
    q[ordinary..].fill(0.0);
    for (j, &i) in layout.variable.iter().enumerate() {
        q[j] = -controls.risk_aversion * owner.diagonal() * benchmark[i]
            - controls.position_tracking_penalty * input.target_positions[i];
    }
    let mut rhs = vec![0.0; rows];
    rhs[0] = 1.0 - layout.fixed.iter().flatten().sum::<f64>();
    // Keep every complete fixed row in the return projection. Dropping R_F
    // would erase its covariance cross terms with the variable holdings.
    for (r, centered) in owner.centered().chunks_exact(nc).enumerate() {
        rhs[1 + r] = centered
            .iter()
            .zip(&layout.covariance_rows)
            .map(|(value, &i)| value * (benchmark[i] - layout.fixed[i].unwrap_or(0.0)))
            .sum();
    }
    rhs[upper..upper + n].fill(controls.max_position);
    let mut group_targets = vec![0.0; g];
    for (i, group) in layout.group.iter().enumerate() {
        if let Some(group) = group {
            group_targets[*group] += benchmark[i] - layout.fixed[i].unwrap_or(0.0);
        }
    }
    for (j, target) in group_targets.into_iter().enumerate() {
        rhs[industry_start + 2 * j] = target + controls.industry_active_bound;
        rhs[industry_start + 2 * j + 1] = -target + controls.industry_active_bound;
    }
    for j in 0..k {
        let mut target = 0.0_f64;
        for &i in &layout.covariance_rows {
            let style_val = input
                .styles
                .values()
                .get(i * k + j)
                .copied()
                .flatten()
                .ok_or_else(|| invalid("projected Opt missing style value on covariance row"))?;
            target += style_val * (benchmark[i] - layout.fixed[i].unwrap_or(0.0));
        }
        rhs[style_start + 2 * j] = target + controls.style_active_bound;
        rhs[style_start + 2 * j + 1] = -target + controls.style_active_bound;
    }
    if let Some(h) = previous {
        for (j, &i) in layout.variable.iter().enumerate() {
            rhs[absolute_start + 2 * j] = h[i];
            rhs[absolute_start + 2 * j + 1] = -h[i];
        }
        let fixed_trades: f64 = layout
            .fixed
            .iter()
            .zip(h)
            .filter_map(|(w, h)| w.map(|w| (w - h).abs()))
            .sum();
        rhs[rows - 1] = 2.0 * controls.one_way_turnover_limit
            - (1.0 - h.iter().sum::<f64>()).abs()
            - fixed_trades;
        if rhs[rows - 1] < -2.0 * controls.solver.tolerance {
            return Err(infeasible(
                "projected Opt fixed trades exceed the turnover budget",
            ));
        }
    }
    let entries = n * (t + 5 + 2 * k + 5 * p) + t;
    let mut a_ptr = Vec::with_capacity(variables + 1);
    let mut a_rows = Vec::with_capacity(entries);
    let mut a_values = Vec::with_capacity(entries);
    a_ptr.push(0);
    for column in 0..variables {
        let mut push = |row, value| {
            a_rows.push(row);
            a_values.push(value);
        };
        if column < n {
            let i = layout.variable[column];
            push(0, 1.0);
            for r in 0..t {
                push(1 + r, owner.centered()[r * nc + layout.covariance_index[i]]);
            }
            push(lower + column, -1.0);
            push(upper + column, 1.0);
            let group = layout.group[i]
                .ok_or_else(|| invalid("projected Opt variable asset missing industry group"))?;
            push(industry_start + 2 * group, 1.0);
            push(industry_start + 2 * group + 1, -1.0);
            for j in 0..k {
                let value = input
                    .styles
                    .values()
                    .get(i * k + j)
                    .copied()
                    .flatten()
                    .ok_or_else(|| {
                        invalid("projected Opt missing style value on variable asset")
                    })?;
                push(style_start + 2 * j, value);
                push(style_start + 2 * j + 1, -value);
            }
            if previous.is_some() {
                push(absolute_start + 2 * column, 1.0);
                push(absolute_start + 2 * column + 1, -1.0);
            }
        } else if column < ordinary {
            let j = column - n;
            push(absolute_start + 2 * j, -1.0);
            push(absolute_start + 2 * j + 1, -1.0);
            push(rows - 1, 1.0);
        } else {
            push(column - ordinary + 1, -1.0);
        }
        a_ptr.push(a_rows.len());
    }
    if p_values
        .iter()
        .chain(&q)
        .chain(&rhs)
        .chain(&a_values)
        .any(|v| !v.is_finite())
    {
        return Err(invalid("projected Opt constructed a nonfinite coefficient"));
    }
    let p_mat = CscMatrix::new(variables, variables, p_ptr, p_rows, p_values);
    let a_mat = CscMatrix::new(rows, variables, a_ptr, a_rows, a_values);
    let bound = plan.factorization(&p_mat, &a_mat)?;
    let cones = build_linear_cones(lower, rows - lower);
    let tolerance = controls.solver.tolerance * 0.01;
    let settings = LinearQpSettings {
        max_iterations: controls.solver.max_iterations as u32,
        tol_feas: tolerance,
        tol_gap_abs: tolerance.min(1e-15),
        tol_gap_rel: tolerance.min(1e-15),
        presolve_enable: Some(false),
        input_sparse_dropzeros: Some(false),
        static_regularization_constant: Some(1e-10),
    }
    .build()?;
    let solved = solve_linear_qp(
        &p_mat,
        &q,
        &a_mat,
        &rhs,
        &cones,
        settings,
        Some(SparseFactorCheck {
            expected_kkt_entries: bound.kkt_entries,
            max_factor_entries: bound.factor_entries,
        }),
    )?;
    if solved.status != SolverStatus::Solved {
        return Err(infeasible(format!(
            "projected Opt status {:?}; iterations={}; primal={}; dual={}",
            solved.status, solved.iterations, solved.r_prim, solved.r_dual
        )));
    }
    let mut weights: Vec<_> = layout.fixed.iter().map(|w| w.unwrap_or(0.0)).collect();
    for (j, &i) in layout.variable.iter().enumerate() {
        weights[i] = solved.x[j];
    }
    let LongOnlyControlOutput { mut weights, .. } =
        report(input, &layout, weights, solved.iterations, bound.bytes)?;
    let mut variable_weights: Vec<_> = layout.variable.iter().map(|&i| weights[i]).collect();
    let (count, mass) =
        clean_numerical_zero_weights(&mut variable_weights, controls.solver.tolerance)?;
    for (&i, w) in layout.variable.iter().zip(variable_weights) {
        weights[i] = w;
    }
    let mut output = report(input, &layout, weights, solved.iterations, bound.bytes)?;
    output.numerical_zero_count = count;
    output.numerical_zero_mass = mass;
    Ok(output)
}

fn report(
    input: &ProjectedLongOnlyControlInput<'_>,
    layout: &Layout,
    weights: Vec<f64>,
    iterations: usize,
    allocation_bytes: usize,
) -> Result<LongOnlyControlOutput, FeasibilityError> {
    let c = input.controls;
    let benchmark = input.projection.benchmark_weights();
    let k = input.styles.style_names().len();
    if weights.len() != benchmark.len() || weights.iter().any(|w| !w.is_finite()) {
        return Err(infeasible("projected Opt returned invalid weights"));
    }
    if layout
        .fixed
        .iter()
        .zip(&weights)
        .any(|(f, w)| f.is_some_and(|f| f.to_bits() != w.to_bits()))
    {
        return Err(infeasible("projected Opt changed an exact fixed target"));
    }
    let active: Vec<_> = weights.iter().zip(benchmark).map(|(w, b)| w - b).collect();
    let mut industry_active: Vec<_> = layout
        .groups
        .iter()
        .map(|name| (name.clone(), 0.0))
        .collect();
    for (i, group) in layout.group.iter().enumerate() {
        if let Some(group) = group {
            industry_active[*group].1 += active[i];
        }
    }
    let mut style_active = Vec::with_capacity(k);
    for (j, name) in input.styles.style_names().iter().enumerate() {
        let mut exposure = 0.0_f64;
        for &i in &layout.covariance_rows {
            let style_val = input
                .styles
                .values()
                .get(i * k + j)
                .copied()
                .flatten()
                .ok_or_else(|| invalid("projected Opt missing style value during report"))?;
            exposure += style_val * active[i];
        }
        style_active.push((name.clone(), exposure));
    }
    let traded = input.previous_weights.map(|h| {
        weights
            .iter()
            .zip(h)
            .map(|(w, h)| (w - h).abs())
            .sum::<f64>()
    });
    let one_way_turnover = input
        .previous_weights
        .zip(traded)
        .map(|(h, traded)| 0.5 * (traded + (1.0 - h.iter().sum::<f64>()).abs()));
    let mut violation = (weights.iter().sum::<f64>() - 1.0).abs();
    for w in &weights {
        violation = violation.max(-w).max(w - c.max_position);
    }
    for (_, value) in &industry_active {
        violation = violation.max(value.abs() - c.industry_active_bound);
    }
    for (_, value) in &style_active {
        violation = violation.max(value.abs() - c.style_active_bound);
    }
    if let Some(value) = one_way_turnover {
        violation = violation.max(value - c.one_way_turnover_limit);
    }
    if violation > c.solver.tolerance {
        return Err(infeasible(format!(
            "projected Opt recomputed constraint violation {violation}"
        )));
    }
    let compact_active: Vec<_> = layout.covariance_rows.iter().map(|&i| active[i]).collect();
    let variance = input
        .covariance
        .quadratic(&compact_active)
        .map_err(|e| invalid(e.to_string()))?;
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
        return Err(infeasible("projected Opt objective is nonfinite"));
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

/// Pre-allocation `amd` factorization fill bound for projected diagonal-P linear-cone QDLDL graphs.
mod fill_bound {
    use clarabel::algebra::CscMatrix;

    use crate::error::FeasibilityError;

    pub(super) struct Plan {
        variables: usize,
        rows: usize,
        entries: usize,
        owners: usize,
        cap: usize,
    }

    pub(super) struct FactorizationBound {
        pub(super) bytes: usize,
        pub(super) kkt_entries: usize,
        pub(super) factor_entries: usize,
    }

    fn invalid(reason: impl Into<String>) -> FeasibilityError {
        FeasibilityError::Declaration {
            reason: reason.into(),
        }
    }

    fn checked_add(a: usize, b: usize) -> Result<usize, FeasibilityError> {
        a.checked_add(b)
            .ok_or_else(|| invalid("compact Opt allocation overflow"))
    }

    fn checked_mul(a: usize, b: usize) -> Result<usize, FeasibilityError> {
        a.checked_mul(b)
            .ok_or_else(|| invalid("compact Opt allocation overflow"))
    }

    impl Plan {
        pub(super) fn projected(
            counts: [usize; 5],
            owners: usize,
            cap: usize,
        ) -> Result<Self, FeasibilityError> {
            if size_of::<usize>() != 8 {
                return Err(invalid(
                    "compact Opt allocation contract requires a 64-bit target",
                ));
            }
            let [n, t, k, groups, p] = counts;
            let variables = checked_add(checked_mul(n, checked_add(1, p)?)?, t)?;
            let two_n = checked_mul(2, n)?;
            let active_rows = checked_add(checked_mul(2, groups)?, checked_mul(2, k)?)?;
            let turnover_rows = checked_mul(p, checked_add(two_n, 1)?)?;
            let rows = checked_add(
                checked_add(checked_add(1, t)?, two_n)?,
                checked_add(active_rows, turnover_rows)?,
            )?;
            let per_var_entries = checked_add(
                t,
                checked_add(5, checked_add(checked_mul(2, k)?, checked_mul(5, p)?)?)?,
            )?;
            let a_entries = checked_add(checked_mul(n, per_var_entries)?, t)?;
            let plan = Self {
                variables,
                rows,
                entries: checked_add(checked_add(variables, rows)?, a_entries)?,
                owners,
                cap,
            };
            plan.before_factorization(0)?;
            Ok(plan)
        }

        pub(super) fn before_factorization(
            &self,
            factor_entries: usize,
        ) -> Result<usize, FeasibilityError> {
            let dim = checked_add(self.variables, self.rows)?;
            let graph = checked_add(checked_mul(32, self.entries)?, checked_mul(128, dim)?)?;
            let numeric = checked_add(
                checked_add(checked_mul(64, self.entries)?, checked_mul(128, dim)?)?,
                checked_mul(4, factor_entries)?,
            )?;
            let bytes = checked_add(self.owners, checked_mul(8, graph.max(numeric))?)?;
            if bytes > self.cap {
                return Err(FeasibilityError::ResourceLimit {
                    requested: bytes,
                    limit: self.cap,
                    stage: "compact Opt owners/problem/AMD/QDLDL".into(),
                });
            }
            Ok(bytes)
        }

        pub(super) fn factorization(
            &self,
            p: &CscMatrix<f64>,
            a: &CscMatrix<f64>,
        ) -> Result<FactorizationBound, FeasibilityError> {
            self.before_factorization(0)?;
            let dim = self.variables + self.rows;
            if p.n != self.variables
                || p.m != self.variables
                || a.n != self.variables
                || a.m != self.rows
                || checked_add(dim, a.nzval.len())? != self.entries
                || (0..p.n).any(|col| {
                    p.rowval[p.colptr[col]..p.colptr[col + 1]]
                        .iter()
                        .any(|&row| row != col)
                })
            {
                return Err(invalid(
                    "compact Opt preflight graph differs from diagonal-P contract",
                ));
            }
            let mut colptr = vec![1usize; dim + 1];
            colptr[0] = 0;
            for &row in &a.rowval {
                colptr[self.variables + row + 1] += 1;
            }
            for col in 0..dim {
                colptr[col + 1] += colptr[col];
            }
            let mut rowval = vec![0usize; self.entries];
            let mut next = colptr.clone();
            for col in 0..self.variables {
                rowval[next[col]] = col;
                next[col] += 1;
                for &row in &a.rowval[a.colptr[col]..a.colptr[col + 1]] {
                    let target = self.variables + row;
                    rowval[next[target]] = col;
                    next[target] += 1;
                }
            }
            for col in self.variables..dim {
                rowval[next[col]] = col;
                next[col] += 1;
            }
            if next[..dim] != colptr[1..] {
                return Err(invalid("compact Opt KKT pattern fill differs"));
            }
            drop(next);
            let mut control = amd::Control::default();
            control.dense *= 1.5;
            let (_, _, info) = amd::order(dim, &colptr, &rowval, &control)
                .map_err(|e| invalid(format!("compact Opt AMD preflight: {e:?}")))?;
            if info.n != dim || info.lnz > checked_mul(dim, dim - 1)? / 2 {
                return Err(invalid("compact Opt AMD fill bound is invalid"));
            }
            let bytes = self.before_factorization(info.lnz)?;
            Ok(FactorizationBound {
                bytes,
                kkt_entries: self.entries,
                factor_entries: info.lnz,
            })
        }
    }
}
