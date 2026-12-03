//! Pre-allocation bound for the pinned diagonal-P, linear-cone QDLDL graph.
use super::*;

pub(super) struct Plan {
    variables: usize,
    rows: usize,
    entries: usize,
    owners: usize,
    cap: usize,
}

pub(super) struct FactorizationBound {
    pub bytes: usize,
    pub kkt_entries: usize,
    pub factor_entries: usize,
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
        let variables = checked_add(checked_mul(n, 1 + p)?, t)?;
        let rows = checked_add(
            checked_add(checked_add(1, t)?, checked_mul(2, n)?)?,
            checked_add(2 * groups + 2 * k, checked_mul(p, checked_add(2 * n, 1)?)?)?,
        )?;
        let a_entries = checked_add(checked_mul(n, checked_add(t, 5 + 2 * k + 5 * p)?)?, t)?;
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

    pub(super) fn new(
        input: &ControlInput<'_>,
        covariance: &CompactCovarianceView,
        groups: usize,
        support_bytes: usize,
    ) -> Result<Self, FeasibilityError> {
        if size_of::<usize>() != 8 {
            return Err(invalid(
                "compact Opt allocation contract requires a 64-bit target",
            ));
        }
        let n = covariance.asset_keys().len();
        let t = covariance.rows();
        let k = input.neutrality.styles.names().len();
        let p = usize::from(input.previous_weights.is_some());
        let variables = checked_add(checked_mul(n, 1 + p)?, t)?;
        let rows = checked_add(
            checked_add(checked_add(1, t)?, checked_mul(2, n)?)?,
            checked_add(2 * groups + 2 * k, p * (2 * n + 1))?,
        )?;
        let a_entries = checked_add(checked_mul(n, checked_add(t, 5 + 2 * k + 5 * p)?)?, t)?;
        let entries = checked_add(checked_add(variables, rows)?, a_entries)?;
        let mut owners = support_bytes;
        for bytes in [
            covariance
                .logical_owner_bytes()
                .map_err(|e| invalid(e.to_string()))?,
            input
                .neutrality
                .industries
                .logical_owner_bytes()
                .map_err(|e| invalid(e.to_string()))?,
            input
                .neutrality
                .benchmark
                .logical_owner_bytes()
                .map_err(|e| invalid(e.to_string()))?,
            checked_mul(input.neutrality.styles.values().len(), 8)?,
            // Borrowed full-axis values, mappings, both raw/effective reporting
            // stages, active values, group output and scalar metadata.
            checked_mul(input.asset_keys.len(), 32 * 8)?,
            checked_mul(groups + k + 1, 256)?,
            4096,
        ] {
            owners = checked_add(owners, bytes)?;
        }
        for text in input
            .neutrality
            .styles
            .names()
            .iter()
            .chain(input.neutrality.styles.source_fingerprints())
        {
            // Borrowed backing, exposure validation/projection, and both
            // raw/effective output labels coexist during finalization.
            owners = checked_add(owners, checked_add(checked_mul(text.len(), 4)?, 64)?)?;
        }
        for text in input.neutrality.industries.industries() {
            owners = checked_add(owners, checked_mul(text.len(), 3)?)?;
        }
        let plan = Self {
            variables,
            rows,
            entries,
            owners,
            cap: input.max_task_allocation_bytes,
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

/// Structural admission witness only: genuine dated industry labels determine
/// the unchanged projected A pattern. No objective, score, holding or numeric
/// coefficient is constructed and no portfolio solver is called.
#[cfg(test)]
pub fn projected_pattern_allocation(
    industries: &[String],
    t: usize,
    k: usize,
    previous: bool,
    owners: usize,
    cap: usize,
) -> Result<serde_json::Value, FeasibilityError> {
    let groups: std::collections::BTreeSet<_> = industries.iter().collect();
    if industries.is_empty() || groups.len() > 512 || k != 7 || t != 60 {
        return Err(invalid("invalid genuine allocation pattern dimensions"));
    }
    let group_rows: std::collections::BTreeMap<_, _> = groups
        .into_iter()
        .enumerate()
        .map(|(row, name)| (name, row))
        .collect();
    let n = industries.len();
    let g = group_rows.len();
    let p = usize::from(previous);
    let plan = Plan::projected([n, t, k, g, p], owners, cap)?;
    let ordinary = n * (1 + p);
    let lower = 1 + t;
    let upper = lower + n;
    let industry_start = upper + n;
    let style_start = industry_start + 2 * g;
    let absolute_start = style_start + 2 * k;
    let dim = plan.variables + plan.rows;
    // Assemble only the upper KKT adjacency. Every diagonal and explicit zero
    // slot is retained, as in factorization() and controls_projected.rs.
    let mut columns = vec![Vec::new(); dim];
    for column in 0..plan.variables {
        let mut push = |row: usize| columns[plan.variables + row].push(column);
        if column < n {
            push(0);
            for r in 0..t {
                push(1 + r);
            }
            push(lower + column);
            push(upper + column);
            let group = group_rows[&industries[column]];
            push(industry_start + 2 * group);
            push(industry_start + 2 * group + 1);
            for j in 0..k {
                push(style_start + 2 * j);
                push(style_start + 2 * j + 1);
            }
            if previous {
                push(absolute_start + 2 * column);
                push(absolute_start + 2 * column + 1);
            }
        } else if column < ordinary {
            let j = column - n;
            push(absolute_start + 2 * j);
            push(absolute_start + 2 * j + 1);
            push(plan.rows - 1);
        } else {
            push(column - ordinary + 1);
        }
    }
    let mut colptr = Vec::with_capacity(dim + 1);
    let mut rowval = Vec::with_capacity(plan.entries);
    colptr.push(0);
    for (column, mut rows) in columns.into_iter().enumerate() {
        rowval.append(&mut rows);
        rowval.push(column);
        colptr.push(rowval.len());
    }
    if rowval.len() != plan.entries {
        return Err(invalid("genuine projected pattern count differs"));
    }
    let mut control = amd::Control::default();
    control.dense *= 1.5;
    let (_, _, info) = amd::order(dim, &colptr, &rowval, &control)
        .map_err(|e| invalid(format!("genuine pattern AMD: {e:?}")))?;
    let required = plan.before_factorization(info.lnz)?;
    Ok(
        serde_json::json!({"assets":n,"returns":t,"styles":k,"groups":g,
        "previous_pattern":previous,"variables":plan.variables,"rows":plan.rows,
        "kkt_entries":plan.entries,"factor_entries":info.lnz,"owners":owners,
        "required":required,"grant":cap,"margin":cap-required,
        "qualification":"genuine industry mapping, structural AMD only; no portfolio solve"}),
    )
}
