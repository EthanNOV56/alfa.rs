//! Pre-allocation `amd` factorization fill bound for projected diagonal-P linear-cone QDLDL graphs.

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
