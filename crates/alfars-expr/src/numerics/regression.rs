//! Exact rolling multivariate least squares (CR-202 L1; reused by L4).
//!
//! Positional windows over one instrument column. Every fit is built in the
//! exact dyadic integer domain, solved by fraction-free (Bareiss) elimination
//! of the normal equations, and each published output is rounded exactly once
//! from the unrounded coefficients/residuals. Singular designs and windows
//! below the stated minimum produce Missing (NaN), never a ridge, epsilon or
//! pseudo-inverse repair.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy Bareiss elimination and rolling Gram matrix loops"
)]

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

use super::exact::{finite_binary_integer, rounded_f64_from_big_ratio};
use crate::error::FactorError;

/// Exact least-squares fit with an optional intercept.
///
/// `denominator` is returned positive; `numerators[i] / denominator` is the
/// unrounded coefficient of design column `i` (the intercept is column 0 when
/// present). Rounding happens only in [`ExactFit::coefficient`] and
/// [`ExactFit::residual`].
pub(crate) struct ExactFit {
    with_intercept: bool,
    denominator: BigInt,
    numerators: Vec<BigInt>,
}

impl ExactFit {
    fn dimension(&self) -> usize {
        self.numerators.len()
    }

    /// Unrounded coefficient `i`, rounded once to binary64.
    pub(crate) fn coefficient(&self, index: usize) -> f64 {
        debug_assert!(index < self.dimension());
        rounded_f64_from_big_ratio(&self.numerators[index], self.denominator.magnitude(), 0)
    }

    fn design(&self, xs: &[&[f64]], row: usize) -> Vec<BigInt> {
        let mut design = Vec::with_capacity(self.dimension());
        if self.with_intercept {
            design.push(BigInt::one());
        }
        for predictor in xs {
            design.push(finite_binary_integer(predictor[row]));
        }
        design
    }

    /// Exact residual numerator `denominator * y - sum(numerator_i * design_i)`.
    pub(crate) fn residual_numerator(&self, y: &[f64], xs: &[&[f64]], row: usize) -> BigInt {
        let design = self.design(xs, row);
        let mut numerator = &self.denominator * finite_binary_integer(y[row]);
        for (coefficient, value) in self.numerators.iter().zip(&design) {
            numerator -= coefficient * value;
        }
        numerator
    }

    /// Current-row residual rounded once from the unrounded fit.
    pub(crate) fn residual(&self, y: &[f64], xs: &[&[f64]], row: usize) -> f64 {
        let numerator = self.residual_numerator(y, xs, row);
        rounded_f64_from_big_ratio(&numerator, self.denominator.magnitude(), -1074)
    }
}

fn encode_design(xs: &[&[f64]], row: usize, with_intercept: bool) -> Vec<BigInt> {
    let mut design = Vec::with_capacity(xs.len() + usize::from(with_intercept));
    if with_intercept {
        design.push(BigInt::one());
    }
    for predictor in xs {
        design.push(finite_binary_integer(predictor[row]));
    }
    design
}

/// Fraction-free (Bareiss) solve of `matrix * x = rhs`.
///
/// The matrices here are exact normal-equation Gram matrices built from
/// finite binary64 data; they are positive semidefinite, so a nonsingular
/// system has positive leading principal minors and needs no row pivoting.
/// A zero pivot or a zero final pivot means rank deficiency: `None`, never a
/// repair.
fn solve_equations(matrix: &[Vec<BigInt>], rhs: &[BigInt]) -> Option<(BigInt, Vec<BigInt>)> {
    let dimension = rhs.len();
    debug_assert_eq!(matrix.len(), dimension);
    if dimension == 0 {
        return None;
    }
    let mut augmented = Vec::with_capacity(dimension);
    for (row, constant) in matrix.iter().zip(rhs) {
        debug_assert_eq!(row.len(), dimension);
        let mut extended = row.clone();
        extended.push(constant.clone());
        augmented.push(extended);
    }
    let mut previous_pivot = BigInt::one();
    for pivot_index in 0..dimension.saturating_sub(1) {
        if augmented[pivot_index][pivot_index].is_zero() {
            return None;
        }
        let pivot = augmented[pivot_index][pivot_index].clone();
        for row in pivot_index + 1..dimension {
            for column in pivot_index + 1..=dimension {
                let value = &augmented[row][column] * &pivot
                    - &augmented[row][pivot_index] * &augmented[pivot_index][column];
                let (quotient, remainder) = value.div_rem(&previous_pivot);
                debug_assert!(
                    remainder.is_zero(),
                    "fraction-free elimination division must be exact"
                );
                augmented[row][column] = quotient;
            }
        }
        previous_pivot = pivot;
    }
    if augmented[dimension - 1][dimension - 1].is_zero() {
        return None;
    }
    // Back-substitute with integer numerators over one common denominator.
    let mut denominator = BigInt::one();
    let mut numerators = vec![BigInt::zero(); dimension];
    for row in (0..dimension).rev() {
        let pivot = augmented[row][row].clone();
        let mut numerator = &denominator * &augmented[row][dimension];
        for later in row + 1..dimension {
            numerator -= &augmented[row][later] * &numerators[later];
            numerators[later] *= &pivot;
        }
        denominator *= pivot;
        numerators[row] = numerator;
    }
    if denominator.is_negative() {
        denominator = -denominator;
        for numerator in &mut numerators {
            *numerator = -(&*numerator);
        }
    }
    Some((denominator, numerators))
}

/// Exact least-squares fit over the given eligible rows.
///
/// Callers are responsible for eligibility (finite response/predictors,
/// finite positive weights); this function only encodes and solves.
pub(crate) fn solve_rows(
    y: &[f64],
    xs: &[&[f64]],
    rows: &[usize],
    with_intercept: bool,
    weights: Option<&[f64]>,
) -> Option<ExactFit> {
    let dimension = xs.len() + usize::from(with_intercept);
    if rows.len() < dimension {
        return None;
    }
    let mut matrix = vec![vec![BigInt::zero(); dimension]; dimension];
    let mut rhs = vec![BigInt::zero(); dimension];
    for &row in rows {
        let design = encode_design(xs, row, with_intercept);
        let response = finite_binary_integer(y[row]);
        let weight = match weights {
            Some(weights) => {
                debug_assert!(weights[row].is_finite() && weights[row] > 0.0);
                finite_binary_integer(weights[row])
            }
            None => BigInt::one(),
        };
        for left in 0..dimension {
            let weighted = &weight * &design[left];
            rhs[left] += &weighted * &response;
            for right in 0..dimension {
                matrix[left][right] += &weighted * &design[right];
            }
        }
    }
    let (denominator, numerators) = solve_equations(&matrix, &rhs)?;
    Some(ExactFit {
        with_intercept,
        denominator,
        numerators,
    })
}

struct RollingEquations {
    with_intercept: bool,
    matrix: Vec<Vec<BigInt>>,
    rhs: Vec<BigInt>,
    count: usize,
}

impl RollingEquations {
    fn new(regressors: usize, with_intercept: bool) -> Self {
        let dimension = regressors + usize::from(with_intercept);
        Self {
            with_intercept,
            matrix: vec![vec![BigInt::zero(); dimension]; dimension],
            rhs: vec![BigInt::zero(); dimension],
            count: 0,
        }
    }

    fn update(&mut self, y: &[f64], xs: &[&[f64]], row: usize, add: bool) {
        let design = encode_design(xs, row, self.with_intercept);
        let response = finite_binary_integer(y[row]);
        for left in 0..design.len() {
            let response_product = &design[left] * &response;
            if add {
                self.rhs[left] += response_product;
            } else {
                self.rhs[left] -= response_product;
            }
            for right in 0..design.len() {
                let gram = &design[left] * &design[right];
                if add {
                    self.matrix[left][right] += gram;
                } else {
                    self.matrix[left][right] -= gram;
                }
            }
        }
        if add {
            self.count += 1;
        } else {
            self.count -= 1;
        }
    }

    fn solve(&self) -> Option<ExactFit> {
        let (denominator, numerators) = solve_equations(&self.matrix, &self.rhs)?;
        Some(ExactFit {
            with_intercept: self.with_intercept,
            denominator,
            numerators,
        })
    }
}

fn row_eligible(y: &[f64], xs: &[&[f64]], row: usize) -> bool {
    y[row].is_finite() && xs.iter().all(|predictor| predictor[row].is_finite())
}

fn validate_series_inputs(y: &[f64], xs: &[&[f64]], w: usize) -> Result<(), FactorError> {
    if w == 0 {
        return Err(FactorError::ContractViolation {
            detail: "rolling regression requires a positive window".to_string(),
        });
    }
    if xs.is_empty() {
        return Err(FactorError::ContractViolation {
            detail: "rolling regression requires at least one predictor".to_string(),
        });
    }
    for predictor in xs {
        if y.len() != predictor.len() {
            return Err(FactorError::ContractViolation {
                detail: "rolling regression requires identical column lengths".to_string(),
            });
        }
    }
    if y.iter()
        .chain(xs.iter().flat_map(|predictor| predictor.iter()))
        .any(|value| value.is_infinite())
    {
        return Err(FactorError::Numerical {
            detail: "rolling regression private inputs must be finite or Missing".to_string(),
        });
    }
    Ok(())
}

/// `ts_regresi*`: current-row residual from the exact one-shot fit.
pub(crate) fn ts_regresi(y: &[f64], xs: &[&[f64]], w: usize) -> Result<Vec<f64>, FactorError> {
    validate_series_inputs(y, xs, w)?;
    let minimum = xs.len() + 1;
    let mut equations = RollingEquations::new(xs.len(), true);
    let mut output = Vec::with_capacity(y.len());
    for row in 0..y.len() {
        if row_eligible(y, xs, row) {
            equations.update(y, xs, row, true);
        }
        if row >= w && row_eligible(y, xs, row - w) {
            equations.update(y, xs, row - w, false);
        }
        if equations.count < minimum || !row_eligible(y, xs, row) {
            output.push(f64::NAN);
            continue;
        }
        match equations.solve() {
            Some(fit) => output.push(fit.residual(y, xs, row)),
            None => output.push(f64::NAN),
        }
    }
    Ok(output)
}

/// `ts_regbeta2`/`ts_regbeta3`: coefficient of the last data argument (earlier
/// ones are controls). The 1-X `ts_regbeta` spelling is a definition-layer
/// desugar of the existing `ts_ols_slope` and has no kernel here (review M5).
pub(crate) fn ts_regbeta_last(y: &[f64], xs: &[&[f64]], w: usize) -> Result<Vec<f64>, FactorError> {
    validate_series_inputs(y, xs, w)?;
    let minimum = xs.len() + 1;
    let coefficient = xs.len();
    let mut equations = RollingEquations::new(xs.len(), true);
    let mut output = Vec::with_capacity(y.len());
    for row in 0..y.len() {
        if row_eligible(y, xs, row) {
            equations.update(y, xs, row, true);
        }
        if row >= w && row_eligible(y, xs, row - w) {
            equations.update(y, xs, row - w, false);
        }
        if equations.count < minimum {
            output.push(f64::NAN);
            continue;
        }
        match equations.solve() {
            Some(fit) => output.push(fit.coefficient(coefficient)),
            None => output.push(f64::NAN),
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_bits(actual: f64, expected: &str) {
        let expected =
            u64::from_str_radix(expected.trim_start_matches("0x"), 16).expect("hex bits");
        assert_eq!(actual.to_bits(), expected, "got {actual:?}");
    }

    #[test]
    fn cr202_rolling_univariate_matches_fraction_reference() {
        let y = [1.0, 2.0, 3.0, 4.0, 10.0];
        let x = [2.0, 1.0, 4.0, 3.0, 5.0];
        let slope = ts_regbeta_last(&y, &[&x], 5).expect("slope");
        assert_bits(slope[4], "0x3ffccccccccccccd"); // 9/5
        let residual = ts_regresi(&y, &[&x], 5).expect("residual");
        assert_bits(residual[4], "0x4003333333333333"); // 12/5
    }

    #[test]
    fn cr202_rolling_multivariate_matches_fraction_reference() {
        let y = [1.0, 2.0, 4.0, 7.0, 11.0, 16.0];
        let x1 = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0];
        let x2 = [2.0, 1.0, 4.0, 3.0, 5.0, 9.0];
        let beta = ts_regbeta_last(&y, &[&x1, &x2], 6).expect("beta");
        assert_bits(beta[5], "0xbfc0909090909091"); // -11/85
        let residual = ts_regresi(&y, &[&x1, &x2], 6).expect("residual");
        assert_bits(residual[5], "0xbfe1e1e1e1e1e1e2"); // -19/34
        // Positional window: w=4 at row 5 uses rows 2..=5 only.
        let short = ts_regresi(&y, &[&x1, &x2], 4).expect("short");
        assert_bits(short[5], "0xbfbd12e109d12e11"); // -77/678
    }

    #[test]
    fn cr202_rolling_three_x_coefficient_by_hand() {
        let y = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
        let x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let x2 = [2.0, 1.0, 3.0, 1.0, 4.0, 2.0, 5.0, 3.0];
        let x3 = [1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 8.0];
        let beta = ts_regbeta_last(&y, &[&x1, &x2, &x3], 8).expect("beta");
        assert_bits(beta[7], "0xbfe1087755108775"); // -338/635
        let residual = ts_regresi(&y, &[&x1, &x2, &x3], 8).expect("residual");
        assert_bits(residual[7], "0xbfbdd54421dd5442"); // -74/635
    }

    #[test]
    fn cr202_singular_and_short_windows_are_missing_never_ridged() {
        let y = [1.0, 2.0, 4.0, 8.0];
        let duplicate = [1.0, 2.0, 3.0, 4.0];
        let singular = ts_regresi(&y, &[&duplicate, &duplicate], 4).expect("singular");
        assert!(singular.iter().all(|value| value.is_nan()));
        let constant = [2.0, 2.0, 2.0, 2.0];
        assert!(
            ts_regresi(&y, &[&constant], 4)
                .expect("constant")
                .iter()
                .skip(1)
                .all(|value| value.is_nan())
        );
        // k=2 needs k+1=3 eligible rows.
        let short = ts_regresi(&[1.0, 2.0], &[&[1.0, 2.0], &[2.0, 1.0]], 2).expect("short");
        assert!(short.iter().all(|value| value.is_nan()));
    }

    #[test]
    fn cr202_missing_rows_occupy_positions_and_are_skipped() {
        let y = [1.0, 2.0, f64::NAN, 4.0, 10.0];
        let x = [2.0, 1.0, 4.0, 3.0, 5.0];
        let residual = ts_regresi(&y, &[&x], 5).expect("residual");
        assert!(residual[2].is_nan());
        assert_bits(residual[4], "0x3fe999999999999a"); // 4/5
        // Coefficient output needs no current row; the window still skips it.
        let beta = ts_regbeta_last(&y, &[&x], 5).expect("beta");
        assert!(beta[2].is_finite());
        assert_bits(beta[4], "0x400199999999999a"); // 11/5
    }
}
