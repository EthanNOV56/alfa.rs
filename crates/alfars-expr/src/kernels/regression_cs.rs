//! Exact cross-sectional multivariate regression (CR-202 L4).
//!
//! One fit per date, optionally per exact-key group. Residual rows include an
//! intercept; through-origin coefficient rows (`cs_regbeta3_k`) exclude it.
//! Every fit reuses the exact solver in [`crate::numerics::regression`].
#![allow(clippy::needless_range_loop)]

use super::group::{partition_by_key, partition_by_key_rows};
use crate::numerics::regression::solve_rows;

/// Fit eligibility for one cross-sectional row.
///
/// All statistical operands must be finite, and a WLS weight must be finite
/// and strictly positive (the objective weight is used literally, with no
/// implicit square root). A NaN group key excludes the row from every group.
fn fit_eligible(
    y: &[f64],
    xs: &[&[f64]],
    weights: Option<&[f64]>,
    group: Option<&[f64]>,
    row: usize,
) -> bool {
    y[row].is_finite()
        && xs.iter().all(|predictor| predictor[row].is_finite())
        && weights.is_none_or(|weights| weights[row].is_finite() && weights[row] > 0.0)
        && group.is_none_or(|group| !group[row].is_nan())
}

fn assert_aligned(y: &[f64], xs: &[&[f64]], weights: Option<&[f64]>, group: Option<&[f64]>) {
    for predictor in xs {
        assert_eq!(
            y.len(),
            predictor.len(),
            "cs regression requires aligned inputs"
        );
    }
    if let Some(weights) = weights {
        assert_eq!(
            y.len(),
            weights.len(),
            "cs regression requires aligned weights"
        );
    }
    if let Some(group) = group {
        assert_eq!(y.len(), group.len(), "cs regression requires aligned keys");
    }
}

/// `cs_regresi*`: with-intercept residual at each member, rounded once from
/// unrounded coefficients. The minimum cell size is `k + 2` jointly finite
/// rows; rank deficiency makes the whole cell Missing.
pub(crate) fn cs_residual(
    y: &[f64],
    xs: &[&[f64]],
    weights: Option<&[f64]>,
    group: Option<&[f64]>,
) -> Vec<f64> {
    assert_aligned(y, xs, weights, group);
    let mut output = vec![f64::NAN; y.len()];
    let eligible = (0..y.len())
        .filter(|row| fit_eligible(y, xs, weights, group, *row))
        .collect::<Vec<_>>();
    let groups = match group {
        Some(key) => partition_by_key_rows(key, &eligible),
        None => vec![eligible],
    };
    let minimum = xs.len() + 2;
    for cell in groups {
        if cell.len() < minimum {
            continue;
        }
        let Some(fit) = solve_rows(y, xs, &cell, true, weights) else {
            continue;
        };
        for row in cell {
            output[row] = fit.residual(y, xs, row);
        }
    }
    output
}

/// `cs_regbeta3_k`: through-origin coefficient `k`, broadcast to every member
/// of the fitted group (the fit is a group property, so a member whose own
/// response/predictor is Missing still receives it).
pub(crate) fn cs_through_origin_coefficient(
    y: &[f64],
    xs: &[&[f64]],
    group: Option<&[f64]>,
    coefficient: usize,
) -> Vec<f64> {
    assert_aligned(y, xs, None, group);
    assert!(coefficient < xs.len(), "coefficient index out of schema");
    let mut output = vec![f64::NAN; y.len()];
    let eligible = (0..y.len())
        .filter(|row| fit_eligible(y, xs, None, group, *row))
        .collect::<Vec<_>>();
    let groups = match group {
        Some(key) => partition_by_key(key),
        None => vec![(0..y.len()).collect::<Vec<_>>()],
    };
    for members in groups {
        let group_key = group.map(|key| key[members[0]]);
        let cell = eligible
            .iter()
            .copied()
            .filter(|row| match (group, group_key) {
                (Some(key), Some(group_key)) => key[*row] == group_key,
                _ => true,
            })
            .collect::<Vec<_>>();
        if cell.len() < 3 || cell.len() < xs.len() {
            continue;
        }
        let Some(fit) = solve_rows(y, xs, &cell, false, None) else {
            continue;
        };
        let value = fit.coefficient(coefficient);
        for row in members {
            output[row] = value;
        }
    }
    output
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
    fn cr202_cs_univariate_residual_matches_fraction_reference() {
        let y = [1.0, 3.0, 2.0, 5.0];
        let x = [1.0, 2.0, 3.0, 4.0];
        let weights = [1.0, 1.0, 1.0, 1.0];
        let residual = cs_residual(&y, &[&x], Some(&weights), None);
        assert_bits(residual[0], "0xbfb999999999999a"); // -1/10
        assert_bits(residual[1], "0x3fe999999999999a"); // 4/5
        assert_bits(residual[2], "0xbff4cccccccccccd"); // -13/10
        assert_bits(residual[3], "0x3fe3333333333333"); // 3/5

        // Equal weights are an objective-weight OLS identity; the scaling
        // factor leaves every published bit unchanged.
        let plain = cs_residual(&y, &[&x], None, None);
        let doubled = cs_residual(&y, &[&x], Some(&[2.0; 4]), None);
        for index in 0..4 {
            assert_eq!(plain[index].to_bits(), residual[index].to_bits());
            assert_eq!(doubled[index].to_bits(), residual[index].to_bits());
        }
    }

    #[test]
    fn cr202_cs_weighted_residual_uses_objective_weights() {
        let y = [1.0, 3.0, 2.0, 5.0];
        let x = [1.0, 2.0, 3.0, 4.0];
        let weights = [1.0, 2.0, 3.0, 4.0];
        let residual = cs_residual(&y, &[&x], Some(&weights), None);
        assert_bits(residual[0], "0x3fb999999999999a"); // 1/10
        assert_bits(residual[1], "0x3feccccccccccccd"); // 9/10
        assert_bits(residual[2], "0xbff4cccccccccccd"); // -13/10
        assert_bits(residual[3], "0x3fe0000000000000"); // 1/2

        // Nonpositive/non-finite weight = Missing row.
        let zero = [1.0, 1.0, 1.0, 0.0];
        let residual = cs_residual(&y, &[&x], Some(&zero), None);
        assert!(residual[3].is_nan());
        assert!(residual[..3].iter().all(|value| value.is_finite()));
    }

    #[test]
    fn cr202_cs_two_x_residual_matches_fraction_reference() {
        let y = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0];
        let x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x2 = [2.0, 3.0, 1.0, 5.0, 4.0, 6.0];
        let residual = cs_residual(&y, &[&x1, &x2], None, None);
        assert_bits(residual[0], "0x3feb5ad6b5ad6b5b"); // 53/62
        assert_bits(residual[1], "0xbfea5294a5294a53"); // -51/62
        assert_bits(residual[2], "0xbfdef7bdef7bdef8"); // -15/31
        assert_bits(residual[3], "0xbfc6b5ad6b5ad6b6"); // -11/62
        assert_bits(residual[4], "0x3fea5294a5294a53"); // 51/62
        assert_bits(residual[5], "0xbfc8c6318c6318c6"); // -6/31
        // k=2 needs k+2=4 jointly finite rows.
        let short = cs_residual(&y[..2], &[&x1[..2], &x2[..2]], None, None);
        assert!(short.iter().all(|value| value.is_nan()));
    }

    #[test]
    fn cr202_cs_grouped_residual_fits_each_key_separately() {
        let y = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 7.0, 3.0];
        let x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let x2 = [2.0, 3.0, 1.0, 5.0, 4.0, 6.0, 3.0, 2.0];
        let group = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
        let residual = cs_residual(&y, &[&x1, &x2], None, Some(&group));
        let expected = [
            "0x3fe2492492492492", // 4/7
            "0xbfeb6db6db6db6db", // -6/7
            "0x0000000000000000", // 0
            "0x3fd2492492492492", // 2/7
            "0xbfe0572620ae4c41", // -24/47
            "0xbfd0572620ae4c41", // -12/47
            "0x4000572620ae4c41", // 96/47
            "0xbff46cefa8d9df52", // -60/47
        ];
        for (index, expected) in expected.iter().enumerate() {
            assert_bits(residual[index], expected);
        }
        // The pooled fit is a different model.
        let pooled = cs_residual(&y, &[&x1, &x2], None, None);
        assert_ne!(pooled[0].to_bits(), residual[0].to_bits());
        // A NaN key belongs to no cell; removing one member can drop the
        // remaining cell below the k+2 floor, so that whole cell is Missing.
        let mut poisoned = group;
        poisoned[0] = f64::NAN;
        let grouped = cs_residual(&y, &[&x1, &x2], None, Some(&poisoned));
        assert!(grouped[..4].iter().all(|value| value.is_nan()));
        for row in 4..8 {
            assert_eq!(grouped[row].to_bits(), residual[row].to_bits());
        }
    }

    #[test]
    fn cr202_cs_four_x_residual_matches_fraction_reference() {
        let y = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0];
        let x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let x2 = [2.0, 1.0, 3.0, 1.0, 4.0, 2.0, 5.0];
        let x3 = [1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0];
        let x4 = [2.0, 2.0, 1.0, 3.0, 1.0, 2.0, 4.0];
        let residual = cs_residual(&y, &[&x1, &x2, &x3, &x4], None, None);
        assert_bits(residual[6], "0xbfc0d2c819a2b702"); // -189/1438
        let short = cs_residual(
            &y[..5],
            &[&x1[..5], &x2[..5], &x3[..5], &x4[..5]],
            None,
            None,
        );
        assert!(short.iter().all(|value| value.is_nan()));
    }

    #[test]
    fn cr202_through_origin_coefficients_match_fraction_reference() {
        let y = [2.0, 5.0, 4.0, 8.0];
        let x1 = [1.0, 2.0, 1.0, 2.0];
        let x2 = [2.0, 1.0, 3.0, 1.0];
        let x3 = [1.0, 1.0, 2.0, 2.0];
        let expected = [
            "0x3ff8d9df51b3bea3",
            "0xbff46cefa8d9df52",
            "0x4008d9df51b3bea3",
        ];
        for (coefficient, expected) in expected.iter().enumerate() {
            let output = cs_through_origin_coefficient(&y, &[&x1, &x2, &x3], None, coefficient);
            assert_bits(output[0], expected);
            assert!(
                output
                    .iter()
                    .all(|value| value.to_bits() == output[0].to_bits())
            );
        }
        // Column permutation changes only which coefficient is selected.
        let permuted = cs_through_origin_coefficient(&y, &[&x2, &x1, &x3], None, 0);
        assert_bits(permuted[0], "0xbff46cefa8d9df52");
        let permuted = cs_through_origin_coefficient(&y, &[&x2, &x1, &x3], None, 1);
        assert_bits(permuted[0], "0x3ff8d9df51b3bea3");
        // Duplicate columns are singular, not ridged.
        let singular = cs_through_origin_coefficient(&y, &[&x1, &x1, &x3], None, 0);
        assert!(singular.iter().all(|value| value.is_nan()));
    }

    #[test]
    fn cr202_through_origin_coefficients_broadcast_to_group_members() {
        let y = [2.0, 5.0, 4.0, 8.0, 3.0, f64::NAN, 7.0, 1.0];
        let x1 = [1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 2.0, 1.0];
        let x2 = [2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 3.0, 2.0];
        let x3 = [1.0, 1.0, 2.0, 2.0, 1.0, 3.0, 2.0, 3.0];
        let group = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
        let expected = [
            "0xbff8000000000000",
            "0x4014000000000000",
            "0xc004000000000000",
        ];
        for (coefficient, expected) in expected.iter().enumerate() {
            let output =
                cs_through_origin_coefficient(&y, &[&x1, &x2, &x3], Some(&group), coefficient);
            // Missing-y member 5 still receives the group coefficient.
            assert_bits(output[5], expected);
            assert_eq!(output[5].to_bits(), output[4].to_bits());
            assert!(
                output[..4]
                    .iter()
                    .all(|value| value.to_bits() != output[4].to_bits())
            );
        }
        // Cells with fewer than three eligible rows are Missing.
        let short_group = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
        let output = cs_through_origin_coefficient(&y, &[&x1, &x2, &x3], Some(&short_group), 0);
        assert!(output[..4].iter().all(|value| value.is_finite()));
        assert!(output[4..].iter().all(|value| value.is_nan()));
        // A NaN key joins no group.
        let mut poisoned = group;
        poisoned[0] = f64::NAN;
        let output = cs_through_origin_coefficient(&y, &[&x1, &x2, &x3], Some(&poisoned), 0);
        assert!(output[0].is_nan());
    }
}
