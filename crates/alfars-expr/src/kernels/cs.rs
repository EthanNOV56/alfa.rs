//! Pure cross-sectional numeric kernels (ADR-010; zero `alfars-data` coupling).
//!
//! Houses the authoritative exact `u128` 0-based quantile binning engine
//! (`cs_qcut`), consumed by DSL `cs_qbucket` (+1 offset), `legacy::qcut`, and
//! external workspace callers.

use crate::error::FactorError;

fn qcut_vec<T>(capacity: usize, name: &str) -> Result<Vec<T>, FactorError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| FactorError::ResourceLimit {
            detail: format!("{name} allocation failed for {capacity} items"),
        })?;
    Ok(values)
}

/// Cross-sectional quantile bucket labels (algo expr-core A-32).
/// Valid values are ranked with average tie ranks; label =
/// floor((rank − 1) × bins / count), clipped to [0, bins−1]; missing values
/// yield None. An all-missing cross-section yields all None (not an error).
pub fn cs_qcut(x: &[Option<f64>], bins: usize) -> Result<Vec<Option<u64>>, FactorError> {
    if bins < 2 {
        return Err(FactorError::ContractViolation {
            detail: format!("cs_qcut bins must be >= 2, got {bins}"),
        });
    }
    let bins_u64 = u64::try_from(bins).map_err(|_| FactorError::ResourceLimit {
        detail: format!("cs_qcut bins={bins} cannot be represented by the u64 label carrier"),
    })?;
    if let Some((index, value)) = x.iter().enumerate().find_map(|(index, value)| {
        value
            .filter(|value| !value.is_finite())
            .map(|value| (index, value))
    }) {
        return Err(FactorError::Numerical {
            detail: format!("cs_qcut present value at index {index} is non-finite: {value}"),
        });
    }
    let count = x.iter().filter(|v| v.is_some()).count();
    if count == 0 {
        let mut out = qcut_vec(x.len(), "cs_qcut all-missing output")?;
        out.resize(x.len(), None);
        return Ok(out);
    }
    // Stable ascending sort of (value, original index).
    let mut indexed = qcut_vec(count, "cs_qcut sortable values")?;
    indexed.extend(x.iter().enumerate().filter_map(|(i, v)| v.map(|v| (v, i))));
    indexed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // Average ranks (1-based) with tie grouping.  Keep the published
    // floor((rank-1)*bins/count) rule in integer-rational form: converting
    // `bins` through f64 loses label units above 2^53.
    let mut out = qcut_vec(x.len(), "cs_qcut output")?;
    out.resize(x.len(), None);
    let mut pos = 0usize;
    while pos < count {
        let mut end = pos + 1;
        while end < count && indexed[end].0 == indexed[pos].0 {
            end += 1;
        }
        // 2 * (average_rank - 1) = pos + end - 1 for the 0-based,
        // half-open tie group [pos, end).
        let rank_twice_minus_two = (pos as u128) + (end as u128) - 1;
        let denominator = 2u128 * (count as u128);
        let label = rank_twice_minus_two
            .checked_mul(bins as u128)
            .ok_or_else(|| FactorError::ResourceLimit {
                detail: "cs_qcut exact rank numerator overflow".to_string(),
            })?
            / denominator;
        let label = u64::try_from(label.min(u128::from(bins_u64 - 1))).map_err(|_| {
            FactorError::ResourceLimit {
                detail: "cs_qcut exact label exceeds u64".to_string(),
            }
        })?;
        for k in pos..end {
            out[indexed[k].1] = Some(label);
        }
        pos = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expr_cs_qcut_alpha_parity() {
        // alpha.py parity (I-30): average ranks, missing removed, labels
        // floor((rank-1)*bins/count) clipped.
        let x = vec![Some(3.0), None, Some(1.0), Some(2.0), Some(3.0), None];
        // Values: 1,2,3,3 -> ranks (avg): 1, 2, 3.5, 3.5; count = 4.
        // labels: 1 -> floor(0*3/4)=0; 2 -> floor(1*3/4)=0; 3s -> floor(2.5*3/4)=floor(1.875)=1.
        let labels = cs_qcut(&x, 3).unwrap();
        assert_eq!(labels, vec![Some(1), None, Some(0), Some(0), Some(1), None]);
        // All-missing cross-section -> all None, not an error.
        assert_eq!(cs_qcut(&[None, None], 5).unwrap(), vec![None, None]);
        // bins < 2 -> Err.
        assert!(cs_qcut(&[Some(1.0)], 1).is_err());
        // Determinism: same input twice.
        assert_eq!(cs_qcut(&x, 3).unwrap(), cs_qcut(&x, 3).unwrap());
    }

    #[test]
    fn expr_cs_qcut_large_bin_formula_is_exact() {
        // Pure mathematical carrier.  `2^53 + 1` is the first integer that
        // cannot be represented exactly as f64; the frozen rank formula is
        // nevertheless an integer-rational definition and must not lose a
        // label unit through a floating-point bins conversion.
        let bins = (1usize << 53) + 1;
        assert_eq!(
            cs_qcut(&[Some(1.0), Some(2.0), Some(3.0)], bins).unwrap(),
            vec![
                Some(0),
                Some(3_002_399_751_580_331),
                Some(6_004_799_503_160_662),
            ]
        );
    }

    #[test]
    fn expr_cs_qcut_rejects_nonfinite_present_math_values() {
        // Pure mathematical input: present non-finite values are not missing
        // observations and must never acquire an order-dependent rank.
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                cs_qcut(&[Some(1.0), Some(value)], 2),
                Err(FactorError::Numerical { .. })
            ));
        }
    }
}
