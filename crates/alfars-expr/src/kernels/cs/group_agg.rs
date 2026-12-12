//! Cross-sectional exact quantile binning (`cs_qcut`), aggregations, neighbor weights, and buckets.

use ndarray::{Array2, ArrayView2};

use crate::error::FactorError;
use crate::kernels::contiguous_row_major;
use crate::kernels::ts::{nanmax, nanmean, nanmedian, nanmin, nanquantile, nansum};

use super::transform::shape_panel;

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

// ---------------------------------------------------------------------------
// Crate-internal unified row-major DSL cross-sectional kernels (ADR-010)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CsAgg {
    Mean,
    Sum,
    Max,
    Min,
    Median,
    Quantile(f64),
}

/// Row-major cross-sectional scalar broadcast (`cs_mean/sum/max/min/median/quantile`).
pub(crate) fn panel_cs_aggregate(x: ArrayView2<'_, f64>, kind: CsAgg) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        let v = match kind {
            CsAgg::Mean => nanmean(row_in),
            CsAgg::Sum => nansum(row_in),
            CsAgg::Max => nanmax(row_in),
            CsAgg::Min => nanmin(row_in),
            CsAgg::Median => nanmedian(row_in),
            CsAgg::Quantile(q) => nanquantile(row_in, q),
        };
        row_out.fill(v);
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major static neighbor-graph weighted aggregation (`cs_neighbor_agg`).
pub(crate) fn panel_cs_neighbor_agg_weights(
    x: ArrayView2<'_, f64>,
    weights: &[(usize, usize, f64)],
) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut num = vec![0.0_f64; n_instr];
    let mut den = vec![0.0_f64; n_instr];
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        num.fill(0.0);
        den.fill(0.0);
        for &(src, j, w) in weights {
            if src >= n_instr || j >= n_instr || j == src {
                continue;
            }
            let v = row_in[j];
            if !v.is_nan() {
                num[src] += w * v;
                den[src] += w;
            }
        }
        for ((dst, &n_val), &d_val) in row_out.iter_mut().zip(num.iter()).zip(den.iter()) {
            if d_val > 0.0 {
                *dst = n_val / d_val;
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major daily cross-sectional standard deviation (`ddof` in `{0, 1}`), broadcast per row.
pub(crate) fn panel_cs_std(x: ArrayView2<'_, f64>, ddof: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if ddof > 1 {
        return shape_panel(n_rows, n_instr, out);
    }
    let data = contiguous_row_major(x);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for &v in row_in {
            if v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        if cnt <= ddof {
            continue;
        }
        let mean = sum / (cnt as f64);
        let mut m2 = 0.0_f64;
        for &v in row_in {
            if v.is_finite() {
                let d = v - mean;
                m2 += d * d;
            }
        }
        let var = (m2 / ((cnt - ddof) as f64)).max(0.0);
        if var.is_finite() {
            row_out.fill(var.sqrt());
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major daily cross-sectional weighted mean over jointly finite pairs with `w > 0.0`.
pub(crate) fn panel_cs_wmean(x: ArrayView2<'_, f64>, w: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if w.dim() != (n_rows, n_instr) {
        return shape_panel(n_rows, n_instr, out);
    }
    let data_x = contiguous_row_major(x);
    let data_w = contiguous_row_major(w);
    for ((row_x, row_w), row_out) in data_x
        .chunks_exact(n_instr)
        .zip(data_w.chunks_exact(n_instr))
        .zip(out.chunks_exact_mut(n_instr))
    {
        let mut sum_w = 0.0_f64;
        let mut sum_wx = 0.0_f64;
        for (&xv, &wv) in row_x.iter().zip(row_w.iter()) {
            if xv.is_finite() && wv.is_finite() && wv > 0.0 {
                sum_w += wv;
                sum_wx += wv * xv;
            }
        }
        if sum_w > 0.0 && sum_w.is_finite() {
            let wm = sum_wx / sum_w;
            if wm.is_finite() {
                row_out.fill(wm);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major equal-frequency cross-sectional bucket assignment in `1.0 ..= k as f64` (`k >= 2`),
/// unified directly onto exact `u128` `cs_qcut` (+1 offset).
pub(crate) fn panel_cs_qbucket(x: ArrayView2<'_, f64>, k: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if k < 2 {
        return shape_panel(n_rows, n_instr, out);
    }
    let data = contiguous_row_major(x);
    let mut row_opt: Vec<Option<f64>> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        row_opt.clear();
        row_opt.extend(row_in.iter().map(|&v| v.is_finite().then_some(v)));
        if let Ok(labels) = cs_qcut(&row_opt, k) {
            for (dst, label) in row_out.iter_mut().zip(labels) {
                if let Some(b) = label {
                    *dst = (b + 1) as f64;
                }
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

#[cfg(test)]
mod tests {
    use super::super::neutralize::*;
    use super::super::transform::*;
    use super::*;

    fn assert_panel_bits_eq(a: &Array2<f64>, b: &Array2<f64>, label: &str) {
        assert_eq!(a.dim(), b.dim(), "{label}: shape mismatch");
        for ((r, c), &va) in a.indexed_iter() {
            let vb = b[[r, c]];
            if va.is_nan() && vb.is_nan() {
                continue;
            }
            assert_eq!(
                va.to_bits(),
                vb.to_bits(),
                "{label} mismatch at ({r},{c}): {va:?} ({:#x}) vs {vb:?} ({:#x})",
                va.to_bits(),
                vb.to_bits()
            );
        }
    }

    #[test]
    fn panel_cs_rank_and_min_percentile_ties_signed_zero_and_strided_parity() {
        let rows_data = [
            [1.0, 2.0, 2.0, f64::NAN, -0.0, 0.0, 5.0],
            [
                f64::NAN,
                f64::NAN,
                3.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
            [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            [-5.0, 1.0, -5.0, 2.0, 3.0, 2.0, 9.0],
            [f64::NAN; 7],
        ];
        let mut mat = Array2::zeros((5, 7));
        for r in 0..5 {
            for c in 0..7 {
                mat[[r, c]] = rows_data[r][c];
            }
        }
        let rk = panel_cs_rank(mat.view());
        let mp = panel_cs_rank_min_percentile(mat.view());
        let pct = panel_cs_rank_pct(mat.view());

        // Row 0 sorted non-NaN (6 values): -0.0, 0.0, 1.0, 2.0, 2.0, 5.0
        // Average 1-based ranks: 1.5, 1.5, 3, 4.5, 4.5, 6 -> (avg-1)/5
        assert_eq!(rk[[0, 4]], 0.1);
        assert_eq!(rk[[0, 5]], 0.1);
        assert_eq!(rk[[0, 0]], 0.4);
        assert_eq!(rk[[0, 1]], 0.7);
        assert_eq!(rk[[0, 2]], 0.7);
        assert_eq!(rk[[0, 6]], 1.0);
        assert!(rk[[0, 3]].is_nan());
        // Row 1 singleton -> 0.5 for cs_rank, 1.0 for cs_rank_pct & min_percentile
        assert_eq!(rk[[1, 2]], 0.5);
        assert_eq!(pct[[1, 2]], 1.0);
        assert_eq!(mp[[1, 2]], 1.0);
        // Row 2 all-tied -> 0.5 for cs_rank, 1/7 for min_percentile
        for c in 0..7 {
            assert_eq!(rk[[2, c]], 0.5);
            assert_eq!(mp[[2, c]].to_bits(), (1.0_f64 / 7.0).to_bits());
        }
        // Row 4 all-NaN -> all NaN
        for c in 0..7 {
            assert!(rk[[4, c]].is_nan());
            assert!(mp[[4, c]].is_nan());
        }

        // Strided (transposed-back) view produces bit-exact results.
        let mat_t = mat.t().as_standard_layout().to_owned();
        let strided = mat_t.t();
        assert!(strided.as_slice().is_none());
        assert_panel_bits_eq(&rk, &panel_cs_rank(strided), "cs_rank strided");
        assert_panel_bits_eq(&pct, &panel_cs_rank_pct(strided), "cs_rank_pct strided");
        assert_panel_bits_eq(
            &mp,
            &panel_cs_rank_min_percentile(strided),
            "cs_rank_min_percentile strided",
        );
    }

    #[test]
    fn af145_panel_cs_count_rank_desc_band_top_k_contiguous_and_strided() {
        let mat = Array2::from_shape_vec(
            (3, 5),
            vec![
                100.0,
                100.0,
                90.0,
                f64::NAN,
                80.0,
                -0.0,
                0.0,
                f64::NAN,
                f64::NAN,
                50.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
        )
        .unwrap();
        let cnt = panel_cs_count(mat.view());
        let desc = panel_cs_rank_desc(mat.view());
        let band = panel_cs_rank_band(mat.view(), 2, 3);
        let topk = panel_cs_top_k(mat.view(), 2);

        assert_eq!(cnt[[0, 0]], 4.0);
        assert!(cnt[[0, 3]].is_nan());
        assert_eq!(cnt[[1, 0]], 3.0);
        assert!(cnt[[2, 0]].is_nan());

        assert_eq!(desc[[0, 0]], 1.0);
        assert_eq!(desc[[0, 1]], 1.0);
        assert_eq!(desc[[0, 2]], 3.0);
        assert_eq!(desc[[0, 4]], 4.0);
        assert_eq!(desc[[1, 4]], 1.0);
        assert_eq!(desc[[1, 0]], 2.0);
        assert_eq!(desc[[1, 1]], 2.0);

        assert_eq!(band[[0, 0]], 0.0);
        assert_eq!(band[[0, 2]], 1.0);
        assert_eq!(band[[1, 0]], 1.0);
        assert_eq!(band[[1, 4]], 0.0);

        assert_eq!(topk[[0, 0]], 1.0);
        assert_eq!(topk[[0, 1]], 1.0);
        assert_eq!(topk[[0, 2]], 0.0);

        let mat_t = mat.t().as_standard_layout().to_owned();
        let strided = mat_t.t();
        assert!(strided.as_slice().is_none());
        assert_panel_bits_eq(&cnt, &panel_cs_count(strided), "cs_count strided");
        assert_panel_bits_eq(&desc, &panel_cs_rank_desc(strided), "cs_rank_desc strided");
        assert_panel_bits_eq(
            &band,
            &panel_cs_rank_band(strided, 2, 3),
            "cs_rank_band strided",
        );
        assert_panel_bits_eq(&topk, &panel_cs_top_k(strided, 2), "cs_top_k strided");
    }

    #[test]
    fn panel_cs_exact_moments_extremes_cap_neu_and_aggregates() {
        let zscore = panel_cs_zscore(
            Array2::from_shape_vec((1, 4), vec![-1.0, 0.0, 1.0, 4.0])
                .unwrap()
                .view(),
        );
        assert_eq!(zscore[[0, 0]].to_bits(), 0xbfed_a051_7950_1504);
        assert_eq!(zscore[[0, 1]].to_bits(), 0xbfdd_a051_7950_1504);

        let tiny = 1.0e-308_f64;
        let next_down = f64::from_bits(tiny.to_bits() - 1);

        let scaled = panel_cs_scale(
            Array2::from_shape_vec((1, 2), vec![-1.0e308, 1.0e308])
                .unwrap()
                .view(),
        );
        assert_eq!(scaled[[0, 0]], -0.5);
        assert_eq!(scaled[[0, 1]], 0.5);
        let tiny_scaled = panel_cs_scale(
            Array2::from_shape_vec((1, 2), vec![tiny, next_down])
                .unwrap()
                .view(),
        );
        assert_eq!(tiny_scaled[[0, 0]], 0.5);
        assert_eq!(tiny_scaled[[0, 1]], -0.5);

        let expected = 1.0 / 2.0_f64.sqrt();
        let max_z = panel_cs_zscore(
            Array2::from_shape_vec((1, 2), vec![f64::MAX, f64::MAX / 2.0])
                .unwrap()
                .view(),
        );
        assert!((max_z[[0, 0]] - expected).abs() <= 4.0 * f64::EPSILON);
        assert!((max_z[[0, 1]] + expected).abs() <= 4.0 * f64::EPSILON);
        let tiny_z = panel_cs_zscore(
            Array2::from_shape_vec((1, 2), vec![tiny, next_down])
                .unwrap()
                .view(),
        );
        assert!((tiny_z[[0, 0]] - expected).abs() <= 4.0 * f64::EPSILON);
        assert!((tiny_z[[0, 1]] + expected).abs() <= 4.0 * f64::EPSILON);

        let winsor = panel_cs_winsor(
            Array2::from_shape_vec((1, 2), vec![f64::MAX, f64::MAX])
                .unwrap()
                .view(),
            3.0,
        );
        assert_eq!(winsor[[0, 0]], f64::MAX);
        assert_eq!(winsor[[0, 1]], f64::MAX);
        let tiny_winsor = panel_cs_winsor(
            Array2::from_shape_vec((1, 2), vec![tiny, next_down])
                .unwrap()
                .view(),
            0.5,
        );
        assert_eq!(tiny_winsor[[0, 0]], tiny);
        assert_eq!(tiny_winsor[[0, 1]], next_down);

        let cap_panel = Array2::from_shape_vec((1, 2), vec![1.0, std::f64::consts::E]).unwrap();
        let res_max = panel_cs_cap_neu(
            Array2::from_shape_vec((1, 2), vec![f64::MAX, f64::MAX])
                .unwrap()
                .view(),
            cap_panel.view(),
        );
        assert_eq!(res_max[[0, 0]], 0.0);
        assert_eq!(res_max[[0, 1]], 0.0);
        let res_tiny = panel_cs_cap_neu(
            Array2::from_shape_vec((1, 2), vec![tiny, next_down])
                .unwrap()
                .view(),
            cap_panel.view(),
        );
        assert_eq!(res_tiny[[0, 0]], 0.0);
        assert_eq!(res_tiny[[0, 1]], 0.0);

        // Cap neutralization excludes non-positive/non-finite caps and non-finite inputs.
        let x_excl = Array2::from_shape_vec(
            (1, 9),
            vec![1.0, 3.0, 5.0, 7.0, 8.0, f64::INFINITY, f64::NAN, 9.0, 10.0],
        )
        .unwrap();
        let cap_excl = Array2::from_shape_vec(
            (1, 9),
            vec![2.0, 2.0, 2.0, 0.0, -1.0, 2.0, 2.0, f64::INFINITY, f64::NAN],
        )
        .unwrap();
        let resid = panel_cs_cap_neu(x_excl.view(), cap_excl.view());
        assert_eq!(resid[[0, 0]], -2.0);
        assert_eq!(resid[[0, 1]], 0.0);
        assert_eq!(resid[[0, 2]], 2.0);
        for c in 3..9 {
            assert!(resid[[0, c]].is_nan());
        }

        // Cross-section aggregates broadcast over missing cells.
        let agg_in = Array2::from_shape_vec(
            (2, 3),
            vec![1.0, f64::NAN, 3.0, f64::NAN, f64::NAN, f64::NAN],
        )
        .unwrap();
        for (kind, expected_v) in [
            (CsAgg::Mean, 2.0),
            (CsAgg::Sum, 4.0),
            (CsAgg::Max, 3.0),
            (CsAgg::Min, 1.0),
            (CsAgg::Median, 2.0),
            (CsAgg::Quantile(0.25), 1.5),
        ] {
            let agg = panel_cs_aggregate(agg_in.view(), kind);
            for c in 0..3 {
                assert_eq!(agg[[0, c]], expected_v);
                assert!(agg[[1, c]].is_nan());
            }
        }
    }

    #[test]
    fn af005_cs_regresi_f64_exact_quadratic_residual() {
        let y_cs = [1.0, 2.0, 5.0, 10.0, 17.0, f64::NAN];
        let x1 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let x2 = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0];
        let res = cs_regresi_f64(&y_cs, &[&x1, &x2], None);
        for r in &res[..5] {
            assert!(r.abs() < 1e-11, "exact quadratic fit residual={r}");
        }
        assert!(res[5].is_nan());
    }

    #[test]
    fn expr_kernel_cs_rank_ties_and_participation_hand_values() {
        let panel = Array2::from_shape_vec((1, 4), vec![1.0, 2.0, 2.0, 4.0]).unwrap();
        let ranked = panel_cs_rank(panel.view());
        assert_eq!(ranked[[0, 0]], 0.0);
        assert_eq!(ranked[[0, 1]], 0.5);
        assert_eq!(ranked[[0, 2]], 0.5);
        assert_eq!(ranked[[0, 3]], 1.0);

        let with_missing =
            Array2::from_shape_vec((1, 5), vec![1.0, f64::NAN, 2.0, 2.0, 4.0]).unwrap();
        let ranked = panel_cs_rank(with_missing.view());
        assert!(ranked[[0, 1]].is_nan());
        assert_eq!(ranked[[0, 0]], 0.0);
        assert_eq!(ranked[[0, 2]], 0.5);
        assert_eq!(ranked[[0, 3]], 0.5);
        assert_eq!(ranked[[0, 4]], 1.0);

        let single = Array2::from_shape_vec((1, 1), vec![9.0]).unwrap();
        assert_eq!(panel_cs_rank(single.view())[[0, 0]], 0.5);
    }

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

    #[test]
    fn rank_gauss_van_der_waerden_0_ulp_parity_with_ml_bundle() {
        // Exact 5-element symmetric case locked by `alfars-lab::ml_bundle`:
        // p_k = k / (m + 1) = {1/6, 2/6, 3/6, 4/6, 5/6}.
        let mut row = [1.0, 2.0, 3.0, 4.0, 5.0];
        standardize_row_in_place(
            &mut row,
            CsStandardizeMode::RankGaussVanDerWaerden {
                singleton_zero: true,
            },
            None,
        );
        for (idx, expected_p) in [1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0]
            .into_iter()
            .enumerate()
        {
            let expected = alfars_finmath::norm_inv_scalar(expected_p);
            assert_eq!(row[idx].to_bits(), expected.to_bits());
        }

        // Ties, -0.0 canonicalization, and non-finite exclusion:
        // finite values sorted: [-0.0 == 0.0, 0.0, 5.0] => m = 3
        // tie group i=0, j=2 => avg_rank_1based = 0.5 * (0 + 1 + 2) = 1.5 => p = 1.5 / 4.0 = 0.375
        // single i=2, j=3 => avg_rank_1based = 0.5 * (2 + 1 + 3) = 3.0 => p = 3.0 / 4.0 = 0.75
        let mut tied = [-0.0, f64::NAN, 5.0, 0.0, f64::INFINITY];
        standardize_row_in_place(
            &mut tied,
            CsStandardizeMode::RankGaussVanDerWaerden {
                singleton_zero: true,
            },
            None,
        );
        assert_eq!(
            tied[0].to_bits(),
            alfars_finmath::norm_inv_scalar(0.375).to_bits()
        );
        assert_eq!(tied[0].to_bits(), tied[3].to_bits());
        assert_eq!(
            tied[2].to_bits(),
            alfars_finmath::norm_inv_scalar(0.75).to_bits()
        );
        assert!(tied[1].is_nan());
        assert!(tied[4].is_nan());

        // Singleton behavior for both singleton_zero flags.
        let mut s_zero = [42.0, f64::NAN];
        standardize_row_in_place(
            &mut s_zero,
            CsStandardizeMode::RankGaussVanDerWaerden {
                singleton_zero: true,
            },
            None,
        );
        assert_eq!(s_zero[0].to_bits(), 0.0_f64.to_bits());
        assert!(s_zero[1].is_nan());

        let mut s_nan = [42.0];
        standardize_row_in_place(
            &mut s_nan,
            CsStandardizeMode::RankGaussVanDerWaerden {
                singleton_zero: false,
            },
            None,
        );
        assert!(s_nan[0].is_nan());
    }
}
