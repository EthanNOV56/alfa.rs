//! Zero-copy borrowed factor panel views and cross-sectional feature preprocessing kernels.

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_expr::kernels::cs::{CsStandardizeMode, sorted_quantile, standardize_row_in_place};
use alfars_expr::parser::{LabelFwdNode, LabelFwdOpKind};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::StratError;

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
}

/// Zero-copy borrowed view over an aligned `(n_dates x n_instruments)` row-major factor panel.
#[derive(Debug, Clone, Copy)]
pub struct FactorPanelView<'a> {
    pub dates: &'a [TradingDate],
    pub instruments: &'a [InstrumentId],
    pub values: &'a [Option<f64>],
    pub missing: &'a [Option<MissingReason>],
}

impl FactorPanelView<'_> {
    pub(crate) fn validate(&self) -> Result<usize, StratError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| invalid("factor panel dimensions overflow"))?;
        if self.values.len() != cells || self.missing.len() != cells {
            return Err(invalid(format!(
                "factor panel shape mismatch: dates={} instruments={} values={} missing={}",
                self.dates.len(),
                self.instruments.len(),
                self.values.len(),
                self.missing.len(),
            )));
        }
        Ok(cells)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureTransformKind {
    None,
    CsRank,
    CsZScore,
    CsRankGauss,
}

impl FeatureTransformKind {
    pub fn parse(name: &str) -> Result<Self, StratError> {
        match name {
            "none" => Ok(Self::None),
            "cs_rank" => Ok(Self::CsRank),
            "cs_zscore" => Ok(Self::CsZScore),
            "cs_rank_gauss" => Ok(Self::CsRankGauss),
            other => Err(invalid(format!(
                "unknown feature_transform {other:?}; expected 'none', 'cs_rank', 'cs_zscore', or 'cs_rank_gauss'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CsRank => "cs_rank",
            Self::CsZScore => "cs_zscore",
            Self::CsRankGauss => "cs_rank_gauss",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImputePolicy {
    Zero,
    Median,
    Drop,
}

impl ImputePolicy {
    pub fn parse(name: &str) -> Result<Self, StratError> {
        match name {
            "zero" => Ok(Self::Zero),
            "median" => Ok(Self::Median),
            "drop" => Ok(Self::Drop),
            other => Err(invalid(format!(
                "unknown impute policy {other:?}; expected 'zero', 'median', or 'drop'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Median => "median",
            Self::Drop => "drop",
        }
    }
}

/// Apply cross-sectional feature transform to a single `(assets,)` slice in place.
///
/// - `CsRank`: centered average percentile rank in `[-0.5, +0.5]` (median = `0.0`).
/// - `CsZScore`: `(x - mean) / std` with `ddof = 1` (constant cross-section -> `0.0`).
/// - `CsRankGauss`: Van der Waerden / Blom `ndtri((avg_rank - 0.5) / N)`.
pub fn transform_cs_row_in_place(row: &mut [f64], transform: FeatureTransformKind) {
    let mode = match transform {
        FeatureTransformKind::None => return,
        FeatureTransformKind::CsRank => CsStandardizeMode::Rank {
            lo: -0.5,
            hi: 0.5,
            singleton_zero: true,
        },
        FeatureTransformKind::CsZScore => CsStandardizeMode::ZScore {
            relative_floor: Some(1e-12),
            singleton_zero: true,
        },
        FeatureTransformKind::CsRankGauss => CsStandardizeMode::RankGauss {
            singleton_zero: true,
        },
    };
    standardize_row_in_place(row, mode, None);
}

/// Apply optional universe mask, cross-sectional feature transform, and
/// missing-value imputation to a single `(assets,)` cross-section.
///
/// Exact ordering matches `research_linear` (`prepare_feature_matrix`) bit-for-bit:
/// 1. Masking & non-finite sanitization: inactive (`mask[i] == false`) or non-finite
///    (`NaN`, `+-inf`) entries become `f64::NAN` and are excluded from the transform.
/// 2. Cross-sectional transform via [`transform_cs_row_in_place`] (`ddof = 1` for
///    `CsZScore`; `ndtri((avg_rank - 0.5) / N)` for `CsRankGauss`).
/// 3. Imputation of remaining non-finite *active* entries:
///    - [`ImputePolicy::Zero`]: active non-finite entries -> `0.0`.
///    - [`ImputePolicy::Median`]: active non-finite entries -> cross-sectional median
///      of finite transformed values (or `0.0` if none are finite).
///    - [`ImputePolicy::Drop`]: active non-finite entries remain `f64::NAN`.
///
/// Masked-out (`mask[i] == false`) entries always remain `f64::NAN`.
pub fn transform_and_impute_cs_row(
    vals: &[f64],
    mask: Option<&[bool]>,
    transform: FeatureTransformKind,
    impute: ImputePolicy,
) -> Vec<f64> {
    let mut out: Vec<f64> = vals
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let active = mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
            if active && v.is_finite() { v } else { f64::NAN }
        })
        .collect();

    transform_cs_row_in_place(&mut out, transform);

    match impute {
        ImputePolicy::Zero => {
            for (i, v) in out.iter_mut().enumerate() {
                let active = mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
                if active && !v.is_finite() {
                    *v = 0.0;
                }
            }
        }
        ImputePolicy::Median => {
            let mut finite: Vec<f64> = out.iter().copied().filter(|v| v.is_finite()).collect();
            let fill = if finite.is_empty() {
                0.0
            } else {
                finite.sort_by(f64::total_cmp);
                sorted_quantile(&finite, 0.5)
            };
            for (i, v) in out.iter_mut().enumerate() {
                let active = mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
                if active && !v.is_finite() {
                    *v = fill;
                }
            }
        }
        ImputePolicy::Drop => {}
    }

    out
}

/// Assemble and cross-sectionally transform an `(n_dates x n_assets x n_features)` contiguous
/// row-major feature matrix `X[cell * p + f]` paired with per-cell missing status.
///
/// Parallelizes across date rows via `rayon::par_chunks_mut`, honoring any caller-installed
/// `rayon::ThreadPool::install(...)` thread cap. Uses `alfars_expr::kernels::cs::sorted_quantile`
/// for `ImputePolicy::Median`, guaranteeing bit-exact parity with [`transform_and_impute_cs_row`].
pub fn prepare_feature_matrix(
    panels: &[FactorPanelView<'_>],
    mask_active: Option<&[bool]>,
    transform: FeatureTransformKind,
    impute: Option<ImputePolicy>,
) -> Result<(Vec<f64>, Vec<Option<MissingReason>>), StratError> {
    let first = panels
        .first()
        .ok_or_else(|| invalid("prepare_feature_matrix requires at least one factor panel"))?;
    let cells = first.validate()?;
    for panel in panels.iter().skip(1) {
        panel.validate()?;
        if panel.dates != first.dates || panel.instruments != first.instruments {
            return Err(invalid("prepare_feature_matrix factor panel axes differ"));
        }
    }
    if let Some(m) = mask_active
        && m.len() != cells
    {
        return Err(invalid(format!(
            "prepare_feature_matrix mask length {} != expected {cells}",
            m.len()
        )));
    }

    let n_assets = first.instruments.len();
    let p = panels.len();
    let total = cells
        .checked_mul(p)
        .ok_or_else(|| invalid("prepare_feature_matrix dimensions overflow"))?;
    let row_stride = n_assets
        .checked_mul(p)
        .ok_or_else(|| invalid("prepare_feature_matrix row stride overflow"))?;

    let mut x = vec![f64::NAN; total];
    let mut cell_missing: Vec<Option<MissingReason>> = vec![None; cells];

    // Precompute deterministic per-cell missing precedence:
    // mask_active (NotInUniverse) > NotTradable > NotInUniverse > all-missing (Missing).
    for (cell, miss_slot) in cell_missing.iter_mut().enumerate().take(cells) {
        if let Some(m) = mask_active
            && !m[cell]
        {
            *miss_slot = Some(MissingReason::NotInUniverse);
            continue;
        }
        if panels
            .iter()
            .any(|panel| panel.missing[cell] == Some(MissingReason::NotTradable))
        {
            *miss_slot = Some(MissingReason::NotTradable);
        } else if panels
            .iter()
            .any(|panel| panel.missing[cell] == Some(MissingReason::NotInUniverse))
        {
            *miss_slot = Some(MissingReason::NotInUniverse);
        } else if !panels
            .iter()
            .any(|panel| panel.values[cell].is_some_and(f64::is_finite))
        {
            *miss_slot = Some(MissingReason::Missing);
        }
    }

    if row_stride > 0 {
        x.par_chunks_mut(row_stride)
            .enumerate()
            .for_each(|(d, x_day)| {
                let row_base = d * n_assets;
                let mut col_buf = vec![f64::NAN; n_assets];
                for (f, panel) in panels.iter().enumerate() {
                    let f_vals = panel.values;
                    let f_miss = panel.missing;
                    for (a, slot) in col_buf.iter_mut().enumerate().take(n_assets) {
                        let cell = row_base + a;
                        *slot = if cell_missing[cell].is_none() && f_miss[cell].is_none() {
                            f_vals[cell].filter(|v| v.is_finite()).unwrap_or(f64::NAN)
                        } else {
                            f64::NAN
                        };
                    }
                    transform_cs_row_in_place(&mut col_buf, transform);
                    if let Some(policy) = impute {
                        match policy {
                            ImputePolicy::Zero => {
                                for (a, slot) in col_buf.iter_mut().enumerate().take(n_assets) {
                                    let cell = row_base + a;
                                    if cell_missing[cell].is_none() && !slot.is_finite() {
                                        *slot = 0.0;
                                    }
                                }
                            }
                            ImputePolicy::Median => {
                                let mut finite: Vec<f64> =
                                    col_buf.iter().copied().filter(|v| v.is_finite()).collect();
                                let fill = if finite.is_empty() {
                                    0.0
                                } else {
                                    finite.sort_by(f64::total_cmp);
                                    sorted_quantile(&finite, 0.5)
                                };
                                for (a, slot) in col_buf.iter_mut().enumerate().take(n_assets) {
                                    let cell = row_base + a;
                                    if cell_missing[cell].is_none() && !slot.is_finite() {
                                        *slot = fill;
                                    }
                                }
                            }
                            ImputePolicy::Drop => {}
                        }
                    }
                    for (a, &val) in col_buf.iter().enumerate().take(n_assets) {
                        x_day[a * p + f] = val;
                    }
                }
            });
    }

    if impute == Some(ImputePolicy::Drop) {
        for (cell, miss_slot) in cell_missing.iter_mut().enumerate().take(cells) {
            if miss_slot.is_none() && (0..p).any(|f| !x[cell * p + f].is_finite()) {
                *miss_slot = Some(MissingReason::Missing);
            }
        }
    }

    Ok((x, cell_missing))
}

/// Compute a dense row-major `(n_dates x n_assets)` forward-return target plane from a
/// validated `alfars_expr::parser::LabelFwdNode` and a dense unlagged price plane.
pub fn compute_fwd_ret_plane(
    node: &LabelFwdNode,
    price_plane: &[f64],
    n_dates: usize,
    n_assets: usize,
) -> Result<Vec<f64>, StratError> {
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| invalid("compute_fwd_ret_plane dimensions overflow"))?;
    if price_plane.len() != cells {
        return Err(invalid(format!(
            "compute_fwd_ret_plane price_plane length {} != expected {cells}",
            price_plane.len()
        )));
    }
    let h = node.horizon;
    if h == 0 {
        return Err(invalid("compute_fwd_ret_plane horizon must be >= 1"));
    }

    let mut ret_plane = vec![f64::NAN; cells];
    match node.kind {
        LabelFwdOpKind::Forward => {
            if n_dates > h {
                for t in 0..(n_dates - h) {
                    let row0 = t * n_assets;
                    let row1 = (t + h) * n_assets;
                    for a in 0..n_assets {
                        let p0 = price_plane[row0 + a];
                        let p1 = price_plane[row1 + a];
                        if p0.is_finite() && p1.is_finite() && p0 > 0.0 && p1 > 0.0 {
                            ret_plane[row0 + a] = p1 / p0 - 1.0;
                        }
                    }
                }
            }
        }
        LabelFwdOpKind::CloseToClose => {
            if n_dates > h {
                for t in h..n_dates {
                    let row0 = (t - h) * n_assets;
                    let row1 = t * n_assets;
                    for a in 0..n_assets {
                        let p0 = price_plane[row0 + a];
                        let p1 = price_plane[row1 + a];
                        if p0.is_finite() && p1.is_finite() && p0 > 0.0 && p1 > 0.0 {
                            ret_plane[row1 + a] = p1 / p0 - 1.0;
                        }
                    }
                }
            }
        }
    }
    Ok(ret_plane)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_expr::OperatorRegistry;
    use alfars_expr::parser::parse_checked_label_expression;

    fn make_axes(n_dates: usize, n_assets: usize) -> (Vec<TradingDate>, Vec<InstrumentId>) {
        let dates = (0..n_dates)
            .map(|i| TradingDate::from_days(19_800 + i as u64))
            .collect();
        let instruments = (0..n_assets).map(|i| InstrumentId(i as u64 + 1)).collect();
        (dates, instruments)
    }

    #[test]
    fn prepare_feature_matrix_median_sorted_quantile_even_and_odd_parity() {
        // Date 0: 3 finite values [10.0, 30.0, 90.0] + 1 missing active -> odd median = 30.0
        // Date 1: 4 finite values [10.0, 20.0, 40.0, 100.0] + 1 missing active -> even median = 30.0
        let (dates, instruments) = make_axes(2, 5);
        let vals_f0 = vec![
            Some(10.0),
            Some(30.0),
            Some(90.0),
            None,
            Some(50.0), // masked out on date 0
            Some(10.0),
            Some(20.0),
            Some(40.0),
            Some(100.0),
            None, // missing active on date 1
        ];
        let vals_f1 = vec![Some(1.0); 10];
        let miss = vec![None; 10];
        let mask = vec![
            true, true, true, true, false, // date 0: asset 4 masked out
            true, true, true, true, true, // date 1: all active
        ];
        let panels = [
            FactorPanelView {
                dates: &dates,
                instruments: &instruments,
                values: &vals_f0,
                missing: &miss,
            },
            FactorPanelView {
                dates: &dates,
                instruments: &instruments,
                values: &vals_f1,
                missing: &miss,
            },
        ];

        let (x_med, cm_med) = prepare_feature_matrix(
            &panels,
            Some(&mask),
            FeatureTransformKind::None,
            Some(ImputePolicy::Median),
        )
        .unwrap();
        // Date 0 asset 3 imputed to odd median 30.0; asset 4 masked out -> NaN & NotInUniverse
        assert_eq!(x_med[3 * 2], 30.0);
        assert!(x_med[4 * 2].is_nan());
        assert_eq!(cm_med[4], Some(MissingReason::NotInUniverse));
        assert_eq!(cm_med[3], None);
        // Date 1 asset 4 imputed to even median 0.5 * (20 + 40) = 30.0
        assert_eq!(x_med[(5 + 4) * 2], 30.0);
        assert_eq!(cm_med[5 + 4], None);

        // Compare bit-for-bit against transform_and_impute_cs_row under CsRankGauss + Median
        let (x_rg, _) = prepare_feature_matrix(
            &panels,
            Some(&mask),
            FeatureTransformKind::CsRankGauss,
            Some(ImputePolicy::Median),
        )
        .unwrap();
        for d in 0..2 {
            let raw: Vec<f64> = (0..5)
                .map(|a| vals_f0[d * 5 + a].unwrap_or(f64::NAN))
                .collect();
            let row_mask = &mask[d * 5..(d + 1) * 5];
            let expected = transform_and_impute_cs_row(
                &raw,
                Some(row_mask),
                FeatureTransformKind::CsRankGauss,
                ImputePolicy::Median,
            );
            for a in 0..5 {
                let got = x_rg[(d * 5 + a) * 2];
                assert_eq!(got.to_bits(), expected[a].to_bits(), "date={d} asset={a}");
            }
        }
    }

    #[test]
    fn prepare_feature_matrix_lgbm_none_vs_drop_and_hard_missing_precedence() {
        let (dates, instruments) = make_axes(1, 4);
        // Asset 0: both finite; Asset 1: f0 missing, f1 finite;
        // Asset 2: both missing; Asset 3: NotTradable on f1
        let vals0 = vec![Some(1.0), None, None, Some(5.0)];
        let vals1 = vec![Some(2.0), Some(3.0), None, Some(6.0)];
        let miss0 = vec![None, Some(MissingReason::Missing), None, None];
        let miss1 = vec![None, None, None, Some(MissingReason::NotTradable)];
        let panels = [
            FactorPanelView {
                dates: &dates,
                instruments: &instruments,
                values: &vals0,
                missing: &miss0,
            },
            FactorPanelView {
                dates: &dates,
                instruments: &instruments,
                values: &vals1,
                missing: &miss1,
            },
        ];

        // LightGBM mode (`impute = None`): asset 1 stays eligible with f0 = NaN
        let (x_lgb, cm_lgb) =
            prepare_feature_matrix(&panels, None, FeatureTransformKind::None, None).unwrap();
        assert_eq!(cm_lgb[0], None);
        assert_eq!(cm_lgb[1], None);
        assert!(x_lgb[2].is_nan());
        assert_eq!(x_lgb[3], 3.0);
        assert_eq!(cm_lgb[2], Some(MissingReason::Missing));
        assert_eq!(cm_lgb[3], Some(MissingReason::NotTradable));

        // Linear Drop mode: asset 1 becomes Missing because f0 is NaN
        let (_x_drop, cm_drop) = prepare_feature_matrix(
            &panels,
            None,
            FeatureTransformKind::None,
            Some(ImputePolicy::Drop),
        )
        .unwrap();
        assert_eq!(cm_drop[0], None);
        assert_eq!(cm_drop[1], Some(MissingReason::Missing));
        assert_eq!(cm_drop[2], Some(MissingReason::Missing));
        assert_eq!(cm_drop[3], Some(MissingReason::NotTradable));
    }

    #[test]
    fn compute_fwd_ret_plane_forward_and_close_to_close_exact() {
        let reg = OperatorRegistry::platform();
        let fwd_compiled = parse_checked_label_expression("fwd_ret(close, 2)", &reg).unwrap();
        let c2c_compiled = parse_checked_label_expression("fwd_ret_c2c(close, 2)", &reg).unwrap();

        // 4 dates x 2 assets; asset 1 has non-positive price at t=1
        let prices = vec![
            10.0, 20.0, // t=0
            12.0, 0.0, // t=1 (non-positive for asset 1)
            15.0, 25.0, // t=2
            18.0, 30.0, // t=3
        ];

        let fwd = compute_fwd_ret_plane(&fwd_compiled.fwd_nodes[0], &prices, 4, 2).unwrap();
        assert!((fwd[0] - 0.5).abs() < 1e-12); // 15/10 - 1
        assert!((fwd[1] - 0.25).abs() < 1e-12); // 25/20 - 1
        assert!((fwd[2] - 0.5).abs() < 1e-12); // 18/12 - 1
        assert!(fwd[3].is_nan()); // p0 = 0.0 rejected
        assert!(fwd[4].is_nan() && fwd[5].is_nan() && fwd[6].is_nan() && fwd[7].is_nan());

        let c2c = compute_fwd_ret_plane(&c2c_compiled.fwd_nodes[0], &prices, 4, 2).unwrap();
        assert!(c2c[0].is_nan() && c2c[1].is_nan() && c2c[2].is_nan() && c2c[3].is_nan());
        assert!((c2c[4] - 0.5).abs() < 1e-12); // 15/10 - 1
        assert!((c2c[5] - 0.25).abs() < 1e-12); // 25/20 - 1
        assert!((c2c[6] - 0.5).abs() < 1e-12); // 18/12 - 1
        assert!(c2c[7].is_nan()); // p0 = 0.0 rejected

        // Shape mismatch rejected
        assert!(compute_fwd_ret_plane(&fwd_compiled.fwd_nodes[0], &prices, 5, 2).is_err());
    }

    fn reference_linear_wf_row(
        vals: &[f64],
        mask: Option<&[bool]>,
        transform: FeatureTransformKind,
        impute: ImputePolicy,
    ) -> Vec<f64> {
        let n = vals.len();
        let mut col_buf = vec![f64::NAN; n];
        for a in 0..n {
            let active = mask.is_none_or(|m| m[a]);
            col_buf[a] = if active && vals[a].is_finite() {
                vals[a]
            } else {
                f64::NAN
            };
        }
        transform_cs_row_in_place(&mut col_buf, transform);
        match impute {
            ImputePolicy::Zero => {
                for a in 0..n {
                    let active = mask.is_none_or(|m| m[a]);
                    if active && !col_buf[a].is_finite() {
                        col_buf[a] = 0.0;
                    }
                }
            }
            ImputePolicy::Median => {
                let mut finite: Vec<f64> =
                    col_buf.iter().copied().filter(|v| v.is_finite()).collect();
                let fill = if finite.is_empty() {
                    0.0
                } else {
                    finite.sort_by(f64::total_cmp);
                    let mid = finite.len() / 2;
                    if finite.len().is_multiple_of(2) {
                        0.5 * (finite[mid - 1] + finite[mid])
                    } else {
                        finite[mid]
                    }
                };
                for a in 0..n {
                    let active = mask.is_none_or(|m| m[a]);
                    if active && !col_buf[a].is_finite() {
                        col_buf[a] = fill;
                    }
                }
            }
            ImputePolicy::Drop => {}
        }
        col_buf
    }

    fn assert_bit_identical(actual: &[f64], expected: &[f64], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if a.is_nan() && e.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{ctx}[{i}]: actual={a:?} ({:#x}) != expected={e:?} ({:#x})",
                a.to_bits(),
                e.to_bits()
            );
        }
    }

    #[test]
    fn af095_af093_transform_and_impute_cs_row_bit_parity_all_modes() {
        type ParityCase<'a> = (&'a str, &'a [f64], Option<&'a [bool]>);
        let cases: &[ParityCase<'_>] = &[
            (
                "skewed_with_ties_nan_inf_and_mask",
                &[
                    10.0,
                    -0.0,
                    2.0,
                    2.0,
                    f64::NAN,
                    f64::INFINITY,
                    100.0,
                    -5.0,
                    f64::NEG_INFINITY,
                ],
                Some(&[true, true, true, true, true, true, false, true, false]),
            ),
            (
                "unmasked_even_finite_count",
                &[1.0, 2.0, f64::NAN, 10.0, 100.0, f64::INFINITY],
                None,
            ),
            (
                "all_nan_active_with_masked_finite",
                &[f64::NAN, f64::NAN, 42.0, f64::INFINITY],
                Some(&[true, true, false, true]),
            ),
            (
                "single_finite_active",
                &[f64::NAN, 7.5, 99.0, f64::NAN],
                Some(&[true, true, false, false]),
            ),
            (
                "constant_cross_section",
                &[3.0, 3.0, 3.0, f64::NAN],
                Some(&[true, true, true, true]),
            ),
        ];

        let transforms = [
            FeatureTransformKind::None,
            FeatureTransformKind::CsRank,
            FeatureTransformKind::CsZScore,
            FeatureTransformKind::CsRankGauss,
        ];
        let imputes = [ImputePolicy::Zero, ImputePolicy::Median, ImputePolicy::Drop];

        for &(case_name, vals, mask) in cases {
            for &transform in &transforms {
                for &impute in &imputes {
                    let actual = transform_and_impute_cs_row(vals, mask, transform, impute);
                    let expected = reference_linear_wf_row(vals, mask, transform, impute);
                    assert_bit_identical(
                        &actual,
                        &expected,
                        &format!("{case_name}/{transform:?}/{impute:?}"),
                    );
                    if let Some(m) = mask {
                        for (i, &active) in m.iter().enumerate() {
                            if !active {
                                assert!(
                                    actual[i].is_nan(),
                                    "{case_name}/{transform:?}/{impute:?}[{i}]: masked-out cell must stay NaN, got {}",
                                    actual[i]
                                );
                            }
                        }
                    }
                }
            }
        }

        // Verify ddof=1 on CsZScore and exact ndtri((avg_rank - 0.5)/N) on CsRankGauss.
        let z = transform_and_impute_cs_row(
            &[1.0, 2.0, 3.0, f64::NAN],
            None,
            FeatureTransformKind::CsZScore,
            ImputePolicy::Zero,
        );
        assert!((z[0] - (-1.0)).abs() < 1e-14);
        assert!((z[1] - 0.0).abs() < 1e-14);
        assert!((z[2] - 1.0).abs() < 1e-14);
        assert_eq!(z[3], 0.0);

        // Skewed CsZScore with ImputePolicy::Median fills with median of transformed z-scores.
        let z_med = transform_and_impute_cs_row(
            &[0.0, 0.0, 0.0, 100.0, f64::NAN],
            None,
            FeatureTransformKind::CsZScore,
            ImputePolicy::Median,
        );
        assert!(z_med[4] < -0.4);
        assert_eq!(z_med[4].to_bits(), z_med[0].to_bits());
    }
}
