//! Thin financial adapter mapping `alfars-contracts` `IntradayBarAxis::session_ranges()`
//! onto pure L2a `alfars_learn::cross_impact`.

use alfars_contracts::market::intraday::IntradayBarAxis;

pub use alfars_learn::cross_impact::{
    CrossImpactConfig, CrossImpactDayFit, CrossImpactPenalty, CrossImpactSlicePanel,
    CrossImpactWalkForwardResult,
};

use crate::error::StratError;

/// Borrowed intraday bar panel paired with a validated L0b [`IntradayBarAxis`].
#[derive(Debug, Clone, Copy)]
pub struct CrossImpactDayPanel<'a> {
    pub axis: &'a IntradayBarAxis,
    pub features: &'a [f64],
    pub targets: &'a [f64],
    pub n_assets: usize,
    pub n_features: usize,
}

fn to_session_ranges(axis: &IntradayBarAxis) -> Vec<(usize, usize)> {
    axis.session_ranges()
        .into_iter()
        .map(|(_, start, end)| (start, end))
        .collect()
}

/// Fit causal cross-impact models on `train_days` and predict strictly intra-session on `test_day`.
pub fn fit_predict_cross_impact_day(
    train_days: &[CrossImpactDayPanel<'_>],
    test_day: &CrossImpactDayPanel<'_>,
    cfg: &CrossImpactConfig,
) -> Result<CrossImpactDayFit, StratError> {
    let train_ranges: Vec<Vec<(usize, usize)>> = train_days
        .iter()
        .map(|d| to_session_ranges(d.axis))
        .collect();
    let test_ranges = to_session_ranges(test_day.axis);
    let train_slices: Vec<CrossImpactSlicePanel<'_>> = train_days
        .iter()
        .zip(&train_ranges)
        .map(|(d, ranges)| CrossImpactSlicePanel {
            session_ranges: ranges,
            features: d.features,
            targets: d.targets,
            n_bars: d.axis.n_bars(),
            n_assets: d.n_assets,
            n_features: d.n_features,
        })
        .collect();
    let test_slice = CrossImpactSlicePanel {
        session_ranges: &test_ranges,
        features: test_day.features,
        targets: test_day.targets,
        n_bars: test_day.axis.n_bars(),
        n_assets: test_day.n_assets,
        n_features: test_day.n_features,
    };
    alfars_learn::cross_impact::fit_predict_cross_impact_day(&train_slices, &test_slice, cfg)
        .map_err(StratError::from)
}

/// Run rolling multi-day walk-forward cross-impact estimation over [`CrossImpactDayPanel`] slices.
pub fn run_cross_impact_walkforward(
    days: &[CrossImpactDayPanel<'_>],
    cfg: &CrossImpactConfig,
) -> Result<CrossImpactWalkForwardResult, StratError> {
    let all_ranges: Vec<Vec<(usize, usize)>> =
        days.iter().map(|d| to_session_ranges(d.axis)).collect();
    let slices: Vec<CrossImpactSlicePanel<'_>> = days
        .iter()
        .zip(&all_ranges)
        .map(|(d, ranges)| CrossImpactSlicePanel {
            session_ranges: ranges,
            features: d.features,
            targets: d.targets,
            n_bars: d.axis.n_bars(),
            n_assets: d.n_assets,
            n_features: d.n_features,
        })
        .collect();
    alfars_learn::cross_impact::run_cross_impact_walkforward(&slices, cfg).map_err(StratError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_contracts::market::intraday::SessionSegment;

    #[test]
    fn intraday_axis_adapter_delegates_session_ranges_to_alfars_learn() {
        let s0 = SessionSegment::new(0, 34_200_000, 34_236_000).unwrap(); // 12 bars at 3s
        let s1 = SessionSegment::new(1, 46_800_000, 46_836_000).unwrap(); // 12 bars at 3s
        let axis = IntradayBarAxis::from_segments(3_000, vec![s0, s1]).unwrap();
        let n_bars = axis.n_bars();
        let n_assets = 2usize;

        let mut day_feats = Vec::new();
        let mut day_targs = Vec::new();
        for d in 0..4usize {
            let mut x = vec![0.0; n_bars * n_assets * n_assets];
            let mut y = vec![0.0; n_bars * n_assets];
            for t in 0..n_bars {
                let f0 = ((d * 17 + t * 5) % 19) as f64 / 9.5 - 1.0;
                let f1 = ((d * 11 + t * 7) % 23) as f64 / 11.5 - 1.0;
                for i in 0..n_assets {
                    x[(t * n_assets + i) * n_assets] = f0;
                    x[(t * n_assets + i) * n_assets + 1] = f1;
                }
                if t + 1 < n_bars {
                    y[(t + 1) * n_assets] = 0.4 * f0 + 0.1 * f1;
                    y[(t + 1) * n_assets + 1] = -0.1 * f0 + 0.5 * f1;
                }
            }
            day_feats.push(x);
            day_targs.push(y);
        }
        let panels: Vec<CrossImpactDayPanel<'_>> = (0..4)
            .map(|d| CrossImpactDayPanel {
                axis: &axis,
                features: &day_feats[d],
                targets: &day_targs[d],
                n_assets,
                n_features: n_assets,
            })
            .collect();
        let cfg = CrossImpactConfig {
            train_days: 2,
            horizon_bars: 1,
            latency_bars: 0,
            ..Default::default()
        };
        let res = run_cross_impact_walkforward(&panels, &cfg).unwrap();
        assert_eq!(res.day_fits.len(), 2);
        // Session boundaries (bar 0, 11, 12, 23) must remain NaN
        for &b in &[0, 11, 12, 23] {
            assert!(res.day_fits[0].predictions[b * n_assets].is_nan());
        }
    }
}
