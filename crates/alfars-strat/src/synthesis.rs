//! Internal signal synthesis math kernels (module-internal).

use crate::error::StratError;
use crate::method::{BuiltinMethod, SynthesisMethod};
use crate::online::{InitWeights, MwuConfig, MwuLoss};
use crate::signal::SignalValues;
use crate::version::SynthesisParamVersion;
use crate::weight::{BuiltinPayload, WeightVersion};
use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::TradingDate;
use alfars_data::ColumnSlice;
use alfars_expr::FactorValue;
use ndarray::{Array1, Array2};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// A-02 validation
// ---------------------------------------------------------------------------

pub struct Shape {
    pub rows: usize,
    pub assets: usize,
}

pub fn validate_factors(factors: &[FactorValue]) -> Result<Shape, StratError> {
    if factors.is_empty() {
        return Err(StratError::FitInput {
            detail: "no factors".into(),
        });
    }
    let rows = factors[0].dates().len();
    let assets = factors[0].instruments().len();
    if rows == 0 {
        return Err(StratError::FitInput {
            detail: "empty rows".into(),
        });
    }
    for f in factors.iter().skip(1) {
        if f.dates().len() != rows || f.instruments().len() != assets {
            return Err(StratError::FitInput {
                detail: "factor shape mismatch (rows/instruments)".into(),
            });
        }
        if f.dates() != factors[0].dates() {
            return Err(StratError::FitInput {
                detail: "factor date axis mismatch".into(),
            });
        }
        if f.instruments() != factors[0].instruments() {
            return Err(StratError::FitInput {
                detail: "factor instrument axis mismatch".into(),
            });
        }
    }
    let cells = rows * assets;
    for f in factors {
        if f.values().len() != cells || f.missing().len() != cells {
            return Err(StratError::FitInput {
                detail: "factor values/missing length mismatch".into(),
            });
        }
    }
    Ok(Shape { rows, assets })
}

fn factor_matrix(f: &FactorValue) -> Array2<f64> {
    Array2::from_shape_vec(
        (f.dates().len(), f.instruments().len()),
        f.values().to_vec(),
    )
    .expect("FactorValue validates its PanelCore shape")
}

fn returns_from_slice(
    slice: &ColumnSlice,
    assets: usize,
) -> Result<(Array2<f64>, Vec<Option<MissingReason>>), StratError> {
    let rows = slice.rows.len();
    let (field, values) = slice.columns.first().ok_or_else(|| StratError::FitInput {
        detail: "forward_returns slice has no columns".into(),
    })?;
    if values.len() != rows * assets {
        return Err(StratError::FitInput {
            detail: format!(
                "forward_returns length {} != rows {} x assets {}",
                values.len(),
                rows,
                assets
            ),
        });
    }
    // cr-057alpha §A-bis: missing is per-column; the forward-returns slice
    // is single-column, so the reason vector comes from that column's entry.
    let missing_col = slice.missing.iter().find(|(f, _)| f == field);
    if let Some((_, m)) = missing_col
        && !m.is_empty()
        && m.len() != values.len()
    {
        return Err(StratError::FitInput {
            detail: "forward_returns missing length mismatch".into(),
        });
    }
    let mut mat = Array2::zeros((rows, assets));
    for (i, v) in values.iter().enumerate() {
        mat[[i / assets, i % assets]] = *v;
    }
    let missing = match missing_col {
        Some((_, m)) if !m.is_empty() => m.clone(),
        _ => vec![None; values.len()],
    };
    Ok((mat, missing))
}

// ---------------------------------------------------------------------------
// A-04 / A-05 cross-sectional transforms
// ---------------------------------------------------------------------------

pub fn assign_percentiles(pairs: &mut [(usize, f64)], out: &mut [f64]) {
    // In-place sorting needs no heap workspace; equal values share one mean rank.
    pairs.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let n = pairs.len();
    if n < 2 {
        out.fill(f64::NAN);
        return;
    }
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j < n && pairs[j].1 == pairs[i].1 {
            j += 1;
        }
        let rank = ((i + j - 1) as f64) / 2.0 / (n - 1) as f64;
        for &(asset, _) in &pairs[i..j] {
            out[asset] = rank;
        }
        i = j;
    }
}

fn ordered_mean(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0.0;
    for value in values {
        sum += value;
        count += 1.0;
    }
    if count > 0.0 { sum / count } else { f64::NAN }
}

fn to_percentiles(mat: &Array2<f64>) -> Array2<f64> {
    let (rows, cols) = mat.dim();
    let mut out = Array2::zeros((rows, cols));
    let mut scratch = Vec::new();
    for t in 0..rows {
        let mut pairs: Vec<(usize, f64)> = (0..cols)
            .filter(|&a| mat[[t, a]].is_finite())
            .map(|a| (a, mat[[t, a]]))
            .collect();
        let mut row = out.row_mut(t);
        if let Some(slice) = row.as_slice_mut() {
            assign_percentiles(&mut pairs, slice);
        } else {
            scratch.clear();
            scratch.resize(cols, 0.0);
            assign_percentiles(&mut pairs, &mut scratch);
            for (dst, &src) in row.iter_mut().zip(&scratch) {
                *dst = src;
            }
        }
    }
    out
}

fn zscore_rows(mat: &Array2<f64>) -> Array2<f64> {
    let (rows, cols) = mat.dim();
    let mut out = Array2::zeros((rows, cols));
    for t in 0..rows {
        let row = mat.row(t);
        let finite: Vec<f64> = row.iter().filter(|&&x| x.is_finite()).copied().collect();
        if finite.len() < 2 {
            out.row_mut(t).fill(f64::NAN);
            continue;
        }
        let mean = finite.iter().sum::<f64>() / finite.len() as f64;
        let var =
            finite.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (finite.len() - 1) as f64;
        let std = var.sqrt();
        if std < 1e-15 {
            out.row_mut(t).fill(0.0);
            continue;
        }
        for a in 0..cols {
            out[[t, a]] = if mat[[t, a]].is_finite() {
                (mat[[t, a]] - mean) / std
            } else {
                f64::NAN
            };
        }
    }
    out
}

// ---------------------------------------------------------------------------
// A-09 daily IC and online accumulators
// ---------------------------------------------------------------------------

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return f64::NAN;
    }
    let mx = x.iter().sum::<f64>() / n as f64;
    let my = y.iter().sum::<f64>() / n as f64;
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx <= 0.0 || vy <= 0.0 {
        f64::NAN
    } else {
        cov / (vx * vy).sqrt()
    }
}

fn daily_ic(factor_row: &[f64], return_row: &[f64]) -> f64 {
    let mut fx = Vec::new();
    let mut ry = Vec::new();
    for a in 0..factor_row.len().min(return_row.len()) {
        let f = factor_row[a];
        let r = return_row[a];
        if f.is_finite() && r.is_finite() {
            fx.push(f);
            ry.push(r);
        }
    }
    pearson(&fx, &ry)
}

struct IcAccum {
    count: u64,
    sum: f64,
    sum_sq: f64,
    pending: Option<f64>,
    ring: Option<(usize, VecDeque<f64>)>,
}

impl IcAccum {
    fn new(lookback_days: Option<usize>) -> Self {
        Self {
            count: 0,
            sum: 0.0,
            sum_sq: 0.0,
            pending: None,
            ring: lookback_days.map(|w| (w, VecDeque::with_capacity(w.min(1024)))),
        }
    }

    fn push_day(&mut self, ic: f64) {
        if let Some(prev) = self.pending.replace(ic) {
            self.commit(prev);
        }
    }

    fn commit(&mut self, v: f64) {
        if let Some((cap, ring)) = &mut self.ring
            && *cap > 0
        {
            if ring.len() == *cap {
                ring.pop_front();
            }
            ring.push_back(v);
        }
        if v.is_nan() {
            return;
        }
        self.count += 1;
        self.sum += v;
        self.sum_sq += v * v;
    }

    fn stats(&self) -> (f64, f64) {
        if self.count < 2 {
            return (f64::NAN, f64::NAN);
        }
        let n = self.count as f64;
        let mean = self.sum / n;
        let var = ((self.sum_sq - self.sum * self.sum / n) / (n - 1.0)).max(0.0);
        let std = var.sqrt();
        let ir = if std == 0.0 { f64::NAN } else { mean / std };
        (mean, ir)
    }

    fn window(&self) -> Vec<f64> {
        match &self.ring {
            Some((_, ring)) => ring.iter().copied().filter(|v| v.is_finite()).collect(),
            None => Vec::new(),
        }
    }

    fn effective_mean(&self, lookback: Option<usize>) -> Result<f64, StratError> {
        let (full_mean, _) = self.stats();
        let mean = match lookback {
            Some(_) => {
                let win = self.window();
                if win.is_empty() {
                    full_mean
                } else {
                    win.iter().sum::<f64>() / win.len() as f64
                }
            }
            None => full_mean,
        };
        if mean.is_nan() {
            Err(StratError::FitInput {
                detail: "fewer than 2 valid IC days".into(),
            })
        } else {
            Ok(mean)
        }
    }

    fn effective_ir(&self, lookback: Option<usize>) -> Result<f64, StratError> {
        let (_, full_ir) = self.stats();
        let ir = match lookback {
            Some(_) => {
                let win = self.window();
                if win.len() >= 2 {
                    let m = win.iter().sum::<f64>() / win.len() as f64;
                    let v =
                        win.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (win.len() - 1) as f64;
                    if v > 1e-15 { m / v.sqrt() } else { 0.0 }
                } else {
                    full_ir
                }
            }
            None => full_ir,
        };
        if ir.is_nan() {
            Err(StratError::FitInput {
                detail: "fewer than 2 valid IC days".into(),
            })
        } else {
            Ok(ir)
        }
    }

    #[allow(dead_code)] // DEBT-040: strat seam/contract surface (DEBT-049 or global-seam CR)
    fn committed_ics(&self) -> Vec<f64> {
        // Reconstruct the committed finite IC series from the ring when
        // present, otherwise from the raw day series is unavailable; MWU
        // keeps its own series (see fit_mwu).
        match &self.ring {
            Some((_, ring)) => ring.iter().copied().collect(),
            None => Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Ridge (A-12) and PCA (A-13) accumulators
// ---------------------------------------------------------------------------

struct RidgeAccum {
    n: u64,
    xtx: Vec<f64>,
    xty: Vec<f64>,
}

impl RidgeAccum {
    fn new(p: usize) -> Self {
        Self {
            n: 0,
            xtx: vec![0.0; p * p],
            xty: vec![0.0; p],
        }
    }

    fn push_row(&mut self, x: &[f64], y: f64) {
        let p = x.len();
        self.n += 1;
        for i in 0..p {
            for j in i..p {
                let v = x[i] * x[j];
                self.xtx[i * p + j] += v;
                if j != i {
                    self.xtx[j * p + i] += v;
                }
            }
            self.xty[i] += x[i] * y;
        }
    }

    fn solve(&self, alpha: f64) -> Result<Array1<f64>, StratError> {
        let p = self.xty.len();
        if alpha < 0.0 {
            return Err(StratError::FitInput {
                detail: "alpha must be non-negative".into(),
            });
        }
        if self.n < p as u64 {
            return Err(StratError::FitInput {
                detail: "insufficient clean samples for ridge regression".into(),
            });
        }
        let mut a =
            Array2::from_shape_vec((p, p), self.xtx.clone()).map_err(|e| StratError::FitInput {
                detail: format!("ridge Gram matrix shape mismatch: {e}"),
            })?;
        for i in 0..p {
            a[[i, i]] += alpha + 1e-10;
        }
        let (a_slice, _) = a.into_raw_vec_and_offset();
        let a_na = nalgebra::DMatrix::from_vec(p, p, a_slice);
        let b_na = nalgebra::DVector::from_vec(self.xty.to_vec());
        let cholesky =
            nalgebra::linalg::Cholesky::new(a_na).ok_or_else(|| StratError::FitInput {
                detail: "ridge Gram matrix is not positive definite".into(),
            })?;
        let w = cholesky.solve(&b_na);
        Ok(Array1::from_vec(w.as_slice().to_vec()))
    }
}

struct PcaAccum {
    n: u64,
    sum: Vec<f64>,
    cross: Vec<f64>,
}

impl PcaAccum {
    fn new(p: usize) -> Self {
        Self {
            n: 0,
            sum: vec![0.0; p],
            cross: vec![0.0; p * p],
        }
    }

    fn push_row(&mut self, x: &[f64]) {
        let p = x.len();
        self.n += 1;
        for i in 0..p {
            self.sum[i] += x[i];
            for j in i..p {
                let v = x[i] * x[j];
                self.cross[i * p + j] += v;
                if j != i {
                    self.cross[j * p + i] += v;
                }
            }
        }
    }

    fn covariance(&self) -> Result<Array2<f64>, StratError> {
        let p = self.sum.len();
        if self.n < 2 {
            return Err(StratError::FitInput {
                detail: "insufficient clean samples for PCA".into(),
            });
        }
        let n = self.n as f64;
        let mut cov = Array2::zeros((p, p));
        for i in 0..p {
            for j in 0..p {
                cov[[i, j]] = (self.cross[i * p + j] - self.sum[i] * self.sum[j] / n) / (n - 1.0);
            }
        }
        Ok(cov)
    }
}

fn pca_from_covariance(
    cov: &Array2<f64>,
    n_components: usize,
) -> Result<(Array2<f64>, Vec<f64>), StratError> {
    let p = cov.nrows();
    let k = n_components.min(p);
    if k == 0 {
        return Err(StratError::FitInput {
            detail: "n_components must be >= 1".into(),
        });
    }
    let (cov_slice, _) = cov.clone().into_raw_vec_and_offset();
    let cov_na = nalgebra::DMatrix::from_vec(p, p, cov_slice);
    let eigen = nalgebra::linalg::SymmetricEigen::new(cov_na);
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..p)
        .map(|i| {
            let ev = eigen.eigenvalues[i];
            let vec: Vec<f64> = eigen.eigenvectors.column(i).iter().copied().collect();
            (ev, vec)
        })
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let components_flat: Vec<f64> = pairs.iter().take(k).flat_map(|(_, v)| v.clone()).collect();
    let components =
        Array2::from_shape_vec((p, k), components_flat).map_err(|e| StratError::FitInput {
            detail: format!("PCA components shape mismatch: {e}"),
        })?;
    let explained: Vec<f64> = pairs.iter().take(k).map(|(v, _)| v.abs()).collect();
    let total: f64 = pairs.iter().map(|(v, _)| v.abs()).sum();
    let explained = if total > 1e-12 {
        explained.iter().map(|v| v / total).collect()
    } else {
        vec![0.0; k]
    };
    Ok((components, explained))
}

fn varimax_rotate(loadings: &Array2<f64>, max_iter: usize, tol: f64) -> Array2<f64> {
    let (p, k) = loadings.dim();
    if k < 2 {
        return loadings.clone();
    }
    let mut l = loadings.clone();
    let mut h = Array1::zeros(p);
    for i in 0..p {
        let mut sum_sq = 0.0;
        for j in 0..k {
            sum_sq += l[[i, j]] * l[[i, j]];
        }
        h[i] = sum_sq.sqrt().max(1e-15);
    }
    for _sweep in 0..max_iter {
        let mut max_angle = 0.0_f64;
        for j in 0..(k - 1) {
            for m in (j + 1)..k {
                let mut a = 0.0_f64;
                let mut b = 0.0_f64;
                let mut c = 0.0_f64;
                let mut d = 0.0_f64;
                for i in 0..p {
                    let x = l[[i, j]] / h[i];
                    let y = l[[i, m]] / h[i];
                    let u = x * x - y * y;
                    let v = 2.0 * x * y;
                    a += u;
                    b += v;
                    c += u * u - v * v;
                    d += 2.0 * u * v;
                }
                let p_f = p as f64;
                let num = d - 2.0 * a * b / p_f;
                let den = c - (a * a - b * b) / p_f;
                let phi = if den.abs() > 1e-15 {
                    0.25 * (num / den).atan()
                } else {
                    std::f64::consts::FRAC_PI_4
                };
                if phi.abs() > max_angle {
                    max_angle = phi.abs();
                }
                let cos = phi.cos();
                let sin = phi.sin();
                for i in 0..p {
                    let lj = l[[i, j]];
                    let lm = l[[i, m]];
                    l[[i, j]] = lj * cos + lm * sin;
                    l[[i, m]] = -lj * sin + lm * cos;
                }
            }
        }
        if max_angle < tol {
            break;
        }
    }
    l
}

// ---------------------------------------------------------------------------
// A-14 state features and deterministic k-means
// ---------------------------------------------------------------------------

fn composite_matrix(factors: &[FactorValue]) -> Array2<f64> {
    let mats: Vec<Array2<f64>> = factors.iter().map(factor_matrix).collect();
    let (rows, cols) = mats[0].dim();
    let mut out = Array2::zeros((rows, cols));
    for t in 0..rows {
        for a in 0..cols {
            let mut sum = 0.0;
            let mut count = 0.0;
            for m in &mats {
                let v = m[[t, a]];
                if v.is_finite() {
                    sum += v;
                    count += 1.0;
                }
            }
            out[[t, a]] = if count > 0.0 { sum / count } else { f64::NAN };
        }
    }
    out
}

fn state_features(composite: &Array2<f64>) -> Array2<f64> {
    let (n, _) = composite.dim();
    let mut f = Array2::zeros((n, 4));
    for t in 1..n {
        let prev = composite.row(t - 1);
        let vals: Vec<f64> = prev.iter().filter(|&&x| x.is_finite()).copied().collect();
        if !vals.is_empty() {
            let m = vals.iter().sum::<f64>() / vals.len() as f64;
            f[[t, 0]] = m;
            if vals.len() >= 2 {
                let var =
                    vals.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (vals.len() - 1) as f64;
                f[[t, 1]] = var.sqrt();
            }
        }
        let start = t.saturating_sub(20);
        let mut hist: Vec<f64> = Vec::new();
        for d in start..t {
            let row: Vec<f64> = composite
                .row(d)
                .iter()
                .filter(|&&x| x.is_finite())
                .copied()
                .collect();
            if !row.is_empty() {
                hist.push(row.iter().sum::<f64>() / row.len() as f64);
            }
        }
        if hist.len() >= 2 {
            let hm = hist.iter().sum::<f64>() / hist.len() as f64;
            let var = hist.iter().map(|&x| (x - hm).powi(2)).sum::<f64>() / (hist.len() - 1) as f64;
            f[[t, 2]] = var.sqrt();
        }
        if !vals.is_empty() {
            let mut s = vals.clone();
            s.sort_by(|a, b| a.total_cmp(b));
            let mid = s.len() / 2;
            f[[t, 3]] = if s.len().is_multiple_of(2) {
                (s[mid - 1] + s[mid]) / 2.0
            } else {
                s[mid]
            };
        }
    }
    f
}

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f64 / (1u64 << 31) as f64) - 1.0
}

fn assign_nearest(row: &ndarray::ArrayView1<f64>, centroids: &Array2<f64>) -> usize {
    let k = centroids.nrows();
    let mut best = 0;
    let mut best_dist = f64::INFINITY;
    for j in 0..k {
        let d = row
            .iter()
            .zip(centroids.row(j).iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>();
        if d < best_dist {
            best_dist = d;
            best = j;
        }
    }
    best
}

fn kmeans(
    data: &Array2<f64>,
    k: usize,
    seed: u64,
) -> Result<(Array2<f64>, Vec<usize>), StratError> {
    if !(2..=10).contains(&k) {
        return Err(StratError::FitInput {
            detail: format!("n_states must be 2..=10, got {k}"),
        });
    }
    let (n, d) = data.dim();
    let clean: Vec<usize> = (0..n)
        .filter(|&i| data.row(i).iter().all(|v| v.is_finite()))
        .collect();
    if clean.len() < k {
        return Err(StratError::FitInput {
            detail: "clean feature rows fewer than n_states".into(),
        });
    }
    let mut rng = seed;
    let mut centroids = Array2::zeros((k, d));
    let first = ((lcg(&mut rng) + 1.0) * 0.5 * clean.len() as f64) as usize % clean.len();
    centroids.row_mut(0).assign(&data.row(clean[first]));
    for c in 1..k {
        let dists: Vec<f64> = clean
            .iter()
            .map(|&i| {
                let row = data.row(i);
                (0..c)
                    .map(|j| {
                        row.iter()
                            .zip(centroids.row(j).iter())
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum::<f64>()
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let sum: f64 = dists.iter().sum();
        if sum <= 1e-15 {
            // All remaining rows coincide with chosen centroids; pick by index.
            centroids
                .row_mut(c)
                .assign(&data.row(clean[c % clean.len()]));
        } else {
            let mut r = (lcg(&mut rng) + 1.0) * 0.5 * sum;
            let mut pick = clean.len() - 1;
            for (idx, dist) in dists.iter().enumerate() {
                r -= dist;
                if r <= 0.0 {
                    pick = idx;
                    break;
                }
            }
            centroids.row_mut(c).assign(&data.row(clean[pick]));
        }
    }
    let mut labels = vec![0usize; clean.len()];
    for _iter in 0..100 {
        for (idx, &i) in clean.iter().enumerate() {
            labels[idx] = assign_nearest(&data.row(i), &centroids);
        }
        let mut counts = vec![0usize; k];
        let mut sums = Array2::zeros((k, d));
        for (idx, &i) in clean.iter().enumerate() {
            let s = labels[idx];
            counts[s] += 1;
            for j in 0..d {
                sums[[s, j]] += data[[i, j]];
            }
        }
        let mut max_shift = 0.0_f64;
        for s in 0..k {
            if counts[s] == 0 {
                // Re-seed empty cluster to the farthest point from its centroid.
                let mut far = clean[0];
                let mut far_d = f64::NEG_INFINITY;
                for &i in &clean {
                    let dist = data
                        .row(i)
                        .iter()
                        .zip(centroids.row(s).iter())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>();
                    if dist > far_d {
                        far_d = dist;
                        far = i;
                    }
                }
                sums.row_mut(s).assign(&data.row(far));
                counts[s] = 1;
            }
            let old = centroids.row(s).to_owned();
            for j in 0..d {
                centroids[[s, j]] = sums[[s, j]] / counts[s] as f64;
            }
            max_shift = max_shift.max(
                old.iter()
                    .zip(centroids.row(s).iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max),
            );
        }
        if max_shift < 1e-9 {
            break;
        }
    }
    Ok((centroids, labels))
}

// ---------------------------------------------------------------------------
// Fit (A-05..A-16)
// ---------------------------------------------------------------------------

fn uniform_weights(factors: &[FactorValue]) -> Vec<(FactorId, f64)> {
    let n = factors.len() as f64;
    factors.iter().map(|f| (f.id.clone(), 1.0 / n)).collect()
}

fn normalize_weights(factors: &[FactorValue], raw: &[f64]) -> Vec<(FactorId, f64)> {
    let sum: f64 = raw.iter().map(|&m| m.max(0.0)).sum();
    if sum <= 1e-12 {
        uniform_weights(factors)
    } else {
        factors
            .iter()
            .zip(raw.iter())
            .map(|(f, &m)| (f.id.clone(), m.max(0.0) / sum))
            .collect()
    }
}

fn ic_series(factors: &[FactorValue], ret: &Array2<f64>) -> Vec<Vec<f64>> {
    let rows = factors[0].dates().len();
    let assets = factors[0].instruments().len();
    factors
        .iter()
        .map(|f| {
            let mat = factor_matrix(f);
            (0..rows)
                .map(|t| {
                    let fr: Vec<f64> = (0..assets).map(|a| mat[[t, a]]).collect();
                    let rr: Vec<f64> = (0..assets).map(|a| ret[[t, a]]).collect();
                    daily_ic(&fr, &rr)
                })
                .collect()
        })
        .collect()
}

fn fit_ic(
    method: &BuiltinMethod,
    factors: &[FactorValue],
    ret: &Array2<f64>,
) -> Result<Vec<(FactorId, f64)>, StratError> {
    let lookback = match method {
        BuiltinMethod::ICWeighted { lookback_days } => *lookback_days,
        BuiltinMethod::ICIRWeighted { lookback_days } => *lookback_days,
        _ => None,
    };
    let mut accums: Vec<IcAccum> = (0..factors.len()).map(|_| IcAccum::new(lookback)).collect();
    let rows = factors[0].dates().len();
    let assets = factors[0].instruments().len();
    for t in 0..rows {
        for (f_idx, f) in factors.iter().enumerate() {
            let mat = factor_matrix(f);
            let fr: Vec<f64> = (0..assets).map(|a| mat[[t, a]]).collect();
            let rr: Vec<f64> = (0..assets).map(|a| ret[[t, a]]).collect();
            accums[f_idx].push_day(daily_ic(&fr, &rr));
        }
    }
    let raw: Result<Vec<f64>, StratError> = match method {
        BuiltinMethod::ICWeighted { .. } => {
            accums.iter().map(|a| a.effective_mean(lookback)).collect()
        }
        BuiltinMethod::ICIRWeighted { .. } => {
            accums.iter().map(|a| a.effective_ir(lookback)).collect()
        }
        _ => unreachable!(),
    };
    Ok(normalize_weights(factors, &raw?))
}

/// CR-082 A-22: positive inverse-volatility weights over per-factor dated
/// factor-mimicking returns. Inputs are already lagged once by Expr; this
/// routine never shifts either values or labels.
fn fit_inverse_volatility(
    lookback_days: usize,
    min_observations: usize,
    volatility_floor: f64,
    factors: &[FactorValue],
    ret: &Array2<f64>,
) -> Result<Vec<(FactorId, f64)>, StratError> {
    if lookback_days < min_observations
        || min_observations < 2
        || !volatility_floor.is_finite()
        || volatility_floor <= 0.0
    {
        return Err(StratError::FitInput {
            detail: "inverse-volatility requires lookback >= min_observations >= 2 and a positive finite volatility floor".into(),
        });
    }
    let rows = factors[0].dates().len();
    let assets = factors[0].instruments().len();
    let mut risks = Vec::new();
    risks
        .try_reserve_exact(factors.len())
        .map_err(|_| StratError::FitInput {
            detail: "inverse-volatility risk allocation failed".into(),
        })?;
    for factor in factors {
        let z = zscore_rows(&factor_matrix(factor));
        let mut measured = Vec::new();
        measured
            .try_reserve_exact(lookback_days.min(rows))
            .map_err(|_| StratError::FitInput {
                detail: "inverse-volatility measured-return allocation failed".into(),
            })?;
        for t in 0..rows {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            let mut pairs = 0_usize;
            for a in 0..assets {
                let x = z[[t, a]];
                let y = ret[[t, a]];
                if x.is_finite() && y.is_finite() {
                    numerator += x * y;
                    denominator += x.abs();
                    pairs += 1;
                }
            }
            if pairs >= 2 && denominator > 0.0 {
                let value = numerator / denominator;
                if value.is_finite() {
                    measured.push(value);
                    if measured.len() > lookback_days {
                        measured.remove(0);
                    }
                }
            }
        }
        if measured.len() < min_observations {
            return Err(StratError::FitInput {
                detail: format!(
                    "inverse-volatility factor has {} measured dates, requires {min_observations}",
                    measured.len()
                ),
            });
        }
        let mean = measured.iter().sum::<f64>() / measured.len() as f64;
        let variance = measured
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (measured.len() - 1) as f64;
        let risk = variance.sqrt().max(volatility_floor);
        if !risk.is_finite() || risk <= 0.0 {
            return Err(StratError::FitInput {
                detail: "inverse-volatility risk is nonfinite".into(),
            });
        }
        risks.push(risk);
    }
    let normalizer = risks.iter().map(|risk| risk.recip()).sum::<f64>();
    if !normalizer.is_finite() || normalizer <= 0.0 {
        return Err(StratError::FitInput {
            detail: "inverse-volatility normalizer is nonfinite".into(),
        });
    }
    Ok(factors
        .iter()
        .zip(risks)
        .map(|(factor, risk)| (factor.id.clone(), risk.recip() / normalizer))
        .collect())
}

fn fit_ridge(
    alpha: f64,
    factors: &[FactorValue],
    ret: &Array2<f64>,
) -> Result<Vec<(FactorId, f64)>, StratError> {
    let p = factors.len();
    let rows = factors[0].dates().len();
    let assets = factors[0].instruments().len();
    let mut accum = RidgeAccum::new(p);
    let mats: Vec<Array2<f64>> = factors.iter().map(factor_matrix).collect();
    let mut x = vec![0.0; p];
    for t in 0..rows {
        for a in 0..assets {
            let y = ret[[t, a]];
            let mut ok = y.is_finite();
            for (f_idx, m) in mats.iter().enumerate() {
                let v = m[[t, a]];
                x[f_idx] = v;
                ok &= v.is_finite();
            }
            if ok {
                accum.push_row(&x, y);
            }
        }
    }
    let w = accum.solve(alpha)?;
    Ok(factors
        .iter()
        .zip(w.iter())
        .map(|(f, &wi)| (f.id.clone(), wi))
        .collect())
}

fn fit_pca(
    n_components: usize,
    rotate: bool,
    factors: &[FactorValue],
) -> Result<Vec<(FactorId, f64)>, StratError> {
    let p = factors.len();
    let rows = factors[0].dates().len();
    let assets = factors[0].instruments().len();
    let mut accum = PcaAccum::new(p);
    let mats: Vec<Array2<f64>> = factors.iter().map(factor_matrix).collect();
    let mut x = vec![0.0; p];
    for t in 0..rows {
        for a in 0..assets {
            let mut ok = true;
            for (f_idx, m) in mats.iter().enumerate() {
                let v = m[[t, a]];
                x[f_idx] = v;
                ok &= v.is_finite();
            }
            if ok {
                accum.push_row(&x);
            }
        }
    }
    let cov = accum.covariance()?;
    let (mut components, explained) = pca_from_covariance(&cov, n_components)?;
    if rotate {
        components = varimax_rotate(&components, 50, 1e-6);
    }
    let k = components.ncols();
    let w_sum: f64 = explained.iter().sum();
    let mut v = vec![0.0; p];
    for i in 0..p {
        let mut s = 0.0;
        for j in 0..k {
            s += components[[i, j]] * explained[j];
        }
        v[i] = if w_sum > 1e-15 { s / w_sum } else { 0.0 };
    }
    Ok(factors
        .iter()
        .zip(v.iter())
        .map(|(f, &vi)| (f.id.clone(), vi))
        .collect())
}

fn fit_state(
    n_states: usize,
    ic_lookback: usize,
    factors: &[FactorValue],
    ret: &Array2<f64>,
) -> Result<(Vec<(FactorId, f64)>, BuiltinPayload), StratError> {
    let rows = factors[0].dates().len();
    let composite = composite_matrix(factors);
    let feats = state_features(&composite);
    let (state_rows, eval_start) = if rows >= 60 {
        (rows / 2, rows / 2)
    } else {
        (rows, 0)
    };
    let state_feats = feats.slice(ndarray::s![..state_rows, ..]).to_owned();
    let (centroids, _) = kmeans(&state_feats, n_states, 42)?;
    let eval_feats = feats.slice(ndarray::s![eval_start.., ..]).to_owned();
    let labels: Vec<usize> = (0..eval_feats.nrows())
        .map(|t| assign_nearest(&eval_feats.row(t), &centroids))
        .collect();
    let n_eval = eval_feats.nrows();
    let ic_start = if ic_lookback == 0 || ic_lookback >= n_eval {
        0
    } else {
        n_eval - ic_lookback
    };
    let series = ic_series(factors, ret);
    let n_f = factors.len();
    let mut state_ic = vec![vec![0.0; n_states]; n_f];
    let mut state_counts = vec![0usize; n_states];
    for f_idx in 0..n_f {
        for t in ic_start..n_eval {
            let s = labels[t];
            let ic = series[f_idx][eval_start + t];
            if ic.is_finite() {
                state_ic[f_idx][s] += ic;
                state_counts[s] += 1;
            }
        }
    }
    for s in 0..n_states {
        if state_counts[s] > 0 {
            for row in &mut state_ic {
                row[s] /= state_counts[s] as f64;
            }
        }
    }
    let mut freq = vec![0.0; n_states];
    for &s in &labels {
        freq[s] += 1.0;
    }
    for v in &mut freq {
        if n_eval > 0 {
            *v /= n_eval as f64;
        }
    }
    let raw: Vec<f64> = (0..n_f)
        .map(|f| {
            (0..n_states)
                .map(|s| freq[s] * state_ic[f][s].max(0.0))
                .sum::<f64>()
        })
        .collect();
    let payload = BuiltinPayload::StateAware {
        centroids: centroids.rows().into_iter().map(|r| r.to_vec()).collect(),
        state_ic: state_ic.clone(),
    };
    Ok((normalize_weights(factors, &raw), payload))
}

fn mwu_loss(loss: &MwuLoss, period: &[f64]) -> f64 {
    let finite: Vec<f64> = period.iter().copied().filter(|v| v.is_finite()).collect();
    let mean = if finite.is_empty() {
        0.0
    } else {
        finite.iter().sum::<f64>() / finite.len() as f64
    };
    match loss {
        MwuLoss::SpearmanIC => -mean,
        MwuLoss::LongOnlyExcess { .. } => -mean,
        MwuLoss::RollingSharpe { window } => {
            let n = finite.len().min(*window);
            if n < 2 {
                return 0.0;
            }
            let tail = &finite[finite.len() - n..];
            let m = tail.iter().sum::<f64>() / n as f64;
            let var = tail.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64;
            if var < 1e-15 { 0.0 } else { -(m / var.sqrt()) }
        }
        MwuLoss::Composite { losses } => {
            let mut total = 0.0;
            for (l, w) in losses {
                total += w * mwu_loss(l, period);
            }
            total
        }
    }
}

fn fit_mwu(
    cfg: &MwuConfig,
    factors: &[FactorValue],
    ret: &Array2<f64>,
) -> Result<Vec<(FactorId, f64)>, StratError> {
    if cfg.learning_rate <= 0.0 || cfg.rebalance_freq == 0 {
        return Err(StratError::FitInput {
            detail: "mwu learning_rate must be > 0 and rebalance_freq > 0".into(),
        });
    }
    let n_f = factors.len();
    let series = ic_series(factors, ret);
    let n_days = factors[0].dates().len();
    let mut w: Vec<f64> = match cfg.init_weights {
        InitWeights::Uniform => vec![1.0 / n_f as f64; n_f],
        InitWeights::Regularized { shrinkage } => {
            let base = 1.0 / n_f as f64;
            vec![base * (1.0 - shrinkage) + shrinkage / n_f as f64; n_f]
        }
    };
    // Committed IC days exclude the last (pending) day, matching A-09.
    let committed = n_days.saturating_sub(1);
    if committed < cfg.min_history {
        return Ok(factors
            .iter()
            .zip(w.iter())
            .map(|(f, &wi)| (f.id.clone(), wi))
            .collect());
    }
    let mut period_start = 0;
    while period_start < committed {
        let period_end = (period_start + cfg.rebalance_freq).min(committed);
        let mut losses = Vec::with_capacity(n_f);
        for f_series in &series {
            let period: Vec<f64> = f_series[period_start..period_end].to_vec();
            losses.push(mwu_loss(&cfg.loss_type, &period));
        }
        for (wi, li) in w.iter_mut().zip(losses.iter()) {
            *wi *= (-cfg.learning_rate * li).exp();
        }
        let sum: f64 = w.iter().sum();
        if sum > 1e-15 {
            for wi in w.iter_mut() {
                *wi /= sum;
            }
        }
        period_start = period_end;
    }
    Ok(factors
        .iter()
        .zip(w.iter())
        .map(|(f, &wi)| (f.id.clone(), wi))
        .collect())
}

type SynthesisOutput = (Vec<(FactorId, f64)>, Option<BuiltinPayload>);

pub fn fit_synthesis(
    synthesis: &SynthesisMethod,
    factors: &[FactorValue],
    fwd: &ColumnSlice,
) -> Result<SynthesisOutput, StratError> {
    let shape = validate_factors(factors)?;
    if fwd.rows != factors[0].dates() {
        return Err(StratError::FitInput {
            detail: "forward_returns rows do not match factors".into(),
        });
    }
    let (ret, _ret_missing) = returns_from_slice(fwd, shape.assets)?;
    let method = match synthesis {
        SynthesisMethod::Builtin(m) => m,
        // cr-042: model track is routed by StratContract::fit before synthesis.
        SynthesisMethod::Model(_) => {
            return Err(StratError::Internal {
                detail: "model track must be handled by StratContract::fit".into(),
            });
        }
    };
    let (weights, payload) = match method {
        BuiltinMethod::EqualWeight | BuiltinMethod::RankAverage | BuiltinMethod::SignalWeighted => {
            (uniform_weights(factors), None)
        }
        BuiltinMethod::ICWeighted { .. } | BuiltinMethod::ICIRWeighted { .. } => {
            (fit_ic(method, factors, &ret)?, None)
        }
        BuiltinMethod::InverseVolatility {
            lookback_days,
            min_observations,
            volatility_floor,
        } => (
            fit_inverse_volatility(
                *lookback_days,
                *min_observations,
                *volatility_floor,
                factors,
                &ret,
            )?,
            None,
        ),
        BuiltinMethod::RidgeCombine { alpha } => (fit_ridge(*alpha, factors, &ret)?, None),
        BuiltinMethod::FactorZooCompress {
            n_components,
            rotate,
        } => (fit_pca(*n_components, *rotate, factors)?, None),
        BuiltinMethod::StateAware {
            n_states,
            ic_lookback,
        } => {
            let (w, p) = fit_state(*n_states, *ic_lookback, factors, &ret)?;
            (w, Some(p))
        }
        BuiltinMethod::FactorComfortZone {
            n_states,
            activity_pctile: _,
        } => {
            let (w, p) = fit_state(*n_states, 0, factors, &ret)?;
            (w, Some(p))
        }
        BuiltinMethod::Mwu(cfg) => (fit_mwu(cfg, factors, &ret)?, None),
    };
    Ok((weights, payload))
}

// ---------------------------------------------------------------------------
// Combine (A-03, A-06..A-16) — row-local
// ---------------------------------------------------------------------------

fn weight_map(wv: &WeightVersion) -> std::collections::HashMap<FactorId, f64> {
    wv.weights.iter().cloned().collect()
}

fn aggregate_reasons(factors: &[FactorValue], t: usize, a: usize) -> Option<MissingReason> {
    let mut has_zero = false;
    let mut has_finite = false;
    for f in factors {
        let i = t * f.instruments().len() + a;
        match f.missing()[i] {
            Some(MissingReason::NotTradable) => return Some(MissingReason::NotTradable),
            Some(MissingReason::Zero) => has_zero = true,
            Some(MissingReason::Missing) | Some(MissingReason::NotInUniverse) => {}
            None => {
                if f.values()[i].is_finite() {
                    has_finite = true;
                }
            }
        }
    }
    if has_finite {
        None
    } else if has_zero {
        Some(MissingReason::Zero)
    } else {
        Some(MissingReason::Missing)
    }
}

pub fn combine_factors(
    params: &SynthesisParamVersion,
    factors: &[FactorValue],
    method: &SynthesisMethod,
) -> Result<SignalValues, StratError> {
    let shape = validate_factors(factors)?;
    let wv = match params {
        SynthesisParamVersion::BuiltinWeight(w) => w,
        SynthesisParamVersion::ModelVersion(_) => {
            return Err(StratError::Internal {
                detail: "model track must be handled by StratContract::combine".into(),
            });
        }
    };
    let builtin = match method {
        SynthesisMethod::Builtin(m) => m,
        // cr-042: model track is routed by StratContract::combine before synthesis.
        SynthesisMethod::Model(_) => {
            return Err(StratError::Internal {
                detail: "model track must be handled by StratContract::combine".into(),
            });
        }
    };
    let n_f = factors.len();
    let cells = shape.rows * shape.assets;
    let mut values = vec![f64::NAN; cells];
    let mut missing = vec![None; cells];
    let mats: Vec<Array2<f64>> = factors.iter().map(factor_matrix).collect();
    let pct_mats: Vec<Array2<f64>> = mats.iter().map(to_percentiles).collect();
    let z_mats: Vec<Array2<f64>> = mats.iter().map(zscore_rows).collect();
    let wmap = weight_map(wv);
    if wmap.len() != n_f {
        return Err(StratError::ContractViolation {
            detail: "weight vector does not match factor count".into(),
        });
    }
    for f in factors {
        if !wmap.contains_key(&f.id) {
            return Err(StratError::ContractViolation {
                detail: format!("factor id {} not declared in weight version", f.id.as_u64()),
            });
        }
    }
    // State payload for StateAware/ComfortZone.
    let state = match wv.builtin_payload {
        Some(BuiltinPayload::StateAware {
            ref centroids,
            ref state_ic,
        }) => Some((centroids.clone(), state_ic.clone())),
        None => None,
    };
    let comfort_pctile = match builtin {
        BuiltinMethod::FactorComfortZone {
            activity_pctile, ..
        } => Some(*activity_pctile),
        _ => None,
    };
    let composite = if matches!(
        builtin,
        BuiltinMethod::StateAware { .. } | BuiltinMethod::FactorComfortZone { .. }
    ) {
        Some(composite_matrix(factors))
    } else {
        None
    };
    let feats = composite.as_ref().map(state_features);
    let mut day_states: Vec<usize> = Vec::new();
    if let (Some(f), Some((centroids, _))) = (feats.as_ref(), state.as_ref()) {
        let c_arr =
            Array2::from_shape_vec((centroids.len(), centroids[0].len()), centroids.concat())
                .map_err(|e| StratError::Internal {
                    detail: e.to_string(),
                })?;
        day_states = (0..f.nrows())
            .map(|t| assign_nearest(&f.row(t), &c_arr))
            .collect();
    }
    for t in 0..shape.rows {
        for a in 0..shape.assets {
            let i = t * shape.assets + a;
            let reason = aggregate_reasons(factors, t, a);
            missing[i] = reason;
            let finite_mask: Vec<bool> = (0..n_f).map(|f| mats[f][[t, a]].is_finite()).collect();
            let value = match builtin {
                BuiltinMethod::EqualWeight => ordered_mean(
                    (0..n_f)
                        .filter(|&f| finite_mask[f])
                        .map(|f| mats[f][[t, a]]),
                ),
                BuiltinMethod::RankAverage => {
                    ordered_mean(
                        (0..n_f)
                            .filter(|&f| finite_mask[f])
                            .map(|f| pct_mats[f][[t, a]]),
                    ) - 0.5
                }
                BuiltinMethod::SignalWeighted => {
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for (f, ok) in finite_mask.iter().enumerate() {
                        if *ok {
                            let z = z_mats[f][[t, a]];
                            let w = z.abs();
                            num += z * w;
                            den += w;
                        }
                    }
                    if den > 0.0 { num / den } else { f64::NAN }
                }
                BuiltinMethod::ICWeighted { .. }
                | BuiltinMethod::ICIRWeighted { .. }
                | BuiltinMethod::InverseVolatility { .. }
                | BuiltinMethod::Mwu(_) => {
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for (f, ok) in finite_mask.iter().enumerate() {
                        if *ok {
                            let w = wmap.get(&factors[f].id).copied().unwrap_or(0.0);
                            num += z_mats[f][[t, a]] * w;
                            den += w;
                        }
                    }
                    if den > 0.0 { num / den } else { f64::NAN }
                }
                BuiltinMethod::RidgeCombine { .. } => {
                    if finite_mask.iter().all(|&x| x) {
                        let mut s = 0.0;
                        for f in 0..n_f {
                            s += mats[f][[t, a]] * wmap.get(&factors[f].id).copied().unwrap_or(0.0);
                        }
                        s
                    } else {
                        f64::NAN
                    }
                }
                BuiltinMethod::FactorZooCompress { .. } => {
                    if finite_mask.iter().all(|&x| x) {
                        let mut s = 0.0;
                        for f in 0..n_f {
                            s += mats[f][[t, a]] * wmap.get(&factors[f].id).copied().unwrap_or(0.0);
                        }
                        s
                    } else {
                        f64::NAN
                    }
                }
                BuiltinMethod::StateAware { .. } | BuiltinMethod::FactorComfortZone { .. } => {
                    let (weights, active) = if let (Some((_, state_ic)), Some(&s)) =
                        (state.as_ref(), day_states.get(t))
                    {
                        let n_states = state_ic[0].len();
                        let raw: Vec<f64> = (0..n_f).map(|f| state_ic[f][s].max(0.0)).collect();
                        let active: Vec<bool> = if let Some(pctile) = comfort_pctile {
                            (0..n_f)
                                .map(|f| {
                                    let mut vals: Vec<f64> =
                                        (0..n_states).map(|st| state_ic[f][st]).collect();
                                    vals.sort_by(|x, y| x.total_cmp(y));
                                    let pct = if n_states == 1 {
                                        1.0
                                    } else {
                                        let pos = vals
                                            .iter()
                                            .position(|x| {
                                                x.total_cmp(&state_ic[f][s])
                                                    == std::cmp::Ordering::Equal
                                            })
                                            .unwrap_or(0);
                                        pos as f64 / (n_states - 1) as f64
                                    };
                                    pct >= pctile
                                })
                                .collect()
                        } else {
                            vec![true; n_f]
                        };
                        let sum: f64 = raw
                            .iter()
                            .zip(active.iter())
                            .map(|(w, a)| if *a { *w } else { 0.0 })
                            .sum();
                        if sum <= 1e-12 {
                            (vec![1.0 / n_f as f64; n_f], vec![true; n_f])
                        } else {
                            (
                                raw.iter()
                                    .zip(active.iter())
                                    .map(|(w, a)| if *a { *w / sum } else { 0.0 })
                                    .collect(),
                                active,
                            )
                        }
                    } else {
                        (vec![1.0 / n_f as f64; n_f], vec![true; n_f])
                    };
                    let _ = active;
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for (f, ok) in finite_mask.iter().enumerate() {
                        if *ok {
                            num += z_mats[f][[t, a]] * weights[f];
                            den += weights[f];
                        }
                    }
                    if den > 0.0 { num / den } else { f64::NAN }
                }
            };
            values[i] = value;
        }
    }
    // Invariant: no bare NaN — a computed NaN (e.g. zero-weight cell in
    // SignalWeighted) carries a Missing reason (A-03).
    for (v, m) in values.iter_mut().zip(missing.iter_mut()) {
        if v.is_nan() && m.is_none() {
            *m = Some(MissingReason::Missing);
        }
    }
    Ok(SignalValues::new(
        factors[0].dates().to_vec(),
        factors[0].instruments().to_vec(),
        values,
        missing,
    )?)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewMethod {
    EqualWeight,
    RankAverage,
    ZScoreAverage,
    RankGaussAverage,
}

impl PreviewMethod {
    pub fn parse(name: &str) -> Result<Self, StratError> {
        match name {
            "equal_weight" => Ok(Self::EqualWeight),
            "rank_average" => Ok(Self::RankAverage),
            "zscore_average" => Ok(Self::ZScoreAverage),
            "rank_gauss_average" => Ok(Self::RankGaussAverage),
            _ => Err(StratError::InvalidRequest {
                detail: "preview method must be equal_weight, rank_average, zscore_average, or rank_gauss_average".into(),
            }),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::EqualWeight => "equal_weight",
            Self::RankAverage => "rank_average",
            Self::ZScoreAverage => "zscore_average",
            Self::RankGaussAverage => "rank_gauss_average",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingPolicy {
    Renormalize,
    Zero,
    Drop,
}

impl MissingPolicy {
    pub fn parse(name: &str) -> Result<Self, StratError> {
        match name {
            "renormalize" => Ok(Self::Renormalize),
            "zero" => Ok(Self::Zero),
            "drop" => Ok(Self::Drop),
            other => Err(StratError::InvalidRequest {
                detail: format!(
                    "unknown missing_policy {other:?}; expected 'renormalize', 'zero', or 'drop'"
                ),
            }),
        }
    }
}

/// Extended stateless preview supporting standardized cross-sectional methods
/// (`equal_weight`, `rank_average`, `zscore_average`, `rank_gauss_average`),
/// custom weights, PIT mask scoping, and missingness policies (AF-017).
pub fn preview_ext(
    method: PreviewMethod,
    panels: &[&alfars_data::PanelWire],
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
    missing_policy: MissingPolicy,
    max_bytes: usize,
) -> Result<SignalValues, StratError> {
    if weights.is_none()
        && mask.is_none()
        && missing_policy == MissingPolicy::Renormalize
        && matches!(
            method,
            PreviewMethod::EqualWeight | PreviewMethod::RankAverage
        )
    {
        let builtin = match method {
            PreviewMethod::EqualWeight => BuiltinMethod::EqualWeight,
            PreviewMethod::RankAverage => BuiltinMethod::RankAverage,
            _ => unreachable!(),
        };
        return preview(&builtin, panels, max_bytes);
    }

    let first = panels[0];
    let n_dates = first.dates.len();
    let assets = first.instruments.len();
    let cells = first.values.len();
    let k = panels.len();
    let limit_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let required = cells
        .checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>())
        .and_then(|n| {
            n.checked_add(
                k.checked_mul(assets)?
                    .checked_mul(std::mem::size_of::<f64>())?,
            )
        })
        .and_then(|n| n.checked_add(n_dates.checked_mul(std::mem::size_of::<TradingDate>())?))
        .and_then(|n| {
            n.checked_add(
                assets.checked_mul(std::mem::size_of::<alfars_core::ids::InstrumentId>())?,
            )
        })
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: limit_u64,
            stage: crate::StratStage::SignalAssembly,
        })?;
    if required > max_bytes {
        return Err(StratError::ResourceLimit {
            requested: u64::try_from(required).unwrap_or(u64::MAX),
            limit: limit_u64,
            stage: crate::StratStage::SignalAssembly,
        });
    }
    let w_vec: Vec<f64> = match weights {
        Some(ws) => {
            if ws.len() != k {
                return Err(StratError::InvalidRequest {
                    detail: format!(
                        "preview weights length {} does not match factor count {k}",
                        ws.len()
                    ),
                });
            }
            if ws.iter().any(|w| !w.is_finite()) {
                return Err(StratError::InvalidRequest {
                    detail: "preview weights must all be finite".into(),
                });
            }
            let abs_sum: f64 = ws.iter().map(|w| w.abs()).sum();
            if abs_sum <= 0.0 {
                return Err(StratError::InvalidRequest {
                    detail: "preview weights must have positive L1 norm".into(),
                });
            }
            ws.to_vec()
        }
        None => vec![1.0 / (k as f64); k],
    };
    let total_abs_w: f64 = w_vec.iter().map(|w| w.abs()).sum();
    if let Some(m) = mask
        && m.len() != cells
    {
        return Err(StratError::InvalidRequest {
            detail: "preview mask length does not match factor panel cells".into(),
        });
    }

    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    let mut row = vec![f64::NAN; k * assets];

    let transform = match method {
        PreviewMethod::EqualWeight => crate::model::FeatureTransformKind::None,
        PreviewMethod::RankAverage => crate::model::FeatureTransformKind::CsRank,
        PreviewMethod::ZScoreAverage => crate::model::FeatureTransformKind::CsZScore,
        PreviewMethod::RankGaussAverage => crate::model::FeatureTransformKind::CsRankGauss,
    };

    for date in 0..n_dates {
        let base = date * assets;
        for (factor, panel) in panels.iter().enumerate() {
            let factor_row = &mut row[factor * assets..(factor + 1) * assets];
            for (asset, cell) in factor_row.iter_mut().enumerate().take(assets) {
                let idx = base + asset;
                let active = mask.is_none_or(|m| m[idx]);
                *cell = if active && panel.missing[idx].is_none() {
                    panel.values[idx]
                        .filter(|v| v.is_finite())
                        .unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                };
            }
            crate::model::transform_cs_row_in_place(factor_row, transform);
        }
        for asset in 0..assets {
            let index = base + asset;
            let masked_out = mask.is_some_and(|m| !m[index]);
            let has = |reason: MissingReason| {
                panels
                    .iter()
                    .any(|panel| panel.missing[index] == Some(reason.clone()))
            };
            if masked_out {
                values.push(f64::NAN);
                missing.push(Some(MissingReason::NotInUniverse));
                continue;
            }
            if has(MissingReason::NotTradable) {
                values.push(f64::NAN);
                missing.push(Some(MissingReason::NotTradable));
                continue;
            }
            if has(MissingReason::NotInUniverse) {
                values.push(f64::NAN);
                missing.push(Some(MissingReason::NotInUniverse));
                continue;
            }
            let combined = match missing_policy {
                MissingPolicy::Renormalize => {
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for factor in 0..k {
                        let v = row[factor * assets + asset];
                        if v.is_finite() {
                            num += w_vec[factor] * v;
                            den += w_vec[factor].abs();
                        }
                    }
                    if den > 0.0 { num / den } else { f64::NAN }
                }
                MissingPolicy::Zero => {
                    let mut any_finite = false;
                    let mut num = 0.0;
                    for factor in 0..k {
                        let v = row[factor * assets + asset];
                        if v.is_finite() {
                            any_finite = true;
                            num += w_vec[factor] * v;
                        }
                    }
                    if any_finite {
                        num / total_abs_w
                    } else {
                        f64::NAN
                    }
                }
                MissingPolicy::Drop => {
                    let mut all_finite = true;
                    let mut num = 0.0;
                    for factor in 0..k {
                        let v = row[factor * assets + asset];
                        if v.is_finite() {
                            num += w_vec[factor] * v;
                        } else {
                            all_finite = false;
                            break;
                        }
                    }
                    if all_finite {
                        num / total_abs_w
                    } else {
                        f64::NAN
                    }
                }
            };
            let reason = if combined.is_finite() {
                None
            } else if has(MissingReason::Zero) {
                Some(MissingReason::Zero)
            } else {
                Some(MissingReason::Missing)
            };
            values.push(if reason.is_none() { combined } else { f64::NAN });
            missing.push(reason);
        }
    }
    let dates = first.dates.clone();
    let instruments = first.instruments.clone();
    Ok(SignalValues::new(dates, instruments, values, missing)?)
}

/// CR-122 consumes validated, borrowed lagged planes one date at a time.
pub fn preview(
    method: &BuiltinMethod,
    panels: &[&alfars_data::PanelWire],
    max_bytes: usize,
) -> Result<SignalValues, StratError> {
    // The sole caller in Lab validates shape, value/mask pairs and lineage.
    let first = panels[0];
    let assets = first.instruments.len();
    let cells = first.values.len();
    let ranked = matches!(method, BuiltinMethod::RankAverage);
    let limit_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let required = cells
        .checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>())
        .and_then(|n| {
            n.checked_add(
                panels
                    .len()
                    .checked_mul(assets)?
                    .checked_mul(std::mem::size_of::<f64>())?,
            )
        })
        .and_then(|n| {
            n.checked_add(if ranked {
                assets.checked_mul(std::mem::size_of::<(usize, f64)>())?
            } else {
                0
            })
        })
        .and_then(|n| {
            n.checked_add(
                first
                    .dates
                    .len()
                    .checked_mul(std::mem::size_of::<TradingDate>())?,
            )
        })
        .and_then(|n| {
            n.checked_add(
                assets.checked_mul(std::mem::size_of::<alfars_core::ids::InstrumentId>())?,
            )
        })
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: limit_u64,
            stage: crate::StratStage::SignalAssembly,
        })?;
    if required > max_bytes {
        return Err(StratError::ResourceLimit {
            requested: u64::try_from(required).unwrap_or(u64::MAX),
            limit: limit_u64,
            stage: crate::StratStage::SignalAssembly,
        });
    }
    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    let mut row = vec![f64::NAN; panels.len() * assets];
    let mut pairs = Vec::with_capacity(if ranked { assets } else { 0 });
    for date in 0..first.dates.len() {
        for (factor, panel) in panels.iter().enumerate() {
            let factor_row = &mut row[factor * assets..(factor + 1) * assets];
            pairs.clear();
            for (asset, target) in factor_row.iter_mut().enumerate() {
                *target = panel.values[date * assets + asset].unwrap_or(f64::NAN);
                if ranked && target.is_finite() {
                    pairs.push((asset, *target));
                }
            }
            if ranked {
                assign_percentiles(&mut pairs, factor_row);
            }
        }
        for asset in 0..assets {
            let index = date * assets + asset;
            let mut value = ordered_mean(
                (0..panels.len())
                    .map(|factor| row[factor * assets + asset])
                    .filter(|value| value.is_finite()),
            );
            if ranked {
                value -= 0.5;
            }
            let has = |reason: MissingReason| {
                panels
                    .iter()
                    .any(|panel| panel.missing[index] == Some(reason.clone()))
            };
            let reason = if has(MissingReason::NotTradable) {
                Some(MissingReason::NotTradable)
            } else if has(MissingReason::NotInUniverse) {
                Some(MissingReason::NotInUniverse)
            } else if value.is_finite() {
                None
            } else if value.is_infinite() {
                Some(MissingReason::Missing)
            } else if has(MissingReason::Zero) {
                Some(MissingReason::Zero)
            } else {
                Some(MissingReason::Missing)
            };
            values.push(if reason.is_none() { value } else { f64::NAN });
            missing.push(reason);
        }
    }
    let dates = first.dates.clone();
    let instruments = first.instruments.clone();
    Ok(SignalValues::new(dates, instruments, values, missing)?)
}

/// CR-082 owner route. This consumes the committed lagged value planes
/// directly and deliberately does not construct another FactorValue/lag.
pub fn synthesize_owner_builtin(
    method: &BuiltinMethod,
    panels: &[crate::OwnerFactorPanel],
    label: &crate::StratCommonLabel,
    fit_window: alfars_core::time::DateRange,
    inference_window: alfars_core::time::DateRange,
    governance: crate::StratOwnerSynthesisRecord,
) -> Result<(WeightVersion, SignalValues), StratError> {
    label.validate()?;
    if panels.len() < 2 {
        return Err(StratError::OwnerMismatch {
            detail: "owner synthesis requires at least two factor panels".into(),
        });
    }
    let dates = &panels[0].dates;
    let instruments = &panels[0].instruments;
    let cells = dates
        .len()
        .checked_mul(instruments.len())
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: u64::MAX - 1,
            stage: crate::StratStage::BuiltinFit,
        })?;
    if label.dates != *dates || label.instruments != *instruments {
        return Err(StratError::OwnerMismatch {
            detail: "factor and common-label axes differ".into(),
        });
    }
    for panel in panels {
        if panel.dates != *dates
            || panel.instruments != *instruments
            || panel.values.len() != cells
            || panel.missing.len() != cells
            || panel
                .values
                .iter()
                .zip(&panel.missing)
                .any(|(value, reason)| matches!((value, reason), (Some(_), Some(_)) | (None, None)))
        {
            return Err(StratError::OwnerMismatch {
                detail: "factor value planes are not exactly aligned".into(),
            });
        }
    }
    let fit_rows = dates
        .iter()
        .enumerate()
        .filter_map(|(row, date)| {
            (*date >= TradingDate::from(fit_window.start())
                && *date <= TradingDate::from(fit_window.end()))
            .then_some(row)
        })
        .collect::<Vec<_>>();
    let inference_rows = dates
        .iter()
        .enumerate()
        .filter_map(|(row, date)| {
            (*date >= TradingDate::from(inference_window.start())
                && *date <= TradingDate::from(inference_window.end()))
            .then_some(row)
        })
        .collect::<Vec<_>>();
    if fit_rows.is_empty() || inference_rows.is_empty() || fit_rows.last() >= inference_rows.first()
    {
        return Err(StratError::InvalidRequest {
            detail: "fit and inference owner rows are empty or overlap".into(),
        });
    }
    let matrices = panels
        .iter()
        .map(|panel| {
            Array2::from_shape_vec(
                (dates.len(), instruments.len()),
                panel
                    .values
                    .iter()
                    .map(|value| value.unwrap_or(f64::NAN))
                    .collect(),
            )
            .map_err(|error| StratError::OwnerMismatch {
                detail: format!("factor panel matrix shape failed: {error}"),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let z = matrices.iter().map(zscore_rows).collect::<Vec<_>>();
    let label_matrix = Array2::from_shape_vec(
        (dates.len(), instruments.len()),
        label
            .values
            .iter()
            .map(|value| value.unwrap_or(f64::NAN))
            .collect(),
    )
    .map_err(|error| StratError::OwnerMismatch {
        detail: format!("common-label matrix shape failed: {error}"),
    })?;

    let raw_weights = match method {
        BuiltinMethod::EqualWeight => vec![1.0; panels.len()],
        BuiltinMethod::ICWeighted { lookback_days } => {
            let selected = if let Some(limit) = lookback_days {
                &fit_rows[fit_rows.len().saturating_sub(*limit)..]
            } else {
                fit_rows.as_slice()
            };
            panels
                .iter()
                .enumerate()
                .map(|(factor, _)| {
                    let values = selected
                        .iter()
                        .filter_map(|row| {
                            let x = (0..instruments.len())
                                .map(|asset| matrices[factor][[*row, asset]])
                                .collect::<Vec<_>>();
                            let y = (0..instruments.len())
                                .map(|asset| label_matrix[[*row, asset]])
                                .collect::<Vec<_>>();
                            let value = daily_ic(&x, &y);
                            value.is_finite().then_some(value)
                        })
                        .collect::<Vec<_>>();
                    if values.is_empty() {
                        0.0
                    } else {
                        values.iter().sum::<f64>() / values.len() as f64
                    }
                })
                .collect()
        }
        BuiltinMethod::InverseVolatility {
            lookback_days,
            min_observations,
            volatility_floor,
        } => {
            if lookback_days < min_observations
                || *min_observations < 2
                || !volatility_floor.is_finite()
                || *volatility_floor <= 0.0
            {
                return Err(StratError::FitInput {
                    detail: "invalid inverse-volatility declaration".into(),
                });
            }
            let mut inverse = Vec::new();
            inverse
                .try_reserve_exact(panels.len())
                .map_err(|_| StratError::ResourceLimit {
                    requested: panels.len() as u64,
                    limit: panels.len().saturating_sub(1) as u64,
                    stage: crate::StratStage::BuiltinFit,
                })?;
            for factor_values in &z {
                let mut returns = Vec::new();
                returns
                    .try_reserve_exact((*lookback_days).min(fit_rows.len()))
                    .map_err(|_| StratError::ResourceLimit {
                        requested: *lookback_days as u64,
                        limit: lookback_days.saturating_sub(1) as u64,
                        stage: crate::StratStage::BuiltinFit,
                    })?;
                for row in &fit_rows {
                    let mut numerator = 0.0;
                    let mut denominator = 0.0;
                    let mut pairs = 0_usize;
                    for asset in 0..instruments.len() {
                        let x = factor_values[[*row, asset]];
                        let y = label_matrix[[*row, asset]];
                        if x.is_finite() && y.is_finite() {
                            numerator += x * y;
                            denominator += x.abs();
                            pairs += 1;
                        }
                    }
                    if pairs >= 2 && denominator > 0.0 {
                        returns.push(numerator / denominator);
                        if returns.len() > *lookback_days {
                            returns.remove(0);
                        }
                    }
                }
                if returns.len() < *min_observations {
                    return Err(StratError::FitInput {
                        detail: format!(
                            "inverse-volatility factor has {} measured dates, requires {}",
                            returns.len(),
                            min_observations
                        ),
                    });
                }
                let mean = returns.iter().sum::<f64>() / returns.len() as f64;
                let variance = returns
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / (returns.len() - 1) as f64;
                inverse.push(variance.sqrt().max(*volatility_floor).recip());
            }
            inverse
        }
        _ => {
            return Err(StratError::InvalidRequest {
                detail:
                    "CR-082 owner synthesis admits equal_weight, ic_weighted or inverse_volatility"
                        .into(),
            });
        }
    };
    let clipped = raw_weights
        .iter()
        .map(|weight| weight.max(0.0))
        .collect::<Vec<_>>();
    let sum = clipped.iter().sum::<f64>();
    let numeric_weights = if sum > 1e-12 {
        clipped
            .iter()
            .map(|weight| weight / sum)
            .collect::<Vec<_>>()
    } else {
        vec![1.0 / panels.len() as f64; panels.len()]
    };
    let weights = panels
        .iter()
        .zip(&numeric_weights)
        .map(|(panel, weight)| (panel.local_factor_id.clone(), *weight))
        .collect::<Vec<_>>();
    let mut digest = Sha256::new();
    digest.update(b"alfars.strat-owner-weight-version\0");
    digest.update(
        serde_json::to_vec(&(&governance, method, &weights)).map_err(|error| {
            StratError::Internal {
                detail: format!("owner weight identity failed: {error}"),
            }
        })?,
    );
    let version = WeightVersion::new_owner_synthesis(
        crate::SynthesisParamVersionId::new(format!("{:x}", digest.finalize())),
        weights,
        governance,
    )?;
    let mut output_values = Vec::new();
    let mut output_missing = Vec::new();
    let output_cells =
        inference_rows
            .len()
            .checked_mul(instruments.len())
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: u64::MAX - 1,
                stage: crate::StratStage::SignalAssembly,
            })?;
    output_values
        .try_reserve_exact(output_cells)
        .map_err(|_| StratError::ResourceLimit {
            requested: output_cells as u64,
            limit: output_cells.saturating_sub(1) as u64,
            stage: crate::StratStage::SignalAssembly,
        })?;
    output_missing
        .try_reserve_exact(output_cells)
        .map_err(|_| StratError::ResourceLimit {
            requested: output_cells as u64,
            limit: output_cells.saturating_sub(1) as u64,
            stage: crate::StratStage::SignalAssembly,
        })?;
    for row in &inference_rows {
        for asset in 0..instruments.len() {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for factor in 0..panels.len() {
                let value = match method {
                    BuiltinMethod::EqualWeight => matrices[factor][[*row, asset]],
                    _ => z[factor][[*row, asset]],
                };
                if value.is_finite() {
                    numerator += value * numeric_weights[factor];
                    denominator += numeric_weights[factor];
                }
            }
            if denominator > 0.0 {
                output_values.push(numerator / denominator);
                output_missing.push(None);
            } else {
                // Owner records use an explicit missing plane. Keep the
                // numeric payload finite so the immutable JSON checkpoint is
                // exactly decodable; consumers must consult `missing`.
                output_values.push(0.0);
                output_missing.push(Some(MissingReason::Missing));
            }
        }
    }
    let output_dates = inference_rows.iter().map(|row| dates[*row]).collect();
    let signal = SignalValues::new(
        output_dates,
        instruments.clone(),
        output_values,
        output_missing,
    )?;
    Ok((version, signal))
}

// ---------------------------------------------------------------------------
// A-20 resolve_missing
// ---------------------------------------------------------------------------

pub fn resolve_missing(
    missing: &crate::contract::MissingHandling,
    mut signal: SignalValues,
) -> Result<SignalValues, StratError> {
    let assets = signal.instruments.len();
    for t in 0..signal.rows.len() {
        for a in 0..assets {
            let i = t * assets + a;
            let reason = match signal.missing[i].clone() {
                None => continue,
                Some(r) => r,
            };
            let action = match reason {
                MissingReason::NotTradable => missing.on_not_tradable,
                MissingReason::Missing | MissingReason::NotInUniverse => missing.on_missing,
                MissingReason::Zero => missing.on_zero,
            };
            match action {
                crate::contract::MissingAction::Flat => {
                    signal.values[i] = 0.0;
                }
                crate::contract::MissingAction::Carry => {
                    if t == 0 {
                        signal.values[i] = 0.0;
                    } else {
                        let prev = (t - 1) * assets + a;
                        signal.values[i] = signal.values[prev];
                        signal.missing[i] = signal.missing[prev].clone();
                    }
                }
                crate::contract::MissingAction::Error => {
                    return Err(StratError::ContractViolation {
                        detail: format!(
                            "missing policy Error at row={t} asset={a} reason={reason:?}"
                        ),
                    });
                }
            }
        }
    }
    Ok(signal)
}
