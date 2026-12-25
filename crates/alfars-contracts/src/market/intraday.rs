//! Exchange-agnostic intraday session segmentation, bar-axis contracts, and read-only
//! multi-level limit-order-book tensor views (`L0b`, zero hardcoded exchange/interval/depth).

use std::fmt;

use serde::{Deserialize, Serialize};

/// Validation error returned by intraday bar-axis and L2 tensor-view contract checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntradayContractError {
    pub detail: String,
}

impl IntradayContractError {
    /// Constructs a new [`IntradayContractError`] with a human-readable diagnostic message.
    #[must_use]
    pub fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
        }
    }
}

impl fmt::Display for IntradayContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "intraday contract error: {}", self.detail)
    }
}

impl std::error::Error for IntradayContractError {}

/// Half-open continuous trading session `[start_ms, end_ms)` in milliseconds since midnight.
///
/// Multiple segments partition a trading day without bridging lunch breaks or auction gaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionSegment {
    pub session_id: u16,
    pub start_ms: u32,
    pub end_ms: u32,
}

impl SessionSegment {
    /// Constructs a validated continuous session segment requiring `start_ms < end_ms`.
    pub const fn new(session_id: u16, start_ms: u32, end_ms: u32) -> Result<Self, &'static str> {
        if end_ms <= start_ms {
            return Err("SessionSegment end_ms must be strictly greater than start_ms");
        }
        Ok(Self {
            session_id,
            start_ms,
            end_ms,
        })
    }

    /// Length of this session segment in milliseconds (`end_ms - start_ms`).
    #[must_use]
    pub const fn duration_ms(self) -> u32 {
        self.end_ms.saturating_sub(self.start_ms)
    }

    /// Returns `true` iff `ts_ms` lies in the half-open interval `[start_ms, end_ms)`.
    #[must_use]
    pub const fn contains_ms(self, ts_ms: u32) -> bool {
        ts_ms >= self.start_ms && ts_ms < self.end_ms
    }
}

fn validate_segments(segments: &[SessionSegment]) -> Result<(), IntradayContractError> {
    if segments.is_empty() {
        return Err(IntradayContractError::new(
            "IntradayBarAxis requires at least one SessionSegment",
        ));
    }
    for (idx, seg) in segments.iter().enumerate() {
        if seg.end_ms <= seg.start_ms {
            return Err(IntradayContractError::new(format!(
                "segment[{idx}] (session_id={}) has end_ms ({}) <= start_ms ({})",
                seg.session_id, seg.end_ms, seg.start_ms
            )));
        }
        if idx > 0 {
            let prev = segments[idx - 1];
            if seg.start_ms < prev.end_ms {
                return Err(IntradayContractError::new(format!(
                    "segment[{idx}] (start_ms={}) overlaps or precedes segment[{}] (end_ms={})",
                    seg.start_ms,
                    idx - 1,
                    prev.end_ms
                )));
            }
            if segments[..idx]
                .iter()
                .any(|prior| prior.session_id == seg.session_id)
            {
                return Err(IntradayContractError::new(format!(
                    "duplicate session_id {} in segments",
                    seg.session_id
                )));
            }
        }
    }
    Ok(())
}

/// Ordered, session-segmented intraday bar time axis for arbitrary bar interval `bar_interval_ms`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntradayBarAxis {
    pub bar_interval_ms: u32,
    pub segments: Vec<SessionSegment>,
    pub bar_ts_ms: Vec<u32>,
    pub session_ids: Vec<u16>,
}

impl IntradayBarAxis {
    /// Validates and constructs an [`IntradayBarAxis`] from explicit bar timestamps and session IDs.
    pub fn try_new(
        bar_interval_ms: u32,
        segments: Vec<SessionSegment>,
        bar_ts_ms: Vec<u32>,
        session_ids: Vec<u16>,
    ) -> Result<Self, IntradayContractError> {
        if bar_interval_ms == 0 {
            return Err(IntradayContractError::new("bar_interval_ms must be > 0"));
        }
        validate_segments(&segments)?;
        if bar_ts_ms.len() != session_ids.len() {
            return Err(IntradayContractError::new(format!(
                "bar_ts_ms length ({}) != session_ids length ({})",
                bar_ts_ms.len(),
                session_ids.len()
            )));
        }
        if bar_ts_ms.is_empty() {
            return Err(IntradayContractError::new(
                "IntradayBarAxis must contain at least one bar",
            ));
        }
        let mut seg_idx = 0usize;
        for (idx, (&ts, &sid)) in bar_ts_ms.iter().zip(session_ids.iter()).enumerate() {
            if idx > 0 && ts <= bar_ts_ms[idx - 1] {
                return Err(IntradayContractError::new(format!(
                    "bar_ts_ms must be strictly increasing (bar[{idx}]={ts} <= bar[{}]={})",
                    idx - 1,
                    bar_ts_ms[idx - 1]
                )));
            }
            while seg_idx < segments.len() && segments[seg_idx].session_id != sid {
                seg_idx += 1;
            }
            if seg_idx >= segments.len() {
                return Err(IntradayContractError::new(format!(
                    "bar[{idx}] has unknown or out-of-order session_id {sid}"
                )));
            }
            let seg = segments[seg_idx];
            if !seg.contains_ms(ts) {
                return Err(IntradayContractError::new(format!(
                    "bar[{idx}] timestamp {ts} falls outside session {} [{}, {})",
                    seg.session_id, seg.start_ms, seg.end_ms
                )));
            }
        }
        Ok(Self {
            bar_interval_ms,
            segments,
            bar_ts_ms,
            session_ids,
        })
    }

    /// Generates a regular bar axis partitioning each [`SessionSegment`] at fixed `bar_interval_ms`.
    pub fn from_segments(
        bar_interval_ms: u32,
        segments: Vec<SessionSegment>,
    ) -> Result<Self, IntradayContractError> {
        if bar_interval_ms == 0 {
            return Err(IntradayContractError::new("bar_interval_ms must be > 0"));
        }
        validate_segments(&segments)?;
        let mut total_bars = 0usize;
        for seg in &segments {
            let count = usize::try_from(seg.duration_ms().div_ceil(bar_interval_ms))
                .map_err(|_| IntradayContractError::new("segment bar count overflows usize"))?;
            total_bars = total_bars
                .checked_add(count)
                .ok_or_else(|| IntradayContractError::new("total bar count overflows usize"))?;
        }
        let mut bar_ts_ms = Vec::with_capacity(total_bars);
        let mut session_ids = Vec::with_capacity(total_bars);
        for seg in &segments {
            let n_seg = seg.duration_ms().div_ceil(bar_interval_ms);
            for step in 0..n_seg {
                let offset = step.checked_mul(bar_interval_ms).ok_or_else(|| {
                    IntradayContractError::new("bar timestamp offset overflowed u32")
                })?;
                let ts = seg
                    .start_ms
                    .checked_add(offset)
                    .ok_or_else(|| IntradayContractError::new("bar timestamp overflowed u32"))?;
                bar_ts_ms.push(ts);
                session_ids.push(seg.session_id);
            }
        }
        Ok(Self {
            bar_interval_ms,
            segments,
            bar_ts_ms,
            session_ids,
        })
    }

    /// Total number of intraday bars on this axis.
    #[must_use]
    pub const fn n_bars(&self) -> usize {
        self.bar_ts_ms.len()
    }

    /// Returns contiguous `[start, end)` bar index ranges grouped by `session_id`.
    #[must_use]
    pub fn session_ranges(&self) -> Vec<(u16, usize, usize)> {
        let mut ranges = Vec::new();
        let n = self.session_ids.len();
        if n == 0 {
            return ranges;
        }
        let mut start = 0usize;
        let mut current = self.session_ids[0];
        for (idx, &sid) in self.session_ids.iter().enumerate().skip(1) {
            if sid != current {
                ranges.push((current, start, idx));
                start = idx;
                current = sid;
            }
        }
        ranges.push((current, start, n));
        ranges
    }
}

fn validate_finite_slice(
    name: &'static str,
    values: &[f64],
    expected_len: usize,
) -> Result<(), IntradayContractError> {
    if values.len() != expected_len {
        return Err(IntradayContractError::new(format!(
            "{name} length ({}) != expected ({expected_len})",
            values.len()
        )));
    }
    if let Some((idx, val)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(IntradayContractError::new(format!(
            "{name}[{idx}] is non-finite ({val})"
        )));
    }
    Ok(())
}

fn validate_non_negative_slice(
    name: &'static str,
    values: &[f64],
    expected_len: usize,
) -> Result<(), IntradayContractError> {
    validate_finite_slice(name, values, expected_len)?;
    if let Some((idx, val)) = values.iter().enumerate().find(|(_, v)| **v < 0.0) {
        return Err(IntradayContractError::new(format!(
            "{name}[{idx}] must be non-negative (got {val})"
        )));
    }
    Ok(())
}

/// Zero-copy read-only view over a single-instrument multi-level L2 intraday bar tensor.
///
/// Level arrays (`bid_prices`, `bid_vols`, `ask_prices`, `ask_vols`) are row-major with shape
/// `(n_bars, n_levels)` for arbitrary `n_levels >= 1`.
#[derive(Debug, Clone, Copy)]
pub struct L2BarTensorView<'a> {
    pub axis: &'a IntradayBarAxis,
    pub n_levels: usize,
    pub bid_prices: &'a [f64],
    pub bid_vols: &'a [f64],
    pub ask_prices: &'a [f64],
    pub ask_vols: &'a [f64],
    pub mid: &'a [f64],
    pub last: &'a [f64],
    pub trade_vol: &'a [f64],
    pub buy_vol: Option<&'a [f64]>,
    pub sell_vol: Option<&'a [f64]>,
}

impl L2BarTensorView<'_> {
    /// Number of intraday bars along the time axis.
    #[must_use]
    pub const fn n_bars(&self) -> usize {
        self.axis.n_bars()
    }

    /// Number of order-book depth levels per side (`>= 1`).
    #[must_use]
    pub const fn n_levels(&self) -> usize {
        self.n_levels
    }

    /// Validates axis consistency, tensor shapes, finiteness, and non-negative volumes fail-closed.
    pub fn validate(&self) -> Result<(), IntradayContractError> {
        if self.axis.bar_interval_ms == 0 {
            return Err(IntradayContractError::new(
                "axis bar_interval_ms must be > 0",
            ));
        }
        validate_segments(&self.axis.segments)?;
        if self.axis.bar_ts_ms.len() != self.axis.session_ids.len() {
            return Err(IntradayContractError::new(
                "axis bar_ts_ms and session_ids length mismatch",
            ));
        }
        let n_bars = self.n_bars();
        if n_bars == 0 {
            return Err(IntradayContractError::new(
                "L2BarTensorView requires n_bars >= 1",
            ));
        }
        if self.n_levels == 0 {
            return Err(IntradayContractError::new(
                "L2BarTensorView requires n_levels >= 1",
            ));
        }
        let l2_len = n_bars
            .checked_mul(self.n_levels)
            .ok_or_else(|| IntradayContractError::new("n_bars * n_levels overflows usize"))?;
        validate_finite_slice("bid_prices", self.bid_prices, l2_len)?;
        validate_non_negative_slice("bid_vols", self.bid_vols, l2_len)?;
        validate_finite_slice("ask_prices", self.ask_prices, l2_len)?;
        validate_non_negative_slice("ask_vols", self.ask_vols, l2_len)?;
        validate_finite_slice("mid", self.mid, n_bars)?;
        validate_finite_slice("last", self.last, n_bars)?;
        validate_non_negative_slice("trade_vol", self.trade_vol, n_bars)?;
        if let Some(buy_vol) = self.buy_vol {
            validate_non_negative_slice("buy_vol", buy_vol, n_bars)?;
        }
        if let Some(sell_vol) = self.sell_vol {
            validate_non_negative_slice("sell_vol", sell_vol, n_bars)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_axis() -> IntradayBarAxis {
        let s0 = SessionSegment::new(0, 34_200_000, 34_209_000).unwrap();
        let s1 = SessionSegment::new(1, 46_800_000, 46_806_000).unwrap();
        IntradayBarAxis::from_segments(3_000, vec![s0, s1]).unwrap()
    }

    #[test]
    fn session_segment_validation_and_bounds() {
        assert!(SessionSegment::new(0, 1000, 1000).is_err());
        assert!(SessionSegment::new(0, 2000, 1000).is_err());
        let seg = SessionSegment::new(7, 1000, 4000).unwrap();
        assert_eq!(seg.duration_ms(), 3000);
        assert!(seg.contains_ms(1000));
        assert!(seg.contains_ms(3999));
        assert!(!seg.contains_ms(999));
        assert!(!seg.contains_ms(4000));
    }

    #[test]
    fn axis_from_segments_and_session_ranges() {
        let axis = sample_axis();
        assert_eq!(axis.n_bars(), 5);
        assert_eq!(
            axis.bar_ts_ms,
            vec![34_200_000, 34_203_000, 34_206_000, 46_800_000, 46_803_000]
        );
        assert_eq!(axis.session_ids, vec![0, 0, 0, 1, 1]);
        assert_eq!(axis.session_ranges(), vec![(0, 0, 3), (1, 3, 5)]);

        // Partial tail bar is preserved via div_ceil and remains strictly inside [start_ms, end_ms).
        let partial = SessionSegment::new(0, 1000, 6000).unwrap();
        let axis_partial = IntradayBarAxis::from_segments(3000, vec![partial]).unwrap();
        assert_eq!(axis_partial.bar_ts_ms, vec![1000, 4000]);
        assert!(
            axis_partial
                .bar_ts_ms
                .iter()
                .all(|&ts| partial.contains_ms(ts))
        );

        // Round-trip through try_new succeeds.
        let rebuilt = IntradayBarAxis::try_new(
            axis.bar_interval_ms,
            axis.segments.clone(),
            axis.bar_ts_ms.clone(),
            axis.session_ids.clone(),
        )
        .unwrap();
        assert_eq!(rebuilt, axis);
    }

    #[test]
    fn axis_rejects_overlap_duplicate_session_and_bad_order() {
        // Zero interval
        let s0 = SessionSegment::new(0, 1000, 4000).unwrap();
        assert!(IntradayBarAxis::from_segments(0, vec![s0]).is_err());
        // Empty segments
        assert!(IntradayBarAxis::from_segments(1000, vec![]).is_err());
        // Overlapping segments
        let s_overlap = SessionSegment::new(1, 3500, 6000).unwrap();
        assert!(IntradayBarAxis::from_segments(1000, vec![s0, s_overlap]).is_err());
        // Out-of-order segments
        let s_before = SessionSegment::new(1, 0, 500).unwrap();
        assert!(IntradayBarAxis::from_segments(500, vec![s0, s_before]).is_err());
        // Duplicate session_id
        let s_dup = SessionSegment::new(0, 5000, 8000).unwrap();
        assert!(IntradayBarAxis::from_segments(1000, vec![s0, s_dup]).is_err());
        // Contiguous touching segments are allowed (prev.end_ms == cur.start_ms)
        let s_touch = SessionSegment::new(1, 4000, 7000).unwrap();
        let touching = IntradayBarAxis::from_segments(1500, vec![s0, s_touch]).unwrap();
        assert_eq!(touching.session_ranges(), vec![(0, 0, 2), (1, 2, 4)]);

        // try_new rejects non-monotonic timestamps, out-of-segment timestamp, and length mismatch
        assert!(IntradayBarAxis::try_new(1000, vec![s0], vec![2000, 2000], vec![0, 0]).is_err());
        assert!(IntradayBarAxis::try_new(1000, vec![s0], vec![4000], vec![0]).is_err());
        assert!(IntradayBarAxis::try_new(1000, vec![s0], vec![1000, 2000], vec![0]).is_err());
        assert!(IntradayBarAxis::try_new(1000, vec![s0], vec![], vec![]).is_err());
        // Interleaved session_ids violate segment monotonicity
        assert!(
            IntradayBarAxis::try_new(
                1000,
                vec![s0, s_touch],
                vec![1000, 4000, 5000],
                vec![0, 1, 0],
            )
            .is_err()
        );
    }

    #[test]
    fn l2_bar_tensor_view_validate_accepts_valid_and_rejects_defects() {
        let axis = sample_axis(); // 5 bars
        let n_bars = axis.n_bars();
        let n_levels = 2usize;
        let bid_p = vec![10.0; n_bars * n_levels];
        let bid_v = vec![100.0; n_bars * n_levels];
        let ask_p = vec![10.1; n_bars * n_levels];
        let ask_v = vec![120.0; n_bars * n_levels];
        let mid = vec![10.05; n_bars];
        let last = vec![10.04; n_bars];
        let tvol = vec![500.0; n_bars];
        let bvol = vec![260.0; n_bars];
        let svol = vec![240.0; n_bars];

        let view = L2BarTensorView {
            axis: &axis,
            n_levels,
            bid_prices: &bid_p,
            bid_vols: &bid_v,
            ask_prices: &ask_p,
            ask_vols: &ask_v,
            mid: &mid,
            last: &last,
            trade_vol: &tvol,
            buy_vol: Some(&bvol),
            sell_vol: Some(&svol),
        };
        assert_eq!(view.n_bars(), 5);
        assert_eq!(view.n_levels(), 2);
        view.validate().unwrap();

        // Zero depth rejected
        let mut zero_levels = view;
        zero_levels.n_levels = 0;
        assert!(zero_levels.validate().is_err());

        // Empty axis rejected
        let empty_axis = IntradayBarAxis {
            bar_interval_ms: 1000,
            segments: axis.segments.clone(),
            bar_ts_ms: vec![],
            session_ids: vec![],
        };
        let mut empty_view = view;
        empty_view.axis = &empty_axis;
        assert!(empty_view.validate().is_err());

        // Bad L2 slice length rejected
        let mut bad_bid_len = view;
        bad_bid_len.bid_prices = &bid_p[..bid_p.len() - 1];
        assert!(bad_bid_len.validate().is_err());

        // Bad bar-level slice length rejected
        let mut bad_mid_len = view;
        bad_mid_len.mid = &mid[..mid.len() - 1];
        assert!(bad_mid_len.validate().is_err());

        // Bad optional buy_vol length rejected
        let mut bad_buy_len = view;
        bad_buy_len.buy_vol = Some(&bvol[..bvol.len() - 1]);
        assert!(bad_buy_len.validate().is_err());

        // Non-finite price (NaN / Inf) rejected
        let mut nan_ask = ask_p.clone();
        nan_ask[3] = f64::NAN;
        let mut nan_view = view;
        nan_view.ask_prices = &nan_ask;
        assert!(nan_view.validate().is_err());

        let mut inf_mid = mid.clone();
        inf_mid[1] = f64::INFINITY;
        let mut inf_view = view;
        inf_view.mid = &inf_mid;
        assert!(inf_view.validate().is_err());

        // Negative volume rejected
        let mut neg_vol = tvol.clone();
        neg_vol[0] = -1.0;
        let mut neg_view = view;
        neg_view.trade_vol = &neg_vol;
        assert!(neg_view.validate().is_err());

        // Error display formats cleanly
        let err = IntradayContractError::new("bad shape");
        assert!(err.to_string().contains("bad shape"));
    }
}
