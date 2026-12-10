//! Pure walk-forward and single-step live-refit date-axis schedulers (`ADR-011`).
//!
//! Strictly acyclic foundation module (`schedule -> error` only): operates solely on
//! sorted `TradingDate` slices and calendar `DateRange` bounds with zero L3 cutoff or
//! I/O coupling.

use alfars_core::time::{Date, DateRange, TradingDate};
use serde::{Deserialize, Serialize};

use crate::error::{StratError, StratStage};

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
}

/// Walk-forward training window expansion policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitMode {
    #[default]
    Expanding,
    Rolling,
}

impl FitMode {
    pub fn parse(raw: &str) -> Result<Self, StratError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "expanding" => Ok(Self::Expanding),
            "rolling" => Ok(Self::Rolling),
            _ => Err(invalid(format!(
                "unknown fit_mode {raw:?}; expected 'expanding' or 'rolling'"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Expanding => "expanding",
            Self::Rolling => "rolling",
        }
    }
}

/// Refit scheduling policy for single-step live inference (`AF-094`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveRefitMode {
    /// Pin refit dates to `fit_window[1] + 1 + k * cadence_days` matching walk-forward backtests.
    #[default]
    AnchoredCadence,
    /// Freeze training strictly to `fit_window` (`k = 0`, no periodic refits).
    FixedFitWindow,
    /// Refit on every call up to `as_of - effective_purge`.
    LatestExpanding,
}

impl LiveRefitMode {
    pub fn parse(raw: &str) -> Result<Self, StratError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "anchored_cadence" | "anchored" => Ok(Self::AnchoredCadence),
            "fixed_fit_window" | "fixed" => Ok(Self::FixedFitWindow),
            "latest_expanding" | "latest" => Ok(Self::LatestExpanding),
            _ => Err(invalid(format!(
                "unknown refit_mode {raw:?}; expected 'anchored_cadence', 'fixed_fit_window', or 'latest_expanding'"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnchoredCadence => "anchored_cadence",
            Self::FixedFitWindow => "fixed_fit_window",
            Self::LatestExpanding => "latest_expanding",
        }
    }
}

/// Resolved inclusive row-index bounds for `(fit_window, inference_window)` on a sorted trading calendar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkForwardBounds {
    pub fit_start: usize,
    pub fit_end: usize,
    pub inf_start: usize,
    pub inf_end: usize,
}

/// One walk-forward refit window in inclusive row indices on the shared `dates` axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkForwardWindow {
    pub train_start: usize,
    pub train_end: usize,
    pub inf_start: usize,
    pub inf_end: usize,
}

/// One CR-082 calendar-date walk-forward slice `(training_window, inference_window, inference_rows)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DateWalkForwardChunk {
    pub training_window: DateRange,
    pub inference_window: DateRange,
    pub inference_rows: usize,
}

/// Resolve calendar `[start, end]` fit and inference windows cleanly onto a sorted
/// trading-date axis `dates` (cutoff-free; L3 callers enforce research cutoff guards).
///
/// Fails closed if `dates` is empty, `fit_window` overlaps or follows `inference_window`,
/// either resolved interval contains zero trading sessions, or `fit_end >= inf_start`.
pub fn resolve_walkforward_windows(
    dates: &[TradingDate],
    fit_window: DateRange,
    inference_window: DateRange,
) -> Result<WalkForwardBounds, StratError> {
    if dates.is_empty() {
        return Err(invalid("walk-forward dates axis is empty"));
    }
    if fit_window.end() >= inference_window.start() {
        return Err(invalid(
            "fit_window must strictly precede inference_window without overlap",
        ));
    }
    let fit_start_td = TradingDate::from(fit_window.start());
    let fit_end_td = TradingDate::from(fit_window.end());
    let inf_start_td = TradingDate::from(inference_window.start());
    let inf_end_td = TradingDate::from(inference_window.end());

    let fit_start = dates
        .iter()
        .position(|&d| d >= fit_start_td)
        .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
    let fit_end = dates
        .iter()
        .rposition(|&d| d <= fit_end_td)
        .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
    if fit_start > fit_end {
        return Err(invalid("fit_window contains no trading sessions"));
    }

    let inf_start = dates
        .iter()
        .position(|&d| d >= inf_start_td)
        .ok_or_else(|| invalid("inference_window contains no trading sessions"))?;
    let inf_end = dates
        .iter()
        .rposition(|&d| d <= inf_end_td)
        .ok_or_else(|| invalid("inference_window contains no trading sessions"))?;
    if inf_start > inf_end {
        return Err(invalid("inference_window contains no trading sessions"));
    }

    if fit_end >= inf_start {
        return Err(invalid(
            "resolved fit_window trading dates overlap or follow inference_window",
        ));
    }

    Ok(WalkForwardBounds {
        fit_start,
        fit_end,
        inf_start,
        inf_end,
    })
}

/// Compute per-window inclusive row bounds enforcing the strict purge-gap invariant
/// `train_end + effective_purge < inf_start`.
pub fn build_walkforward_schedule(
    fit_start: usize,
    inf_start: usize,
    inf_end: usize,
    cadence_days: usize,
    fit_mode: FitMode,
    rolling_window_days: Option<usize>,
    effective_purge: usize,
) -> Result<Vec<WalkForwardWindow>, StratError> {
    if cadence_days == 0 {
        return Err(invalid("cadence_days must be positive"));
    }
    if fit_mode == FitMode::Rolling {
        match rolling_window_days {
            Some(w) if w > 0 => {}
            _ => {
                return Err(invalid(
                    "rolling_window_days must be a positive integer when fit_mode='rolling'",
                ));
            }
        }
    }
    let purge_span = effective_purge.checked_add(1).ok_or_else(|| {
        invalid(format!(
            "effective purge_gap ({effective_purge}) overflows index arithmetic"
        ))
    })?;

    let mut schedule = Vec::new();
    let mut start = inf_start;
    while start <= inf_end {
        let end = start.saturating_add(cadence_days - 1).min(inf_end);
        let Some(train_end) = start.checked_sub(purge_span) else {
            return Err(invalid(format!(
                "effective purge_gap ({effective_purge}) leaves no training sessions before inference row {start}"
            )));
        };
        if train_end < fit_start {
            return Err(invalid(format!(
                "effective purge_gap ({effective_purge}) leaves no training sessions in fit_window (fit_start={fit_start}, train_end={train_end})"
            )));
        }
        let train_start = match fit_mode {
            FitMode::Expanding => fit_start,
            FitMode::Rolling => {
                let win = rolling_window_days.ok_or_else(|| {
                    invalid("rolling_window_days is required for FitMode::Rolling")
                })?;
                train_end
                    .saturating_add(1)
                    .saturating_sub(win)
                    .max(fit_start)
            }
        };
        schedule.push(WalkForwardWindow {
            train_start,
            train_end,
            inf_start: start,
            inf_end: end,
        });
        let Some(next_start) = start.checked_add(cadence_days) else {
            break;
        };
        start = next_start;
    }
    if schedule.is_empty() {
        return Err(invalid("walk-forward schedule has no inference windows"));
    }
    Ok(schedule)
}

/// Resolve the active `(train_start, train_end_incl)` row indices for single-step live
/// inference at `as_of_idx` (predicting `t_exec = as_of_idx + 1`), matching
/// [`build_walkforward_schedule`] exactly under [`LiveRefitMode::AnchoredCadence`] (`AF-094`).
///
/// Strictly enforces `train_end_incl <= as_of_idx - effective_purge` (zero lookahead).
#[allow(
    clippy::too_many_arguments,
    reason = "live refit scheduler takes explicit date axis, as-of index, fit window, cadence, fit mode, rolling window, purge gap, and refit mode"
)]
pub fn resolve_live_refit_train_window(
    dates: &[TradingDate],
    as_of_idx: usize,
    fit_window: Option<DateRange>,
    cadence_days: usize,
    fit_mode: FitMode,
    rolling_window_days: Option<usize>,
    effective_purge: usize,
    refit_mode: LiveRefitMode,
) -> Result<(usize, usize), StratError> {
    if dates.is_empty() || as_of_idx >= dates.len() {
        return Err(invalid("predict_live refit window: invalid as_of_idx"));
    }
    if cadence_days == 0 {
        return Err(invalid("cadence_days must be positive"));
    }
    if fit_mode == FitMode::Rolling {
        match rolling_window_days {
            Some(w) if w > 0 => {}
            _ => {
                return Err(invalid(
                    "rolling_window_days must be a positive integer when fit_mode='rolling'",
                ));
            }
        }
    }
    let purge_span = effective_purge.checked_add(1).ok_or_else(|| {
        invalid(format!(
            "effective purge_gap ({effective_purge}) overflows index arithmetic"
        ))
    })?;

    let t_exec = as_of_idx.saturating_add(1);
    let max_causal_train_end = t_exec.checked_sub(purge_span).ok_or_else(|| {
        invalid(format!(
            "effective purge_gap ({effective_purge}) leaves no training sessions before as_of row {as_of_idx}"
        ))
    })?;

    let (fit_start, fit_end_opt) = match fit_window {
        Some(fw) => {
            let fs = dates
                .iter()
                .position(|&d| d >= TradingDate::from(fw.start()))
                .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
            let fe = dates
                .iter()
                .rposition(|&d| d <= TradingDate::from(fw.end()))
                .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
            if fs > fe {
                return Err(invalid("fit_window contains no trading sessions"));
            }
            (fs, Some(fe))
        }
        None => (0usize, None),
    };

    let train_end = match (refit_mode, fit_end_opt) {
        (LiveRefitMode::LatestExpanding, _) | (_, None) => max_causal_train_end,
        (LiveRefitMode::FixedFitWindow, Some(fit_end)) => {
            let anchor_inf_start = fit_end.saturating_add(1);
            let raw_end = anchor_inf_start.checked_sub(purge_span).ok_or_else(|| {
                invalid(format!(
                    "effective purge_gap ({effective_purge}) leaves no training sessions in fit_window"
                ))
            })?;
            raw_end.min(max_causal_train_end)
        }
        (LiveRefitMode::AnchoredCadence, Some(fit_end)) => {
            let anchor_inf_start = fit_end.saturating_add(1);
            let active_inf_start = if t_exec >= anchor_inf_start {
                let k = (t_exec - anchor_inf_start) / cadence_days;
                anchor_inf_start.saturating_add(k.saturating_mul(cadence_days))
            } else {
                t_exec
            };
            let raw_end = active_inf_start.checked_sub(purge_span).ok_or_else(|| {
                invalid(format!(
                    "effective purge_gap ({effective_purge}) leaves no training sessions before active refit row {active_inf_start}"
                ))
            })?;
            raw_end.min(max_causal_train_end)
        }
    };

    if train_end < fit_start {
        return Err(invalid(format!(
            "effective purge_gap ({effective_purge}) leaves no training sessions in fit_window (fit_start={fit_start}, train_end={train_end})"
        )));
    }

    let train_start = match fit_mode {
        FitMode::Expanding => fit_start,
        FitMode::Rolling => {
            let win = rolling_window_days
                .ok_or_else(|| invalid("rolling_window_days is required for FitMode::Rolling"))?;
            train_end
                .saturating_add(1)
                .saturating_sub(win)
                .max(fit_start)
        }
    };
    Ok((train_start, train_end))
}

/// Partition an inference window on `dates` into expanding calendar-date walk-forward chunks
/// of size `cadence` for CR-082 native LightGBM artifact series.
pub fn walk_forward_windows(
    dates: &[TradingDate],
    fit: DateRange,
    inference: DateRange,
    cadence: usize,
) -> Result<Vec<DateWalkForwardChunk>, StratError> {
    let inf_start_td = TradingDate::from(inference.start());
    let inf_end_td = TradingDate::from(inference.end());
    let inference_rows: Vec<usize> = dates
        .iter()
        .enumerate()
        .filter_map(|(index, &date)| (date >= inf_start_td && date <= inf_end_td).then_some(index))
        .collect();
    if cadence == 0 || inference_rows.is_empty() {
        return Err(invalid("walk-forward cadence/window is empty"));
    }
    let mut windows = Vec::new();
    windows
        .try_reserve_exact(inference_rows.len().div_ceil(cadence))
        .map_err(|_| StratError::ResourceLimit {
            requested: inference_rows.len() as u64,
            limit: inference_rows.len().saturating_sub(1) as u64,
            stage: StratStage::NativeTraining,
        })?;
    for chunk in inference_rows.chunks(cadence) {
        let start = *chunk
            .first()
            .ok_or_else(|| invalid("empty walk-forward chunk"))?;
        let end = *chunk
            .last()
            .ok_or_else(|| invalid("empty walk-forward chunk"))?;
        if start == 0 {
            return Err(invalid("walk-forward training predecessor is absent"));
        }
        let fit_end = Date::try_from(dates[start - 1])
            .map_err(|_| invalid("walk-forward training end date is out of range"))?;
        let inf_start = Date::try_from(dates[start])
            .map_err(|_| invalid("walk-forward inference start date is out of range"))?;
        let inf_end = Date::try_from(dates[end])
            .map_err(|_| invalid("walk-forward inference end date is out of range"))?;
        let training_window = DateRange::new(fit.start(), fit_end)
            .ok_or_else(|| invalid("walk-forward training range is invalid"))?;
        let inference_window = DateRange::new(inf_start, inf_end)
            .ok_or_else(|| invalid("walk-forward inference range is invalid"))?;
        windows.push(DateWalkForwardChunk {
            training_window,
            inference_window,
            inference_rows: chunk.len(),
        });
    }
    Ok(windows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_dates(n: usize) -> Vec<TradingDate> {
        (0..n)
            .map(|i| TradingDate::from_days(19_800 + i as u64))
            .collect()
    }

    fn range(dates: &[TradingDate], lo: usize, hi: usize) -> DateRange {
        DateRange::new(
            Date::try_from(dates[lo]).unwrap(),
            Date::try_from(dates[hi]).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn parse_and_format_fit_and_live_refit_modes() {
        assert_eq!(FitMode::parse("expanding").unwrap(), FitMode::Expanding);
        assert_eq!(FitMode::parse("  ROLLING ").unwrap(), FitMode::Rolling);
        assert_eq!(FitMode::Expanding.as_str(), "expanding");
        assert_eq!(FitMode::Rolling.as_str(), "rolling");
        assert!(FitMode::parse("sliding").is_err());

        assert_eq!(
            LiveRefitMode::parse("anchored_cadence").unwrap(),
            LiveRefitMode::AnchoredCadence
        );
        assert_eq!(
            LiveRefitMode::parse("ANCHORED").unwrap(),
            LiveRefitMode::AnchoredCadence
        );
        assert_eq!(
            LiveRefitMode::parse("fixed_fit_window").unwrap(),
            LiveRefitMode::FixedFitWindow
        );
        assert_eq!(
            LiveRefitMode::parse("fixed").unwrap(),
            LiveRefitMode::FixedFitWindow
        );
        assert_eq!(
            LiveRefitMode::parse("latest_expanding").unwrap(),
            LiveRefitMode::LatestExpanding
        );
        assert_eq!(
            LiveRefitMode::parse("latest").unwrap(),
            LiveRefitMode::LatestExpanding
        );
        assert_eq!(LiveRefitMode::AnchoredCadence.as_str(), "anchored_cadence");
        assert_eq!(LiveRefitMode::FixedFitWindow.as_str(), "fixed_fit_window");
        assert_eq!(LiveRefitMode::LatestExpanding.as_str(), "latest_expanding");
        assert!(LiveRefitMode::parse("unknown").is_err());
    }

    #[test]
    fn resolve_walkforward_windows_snaps_and_rejects_overlap() {
        let dates = sample_dates(20);
        let bounds =
            resolve_walkforward_windows(&dates, range(&dates, 2, 9), range(&dates, 10, 18))
                .unwrap();
        assert_eq!(
            bounds,
            WalkForwardBounds {
                fit_start: 2,
                fit_end: 9,
                inf_start: 10,
                inf_end: 18,
            }
        );

        assert!(
            resolve_walkforward_windows(&[], range(&dates, 0, 5), range(&dates, 6, 10)).is_err()
        );
        assert!(
            resolve_walkforward_windows(&dates, range(&dates, 2, 10), range(&dates, 10, 15))
                .is_err()
        );
    }

    #[test]
    fn build_walkforward_schedule_purge_and_rolling_bounds_exact() {
        // Expanding with purge_gap = 5
        let exp = build_walkforward_schedule(2, 12, 21, 4, FitMode::Expanding, None, 5).unwrap();
        assert_eq!(
            exp,
            vec![
                WalkForwardWindow {
                    train_start: 2,
                    train_end: 6,
                    inf_start: 12,
                    inf_end: 15,
                },
                WalkForwardWindow {
                    train_start: 2,
                    train_end: 10,
                    inf_start: 16,
                    inf_end: 19,
                },
                WalkForwardWindow {
                    train_start: 2,
                    train_end: 14,
                    inf_start: 20,
                    inf_end: 21,
                },
            ]
        );
        for w in &exp {
            assert!(w.train_end + 5 < w.inf_start);
            assert!(w.train_start <= w.train_end);
        }

        // Rolling with warm-up clamped to fit_start=2 and window_days=6
        let roll = build_walkforward_schedule(2, 12, 21, 4, FitMode::Rolling, Some(6), 5).unwrap();
        assert_eq!(roll[0].train_start, 2); // 6+1-6 = 1 -> clamped to fit_start=2
        assert_eq!(roll[0].train_end, 6);
        assert_eq!(roll[1].train_start, 5); // 10+1-6 = 5
        assert_eq!(roll[1].train_end, 10);
        assert_eq!(roll[2].train_start, 9); // 14+1-6 = 9
        assert_eq!(roll[2].train_end, 14);

        // Purge gap too large leaves train_end < fit_start -> rejected
        assert!(build_walkforward_schedule(5, 10, 15, 3, FitMode::Expanding, None, 5).is_err());
        // Missing/zero rolling window or zero cadence -> rejected
        assert!(build_walkforward_schedule(0, 10, 15, 0, FitMode::Expanding, None, 0).is_err());
        assert!(build_walkforward_schedule(0, 10, 15, 3, FitMode::Rolling, None, 0).is_err());
        assert!(build_walkforward_schedule(0, 10, 15, 3, FitMode::Rolling, Some(0), 0).is_err());
    }

    #[test]
    fn live_refit_anchored_cadence_matches_batch_schedule_bit_for_bit() {
        let dates = sample_dates(30);
        let fit_win = range(&dates, 2, 11);
        let inf_win = range(&dates, 12, 27);
        let bounds = resolve_walkforward_windows(&dates, fit_win, inf_win).unwrap();
        let cadence = 5;
        let purge = 3;

        for (mode, roll) in [(FitMode::Expanding, None), (FitMode::Rolling, Some(8))] {
            let sched = build_walkforward_schedule(
                bounds.fit_start,
                bounds.inf_start,
                bounds.inf_end,
                cadence,
                mode,
                roll,
                purge,
            )
            .unwrap();
            for w in &sched {
                for t_exec in w.inf_start..=w.inf_end {
                    let as_of_idx = t_exec - 1;
                    let (tr_s, tr_e) = resolve_live_refit_train_window(
                        &dates,
                        as_of_idx,
                        Some(fit_win),
                        cadence,
                        mode,
                        roll,
                        purge,
                        LiveRefitMode::AnchoredCadence,
                    )
                    .unwrap();
                    assert_eq!((tr_s, tr_e), (w.train_start, w.train_end));
                    assert!(tr_e + purge < t_exec);
                }
            }
        }

        // FixedFitWindow freezes train_end at fit_end - purge regardless of as_of_idx
        let fixed = resolve_live_refit_train_window(
            &dates,
            24,
            Some(fit_win),
            cadence,
            FitMode::Expanding,
            None,
            purge,
            LiveRefitMode::FixedFitWindow,
        )
        .unwrap();
        assert_eq!(fixed, (2, 11 - purge));

        // LatestExpanding uses as_of_idx - purge directly
        let latest = resolve_live_refit_train_window(
            &dates,
            24,
            Some(fit_win),
            cadence,
            FitMode::Expanding,
            None,
            purge,
            LiveRefitMode::LatestExpanding,
        )
        .unwrap();
        assert_eq!(latest, (2, 24 - purge));

        // No fit_window defaults fit_start = 0 and uses latest causal end
        let no_fit = resolve_live_refit_train_window(
            &dates,
            10,
            None,
            cadence,
            FitMode::Rolling,
            Some(4),
            purge,
            LiveRefitMode::AnchoredCadence,
        )
        .unwrap();
        assert_eq!(no_fit, (4, 7));

        // Purge exceeding as_of_idx rejected
        assert!(
            resolve_live_refit_train_window(
                &dates,
                2,
                None,
                cadence,
                FitMode::Expanding,
                None,
                3,
                LiveRefitMode::LatestExpanding,
            )
            .is_err()
        );
    }

    #[test]
    fn walk_forward_windows_calendar_chunks_exact() {
        let dates = sample_dates(6);
        let chunks =
            walk_forward_windows(&dates, range(&dates, 0, 2), range(&dates, 3, 5), 2).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(TradingDate::from(chunks[0].training_window.end()), dates[2]);
        assert_eq!(
            TradingDate::from(chunks[0].inference_window.start()),
            dates[3]
        );
        assert_eq!(chunks[0].inference_rows, 2);
        assert_eq!(TradingDate::from(chunks[1].training_window.end()), dates[4]);
        assert_eq!(
            TradingDate::from(chunks[1].inference_window.start()),
            dates[5]
        );
        assert_eq!(chunks[1].inference_rows, 1);
        assert!(
            chunks
                .iter()
                .all(|c| c.training_window.end() < c.inference_window.start())
        );

        // Zero cadence or inference starting at index 0 rejected
        assert!(walk_forward_windows(&dates, range(&dates, 0, 2), range(&dates, 3, 5), 0).is_err());
        assert!(walk_forward_windows(&dates, range(&dates, 0, 2), range(&dates, 0, 2), 2).is_err());
    }
}
