//! CR-068 panel-driven factor-test and T1 layered screen consumption harness
//! (quarantined under `alfars_diag::legacy::screen`, ADR-016).
//!
//! Zero `alfars_executor::legacy::research` and zero `alfars-data` imports: delegates
//! all statistical and performance math one-way to core `stats` and `performance`.

use std::collections::HashMap;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_contracts::trading::exec::BacktestReport;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, ResearchCutoff, TradingDate};

use crate::performance::compute_backtest_report;
use crate::stats::{average_ranks, ols_slope, pearson_corr, rank_ic};

/// Wire-identical mirror of `alfars_executor::legacy::research::FreezeEvent`
/// (allows `alfars-diag` to exit the `alfars_executor::legacy::research` allowlist).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ScreenFreezeEvent {
    pub matrix: String,
    pub instrument: InstrumentId,
    pub start: TradingDate,
    pub end: Option<TradingDate>,
    pub days: usize,
}

/// Active CR-068 measurement inputs for stateless [`factor_test`].
#[allow(
    clippy::large_enum_variant,
    reason = "Legacy ScreenResult carries the embedded FactorPanelInput and ScreenProduct payload"
)]
#[derive(Debug, Clone, PartialEq)]
pub enum ScreenMeasurementInput {
    FactorPanel(FactorPanelInput),
    ScreenResult(ScreenResultInput),
}

/// Research factor panel — row-major date x instrument value plane, per-cell missing plane
/// (`NotInUniverse` marks day membership), participation-mask fingerprint, and market panel ref.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorPanelInput {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<Option<f64>>,
    pub missing: Vec<Option<MissingReason>>,
    pub mask_fingerprint: Option<String>,
    pub market: MarketPanelRef,
}

/// Market panel reference for T+1 vwap-to-vwap forward-return derivation.
#[derive(Debug, Clone, PartialEq)]
pub struct MarketPanelRef {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub vwap: Vec<Option<f64>>,
}

/// `ScreenResult` payload: factor panel (IC family source) + T1 screen product.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenResultInput {
    pub panel: FactorPanelInput,
    pub screen: ScreenProduct,
}

/// T1 screen product fields consumed bitwise by `factor_test`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenProduct {
    pub layers: Vec<LayerSummary>,
    pub long_short: LongShortSection,
    pub freeze_events: Vec<ScreenFreezeEvent>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CheckResult {
    Pass {
        metric: String,
        value: f64,
        threshold: f64,
    },
    Fail {
        metric: String,
        value: f64,
        threshold: f64,
        reason: String,
    },
    Warn {
        metric: String,
        value: f64,
        message: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecayClassification {
    Stable,
    MildDecay,
    SignificantDecay,
    SevereDecay,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoverageDecl {
    pub expected: usize,
    pub actual: usize,
    pub coverage_ratio: f64,
    pub missing_rate: f64,
}

/// Pruned CR-068 factor-test report retaining all active measured fields.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorTestReport {
    pub factor: FactorId,
    pub window: DateRange,
    pub checks: Vec<CheckResult>,
    pub ic: Option<f64>,
    pub icir: Option<f64>,
    pub ic_series: Vec<(TradingDate, f64)>,
    pub ic_positive_ratio: Option<f64>,
    pub decay: Option<DecayClassification>,
    pub coverage: Option<CoverageDecl>,
    pub screen: Option<ScreenSection>,
    pub sample_size: usize,
    pub passed: Option<bool>,
}

/// CR-068 T1 layered-screen consumption section.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenSection {
    pub layers: Vec<LayerSummary>,
    pub long_short: LongShortSection,
    pub long_only: LegProjection,
    pub short_only: LegProjection,
    pub benchmark: Vec<(TradingDate, f64)>,
    pub excess: Vec<LayerExcess>,
    pub monotonicity: f64,
    pub freeze_events: Vec<ScreenFreezeEvent>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerSummary {
    pub bin: usize,
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReport,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LegSeries {
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReport,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LongShortSection {
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReport,
    pub spread: f64,
    pub long_leg: LegSeries,
    pub short_leg: LegSeries,
    pub direction: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LegProjection {
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReport,
    pub caliber: ProjectionCaliber,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionCaliber {
    CompoundProjection,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerExcess {
    pub subject: String,
    pub series: Vec<(TradingDate, f64)>,
    pub information_ratio: Option<f64>,
}

/// Stateless CR-068 panel-driven factor test with research-cutoff admission discipline.
#[must_use]
pub fn factor_test(
    cutoff: ResearchCutoff,
    factor: &FactorId,
    input: &ScreenMeasurementInput,
) -> FactorTestReport {
    match input {
        ScreenMeasurementInput::FactorPanel(panel) => {
            factor_test_panel(cutoff, factor, panel, None)
        }
        ScreenMeasurementInput::ScreenResult(screen_input) => factor_test_panel(
            cutoff,
            factor,
            &screen_input.panel,
            Some(&screen_input.screen),
        ),
    }
}

fn report_skeleton(
    factor: &FactorId,
    window: DateRange,
    checks: Vec<CheckResult>,
    passed: Option<bool>,
) -> FactorTestReport {
    FactorTestReport {
        factor: factor.clone(),
        window,
        checks,
        ic: None,
        icir: None,
        ic_series: Vec::new(),
        ic_positive_ratio: None,
        decay: None,
        coverage: None,
        screen: None,
        sample_size: 0,
        passed,
    }
}

#[allow(
    clippy::empty_loop,
    reason = "Compile-time constant DateRange::new(1, 1) is always Some; None branch is unreachable"
)]
const FALLBACK_WINDOW: DateRange = match DateRange::new(Date::from_days(1), Date::from_days(1)) {
    Some(window) => window,
    None => loop {},
};

fn fallback_window() -> DateRange {
    FALLBACK_WINDOW
}

fn factor_test_panel(
    cutoff: ResearchCutoff,
    factor: &FactorId,
    panel: &FactorPanelInput,
    screen: Option<&ScreenProduct>,
) -> FactorTestReport {
    let mut checks = Vec::new();
    if let Err(reason) = validate_factor_panel(panel) {
        checks.push(CheckResult::Fail {
            metric: "input".into(),
            value: 0.0,
            threshold: 0.0,
            reason,
        });
        let window = panel_window(panel).unwrap_or_else(fallback_window);
        return report_skeleton(factor, window, checks, Some(false));
    }
    let (Some(window), Some(&last_day)) = (panel_window(panel), panel.dates.last()) else {
        checks.push(CheckResult::Fail {
            metric: "input".into(),
            value: 0.0,
            threshold: 0.0,
            reason: "factor panel window is invalid".into(),
        });
        return report_skeleton(factor, fallback_window(), checks, Some(false));
    };

    let leak = !cutoff.admits_research_date(last_day);
    if leak {
        checks.push(CheckResult::Fail {
            metric: "cutoff".into(),
            value: last_day.days() as f64,
            threshold: last_day.days() as f64,
            reason: "window beyond cutoff".into(),
        });
    } else {
        checks.push(CheckResult::Pass {
            metric: "cutoff".into(),
            value: last_day.days() as f64,
            threshold: last_day.days() as f64,
        });
    }

    let admitted: Vec<usize> = (0..panel.dates.len())
        .filter(|&t| cutoff.admits_research_date(panel.dates[t]))
        .collect();
    let measured = measure_panel(panel, &admitted);
    let ics: Vec<f64> = measured.ic_series.iter().map(|(_, ic)| *ic).collect();
    let ic = if ics.is_empty() {
        None
    } else {
        Some(ics.iter().sum::<f64>() / ics.len() as f64)
    };
    let icir = icir_of(&ics);
    let ic_positive_ratio = if ics.len() < 2 {
        None
    } else {
        Some(ics.iter().filter(|v| **v > 0.0).count() as f64 / ics.len() as f64)
    };
    let decay = ic.and_then(|_| decay_rate(&ics)).map(decay_classify);
    if ic.is_none() {
        checks.push(CheckResult::Warn {
            metric: "sample".into(),
            value: measured.pairs as f64,
            message: "insufficient paired samples for IC".into(),
        });
    }

    let screen_section = screen.and_then(|product| {
        let section = screen_section_of(product, &measured.benchmark);
        if section.is_none() {
            checks.push(CheckResult::Warn {
                metric: "screen".into(),
                value: 0.0,
                message: "screen product series malformed; screen section not measured".into(),
            });
        }
        section
    });

    let mut report = report_skeleton(factor, window, checks, Some(!leak));
    let expected = measured.measurable_days;
    let actual = measured.ic_series.len();
    report.coverage = Some(CoverageDecl {
        expected,
        actual,
        coverage_ratio: if expected == 0 {
            0.0
        } else {
            actual as f64 / expected as f64
        },
        missing_rate: 1.0 - actual as f64 / expected.max(1) as f64,
    });
    report.ic = ic;
    report.icir = icir;
    report.ic_series = measured.ic_series;
    report.ic_positive_ratio = ic_positive_ratio;
    report.decay = decay;
    report.screen = screen_section;
    report.sample_size = measured.pairs;
    report
}

fn validate_factor_panel(panel: &FactorPanelInput) -> Result<(), String> {
    let n_days = panel.dates.len();
    let n_inst = panel.instruments.len();
    if n_days == 0 || n_inst == 0 {
        return Err("factor panel axes must be non-empty".into());
    }
    let Some(cells) = n_days.checked_mul(n_inst) else {
        return Err("factor panel dimensions overflow".into());
    };
    if panel.values.len() != cells || panel.missing.len() != cells {
        return Err(format!(
            "factor panel plane length mismatch: expected {cells} cells ({n_days} dates x {n_inst} instruments), got {} values / {} missing",
            panel.values.len(),
            panel.missing.len()
        ));
    }
    if panel.market.instruments != panel.instruments {
        return Err("market panel instruments must equal factor instruments".into());
    }
    if panel.market.dates.len() < n_days || panel.market.dates[..n_days] != panel.dates[..] {
        return Err("market panel dates must cover the factor date axis as an exact prefix".into());
    }
    let Some(market_cells) = panel.market.dates.len().checked_mul(n_inst) else {
        return Err("market panel dimensions overflow".into());
    };
    if panel.market.vwap.len() != market_cells {
        return Err("market vwap plane length mismatch".into());
    }
    Ok(())
}

fn panel_window(panel: &FactorPanelInput) -> Option<DateRange> {
    let first = panel.dates.first()?;
    let last = panel.dates.last()?;
    DateRange::new(
        Date::from_days(first.days() as u32),
        Date::from_days(last.days() as u32),
    )
}

struct PanelMeasurement {
    ic_series: Vec<(TradingDate, f64)>,
    benchmark: Vec<(TradingDate, f64)>,
    measurable_days: usize,
    pairs: usize,
}

fn measure_panel(panel: &FactorPanelInput, admitted: &[usize]) -> PanelMeasurement {
    let n_inst = panel.instruments.len();
    let n_market_days = panel.market.dates.len();
    let mut out = PanelMeasurement {
        ic_series: Vec::new(),
        benchmark: Vec::new(),
        measurable_days: 0,
        pairs: 0,
    };
    for &t in admitted {
        if t + 1 >= n_market_days {
            continue;
        }
        out.measurable_days += 1;
        let mut factor_pairs: Vec<f64> = Vec::new();
        let mut return_pairs: Vec<f64> = Vec::new();
        let mut bench_sum = 0.0;
        let mut bench_n = 0_usize;
        for i in 0..n_inst {
            let off = t * n_inst + i;
            if matches!(panel.missing[off], Some(MissingReason::NotInUniverse)) {
                continue;
            }
            let r = match (panel.market.vwap[off], panel.market.vwap[off + n_inst]) {
                (Some(v0), Some(v1)) if v0 != 0.0 => v1 / v0 - 1.0,
                _ => continue,
            };
            bench_sum += r;
            bench_n += 1;
            if let Some(f) = panel.values[off]
                && f.is_finite()
            {
                factor_pairs.push(f);
                return_pairs.push(r);
            }
        }
        if bench_n > 0 {
            out.benchmark
                .push((panel.dates[t], bench_sum / bench_n as f64));
        }
        if factor_pairs.len() >= 2
            && let Some(ic) = rank_ic(&factor_pairs, &return_pairs)
        {
            out.pairs += factor_pairs.len();
            out.ic_series.push((panel.dates[t], ic));
        }
    }
    out
}

fn leg_projection(
    returns: &[f64],
    dates: &[TradingDate],
    capital: f64,
    periods_per_year: f64,
    source_report: &BacktestReport,
) -> LegProjection {
    let mut nav_full = Vec::with_capacity(returns.len() + 1);
    nav_full.push(capital);
    let mut nav = Vec::with_capacity(returns.len());
    let mut value = capital;
    for (i, r) in returns.iter().enumerate() {
        value *= 1.0 + r;
        nav_full.push(value);
        nav.push((dates[i], value));
    }
    let mut report =
        compute_backtest_report(&nav_full, returns, &[], periods_per_year, false, dates);
    report.turnover = source_report.turnover;
    report.weight_turnover = source_report.weight_turnover;
    LegProjection {
        nav,
        returns: returns.to_vec(),
        report,
        caliber: ProjectionCaliber::CompoundProjection,
    }
}

fn information_ratio(series: &[(TradingDate, f64)], periods_per_year: f64) -> Option<f64> {
    if series.len() < 2 {
        return None;
    }
    let mean = series.iter().map(|(_, x)| x).sum::<f64>() / series.len() as f64;
    let var = series
        .iter()
        .map(|(_, x)| (x - mean) * (x - mean))
        .sum::<f64>()
        / series.len() as f64;
    let sd = var.sqrt();
    if sd < 1e-12 {
        None
    } else {
        Some(mean / sd * periods_per_year.sqrt())
    }
}

fn screen_section_of(
    product: &ScreenProduct,
    benchmark: &[(TradingDate, f64)],
) -> Option<ScreenSection> {
    let series_dates = |nav: &[(TradingDate, f64)], returns: &[f64]| -> Option<Vec<TradingDate>> {
        if nav.len() == returns.len() && !nav.is_empty() {
            Some(nav.iter().map(|(d, _)| *d).collect())
        } else {
            None
        }
    };
    let top = product.layers.last()?;
    let top_dates = series_dates(&top.nav, &top.returns)?;
    let short_leg = &product.long_short.short_leg;
    let short_dates = series_dates(&short_leg.nav, &short_leg.returns)?;
    let denom = 1.0 + top.returns[0];
    if !denom.is_finite() || denom == 0.0 {
        return None;
    }
    let capital = top.nav[0].1 / denom;
    let ppy = product.long_short.report.periods_per_year;
    let long_only = leg_projection(&top.returns, &top_dates, capital, ppy, &top.report);
    let short_only = leg_projection(
        &short_leg.returns,
        &short_dates,
        capital,
        ppy,
        &short_leg.report,
    );
    let benchmark_map: HashMap<TradingDate, f64> = benchmark.iter().copied().collect();
    let mut excess = Vec::with_capacity(product.layers.len() + 1);
    let mut layer_means = Vec::with_capacity(product.layers.len());
    for layer in &product.layers {
        let dates = series_dates(&layer.nav, &layer.returns)?;
        let series: Vec<(TradingDate, f64)> = dates
            .iter()
            .enumerate()
            .filter_map(|(i, d)| benchmark_map.get(d).map(|b| (*d, layer.returns[i] - b)))
            .collect();
        layer_means.push(layer.returns.iter().sum::<f64>() / layer.returns.len() as f64);
        excess.push(LayerExcess {
            subject: format!("layer:{}", layer.bin),
            information_ratio: information_ratio(&series, ppy),
            series,
        });
    }
    let ls = &product.long_short;
    let ls_dates = series_dates(&ls.nav, &ls.returns)?;
    let ls_series: Vec<(TradingDate, f64)> = ls_dates
        .iter()
        .enumerate()
        .filter_map(|(i, d)| benchmark_map.get(d).map(|b| (*d, ls.returns[i] - b)))
        .collect();
    excess.push(LayerExcess {
        subject: "long_short".into(),
        information_ratio: information_ratio(&ls_series, ppy),
        series: ls_series,
    });
    Some(ScreenSection {
        layers: product.layers.clone(),
        long_short: product.long_short.clone(),
        long_only,
        short_only,
        benchmark: benchmark.to_vec(),
        excess,
        monotonicity: monotonicity_of(&layer_means),
        freeze_events: product.freeze_events.clone(),
    })
}

fn icir_of(ics: &[f64]) -> Option<f64> {
    if ics.len() < 2 {
        return None;
    }
    let mean = ics.iter().sum::<f64>() / ics.len() as f64;
    let var = ics.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (ics.len() - 1) as f64;
    let sd = var.sqrt();
    if sd < 1e-12 { None } else { Some(mean / sd) }
}

fn decay_rate(ics: &[f64]) -> Option<f64> {
    if ics.len() < 20 {
        return None;
    }
    let n = ics.len().min(63);
    ols_slope(&ics[ics.len() - n..])
}

fn decay_classify(slope: f64) -> DecayClassification {
    if slope >= -0.2 {
        DecayClassification::Stable
    } else if slope >= -0.5 {
        DecayClassification::MildDecay
    } else if slope >= -1.0 {
        DecayClassification::SignificantDecay
    } else {
        DecayClassification::SevereDecay
    }
}

fn monotonicity_of(layer_means: &[f64]) -> f64 {
    if layer_means.len() < 2 {
        return 0.0;
    }
    let order: Vec<f64> = (0..layer_means.len()).map(|i| i as f64).collect();
    pearson_corr(&average_ranks(&order), &average_ranks(layer_means)).unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// CR-068 wire codec for ScreenSection (field-faithful JSON round-trip).
// ---------------------------------------------------------------------------

fn series_to_wire(series: &[(TradingDate, f64)]) -> serde_json::Value {
    serde_json::Value::Array(
        series
            .iter()
            .map(|(d, v)| serde_json::json!([d.days(), v]))
            .collect(),
    )
}

fn series_from_wire(value: &serde_json::Value) -> Result<Vec<(TradingDate, f64)>, String> {
    value
        .as_array()
        .ok_or_else(|| "series must be a [[day, value]] array".to_string())?
        .iter()
        .map(|row| {
            let pair = row
                .as_array()
                .ok_or_else(|| "series row must be [day, value]".to_string())?;
            let day = pair
                .first()
                .and_then(|d| d.as_u64())
                .ok_or_else(|| "series day must be an integer".to_string())?;
            let v = pair
                .get(1)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "series value must be a float".to_string())?;
            Ok((TradingDate::from_days(day), v))
        })
        .collect()
}

fn report_to_wire(report: &BacktestReport) -> serde_json::Value {
    serde_json::json!({
        "dates": report.dates.iter().map(|d| d.days()).collect::<Vec<_>>(),
        "annualized_return": report.annualized_return,
        "sharpe_ratio": report.sharpe_ratio,
        "max_drawdown": report.max_drawdown,
        "turnover": report.turnover,
        "weight_turnover": report.weight_turnover,
        "win_rate": report.win_rate,
        "calmar_ratio": report.calmar_ratio,
        "periods_per_year": report.periods_per_year,
    })
}

fn report_from_wire(value: &serde_json::Value) -> Result<BacktestReport, String> {
    let f64_of = |key: &str| {
        value
            .get(key)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("report.{key} must be a float"))
    };
    let dates = value
        .get("dates")
        .and_then(|d| d.as_array())
        .ok_or_else(|| "report.dates must be an array".to_string())?
        .iter()
        .map(|d| {
            d.as_u64()
                .map(TradingDate::from_days)
                .ok_or_else(|| "report.dates entries must be integers".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(BacktestReport {
        dates,
        annualized_return: f64_of("annualized_return")?,
        sharpe_ratio: f64_of("sharpe_ratio")?,
        max_drawdown: f64_of("max_drawdown")?,
        turnover: f64_of("turnover")?,
        weight_turnover: f64_of("weight_turnover")?,
        win_rate: f64_of("win_rate")?,
        calmar_ratio: f64_of("calmar_ratio")?,
        periods_per_year: f64_of("periods_per_year")?,
    })
}

fn leg_series_to_wire(leg: &LegSeries) -> serde_json::Value {
    serde_json::json!({
        "nav": series_to_wire(&leg.nav),
        "returns": leg.returns,
        "report": report_to_wire(&leg.report),
    })
}

fn leg_series_from_wire(value: &serde_json::Value) -> Result<LegSeries, String> {
    Ok(LegSeries {
        nav: series_from_wire(
            value
                .get("nav")
                .ok_or_else(|| "leg.nav missing".to_string())?,
        )?,
        returns: value
            .get("returns")
            .and_then(|r| r.as_array())
            .ok_or_else(|| "leg.returns must be an array".to_string())?
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| "leg.returns entries must be floats".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?,
        report: report_from_wire(
            value
                .get("report")
                .ok_or_else(|| "leg.report missing".to_string())?,
        )?,
    })
}

/// Serialize [`ScreenSection`] into canonical CR-068 artifact JSON.
#[must_use]
pub fn screen_section_to_wire(section: &ScreenSection) -> serde_json::Value {
    let projection_to_wire = |p: &LegProjection| {
        serde_json::json!({
            "nav": series_to_wire(&p.nav),
            "returns": p.returns,
            "report": report_to_wire(&p.report),
            "caliber": format!("{:?}", p.caliber),
        })
    };
    serde_json::json!({
        "layers": section
            .layers
            .iter()
            .map(|layer| serde_json::json!({
                "bin": layer.bin,
                "nav": series_to_wire(&layer.nav),
                "returns": layer.returns,
                "report": report_to_wire(&layer.report),
            }))
            .collect::<Vec<_>>(),
        "long_short": {
            "nav": series_to_wire(&section.long_short.nav),
            "returns": section.long_short.returns,
            "report": report_to_wire(&section.long_short.report),
            "spread": section.long_short.spread,
            "long_leg": leg_series_to_wire(&section.long_short.long_leg),
            "short_leg": leg_series_to_wire(&section.long_short.short_leg),
            "direction": section.long_short.direction,
        },
        "long_only": projection_to_wire(&section.long_only),
        "short_only": projection_to_wire(&section.short_only),
        "benchmark": series_to_wire(&section.benchmark),
        "excess": section
            .excess
            .iter()
            .map(|excess| serde_json::json!({
                "subject": excess.subject,
                "series": series_to_wire(&excess.series),
                "information_ratio": excess.information_ratio,
            }))
            .collect::<Vec<_>>(),
        "monotonicity": section.monotonicity,
        "freeze_events": section.freeze_events,
    })
}

/// Decode CR-068 artifact JSON into [`ScreenSection`], failing closed with a named field.
pub fn screen_section_from_wire(value: &serde_json::Value) -> Result<ScreenSection, String> {
    let f64_of = |key: &str| {
        value
            .get(key)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("screen.{key} must be a float"))
    };
    let projection_of = |key: &str| -> Result<LegProjection, String> {
        let p = value
            .get(key)
            .ok_or_else(|| format!("screen.{key} missing"))?;
        let caliber = p
            .get("caliber")
            .and_then(|c| c.as_str())
            .ok_or_else(|| format!("screen.{key}.caliber must be a string"))?;
        if caliber != "CompoundProjection" {
            return Err(format!(
                "screen.{key}.caliber must be CompoundProjection, got {caliber:?}"
            ));
        }
        Ok(LegProjection {
            nav: series_from_wire(p.get("nav").ok_or_else(|| format!("{key}.nav missing"))?)?,
            returns: p
                .get("returns")
                .and_then(|r| r.as_array())
                .ok_or_else(|| format!("screen.{key}.returns must be an array"))?
                .iter()
                .map(|v| {
                    v.as_f64()
                        .ok_or_else(|| format!("screen.{key}.returns entries must be floats"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            report: report_from_wire(
                p.get("report")
                    .ok_or_else(|| format!("screen.{key}.report missing"))?,
            )?,
            caliber: ProjectionCaliber::CompoundProjection,
        })
    };
    let layers = value
        .get("layers")
        .and_then(|l| l.as_array())
        .ok_or_else(|| "screen.layers must be an array".to_string())?
        .iter()
        .map(|layer| {
            Ok(LayerSummary {
                bin: layer
                    .get("bin")
                    .and_then(|b| b.as_u64())
                    .ok_or_else(|| "layer.bin must be an integer".to_string())?
                    as usize,
                nav: series_from_wire(
                    layer
                        .get("nav")
                        .ok_or_else(|| "layer.nav missing".to_string())?,
                )?,
                returns: layer
                    .get("returns")
                    .and_then(|r| r.as_array())
                    .ok_or_else(|| "layer.returns must be an array".to_string())?
                    .iter()
                    .map(|v| {
                        v.as_f64()
                            .ok_or_else(|| "layer.returns entries must be floats".to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                report: report_from_wire(
                    layer
                        .get("report")
                        .ok_or_else(|| "layer.report missing".to_string())?,
                )?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let ls = value
        .get("long_short")
        .ok_or_else(|| "screen.long_short missing".to_string())?;
    let excess = value
        .get("excess")
        .and_then(|e| e.as_array())
        .ok_or_else(|| "screen.excess must be an array".to_string())?
        .iter()
        .map(|entry| {
            Ok(LayerExcess {
                subject: entry
                    .get("subject")
                    .and_then(|s| s.as_str())
                    .ok_or_else(|| "excess.subject must be a string".to_string())?
                    .to_string(),
                series: series_from_wire(
                    entry
                        .get("series")
                        .ok_or_else(|| "excess.series missing".to_string())?,
                )?,
                information_ratio: entry
                    .get("information_ratio")
                    .map(|v| v.as_f64())
                    .ok_or_else(|| "excess.information_ratio missing".to_string())?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let freeze_events: Vec<ScreenFreezeEvent> = serde_json::from_value(
        value
            .get("freeze_events")
            .cloned()
            .ok_or_else(|| "screen.freeze_events missing".to_string())?,
    )
    .map_err(|error| format!("screen.freeze_events invalid: {error}"))?;
    Ok(ScreenSection {
        layers,
        long_short: LongShortSection {
            nav: series_from_wire(ls.get("nav").ok_or("long_short.nav missing")?)?,
            returns: ls
                .get("returns")
                .and_then(|r| r.as_array())
                .ok_or_else(|| "long_short.returns must be an array".to_string())?
                .iter()
                .map(|v| {
                    v.as_f64()
                        .ok_or_else(|| "long_short.returns entries must be floats".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?,
            report: report_from_wire(ls.get("report").ok_or("long_short.report missing")?)?,
            spread: ls
                .get("spread")
                .and_then(|s| s.as_f64())
                .ok_or("long_short.spread must be a float")?,
            long_leg: leg_series_from_wire(
                ls.get("long_leg").ok_or("long_short.long_leg missing")?,
            )?,
            short_leg: leg_series_from_wire(
                ls.get("short_leg").ok_or("long_short.short_leg missing")?,
            )?,
            direction: ls
                .get("direction")
                .and_then(|d| d.as_str())
                .ok_or("long_short.direction must be a string")?
                .to_string(),
        },
        long_only: projection_of("long_only")?,
        short_only: projection_of("short_only")?,
        benchmark: series_from_wire(value.get("benchmark").ok_or("screen.benchmark missing")?)?,
        excess,
        monotonicity: f64_of("monotonicity")?,
        freeze_events,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::time::Timestamp;

    fn td(day: u64) -> TradingDate {
        TradingDate::from_days(day)
    }

    fn factor(id: u64) -> FactorId {
        FactorId::new(id)
    }

    fn dummy_report(ppy: f64, turnover: f64) -> BacktestReport {
        BacktestReport {
            dates: vec![],
            annualized_return: 0.0,
            sharpe_ratio: 0.0,
            max_drawdown: 0.0,
            turnover,
            weight_turnover: turnover,
            win_rate: 0.0,
            calmar_ratio: 0.0,
            periods_per_year: ppy,
        }
    }

    fn compound_nav(
        capital: f64,
        dates: &[TradingDate],
        returns: &[f64],
    ) -> Vec<(TradingDate, f64)> {
        let mut value = capital;
        dates
            .iter()
            .zip(returns)
            .map(|(d, r)| {
                value *= 1.0 + r;
                (*d, value)
            })
            .collect()
    }

    fn hand_calc_panel() -> FactorPanelInput {
        let vwap_rows = [
            [100.0, 100.0, 100.0, 100.0],
            [101.0, 102.0, 103.0, 104.0],
            [104.03, 104.04, 104.03, 108.16],
            [105.0703, 109.242, 106.1106, 111.4048],
            [107.171706, 110.33442, 109.293918, 112.518848],
        ];
        let vwap: Vec<Option<f64>> = vwap_rows
            .iter()
            .flat_map(|row| row.iter().map(|v| Some(*v)))
            .collect();
        let values: Vec<Option<f64>> = vec![
            Some(1.0),
            Some(2.0),
            Some(2.0),
            Some(3.0),
            Some(3.0),
            None,
            Some(1.0),
            Some(2.0),
            Some(1.0),
            Some(9.0),
            Some(2.0),
            Some(3.0),
            None,
            None,
            Some(1.0),
            None,
        ];
        let mut missing = vec![None; 16];
        missing[2 * 4 + 1] = Some(MissingReason::NotInUniverse);
        FactorPanelInput {
            dates: (1..=4).map(td).collect(),
            instruments: (1..=4).map(InstrumentId::new).collect(),
            values,
            missing,
            mask_fingerprint: Some("mask-fp-test".into()),
            market: MarketPanelRef {
                dates: (1..=5).map(td).collect(),
                instruments: (1..=4).map(InstrumentId::new).collect(),
                vwap,
            },
        }
    }

    fn three_layer_product() -> (ScreenProduct, Vec<TradingDate>) {
        let dates: Vec<TradingDate> = (1..=4).map(td).collect();
        let capital = 1_000_000.0;
        let ppy = 4.0;
        let l0_ret = vec![0.0, 0.0, 0.0, 0.0];
        let l1_ret = vec![0.10, 0.00, -0.10, 0.15];
        let top_ret = vec![0.20, 0.10, 0.00, 0.30];
        let short_ret = vec![-0.05, -0.02, 0.01, -0.08];
        let ls_ret: Vec<f64> = top_ret
            .iter()
            .zip(short_ret.iter())
            .map(|(a, b)| a + b)
            .collect();
        let layer = |bin: usize, ret: &Vec<f64>, turnover: f64| LayerSummary {
            bin,
            nav: compound_nav(capital, &dates, ret),
            returns: ret.clone(),
            report: dummy_report(ppy, turnover),
        };
        let product = ScreenProduct {
            layers: vec![
                layer(0, &l0_ret, 0.11),
                layer(1, &l1_ret, 0.22),
                layer(2, &top_ret, 0.33),
            ],
            long_short: LongShortSection {
                nav: compound_nav(capital, &dates, &ls_ret),
                returns: ls_ret,
                report: dummy_report(ppy, 0.44),
                spread: 0.5,
                long_leg: LegSeries {
                    nav: compound_nav(capital, &dates, &top_ret),
                    returns: top_ret,
                    report: dummy_report(ppy, 0.33),
                },
                short_leg: LegSeries {
                    nav: compound_nav(capital, &dates, &short_ret),
                    returns: short_ret,
                    report: dummy_report(ppy, 0.55),
                },
                direction: "long".into(),
            },
            freeze_events: vec![ScreenFreezeEvent {
                matrix: "layer:2".into(),
                instrument: InstrumentId::new(1),
                start: td(2),
                end: Some(td(3)),
                days: 2,
            }],
        };
        (product, dates)
    }

    #[test]
    fn factor_test_cutoff_blocks_date_and_instant_lookahead() {
        let report_date = factor_test(
            ResearchCutoff::Date(TradingDate(2)),
            &factor(1),
            &ScreenMeasurementInput::FactorPanel(hand_calc_panel()),
        );
        assert_eq!(report_date.passed, Some(false));
        assert!(
            report_date
                .checks
                .iter()
                .any(|c| matches!(c, CheckResult::Fail { metric, .. } if metric == "cutoff"))
        );

        let report_instant = factor_test(
            ResearchCutoff::at(Timestamp(2 * 86_400_000_000)),
            &factor(1),
            &ScreenMeasurementInput::FactorPanel(hand_calc_panel()),
        );
        assert_eq!(report_instant.passed, Some(false));
        assert!(
            report_instant
                .checks
                .iter()
                .any(|c| matches!(c, CheckResult::Fail { metric, .. } if metric == "cutoff"))
        );
    }

    #[test]
    fn factor_test_decay_and_icir_rules() {
        assert_eq!(decay_classify(0.0), DecayClassification::Stable);
        assert_eq!(decay_classify(-0.2), DecayClassification::Stable);
        assert_eq!(decay_classify(-0.21), DecayClassification::MildDecay);
        assert_eq!(decay_classify(-0.5), DecayClassification::MildDecay);
        assert_eq!(decay_classify(-0.51), DecayClassification::SignificantDecay);
        assert_eq!(decay_classify(-1.0), DecayClassification::SignificantDecay);
        assert_eq!(decay_classify(-1.01), DecayClassification::SevereDecay);

        let short: Vec<f64> = (0..10).map(|i| i as f64 * -0.3).collect();
        assert_eq!(decay_rate(&short), None);
        let long: Vec<f64> = (0..63).map(|i| 1.0 - i as f64 * 0.01).collect();
        assert!(decay_rate(&long).expect("slope") < -0.005);

        assert_eq!(icir_of(&[0.1]), None);
        assert_eq!(icir_of(&[]), None);
        let icir = icir_of(&[0.05, 0.15]).expect("icir");
        assert!((icir - 2.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn factor_test_panel_rank_ic_screen_passthrough_projections_and_wire_roundtrip() {
        let cutoff = ResearchCutoff::Date(TradingDate(200));
        let report = factor_test(
            cutoff,
            &factor(1),
            &ScreenMeasurementInput::FactorPanel(hand_calc_panel()),
        );
        assert_eq!(report.passed, Some(true));
        assert_eq!(report.ic_series.len(), 3);
        let expected = [(td(1), 0.948_683_298_050_513_8), (td(2), 0.5), (td(3), 1.0)];
        for ((d, ic), (ed, eic)) in report.ic_series.iter().zip(expected.iter()) {
            assert_eq!(d, ed);
            assert!((ic - eic).abs() < 1e-12);
        }
        assert!((report.ic.expect("ic") - 0.816_227_766_016_838).abs() < 1e-12);
        assert!((report.icir.expect("icir") - 2.967_446_710_597_102).abs() < 1e-9);
        assert_eq!(report.ic_positive_ratio, Some(1.0));
        assert_eq!(report.sample_size, 10);

        let (product, dates) = three_layer_product();
        let expected_layers = product.layers.clone();
        let expected_ls = product.long_short.clone();
        let expected_freezes = product.freeze_events.clone();
        let with_screen = factor_test(
            cutoff,
            &factor(1),
            &ScreenMeasurementInput::ScreenResult(ScreenResultInput {
                panel: hand_calc_panel(),
                screen: product,
            }),
        );
        let section = with_screen.screen.expect("screen section");
        assert_eq!(section.layers, expected_layers);
        assert_eq!(section.long_short, expected_ls);
        assert_eq!(section.freeze_events, expected_freezes);
        assert_eq!(section.long_only.returns, section.layers[2].returns);
        assert_eq!(
            section.short_only.returns,
            section.long_short.short_leg.returns
        );
        assert_eq!(
            section.long_only.caliber,
            ProjectionCaliber::CompoundProjection
        );
        let capital = section.layers[2].nav[0].1 / (1.0 + section.layers[2].returns[0]);
        assert_eq!(
            section.long_only.nav,
            compound_nav(capital, &dates, &section.layers[2].returns)
        );
        assert_eq!(
            section.long_only.report.turnover,
            section.layers[2].report.turnover
        );
        assert!((section.monotonicity - 1.0).abs() < 1e-12);

        let wire = screen_section_to_wire(&section);
        let decoded = screen_section_from_wire(&wire).expect("wire decodes");
        assert_eq!(decoded, section);
    }

    #[test]
    fn factor_test_excess_hand_calc() {
        let vwap_rows = [
            [100.0, 100.0],
            [110.0, 100.0],
            [99.0, 110.0],
            [99.0, 99.0],
            [118.8, 108.9],
        ];
        let vwap: Vec<Option<f64>> = vwap_rows
            .iter()
            .flat_map(|row| row.iter().map(|v| Some(*v)))
            .collect();
        let values: Vec<Option<f64>> = vec![
            Some(1.0),
            Some(2.0),
            Some(1.0),
            Some(2.0),
            Some(1.0),
            Some(2.0),
            Some(1.0),
            Some(2.0),
        ];
        let mut missing = vec![None; 8];
        missing[2 * 2 + 1] = Some(MissingReason::NotInUniverse);
        let instruments: Vec<InstrumentId> = (1..=2).map(InstrumentId::new).collect();
        let panel = FactorPanelInput {
            dates: (1..=4).map(td).collect(),
            instruments: instruments.clone(),
            values,
            missing,
            mask_fingerprint: None,
            market: MarketPanelRef {
                dates: (1..=5).map(td).collect(),
                instruments,
                vwap,
            },
        };
        let (product, _) = three_layer_product();
        let report = factor_test(
            ResearchCutoff::Date(TradingDate(200)),
            &factor(1),
            &ScreenMeasurementInput::ScreenResult(ScreenResultInput {
                panel,
                screen: product,
            }),
        );
        let section = report.screen.expect("screen section");
        let bench_expected = [(td(1), 0.05), (td(2), 0.00), (td(3), 0.00), (td(4), 0.15)];
        for ((d, b), (ed, eb)) in section.benchmark.iter().zip(bench_expected.iter()) {
            assert_eq!(d, ed);
            assert!((b - eb).abs() < 1e-9);
        }
        let excess_expected: [(&str, [f64; 4], f64); 4] = [
            (
                "layer:0",
                [-0.05, 0.00, 0.00, -0.15],
                -1.632_993_161_855_452_3,
            ),
            (
                "layer:1",
                [0.05, 0.00, -0.10, 0.00],
                -0.458_831_467_741_123_54,
            ),
            ("layer:2", [0.15, 0.10, 0.00, 0.15], 3.265_986_323_710_904),
            (
                "long_short",
                [0.10, 0.08, 0.01, 0.07],
                3.875_851_160_999_635_3,
            ),
        ];
        assert_eq!(section.excess.len(), 4);
        for (actual, (subject, expected_series, expected_ir)) in
            section.excess.iter().zip(excess_expected.iter())
        {
            assert_eq!(actual.subject, *subject);
            for ((_, x), ex) in actual.series.iter().zip(expected_series.iter()) {
                assert!((x - ex).abs() < 1e-9);
            }
            let ir = actual.information_ratio.expect("IR");
            assert!((ir - expected_ir).abs() < 1e-9);
        }
    }
}
