//! Stress scenarios (risk-surface §1.5; algo stress-governance).

use alfars_core::temporal::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventRiskKind {
    MacroRelease,
    Policy,
    Credit,
    Expiry,
    CorporateAction,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RiskCalendarEvent {
    pub at: Timestamp,
    pub kind: EventRiskKind,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EventRiskCalendar {
    pub events: Vec<RiskCalendarEvent>,
    pub version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreditEventKind {
    Default,
    Downgrade,
    RatingWatch,
    CovenantBreach,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreditSeverity {
    Info,
    Warning,
    Critical,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreditEvent {
    pub issuer: String,
    pub kind: CreditEventKind,
    pub at: Timestamp,
    pub severity: CreditSeverity,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreditEventChannel {
    pub source: String,
    pub events: Vec<CreditEvent>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StressScenario {
    pub name: String,
    pub description: String,
    pub factor_shocks: Vec<(String, f64)>,
    pub volatility_multiplier: Option<f64>,
    pub correlation_multiplier: Option<f64>,
    pub event_calendar: Option<EventRiskCalendar>,
    pub credit_channel: Option<CreditEventChannel>,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StressTestResult {
    pub scenario: String,
    pub pre_shock_nav: f64,
    pub post_shock_nav: f64,
    pub loss_amount: f64,
    pub loss_pct: f64,
    pub factor_losses: Vec<(String, f64)>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioLibrary {
    pub scenarios: Vec<StressScenario>,
    pub version: String,
}

impl ScenarioLibrary {
    pub fn with_scenarios(scenarios: Vec<StressScenario>) -> Self {
        Self {
            scenarios,
            version: "1".into(),
        }
    }

    /// Preset scenarios (algo stress-governance v2 A-05, cr-l4-020):
    /// Gfc2008 / China2015 / Covid2020. Parameters are the declared defaults
    /// (source: historical event descriptions; old implementation as the
    /// regression lower bound). Shock values act directly as NAV ratios;
    /// the sigma language is event-description metadata, not computation.
    pub fn with_presets() -> Self {
        Self::with_scenarios(vec![
            StressScenario {
                name: "Gfc2008".into(),
                description: "2008 GFC: equity -3σ, vol ×3, correlation → 1".into(),
                factor_shocks: vec![("Beta".into(), -3.0), ("Momentum".into(), -2.0)],
                volatility_multiplier: Some(3.0),
                correlation_multiplier: Some(2.0),
                event_calendar: None,
                credit_channel: None,
                source: "preset-gfc2008".into(),
            },
            StressScenario {
                name: "China2015".into(),
                description: "2015 China A-share crash: Beta -2σ, Momentum -1σ, Liquidity -3σ"
                    .into(),
                factor_shocks: vec![
                    ("Beta".into(), -2.0),
                    ("Momentum".into(), -1.0),
                    ("Liquidity".into(), -3.0),
                ],
                volatility_multiplier: Some(2.0),
                correlation_multiplier: None,
                event_calendar: None,
                credit_channel: None,
                source: "preset-china2015".into(),
            },
            StressScenario {
                name: "Covid2020".into(),
                description: "COVID-19 shock: Beta -2.5σ, vol ×2.5".into(),
                factor_shocks: vec![("Beta".into(), -2.5)],
                volatility_multiplier: Some(2.5),
                correlation_multiplier: None,
                event_calendar: None,
                credit_channel: None,
                source: "preset-covid2020".into(),
            },
        ])
    }

    /// Fetch one preset by name; unknown names return None (declared).
    pub fn preset(name: &str) -> Option<StressScenario> {
        Self::with_presets()
            .scenarios
            .into_iter()
            .find(|s| s.name == name)
    }
}

pub fn run(scenario: &StressScenario, nav: f64, at: Timestamp) -> StressTestResult {
    let mut post = nav;
    let mut losses = Vec::new();
    for (factor, shock) in &scenario.factor_shocks {
        let loss = nav * shock.abs();
        post -= loss;
        losses.push((factor.clone(), loss));
    }
    StressTestResult {
        scenario: scenario.name.clone(),
        pre_shock_nav: nav,
        post_shock_nav: post,
        loss_amount: nav - post,
        loss_pct: if nav != 0.0 { (nav - post) / nav } else { 0.0 },
        factor_losses: losses,
        at,
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::temporal::Timestamp;

    #[test]
    fn stress_presets_parameters_landed() {
        let lib = ScenarioLibrary::with_presets();
        assert_eq!(lib.scenarios.len(), 3);
        let gfc = ScenarioLibrary::preset("Gfc2008").expect("gfc");
        assert_eq!(
            gfc.factor_shocks,
            vec![("Beta".into(), -3.0), ("Momentum".into(), -2.0)]
        );
        assert_eq!(gfc.volatility_multiplier, Some(3.0));
        assert_eq!(gfc.correlation_multiplier, Some(2.0));
        let cn = ScenarioLibrary::preset("China2015").expect("cn");
        assert_eq!(
            cn.factor_shocks,
            vec![
                ("Beta".into(), -2.0),
                ("Momentum".into(), -1.0),
                ("Liquidity".into(), -3.0)
            ]
        );
        assert_eq!(cn.volatility_multiplier, Some(2.0));
        let covid = ScenarioLibrary::preset("Covid2020").expect("covid");
        assert_eq!(covid.factor_shocks, vec![("Beta".into(), -2.5)]);
        assert_eq!(covid.volatility_multiplier, Some(2.5));
        assert_eq!(ScenarioLibrary::preset("Unknown"), None);
    }

    #[test]
    fn stress_run_loss_handchecked() {
        // Gfc2008: loss = (|−3| + |−2|) × nav = 5 × 100 = 500.
        let gfc = ScenarioLibrary::preset("Gfc2008").unwrap();
        let r = run(&gfc, 100.0, Timestamp(1));
        assert!((r.loss_amount - 500.0).abs() < 1e-12);
        assert!((r.post_shock_nav - (-400.0)).abs() < 1e-12);
        assert!((r.loss_pct - 5.0).abs() < 1e-12);
        // Empty shocks -> zero loss.
        let empty = StressScenario {
            name: "empty".into(),
            description: "".into(),
            factor_shocks: vec![],
            volatility_multiplier: None,
            correlation_multiplier: None,
            event_calendar: None,
            credit_channel: None,
            source: "test".into(),
        };
        let e = run(&empty, 100.0, Timestamp(1));
        assert_eq!(e.loss_amount, 0.0);
    }
}
