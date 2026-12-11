//! Real-panel fitness evaluator (cr-044 mine I-22 / algo expr-core A-31):
//! evaluates checked expressions with clean core L2 `EvalEngine` on data-contract
//! slices and scores mean cross-sectional rank IC against the aligned return
//! column via L2 `alfars_diag`. Fitness is search guidance only; conclusions
//! belong to diag.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_core::ids::DataVersion;
use alfars_data::{ColumnSlice, Panel};
use alfars_expr::eval::{EvalEngine, ExprInput, Participation, PreparedEvalRequest};
use alfars_expr::{CheckedExpr, OperatorRegistry};
use serde::Serialize;

use crate::error::MineError;

/// Checked-expression fitness and pairwise similarity evaluator port.
pub trait CheckedFitnessEvaluator {
    fn fitness(&self, expr: &CheckedExpr) -> Result<f64, MineError>;

    fn fitness_batch(&self, exprs: &[CheckedExpr]) -> Result<Vec<f64>, MineError> {
        exprs
            .iter()
            .map(|expression| self.fitness(expression))
            .collect()
    }

    fn fitness_evidence(&self, expr: &CheckedExpr) -> Result<(f64, usize), MineError> {
        let value = self.fitness(expr)?;
        Ok((value, usize::from(value.is_finite())))
    }

    fn fitness_evidence_batch(
        &self,
        exprs: &[CheckedExpr],
    ) -> Result<Vec<(f64, usize)>, MineError> {
        exprs
            .iter()
            .map(|expression| self.fitness_evidence(expression))
            .collect()
    }

    fn numeric_similarity(
        &self,
        _left: &CheckedExpr,
        _right: &CheckedExpr,
    ) -> Result<Option<f64>, MineError> {
        Ok(None)
    }
}

/// Physical evaluation counters are diagnostic; they never consume or refund
/// the source's logical evaluation budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PanelCacheStats {
    pub evaluated_panels: u64,
    pub cache_hits: u64,
    pub entries: usize,
    pub allocated_bytes: u64,
    pub max_bytes: u64,
}

struct CacheEntry {
    canonical: String,
    values: Arc<[Option<f64>]>,
    bytes: u64,
}

#[derive(Default)]
struct PanelCache {
    entries: Vec<CacheEntry>,
    max_entries: usize,
    max_bytes: u64,
    allocated_bytes: u64,
}

impl PanelCache {
    fn new(max_bytes: u64, cells: usize) -> Result<Self, MineError> {
        let plane_bytes = Self::plane_bytes(cells)?;
        let entry_size = u64::try_from(std::mem::size_of::<CacheEntry>())
            .map_err(|_| MineError::BudgetExceeded)?;
        let minimum_entry = plane_bytes
            .checked_add(entry_size)
            .and_then(|bytes| bytes.checked_add(1))
            .ok_or(MineError::BudgetExceeded)?;
        let max_entries = usize::try_from((max_bytes / minimum_entry).min(32))
            .map_err(|_| MineError::BudgetExceeded)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(max_entries)
            .map_err(|_| MineError::BudgetExceeded)?;
        let capacity = u64::try_from(entries.capacity()).map_err(|_| MineError::BudgetExceeded)?;
        let allocated_bytes = capacity
            .checked_mul(entry_size)
            .ok_or(MineError::BudgetExceeded)?;
        if allocated_bytes > max_bytes {
            return Err(MineError::BudgetExceeded);
        }
        Ok(Self {
            entries,
            max_entries,
            max_bytes,
            allocated_bytes,
        })
    }

    fn plane_bytes(cells: usize) -> Result<u64, MineError> {
        let cells_u64 = u64::try_from(cells).map_err(|_| MineError::BudgetExceeded)?;
        let option_size = u64::try_from(std::mem::size_of::<Option<f64>>())
            .map_err(|_| MineError::BudgetExceeded)?;
        let arc_overhead = u64::try_from(std::mem::size_of::<usize>())
            .ok()
            .and_then(|size| size.checked_mul(2))
            .ok_or(MineError::BudgetExceeded)?;
        cells_u64
            .checked_mul(option_size)
            // Arc's strong/weak counts belong to the retained allocation.
            .and_then(|bytes| bytes.checked_add(arc_overhead))
            .ok_or(MineError::BudgetExceeded)
    }

    fn get(&self, canonical: &str) -> Option<Arc<[Option<f64>]>> {
        self.entries
            .iter()
            .find(|entry| entry.canonical == canonical)
            .map(|entry| Arc::clone(&entry.values))
    }

    fn insert(&mut self, canonical: &str, values: Arc<[Option<f64>]>) -> Result<(), MineError> {
        if self.max_entries == 0 {
            return Ok(());
        }
        let plane_bytes = Self::plane_bytes(values.len())?;
        let canonical_len =
            u64::try_from(canonical.len()).map_err(|_| MineError::BudgetExceeded)?;
        let minimum_bytes = plane_bytes
            .checked_add(canonical_len)
            .ok_or(MineError::BudgetExceeded)?;
        let entry_slots = self
            .entries
            .capacity()
            .checked_mul(std::mem::size_of::<CacheEntry>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(MineError::BudgetExceeded)?;
        if minimum_bytes > self.max_bytes.saturating_sub(entry_slots) {
            return Ok(());
        }
        let mut key = String::new();
        key.try_reserve_exact(canonical.len())
            .map_err(|_| MineError::BudgetExceeded)?;
        key.push_str(canonical);
        let key_cap = u64::try_from(key.capacity()).map_err(|_| MineError::BudgetExceeded)?;
        let bytes = plane_bytes
            .checked_add(key_cap)
            .ok_or(MineError::BudgetExceeded)?;
        if bytes > self.max_bytes.saturating_sub(entry_slots) {
            return Ok(());
        }
        while self.entries.len() >= self.max_entries
            || bytes > self.max_bytes.saturating_sub(self.allocated_bytes)
        {
            let removed = self.entries.remove(0);
            self.allocated_bytes = self.allocated_bytes.saturating_sub(removed.bytes);
        }
        self.allocated_bytes = self
            .allocated_bytes
            .checked_add(bytes)
            .ok_or(MineError::BudgetExceeded)?;
        self.entries.push(CacheEntry {
            canonical: key,
            values,
            bytes,
        });
        Ok(())
    }
}

/// Deterministic panel evaluator: `input` is the validated data `Panel`;
/// `returns` carries the aligned return column per instrument.
pub struct PanelFitnessEvaluator {
    engine: EvalEngine,
    operators: OperatorRegistry,
    inputs: Arc<[ExprInput]>,
    participation: Option<Participation>,
    returns: Vec<ColumnSlice>,
    market: String,
    // A cache never leaves this evaluator: its immutable Panel, labels,
    // and missing planes supply the phase part of every key.
    cache: RefCell<PanelCache>,
    evaluations: Cell<u64>,
    cache_hits: Cell<u64>,
}

impl PanelFitnessEvaluator {
    #[must_use]
    pub fn new(
        input: Panel,
        returns: Vec<ColumnSlice>,
        market: impl Into<String>,
        _data_version: DataVersion,
    ) -> Self {
        let operators = OperatorRegistry::platform();
        Self {
            engine: EvalEngine::new(&operators),
            operators,
            inputs: vec![ExprInput::panel(input)].into(),
            participation: None,
            returns,
            market: market.into(),
            cache: RefCell::new(PanelCache::default()),
            evaluations: Cell::new(0),
            cache_hits: Cell::new(0),
        }
    }

    /// Constructs a participation-masked panel evaluator with an explicit cache budget.
    pub fn new_with_participation(
        input: Panel,
        returns: Vec<ColumnSlice>,
        market: impl Into<String>,
        data_version: DataVersion,
        participation: Participation,
        max_cache_bytes: u64,
    ) -> Result<Self, MineError> {
        if input.dates().is_empty()
            || input.instruments().is_empty()
            || participation.members.len() != input.dates().len()
            || participation.fingerprint.is_empty()
            || participation.min_count > input.instruments().len()
            || participation.members.iter().any(|members| {
                members
                    .iter()
                    .any(|member| input.instruments().binary_search(member).is_err())
            })
            || returns.len() != input.instruments().len()
            || returns.iter().any(|column| {
                column.rows.as_slice() != input.dates()
                    || Self::return_column(column)
                        .is_none_or(|values| values.len() != input.dates().len())
            })
        {
            return Err(MineError::Internal);
        }
        let mut evaluator =
            Self::new(input, returns, market, data_version).with_cache_budget(max_cache_bytes)?;
        evaluator.participation = Some(participation);
        Ok(evaluator)
    }

    /// Admit an explicit cache without copying the immutable phase inputs.
    /// Reconfiguration drops the previous cache before allocating entry slots.
    pub fn with_cache_budget(mut self, max_cache_bytes: u64) -> Result<Self, MineError> {
        self.cache = RefCell::new(PanelCache::default());
        let panel = self.input().ok_or(MineError::Internal)?;
        let cells = panel
            .dates()
            .len()
            .checked_mul(panel.instruments().len())
            .ok_or(MineError::BudgetExceeded)?;
        self.cache = RefCell::new(PanelCache::new(max_cache_bytes, cells)?);
        self.evaluations.set(0);
        self.cache_hits.set(0);
        Ok(self)
    }

    fn input(&self) -> Option<&Panel> {
        match self.inputs.first() {
            Some(ExprInput::Panel(panel)) => Some(panel),
            _ => None,
        }
    }

    #[must_use]
    pub fn cache_stats(&self) -> PanelCacheStats {
        let cache = self.cache.borrow();
        PanelCacheStats {
            evaluated_panels: self.evaluations.get(),
            cache_hits: self.cache_hits.get(),
            entries: cache.entries.len(),
            allocated_bytes: cache.allocated_bytes,
            max_bytes: cache.max_bytes,
        }
    }

    fn return_column(slice: &ColumnSlice) -> Option<&Vec<f64>> {
        slice
            .columns
            .iter()
            .find(|(name, _)| name.0 == "return" || name.0 == "1d:return")
            .map(|(_, v)| v)
    }

    fn checked_request(&self, expr: &CheckedExpr) -> Result<PreparedEvalRequest, MineError> {
        PreparedEvalRequest::new_shared(
            FactorId::unassigned(),
            expr.clone(),
            Arc::clone(&self.inputs),
            self.market.clone(),
            None,
            self.participation.clone(),
            &self.operators,
        )
        .map_err(|_| MineError::Internal)
    }

    fn score_prepared(&self, request: &PreparedEvalRequest) -> Result<(f64, usize), MineError> {
        if self.cache.borrow().max_entries == 0 {
            // The zero-cache path keeps its original transient planes;
            // sharing inputs must not require a larger allocation cap.
            self.evaluations
                .set(self.evaluations.get().saturating_add(1));
            let Ok(value) = self.engine.evaluate_batch(request) else {
                return Ok((f64::NAN, 0));
            };
            let Ok(lagged) = alfars_expr::eval::lag_factor_panel_once(&value.panel().to_wire())
            else {
                return Ok((f64::NAN, 0));
            };
            return Ok(self.score_cells(|cell| {
                lagged
                    .missing
                    .get(cell)
                    .is_some_and(Option::is_none)
                    .then(|| lagged.values.get(cell).copied().flatten())
                    .flatten()
            }));
        }
        let Some(lagged) = self.lagged_values_prepared(request)? else {
            return Ok((f64::NAN, 0));
        };
        Ok(self.score_cells(|cell| lagged.get(cell).copied().flatten()))
    }

    fn score_cells(&self, factor_at: impl Fn(usize) -> Option<f64>) -> (f64, usize) {
        let Some(panel) = self.input() else {
            return (f64::NAN, 0);
        };
        let rows = panel.dates().len();
        let instruments = panel.instruments().len();
        if rows == 0
            || instruments == 0
            || self.returns.len() != instruments
            || self
                .returns
                .iter()
                .any(|slice| slice.rows.as_slice() != panel.dates())
        {
            return (f64::NAN, 0);
        }
        let mut sum = 0.0;
        let mut measured_dates = 0usize;
        for row in 0..rows {
            let mut factor_row = Vec::with_capacity(instruments);
            let mut return_row = Vec::with_capacity(instruments);
            for (instrument, return_slice) in self.returns.iter().enumerate().take(instruments) {
                let cell = row * instruments + instrument;
                let factor = factor_at(cell).filter(|number| number.is_finite());
                let label = Self::return_column(return_slice)
                    .and_then(|column| column.get(row))
                    .copied()
                    .filter(|number| number.is_finite());
                if let (Some(factor), Some(label)) = (factor, label) {
                    factor_row.push(factor);
                    return_row.push(label);
                }
            }
            if let Some(rank_ic) = alfars_diag::rank_ic(&factor_row, &return_row) {
                sum += rank_ic;
                measured_dates += 1;
            }
        }
        if measured_dates == 0 {
            (f64::NAN, 0)
        } else {
            (sum / measured_dates as f64, measured_dates)
        }
    }

    pub fn lagged_panel_values(
        &self,
        expression: &CheckedExpr,
    ) -> Result<Option<Arc<[Option<f64>]>>, MineError> {
        self.lagged_values_prepared(&self.checked_request(expression)?)
    }

    fn lagged_values_prepared(
        &self,
        request: &PreparedEvalRequest,
    ) -> Result<Option<Arc<[Option<f64>]>>, MineError> {
        let canonical = request.expression().canonical();
        if let Some(values) = self.cache.borrow().get(canonical) {
            self.cache_hits.set(self.cache_hits.get().saturating_add(1));
            return Ok(Some(values));
        }
        self.evaluations
            .set(self.evaluations.get().saturating_add(1));
        let Ok(value) = self.engine.evaluate_batch(request) else {
            return Ok(None);
        };
        let Ok(lagged) = alfars_expr::eval::lag_factor_panel_once(&value.panel().to_wire()) else {
            return Ok(None);
        };
        let values: Arc<[Option<f64>]> = lagged
            .values
            .into_iter()
            .zip(lagged.missing)
            .map(|(value, missing)| missing.is_none().then_some(value).flatten())
            .collect::<Vec<_>>()
            .into();
        self.cache
            .borrow_mut()
            .insert(canonical, Arc::clone(&values))?;
        Ok(Some(values))
    }
}

/// Pairwise Pearson correlation over aligned optional lagged panel values.
/// Delegates directly to clean core L2 `alfars_diag::pearson_corr_opt`.
#[must_use]
pub fn correlation(left: &[Option<f64>], right: &[Option<f64>]) -> Option<f64> {
    alfars_diag::pearson_corr_opt(left, right)
}

impl CheckedFitnessEvaluator for PanelFitnessEvaluator {
    fn fitness(&self, expr: &CheckedExpr) -> Result<f64, MineError> {
        Ok(self.score_prepared(&self.checked_request(expr)?)?.0)
    }

    fn fitness_batch(&self, exprs: &[CheckedExpr]) -> Result<Vec<f64>, MineError> {
        exprs
            .iter()
            .map(|expression| CheckedFitnessEvaluator::fitness(self, expression))
            .collect()
    }

    fn fitness_evidence(&self, expr: &CheckedExpr) -> Result<(f64, usize), MineError> {
        self.score_prepared(&self.checked_request(expr)?)
    }

    fn fitness_evidence_batch(
        &self,
        exprs: &[CheckedExpr],
    ) -> Result<Vec<(f64, usize)>, MineError> {
        exprs
            .iter()
            .map(|expression| CheckedFitnessEvaluator::fitness_evidence(self, expression))
            .collect()
    }

    fn numeric_similarity(
        &self,
        left: &CheckedExpr,
        right: &CheckedExpr,
    ) -> Result<Option<f64>, MineError> {
        let left = self.lagged_panel_values(left)?;
        let right = self.lagged_panel_values(right)?;
        Ok(match (left, right) {
            (Some(left), Some(right)) => correlation(&left, &right),
            _ => None,
        })
    }
}

#[cfg(test)]
mod lane5_tests {
    use super::*;
    use alfars_core::ids::{DatasetHandle, InstrumentId, SchemaVersion, SourceId, StorageHandle};
    use alfars_core::time::{
        CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, Date, DateRange, Frequency,
        Timestamp, TradingDate,
    };
    use alfars_data::{
        AssetClass, BarCompositionRule, BarEndpoint, BoundCalendar, CaliberDecl, CoverageDecl,
        DataContract, DatasetDescriptor, DatasetRegistry, DayPriceKind, DisclosureDecl, FieldDType,
        FieldName, FieldSpec, FrequencySource, LimitBenchmark, MissingDecl, PanelCore,
        PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule, Precision, PriceBasisDecl,
        RoundMethod, RoundingRule, SupplyStatus, TimestampSemantics, TradePhase, ZoneBasis,
    };

    fn version() -> DataVersion {
        DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "panel-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        }
    }

    fn minimal_daily_contract() -> DataContract {
        DataContract {
            fields: vec![FieldSpec {
                name: FieldName::new("close"),
                dtype: FieldDType::Price,
                unit: "CNY".to_string(),
                range: None,
            }],
            timestamp: TimestampSemantics {
                zone: ZoneBasis::ExchangeLocal,
                bar_endpoint: BarEndpoint::Close,
                precision: Precision::Micro,
            },
            missing: MissingDecl {
                three_state: true,
                max_consecutive_missing: 3,
                min_coverage: 0.9,
            },
            cross_rules: vec![],
            bar_composition: BarCompositionRule {
                default_components: vec![TradePhase::Continuous],
                allow_auction: false,
                allow_after_hours: false,
                block_isolated: true,
            },
            frequency_source: FrequencySource::Direct,
            coverage: CoverageDecl {
                start: None,
                end: None,
                gaps: vec![],
            },
            rounding: RoundingRule {
                method: RoundMethod::HalfUp,
                digits: 2,
            },
            supply: SupplyStatus::Active,
            price_basis: PriceBasisDecl {
                day_price: DayPriceKind::Close,
                limit_benchmark: LimitBenchmark::PrevClose,
            },
        }
    }

    fn panel_slice(close: Vec<f64>, ret: Vec<f64>) -> ColumnSlice {
        let n = close.len();
        ColumnSlice {
            dataset: DatasetHandle::new(1),
            window: DateRange::new(Date::from_days(1), Date::from_days(n as u32)).unwrap(),
            rows: (1..=n as u64).map(TradingDate::from_days).collect(),
            columns: vec![
                (FieldName::new("close"), close),
                (FieldName::new("return"), ret),
            ],
            missing: vec![
                (FieldName::new("close"), vec![None; n]),
                (FieldName::new("return"), vec![None; n]),
            ],
            marks: vec![],
            version: version(),
        }
    }

    /// Canonical-Panel migration of the existing hand-authored mine unit
    /// fixture. It remains an internal regression/lower-bound anchor only.
    fn regression_input_panel(close_by_instrument: Vec<Vec<f64>>) -> Panel {
        let rows = close_by_instrument[0].len();
        let instruments = (1..=close_by_instrument.len())
            .map(|id| InstrumentId::new(id as u64))
            .collect::<Vec<_>>();
        let values = (0..rows)
            .flat_map(|row| close_by_instrument.iter().map(move |values| values[row]))
            .collect::<Vec<_>>();
        let core = PanelCore::try_new(
            1,
            (1..=rows)
                .map(|day| TradingDate::from_days(day as u64))
                .collect(),
            instruments.clone(),
            values.clone(),
            vec![None; values.len()],
        )
        .expect("canonical regression PanelCore");
        let mut registry = DatasetRegistry::new();
        let mut lineages = Vec::new();
        for (offset, instrument) in instruments.iter().enumerate() {
            let dataset = registry
                .register(DatasetDescriptor {
                    name: format!("mine-regression-{}", offset + 1),
                    market: "CN".to_string(),
                    asset_class: AssetClass::Equity,
                    contract: minimal_daily_contract(),
                    caliber: CaliberDecl {
                        entries: Vec::new(),
                    },
                    disclosure: DisclosureDecl {
                        ready_by: "18:00".to_string(),
                        pit_rule: PitRule::EarliestKnowable,
                    },
                    frequency: Frequency::D1,
                    source: SourceId(1),
                    storage: StorageHandle::new(1),
                })
                .expect("registered mine fixture dataset");
            lineages.push(PanelInputLineage::new(
                *instrument,
                vec![FieldName::new("close")],
                DataVersion {
                    dataset,
                    schema: SchemaVersion { major: 1, minor: 0 },
                    fingerprint: format!("mine-regression-version-{}", offset + 1),
                    created_at: Timestamp::from_micros(1),
                    supersedes: None,
                },
            ));
        }
        let session = |hour, minute| {
            Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0)
                .expect("valid CN session instant")
        };
        let calendar = BoundCalendar::try_new(
            "mine-regression-calendar".to_string(),
            Arc::new(CalendarFacts {
                kind: CalendarKind::Trading,
                version: CalendarVersion::Official,
                market: "CN".to_string(),
                days: vec![CalendarDay {
                    date: Date::from_civil(2024, 6, 12).expect("valid fixture date"),
                    sessions: vec![
                        (session(1, 30), session(3, 30)),
                        (session(5, 0), session(7, 0)),
                    ],
                    tags: Vec::new(),
                }],
                published_at: Timestamp::from_micros(1),
            }),
        )
        .expect("canonical regression calendar");
        let version = PanelVersion::try_new(
            &registry,
            vec![FieldName::new("close")],
            lineages,
            Timestamp::from_micros(2),
            calendar.lineage().clone(),
            None,
            PanelPriceBasis::Raw,
            &core,
        )
        .expect("canonical regression PanelVersion");
        Panel::try_new(core, Vec::new(), version).expect("canonical regression Panel")
    }

    #[test]
    fn lane5_mine_panel_fitness_regression_lower_bound() {
        // Mechanical lower-bound: factor = row-wise monotonic-aligned return
        // at close, mean cross-sectional rank IC = 1.0.
        let a = panel_slice(vec![1.0, 2.0, 3.0, 4.0], vec![0.01, 0.02, 0.03, 0.04]);
        let b = panel_slice(vec![10.0, 20.0, 30.0, 40.0], vec![0.05, 0.06, 0.07, 0.08]);
        let input =
            regression_input_panel(vec![vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]]);
        let evaluator = PanelFitnessEvaluator::new(input, vec![a, b], "CN", version())
            .with_cache_budget(65_536)
            .unwrap();
        let expr =
            alfars_expr::parse_checked_expression("close", &OperatorRegistry::platform()).unwrap();
        let f = CheckedFitnessEvaluator::fitness(&evaluator, &expr).unwrap();
        assert!(
            (f - 1.0).abs() < 1e-9,
            "rank IC of close vs return must be 1.0, got {f}"
        );
        // Deserialization-equivalence determinism: same expression + same panel -> bit-identical.
        assert_eq!(
            CheckedFitnessEvaluator::fitness(&evaluator, &expr).unwrap(),
            CheckedFitnessEvaluator::fitness(&evaluator, &expr).unwrap()
        );
        let stats = evaluator.cache_stats();
        assert_eq!(stats.evaluated_panels, 1);
        assert_eq!(stats.cache_hits, 2);
        assert_eq!(stats.entries, 1);
    }
}
