//! CR-143: Data -> Risk inspection; no score import or warehouse admission.
use super::{AlfarsLab, LabError};
use alfars_core::time::{Timestamp, VisibilityCtx};
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_risk::{
    DailyStyleDeclaration, DailyStyleReport, PureStylePortfolioReport, RiskError, RiskService,
};

impl AlfarsLab {
    pub fn daily_style_exposures_many(
        &mut self,
        universe_name: &str,
        rebalance_at: &[Timestamp],
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<Vec<DailyStyleReport>, LabError> {
        if let Some(error) = &self.epoch_load_error {
            return Err(LabError::Lookahead {
                detail: format!("cannot load research epoch: {error}"),
            });
        }
        if self.prod_window.is_some() {
            return Err(LabError::Lookahead {
                detail: "daily styles require Research mode".into(),
            });
        }
        let ctx = self.research_ctx().ok_or_else(|| LabError::Lookahead {
            detail: "set an explicit Research cutoff first".into(),
        })?;
        let definitions = self.load_universes()?;
        let universe = match definitions.get(universe_name) {
            Some(u) => u,
            None => {
                if self.field_universes.contains_key(universe_name) {
                    return Err(LabError::Universe {
                        detail: format!(
                            "daily_styles requires A-share Tushare Barra fields (circ_mv, sw_l1, daily_basic) which are not defined on dynamic field universe {universe_name:?}; pass asset-agnostic styles=[...] directly to lab.opt.optimize(...)"
                        ),
                    });
                }
                return Err(LabError::Universe {
                    detail: format!("unknown universe {universe_name:?}"),
                });
            }
        };
        let history_sessions = declaration
            .history_sessions()
            .map_err(|e| LabError::Internal(e.to_string()))?;
        let data = self
            .data_env
            .as_mut()
            .ok_or_else(|| LabError::Internal("daily styles require configured Data".into()))?;
        let map_data_error = |e| match e {
            alfars_data::DataError::ResourceLimit { detail } => LabError::ResourceLimit { detail },
            other => LabError::Internal(other.to_string()),
        };
        let history = data
            .env
            .daily_style_history(
                &data.pool,
                &VisibilityCtx::Research(ctx),
                universe,
                rebalance_at,
                history_sessions,
                declaration.verified_suspensions,
                max_task_allocation_bytes,
            )
            .map_err(map_data_error)?;
        let grant = max_task_allocation_bytes
            .checked_sub(history.retained_budget())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "style history retained owners exceed cap".into(),
            })?;
        let mut reports = Vec::with_capacity(rebalance_at.len());
        let risk = RiskService::new();
        for row in 0..rebalance_at.len() {
            let input = history.observations(row, grant).map_err(map_data_error)?;
            reports.push(
                risk.daily_styles_from_observations(&input, declaration, grant)
                    .map_err(|e| LabError::Internal(e.to_string()))?,
            );
        }
        Ok(reports)
    }

    pub fn daily_style_exposures(
        &mut self,
        universe_name: &str,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleReport, LabError> {
        if self
            .load_universes()?
            .get(universe_name)
            .is_some_and(|universe| universe.base == "free_cap_top(4000)")
        {
            return self
                .daily_style_exposures_many(
                    universe_name,
                    &[rebalance_at],
                    declaration,
                    max_task_allocation_bytes,
                )?
                .pop()
                .ok_or_else(|| LabError::Internal("empty daily style result".into()));
        }
        self.with_daily_style_input(
            universe_name,
            rebalance_at,
            declaration,
            max_task_allocation_bytes,
            |input| RiskService::new().daily_styles(input, declaration, max_task_allocation_bytes),
        )
    }

    pub fn pure_style_portfolios(
        &mut self,
        universe_name: &str,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<PureStylePortfolioReport, LabError> {
        self.with_daily_style_input(
            universe_name,
            rebalance_at,
            declaration,
            max_task_allocation_bytes,
            |input| {
                RiskService::new().pure_style_portfolios(
                    input,
                    declaration,
                    max_task_allocation_bytes,
                )
            },
        )
    }

    fn with_daily_style_input<T>(
        &mut self,
        universe_name: &str,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
        compute: impl FnOnce(&alfars_data::legacy::research::DailyStyleInput) -> Result<T, RiskError>,
    ) -> Result<T, LabError> {
        if let Some(error) = &self.epoch_load_error {
            return Err(LabError::Lookahead {
                detail: format!("cannot load research epoch: {error}"),
            });
        }
        if self.prod_window.is_some() {
            return Err(LabError::Lookahead {
                detail: "daily styles require Research mode".into(),
            });
        }
        let ctx = self.research_ctx().ok_or_else(|| LabError::Lookahead {
            detail: "set an explicit Research cutoff first".into(),
        })?;
        let definitions = self.load_universes()?;
        let universe = match definitions.get(universe_name) {
            Some(u) => u,
            None => {
                if self.field_universes.contains_key(universe_name) {
                    return Err(LabError::Universe {
                        detail: format!(
                            "daily_styles requires A-share Tushare Barra fields (circ_mv, sw_l1, daily_basic) which are not defined on dynamic field universe {universe_name:?}; pass asset-agnostic styles=[...] directly to lab.opt.optimize(...)"
                        ),
                    });
                }
                return Err(LabError::Universe {
                    detail: format!("unknown universe {universe_name:?}"),
                });
            }
        };
        let history = declaration
            .history_sessions()
            .map_err(|e| LabError::Internal(e.to_string()))?;
        let data = self
            .data_env
            .as_mut()
            .ok_or_else(|| LabError::Internal("daily styles require configured Data".into()))?;
        let input = data
            .env
            .daily_style_input(
                &data.pool,
                &VisibilityCtx::Research(ctx),
                universe,
                rebalance_at,
                history,
                declaration.verified_suspensions,
                max_task_allocation_bytes,
            )
            .map_err(|e| match e {
                alfars_data::DataError::ResourceLimit { detail } => {
                    LabError::ResourceLimit { detail }
                }
                other => LabError::Internal(other.to_string()),
            })?;
        compute(&input).map_err(|e| LabError::Internal(e.to_string()))
    }
}
