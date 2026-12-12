//! `DailyReturnSnapshot` owner, `Pool::daily_simple_returns`, and neutral-snapshot tests (L1).

use alfars_core::time::{DateRange, Frequency, Timestamp, TradingDate, VisibilityCtx};

use super::types::{BenchmarkUniverseSnapshot, RETURNS_DOMAIN, finish, push_str};

use crate::{
    AdjustmentAnchor, DataError, DatasetHandle, FieldName, InstrumentId, PanelInput,
    PanelPriceBasis, PanelSpec, Permission, Pool, PoolBase, PoolContract, Sha256Hasher, Usage,
};

/// Complete row-major simple returns over the benchmark axis.
#[derive(Debug, Clone, PartialEq)]
pub struct DailyReturnSnapshot {
    security_code_history: Option<super::super::security_code_history::SecurityCodeHistorySnapshot>,
    dates: Vec<TradingDate>,
    asset_keys: Vec<u64>,
    values: Vec<f64>,
    participation: Vec<bool>,
    rebalance_at: Timestamp,
    available_count: usize,
    lookback_sessions: usize,
    minimum_observations: usize,
    dataset: DatasetHandle,
    dataset_version_fingerprint: String,
    contract_fingerprint: String,
    universe_fingerprint: String,
    cutoff: String,
    panel_fingerprint: String,
    calendar_fingerprint: String,
    fingerprint: String,
    suspension_derived: Option<Vec<bool>>,
    parent_fingerprint: Option<String>,
}

impl DailyReturnSnapshot {
    pub fn security_code_history(
        &self,
    ) -> Option<&super::super::security_code_history::SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }
    // The arguments are the complete immutable owner axes, values, temporal
    // point and statistical declaration; bundling them would create a second
    // forgeable request carrier at this private construction boundary.
    #[allow(
        clippy::too_many_arguments,
        reason = "PIT neutral snapshot owner boundary requires complete explicit lineage parameters"
    )]
    #[cfg(test)]
    pub fn from_owner_values(
        dates: Vec<TradingDate>,
        asset_keys: Vec<u64>,
        values: Vec<f64>,
        rebalance_at: Timestamp,
        available_count: usize,
        lookback_sessions: usize,
        minimum_observations: usize,
        universe_fingerprint: &str,
    ) -> Result<Self, DataError> {
        Self::from_owner_values_with_lineage(
            dates,
            asset_keys,
            values,
            rebalance_at,
            available_count,
            lookback_sessions,
            minimum_observations,
            universe_fingerprint,
            DatasetHandle::new(1),
            "owner-test-dataset-version",
            universe_fingerprint,
            "owner-test-cutoff",
            "owner-test-projection",
            "owner-test-calendar",
            None,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "PIT neutral snapshot owner boundary requires complete explicit lineage parameters"
    )]
    pub(crate) fn from_owner_values_with_lineage(
        dates: Vec<TradingDate>,
        asset_keys: Vec<u64>,
        values: Vec<f64>,
        rebalance_at: Timestamp,
        available_count: usize,
        lookback_sessions: usize,
        minimum_observations: usize,
        universe_fingerprint: &str,
        dataset: DatasetHandle,
        dataset_version_fingerprint: &str,
        contract_fingerprint: &str,
        cutoff: &str,
        panel_fingerprint: &str,
        calendar_fingerprint: &str,
        security_code_history: Option<
            super::super::security_code_history::SecurityCodeHistorySnapshot,
        >,
    ) -> Result<Self, DataError> {
        super::super::security_code_history::validate_context_axis(
            security_code_history.as_ref(),
            &asset_keys,
        )?;
        if security_code_history
            .as_ref()
            .is_some_and(|context| context.run_cutoff_micros().to_string() != cutoff)
        {
            return Err(DataError::Contract {
                detail: "return and code-history cutoffs differ".into(),
            });
        }
        let cells =
            dates
                .len()
                .checked_mul(asset_keys.len())
                .ok_or_else(|| DataError::ResourceLimit {
                    detail: "daily return owner shape overflow".into(),
                })?;
        if dates.len() < minimum_observations
            || dates.len() > lookback_sessions
            || asset_keys.is_empty()
            || values.len() != cells
            || values.iter().any(|value| !value.is_finite())
            || !dates.windows(2).all(|pair| pair[0] < pair[1])
            || !asset_keys.windows(2).all(|pair| pair[0] < pair[1])
            || universe_fingerprint.is_empty()
            || dataset.0 == 0
            || dataset_version_fingerprint.is_empty()
            || contract_fingerprint.is_empty()
            || cutoff.is_empty()
            || panel_fingerprint.is_empty()
            || calendar_fingerprint.is_empty()
        {
            return Err(DataError::Internal {
                reason: "daily return owner axes/values/declaration are invalid".into(),
            });
        }
        let mut hash = Sha256Hasher::new();
        hash.update(RETURNS_DOMAIN);
        hash.update(rebalance_at.micros().to_be_bytes());
        hash.update((available_count as u64).to_be_bytes());
        hash.update((lookback_sessions as u64).to_be_bytes());
        hash.update((minimum_observations as u64).to_be_bytes());
        push_str(&mut hash, universe_fingerprint);
        hash.update(dataset.0.to_be_bytes());
        push_str(&mut hash, dataset_version_fingerprint);
        push_str(&mut hash, contract_fingerprint);
        push_str(&mut hash, cutoff);
        push_str(&mut hash, panel_fingerprint);
        push_str(&mut hash, calendar_fingerprint);
        for date in &dates {
            hash.update(date.days().to_be_bytes());
        }
        for asset in &asset_keys {
            hash.update(asset.to_be_bytes());
        }
        for value in &values {
            hash.update(value.to_bits().to_be_bytes());
        }
        let participation = vec![true; values.len()];
        for active in &participation {
            hash.update([u8::from(*active)]);
        }
        super::super::security_code_history::hash_context(
            &mut hash,
            "return-code-history.v1",
            security_code_history.as_ref(),
        )?;
        Ok(Self {
            security_code_history,
            dates,
            asset_keys,
            values,
            participation,
            rebalance_at,
            available_count,
            lookback_sessions,
            minimum_observations,
            dataset,
            dataset_version_fingerprint: dataset_version_fingerprint.to_string(),
            contract_fingerprint: contract_fingerprint.to_string(),
            universe_fingerprint: universe_fingerprint.to_string(),
            cutoff: cutoff.to_string(),
            panel_fingerprint: panel_fingerprint.to_string(),
            calendar_fingerprint: calendar_fingerprint.to_string(),
            fingerprint: finish(hash),
            suspension_derived: None,
            parent_fingerprint: None,
        })
    }

    pub fn dates(&self) -> &[TradingDate] {
        &self.dates
    }

    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn participation(&self) -> &[bool] {
        &self.participation
    }

    pub fn rebalance_at(&self) -> Timestamp {
        self.rebalance_at
    }

    pub fn available_count(&self) -> usize {
        self.available_count
    }

    pub fn lookback_sessions(&self) -> usize {
        self.lookback_sessions
    }

    pub fn minimum_observations(&self) -> usize {
        self.minimum_observations
    }

    pub fn dataset(&self) -> DatasetHandle {
        self.dataset
    }

    pub fn dataset_version_fingerprint(&self) -> &str {
        &self.dataset_version_fingerprint
    }

    pub fn contract_fingerprint(&self) -> &str {
        &self.contract_fingerprint
    }

    pub fn universe_fingerprint(&self) -> &str {
        &self.universe_fingerprint
    }

    pub fn cutoff(&self) -> &str {
        &self.cutoff
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn panel_fingerprint(&self) -> &str {
        &self.panel_fingerprint
    }

    pub fn calendar_fingerprint(&self) -> &str {
        &self.calendar_fingerprint
    }

    pub fn suspension_derived(&self) -> Option<&[bool]> {
        self.suspension_derived.as_deref()
    }

    pub fn parent_fingerprint(&self) -> Option<&str> {
        self.parent_fingerprint.as_deref()
    }

    pub fn logical_owner_bytes(&self) -> Result<usize, DataError> {
        let scalar = 8usize * 8;
        [
            self.dates
                .len()
                .checked_mul(std::mem::size_of::<TradingDate>()),
            self.asset_keys
                .len()
                .checked_mul(std::mem::size_of::<u64>()),
            self.values.len().checked_mul(std::mem::size_of::<f64>()),
            Some(self.participation.len()),
            Some(self.dataset_version_fingerprint.len()),
            Some(self.contract_fingerprint.len()),
            Some(self.universe_fingerprint.len()),
            Some(self.cutoff.len()),
            Some(self.panel_fingerprint.len()),
            Some(self.calendar_fingerprint.len()),
            Some(self.fingerprint.len()),
            Some(self.suspension_derived.as_ref().map_or(0, Vec::len)),
            Some(self.parent_fingerprint.as_ref().map_or(0, String::len)),
            Some(super::super::security_code_history::snapshot_bytes(
                self.security_code_history(),
            )),
            Some(scalar),
        ]
        .into_iter()
        .try_fold(0usize, |total, bytes| {
            total
                .checked_add(bytes.ok_or_else(|| DataError::ResourceLimit {
                    detail: "daily return logical owner size overflow".into(),
                })?)
                .ok_or_else(|| DataError::ResourceLimit {
                    detail: "daily return logical owner size overflow".into(),
                })
        })
    }

    pub fn validate_owner(&self) -> Result<(), DataError> {
        if self.values.len() != self.dates.len().saturating_mul(self.asset_keys.len())
            || self.participation.len() != self.values.len()
            || self.participation.iter().any(|active| !*active)
            || self.dates.len() < self.minimum_observations
            || self.dates.len() > self.lookback_sessions
            || self.dataset.0 == 0
            || [
                self.dataset_version_fingerprint.as_str(),
                self.contract_fingerprint.as_str(),
                self.universe_fingerprint.as_str(),
                self.cutoff.as_str(),
                self.panel_fingerprint.as_str(),
                self.calendar_fingerprint.as_str(),
            ]
            .into_iter()
            .any(str::is_empty)
        {
            return Err(DataError::Internal {
                reason: "daily return owner is incomplete".into(),
            });
        }
        let mut hash = Sha256Hasher::new();
        hash.update(RETURNS_DOMAIN);
        hash.update(self.rebalance_at.micros().to_be_bytes());
        hash.update((self.available_count as u64).to_be_bytes());
        hash.update((self.lookback_sessions as u64).to_be_bytes());
        hash.update((self.minimum_observations as u64).to_be_bytes());
        push_str(&mut hash, &self.universe_fingerprint);
        hash.update(self.dataset.0.to_be_bytes());
        push_str(&mut hash, &self.dataset_version_fingerprint);
        push_str(&mut hash, &self.contract_fingerprint);
        push_str(&mut hash, &self.cutoff);
        push_str(&mut hash, &self.panel_fingerprint);
        push_str(&mut hash, &self.calendar_fingerprint);
        for date in &self.dates {
            hash.update(date.days().to_be_bytes());
        }
        for asset in &self.asset_keys {
            hash.update(asset.to_be_bytes());
        }
        for value in &self.values {
            hash.update(value.to_bits().to_be_bytes());
        }
        for active in &self.participation {
            hash.update([u8::from(*active)]);
        }
        super::super::security_code_history::validate_context_axis(
            self.security_code_history(),
            &self.asset_keys,
        )?;
        if self
            .security_code_history()
            .is_some_and(|context| context.run_cutoff_micros().to_string() != self.cutoff)
        {
            return Err(DataError::Contract {
                detail: "return and code-history cutoffs differ".into(),
            });
        }
        super::super::security_code_history::hash_context(
            &mut hash,
            "return-code-history.v1",
            self.security_code_history(),
        )?;
        if let Some(flags) = &self.suspension_derived {
            if flags.len() != self.values.len()
                || self
                    .parent_fingerprint
                    .as_ref()
                    .is_none_or(String::is_empty)
            {
                return Err(DataError::Internal {
                    reason: "invalid qualified return owner".into(),
                });
            }
            hash = self.qualified_hash(finish(hash), flags);
        } else if self.parent_fingerprint.is_some() {
            return Err(DataError::Internal {
                reason: "return parent lacks derivation mask".into(),
            });
        }
        if finish(hash) != self.fingerprint {
            return Err(DataError::Internal {
                reason: "daily return owner fingerprint differs from its payload".into(),
            });
        }
        Ok(())
    }

    fn qualified_hash(&self, base: String, flags: &[bool]) -> Sha256Hasher {
        let mut hash = Sha256Hasher::new();
        hash.update(b"alfars.style-qualified-returns.v1\0");
        push_str(&mut hash, &base);
        push_str(&mut hash, self.parent_fingerprint.as_deref().unwrap_or(""));
        for flag in flags {
            hash.update([u8::from(*flag)]);
        }
        hash
    }
}

impl DailyReturnSnapshot {
    pub(crate) fn with_style_suspension_lineage(
        &mut self,
        parent_fingerprint: &str,
        flags: Vec<bool>,
    ) -> Result<(), DataError> {
        self.parent_fingerprint = Some(parent_fingerprint.to_string());
        self.fingerprint = finish(self.qualified_hash(self.fingerprint.clone(), &flags));
        self.suspension_derived = Some(flags);
        self.validate_owner()
    }
}

impl alfars_contracts::market::data_views::DailyReturnView for DailyReturnSnapshot {
    fn rebalance_at(&self) -> Timestamp {
        self.rebalance_at()
    }

    fn asset_keys(&self) -> &[u64] {
        self.asset_keys()
    }

    fn dates(&self) -> &[TradingDate] {
        self.dates()
    }

    fn values(&self) -> &[f64] {
        self.values()
    }

    fn lookback_sessions(&self) -> usize {
        self.lookback_sessions()
    }

    fn minimum_observations(&self) -> usize {
        self.minimum_observations()
    }

    fn fingerprint(&self) -> &str {
        self.fingerprint()
    }

    fn parent_fingerprint(&self) -> Option<&str> {
        self.parent_fingerprint()
    }

    fn validate_owner(&self) -> Result<(), alfars_contracts::market::data_views::DataViewError> {
        self.validate_owner()
            .map_err(|e| alfars_contracts::market::data_views::DataViewError::new(e.to_string()))
    }

    fn logical_owner_bytes(
        &self,
    ) -> Result<usize, alfars_contracts::market::data_views::DataViewError> {
        self.logical_owner_bytes()
            .map_err(|e| alfars_contracts::market::data_views::DataViewError::new(e.to_string()))
    }
}

impl Pool {
    pub fn daily_simple_returns(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        universe: &BenchmarkUniverseSnapshot,
        rebalance_at: Timestamp,
        lookback_sessions: usize,
        minimum_observations: usize,
    ) -> Result<DailyReturnSnapshot, DataError> {
        self.daily_simple_returns_for_axis(
            ctx,
            dataset,
            universe.benchmark.asset_keys(),
            universe.fingerprint(),
            rebalance_at,
            lookback_sessions,
            minimum_observations,
        )
    }

    // Private Data-owner seam: the explicit axis/fingerprint pair is used by
    // real-data parity anchors as well as the combined benchmark owner path.
    #[allow(
        clippy::too_many_arguments,
        reason = "PIT daily simple returns snapshot takes explicit visibility, dataset, axis, fingerprint, rebalance time, and lookback bounds"
    )]
    pub fn daily_simple_returns_for_axis(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        axis: &[u64],
        universe_fingerprint: &str,
        rebalance_at: Timestamp,
        lookback_sessions: usize,
        minimum_observations: usize,
    ) -> Result<DailyReturnSnapshot, DataError> {
        if !matches!(ctx, VisibilityCtx::Research(_)) {
            return Err(DataError::VisibilityBreach {
                reason: "neutral daily-return ownership is research-lane only".into(),
            });
        }
        ctx.check_query_point(rebalance_at)
            .map_err(|error| DataError::VisibilityBreach {
                reason: format!("daily_simple_returns.rebalance_at: {error}"),
            })?;
        if minimum_observations < 2 || lookback_sessions < minimum_observations {
            return Err(DataError::Internal {
                reason: "lookback_sessions >= minimum_observations >= 2 required".into(),
            });
        }
        if axis.is_empty() || !axis.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(DataError::Internal {
                reason: "daily return owner requires a sorted, unique asset axis".into(),
            });
        }
        let rebalance_td = super::super::universe::types::shanghai_trading_date(rebalance_at)
            .map_err(|error| DataError::Internal {
                reason: format!("rebalance Asia/Shanghai date is invalid: {error}"),
            })?;
        let rebalance_day = alfars_core::time::Date::try_from(rebalance_td).map_err(|error| {
            DataError::Internal {
                reason: format!("rebalance Asia/Shanghai date out of range: {error}"),
            }
        })?;
        let calendar = self
            .bound_panel_calendar()
            .ok_or_else(|| DataError::Internal {
                reason: "daily return owner requires the Data-bound SSE calendar".into(),
            })?;
        let earliest = self
            .column_rows(dataset)?
            .into_iter()
            .filter(|(_, instrument, _, _)| axis.binary_search(&instrument.as_u64()).is_ok())
            .map(|(date, _, _, _)| date)
            .min()
            .ok_or_else(|| DataError::PriceUnavailable {
                reason: "daily return dataset has no row on the benchmark axis".into(),
            })?;
        let last_day = rebalance_day
            .add_days(-1)
            .ok_or_else(|| DataError::Internal {
                reason: "rebalance date has no predecessor day".into(),
            })?;
        let all_sessions =
            calendar
                .semantics()
                .trading_days_in(DateRange::new(earliest, last_day).ok_or_else(|| {
                    DataError::Internal {
                        reason: "daily return calendar range is empty".into(),
                    }
                })?);
        let close_field = FieldName::new("close");
        let adjustment_field = FieldName::new("adj_factor");
        let mut row_complete = std::collections::BTreeMap::new();
        for (date, instrument, fields, missing) in self.column_rows(dataset)? {
            let asset = instrument.as_u64();
            if date > last_day || axis.binary_search(&asset).is_err() {
                continue;
            }
            let close = fields
                .iter()
                .find_map(|(field, value)| (field == &close_field).then_some(*value));
            let adjustment = fields
                .iter()
                .find_map(|(field, value)| (field == &adjustment_field).then_some(*value));
            let valid = close.is_some_and(|value| value.is_finite() && value > 0.0)
                && adjustment.is_some_and(|value| value.is_finite() && value > 0.0)
                && !missing
                    .iter()
                    .any(|(field, _)| field == &close_field || field == &adjustment_field);
            row_complete
                .entry((date, asset))
                .and_modify(|existing| *existing &= valid)
                .or_insert(valid);
        }
        let complete_price_rows = all_sessions
            .iter()
            .rev()
            .take_while(|date| {
                alfars_core::time::Date::try_from(**date).is_ok_and(|civil| {
                    axis.iter()
                        .all(|asset| row_complete.get(&(civil, *asset)).copied().unwrap_or(false))
                })
            })
            .count();
        let available_count = complete_price_rows.saturating_sub(1);
        let selected_returns = available_count.min(lookback_sessions);
        if selected_returns < minimum_observations {
            return Err(DataError::PriceUnavailable {
                reason: format!(
                    "only {selected_returns} complete return rows, minimum is {minimum_observations}"
                ),
            });
        }
        let selected_prices = &all_sessions[all_sessions.len() - selected_returns - 1..];
        let symbol_ids = self.bound_symbol_ids()?;
        let fields = vec![FieldName::new("close"), FieldName::new("adj_factor")];
        let inputs = axis
            .iter()
            .copied()
            .map(|asset| PanelInput::new(*dataset, InstrumentId::new(asset), fields.clone()))
            .collect();
        let contract = PoolContract {
            base: PoolBase::Explicit(axis.iter().copied().map(InstrumentId::new).collect()),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: Some(universe_fingerprint.to_string()),
        };
        let contract_fingerprint = crate::feed::pool::pool_contract_fingerprint(&contract)?;
        let first_price_day =
            alfars_core::time::Date::try_from(selected_prices[0]).map_err(|error| {
                DataError::Internal {
                    reason: format!("daily return Panel start date out of range: {error}"),
                }
            })?;
        let last_price_day = alfars_core::time::Date::try_from(
            selected_prices[selected_prices.len() - 1],
        )
        .map_err(|error| DataError::Internal {
            reason: format!("daily return Panel end date out of range: {error}"),
        })?;
        let spec = PanelSpec::try_new(
            self.panel_registry(),
            &symbol_ids,
            "CN".into(),
            inputs,
            vec![FieldName::new("close")],
            DateRange::new(first_price_day, last_price_day).ok_or_else(|| DataError::Internal {
                reason: "daily return Panel range is empty".into(),
            })?,
            rebalance_at,
            Frequency::D1,
            Some(contract),
            Usage::Research,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            },
        )?;
        let panel = self.panel(ctx, &calendar, &spec)?;
        let mut dataset_versions = panel
            .version()
            .inputs()
            .iter()
            .map(|input| (input.version.dataset, input.version.fingerprint.as_str()));
        let (owner_dataset, dataset_version_fingerprint) =
            dataset_versions.next().ok_or_else(|| DataError::Internal {
                reason: "daily return Panel has no dataset lineage".into(),
            })?;
        if owner_dataset != *dataset
            || dataset_version_fingerprint.is_empty()
            || dataset_versions.any(|version| {
                version.0 != owner_dataset || version.1 != dataset_version_fingerprint
            })
        {
            return Err(DataError::Internal {
                reason: "daily return Panel has mixed or foreign dataset versions".into(),
            });
        }
        let cutoff = super::super::universe::types::visibility_cutoff(ctx).map_err(|error| {
            DataError::VisibilityBreach {
                reason: format!("daily return cutoff identity failed: {error}"),
            }
        })?;
        if panel.dates() != selected_prices {
            return Err(DataError::PriceUnavailable {
                reason: "daily return Panel calendar does not equal the selected SSE sessions"
                    .into(),
            });
        }
        let expected_instruments: Vec<_> = axis.iter().copied().map(InstrumentId::new).collect();
        if panel.instruments() != expected_instruments {
            return Err(DataError::PriceUnavailable {
                reason: "daily return Panel axis differs from the benchmark owner".into(),
            });
        }
        let closes = panel.field_values(&close_field)?;
        let missing = panel.field_missing(&close_field)?;
        if closes
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || missing.iter().any(Option::is_some)
        {
            return Err(DataError::PriceUnavailable {
                reason: "canonical adjusted-close Panel has a missing/nonfinite cell".into(),
            });
        }
        let mut dates = Vec::with_capacity(selected_returns);
        let mut values = Vec::with_capacity(selected_returns.saturating_mul(axis.len()));
        for date_index in 1..selected_prices.len() {
            dates.push(selected_prices[date_index]);
            for asset in 0..axis.len() {
                let previous = closes[(date_index - 1) * axis.len() + asset];
                let current = closes[date_index * axis.len() + asset];
                let value = current / previous - 1.0;
                if !value.is_finite() {
                    return Err(DataError::PriceUnavailable {
                        reason: "nonfinite simple return".into(),
                    });
                }
                values.push(value);
            }
        }
        DailyReturnSnapshot::from_owner_values_with_lineage(
            dates,
            axis.to_vec(),
            values,
            rebalance_at,
            available_count,
            lookback_sessions,
            minimum_observations,
            universe_fingerprint,
            *dataset,
            dataset_version_fingerprint,
            &contract_fingerprint,
            &cutoff,
            panel.version().fingerprint(),
            panel.version().calendar().content_fingerprint(),
            None,
        )
        .and_then(|owner| {
            owner.validate_owner()?;
            Ok(owner)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Write as _;
    use std::process::{Command, Stdio};
    use std::sync::Arc;

    use super::super::super::universe::types::UniverseDefinition;
    use crate::{Archive, DatasetRegistry, Master, Store};
    use alfars_core::time::{ProdCtx, PseudoProdCtx, ResearchCtx, ResearchCutoff, VisibilityCtx};

    use super::*;

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn opt_shenwan_l2_membership_and_benchmark_real_data() {
        let root = crate::testkit::require_tushare_root(
            "opt_shenwan_l2_membership_and_benchmark_real_data",
        )
        .unwrap();
        let lake = super::super::super::universe::types::UniverseLake::from_root(root);
        let definition = UniverseDefinition {
            name: "b19-hs300".into(),
            base_alias: "hs300".into(),
            base: "000300.SH".into(),
            excludes: Vec::new(),
            axis_fingerprint: String::new(),
            ingredients: BTreeMap::new(),
        };
        let selection = lake.resolve_selection(&definition).expect("Data selection");
        let store = Store::new();
        let archive = Arc::new(Archive::new(&store));
        let registry = DatasetRegistry::new();
        let master = Master::new(&archive, &registry);
        let pool = Pool::new(archive, &master, &registry);
        let at = Timestamp::from_civil_utc(2026, 7, 31, 7, 0, 0, 0)
            .expect("2026-07-31 15:00 Asia/Shanghai");
        let research = VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::at(
                Timestamp::from_civil_utc(2026, 8, 26, 0, 0, 0, 0).expect("review cutoff"),
            ),
            0,
        ));
        let owner = lake
            .benchmark_universe(&pool, &research, &selection, at)
            .expect("real PIT benchmark owner");
        assert_eq!(owner.pool_snapshot().members.len(), 300);
        assert_eq!(owner.industries().industries().len(), 300);
        assert!((owner.benchmark().raw_sum() - 100.002).abs() < 1e-9);
        assert_eq!(owner.benchmark().unit_weights().iter().sum::<f64>(), 1.0);
        let request = serde_json::json!({
            "raw": owner.benchmark().raw_percent_weights(),
        });
        let script = r#"
import json, sys
from decimal import Decimal, getcontext
getcontext().prec = 50
p = json.load(sys.stdin)
raw = [Decimal(str(x)) for x in p["raw"]]
s = sum(raw)
unit = [x / s for x in raw[:-1]]
unit.append(Decimal(1) - sum(unit))
json.dump({
    "sum": str(s),
    "raw_residual": str(s - Decimal(100)),
    "unit": [str(x) for x in unit],
    "unit_residual": str(sum(unit) - Decimal(1)),
}, sys.stdout)
"#;
        let mut child =
            Command::new(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".venv/bin/python"))
                .args(["-c", script])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("Python Decimal benchmark oracle");
        child
            .stdin
            .take()
            .expect("Decimal stdin")
            .write_all(request.to_string().as_bytes())
            .expect("Decimal request");
        let output = child.wait_with_output().expect("Decimal oracle exit");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let oracle: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("Decimal response");
        let decimal_sum: f64 = oracle["sum"].as_str().unwrap().parse().unwrap();
        let decimal_raw_residual: f64 = oracle["raw_residual"].as_str().unwrap().parse().unwrap();
        let decimal_unit_residual: f64 = oracle["unit_residual"].as_str().unwrap().parse().unwrap();
        assert!((decimal_sum - owner.benchmark().raw_sum()).abs() < 1e-12);
        assert!((decimal_raw_residual - (owner.benchmark().raw_sum() - 100.0)).abs() < 1e-12);
        assert_eq!(decimal_unit_residual, 0.0);
        let decimal_units = oracle["unit"].as_array().unwrap();
        assert_eq!(decimal_units.len(), owner.benchmark().unit_weights().len());
        for (expected, actual) in decimal_units.iter().zip(owner.benchmark().unit_weights()) {
            let expected: f64 = expected.as_str().unwrap().parse().unwrap();
            assert!((expected - actual).abs() <= 1e-15);
        }
        assert!(
            owner
                .industries()
                .industries()
                .iter()
                .all(|value| !value.is_empty())
        );
        assert!(
            lake.benchmark_universe(&pool, &VisibilityCtx::Prod(ProdCtx), &selection, at)
                .is_err()
        );
        assert!(
            lake.benchmark_universe(
                &pool,
                &VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(at)),
                &selection,
                at,
            )
            .is_err()
        );
        let excluded = lake
            .resolve_selection(&UniverseDefinition {
                name: "b19-hs300-excluded".into(),
                base_alias: "hs300".into(),
                base: "000300.SH".into(),
                excludes: vec!["suspended".into()],
                axis_fingerprint: String::new(),
                ingredients: BTreeMap::new(),
            })
            .expect("well-formed excluded selection");
        assert!(
            lake.benchmark_universe(&pool, &research, &excluded, at)
                .is_err()
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn risk_daily_return_snapshot_owner_real_data() {
        let (owner, independently_computed) =
            crate::testkit::tushare_daily_two_symbols_returns_with_expected(
                "risk_daily_return_snapshot_owner_real_data",
            )
            .unwrap();
        assert_eq!(owner.asset_keys().len(), 2);
        assert_eq!(owner.dates().len(), 100);
        assert_eq!(owner.values().len(), 200);
        assert_eq!(owner.values().len(), independently_computed.len());
        for (actual, expected) in owner.values().iter().zip(&independently_computed) {
            assert!(
                (actual - expected).abs() <= 1e-14,
                "adjusted-close simple return {actual} differs from direct real-data recomputation {expected}"
            );
        }
        assert!(owner.values().iter().all(|value| value.is_finite()));
        assert!(owner.participation().iter().all(|active| *active));
        assert!(owner.dates().windows(2).all(|pair| pair[0] < pair[1]));
        assert!(owner.available_count() >= owner.dates().len());
        assert_eq!(owner.lookback_sessions(), 100);
        assert_eq!(owner.minimum_observations(), 20);
        assert!(owner.dataset().0 > 0);
        for lineage in [
            owner.dataset_version_fingerprint(),
            owner.contract_fingerprint(),
            owner.universe_fingerprint(),
            owner.cutoff(),
            owner.panel_fingerprint(),
            owner.calendar_fingerprint(),
        ] {
            assert!(!lineage.is_empty());
        }
        owner
            .validate_owner()
            .expect("complete return owner identity");

        let mut missing_cell = owner.clone();
        missing_cell.participation[0] = false;
        assert!(
            missing_cell.validate_owner().is_err(),
            "a missing active return cell must not survive owner validation"
        );
    }
}
