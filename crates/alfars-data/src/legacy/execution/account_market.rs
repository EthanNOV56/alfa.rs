//! Data-owned immutable inputs for the T3 serialized account backtest.
//!
//! These carriers deliberately contain source values and lineage only.  They
//! do not contain execution policy or account state; Executor consumes them
//! after Lab has resolved the registered dataset and rule catalog.

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
#[cfg(not(windows))]
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use alfars_core::time::{Frequency, ResearchCutoff, TradingDate, VisibilityCtx};
use chrono::{Datelike, NaiveDateTime, TimeZone, Utc};

use crate::legacy::research::{
    SourceRevision, SourceVersion, StableCalendarVersion, StablePanelInputVersion,
    StablePanelVersion, StablePriceBasis,
};
use crate::{AssembledDataEnv, DataError, InstrumentId};

const MARKET_CODEC: &str = "alfars-account-market-v2";
const RULE_CODEC: &str = "alfars-account-rules-v1";

fn owner_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

fn exact_research_cutoff(ctx: &VisibilityCtx) -> Result<u64, DataError> {
    match ctx {
        VisibilityCtx::Research(research) => match research.cutoff() {
            ResearchCutoff::Instant(cutoff) if cutoff.micros() > 0 => Ok(cutoff.micros()),
            _ => Err(owner_error(
                "account Data requires the request's exact instant Research cutoff",
            )),
        },
        _ => Err(owner_error(
            "account Data is research-lane only and rejects non-Research visibility",
        )),
    }
}

fn checked_data_mul(left: usize, right: usize, label: &str) -> Result<usize, DataError> {
    left.checked_mul(right)
        .ok_or_else(|| owner_error(format!("account {label} size overflow")))
}

fn checked_data_add(left: usize, right: usize, label: &str) -> Result<usize, DataError> {
    left.checked_add(right)
        .ok_or_else(|| owner_error(format!("account {label} size overflow")))
}

fn reserved_data_vec<T>(capacity: usize, label: &str) -> Result<Vec<T>, DataError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| DataError::ResourceLimit {
            detail: format!("account {label} allocation failed for {capacity} elements"),
        })?;
    Ok(values)
}

fn cloned_data_slice<T: Clone>(values: &[T], label: &str) -> Result<Vec<T>, DataError> {
    let mut output = reserved_data_vec(values.len(), label)?;
    output.extend_from_slice(values);
    Ok(output)
}

struct OwnerLength(usize);

impl Write for OwnerLength {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("account owner length overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct OwnerDigest<'a>(&'a mut Sha256);

impl Write for OwnerDigest<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) fn hash_owner<T: serde::Serialize>(
    domain: &str,
    value: &T,
) -> Result<String, DataError> {
    let mut length = OwnerLength(0);
    serde_json::to_writer(&mut length, value)
        .map_err(|error| owner_error(format!("account owner sizing failed: {error}")))?;
    let mut hash = Sha256::new();
    hash.update(domain.as_bytes());
    hash.update([0]);
    hash.update(
        u64::try_from(length.0)
            .map_err(|_| owner_error("account owner length exceeds u64"))?
            .to_be_bytes(),
    );
    serde_json::to_writer(OwnerDigest(&mut hash), value)
        .map_err(|error| owner_error(format!("account owner encoding failed: {error}")))?;
    Ok(format!("{:x}", hash.finalize()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TradableState {
    Normal,
    Suspended,
    LimitUp,
    LimitDown,
    OutsideParticipation,
    Delisted,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioMarketBoundaryCell {
    pub previous_adjustment_factor: Option<f64>,
    pub current_adjustment_factor: Option<f64>,
    pub tradable_state: TradableState,
}

impl PortfolioMarketBoundaryCell {
    pub fn has_corporate_action_lineage_change(self) -> bool {
        matches!(
            (
                self.previous_adjustment_factor,
                self.current_adjustment_factor,
            ),
            (Some(previous), Some(current)) if previous.to_bits() != current.to_bits()
        )
    }

    pub fn has_unknown_lineage(self) -> bool {
        self.previous_adjustment_factor.is_none() || self.current_adjustment_factor.is_none()
    }

    pub fn is_terminal(self) -> bool {
        self.tradable_state == TradableState::Delisted
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountMarketSnapshot {
    pub source_name: String,
    pub market_dataset: String,
    pub source_configuration_fingerprint: String,
    pub source_product_fingerprints: Vec<(String, String)>,
    pub research_cutoff_micros: u64,
    pub calendar_fingerprint: String,
    pub predecessor_date: TradingDate,
    pub predecessor_close: Vec<Option<f64>>,
    pub predecessor_adjustment_factor: Vec<Option<f64>>,
    pub warmup_dates: Vec<TradingDate>,
    pub warmup_close: Vec<Option<f64>>,
    pub warmup_previous_close: Vec<Option<f64>>,
    pub warmup_adjustment_factor: Vec<Option<f64>>,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub close: Vec<Option<f64>>,
    pub previous_close: Vec<Option<f64>>,
    pub vwap: Vec<Option<f64>>,
    pub raw_amount_cny: Vec<Option<f64>>,
    pub raw_volume_shares: Vec<Option<f64>>,
    pub adjustment_factor: Vec<Option<f64>>,
    pub tradable_state: Vec<TradableState>,
    pub panel_versions: Vec<StablePanelVersion>,
    pub state_fingerprint: String,
    pub deterministic_fingerprint: String,
}

#[derive(serde::Serialize)]
struct UnsignedAccountMarketSnapshot<'a> {
    source_name: &'a str,
    market_dataset: &'a str,
    source_configuration_fingerprint: &'a str,
    source_product_fingerprints: &'a [(String, String)],
    research_cutoff_micros: u64,
    calendar_fingerprint: &'a str,
    predecessor_date: TradingDate,
    predecessor_close: &'a [Option<f64>],
    predecessor_adjustment_factor: &'a [Option<f64>],
    warmup_dates: &'a [TradingDate],
    warmup_close: &'a [Option<f64>],
    warmup_previous_close: &'a [Option<f64>],
    warmup_adjustment_factor: &'a [Option<f64>],
    dates: &'a [TradingDate],
    instruments: &'a [InstrumentId],
    close: &'a [Option<f64>],
    previous_close: &'a [Option<f64>],
    vwap: &'a [Option<f64>],
    raw_amount_cny: &'a [Option<f64>],
    raw_volume_shares: &'a [Option<f64>],
    adjustment_factor: &'a [Option<f64>],
    tradable_state: &'a [TradableState],
    panel_versions: &'a [StablePanelVersion],
    state_fingerprint: &'a str,
    deterministic_fingerprint: &'static str,
}

#[derive(Debug)]
pub struct AccountMarketAxes {
    pub dates: Vec<TradingDate>,
    pub warmup_dates: Vec<TradingDate>,
    pub predecessor_date: TradingDate,
}

fn validate_pre_close_transition(
    previous_close: Option<f64>,
    selected_predecessor_close: Option<f64>,
    predecessor_factor: Option<f64>,
    current_factor: Option<f64>,
    location: &str,
) -> Result<(), DataError> {
    let mismatch = matches!(
        (previous_close, selected_predecessor_close),
        (Some(previous), Some(predecessor)) if previous.to_bits() != predecessor.to_bits()
    );
    if !mismatch {
        return Ok(());
    }
    let observed_lineage_change = matches!(
        (predecessor_factor, current_factor),
        (Some(previous), Some(current)) if previous.to_bits() != current.to_bits()
    );
    if !observed_lineage_change {
        return Err(owner_error(format!(
            "account previous_close mismatch lacks an observed adjustment-lineage change at {location}"
        )));
    }
    Ok(())
}

impl AccountMarketSnapshot {
    pub fn codec() -> &'static str {
        MARKET_CODEC
    }

    pub fn fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn computed_state_fingerprint(&self) -> Result<String, DataError> {
        hash_owner("alfars-account-state-v1", &self.tradable_state)
    }

    pub fn portfolio_market_boundary_cells(
        &self,
    ) -> Result<Vec<PortfolioMarketBoundaryCell>, DataError> {
        self.validate_owner()?;
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| owner_error("Portfolio market boundary M*N overflow"))?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(cells)
            .map_err(|_| DataError::ResourceLimit {
                detail: "unable to reserve Portfolio market boundary cells".into(),
            })?;
        let assets = self.instruments.len();
        for date_ordinal in 0..self.dates.len() {
            for asset_ordinal in 0..assets {
                let cell = date_ordinal * assets + asset_ordinal;
                let previous_adjustment_factor = if date_ordinal == 0 {
                    if self.warmup_dates.is_empty() {
                        self.predecessor_adjustment_factor[asset_ordinal]
                    } else {
                        self.warmup_adjustment_factor
                            [(self.warmup_dates.len() - 1) * assets + asset_ordinal]
                    }
                } else {
                    self.adjustment_factor[(date_ordinal - 1) * assets + asset_ordinal]
                };
                output.push(PortfolioMarketBoundaryCell {
                    previous_adjustment_factor,
                    current_adjustment_factor: self.adjustment_factor[cell],
                    tradable_state: self.tradable_state[cell],
                });
            }
        }
        Ok(output)
    }

    pub fn validate_owner(&self) -> Result<(), DataError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| owner_error("account market D*N overflow"))?;
        let warmup_cells = self
            .warmup_dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| owner_error("account market W*N overflow"))?;
        if self.source_name.trim().is_empty()
            || self.market_dataset.trim().is_empty()
            || self.source_configuration_fingerprint.len() != 64
            || self.calendar_fingerprint.len() != 64
            || self.state_fingerprint.len() != 64
            || self.research_cutoff_micros == 0
            || self.dates.is_empty()
            || self.instruments.is_empty()
            || self.predecessor_date >= self.warmup_dates.first().copied().unwrap_or(self.dates[0])
            || !self.dates.windows(2).all(|pair| pair[0] < pair[1])
            || !self.warmup_dates.windows(2).all(|pair| pair[0] < pair[1])
            || self
                .warmup_dates
                .last()
                .is_some_and(|last| *last >= self.dates[0])
            || !self.instruments.windows(2).all(|pair| pair[0] < pair[1])
            || self.predecessor_close.len() != self.instruments.len()
            || self.predecessor_adjustment_factor.len() != self.instruments.len()
            || self.close.len() != cells
            || self.previous_close.len() != cells
            || self.vwap.len() != cells
            || self.raw_amount_cny.len() != cells
            || self.raw_volume_shares.len() != cells
            || self.adjustment_factor.len() != cells
            || self.tradable_state.len() != cells
            || self.warmup_close.len() != warmup_cells
            || self.warmup_previous_close.len() != warmup_cells
            || self.warmup_adjustment_factor.len() != warmup_cells
            || self.source_product_fingerprints.is_empty()
            || !self
                .source_product_fingerprints
                .windows(2)
                .all(|pair| pair[0] < pair[1])
            || self
                .source_product_fingerprints
                .iter()
                .any(|(role, digest)| role.trim().is_empty() || digest.len() != 64)
            || self.panel_versions.len() != 1
        {
            return Err(owner_error("account market owner shape/authority mismatch"));
        }
        for values in [
            &self.close,
            &self.previous_close,
            &self.vwap,
            &self.raw_amount_cny,
            &self.raw_volume_shares,
            &self.adjustment_factor,
            &self.predecessor_close,
            &self.predecessor_adjustment_factor,
            &self.warmup_close,
            &self.warmup_previous_close,
            &self.warmup_adjustment_factor,
        ] {
            if values.iter().flatten().any(|value| {
                !value.is_finite() || *value <= 0.0 || value.to_bits() == (-0.0_f64).to_bits()
            }) {
                return Err(owner_error(
                    "account market values must be finite positive source observations",
                ));
            }
        }
        for ((amount, volume), vwap) in self
            .raw_amount_cny
            .iter()
            .zip(&self.raw_volume_shares)
            .zip(&self.vwap)
        {
            let expected = amount.zip(*volume).and_then(|(amount, volume)| {
                (amount > 0.0 && volume > 0.0).then_some(amount / volume)
            });
            if expected.map(f64::to_bits) != vwap.map(f64::to_bits) {
                return Err(owner_error(
                    "account market VWAP is not raw amount CNY / raw volume shares",
                ));
            }
        }
        let assets = self.instruments.len();
        for warmup_index in 0..self.warmup_dates.len() {
            for asset in 0..assets {
                let cell = warmup_index * assets + asset;
                let (prior_close, prior_factor) = if warmup_index == 0 {
                    (
                        self.predecessor_close[asset],
                        self.predecessor_adjustment_factor[asset],
                    )
                } else {
                    let prior = (warmup_index - 1) * assets + asset;
                    (
                        self.warmup_close[prior],
                        self.warmup_adjustment_factor[prior],
                    )
                };
                validate_pre_close_transition(
                    self.warmup_previous_close[cell],
                    prior_close,
                    prior_factor,
                    self.warmup_adjustment_factor[cell],
                    &format!("warmup={warmup_index}, asset={asset}"),
                )?;
            }
        }
        for date_index in 0..self.dates.len() {
            for asset in 0..assets {
                let cell = date_index * assets + asset;
                let (prior_close, prior_factor) = if date_index == 0 {
                    if self.warmup_dates.is_empty() {
                        (
                            self.predecessor_close[asset],
                            self.predecessor_adjustment_factor[asset],
                        )
                    } else {
                        let prior = (self.warmup_dates.len() - 1) * assets + asset;
                        (
                            self.warmup_close[prior],
                            self.warmup_adjustment_factor[prior],
                        )
                    }
                } else {
                    let prior = (date_index - 1) * assets + asset;
                    (self.close[prior], self.adjustment_factor[prior])
                };
                validate_pre_close_transition(
                    self.previous_close[cell],
                    prior_close,
                    prior_factor,
                    self.adjustment_factor[cell],
                    &format!("date={date_index}, asset={asset}"),
                )?;
            }
        }
        let panel = &self.panel_versions[0];
        if panel.market != "CN"
            || panel.frequency_code != "1d"
            || panel.dates != self.dates
            || panel.instruments != self.instruments
            || panel.as_of_micros != self.research_cutoff_micros
            || panel.calendar.content_fingerprint != self.calendar_fingerprint
            || panel.inputs.len() != self.instruments.len()
            || panel
                .inputs
                .iter()
                .zip(&self.instruments)
                .any(|(input, instrument)| input.instrument != *instrument)
            || panel.price_basis != StablePriceBasis::Raw
            || panel.methodology_version.as_deref() != Some("account-market.v2")
        {
            return Err(owner_error(
                "account StablePanelVersion does not exact-join the market owner",
            ));
        }
        let expected_state = self.computed_state_fingerprint()?;
        if self.state_fingerprint != expected_state {
            return Err(owner_error("account tradable-state fingerprint mismatch"));
        }
        let expected = self.computed_fingerprint()?;
        if self.deterministic_fingerprint != expected {
            return Err(owner_error("account market owner fingerprint mismatch"));
        }
        Ok(())
    }

    pub fn computed_fingerprint(&self) -> Result<String, DataError> {
        hash_owner(
            MARKET_CODEC,
            &UnsignedAccountMarketSnapshot {
                source_name: &self.source_name,
                market_dataset: &self.market_dataset,
                source_configuration_fingerprint: &self.source_configuration_fingerprint,
                source_product_fingerprints: &self.source_product_fingerprints,
                research_cutoff_micros: self.research_cutoff_micros,
                calendar_fingerprint: &self.calendar_fingerprint,
                predecessor_date: self.predecessor_date,
                predecessor_close: &self.predecessor_close,
                predecessor_adjustment_factor: &self.predecessor_adjustment_factor,
                warmup_dates: &self.warmup_dates,
                warmup_close: &self.warmup_close,
                warmup_previous_close: &self.warmup_previous_close,
                warmup_adjustment_factor: &self.warmup_adjustment_factor,
                dates: &self.dates,
                instruments: &self.instruments,
                close: &self.close,
                previous_close: &self.previous_close,
                vwap: &self.vwap,
                raw_amount_cny: &self.raw_amount_cny,
                raw_volume_shares: &self.raw_volume_shares,
                adjustment_factor: &self.adjustment_factor,
                tradable_state: &self.tradable_state,
                panel_versions: &self.panel_versions,
                state_fingerprint: &self.state_fingerprint,
                deterministic_fingerprint: "",
            },
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SecurityResaleAvailability {
    NextTradingSession,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SaleProceedsBuyingPower {
    SameSession,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountExecutionRule {
    pub venue: String,
    pub security_type: String,
    pub board: String,
    pub minimum_order_quantity: u32,
    pub order_quantity_increment: u32,
    pub odd_lot_sell_only_full_exit: bool,
    pub security_resale_availability: SecurityResaleAvailability,
    pub sale_proceeds_buying_power: SaleProceedsBuyingPower,
    pub effective_from: TradingDate,
    pub effective_to: Option<TradingDate>,
    pub published_at_micros: u64,
    pub source_url: String,
    pub source_sha256: String,
}

impl AccountExecutionRule {
    pub fn validate(&self) -> Result<(), DataError> {
        if self.venue.trim().is_empty()
            || self.security_type.trim().is_empty()
            || self.board.trim().is_empty()
            || self.minimum_order_quantity == 0
            || self.order_quantity_increment == 0
            || self.published_at_micros == 0
            || self.source_url.trim().is_empty()
            || self.source_sha256.len() != 64
            || self
                .effective_to
                .is_some_and(|end| end <= self.effective_from)
        {
            return Err(owner_error("invalid account execution rule"));
        }
        Ok(())
    }

    pub fn minimum_order_quantity(&self) -> f64 {
        f64::from(self.minimum_order_quantity)
    }

    pub fn order_quantity_increment(&self) -> f64 {
        f64::from(self.order_quantity_increment)
    }

    pub fn odd_lot_sell_only_full_exit(&self) -> bool {
        self.odd_lot_sell_only_full_exit
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountRuleSnapshot {
    pub rule_catalog: String,
    pub catalog_format: String,
    pub catalog_configuration_fingerprint: String,
    pub catalog_content_fingerprint: String,
    pub research_cutoff_micros: u64,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub rules: Vec<AccountExecutionRule>,
    pub cell_rule_indices: Vec<u32>,
    pub source_documents: Vec<(String, String, String)>,
    pub deterministic_fingerprint: String,
}

#[derive(serde::Serialize)]
struct UnsignedAccountRuleSnapshot<'a> {
    rule_catalog: &'a str,
    catalog_format: &'a str,
    catalog_configuration_fingerprint: &'a str,
    catalog_content_fingerprint: &'a str,
    research_cutoff_micros: u64,
    dates: &'a [TradingDate],
    instruments: &'a [InstrumentId],
    rules: &'a [AccountExecutionRule],
    cell_rule_indices: &'a [u32],
    source_documents: &'a [(String, String, String)],
    deterministic_fingerprint: &'static str,
}

impl AccountRuleSnapshot {
    pub fn codec() -> &'static str {
        RULE_CODEC
    }

    pub fn fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn rule_at(
        &self,
        date_index: usize,
        asset_index: usize,
    ) -> Result<&AccountExecutionRule, DataError> {
        let cell = date_index
            .checked_mul(self.instruments.len())
            .and_then(|base| base.checked_add(asset_index))
            .ok_or_else(|| owner_error("account rule cell overflow"))?;
        let index = *self
            .cell_rule_indices
            .get(cell)
            .ok_or_else(|| owner_error("account rule cell is absent"))?
            as usize;
        self.rules
            .get(index)
            .ok_or_else(|| owner_error("account rule index is out of range"))
    }

    pub fn validate_owner(&self) -> Result<(), DataError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| owner_error("account rules D*N overflow"))?;
        if self.rule_catalog.trim().is_empty()
            || self.catalog_format != "alfars-account-rule-catalog-v1"
            || self.catalog_configuration_fingerprint.len() != 64
            || self.catalog_content_fingerprint.len() != 64
            || self.research_cutoff_micros == 0
            || self.dates.is_empty()
            || self.instruments.is_empty()
            || self.rules.is_empty()
            || self.cell_rule_indices.len() != cells
            || !self.dates.windows(2).all(|pair| pair[0] < pair[1])
            || !self.instruments.windows(2).all(|pair| pair[0] < pair[1])
            || !self
                .source_documents
                .windows(2)
                .all(|pair| pair[0] < pair[1])
        {
            return Err(owner_error("account rule owner shape/authority mismatch"));
        }
        for rule in &self.rules {
            rule.validate()?;
            if !self
                .source_documents
                .iter()
                .any(|(url, digest, _)| url == &rule.source_url && digest == &rule.source_sha256)
            {
                return Err(owner_error(
                    "account rule does not join one retained source document",
                ));
            }
        }
        for (url, digest, path) in &self.source_documents {
            if url.trim().is_empty()
                || digest.len() != 64
                || path.trim().is_empty()
                || !self
                    .rules
                    .iter()
                    .any(|rule| &rule.source_url == url && &rule.source_sha256 == digest)
            {
                return Err(owner_error(
                    "account rule source document is invalid or unused",
                ));
            }
        }
        if !self.rules.windows(2).all(|pair| {
            (
                &pair[0].venue,
                &pair[0].security_type,
                &pair[0].board,
                pair[0].effective_from,
                pair[0].published_at_micros,
            ) < (
                &pair[1].venue,
                &pair[1].security_type,
                &pair[1].board,
                pair[1].effective_from,
                pair[1].published_at_micros,
            )
        }) {
            return Err(owner_error("account rules are not in canonical order"));
        }
        for pair in self.rules.windows(2) {
            if pair[0].venue == pair[1].venue
                && pair[0].security_type == pair[1].security_type
                && pair[0].board == pair[1].board
                && pair[0].effective_to != Some(pair[1].effective_from)
            {
                return Err(owner_error(
                    "account rule intervals overlap or leave an undeclared gap",
                ));
            }
        }
        for (date_index, date) in self.dates.iter().enumerate() {
            for asset_index in 0..self.instruments.len() {
                let rule = self.rule_at(date_index, asset_index)?;
                if *date < rule.effective_from
                    || rule.effective_to.is_some_and(|end| *date >= end)
                    || rule.published_at_micros > self.research_cutoff_micros
                {
                    return Err(owner_error(
                        "account rule is not effective at its bound cell",
                    ));
                }
            }
        }
        let expected = self.computed_fingerprint()?;
        if self.deterministic_fingerprint != expected {
            return Err(owner_error("account rule owner fingerprint mismatch"));
        }
        Ok(())
    }

    pub fn computed_fingerprint(&self) -> Result<String, DataError> {
        hash_owner(
            RULE_CODEC,
            &UnsignedAccountRuleSnapshot {
                rule_catalog: &self.rule_catalog,
                catalog_format: &self.catalog_format,
                catalog_configuration_fingerprint: &self.catalog_configuration_fingerprint,
                catalog_content_fingerprint: &self.catalog_content_fingerprint,
                research_cutoff_micros: self.research_cutoff_micros,
                dates: &self.dates,
                instruments: &self.instruments,
                rules: &self.rules,
                cell_rule_indices: &self.cell_rule_indices,
                source_documents: &self.source_documents,
                deterministic_fingerprint: "",
            },
        )
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CsvRuleRow {
    venue: String,
    security_type: String,
    board: String,
    effective_from_yyyymmdd: String,
    effective_to_yyyymmdd: String,
    minimum_order_quantity: u32,
    order_quantity_increment: u32,
    odd_lot_sell_only_full_exit: bool,
    security_resale_availability: String,
    sale_proceeds_buying_power: String,
    published_at_micros: u64,
    source_url: String,
    source_sha256: String,
}

#[cfg(not(windows))]
pub(crate) fn read_regular_nofollow(
    root: &Path,
    relative: &str,
    maximum_bytes: usize,
) -> Result<Vec<u8>, DataError> {
    use rustix::fs::{Mode, OFlags, openat};
    let root_fd = openat(
        rustix::fs::CWD,
        root,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|error| owner_error(format!("rule catalog root open failed: {error}")))?;
    let mut current = root_fd;
    let mut components = Path::new(relative).components().peekable();
    if components.peek().is_none() {
        return Err(owner_error("empty rule catalog relative path"));
    }
    while let Some(component) = components.next() {
        let std::path::Component::Normal(name) = component else {
            return Err(owner_error("unsafe rule catalog path component"));
        };
        let final_component = components.peek().is_none();
        let flags = if final_component {
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC
        } else {
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
        };
        current = openat(&current, name, flags, Mode::empty())
            .map_err(|error| owner_error(format!("rule catalog path open failed: {error}")))?;
    }
    let stat = rustix::fs::fstat(&current)
        .map_err(|error| owner_error(format!("rule catalog stat failed: {error}")))?;
    if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::RegularFile
        || stat.st_nlink != 1
    {
        return Err(owner_error(
            "rule catalog input must be a single-link regular file",
        ));
    }
    let length = usize::try_from(stat.st_size)
        .map_err(|_| owner_error("rule catalog file size exceeds usize"))?;
    if length > maximum_bytes {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "account rule input {relative:?} needs {length} bytes above its {maximum_bytes}-byte stage budget"
            ),
        });
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| DataError::ResourceLimit {
            detail: format!("account rule input allocation failed for {length} bytes"),
        })?;
    bytes.resize(length, 0);
    let mut file = File::from(current);
    file.read_exact(&mut bytes)
        .map_err(|error| owner_error(format!("rule catalog read failed: {error}")))?;
    let mut extra = [0_u8; 1];
    if file
        .read(&mut extra)
        .map_err(|error| owner_error(format!("rule catalog trailing read failed: {error}")))?
        != 0
    {
        return Err(owner_error("rule catalog file changed during bounded read"));
    }
    Ok(bytes)
}

#[cfg(windows)]
fn windows_volume_or_share_root(path: &Path) -> bool {
    use std::path::{Component, Prefix};

    let mut components = path.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return false;
    };
    if !matches!(
        prefix.kind(),
        Prefix::Disk(_) | Prefix::UNC(_, _) | Prefix::VerbatimDisk(_) | Prefix::VerbatimUNC(_, _)
    ) {
        return false;
    }
    matches!(components.next(), Some(Component::RootDir)) && components.next().is_none()
}

#[cfg(windows)]
fn validate_windows_rule_catalog_root(root: &Path) -> Result<(), DataError> {
    use std::path::{Component, Prefix};

    let mut components = root.components().peekable();
    match components.peek() {
        Some(Component::Prefix(prefix)) => {
            if !matches!(
                prefix.kind(),
                Prefix::Disk(_)
                    | Prefix::UNC(_, _)
                    | Prefix::VerbatimDisk(_)
                    | Prefix::VerbatimUNC(_, _)
            ) {
                return Err(owner_error(
                    "rule catalog root uses an unsupported Windows device namespace",
                ));
            }
            components.next();
            if !matches!(components.next(), Some(Component::RootDir)) {
                return Err(owner_error(
                    "rule catalog root must not use a drive-relative Windows prefix",
                ));
            }
        }
        Some(Component::RootDir) => {
            return Err(owner_error(
                "rule catalog root must not use a drive-relative Windows root",
            ));
        }
        Some(_) => {}
        None => return Err(owner_error("empty rule catalog root")),
    }
    for component in root.components() {
        if let Component::Normal(name) = component {
            let name = name
                .to_str()
                .ok_or_else(|| owner_error("non-UTF-8 rule catalog root component"))?;
            if name.contains(':') {
                return Err(owner_error(
                    "rule catalog root component must not name a Windows alternate stream",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn open_rule_catalog_root_nofollow(root: &Path) -> Result<cap_std::fs::Dir, DataError> {
    use cap_fs_ext::DirExt as _;
    use cap_std::{ambient_authority, fs::Dir};
    use std::path::Component;

    validate_windows_rule_catalog_root(root)?;
    match root.components().next_back() {
        Some(Component::Normal(root_name)) => {
            let mut parent = root
                .parent()
                .ok_or_else(|| owner_error("rule catalog root has no ambient parent"))?;
            if parent.as_os_str().is_empty() {
                parent = Path::new(".");
            }
            let ambient_parent =
                Dir::open_ambient_dir(parent, ambient_authority()).map_err(|error| {
                    owner_error(format!("rule catalog parent open failed: {error}"))
                })?;
            ambient_parent
                .open_dir_nofollow(root_name)
                .map_err(|error| owner_error(format!("rule catalog root open failed: {error}")))
        }
        _ if windows_volume_or_share_root(root) => Dir::open_ambient_dir(root, ambient_authority())
            .map_err(|error| owner_error(format!("rule catalog root open failed: {error}"))),
        _ => Err(owner_error(
            "rule catalog root must end in a normal component or name a volume/share root",
        )),
    }
}

#[cfg(windows)]
pub(crate) fn read_regular_nofollow(
    root: &Path,
    relative: &str,
    maximum_bytes: usize,
) -> Result<Vec<u8>, DataError> {
    read_regular_nofollow_windows_with_hook(root, relative, maximum_bytes, || Ok(()))
}

#[cfg(windows)]
fn read_regular_nofollow_windows_with_hook<F>(
    root: &Path,
    relative: &str,
    maximum_bytes: usize,
    after_pre_read_metadata: F,
) -> Result<Vec<u8>, DataError>
where
    F: FnOnce() -> Result<(), DataError>,
{
    use cap_fs_ext::{DirExt as _, FollowSymlinks, MetadataExt as _, OpenOptionsFollowExt as _};
    use cap_std::fs::OpenOptions;
    use std::path::Component;

    let mut current = open_rule_catalog_root_nofollow(root)?;
    let mut components = Path::new(relative).components().peekable();
    if components.peek().is_none() {
        return Err(owner_error("empty rule catalog relative path"));
    }
    while let Some(component) = components.next() {
        let Component::Normal(name) = component else {
            return Err(owner_error("unsafe rule catalog path component"));
        };
        let name = name
            .to_str()
            .ok_or_else(|| owner_error("non-UTF-8 rule catalog path component"))?;
        if name.contains(':') {
            return Err(owner_error(
                "rule catalog path component must not name a Windows alternate stream",
            ));
        }
        if components.peek().is_some() {
            current = current
                .open_dir_nofollow(name)
                .map_err(|error| owner_error(format!("rule catalog path open failed: {error}")))?;
            continue;
        }

        let mut options = OpenOptions::new();
        options.read(true).follow(FollowSymlinks::No);
        let mut file = current
            .open_with(name, &options)
            .map_err(|error| owner_error(format!("rule catalog path open failed: {error}")))?;
        let before = file
            .metadata()
            .map_err(|error| owner_error(format!("rule catalog stat failed: {error}")))?;
        if !before.is_file() || before.nlink() != 1 {
            return Err(owner_error(
                "rule catalog input must be a single-link regular file",
            ));
        }
        let length = usize::try_from(before.len())
            .map_err(|_| owner_error("rule catalog file size exceeds usize"))?;
        if length > maximum_bytes {
            return Err(DataError::ResourceLimit {
                detail: format!(
                    "account rule input {relative:?} needs {length} bytes above its {maximum_bytes}-byte stage budget"
                ),
            });
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| DataError::ResourceLimit {
                detail: format!("account rule input allocation failed for {length} bytes"),
            })?;
        bytes.resize(length, 0);

        after_pre_read_metadata()?;
        file.read_exact(&mut bytes)
            .map_err(|error| owner_error(format!("rule catalog read failed: {error}")))?;
        let mut extra = [0_u8; 1];
        if file
            .read(&mut extra)
            .map_err(|error| owner_error(format!("rule catalog trailing read failed: {error}")))?
            != 0
        {
            return Err(owner_error("rule catalog file changed during bounded read"));
        }
        let after = file
            .metadata()
            .map_err(|error| owner_error(format!("rule catalog post-read stat failed: {error}")))?;
        if !after.is_file() || after.nlink() != 1 || after.len() != before.len() {
            return Err(owner_error("rule catalog file changed during bounded read"));
        }
        return Ok(bytes);
    }
    Err(owner_error("empty rule catalog relative path"))
}

fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn yyyymmdd(date: TradingDate) -> String {
    alfars_core::time::Date::try_from(date)
        .and_then(chrono::NaiveDate::try_from)
        .map(|date| format!("{:04}{:02}{:02}", date.year(), date.month(), date.day()))
        .unwrap_or_else(|_| format!("day{}", date.days()))
}

fn parse_yyyymmdd(value: &str) -> Result<TradingDate, DataError> {
    if value.len() != 8 || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(owner_error(format!("invalid rule date {value:?}")));
    }
    let year = value[0..4]
        .parse::<i32>()
        .map_err(|error| owner_error(format!("invalid rule year: {error}")))?;
    let month = value[4..6]
        .parse::<u8>()
        .map_err(|error| owner_error(format!("invalid rule month: {error}")))?;
    let day = value[6..8]
        .parse::<u8>()
        .map_err(|error| owner_error(format!("invalid rule day: {error}")))?;
    let date = alfars_core::time::Date::from_civil(year, month, day)
        .ok_or_else(|| owner_error(format!("invalid civil rule date {value:?}")))?;
    Ok(TradingDate::from_days(u64::from(date.days())))
}

fn source_rows_for_symbols(
    batch: &arrow::record_batch::RecordBatch,
    symbols: &[String],
) -> Result<Vec<(String, usize)>, DataError> {
    let mut rows = reserved_data_vec(symbols.len(), "source row index")?;
    for row in 0..batch.num_rows() {
        let code = crate::legacy::research::universe::cell_str(batch, "ts_code", row)
            .ok_or_else(|| owner_error(format!("source row {row} lacks ts_code")))?;
        if symbols.iter().any(|symbol| symbol == &code) {
            rows.push((code, row));
        }
    }
    rows.sort_unstable_by(|left, right| left.0.cmp(&right.0));
    if rows.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(owner_error("duplicate requested source row"));
    }
    Ok(rows)
}

type CatalogRowMatches = (Vec<(String, usize)>, BTreeSet<String>);

/// Canonical-first row resolver for CR-203 `CodeChangeCatalog`:
/// returns `(sorted (canonical_symbol, row_idx), fallback_symbols)`.
fn source_rows_for_symbols_with_catalog(
    batch: &arrow::record_batch::RecordBatch,
    symbols: &[String],
    ymd: &str,
    catalog: Option<&crate::CodeChangeCatalog>,
) -> Result<CatalogRowMatches, DataError> {
    let Some(catalog) = catalog else {
        return Ok((source_rows_for_symbols(batch, symbols)?, BTreeSet::new()));
    };
    let numeric_day = ymd
        .parse::<i64>()
        .map_err(|error| owner_error(format!("bad date {ymd}: {error}")))?;
    let mut canonical_rows = reserved_data_vec(symbols.len(), "source row index")?;
    let mut fallback_rows: BTreeMap<String, usize> = BTreeMap::new();
    for row in 0..batch.num_rows() {
        let code = crate::legacy::research::universe::cell_str(batch, "ts_code", row)
            .ok_or_else(|| owner_error(format!("source row {row} lacks ts_code")))?;
        if symbols.iter().any(|symbol| symbol == &code) {
            canonical_rows.push((code, row));
        } else if let Some(canonical) = catalog.fallback_target(&code, numeric_day)
            && symbols.iter().any(|symbol| symbol == canonical)
            && fallback_rows.insert(canonical.to_owned(), row).is_some()
        {
            return Err(owner_error(format!(
                "duplicate fallback source row for {canonical} on {ymd}"
            )));
        }
    }
    canonical_rows.sort_unstable_by(|left, right| left.0.cmp(&right.0));
    if canonical_rows.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(owner_error("duplicate requested source row"));
    }
    let mut fallback_used = BTreeSet::new();
    for (canonical, row) in fallback_rows {
        if source_row(&canonical_rows, &canonical).is_none() {
            fallback_used.insert(canonical.clone());
            canonical_rows.push((canonical, row));
        }
    }
    canonical_rows.sort_unstable_by(|left, right| left.0.cmp(&right.0));
    Ok((canonical_rows, fallback_used))
}

fn validated_limit_bounds(
    batch: &arrow::record_batch::RecordBatch,
    row: usize,
    symbol: &str,
    ymd: &str,
) -> Result<(f64, f64), DataError> {
    let up = numeric_cell(batch, "up_limit", row);
    let down = numeric_cell(batch, "down_limit", row);
    match (up, down) {
        (Some(up), Some(down))
            if up.is_finite()
                && down.is_finite()
                && up >= 0.0
                && down >= 0.0
                && !(up > 0.0 && down > 0.0 && down >= up) =>
        {
            Ok((up, down))
        }
        _ => Err(owner_error(format!(
            "invalid published limit row for {symbol} on {ymd}"
        ))),
    }
}

fn resolved_account_limits(
    batch: &arrow::record_batch::RecordBatch,
    symbols: &[String],
    ymd: &str,
    catalog: Option<&crate::CodeChangeCatalog>,
) -> Result<BTreeMap<String, (f64, f64)>, DataError> {
    let symbol_set: BTreeSet<String> = symbols.iter().cloned().collect();
    let Some(catalog) = catalog else {
        let rows = source_rows_for_symbols(batch, symbols)?;
        let mut out = BTreeMap::new();
        for (sym, row) in rows {
            out.insert(sym.clone(), validated_limit_bounds(batch, row, &sym, ymd)?);
        }
        return Ok(out);
    };
    let numeric_day = ymd
        .parse::<i64>()
        .map_err(|error| owner_error(format!("bad date {ymd}: {error}")))?;
    let query = catalog.limit_query_symbols(&symbol_set, numeric_day)?;
    let query_vec: Vec<String> = query.iter().cloned().collect();
    let raw_rows = source_rows_for_symbols(batch, &query_vec)?;
    let mut raw_bits: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for (code, row) in raw_rows {
        let (up, down) = validated_limit_bounds(batch, row, &code, ymd)?;
        raw_bits.insert(code, (up.to_bits(), down.to_bits()));
    }
    let resolved_bits = catalog.resolve_limit_map(raw_bits, &symbol_set, numeric_day, ymd)?;
    Ok(resolved_bits
        .into_iter()
        .map(|(sym, (up_bits, down_bits))| {
            (sym, (f64::from_bits(up_bits), f64::from_bits(down_bits)))
        })
        .collect())
}

fn source_row(rows: &[(String, usize)], symbol: &str) -> Option<usize> {
    rows.binary_search_by(|(candidate, _)| candidate.as_str().cmp(symbol))
        .ok()
        .map(|index| rows[index].1)
}

fn numeric_cell(batch: &arrow::record_batch::RecordBatch, column: &str, row: usize) -> Option<f64> {
    use arrow::array::{Array, Float32Array, Float64Array, Int32Array, Int64Array};
    let values = batch.column_by_name(column)?;
    if values.is_null(row) {
        return None;
    }
    if let Some(values) = values.as_any().downcast_ref::<Float64Array>() {
        return Some(values.value(row));
    }
    if let Some(values) = values.as_any().downcast_ref::<Float32Array>() {
        return Some(f64::from(values.value(row)));
    }
    if let Some(values) = values.as_any().downcast_ref::<Int64Array>() {
        return Some(values.value(row) as f64);
    }
    values
        .as_any()
        .downcast_ref::<Int32Array>()
        .map(|values| f64::from(values.value(row)))
}

#[cfg(test)]
pub(crate) fn suspended_symbols_at_close(
    batch: &arrow::record_batch::RecordBatch,
    symbols: &[String],
    ymd: &str,
) -> Result<Vec<String>, DataError> {
    suspended_symbols_at_close_with_catalog(batch, symbols, ymd, None)
}

fn suspended_symbols_at_close_with_catalog(
    batch: &arrow::record_batch::RecordBatch,
    symbols: &[String],
    ymd: &str,
    catalog: Option<&crate::CodeChangeCatalog>,
) -> Result<Vec<String>, DataError> {
    let numeric_day = if catalog.is_some() {
        Some(
            ymd.parse::<i64>()
                .map_err(|error| owner_error(format!("bad date {ymd}: {error}")))?,
        )
    } else {
        None
    };
    let mut suspended = reserved_data_vec(symbols.len(), "suspended symbols")?;
    let mut canonical_present: BTreeSet<String> = BTreeSet::new();
    let mut fallback_suspended: Vec<String> = Vec::new();
    for row in 0..batch.num_rows() {
        let Some(code) = crate::legacy::research::universe::cell_str(batch, "ts_code", row) else {
            return Err(owner_error(format!("suspend_d row {row} lacks ts_code")));
        };
        let is_canonical = symbols.iter().any(|symbol| symbol == &code);
        let fallback_canonical = if !is_canonical {
            catalog
                .zip(numeric_day)
                .and_then(|(cat, day)| cat.fallback_target(&code, day))
                .filter(|canonical| symbols.iter().any(|symbol| symbol == canonical))
        } else {
            None
        };
        if !is_canonical && fallback_canonical.is_none() {
            continue;
        }
        let timing = crate::legacy::research::universe::cell_str(batch, "suspend_timing", row);
        let suspend_type = crate::legacy::research::universe::cell_str(batch, "suspend_type", row);
        let blocks = crate::legacy::research::factor_state::suspension_row_blocks_benchmark(
            suspend_type.as_deref(),
            timing.as_deref(),
            &code,
            ymd,
            crate::legacy::research::StateBenchmark::Close,
        )?;
        if is_canonical {
            if catalog.is_some() {
                canonical_present.insert(code.clone());
            }
            if blocks {
                suspended.push(code);
            }
        } else if let Some(canonical) = fallback_canonical
            && blocks
        {
            fallback_suspended.push(canonical.to_owned());
        }
    }
    for canonical in fallback_suspended {
        if !canonical_present.contains(&canonical) {
            suspended.push(canonical);
        }
    }
    suspended.sort_unstable();
    suspended.dedup();
    Ok(suspended)
}

type InstrumentMetadata = (String, String, String, i64, Option<i64>);

fn instrument_metadata(
    stock_basic: &arrow::record_batch::RecordBatch,
    required: &[InstrumentId],
) -> Result<Vec<(InstrumentId, InstrumentMetadata)>, DataError> {
    let mut output = reserved_data_vec(required.len(), "instrument metadata")?;
    for row in 0..stock_basic.num_rows() {
        let code = crate::legacy::research::universe::cell_str(stock_basic, "ts_code", row)
            .ok_or_else(|| owner_error(format!("stock_basic row {row} lacks ts_code")))?;
        let instrument = crate::storage::sources::stable_instrument_id(&code);
        if required.binary_search(&instrument).is_err() {
            continue;
        }
        let exchange = crate::legacy::research::universe::cell_str(stock_basic, "exchange", row)
            .unwrap_or_else(|| {
                if code.ends_with(".SH") {
                    "SSE".into()
                } else {
                    "SZSE".into()
                }
            });
        let Some(market) = crate::legacy::research::universe::cell_str(stock_basic, "market", row)
        else {
            continue;
        };
        let parse_date_cell = |name: &str| -> Result<Option<i64>, DataError> {
            let value = if let Some(value) =
                crate::legacy::research::universe::cell_str(stock_basic, name, row)
            {
                value
            } else if let Some(value) = numeric_cell(stock_basic, name, row) {
                if !value.is_finite() || value.fract() != 0.0 || value < 0.0 {
                    return Err(owner_error(format!(
                        "stock_basic row {row} has non-integral {name}: {value}"
                    )));
                }
                format!("{:08}", value as i64)
            } else {
                return Ok(None);
            };
            if value.trim().is_empty() {
                return Ok(None);
            }
            let normalized = value.trim_end_matches(".0");
            let date = parse_yyyymmdd(normalized)?;
            Ok(Some(yyyymmdd(date).parse::<i64>().map_err(|error| {
                owner_error(format!("stock_basic row {row} invalid {name}: {error}"))
            })?))
        };
        let list_status =
            crate::legacy::research::universe::cell_str(stock_basic, "list_status", row)
                .ok_or_else(|| owner_error(format!("stock_basic row {row} lacks list_status")))?;
        let list_date = match parse_date_cell("list_date")? {
            Some(value) => value,
            None if list_status == "L" => 0,
            None => continue,
        };
        let delist_date = parse_date_cell("delist_date")?;
        if delist_date.is_some_and(|date| date < list_date) {
            return Err(owner_error(format!(
                "delisting predates listing for {code}"
            )));
        }
        output.push((instrument, (code, exchange, market, list_date, delist_date)));
    }
    output.sort_unstable_by_key(|(instrument, _)| *instrument);
    if output.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(owner_error(
            "duplicate stock_basic row for requested instrument",
        ));
    }
    Ok(output)
}

fn valid_cn_equity_symbol(symbol: &str) -> bool {
    let bytes = symbol.as_bytes();
    bytes.len() == 9
        && bytes[..6].iter().all(u8::is_ascii_digit)
        && bytes[6] == b'.'
        && bytes[7] == b'S'
        && matches!(bytes[8], b'H' | b'Z')
}

fn stock_basic_text_cell<'a>(
    batch: &'a arrow::record_batch::RecordBatch,
    column_name: &str,
    row: usize,
) -> Result<&'a str, DataError> {
    let column = batch
        .column_by_name(column_name)
        .ok_or_else(|| owner_error(format!("stock_basic lacks {column_name} column")))?;
    if column.is_null(row) {
        return Err(owner_error(format!(
            "stock_basic row {row} lacks {column_name}"
        )));
    }
    if let Some(values) = column.as_any().downcast_ref::<arrow::array::StringArray>() {
        return Ok(values.value(row));
    }
    if let Some(values) = column
        .as_any()
        .downcast_ref::<arrow::array::LargeStringArray>()
    {
        return Ok(values.value(row));
    }
    Err(owner_error(format!(
        "stock_basic {column_name} must be an Arrow Utf8/LargeUtf8 column"
    )))
}

fn metadata_for(
    metadata: &[(InstrumentId, InstrumentMetadata)],
    instrument: InstrumentId,
) -> Option<&InstrumentMetadata> {
    metadata
        .binary_search_by_key(&instrument, |(candidate, _)| *candidate)
        .ok()
        .map(|index| &metadata[index].1)
}

fn board_name(source_market: &str) -> Result<String, DataError> {
    match source_market {
        "主板" | "Main" | "主板A股" => Ok("Main".into()),
        "科创板" | "STAR" => Ok("STAR".into()),
        "创业板" | "ChiNext" => Ok("ChiNext".into()),
        other => Err(owner_error(format!(
            "unsupported listed-stock board {other:?}"
        ))),
    }
}

fn source_configuration_fingerprint(
    source_name: &str,
    dataset: &str,
    root: &str,
    contract_fingerprint: &str,
) -> Result<String, DataError> {
    hash_owner(
        "alfars-account-source-config-v1",
        &(source_name, dataset, root, contract_fingerprint),
    )
}

pub(super) struct AccountDatasetAuthority {
    source_name: String,
    root: String,
    contract_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccountDailySourceIdentity {
    pub source_name: String,
    pub root: String,
    pub configuration_fingerprint: String,
}

pub(super) trait AccountMarketEnvImpl {
    fn account_daily_source_identity_impl(
        &self,
        market_dataset: &str,
    ) -> Result<AccountDailySourceIdentity, DataError>;

    fn account_dataset_authority(
        &self,
        market_dataset: &str,
    ) -> Result<AccountDatasetAuthority, DataError>;
}

impl AccountMarketEnvImpl for AssembledDataEnv {
    fn account_daily_source_identity_impl(
        &self,
        market_dataset: &str,
    ) -> Result<AccountDailySourceIdentity, DataError> {
        let authority = self.account_dataset_authority(market_dataset)?;
        if crate::configured_tushare_dataset_root(
            &self.dataset_sources,
            &self.tushare_roots,
            market_dataset,
        )
        .is_some_and(|root| root != authority.root)
        {
            return Err(owner_error(
                "account daily-source root differs from its exact dataset binding",
            ));
        }
        let configuration_fingerprint = source_configuration_fingerprint(
            &authority.source_name,
            market_dataset,
            &authority.root,
            &authority.contract_fingerprint,
        )?;
        Ok(AccountDailySourceIdentity {
            source_name: authority.source_name,
            root: authority.root,
            configuration_fingerprint,
        })
    }

    fn account_dataset_authority(
        &self,
        market_dataset: &str,
    ) -> Result<AccountDatasetAuthority, DataError> {
        self.require_ordinary_dataset(market_dataset)?;
        let handle = self.registry.resolve(market_dataset)?;
        let metadata = self.registry.panel_metadata(&handle)?;
        if metadata.name != market_dataset
            || metadata.market != "CN"
            || metadata.frequency != Frequency::D1
        {
            return Err(owner_error(
                "account market authority must be the named registered CN Daily dataset",
            ));
        }
        let required_fields = [
            "close",
            "prev_close",
            "amount",
            "volume",
            "adj_factor",
            "vwap",
        ];
        for field in required_fields {
            let expected =
                self.registry.catalog().lookup("1d", field).ok_or_else(|| {
                    owner_error(format!("canonical Daily field {field} is absent"))
                })?;
            let actual = metadata
                .contract
                .fields
                .iter()
                .find(|candidate| candidate.name.as_str() == field)
                .ok_or_else(|| {
                    owner_error(format!(
                        "account market dataset does not own required Daily field {field}"
                    ))
                })?;
            if actual != expected {
                return Err(owner_error(format!(
                    "account market Daily field contract differs for {field}"
                )));
            }
        }

        let mut physical_names = reserved_data_vec(required_fields.len(), "dataset role roster")?;
        if let Some(descriptor) = self.registry.find(&handle) {
            physical_names.push(descriptor.name.as_str());
        } else {
            let registration = self
                .registry
                .composite(&handle)
                .ok_or_else(|| owner_error("account market dataset handle is not registered"))?;
            for required in required_fields {
                let member = registration
                    .snapshots
                    .iter()
                    .find(|(_, field, _)| field.as_str() == required)
                    .ok_or_else(|| {
                        owner_error(format!(
                            "account composite has no authority for required Daily field {required}"
                        ))
                    })?
                    .0;
                let descriptor = self.registry.find(&member).ok_or_else(|| {
                    owner_error("account composite member is not a physical dataset")
                })?;
                if !physical_names.contains(&descriptor.name.as_str()) {
                    physical_names.push(descriptor.name.as_str());
                }
            }
        }
        physical_names.sort_unstable();
        let mut source_names = reserved_data_vec(physical_names.len(), "dataset source roster")?;
        for physical_name in physical_names {
            let source_name = self
                .dataset_sources
                .get(physical_name)
                .ok_or_else(|| owner_error("registered dataset has no physical source binding"))?
                .as_str();
            if !source_names.contains(&source_name) {
                source_names.push(source_name);
            }
        }
        if source_names.len() != 1 {
            return Err(owner_error(
                "account market roles do not resolve to one physical source",
            ));
        }
        let source_name = source_names[0].to_string();
        let root = self
            .tushare_roots
            .get(&source_name)
            .ok_or_else(|| owner_error("account market dataset source is not Tushare"))?
            .clone();
        let mut field_identity =
            reserved_data_vec(metadata.contract.fields.len(), "dataset contract identity")?;
        for field in &metadata.contract.fields {
            field_identity.push((
                field.name.as_str(),
                format!("{:?}", field.dtype),
                field.unit.as_str(),
                field.range.as_ref().map(|range| {
                    (
                        range.min.map(f64::to_bits),
                        range.max.map(f64::to_bits),
                        range.max_violation_rate.to_bits(),
                    )
                }),
            ));
        }
        let contract_fingerprint = hash_owner(
            "alfars-account-dataset-contract-v1",
            &(market_dataset, "CN", "1d", field_identity),
        )?;
        Ok(AccountDatasetAuthority {
            source_name,
            root,
            contract_fingerprint,
        })
    }
}

pub fn compact_cutoff(research_cutoff_micros: u64) -> Result<String, DataError> {
    let micros = i64::try_from(research_cutoff_micros)
        .map_err(|_| owner_error("account research cutoff is outside chrono range"))?;
    let instant = Utc
        .timestamp_micros(micros)
        .single()
        .ok_or_else(|| owner_error("account research cutoff is outside chrono range"))?;
    Ok(instant.format("%Y%m%dT%H%M%S%fZ").to_string())
}

pub fn observed_at_micros(observed_at: &str) -> Result<u64, DataError> {
    let parsed = NaiveDateTime::parse_from_str(observed_at, "%Y%m%dT%H%M%S%fZ")
        .map_err(|error| owner_error(format!("invalid PIT observed_at: {error}")))?;
    u64::try_from(parsed.and_utc().timestamp_micros())
        .map_err(|_| owner_error("PIT observed_at is before the supported epoch"))
}

pub fn pit_config(root: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(root)
}

fn pit_content_fingerprint(
    logical_path: &str,
    snapshot: &crate::storage::sources::tushare::PitSnapshot,
) -> Result<String, DataError> {
    fn update_bytes(hash: &mut Sha256, bytes: &[u8]) -> Result<(), DataError> {
        hash.update(
            u64::try_from(bytes.len())
                .map_err(|_| owner_error("PIT fingerprint field exceeds u64"))?
                .to_be_bytes(),
        );
        hash.update(bytes);
        Ok(())
    }

    let mut hash = Sha256::new();
    hash.update(b"alfars-account-pit-source-v1\0");
    update_bytes(&mut hash, logical_path.as_bytes())?;
    update_bytes(&mut hash, snapshot.observed_at.as_bytes())?;
    hash.update([u8::from(snapshot.is_deleted)]);
    update_bytes(
        &mut hash,
        format!("{:?}", snapshot.batch.schema()).as_bytes(),
    )?;
    {
        let mut writer = arrow::ipc::writer::StreamWriter::try_new(
            OwnerDigest(&mut hash),
            snapshot.batch.schema().as_ref(),
        )
        .map_err(|error| owner_error(format!("PIT schema encoding failed: {error}")))?;
        writer
            .write(&snapshot.batch)
            .and_then(|_| writer.finish())
            .map_err(|error| owner_error(format!("PIT content encoding failed: {error}")))?;
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub(crate) fn required_pit_snapshot(
    query: crate::storage::sources::tushare::PitQuery,
    root: &Path,
    logical_path: &str,
    allow_observed_empty: bool,
) -> Result<(arrow::record_batch::RecordBatch, (String, String), u64), DataError> {
    let snapshot = query
        .run(root)
        .map_err(|error| owner_error(format!("PIT read {logical_path} failed: {error:#}")))?
        .ok_or_else(|| {
            owner_error(format!(
                "PIT source {logical_path} was not observed by cutoff"
            ))
        })?;
    if snapshot.is_deleted && !allow_observed_empty {
        return Err(owner_error(format!(
            "PIT source {logical_path} is deleted/empty at cutoff"
        )));
    }
    let fingerprint = pit_content_fingerprint(logical_path, &snapshot)?;
    let observed_micros = observed_at_micros(&snapshot.observed_at)?;
    let identity = (
        format!("{logical_path}@{}", snapshot.observed_at),
        fingerprint,
    );
    Ok((snapshot.batch, identity, observed_micros))
}

pub fn full_pit_snapshot(
    table: &str,
    cutoff: &str,
    root: &Path,
) -> Result<(arrow::record_batch::RecordBatch, (String, String), u64), DataError> {
    let logical = format!("{table}/{table}.parquet");
    let query = crate::storage::sources::tushare::PitQuery::full(table, cutoff)
        .map_err(|error| owner_error(format!("PIT full query {table} rejected: {error:#}")))?;
    required_pit_snapshot(query, root, &logical, false)
}

fn partition_pit_snapshot(
    table: &str,
    ymd: &str,
    cutoff: &str,
    root: &Path,
    allow_observed_empty: bool,
) -> Result<(arrow::record_batch::RecordBatch, (String, String), u64), DataError> {
    let logical = format!("{table}/trade_date={ymd}/{ymd}.parquet");
    let query =
        crate::storage::sources::tushare::PitQuery::partition(table, "trade_date", ymd, cutoff)
            .map_err(|error| owner_error(format!("PIT partition query rejected: {error:#}")))?;
    required_pit_snapshot(query, root, &logical, allow_observed_empty)
}

fn open_calendar_dates(
    trade_cal: &arrow::record_batch::RecordBatch,
    venue: &str,
) -> Result<Vec<TradingDate>, DataError> {
    let mut projection = reserved_data_vec(trade_cal.num_rows(), "calendar projection")?;
    for row in 0..trade_cal.num_rows() {
        let row_venue = crate::legacy::research::universe::cell_str(trade_cal, "exchange", row)
            .ok_or_else(|| owner_error(format!("trade_cal row {row} lacks exchange")))?;
        if row_venue != venue {
            continue;
        }
        let date_value = numeric_cell(trade_cal, "cal_date", row)
            .map(|value| value as i64)
            .or_else(|| {
                crate::legacy::research::universe::cell_str(trade_cal, "cal_date", row)
                    .and_then(|value| value.parse::<i64>().ok())
            })
            .ok_or_else(|| owner_error(format!("trade_cal row {row} lacks cal_date")))?;
        let date = parse_yyyymmdd(&format!("{date_value:08}"))?;
        let open = numeric_cell(trade_cal, "is_open", row)
            .ok_or_else(|| owner_error(format!("trade_cal row {row} lacks is_open")))?;
        let is_open = match open {
            0.0 => false,
            1.0 => true,
            other => {
                return Err(owner_error(format!(
                    "trade_cal row {row} has non-canonical is_open {other}"
                )));
            }
        };
        projection.push((date, is_open));
    }
    projection.sort_unstable_by_key(|(date, _)| *date);
    let mut dates = reserved_data_vec(projection.len(), "open calendar dates")?;
    for group in projection.chunk_by(|left, right| left.0 == right.0) {
        if group.iter().any(|(_, open)| *open != group[0].1) {
            return Err(owner_error(format!(
                "trade_cal has conflicting duplicate row for {}",
                yyyymmdd(group[0].0)
            )));
        }
        if group[0].1 {
            dates.push(group[0].0);
        }
    }
    if dates.is_empty() {
        return Err(owner_error(format!(
            "PIT trade_cal contains no open session for venue {venue}"
        )));
    }
    Ok(dates)
}

fn resolved_account_axes(
    trade_cal: &arrow::record_batch::RecordBatch,
    metadata: &[(InstrumentId, InstrumentMetadata)],
    instruments: &[InstrumentId],
    window: alfars_core::time::DateRange,
    warmup_span: usize,
    maximum_dates: usize,
    maximum_cells: usize,
) -> Result<AccountMarketAxes, DataError> {
    let mut venues = reserved_data_vec(instruments.len(), "requested venue roster")?;
    for instrument in instruments {
        let venue = metadata_for(metadata, *instrument)
            .ok_or_else(|| owner_error(format!("stock_basic lacks {instrument:?}")))?
            .1
            .clone();
        if !venues.iter().any(|candidate| candidate == &venue) {
            venues.push(venue);
        }
    }
    venues.sort_unstable();
    let mut resolved: Option<AccountMarketAxes> = None;
    for venue in venues {
        let dates = open_calendar_dates(trade_cal, &venue)?;
        let axes = select_account_axes(
            &dates,
            window,
            warmup_span,
            maximum_dates,
            instruments,
            maximum_cells,
        )?;
        merge_account_venue_axes(&mut resolved, axes)?;
    }
    resolved.ok_or_else(|| owner_error("account union has no resolved venue calendar"))
}

fn merge_account_venue_axes(
    resolved: &mut Option<AccountMarketAxes>,
    axes: AccountMarketAxes,
) -> Result<(), DataError> {
    if let Some(expected) = resolved {
        if expected.dates != axes.dates
            || expected.warmup_dates != axes.warmup_dates
            || expected.predecessor_date != axes.predecessor_date
        {
            return Err(owner_error(
                "requested venue calendars differ over predecessor/warmup/requested sessions",
            ));
        }
    } else {
        *resolved = Some(axes);
    }
    Ok(())
}

fn select_account_axes(
    open_dates: &[TradingDate],
    window: alfars_core::time::DateRange,
    warmup_span: usize,
    maximum_dates: usize,
    instruments: &[InstrumentId],
    maximum_cells: usize,
) -> Result<AccountMarketAxes, DataError> {
    if instruments.is_empty() || !instruments.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(owner_error(
            "account market axis must be nonempty and canonical",
        ));
    }
    let mut dates = reserved_data_vec(maximum_dates.min(open_dates.len()), "requested dates")?;
    for date in open_dates {
        if TradingDate::from(window.start()) <= *date && *date <= TradingDate::from(window.end()) {
            if dates.len() == maximum_dates {
                return Err(DataError::ResourceLimit {
                    detail: "account market date axis exceeds max_dates".into(),
                });
            }
            dates.push(*date);
        }
    }
    if dates.is_empty() {
        return Err(owner_error("account market window has no open session"));
    }
    let cells = checked_data_mul(dates.len(), instruments.len(), "market D*N")?;
    if cells > maximum_cells {
        return Err(DataError::ResourceLimit {
            detail: "account market D*N exceeds request cap".into(),
        });
    }
    let first_index = open_dates
        .binary_search(&dates[0])
        .map_err(|_| owner_error("first requested session is absent from PIT calendar"))?;
    let predecessor_index = first_index
        .checked_sub(
            warmup_span
                .checked_add(1)
                .ok_or_else(|| owner_error("market warmup span overflow"))?,
        )
        .ok_or_else(|| owner_error("PIT calendar has insufficient warmup sessions"))?;
    let warmup_start = predecessor_index + 1;
    let warmup_dates = cloned_data_slice(
        &open_dates[warmup_start..first_index],
        "market warmup dates",
    )?;
    Ok(AccountMarketAxes {
        dates,
        warmup_dates,
        predecessor_date: open_dates[predecessor_index],
    })
}

pub(super) trait AccountMarketQueryEnvImpl {
    fn resolve_account_instrument_symbols_impl(
        &self,
        market_dataset: &str,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        allocation_budget_bytes: usize,
    ) -> Result<Vec<(InstrumentId, String)>, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn account_market_axes_impl(
        &self,
        market_dataset: &str,
        window: alfars_core::time::DateRange,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        warmup_span: usize,
        maximum_dates: usize,
        maximum_cells: usize,
    ) -> Result<AccountMarketAxes, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn account_market_snapshot_impl(
        &self,
        market_dataset: &str,
        window: alfars_core::time::DateRange,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        warmup_span: usize,
        maximum_dates: usize,
        maximum_cells: usize,
        allocation_budget_bytes: usize,
    ) -> Result<AccountMarketSnapshot, DataError>;

    fn account_rule_snapshot_impl(
        &self,
        rule_catalog: &str,
        visibility: &VisibilityCtx,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        market_dataset: &str,
        allocation_budget_bytes: usize,
    ) -> Result<AccountRuleSnapshot, DataError>;
}

impl AccountMarketQueryEnvImpl for AssembledDataEnv {
    /// Resolve the requested opaque ids through the exact Daily dataset's
    /// authoritative PIT `stock_basic` observation.  The returned roster
    /// preserves the caller's order; configuration-side `[instrument]`
    /// declarations are deliberately not an identity fallback.
    fn resolve_account_instrument_symbols_impl(
        &self,
        market_dataset: &str,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        allocation_budget_bytes: usize,
    ) -> Result<Vec<(InstrumentId, String)>, DataError> {
        let research_cutoff_micros = exact_research_cutoff(visibility)?;
        let authority = self.account_dataset_authority(market_dataset)?;
        if instruments.is_empty() {
            return Err(owner_error("account symbol axis is empty"));
        }

        const CN_SYMBOL_BYTES: usize = 9;
        let binding_bytes = checked_data_add(
            std::mem::size_of::<InstrumentId>(),
            checked_data_add(
                std::mem::size_of::<String>(),
                CN_SYMBOL_BYTES,
                "symbol binding",
            )?,
            "symbol binding",
        )?;
        let lookup_bytes = checked_data_add(
            std::mem::size_of::<InstrumentId>(),
            std::mem::size_of::<usize>(),
            "symbol lookup",
        )?;
        let owned_roster_bytes = checked_data_add(
            checked_data_mul(2, std::mem::size_of::<Vec<()>>(), "symbol Vec headers")?,
            checked_data_mul(
                instruments.len(),
                checked_data_add(binding_bytes, lookup_bytes, "symbol retained cell")?,
                "symbol roster",
            )?,
            "symbol roster",
        )?;
        if owned_roster_bytes > allocation_budget_bytes {
            return Err(DataError::ResourceLimit {
                detail: format!(
                    "account symbol roster needs {owned_roster_bytes} logical bytes above its {allocation_budget_bytes}-byte Data budget"
                ),
            });
        }
        let mut bindings = reserved_data_vec(instruments.len(), "symbol bindings")?;
        let mut lookup = reserved_data_vec(instruments.len(), "symbol lookup")?;
        for (ordinal, instrument) in instruments.iter().enumerate() {
            bindings.push((*instrument, String::new()));
            lookup.push((*instrument, ordinal));
        }
        lookup.sort_unstable_by_key(|(instrument, _)| *instrument);
        if let Some(pair) = lookup.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(owner_error(format!(
                "account symbol axis repeats {:?}",
                pair[0].0
            )));
        }

        let cutoff = compact_cutoff(research_cutoff_micros)?;
        let cfg = pit_config(&authority.root);
        // CR-090 §7: this RecordBatch is third-party Arrow/Parquet decoder
        // output.  Validate its source identity and every consumed row, but
        // do not charge its internal buffers to the alfars-owned task cap.
        let (stock_basic, stock_basic_identity, observed_micros) =
            full_pit_snapshot("stock_basic", &cutoff, &cfg)?;
        if observed_micros > research_cutoff_micros
            || !stock_basic_identity
                .0
                .starts_with("stock_basic/stock_basic.parquet@")
            || stock_basic_identity.1.len() != 64
        {
            return Err(owner_error(
                "stock_basic identity does not belong to the exact PIT cutoff",
            ));
        }
        for row in 0..stock_basic.num_rows() {
            let code = stock_basic_text_cell(&stock_basic, "ts_code", row)?;
            let instrument = crate::storage::sources::stable_instrument_id(code);
            let Ok(index) = lookup.binary_search_by_key(&instrument, |(candidate, _)| *candidate)
            else {
                continue;
            };
            if !valid_cn_equity_symbol(code) {
                return Err(owner_error(format!(
                    "stock_basic symbol {code:?} is not a six-digit SSE/SZSE equity code"
                )));
            }
            let exchange = stock_basic_text_cell(&stock_basic, "exchange", row)?;
            let expected_exchange = if code.ends_with(".SH") { "SSE" } else { "SZSE" };
            if exchange != expected_exchange {
                return Err(owner_error(format!(
                    "stock_basic symbol {code:?} venue {exchange:?} differs from {expected_exchange}"
                )));
            }
            let retained = &mut bindings[lookup[index].1].1;
            if !retained.is_empty() {
                let reason = if retained.as_str() == code {
                    format!("duplicate stock_basic row for {code:?}")
                } else {
                    format!("stable instrument-id collision between {retained:?} and {code:?}")
                };
                return Err(owner_error(reason));
            }
            retained
                .try_reserve_exact(code.len())
                .map_err(|_| DataError::ResourceLimit {
                    detail: format!("account symbol allocation failed for {} bytes", code.len()),
                })?;
            retained.push_str(code);
        }
        if let Some((instrument, _)) = bindings.iter().find(|(_, symbol)| symbol.is_empty()) {
            return Err(owner_error(format!(
                "stock_basic lacks authoritative symbol for {instrument:?}"
            )));
        }
        if bindings
            .iter()
            .enumerate()
            .any(|(ordinal, (instrument, symbol))| {
                *instrument != instruments[ordinal]
                    || crate::storage::sources::stable_instrument_id(symbol) != *instrument
            })
        {
            return Err(owner_error(
                "stock_basic symbol roster differs from the requested instrument axis",
            ));
        }

        if owned_roster_bytes > allocation_budget_bytes {
            return Err(DataError::ResourceLimit {
                detail: format!(
                    "account symbol roster needs {owned_roster_bytes} logical bytes above its {allocation_budget_bytes}-byte Data budget"
                ),
            });
        }
        Ok(bindings)
    }

    #[allow(clippy::too_many_arguments)]
    fn account_market_axes_impl(
        &self,
        market_dataset: &str,
        window: alfars_core::time::DateRange,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        warmup_span: usize,
        maximum_dates: usize,
        maximum_cells: usize,
    ) -> Result<AccountMarketAxes, DataError> {
        let research_cutoff_micros = exact_research_cutoff(visibility)?;
        let authority = self.account_dataset_authority(market_dataset)?;
        let bound_calendar = self
            .bound_calendar
            .as_ref()
            .ok_or_else(|| owner_error("account market requires one registered bound calendar"))?;
        if bound_calendar.lineage().source() != authority.source_name
            || bound_calendar.lineage().market() != "CN"
            || bound_calendar.lineage().published_at().micros() > research_cutoff_micros
        {
            return Err(owner_error(
                "account calendar metadata differs from the request source/cutoff",
            ));
        }
        let search_days = warmup_span
            .checked_mul(4)
            .and_then(|days| days.checked_add(32))
            .ok_or_else(|| owner_error("account calendar metadata window overflow"))?;
        let search_start = window
            .start()
            .add_days(
                -i64::try_from(search_days)
                    .map_err(|_| owner_error("account calendar metadata window exceeds i64"))?,
            )
            .ok_or_else(|| owner_error("account calendar metadata window underflows"))?;
        let search_window = alfars_core::time::DateRange::new(search_start, window.end())
            .ok_or_else(|| owner_error("account calendar metadata window is reversed"))?;
        let open_dates = bound_calendar.semantics().trading_days_in(search_window);
        select_account_axes(
            open_dates,
            window,
            warmup_span,
            maximum_dates,
            instruments,
            maximum_cells,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn account_market_snapshot_impl(
        &self,
        market_dataset: &str,
        window: alfars_core::time::DateRange,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        warmup_span: usize,
        maximum_dates: usize,
        maximum_cells: usize,
        allocation_budget_bytes: usize,
    ) -> Result<AccountMarketSnapshot, DataError> {
        let research_cutoff_micros = exact_research_cutoff(visibility)?;
        let authority = self.account_dataset_authority(market_dataset)?;
        let source_name = &authority.source_name;
        let root = &authority.root;
        let cutoff = compact_cutoff(research_cutoff_micros)?;
        let cfg = pit_config(root);
        let (trade_cal, trade_cal_identity, trade_cal_observed_micros) =
            full_pit_snapshot("trade_cal", &cutoff, &cfg)?;
        let (stock_basic, stock_basic_identity, stock_basic_observed_micros) =
            full_pit_snapshot("stock_basic", &cutoff, &cfg)?;
        let metadata = instrument_metadata(&stock_basic, instruments)?;
        let axes = resolved_account_axes(
            &trade_cal,
            &metadata,
            instruments,
            window,
            warmup_span,
            maximum_dates,
            maximum_cells,
        )?;
        let dates = axes.dates;
        let warmup_dates = axes.warmup_dates;
        let predecessor_date = axes.predecessor_date;
        let cells = checked_data_mul(dates.len(), instruments.len(), "market D*N")?;
        let warmup_cells = checked_data_mul(warmup_dates.len(), instruments.len(), "market W*N")?;
        let numeric_cell_bytes = checked_data_add(
            checked_data_mul(6, std::mem::size_of::<Option<f64>>(), "numeric channels")?,
            std::mem::size_of::<TradableState>(),
            "market cell channels",
        )?;
        let requested_heap_bytes = [
            checked_data_mul(cells, numeric_cell_bytes, "market requested cells")?,
            checked_data_mul(
                warmup_cells,
                3 * std::mem::size_of::<Option<f64>>(),
                "market warmup cells",
            )?,
            checked_data_mul(
                instruments.len(),
                2 * std::mem::size_of::<Option<f64>>(),
                "market predecessor cells",
            )?,
        ]
        .into_iter()
        .try_fold(0usize, |total, value| {
            checked_data_add(total, value, "market numeric heap")
        })?;
        if requested_heap_bytes > allocation_budget_bytes {
            return Err(DataError::ResourceLimit {
                detail: "account market numeric carriers exceed the derived Data budget".into(),
            });
        }
        let mut latest_observed_micros = trade_cal_observed_micros.max(stock_basic_observed_micros);
        let mut symbols = reserved_data_vec(instruments.len(), "requested symbol roster")?;
        for instrument in instruments {
            symbols.push(
                metadata_for(&metadata, *instrument)
                    .map(|value| value.0.clone())
                    .ok_or_else(|| owner_error(format!("stock_basic lacks {instrument:?}")))?,
            );
        }

        let mut close = reserved_data_vec(cells, "close cells")?;
        let mut previous_close = reserved_data_vec(cells, "previous-close cells")?;
        let mut vwap = reserved_data_vec(cells, "VWAP cells")?;
        let mut raw_amount_cny = reserved_data_vec(cells, "amount cells")?;
        let mut raw_volume_shares = reserved_data_vec(cells, "volume cells")?;
        let mut adjustment_factor = reserved_data_vec(cells, "adjustment cells")?;
        let mut tradable_state = reserved_data_vec(cells, "tradable-state cells")?;
        let mut warmup_close = reserved_data_vec(warmup_cells, "warmup close cells")?;
        let mut warmup_previous_close =
            reserved_data_vec(warmup_cells, "warmup previous-close cells")?;
        let mut warmup_adjustment_factor =
            reserved_data_vec(warmup_cells, "warmup adjustment cells")?;
        let product_capacity = checked_data_add(
            4,
            checked_data_add(
                checked_data_mul(warmup_dates.len(), 2, "warmup products")?,
                checked_data_mul(dates.len(), 4, "requested products")?,
                "dated source products",
            )?,
            "all source products",
        )?;
        let mut source_product_fingerprints =
            reserved_data_vec(product_capacity, "source product roster")?;
        source_product_fingerprints.push(stock_basic_identity);
        source_product_fingerprints.push(trade_cal_identity.clone());

        let code_change_catalog = self.code_change_catalog(source_name).map(AsRef::as_ref);
        let predecessor_ymd = yyyymmdd(predecessor_date);
        let (predecessor_daily, predecessor_identity, predecessor_observed_micros) =
            partition_pit_snapshot("daily", &predecessor_ymd, &cutoff, &cfg, false)?;
        let (predecessor_adj, predecessor_adj_identity, predecessor_adj_observed_micros) =
            partition_pit_snapshot("adj_factor", &predecessor_ymd, &cutoff, &cfg, false)?;
        latest_observed_micros = latest_observed_micros
            .max(predecessor_observed_micros)
            .max(predecessor_adj_observed_micros);
        source_product_fingerprints.push(predecessor_identity);
        source_product_fingerprints.push(predecessor_adj_identity);
        let (predecessor_rows, _) = source_rows_for_symbols_with_catalog(
            &predecessor_daily,
            &symbols,
            &predecessor_ymd,
            code_change_catalog,
        )?;
        let (predecessor_adj_rows, predecessor_adj_fallback) =
            source_rows_for_symbols_with_catalog(
                &predecessor_adj,
                &symbols,
                &predecessor_ymd,
                code_change_catalog,
            )?;
        let mut predecessor_close =
            reserved_data_vec(instruments.len(), "predecessor close owner")?;
        for symbol in &symbols {
            predecessor_close.push(
                source_row(&predecessor_rows, symbol)
                    .and_then(|row| numeric_cell(&predecessor_daily, "close", row)),
            );
        }
        let mut predecessor_adjustment_factor =
            reserved_data_vec(instruments.len(), "predecessor adjustment owner")?;
        for symbol in &symbols {
            predecessor_adjustment_factor.push(
                source_row(&predecessor_adj_rows, symbol)
                    .and_then(|row| numeric_cell(&predecessor_adj, "adj_factor", row)),
            );
        }
        let mut strict_previous_close =
            cloned_data_slice(&predecessor_close, "strict predecessor close scratch")?;
        let mut strict_previous_factor = cloned_data_slice(
            &predecessor_adjustment_factor,
            "strict predecessor adjustment scratch",
        )?;
        let mut strict_previous_adj_fallback: Vec<bool> = symbols
            .iter()
            .map(|symbol| predecessor_adj_fallback.contains(symbol))
            .collect();

        for (is_warmup, date) in warmup_dates
            .iter()
            .map(|date| (true, *date))
            .chain(dates.iter().map(|date| (false, *date)))
        {
            let ymd = yyyymmdd(date);
            let (daily, daily_identity, daily_observed_micros) =
                partition_pit_snapshot("daily", &ymd, &cutoff, &cfg, false)?;
            let (adj, adj_identity, adj_observed_micros) =
                partition_pit_snapshot("adj_factor", &ymd, &cutoff, &cfg, false)?;
            latest_observed_micros = latest_observed_micros
                .max(daily_observed_micros)
                .max(adj_observed_micros);
            source_product_fingerprints.push(daily_identity);
            source_product_fingerprints.push(adj_identity);
            let (daily_rows, _) =
                source_rows_for_symbols_with_catalog(&daily, &symbols, &ymd, code_change_catalog)?;
            let (adj_rows, adj_fallback) =
                source_rows_for_symbols_with_catalog(&adj, &symbols, &ymd, code_change_catalog)?;
            let (suspended, limits) = if is_warmup {
                (Vec::new(), BTreeMap::new())
            } else {
                let (suspend, suspend_identity, suspend_observed_micros) =
                    partition_pit_snapshot("suspend_d", &ymd, &cutoff, &cfg, true)?;
                let (limit, limit_identity, limit_observed_micros) =
                    partition_pit_snapshot("stk_limit", &ymd, &cutoff, &cfg, false)?;
                latest_observed_micros = latest_observed_micros
                    .max(suspend_observed_micros)
                    .max(limit_observed_micros);
                source_product_fingerprints.push(suspend_identity);
                source_product_fingerprints.push(limit_identity);
                let suspended = suspended_symbols_at_close_with_catalog(
                    &suspend,
                    &symbols,
                    &ymd,
                    code_change_catalog,
                )?;
                let limits = resolved_account_limits(&limit, &symbols, &ymd, code_change_catalog)?;
                (suspended, limits)
            };
            for (asset, symbol) in symbols.iter().enumerate() {
                let daily_row = source_row(&daily_rows, symbol);
                let adj_row = source_row(&adj_rows, symbol);
                let c = daily_row.and_then(|row| numeric_cell(&daily, "close", row));
                let p = daily_row.and_then(|row| numeric_cell(&daily, "pre_close", row));
                let factor = adj_row.and_then(|row| numeric_cell(&adj, "adj_factor", row));
                let curr_adj_fallback = adj_fallback.contains(symbol);
                if strict_previous_adj_fallback[asset] != curr_adj_fallback {
                    crate::CodeChangeCatalog::verify_adj_factor_transition_continuity(
                        strict_previous_close[asset],
                        strict_previous_factor[asset],
                        p,
                        factor,
                        &format!("{symbol} on {ymd}"),
                    )?;
                }
                validate_pre_close_transition(
                    p,
                    strict_previous_close[asset],
                    strict_previous_factor[asset],
                    factor,
                    &format!("{symbol} on {ymd}"),
                )?;
                strict_previous_close[asset] = c;
                strict_previous_factor[asset] = factor;
                strict_previous_adj_fallback[asset] = curr_adj_fallback;
                if is_warmup {
                    warmup_close.push(c);
                    warmup_previous_close.push(p);
                    warmup_adjustment_factor.push(factor);
                    continue;
                }
                let amount = daily_row
                    .and_then(|row| numeric_cell(&daily, "amount", row))
                    .map(|value| value * 1000.0);
                let volume = daily_row
                    .and_then(|row| numeric_cell(&daily, "vol", row))
                    .map(|value| value * 100.0);
                let computed_vwap = amount.zip(volume).and_then(|(amount, volume)| {
                    (amount > 0.0 && volume > 0.0).then_some(amount / volume)
                });
                let numeric_day = ymd
                    .parse::<i64>()
                    .map_err(|error| owner_error(format!("bad date: {error}")))?;
                let meta = metadata_for(&metadata, instruments[asset])
                    .expect("instrument metadata resolved");
                let published_limit = limits.get(symbol).copied();
                let state = if numeric_day < meta.3 {
                    TradableState::OutsideParticipation
                } else if crate::legacy::research::factor_state::is_delisted_on(numeric_day, meta.4)
                {
                    TradableState::Delisted
                } else if suspended
                    .binary_search_by(|candidate| candidate.as_str().cmp(symbol))
                    .is_ok()
                {
                    TradableState::Suspended
                } else if let Some((up, down)) = published_limit {
                    if c.is_some_and(|close| up > 0.0 && up.to_bits() == close.to_bits()) {
                        TradableState::LimitUp
                    } else if c.is_some_and(|close| down > 0.0 && down.to_bits() == close.to_bits())
                    {
                        TradableState::LimitDown
                    } else {
                        TradableState::Normal
                    }
                } else {
                    return Err(owner_error(format!(
                        "stk_limit lacks authoritative row for {symbol} on {ymd}"
                    )));
                };
                close.push(c);
                previous_close.push(p);
                vwap.push(computed_vwap);
                raw_amount_cny.push(amount);
                raw_volume_shares.push(volume);
                adjustment_factor.push(factor);
                tradable_state.push(state);
            }
        }
        source_product_fingerprints.sort();
        let source_configuration_fingerprint = source_configuration_fingerprint(
            source_name,
            market_dataset,
            root,
            &authority.contract_fingerprint,
        )?;
        let bound_calendar = self
            .bound_calendar
            .as_ref()
            .ok_or_else(|| owner_error("account market requires one registered bound calendar"))?;
        if bound_calendar.lineage().source() != source_name
            || bound_calendar.lineage().market() != "CN"
            || bound_calendar.lineage().published_at().micros() > research_cutoff_micros
        {
            return Err(owner_error(
                "account calendar lineage differs from the request source/cutoff",
            ));
        }
        let calendar_version = StableCalendarVersion::from_bound(bound_calendar);
        let calendar_fingerprint = calendar_version.content_fingerprint.clone();
        let panel_fingerprint = hash_owner(
            "alfars-account-panel-version-v1",
            &(
                &dates,
                instruments,
                &source_product_fingerprints,
                research_cutoff_micros,
            ),
        )?;
        let source_revision = SourceRevision {
            dataset_key: market_dataset.into(),
            sequence: 0,
            predecessor_fingerprint: None,
            source_schema_major: 1,
            source_schema_minor: 0,
            created_at_micros: latest_observed_micros,
            content_fingerprint: panel_fingerprint.clone(),
        };
        let source_role = "account_market".to_string();
        let source_predecessors = Vec::<SourceRevision>::new();
        let source_lineage_fingerprint = hash_owner(
            "alfars-account-source-lineage-v1",
            &(source_role.as_str(), &source_revision, &source_predecessors),
        )?;
        let source_version = SourceVersion {
            role: source_role,
            current: source_revision,
            predecessors: source_predecessors,
            lineage_fingerprint: source_lineage_fingerprint,
        };
        let panel_fields = vec![
            "close".into(),
            "pre_close".into(),
            "amount".into(),
            "vol".into(),
            "adj_factor".into(),
        ];
        let mut panel_inputs = reserved_data_vec(instruments.len(), "panel input lineage")?;
        for instrument in instruments {
            panel_inputs.push(StablePanelInputVersion {
                instrument: *instrument,
                fields: panel_fields.clone(),
                source: source_version.clone(),
            });
        }
        let mut panel_versions = reserved_data_vec(1, "panel version roster")?;
        panel_versions.push(StablePanelVersion {
            security_code_history: None,
            schema_version: "panel-version.v1".into(),
            market: "CN".into(),
            frequency_code: "1d".into(),
            fields: panel_fields.clone(),
            dates: cloned_data_slice(&dates, "panel dates")?,
            instruments: cloned_data_slice(instruments, "panel instruments")?,
            inputs: panel_inputs,
            as_of_micros: research_cutoff_micros,
            calendar: calendar_version,
            universe: None,
            participation_fingerprint: None,
            price_basis: StablePriceBasis::Raw,
            methodology_version: Some("account-market.v2".into()),
            fingerprint: panel_fingerprint,
        });
        let state_fingerprint = hash_owner("alfars-account-state-v1", &tradable_state)?;
        let mut output = AccountMarketSnapshot {
            source_name: source_name.clone(),
            market_dataset: market_dataset.into(),
            source_configuration_fingerprint,
            source_product_fingerprints,
            research_cutoff_micros,
            calendar_fingerprint,
            predecessor_date,
            predecessor_close,
            predecessor_adjustment_factor,
            warmup_dates,
            warmup_close,
            warmup_previous_close,
            warmup_adjustment_factor,
            dates,
            instruments: cloned_data_slice(instruments, "market output instruments")?,
            close,
            previous_close,
            vwap,
            raw_amount_cny,
            raw_volume_shares,
            adjustment_factor,
            tradable_state,
            panel_versions,
            state_fingerprint,
            deterministic_fingerprint: String::new(),
        };
        output.deterministic_fingerprint = output.computed_fingerprint()?;
        output.validate_owner()?;
        let live_bytes = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
            &output,
            &metadata,
            &symbols,
            &strict_previous_close,
            &strict_previous_factor,
            &panel_fields,
            &source_version,
        ))
        .map_err(|error| owner_error(format!("market owner live-byte accounting: {error}")))?;
        if live_bytes > allocation_budget_bytes {
            return Err(DataError::ResourceLimit {
                detail: format!(
                    "account market owner needs {live_bytes} logical bytes above its {allocation_budget_bytes}-byte Data budget"
                ),
            });
        }
        Ok(output)
    }

    fn account_rule_snapshot_impl(
        &self,
        rule_catalog: &str,
        visibility: &VisibilityCtx,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        market_dataset: &str,
        allocation_budget_bytes: usize,
    ) -> Result<AccountRuleSnapshot, DataError> {
        let research_cutoff_micros = exact_research_cutoff(visibility)?;
        let binding = self
            .rule_catalogs
            .get(rule_catalog)
            .ok_or_else(|| owner_error(format!("unregistered rule catalog {rule_catalog:?}")))?;
        if binding.format != "alfars-cn-cash-equity-rules-v1" {
            return Err(owner_error("account rule catalog format mismatch"));
        }
        let authority = self.account_dataset_authority(market_dataset)?;
        let cutoff = compact_cutoff(research_cutoff_micros)?;
        let cfg = pit_config(&authority.root);
        let (stock_basic, _, _) = full_pit_snapshot("stock_basic", &cutoff, &cfg)?;
        let metadata = instrument_metadata(&stock_basic, instruments)?;
        let csv_bytes = read_regular_nofollow(
            Path::new(&binding.root),
            &binding.relative_path,
            allocation_budget_bytes,
        )?;
        let mut source_documents =
            reserved_data_vec(binding.documents.len(), "rule document roster")?;
        for document in &binding.documents {
            let retained =
                alfars_core::codec::canonical_json::canonical_json_exact_len(&source_documents)
                    .map_err(|error| {
                        owner_error(format!("rule document size accounting: {error}"))
                    })?;
            let remaining = allocation_budget_bytes
                .checked_sub(retained)
                .ok_or_else(|| DataError::ResourceLimit {
                    detail: "account rule document roster exhausted its Data budget".into(),
                })?;
            let bytes = read_regular_nofollow(
                Path::new(&binding.root),
                &document.relative_path,
                remaining,
            )?;
            let digest = sha256_bytes(&bytes);
            if digest != document.sha256 {
                return Err(owner_error(format!(
                    "rule document digest mismatch for {}",
                    document.url
                )));
            }
            source_documents.push((
                document.url.clone(),
                document.sha256.clone(),
                document.relative_path.clone(),
            ));
        }
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(csv_bytes.as_slice());
        let expected = csv::StringRecord::from(vec![
            "venue",
            "security_type",
            "board",
            "effective_from_yyyymmdd",
            "effective_to_yyyymmdd",
            "minimum_order_quantity",
            "order_quantity_increment",
            "odd_lot_sell_only_full_exit",
            "security_resale_availability",
            "sale_proceeds_buying_power",
            "published_at_micros",
            "source_url",
            "source_sha256",
        ]);
        if reader
            .headers()
            .map_err(|error| owner_error(format!("rule CSV header: {error}")))?
            != &expected
        {
            return Err(owner_error(
                "rule CSV header differs from the closed schema",
            ));
        }
        let row_capacity = csv_bytes.iter().filter(|byte| **byte == b'\n').count();
        let mut parsed = reserved_data_vec(row_capacity, "parsed rule rows")?;
        for row in reader.deserialize::<CsvRuleRow>() {
            let row = row.map_err(|error| owner_error(format!("rule CSV row: {error}")))?;
            if row.published_at_micros > research_cutoff_micros {
                continue;
            }
            if !matches!(row.venue.as_str(), "SSE" | "SZSE")
                || row.security_type != "listed_stock"
                || row.security_resale_availability != "NextTradingSession"
                || row.sale_proceeds_buying_power != "SameSession"
                || !source_documents
                    .iter()
                    .any(|(url, digest, _)| url == &row.source_url && digest == &row.source_sha256)
            {
                return Err(owner_error("rule row authority/vocabulary mismatch"));
            }
            let effective_from = parse_yyyymmdd(&row.effective_from_yyyymmdd)?;
            let effective_to = if row.effective_to_yyyymmdd == "null" {
                None
            } else {
                Some(parse_yyyymmdd(&row.effective_to_yyyymmdd)?)
            };
            if effective_to.is_some_and(|end| end <= effective_from) {
                return Err(owner_error(
                    "rule effective interval is not half-open increasing",
                ));
            }
            let key = (
                row.venue.clone(),
                row.security_type.clone(),
                row.board.clone(),
                effective_from,
                row.published_at_micros,
            );
            if parsed.iter().any(|existing: &AccountExecutionRule| {
                existing.venue == key.0
                    && existing.security_type == key.1
                    && existing.board == key.2
                    && existing.effective_from == key.3
                    && existing.published_at_micros == key.4
            }) {
                return Err(owner_error("duplicate rule row key"));
            }
            parsed.push(AccountExecutionRule {
                venue: row.venue,
                security_type: row.security_type,
                board: row.board,
                minimum_order_quantity: row.minimum_order_quantity,
                order_quantity_increment: row.order_quantity_increment,
                odd_lot_sell_only_full_exit: row.odd_lot_sell_only_full_exit,
                security_resale_availability: SecurityResaleAvailability::NextTradingSession,
                sale_proceeds_buying_power: SaleProceedsBuyingPower::SameSession,
                effective_from,
                effective_to,
                published_at_micros: row.published_at_micros,
                source_url: row.source_url,
                source_sha256: row.source_sha256,
            });
        }
        parsed.sort_by(|left, right| {
            (
                &left.venue,
                &left.security_type,
                &left.board,
                left.effective_from,
                left.published_at_micros,
            )
                .cmp(&(
                    &right.venue,
                    &right.security_type,
                    &right.board,
                    right.effective_from,
                    right.published_at_micros,
                ))
        });
        let mut canonical = reserved_data_vec(parsed.len(), "canonical corrected rules")?;
        for group in parsed.chunk_by(|left, right| {
            left.venue == right.venue
                && left.security_type == right.security_type
                && left.board == right.board
                && left.effective_from == right.effective_from
        }) {
            canonical.push(group.last().expect("nonempty correction group").clone());
        }
        for pair in canonical.windows(2) {
            let same_series = pair[0].venue == pair[1].venue
                && pair[0].security_type == pair[1].security_type
                && pair[0].board == pair[1].board;
            if same_series && pair[0].effective_to != Some(pair[1].effective_from) {
                return Err(owner_error(
                    "corrected rule intervals overlap or leave an undeclared gap",
                ));
            }
        }
        for document in &source_documents {
            if !canonical
                .iter()
                .any(|rule| rule.source_url == document.0 && rule.source_sha256 == document.1)
            {
                return Err(owner_error(
                    "configured rule document is not used by any visible canonical rule",
                ));
            }
        }
        source_documents.sort_unstable();
        let cells = checked_data_mul(dates.len(), instruments.len(), "rule D*N")?;
        let minimum_cell_bytes =
            checked_data_mul(cells, std::mem::size_of::<u32>(), "rule cell indices")?;
        if minimum_cell_bytes > allocation_budget_bytes {
            return Err(DataError::ResourceLimit {
                detail: "account rule cell index exceeds its Data budget".into(),
            });
        }
        let rules = canonical;
        let mut cell_rule_indices = reserved_data_vec(cells, "rule cell indices")?;
        for date in dates {
            for instrument in instruments {
                let (_, venue, source_market, _, _) = metadata_for(&metadata, *instrument)
                    .ok_or_else(|| {
                        owner_error("rule axis instrument lacks stock_basic metadata")
                    })?;
                let board = board_name(source_market)?;
                let mut selected: Option<&AccountExecutionRule> = None;
                for rule in &rules {
                    if rule.venue == *venue
                        && rule.board == board
                        && *date >= rule.effective_from
                        && rule.effective_to.is_none_or(|end| *date < end)
                    {
                        match selected {
                            None => selected = Some(rule),
                            Some(previous)
                                if rule.published_at_micros > previous.published_at_micros =>
                            {
                                selected = Some(rule)
                            }
                            Some(previous)
                                if rule.published_at_micros == previous.published_at_micros
                                    && rule != previous =>
                            {
                                return Err(owner_error("same-time differing rule corrections"));
                            }
                            _ => {}
                        }
                    }
                }
                let selected = selected.ok_or_else(|| {
                    owner_error(format!(
                        "no effective rule for {venue}/{board} on {}",
                        yyyymmdd(*date)
                    ))
                })?;
                let index = rules
                    .iter()
                    .position(|rule| rule == selected)
                    .expect("selected canonical rule is retained");
                cell_rule_indices.push(index as u32);
            }
        }
        let catalog_configuration_fingerprint = hash_owner(
            "alfars-account-rule-config-v1",
            &(
                &binding.name,
                &binding.format,
                &binding.relative_path,
                &binding.documents,
            ),
        )?;
        let catalog_content_fingerprint = hash_owner(
            "alfars-account-rule-content-v1",
            &(sha256_bytes(&csv_bytes), &source_documents),
        )?;
        let mut output = AccountRuleSnapshot {
            rule_catalog: rule_catalog.into(),
            catalog_format: "alfars-account-rule-catalog-v1".into(),
            catalog_configuration_fingerprint,
            catalog_content_fingerprint,
            research_cutoff_micros,
            dates: cloned_data_slice(dates, "rule output dates")?,
            instruments: cloned_data_slice(instruments, "rule output instruments")?,
            rules,
            cell_rule_indices,
            source_documents,
            deterministic_fingerprint: String::new(),
        };
        output.deterministic_fingerprint = output.computed_fingerprint()?;
        output.validate_owner()?;
        let live_bytes = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
            &csv_bytes, &parsed, &metadata, &output,
        ))
        .map_err(|error| owner_error(format!("rule owner size accounting: {error}")))?;
        if live_bytes > allocation_budget_bytes {
            return Err(DataError::ResourceLimit {
                detail: format!(
                    "account rule construction needs {live_bytes} logical bytes above its {allocation_budget_bytes}-byte Data budget"
                ),
            });
        }
        Ok(output)
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn real_account_test_owners(
    anchor: &str,
    warmup_span: usize,
) -> (AccountMarketSnapshot, AccountRuleSnapshot) {
    use super::LegacyExecutionEnvExt;
    use std::sync::OnceLock;

    static OWNERS: OnceLock<(AccountMarketSnapshot, AccountRuleSnapshot)> = OnceLock::new();
    let owners = OWNERS.get_or_init(|| {
        let fixture = crate::testkit::tushare_daily_two_symbols_window(
            anchor,
            alfars_core::time::Date::from_civil(2026, 8, 3).expect("valid real start"), // policy: allow-expect
            alfars_core::time::Date::from_civil(2026, 8, 5).expect("valid real end"), // policy: allow-expect
            Some(3),
        );
        let mut instruments = fixture
            .symbols
            .iter()
            .map(|symbol| crate::storage::sources::stable_instrument_id(symbol))
            .collect::<Vec<_>>();
        instruments.sort_unstable();
        let cutoff = fixture.as_of;
        let visibility = alfars_core::time::VisibilityCtx::Research(
            alfars_core::time::ResearchCtx::new(alfars_core::time::ResearchCutoff::at(cutoff), 0),
        );
        let market = fixture
            .env
            .account_market_snapshot(
                "stock_1d",
                fixture.window,
                &visibility,
                &instruments,
                warmup_span,
                10_000,
                20_000,
                256 * 1024 * 1024,
            )
            .unwrap_or_else(|error| panic!("{anchor}: account market owner: {error:?}"));
        let rules = fixture
            .env
            .account_rule_snapshot(
                "cn_cash_equity_v1",
                &visibility,
                &market.dates,
                &market.instruments,
                "stock_1d",
                256 * 1024 * 1024,
            )
            .unwrap_or_else(|error| panic!("{anchor}: account rule owner: {error:?}"));
        (market, rules)
    });
    owners.clone()
}

#[cfg(test)]
pub fn real_corporate_action_account_test_owners(
    anchor: &str,
) -> (AccountMarketSnapshot, AccountRuleSnapshot) {
    use super::LegacyExecutionEnvExt;
    use std::sync::OnceLock;

    static OWNERS: OnceLock<(AccountMarketSnapshot, AccountRuleSnapshot)> = OnceLock::new();
    let owners = OWNERS.get_or_init(|| {
        let date =
            alfars_core::time::Date::from_civil(2024, 6, 14).expect("valid corporate-action date"); // policy: allow-expect
        let fixture = crate::testkit::tushare_daily_symbols_window(
            anchor,
            date,
            date,
            Some(1),
            &["600406.SH", "000002.SZ"],
        );
        let mut instruments = fixture
            .symbols
            .iter()
            .map(|symbol| crate::storage::sources::stable_instrument_id(symbol))
            .collect::<Vec<_>>();
        instruments.sort_unstable();
        let cutoff = fixture.as_of;
        let visibility = alfars_core::time::VisibilityCtx::Research(
            alfars_core::time::ResearchCtx::new(alfars_core::time::ResearchCutoff::at(cutoff), 0),
        );
        let market = fixture
            .env
            .account_market_snapshot(
                "stock_1d",
                fixture.window,
                &visibility,
                &instruments,
                0,
                8,
                16,
                256 * 1024 * 1024,
            )
            .unwrap_or_else(|error| panic!("{anchor}: corporate-action market owner: {error:?}"));
        let rules = fixture
            .env
            .account_rule_snapshot(
                "cn_cash_equity_v1",
                &visibility,
                &market.dates,
                &market.instruments,
                "stock_1d",
                256 * 1024 * 1024,
            )
            .unwrap_or_else(|error| panic!("{anchor}: corporate-action rule owner: {error:?}"));
        (market, rules)
    });
    owners.clone()
}

/// Quarantined execution extension trait on [`crate::Master`] (ADR-008 Stage 3).
pub trait LegacyExecutionMasterExt {
    fn account_execution_rule_at<'a>(
        id: &InstrumentId,
        at: alfars_core::time::Timestamp,
        rules: &'a AccountRuleSnapshot,
    ) -> Result<&'a AccountExecutionRule, DataError>;
}

impl LegacyExecutionMasterExt for crate::Master {
    fn account_execution_rule_at<'a>(
        id: &InstrumentId,
        at: alfars_core::time::Timestamp,
        rules: &'a AccountRuleSnapshot,
    ) -> Result<&'a AccountExecutionRule, DataError> {
        const DAY_MICROS: u64 = 86_400_000_000;
        let date = TradingDate::from_days(at.micros() / DAY_MICROS);
        let date_index = rules
            .dates
            .binary_search(&date)
            .map_err(|_| DataError::Internal {
                reason: "account rule query date is absent from the frozen owner".into(),
            })?;
        let asset_index = rules
            .instruments
            .binary_search(id)
            .map_err(|_| DataError::Internal {
                reason: "account rule query instrument is absent from the frozen owner".into(),
            })?;
        rules.rule_at(date_index, asset_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    fn authentic_rule_catalog_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets/rules/cn_cash_equity_v1/cn_cash_equity_v1.csv")
    }

    #[cfg(windows)]
    fn copy_authentic_rule_catalog(destination: &Path) -> Vec<u8> {
        let source = authentic_rule_catalog_path();
        let bytes = std::fs::read(&source).expect("read authentic repository rule catalog");
        std::fs::copy(&source, destination).expect("copy authentic repository rule catalog");
        bytes
    }

    #[cfg(windows)]
    fn windows_symlink_created(result: io::Result<()>, case: &str) -> bool {
        const ERROR_PRIVILEGE_NOT_HELD: i32 = 1314;

        match result {
            Ok(()) => true,
            Err(error) if error.raw_os_error() == Some(ERROR_PRIVILEGE_NOT_HELD) => {
                eprintln!(
                    "{case}: skipped only because Windows denied symbolic-link privilege ({error})"
                );
                false
            }
            Err(error) => panic!("{case}: symbolic-link creation failed unexpectedly: {error}"),
        }
    }

    #[cfg(windows)]
    #[test]
    fn data_account_rule_catalog_windows_nofollow_real_fs() {
        use std::os::windows::fs::{symlink_dir, symlink_file};

        assert!(windows_volume_or_share_root(Path::new(r"C:\")));
        assert!(windows_volume_or_share_root(Path::new(r"\\server\share\")));
        assert!(windows_volume_or_share_root(Path::new(r"\\?\C:\")));
        assert!(windows_volume_or_share_root(Path::new(
            r"\\?\UNC\server\share\"
        )));
        assert!(!windows_volume_or_share_root(Path::new(r"C:\catalog")));
        assert!(!windows_volume_or_share_root(Path::new(r"\\?\GLOBALROOT\")));
        assert!(!windows_volume_or_share_root(Path::new(r"\\.\GLOBALROOT\")));
        for admitted in [
            r"catalog",
            r"C:\catalog",
            r"\\server\share\catalog",
            r"\\?\C:\catalog",
            r"\\?\UNC\server\share\catalog",
        ] {
            validate_windows_rule_catalog_root(Path::new(admitted)).unwrap();
        }
        for rejected in [
            "",
            r"C:catalog",
            r"\catalog",
            r"\\?\GLOBALROOT\Device\catalog",
            r"\\.\GLOBALROOT\Device\catalog",
            r"C:\catalog:rules",
        ] {
            assert!(
                validate_windows_rule_catalog_root(Path::new(rejected)).is_err(),
                "Windows rule-catalog root {rejected:?} must reject before ambient I/O"
            );
        }

        let temp = tempfile::tempdir().expect("create Windows rule-catalog temp directory");
        let root = temp.path().join("catalog");
        let nested = root.join("nested");
        std::fs::create_dir_all(&nested).expect("create nested rule-catalog directory");
        let catalog = nested.join("catalog.csv");
        let expected = copy_authentic_rule_catalog(&catalog);

        assert_eq!(
            read_regular_nofollow(&root, "nested/catalog.csv", expected.len())
                .expect("read authentic catalog through capability handles"),
            expected
        );

        let volume_root = temp
            .path()
            .ancestors()
            .find(|ancestor| windows_volume_or_share_root(ancestor))
            .expect("temporary catalog has a Windows volume/share root");
        let relative_from_volume = catalog
            .strip_prefix(volume_root)
            .expect("catalog stays beneath its Windows volume/share root")
            .to_str()
            .expect("temporary catalog path is UTF-8");
        assert_eq!(
            read_regular_nofollow(volume_root, relative_from_volume, expected.len())
                .expect("read authentic catalog from an acquired volume/share root"),
            expected
        );

        let relative_temp = tempfile::Builder::new()
            .prefix("account-rule-relative-root-")
            .tempdir_in(".")
            .expect("create single-component relative rule-catalog root");
        let relative_catalog = relative_temp.path().join("catalog.csv");
        let relative_expected = copy_authentic_rule_catalog(&relative_catalog);
        let relative_root = Path::new(
            relative_temp
                .path()
                .file_name()
                .expect("relative rule-catalog root has a basename"),
        );
        assert_eq!(
            read_regular_nofollow(relative_root, "catalog.csv", relative_expected.len())
                .expect("read authentic catalog from a single-component relative root"),
            relative_expected
        );
        assert!(matches!(
            read_regular_nofollow(&root, "nested/catalog.csv", expected.len() - 1),
            Err(DataError::ResourceLimit { .. })
        ));
        assert!(read_regular_nofollow(&root, "nested/missing.csv", expected.len()).is_err());
        assert!(read_regular_nofollow(&root, "nested", expected.len()).is_err());
        assert!(read_regular_nofollow(&root, "../catalog.csv", expected.len()).is_err());

        // NUL names a Windows device, while ':' selects an alternate data
        // stream. Neither may be interpreted as a declared catalog file.
        assert!(read_regular_nofollow(&root, "NUL", expected.len()).is_err());
        let ads_error =
            read_regular_nofollow(&root, "nested/catalog.csv:rules", expected.len()).unwrap_err();
        assert!(ads_error.to_string().contains("alternate stream"));

        let outside = temp.path().join("outside");
        std::fs::create_dir(&outside).expect("create outside sentinel directory");
        let outside_file = outside.join("sentinel.csv");
        let outside_bytes = copy_authentic_rule_catalog(&outside_file);

        let root_link = temp.path().join("catalog-root-link");
        if windows_symlink_created(
            symlink_dir(&outside, &root_link),
            "data_account_rule_catalog_windows_nofollow_real_fs root",
        ) {
            assert!(
                read_regular_nofollow(&root_link, "sentinel.csv", outside_bytes.len()).is_err()
            );
        }

        let intermediate_link = root.join("outside-directory-link");
        if windows_symlink_created(
            symlink_dir(&outside, &intermediate_link),
            "data_account_rule_catalog_windows_nofollow_real_fs intermediate",
        ) {
            assert!(
                read_regular_nofollow(
                    &root,
                    "outside-directory-link/sentinel.csv",
                    outside_bytes.len()
                )
                .is_err()
            );
        }

        let final_link = root.join("outside-file-link.csv");
        if windows_symlink_created(
            symlink_file(&outside_file, &final_link),
            "data_account_rule_catalog_windows_nofollow_real_fs final",
        ) {
            assert!(
                read_regular_nofollow(&root, "outside-file-link.csv", outside_bytes.len()).is_err()
            );
        }
        assert_eq!(
            std::fs::read(&outside_file).expect("re-read outside sentinel"),
            outside_bytes,
            "no-follow failures must not alter the outside authentic document"
        );
    }

    #[cfg(windows)]
    #[test]
    fn data_account_rule_catalog_windows_hardlink_rejects() {
        let temp = tempfile::tempdir().expect("create Windows hard-link temp directory");
        let root = temp.path().join("catalog");
        std::fs::create_dir(&root).expect("create rule-catalog directory");
        let catalog = root.join("catalog.csv");
        let expected = copy_authentic_rule_catalog(&catalog);
        let alias = root.join("catalog-alias.csv");
        std::fs::hard_link(&catalog, &alias).expect("create authentic catalog hard link");

        assert!(read_regular_nofollow(&root, "catalog.csv", expected.len()).is_err());
        assert!(read_regular_nofollow(&root, "catalog-alias.csv", expected.len()).is_err());
        assert_eq!(
            std::fs::read(&catalog).expect("re-read hard-linked authentic catalog"),
            expected
        );
    }

    #[cfg(windows)]
    #[test]
    fn data_account_rule_catalog_windows_concurrent_change_rejects() {
        let temp = tempfile::tempdir().expect("create Windows concurrent-change temp directory");
        let root = temp.path().join("catalog");
        std::fs::create_dir(&root).expect("create rule-catalog directory");
        let catalog = root.join("catalog.csv");
        let expected = copy_authentic_rule_catalog(&catalog);
        let writer_path = catalog.clone();
        let shortened_length = u64::try_from(expected.len() - 1).expect("catalog length fits u64");

        let result = read_regular_nofollow_windows_with_hook(
            &root,
            "catalog.csv",
            expected.len(),
            move || {
                std::thread::spawn(move || {
                    let file = std::fs::OpenOptions::new()
                        .write(true)
                        .open(&writer_path)
                        .expect("open authentic catalog copy for concurrent truncation");
                    file.set_len(shortened_length)
                        .expect("truncate authentic catalog copy after metadata snapshot");
                })
                .join()
                .expect("concurrent catalog writer joins");
                Ok(())
            },
        );
        assert!(
            result.is_err(),
            "a catalog truncated after its metadata snapshot must reject"
        );
    }

    #[test]
    fn data_account_symbol_resolver_uses_exact_pit_authority() {
        let fixture = crate::testkit::tushare_daily_two_symbols_window(
            "data_account_symbol_resolver_uses_exact_pit_authority",
            alfars_core::time::Date::from_civil(2026, 8, 3).expect("valid real start"), // policy: allow-expect
            alfars_core::time::Date::from_civil(2026, 8, 5).expect("valid real end"), // policy: allow-expect
            Some(3),
        );
        let mut expected = ["600000.SH", "000001.SZ"]
            .iter()
            .map(|symbol| {
                (
                    crate::storage::sources::stable_instrument_id(symbol),
                    (*symbol).to_string(),
                )
            })
            .collect::<Vec<_>>();
        expected.sort_unstable_by(|left, right| right.0.cmp(&left.0));
        let instruments = expected
            .iter()
            .map(|(instrument, _)| *instrument)
            .collect::<Vec<_>>();
        assert!(instruments.windows(2).all(|pair| pair[0] > pair[1]));
        let unconfigured = crate::storage::sources::stable_instrument_id("600000.SH");
        assert!(
            !fixture.env.symbol_ids.contains_key(&unconfigured.as_u64()),
            "600000.SH must be resolved from stock_basic, not config declarations"
        );
        let cutoff = alfars_core::time::Timestamp::from_civil_utc(2026, 8, 27, 23, 59, 59, 999_999)
            .expect("valid research cutoff");
        let visibility = alfars_core::time::VisibilityCtx::Research(
            alfars_core::time::ResearchCtx::new(alfars_core::time::ResearchCutoff::at(cutoff), 0),
        );
        let mut expected_lookup = instruments
            .iter()
            .enumerate()
            .map(|(ordinal, instrument)| (*instrument, ordinal))
            .collect::<Vec<_>>();
        expected_lookup.sort_unstable_by_key(|(instrument, _)| *instrument);
        let exact_owned_cap = 2 * std::mem::size_of::<Vec<()>>()
            + expected.len()
                * (std::mem::size_of::<InstrumentId>()
                    + std::mem::size_of::<String>()
                    + 9
                    + std::mem::size_of::<InstrumentId>()
                    + std::mem::size_of::<usize>());
        assert!(exact_owned_cap > 1);

        // `stock_basic` is a nonempty real Arrow decoder result (both
        // requested rows must be found below).  Success at exactly the two
        // alfars-owned roster carriers proves decoder output is excluded
        // from the task cap, as required by CR-090 §7.
        let bindings = fixture
            .env
            .resolve_account_instrument_symbols(
                "stock_1d",
                &visibility,
                &instruments,
                exact_owned_cap,
            )
            .expect("authoritative ordered stock_basic bindings");
        assert_eq!(bindings, expected);
        assert!(bindings.iter().all(|(instrument, symbol)| {
            valid_cn_equity_symbol(symbol)
                && crate::storage::sources::stable_instrument_id(symbol) == *instrument
        }));

        let duplicate_axis = [instruments[0], instruments[0]];
        assert!(matches!(
            fixture.env.resolve_account_instrument_symbols(
                "stock_1d",
                &visibility,
                &duplicate_axis,
                exact_owned_cap,
            ),
            Err(DataError::Internal { .. })
        ));
        assert!(matches!(
            fixture.env.resolve_account_instrument_symbols(
                "stock_1d",
                &visibility,
                &instruments,
                exact_owned_cap - 1,
            ),
            Err(DataError::ResourceLimit { .. })
        ));
        assert!(
            fixture
                .env
                .resolve_account_instrument_symbols(
                    "stock_1d",
                    &alfars_core::time::VisibilityCtx::Prod(alfars_core::time::ProdCtx),
                    &instruments,
                    exact_owned_cap,
                )
                .is_err()
        );
        assert!(
            fixture
                .env
                .resolve_account_instrument_symbols(
                    "unknown-account-dataset",
                    &visibility,
                    &instruments,
                    exact_owned_cap,
                )
                .is_err()
        );
    }

    #[test]
    fn data_account_market_rule_owner_real_data_correction_restart() {
        let (market, rules) = real_account_test_owners(
            "data_account_market_rule_owner_real_data_correction_restart",
            3,
        );
        market.validate_owner().expect("market owner validates");
        rules.validate_owner().expect("rule owner validates");
        assert_eq!(AccountMarketSnapshot::codec(), "alfars-account-market-v2");
        assert_eq!(market.predecessor_close.len(), market.instruments.len());
        assert_eq!(
            market.predecessor_adjustment_factor.len(),
            market.instruments.len()
        );
        assert_eq!(
            market.warmup_adjustment_factor.len(),
            market.warmup_dates.len() * market.instruments.len()
        );
        let market_bytes = serde_json::to_vec(&market).expect("market owner encoding");
        let rules_bytes = serde_json::to_vec(&rules).expect("rule owner encoding");
        let reopened_market: AccountMarketSnapshot =
            serde_json::from_slice(&market_bytes).expect("market owner reopen");
        let reopened_rules: AccountRuleSnapshot =
            serde_json::from_slice(&rules_bytes).expect("rule owner reopen");
        assert_eq!(market, reopened_market);
        assert_eq!(rules, reopened_rules);

        let mut broken_predecessor = market.clone();
        let first_requested = 0;
        broken_predecessor.previous_close[first_requested] = broken_predecessor.previous_close
            [first_requested]
            .map(|value| f64::from_bits(value.to_bits() + 1));
        broken_predecessor.deterministic_fingerprint = broken_predecessor
            .computed_fingerprint()
            .expect("recompute tampered owner identity");
        assert!(broken_predecessor.validate_owner().is_err());

        let (corporate_market, corporate_rules) = real_corporate_action_account_test_owners(
            "data_account_market_rule_owner_real_data_correction_restart_600406",
        );
        corporate_market
            .validate_owner()
            .expect("authentic corporate-action market owner validates globally");
        corporate_rules
            .validate_owner()
            .expect("authentic corporate-action rule owner validates");
        let corporate_id = crate::storage::sources::stable_instrument_id("600406.SH");
        let asset = corporate_market
            .instruments
            .iter()
            .position(|instrument| instrument == &corporate_id)
            .expect("600406.SH is retained on the real owner axis");
        assert_eq!(
            alfars_core::time::Date::try_from(corporate_market.predecessor_date).ok(),
            alfars_core::time::Date::from_civil(2024, 6, 13)
        );
        assert_eq!(corporate_market.predecessor_close[asset], Some(24.14));
        assert_eq!(
            corporate_market.predecessor_adjustment_factor[asset],
            Some(49.38)
        );
        assert_eq!(corporate_market.previous_close[asset], Some(23.60));
        assert_eq!(corporate_market.adjustment_factor[asset], Some(50.5099));
        let boundary_cells = corporate_market
            .portfolio_market_boundary_cells()
            .expect("authentic Portfolio boundary projection");
        assert_eq!(boundary_cells.len(), corporate_market.instruments.len());
        assert!(boundary_cells[asset].has_corporate_action_lineage_change());
        assert!(!boundary_cells[asset].has_unknown_lineage());
        assert!(!boundary_cells[asset].is_terminal());
        let unaffected = usize::from(asset == 0);
        assert!(!boundary_cells[unaffected].has_corporate_action_lineage_change());
        assert!(!boundary_cells[unaffected].has_unknown_lineage());
        assert!(!boundary_cells[unaffected].is_terminal());
        assert_ne!(
            corporate_market.predecessor_close[asset].map(f64::to_bits),
            corporate_market.previous_close[asset].map(f64::to_bits),
            "the source discontinuity is real rather than a same-lineage fixture"
        );

        let fixture = crate::testkit::tushare_daily_two_symbols_window(
            "data_account_market_rule_owner_real_data_correction_restart_boundary",
            alfars_core::time::Date::from_civil(2026, 8, 3).expect("valid real start"), // policy: allow-expect
            alfars_core::time::Date::from_civil(2026, 8, 5).expect("valid real end"), // policy: allow-expect
            Some(3),
        );
        let mut instruments = fixture
            .symbols
            .iter()
            .map(|symbol| crate::storage::sources::stable_instrument_id(symbol))
            .collect::<Vec<_>>();
        instruments.sort_unstable();
        let before = TradingDate::from_days(u64::from(
            alfars_core::time::Date::from_civil(2026, 7, 3)
                .expect("valid pre-boundary date")
                .days(),
        ));
        let boundary = TradingDate::from_days(u64::from(
            alfars_core::time::Date::from_civil(2026, 7, 6)
                .expect("valid boundary date")
                .days(),
        ));
        let boundary_visibility =
            alfars_core::time::VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
                alfars_core::time::ResearchCutoff::at(fixture.as_of),
                0,
            ));
        let boundary_rules = fixture
            .env
            .account_rule_snapshot(
                "cn_cash_equity_v1",
                &boundary_visibility,
                &[before, boundary],
                &instruments,
                "stock_1d",
                256 * 1024 * 1024,
            )
            .expect("real half-open rule boundary owner");
        for asset in 0..instruments.len() {
            let old = boundary_rules.rule_at(0, asset).expect("pre-boundary rule");
            let new = boundary_rules.rule_at(1, asset).expect("boundary rule");
            assert_eq!(old.effective_to, Some(boundary));
            assert_eq!(new.effective_from, boundary);
            assert_ne!(old.source_sha256, new.source_sha256);
        }
    }

    #[test]
    fn portfolio_t4_corporate_action_terminal_fail_closed() {
        fn validate_then_publish(
            publications: &std::cell::Cell<usize>,
            instrument: InstrumentId,
            boundary: PortfolioMarketBoundaryCell,
            held: bool,
            pending: bool,
            targeted: bool,
        ) -> Result<(), alfars_contracts::legacy::portfolio_t4_dto::PortfolioError> {
            crate::executor::portfolio_t4::validate_market_boundary_effect(
                instrument, boundary, held, pending, targeted,
            )?;
            publications.set(publications.get() + 1);
            Ok(())
        }

        let (market, rules) = real_corporate_action_account_test_owners(
            "portfolio_t4_corporate_action_terminal_fail_closed_600406",
        );
        market
            .validate_owner()
            .expect("authentic corporate-action market owner validates");
        rules
            .validate_owner()
            .expect("authentic corporate-action rule owner validates");
        let tick_root =
            crate::testkit::require_tick_root("portfolio_t4_corporate_action_terminal_fail_closed");
        assert!(
            !tick_root.join("20240614").exists(),
            "the authentic 2024-06-14 boundary has no same-date registered tick partition"
        );
        let boundaries = market
            .portfolio_market_boundary_cells()
            .expect("authentic corporate-action boundary projection");
        let corporate_id = crate::storage::sources::stable_instrument_id("600406.SH");
        let corporate_asset = market
            .instruments
            .iter()
            .position(|instrument| *instrument == corporate_id)
            .expect("600406.SH is retained on the authentic owner axis");
        let unaffected_id = crate::storage::sources::stable_instrument_id("000002.SZ");
        let unaffected_asset = market
            .instruments
            .iter()
            .position(|instrument| *instrument == unaffected_id)
            .expect("000002.SZ is retained on the authentic owner axis");
        let corporate_boundary = boundaries[corporate_asset];
        let unaffected_boundary = boundaries[unaffected_asset];

        // Correctness anchor: the adjustment-lineage discontinuity comes from
        // the authentic 2024-06-13 -> 2024-06-14 Tushare owner, not a mutation.
        assert_eq!(corporate_boundary.previous_adjustment_factor, Some(49.38));
        assert_eq!(corporate_boundary.current_adjustment_factor, Some(50.5099));
        assert!(corporate_boundary.has_corporate_action_lineage_change());
        assert!(!corporate_boundary.has_unknown_lineage());
        assert!(!unaffected_boundary.has_corporate_action_lineage_change());
        assert!(!unaffected_boundary.has_unknown_lineage());

        let affected_routes = [
            ("held", true, false, false),
            ("pending", false, true, false),
            ("targeted", false, false, true),
        ];
        let publications = std::cell::Cell::new(0);
        for (route, held, pending, targeted) in affected_routes {
            assert_eq!(
                validate_then_publish(
                    &publications,
                    corporate_id,
                    corporate_boundary,
                    held,
                    pending,
                    targeted,
                ),
                Err(
                    alfars_contracts::legacy::portfolio_t4_dto::PortfolioError::SemanticsUndefined {
                        instrument: corporate_id,
                    }
                ),
                "authentic changed lineage must reject the {route} route"
            );
            assert_eq!(
                publications.get(),
                0,
                "the {route} rejection must precede successor publication"
            );
        }

        validate_then_publish(
            &publications,
            corporate_id,
            corporate_boundary,
            false,
            false,
            false,
        )
        .expect("an authentic changed-lineage zero-state union name remains admissible");
        assert_eq!(publications.get(), 1);

        for (route, held, pending, targeted) in affected_routes {
            validate_then_publish(
                &publications,
                unaffected_id,
                unaffected_boundary,
                held,
                pending,
                targeted,
            )
            .unwrap_or_else(|error| {
                panic!("the authentic unaffected {route} route must continue: {error:?}")
            });
        }
        assert_eq!(publications.get(), 4);

        // Internal regression/lower-bound anchor: there is no authentic
        // terminal row in this two-name window.  Preserve every authentic
        // 000002.SZ boundary field and change only its tradable state so the
        // terminal-only branch is pinned without fabricating market rows or fills.
        let terminal_boundary = PortfolioMarketBoundaryCell {
            tradable_state: TradableState::Delisted,
            ..unaffected_boundary
        };
        assert_eq!(
            terminal_boundary.previous_adjustment_factor,
            unaffected_boundary.previous_adjustment_factor
        );
        assert_eq!(
            terminal_boundary.current_adjustment_factor,
            unaffected_boundary.current_adjustment_factor
        );
        assert!(terminal_boundary.is_terminal());
        assert_eq!(
            validate_then_publish(
                &publications,
                unaffected_id,
                terminal_boundary,
                true,
                false,
                false,
            ),
            Err(
                alfars_contracts::legacy::portfolio_t4_dto::PortfolioError::SemanticsUndefined {
                    instrument: unaffected_id,
                }
            )
        );
        assert_eq!(
            publications.get(),
            4,
            "terminal rejection must precede successor publication"
        );
    }

    #[test]
    #[ignore = "inspect genuine calendar versions when account fixtures lack venue history"]
    fn data_account_calendar_pit_coverage_real_data() {
        let fixture = crate::testkit::tushare_daily_two_symbols_three_days(
            "data_account_calendar_pit_coverage_real_data",
        );
        let root =
            crate::testkit::require_tushare_root("data_account_calendar_pit_coverage_real_data");
        let cfg = pit_config(root.to_str().unwrap());
        let historical =
            alfars_core::time::Timestamp::from_civil_utc(2026, 8, 27, 23, 59, 59, 999_999).unwrap();
        for at in [historical, fixture.as_of] {
            let cutoff = compact_cutoff(at.micros()).unwrap();
            let (batch, identity, observed) =
                full_pit_snapshot("trade_cal", &cutoff, &cfg).expect("authentic PIT calendar");
            let mut venues = std::collections::BTreeMap::<String, usize>::new();
            for row in 0..batch.num_rows() {
                let venue =
                    crate::legacy::research::universe::cell_str(&batch, "exchange", row).unwrap();
                *venues.entry(venue).or_default() += 1;
            }
            println!(
                "calendar cutoff={cutoff}, observed={observed}, identity={identity:?}, venue_rows={venues:?}"
            );
            for venue in ["SSE", "SZSE"] {
                println!(
                    "calendar {venue} open projection: {:?}",
                    open_calendar_dates(&batch, venue).map(|dates| dates.len())
                );
            }
        }
    }

    #[test]
    fn data_account_market_unit_and_warmup_exact() {
        let (market, _) = real_account_test_owners("data_account_market_unit_and_warmup_exact", 3);
        assert_eq!(market.warmup_dates.len(), 3);
        for ((amount, volume), vwap) in market
            .raw_amount_cny
            .iter()
            .zip(&market.raw_volume_shares)
            .zip(&market.vwap)
        {
            assert_eq!(
                amount.zip(*volume).map(|(amount, volume)| amount / volume),
                *vwap
            );
        }
        let root =
            crate::testkit::require_tushare_root("data_account_market_unit_and_warmup_exact");
        let cutoff = compact_cutoff(market.research_cutoff_micros).expect("owner cutoff");
        let (stock_basic, _, _) = full_pit_snapshot(
            "stock_basic",
            &cutoff,
            &pit_config(root.to_str().expect("UTF-8 Tushare root")),
        )
        .expect("PIT stock_basic");
        let former_hs300 = crate::storage::sources::stable_instrument_id("601989.SH");
        let metadata = instrument_metadata(&stock_basic, std::slice::from_ref(&former_hs300))
            .expect("stock metadata");
        let row = metadata_for(&metadata, former_hs300)
            .expect("numeric list_date must retain delisted 601989.SH");
        assert_eq!(row.0, "601989.SH");
        assert_eq!(row.3, 20091216);
        assert_eq!(row.4, Some(20250905));
        assert!(!crate::legacy::research::factor_state::is_delisted_on(
            20250904, row.4
        ));
        assert!(crate::legacy::research::factor_state::is_delisted_on(
            20250905, row.4
        ));
        assert!(crate::legacy::research::factor_state::is_delisted_on(
            20250908, row.4
        ));

        // Venue equality is scoped to the exact predecessor/warmup/requested
        // interval.  Differences elsewhere in history are irrelevant, while
        // one missing requested session is a hard rejection.
        let td = |year, month, day| {
            TradingDate::from_days(u64::from(
                alfars_core::time::Date::from_civil(year, month, day)
                    .expect("valid calendar fixture date")
                    .days(),
            ))
        };
        let instrument = market.instruments[0];
        let window = alfars_core::time::DateRange::new(
            alfars_core::time::Date::from_civil(2026, 8, 3).expect("valid start"),
            alfars_core::time::Date::from_civil(2026, 8, 5).expect("valid end"),
        )
        .expect("valid venue window");
        let sse = select_account_axes(
            &[
                td(2020, 1, 2),
                td(2026, 7, 31),
                td(2026, 8, 3),
                td(2026, 8, 4),
                td(2026, 8, 5),
            ],
            window,
            0,
            8,
            &[instrument],
            8,
        )
        .expect("SSE interval axes");
        let szse = select_account_axes(
            &[
                td(2019, 1, 2),
                td(2026, 7, 31),
                td(2026, 8, 3),
                td(2026, 8, 4),
                td(2026, 8, 5),
            ],
            window,
            0,
            8,
            &[instrument],
            8,
        )
        .expect("SZSE interval axes with irrelevant older difference");
        let mut resolved = Some(sse);
        merge_account_venue_axes(&mut resolved, szse)
            .expect("different remote history must not affect requested interval");
        let divergent = select_account_axes(
            &[
                td(2026, 7, 30),
                td(2026, 8, 3),
                td(2026, 8, 4),
                td(2026, 8, 5),
            ],
            window,
            0,
            8,
            &[instrument],
            8,
        )
        .expect("individually valid predecessor-divergent venue axes");
        assert!(merge_account_venue_axes(&mut resolved, divergent).is_err());
    }

    #[test]
    fn data_account_rule_catalog_no_default_or_cross_source() {
        let (market, rules) =
            real_account_test_owners("data_account_rule_catalog_no_default_or_cross_source", 3);
        assert_eq!(rules.rule_catalog, "cn_cash_equity_v1");
        assert_eq!(market.source_name, "tushare_daily");
        assert!(rules.source_documents.len() >= 2);

        let mut bad_market = market.clone();
        bad_market.source_product_fingerprints[0].1 = "foreign-role".into();
        assert!(bad_market.validate_owner().is_err());
        let mut bad_rules = rules.clone();
        bad_rules.source_documents[0].1 = "f".repeat(64);
        assert!(bad_rules.validate_owner().is_err());

        let master_source = include_str!("../../schema/master.rs");
        let account_source = include_str!("account_market.rs");
        assert!(account_source.contains("fn account_execution_rule_at"));
        assert!(!master_source.contains("fn rule_set("));
        assert!(!master_source.contains("default_rule"));

        let fixture = crate::testkit::tushare_daily_two_symbols_window(
            "data_account_rule_catalog_no_default_or_cross_source_lane",
            alfars_core::time::Date::from_civil(2026, 8, 3).expect("valid real start"), // policy: allow-expect
            alfars_core::time::Date::from_civil(2026, 8, 5).expect("valid real end"), // policy: allow-expect
            Some(3),
        );
        let mut instruments = fixture
            .symbols
            .iter()
            .map(|symbol| crate::storage::sources::stable_instrument_id(symbol))
            .collect::<Vec<_>>();
        instruments.sort_unstable();
        let research_visibility =
            alfars_core::time::VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
                alfars_core::time::ResearchCutoff::at(fixture.as_of),
                0,
            ));
        let single_day = alfars_core::time::DateRange::new(
            alfars_core::time::Date::from_civil(2026, 8, 3).expect("valid single day"),
            alfars_core::time::Date::from_civil(2026, 8, 3).expect("valid single day"),
        )
        .expect("valid single-session window");
        let axes = fixture
            .env
            .account_market_axes(
                "stock_1d",
                single_day,
                &research_visibility,
                &instruments,
                0,
                8,
                16,
            )
            .expect("bounded calendar search must not consume max_dates");
        assert_eq!(axes.dates.len(), 1);
        assert!(
            fixture
                .env
                .account_market_axes(
                    "stock_1d",
                    fixture.window,
                    &alfars_core::time::VisibilityCtx::Prod(alfars_core::time::ProdCtx),
                    &instruments,
                    0,
                    10,
                    20,
                )
                .is_err()
        );
        assert!(
            fixture
                .env
                .account_market_axes(
                    "unknown-account-dataset",
                    fixture.window,
                    &research_visibility,
                    &instruments,
                    0,
                    10,
                    20,
                )
                .is_err()
        );
    }
}
