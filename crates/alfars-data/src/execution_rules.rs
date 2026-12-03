//! Immutable exchange-rule evidence for portfolio execution.

use crate::{
    AccountExecutionRule, AccountRuleSnapshot, InstrumentId, SaleProceedsBuyingPower,
    SecurityResaleAvailability,
};
use alfars_core::contracts::portfolio_t4::{PortfolioError, PortfolioRuleSnapshotId};
use alfars_core::temporal::TradingDate;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioExecutionRule {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    base_rule_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    venue: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    board: String,
    minimum_order_quantity: u32,
    order_quantity_increment: u32,
    maximum_marketable_order_quantity: u32,
    maximum_auction_order_quantity: u32,
    odd_lot_sell_only_full_exit: bool,
    security_resale_availability: SecurityResaleAvailability,
    sale_proceeds_buying_power: SaleProceedsBuyingPower,
    effective_from: TradingDate,
    effective_to: Option<TradingDate>,
    published_at_micros: u64,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    source_url: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    source_sha256: String,
}

impl PortfolioExecutionRule {
    fn from_account(
        rule: &AccountExecutionRule,
        maximum_marketable_order_quantity: u32,
        maximum_auction_order_quantity: u32,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<Self, PortfolioError> {
        rule.validate()
            .map_err(|error| PortfolioError::SourceMismatch {
                detail: format!("base account execution rule is invalid: {error:?}"),
            })?;
        if maximum_marketable_order_quantity == 0 || maximum_auction_order_quantity == 0 {
            return Err(invalid("T4 per-order quantity maxima must be positive"));
        }
        Ok(Self {
            base_rule_fingerprint: chunk_fingerprint_with_domain_bounded(
                b"alfars.portfolio.base-account-rule\0",
                rule,
                max_artifact_bytes,
                max_task_allocation_bytes,
                "base account execution rule identity",
            )?,
            venue: rule.venue.clone(),
            board: rule.board.clone(),
            minimum_order_quantity: rule.minimum_order_quantity,
            order_quantity_increment: rule.order_quantity_increment,
            maximum_marketable_order_quantity,
            maximum_auction_order_quantity,
            odd_lot_sell_only_full_exit: rule.odd_lot_sell_only_full_exit,
            security_resale_availability: rule.security_resale_availability,
            sale_proceeds_buying_power: rule.sale_proceeds_buying_power,
            effective_from: rule.effective_from,
            effective_to: rule.effective_to,
            published_at_micros: rule.published_at_micros,
            source_url: rule.source_url.clone(),
            source_sha256: rule.source_sha256.clone(),
        })
    }

    pub fn minimum_order_quantity(&self) -> u32 {
        self.minimum_order_quantity
    }

    pub fn order_quantity_increment(&self) -> u32 {
        self.order_quantity_increment
    }

    pub fn maximum_marketable_order_quantity(&self) -> u32 {
        self.maximum_marketable_order_quantity
    }

    pub fn maximum_auction_order_quantity(&self) -> u32 {
        self.maximum_auction_order_quantity
    }

    pub fn odd_lot_sell_only_full_exit(&self) -> bool {
        self.odd_lot_sell_only_full_exit
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioRuleSnapshot {
    id: PortfolioRuleSnapshotId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    request_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    account_rule_snapshot_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    dates: Vec<TradingDate>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    instruments: Vec<InstrumentId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    rules: Vec<PortfolioExecutionRule>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    cell_rule_indices: Vec<u32>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec_string_triple")]
    source_documents: Vec<(String, String, String)>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct UnsignedRuleSnapshot<'a> {
    request_fingerprint: &'a str,
    account_rule_snapshot_fingerprint: &'a str,
    dates: &'a [TradingDate],
    instruments: &'a [InstrumentId],
    rules: &'a [PortfolioExecutionRule],
    cell_rule_indices: &'a [u32],
    source_documents: &'a [(String, String, String)],
}

impl PortfolioRuleSnapshot {
    pub fn from_account(
        request_fingerprint: String,
        account: &AccountRuleSnapshot,
        maxima: &[(u32, u32)],
        max_artifact_bytes: usize,
    ) -> Result<Self, PortfolioError> {
        Self::from_account_bounded(
            request_fingerprint,
            account,
            maxima,
            max_artifact_bytes,
            max_artifact_bytes,
        )
    }

    pub fn from_account_bounded(
        request_fingerprint: String,
        account: &AccountRuleSnapshot,
        maxima: &[(u32, u32)],
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<Self, PortfolioError> {
        account
            .validate_owner()
            .map_err(|error| PortfolioError::SourceMismatch {
                detail: format!("account rule owner is invalid: {error:?}"),
            })?;
        if maxima.len() != account.rules.len() {
            return Err(invalid(
                "T4 per-order maximum roster differs from the base rule roster",
            ));
        }
        let mut rules = Vec::new();
        rules.try_reserve_exact(account.rules.len()).map_err(|_| {
            PortfolioError::ResourceLimit {
                detail: "unable to reserve Portfolio execution rules".into(),
            }
        })?;
        for (rule, (marketable, auction)) in account.rules.iter().zip(maxima) {
            rules.push(PortfolioExecutionRule::from_account(
                rule,
                *marketable,
                *auction,
                max_artifact_bytes,
                max_task_allocation_bytes,
            )?);
        }
        let mut owner = Self {
            id: PortfolioRuleSnapshotId::from_digest("0".repeat(64)),
            request_fingerprint,
            account_rule_snapshot_fingerprint: account.fingerprint().to_string(),
            dates: account.dates.clone(),
            instruments: account.instruments.clone(),
            rules,
            cell_rule_indices: account.cell_rule_indices.clone(),
            source_documents: account.source_documents.clone(),
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        let fingerprint =
            owner.computed_fingerprint_bounded(max_artifact_bytes, max_task_allocation_bytes)?;
        owner.id = PortfolioRuleSnapshotId::from_digest(fingerprint.clone());
        owner.deterministic_fingerprint = fingerprint;
        ensure_owner_budget(
            &owner,
            max_artifact_bytes,
            max_task_allocation_bytes,
            "Portfolio rule snapshot",
        )?;
        Ok(owner)
    }

    pub fn id(&self) -> &PortfolioRuleSnapshotId {
        &self.id
    }

    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }

    pub fn rule_at(
        &self,
        date: TradingDate,
        instrument: InstrumentId,
    ) -> Result<&PortfolioExecutionRule, PortfolioError> {
        let date_index =
            self.dates
                .binary_search(&date)
                .map_err(|_| PortfolioError::SourceMismatch {
                    detail: "Portfolio rule snapshot has no requested trading date".into(),
                })?;
        let instrument_index = self.instruments.binary_search(&instrument).map_err(|_| {
            PortfolioError::SourceMismatch {
                detail: "Portfolio rule snapshot has no requested instrument".into(),
            }
        })?;
        let index = date_index
            .checked_mul(self.instruments.len())
            .and_then(|base| base.checked_add(instrument_index))
            .ok_or_else(|| PortfolioError::ResourceLimit {
                detail: "Portfolio rule cell index overflow".into(),
            })?;
        self.cell_rule_indices
            .get(index)
            .and_then(|rule| self.rules.get(*rule as usize))
            .ok_or_else(|| PortfolioError::OwnerConflict {
                detail: "Portfolio rule cell points outside its rule roster".into(),
            })
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        let fingerprint = self.computed_fingerprint()?;
        self.validate_fingerprint(&fingerprint)
    }

    pub fn validate_owner_bounded(
        &self,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        ensure_owner_budget(
            self,
            max_artifact_bytes,
            max_task_allocation_bytes,
            "Portfolio rule validation",
        )?;
        let fingerprint =
            self.computed_fingerprint_bounded(max_artifact_bytes, max_task_allocation_bytes)?;
        self.validate_fingerprint(&fingerprint)
    }

    fn validate_fingerprint(&self, fingerprint: &str) -> Result<(), PortfolioError> {
        if self.id.as_str() != fingerprint || self.deterministic_fingerprint != fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio rule identity differs from its payload".into(),
            });
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| PortfolioError::ResourceLimit {
                detail: "Portfolio rule cell count overflow".into(),
            })?;
        if self.request_fingerprint.is_empty()
            || self.account_rule_snapshot_fingerprint.len() != 64
            || self.dates.is_empty()
            || !self.dates.windows(2).all(|pair| pair[0] < pair[1])
            || self.instruments.is_empty()
            || !self.instruments.windows(2).all(|pair| pair[0] < pair[1])
            || self.rules.is_empty()
            || self.cell_rule_indices.len() != cells
            || self
                .cell_rule_indices
                .iter()
                .any(|index| *index as usize >= self.rules.len())
            || self.source_documents.is_empty()
            || !self
                .source_documents
                .windows(2)
                .all(|pair| pair[0] < pair[1])
        {
            return Err(invalid("Portfolio rule owner shape is invalid"));
        }
        for rule in &self.rules {
            if rule.base_rule_fingerprint.len() != 64
                || rule.maximum_marketable_order_quantity == 0
                || rule.maximum_auction_order_quantity == 0
                || !self
                    .source_documents
                    .iter()
                    .any(|(url, hash, _)| url == &rule.source_url && hash == &rule.source_sha256)
            {
                return Err(invalid("Portfolio execution rule evidence is invalid"));
            }
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        chunk_fingerprint_with_domain(b"alfars.portfolio.rule-snapshot\0", &self.unsigned())
    }

    fn computed_fingerprint_bounded(
        &self,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<String, PortfolioError> {
        chunk_fingerprint_with_domain_bounded(
            b"alfars.portfolio.rule-snapshot\0",
            &self.unsigned(),
            max_artifact_bytes,
            max_task_allocation_bytes,
            "Portfolio rule identity",
        )
    }

    fn unsigned(&self) -> UnsignedRuleSnapshot<'_> {
        UnsignedRuleSnapshot {
            request_fingerprint: &self.request_fingerprint,
            account_rule_snapshot_fingerprint: &self.account_rule_snapshot_fingerprint,
            dates: &self.dates,
            instruments: &self.instruments,
            rules: &self.rules,
            cell_rule_indices: &self.cell_rule_indices,
            source_documents: &self.source_documents,
        }
    }
}

fn ensure_owner_budget<T: Serialize + ?Sized>(
    owner: &T,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
    label: &str,
) -> Result<(), PortfolioError> {
    bounded_owner_wire(owner, max_artifact_bytes, max_task_allocation_bytes, label)?;
    Ok(())
}

fn chunk_fingerprint_with_domain<T: Serialize + ?Sized>(
    domain: &[u8],
    value: &T,
) -> Result<String, PortfolioError> {
    let label = "Portfolio rule identity";
    let (_, _, peak_bytes) = alfars_core::owner_wire::canonical_owner_wire_allocation(value)
        .map_err(|error| owner_wire_error(label, "allocation profiling", error))?;
    let payload = alfars_core::owner_wire::canonical_owner_wire_bounded(value, peak_bytes)
        .map_err(|error| owner_wire_error(label, "profiled encoding", error))?;
    fingerprint_payload(domain, &payload)
}

fn chunk_fingerprint_with_domain_bounded<T: Serialize + ?Sized>(
    domain: &[u8],
    value: &T,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
    label: &str,
) -> Result<String, PortfolioError> {
    let payload = bounded_owner_wire(value, max_artifact_bytes, max_task_allocation_bytes, label)?;
    fingerprint_payload(domain, &payload)
}

fn fingerprint_payload(domain: &[u8], payload: &[u8]) -> Result<String, PortfolioError> {
    let payload_len = u64::try_from(payload.len()).map_err(|_| PortfolioError::ResourceLimit {
        detail: "Portfolio rule identity length exceeds u64".into(),
    })?;
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update(payload_len.to_be_bytes());
    hash.update(payload);
    Ok(format!("{:x}", hash.finalize()))
}

fn bounded_owner_wire<T: Serialize + ?Sized>(
    value: &T,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, PortfolioError> {
    let artifact_cap =
        u64::try_from(max_artifact_bytes).map_err(|_| PortfolioError::ResourceLimit {
            detail: format!("{label} artifact cap exceeds u64"),
        })?;
    let task_cap =
        u64::try_from(max_task_allocation_bytes).map_err(|_| PortfolioError::ResourceLimit {
            detail: format!("{label} task cap exceeds u64"),
        })?;
    let (payload_bytes, _, peak_bytes) =
        alfars_core::owner_wire::canonical_owner_wire_allocation(value)
            .map_err(|error| owner_wire_error(label, "allocation profiling", error))?;
    if payload_bytes > artifact_cap {
        return Err(PortfolioError::ResourceLimit {
            detail: format!("{label} encoding {payload_bytes} exceeds artifact cap {artifact_cap}"),
        });
    }
    if peak_bytes > task_cap {
        return Err(PortfolioError::ResourceLimit {
            detail: format!("{label} encoder peak {peak_bytes} exceeds task cap {task_cap}"),
        });
    }
    alfars_core::owner_wire::canonical_owner_wire_bounded(value, task_cap)
        .map_err(|error| owner_wire_error(label, "bounded encoding", error))
}

fn owner_wire_error(
    label: &str,
    stage: &str,
    error: alfars_core::owner_wire::DiagError,
) -> PortfolioError {
    if matches!(error, alfars_core::owner_wire::DiagError::ResourceLimit) {
        PortfolioError::ResourceLimit {
            detail: format!("{label} {stage} exceeded its allocation bound"),
        }
    } else {
        PortfolioError::Internal {
            reason: format!("{label} {stage} failed: {error:?}"),
        }
    }
}

fn invalid(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::InvalidRequest {
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portfolio_t4_rule_snapshot_extends_owner_valid_account_rules() {
        let (_, account) = super::super::real_account_test_owners(
            "portfolio_t4_rule_snapshot_extends_owner_valid_account_rules",
            3,
        );
        let maxima = vec![(1_000_000, 1_000_000); account.rules.len()];
        let owner = PortfolioRuleSnapshot::from_account(
            "q".repeat(64),
            &account,
            &maxima,
            16 * 1024 * 1024,
        )
        .unwrap();
        owner.validate_owner().unwrap();
        assert_eq!(owner.id().as_str(), owner.deterministic_fingerprint());

        let mut tampered = owner.clone();
        tampered.rules[0].maximum_marketable_order_quantity -= 1;
        assert!(tampered.validate_owner().is_err());
    }
}
