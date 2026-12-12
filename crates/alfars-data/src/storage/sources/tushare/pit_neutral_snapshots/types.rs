//! PIT neutral snapshot domain carriers (`PitSourceIdentity`, `IndustryMembershipSnapshot`,
//! `BenchmarkWeightSnapshot`, `BenchmarkUniverseSnapshot`) (L1).

use alfars_core::time::{Timestamp, TradingDate};

use super::super::universe::types::UniverseError;
use crate::schema::PoolSnapshot;
use crate::{InstrumentId, Sha256Hasher};

const MEMBERSHIP_DOMAIN: &[u8] = b"alfars.opt-sw-l2-membership\0";
const BENCHMARK_DOMAIN: &[u8] = b"alfars.opt-benchmark-weights\0";
pub(super) const RETURNS_DOMAIN: &[u8] = b"alfars.opt-daily-returns\0";

/// Exact immutable PIT product observation entering a Data owner identity.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PitSourceIdentity {
    logical_path: String,
    observed_at: String,
    schema_fingerprint: String,
    content_fingerprint: String,
    deleted: bool,
}

impl PitSourceIdentity {
    pub(crate) fn from_official_history(
        logical_path: String,
        observed_at: String,
        content_fingerprint: String,
    ) -> Self {
        Self {
            logical_path,
            observed_at,
            schema_fingerprint: "shenwan-official-xls-four-columns-v1".into(),
            content_fingerprint,
            deleted: false,
        }
    }

    fn logical_owner_bytes(&self) -> Option<usize> {
        [
            self.logical_path.len(),
            self.observed_at.len(),
            self.schema_fingerprint.len(),
            self.content_fingerprint.len(),
            1,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
    }
    pub fn from_snapshot(
        logical_path: String,
        snapshot: &crate::storage::sources::tushare::hive::PitSnapshot,
    ) -> Result<Self, UniverseError> {
        if logical_path.is_empty() || snapshot.observed_at.is_empty() {
            return Err(UniverseError::Coverage {
                detail: "PIT source identity lacks path/observation".into(),
            });
        }
        let schema = format!("{:?}", snapshot.batch.schema());
        let mut bytes = Vec::new();
        {
            let mut writer = arrow::ipc::writer::StreamWriter::try_new(
                &mut bytes,
                snapshot.batch.schema().as_ref(),
            )
            .map_err(|error| UniverseError::Coverage {
                detail: format!("PIT source schema encoding failed: {error}"),
            })?;
            writer
                .write(&snapshot.batch)
                .and_then(|_| writer.finish())
                .map_err(|error| UniverseError::Coverage {
                    detail: format!("PIT source content encoding failed: {error}"),
                })?;
        }
        let schema_fingerprint = finish({
            let mut hash = Sha256Hasher::new();
            hash.update(b"alfars.opt-pit-schema\0");
            push_str(&mut hash, &schema);
            hash
        });
        let content_fingerprint = finish({
            let mut hash = Sha256Hasher::new();
            hash.update(b"alfars.opt-pit-content\0");
            push_bytes(&mut hash, &bytes);
            hash
        });
        Ok(Self {
            logical_path,
            observed_at: snapshot.observed_at.clone(),
            schema_fingerprint,
            content_fingerprint,
            deleted: snapshot.is_deleted,
        })
    }

    fn hash_into(&self, hash: &mut Sha256Hasher) {
        push_str(hash, &self.logical_path);
        push_str(hash, &self.observed_at);
        push_str(hash, &self.schema_fingerprint);
        push_str(hash, &self.content_fingerprint);
        hash.update([u8::from(self.deleted)]);
    }
}

pub(super) fn push_bytes(hasher: &mut Sha256Hasher, value: &[u8]) {
    hasher.update((value.len() as u64).to_be_bytes());
    hasher.update(value);
}

pub(super) fn push_str(hasher: &mut Sha256Hasher, value: &str) {
    push_bytes(hasher, value.as_bytes());
}

pub(super) fn finish(hasher: Sha256Hasher) -> String {
    hasher.finalize_hex()
}

/// One exact source-qualified SW level-two industry per benchmark asset.
#[derive(Debug, Clone, PartialEq)]
pub struct IndustryMembershipSnapshot {
    security_code_history: Option<super::super::security_code_history::SecurityCodeHistorySnapshot>,
    scheme: String,
    source_revision: String,
    level: String,
    as_of: TradingDate,
    cutoff: String,
    asset_keys: Vec<u64>,
    industries: Vec<String>,
    sources: Vec<PitSourceIdentity>,
    fingerprint: String,
    official_supplement_assets: Vec<u64>,
}

impl IndustryMembershipSnapshot {
    pub fn security_code_history(
        &self,
    ) -> Option<&super::super::security_code_history::SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }
    pub fn project_assets(&self, keys: &[u64]) -> Result<Self, UniverseError> {
        if keys.is_empty() || !keys.windows(2).all(|w| w[0] < w[1]) {
            return Err(UniverseError::Coverage {
                detail: "industry subset must be ordered and nonempty".into(),
            });
        }
        let industries = keys
            .iter()
            .map(|key| {
                self.asset_keys
                    .binary_search(key)
                    .map(|i| self.industries[i].clone())
                    .map_err(|_| UniverseError::Coverage {
                        detail: "industry subset contains absent asset".into(),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let result = Self::from_revision_rows(
            self.as_of,
            self.cutoff.clone(),
            keys.to_vec(),
            industries,
            self.sources.clone(),
            &self.source_revision,
            self.security_code_history.clone(),
        )?;
        let supplemented: Vec<_> = self
            .official_supplement_assets
            .iter()
            .copied()
            .filter(|key| keys.binary_search(key).is_ok())
            .collect();
        if supplemented.is_empty() {
            Ok(result)
        } else {
            result.with_official_supplement_assets(supplemented)
        }
    }

    pub fn from_owner_rows(
        as_of: TradingDate,
        cutoff: String,
        asset_keys: Vec<u64>,
        industries: Vec<String>,
        sources: Vec<PitSourceIdentity>,
        security_code_history: Option<
            super::super::security_code_history::SecurityCodeHistorySnapshot,
        >,
    ) -> Result<Self, UniverseError> {
        Self::from_revision_rows(
            as_of,
            cutoff,
            asset_keys,
            industries,
            sources,
            "SW2021",
            security_code_history,
        )
    }

    pub fn from_revision_rows(
        as_of: TradingDate,
        cutoff: String,
        asset_keys: Vec<u64>,
        industries: Vec<String>,
        mut sources: Vec<PitSourceIdentity>,
        source_revision: &str,
        security_code_history: Option<
            super::super::security_code_history::SecurityCodeHistorySnapshot,
        >,
    ) -> Result<Self, UniverseError> {
        super::super::security_code_history::validate_context_axis(
            security_code_history.as_ref(),
            &asset_keys,
        )
        .map_err(|error| UniverseError::Coverage {
            detail: error.to_string(),
        })?;
        if let Some(context) = &security_code_history
            && super::super::pit_helpers::compact_cutoff(context.run_cutoff_micros()).map_err(
                |error| UniverseError::Coverage {
                    detail: error.to_string(),
                },
            )? != cutoff
        {
            return Err(UniverseError::Coverage {
                detail: "industry and code-history cutoffs differ".into(),
            });
        }
        if !matches!(
            source_revision,
            "SW2021"
                | "SW2014-index-member-inclusive-v1"
                | "SW2021+SW-official"
                | "SW2014-index-member-inclusive-v1+SW-official"
                | "SW2014-retired-L2-index-member-inclusive-v2"
                | "SW2014-retired-L2-index-member-inclusive-v2+SW-official"
        ) {
            return Err(UniverseError::Coverage {
                detail: "unsupported industry source revision".into(),
            });
        }
        if cutoff.is_empty() || asset_keys.is_empty() || asset_keys.len() != industries.len() {
            return Err(UniverseError::Coverage {
                detail: "SW2021-L2 membership must cover a nonempty exact asset axis".into(),
            });
        }
        if !asset_keys.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(UniverseError::Coverage {
                detail: "SW2021-L2 asset axis must be strictly increasing".into(),
            });
        }
        if industries.iter().any(|value| value.trim().is_empty()) {
            return Err(UniverseError::Coverage {
                detail: "every benchmark constituent requires one SW2021-L2 industry".into(),
            });
        }
        sources.sort_by(|left, right| left.logical_path.cmp(&right.logical_path));
        if sources.is_empty()
            || sources
                .windows(2)
                .any(|pair| pair[0].logical_path == pair[1].logical_path)
        {
            return Err(UniverseError::Coverage {
                detail: "SW2021-L2 membership lacks PIT source observations".into(),
            });
        }

        let mut hash = Sha256Hasher::new();
        hash.update(MEMBERSHIP_DOMAIN);
        push_str(&mut hash, "SW");
        push_str(&mut hash, source_revision);
        push_str(&mut hash, "L2");
        hash.update(as_of.days().to_be_bytes());
        push_str(&mut hash, &cutoff);
        hash.update((asset_keys.len() as u64).to_be_bytes());
        for (asset, industry) in asset_keys.iter().zip(&industries) {
            hash.update(asset.to_be_bytes());
            push_str(&mut hash, industry);
        }
        for source in &sources {
            source.hash_into(&mut hash);
        }
        super::super::security_code_history::hash_context(
            &mut hash,
            "industry-code-history.v1",
            security_code_history.as_ref(),
        )
        .map_err(|error| UniverseError::Coverage {
            detail: error.to_string(),
        })?;
        Ok(Self {
            security_code_history,
            scheme: "SW".into(),
            source_revision: source_revision.into(),
            level: "L2".into(),
            as_of,
            cutoff,
            asset_keys,
            industries,
            sources,
            fingerprint: finish(hash),
            official_supplement_assets: Vec::new(),
        })
    }

    pub(crate) fn with_official_supplement_assets(
        mut self,
        assets: Vec<u64>,
    ) -> Result<Self, UniverseError> {
        if assets.is_empty()
            || !assets.windows(2).all(|v| v[0] < v[1])
            || assets
                .iter()
                .any(|v| self.asset_keys.binary_search(v).is_err())
            || !self.source_revision.ends_with("+SW-official")
        {
            return Err(UniverseError::Coverage {
                detail: "invalid official supplementation provenance".into(),
            });
        }
        let mut hash = Sha256Hasher::new();
        hash.update(b"alfars.industry-official-supplement-v1\0");
        push_str(&mut hash, &self.fingerprint);
        for asset in &assets {
            hash.update(asset.to_be_bytes());
        }
        self.fingerprint = finish(hash);
        self.official_supplement_assets = assets;
        Ok(self)
    }

    pub fn official_supplement_assets(&self) -> &[u64] {
        &self.official_supplement_assets
    }

    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }

    pub fn industries(&self) -> &[String] {
        &self.industries
    }

    pub fn as_of(&self) -> TradingDate {
        self.as_of
    }

    pub fn scheme(&self) -> &str {
        &self.scheme
    }

    pub fn source_revision(&self) -> &str {
        &self.source_revision
    }

    pub fn level(&self) -> &str {
        &self.level
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn logical_owner_bytes(&self) -> Result<usize, UniverseError> {
        let fixed = self
            .asset_keys
            .len()
            .checked_add(self.official_supplement_assets.len())
            .ok_or_else(|| UniverseError::Coverage {
                detail: "industry owner logical size overflow".into(),
            })?
            .checked_mul(std::mem::size_of::<u64>())
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<TradingDate>()))
            .ok_or_else(|| UniverseError::Coverage {
                detail: "industry owner logical size overflow".into(),
            })?;
        self.industries
            .iter()
            .map(String::len)
            .chain([
                self.scheme.len(),
                self.source_revision.len(),
                self.level.len(),
                self.cutoff.len(),
                self.fingerprint.len(),
                fixed,
                super::super::security_code_history::snapshot_bytes(self.security_code_history()),
            ])
            .chain(
                self.sources
                    .iter()
                    .map(|source| source.logical_owner_bytes().unwrap_or(usize::MAX)),
            )
            .try_fold(0usize, |total, bytes| {
                total
                    .checked_add(bytes)
                    .ok_or_else(|| UniverseError::Coverage {
                        detail: "industry owner logical size overflow".into(),
                    })
            })
    }
}

/// Raw vendor percentage weights plus the canonical unit-weight conversion.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkWeightSnapshot {
    security_code_history: Option<super::super::security_code_history::SecurityCodeHistorySnapshot>,
    resolved_base: String,
    methodology_version: String,
    cutoff: String,
    asset_keys: Vec<u64>,
    raw_percent_weights: Vec<f64>,
    raw_sum: f64,
    raw_residual: f64,
    unit_weights: Vec<f64>,
    trade_date: TradingDate,
    unit_sum_residual: f64,
    reconciled_asset: u64,
    source: PitSourceIdentity,
    fingerprint: String,
}

impl BenchmarkWeightSnapshot {
    pub fn security_code_history(
        &self,
    ) -> Option<&super::super::security_code_history::SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }
    pub fn from_owner_rows(
        resolved_base: String,
        cutoff: String,
        asset_keys: Vec<u64>,
        raw_percent_weights: Vec<f64>,
        trade_date: TradingDate,
        source: PitSourceIdentity,
        security_code_history: Option<
            super::super::security_code_history::SecurityCodeHistorySnapshot,
        >,
    ) -> Result<Self, UniverseError> {
        super::super::security_code_history::validate_context_axis(
            security_code_history.as_ref(),
            &asset_keys,
        )
        .map_err(|error| UniverseError::Coverage {
            detail: error.to_string(),
        })?;
        if let Some(context) = &security_code_history
            && super::super::pit_helpers::compact_cutoff(context.run_cutoff_micros()).map_err(
                |error| UniverseError::Coverage {
                    detail: error.to_string(),
                },
            )? != cutoff
        {
            return Err(UniverseError::Coverage {
                detail: "benchmark and code-history cutoffs differ".into(),
            });
        }
        if resolved_base.is_empty()
            || cutoff.is_empty()
            || asset_keys.is_empty()
            || asset_keys.len() != raw_percent_weights.len()
        {
            return Err(UniverseError::Coverage {
                detail: "benchmark weights must cover a nonempty exact asset axis".into(),
            });
        }
        if !asset_keys.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(UniverseError::Coverage {
                detail: "benchmark asset axis must be strictly increasing".into(),
            });
        }
        if source.deleted
            || raw_percent_weights
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(UniverseError::Coverage {
                detail: "benchmark source observation/percentage weights are invalid".into(),
            });
        }
        let raw_sum = raw_percent_weights.iter().sum::<f64>();
        if !raw_sum.is_finite() || raw_sum <= 0.0 {
            return Err(UniverseError::Coverage {
                detail: format!("benchmark percentage sum {raw_sum} must be finite and positive"),
            });
        }
        let mut unit_weights = Vec::with_capacity(raw_percent_weights.len());
        let mut prefix = 0.0;
        for raw in raw_percent_weights
            .iter()
            .take(raw_percent_weights.len().saturating_sub(1))
        {
            let weight = *raw / raw_sum;
            unit_weights.push(weight);
            prefix += weight;
        }
        let last = 1.0 - prefix;
        if !last.is_finite() || last < 0.0 {
            return Err(UniverseError::Coverage {
                detail: "benchmark last-cell reconciliation is invalid".into(),
            });
        }
        unit_weights.push(last);
        let residual = (unit_weights.iter().sum::<f64>() - 1.0).abs();
        if residual > 1e-15 {
            return Err(UniverseError::Coverage {
                detail: format!("benchmark unit-weight residual {residual} exceeds 1e-15"),
            });
        }
        let reconciled_asset = asset_keys.last().copied().unwrap_or_default();

        let mut hash = Sha256Hasher::new();
        hash.update(BENCHMARK_DOMAIN);
        push_str(&mut hash, &resolved_base);
        push_str(&mut hash, "tushare-index-weight-percent-v1");
        push_str(&mut hash, &cutoff);
        hash.update(trade_date.days().to_be_bytes());
        source.hash_into(&mut hash);
        hash.update(raw_sum.to_bits().to_be_bytes());
        hash.update(residual.to_bits().to_be_bytes());
        hash.update(reconciled_asset.to_be_bytes());
        for ((asset, raw), unit) in asset_keys
            .iter()
            .zip(&raw_percent_weights)
            .zip(&unit_weights)
        {
            hash.update(asset.to_be_bytes());
            hash.update(raw.to_bits().to_be_bytes());
            hash.update(unit.to_bits().to_be_bytes());
        }
        super::super::security_code_history::hash_context(
            &mut hash,
            "benchmark-code-history.v1",
            security_code_history.as_ref(),
        )
        .map_err(|error| UniverseError::Coverage {
            detail: error.to_string(),
        })?;
        Ok(Self {
            security_code_history,
            resolved_base,
            methodology_version: "tushare-index-weight-percent-v1".into(),
            cutoff,
            asset_keys,
            raw_percent_weights,
            raw_sum,
            raw_residual: raw_sum - 100.0,
            unit_weights,
            trade_date,
            unit_sum_residual: residual,
            reconciled_asset,
            source,
            fingerprint: finish(hash),
        })
    }

    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }

    pub fn unit_weights(&self) -> &[f64] {
        &self.unit_weights
    }

    pub fn raw_percent_weights(&self) -> &[f64] {
        &self.raw_percent_weights
    }

    pub fn raw_sum(&self) -> f64 {
        self.raw_sum
    }

    pub fn trade_date(&self) -> TradingDate {
        self.trade_date
    }

    pub fn resolved_base(&self) -> &str {
        &self.resolved_base
    }

    pub fn methodology_version(&self) -> &str {
        &self.methodology_version
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn logical_owner_bytes(&self) -> Result<usize, UniverseError> {
        let n = self.asset_keys.len();
        let vectors = n
            .checked_mul(std::mem::size_of::<u64>() + 2 * std::mem::size_of::<f64>())
            .ok_or_else(|| UniverseError::Coverage {
                detail: "benchmark owner logical size overflow".into(),
            })?;
        [
            self.resolved_base.len(),
            self.methodology_version.len(),
            self.cutoff.len(),
            self.fingerprint.len(),
            vectors,
            4 * std::mem::size_of::<f64>() + std::mem::size_of::<TradingDate>() + 8,
            self.source.logical_owner_bytes().unwrap_or(usize::MAX),
            super::super::security_code_history::snapshot_bytes(self.security_code_history()),
        ]
        .into_iter()
        .try_fold(0usize, |total, bytes| {
            total
                .checked_add(bytes)
                .ok_or_else(|| UniverseError::Coverage {
                    detail: "benchmark owner logical size overflow".into(),
                })
        })
    }
}

/// Data's single, non-forgeable benchmark/universe/membership join.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkUniverseSnapshot {
    pool_snapshot: PoolSnapshot,
    industries: IndustryMembershipSnapshot,
    pub(super) benchmark: BenchmarkWeightSnapshot,
    resolved_selection_fingerprint: String,
    root_fingerprint: String,
    fingerprint: String,
}

impl BenchmarkUniverseSnapshot {
    pub fn security_code_history(
        &self,
    ) -> Option<&super::super::security_code_history::SecurityCodeHistorySnapshot> {
        self.benchmark.security_code_history()
    }
    pub fn from_owner_parts(
        pool_snapshot: PoolSnapshot,
        industries: IndustryMembershipSnapshot,
        benchmark: BenchmarkWeightSnapshot,
        resolved_selection_fingerprint: String,
        root_fingerprint: String,
    ) -> Result<Self, UniverseError> {
        if industries.security_code_history() != benchmark.security_code_history() {
            return Err(UniverseError::Coverage {
                detail: "benchmark and industry code-history contexts differ".into(),
            });
        }
        let pool_axis: Vec<u64> = pool_snapshot
            .members
            .iter()
            .copied()
            .map(InstrumentId::as_u64)
            .collect();
        if pool_axis != benchmark.asset_keys || pool_axis != industries.asset_keys {
            return Err(UniverseError::Coverage {
                detail: "pool, benchmark and SW2021-L2 axes differ".into(),
            });
        }
        let mut hash = Sha256Hasher::new();
        hash.update(b"alfars.opt-benchmark-universe\0");
        hash.update(pool_snapshot.taken_at.micros().to_be_bytes());
        push_str(
            &mut hash,
            &crate::feed::pool::pool_contract_fingerprint(&pool_snapshot.contract).map_err(
                |error| UniverseError::Coverage {
                    detail: format!("benchmark PoolContract identity failed: {error}"),
                },
            )?,
        );
        for member in &pool_snapshot.members {
            hash.update(member.as_u64().to_be_bytes());
        }
        match &pool_snapshot.version {
            crate::PoolSnapshotVersion::Published(version) => {
                push_str(&mut hash, &version.fingerprint)
            }
            crate::PoolSnapshotVersion::ExplicitContract { fingerprint } => {
                push_str(&mut hash, fingerprint)
            }
        }
        push_str(&mut hash, &resolved_selection_fingerprint);
        push_str(&mut hash, &root_fingerprint);
        push_str(&mut hash, benchmark.fingerprint());
        push_str(&mut hash, industries.fingerprint());
        let fingerprint = finish(hash);
        Ok(Self {
            pool_snapshot,
            industries,
            benchmark,
            resolved_selection_fingerprint,
            root_fingerprint,
            fingerprint,
        })
    }

    pub fn pool_snapshot(&self) -> &PoolSnapshot {
        &self.pool_snapshot
    }

    pub fn industries(&self) -> &IndustryMembershipSnapshot {
        &self.industries
    }

    pub fn benchmark(&self) -> &BenchmarkWeightSnapshot {
        &self.benchmark
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn logical_owner_bytes(&self) -> Result<usize, UniverseError> {
        let pool_members = self
            .pool_snapshot
            .members
            .len()
            .checked_mul(std::mem::size_of::<InstrumentId>())
            .ok_or_else(|| UniverseError::Coverage {
                detail: "benchmark universe logical size overflow".into(),
            })?;
        let contract = crate::feed::pool::pool_contract_fingerprint(&self.pool_snapshot.contract)
            .map_err(|error| UniverseError::Coverage {
            detail: format!("benchmark PoolContract identity failed: {error}"),
        })?;
        let version = match &self.pool_snapshot.version {
            crate::PoolSnapshotVersion::Published(version) => version.fingerprint.len(),
            crate::PoolSnapshotVersion::ExplicitContract { fingerprint } => fingerprint.len(),
        };
        [
            pool_members,
            contract.len(),
            version,
            std::mem::size_of::<Timestamp>(),
            self.industries.logical_owner_bytes()?,
            self.benchmark.logical_owner_bytes()?,
            self.resolved_selection_fingerprint.len(),
            self.root_fingerprint.len(),
            self.fingerprint.len(),
        ]
        .into_iter()
        .try_fold(0usize, |total, bytes| {
            total
                .checked_add(bytes)
                .ok_or_else(|| UniverseError::Coverage {
                    detail: "benchmark universe logical size overflow".into(),
                })
        })
    }
}

impl alfars_contracts::market::data_views::IndustryMembershipView for IndustryMembershipSnapshot {
    fn as_of(&self) -> TradingDate {
        self.as_of()
    }

    fn asset_keys(&self) -> &[u64] {
        self.asset_keys()
    }

    fn industries(&self) -> &[String] {
        self.industries()
    }

    fn fingerprint(&self) -> &str {
        self.fingerprint()
    }

    fn logical_owner_bytes(
        &self,
    ) -> Result<usize, alfars_contracts::market::data_views::DataViewError> {
        self.logical_owner_bytes()
            .map_err(|e| alfars_contracts::market::data_views::DataViewError::new(e.to_string()))
    }

    fn project_assets(
        &self,
        keys: &[u64],
    ) -> Result<
        Box<dyn alfars_contracts::market::data_views::IndustryMembershipView>,
        alfars_contracts::market::data_views::DataViewError,
    > {
        self.project_assets(keys)
            .map(|snapshot| {
                Box::new(snapshot)
                    as Box<dyn alfars_contracts::market::data_views::IndustryMembershipView>
            })
            .map_err(|e| alfars_contracts::market::data_views::DataViewError::new(e.to_string()))
    }
}

impl alfars_contracts::market::data_views::BenchmarkWeightView for BenchmarkWeightSnapshot {
    fn asset_keys(&self) -> &[u64] {
        self.asset_keys()
    }

    fn unit_weights(&self) -> &[f64] {
        self.unit_weights()
    }

    fn trade_date(&self) -> TradingDate {
        self.trade_date()
    }

    fn fingerprint(&self) -> &str {
        self.fingerprint()
    }

    fn logical_owner_bytes(
        &self,
    ) -> Result<usize, alfars_contracts::market::data_views::DataViewError> {
        self.logical_owner_bytes()
            .map_err(|e| alfars_contracts::market::data_views::DataViewError::new(e.to_string()))
    }
}
