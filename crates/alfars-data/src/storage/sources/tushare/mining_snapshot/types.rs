//! Portable mining snapshot manifest types, canonical wire codec, and request validation (L1).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::time::{
    DateRange, Frequency, ResearchCutoff, Timestamp, TradingDate, VisibilityCtx,
};
use serde::{Deserialize, Serialize};

use crate::{DataError, DatasetHandle, Sha256Hasher};

pub const TUSHARE_HIVE_DAILY_SCHEMA_SHA256: &str =
    "598a4217061ef14ff31c3acd9ac4a3a7b69e95d7ee2adccb690d7e1dfdd39cd0";
pub const TUSHARE_HIVE_DAILY_MAPPING_SHA256: &str =
    "ea6cb3977c1b456804d098d13bac0b6092e35d55b39affef47da572bc9bcc7d3";
pub const TUSHARE_HIVE_DAILY_DATASET_SHA256: &str =
    "245ad72a128df1fb3e3a90f4d74295546341e082ecc612a1c3428fc52842ce4e";

pub(super) const SCHEMA_DOMAIN: &[u8] = b"alfars.tushare-hive-daily.schema.v1";
pub(super) const MAPPING_DOMAIN: &[u8] = b"alfars.tushare-hive-daily.mapping.v1";
pub(super) const DATASET_DOMAIN: &[u8] = b"alfars.tushare-hive-daily.dataset.v1";
pub(super) const MANIFEST_DOMAIN: &[u8] = b"alfars.mining-data-snapshot-manifest.v1";

pub(super) const SCHEMA_PAYLOAD: &str = concat!(
    "partition|trade_date|ascii-yyyymmdd|required\n",
    "daily|ts_code|utf8-or-largeutf8|required\n",
    "daily|open|float64-float32-int64-int32-uint64-uint32-utf8-largeutf8|nullable\n",
    "daily|high|float64-float32-int64-int32-uint64-uint32-utf8-largeutf8|nullable\n",
    "daily|low|float64-float32-int64-int32-uint64-uint32-utf8-largeutf8|nullable\n",
    "daily|close|float64-float32-int64-int32-uint64-uint32-utf8-largeutf8|nullable\n",
    "daily|pre_close|float64-float32-int64-int32-uint64-uint32-utf8-largeutf8|nullable\n",
    "daily|vol|float64-float32-int64-int32-uint64-uint32-utf8-largeutf8|nullable\n",
    "daily|amount|float64-float32-int64-int32-uint64-uint32-utf8-largeutf8|nullable\n",
    "adj_factor|ts_code|utf8-or-largeutf8|required\n",
    "adj_factor|adj_factor|float64-float32-int64-int32-uint64-uint32-utf8-largeutf8|required\n",
    "canonical|symbol|text|code|required\n",
    "canonical|trade_date|count|yyyymmdd|required\n",
    "canonical|open|price|CNY|nullable\n",
    "canonical|high|price|CNY|nullable\n",
    "canonical|low|price|CNY|nullable\n",
    "canonical|close|price|CNY|nullable\n",
    "canonical|prev_close|price|CNY|nullable\n",
    "canonical|volume|volume|shares|nullable\n",
    "canonical|amount|amount|CNY|nullable\n",
    "canonical|adj_factor|ratio|1|required\n",
    "canonical|vwap|price|CNY|nullable\n",
);

pub(super) const MAPPING_PAYLOAD: &str = concat!(
    "partition.trade_date=>trade_date|parse-yyyymmdd\n",
    "daily.ts_code=>symbol|identity\n",
    "daily.open=>open|numeric-to-f64\n",
    "daily.high=>high|numeric-to-f64\n",
    "daily.low=>low|numeric-to-f64\n",
    "daily.close=>close|numeric-to-f64\n",
    "daily.pre_close=>prev_close|numeric-to-f64\n",
    "daily.vol=>volume|numeric-to-f64-times-100\n",
    "daily.amount=>amount|numeric-to-f64-times-1000\n",
    "adj_factor.ts_code=>join.symbol|identity\n",
    "adj_factor.adj_factor=>adj_factor|numeric-to-f64-inner-join-symbol-date\n",
    "derive.vwap=>vwap|amount-div-volume-when-both-present-volume-nonzero-result-finite-else-missing\n",
);

pub(super) const DATASET_PAYLOAD: &str = concat!(
    "decoder=tushare_hive_daily_v1\n",
    "source_kind=tushare\n",
    "transport=FileScan\n",
    "market=CN\n",
    "frequency=1d\n",
    "calendar_rule=cn_equity_sessions.v1\n",
    "daily_layout=hive/daily/trade_date=YYYYMMDD/YYYYMMDD.parquet\n",
    "adj_factor_layout=hive/adj_factor/trade_date=YYYYMMDD/YYYYMMDD.parquet\n",
    "schema_sha256=598a4217061ef14ff31c3acd9ac4a3a7b69e95d7ee2adccb690d7e1dfdd39cd0\n",
    "mapping_sha256=ea6cb3977c1b456804d098d13bac0b6092e35d55b39affef47da572bc9bcc7d3\n",
);

pub(super) fn data_contract_error(detail: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("distributed mining data contract: {}", detail.into()),
    }
}

pub(super) fn resource_error(detail: impl Into<String>) -> DataError {
    DataError::ResourceLimit {
        detail: detail.into(),
    }
}

pub(super) fn domain_sha256(domain: &[u8], payload: &[u8]) -> String {
    let mut digest = Sha256Hasher::new();
    digest.update(domain);
    digest.update([0]);
    digest.update(payload);
    digest.finalize_hex()
}

pub(super) fn raw_sha256(payload: &[u8]) -> String {
    Sha256Hasher::digest_hex(payload)
}

pub(super) fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MiningDataSnapshotId(String);

impl MiningDataSnapshotId {
    pub fn parse(value: impl Into<String>) -> Result<Self, DataError> {
        let value = value.into();
        if !valid_sha256(&value) {
            return Err(data_contract_error("snapshot id must be lowercase SHA-256"));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for MiningDataSnapshotId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MiningDateImageRole {
    Train,
    Validation,
    FinalHoldout,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiningDateImage {
    pub role: MiningDateImageRole,
    pub fold_ordinal: Option<u32>,
    pub range: DateRange,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiningDataSnapshotMember {
    pub relative_name: String,
    pub byte_len: u64,
    pub sha256: String,
    pub date_image_ordinal: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MiningPortableDatasetDecoder {
    TushareHiveDailyV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiningPortableDatasetDecl {
    pub format_version: u16,
    pub dataset_fingerprint: String,
    pub decoder: MiningPortableDatasetDecoder,
    pub canonical_schema_fingerprint: String,
    pub rename_derive_fingerprint: String,
}

impl MiningPortableDatasetDecl {
    pub fn tushare_hive_daily_v1() -> Result<Self, DataError> {
        let schema = domain_sha256(SCHEMA_DOMAIN, SCHEMA_PAYLOAD.as_bytes());
        let mapping = domain_sha256(MAPPING_DOMAIN, MAPPING_PAYLOAD.as_bytes());
        let dataset = domain_sha256(DATASET_DOMAIN, DATASET_PAYLOAD.as_bytes());
        if schema != TUSHARE_HIVE_DAILY_SCHEMA_SHA256
            || mapping != TUSHARE_HIVE_DAILY_MAPPING_SHA256
            || dataset != TUSHARE_HIVE_DAILY_DATASET_SHA256
        {
            return Err(data_contract_error(
                "compiled Tushare portable fingerprints do not match CR-092",
            ));
        }
        Ok(Self {
            format_version: 1,
            dataset_fingerprint: dataset,
            decoder: MiningPortableDatasetDecoder::TushareHiveDailyV1,
            canonical_schema_fingerprint: schema,
            rename_derive_fingerprint: mapping,
        })
    }

    pub(super) fn validate(&self) -> Result<(), DataError> {
        if self != &Self::tushare_hive_daily_v1()? {
            return Err(data_contract_error(
                "unsupported portable dataset declaration",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MiningDataSnapshotRequest {
    pub format_version: u16,
    pub dataset: DatasetHandle,
    pub range: DateRange,
    pub cutoff: Timestamp,
    pub generation: u64,
    pub market: String,
    pub frequency: Frequency,
    pub universe_selection_fingerprint: String,
    pub instrument_ids: Vec<u64>,
    pub date_images: Vec<MiningDateImage>,
    pub max_manifest_members: usize,
    pub max_manifest_bytes: u64,
    pub max_snapshot_bytes: u64,
    pub max_task_allocation_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MiningDataSnapshotManifest {
    pub format_version: u16,
    pub id: MiningDataSnapshotId,
    pub dataset: MiningPortableDatasetDecl,
    pub data_version_fingerprint: String,
    pub range: DateRange,
    pub cutoff: Timestamp,
    pub generation: u64,
    pub calendar_fingerprint: String,
    pub market: String,
    pub frequency: Frequency,
    pub universe_selection_fingerprint: String,
    pub instrument_ids: Vec<u64>,
    pub date_images: Vec<MiningDateImage>,
    pub members: Vec<MiningDataSnapshotMember>,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestWire {
    format_version: u16,
    id: MiningDataSnapshotId,
    dataset: MiningPortableDatasetDecl,
    data_version_fingerprint: String,
    range: DateRange,
    cutoff_micros: u64,
    generation: u64,
    calendar_fingerprint: String,
    market: String,
    frequency: String,
    universe_selection_fingerprint: String,
    instrument_ids: Vec<u64>,
    date_images: Vec<MiningDateImage>,
    members: Vec<MiningDataSnapshotMember>,
    total_bytes: u64,
}

#[derive(Serialize)]
struct UnsignedManifestWire<'a> {
    format_version: u16,
    dataset: &'a MiningPortableDatasetDecl,
    data_version_fingerprint: &'a str,
    range: DateRange,
    cutoff_micros: u64,
    generation: u64,
    calendar_fingerprint: &'a str,
    market: &'a str,
    frequency: &'static str,
    universe_selection_fingerprint: &'a str,
    instrument_ids: &'a [u64],
    date_images: &'a [MiningDateImage],
    members: &'a [MiningDataSnapshotMember],
    total_bytes: u64,
}

pub(super) fn frequency_code(frequency: Frequency) -> Result<&'static str, DataError> {
    match frequency {
        Frequency::D1 => Ok("1d"),
        _ => Err(data_contract_error(
            "distributed mining requires daily frequency",
        )),
    }
}

pub(super) fn valid_relative_name(name: &str) -> bool {
    !name.is_empty()
        && name.is_ascii()
        && !name.starts_with('/')
        && !name.ends_with('/')
        && !name.contains("//")
        && !name.contains('\\')
        && !name.contains(':')
        && name.split('/').all(|component| {
            !component.is_empty()
                && component != "."
                && component != ".."
                && component.bytes().all(|byte| byte.is_ascii_graphic())
        })
}

impl MiningDataSnapshotManifest {
    fn unsigned_wire(&self) -> Result<UnsignedManifestWire<'_>, DataError> {
        Ok(UnsignedManifestWire {
            format_version: self.format_version,
            dataset: &self.dataset,
            data_version_fingerprint: &self.data_version_fingerprint,
            range: self.range,
            cutoff_micros: self.cutoff.micros(),
            generation: self.generation,
            calendar_fingerprint: &self.calendar_fingerprint,
            market: &self.market,
            frequency: frequency_code(self.frequency)?,
            universe_selection_fingerprint: &self.universe_selection_fingerprint,
            instrument_ids: &self.instrument_ids,
            date_images: &self.date_images,
            members: &self.members,
            total_bytes: self.total_bytes,
        })
    }

    fn computed_id(&self) -> Result<MiningDataSnapshotId, DataError> {
        let bytes = serde_json::to_vec(&self.unsigned_wire()?)
            .map_err(|error| data_contract_error(format!("manifest encode failed: {error}")))?;
        MiningDataSnapshotId::parse(domain_sha256(MANIFEST_DOMAIN, &bytes))
    }

    pub(super) fn validate(&self) -> Result<(), DataError> {
        self.dataset.validate()?;
        if self.format_version != 1
            || self.market != "CN"
            || self.frequency != Frequency::D1
            || !valid_sha256(&self.data_version_fingerprint)
            || !valid_sha256(&self.calendar_fingerprint)
            || !valid_sha256(&self.universe_selection_fingerprint)
            || self.instrument_ids.is_empty()
            || !self.instrument_ids.windows(2).all(|pair| pair[0] < pair[1])
            || self.date_images.is_empty()
            || self.members.is_empty()
            || self.id != self.computed_id()?
        {
            return Err(data_contract_error("invalid snapshot manifest header"));
        }
        let mut expected_total = 0u64;
        let mut ordinals = BTreeSet::new();
        let mut lower_names = BTreeSet::new();
        let mut digests = BTreeMap::new();
        for (ordinal, image) in self.date_images.iter().enumerate() {
            if image.range.start() < self.range.start() || image.range.end() > self.range.end() {
                return Err(data_contract_error(
                    "date image lies outside snapshot range",
                ));
            }
            match image.role {
                MiningDateImageRole::Train | MiningDateImageRole::Validation
                    if image.fold_ordinal.is_none() =>
                {
                    return Err(data_contract_error("fold image requires an ordinal"));
                }
                MiningDateImageRole::FinalHoldout if image.fold_ordinal.is_some() => {
                    return Err(data_contract_error(
                        "final holdout cannot carry a fold ordinal",
                    ));
                }
                _ => {}
            }
            if ordinal > 0 {
                let prior = &self.date_images[ordinal - 1];
                if prior.range.end() >= image.range.start() {
                    return Err(data_contract_error("date images overlap or are unordered"));
                }
            }
        }
        for member in &self.members {
            if !valid_relative_name(&member.relative_name)
                || !valid_sha256(&member.sha256)
                || member.byte_len == 0
                || usize::try_from(member.date_image_ordinal)
                    .ok()
                    .is_none_or(|ordinal| ordinal >= self.date_images.len())
                || !lower_names.insert(member.relative_name.to_ascii_lowercase())
            {
                return Err(data_contract_error("invalid snapshot member"));
            }
            if let Some(previous) = digests.insert(&member.sha256, member.date_image_ordinal)
                && previous != member.date_image_ordinal
            {
                return Err(data_contract_error("member digest spans date images"));
            }
            ordinals.insert(member.date_image_ordinal);
            expected_total = expected_total
                .checked_add(member.byte_len)
                .ok_or_else(|| resource_error("snapshot byte total overflow"))?;
        }
        if !self
            .members
            .windows(2)
            .all(|pair| pair[0].relative_name < pair[1].relative_name)
            || ordinals.len() != self.date_images.len()
            || expected_total != self.total_bytes
        {
            return Err(data_contract_error("snapshot member roster mismatch"));
        }
        Ok(())
    }

    pub fn canonical_bytes(&self) -> Result<Vec<u8>, DataError> {
        self.validate()?;
        let wire = ManifestWire {
            format_version: self.format_version,
            id: self.id.clone(),
            dataset: self.dataset.clone(),
            data_version_fingerprint: self.data_version_fingerprint.clone(),
            range: self.range,
            cutoff_micros: self.cutoff.micros(),
            generation: self.generation,
            calendar_fingerprint: self.calendar_fingerprint.clone(),
            market: self.market.clone(),
            frequency: frequency_code(self.frequency)?.to_string(),
            universe_selection_fingerprint: self.universe_selection_fingerprint.clone(),
            instrument_ids: self.instrument_ids.clone(),
            date_images: self.date_images.clone(),
            members: self.members.clone(),
            total_bytes: self.total_bytes,
        };
        serde_json::to_vec(&wire)
            .map_err(|error| data_contract_error(format!("manifest encode failed: {error}")))
    }

    pub fn decode_canonical(
        bytes: &[u8],
        max_manifest_bytes: u64,
        max_task_allocation_bytes: usize,
    ) -> Result<Self, DataError> {
        let max_input_bytes = usize::try_from(max_manifest_bytes)
            .map_err(|_| resource_error("manifest byte cap exceeds host width"))?;
        if bytes.len() > max_input_bytes {
            return Err(resource_error("manifest exceeds byte cap"));
        }
        let wire: ManifestWire = deserialize_json_bounded(
            bytes,
            JsonLimits::new(max_input_bytes.min(max_task_allocation_bytes), 16),
        )
        .map_err(|error| resource_error(error.to_string()))?;
        let manifest = Self {
            format_version: wire.format_version,
            id: wire.id,
            dataset: wire.dataset,
            data_version_fingerprint: wire.data_version_fingerprint,
            range: wire.range,
            cutoff: Timestamp::from_micros(wire.cutoff_micros),
            generation: wire.generation,
            calendar_fingerprint: wire.calendar_fingerprint,
            market: wire.market,
            frequency: match wire.frequency.as_str() {
                "1d" => Frequency::D1,
                _ => return Err(data_contract_error("unknown snapshot frequency")),
            },
            universe_selection_fingerprint: wire.universe_selection_fingerprint,
            instrument_ids: wire.instrument_ids,
            date_images: wire.date_images,
            members: wire.members,
            total_bytes: wire.total_bytes,
        };
        manifest.validate()?;
        if manifest.canonical_bytes()? != bytes {
            return Err(data_contract_error("manifest is not canonical JSON"));
        }
        Ok(manifest)
    }

    pub fn seal(mut self) -> Result<Self, DataError> {
        self.id = MiningDataSnapshotId::parse("0".repeat(64))?;
        self.id = self.computed_id()?;
        self.validate()?;
        Ok(self)
    }
}

pub(super) fn validate_snapshot_request(
    visibility: &VisibilityCtx,
    request: &MiningDataSnapshotRequest,
) -> Result<(), DataError> {
    let VisibilityCtx::Research(research) = visibility else {
        return Err(data_contract_error(
            "distributed mining snapshots require Research visibility",
        ));
    };
    let exact_cutoff = match research.cutoff() {
        ResearchCutoff::Instant(cutoff) => cutoff == request.cutoff,
        ResearchCutoff::Date(cutoff) => request
            .cutoff
            .date_in(alfars_core::time::MarketTz::Utc)
            .is_ok_and(|day| cutoff == TradingDate::from(day)),
    };
    if request.format_version != 1
        || !exact_cutoff
        || u64::from(research.generation()) != request.generation
        || request.market != "CN"
        || request.frequency != Frequency::D1
        || request.max_manifest_members == 0
        || request.max_manifest_bytes == 0
        || request.max_snapshot_bytes == 0
        || request.max_task_allocation_bytes == 0
        || !valid_sha256(&request.universe_selection_fingerprint)
        || request.instrument_ids.is_empty()
        || !request
            .instrument_ids
            .windows(2)
            .all(|pair| pair[0] < pair[1])
        || request.date_images.len() < 3
        || request.date_images.len().is_multiple_of(2)
        || request
            .date_images
            .first()
            .is_none_or(|image| image.range.start() != request.range.start())
        || request
            .date_images
            .last()
            .is_none_or(|image| image.range.end() != request.range.end())
    {
        return Err(data_contract_error("invalid snapshot request"));
    }
    let fold_count = (request.date_images.len() - 1) / 2;
    for fold in 0..fold_count {
        let train = &request.date_images[fold * 2];
        let validation = &request.date_images[fold * 2 + 1];
        let expected =
            u32::try_from(fold).map_err(|_| resource_error("fold ordinal exceeds u32"))?;
        if train.role != MiningDateImageRole::Train
            || validation.role != MiningDateImageRole::Validation
            || train.fold_ordinal != Some(expected)
            || validation.fold_ordinal != Some(expected)
            || train.range.end() >= validation.range.start()
        {
            return Err(data_contract_error("invalid train/validation image roster"));
        }
    }
    let final_holdout = request
        .date_images
        .last()
        .ok_or_else(|| data_contract_error("missing final-holdout image"))?;
    if final_holdout.role != MiningDateImageRole::FinalHoldout
        || final_holdout.fold_ordinal.is_some()
    {
        return Err(data_contract_error("invalid final-holdout image"));
    }
    if !request
        .date_images
        .windows(2)
        .all(|pair| pair[0].range.end() < pair[1].range.start())
    {
        return Err(data_contract_error("date images overlap or are unordered"));
    }
    Ok(())
}

pub(super) fn hash_regular_file(path: &Path) -> Result<(u64, String), DataError> {
    let metadata = std::fs::symlink_metadata(path).map_err(|error| {
        data_contract_error(format!("snapshot member metadata failed: {error}"))
    })?;
    if !metadata.file_type().is_file() || metadata.file_type().is_symlink() || metadata.len() == 0 {
        return Err(data_contract_error(
            "snapshot member must be a nonempty regular file",
        ));
    }
    let mut file = File::open(path)
        .map_err(|error| data_contract_error(format!("snapshot member open failed: {error}")))?;
    let mut digest = Sha256Hasher::new();
    let mut observed = 0u64;
    let mut buffer = [0u8; 65_536];
    loop {
        let count = file.read(&mut buffer).map_err(|error| {
            data_contract_error(format!("snapshot member read failed: {error}"))
        })?;
        if count == 0 {
            break;
        }
        observed = observed
            .checked_add(u64::try_from(count).map_err(|_| resource_error("read size overflow"))?)
            .ok_or_else(|| resource_error("snapshot member size overflow"))?;
        digest.update(&buffer[..count]);
    }
    if observed != metadata.len() {
        return Err(data_contract_error("snapshot member changed while hashing"));
    }
    Ok((observed, digest.finalize_hex()))
}

pub(super) fn snapshot_member_path(root: &Path, relative_name: &str) -> Result<PathBuf, DataError> {
    if !valid_relative_name(relative_name) {
        return Err(data_contract_error("invalid snapshot member relative name"));
    }
    Ok(root.join("hive").join(relative_name))
}

pub(super) fn member_roster_fingerprint(
    members: &[MiningDataSnapshotMember],
    cutoff: Timestamp,
    generation: u64,
    calendar_fingerprint: &str,
) -> String {
    let mut digest = Sha256Hasher::new();
    digest.update(b"alfars.mining-data-version.v1\0");
    digest.update(cutoff.micros().to_be_bytes());
    digest.update(generation.to_be_bytes());
    digest.update((calendar_fingerprint.len() as u64).to_be_bytes());
    digest.update(calendar_fingerprint.as_bytes());
    for member in members {
        digest.update((member.relative_name.len() as u64).to_be_bytes());
        digest.update(member.relative_name.as_bytes());
        digest.update(member.byte_len.to_be_bytes());
        digest.update(member.sha256.as_bytes());
        digest.update(member.date_image_ordinal.to_be_bytes());
    }
    digest.finalize_hex()
}
