//! Immutable, portable Data snapshots for distributed research mining.
//!
//! The worker sees only a canonical manifest plus verified immutable member
//! readers. It never receives a raw Data root or a process-local dataset
//! handle.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use arrow::array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    AssembledDataEnv, AssetClass, CalendarKind, CalendarVersion, CaliberDecl, ColumnSlice,
    DataError, DataVersion, DatasetDescriptor, DatasetHandle, DatasetRegistry, DisclosureDecl,
    FieldName, InstrumentId, MissingReason, Panel, PanelCalendarLineage, PanelCore,
    PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule, PoolSnapshotVersion, SchemaVersion,
    SourceId, StorageHandle, configured_tushare_dataset_root,
};
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::time::{
    Date, DateRange, Frequency, ResearchCutoff, Timestamp, TradingDate, VisibilityCtx,
};

pub const TUSHARE_HIVE_DAILY_SCHEMA_SHA256: &str =
    "598a4217061ef14ff31c3acd9ac4a3a7b69e95d7ee2adccb690d7e1dfdd39cd0";
pub const TUSHARE_HIVE_DAILY_MAPPING_SHA256: &str =
    "ea6cb3977c1b456804d098d13bac0b6092e35d55b39affef47da572bc9bcc7d3";
pub const TUSHARE_HIVE_DAILY_DATASET_SHA256: &str =
    "245ad72a128df1fb3e3a90f4d74295546341e082ecc612a1c3428fc52842ce4e";

const SCHEMA_DOMAIN: &[u8] = b"alfars.tushare-hive-daily.schema.v1";
const MAPPING_DOMAIN: &[u8] = b"alfars.tushare-hive-daily.mapping.v1";
const DATASET_DOMAIN: &[u8] = b"alfars.tushare-hive-daily.dataset.v1";
const MANIFEST_DOMAIN: &[u8] = b"alfars.mining-data-snapshot-manifest.v1";

const SCHEMA_PAYLOAD: &str = concat!(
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

const MAPPING_PAYLOAD: &str = concat!(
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

const DATASET_PAYLOAD: &str = concat!(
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

fn data_contract_error(detail: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("distributed mining data contract: {}", detail.into()),
    }
}

fn resource_error(detail: impl Into<String>) -> DataError {
    DataError::ResourceLimit {
        detail: detail.into(),
    }
}

fn domain_sha256(domain: &[u8], payload: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(domain);
    digest.update([0]);
    digest.update(payload);
    format!("{:x}", digest.finalize())
}

fn raw_sha256(payload: &[u8]) -> String {
    format!("{:x}", Sha256::digest(payload))
}

fn valid_sha256(value: &str) -> bool {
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

    fn validate(&self) -> Result<(), DataError> {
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

fn frequency_code(frequency: Frequency) -> Result<&'static str, DataError> {
    match frequency {
        Frequency::D1 => Ok("1d"),
        _ => Err(data_contract_error(
            "distributed mining requires daily frequency",
        )),
    }
}

fn valid_relative_name(name: &str) -> bool {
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

    fn validate(&self) -> Result<(), DataError> {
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

fn validate_snapshot_request(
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

fn hash_regular_file(path: &Path) -> Result<(u64, String), DataError> {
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
    let mut digest = Sha256::new();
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
    Ok((observed, format!("{:x}", digest.finalize())))
}

fn snapshot_member_path(root: &Path, relative_name: &str) -> Result<PathBuf, DataError> {
    if !valid_relative_name(relative_name) {
        return Err(data_contract_error("invalid snapshot member relative name"));
    }
    Ok(root.join("hive").join(relative_name))
}

fn member_roster_fingerprint(
    members: &[MiningDataSnapshotMember],
    cutoff: Timestamp,
    generation: u64,
    calendar_fingerprint: &str,
) -> String {
    let mut digest = Sha256::new();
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
    format!("{:x}", digest.finalize())
}

pub(crate) trait MiningSnapshotEnvImpl {
    fn mining_data_snapshot_impl(
        &self,
        visibility: &VisibilityCtx,
        request: &MiningDataSnapshotRequest,
    ) -> Result<MiningDataSnapshotManifest, DataError>;

    fn open_mining_data_member_impl(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        relative_name: &str,
        max_task_allocation_bytes: usize,
    ) -> Result<MiningDataMemberReader, DataError>;

    fn mining_task_data_view_impl(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        permitted_date_images: &[MiningDateImage],
        max_task_allocation_bytes: usize,
    ) -> Result<MiningTaskDataView, DataError>;
}

impl MiningSnapshotEnvImpl for AssembledDataEnv {
    fn mining_data_snapshot_impl(
        &self,
        visibility: &VisibilityCtx,
        request: &MiningDataSnapshotRequest,
    ) -> Result<MiningDataSnapshotManifest, DataError> {
        validate_snapshot_request(visibility, request)?;
        let dataset_name = self
            .datasets
            .iter()
            .find_map(|(name, handle)| (*handle == request.dataset).then_some(name.as_str()))
            .ok_or_else(|| data_contract_error("unknown physical dataset handle"))?;
        self.require_ordinary_dataset(dataset_name)?;
        let root = configured_tushare_dataset_root(
            &self.dataset_sources,
            &self.tushare_roots,
            dataset_name,
        )
        .ok_or_else(|| data_contract_error("dataset is not a registered Tushare source"))?;
        let root = Path::new(root);
        if !root.is_absolute() {
            return Err(data_contract_error("Tushare root must be absolute"));
        }
        let calendar = self.bound_calendar()?;
        let calendar_fingerprint = calendar.lineage().content_fingerprint().to_string();
        if !valid_sha256(&calendar_fingerprint) {
            return Err(data_contract_error("calendar fingerprint is not SHA-256"));
        }
        let mut members = Vec::new();
        let estimated = request
            .date_images
            .iter()
            .try_fold(0usize, |count, image| {
                let days =
                    usize::try_from(image.range.end().days() - image.range.start().days() + 1)
                        .ok()?;
                count.checked_add(days.checked_mul(2)?)
            })
            .ok_or_else(|| resource_error("snapshot member count overflow"))?;
        if estimated > request.max_manifest_members {
            return Err(resource_error("snapshot member preflight exceeds cap"));
        }
        members
            .try_reserve_exact(estimated)
            .map_err(|_| resource_error("snapshot member reservation failed"))?;
        let mut total_bytes = 0u64;
        for (image_ordinal, image) in request.date_images.iter().enumerate() {
            let ordinal = u32::try_from(image_ordinal)
                .map_err(|_| resource_error("snapshot image ordinal overflow"))?;
            let mut day = image.range.start();
            let mut image_members = 0usize;
            loop {
                let ymd = chrono::NaiveDate::try_from(day)
                    .map_err(|_| data_contract_error("snapshot date is outside calendar range"))?
                    .format("%Y%m%d")
                    .to_string();
                let daily_name = format!("daily/trade_date={ymd}/{ymd}.parquet");
                let factor_name = format!("adj_factor/trade_date={ymd}/{ymd}.parquet");
                let daily_path = snapshot_member_path(root, &daily_name)?;
                let factor_path = snapshot_member_path(root, &factor_name)?;
                let daily_exists = daily_path.is_file();
                let factor_exists = factor_path.is_file();
                if daily_exists != factor_exists {
                    return Err(data_contract_error(format!(
                        "Tushare daily/adj_factor pair is incomplete for {ymd}"
                    )));
                }
                if daily_exists {
                    for (relative_name, path) in
                        [(daily_name, daily_path), (factor_name, factor_path)]
                    {
                        let (byte_len, sha256) = hash_regular_file(&path)?;
                        total_bytes = total_bytes
                            .checked_add(byte_len)
                            .ok_or_else(|| resource_error("snapshot byte total overflow"))?;
                        if total_bytes > request.max_snapshot_bytes {
                            return Err(resource_error("snapshot bytes exceed cap"));
                        }
                        members.push(MiningDataSnapshotMember {
                            relative_name,
                            byte_len,
                            sha256,
                            date_image_ordinal: ordinal,
                        });
                        image_members += 1;
                    }
                }
                if day == image.range.end() {
                    break;
                }
                day = day
                    .add_days(1)
                    .ok_or_else(|| resource_error("snapshot date increment overflow"))?;
            }
            if image_members == 0 {
                return Err(data_contract_error("date image has no physical members"));
            }
        }
        members.sort_unstable_by(|left, right| left.relative_name.cmp(&right.relative_name));
        if members.len() > request.max_manifest_members {
            return Err(resource_error("snapshot member count exceeds cap"));
        }
        let data_version_fingerprint = member_roster_fingerprint(
            &members,
            request.cutoff,
            request.generation,
            &calendar_fingerprint,
        );
        let manifest = MiningDataSnapshotManifest {
            format_version: 1,
            id: MiningDataSnapshotId::parse("0".repeat(64))?,
            dataset: MiningPortableDatasetDecl::tushare_hive_daily_v1()?,
            data_version_fingerprint,
            range: request.range,
            cutoff: request.cutoff,
            generation: request.generation,
            calendar_fingerprint,
            market: request.market.clone(),
            frequency: request.frequency,
            universe_selection_fingerprint: request.universe_selection_fingerprint.clone(),
            instrument_ids: request.instrument_ids.clone(),
            date_images: request.date_images.clone(),
            members,
            total_bytes,
        }
        .seal()?;
        let manifest_bytes = manifest.canonical_bytes()?;
        if u64::try_from(manifest_bytes.len()).unwrap_or(u64::MAX) > request.max_manifest_bytes {
            return Err(resource_error("canonical manifest exceeds cap"));
        }
        Ok(manifest)
    }

    fn open_mining_data_member_impl(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        relative_name: &str,
        max_task_allocation_bytes: usize,
    ) -> Result<MiningDataMemberReader, DataError> {
        for (source, _) in &self.sources {
            self.require_ordinary_source(source)?;
        }
        manifest.validate()?;
        let VisibilityCtx::Research(research) = visibility else {
            return Err(data_contract_error(
                "distributed mining member reads require Research visibility",
            ));
        };
        let exact_cutoff = match research.cutoff() {
            ResearchCutoff::Instant(cutoff) => cutoff == manifest.cutoff,
            ResearchCutoff::Date(cutoff) => manifest
                .cutoff
                .date_in(alfars_core::time::MarketTz::Utc)
                .is_ok_and(|day| cutoff == TradingDate::from(day)),
        };
        if !exact_cutoff || u64::from(research.generation()) != manifest.generation {
            return Err(data_contract_error(
                "snapshot member visibility does not match the manifest owner",
            ));
        }
        let descriptor = manifest
            .members
            .iter()
            .find(|member| member.relative_name == relative_name)
            .ok_or_else(|| data_contract_error("member is not in snapshot manifest"))?;
        let descriptor_len = usize::try_from(descriptor.byte_len)
            .map_err(|_| resource_error("member length exceeds host width"))?;
        if descriptor_len > max_task_allocation_bytes {
            return Err(resource_error("member exceeds task allocation cap"));
        }
        let mut selected_path = None;
        let mut examined_roots = BTreeSet::new();
        for (dataset_name, _) in &self.datasets {
            let Some(root) = configured_tushare_dataset_root(
                &self.dataset_sources,
                &self.tushare_roots,
                dataset_name,
            ) else {
                continue;
            };
            let root = PathBuf::from(root);
            if !examined_roots.insert(root.clone()) {
                continue;
            }
            let path = snapshot_member_path(&root, relative_name)?;
            if !path.is_file() {
                continue;
            }
            let (byte_len, sha256) = hash_regular_file(&path)?;
            if byte_len != descriptor.byte_len || sha256 != descriptor.sha256 {
                continue;
            }
            if selected_path.replace(path).is_some() {
                return Err(data_contract_error(
                    "snapshot member matches more than one registered Tushare root",
                ));
            }
        }
        let path = selected_path.ok_or_else(|| {
            data_contract_error("snapshot member is absent or drifted in registered sources")
        })?;
        let mut file = File::open(path)
            .map_err(|error| data_contract_error(format!("member reopen failed: {error}")))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|error| data_contract_error(format!("member seek failed: {error}")))?;
        Ok(MiningDataMemberReader::new(Box::new(file)))
    }

    fn mining_task_data_view_impl(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        permitted_date_images: &[MiningDateImage],
        max_task_allocation_bytes: usize,
    ) -> Result<MiningTaskDataView, DataError> {
        for (source, _) in &self.sources {
            self.require_ordinary_source(source)?;
        }
        struct Source<'a> {
            env: &'a AssembledDataEnv,
            visibility: &'a VisibilityCtx,
            manifest: &'a MiningDataSnapshotManifest,
            cap: usize,
        }
        impl MiningSnapshotMemberSource for Source<'_> {
            fn open_member(
                &self,
                member: &MiningDataSnapshotMember,
            ) -> Result<Box<dyn Read + Send>, DataError> {
                let reader = self.env.open_mining_data_member(
                    self.visibility,
                    self.manifest,
                    &member.relative_name,
                    self.cap,
                )?;
                Ok(reader.inner)
            }
        }
        let bytes = manifest.canonical_bytes()?;
        MiningTaskDataView::from_verified_cache(
            &bytes,
            &manifest.id,
            permitted_date_images,
            &Source {
                env: self,
                visibility,
                manifest,
                cap: max_task_allocation_bytes,
            },
            u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            max_task_allocation_bytes,
        )
    }
}

pub struct MiningDataMemberReader {
    inner: Box<dyn Read + Send>,
}

impl MiningDataMemberReader {
    pub fn new(inner: Box<dyn Read + Send>) -> Self {
        Self { inner }
    }
}

impl Read for MiningDataMemberReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buffer)
    }
}

pub trait MiningSnapshotMemberSource {
    fn open_member(
        &self,
        member: &MiningDataSnapshotMember,
    ) -> Result<Box<dyn Read + Send>, DataError>;
}

#[derive(Debug)]
struct VerifiedMiningMember {
    descriptor: MiningDataSnapshotMember,
    bytes: Bytes,
}

#[derive(Debug)]
pub struct MiningTaskDataView {
    manifest: MiningDataSnapshotManifest,
    permitted_date_image_ordinals: BTreeSet<u32>,
    members: Vec<VerifiedMiningMember>,
}

pub struct MiningPortablePhase {
    pub panel: Panel,
    pub returns: Vec<ColumnSlice>,
    pub input_fingerprint: String,
    pub cutoff_micros: u64,
    pub generation: u64,
    pub calendar_fingerprint: String,
}

#[derive(Default)]
struct PortableDailyRow {
    open: Option<f64>,
    high: Option<f64>,
    low: Option<f64>,
    close: Option<f64>,
    prev_close: Option<f64>,
    volume: Option<f64>,
    amount: Option<f64>,
    adj_factor: f64,
}

fn parquet_batch(bytes: Bytes) -> Result<RecordBatch, DataError> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .map_err(|error| data_contract_error(format!("portable Parquet open failed: {error}")))?;
    let schema = builder.schema().clone();
    let batches = builder
        .build()
        .map_err(|error| data_contract_error(format!("portable Parquet reader failed: {error}")))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| data_contract_error(format!("portable Parquet decode failed: {error}")))?;
    arrow::compute::concat_batches(&schema, &batches)
        .map_err(|error| data_contract_error(format!("portable Parquet concat failed: {error}")))
}

fn batch_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array, DataError> {
    batch
        .column_by_name(name)
        .map(|array| array.as_ref())
        .ok_or_else(|| data_contract_error(format!("portable column {name:?} is missing")))
}

fn batch_text(batch: &RecordBatch, name: &str, row: usize) -> Result<String, DataError> {
    let array = batch_column(batch, name)?;
    if array.is_null(row) {
        return Err(data_contract_error(format!(
            "portable column {name:?} is null"
        )));
    }
    match array.data_type() {
        DataType::Utf8 => Ok(array
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| data_contract_error("portable column Utf8 downcast failed"))?
            .value(row)
            .to_string()),
        DataType::LargeUtf8 => Ok(array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .ok_or_else(|| data_contract_error("portable column LargeUtf8 downcast failed"))?
            .value(row)
            .to_string()),
        other => Err(data_contract_error(format!(
            "portable column {name:?} has unsupported text type {other:?}"
        ))),
    }
}

fn batch_number(
    batch: &RecordBatch,
    name: &str,
    row: usize,
    required: bool,
) -> Result<Option<f64>, DataError> {
    let array = batch_column(batch, name)?;
    if array.is_null(row) || matches!(array.data_type(), DataType::Null) {
        return if required {
            Err(data_contract_error(format!(
                "portable column {name:?} is null"
            )))
        } else {
            Ok(None)
        };
    }
    let value = match array.data_type() {
        DataType::Float64 => array
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| data_contract_error("portable column Float64 downcast failed"))?
            .value(row),
        DataType::Float32 => f64::from(
            array
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| data_contract_error("portable column Float32 downcast failed"))?
                .value(row),
        ),
        DataType::Int64 => array
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| data_contract_error("portable column Int64 downcast failed"))?
            .value(row) as f64,
        DataType::Int32 => f64::from(
            array
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| data_contract_error("portable column Int32 downcast failed"))?
                .value(row),
        ),
        DataType::UInt64 => array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| data_contract_error("portable column UInt64 downcast failed"))?
            .value(row) as f64,
        DataType::UInt32 => f64::from(
            array
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| data_contract_error("portable column UInt32 downcast failed"))?
                .value(row),
        ),
        DataType::Utf8 | DataType::LargeUtf8 => batch_text(batch, name, row)?
            .parse::<f64>()
            .map_err(|error| {
                data_contract_error(format!("portable column {name:?} is not numeric: {error}"))
            })?,
        other => {
            return Err(data_contract_error(format!(
                "portable column {name:?} has unsupported numeric type {other:?}"
            )));
        }
    };
    if !value.is_finite() {
        return Err(data_contract_error(format!(
            "portable column {name:?} is nonfinite"
        )));
    }
    Ok(Some(value))
}

fn batch_date_text(batch: &RecordBatch, name: &str, row: usize) -> Result<String, DataError> {
    let array = batch_column(batch, name)?;
    if array.is_null(row) {
        return Err(data_contract_error(format!(
            "portable column {name:?} is null"
        )));
    }
    Ok(match array.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 => batch_text(batch, name, row)?,
        DataType::Int64 => array
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| data_contract_error("portable column Int64 downcast failed"))?
            .value(row)
            .to_string(),
        DataType::Int32 => array
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| data_contract_error("portable column Int32 downcast failed"))?
            .value(row)
            .to_string(),
        DataType::UInt64 => array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| data_contract_error("portable column UInt64 downcast failed"))?
            .value(row)
            .to_string(),
        DataType::UInt32 => array
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| data_contract_error("portable column UInt32 downcast failed"))?
            .value(row)
            .to_string(),
        other => {
            return Err(data_contract_error(format!(
                "portable column {name:?} has unsupported date type {other:?}"
            )));
        }
    })
}

fn partition_date(relative_name: &str) -> Result<(String, bool), DataError> {
    let mut components = relative_name.split('/');
    let product = components
        .next()
        .ok_or_else(|| data_contract_error("portable member has no product"))?;
    let partition = components
        .next()
        .and_then(|value| value.strip_prefix("trade_date="))
        .ok_or_else(|| data_contract_error("portable member has no trade_date partition"))?;
    let file = components
        .next()
        .ok_or_else(|| data_contract_error("portable member has no file"))?;
    if components.next().is_some()
        || partition.len() != 8
        || !partition.bytes().all(|byte| byte.is_ascii_digit())
        || file != format!("{partition}.parquet")
    {
        return Err(data_contract_error("portable member path is not canonical"));
    }
    match product {
        "daily" => Ok((partition.to_string(), true)),
        "adj_factor" => Ok((partition.to_string(), false)),
        _ => Err(data_contract_error(
            "portable member product is unsupported",
        )),
    }
}

fn yyyymmdd_date(value: &str) -> Result<Date, DataError> {
    let year = value[0..4]
        .parse::<i32>()
        .map_err(|_| data_contract_error("portable partition year is invalid"))?;
    let month = value[4..6]
        .parse::<u8>()
        .map_err(|_| data_contract_error("portable partition month is invalid"))?;
    let day = value[6..8]
        .parse::<u8>()
        .map_err(|_| data_contract_error("portable partition day is invalid"))?;
    Date::from_civil(year, month, day)
        .ok_or_else(|| data_contract_error("portable partition date is invalid"))
}

fn portable_field_value(row: &PortableDailyRow, field: &str) -> Result<Option<f64>, DataError> {
    Ok(match field {
        "open" => row.open,
        "high" => row.high,
        "low" => row.low,
        "close" => row.close,
        "prev_close" => row.prev_close,
        "volume" => row.volume,
        "amount" => row.amount,
        "adj_factor" => Some(row.adj_factor),
        "vwap" => match (row.amount, row.volume) {
            (Some(amount), Some(volume)) if volume != 0.0 => {
                let value = amount / volume;
                value.is_finite().then_some(value)
            }
            _ => None,
        },
        _ => {
            return Err(data_contract_error(format!(
                "portable Mine field {field:?} is unsupported"
            )));
        }
    })
}

impl MiningTaskDataView {
    pub fn from_verified_cache(
        manifest_bytes: &[u8],
        expected_snapshot_id: &MiningDataSnapshotId,
        permitted_date_images: &[MiningDateImage],
        source: &dyn MiningSnapshotMemberSource,
        max_manifest_bytes: u64,
        max_task_allocation_bytes: usize,
    ) -> Result<Self, DataError> {
        let manifest = MiningDataSnapshotManifest::decode_canonical(
            manifest_bytes,
            max_manifest_bytes,
            max_task_allocation_bytes,
        )?;
        if &manifest.id != expected_snapshot_id || permitted_date_images.is_empty() {
            return Err(data_contract_error("snapshot or permitted-image mismatch"));
        }
        let mut permitted = BTreeSet::new();
        for image in permitted_date_images {
            let ordinal = manifest
                .date_images
                .iter()
                .position(|candidate| candidate == image)
                .ok_or_else(|| data_contract_error("foreign permitted date image"))?;
            let ordinal = u32::try_from(ordinal)
                .map_err(|_| resource_error("date image ordinal overflow"))?;
            if !permitted.insert(ordinal) {
                return Err(data_contract_error("duplicate permitted date image"));
            }
        }
        let selected_count = manifest
            .members
            .iter()
            .filter(|member| permitted.contains(&member.date_image_ordinal))
            .count();
        let mut members = Vec::new();
        members
            .try_reserve_exact(selected_count)
            .map_err(|_| resource_error("verified member roster reservation failed"))?;
        let mut retained = manifest_bytes.len();
        for descriptor in manifest
            .members
            .iter()
            .filter(|member| permitted.contains(&member.date_image_ordinal))
        {
            let byte_len = usize::try_from(descriptor.byte_len)
                .map_err(|_| resource_error("member byte length exceeds host width"))?;
            retained = retained
                .checked_add(byte_len)
                .ok_or_else(|| resource_error("verified cache allocation overflow"))?;
            if retained > max_task_allocation_bytes {
                return Err(resource_error("verified cache exceeds task allocation cap"));
            }
            let mut reader = source.open_member(descriptor)?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(byte_len)
                .map_err(|_| resource_error("member byte reservation failed"))?;
            reader
                .by_ref()
                .take(descriptor.byte_len.saturating_add(1))
                .read_to_end(&mut bytes)
                .map_err(|error| data_contract_error(format!("member read failed: {error}")))?;
            if bytes.len() != byte_len || raw_sha256(&bytes) != descriptor.sha256 {
                return Err(data_contract_error("member length or SHA-256 mismatch"));
            }
            members.push(VerifiedMiningMember {
                descriptor: descriptor.clone(),
                bytes: Bytes::from(bytes),
            });
        }
        Ok(Self {
            manifest,
            permitted_date_image_ordinals: permitted,
            members,
        })
    }

    pub fn permitted_date_image_count(&self) -> usize {
        self.permitted_date_image_ordinals.len()
    }

    pub fn portable_phase(
        &self,
        role: MiningDateImageRole,
        window: DateRange,
        requested_fields: &[String],
    ) -> Result<MiningPortablePhase, DataError> {
        let image_ordinal = self
            .manifest
            .date_images
            .iter()
            .enumerate()
            .find_map(|(ordinal, image)| {
                (image.role == role && image.range == window).then_some(ordinal)
            })
            .ok_or_else(|| data_contract_error("portable phase image is absent"))?;
        let image_ordinal = u32::try_from(image_ordinal)
            .map_err(|_| resource_error("portable phase image ordinal overflow"))?;
        if !self.permitted_date_image_ordinals.contains(&image_ordinal) {
            return Err(data_contract_error(
                "portable phase image is outside the task capability",
            ));
        }
        let mut fields = requested_fields.to_vec();
        fields.sort_unstable();
        fields.dedup();
        if fields.len() != requested_fields.len() || fields.is_empty() {
            return Err(data_contract_error(
                "portable phase fields must be nonempty and unique",
            ));
        }
        for field in fields.iter().map(String::as_str) {
            portable_field_value(&PortableDailyRow::default(), field)?;
        }

        let mut partitions = BTreeMap::<String, (Option<Bytes>, Option<Bytes>)>::new();
        for member in self
            .members
            .iter()
            .filter(|member| member.descriptor.date_image_ordinal == image_ordinal)
        {
            let (date, daily) = partition_date(&member.descriptor.relative_name)?;
            let entry = partitions.entry(date).or_default();
            let slot = if daily { &mut entry.0 } else { &mut entry.1 };
            if slot.replace(member.bytes.clone()).is_some() {
                return Err(data_contract_error(
                    "portable phase contains duplicate product partitions",
                ));
            }
        }
        if partitions.is_empty()
            || partitions
                .values()
                .any(|(daily, adjustment)| daily.is_none() || adjustment.is_none())
        {
            return Err(data_contract_error(
                "portable phase requires complete daily/adj_factor pairs",
            ));
        }
        let admitted = self
            .manifest
            .instrument_ids
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let instruments = self
            .manifest
            .instrument_ids
            .iter()
            .copied()
            .map(InstrumentId::new)
            .collect::<Vec<_>>();
        let mut rows_by_date = BTreeMap::<Date, BTreeMap<InstrumentId, PortableDailyRow>>::new();
        for (partition, (daily_bytes, adjustment_bytes)) in partitions {
            let date = yyyymmdd_date(&partition)?;
            if date < window.start() || date > window.end() {
                return Err(data_contract_error(
                    "portable partition lies outside its date image",
                ));
            }
            let adjustment = parquet_batch(
                adjustment_bytes.ok_or_else(|| data_contract_error("missing adj_factor bytes"))?,
            )?;
            let mut factors = BTreeMap::<InstrumentId, f64>::new();
            for row in 0..adjustment.num_rows() {
                if adjustment.column_by_name("trade_date").is_some()
                    && batch_date_text(&adjustment, "trade_date", row)? != partition
                {
                    return Err(data_contract_error(
                        "adj_factor row disagrees with its partition date",
                    ));
                }
                let symbol = batch_text(&adjustment, "ts_code", row)?;
                let instrument = crate::storage::sources::stable_instrument_id(&symbol);
                if !admitted.contains(&instrument.as_u64()) {
                    continue;
                }
                let factor = batch_number(&adjustment, "adj_factor", row, true)?
                    .ok_or_else(|| data_contract_error("missing required adj_factor value"))?;
                if factor <= 0.0 || factors.insert(instrument, factor).is_some() {
                    return Err(data_contract_error(
                        "adj_factor contains an invalid or duplicate admitted row",
                    ));
                }
            }
            let daily = parquet_batch(
                daily_bytes.ok_or_else(|| data_contract_error("missing daily bytes"))?,
            )?;
            let mut date_rows = BTreeMap::new();
            for row in 0..daily.num_rows() {
                if daily.column_by_name("trade_date").is_some()
                    && batch_date_text(&daily, "trade_date", row)? != partition
                {
                    return Err(data_contract_error(
                        "daily row disagrees with its partition date",
                    ));
                }
                let symbol = batch_text(&daily, "ts_code", row)?;
                let instrument = crate::storage::sources::stable_instrument_id(&symbol);
                if !admitted.contains(&instrument.as_u64()) {
                    continue;
                }
                let factor = factors
                    .remove(&instrument)
                    .ok_or_else(|| data_contract_error("daily admitted row has no adj_factor"))?;
                let volume = batch_number(&daily, "vol", row, false)?.map(|value| value * 100.0);
                let amount =
                    batch_number(&daily, "amount", row, false)?.map(|value| value * 1000.0);
                let portable = PortableDailyRow {
                    open: batch_number(&daily, "open", row, false)?,
                    high: batch_number(&daily, "high", row, false)?,
                    low: batch_number(&daily, "low", row, false)?,
                    close: batch_number(&daily, "close", row, false)?,
                    prev_close: batch_number(&daily, "pre_close", row, false)?,
                    volume,
                    amount,
                    adj_factor: factor,
                };
                if date_rows.insert(instrument, portable).is_some() {
                    return Err(data_contract_error(
                        "daily contains duplicate admitted instrument rows",
                    ));
                }
            }
            if rows_by_date.insert(date, date_rows).is_some() {
                return Err(data_contract_error("duplicate portable phase date"));
            }
        }
        let dates = rows_by_date
            .keys()
            .map(|date| TradingDate::from_days(u64::from(date.days())))
            .collect::<Vec<_>>();
        if dates.is_empty() {
            return Err(data_contract_error("portable phase has no decoded dates"));
        }
        let cells = dates
            .len()
            .checked_mul(instruments.len())
            .ok_or_else(|| resource_error("portable phase cell count overflow"))?;
        let plane = cells
            .checked_mul(fields.len())
            .ok_or_else(|| resource_error("portable phase plane count overflow"))?;
        let mut values = Vec::new();
        let mut missing = Vec::new();
        values
            .try_reserve_exact(plane)
            .map_err(|_| resource_error("portable phase value reservation failed"))?;
        missing
            .try_reserve_exact(plane)
            .map_err(|_| resource_error("portable phase missing reservation failed"))?;
        for field in &fields {
            for date_rows in rows_by_date.values() {
                for instrument in &instruments {
                    let value = date_rows
                        .get(instrument)
                        .map(|row| portable_field_value(row, field))
                        .transpose()?
                        .flatten();
                    match value {
                        Some(value) if value.is_finite() => {
                            values.push(value);
                            missing.push(None);
                        }
                        _ => {
                            values.push(f64::NAN);
                            missing.push(Some(MissingReason::Missing));
                        }
                    }
                }
            }
        }
        let core = PanelCore::try_new(
            fields.len(),
            dates.clone(),
            instruments.clone(),
            values,
            missing,
        )?;
        let mut registry = DatasetRegistry::new();
        let contract_fields = fields
            .iter()
            .map(|field| {
                registry
                    .catalog()
                    .lookup("1d", field)
                    .cloned()
                    .ok_or_else(|| data_contract_error("portable field is absent from catalog"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let dataset = registry.register(DatasetDescriptor {
            name: "tushare_hive_daily_v1".into(),
            market: "CN".into(),
            asset_class: AssetClass::Equity,
            contract: crate::storage::config::default_contract(contract_fields),
            caliber: CaliberDecl {
                entries: Vec::new(),
            },
            disclosure: DisclosureDecl {
                ready_by: "18:00".into(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            source: SourceId(1),
            storage: StorageHandle::new(1),
        })?;
        let version = DataVersion {
            dataset,
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: self.manifest.data_version_fingerprint.clone(),
            created_at: self.manifest.cutoff,
            supersedes: None,
        };
        let input_fields = fields.iter().map(FieldName::new).collect::<Vec<_>>();
        let lineages = instruments
            .iter()
            .map(|instrument| {
                PanelInputLineage::new(*instrument, input_fields.clone(), version.clone())
            })
            .collect::<Vec<_>>();
        let calendar = PanelCalendarLineage {
            source: "tushare_hive_daily_v1".into(),
            market: "CN".into(),
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            published_at: self.manifest.cutoff,
            rule_schema: crate::panel::PANEL_CALENDAR_RULE_SCHEMA.into(),
            content_fingerprint: self.manifest.calendar_fingerprint.clone(),
        };
        let panel_version = PanelVersion::try_new(
            &registry,
            input_fields,
            lineages,
            self.manifest.cutoff,
            calendar,
            Some(PoolSnapshotVersion::ExplicitContract {
                fingerprint: self.manifest.universe_selection_fingerprint.clone(),
            }),
            PanelPriceBasis::Raw,
            &core,
        )?;
        let panel = Panel::try_new(core, Vec::new(), panel_version)?;
        let mut returns = Vec::new();
        let mut return_fingerprint_plane = Vec::new();
        returns
            .try_reserve_exact(instruments.len())
            .map_err(|_| resource_error("portable return roster reservation failed"))?;
        return_fingerprint_plane
            .try_reserve_exact(cells)
            .map_err(|_| resource_error("portable return plane reservation failed"))?;
        for instrument in &instruments {
            let mut column = Vec::new();
            let mut reasons = Vec::new();
            column
                .try_reserve_exact(dates.len())
                .map_err(|_| resource_error("portable return column reservation failed"))?;
            reasons
                .try_reserve_exact(dates.len())
                .map_err(|_| resource_error("portable return missing reservation failed"))?;
            for date_rows in rows_by_date.values() {
                let value = date_rows.get(instrument).and_then(|row| {
                    row.close.zip(row.prev_close).and_then(|(close, previous)| {
                        (close > 0.0 && previous > 0.0)
                            .then_some(close / previous - 1.0)
                            .filter(|value| value.is_finite())
                    })
                });
                return_fingerprint_plane.push(value);
                match value {
                    Some(value) => {
                        column.push(value);
                        reasons.push(None);
                    }
                    None => {
                        column.push(f64::NAN);
                        reasons.push(Some(MissingReason::Missing));
                    }
                }
            }
            returns.push(ColumnSlice {
                dataset,
                window,
                rows: dates.clone(),
                columns: vec![(FieldName::new("return"), column)],
                missing: vec![(FieldName::new("return"), reasons)],
                marks: Vec::new(),
                version: version.clone(),
            });
        }
        let fingerprint_bytes = serde_json::to_vec(&(
            self.manifest.id.as_str(),
            role,
            window,
            &fields,
            panel.core().to_wire(),
            &return_fingerprint_plane,
        ))
        .map_err(|error| {
            data_contract_error(format!("portable phase fingerprint encode failed: {error}"))
        })?;
        Ok(MiningPortablePhase {
            panel,
            returns,
            input_fingerprint: domain_sha256(
                b"alfars.distributed-portable-mine-phase.v1",
                &fingerprint_bytes,
            ),
            cutoff_micros: self.manifest.cutoff.micros(),
            generation: self.manifest.generation,
            calendar_fingerprint: self.manifest.calendar_fingerprint.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distributed_mining_portable_dataset_fingerprints_exact() {
        let declaration = MiningPortableDatasetDecl::tushare_hive_daily_v1().unwrap();
        assert_eq!(
            declaration.canonical_schema_fingerprint,
            TUSHARE_HIVE_DAILY_SCHEMA_SHA256
        );
        assert_eq!(
            declaration.rename_derive_fingerprint,
            TUSHARE_HIVE_DAILY_MAPPING_SHA256
        );
        assert_eq!(
            declaration.dataset_fingerprint,
            TUSHARE_HIVE_DAILY_DATASET_SHA256
        );
    }
}
