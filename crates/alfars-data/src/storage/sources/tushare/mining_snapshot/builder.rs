//! `AssembledDataEnv` mining snapshot materialization, verified member reader, and portable phase decoder (L1).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use alfars_core::time::{Date, DateRange, Frequency, ResearchCutoff, TradingDate, VisibilityCtx};
use arrow::array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::{
    AssembledDataEnv, AssetClass, CalendarKind, CalendarVersion, CaliberDecl, ColumnSlice,
    DataError, DataVersion, DatasetDescriptor, DatasetRegistry, DisclosureDecl, FieldName,
    InstrumentId, MissingReason, Panel, PanelCalendarLineage, PanelCore, PanelInputLineage,
    PanelPriceBasis, PanelVersion, PitRule, PoolSnapshotVersion, SchemaVersion, SourceId,
    StorageHandle, configured_tushare_dataset_root,
};

use super::types::{
    MiningDataSnapshotId, MiningDataSnapshotManifest, MiningDataSnapshotMember,
    MiningDataSnapshotRequest, MiningDateImage, MiningDateImageRole, MiningPortableDatasetDecl,
    data_contract_error, domain_sha256, hash_regular_file, member_roster_fingerprint, raw_sha256,
    resource_error, snapshot_member_path, valid_sha256, validate_snapshot_request,
};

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
    use super::super::types::{
        TUSHARE_HIVE_DAILY_DATASET_SHA256, TUSHARE_HIVE_DAILY_MAPPING_SHA256,
        TUSHARE_HIVE_DAILY_SCHEMA_SHA256,
    };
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
