//! CR-127: actual daily adjustment observations bound to exact price owners.
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;

use arrow::datatypes::DataType;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use sha2::{Digest, Sha256};

use super::{
    LegacyResearchTushareSourceExt, StablePanelVersion, StablePriceBasis, VersionedPanelInput,
};
use crate::{AssembledDataEnv, DataError, InstrumentId, PanelCore, PanelWire};
use alfars_core::time::TradingDate;

#[cfg(any(test, feature = "test-support"))]
#[path = "share_scale_tests.rs"]
pub mod tests;

const SCHEMA: &str = "daily-share-scale.v1";
const CODE_HISTORY_SCHEMA: &str = "daily-share-scale.v2";

fn invalid(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: format!("daily share scale: {}", reason.into()),
    }
}

fn resource() -> DataError {
    DataError::ResourceLimit {
        detail: "daily share-scale owner or partition exceeds allocation grant".into(),
    }
}

struct HashWriter(Sha256);
impl Write for HashWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn hash(value: &impl serde::Serialize) -> Result<String, DataError> {
    let mut writer = HashWriter(Sha256::new());
    serde_json::to_writer(&mut writer, value)
        .map_err(|e| invalid(format!("owner encoding: {e}")))?;
    Ok(format!("{:x}", writer.0.finalize()))
}

fn core_hash(core: &PanelCore) -> Result<String, DataError> {
    let mut writer = HashWriter(Sha256::new());
    core.write_canonical_wire(&mut writer)?;
    Ok(format!("{:x}", writer.0.finalize()))
}

fn digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// Immutable coordinate evidence. Missing factors are actual unavailable
/// observations, not a fill policy. Construction and physical I/O belong to Data.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyShareScale {
    schema: String,
    source_name: String,
    dataset: String,
    observation: Vec<(String, String)>,
    dates: Vec<TradingDate>,
    instruments: Vec<InstrumentId>,
    symbols: Vec<String>,
    // Raw close, raw VWAP, adjusted close, adjusted VWAP, in this order.
    versions: [StablePanelVersion; 4],
    payloads: [String; 4],
    partitions: Vec<(String, String)>,
    factors: Vec<Option<f64>>,
    close_anchor_rows: Vec<usize>,
    execution_anchor_rows: Vec<usize>,
    anchors: Vec<f64>,
    fingerprint: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "super::security_code_history::deserialize_present_snapshot"
    )]
    security_code_history: Option<super::SecurityCodeHistorySnapshot>,
}

fn compatible_versions(versions: &[StablePanelVersion; 4]) -> Result<(), DataError> {
    let first = &versions[0];
    for (role, version) in versions.iter().enumerate() {
        version.validate_code_history()?;
        if version.security_code_history != first.security_code_history {
            return Err(invalid("price roles have different code-history contexts"));
        }
        let field = if role % 2 == 0 { "close" } else { "vwap" };
        let basis = if role < 2 {
            StablePriceBasis::Raw
        } else {
            StablePriceBasis::BackwardAdjusted {
                anchor: "first_valid".into(),
            }
        };
        if version.market != "CN"
            || version.frequency_code != "1d"
            || version.fields != [field]
            || version.price_basis != basis
            || version.dates != first.dates
            || version.instruments != first.instruments
            || version.as_of_micros != first.as_of_micros
            || version.calendar != first.calendar
            || version.participation_fingerprint != first.participation_fingerprint
            || version.universe != first.universe
            || version.inputs.len() != first.instruments.len()
            || version.fingerprint.is_empty()
        {
            return Err(invalid("price role axes/basis/declaration mismatch"));
        }
        for ((input, base), instrument) in version
            .inputs
            .iter()
            .zip(&first.inputs)
            .zip(&first.instruments)
        {
            if input.instrument != *instrument
                || input.source.current != base.source.current
                || input.source.predecessors != base.source.predecessors
            {
                return Err(invalid("price roles do not share exact source revisions"));
            }
        }
    }
    Ok(())
}

impl DailyShareScale {
    pub fn security_code_history(&self) -> Option<&super::SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }
    fn computed_fingerprint(&self) -> Result<String, DataError> {
        let base = hash(&(
            &self.schema,
            &self.source_name,
            &self.dataset,
            &self.observation,
            &self.dates,
            &self.instruments,
            &self.symbols,
            &self.versions,
            &self.payloads,
            &self.partitions,
            &self.factors,
            &self.close_anchor_rows,
            &self.execution_anchor_rows,
            &self.anchors,
        ))?;
        match &self.security_code_history {
            None => Ok(base),
            Some(context) => {
                context.validate()?;
                hash(&("share-scale-code-history.v1", base, context))
            }
        }
    }

    pub fn validate_integrity(&self) -> Result<(), DataError> {
        let d = self.dates.len();
        let n = self.instruments.len();
        let cells = d.checked_mul(n).ok_or_else(resource)?;
        compatible_versions(&self.versions)?;
        if self
            .versions
            .iter()
            .any(|version| version.security_code_history != self.security_code_history)
        {
            return Err(invalid("share-scale/input code-history context differs"));
        }
        match (&self.security_code_history, self.schema.as_str()) {
            (None, SCHEMA) => {}
            (Some(context), CODE_HISTORY_SCHEMA) => {
                context.validate()?;
                super::security_code_history::validate_context_symbols(
                    Some(context),
                    &self.symbols,
                )?;
                if context.source_name() != self.source_name
                    || context.run_cutoff_micros() != self.versions[0].as_of_micros
                    || context.profiles().iter().any(|profile| {
                        self.instruments
                            .contains(&crate::storage::sources::stable_instrument_id(
                                profile.previous_symbol(),
                            ))
                    })
                {
                    return Err(invalid("share-scale code-history context/axis differs"));
                }
            }
            _ => {
                return Err(invalid(
                    "share-scale schema does not match code-history evidence",
                ));
            }
        }
        if !matches!(self.schema.as_str(), SCHEMA | CODE_HISTORY_SCHEMA)
            || self.source_name.is_empty()
            || self.dataset.is_empty()
            || d == 0
            || n == 0
            || self.dates != self.versions[0].dates
            || self.instruments != self.versions[0].instruments
            || self.dates.windows(2).any(|w| w[0] >= w[1])
            || self.instruments.windows(2).any(|w| w[0] >= w[1])
            || self.symbols.len() != n
            || self.symbols.iter().any(String::is_empty)
            || self.symbols.iter().collect::<BTreeSet<_>>().len() != n
            || self.factors.len() != cells
            || self.anchors.len() != n
            || self.close_anchor_rows.len() != n
            || self.execution_anchor_rows.len() != n
            || self.partitions.len() != d
            || self.payloads.iter().any(|p| !digest(p))
            || self.observation.is_empty()
            || self
                .observation
                .iter()
                .any(|(p, t)| p.is_empty() || t.is_empty())
            || !self.observation.iter().any(|(p, _)| p == "adj_factor")
            || self.versions[0]
                .inputs
                .iter()
                .any(|v| v.source.current.dataset_key != self.dataset)
        {
            return Err(invalid("owner declaration or shape mismatch"));
        }
        for (date, (path, fingerprint)) in self.dates.iter().zip(&self.partitions) {
            let ymd = alfars_core::time::Date::try_from(*date)
                .and_then(chrono::NaiveDate::try_from)
                .map_err(|e| invalid(e.to_string()))?
                .format("%Y%m%d");
            if *path != format!("adj_factor/trade_date={ymd}/{ymd}.parquet") || !digest(fingerprint)
            {
                return Err(invalid("partition identity differs from date axis"));
            }
        }
        for i in 0..n {
            let anchor = self.anchors[i];
            if !anchor.is_finite() || anchor <= 0.0 {
                return Err(invalid("invalid common anchor"));
            }
            for row in [self.close_anchor_rows[i], self.execution_anchor_rows[i]] {
                if row >= d || self.factors[row * n + i].map(f64::to_bits) != Some(anchor.to_bits())
                {
                    return Err(invalid("role anchor does not match observed factor"));
                }
            }
        }
        for (cell, factor) in self.factors.iter().enumerate() {
            if let Some(factor) = factor {
                let scale = *factor / self.anchors[cell % n];
                if !factor.is_finite() || *factor <= 0.0 || !scale.is_finite() || scale <= 0.0 {
                    return Err(invalid("invalid observed factor or share scale"));
                }
            }
        }
        if self.fingerprint != self.computed_fingerprint()? {
            return Err(invalid("owner fingerprint mismatch"));
        }
        Ok(())
    }

    pub fn validate_prices(
        &self,
        close: &VersionedPanelInput,
        execution: &VersionedPanelInput,
    ) -> Result<(), DataError> {
        self.validate_integrity()?;
        for (index, panel) in [(2, close), (3, execution)] {
            if panel.version != self.versions[index]
                || core_hash(&panel.core)? != self.payloads[index]
            {
                return Err(invalid("supplied price owner differs from bound prices"));
            }
        }
        Ok(())
    }

    pub fn dates(&self) -> &[TradingDate] {
        &self.dates
    }
    pub fn instruments(&self) -> &[InstrumentId] {
        &self.instruments
    }
    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub fn close_version(&self) -> &StablePanelVersion {
        &self.versions[2]
    }
    pub fn execution_version(&self) -> &StablePanelVersion {
        &self.versions[3]
    }
    pub fn scale(&self, row: usize, instrument: usize) -> Option<f64> {
        if row >= self.dates.len() || instrument >= self.instruments.len() {
            return None;
        }
        self.factors[row * self.instruments.len() + instrument]
            .map(|f| f / self.anchors[instrument])
    }
}

pub(crate) fn read_factors(
    root: &Path,
    date: TradingDate,
    symbols: &BTreeMap<String, usize>,
    output: &mut [Option<f64>],
    budget: usize,
) -> Result<(String, String), DataError> {
    let ymd = alfars_core::time::Date::try_from(date)
        .and_then(chrono::NaiveDate::try_from)
        .map_err(|e| invalid(e.to_string()))?
        .format("%Y%m%d")
        .to_string();
    let logical = format!("adj_factor/trade_date={ymd}/{ymd}.parquet");
    let bytes = crate::legacy::execution::account_market::read_regular_nofollow(
        root,
        &format!("hive/{logical}"),
        budget / 4,
    )?;
    let fingerprint = format!("{:x}", Sha256::digest(&bytes));
    let compressed = bytes.len();
    let reader = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(bytes))
        .map_err(|e| invalid(format!("adjustment Parquet metadata: {e}")))?;
    let rows = usize::try_from(reader.metadata().file_metadata().num_rows())
        .map_err(|_| invalid("negative Parquet row count"))?;
    let decoded = reader
        .metadata()
        .row_groups()
        .iter()
        .try_fold(0usize, |sum, group| {
            sum.checked_add(usize::try_from(group.total_byte_size()).map_err(|_| resource())?)
                .ok_or_else(resource)
        })?;
    let need = compressed
        .checked_add(decoded.checked_mul(4).ok_or_else(resource)?)
        .and_then(|v| v.checked_add(rows.checked_mul(128)?))
        .and_then(|v| v.checked_add(65536))
        .ok_or_else(resource)?;
    if need > budget {
        return Err(resource());
    }
    for (name, allowed) in [
        ("ts_code", &[DataType::Utf8, DataType::LargeUtf8][..]),
        ("adj_factor", &[DataType::Float64, DataType::Float32][..]),
    ] {
        let field = reader
            .schema()
            .field_with_name(name)
            .map_err(|e| invalid(e.to_string()))?;
        if !allowed.contains(field.data_type()) {
            return Err(invalid(format!("unsupported {name} type")));
        }
    }
    // Hive writes the date as a partition key, omitting it from the file.
    // If a provider file also retains the column, require it to agree.
    let has_date = reader.schema().index_of("trade_date").is_ok();
    if has_date
        && !matches!(
            reader
                .schema()
                .field_with_name("trade_date")
                .expect("existing field")
                .data_type(),
            DataType::Utf8 | DataType::LargeUtf8
        )
    {
        return Err(invalid("unsupported trade_date type"));
    }
    let mut seen = BTreeSet::new();
    for batch in reader.build().map_err(|e| invalid(e.to_string()))? {
        let batch = batch.map_err(|e| invalid(e.to_string()))?;
        for row in 0..batch.num_rows() {
            let symbol = super::universe::cell_str(&batch, "ts_code", row)
                .ok_or_else(|| invalid("null adjustment symbol"))?;
            let Some(&asset) = symbols.get(&symbol) else {
                continue;
            };
            if (has_date
                && super::universe::cell_str(&batch, "trade_date", row).as_deref() != Some(&ymd))
                || !seen.insert(asset)
            {
                return Err(invalid("duplicate or wrong-date adjustment observation"));
            }
            let factor = super::universe::cell_f64(&batch, "adj_factor", row);
            if factor.is_some_and(|f| !f.is_finite() || f <= 0.0) {
                return Err(invalid("non-positive or non-finite adjustment observation"));
            }
            output[asset] = factor;
        }
    }
    Ok((logical, fingerprint))
}

pub(super) trait ShareScaleEnvImpl {
    fn daily_share_scale_impl(
        &self,
        raw_close: &VersionedPanelInput,
        raw_execution: &VersionedPanelInput,
        close: &VersionedPanelInput,
        execution: &VersionedPanelInput,
        allocation_budget_bytes: usize,
    ) -> Result<DailyShareScale, DataError>;
}

impl ShareScaleEnvImpl for AssembledDataEnv {
    fn daily_share_scale_impl(
        &self,
        raw_close: &VersionedPanelInput,
        raw_execution: &VersionedPanelInput,
        close: &VersionedPanelInput,
        execution: &VersionedPanelInput,
        allocation_budget_bytes: usize,
    ) -> Result<DailyShareScale, DataError> {
        let panels = [raw_close, raw_execution, close, execution];
        let dates = close.core.dates();
        let instruments = close.core.instruments();
        let cells = dates
            .len()
            .checked_mul(instruments.len())
            .ok_or_else(resource)?;
        let context_budget = self.code_history_budget(
            &close.version.calendar.source_name,
            3,
            allocation_budget_bytes as u64,
        )? as usize;
        let versions_size = panels.iter().try_fold(0usize, |sum, p| {
            sum.checked_add(
                alfars_core::codec::canonical_json::canonical_json_exact_len(&p.version)
                    .map_err(|_| resource())?,
            )
            .ok_or_else(resource)
        })?;
        let retained = cells
            .checked_mul(160)
            .and_then(|v| v.checked_add(dates.len().checked_mul(1024)?))
            .and_then(|v| v.checked_add(instruments.len().checked_mul(2048)?))
            .and_then(|v| v.checked_add(versions_size.checked_mul(8)?))
            .and_then(|v| v.checked_add(65536))
            .and_then(|v| v.checked_add(PanelCore::canonical_wire_shared_scratch_bytes()?))
            .and_then(|v| v.checked_add(context_budget))
            .ok_or_else(resource)?;
        let partition_budget = allocation_budget_bytes
            .checked_sub(retained)
            .ok_or_else(resource)?;
        if dates.is_empty() || instruments.is_empty() || partition_budget == 0 {
            return Err(invalid("empty axes or allocation grant"));
        }
        let versions = panels.map(|p| p.version.clone());
        let expected_context = self.code_history_snapshot(
            &close.version.calendar.source_name,
            Some(alfars_core::time::Timestamp::from_micros(
                close.version.as_of_micros,
            )),
        )?;
        if versions
            .iter()
            .any(|version| version.security_code_history != expected_context)
        {
            return Err(invalid("share-scale/input code-history context differs"));
        }
        compatible_versions(&versions)?;
        for panel in panels {
            panel
                .version
                .try_into_panel(&PanelWire::from_core(&panel.core), &self.registry)?;
        }
        let dataset = versions[0]
            .inputs
            .first()
            .ok_or_else(|| invalid("no source input"))?
            .source
            .current
            .dataset_key
            .clone();
        if versions[0]
            .inputs
            .iter()
            .any(|v| v.source.current.dataset_key != dataset)
        {
            return Err(invalid("price roles span multiple datasets"));
        }
        let source_name = self
            .dataset_sources
            .get(&dataset)
            .ok_or_else(|| invalid("unbound dataset"))?;
        let root = self
            .tushare_roots
            .get(source_name)
            .ok_or_else(|| invalid("dataset is not TuShare"))?;
        let handle = self.registry.resolve(&dataset)?;
        let descriptor = self.registry.descriptor(&handle);
        if !self
            .sources
            .iter()
            .any(|(name, id)| name == source_name && *id == descriptor.source)
        {
            return Err(invalid("dataset/source handle mismatch"));
        }
        let as_of = alfars_core::time::Timestamp::from_micros(versions[0].as_of_micros);
        if source_name != &close.version.calendar.source_name
            && (self.security_code_history(source_name).is_some()
                || self
                    .security_code_history(&close.version.calendar.source_name)
                    .is_some())
        {
            return Err(invalid("share-scale source differs from calendar source"));
        }
        let security_code_history = self.code_history_snapshot(source_name, Some(as_of))?;
        if security_code_history != expected_context {
            return Err(invalid("share-scale dataset/calendar context differs"));
        }
        let source = crate::storage::sources::tushare::source::TushareHiveSource::new(
            descriptor.source,
            root,
        )
        .with_security_code_history(
            self.security_code_history(source_name).cloned(),
            Some(as_of),
        )?;
        let observation = source.bounded_observation_snapshot(partition_budget)?;
        let symbols = instruments
            .iter()
            .map(|id| {
                self.symbol_ids
                    .get(&id.as_u64())
                    .cloned()
                    .ok_or_else(|| invalid("unbound instrument"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let index = symbols
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i))
            .collect::<BTreeMap<_, _>>();
        super::security_code_history::validate_context_symbols(
            security_code_history.as_ref(),
            &symbols,
        )?;
        if index.len() != instruments.len() {
            return Err(invalid("duplicate symbol binding"));
        }
        let n = instruments.len();
        let mut factors = Vec::new();
        factors.try_reserve_exact(cells).map_err(|_| resource())?;
        factors.resize(cells, None);
        let mut partitions = Vec::with_capacity(dates.len());
        for (t, date) in dates.iter().enumerate() {
            partitions.push(read_factors(
                Path::new(root),
                *date,
                &index,
                &mut factors[t * n..(t + 1) * n],
                partition_budget,
            )?);
        }
        if source.bounded_observation_snapshot(partition_budget)? != observation {
            return Err(invalid("TuShare observations changed during scale read"));
        }
        if security_code_history != self.code_history_snapshot(source_name, Some(as_of))? {
            return Err(invalid("share-scale code-history authority changed"));
        }
        let mut anchor_rows = [Vec::with_capacity(n), Vec::with_capacity(n)];
        let mut anchors = Vec::with_capacity(n);
        for role in 0..2 {
            let raw = panels[role].core.channel_values(0)?;
            let raw_missing = panels[role].core.channel_missing(0)?;
            let adjusted = panels[role + 2].core.channel_values(0)?;
            if raw_missing != panels[role + 2].core.channel_missing(0)? {
                return Err(invalid("raw/adjusted missing reasons differ"));
            }
            for i in 0..n {
                let row = (0..dates.len())
                    .find(|t| raw_missing[t * n + i].is_none() && factors[t * n + i].is_some())
                    .ok_or_else(|| invalid(format!("no real anchor for {}", symbols[i])))?;
                let anchor = factors[row * n + i].expect("anchor found");
                anchor_rows[role].push(row);
                if role == 0 {
                    anchors.push(anchor);
                } else if anchors[i].to_bits() != anchor.to_bits() {
                    return Err(invalid(format!(
                        "close/VWAP anchor factors differ for {}",
                        symbols[i]
                    )));
                }
                for t in 0..dates.len() {
                    let cell = t * n + i;
                    if raw_missing[cell].is_some() {
                        continue;
                    }
                    let factor = factors[cell]
                        .ok_or_else(|| invalid("price has no actual adjustment observation"))?;
                    if raw[cell] <= 0.0
                        || (raw[cell] * factor / anchor).to_bits() != adjusted[cell].to_bits()
                    {
                        return Err(invalid(format!(
                            "price coordinate mismatch at row {t}, symbol {}",
                            symbols[i]
                        )));
                    }
                }
            }
        }
        let [close_anchor_rows, execution_anchor_rows] = anchor_rows;
        let mut output = DailyShareScale {
            schema: if security_code_history.is_some() {
                CODE_HISTORY_SCHEMA
            } else {
                SCHEMA
            }
            .into(),
            source_name: source_name.clone(),
            dataset,
            observation,
            dates: dates.to_vec(),
            instruments: instruments.to_vec(),
            symbols,
            versions,
            payloads: [
                core_hash(&raw_close.core)?,
                core_hash(&raw_execution.core)?,
                core_hash(&close.core)?,
                core_hash(&execution.core)?,
            ],
            partitions,
            factors,
            close_anchor_rows,
            execution_anchor_rows,
            anchors,
            fingerprint: String::new(),
            security_code_history,
        };
        output.fingerprint = output.computed_fingerprint()?;
        output.validate_integrity()?;
        Ok(output)
    }
}
