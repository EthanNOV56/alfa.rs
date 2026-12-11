//! Strict single-factor evidence assembled from a FactorRun panel and the
//! immutable CPU T2 artifact.  This module is measurement-only: it never
//! reruns qcut, execution, or registration.

use std::io::Write;

use sha2::{Digest, Sha256};
use statrs::distribution::{ContinuousCDF, Normal};

use alfars_contracts::domain_ids::expr::{FactorDirection, FactorId};
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_data::PanelWire;
use alfars_data::legacy::research::{DailyTradableState, StablePanelVersion, StablePriceBasis};
use alfars_executor::legacy::serial_matrix::{
    AdditiveBacktestReport, AdditiveMetric, SerialFactorResult,
};
use alfars_expr::legacy::qcut::QcutLabels;

use super::{DiagError, average_ranks, rank_ic};

fn diag_vec<T>(capacity: usize) -> Result<Vec<T>, DiagError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| DiagError::ResourceLimit)?;
    Ok(values)
}

fn digest<T: serde::Serialize>(value: &T) -> Result<String, DiagError> {
    let mut sink = alfars_core::codec::canonical_json::Sha256Sink::new();
    serde_json::to_writer(&mut sink, value).map_err(|_| DiagError::InvalidInput)?;
    let result: String = sink
        .finish()
        .1
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    #[cfg(test)]
    if std::env::var_os("ALFARS_TEST_LABEL_DIGEST_PARITY").is_some() {
        // Genuine bounded verification only: the previous full-buffer path is
        // an identity regression reference, never used by production research.
        let previous = serde_json::to_vec(value).map_err(|_| DiagError::InvalidInput)?;
        assert_eq!(result, format!("{:x}", Sha256::digest(previous)));
    }
    Ok(result)
}

fn canonical_wire<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, DiagError> {
    alfars_core::codec::wire::canonical_wire(value).map_err(Into::into)
}

fn decode_canonical_wire<T: serde::de::DeserializeOwned + serde::Serialize>(
    bytes: &[u8],
) -> Result<T, DiagError> {
    alfars_core::codec::wire::decode_canonical_wire(bytes).map_err(Into::into)
}

fn validate_nonempty_owner_token(value: &str) -> Result<(), DiagError> {
    if value.is_empty()
        || value.trim() != value
        || value.contains('\0')
        || value.chars().any(char::is_control)
    {
        return Err(DiagError::InvalidInput);
    }
    Ok(())
}

pub use alfars_data::legacy::research::{
    FactorLabelEvidence, LabelCaliber, LabelMissingReason, LabelPanel,
};

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorLabelSource {
    pub schema_version: String,
    pub market: String,
    pub factor_dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub factor_participation: Vec<bool>,
    pub factor_mask_fingerprint: Option<String>,
    pub position_return_panel: PanelWire,
    pub input_version: StablePanelVersion,
    pub payload_fingerprint: String,
}

impl FactorLabelSource {
    #[cfg(test)]
    pub fn legacy_payload_fingerprint_for_test(&self) -> Result<String, DiagError> {
        let bytes = serde_json::to_vec(&(
            self.schema_version.as_str(),
            self.market.as_str(),
            &self.factor_dates,
            &self.instruments,
            &self.factor_participation,
            &self.factor_mask_fingerprint,
            &self.position_return_panel,
            &self.input_version,
        ))
        .map_err(|_| DiagError::InvalidInput)?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    pub fn new(
        market: String,
        factor_dates: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        factor_participation: Vec<bool>,
        factor_mask_fingerprint: Option<String>,
        position_return_panel: PanelWire,
        input_version: StablePanelVersion,
    ) -> Result<Self, DiagError> {
        let mut source = Self {
            schema_version: "factor-label-source.v3".into(),
            market,
            factor_dates,
            instruments,
            factor_participation,
            factor_mask_fingerprint,
            position_return_panel,
            input_version,
            payload_fingerprint: String::new(),
        };
        source.payload_fingerprint = digest(&(
            source.schema_version.as_str(),
            source.market.as_str(),
            &source.factor_dates,
            &source.instruments,
            &source.factor_participation,
            &source.factor_mask_fingerprint,
            &source.position_return_panel,
            &source.input_version,
        ))?;
        Ok(source)
    }
}

pub fn build_factor_label_evidence(
    source: &FactorLabelSource,
    caliber: LabelCaliber,
) -> Result<FactorLabelEvidence, DiagError> {
    if source.schema_version != "factor-label-source.v3"
        || source.market != "CN"
        || source.position_return_panel.schema_version != "panel.v1"
        || source.position_return_panel.layout != "channel_date_instrument_c"
        || source.position_return_panel.channel_count != 2
        || source.position_return_panel.dates != source.factor_dates
        || source.position_return_panel.instruments != source.instruments
        || source.input_version.market != source.market
        || source.input_version.frequency_code != "1d"
        || source.input_version.fields != ["close", "prev_close"]
        || source.input_version.dates != source.factor_dates
        || source.input_version.instruments != source.instruments
        || source.input_version.price_basis != StablePriceBasis::Raw
    {
        return Err(DiagError::InvalidInput);
    }
    let source_hash = digest(&(
        source.schema_version.as_str(),
        source.market.as_str(),
        &source.factor_dates,
        &source.instruments,
        &source.factor_participation,
        &source.factor_mask_fingerprint,
        &source.position_return_panel,
        &source.input_version,
    ))?;
    if source_hash != source.payload_fingerprint {
        return Err(DiagError::InvalidInput);
    }
    let n = source.instruments.len();
    let d = source.factor_dates.len();
    let cells = d.checked_mul(n).ok_or(DiagError::InvalidInput)?;
    let panel_cells = cells.checked_mul(2).ok_or(DiagError::InvalidInput)?;
    if n == 0
        || d == 0
        || source.factor_participation.len() != cells
        || source.position_return_panel.values.len() != panel_cells
        || source.position_return_panel.missing.len() != panel_cells
    {
        return Err(DiagError::InvalidInput);
    }
    let output_cells = d.checked_mul(n).ok_or(DiagError::ResourceLimit)?;
    let mut values = diag_vec(output_cells)?;
    let mut missing = diag_vec(output_cells)?;
    for t in 0..d {
        for i in 0..n {
            let factor_cell = t * n + i;
            let reason = if !source.factor_participation[factor_cell] {
                Some(LabelMissingReason::OutsideParticipation)
            } else {
                let close_cell = factor_cell;
                let prev_close_cell = cells + close_cell;
                match (
                    source.position_return_panel.values[close_cell],
                    source.position_return_panel.values[prev_close_cell],
                ) {
                    (None, _) => Some(LabelMissingReason::CloseMissing),
                    (_, None) => Some(LabelMissingReason::PrevCloseMissing),
                    (Some(close), _) if !close.is_finite() || close <= 0.0 => {
                        Some(LabelMissingReason::NonfiniteOrNonpositiveClose)
                    }
                    (_, Some(prev_close)) if !prev_close.is_finite() || prev_close <= 0.0 => {
                        Some(LabelMissingReason::NonfiniteOrNonpositivePrevClose)
                    }
                    (Some(close), Some(prev_close)) => {
                        values.push(Some(close / prev_close - 1.0));
                        missing.push(None);
                        continue;
                    }
                }
            };
            values.push(None);
            missing.push(reason);
        }
        debug_assert_eq!(values.len(), (t + 1) * n);
    }
    let mut panel = LabelPanel {
        schema_version: "factor-label-panel.v3".into(),
        dates: source.factor_dates.clone(),
        instruments: source.instruments.clone(),
        values,
        missing,
        payload_fingerprint: String::new(),
    };
    panel.payload_fingerprint = digest(&(
        panel.schema_version.as_str(),
        &panel.dates,
        &panel.instruments,
        &panel.values,
        &panel.missing,
    ))?;
    let mut evidence = FactorLabelEvidence {
        schema_version: "factor-label-evidence.v3".into(),
        caliber,
        panel,
        source_input_version: source.input_version.clone(),
        source_payload_fingerprint: source.payload_fingerprint.clone(),
        deterministic_fingerprint: String::new(),
    };
    evidence.deterministic_fingerprint = digest(&(
        evidence.schema_version.as_str(),
        evidence.caliber,
        &evidence.panel,
        &evidence.source_input_version,
        evidence.source_payload_fingerprint.as_str(),
    ))?;
    Ok(evidence)
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrictFactorTestBinding {
    pub format_version: u16,
    pub strict_report_fingerprint: String,
    pub test_declaration_fingerprint: String,
    pub factor_panel_fingerprint: String,
    pub participation_mask_fingerprint: String,
    pub label: FactorLabelEvidence,
    pub label_payload_sha256: String,
    pub label_payload_len: u64,
    pub deterministic_fingerprint: String,
}

struct CanonicalHashWriter {
    digest: Sha256,
    len: u64,
}

impl CanonicalHashWriter {
    fn new(prefix: &[u8]) -> Self {
        let mut digest = Sha256::new();
        digest.update(prefix);
        Self { digest, len: 0 }
    }
}

impl Write for CanonicalHashWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.len = self
            .len
            .checked_add(
                u64::try_from(bytes.len())
                    .map_err(|_| std::io::Error::other("canonical owner length overflow"))?,
            )
            .ok_or_else(|| std::io::Error::other("canonical owner length overflow"))?;
        self.digest.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct CanonicalCountWriter(u64);

impl Write for CanonicalCountWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(
                u64::try_from(bytes.len())
                    .map_err(|_| std::io::Error::other("canonical owner length overflow"))?,
            )
            .ok_or_else(|| std::io::Error::other("canonical owner length overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn write_binding_bytes(sink: &mut dyn Write, bytes: &[u8]) -> Result<(), DiagError> {
    sink.write_all(bytes).map_err(|_| DiagError::ResourceLimit)
}

fn write_owner_len(sink: &mut dyn Write, len: usize) -> Result<(), DiagError> {
    write_binding_bytes(
        sink,
        &u64::try_from(len)
            .map_err(|_| DiagError::ResourceLimit)?
            .to_be_bytes(),
    )
}

fn write_owner_key(sink: &mut dyn Write, key: &str) -> Result<(), DiagError> {
    write_owner_len(sink, key.len())?;
    write_binding_bytes(sink, key.as_bytes())
}

fn write_owner_fragment<T: serde::Serialize>(
    sink: &mut dyn Write,
    value: &T,
) -> Result<(), DiagError> {
    write_binding_bytes(sink, &canonical_wire(value)?)
}

fn write_owner_array<T: serde::Serialize>(
    sink: &mut dyn Write,
    values: &[T],
) -> Result<(), DiagError> {
    write_binding_bytes(sink, &[7])?;
    write_owner_len(sink, values.len())?;
    for value in values {
        write_owner_fragment(sink, value)?;
    }
    Ok(())
}

fn write_label_panel_canonical(panel: &LabelPanel, sink: &mut dyn Write) -> Result<(), DiagError> {
    write_binding_bytes(sink, &[8])?;
    write_owner_len(sink, 6)?;
    write_owner_key(sink, "dates")?;
    write_owner_array(sink, &panel.dates)?;
    write_owner_key(sink, "instruments")?;
    write_owner_array(sink, &panel.instruments)?;
    write_owner_key(sink, "missing")?;
    write_owner_array(sink, &panel.missing)?;
    write_owner_key(sink, "payload_fingerprint")?;
    write_owner_fragment(sink, &panel.payload_fingerprint)?;
    write_owner_key(sink, "schema_version")?;
    write_owner_fragment(sink, &panel.schema_version)?;
    write_owner_key(sink, "values")?;
    write_owner_array(sink, &panel.values)
}

fn write_label_canonical(
    label: &FactorLabelEvidence,
    sink: &mut dyn Write,
) -> Result<(), DiagError> {
    write_binding_bytes(sink, &[8])?;
    write_owner_len(sink, 6)?;
    write_owner_key(sink, "caliber")?;
    write_owner_fragment(sink, &label.caliber)?;
    write_owner_key(sink, "deterministic_fingerprint")?;
    write_owner_fragment(sink, &label.deterministic_fingerprint)?;
    write_owner_key(sink, "panel")?;
    write_label_panel_canonical(&label.panel, sink)?;
    write_owner_key(sink, "schema_version")?;
    write_owner_fragment(sink, &label.schema_version)?;
    write_owner_key(sink, "source_input_version")?;
    write_owner_fragment(sink, &label.source_input_version)?;
    write_owner_key(sink, "source_payload_fingerprint")?;
    write_owner_fragment(sink, &label.source_payload_fingerprint)
}

fn label_payload_hash_len(label: &FactorLabelEvidence) -> Result<(u64, String), DiagError> {
    let mut writer = CanonicalHashWriter::new(&[]);
    write_label_canonical(label, &mut writer)?;
    Ok((writer.len, format!("{:x}", writer.digest.finalize())))
}

impl StrictFactorTestBinding {
    fn derive(
        report: &StrictFactorTestReport,
        test_declaration_fingerprint: &str,
        factor_panel_fingerprint: &str,
        participation_mask_fingerprint: &str,
        label: FactorLabelEvidence,
    ) -> Result<Self, DiagError> {
        report.validate()?;
        label.validate()?;
        for fingerprint in [
            report.deterministic_fingerprint.as_str(),
            test_declaration_fingerprint,
            factor_panel_fingerprint,
        ] {
            if fingerprint.len() != 64
                || !fingerprint
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return Err(DiagError::InvalidInput);
            }
        }
        validate_nonempty_owner_token(participation_mask_fingerprint)?;
        let (label_payload_len, label_payload_sha256) = label_payload_hash_len(&label)?;
        let mut binding = Self {
            format_version: 1,
            strict_report_fingerprint: report.deterministic_fingerprint.clone(),
            test_declaration_fingerprint: test_declaration_fingerprint.to_string(),
            factor_panel_fingerprint: factor_panel_fingerprint.to_string(),
            participation_mask_fingerprint: participation_mask_fingerprint.to_string(),
            label,
            label_payload_sha256,
            label_payload_len,
            deterministic_fingerprint: String::new(),
        };
        binding.deterministic_fingerprint = binding.computed_fingerprint()?;
        Ok(binding)
    }

    fn computed_fingerprint(&self) -> Result<String, DiagError> {
        let mut count = CanonicalCountWriter(0);
        self.write_fingerprint_payload(&mut count)?;
        let mut writer = CanonicalHashWriter::new(b"alfars.strict-factor-test-binding-payload\0");
        writer.digest.update(count.0.to_be_bytes());
        self.write_fingerprint_payload(&mut writer)?;
        Ok(format!("{:x}", writer.digest.finalize()))
    }

    fn write_fingerprint_payload(&self, sink: &mut dyn Write) -> Result<(), DiagError> {
        write_binding_bytes(sink, &[7])?;
        write_owner_len(sink, 8)?;
        write_owner_fragment(sink, &self.format_version)?;
        write_owner_fragment(sink, &self.strict_report_fingerprint)?;
        write_owner_fragment(sink, &self.test_declaration_fingerprint)?;
        write_owner_fragment(sink, &self.factor_panel_fingerprint)?;
        write_owner_fragment(sink, &self.participation_mask_fingerprint)?;
        write_label_canonical(&self.label, sink)?;
        write_owner_fragment(sink, &self.label_payload_sha256)?;
        write_owner_fragment(sink, &self.label_payload_len)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        self.label.validate()?;
        let (label_payload_len, label_payload_sha256) = label_payload_hash_len(&self.label)?;
        if self.format_version != 1
            || self.label_payload_len != label_payload_len
            || self.label_payload_sha256 != label_payload_sha256
            || self.computed_fingerprint()? != self.deterministic_fingerprint
        {
            return Err(DiagError::InvalidInput);
        }
        for fingerprint in [
            self.strict_report_fingerprint.as_str(),
            self.test_declaration_fingerprint.as_str(),
            self.factor_panel_fingerprint.as_str(),
            self.deterministic_fingerprint.as_str(),
        ] {
            if fingerprint.len() != 64
                || !fingerprint
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return Err(DiagError::InvalidInput);
            }
        }
        validate_nonempty_owner_token(&self.participation_mask_fingerprint)?;
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, DiagError> {
        self.validate()?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(alfars_core::codec::wire::canonical_wire_len(self)?)
            .map_err(|_| DiagError::ResourceLimit)?;
        self.write_canonical_unchecked(&mut output)?;
        Ok(output)
    }

    pub fn encode_canonical_to(&self, sink: &mut dyn Write) -> Result<(), DiagError> {
        self.validate()?;
        self.write_canonical_unchecked(sink)
    }

    fn write_canonical_unchecked(&self, sink: &mut dyn Write) -> Result<(), DiagError> {
        write_binding_bytes(sink, &[8])?;
        write_owner_len(sink, 9)?;
        write_owner_key(sink, "deterministic_fingerprint")?;
        write_owner_fragment(sink, &self.deterministic_fingerprint)?;
        write_owner_key(sink, "factor_panel_fingerprint")?;
        write_owner_fragment(sink, &self.factor_panel_fingerprint)?;
        write_owner_key(sink, "format_version")?;
        write_owner_fragment(sink, &self.format_version)?;
        write_owner_key(sink, "label")?;
        write_label_canonical(&self.label, sink)?;
        write_owner_key(sink, "label_payload_len")?;
        write_owner_fragment(sink, &self.label_payload_len)?;
        write_owner_key(sink, "label_payload_sha256")?;
        write_owner_fragment(sink, &self.label_payload_sha256)?;
        write_owner_key(sink, "participation_mask_fingerprint")?;
        write_owner_fragment(sink, &self.participation_mask_fingerprint)?;
        write_owner_key(sink, "strict_report_fingerprint")?;
        write_owner_fragment(sink, &self.strict_report_fingerprint)?;
        write_owner_key(sink, "test_declaration_fingerprint")?;
        write_owner_fragment(sink, &self.test_declaration_fingerprint)
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, DiagError> {
        let value: Self = decode_canonical_wire(bytes)?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err(DiagError::InvalidInput);
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrictFactorTestOutput {
    pub report: StrictFactorTestReport,
    pub binding: StrictFactorTestBinding,
}

impl StrictFactorTestOutput {
    pub fn validate(&self) -> Result<(), DiagError> {
        self.report.validate()?;
        self.binding.validate()?;
        if self.binding.strict_report_fingerprint != self.report.deterministic_fingerprint {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<String, DiagError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|_| DiagError::InvalidInput)
    }

    pub fn decode(encoded: &str) -> Result<Self, DiagError> {
        let value: Self = serde_json::from_str(encoded).map_err(|_| DiagError::InvalidInput)?;
        value.validate()?;
        Ok(value)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorPanelEvidence {
    pub schema_version: String,
    pub factor_id: FactorId,
    pub factor_key: String,
    pub factor_instance: String,
    pub expression: String,
    pub direction: FactorDirection,
    pub market: String,
    pub universe: String,
    pub cutoff_fingerprint: String,
    pub generation: u64,
    pub code_git_hash: String,
    pub panel: PanelWire,
    pub input_version: StablePanelVersion,
    pub mask_fingerprint: Option<String>,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SensitivityDeclaration {
    NoDeclaredHyperparameters,
}

#[derive(Debug, Clone, Copy)]
pub struct ChronologyRange<'a> {
    pub factor_start: TradingDate,
    pub factor_end: TradingDate,
    pub economic_start: TradingDate,
    pub economic_end: TradingDate,
    pub first_series_index: usize,
    pub last_series_index: usize,
    pub performance: &'a AdditiveBacktestReport,
}

#[derive(Debug, Clone, Copy)]
pub struct ChronologyFold<'a> {
    pub train: ChronologyRange<'a>,
    pub validation: ChronologyRange<'a>,
}

#[derive(Debug, Clone)]
pub struct ChronologyEvidence<'a> {
    pub folds: Vec<ChronologyFold<'a>>,
    pub final_holdout: ChronologyRange<'a>,
    pub within_run_non_overlap: bool,
}

pub trait BacktestEvidence {
    fn verify_owner_integrity(&self) -> Result<(), DiagError>;
    fn factor_id(&self) -> FactorId;
    fn factor_key(&self) -> &str;
    fn factor_instance(&self) -> &str;
    fn expression(&self) -> &str;
    fn direction(&self) -> FactorDirection;
    fn market(&self) -> &str;
    fn universe(&self) -> &str;
    fn test_declaration_fingerprint(&self) -> &str;
    fn backtest_fingerprint(&self) -> &str;
    fn long_short_weight_fingerprint(&self) -> &str;
    fn qcut_labels(&self) -> &QcutLabels;
    fn state(&self) -> &DailyTradableState;
    fn result(&self) -> &SerialFactorResult;
    fn chronology(&self) -> ChronologyEvidence<'_>;
}

pub trait PrefilterEvidence {
    fn verify_owner_integrity(&self) -> Result<(), DiagError>;
    fn prefilter_fingerprint(&self) -> &str;
    fn factor_instance(&self) -> &str;
    fn qcut_label_fingerprint(&self) -> &str;
    fn long_short_weight_fingerprint(&self) -> &str;
    fn dates(&self) -> &[TradingDate];
    fn instruments(&self) -> &[InstrumentId];
}

pub struct FactorEvidenceInput<'a> {
    pub factor: FactorPanelEvidence,
    pub label: FactorLabelEvidence,
    pub backtest: &'a dyn BacktestEvidence,
    pub prefilter: Option<&'a dyn PrefilterEvidence>,
    pub inference_lag: usize,
    pub sensitivity: SensitivityDeclaration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EvidenceOwner {
    Diag,
    Warehouse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EvidenceNotApplicableReason {
    NoDeclaredHyperparameters,
    InsufficientDeclaredTrendWindow,
    InsufficientRankIcObservations,
    ZeroRankIcStandardDeviation,
    NoMeasuredLayerReturns,
    InsufficientLayerRankVariance,
    PhaseOneIncomplete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EvidenceNotEvaluatedReason {
    InsufficientMeasuredObservations,
    MissingRequiredEvidence,
    InconsistentEvidence,
    CrossRunLedgerDeferred,
    CohortMultipleTestingDeferred,
    WarehouseAdmissionDeferred,
    MaterialNegativeLongRunVariance,
    ZeroStandardError,
    InvalidInferenceInput,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "status", content = "payload", rename_all = "snake_case")]
pub enum EvidenceState<T> {
    Evaluated {
        value: T,
    },
    NotApplicable {
        reason: EvidenceNotApplicableReason,
    },
    NotEvaluated {
        reason: EvidenceNotEvaluatedReason,
        owner: EvidenceOwner,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorIncompleteReason {
    IdentityOrLineageMismatch,
    CoverageUnavailable,
    RankIcUnavailable,
    InferenceUnavailable,
    IcTimeTrendUnavailable,
    LayerMeasurementUnavailable,
    ChronologicalValidationUnavailable,
    SensitivityDeclarationInvalid,
    EconomicEvidenceUnavailable,
    ConsistencyCheckFailed,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "status", content = "payload", rename_all = "snake_case")]
pub enum FactorEvidenceCompletion {
    Complete,
    Incomplete {
        reasons: Vec<FactorIncompleteReason>,
    },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum RankIcUnmeasuredReason {
    InsufficientPairs,
    ConstantFactorRanks,
    ConstantLabelRanks,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DatedRankIcState {
    Measured { value: f64 },
    Unmeasured { reason: RankIcUnmeasuredReason },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DatedRankIc {
    pub date: TradingDate,
    pub pair_count: usize,
    pub state: DatedRankIcState,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DatedCumulativeRankIc {
    pub date: TradingDate,
    pub value: f64,
    pub measured_observation_count: usize,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MetricState {
    Evaluated { value: f64 },
    NotApplicable { reason: EvidenceNotApplicableReason },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IcEvidence {
    pub series: Vec<DatedRankIc>,
    pub cumulative_series: Vec<DatedCumulativeRankIc>,
    pub observation_count: usize,
    pub mean: MetricState,
    pub sample_standard_deviation: MetricState,
    pub icir: MetricState,
    pub positive_ratio: MetricState,
    pub ranking: String,
    pub pairing: String,
}

impl IcEvidence {
    fn validate(&self, factor_dates: &[TradingDate]) -> Result<(), DiagError> {
        if self.series.len() != factor_dates.len()
            || self
                .series
                .iter()
                .zip(factor_dates)
                .any(|(point, date)| point.date != *date)
            || self.ranking != "AverageRanks"
            || self.pairing != "DailyPairwiseComplete"
        {
            return Err(DiagError::InvalidInput);
        }
        let mut cumulative = 0.0_f64;
        let mut cumulative_index = 0_usize;
        for point in &self.series {
            let DatedRankIcState::Measured { value } = &point.state else {
                continue;
            };
            if !value.is_finite() {
                return Err(DiagError::InvalidInput);
            }
            cumulative += *value;
            cumulative_index += 1;
            let Some(stored) = self.cumulative_series.get(cumulative_index - 1) else {
                return Err(DiagError::InvalidInput);
            };
            if stored.date != point.date
                || stored.measured_observation_count != cumulative_index
                || stored.value.to_bits() != cumulative.to_bits()
            {
                return Err(DiagError::InvalidInput);
            }
        }
        if cumulative_index != self.observation_count
            || self.cumulative_series.len() != self.observation_count
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct InferenceDeclaration {
    pub method: String,
    pub method_version: String,
    pub measured_observation_lag: usize,
    pub roundoff_policy: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RawInferenceResult {
    pub effect: f64,
    pub standard_error: f64,
    pub statistic: f64,
    pub observation_count: usize,
    pub raw_two_sided_p_value: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct InferenceEvidence {
    pub declaration: InferenceDeclaration,
    pub result: EvidenceState<RawInferenceResult>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IcTimeTrend {
    pub method_version: String,
    pub slope_per_measured_observation: f64,
    pub window_observations: usize,
    pub threshold_version: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DatedLayerLabelReturn {
    pub date: TradingDate,
    pub value: f64,
    pub observed_count: usize,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerLabelMeasurement {
    pub bin: usize,
    pub mean_label_return: MetricState,
    pub observed_count: usize,
    pub dated_label_returns: Vec<DatedLayerLabelReturn>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerMeasurement {
    pub bins: usize,
    pub layers: Vec<LayerLabelMeasurement>,
    pub monotonicity: MetricState,
    pub measurement_only: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FactorCoverage {
    pub total_factor_cells: usize,
    pub observed_factor_cells: usize,
    pub observed_label_pairs: usize,
    pub total_days: usize,
    pub ic_measured_days: usize,
    pub dated_breadth: Vec<(TradingDate, usize)>,
    pub factor_missing: Vec<(String, usize)>,
    pub label_missing: Vec<(LabelMissingReason, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EvidenceCheckStatus {
    Pass,
    Fail,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EvidenceCheck {
    pub code: String,
    pub status: EvidenceCheckStatus,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChronologyRangeMeasurement {
    pub factor_range: (TradingDate, TradingDate),
    pub economic_range: (TradingDate, TradingDate),
    pub first_series_index: usize,
    pub last_series_index: usize,
    pub performance: AdditiveBacktestReport,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChronologyFoldMeasurement {
    pub train: ChronologyRangeMeasurement,
    pub validation: ChronologyRangeMeasurement,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChronologicalValidation {
    pub folds: Vec<ChronologyFoldMeasurement>,
    pub final_holdout: ChronologyRangeMeasurement,
    pub within_run_non_overlap: bool,
    pub leakage_free: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ParameterSensitivity {}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CrossRunOosStatus {}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum MultipleTestingResult {}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum AdmissionDecision {}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EconomicSummary {
    pub booksize: f64,
    pub cumulative_return: Option<f64>,
    pub annualized_arithmetic_return: Option<f64>,
    pub annualized_volatility: Option<f64>,
    pub zero_rate_sharpe: Option<f64>,
    pub maximum_additive_drawdown: Option<f64>,
    pub mean_executed_turnover: Option<f64>,
    pub positive_return_ratio: Option<f64>,
    pub blocked_event_count: usize,
    pub tradability_affected_days: usize,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrictFactorTestReport {
    pub format_version: u16,
    pub semantics: String,
    pub completion: FactorEvidenceCompletion,
    pub factor_id: FactorId,
    pub factor_key: String,
    pub factor_instance: String,
    pub expression: String,
    pub direction: FactorDirection,
    pub market: String,
    pub universe: String,
    pub window: (TradingDate, TradingDate),
    pub cutoff_fingerprint: String,
    pub generation: u64,
    pub code_git_hash: String,
    pub factor_input_version: StablePanelVersion,
    pub label_input_version: StablePanelVersion,
    pub backtest_fingerprint: String,
    pub long_short_weight_fingerprint: String,
    pub label_caliber: LabelCaliber,
    pub coverage: EvidenceState<FactorCoverage>,
    pub rank_ic: EvidenceState<IcEvidence>,
    pub inference: InferenceEvidence,
    pub ic_time_trend: EvidenceState<IcTimeTrend>,
    pub layers: EvidenceState<LayerMeasurement>,
    pub chronology: EvidenceState<ChronologicalValidation>,
    pub sensitivity: EvidenceState<ParameterSensitivity>,
    pub economics: EvidenceState<EconomicSummary>,
    pub prefilter_fingerprint: Option<String>,
    pub cross_run_oos_reuse: EvidenceState<CrossRunOosStatus>,
    pub multiple_testing: EvidenceState<MultipleTestingResult>,
    pub admission: EvidenceState<AdmissionDecision>,
    pub checks: Vec<EvidenceCheck>,
    pub deterministic_fingerprint: String,
}

impl StrictFactorTestReport {
    #[cfg(test)]
    pub fn legacy_fingerprint_for_test(&self) -> Result<String, DiagError> {
        let mut unsigned = self.clone();
        unsigned.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&unsigned).map_err(|_| DiagError::InvalidInput)?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    pub fn computed_fingerprint(&self) -> Result<String, DiagError> {
        let mut unsigned = self.clone();
        unsigned.deterministic_fingerprint.clear();
        digest(&unsigned)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        let factor_dates = &self.factor_input_version.dates;
        let rank_ic = match &self.rank_ic {
            EvidenceState::Evaluated { value } => value,
            _ => return Err(DiagError::InvalidInput),
        };
        rank_ic.validate(factor_dates)?;
        let expected_completion = derive_completion(
            &self.coverage,
            rank_ic.observation_count,
            &self.inference,
            &self.ic_time_trend,
            &self.layers,
            &self.chronology,
            &self.sensitivity,
            &self.economics,
            &self.checks,
        );
        if self.format_version != 1
            || self.semantics != "strict-signed-factor-test"
            || self.factor_key.is_empty()
            || self.factor_instance.is_empty()
            || self.expression.trim().is_empty()
            || self.market != "CN"
            || self.universe.trim().is_empty()
            || self.cutoff_fingerprint.is_empty()
            || self.code_git_hash.is_empty()
            || self.backtest_fingerprint.is_empty()
            || self.long_short_weight_fingerprint.is_empty()
            || self.window.0 > self.window.1
            || factor_dates.first() != Some(&self.window.0)
            || factor_dates.last() != Some(&self.window.1)
            || self.factor_input_version.market != self.market
            || self.label_input_version.market != self.market
            || self.factor_input_version.instruments != self.label_input_version.instruments
            || !matches!(&self.economics, EvidenceState::Evaluated { .. })
            || !matches!(
                &self.cross_run_oos_reuse,
                EvidenceState::NotEvaluated {
                    reason: EvidenceNotEvaluatedReason::CrossRunLedgerDeferred,
                    owner: EvidenceOwner::Warehouse,
                }
            )
            || !matches!(
                &self.multiple_testing,
                EvidenceState::NotEvaluated {
                    reason: EvidenceNotEvaluatedReason::CohortMultipleTestingDeferred,
                    owner: EvidenceOwner::Warehouse,
                }
            )
            || !matches!(
                &self.admission,
                EvidenceState::NotEvaluated {
                    reason: EvidenceNotEvaluatedReason::WarehouseAdmissionDeferred,
                    owner: EvidenceOwner::Warehouse,
                }
            )
            || self.completion != expected_completion
            || self.computed_fingerprint()? != self.deterministic_fingerprint
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<String, DiagError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|_| DiagError::InvalidInput)
    }

    pub fn decode(encoded: &str) -> Result<Self, DiagError> {
        let value: Self = serde_json::from_str(encoded).map_err(|_| DiagError::InvalidInput)?;
        value.validate()?;
        Ok(value)
    }
}

#[allow(clippy::too_many_arguments)]
fn derive_completion(
    coverage: &EvidenceState<FactorCoverage>,
    rank_ic_observations: usize,
    inference: &InferenceEvidence,
    trend: &EvidenceState<IcTimeTrend>,
    layers: &EvidenceState<LayerMeasurement>,
    chronology: &EvidenceState<ChronologicalValidation>,
    sensitivity: &EvidenceState<ParameterSensitivity>,
    economics: &EvidenceState<EconomicSummary>,
    checks: &[EvidenceCheck],
) -> FactorEvidenceCompletion {
    let mut reasons = Vec::new();
    if !matches!(coverage, EvidenceState::Evaluated { .. }) {
        reasons.push(FactorIncompleteReason::CoverageUnavailable);
    }
    if rank_ic_observations == 0 {
        reasons.push(FactorIncompleteReason::RankIcUnavailable);
    }
    if !matches!(inference.result, EvidenceState::Evaluated { .. }) {
        reasons.push(FactorIncompleteReason::InferenceUnavailable);
    }
    if !matches!(
        trend,
        EvidenceState::Evaluated { .. }
            | EvidenceState::NotApplicable {
                reason: EvidenceNotApplicableReason::InsufficientDeclaredTrendWindow,
            }
    ) {
        reasons.push(FactorIncompleteReason::IcTimeTrendUnavailable);
    }
    if !matches!(layers, EvidenceState::Evaluated { .. }) {
        reasons.push(FactorIncompleteReason::LayerMeasurementUnavailable);
    }
    if !matches!(
        chronology,
        EvidenceState::Evaluated {
            value: ChronologicalValidation {
                within_run_non_overlap: true,
                leakage_free: true,
                ..
            },
        }
    ) {
        reasons.push(FactorIncompleteReason::ChronologicalValidationUnavailable);
    }
    if !matches!(
        sensitivity,
        EvidenceState::NotApplicable {
            reason: EvidenceNotApplicableReason::NoDeclaredHyperparameters,
        }
    ) {
        reasons.push(FactorIncompleteReason::SensitivityDeclarationInvalid);
    }
    if !matches!(economics, EvidenceState::Evaluated { .. }) {
        reasons.push(FactorIncompleteReason::EconomicEvidenceUnavailable);
    }
    if checks.is_empty()
        || checks
            .iter()
            .any(|check| check.status != EvidenceCheckStatus::Pass)
    {
        reasons.push(FactorIncompleteReason::ConsistencyCheckFailed);
    }
    reasons.sort_by_key(|reason| *reason as u8);
    reasons.dedup();
    if reasons.is_empty() {
        FactorEvidenceCompletion::Complete
    } else {
        FactorEvidenceCompletion::Incomplete { reasons }
    }
}

fn metric_summary(values: &[f64]) -> (MetricState, MetricState, MetricState, MetricState) {
    if values.is_empty() {
        let na = MetricState::NotApplicable {
            reason: EvidenceNotApplicableReason::InsufficientRankIcObservations,
        };
        return (na.clone(), na.clone(), na.clone(), na);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let positive = values.iter().filter(|value| **value > 0.0).count() as f64 / values.len() as f64;
    if values.len() < 2 {
        return (
            MetricState::Evaluated { value: mean },
            MetricState::NotApplicable {
                reason: EvidenceNotApplicableReason::InsufficientRankIcObservations,
            },
            MetricState::NotApplicable {
                reason: EvidenceNotApplicableReason::InsufficientRankIcObservations,
            },
            MetricState::Evaluated { value: positive },
        );
    }
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (values.len() - 1) as f64;
    let sd = variance.sqrt();
    let icir = if sd > 0.0 {
        MetricState::Evaluated { value: mean / sd }
    } else {
        MetricState::NotApplicable {
            reason: EvidenceNotApplicableReason::ZeroRankIcStandardDeviation,
        }
    };
    (
        MetricState::Evaluated { value: mean },
        MetricState::Evaluated { value: sd },
        icir,
        MetricState::Evaluated { value: positive },
    )
}

fn normalized_long_run_variance(
    lrv: f64,
    tolerance: f64,
) -> Result<f64, EvidenceNotEvaluatedReason> {
    if !lrv.is_finite() || !tolerance.is_finite() || tolerance < 0.0 {
        return Err(EvidenceNotEvaluatedReason::InvalidInferenceInput);
    }
    if lrv < -tolerance {
        return Err(EvidenceNotEvaluatedReason::MaterialNegativeLongRunVariance);
    }
    Ok(if lrv < 0.0 { 0.0 } else { lrv })
}

/// The sole Newey-West/Bartlett owner used by Phase One and the warehouse
/// holdout-only projection.  Callers provide already-measured observations;
/// this function never shifts factors, constructs labels, or changes axes.
pub fn hac_inference(values: &[f64], lag: usize) -> InferenceEvidence {
    let declaration = InferenceDeclaration {
        method: "NeweyWestBartlettMeasuredObservation".into(),
        method_version: "newey-west-centered.v1".into(),
        measured_observation_lag: lag,
        roundoff_policy: "ScaleAware64Epsilon".into(),
    };
    let not_evaluated = |reason| InferenceEvidence {
        declaration: declaration.clone(),
        result: EvidenceState::NotEvaluated {
            reason,
            owner: EvidenceOwner::Diag,
        },
    };
    if values.len() < 2 || lag >= values.len() || values.iter().any(|value| !value.is_finite()) {
        return not_evaluated(EvidenceNotEvaluatedReason::InsufficientMeasuredObservations);
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let centered = values.iter().map(|value| value - mean).collect::<Vec<_>>();
    let gamma0 = centered.iter().map(|value| value * value).sum::<f64>() / n as f64;
    let mut lrv = gamma0;
    let mut scale = gamma0.abs();
    for k in 1..=lag {
        let gamma = (k..n).map(|t| centered[t] * centered[t - k]).sum::<f64>() / n as f64;
        let weight = 1.0 - k as f64 / (lag + 1) as f64;
        lrv += 2.0 * weight * gamma;
        scale += 2.0 * (weight * gamma).abs();
    }
    let tolerance = 64.0 * (lag + 1) as f64 * f64::EPSILON * scale;
    lrv = match normalized_long_run_variance(lrv, tolerance) {
        Ok(value) => value,
        Err(reason) => return not_evaluated(reason),
    };
    let standard_error = (lrv / n as f64).sqrt();
    if standard_error == 0.0 {
        return not_evaluated(EvidenceNotEvaluatedReason::ZeroStandardError);
    }
    let statistic = mean / standard_error;
    let normal = Normal::new(0.0, 1.0).expect("standard Normal is valid");
    let p = 2.0 * (1.0 - normal.cdf(statistic.abs()));
    InferenceEvidence {
        declaration,
        result: EvidenceState::Evaluated {
            value: RawInferenceResult {
                effect: mean,
                standard_error,
                statistic,
                observation_count: n,
                raw_two_sided_p_value: p,
            },
        },
    }
}

fn layer_measurement(
    labels: &QcutLabels,
    outcome: &LabelPanel,
) -> Result<LayerMeasurement, DiagError> {
    if labels.dates != outcome.dates || labels.instruments != outcome.instruments {
        return Err(DiagError::InvalidInput);
    }
    let n = labels.instruments.len();
    let mut layers = diag_vec(labels.rule.bins)?;
    let mut evaluated_means = diag_vec(labels.rule.bins)?;
    for bin in 0..labels.rule.bins {
        let bin_label = u32::try_from(bin).map_err(|_| DiagError::InvalidInput)?;
        let mut dated = diag_vec(labels.dates.len())?;
        let mut observed_count = 0_usize;
        for t in 0..labels.dates.len() {
            let mut day = diag_vec(n)?;
            for i in 0..n {
                let cell = t * n + i;
                if labels.labels[cell] == Some(bin_label)
                    && let Some(value) = outcome.values[cell]
                {
                    day.push(value);
                }
            }
            if !day.is_empty() {
                let value = day.iter().sum::<f64>() / day.len() as f64;
                let day_observed_count = day.len();
                observed_count = observed_count
                    .checked_add(day_observed_count)
                    .ok_or(DiagError::InvalidInput)?;
                dated.push(DatedLayerLabelReturn {
                    date: labels.dates[t],
                    value,
                    observed_count: day_observed_count,
                });
            }
        }
        let mean_label_return = if dated.is_empty() {
            MetricState::NotApplicable {
                reason: EvidenceNotApplicableReason::NoMeasuredLayerReturns,
            }
        } else {
            // A layer is a rebalanced portfolio observed once per date.
            // Aggregate the dated equal-weight portfolio-return series with
            // equal date weights; pooling instrument-day cells would
            // unintentionally overweight dates with wider valid breadth.
            let mean = dated.iter().map(|point| point.value).sum::<f64>() / dated.len() as f64;
            evaluated_means.push((bin as f64, mean));
            MetricState::Evaluated { value: mean }
        };
        layers.push(LayerLabelMeasurement {
            bin,
            mean_label_return,
            observed_count,
            dated_label_returns: dated,
        });
    }
    let monotonicity = if evaluated_means.len() < 2 {
        MetricState::NotApplicable {
            reason: EvidenceNotApplicableReason::InsufficientLayerRankVariance,
        }
    } else {
        let mut x = diag_vec(evaluated_means.len())?;
        let mut y = diag_vec(evaluated_means.len())?;
        for pair in &evaluated_means {
            x.push(pair.0);
            y.push(pair.1);
        }
        match rank_ic(&x, &y) {
            Some(value) => MetricState::Evaluated { value },
            None => MetricState::NotApplicable {
                reason: EvidenceNotApplicableReason::InsufficientLayerRankVariance,
            },
        }
    };
    Ok(LayerMeasurement {
        bins: labels.rule.bins,
        layers,
        monotonicity,
        measurement_only: true,
    })
}

fn chronology_range(value: ChronologyRange<'_>) -> ChronologyRangeMeasurement {
    ChronologyRangeMeasurement {
        factor_range: (value.factor_start, value.factor_end),
        economic_range: (value.economic_start, value.economic_end),
        first_series_index: value.first_series_index,
        last_series_index: value.last_series_index,
        performance: value.performance.clone(),
    }
}

fn chronology_measurement(value: ChronologyEvidence<'_>) -> ChronologicalValidation {
    ChronologicalValidation {
        folds: value
            .folds
            .into_iter()
            .map(|fold| ChronologyFoldMeasurement {
                train: chronology_range(fold.train),
                validation: chronology_range(fold.validation),
            })
            .collect(),
        final_holdout: chronology_range(value.final_holdout),
        within_run_non_overlap: value.within_run_non_overlap,
        leakage_free: value.within_run_non_overlap,
    }
}

fn measured_metric(value: &AdditiveMetric) -> Option<f64> {
    match value {
        AdditiveMetric::Measured { value, .. } => Some(*value),
        AdditiveMetric::NotApplicable { .. } => None,
    }
}

fn economic_summary(backtest: &dyn BacktestEvidence) -> EconomicSummary {
    let result = backtest.result();
    let affected = result
        .dates
        .iter()
        .enumerate()
        .filter(|(t, _)| {
            let start = *t * result.instruments.len();
            let end = start + result.instruments.len();
            backtest.state().cells[start..end].iter().any(|cell| {
                cell.participation != alfars_data::legacy::research::ParticipationState::InUniverse
                    || !matches!(
                        cell.market,
                        Some(alfars_data::legacy::research::MarketTradableState::Normal)
                    )
            })
        })
        .count();
    EconomicSummary {
        booksize: result.caliber.booksize,
        cumulative_return: measured_metric(&result.performance.cumulative_return),
        annualized_arithmetic_return: measured_metric(
            &result.performance.annualized_arithmetic_return,
        ),
        annualized_volatility: measured_metric(&result.performance.annualized_volatility),
        zero_rate_sharpe: measured_metric(&result.performance.zero_rate_sharpe),
        maximum_additive_drawdown: measured_metric(&result.performance.maximum_additive_drawdown),
        mean_executed_turnover: measured_metric(&result.performance.mean_executed_turnover),
        positive_return_ratio: measured_metric(&result.performance.positive_return_ratio),
        blocked_event_count: result.block_events.len(),
        tradability_affected_days: affected,
    }
}

/// The common genuine-data predicate for complete and formation-incomplete owners.
pub struct RankIcMeasurements {
    pub series: Vec<DatedRankIc>,
    pub measured_values: Vec<f64>,
    pub breadth: Vec<(TradingDate, usize)>,
}

pub fn factor_rank_ic_measurements(
    factor: &PanelWire,
    label_panel: &LabelPanel,
) -> Result<RankIcMeasurements, DiagError> {
    if factor.dates != label_panel.dates || factor.instruments != label_panel.instruments {
        return Err(DiagError::InvalidInput);
    }
    let dates = &factor.dates;
    let instruments = &factor.instruments;
    let cells = dates
        .len()
        .checked_mul(instruments.len())
        .ok_or(DiagError::InvalidInput)?;
    if factor.values.len() != cells
        || factor.missing.len() != cells
        || label_panel.values.len() != cells
        || label_panel.missing.len() != cells
    {
        return Err(DiagError::InvalidInput);
    }
    let n = instruments.len();
    let mut series = diag_vec(dates.len())?;
    let mut measured_values = diag_vec(dates.len())?;
    let mut breadth = diag_vec(dates.len())?;
    for (t, date) in dates.iter().enumerate() {
        let mut fx = diag_vec(n)?;
        let mut label = diag_vec(n)?;
        for i in 0..n {
            let cell = t * n + i;
            if let (Some(x), Some(y)) = (factor.values[cell], label_panel.values[cell])
                && x.is_finite()
                && y.is_finite()
            {
                fx.push(x);
                label.push(y);
            }
        }
        breadth.push((*date, fx.len()));
        let state = if fx.len() < 2 {
            DatedRankIcState::Unmeasured {
                reason: RankIcUnmeasuredReason::InsufficientPairs,
            }
        } else {
            let factor_ranks = average_ranks(&fx);
            let label_ranks = average_ranks(&label);
            let constant = |values: &[f64]| values.windows(2).all(|pair| pair[0] == pair[1]);
            if constant(&factor_ranks) {
                DatedRankIcState::Unmeasured {
                    reason: RankIcUnmeasuredReason::ConstantFactorRanks,
                }
            } else if constant(&label_ranks) {
                DatedRankIcState::Unmeasured {
                    reason: RankIcUnmeasuredReason::ConstantLabelRanks,
                }
            } else {
                let value = rank_ic(&fx, &label).ok_or(DiagError::InvalidInput)?;
                measured_values.push(value);
                DatedRankIcState::Measured { value }
            }
        };
        series.push(DatedRankIc {
            date: *date,
            pair_count: fx.len(),
            state,
        });
    }
    Ok(RankIcMeasurements {
        series,
        measured_values,
        breadth,
    })
}

pub fn strict_factor_test(
    factor: &FactorId,
    input: &FactorEvidenceInput<'_>,
) -> Result<StrictFactorTestReport, DiagError> {
    input.label.validate()?;
    input.backtest.verify_owner_integrity()?;
    if let Some(prefilter) = input.prefilter {
        prefilter.verify_owner_integrity()?;
        if prefilter.factor_instance() != input.factor.factor_instance
            || prefilter.factor_instance() != input.backtest.factor_instance()
            || prefilter.qcut_label_fingerprint()
                != input.backtest.qcut_labels().payload_fingerprint
            || prefilter.long_short_weight_fingerprint()
                != input.backtest.long_short_weight_fingerprint()
            || prefilter.dates() != input.factor.panel.dates
            || prefilter.instruments() != input.factor.panel.instruments
        {
            return Err(DiagError::InvalidInput);
        }
    }
    if *factor != input.factor.factor_id
        || *factor != input.backtest.factor_id()
        || input.factor.factor_key != input.backtest.factor_key()
        || input.factor.factor_instance != input.backtest.factor_instance()
        || input.factor.expression != input.backtest.expression()
        || input.factor.direction != input.backtest.direction()
        || input.factor.market != input.backtest.market()
        || input.factor.universe != input.backtest.universe()
        || input.factor.panel.dates != input.label.panel.dates
        || input.factor.panel.instruments != input.label.panel.instruments
        || input.backtest.qcut_labels().dates != input.factor.panel.dates
        || input.backtest.qcut_labels().instruments != input.factor.panel.instruments
        || input.sensitivity != SensitivityDeclaration::NoDeclaredHyperparameters
    {
        return Err(DiagError::InvalidInput);
    }
    let dates = &input.factor.panel.dates;
    let cells = input.factor.panel.values.len();
    let RankIcMeasurements {
        series,
        measured_values,
        breadth,
    } = factor_rank_ic_measurements(&input.factor.panel, &input.label.panel)?;
    let (mean, sample_standard_deviation, icir, positive_ratio) = metric_summary(&measured_values);
    let mut cumulative_value = 0.0_f64;
    let mut cumulative_series = diag_vec(measured_values.len())?;
    for point in &series {
        if let DatedRankIcState::Measured { value } = &point.state {
            cumulative_value += *value;
            cumulative_series.push(DatedCumulativeRankIc {
                date: point.date,
                value: cumulative_value,
                measured_observation_count: cumulative_series.len() + 1,
            });
        }
    }
    let ic = IcEvidence {
        series,
        cumulative_series,
        observation_count: measured_values.len(),
        mean,
        sample_standard_deviation,
        icir,
        positive_ratio,
        ranking: "AverageRanks".into(),
        pairing: "DailyPairwiseComplete".into(),
    };
    let inference = hac_inference(&measured_values, input.inference_lag);
    let ic_time_trend = if measured_values.len() < 20 {
        EvidenceState::NotApplicable {
            reason: EvidenceNotApplicableReason::InsufficientDeclaredTrendWindow,
        }
    } else {
        let tail = &measured_values[measured_values.len().saturating_sub(63)..];
        let x = (0..tail.len())
            .map(|value| value as f64)
            .collect::<Vec<_>>();
        let slope = super::pearson_corr(&x, tail)
            .and_then(|_| super::ols_slope(tail))
            .ok_or(DiagError::InvalidInput)?;
        EvidenceState::Evaluated {
            value: IcTimeTrend {
                method_version: "ols-measured-observation.v1".into(),
                slope_per_measured_observation: slope,
                window_observations: tail.len(),
                threshold_version: "classification-independent.v1".into(),
            },
        }
    };
    let layers = layer_measurement(input.backtest.qcut_labels(), &input.label.panel)?;
    let mut factor_missing = std::collections::BTreeMap::<String, usize>::new();
    for reason in input.factor.panel.missing.iter().flatten() {
        *factor_missing.entry(format!("{reason:?}")).or_default() += 1;
    }
    let mut label_missing = std::collections::BTreeMap::<LabelMissingReason, usize>::new();
    for reason in input.label.panel.missing.iter().flatten() {
        *label_missing.entry(*reason).or_default() += 1;
    }
    let coverage = FactorCoverage {
        total_factor_cells: cells,
        observed_factor_cells: input.factor.panel.values.iter().flatten().count(),
        observed_label_pairs: breadth.iter().map(|pair| pair.1).sum(),
        total_days: dates.len(),
        ic_measured_days: measured_values.len(),
        dated_breadth: breadth,
        factor_missing: factor_missing.into_iter().collect(),
        label_missing: label_missing.into_iter().collect(),
    };
    let window = (
        *dates.first().ok_or(DiagError::InvalidInput)?,
        *dates.last().ok_or(DiagError::InvalidInput)?,
    );
    let chronology = EvidenceState::Evaluated {
        value: chronology_measurement(input.backtest.chronology()),
    };
    let sensitivity = EvidenceState::NotApplicable {
        reason: EvidenceNotApplicableReason::NoDeclaredHyperparameters,
    };
    let economics = EvidenceState::Evaluated {
        value: economic_summary(input.backtest),
    };
    let checks = vec![
        EvidenceCheck {
            code: "IdentityAndLineage".into(),
            status: EvidenceCheckStatus::Pass,
            detail: "factor, label, qcut, and T2 identities agree".into(),
        },
        EvidenceCheck {
            code: "OwnerIntegrity".into(),
            status: EvidenceCheckStatus::Pass,
            detail: "authoritative backtest owners validated before measurement".into(),
        },
        EvidenceCheck {
            code: "PrefilterNoncontrolling".into(),
            status: EvidenceCheckStatus::Pass,
            detail: "optional T1 fingerprint does not affect completion".into(),
        },
    ];
    let mut report = StrictFactorTestReport {
        format_version: 1,
        semantics: "strict-signed-factor-test".into(),
        completion: FactorEvidenceCompletion::Incomplete { reasons: vec![] },
        factor_id: factor.clone(),
        factor_key: input.factor.factor_key.clone(),
        factor_instance: input.factor.factor_instance.clone(),
        expression: input.factor.expression.clone(),
        direction: input.factor.direction,
        market: input.factor.market.clone(),
        universe: input.factor.universe.clone(),
        window,
        cutoff_fingerprint: input.factor.cutoff_fingerprint.clone(),
        generation: input.factor.generation,
        code_git_hash: input.factor.code_git_hash.clone(),
        factor_input_version: input.factor.input_version.clone(),
        label_input_version: input.label.source_input_version.clone(),
        backtest_fingerprint: input.backtest.backtest_fingerprint().into(),
        long_short_weight_fingerprint: input.backtest.long_short_weight_fingerprint().into(),
        label_caliber: input.label.caliber,
        coverage: EvidenceState::Evaluated { value: coverage },
        rank_ic: EvidenceState::Evaluated { value: ic },
        inference,
        ic_time_trend,
        layers: EvidenceState::Evaluated { value: layers },
        chronology,
        sensitivity,
        economics,
        prefilter_fingerprint: input
            .prefilter
            .map(|prefilter| prefilter.prefilter_fingerprint().to_string()),
        cross_run_oos_reuse: EvidenceState::NotEvaluated {
            reason: EvidenceNotEvaluatedReason::CrossRunLedgerDeferred,
            owner: EvidenceOwner::Warehouse,
        },
        multiple_testing: EvidenceState::NotEvaluated {
            reason: EvidenceNotEvaluatedReason::CohortMultipleTestingDeferred,
            owner: EvidenceOwner::Warehouse,
        },
        admission: EvidenceState::NotEvaluated {
            reason: EvidenceNotEvaluatedReason::WarehouseAdmissionDeferred,
            owner: EvidenceOwner::Warehouse,
        },
        checks,
        deterministic_fingerprint: String::new(),
    };
    let rank_ic_observations = match &report.rank_ic {
        EvidenceState::Evaluated { value } => value.observation_count,
        _ => 0,
    };
    report.completion = derive_completion(
        &report.coverage,
        rank_ic_observations,
        &report.inference,
        &report.ic_time_trend,
        &report.layers,
        &report.chronology,
        &report.sensitivity,
        &report.economics,
        &report.checks,
    );
    report.deterministic_fingerprint = report.computed_fingerprint()?;
    report.validate()?;
    Ok(report)
}

pub fn strict_factor_test_bound(
    factor: &FactorId,
    input: &FactorEvidenceInput<'_>,
) -> Result<StrictFactorTestOutput, DiagError> {
    let report = strict_factor_test(factor, input)?;
    let mask_fingerprint = input
        .factor
        .mask_fingerprint
        .as_deref()
        .ok_or(DiagError::InvalidInput)?;
    let binding = StrictFactorTestBinding::derive(
        &report,
        input.backtest.test_declaration_fingerprint(),
        &input.factor.deterministic_fingerprint,
        mask_fingerprint,
        input.label.clone(),
    )?;
    binding.validate()?;
    Ok(StrictFactorTestOutput { report, binding })
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::*;

    /// Daily RankIC observations from the repository's content-pinned real
    /// Tushare 2024-06-03..2024-06-21 two-instrument slice.  Keeping the
    /// observed series here lets the independent R implementation test the
    /// inference kernel without importing Lab into Diag.
    const REAL_RANK_IC: [f64; 14] = [
        1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
    ];
    const REAL_RANK_IC_SHA256: &str =
        "4df8dec71a0a66ab93e877d493598f87c16f32f35596d520b1a6aeb109f32355";

    #[test]
    fn factor_evidence_public_carriers_compile() {
        fn assert_serde<T>()
        where
            T: serde::Serialize + serde::de::DeserializeOwned,
        {
        }
        fn accepts_backtest(_: &dyn BacktestEvidence) {}
        fn accepts_prefilter(_: &dyn PrefilterEvidence) {}
        let _ = accepts_backtest as fn(&dyn BacktestEvidence);
        let _ = accepts_prefilter as fn(&dyn PrefilterEvidence);
        assert_serde::<StrictFactorTestReport>();
        assert_serde::<FactorLabelEvidence>();
        assert_serde::<FactorPanelEvidence>();
    }

    #[test]
    fn factor_evidence_dependency_direction_shape() {
        let source = include_str!("factor_evidence.rs");
        let forbidden = ["crate", "lab"].join("::");
        assert!(!source.contains(&forbidden));
        assert!(source.contains("pub trait BacktestEvidence"));
        assert!(source.contains("pub trait PrefilterEvidence"));
    }

    #[test]
    fn factor_evidence_legacy_forms_absent() {
        let source = include_str!("factor_evidence.rs");
        for retired_name in [
            "FactorEconomicEvidenceV1",
            "FactorPrefilterEvidenceV1",
            "StrictFactorTestReportV1",
        ] {
            let retired = ["struct", retired_name].join(" ");
            assert!(
                !source.contains(&retired),
                "retired carrier returned: {retired}"
            );
        }
    }

    #[test]
    fn factor_test_p5_negative_lrv_not_evaluated() {
        let tolerance = 1.0e-12;
        assert_eq!(
            normalized_long_run_variance(-2.0 * tolerance, tolerance),
            Err(EvidenceNotEvaluatedReason::MaterialNegativeLongRunVariance)
        );
        assert_eq!(
            normalized_long_run_variance(-0.5 * tolerance, tolerance),
            Ok(0.0)
        );
    }

    #[test]
    fn factor_test_hac_inference_external_golden() {
        assert_eq!(
            digest(&REAL_RANK_IC).expect("real RankIC hash"),
            REAL_RANK_IC_SHA256
        );
        let internal = hac_inference(&REAL_RANK_IC, 1);
        let EvidenceState::Evaluated { value: internal } = internal.result else {
            panic!("real RankIC HAC must be evaluated")
        };

        // CRAN sandwich is an independent, published implementation of the
        // Newey-West/Bartlett estimator.  Explicit arguments disable its
        // prewhitening, automatic lag, and finite-sample adjustment so its
        // statistical convention exactly matches this V1 declaration.
        let program = concat!(
            "x <- c(1,1,-1,1,1,1,-1,1,1,1,1,-1,1,-1); ",
            "fit <- lm(x ~ 1); ",
            "v <- sandwich::NeweyWest(fit, lag=1, prewhite=FALSE, adjust=FALSE); ",
            "se <- sqrt(v[1,1]); z <- coef(fit)[1]/se; p <- 2*pnorm(-abs(z)); ",
            "cat(as.character(packageVersion('sandwich')), ",
            "as.character(packageVersion('lmtest')), ",
            "sprintf('%.17g %.17g %.17g %.17g', coef(fit)[1], se, z, p))"
        );
        let output = Command::new("Rscript")
            .args(["-e", program])
            .output()
            .expect("Rscript is required for the external HAC golden");
        assert!(
            output.status.success(),
            "CRAN HAC golden failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let fields = String::from_utf8(output.stdout)
            .expect("R output is UTF-8")
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        assert_eq!(&fields[..2], ["3.1.3", "0.9.40"]);
        let numeric = fields[2..]
            .iter()
            .map(|value| value.parse::<f64>().expect("R numeric output"))
            .collect::<Vec<_>>();
        assert_eq!(numeric.len(), 4);
        let tolerance = 2.0e-12;
        assert!((internal.effect - numeric[0]).abs() <= tolerance);
        assert!((internal.standard_error - numeric[1]).abs() <= tolerance);
        assert!((internal.statistic - numeric[2]).abs() <= tolerance);
        assert!((internal.raw_two_sided_p_value - numeric[3]).abs() <= tolerance);
    }
}
