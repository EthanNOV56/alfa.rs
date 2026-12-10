//! Cross-sectional quantile labels and layer weights. Python-facing functions,
//! not DSL operators. Semantics follow `rank(method="average")`,
//! `label = floor((rank-1)*bins/count)` clipped to `[0, bins-1]`, and equal-weight
//! / long-short layer weight conventions.

use sha2::{Digest, Sha256};

use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_data::PanelCore;
use alfars_data::legacy::research::StablePanelVersion;

use super::error::FactorError;

const QCUT_LABEL_SCHEMA: &str = "qcut-label-carrier.v1";
const FACTOR_WEIGHT_MATRIX_SCHEMA: &str = "factor-weight-matrix.v1";

/// Applies the sole one-session factor lag to a single-channel factor panel.
///
/// The first date is unavailable. For `t >= 1`, row `t` carries strictly the
/// decision-day `t - 1` value AND membership (`raw.missing[t - 1]`), never
/// peeking at day-`t` EOD universe membership or intraday halts (CR-205).
/// Day-`t` tradability (`Normal`/`Suspended`/`LimitUp`/`LimitDown`/`Delisted`)
/// is enforced by the execution layer (`TradableState`). Downstream consumers
/// receive this panel and must not lag again.
pub fn lag_factor_panel_once(
    raw: &alfars_data::PanelWire,
) -> Result<alfars_data::PanelWire, FactorError> {
    let dates = raw.dates.len();
    let instruments = raw.instruments.len();
    let cells = dates
        .checked_mul(instruments)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: "factor lag panel shape overflow".into(),
        })?;
    if raw.channel_count != 1
        || dates == 0
        || instruments == 0
        || raw.values.len() != cells
        || raw.missing.len() != cells
    {
        return Err(FactorError::ContractViolation {
            detail: "factor lag requires one non-empty, shape-valid channel".into(),
        });
    }
    let mut lagged = raw.clone();
    lagged.values.fill(None);
    lagged.missing.fill(Some(MissingReason::Missing));
    for i in 0..instruments {
        if matches!(raw.missing[i], Some(MissingReason::NotInUniverse)) {
            lagged.missing[i] = Some(MissingReason::NotInUniverse);
        }
    }
    for t in 1..dates {
        let source = (t - 1) * instruments;
        let target = t * instruments;
        for i in 0..instruments {
            let source_cell = source + i;
            let target_cell = target + i;
            lagged.values[target_cell] = raw.values[source_cell];
            lagged.missing[target_cell] = raw.missing[source_cell].clone();
        }
    }
    Ok(lagged)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum QcutRankMethod {
    AverageRankAlpha,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QcutRule {
    pub bins: usize,
    pub rank_method: QcutRankMethod,
    pub rule_version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum QcutFormationState {
    UnavailableFormation,
    Available,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorFormationPolicy {
    LeadingUnavailablePrefixThenFail,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QcutLabels {
    pub schema_version: String,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub labels: Vec<Option<u32>>,
    pub formation: Vec<QcutFormationState>,
    pub factor_instance: String,
    pub factor_value_version_seq: usize,
    pub factor_value_panel_fingerprint: String,
    pub factor_input_panel_version: StablePanelVersion,
    pub direction: FactorDirection,
    pub rule: QcutRule,
    pub formation_policy: FactorFormationPolicy,
    pub payload_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QcutLabelId {
    pub carrier_schema_version: String,
    pub rule: QcutRule,
    pub payload_fingerprint: String,
}

impl QcutLabels {
    pub fn as_id(&self) -> QcutLabelId {
        QcutLabelId {
            carrier_schema_version: self.schema_version.clone(),
            rule: self.rule.clone(),
            payload_fingerprint: self.payload_fingerprint.clone(),
        }
    }

    pub fn computed_payload_fingerprint(&self) -> Result<String, FactorError> {
        fingerprint(&(
            self.schema_version.as_str(),
            &self.dates,
            &self.instruments,
            &self.labels,
            &self.formation,
            self.factor_instance.as_str(),
            self.factor_value_version_seq,
            self.factor_value_panel_fingerprint.as_str(),
            &self.factor_input_panel_version,
            self.direction,
            &self.rule,
            self.formation_policy,
        ))
    }

    #[cfg(test)]
    pub fn legacy_payload_fingerprint_for_test(&self) -> Result<String, FactorError> {
        let bytes = serde_json::to_vec(&(
            self.schema_version.as_str(),
            &self.dates,
            &self.instruments,
            &self.labels,
            &self.formation,
            self.factor_instance.as_str(),
            self.factor_value_version_seq,
            self.factor_value_panel_fingerprint.as_str(),
            &self.factor_input_panel_version,
            self.direction,
            &self.rule,
            self.formation_policy,
        ))
        .map_err(|error| qcut_error(format!("qcut carrier serialization failed: {error}")))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    pub fn validate_integrity(&self) -> Result<(), FactorError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| qcut_error("qcut carrier D*N overflow"))?;
        if self.schema_version != QCUT_LABEL_SCHEMA
            || self.dates.is_empty()
            || self.instruments.is_empty()
            || self.labels.len() != cells
            || self.formation.len() != self.dates.len()
            || self.factor_instance.is_empty()
            || self.factor_value_version_seq == 0
            || self.factor_value_panel_fingerprint.is_empty()
            || self.factor_input_panel_version.schema_version != "panel-version.v1"
            || self.factor_input_panel_version.frequency_code != "1d"
            || self.factor_input_panel_version.dates != self.dates
            || self.factor_input_panel_version.instruments != self.instruments
            || self.factor_input_panel_version.fingerprint != self.factor_value_panel_fingerprint
            || self.rule.bins < 2
            || self.rule.bins > self.instruments.len()
            || self.rule.bins > u32::MAX as usize
            || self.rule.rank_method != QcutRankMethod::AverageRankAlpha
            || self.rule.rule_version != "alpha-qcut.v1"
            || self.formation_policy != FactorFormationPolicy::LeadingUnavailablePrefixThenFail
            || self.computed_payload_fingerprint()? != self.payload_fingerprint
        {
            return Err(qcut_error("qcut carrier integrity mismatch"));
        }
        if self.dates.windows(2).any(|pair| pair[0] >= pair[1])
            || self.instruments.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(qcut_error("qcut carrier axes must be strictly increasing"));
        }
        let mut available_seen = false;
        for (row, state) in self.formation.iter().enumerate() {
            let offset = row * self.instruments.len();
            let labels = &self.labels[offset..offset + self.instruments.len()];
            let mut occupied = std::collections::BTreeSet::new();
            for label in labels.iter().flatten() {
                if *label as usize >= self.rule.bins {
                    return Err(qcut_error("qcut carrier label is outside nominal bins"));
                }
                occupied.insert(*label);
            }
            let available = occupied.len() == self.rule.bins;
            match state {
                QcutFormationState::Available if available => available_seen = true,
                QcutFormationState::UnavailableFormation if !available && !available_seen => {}
                _ => return Err(qcut_error("qcut carrier formation state is inconsistent")),
            }
        }
        if !available_seen {
            return Err(qcut_error("qcut carrier has no Available row"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorWeightSubject {
    Layer { bin: u32 },
    LongShort,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorWeightMatrix {
    pub schema_version: String,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub weights: Vec<f64>,
    pub subject: FactorWeightSubject,
    pub factor_fingerprint: String,
    pub direction: FactorDirection,
    pub qcut_rule: QcutRule,
    pub qcut_label_fingerprint: String,
    pub payload_fingerprint: String,
}

impl FactorWeightMatrix {
    pub fn to_panel_core(&self) -> Result<PanelCore, FactorError> {
        self.validate_integrity()?;
        let missing = vec![None::<MissingReason>; self.weights.len()];
        PanelCore::try_new(
            1,
            self.dates.clone(),
            self.instruments.clone(),
            self.weights.clone(),
            missing,
        )
        .map_err(|error| qcut_error(format!("factor weight matrix rejected: {error}")))
    }

    pub fn computed_payload_fingerprint(&self) -> Result<String, FactorError> {
        fingerprint(&(
            self.schema_version.as_str(),
            &self.dates,
            &self.instruments,
            &self.weights,
            self.subject,
            self.factor_fingerprint.as_str(),
            self.direction,
            &self.qcut_rule,
            self.qcut_label_fingerprint.as_str(),
        ))
    }

    #[cfg(test)]
    pub fn legacy_payload_fingerprint_for_test(&self) -> Result<String, FactorError> {
        let bytes = serde_json::to_vec(&(
            self.schema_version.as_str(),
            &self.dates,
            &self.instruments,
            &self.weights,
            self.subject,
            self.factor_fingerprint.as_str(),
            self.direction,
            &self.qcut_rule,
            self.qcut_label_fingerprint.as_str(),
        ))
        .map_err(|error| qcut_error(format!("qcut carrier serialization failed: {error}")))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    pub fn validate_integrity(&self) -> Result<(), FactorError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| qcut_error("factor weight matrix D*N overflow"))?;
        if self.schema_version != FACTOR_WEIGHT_MATRIX_SCHEMA
            || self.dates.is_empty()
            || self.instruments.is_empty()
            || self.weights.len() != cells
            || self.factor_fingerprint.is_empty()
            || self.qcut_label_fingerprint.is_empty()
            || self.qcut_rule.bins < 2
            || self.qcut_rule.bins > self.instruments.len()
            || self.qcut_rule.bins > u32::MAX as usize
            || self.qcut_rule.rank_method != QcutRankMethod::AverageRankAlpha
            || self.qcut_rule.rule_version != "alpha-qcut.v1"
            || self.weights.iter().any(|weight| !weight.is_finite())
            || self.computed_payload_fingerprint()? != self.payload_fingerprint
        {
            return Err(qcut_error("factor weight matrix integrity mismatch"));
        }
        if self.dates.windows(2).any(|pair| pair[0] >= pair[1])
            || self.instruments.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(qcut_error(
                "factor weight matrix axes must be strictly increasing",
            ));
        }
        if let FactorWeightSubject::Layer { bin } = self.subject
            && bin as usize >= self.qcut_rule.bins
        {
            return Err(qcut_error("factor weight layer is outside nominal bins"));
        }
        const WEIGHT_TOLERANCE: f64 = 1e-12;
        let mut available_seen = false;
        for (row_index, row) in self
            .weights
            .chunks_exact(self.instruments.len())
            .enumerate()
        {
            let positive = row
                .iter()
                .copied()
                .filter(|weight| *weight > 0.0)
                .sum::<f64>();
            let negative = row
                .iter()
                .copied()
                .filter(|weight| *weight < 0.0)
                .sum::<f64>();
            let all_zero = row.iter().all(|weight| *weight == 0.0);
            if all_zero && available_seen {
                return Err(qcut_error(format!(
                    "factor weight matrix row {row_index} is unavailable after formation became available"
                )));
            }
            if !all_zero {
                available_seen = true;
            }
            let valid = match self.subject {
                FactorWeightSubject::Layer { .. } => {
                    all_zero || (negative == 0.0 && (positive - 1.0).abs() <= WEIGHT_TOLERANCE)
                }
                FactorWeightSubject::LongShort => {
                    all_zero
                        || ((positive - 1.0).abs() <= WEIGHT_TOLERANCE
                            && (negative + 1.0).abs() <= WEIGHT_TOLERANCE)
                }
            };
            if !valid {
                return Err(qcut_error(format!(
                    "factor weight matrix row {row_index} violates subject normalization"
                )));
            }
        }
        if !available_seen {
            return Err(qcut_error("factor weight matrix has no available row"));
        }
        Ok(())
    }
}

fn qcut_error(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: detail.into(),
    }
}

fn qcut_resource(detail: impl Into<String>) -> FactorError {
    FactorError::ResourceLimit {
        detail: detail.into(),
    }
}

fn qcut_vec<T>(capacity: usize, name: &str) -> Result<Vec<T>, FactorError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| qcut_resource(format!("{name} allocation failed for {capacity} items")))?;
    Ok(values)
}

fn fingerprint<T: serde::Serialize>(value: &T) -> Result<String, FactorError> {
    struct Writer(Sha256);
    impl std::io::Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.update(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut writer = Writer(Sha256::new());
    serde_json::to_writer(&mut writer, value)
        .map_err(|error| qcut_error(format!("qcut carrier serialization failed: {error}")))?;
    Ok(format!("{:x}", writer.0.finalize()))
}

#[allow(clippy::too_many_arguments)]
pub fn factor_qcut_labels_from_panel(
    panel: &PanelCore,
    panel_version: StablePanelVersion,
    factor_instance: String,
    factor_value_version_seq: usize,
    factor_value_panel_fingerprint: String,
    direction: FactorDirection,
    bins: usize,
    allocation_budget_bytes: u64,
) -> Result<QcutLabels, FactorError> {
    if !(2..=u32::MAX as usize).contains(&bins) {
        return Err(qcut_error(format!(
            "factor_qcut_labels bins must be in 2..=u32::MAX, got {bins}"
        )));
    }
    if allocation_budget_bytes == 0 {
        return Err(qcut_resource(
            "factor_qcut_labels allocation_budget_bytes must be positive",
        ));
    }
    if panel.shape().0 != 1 {
        return Err(qcut_error("factor_qcut_labels requires one panel channel"));
    }
    let dates = panel.dates();
    let instruments = panel.instruments();
    if dates.is_empty()
        || instruments.is_empty()
        || dates.windows(2).any(|pair| pair[0] >= pair[1])
        || instruments.windows(2).any(|pair| pair[0] >= pair[1])
        || factor_instance.is_empty()
        || factor_value_version_seq == 0
        || factor_value_panel_fingerprint.is_empty()
        || panel_version.schema_version != "panel-version.v1"
        || panel_version.frequency_code != "1d"
        || panel_version.dates != dates
        || panel_version.instruments != instruments
        || panel_version.fingerprint != factor_value_panel_fingerprint
    {
        return Err(qcut_error(
            "factor_qcut_labels panel/version identity is malformed or inconsistent",
        ));
    }
    if bins > instruments.len() {
        return Err(qcut_error(format!(
            "factor_qcut_labels bins={bins} exceed instrument breadth={}",
            instruments.len()
        )));
    }
    let cells = dates
        .len()
        .checked_mul(instruments.len())
        .ok_or_else(|| qcut_error("factor_qcut_labels D*N overflow"))?;
    let required = cells
        .checked_mul(std::mem::size_of::<Option<u32>>())
        .and_then(|bytes| {
            dates
                .len()
                .checked_mul(std::mem::size_of::<QcutFormationState>())
                .and_then(|formation| bytes.checked_add(formation))
        })
        .ok_or_else(|| qcut_error("factor_qcut_labels allocation-size overflow"))?;
    let required_u64 = u64::try_from(required)
        .map_err(|_| qcut_resource("factor_qcut_labels allocation size exceeds u64"))?;
    if required_u64 > allocation_budget_bytes {
        return Err(qcut_resource(format!(
            "factor_qcut_labels requires {required} bytes, allocation budget is {allocation_budget_bytes}"
        )));
    }
    let values = panel
        .channel_values(0)
        .map_err(|error| qcut_error(format!("factor panel values unavailable: {error}")))?;
    let missing = panel
        .channel_missing(0)
        .map_err(|error| qcut_error(format!("factor panel missing plane unavailable: {error}")))?;
    if values.len() != cells || missing.len() != cells {
        return Err(qcut_error("FactorValue axes/value shape mismatch"));
    }

    let mut labels = qcut_vec(cells, "qcut labels")?;
    let mut formation = qcut_vec(dates.len(), "qcut formation")?;
    let mut available_seen = false;
    let mut first_available = None;
    let mut maximum_occupied = 0;
    let mut maximum_date = dates[0];
    for (t, date) in dates.iter().enumerate() {
        let offset = t * instruments.len();
        let mut day = qcut_vec(instruments.len(), "qcut daily input")?;
        for i in 0..instruments.len() {
            let cell = offset + i;
            day.push(missing[cell].is_none().then_some(values[cell]));
        }
        let day_labels = cs_qcut(&day, bins)?;
        let mut occupied = qcut_vec(bins, "qcut occupied bins")?;
        occupied.resize(bins, false);
        for label in day_labels.iter().flatten() {
            occupied[*label as usize] = true;
        }
        let available = occupied.iter().all(|present| *present);
        let occupied_count = occupied.iter().filter(|present| **present).count();
        if occupied_count > maximum_occupied {
            maximum_occupied = occupied_count;
            maximum_date = *date;
        }
        if available {
            available_seen = true;
            first_available.get_or_insert(t);
            formation.push(QcutFormationState::Available);
        } else if available_seen {
            return Err(FactorError::InsufficientFormation {
                date: *date,
                required_bins: bins,
                occupied_bins: occupied_count,
            });
        } else {
            formation.push(QcutFormationState::UnavailableFormation);
        }
        labels.extend(
            day_labels
                .into_iter()
                .map(|label| label.map(|label| label as u32)),
        );
    }
    first_available.ok_or(FactorError::NeverFormed {
        date: maximum_date,
        required_bins: bins,
        occupied_bins: maximum_occupied,
    })?;

    let rule = QcutRule {
        bins,
        rank_method: QcutRankMethod::AverageRankAlpha,
        rule_version: "alpha-qcut.v1".into(),
    };
    let mut carrier = QcutLabels {
        schema_version: QCUT_LABEL_SCHEMA.into(),
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        labels,
        formation,
        factor_instance,
        factor_value_version_seq,
        factor_value_panel_fingerprint,
        factor_input_panel_version: panel_version,
        direction,
        rule,
        formation_policy: FactorFormationPolicy::LeadingUnavailablePrefixThenFail,
        payload_fingerprint: String::new(),
    };
    carrier.payload_fingerprint = fingerprint(&(
        carrier.schema_version.as_str(),
        &carrier.dates,
        &carrier.instruments,
        &carrier.labels,
        &carrier.formation,
        carrier.factor_instance.as_str(),
        carrier.factor_value_version_seq,
        carrier.factor_value_panel_fingerprint.as_str(),
        &carrier.factor_input_panel_version,
        carrier.direction,
        &carrier.rule,
        carrier.formation_policy,
    ))?;
    carrier.validate_integrity()?;
    Ok(carrier)
}

pub fn factor_weight_matrix(
    labels: &QcutLabels,
    subject: FactorWeightSubject,
    allocation_budget_bytes: u64,
) -> Result<FactorWeightMatrix, FactorError> {
    labels.validate_integrity()?;
    let cells = labels
        .dates
        .len()
        .checked_mul(labels.instruments.len())
        .ok_or_else(|| qcut_error("signed_top_bottom_weights D*N overflow"))?;
    if labels.labels.len() != cells || labels.formation.len() != labels.dates.len() {
        return Err(qcut_error("qcut label carrier shape mismatch"));
    }
    let required = cells
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| qcut_error("signed weight allocation-size overflow"))?;
    let required_u64 = u64::try_from(required)
        .map_err(|_| qcut_resource("factor weight allocation size exceeds u64"))?;
    if allocation_budget_bytes == 0 || required_u64 > allocation_budget_bytes {
        return Err(qcut_resource(format!(
            "signed_top_bottom_weights requires {required} bytes, allocation budget is {allocation_budget_bytes}"
        )));
    }
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(cells)
        .map_err(|_| qcut_resource("factor weight matrix allocation failed"))?;
    let top = labels.rule.bins as u32 - 1;
    for (t, state) in labels.formation.iter().enumerate() {
        let offset = t * labels.instruments.len();
        let row = &labels.labels[offset..offset + labels.instruments.len()];
        let output_start = weights.len();
        weights.extend(std::iter::repeat_n(0.0, labels.instruments.len()));
        if *state == QcutFormationState::UnavailableFormation {
            continue;
        }
        let output = &mut weights[output_start..output_start + row.len()];
        match subject {
            FactorWeightSubject::Layer { bin } => {
                if bin >= labels.rule.bins as u32 {
                    return Err(qcut_error(format!(
                        "factor weight layer {bin} is outside bins={} at row {t}",
                        labels.rule.bins
                    )));
                }
                let count = row.iter().filter(|label| **label == Some(bin)).count();
                if count == 0 {
                    return Err(qcut_error(format!(
                        "factor weight matrix missing layer {bin} at row {t}"
                    )));
                }
                let equal = 1.0 / count as f64;
                let mut assigned = 0.0;
                let mut remaining = count;
                for (index, label) in row.iter().enumerate() {
                    if *label == Some(bin) {
                        remaining -= 1;
                        output[index] = if remaining == 0 {
                            1.0 - assigned
                        } else {
                            equal
                        };
                        assigned += output[index];
                    }
                }
            }
            FactorWeightSubject::LongShort => {
                signed_top_bottom_row(row, output, top, t)?;
            }
        }
    }
    let mut panel = FactorWeightMatrix {
        schema_version: FACTOR_WEIGHT_MATRIX_SCHEMA.into(),
        dates: labels.dates.clone(),
        instruments: labels.instruments.clone(),
        weights,
        subject,
        factor_fingerprint: labels.factor_instance.clone(),
        direction: labels.direction,
        qcut_rule: labels.rule.clone(),
        qcut_label_fingerprint: labels.payload_fingerprint.clone(),
        payload_fingerprint: String::new(),
    };
    panel.payload_fingerprint = fingerprint(&(
        panel.schema_version.as_str(),
        &panel.dates,
        &panel.instruments,
        &panel.weights,
        panel.subject,
        panel.factor_fingerprint.as_str(),
        panel.direction,
        &panel.qcut_rule,
        panel.qcut_label_fingerprint.as_str(),
    ))?;
    panel.validate_integrity()?;
    Ok(panel)
}

pub fn signed_top_bottom_weights(
    labels: &QcutLabels,
    allocation_budget_bytes: u64,
) -> Result<FactorWeightMatrix, FactorError> {
    factor_weight_matrix(
        labels,
        FactorWeightSubject::LongShort,
        allocation_budget_bytes,
    )
}

/// Cross-sectional quantile bucket labels (algo expr-core A-32).
/// Valid values are ranked with average tie ranks; label =
/// floor((rank − 1) × bins / count), clipped to [0, bins−1]; missing values
/// yield None. An all-missing cross-section yields all None (not an error).
pub fn cs_qcut(x: &[Option<f64>], bins: usize) -> Result<Vec<Option<u64>>, FactorError> {
    if bins < 2 {
        return Err(FactorError::ContractViolation {
            detail: format!("cs_qcut bins must be >= 2, got {bins}"),
        });
    }
    let bins_u64 = u64::try_from(bins).map_err(|_| FactorError::ResourceLimit {
        detail: format!("cs_qcut bins={bins} cannot be represented by the u64 label carrier"),
    })?;
    if let Some((index, value)) = x.iter().enumerate().find_map(|(index, value)| {
        value
            .filter(|value| !value.is_finite())
            .map(|value| (index, value))
    }) {
        return Err(FactorError::Numerical {
            detail: format!("cs_qcut present value at index {index} is non-finite: {value}"),
        });
    }
    let count = x.iter().filter(|v| v.is_some()).count();
    if count == 0 {
        let mut out = qcut_vec(x.len(), "cs_qcut all-missing output")?;
        out.resize(x.len(), None);
        return Ok(out);
    }
    // Stable ascending sort of (value, original index).
    let mut indexed = qcut_vec(count, "cs_qcut sortable values")?;
    indexed.extend(x.iter().enumerate().filter_map(|(i, v)| v.map(|v| (v, i))));
    indexed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // Average ranks (1-based) with tie grouping.  Keep the published
    // floor((rank-1)*bins/count) rule in integer-rational form: converting
    // `bins` through f64 loses label units above 2^53.
    let mut out = qcut_vec(x.len(), "cs_qcut output")?;
    out.resize(x.len(), None);
    let mut pos = 0usize;
    while pos < count {
        let mut end = pos + 1;
        while end < count && indexed[end].0 == indexed[pos].0 {
            end += 1;
        }
        // 2 * (average_rank - 1) = pos + end - 1 for the 0-based,
        // half-open tie group [pos, end).
        let rank_twice_minus_two = (pos as u128) + (end as u128) - 1;
        let denominator = 2u128 * (count as u128);
        let label = rank_twice_minus_two
            .checked_mul(bins as u128)
            .ok_or_else(|| FactorError::ResourceLimit {
                detail: "cs_qcut exact rank numerator overflow".to_string(),
            })?
            / denominator;
        let label = u64::try_from(label.min(u128::from(bins_u64 - 1))).map_err(|_| {
            FactorError::ResourceLimit {
                detail: "cs_qcut exact label exceeds u64".to_string(),
            }
        })?;
        for k in pos..end {
            out[indexed[k].1] = Some(label);
        }
        pos = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::TradingDate;

    #[test]
    fn expr_cs_qcut_alpha_parity() {
        // alpha.py parity (I-30): average ranks, missing removed, labels
        // floor((rank-1)*bins/count) clipped.
        let x = vec![Some(3.0), None, Some(1.0), Some(2.0), Some(3.0), None];
        // Values: 1,2,3,3 -> ranks (avg): 1, 2, 3.5, 3.5; count = 4.
        // labels: 1 -> floor(0*3/4)=0; 2 -> floor(1*3/4)=0; 3s -> floor(2.5*3/4)=floor(1.875)=1.
        let labels = cs_qcut(&x, 3).unwrap();
        assert_eq!(labels, vec![Some(1), None, Some(0), Some(0), Some(1), None]);
        // All-missing cross-section -> all None, not an error.
        assert_eq!(cs_qcut(&[None, None], 5).unwrap(), vec![None, None]);
        // bins < 2 -> Err.
        assert!(cs_qcut(&[Some(1.0)], 1).is_err());
        // Determinism: same input twice.
        assert_eq!(cs_qcut(&x, 3).unwrap(), cs_qcut(&x, 3).unwrap());
    }

    #[test]
    fn expr_cs_qcut_large_bin_formula_is_exact() {
        // Pure mathematical carrier.  `2^53 + 1` is the first integer that
        // cannot be represented exactly as f64; the frozen rank formula is
        // nevertheless an integer-rational definition and must not lose a
        // label unit through a floating-point bins conversion.
        let bins = (1usize << 53) + 1;
        assert_eq!(
            cs_qcut(&[Some(1.0), Some(2.0), Some(3.0)], bins).unwrap(),
            vec![
                Some(0),
                Some(3_002_399_751_580_331),
                Some(6_004_799_503_160_662),
            ]
        );
    }

    #[test]
    fn expr_cs_qcut_rejects_nonfinite_present_math_values() {
        // Pure mathematical input: present non-finite values are not missing
        // observations and must never acquire an order-dependent rank.
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                cs_qcut(&[Some(1.0), Some(value)], 2),
                Err(FactorError::Numerical { .. })
            ));
        }
    }

    #[test]
    fn cr205_lag_factor_panel_once_does_not_peek_day_t_membership() {
        // Mathematical fixture (CR-205 #1): instrument 0 is in-universe at t=0
        // with value 1.5, then drops out of the universe at t=1 EOD
        // (`NotInUniverse`). Causal lag must carry (Some(1.5), None) into t=1
        // without overwriting it with day-1 EOD `NotInUniverse`.
        let raw = alfars_data::PanelWire {
            schema_version: "panel-wire.v1".to_string(),
            layout: "row-major".to_string(),
            channel_count: 1,
            dates: vec![
                TradingDate(20_000),
                TradingDate(20_001),
                TradingDate(20_002),
            ],
            instruments: vec![InstrumentId(1), InstrumentId(2)],
            values: vec![Some(1.5), Some(2.5), None, Some(3.0), Some(4.0), Some(5.0)],
            missing: vec![
                None,
                None,
                Some(MissingReason::NotInUniverse),
                None,
                None,
                None,
            ],
        };
        let lagged = lag_factor_panel_once(&raw).unwrap();
        // t=0 is always unavailable (no prior decision day).
        assert_eq!(lagged.values[0], None);
        assert_eq!(lagged.values[1], None);
        // t=1 strictly carries t=0 values & membership (NOT t=1 NotInUniverse).
        assert_eq!(lagged.values[2], Some(1.5));
        assert_eq!(lagged.missing[2], None);
        assert_eq!(lagged.values[3], Some(2.5));
        assert_eq!(lagged.missing[3], None);
        // t=2 carries t=1 NotInUniverse causally (after t=1 EOD was observed).
        assert_eq!(lagged.values[4], None);
        assert_eq!(lagged.missing[4], Some(MissingReason::NotInUniverse));
        assert_eq!(lagged.values[5], Some(3.0));
        assert_eq!(lagged.missing[5], None);
    }
}

/// Shared arithmetic for the strict factor and bounded research equal sleeves.
pub fn signed_top_bottom_row(
    row: &[Option<u32>],
    output: &mut [f64],
    top: u32,
    t: usize,
) -> Result<(), FactorError> {
    if row.len() != output.len() || top == 0 {
        return Err(qcut_error("signed sleeve row shape or extreme is invalid"));
    }
    output.fill(0.0);

    let positive_count = row.iter().filter(|label| **label == Some(top)).count();
    let negative_count = row.iter().filter(|label| **label == Some(0)).count();
    if positive_count == 0 || negative_count == 0 {
        return Err(qcut_error(format!(
            "factor weight matrix missing nominal extreme at row {t}"
        )));
    }
    let positive_equal = 1.0 / positive_count as f64;
    let negative_equal = -1.0 / negative_count as f64;
    let mut positive_assigned = 0.0;
    let mut negative_assigned = 0.0;
    let mut positive_remaining = positive_count;
    let mut negative_remaining = negative_count;
    for (index, label) in row.iter().enumerate() {
        match *label {
            Some(label) if label == top => {
                positive_remaining -= 1;
                output[index] = if positive_remaining == 0 {
                    1.0 - positive_assigned
                } else {
                    positive_equal
                };
                positive_assigned += output[index];
            }
            Some(0) => {
                negative_remaining -= 1;
                output[index] = if negative_remaining == 0 {
                    -1.0 - negative_assigned
                } else {
                    negative_equal
                };
                negative_assigned += output[index];
            }
            _ => {}
        }
    }
    if (positive_assigned - 1.0).abs() > 1e-6 || (negative_assigned + 1.0).abs() > 1e-6 {
        return Err(qcut_error(format!(
            "factor weight matrix sleeve validation failed at row {t}"
        )));
    }
    Ok(())
}
