//! `FactorValue` output container, leaf/frequency/neighbor validators, vector helpers, and fingerprinting.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy matrix hygiene and lag-panel construction loops"
)]

use std::collections::HashSet;
use std::io::Write as _;
use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{FieldName, InstrumentId, Sha256Hex};
use alfars_core::time::{Frequency, TradingDate};
use alfars_data::{NeighborView, Panel, PanelCore, PanelVersion, QualityMark};
use ndarray::ArrayView2;

use crate::ast::{Expr, split_field};
use crate::error::{FactorError, FactorVersion, RevisionReason};
use crate::kernels::ts as kernels;
use crate::operator::OperatorRegistry;

#[cfg(test)]
use super::types::data_contract_error;
use super::types::{VecPanel, operator_kernel_error, ts_window_argument_index};

pub fn operator_output_hygiene(values: impl IntoIterator<Item = f64>) -> Result<(), FactorError> {
    if values.into_iter().any(f64::is_infinite) {
        return Err(FactorError::Numerical {
            detail: "inf produced by operator kernel".to_string(),
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorValue {
    pub id: FactorId,
    pub expression: Expr,
    pub market: String,
    pub version: FactorVersion,
    panel: PanelCore,
    pub input_version: PanelVersion,
    pub instance_fingerprint: String,
    pub marks: Vec<QualityMark>,
    /// cr-064 (I-46): the participation-mask fingerprint riding the value
    /// into the record's deterministic fingerprint (same mask ⇒ same
    /// fingerprint; mask drift is detectable).
    pub mask_fingerprint: Option<String>,
}

impl FactorValue {
    #[allow(
        clippy::too_many_arguments,
        reason = "public FactorValue constructor preserves explicit provenance arguments"
    )]
    pub fn try_new(
        id: FactorId,
        expression: Expr,
        market: String,
        version: FactorVersion,
        panel: PanelCore,
        input_version: PanelVersion,
        marks: Vec<QualityMark>,
        // cr-064 (I-46): the participation-mask fingerprint participates in
        // the deterministic instance fingerprint (mask drift changes it).
        mask_fingerprint: Option<String>,
    ) -> Result<Self, FactorError> {
        if panel.shape().0 != 1 {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "FactorValue requires one PanelCore channel, got {}",
                    panel.shape().0
                ),
            });
        }
        if panel.dates().is_empty() || panel.instruments().is_empty() {
            return Err(FactorError::ContractViolation {
                detail: "FactorValue requires non-empty date and instrument axes".to_string(),
            });
        }
        let instance_fingerprint = apply_mask_fingerprint(
            factor_instance_fingerprint(
                &id,
                &expression,
                &market,
                &version,
                &input_version,
                &panel,
            )?,
            mask_fingerprint.as_deref(),
        )?;
        Ok(Self {
            id,
            expression,
            market,
            version,
            panel,
            input_version,
            mask_fingerprint,
            instance_fingerprint,
            marks,
        })
    }

    pub fn dates(&self) -> &[TradingDate] {
        self.panel.dates()
    }

    /// Rebind this `FactorValue` to a per-expression projected `PanelVersion`
    /// and recompute `instance_fingerprint` identically to `FactorValue::try_new`
    /// so cohort batching does not alter factor provenance or fingerprints (F2).
    pub fn rebind_projected_input_version(
        &mut self,
        input_version: PanelVersion,
    ) -> Result<(), FactorError> {
        let instance_fingerprint = apply_mask_fingerprint(
            factor_instance_fingerprint(
                &self.id,
                &self.expression,
                &self.market,
                &self.version,
                &input_version,
                &self.panel,
            )?,
            self.mask_fingerprint.as_deref(),
        )?;
        self.input_version = input_version;
        self.instance_fingerprint = instance_fingerprint;
        Ok(())
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        self.panel.instruments()
    }

    pub fn values(&self) -> &[f64] {
        self.panel.channel_values(0).unwrap_or(&[])
    }

    /// cr-064: the participation-mask fingerprint riding this value.
    pub fn mask_fingerprint(&self) -> Option<String> {
        self.mask_fingerprint.clone()
    }

    pub fn missing(&self) -> &[Option<MissingReason>] {
        self.panel.channel_missing(0).unwrap_or(&[])
    }

    pub fn panel(&self) -> &PanelCore {
        &self.panel
    }

    pub fn input_version(&self) -> &PanelVersion {
        &self.input_version
    }

    pub fn instance_fingerprint(&self) -> &str {
        &self.instance_fingerprint
    }

    pub fn with_panel(
        &self,
        panel: PanelCore,
        marks: Vec<QualityMark>,
    ) -> Result<Self, FactorError> {
        Self::try_new(
            self.id.clone(),
            self.expression.clone(),
            self.market.clone(),
            self.version.clone(),
            panel,
            self.input_version.clone(),
            marks,
            self.mask_fingerprint.clone(),
        )
    }

    #[cfg(test)]
    pub fn replace_cell_for_test(
        &mut self,
        offset: usize,
        value: Option<f64>,
    ) -> Result<(), FactorError> {
        if offset >= self.values().len() {
            return Err(FactorError::ContractViolation {
                detail: format!("FactorValue test cell {offset} out of bounds"),
            });
        }
        let mut values = self.values().to_vec();
        let mut missing = self.missing().to_vec();
        match value {
            Some(value) if value.is_finite() => {
                values[offset] = value;
                missing[offset] = None;
            }
            Some(_) => {
                return Err(FactorError::Numerical {
                    detail: "FactorValue test replacement must be finite or missing".to_string(),
                });
            }
            None => {
                values[offset] = f64::NAN;
                missing[offset] = Some(MissingReason::Missing);
            }
        }
        let panel = PanelCore::try_new(
            1,
            self.dates().to_vec(),
            self.instruments().to_vec(),
            values,
            missing,
        )
        .map_err(data_contract_error)?;
        *self = self.with_panel(panel, self.marks.clone())?;
        Ok(())
    }

    /// Publish a new immutable version (B61): old version object is never
    /// mutated; `Initial` is only valid for the first version (A-19.1).
    pub fn publish(&self, reason: RevisionReason) -> Result<Self, FactorError> {
        let next_seq =
            self.version
                .seq
                .checked_add(1)
                .ok_or_else(|| FactorError::ResourceLimit {
                    detail: "factor version sequence overflow".to_string(),
                })?;
        if reason == RevisionReason::Initial && self.version.seq > 1 {
            return Err(FactorError::VersionConflict {
                have: self.version.clone(),
                want: FactorVersion {
                    seq: next_seq,
                    reason,
                    supersedes: Some(Box::new(self.version.clone())),
                },
            });
        }
        Self::try_new(
            self.id.clone(),
            self.expression.clone(),
            self.market.clone(),
            FactorVersion {
                seq: next_seq,
                reason,
                supersedes: Some(Box::new(self.version.clone())),
            },
            self.panel.clone(),
            self.input_version.clone(),
            self.marks.clone(),
            self.mask_fingerprint.clone(),
        )
    }

    pub fn version(&self) -> &FactorVersion {
        &self.version
    }
}

pub(super) fn ensure_leaf_frequencies(expr: &Expr, panel: Frequency) -> Result<(), FactorError> {
    let mut stack = vec![expr];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        match node {
            Expr::Column(field) => {
                let (from, _) = split_field(field);
                let from = from.unwrap_or(Frequency::D1);
                if from != panel {
                    return Err(FactorError::FrequencyGuardrail { from, to: panel });
                }
            }
            Expr::VectorInput(_) => {
                // Vector carriers are declared D1 by `checked_input_requirements`.
                if panel != Frequency::D1 {
                    return Err(FactorError::FrequencyGuardrail {
                        from: Frequency::D1,
                        to: panel,
                    });
                }
            }
            Expr::VectorReduce { expr, .. } => stack.push(expr),
            Expr::VectorIndex { expr, .. } => stack.push(expr),
            Expr::Unary { expr, .. } => stack.push(expr),
            Expr::Align { expr, .. } => stack.push(expr),
            Expr::GroupBy { expr, keys } => {
                for key in keys {
                    match key {
                        crate::ast::GroupKeyDecl::Field(field) => {
                            let (from, _) = split_field(field.as_str());
                            let from = from.unwrap_or(Frequency::D1);
                            if from != panel {
                                return Err(FactorError::FrequencyGuardrail { from, to: panel });
                            }
                        }
                        crate::ast::GroupKeyDecl::Frequency(from) if *from != panel => {
                            return Err(FactorError::FrequencyGuardrail {
                                from: *from,
                                to: panel,
                            });
                        }
                        crate::ast::GroupKeyDecl::Frequency(_) => {}
                    }
                }
                stack.push(expr);
            }
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Call { args, .. } => {
                stack.extend(args.iter().rev().map(Arc::as_ref));
            }
            Expr::Let { body, .. } => stack.push(body),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                stack.push(else_expr);
                stack.push(then_expr);
                stack.push(condition);
            }
            Expr::Literal(_) => {}
        }
    }
    Ok(())
}

/// Scalar outputs currently carry one missing reason per cell, but the frozen
/// expression contract does not define precedence when an operator composes a
/// source-specific reason with another operand or rolling window. Preserve
/// direct-column reasons exactly and fail closed before every composed scalar
/// evaluation that would otherwise collapse such a reason into a generic NaN.
pub(super) fn ensure_composed_scalar_missing_reasons(
    expr: &Expr,
    panel: &Panel,
) -> Result<(), FactorError> {
    // DEBT-100: composed source-reason precedence is not frozen; reject
    // before the numeric-only evaluator can degrade it to generic Missing.
    if matches!(expr, Expr::Column(_)) {
        return Ok(());
    }

    let mut fields = std::collections::BTreeSet::new();
    collect_referenced_scalar_fields(expr, &mut fields);
    for name in fields {
        if name == "symbol" && panel.field_missing(&FieldName::new(&name)).is_err() {
            continue;
        }
        let reasons =
            panel
                .field_missing(&FieldName::new(&name))
                .map_err(|_| FactorError::Lookup {
                    kind: crate::error::ReferenceKind::Contract,
                    key: format!("scalar field '{name}' not in inputs"),
                })?;
        if let Some((offset, reason)) = first_non_generic_missing_reason(reasons) {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "composed scalar expression references field '{name}' with MissingReason::{reason:?} at cell {offset}; missing-reason composition precedence is not frozen"
                ),
            });
        }
    }
    Ok(())
}

pub(super) fn collect_referenced_scalar_fields(
    expr: &Expr,
    fields: &mut std::collections::BTreeSet<String>,
) {
    let mut stack = vec![expr];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        match node {
            Expr::Column(field) => {
                let (_, name) = crate::ast::split_field(field);
                fields.insert(name.to_string());
            }
            Expr::VectorReduce { expr, .. }
            | Expr::VectorIndex { expr, .. }
            | Expr::Unary { expr, .. }
            | Expr::Align { expr, .. } => stack.push(expr),
            Expr::GroupBy { expr, keys } => {
                stack.push(expr);
                for key in keys {
                    if let crate::ast::GroupKeyDecl::Field(field) = key {
                        fields.insert(field.as_str().to_string());
                    }
                }
            }
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Call { args, .. } => {
                stack.extend(args.iter().rev().map(Arc::as_ref));
            }
            Expr::Let { body, .. } => stack.push(body),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                stack.push(else_expr);
                stack.push(then_expr);
                stack.push(condition);
            }
            Expr::Literal(_) | Expr::VectorInput(_) => {}
        }
    }
}

pub(super) fn validate_neighbor_view(
    view: &NeighborView,
    instruments: &[InstrumentId],
) -> Result<(), FactorError> {
    let instrument_set = instruments.iter().copied().collect::<HashSet<_>>();
    let mut owners = HashSet::new();
    for (owner, entries) in &view.entries {
        if !owners.insert(*owner) {
            return Err(FactorError::ContractViolation {
                detail: format!("NeighborView contains duplicate source owner {owner:?}"),
            });
        }
        if !instrument_set.contains(owner) {
            return Err(FactorError::ContractViolation {
                detail: format!("NeighborView source owner {owner:?} is not in the scalar Panel"),
            });
        }
        let mut peers = HashSet::new();
        for entry in entries {
            if !peers.insert(entry.peer) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "NeighborView source owner {owner:?} contains duplicate peer {:?}",
                        entry.peer
                    ),
                });
            }
            if !instrument_set.contains(&entry.peer) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "NeighborView peer {:?} for source owner {owner:?} is not in the scalar Panel",
                        entry.peer
                    ),
                });
            }
            if entry.weight.is_some_and(|weight| !weight.is_finite()) {
                return Err(FactorError::Numerical {
                    detail: format!(
                        "NeighborView peer {:?} for source owner {owner:?} has a non-finite weight",
                        entry.peer
                    ),
                });
            }
        }
    }
    Ok(())
}

pub(super) fn ensure_neighbor_visibility_owned(view: &NeighborView) -> Result<(), FactorError> {
    Err(FactorError::ContractViolation {
        detail: format!(
            "cs_neighbor_agg cannot evaluate NeighborView at {:?} with data version {:?}: DEBT-060 visibility/time ownership is not frozen",
            view.at, view.version
        ),
    })
}

pub(super) fn first_non_generic_missing_reason(
    reasons: &[Option<MissingReason>],
) -> Option<(usize, &MissingReason)> {
    reasons
        .iter()
        .enumerate()
        .find_map(|(offset, reason)| match reason {
            Some(
                reason @ (MissingReason::NotTradable
                | MissingReason::Zero
                | MissingReason::NotInUniverse),
            ) => Some((offset, reason)),
            None | Some(MissingReason::Missing) => None,
        })
}

pub(super) fn vector_binary(
    a: &VecPanel,
    b: &VecPanel,
    op: &str,
    registry: &OperatorRegistry,
) -> Result<VecPanel, FactorError> {
    if a.len() != b.len() {
        return Err(FactorError::ContractViolation {
            detail: format!("vector binary row mismatch: {} vs {}", a.len(), b.len()),
        });
    }
    let mut out = Vec::with_capacity(a.len());
    for (row, (a_row, b_row)) in a.iter().zip(b).enumerate() {
        if a_row.len() != b_row.len() {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "vector binary instrument mismatch at row {row}: {} vs {}",
                    a_row.len(),
                    b_row.len()
                ),
            });
        }
        let mut out_row = Vec::with_capacity(a_row.len());
        for (instrument, (a_values, b_values)) in a_row.iter().zip(b_row).enumerate() {
            if a_values.len() != b_values.len() {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "vector binary dimension mismatch at row {row}, instrument {instrument}: {} vs {}",
                        a_values.len(),
                        b_values.len()
                    ),
                });
            }
            out_row.push(
                a_values
                    .iter()
                    .zip(b_values)
                    .map(|(x, y)| {
                        kernels::binary_value(*x, *y, op)
                            .map_err(|detail| operator_kernel_error(registry, op, detail))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        out.push(out_row);
    }
    Ok(out)
}

pub(super) fn vector_unary(
    a: &VecPanel,
    op: &str,
    registry: &OperatorRegistry,
) -> Result<VecPanel, FactorError> {
    a.iter()
        .map(|row| {
            row.iter()
                .map(|values| {
                    values
                        .iter()
                        .map(|value| {
                            kernels::unary_value(*value, op)
                                .map_err(|detail| operator_kernel_error(registry, op, detail))
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

pub(super) fn vector_conditional(
    condition: ArrayView2<'_, f64>,
    then_values: &VecPanel,
    else_values: &VecPanel,
) -> Result<VecPanel, FactorError> {
    let rows = then_values.len();
    if else_values.len() != rows || condition.nrows() != rows {
        return Err(FactorError::ContractViolation {
            detail: "vector conditional row shape mismatch".to_string(),
        });
    }
    let mut out = Vec::with_capacity(rows);
    for (row, (then_row, else_row)) in then_values.iter().zip(else_values).enumerate() {
        if then_row.len() != else_row.len() || condition.ncols() != then_row.len() {
            return Err(FactorError::ContractViolation {
                detail: format!("vector conditional instrument shape mismatch at row {row}"),
            });
        }
        let mut out_row = Vec::with_capacity(then_row.len());
        for (instrument, (then_vector, else_vector)) in then_row.iter().zip(else_row).enumerate() {
            if then_vector.len() != else_vector.len() {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "vector conditional dimension mismatch at row {row}, instrument {instrument}"
                    ),
                });
            }
            out_row.push(if condition[[row, instrument]] != 0.0 {
                then_vector.clone()
            } else {
                else_vector.clone()
            });
        }
        out.push(out_row);
    }
    Ok(out)
}

fn hash_write_error(error: std::io::Error) -> FactorError {
    FactorError::ResourceLimit {
        detail: format!("fingerprint hash byte count overflow: {error}"),
    }
}

pub(super) fn apply_mask_fingerprint(
    instance_fingerprint: String,
    mask_fingerprint: Option<&str>,
) -> Result<String, FactorError> {
    let Some(mask) = mask_fingerprint else {
        return Ok(instance_fingerprint);
    };
    let mut sink = Sha256Sink::new();
    sink.write_all(instance_fingerprint.as_bytes())
        .and_then(|()| sink.write_all(b"|mask:"))
        .and_then(|()| sink.write_all(mask.as_bytes()))
        .map_err(hash_write_error)?;
    let (_, digest) = sink.finish();
    Ok(format!(
        "mask:{}",
        Sha256Hex::<()>::from_bytes(digest).as_str()
    ))
}

pub(super) fn hash_len_prefixed(hasher: &mut Sha256Sink, bytes: &[u8]) -> Result<(), FactorError> {
    hasher
        .write_all(&(bytes.len() as u64).to_be_bytes())
        .and_then(|()| hasher.write_all(bytes))
        .map_err(hash_write_error)
}

pub(super) fn hash_factor_version(
    hasher: &mut Sha256Sink,
    version: &FactorVersion,
) -> Result<(), FactorError> {
    hasher
        .write_all(&(version.seq as u64).to_be_bytes())
        .map_err(hash_write_error)?;
    hasher
        .write_all(&[match version.reason {
            RevisionReason::Initial => 0,
            RevisionReason::ImplementationChange => 1,
            RevisionReason::UpstreamDataChange => 2,
            RevisionReason::ParameterChange => 3,
            RevisionReason::MarketReparameterized => 4,
        }])
        .map_err(hash_write_error)?;
    match &version.supersedes {
        Some(previous) => {
            hasher.write_all(&[1]).map_err(hash_write_error)?;
            hash_factor_version(hasher, previous)
        }
        None => hasher.write_all(&[0]).map_err(hash_write_error),
    }
}

#[inline]
fn splitmix64_fp(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn missing_reason_tag(m: Option<&MissingReason>) -> u64 {
    match m {
        None => 0,
        Some(MissingReason::Missing) => 1,
        Some(MissingReason::NotTradable) => 2,
        Some(MissingReason::Zero) => 3,
        Some(MissingReason::NotInUniverse) => 4,
    }
}

pub(super) fn fast_panel_core_digest(panel: &PanelCore) -> [u8; 16] {
    let dates = panel.dates();
    let instruments = panel.instruments();
    let mut h1 = splitmix64_fp((dates.len() as u64).rotate_left(32) ^ (instruments.len() as u64));
    let mut h2 = splitmix64_fp(0x517c_c1b7_2722_0a95 ^ (dates.len() as u64));
    for d in dates {
        let v = d.days();
        h1 = splitmix64_fp(h1 ^ v);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ v.rotate_left(11);
    }
    for inst in instruments {
        h1 = splitmix64_fp(h1 ^ inst.0);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ inst.0.rotate_left(17);
    }
    if let (Ok(vals), Ok(miss)) = (panel.channel_values(0), panel.channel_missing(0)) {
        for (&v, m) in vals.iter().zip(miss.iter()) {
            let tag = missing_reason_tag(m.as_ref());
            let bits = if tag != 0 || !v.is_finite() {
                0x7ff8_0000_0000_0000_u64
            } else if v == 0.0 {
                0_u64
            } else {
                v.to_bits()
            };
            h1 = h1.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bits ^ (tag << 56);
            h2 = h2.wrapping_add(bits.rotate_left(13) ^ (tag.wrapping_mul(0xbf58_476d_1ce4_e5b9)));
        }
    }
    let hi = splitmix64_fp(h1 ^ h2.rotate_left(23));
    let lo = splitmix64_fp(h2 ^ h1.rotate_left(41));
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&hi.to_le_bytes());
    out[8..].copy_from_slice(&lo.to_le_bytes());
    out
}

pub(super) fn factor_instance_fingerprint(
    id: &FactorId,
    expression: &Expr,
    market: &str,
    version: &FactorVersion,
    input_version: &PanelVersion,
    panel: &PanelCore,
) -> Result<String, FactorError> {
    let panel_digest = fast_panel_core_digest(panel);
    let mut hasher = Sha256Sink::new();
    hash_len_prefixed(&mut hasher, b"factor-instance.v2")?;
    hasher
        .write_all(&id.as_u64().to_be_bytes())
        .map_err(hash_write_error)?;
    hash_len_prefixed(&mut hasher, expression.canonical().as_bytes())?;
    hash_len_prefixed(&mut hasher, market.as_bytes())?;
    hash_factor_version(&mut hasher, version)?;
    hash_len_prefixed(&mut hasher, input_version.fingerprint().as_bytes())?;
    hasher.write_all(&panel_digest).map_err(hash_write_error)?;
    let (_, digest) = hasher.finish();
    Ok(Sha256Hex::<()>::from_bytes(digest).into_inner())
}

pub(super) fn max_ts_window(expr: &Expr) -> Option<usize> {
    let mut maximum = None;
    let mut stack = vec![expr];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        match node {
            Expr::Call { name, args } => {
                let win_idx =
                    if name == "ts_rsquare" && crate::checked::is_ts_rsquare_bivariate(args) {
                        2
                    } else {
                        ts_window_argument_index(name)
                    };
                if (name.starts_with("ts_")
                    || name == "sma"
                    || matches!(
                        name.as_str(),
                        "cs_mean_abs_tscorr"
                            | "cs_topk_corr_mean"
                            | "cs_topk_corr_csad"
                            | "ekop_pin_mle"
                    ))
                    && let Some(window) = args.get(win_idx).and_then(|value| {
                        match crate::checked::evaluate_parameter_literal(value.as_ref())? {
                            crate::checked::ParameterLiteral::Integer(value) => {
                                usize::try_from(value.max(1)).ok()
                            }
                            crate::checked::ParameterLiteral::Float(value)
                                if value.is_finite() && value <= usize::MAX as f64 =>
                            {
                                Some(value.max(1.0) as usize)
                            }
                            _ => None,
                        }
                    })
                {
                    maximum = maximum.max(Some(window));
                }
                stack.extend(args.iter().rev().map(Arc::as_ref));
            }
            Expr::VectorReduce { expr, .. }
            | Expr::VectorIndex { expr, .. }
            | Expr::Unary { expr, .. }
            | Expr::Align { expr, .. }
            | Expr::GroupBy { expr, .. } => stack.push(expr),
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Let { body, .. } => stack.push(body),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                stack.push(else_expr);
                stack.push(then_expr);
                stack.push(condition);
            }
            Expr::Literal(_) | Expr::Column(_) | Expr::VectorInput(_) => {}
        }
    }
    maximum
}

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
