//! Pure-Rust declarative `Pipeline` spec DTOs, canonical JSON/SHA-256
//! fingerprinting, aligned matrix & universe PIT truncation comparison, and
//! `TruncationAuditReport` data model + HTML/Arrow table builders (L3, zero PyO3).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::Sha256Hasher;
use alfars_strat::roles::{DirectWeightsGuardrail, ModelOutputRole};
use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::neural_spec::NeuralSpec;
use crate::execution::reports::{ExecutionSpec, html_escape};

fn default_train_stride() -> usize {
    1
}

// ---------------------------------------------------------------------------
// Canonical JSON & SHA-256 fingerprinting
// ---------------------------------------------------------------------------

fn write_canonical_json(value: &Value, indent: Option<usize>, depth: usize, out: &mut String) {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
            // Standard JSON serialization for primitives.
            out.push_str(&serde_json::to_string(value).unwrap_or_else(|_| "null".to_string()));
        }
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            match indent {
                None => {
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        write_canonical_json(item, None, depth + 1, out);
                    }
                }
                Some(n) => {
                    let child_pad = " ".repeat(n * (depth + 1));
                    let parent_pad = " ".repeat(n * depth);
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push('\n');
                        out.push_str(&child_pad);
                        write_canonical_json(item, Some(n), depth + 1, out);
                    }
                    out.push('\n');
                    out.push_str(&parent_pad);
                }
            }
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            match indent {
                None => {
                    for (i, k) in keys.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&serde_json::to_string(k).unwrap_or_default());
                        out.push_str(": ");
                        write_canonical_json(&map[*k], None, depth + 1, out);
                    }
                }
                Some(n) => {
                    let child_pad = " ".repeat(n * (depth + 1));
                    let parent_pad = " ".repeat(n * depth);
                    for (i, k) in keys.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push('\n');
                        out.push_str(&child_pad);
                        out.push_str(&serde_json::to_string(k).unwrap_or_default());
                        out.push_str(": ");
                        write_canonical_json(&map[*k], Some(n), depth + 1, out);
                    }
                    out.push('\n');
                    out.push_str(&parent_pad);
                }
            }
            out.push('}');
        }
    }
}

/// Deterministically serialize `value` with recursively sorted keys (matching
/// Python `json.dumps(obj, sort_keys=True, indent=indent)`).
pub fn canonical_json_string(value: &Value, indent: Option<usize>) -> String {
    let mut out = String::new();
    write_canonical_json(value, indent, 0, &mut out);
    out
}

/// First 16 lowercase hex chars of SHA-256 over the canonical compact JSON.
pub fn canonical_sha256_prefix16(value: &Value) -> String {
    let canonical = canonical_json_string(value, None);
    let hex = Sha256Hasher::digest_hex(canonical.as_bytes());
    hex[..16].to_string()
}

// ---------------------------------------------------------------------------
// Declarative Spec DTOs
// ---------------------------------------------------------------------------

/// Declarative specification for `lab.strat.research_linear(...)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearSpec {
    pub model: String,
    pub label: Option<String>,
    pub mask: Option<String>,
    pub cadence_days: i64,
    pub fit_mode: String,
    pub rolling_window_days: Option<i64>,
    pub purge_gap: Option<i64>,
    pub alpha: Option<f64>,
    pub alphas: Option<Vec<f64>>,
    pub l1_ratio: f64,
    pub cv_folds: i64,
    pub positive: bool,
    pub fit_intercept: bool,
    pub l1_normalize: bool,
    pub feature_transform: String,
    pub impute: String,
    pub post_zscore: bool,
    pub features: Option<Vec<String>>,
    #[serde(default)]
    pub weights: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    pub min_feature_weight: Option<f64>,
    #[serde(default)]
    pub max_feature_weight: Option<f64>,
    #[serde(default)]
    pub role: ModelOutputRole,
}

impl Default for LinearSpec {
    fn default() -> Self {
        Self {
            model: "lasso_cv".to_string(),
            label: Some("cs_rank_gauss(fwd_ret(vwap, 5))".to_string()),
            mask: None,
            cadence_days: 20,
            fit_mode: "expanding".to_string(),
            rolling_window_days: None,
            purge_gap: None,
            alpha: None,
            alphas: None,
            l1_ratio: 0.5,
            cv_folds: 5,
            positive: false,
            fit_intercept: false,
            l1_normalize: false,
            feature_transform: "cs_rank".to_string(),
            impute: "zero".to_string(),
            post_zscore: false,
            features: None,
            weights: None,
            min_feature_weight: None,
            max_feature_weight: None,
            role: ModelOutputRole::AlphaScore,
        }
    }
}

impl LinearSpec {
    pub fn to_json_value(&self) -> Value {
        let mut val = json!({
            "kind": "linear",
            "model": self.model,
            "label": self.label,
            "mask": self.mask,
            "cadence_days": self.cadence_days,
            "fit_mode": self.fit_mode,
            "rolling_window_days": self.rolling_window_days,
            "purge_gap": self.purge_gap,
            "alpha": self.alpha,
            "alphas": self.alphas,
            "l1_ratio": self.l1_ratio,
            "cv_folds": self.cv_folds,
            "positive": self.positive,
            "fit_intercept": self.fit_intercept,
            "l1_normalize": self.l1_normalize,
            "feature_transform": self.feature_transform,
            "impute": self.impute,
            "post_zscore": self.post_zscore,
            "features": self.features,
            "weights": self.weights,
            "min_feature_weight": self.min_feature_weight,
            "max_feature_weight": self.max_feature_weight,
        });
        if self.role != ModelOutputRole::AlphaScore
            && let Some(obj) = val.as_object_mut()
        {
            obj.insert("role".into(), json!(self.role.as_str()));
        }
        val
    }

    pub fn fingerprint(&self) -> String {
        canonical_sha256_prefix16(&self.to_json_value())
    }
}

/// Declarative specification for `lab.strat.research_lgbm(...)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LgbmSpec {
    pub label: Option<String>,
    pub mask: Option<String>,
    pub cadence_days: i64,
    #[serde(default)]
    pub refit_cadence: Option<String>,
    pub n_estimators: i64,
    pub fit_mode: String,
    pub rolling_window_days: Option<i64>,
    pub purge_gap: Option<i64>,
    pub lgbm_params: Option<BTreeMap<String, Value>>,
    pub feature_transform: String,
    pub post_zscore: bool,
    pub include_model_text: bool,
    pub features: Option<Vec<String>>,
    #[serde(default)]
    pub sample_weight_expr: Option<String>,
    #[serde(default)]
    pub eval_frac: Option<f64>,
    #[serde(default)]
    pub early_stopping_rounds: Option<u32>,
    #[serde(default = "default_train_stride")]
    pub train_stride: usize,
    #[serde(default)]
    pub ndcg_truncation: Option<u32>,
    #[serde(default)]
    pub role: ModelOutputRole,
}

impl Default for LgbmSpec {
    fn default() -> Self {
        Self {
            label: None,
            mask: None,
            cadence_days: 20,
            refit_cadence: None,
            n_estimators: 64,
            fit_mode: "expanding".to_string(),
            rolling_window_days: None,
            purge_gap: None,
            lgbm_params: None,
            feature_transform: "none".to_string(),
            post_zscore: false,
            include_model_text: false,
            features: None,
            sample_weight_expr: None,
            eval_frac: None,
            early_stopping_rounds: None,
            train_stride: 1,
            ndcg_truncation: None,
            role: ModelOutputRole::AlphaScore,
        }
    }
}

impl LgbmSpec {
    pub fn to_json_value(&self) -> Value {
        let mut val = json!({
            "kind": "lgbm",
            "label": self.label,
            "mask": self.mask,
            "cadence_days": self.cadence_days,
            "n_estimators": self.n_estimators,
            "fit_mode": self.fit_mode,
            "rolling_window_days": self.rolling_window_days,
            "purge_gap": self.purge_gap,
            "lgbm_params": self.lgbm_params,
            "feature_transform": self.feature_transform,
            "post_zscore": self.post_zscore,
            "include_model_text": self.include_model_text,
            "features": self.features,
        });
        if let Some(obj) = val.as_object_mut() {
            if let Some(ref rc) = self.refit_cadence {
                obj.insert("refit_cadence".into(), json!(rc));
            }
            if let Some(ref sw) = self.sample_weight_expr {
                obj.insert("sample_weight_expr".into(), json!(sw));
            }
            if let Some(ef) = self.eval_frac {
                obj.insert("eval_frac".into(), json!(ef));
            }
            if let Some(es) = self.early_stopping_rounds {
                obj.insert("early_stopping_rounds".into(), json!(es));
            }
            if self.train_stride != 1 {
                obj.insert("train_stride".into(), json!(self.train_stride));
            }
            if let Some(k) = self.ndcg_truncation {
                obj.insert("ndcg_truncation".into(), json!(k));
            }
            if self.role != ModelOutputRole::AlphaScore {
                obj.insert("role".into(), json!(self.role.as_str()));
            }
        }
        val
    }
}

/// Declarative specification for `lab.strat.research_online(...)` / `OnlineExpertSpec` (`AF-132`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineExpertPipelineSpec {
    pub method: String,
    pub eta: f64,
    pub alpha_share: f64,
    pub discount: f64,
    pub loss: String,
    pub label: Option<String>,
    pub mask: Option<String>,
    pub purge_gap: Option<i64>,
    pub min_obs: usize,
    pub feature_transform: String,
    pub post_zscore: bool,
    pub features: Option<Vec<String>>,
    #[serde(default)]
    pub role: ModelOutputRole,
}

impl Default for OnlineExpertPipelineSpec {
    fn default() -> Self {
        Self {
            method: "fixed_share".to_string(),
            eta: 2.0,
            alpha_share: 0.05,
            discount: 0.95,
            loss: "rank_ic".to_string(),
            label: None,
            mask: None,
            purge_gap: None,
            min_obs: 5,
            feature_transform: "cs_rank".to_string(),
            post_zscore: false,
            features: None,
            role: ModelOutputRole::AlphaScore,
        }
    }
}

impl OnlineExpertPipelineSpec {
    pub fn to_json_value(&self) -> Value {
        let mut val = json!({
            "kind": "online_expert",
            "method": self.method,
            "eta": self.eta,
            "alpha_share": self.alpha_share,
            "discount": self.discount,
            "loss": self.loss,
            "label": self.label,
            "mask": self.mask,
            "purge_gap": self.purge_gap,
            "min_obs": self.min_obs,
            "feature_transform": self.feature_transform,
            "post_zscore": self.post_zscore,
            "features": self.features,
        });
        if self.role != ModelOutputRole::AlphaScore
            && let Some(obj) = val.as_object_mut()
        {
            obj.insert("role".into(), json!(self.role.as_str()));
        }
        val
    }

    pub fn fingerprint(&self) -> String {
        canonical_sha256_prefix16(&self.to_json_value())
    }
}

/// Tagged union of declarative model specs inside `Pipeline.models` and `Pipeline.learned_features`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelSpec {
    Linear(LinearSpec),
    Lgbm(LgbmSpec),
    OnlineExpert(OnlineExpertPipelineSpec),
    Neural(NeuralSpec),
}

impl ModelSpec {
    pub fn to_json_value(&self) -> Value {
        match self {
            Self::Linear(spec) => spec.to_json_value(),
            Self::Lgbm(spec) => spec.to_json_value(),
            Self::OnlineExpert(spec) => spec.to_json_value(),
            Self::Neural(spec) => spec.to_json_value(),
        }
    }

    pub fn features(&self) -> Option<&[String]> {
        match self {
            Self::Linear(spec) => spec.features.as_deref(),
            Self::Lgbm(spec) => spec.features.as_deref(),
            Self::OnlineExpert(spec) => spec.features.as_deref(),
            Self::Neural(spec) => spec.features.as_deref(),
        }
    }

    pub fn mask(&self) -> Option<&str> {
        match self {
            Self::Linear(spec) => spec.mask.as_deref(),
            Self::Lgbm(spec) => spec.mask.as_deref(),
            Self::OnlineExpert(spec) => spec.mask.as_deref(),
            Self::Neural(spec) => spec.mask.as_deref(),
        }
    }

    pub fn role(&self) -> ModelOutputRole {
        match self {
            Self::Linear(spec) => spec.role,
            Self::Lgbm(spec) => spec.role,
            Self::OnlineExpert(spec) => spec.role,
            Self::Neural(spec) => spec.role,
        }
    }
}

/// Signal blending weights: either positional sequence or name-keyed mapping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BlendWeights {
    Positional(Vec<f64>),
    Named(BTreeMap<String, f64>),
}

/// Declarative specification for `lab.strat.preview(...)` signal blending.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlendSpec {
    pub method: String,
    pub weights: Option<BlendWeights>,
    pub mask: Option<String>,
    pub missing_policy: String,
}

impl Default for BlendSpec {
    fn default() -> Self {
        Self {
            method: "rank_average".to_string(),
            weights: None,
            mask: None,
            missing_policy: "renormalize".to_string(),
        }
    }
}

impl BlendSpec {
    pub fn to_json_value(&self) -> Value {
        let w_val = match &self.weights {
            None => Value::Null,
            Some(BlendWeights::Positional(v)) => json!(v),
            Some(BlendWeights::Named(m)) => json!(m),
        };
        json!({
            "method": self.method,
            "weights": w_val,
            "mask": self.mask,
            "missing_policy": self.missing_policy,
        })
    }
}

/// Pure-Rust DTO mirror of `UniverseSpec` (used by `PipelineSpec` serialization).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniverseSpecDto {
    pub name: String,
    pub expr: String,
    pub parent: Option<String>,
    pub description: Option<String>,
}

impl UniverseSpecDto {
    pub fn to_json_value(&self) -> Value {
        json!({
            "name": self.name,
            "expr": self.expr,
            "parent": self.parent,
            "description": self.description,
        })
    }
}

/// Deterministically hash an external pre-computed `Factor` tensor (`AF-126`) into a
/// 64-char lowercase SHA-256 hex digest covering canonical dates, symbols, and NaN-normalized values.
pub fn hash_external_factor_tensor(dates: &[String], symbols: &[String], values: &[f64]) -> String {
    let mut h = Sha256Hasher::new();
    h.update(b"alfars.external-factor-tensor.v1\0");
    h.update((dates.len() as u64).to_le_bytes());
    for d in dates {
        h.update((d.len() as u64).to_le_bytes());
        h.update(d.as_bytes());
    }
    h.update((symbols.len() as u64).to_le_bytes());
    for s in symbols {
        h.update((s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    h.update((values.len() as u64).to_le_bytes());
    for &v in values {
        let bits = if v.is_nan() {
            f64::NAN.to_bits()
        } else if v == 0.0 {
            0.0_f64.to_bits()
        } else {
            v.to_bits()
        };
        h.update(bits.to_le_bytes());
    }
    h.finalize_hex()
}

/// Pure-Rust declarative multi-stage research pipeline specification.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PipelineSpec {
    pub name: Option<String>,
    pub mask: Option<String>,
    pub universes: Vec<UniverseSpecDto>,
    pub factors: Vec<(String, String)>,
    /// AF-126: Cryptographic SHA-256 digests for any external pre-computed `Factor` inputs.
    pub external_factor_hashes: BTreeMap<String, String>,
    /// Slot 1 (`ModelOutputRole::Feature`): strictly causal learned features registered ahead of `models`.
    pub learned_features: Option<Vec<(String, ModelSpec)>>,
    pub models: Option<Vec<(String, ModelSpec)>>,
    pub blend: Option<BlendSpec>,
    pub optimizer_json: Option<Value>,
    /// Slot 3 (`ModelOutputRole::DirectWeights`): optional risk/tradability guardrail overriding defaults.
    pub direct_weights_guardrail: Option<DirectWeightsGuardrail>,
    pub execution: Option<ExecutionSpec>,
}

impl PipelineSpec {
    /// Returns `true` if this pipeline references one or more external pre-computed `Factor` tensors
    /// (which cannot be serialized into standalone portable JSON, `AF-126`).
    pub fn has_external_factors(&self) -> bool {
        !self.external_factor_hashes.is_empty()
    }

    /// Serialize to canonical schema v2 JSON `Value`.
    pub fn to_json_value(&self) -> Value {
        let mut factors_map = Map::new();
        for (k, v) in &self.factors {
            factors_map.insert(k.clone(), Value::String(v.clone()));
        }

        let models_val = match &self.models {
            None => Value::Null,
            Some(ms) => {
                let mut m = Map::new();
                for (k, v) in ms {
                    m.insert(k.clone(), v.to_json_value());
                }
                Value::Object(m)
            }
        };

        let universes_val: Vec<Value> = self
            .universes
            .iter()
            .map(UniverseSpecDto::to_json_value)
            .collect();

        let blend_val = self
            .blend
            .as_ref()
            .map_or(Value::Null, BlendSpec::to_json_value);

        let opt_val = self.optimizer_json.clone().unwrap_or(Value::Null);

        let exec_val = self
            .execution
            .as_ref()
            .and_then(|e| serde_json::to_value(e).ok())
            .unwrap_or(Value::Null);

        let mut root = Map::new();
        root.insert("schema_version".into(), json!(2));
        root.insert("name".into(), json!(self.name));
        root.insert("mask".into(), json!(self.mask));
        root.insert("universes".into(), Value::Array(universes_val));
        root.insert("factors".into(), Value::Object(factors_map));
        if !self.external_factor_hashes.is_empty() {
            root.insert(
                "external_factor_hashes".into(),
                json!(self.external_factor_hashes),
            );
        }
        if let Some(ref lf) = self.learned_features {
            let mut m = Map::new();
            for (k, v) in lf {
                m.insert(k.clone(), v.to_json_value());
            }
            root.insert("learned_features".into(), Value::Object(m));
        }
        root.insert("models".into(), models_val);
        root.insert("blend".into(), blend_val);
        root.insert("optimizer".into(), opt_val);
        if let Some(ref guard) = self.direct_weights_guardrail {
            root.insert("direct_weights_guardrail".into(), json!(guard));
        }
        root.insert("execution".into(), exec_val);
        Value::Object(root)
    }

    pub fn to_canonical_json(&self, indent: Option<usize>) -> String {
        canonical_json_string(&self.to_json_value(), indent)
    }

    pub fn fingerprint(&self) -> String {
        canonical_sha256_prefix16(&self.to_json_value())
    }
}

// ---------------------------------------------------------------------------
// Aligned Matrix & Universe Comparison (PIT Truncation Invariance)
// ---------------------------------------------------------------------------

/// Result of comparing two `(date, symbol)` aligned 2D matrices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlignedMatrixCompareResult {
    pub max_abs_diff: f64,
    pub n_dates: usize,
    pub n_symbols: usize,
}

/// Compare the `(date, symbol)` intersection of `full` and `trunc` matrices on
/// `[start_iso, trunc_iso]`; fail closed (`f64::INFINITY`) on NaN-pattern mismatch
/// or empty intersection.
///
/// When `check_future_zero` is `true`, also verifies that any symbol present only
/// in `full` (i.e. listed after `trunc_iso`) carries `0.0` (or `NaN`) on all
/// common dates `<= trunc_iso`.
///
/// Matches `alfars/pipeline.py::_compare_aligned_matrices` bit-for-bit.
#[allow(
    clippy::too_many_arguments,
    reason = "declarative pipeline specification constructor binds universe, factors, model, blend, optimizer, and execution specs"
)]
pub fn compare_aligned_matrices(
    full_dates: &[String],
    full_syms: &[String],
    full_vals: &[f64],
    trunc_dates: &[String],
    trunc_syms: &[String],
    trunc_vals: &[f64],
    start_iso: Option<&str>,
    trunc_iso: &str,
    check_future_zero: bool,
) -> AlignedMatrixCompareResult {
    let f_ncols = full_syms.len();
    let t_ncols = trunc_syms.len();
    if full_vals.len() != full_dates.len() * f_ncols
        || trunc_vals.len() != trunc_dates.len() * t_ncols
    {
        return AlignedMatrixCompareResult {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
        };
    }

    let mut f_d_idx: HashMap<&str, usize> = HashMap::with_capacity(full_dates.len());
    for (i, d) in full_dates.iter().enumerate() {
        f_d_idx.insert(d.as_str(), i);
    }
    let mut t_d_idx: HashMap<&str, usize> = HashMap::with_capacity(trunc_dates.len());
    for (i, d) in trunc_dates.iter().enumerate() {
        t_d_idx.insert(d.as_str(), i);
    }
    let mut f_s_idx: HashMap<&str, usize> = HashMap::with_capacity(full_syms.len());
    for (j, s) in full_syms.iter().enumerate() {
        f_s_idx.insert(s.as_str(), j);
    }
    let mut t_s_idx: HashMap<&str, usize> = HashMap::with_capacity(trunc_syms.len());
    for (j, s) in trunc_syms.iter().enumerate() {
        t_s_idx.insert(s.as_str(), j);
    }

    let mut common_dates: Vec<&str> = f_d_idx
        .keys()
        .copied()
        .filter(|&d| {
            t_d_idx.contains_key(d) && d <= trunc_iso && start_iso.is_none_or(|start| d >= start)
        })
        .collect();
    common_dates.sort_unstable();

    let mut common_syms: Vec<&str> = f_s_idx
        .keys()
        .copied()
        .filter(|&s| t_s_idx.contains_key(s))
        .collect();
    common_syms.sort_unstable();

    let n_dates = common_dates.len();
    let n_symbols = common_syms.len();
    if n_dates == 0 || n_symbols == 0 {
        return AlignedMatrixCompareResult {
            max_abs_diff: f64::INFINITY,
            n_dates,
            n_symbols,
        };
    }

    let f_r: Vec<usize> = common_dates.iter().map(|d| f_d_idx[d]).collect();
    let t_r: Vec<usize> = common_dates.iter().map(|d| t_d_idx[d]).collect();
    let f_c: Vec<usize> = common_syms.iter().map(|s| f_s_idx[s]).collect();
    let t_c: Vec<usize> = common_syms.iter().map(|s| t_s_idx[s]).collect();

    let mut max_diff = 0.0_f64;
    let mut saw_nan_diff = false;
    for (&rf, &rt) in f_r.iter().zip(t_r.iter()) {
        let f_row_off = rf * f_ncols;
        let t_row_off = rt * t_ncols;
        for (&cf, &ct) in f_c.iter().zip(t_c.iter()) {
            let a = full_vals[f_row_off + cf];
            let b = trunc_vals[t_row_off + ct];
            let a_nan = a.is_nan();
            let b_nan = b.is_nan();
            if a_nan != b_nan {
                return AlignedMatrixCompareResult {
                    max_abs_diff: f64::INFINITY,
                    n_dates,
                    n_symbols,
                };
            }
            if !a_nan {
                let d = (a - b).abs();
                if d.is_nan() {
                    saw_nan_diff = true;
                } else if d > max_diff {
                    max_diff = d;
                }
            }
        }
    }
    if saw_nan_diff {
        max_diff = f64::NAN;
    }

    if check_future_zero {
        let extra_c: Vec<usize> = full_syms
            .iter()
            .filter(|s| !t_s_idx.contains_key(s.as_str()))
            .map(|s| f_s_idx[s.as_str()])
            .collect();
        if !extra_c.is_empty() {
            let mut extra_max = 0.0_f64;
            let mut found_non_nan = false;
            for &rf in &f_r {
                let f_row_off = rf * f_ncols;
                for &cf in &extra_c {
                    let v = full_vals[f_row_off + cf];
                    if !v.is_nan() {
                        found_non_nan = true;
                        let av = v.abs();
                        if av > extra_max {
                            extra_max = av;
                        }
                    }
                }
            }
            if found_non_nan && !max_diff.is_nan() && extra_max > max_diff {
                max_diff = extra_max;
            }
        }
    }

    AlignedMatrixCompareResult {
        max_abs_diff: max_diff,
        n_dates,
        n_symbols,
    }
}

/// Count exact PIT universe membership cell mismatches across `[start_iso, trunc_iso]`.
///
/// Matches `alfars/pipeline.py::_count_universe_mismatches` bit-for-bit.
#[allow(
    clippy::too_many_arguments,
    reason = "declarative pipeline specification constructor binds universe, factors, model, blend, optimizer, and execution specs"
)]
pub fn count_universe_mismatches(
    full_dates: &[String],
    full_codes: &[String],
    full_vals: &[f64],
    trunc_dates: &[String],
    trunc_codes: &[String],
    trunc_vals: &[f64],
    start_iso: &str,
    trunc_iso: &str,
) -> usize {
    let f_ncols = full_codes.len();
    let t_ncols = trunc_codes.len();

    let mut f_d: HashMap<&str, usize> = HashMap::with_capacity(full_dates.len());
    for (i, d) in full_dates.iter().enumerate() {
        f_d.insert(d.as_str(), i);
    }
    let mut t_d: HashMap<&str, usize> = HashMap::with_capacity(trunc_dates.len());
    for (i, d) in trunc_dates.iter().enumerate() {
        t_d.insert(d.as_str(), i);
    }
    let mut f_c: HashMap<&str, usize> = HashMap::with_capacity(full_codes.len());
    for (j, c) in full_codes.iter().enumerate() {
        f_c.insert(c.as_str(), j);
    }
    let mut t_c: HashMap<&str, usize> = HashMap::with_capacity(trunc_codes.len());
    for (j, c) in trunc_codes.iter().enumerate() {
        t_c.insert(c.as_str(), j);
    }

    let mut all_dates_set: BTreeSet<&str> = BTreeSet::new();
    for &d in f_d.keys().chain(t_d.keys()) {
        if d >= start_iso && d <= trunc_iso {
            all_dates_set.insert(d);
        }
    }

    let mut both_dates: Vec<&str> = Vec::with_capacity(all_dates_set.len());
    for &d in &all_dates_set {
        if f_d.contains_key(d) && t_d.contains_key(d) {
            both_dates.push(d);
        }
    }

    let mut mismatches: usize = 0;
    let missing_dates = all_dates_set.len() - both_dates.len();
    if missing_dates > 0 {
        mismatches += missing_dates * f_ncols.max(t_ncols).max(1);
    }
    if both_dates.is_empty() {
        return mismatches;
    }

    let f_r: Vec<usize> = both_dates.iter().map(|d| f_d[d]).collect();
    let t_r: Vec<usize> = both_dates.iter().map(|d| t_d[d]).collect();

    let mut common_syms: Vec<&str> = f_c
        .keys()
        .copied()
        .filter(|&s| t_c.contains_key(s))
        .collect();
    common_syms.sort_unstable();

    for (&rf, &rt) in f_r.iter().zip(t_r.iter()) {
        let f_off = rf * f_ncols;
        let t_off = rt * t_ncols;
        for &s in &common_syms {
            let fa = full_vals[f_off + f_c[s]];
            let ta = trunc_vals[t_off + t_c[s]];
            let fb = fa.is_finite() && fa != 0.0;
            let tb = ta.is_finite() && ta != 0.0;
            if fb != tb {
                mismatches += 1;
            }
        }
    }

    let only_f: Vec<usize> = f_c
        .iter()
        .filter(|(s, _)| !t_c.contains_key(*s))
        .map(|(_, &j)| j)
        .collect();
    if !only_f.is_empty() {
        for &rf in &f_r {
            let f_off = rf * f_ncols;
            for &cf in &only_f {
                let fa = full_vals[f_off + cf];
                if fa.is_finite() && fa != 0.0 {
                    mismatches += 1;
                }
            }
        }
    }

    let only_t: Vec<usize> = t_c
        .iter()
        .filter(|(s, _)| !f_c.contains_key(*s))
        .map(|(_, &j)| j)
        .collect();
    if !only_t.is_empty() {
        for &rt in &t_r {
            let t_off = rt * t_ncols;
            for &ct in &only_t {
                let ta = trunc_vals[t_off + ct];
                if ta.is_finite() && ta != 0.0 {
                    mismatches += 1;
                }
            }
        }
    }

    mismatches
}

// ---------------------------------------------------------------------------
// TruncationAuditReport
// ---------------------------------------------------------------------------

/// Per-date physical truncation audit row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TruncationAuditRow {
    pub trunc_date: String,
    pub n_dates: usize,
    pub n_symbols: usize,
    pub universe_mismatch_cells: usize,
    pub signal_max_abs_diff: f64,
    pub weight_max_abs_diff: Option<f64>,
    pub max_abs_diff: f64,
    pub passed: bool,
    pub elapsed_ms: f64,
}

/// Multi-date physical future-truncation zero-lookahead certification report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TruncationAuditReport {
    pub passed: bool,
    pub max_abs_diff: f64,
    pub tol: f64,
    pub per_date: Vec<TruncationAuditRow>,
    pub fingerprint: String,
    pub universe_mismatch_cells: usize,
    pub elapsed_ms: f64,
}

fn fmt_sci_3(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let s = format!("{v:.3e}");
    if let Some((mantissa, exp)) = s.split_once('e')
        && let Ok(e_num) = exp.parse::<i32>()
    {
        if e_num >= 0 {
            return format!("{mantissa}e+{e_num:02}");
        }
        return format!("{mantissa}e-{:02}", e_num.unsigned_abs());
    }
    s
}

impl TruncationAuditReport {
    /// Construct a certified `TruncationAuditReport` from evaluated per-date rows.
    pub fn from_rows(
        pipeline_fingerprint: &str,
        trunc_dates: &[String],
        tol: f64,
        per_date: Vec<TruncationAuditRow>,
        total_elapsed_ms: f64,
    ) -> Self {
        let mut overall_max = 0.0_f64;
        let mut total_universe_mismatches: usize = 0;
        let mut all_passed = true;
        for row in &per_date {
            total_universe_mismatches += row.universe_mismatch_cells;
            if !row.passed {
                all_passed = false;
            }
            if row.max_abs_diff > overall_max || row.max_abs_diff.is_nan() {
                overall_max = row.max_abs_diff;
            }
        }

        let max_diff_json = if overall_max.is_finite() {
            json!(overall_max)
        } else {
            Value::String("inf".to_string())
        };
        let fp_payload = json!({
            "pipeline": pipeline_fingerprint,
            "trunc_dates": trunc_dates,
            "tol": tol,
            "passed": all_passed,
            "universe_mismatch_cells": total_universe_mismatches,
            "max_abs_diff": max_diff_json,
        });
        let fingerprint = canonical_sha256_prefix16(&fp_payload);

        Self {
            passed: all_passed,
            max_abs_diff: overall_max,
            tol,
            per_date,
            fingerprint,
            universe_mismatch_cells: total_universe_mismatches,
            elapsed_ms: (total_elapsed_ms * 100.0).round() / 100.0,
        }
    }

    /// Build the 9-column Arrow `RecordBatch` backing `summary_table()`, `to_polars()`,
    /// and `to_pandas()`.
    pub fn summary_record_batch(&self) -> Result<RecordBatch, ArrowError> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("trunc_date", DataType::Utf8, false),
            Field::new("n_dates", DataType::Int64, false),
            Field::new("n_symbols", DataType::Int64, false),
            Field::new("universe_mismatch_cells", DataType::Int64, false),
            Field::new("signal_max_abs_diff", DataType::Float64, false),
            Field::new("weight_max_abs_diff", DataType::Float64, true),
            Field::new("max_abs_diff", DataType::Float64, false),
            Field::new("passed", DataType::Boolean, false),
            Field::new("elapsed_ms", DataType::Float64, false),
        ]));

        let trunc_dates: Vec<&str> = self
            .per_date
            .iter()
            .map(|r| r.trunc_date.as_str())
            .collect();
        let n_dates: Vec<i64> = self.per_date.iter().map(|r| r.n_dates as i64).collect();
        let n_symbols: Vec<i64> = self.per_date.iter().map(|r| r.n_symbols as i64).collect();
        let univ_mm: Vec<i64> = self
            .per_date
            .iter()
            .map(|r| r.universe_mismatch_cells as i64)
            .collect();
        let sig_diff: Vec<f64> = self
            .per_date
            .iter()
            .map(|r| r.signal_max_abs_diff)
            .collect();
        let w_diff: Vec<Option<f64>> = self
            .per_date
            .iter()
            .map(|r| r.weight_max_abs_diff)
            .collect();
        let max_diff: Vec<f64> = self.per_date.iter().map(|r| r.max_abs_diff).collect();
        let passed: Vec<bool> = self.per_date.iter().map(|r| r.passed).collect();
        let elapsed_ms: Vec<f64> = self.per_date.iter().map(|r| r.elapsed_ms).collect();

        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(trunc_dates)),
            Arc::new(Int64Array::from(n_dates)),
            Arc::new(Int64Array::from(n_symbols)),
            Arc::new(Int64Array::from(univ_mm)),
            Arc::new(Float64Array::from(sig_diff)),
            Arc::new(Float64Array::from(w_diff)),
            Arc::new(Float64Array::from(max_diff)),
            Arc::new(BooleanArray::from(passed)),
            Arc::new(Float64Array::from(elapsed_ms)),
        ];
        RecordBatch::try_new(schema, cols)
    }

    /// Render Jupyter-ready HTML summary table (zero Python HTML formatting).
    pub fn render_html(&self) -> String {
        let (badge_bg, badge_txt) = if self.passed {
            ("#16a34a", "PASSED")
        } else {
            ("#dc2626", "FAILED")
        };
        let cols = [
            "trunc_date",
            "n_dates",
            "n_symbols",
            "signal_max_abs_diff",
            "weight_max_abs_diff",
            "passed",
            "elapsed_ms",
        ];
        let mut th = String::new();
        for c in cols {
            th.push_str(&format!(
                "<th style='padding:5px 10px;border-bottom:2px solid #cbd5e1;background:#f8fafc;'>{}</th>",
                html_escape(c)
            ));
        }
        let mut rows_html = String::new();
        for r in &self.per_date {
            rows_html.push_str("<tr>");
            let cells = [
                html_escape(&r.trunc_date),
                r.n_dates.to_string(),
                r.n_symbols.to_string(),
                fmt_sci_3(r.signal_max_abs_diff),
                r.weight_max_abs_diff
                    .map_or_else(|| "—".to_string(), fmt_sci_3),
                if r.passed {
                    "True".to_string()
                } else {
                    "False".to_string()
                },
                format!("{:.1}", r.elapsed_ms),
            ];
            for cell in cells {
                rows_html.push_str(&format!(
                    "<td style='padding:5px 10px;border-bottom:1px solid #e2e8f0;'>{cell}</td>"
                ));
            }
            rows_html.push_str("</tr>");
        }
        format!(
            "<div style='font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;font-size:12.5px;'>\
             <div style='margin-bottom:6px;'><span style='background:{badge_bg};color:#fff;padding:2px 8px;border-radius:4px;font-weight:700;'>{badge_txt}</span> \
             <b>TruncationAuditReport</b> · max_abs_diff={} · tol={} · fp={}</div>\
             <table style='border-collapse:collapse;border:1px solid #cbd5e1;'><thead><tr>{th}</tr></thead>\
             <tbody>{rows_html}</tbody></table></div>",
            fmt_sci_3(self.max_abs_diff),
            fmt_sci_3(self.tol),
            html_escape(&self.fingerprint),
        )
    }

    pub fn repr_string(&self) -> String {
        format!(
            "TruncationAuditReport(passed={}, max_abs_diff={}, tol={}, dates={}, fp={:?})",
            if self.passed { "True" } else { "False" },
            fmt_sci_3(self.max_abs_diff),
            fmt_sci_3(self.tol),
            self.per_date.len(),
            self.fingerprint,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_spec_canonical_json_and_fingerprint_are_order_independent() {
        let make_spec = |factors: Vec<(String, String)>| PipelineSpec {
            name: Some("demo".into()),
            mask: Some("u_mask".into()),
            universes: vec![UniverseSpecDto {
                name: "u_mask".into(),
                expr: "gt(close, 0)".into(),
                parent: None,
                description: None,
            }],
            factors,
            external_factor_hashes: BTreeMap::new(),
            learned_features: None,
            models: Some(vec![
                (
                    "ridge".into(),
                    ModelSpec::Linear(LinearSpec {
                        model: "ridge_cv".into(),
                        cadence_days: 15,
                        post_zscore: true,
                        ..LinearSpec::default()
                    }),
                ),
                (
                    "lgbm".into(),
                    ModelSpec::Lgbm(LgbmSpec {
                        n_estimators: 32,
                        ..LgbmSpec::default()
                    }),
                ),
            ]),
            blend: Some(BlendSpec {
                method: "zscore_average".into(),
                weights: Some(BlendWeights::Named(BTreeMap::from([
                    ("ridge".to_string(), 0.6),
                    ("lgbm".to_string(), 0.4),
                ]))),
                mask: None,
                missing_policy: "renormalize".into(),
            }),
            optimizer_json: None,
            direct_weights_guardrail: None,
            execution: Some(ExecutionSpec::default()),
        };

        let p1 = make_spec(vec![
            ("f1".into(), "neg(close)".into()),
            ("f2".into(), "ts_mean(close, 5)".into()),
        ]);
        let p2 = make_spec(vec![
            ("f2".into(), "ts_mean(close, 5)".into()),
            ("f1".into(), "neg(close)".into()),
        ]);

        assert_eq!(p1.to_canonical_json(Some(2)), p2.to_canonical_json(Some(2)));
        assert_eq!(p1.fingerprint(), p2.fingerprint());
        assert_eq!(p1.fingerprint().len(), 16);
        assert!(!p1.has_external_factors());

        // AF-126: external factor hashes mutate fingerprint deterministically
        let mut p_ext1 = p1.clone();
        p_ext1.external_factor_hashes.insert(
            "ext_a".into(),
            hash_external_factor_tensor(&["2024-01-02".into()], &["A".into()], &[1.0]),
        );
        let mut p_ext2 = p1.clone();
        p_ext2.external_factor_hashes.insert(
            "ext_a".into(),
            hash_external_factor_tensor(&["2024-01-02".into()], &["A".into()], &[2.0]),
        );
        assert!(p_ext1.has_external_factors());
        assert_ne!(p_ext1.fingerprint(), p1.fingerprint());
        assert_ne!(p_ext1.fingerprint(), p_ext2.fingerprint());

        // AF-132: OnlineExpertPipelineSpec canonical serialization & fingerprint
        let mut p_online = p1.clone();
        p_online.models = Some(vec![(
            "oe".into(),
            ModelSpec::OnlineExpert(OnlineExpertPipelineSpec {
                method: "discounted_mwu".into(),
                eta: 3.0,
                discount: 0.9,
                ..OnlineExpertPipelineSpec::default()
            }),
        )]);
        assert_ne!(p_online.fingerprint(), p1.fingerprint());
        let oe_json = p_online.to_canonical_json(None);
        assert!(oe_json.contains("\"kind\": \"online_expert\""));
    }

    #[test]
    fn compare_aligned_matrices_exact_nan_mismatch_and_future_zero() {
        let f_dates = vec![
            "2024-01-02".into(),
            "2024-01-03".into(),
            "2024-01-04".into(),
        ];
        let f_syms = vec!["A".into(), "B".into(), "FUTURE".into()];
        let f_vals = vec![
            1.0,
            f64::NAN,
            0.0, // 2024-01-02
            2.0,
            3.0,
            0.0, // 2024-01-03
            4.0,
            5.0,
            0.25, // 2024-01-04 (beyond trunc)
        ];

        let t_dates = vec!["2024-01-02".into(), "2024-01-03".into()];
        let t_syms = vec!["A".into(), "B".into()];
        let t_vals = vec![1.0, f64::NAN, 2.0, 3.0];

        // Exact match with check_future_zero=true (FUTURE is 0.0 on <= 2024-01-03)
        let res = compare_aligned_matrices(
            &f_dates,
            &f_syms,
            &f_vals,
            &t_dates,
            &t_syms,
            &t_vals,
            Some("2024-01-02"),
            "2024-01-03",
            true,
        );
        assert_eq!(res.max_abs_diff, 0.0);
        assert_eq!(res.n_dates, 2);
        assert_eq!(res.n_symbols, 2);

        // Non-zero future weight on <= trunc_iso is caught when check_future_zero=true
        let mut leaked = f_vals.clone();
        leaked[2] = 0.05; // FUTURE weight on 2024-01-02
        let res_leak = compare_aligned_matrices(
            &f_dates,
            &f_syms,
            &leaked,
            &t_dates,
            &t_syms,
            &t_vals,
            None,
            "2024-01-03",
            true,
        );
        assert!((res_leak.max_abs_diff - 0.05).abs() < 1e-12);

        // NaN mismatch fails closed with +inf
        let t_nan_mismatch = vec![1.0, 0.0, 2.0, 3.0];
        let res_nan = compare_aligned_matrices(
            &f_dates,
            &f_syms,
            &f_vals,
            &t_dates,
            &t_syms,
            &t_nan_mismatch,
            None,
            "2024-01-03",
            false,
        );
        assert!(res_nan.max_abs_diff.is_infinite());

        // Empty intersection fails closed with +inf
        let res_empty = compare_aligned_matrices(
            &f_dates,
            &f_syms,
            &f_vals,
            &t_dates,
            &t_syms,
            &t_vals,
            Some("2025-01-01"),
            "2025-01-05",
            false,
        );
        assert!(res_empty.max_abs_diff.is_infinite());
        assert_eq!(res_empty.n_dates, 0);
    }

    #[test]
    fn count_universe_mismatches_detects_cell_and_future_symbol_diffs() {
        let f_dates = vec!["2024-01-02".into(), "2024-01-03".into()];
        let f_codes = vec!["A".into(), "B".into(), "C".into()];
        let f_vals = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];

        let t_dates = vec!["2024-01-02".into(), "2024-01-03".into()];
        let t_codes = vec!["A".into(), "B".into()];
        let t_vals = vec![1.0, 0.0, 1.0, 1.0];

        // On 2024-01-02: exact match (C is 0.0)
        assert_eq!(
            count_universe_mismatches(
                &f_dates,
                &f_codes,
                &f_vals,
                &t_dates,
                &t_codes,
                &t_vals,
                "2024-01-02",
                "2024-01-02",
            ),
            0
        );
        // Through 2024-01-03: C=1.0 only in full -> 1 mismatch cell
        assert_eq!(
            count_universe_mismatches(
                &f_dates,
                &f_codes,
                &f_vals,
                &t_dates,
                &t_codes,
                &t_vals,
                "2024-01-02",
                "2024-01-03",
            ),
            1
        );
    }

    #[test]
    fn truncation_audit_report_summary_batch_and_html() {
        let rows = vec![
            TruncationAuditRow {
                trunc_date: "2024-03-01".into(),
                n_dates: 20,
                n_symbols: 13,
                universe_mismatch_cells: 0,
                signal_max_abs_diff: 0.0,
                weight_max_abs_diff: Some(0.0),
                max_abs_diff: 0.0,
                passed: true,
                elapsed_ms: 12.34,
            },
            TruncationAuditRow {
                trunc_date: "2024-04-01".into(),
                n_dates: 40,
                n_symbols: 15,
                universe_mismatch_cells: 0,
                signal_max_abs_diff: 0.0,
                weight_max_abs_diff: None,
                max_abs_diff: 0.0,
                passed: true,
                elapsed_ms: 15.66,
            },
        ];
        let report = TruncationAuditReport::from_rows(
            "deadbeef01234567",
            &["2024-03-01".into(), "2024-04-01".into()],
            0.0,
            rows,
            28.0,
        );
        assert!(report.passed);
        assert_eq!(report.max_abs_diff, 0.0);
        assert_eq!(report.universe_mismatch_cells, 0);
        assert_eq!(report.fingerprint.len(), 16);
        assert_eq!(report.elapsed_ms, 28.0);

        let batch = report.summary_record_batch().unwrap();
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.num_columns(), 9);

        let html = report.render_html();
        assert!(html.contains("PASSED"));
        assert!(html.contains("2024-03-01"));
        assert!(html.contains("—")); // None weight_max_abs_diff on row 2
        assert!(report.repr_string().contains("passed=True"));
    }
}
