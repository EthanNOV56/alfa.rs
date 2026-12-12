//! Operator contracts and registry (expr-surface §1.1 / appendix A; L2-P1).
use std::collections::{HashMap, HashSet};

use crate::ast::{Expr, ValueType};
use crate::error::{FactorError, sha256_hex};

// ---------------------------------------------------------------------------
// IDs
// ---------------------------------------------------------------------------

/// Operator identity. Machine representation = canonical name (cr-l2-005 §0):
/// the registry guarantees canonical-name uniqueness, so `Expr::operators()`
/// can build ids directly from canonical names without a registry lookup.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OperatorId(pub String);

impl OperatorId {
    pub fn from_name(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    #[cfg(test)]
    pub fn from_name_for_tests(name: &str) -> Self {
        Self(name.to_string())
    }
}

impl Expr {
    pub fn operators(&self) -> Vec<OperatorId> {
        self.operator_names()
            .into_iter()
            .map(OperatorId::from_name)
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Contract shapes (expr-surface appendix A §2.1, cr-l2-006)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct ArgSpec {
    pub name: String,
    pub dtype: ValueType,
    pub is_parameter: bool,
    /// Trailing optional parameter (cr-l2-006): optional args must form a
    /// trailing contiguous segment; `Call` arity ∈ [required, schema.len()].
    pub optional: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OutputSpec {
    pub dtype: ValueType,
    pub value_domain: ValueDomain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueDomain {
    Numeric,
    Boolean,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperatorVersion(pub u32);

impl OperatorVersion {
    #[cfg(test)]
    pub fn for_tests(v: u32) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OperatorDep {
    pub kind: OperatorDepKind,
    pub reference: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum OperatorDepKind {
    Field(alfars_core::ids::FieldName),
    Operator(OperatorId),
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoundarySemantics {
    pub window_fill: WindowFill,
    pub empty_input: EmptyInput,
    pub all_missing: AllMissing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFill {
    NaN,
    Partial { min_periods: usize },
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmptyInput {
    NaN,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllMissing {
    NaN,
    Reject,
    Zero,
    One,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DomainSemantics {
    pub zero_division: ZeroDivision,
    pub negative_value: NegativeValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroDivision {
    NaN,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NegativeValue {
    Allow,
    SignSensitive,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RankSemantics {
    pub tie_rule: TieRule,
    pub rank_stability: RankStability,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TieRule {
    Average,
    Competition,
    StableBreak,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankStability {
    Stable,
    Unstable,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OperatorContract {
    pub id: OperatorId,
    pub aliases: Vec<String>,
    pub input_schema: Vec<ArgSpec>,
    pub output_schema: OutputSpec,
    pub version: OperatorVersion,
    pub dependencies: Vec<OperatorDep>,
    pub boundary: BoundarySemantics,
    pub domain: DomainSemantics,
    pub rank_semantics: RankSemantics,
}

// ---------------------------------------------------------------------------
// Construction descriptors (CR-100 / expr I-49)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstructionArgRole {
    Value,
    Parameter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorSyntax {
    Binary,
    Unary,
    Call,
    VectorReduce,
    VectorIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstructionDomain {
    Any,
    NormalizedFiniteF64,
    PositiveWindowLiteral,
    NonnegativeFiniteParameter,
    ClosedUnitInterval,
    PositiveUnitInterval,
    NonEmptyIdentifier,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OperatorCapability {
    Executable,
    DeclaredOnly { detail: &'static str },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstructionArg {
    name: String,
    dtype: ValueType,
    role: ConstructionArgRole,
    optional: bool,
    domain: ConstructionDomain,
}

impl ConstructionArg {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn dtype(&self) -> ValueType {
        self.dtype
    }

    pub fn role(&self) -> ConstructionArgRole {
        self.role
    }

    pub fn optional(&self) -> bool {
        self.optional
    }

    pub fn domain(&self) -> ConstructionDomain {
        self.domain
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OperatorDescriptor {
    contract: OperatorContract,
    syntax: OperatorSyntax,
    arguments: Vec<ConstructionArg>,
    output: OutputSpec,
    capability: OperatorCapability,
    construction_schema_version: u16,
    construction_fingerprint: String,
}

impl OperatorDescriptor {
    pub fn contract(&self) -> &OperatorContract {
        &self.contract
    }

    pub fn syntax(&self) -> OperatorSyntax {
        self.syntax
    }

    pub fn arguments(&self) -> &[ConstructionArg] {
        &self.arguments
    }

    pub fn output(&self) -> &OutputSpec {
        &self.output
    }

    pub fn capability(&self) -> &OperatorCapability {
        &self.capability
    }

    pub fn construction_schema_version(&self) -> u16 {
        self.construction_schema_version
    }

    pub fn construction_fingerprint(&self) -> &str {
        &self.construction_fingerprint
    }
}

fn platform_syntax(name: &str) -> OperatorSyntax {
    match name {
        "add" | "sub" | "mul" | "div" | "pow" | "min" | "max" | "gt" | "ge" | "lt" | "le"
        | "eq" | "ne" | "and" | "or" => OperatorSyntax::Binary,
        "neg" | "abs" | "sign" | "log" | "log10" | "exp" | "sqrt" | "not" => OperatorSyntax::Unary,
        "vec_std" | "vec_mean" | "vec_sum" | "vec_min" | "vec_max" | "vec_count" => {
            OperatorSyntax::VectorReduce
        }
        "vec_index" => OperatorSyntax::VectorIndex,
        _ => OperatorSyntax::Call,
    }
}

fn construction_arguments(contract: &OperatorContract) -> Vec<ConstructionArg> {
    contract
        .input_schema
        .iter()
        .map(|argument| ConstructionArg {
            name: argument.name.clone(),
            dtype: argument.dtype,
            role: if argument.is_parameter {
                ConstructionArgRole::Parameter
            } else {
                ConstructionArgRole::Value
            },
            optional: argument.optional,
            domain: construction_domain(&contract.id.0, &argument.name, argument.is_parameter),
        })
        .collect()
}

fn construction_domain(operator: &str, argument: &str, is_parameter: bool) -> ConstructionDomain {
    if !is_parameter {
        return ConstructionDomain::Any;
    }
    match (operator, argument) {
        ("ts_quantile" | "cs_quantile", "q")
        | ("cs_winsorize_q", "lo" | "hi")
        | ("ts_ema_var", "alpha") => ConstructionDomain::ClosedUnitInterval,
        ("ts_ewm_mean", "alpha")
        | ("ts_decay_exp", "decay")
        | ("ts_hill" | "ts_gpd_gamma", "tail_frac")
        | ("ts_es", "alpha") => ConstructionDomain::PositiveUnitInterval,
        ("cs_winsor", "n")
        | ("cs_winsorize_mad" | "cs_winsorize_sigma", "k")
        | ("str_slice", "start" | "len")
        | ("ts_arma_resi", "p" | "q")
        | ("volume_clock_vpin", "bucket_size")
        | ("ekop_pin_mle", "symmetric_eps")
        | ("resample_calendar", "lag_periods")
        | (
            _,
            "ddof" | "clamp" | "bias" | "largest" | "add_intercept" | "log_cap" | "exclude_self"
            | "coef_idx" | "degree",
        ) => ConstructionDomain::NonnegativeFiniteParameter,
        ("sma", "m") | (_, "halflife") => ConstructionDomain::NormalizedFiniteF64,
        ("ts_mass_sum" | "ts_mass_selected", "numerator" | "denominator") => {
            ConstructionDomain::PositiveWindowLiteral
        }
        (_, "w" | "window" | "min_samples" | "min_obs" | "span" | "limit")
        | ("crowd_contrast" | "volume_clock_vpin", "n_buckets")
        | ("volume_clock_vpin", "window_buckets" | "min_buckets")
        | ("ekop_pin_mle", "max_iter")
        | (
            "vec_index" | "returns" | "ts_topk_mean" | "cs_qbucket" | "cs_topk_corr_mean"
            | "cs_topk_corr_csad" | "cs_top_k",
            "k",
        )
        | ("cs_rank_band", "lo" | "hi") => ConstructionDomain::PositiveWindowLiteral,
        _ => ConstructionDomain::Any,
    }
}

fn descriptor_fingerprint(
    contract: &OperatorContract,
    syntax: OperatorSyntax,
    arguments: &[ConstructionArg],
    capability: &OperatorCapability,
    construction_schema_version: u16,
) -> String {
    let mut encoded = String::from("alfars.operator-construction-v1\0");
    push_tag(&mut encoded, "id", &contract.id.0);
    push_tag(
        &mut encoded,
        "operator-version",
        &contract.version.0.to_string(),
    );
    push_tag(
        &mut encoded,
        "construction-version",
        &construction_schema_version.to_string(),
    );
    push_tag(&mut encoded, "syntax", syntax_tag(syntax));
    for alias in &contract.aliases {
        push_tag(&mut encoded, "alias", alias);
    }
    for argument in arguments {
        push_tag(&mut encoded, "arg-name", &argument.name);
        push_tag(&mut encoded, "arg-type", value_type_tag(argument.dtype));
        push_tag(&mut encoded, "arg-role", role_tag(argument.role));
        push_tag(
            &mut encoded,
            "arg-optional",
            if argument.optional { "1" } else { "0" },
        );
        push_tag(&mut encoded, "arg-domain", domain_tag(argument.domain));
    }
    push_tag(
        &mut encoded,
        "output-type",
        value_type_tag(contract.output_schema.dtype),
    );
    push_tag(
        &mut encoded,
        "output-domain",
        match contract.output_schema.value_domain {
            ValueDomain::Numeric => "numeric",
            ValueDomain::Boolean => "boolean",
        },
    );
    push_tag(
        &mut encoded,
        "capability",
        match capability {
            OperatorCapability::Executable => "executable",
            OperatorCapability::DeclaredOnly { detail } => detail,
        },
    );
    for dependency in &contract.dependencies {
        let value = match &dependency.kind {
            OperatorDepKind::Field(field) => format!("field:{}", field.0),
            OperatorDepKind::Operator(operator) => format!("operator:{}", operator.0),
        };
        push_tag(&mut encoded, "dependency", &value);
        push_tag(&mut encoded, "dependency-reference", &dependency.reference);
    }
    push_tag(
        &mut encoded,
        "window-fill",
        match contract.boundary.window_fill {
            WindowFill::NaN => "nan".to_string(),
            WindowFill::Partial { min_periods } => format!("partial:{min_periods}"),
            WindowFill::Reject => "reject".to_string(),
        }
        .as_str(),
    );
    push_tag(
        &mut encoded,
        "empty-input",
        match contract.boundary.empty_input {
            EmptyInput::NaN => "nan",
            EmptyInput::Reject => "reject",
        },
    );
    push_tag(
        &mut encoded,
        "all-missing",
        match contract.boundary.all_missing {
            AllMissing::NaN => "nan",
            AllMissing::Reject => "reject",
            AllMissing::Zero => "zero",
            AllMissing::One => "one",
        },
    );
    push_tag(
        &mut encoded,
        "zero-division",
        match contract.domain.zero_division {
            ZeroDivision::NaN => "nan",
            ZeroDivision::Reject => "reject",
        },
    );
    push_tag(
        &mut encoded,
        "negative-value",
        match contract.domain.negative_value {
            NegativeValue::Allow => "allow",
            NegativeValue::SignSensitive => "sign-sensitive",
        },
    );
    push_tag(
        &mut encoded,
        "tie-rule",
        match contract.rank_semantics.tie_rule {
            TieRule::Average => "average",
            TieRule::Competition => "competition",
            TieRule::StableBreak => "stable-break",
        },
    );
    push_tag(
        &mut encoded,
        "rank-stability",
        match contract.rank_semantics.rank_stability {
            RankStability::Stable => "stable",
            RankStability::Unstable => "unstable",
        },
    );
    sha256_hex(encoded.as_bytes())
}

fn push_tag(encoded: &mut String, tag: &str, value: &str) {
    encoded.push_str(tag);
    encoded.push('=');
    encoded.push_str(&value.len().to_string());
    encoded.push(':');
    encoded.push_str(value);
    encoded.push(';');
}

fn syntax_tag(value: OperatorSyntax) -> &'static str {
    match value {
        OperatorSyntax::Binary => "binary",
        OperatorSyntax::Unary => "unary",
        OperatorSyntax::Call => "call",
        OperatorSyntax::VectorReduce => "vector-reduce",
        OperatorSyntax::VectorIndex => "vector-index",
    }
}

fn value_type_tag(value: ValueType) -> &'static str {
    match value {
        ValueType::Scalar => "scalar",
        ValueType::Vector => "vector",
    }
}

fn role_tag(value: ConstructionArgRole) -> &'static str {
    match value {
        ConstructionArgRole::Value => "value",
        ConstructionArgRole::Parameter => "parameter",
    }
}

fn domain_tag(value: ConstructionDomain) -> &'static str {
    match value {
        ConstructionDomain::Any => "any",
        ConstructionDomain::NormalizedFiniteF64 => "normalized-finite-f64",
        ConstructionDomain::PositiveWindowLiteral => "positive-window-literal",
        ConstructionDomain::NonnegativeFiniteParameter => "nonnegative-finite-parameter",
        ConstructionDomain::ClosedUnitInterval => "closed-unit-interval",
        ConstructionDomain::PositiveUnitInterval => "positive-unit-interval",
        ConstructionDomain::NonEmptyIdentifier => "nonempty-identifier",
    }
}

impl OperatorContract {
    /// Number of required (non-optional) arguments.
    pub fn required_args(&self) -> usize {
        self.input_schema.iter().filter(|a| !a.optional).count()
    }

    /// Shape validation shared by `register` and `preflight` (cr-l2-006).
    pub fn shape_error(&self) -> Option<String> {
        if self.input_schema.is_empty() {
            return Some(format!("operator '{}' has empty input schema", self.id.0));
        }
        let mut seen_optional = false;
        for a in &self.input_schema {
            if a.optional {
                seen_optional = true;
            } else if seen_optional {
                return Some(format!(
                    "operator '{}': optional args must form a trailing contiguous segment",
                    self.id.0
                ));
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct OperatorRegistry {
    by_id: HashMap<String, OperatorContract>,
    descriptors: HashMap<String, OperatorDescriptor>,
    alias: HashMap<String, String>,
    order: Vec<String>,
}

impl OperatorRegistry {
    pub fn exact_snapshot_matches(&self, other: &Self) -> bool {
        self.order == other.order
            && self.by_id == other.by_id
            && self.descriptors == other.descriptors
            && self.alias == other.alias
    }

    fn registration_conflicts(&self, contract: &OperatorContract) -> Vec<String> {
        let id = &contract.id.0;
        let mut conflicts = Vec::new();
        if self.by_id.contains_key(id) {
            conflicts.push(format!("duplicate operator id '{id}'"));
        }
        if self.alias.contains_key(id) {
            conflicts.push(format!(
                "operator id '{id}' collides with an existing alias"
            ));
        }
        let mut incoming = HashSet::new();
        for alias in &contract.aliases {
            if !incoming.insert(alias.as_str()) {
                conflicts.push(format!("duplicate incoming alias '{alias}'"));
            } else if alias == id
                || self.by_id.contains_key(alias)
                || self.alias.contains_key(alias)
            {
                conflicts.push(format!(
                    "alias '{alias}' collides with an operator id or alias"
                ));
            }
        }
        conflicts
    }

    /// Empty registry (assembly entry for tests / incremental registration).
    #[cfg(test)]
    pub fn empty_for_tests() -> Self {
        Self::empty()
    }

    /// Empty registry (assembly entry for tests / incremental registration).
    pub(super) fn empty() -> Self {
        Self {
            by_id: HashMap::new(),
            descriptors: HashMap::new(),
            alias: HashMap::new(),
            order: Vec::new(),
        }
    }

    /// Platform factory set (expr-surface appendix A §3; seeded from the 1096
    /// factor corpus `_operators.md` ✅ family; aliases resolve via `resolve`).
    pub fn register(&mut self, contract: OperatorContract) -> Result<OperatorId, FactorError> {
        // Reject malformed/conflicting public input before allocating the
        // process-lifetime declared-only diagnostic below.  A failed
        // registration must be side-effect free, including heap ownership.
        if let Some(detail) = contract.shape_error() {
            return Err(FactorError::ContractViolation { detail });
        }
        if let Some(detail) = self.registration_conflicts(&contract).into_iter().next() {
            return Err(FactorError::ContractViolation { detail });
        }
        let detail = Box::leak(
            format!(
                "operator '{}' is declared-only: external custom operators have no platform executable-kernel token",
                contract.id.0
            )
            .into_boxed_str(),
        );
        self.register_descriptor(
            contract,
            OperatorSyntax::Call,
            OperatorCapability::DeclaredOnly { detail },
            1,
        )
    }

    pub(super) fn register_platform(
        &mut self,
        contract: OperatorContract,
    ) -> Result<OperatorId, FactorError> {
        let syntax = platform_syntax(&contract.id.0);
        let capability = match contract.id.0.as_str() {
            "cs_neighbor_agg" => OperatorCapability::DeclaredOnly {
                detail: "operator 'cs_neighbor_agg' is declared-only: DEBT-060 neighbor visibility/time ownership is not frozen",
            },
            "event_agg" => OperatorCapability::DeclaredOnly {
                detail: "operator 'event_agg' is declared-only: use DataSpec EventAggJoin for PIT event aggregations",
            },
            _ => OperatorCapability::Executable,
        };
        let construction_schema_version =
            if matches!(contract.id.0.as_str(), "cs_zscore" | "cs_cap_neu") {
                2
            } else {
                1
            };
        self.register_descriptor(contract, syntax, capability, construction_schema_version)
    }

    fn register_descriptor(
        &mut self,
        contract: OperatorContract,
        syntax: OperatorSyntax,
        capability: OperatorCapability,
        construction_schema_version: u16,
    ) -> Result<OperatorId, FactorError> {
        if let Some(msg) = contract.shape_error() {
            return Err(FactorError::ContractViolation { detail: msg });
        }
        let id = contract.id.0.clone();
        if let Some(detail) = self.registration_conflicts(&contract).into_iter().next() {
            return Err(FactorError::ContractViolation { detail });
        }
        for a in &contract.aliases {
            self.alias.insert(a.clone(), id.clone());
        }
        let arguments = construction_arguments(&contract);
        let construction_fingerprint = descriptor_fingerprint(
            &contract,
            syntax,
            &arguments,
            &capability,
            construction_schema_version,
        );
        let descriptor = OperatorDescriptor {
            output: contract.output_schema.clone(),
            contract: contract.clone(),
            syntax,
            arguments,
            capability,
            construction_schema_version,
            construction_fingerprint,
        };
        self.order.push(id.clone());
        self.by_id.insert(id.clone(), contract);
        self.descriptors.insert(id.clone(), descriptor);
        Ok(OperatorId::from_name(id))
    }

    pub fn get(&self, id: &OperatorId) -> Option<&OperatorContract> {
        self.by_id.get(&id.0)
    }

    pub fn resolve(&self, name: &str) -> Option<&OperatorContract> {
        self.by_id.get(name).or_else(|| {
            self.alias
                .get(name)
                .and_then(|canonical| self.by_id.get(canonical))
        })
    }

    pub fn descriptor(&self, name: &str) -> Option<&OperatorDescriptor> {
        let canonical = if self.descriptors.contains_key(name) {
            name
        } else {
            self.alias.get(name)?.as_str()
        };
        self.descriptors.get(canonical)
    }

    pub fn list(&self) -> Vec<OperatorId> {
        self.order
            .iter()
            .map(|s| OperatorId::from_name(s.clone()))
            .collect()
    }

    // ------------------------------------------------------------------
    // Platform catalog
    // ------------------------------------------------------------------

    #[allow(
        clippy::too_many_arguments,
        reason = "internal platform catalog builder matches OperatorContract field tuples"
    )]
    pub(super) fn add_platform_op(
        &mut self,
        name: &str,
        aliases: &[&str],
        args: &[(&str, ValueType, bool, bool)],
        out: ValueType,
        out_domain: ValueDomain,
        boundary: BoundarySemantics,
        domain: DomainSemantics,
        rank: RankSemantics,
    ) {
        let schema = args
            .iter()
            .map(|(n, d, p, o)| ArgSpec {
                name: n.to_string(),
                dtype: *d,
                is_parameter: *p,
                optional: *o,
            })
            .collect();
        let contract = OperatorContract {
            id: OperatorId::from_name(name),
            aliases: aliases.iter().map(|s| s.to_string()).collect(),
            input_schema: schema,
            output_schema: OutputSpec {
                dtype: out,
                value_domain: out_domain,
            },
            version: OperatorVersion(
                if matches!(
                    name,
                    "gt" | "ge"
                        | "lt"
                        | "le"
                        | "eq"
                        | "ne"
                        | "and"
                        | "or"
                        | "not"
                        | "ts_count"
                        | "ts_delta"
                        | "ts_delay"
                        | "vec_count"
                        | "cs_zscore"
                        | "cs_cap_neu"
                ) {
                    2
                } else {
                    1
                },
            ),
            dependencies: Vec::new(),
            boundary,
            domain,
            rank_semantics: rank,
        };
        let _ = self.register_platform(contract);
    }
}

pub(super) struct PlatformSemantics {
    pub(super) b_plain: BoundarySemantics,
    pub(super) b_window: BoundarySemantics,
    pub(super) b_count: BoundarySemantics,
    pub(super) b_zero: BoundarySemantics,
    pub(super) b_one: BoundarySemantics,
    pub(super) b_window2: BoundarySemantics,
    pub(super) d_general: DomainSemantics,
    pub(super) r_avg: RankSemantics,
}

pub(super) fn platform_semantics() -> PlatformSemantics {
    PlatformSemantics {
        b_plain: BoundarySemantics {
            window_fill: WindowFill::NaN,
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::NaN,
        },
        b_window: BoundarySemantics {
            window_fill: WindowFill::Partial { min_periods: 1 },
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::NaN,
        },
        b_count: BoundarySemantics {
            window_fill: WindowFill::Partial { min_periods: 0 },
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::Zero,
        },
        b_zero: BoundarySemantics {
            window_fill: WindowFill::NaN,
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::Zero,
        },
        b_one: BoundarySemantics {
            window_fill: WindowFill::NaN,
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::One,
        },
        b_window2: BoundarySemantics {
            window_fill: WindowFill::Partial { min_periods: 2 },
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::NaN,
        },
        d_general: DomainSemantics {
            zero_division: ZeroDivision::NaN,
            negative_value: NegativeValue::Allow,
        },
        r_avg: RankSemantics {
            tie_rule: TieRule::Average,
            rank_stability: RankStability::Stable,
        },
    }
}

pub(super) fn b_partial(min_periods: usize) -> BoundarySemantics {
    BoundarySemantics {
        window_fill: WindowFill::Partial { min_periods },
        empty_input: EmptyInput::NaN,
        all_missing: AllMissing::NaN,
    }
}
