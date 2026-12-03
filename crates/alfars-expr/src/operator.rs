//! Operator contracts and registry (expr-surface §1.1 / appendix A; L2-P1).
use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};

use super::ast::ValueType;
use super::error::FactorError;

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
    Field(alfars_data::FieldName),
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
    let digest = Sha256::digest(encoded.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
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
// Preflight
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct PreflightProbe {
    pub boundary: Vec<PreflightBoundary>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreflightBoundary {
    Empty,
    Single,
    AllMissing,
    Large(usize),
    VectorDim(usize),
    Neighbor,
    Event,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreflightReport {
    pub ok: bool,
    pub numerical: Vec<String>,
    pub resource: Vec<String>,
    pub contract: Vec<String>,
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
    fn empty() -> Self {
        Self {
            by_id: HashMap::new(),
            descriptors: HashMap::new(),
            alias: HashMap::new(),
            order: Vec::new(),
        }
    }

    /// Platform factory set (expr-surface appendix A §3; seeded from the 1096
    /// factor corpus `_operators.md` ✅ family; aliases resolve via `resolve`).
    pub fn platform() -> Self {
        let mut r = Self::empty();
        r.load_platform();
        r
    }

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

    fn register_platform(&mut self, contract: OperatorContract) -> Result<OperatorId, FactorError> {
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

    /// Preflight: contract + static resource checks in L2-P1; numerical
    /// trial-run is wired with operator kernels in L2-P2 (cr-l2-005 A-08).
    pub fn preflight(
        &self,
        contract: &OperatorContract,
        probe: &PreflightProbe,
    ) -> PreflightReport {
        let mut report = PreflightReport {
            ok: false,
            numerical: Vec::new(),
            resource: Vec::new(),
            contract: Vec::new(),
        };
        if let Some(msg) = contract.shape_error() {
            report.contract.push(msg);
        }
        report
            .contract
            .extend(self.registration_conflicts(contract));
        // Static resource checks on declared boundary inputs.
        for b in &probe.boundary {
            match *b {
                PreflightBoundary::Large(rows) if rows > 100_000_000 => {
                    report.resource.push(format!(
                        "large boundary input ({rows} rows) exceeds static memory bound"
                    ));
                }
                PreflightBoundary::VectorDim(dim) if dim > 4096 => {
                    report.resource.push(format!(
                        "vector dimension ({dim}) exceeds static bound 4096"
                    ));
                }
                _ => {}
            }
        }
        report.ok =
            report.contract.is_empty() && report.resource.is_empty() && report.numerical.is_empty();
        report
    }

    // ------------------------------------------------------------------
    // Platform catalog
    // ------------------------------------------------------------------

    fn load_platform(&mut self) {
        use ValueDomain::{Boolean, Numeric};
        use ValueType::{Scalar, Vector};

        let b_plain = BoundarySemantics {
            window_fill: WindowFill::NaN,
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::NaN,
        };
        let b_window = BoundarySemantics {
            window_fill: WindowFill::Partial { min_periods: 1 },
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::NaN,
        };
        let b_count = BoundarySemantics {
            window_fill: WindowFill::Partial { min_periods: 0 },
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::Zero,
        };
        let b_zero = BoundarySemantics {
            window_fill: WindowFill::NaN,
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::Zero,
        };
        let b_one = BoundarySemantics {
            window_fill: WindowFill::NaN,
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::One,
        };
        let b_window2 = BoundarySemantics {
            window_fill: WindowFill::Partial { min_periods: 2 },
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::NaN,
        };
        let d_general = DomainSemantics {
            zero_division: ZeroDivision::NaN,
            negative_value: NegativeValue::Allow,
        };
        let r_avg = RankSemantics {
            tie_rule: TieRule::Average,
            rank_stability: RankStability::Stable,
        };

        let add = |r: &mut Self,
                   name: &str,
                   aliases: &[&str],
                   args: &[(&str, ValueType, bool, bool)],
                   out: ValueType,
                   out_domain: ValueDomain,
                   boundary: BoundarySemantics,
                   domain: DomainSemantics,
                   rank: RankSemantics| {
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
            let _ = r.register_platform(contract);
        };
        let mut add = |name: &str,
                       aliases: &[&str],
                       args: &[(&str, ValueType, bool, bool)],
                       out: ValueType,
                       out_domain: ValueDomain,
                       boundary: BoundarySemantics,
                       domain: DomainSemantics,
                       rank: RankSemantics| {
            add(
                self, name, aliases, args, out, out_domain, boundary, domain, rank,
            )
        };

        // --- elementwise (appendix A §3.1) ---
        for (name, sym) in [
            ("add", "+"),
            ("sub", "-"),
            ("mul", "*"),
            ("div", "/"),
            ("pow", "^"),
            ("gt", ">"),
            ("ge", ">="),
            ("lt", "<"),
            ("le", "<="),
            ("eq", "=="),
            ("ne", "!="),
            ("and", "&"),
            ("or", "|"),
        ] {
            let out_domain =
                if matches!(name, "gt" | "ge" | "lt" | "le" | "eq" | "ne" | "and" | "or") {
                    Boolean
                } else {
                    Numeric
                };
            let boundary = match name {
                "gt" | "ge" | "lt" | "le" | "eq" => b_zero.clone(),
                "ne" | "and" | "or" => b_one.clone(),
                _ => b_plain.clone(),
            };
            add(
                name,
                &[sym],
                &[
                    ("left", Scalar, false, false),
                    ("right", Scalar, false, false),
                ],
                Scalar,
                out_domain,
                boundary,
                d_general.clone(),
                r_avg.clone(),
            );
        }
        for name in ["neg", "abs", "sign", "log", "log10", "exp", "sqrt"] {
            let aliases: &[&str] = match name {
                "abs" => &["ts_abs"],
                "log" => &["ts_log"],
                _ => &[],
            };
            add(
                name,
                aliases,
                &[("x", Scalar, false, false)],
                Scalar,
                Numeric,
                b_plain.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "power",
            &["pow1"],
            &[("x", Scalar, false, false), ("e", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "min",
            &["ts_less"],
            &[("a", Scalar, false, false), ("b", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "max",
            &["ts_greater"],
            &[("a", Scalar, false, false), ("b", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "not",
            &["~"],
            &[("x", Scalar, false, false)],
            Scalar,
            Boolean,
            b_zero.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "returns",
            &[],
            &[("x", Scalar, false, false), ("k", Scalar, true, true)],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "quesval",
            &[],
            &[
                ("thr", Scalar, false, false),
                ("c", Scalar, false, false),
                ("a", Scalar, false, false),
                ("b", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "quesval2",
            &[],
            &[
                ("x", Scalar, false, false),
                ("y", Scalar, false, false),
                ("a", Scalar, false, false),
                ("b", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );

        // --- timeseries (appendix A §3.2) ---
        for name in [
            "ts_mean",
            "ts_sum",
            "ts_count",
            "ts_std",
            "ts_max",
            "ts_min",
            "ts_rank",
            "ts_delta",
            "ts_delay",
            "ts_product",
            "ts_slope",
            "ts_rsquare",
            "ts_resi",
            "ts_decay_linear",
            "ts_wma",
        ] {
            let aliases: &[&str] = if name == "ts_delay" { &["delay"] } else { &[] };
            let boundary = if name == "ts_count" {
                b_count.clone()
            } else if matches!(name, "ts_delta" | "ts_delay") {
                b_plain.clone()
            } else if matches!(name, "ts_std" | "ts_slope" | "ts_rsquare" | "ts_resi") {
                b_window2.clone()
            } else {
                b_window.clone()
            };
            let supports_min_samples = matches!(
                name,
                "ts_mean"
                    | "ts_sum"
                    | "ts_std"
                    | "ts_max"
                    | "ts_min"
                    | "ts_rank"
                    | "ts_product"
                    | "ts_slope"
                    | "ts_decay_linear"
                    | "ts_wma"
            );
            let args: &[(&str, ValueType, bool, bool)] = if supports_min_samples {
                &[
                    ("x", Scalar, false, false),
                    ("w", Scalar, true, false),
                    ("min_samples", Scalar, true, true),
                ]
            } else {
                &[("x", Scalar, false, false), ("w", Scalar, true, false)]
            };
            add(
                name,
                aliases,
                args,
                Scalar,
                Numeric,
                boundary,
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "ts_argmax",
            &["highday"],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_argmin",
            &["lowday"],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_correlation",
            &["ts_corr"],
            &[
                ("x", Scalar, false, false),
                ("y", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_cov",
            &["ts_covariance"],
            &[
                ("x", Scalar, false, false),
                ("y", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_quantile",
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("q", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "sma",
            &["ts_sma"],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("m", Scalar, true, true),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_ema_var",
            &[],
            &[("x", Scalar, false, false), ("alpha", Scalar, true, false)],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cumsum",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );

        // --- cross-sectional (appendix A §3.3) ---
        add(
            "cs_rank",
            &["rank"],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_scale",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_zscore",
            &["zscore"],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_winsor",
            &["winsor"],
            &[("x", Scalar, false, false), ("n", Scalar, true, true)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_cap_neu",
            &["cap_neu"],
            &[("x", Scalar, false, false), ("cap", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["cs_mean", "cs_sum", "cs_max", "cs_min", "cs_median"] {
            add(
                name,
                &[],
                &[("x", Scalar, false, false)],
                Scalar,
                Numeric,
                b_plain.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "cs_quantile",
            &[],
            &[("x", Scalar, false, false), ("q", Scalar, true, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_neighbor_agg",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );

        // --- vector / event (appendix A §3.4) ---
        for (name, op) in [
            ("vec_std", super::ast::VecReduceOp::Std),
            ("vec_mean", super::ast::VecReduceOp::Mean),
            ("vec_sum", super::ast::VecReduceOp::Sum),
            ("vec_min", super::ast::VecReduceOp::Min),
            ("vec_max", super::ast::VecReduceOp::Max),
            ("vec_count", super::ast::VecReduceOp::Count),
        ] {
            let _ = op;
            let boundary = if name == "vec_count" {
                b_zero.clone()
            } else {
                b_plain.clone()
            };
            add(
                name,
                &[],
                &[("x", Vector, false, false)],
                Scalar,
                Numeric,
                boundary,
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "vec_index",
            &[],
            &[("x", Vector, false, false), ("k", Scalar, true, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "event_agg",
            &[],
            &[
                ("value", Scalar, false, false),
                ("window", Scalar, true, false),
                ("agg", Scalar, true, false),
                ("group", Scalar, true, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        // CR-104 appends the new contract after all 70 existing platform rows.
        add(
            "ts_mad",
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        // CR-105 preserves all 71 existing rows and their numerical contracts.
        add(
            "cs_rank_min_percentile",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            RankSemantics {
                tie_rule: TieRule::Competition,
                rank_stability: RankStability::Stable,
            },
        );
        add(
            "ts_ewm_mean",
            &[],
            &[("x", Scalar, false, false), ("alpha", Scalar, true, false)],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        // CR-107 appends paired coefficients after the unchanged old73 rows.
        for name in ["ts_ols_slope", "ts_ols_intercept"] {
            add(
                name,
                &[],
                &[
                    ("y", Scalar, false, false),
                    ("x", Scalar, false, false),
                    ("w", Scalar, true, false),
                ],
                Scalar,
                Numeric,
                b_window2.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        // CR-108 preserves the old75 and adds complete current-row OLS outputs.
        for name in [
            "cs_ols_slope",
            "cs_ols_intercept",
            "cs_ols_fitted",
            "cs_ols_residual",
        ] {
            add(
                name,
                &[],
                &[("y", Scalar, false, false), ("x", Scalar, false, false)],
                Scalar,
                Numeric,
                b_window2.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        // CR-109 adds exact mass selection after the unchanged old79 rows.
        for name in ["ts_mass_sum", "ts_mass_selected"] {
            let mut arguments = Vec::new();
            if name == "ts_mass_sum" {
                arguments.push(("x", Scalar, false, false));
            }
            arguments.extend([
                ("score", Scalar, false, false),
                ("mass", Scalar, false, false),
                ("w", Scalar, true, false),
                ("numerator", Scalar, true, false),
                ("denominator", Scalar, true, false),
            ]);
            add(
                name,
                &[],
                &arguments,
                Scalar,
                Numeric,
                b_plain.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        // CR-110 preserves the ordered old81 descriptors.
        add(
            "normal_cdf",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        // CR-112 appends fused arithmetic without changing the old82 rows.
        add(
            "fma",
            &[],
            &[
                ("a", Scalar, false, false),
                ("b", Scalar, false, false),
                ("c", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        // CR-202 appends 15 executable rows after the unchanged historical
        // prefix (L1 5, L2 3, L4 7). Argument order is descriptor identity.
        // Single-X `ts_regbeta` is a definition-layer desugar of the existing
        // `ts_ols_slope`; `ts_regresi_var` is not part of the executable
        // surface (its denominator remains an open ruling).
        let b_partial = |min_periods: usize| BoundarySemantics {
            window_fill: WindowFill::Partial { min_periods },
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::NaN,
        };
        // L1: exact rolling multivariate regression.
        add(
            "ts_regresi",
            &[],
            &[
                ("y", Scalar, false, false),
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(2),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_regresi2",
            &[],
            &[
                ("y", Scalar, false, false),
                ("x1", Scalar, false, false),
                ("x2", Scalar, false, false),
                ("w", Scalar, true, false),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_regresi3",
            &[],
            &[
                ("y", Scalar, false, false),
                ("x1", Scalar, false, false),
                ("x2", Scalar, false, false),
                ("x3", Scalar, false, false),
                ("w", Scalar, true, false),
            ],
            Scalar,
            Numeric,
            b_partial(4),
            d_general.clone(),
            r_avg.clone(),
        );
        // CR-202 review M5: single-X `ts_regbeta(y,x,w)` is a definition-layer
        // desugar to the existing `ts_ols_slope`, not a new kernel row. Only
        // the multi-X coefficient forms are registered here.
        for (name, arguments) in [
            (
                "ts_regbeta2",
                &[
                    ("y", Scalar, false, false),
                    ("x1", Scalar, false, false),
                    ("x2", Scalar, false, false),
                    ("w", Scalar, true, false),
                ][..],
            ),
            (
                "ts_regbeta3",
                &[
                    ("y", Scalar, false, false),
                    ("x1", Scalar, false, false),
                    ("x2", Scalar, false, false),
                    ("x3", Scalar, false, false),
                    ("w", Scalar, true, false),
                ][..],
            ),
        ] {
            add(
                name,
                &[],
                arguments,
                Scalar,
                Numeric,
                b_partial(arguments.len() - 1),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        // L2: exact grouped cross-sectional statistics.
        for (name, aliases) in [
            ("group_zscore", &[][..]),
            ("group_pct", &["group_pct_rank"][..]),
            ("group_median", &[][..]),
        ] {
            add(
                name,
                aliases,
                &[("x", Scalar, false, false), ("key", Scalar, false, false)],
                Scalar,
                Numeric,
                b_plain.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        // L4: exact cross-sectional regression.
        add(
            "cs_regresi_w",
            &[],
            &[
                ("y", Scalar, false, false),
                ("x", Scalar, false, false),
                ("wgt", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        for (name, predictors, min_periods) in [
            ("cs_regresi2", 2usize, 4usize),
            ("cs_regresi3", 3, 5),
            ("cs_regresi4", 4, 6),
        ] {
            let mut arguments = vec![("y".to_string(), Scalar, false, false)];
            for index in 1..=predictors {
                arguments.push((format!("x{index}"), Scalar, false, false));
            }
            arguments.push(("group".to_string(), Scalar, false, true));
            let borrowed = arguments
                .iter()
                .map(|(name, dtype, parameter, optional)| {
                    (name.as_str(), *dtype, *parameter, *optional)
                })
                .collect::<Vec<_>>();
            add(
                name,
                &[],
                &borrowed,
                Scalar,
                Numeric,
                b_partial(min_periods),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        for name in ["cs_regbeta3_1", "cs_regbeta3_2", "cs_regbeta3_3"] {
            add(
                name,
                &[],
                &[
                    ("y", Scalar, false, false),
                    ("x1", Scalar, false, false),
                    ("x2", Scalar, false, false),
                    ("x3", Scalar, false, false),
                    ("group", Scalar, false, true),
                ],
                Scalar,
                Numeric,
                b_partial(3),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        // v0.5.2 (AF-004 / AF-005): missingness predicates, standard normal
        // CDF/PDF, rolling OLS beta / higher moments / EMA / causal ffill, and
        // variadic cross-sectional OLS residual.
        add(
            "isnan",
            &["is_nan"],
            &[("x", Scalar, false, false)],
            Scalar,
            Boolean,
            b_one.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "isfinite",
            &["is_finite"],
            &[("x", Scalar, false, false)],
            Scalar,
            Boolean,
            b_zero.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "norm_cdf",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "norm_pdf",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_regbeta",
            &[],
            &[
                ("y", Scalar, false, false),
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_skew",
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_kurt",
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(4),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ema",
            &["ts_ema"],
            &[
                ("x", Scalar, false, false),
                ("span", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ffill",
            &["ts_ffill"],
            &[("x", Scalar, false, false), ("limit", Scalar, true, true)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_regresi",
            &[],
            &[("y", Scalar, false, false), ("x1", Scalar, false, false)],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_regresi_min",
            &[],
            &[
                ("y", Scalar, false, false),
                ("min_obs", Scalar, true, false),
                ("x1", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        // v0.5.5 (AF-016): causal cross-sectional transforms reusable in both
        // factor evaluation and strat feature/label expressions.
        add(
            "cs_rank_gauss",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_winsorize_q",
            &[],
            &[
                ("x", Scalar, false, false),
                ("lo", Scalar, true, false),
                ("hi", Scalar, true, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_winsorize_mad",
            &[],
            &[("x", Scalar, false, false), ("k", Scalar, true, true)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_winsorize_sigma",
            &[],
            &[("x", Scalar, false, false), ("k", Scalar, true, true)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_demean",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_neutralize",
            &[],
            &[("y", Scalar, false, false), ("x1", Scalar, false, false)],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        // v0.7.0 (AF-031): zero-glue raw data derivation primitives — NaN-safe
        // conditionals/coalesce, ts_median, cs_rank_pct, string metadata
        // predicates/str_slice, and piecewise-linear curve interpolation.
        add(
            "where",
            &["if_else"],
            &[
                ("cond", Scalar, false, false),
                ("a", Scalar, false, false),
                ("b", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "fill_nan",
            &[],
            &[
                ("x", Scalar, false, false),
                ("fallback", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "coalesce",
            &[],
            &[("a", Scalar, false, false), ("b", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_median",
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_rank_pct",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "eq_str",
            &[],
            &[("x", Scalar, false, false), ("lit", Scalar, true, false)],
            Scalar,
            Boolean,
            b_zero.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "in_str",
            &[],
            &[("x", Scalar, false, false), ("lit1", Scalar, true, false)],
            Scalar,
            Boolean,
            b_zero.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "startswith",
            &[],
            &[("x", Scalar, false, false), ("prefix", Scalar, true, false)],
            Scalar,
            Boolean,
            b_zero.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "endswith",
            &[],
            &[("x", Scalar, false, false), ("suffix", Scalar, true, false)],
            Scalar,
            Boolean,
            b_zero.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "contains_str",
            &[],
            &[("x", Scalar, false, false), ("sub", Scalar, true, false)],
            Scalar,
            Boolean,
            b_zero.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "str_slice",
            &[],
            &[
                ("x", Scalar, false, false),
                ("start", Scalar, true, false),
                ("len", Scalar, true, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "interp_curve",
            &[],
            &[
                ("x", Scalar, false, false),
                ("k1", Scalar, false, false),
                ("y1", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        // v0.8.0 (AF-050 / AF-051): pure-Rust Black-Scholes implied volatility
        // and bond Yield-To-Maturity elementwise pricing solvers.
        add(
            "bs_implied_vol",
            &[],
            &[
                ("option_price", Scalar, false, false),
                ("spot", Scalar, false, false),
                ("strike", Scalar, false, false),
                ("rf", Scalar, false, false),
                ("tau", Scalar, false, false),
                ("min_vol", Scalar, false, true),
                ("max_vol", Scalar, false, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "bond_ytm",
            &[],
            &[
                ("price", Scalar, false, false),
                ("remain_years", Scalar, false, false),
                ("redemption", Scalar, false, false),
                ("avg_coupon", Scalar, false, true),
                ("continuous", Scalar, false, true),
                ("redemption_inclusive", Scalar, false, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );

        // v0.9.0 (AF-065): complete group_* aggregations, cs_std, and cs_wmean.
        for name in [
            "group_mean",
            "group_sum",
            "group_count",
            "group_rank",
            "group_rank_desc",
            "group_demean",
            "group_neutralize",
        ] {
            add(
                name,
                &[],
                &[("x", Scalar, false, false), ("key", Scalar, false, false)],
                Scalar,
                Numeric,
                b_plain.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "group_std",
            &[],
            &[
                ("x", Scalar, false, false),
                ("key", Scalar, false, false),
                ("ddof", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_std",
            &[],
            &[("x", Scalar, false, false), ("ddof", Scalar, true, true)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_wmean",
            &[],
            &[("x", Scalar, false, false), ("w", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );

        // v0.9.0 (AF-066): core TS, conditional rolling, cumulative/expanding,
        // calendar, elementwise, and NaN-safe / 3-valued comparison ops.
        for name in ["ts_var", "ts_zscore"] {
            add(
                name,
                &[],
                &[
                    ("x", Scalar, false, false),
                    ("w", Scalar, true, false),
                    ("min_samples", Scalar, true, true),
                ],
                Scalar,
                Numeric,
                b_window2.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "ts_rankcorr",
            &[],
            &[
                ("y", Scalar, false, false),
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_streak",
            &[],
            &[("cond", Scalar, false, false)],
            Scalar,
            Numeric,
            b_zero.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in [
            "ts_cond_mean",
            "ts_cond_sum",
            "ts_cond_std",
            "ts_cond_count",
            "ts_cond_max",
            "ts_cond_min",
        ] {
            let boundary = match name {
                "ts_cond_count" => b_count.clone(),
                "ts_cond_std" => b_window2.clone(),
                _ => b_window.clone(),
            };
            add(
                name,
                &[],
                &[
                    ("val", Scalar, false, false),
                    ("cond", Scalar, false, false),
                    ("w", Scalar, true, false),
                    ("min_samples", Scalar, true, true),
                ],
                Scalar,
                Numeric,
                boundary,
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "ts_topk_mean",
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("k", Scalar, true, false),
                ("largest", Scalar, true, true),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        for (name, aliases) in [
            ("ts_cumprod", &["cumprod"][..]),
            ("ts_cummax", &["cummax"][..]),
            ("ts_cummin", &["cummin"][..]),
        ] {
            add(
                name,
                aliases,
                &[("x", Scalar, false, false)],
                Scalar,
                Numeric,
                b_window.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "ts_expanding_mean",
            &[],
            &[
                ("x", Scalar, false, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_expanding_std",
            &[],
            &[
                ("x", Scalar, false, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "clip",
            &["clamp"],
            &[
                ("x", Scalar, false, false),
                ("lo", Scalar, false, false),
                ("hi", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "signed_power",
            &[],
            &[("x", Scalar, false, false), ("p", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cal_trading_days_between",
            &[],
            &[
                ("start_date", Scalar, false, false),
                ("end_date", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ne_safe",
            &[],
            &[
                ("left", Scalar, false, false),
                ("right", Scalar, false, false),
            ],
            Scalar,
            Boolean,
            b_zero.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["eq3", "ne3", "gt3", "ge3", "lt3", "le3"] {
            add(
                name,
                &[],
                &[
                    ("left", Scalar, false, false),
                    ("right", Scalar, false, false),
                ],
                Scalar,
                Boolean,
                b_plain.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }

        // v0.9.0 (AF-067): variable-alpha causal EMA & EWM moments / WLS.
        add(
            "ts_ema_dynamic",
            &[],
            &[
                ("x", Scalar, false, false),
                ("alpha", Scalar, false, false),
                ("clamp", Scalar, true, true),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["ts_ewm_var", "ts_ewm_std"] {
            add(
                name,
                &[],
                &[
                    ("x", Scalar, false, false),
                    ("halflife", Scalar, true, false),
                    ("min_samples", Scalar, true, true),
                    ("bias", Scalar, true, true),
                ],
                Scalar,
                Numeric,
                b_window2.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "ts_ewm_cov",
            &[],
            &[
                ("y", Scalar, false, false),
                ("x", Scalar, false, false),
                ("halflife", Scalar, true, false),
                ("min_samples", Scalar, true, true),
                ("bias", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["ts_ewm_beta", "ts_ewm_alpha", "ts_ewm_resid"] {
            add(
                name,
                &[],
                &[
                    ("y", Scalar, false, false),
                    ("x", Scalar, false, false),
                    ("halflife", Scalar, true, false),
                    ("min_samples", Scalar, true, true),
                ],
                Scalar,
                Numeric,
                b_partial(3),
                d_general.clone(),
                r_avg.clone(),
            );
        }

        // v0.9.0 (AF-068): causal rolling multivariate OLS/WLS & rescaled polynomial OLS.
        // Normalized call layout places fixed parameters before variadic regressors x1..xk.
        add(
            "ts_multi_ols_beta",
            &[],
            &[
                ("y", Scalar, false, false),
                ("w", Scalar, true, false),
                ("coef_idx", Scalar, true, false),
                ("min_samples", Scalar, true, false),
                ("add_intercept", Scalar, true, false),
                ("x1", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["ts_multi_ols_resid", "ts_multi_ols_rsquare"] {
            add(
                name,
                &[],
                &[
                    ("y", Scalar, false, false),
                    ("w", Scalar, true, false),
                    ("min_samples", Scalar, true, false),
                    ("add_intercept", Scalar, true, false),
                    ("x1", Scalar, false, false),
                ],
                Scalar,
                Numeric,
                b_partial(3),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "ts_multi_wls_beta",
            &[],
            &[
                ("y", Scalar, false, false),
                ("weights", Scalar, false, false),
                ("w", Scalar, true, false),
                ("coef_idx", Scalar, true, false),
                ("min_samples", Scalar, true, false),
                ("add_intercept", Scalar, true, false),
                ("x1", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["ts_multi_wls_resid", "ts_multi_wls_rsquare"] {
            add(
                name,
                &[],
                &[
                    ("y", Scalar, false, false),
                    ("weights", Scalar, false, false),
                    ("w", Scalar, true, false),
                    ("min_samples", Scalar, true, false),
                    ("add_intercept", Scalar, true, false),
                    ("x1", Scalar, false, false),
                ],
                Scalar,
                Numeric,
                b_partial(3),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "ts_poly_coef",
            &[],
            &[
                ("y", Scalar, false, false),
                ("w", Scalar, true, false),
                ("degree", Scalar, true, false),
                ("coef_idx", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["ts_poly_resid", "ts_poly_rsquare", "ts_poly_ols"] {
            add(
                name,
                &[],
                &[
                    ("y", Scalar, false, false),
                    ("w", Scalar, true, false),
                    ("degree", Scalar, true, false),
                    ("min_samples", Scalar, true, true),
                ],
                Scalar,
                Numeric,
                b_partial(3),
                d_general.clone(),
                r_avg.clone(),
            );
        }

        // v0.9.0 (AF-069): cross-sectional multi-OLS betas, inline industry+size
        // neutralize, equal-frequency bucket, peer leave-one-out, and corr-graph ops.
        add(
            "cs_regbetas",
            &[],
            &[
                ("y", Scalar, false, false),
                ("coef_idx", Scalar, true, false),
                ("min_obs", Scalar, true, false),
                ("add_intercept", Scalar, true, false),
                ("x1", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_ind_cap_neu",
            &[],
            &[
                ("y", Scalar, false, false),
                ("cap", Scalar, false, false),
                ("ind", Scalar, false, false),
                ("log_cap", Scalar, true, true),
                ("min_obs", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_qbucket",
            &[],
            &[("x", Scalar, false, false), ("k", Scalar, true, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_peer_wmean",
            &[],
            &[
                ("val", Scalar, false, false),
                ("grp", Scalar, false, false),
                ("w", Scalar, false, true),
                ("exclude_self", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "cs_mean_abs_tscorr",
            &[],
            &[
                ("ret", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["cs_topk_corr_mean", "cs_topk_corr_csad"] {
            add(
                name,
                &[],
                &[
                    ("ret", Scalar, false, false),
                    ("w", Scalar, true, false),
                    ("k", Scalar, true, false),
                    ("min_samples", Scalar, true, true),
                ],
                Scalar,
                Numeric,
                b_window2.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }

        // v0.9.0 (AF-070): variadic cashflow IRR solver.
        add(
            "cashflow_irr",
            &[],
            &[
                ("dirty_price", Scalar, false, false),
                ("cf_1", Scalar, false, false),
                ("t_1", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );

        // v0.9.0 (AF-071): Tsiveriotis-Fernandes CB binomial pricer, analytical BS
        // prices/Greeks, Black-76 & Bachelier IV, and Merton structural credit DD.
        add(
            "tf_binomial_cb",
            &[],
            &[
                ("S", Scalar, false, false),
                ("K_conv", Scalar, false, false),
                ("face", Scalar, false, false),
                ("redemp", Scalar, false, false),
                ("T", Scalar, false, false),
                ("rf", Scalar, false, false),
                ("vol", Scalar, false, false),
                ("cs", Scalar, false, false),
                ("n_steps", Scalar, false, true),
                ("call_trigger_cv", Scalar, false, true),
                ("call_start_time", Scalar, false, true),
                ("call_price", Scalar, false, true),
                ("put_start_time", Scalar, false, true),
                ("put_price", Scalar, false, true),
                ("coupon", Scalar, false, true),
                ("final_coupon_included", Scalar, false, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in [
            "bs_call", "bs_put", "bs_delta", "bs_gamma", "bs_vega", "bs_theta",
        ] {
            add(
                name,
                &[],
                &[
                    ("S", Scalar, false, false),
                    ("K", Scalar, false, false),
                    ("T", Scalar, false, false),
                    ("vol", Scalar, false, false),
                    ("rf", Scalar, false, false),
                    ("q", Scalar, false, true),
                ],
                Scalar,
                Numeric,
                b_plain.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "black76_iv",
            &[],
            &[
                ("option_price", Scalar, false, false),
                ("F", Scalar, false, false),
                ("K", Scalar, false, false),
                ("T", Scalar, false, false),
                ("rf", Scalar, false, false),
                ("is_call", Scalar, false, false),
                ("min_vol", Scalar, false, true),
                ("max_vol", Scalar, false, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "bachelier_iv",
            &[],
            &[
                ("option_price", Scalar, false, false),
                ("F", Scalar, false, false),
                ("K", Scalar, false, false),
                ("T", Scalar, false, false),
                ("rf", Scalar, false, false),
                ("is_call", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "merton_dd",
            &[],
            &[
                ("equity", Scalar, false, false),
                ("debt", Scalar, false, false),
                ("equity_vol", Scalar, false, false),
                ("rf", Scalar, false, false),
                ("horizon", Scalar, false, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );

        // v0.9.0 (AF-072): Student-t CDF, normal inverse CDF, causal rolling ARMA
        // residuals, and EVT / drawdown tail-risk operators.
        add(
            "t_cdf",
            &[],
            &[("x", Scalar, false, false), ("df", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "norm_inv",
            &[],
            &[("p", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ts_arma_resi",
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("p", Scalar, true, true),
                ("q", Scalar, true, true),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(4),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["ts_hill", "ts_gpd_gamma"] {
            add(
                name,
                &[],
                &[
                    ("x", Scalar, false, false),
                    ("w", Scalar, true, false),
                    ("tail_frac", Scalar, true, false),
                    ("min_samples", Scalar, true, true),
                ],
                Scalar,
                Numeric,
                b_partial(4),
                d_general.clone(),
                r_avg.clone(),
            );
        }
        add(
            "ts_es",
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("alpha", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        for name in ["ts_mdd", "ts_mdd_dur"] {
            add(
                name,
                &[],
                &[
                    ("x", Scalar, false, false),
                    ("w", Scalar, true, false),
                    ("min_samples", Scalar, true, true),
                ],
                Scalar,
                Numeric,
                b_window2.clone(),
                d_general.clone(),
                r_avg.clone(),
            );
        }

        // v0.9.0 (AF-073A): daily-panel microstructure operators.
        add(
            "crowd_contrast",
            &[],
            &[
                ("expr", Scalar, false, false),
                ("bucket_expr", Scalar, false, false),
                ("n_buckets", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "volume_clock_vpin",
            &[],
            &[
                ("price", Scalar, false, false),
                ("volume", Scalar, false, false),
                ("n_buckets", Scalar, true, true),
                ("window_buckets", Scalar, true, true),
                ("min_buckets", Scalar, true, true),
                ("bucket_size", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        add(
            "ekop_pin_mle",
            &[],
            &[
                ("buy_cnt", Scalar, false, false),
                ("sell_cnt", Scalar, false, false),
                ("window", Scalar, true, false),
                ("min_samples", Scalar, true, true),
                ("max_iter", Scalar, true, true),
                ("symmetric_eps", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );

        // v0.9.0 (AF-077A): strictly causal completed-period calendar resampling.
        add(
            "resample_calendar",
            &[],
            &[
                ("x", Scalar, false, false),
                ("freq", Scalar, true, false),
                ("agg", Scalar, true, false),
                ("lag_periods", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );

        // v0.13.0 (AF-145): deterministic cross-sectional count and descending
        // competition rank / band / top-k operators.
        add(
            "cs_count",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
        let r_comp = RankSemantics {
            tie_rule: TieRule::Competition,
            rank_stability: RankStability::Stable,
        };
        add(
            "cs_rank_desc",
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_comp.clone(),
        );
        add(
            "cs_rank_band",
            &[],
            &[
                ("x", Scalar, false, false),
                ("lo", Scalar, true, false),
                ("hi", Scalar, true, false),
            ],
            Scalar,
            Boolean,
            b_plain.clone(),
            d_general.clone(),
            r_comp.clone(),
        );
        add(
            "cs_top_k",
            &[],
            &[("x", Scalar, false, false), ("k", Scalar, true, false)],
            Scalar,
            Boolean,
            b_plain.clone(),
            d_general.clone(),
            r_comp,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_rejects_canonical_id_colliding_with_existing_alias() {
        let mut registry = OperatorRegistry::platform();
        let mut contract = registry.resolve("abs").unwrap().clone();
        contract.id = OperatorId::from_name_for_tests("+");
        contract.aliases.clear();
        assert!(matches!(
            registry.register(contract),
            Err(FactorError::ContractViolation { detail })
                if detail.contains("existing alias")
        ));
    }

    #[test]
    fn platform_registry_assigns_tilde_only_to_not() {
        let registry = OperatorRegistry::platform();
        assert_eq!(registry.resolve("~").unwrap().id.0, "not");
        assert!(
            registry
                .resolve("neg")
                .unwrap()
                .aliases
                .iter()
                .all(|alias| alias != "~")
        );
    }

    #[test]
    fn platform_power_exponent_is_a_data_operand() {
        let registry = OperatorRegistry::platform();
        let power = registry.resolve("power").unwrap();
        assert_eq!(power.input_schema.len(), 2);
        assert!(!power.input_schema[1].is_parameter);
    }

    #[test]
    fn registry_preflight_and_register_reject_duplicate_incoming_aliases() {
        let registry = OperatorRegistry::platform();
        let mut contract = registry.resolve("abs").unwrap().clone();
        contract.id = OperatorId::from_name_for_tests("new_abs");
        contract.aliases = vec!["same".to_string(), "same".to_string()];
        let report = registry.preflight(
            &contract,
            &PreflightProbe {
                boundary: Vec::new(),
            },
        );
        assert!(!report.ok);
        assert!(
            report
                .contract
                .iter()
                .any(|detail| detail.contains("duplicate incoming alias"))
        );

        let mut registry = registry;
        assert!(matches!(
            registry.register(contract),
            Err(FactorError::ContractViolation { detail })
                if detail.contains("duplicate incoming alias")
        ));
    }

    #[test]
    fn custom_registration_capability_error_is_exact() {
        let mut registry = OperatorRegistry::empty_for_tests();
        let id = "external_formula";
        registry
            .register(OperatorContract {
                id: OperatorId::from_name_for_tests(id),
                aliases: Vec::new(),
                input_schema: vec![ArgSpec {
                    name: "x".to_string(),
                    dtype: ValueType::Scalar,
                    is_parameter: false,
                    optional: false,
                }],
                output_schema: OutputSpec {
                    dtype: ValueType::Scalar,
                    value_domain: ValueDomain::Numeric,
                },
                version: OperatorVersion::for_tests(1),
                dependencies: Vec::new(),
                boundary: BoundarySemantics {
                    window_fill: WindowFill::NaN,
                    empty_input: EmptyInput::NaN,
                    all_missing: AllMissing::NaN,
                },
                domain: DomainSemantics {
                    zero_division: ZeroDivision::NaN,
                    negative_value: NegativeValue::Allow,
                },
                rank_semantics: RankSemantics {
                    tie_rule: TieRule::Average,
                    rank_stability: RankStability::Stable,
                },
            })
            .expect("valid external descriptor");
        assert_eq!(
            registry.descriptor(id).map(OperatorDescriptor::capability),
            Some(&OperatorCapability::DeclaredOnly {
                detail: "operator 'external_formula' is declared-only: external custom operators have no platform executable-kernel token",
            })
        );
    }
}
