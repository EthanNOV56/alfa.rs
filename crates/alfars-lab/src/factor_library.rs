//! CR-115 installed definitions. Discovery checks Expr identities without a lake.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::factor_research::FactorCandidateSpec;
use super::{AlfarsLab, LabError};
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_core::ids::DatasetHandle;
use alfars_expr::{CheckedExpr, Expr, Literal, OperatorRegistry};

const ASSET: &str = include_str!("../../../assets/factor_library/daily-v1.json");

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Asset {
    format_version: u16,
    library_version: String,
    sources: Vec<AssetSource>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AssetSource {
    source_id: String,
    source_file: String,
    source_ordinal: u32,
    name: String,
    source_set: String,
    frequency: String,
    source_reference: String,
    authority_span: [String; 2],
    readiness: String,
    blocking_reasons: Vec<String>,
    numerically_qualified: bool,
    validation: BTreeMap<String, String>,
    definitions: Vec<AssetDefinition>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AssetDefinition {
    name: String,
    output: String,
    output_role: String,
    adapter: String,
    expression: String,
    parameters: BTreeMap<String, serde_json::Value>,
    operator_profile: String,
    required_fields: Vec<LibraryField>,
    price_basis: String,
    numerical_policy: String,
    warmup: AssetWarmup,
    direction: LibraryDirection,
    direction_evidence: String,
    financial_meaning: String,
    source_profile: BTreeMap<String, serde_json::Value>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AssetWarmup {
    minimum_observations: Option<u64>,
    recursive: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LibraryField {
    pub name: String,
    pub unit: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LibraryDirection {
    Positive,
    Negative,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DefinitionReadiness {
    Ready,
    Blocked,
    Tbd,
    Excluded,
}

#[derive(Clone, Debug, Serialize)]
pub struct LibrarySource {
    pub source_id: String,
    pub source_file: String,
    #[serde(rename = "ordinal")]
    pub source_ordinal: u32,
    pub name: String,
    pub source_set: String,
    pub frequency: String,
    pub source_reference: String,
    pub authority_span: [String; 2],
    pub readiness: DefinitionReadiness,
    pub blocking_reasons: Vec<String>,
    pub numerically_qualified: bool,
    #[serde(rename = "verification")]
    pub validation: BTreeMap<String, String>,
    pub definition_ids: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LibraryReference {
    pub source_id: String,
    pub source_reference: String,
    pub output: String,
    pub output_role: String,
    pub adapter: String,
    pub parameters: BTreeMap<String, serde_json::Value>,
    pub source_profile: BTreeMap<String, serde_json::Value>,
    pub financial_meaning: String,
    pub direction: LibraryDirection,
    pub direction_evidence: String,
    pub validation: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LibraryWarmup {
    /// Mature finite-window support, including nested windows and lags.
    pub minimum_observations: u64,
    /// Recursive state must start at the frozen earliest available observation.
    pub all_available_history: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct LibraryDefinition {
    pub format_version: u16,
    pub library_version: String,
    pub definition_id: String,
    pub expression_key: String,
    pub name: String,
    pub source_ids: Vec<String>,
    pub source_references: Vec<LibraryReference>,
    pub expression: String,
    pub parameters: BTreeMap<String, serde_json::Value>,
    pub required_fields: Vec<LibraryField>,
    pub units: BTreeMap<String, String>,
    pub price_basis: String,
    pub numerical_policy: String,
    pub operator_profile: String,
    pub warmup: LibraryWarmup,
    pub direction: LibraryDirection,
    pub validation: Vec<BTreeMap<String, String>>,
    pub financial_meaning: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct LibraryCounts {
    pub sources: usize,
    pub numerically_qualified: usize,
    pub unique_definitions: usize,
    pub ready_sources: usize,
    pub blocked_sources: usize,
    pub tbd_sources: usize,
    pub excluded_sources: usize,
    pub source_definition_links: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct LibraryCatalog {
    pub format_version: u16,
    pub library_version: String,
    pub counts: LibraryCounts,
    pub sources: Vec<LibrarySource>,
}

struct Library {
    catalog: LibraryCatalog,
    definitions: BTreeMap<String, LibraryDefinition>,
}

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Internal(format!("factor library: {}", detail.into()))
}

fn checked_definition(
    raw: &AssetDefinition,
    operators: &OperatorRegistry,
    expected_frequency: alfars_core::time::Frequency,
) -> Result<CheckedExpr, String> {
    let label = alfars_data::catalog_frequency_label(expected_frequency);
    let expression = alfars_expr::parse_checked_program(&raw.expression, operators)
        .map_err(|e| format!("{} ({}): {e:?}", raw.name, raw.adapter))?;
    if expression.root_frequency() != expected_frequency {
        return Err(format!("{} is not {label}", raw.name));
    }
    let actual: BTreeSet<_> = expression
        .referenced_fields()
        .iter()
        .map(|f| f.as_str())
        .collect();
    let declared: BTreeSet<_> = raw
        .required_fields
        .iter()
        .map(|f| f.name.as_str())
        .collect();
    if actual != declared {
        return Err(format!(
            "{} field mismatch: {actual:?} != {declared:?}",
            raw.name
        ));
    }
    let fields = alfars_data::CanonicalFieldCatalog::seed();
    let prefix = format!("{label}:");
    for field in &raw.required_fields {
        let canonical = field
            .name
            .strip_prefix(&prefix)
            .ok_or_else(|| format!("{label} field expected: {}", field.name))?;
        let spec = fields
            .lookup(label, canonical)
            .ok_or_else(|| format!("unbound field {}", field.name))?;
        if spec.unit != field.unit {
            return Err(format!("unit mismatch for {}", field.name));
        }
    }
    let expected_basis = match expected_frequency {
        alfars_core::time::Frequency::D1 => "backward_adjusted_cumulative",
        alfars_core::time::Frequency::Q1 => "raw",
        _ => return Err(format!("{} has unsupported frequency", raw.name)),
    };
    if raw.price_basis != expected_basis || raw.required_fields.is_empty() {
        return Err(format!(
            "{} has unsupported bindings (price_basis={:?}, expected {:?})",
            raw.name, raw.price_basis, expected_basis
        ));
    }
    Ok(expression)
}

fn warmup(expression: &CheckedExpr) -> Result<LibraryWarmup, String> {
    let operators = OperatorRegistry::platform();
    let mut history = HashMap::<usize, (u64, bool)>::new();
    let mut pending = vec![(expression.normalized(), false)];
    while let Some((node, visited)) = pending.pop() {
        let pointer = std::ptr::from_ref(node) as usize;
        if history.contains_key(&pointer) {
            continue;
        }
        if !visited {
            pending.push((node, true));
            if let Expr::Let { body, .. } = node {
                pending.push((body, false));
                continue;
            }
            for index in (0..node.child_count()).rev() {
                let child = node
                    .child_at(index)
                    .ok_or_else(|| format!("expression child {index} out of bounds"))?;
                pending.push((child, false));
            }
            continue;
        }
        let mut length = 1;
        let mut recursive = false;
        if let Expr::Let { body, .. } = node {
            let body_history = *history
                .get(&(std::ptr::from_ref(body.as_ref()) as usize))
                .ok_or_else(|| "missing warmup history for let-body expression".to_string())?;
            history.insert(pointer, body_history);
            continue;
        }
        for index in 0..node.child_count() {
            let child_node = node
                .child_at(index)
                .ok_or_else(|| format!("expression child {index} out of bounds"))?;
            let child = history
                .get(&(std::ptr::from_ref(child_node.as_ref()) as usize))
                .ok_or_else(|| format!("missing warmup history for expression child {index}"))?;
            length = length.max(child.0);
            recursive |= child.1;
        }
        if let Expr::Call { name, args } = node {
            if matches!(
                name.as_str(),
                "sma" | "ts_sma" | "ema" | "ts_ema_var" | "ts_ewm_mean" | "cumsum"
            ) {
                recursive = true;
            } else if name == "returns" {
                length = length.checked_add(1).ok_or("warmup overflow")?;
            } else if name.starts_with("ts_") {
                let position = operators
                    .descriptor(name)
                    .and_then(|d| {
                        d.arguments()
                            .iter()
                            .position(|a| matches!(a.name(), "w" | "window"))
                    })
                    .ok_or_else(|| format!("no window descriptor for {name}"))?;
                if let Some(Expr::Literal(Literal::Integer(width))) =
                    args.get(position).map(AsRef::as_ref)
                {
                    let width = u64::try_from(*width).map_err(|_| "negative warmup")?;
                    let extra = if matches!(name.as_str(), "ts_delay" | "ts_delta") {
                        width
                    } else {
                        width.saturating_sub(1)
                    };
                    length = length.checked_add(extra).ok_or("warmup overflow")?;
                } else {
                    return Err(format!("no static window for {name}"));
                }
            }
        }
        history.insert(pointer, (length, recursive));
    }
    let (minimum_observations, all_available_history) =
        history[&(std::ptr::from_ref(expression.normalized()) as usize)];
    Ok(LibraryWarmup {
        minimum_observations,
        all_available_history,
    })
}

fn load_library() -> Result<Library, String> {
    let asset: Asset = serde_json::from_str(ASSET).map_err(|e| e.to_string())?;
    if asset.format_version != 1 || asset.sources.is_empty() {
        return Err("unsupported or empty source inventory".into());
    }
    let operators = OperatorRegistry::platform();
    let mut sources = Vec::with_capacity(asset.sources.len());
    let mut definitions = BTreeMap::<String, LibraryDefinition>::new();
    let mut identities = BTreeSet::new();
    let mut case_ids = BTreeSet::new();
    for source in asset.sources {
        if !case_ids.insert(source.source_id.clone())
            || !identities.insert((source.source_file.clone(), source.source_ordinal))
        {
            return Err("duplicate source identity".into());
        }
        let readiness = match source.readiness.as_str() {
            "ready" => DefinitionReadiness::Ready,
            "blocked" => DefinitionReadiness::Blocked,
            "tbd" => DefinitionReadiness::Tbd,
            "excluded" => DefinitionReadiness::Excluded,
            _ => {
                return Err(format!(
                    "{} still needs implementation: {:?}",
                    source.source_id, source.blocking_reasons
                ));
            }
        };
        if (readiness == DefinitionReadiness::Ready && source.definitions.is_empty())
            || (readiness != DefinitionReadiness::Ready && source.blocking_reasons.is_empty())
            || (matches!(
                readiness,
                DefinitionReadiness::Tbd | DefinitionReadiness::Excluded
            ) && !source.definitions.is_empty())
        {
            return Err(format!("{} has inconsistent readiness", source.source_id));
        }
        let expected_frequency = match source.frequency.as_str() {
            "Q1" | "1Q" => alfars_core::time::Frequency::Q1,
            _ => alfars_core::time::Frequency::D1,
        };
        let mut ids = BTreeSet::new();
        for raw in source.definitions {
            let checked = checked_definition(&raw, &operators, expected_frequency)?;
            let mut warmup = warmup(&checked)?;
            warmup.minimum_observations = warmup
                .minimum_observations
                .max(raw.warmup.minimum_observations.unwrap_or(1));
            warmup.all_available_history |= raw.warmup.recursive;
            let canonical_identity = serde_json::to_vec(&(
                checked.key().0.as_str(),
                &raw.parameters,
                &raw.operator_profile,
                &raw.required_fields,
                &raw.price_basis,
                &raw.numerical_policy,
                &warmup,
            ))
            .map_err(|e| e.to_string())?;
            let id = format!("daily-v1-{:x}", Sha256::digest(canonical_identity));
            ids.insert(id.clone());
            let reference = LibraryReference {
                source_id: source.source_id.clone(),
                source_reference: source.source_reference.clone(),
                output: raw.output,
                output_role: raw.output_role,
                adapter: raw.adapter,
                parameters: raw.parameters.clone(),
                source_profile: raw.source_profile,
                financial_meaning: raw.financial_meaning.clone(),
                direction: raw.direction,
                direction_evidence: raw.direction_evidence,
                validation: source.validation.clone(),
            };
            let definition = definitions
                .entry(id.clone())
                .or_insert_with(|| LibraryDefinition {
                    format_version: 1,
                    library_version: asset.library_version.clone(),
                    definition_id: id,
                    expression_key: checked.key().0.clone(),
                    name: raw.name,
                    source_ids: Vec::new(),
                    source_references: Vec::new(),
                    expression: raw.expression,
                    parameters: raw.parameters,
                    units: raw
                        .required_fields
                        .iter()
                        .map(|f| (f.name.clone(), f.unit.clone()))
                        .collect(),
                    required_fields: raw.required_fields,
                    price_basis: raw.price_basis,
                    numerical_policy: raw.numerical_policy,
                    operator_profile: raw.operator_profile,
                    warmup,
                    direction: raw.direction,
                    validation: Vec::new(),
                    financial_meaning: raw.financial_meaning,
                });
            if definition.direction != raw.direction {
                definition.direction = LibraryDirection::Both;
            }
            if !definition.source_ids.contains(&source.source_id) {
                definition.source_ids.push(source.source_id.clone());
            }
            definition.source_references.push(reference);
            definition.validation.push(source.validation.clone());
        }
        sources.push(LibrarySource {
            source_id: source.source_id,
            source_file: source.source_file,
            source_ordinal: source.source_ordinal,
            name: source.name,
            source_set: source.source_set,
            frequency: source.frequency,
            source_reference: source.source_reference,
            authority_span: source.authority_span,
            readiness,
            blocking_reasons: source.blocking_reasons,
            numerically_qualified: source.numerically_qualified,
            validation: source.validation,
            definition_ids: ids.into_iter().collect(),
        });
    }
    let count = |state| sources.iter().filter(|s| s.readiness == state).count();
    let counts = LibraryCounts {
        sources: sources.len(),
        numerically_qualified: sources.iter().filter(|s| s.numerically_qualified).count(),
        unique_definitions: definitions.len(),
        ready_sources: count(DefinitionReadiness::Ready),
        blocked_sources: count(DefinitionReadiness::Blocked),
        tbd_sources: count(DefinitionReadiness::Tbd),
        excluded_sources: count(DefinitionReadiness::Excluded),
        source_definition_links: sources.iter().map(|s| s.definition_ids.len()).sum(),
    };
    if counts.ready_sources == 0 || counts.unique_definitions == 0 {
        return Err("factor catalog contains no runnable definitions".into());
    }
    Ok(Library {
        catalog: LibraryCatalog {
            format_version: 1,
            library_version: asset.library_version,
            counts,
            sources,
        },
        definitions,
    })
}

fn library() -> Result<&'static Library, LabError> {
    static LIBRARY: OnceLock<Result<Library, String>> = OnceLock::new();
    LIBRARY
        .get_or_init(load_library)
        .as_ref()
        .map_err(|e| invalid(e.clone()))
}

pub(super) fn definition_candidate(
    definition: &LibraryDefinition,
    dataset: DatasetHandle,
    market: &str,
    universe: &str,
    direction: FactorDirection,
    author: &str,
) -> Result<FactorCandidateSpec, LabError> {
    Ok(FactorCandidateSpec {
        name: format!("{}:{direction:?}", definition.name),
        tags: definition.source_ids.clone(),
        expression: definition.expression.clone(),
        evidence: alfars_expr::legacy::registry::GateEvidence {
            definition_doc: format!(
                "{}#{}",
                definition.library_version, definition.definition_id
            ),
            inspection_report: serde_json::to_string(&definition.validation)
                .map_err(|e| invalid(e.to_string()))?,
            code_id: alfars_core::provenance::git_hash().into(),
            dependency_data: vec![dataset],
            version: definition.definition_id.clone(),
            author: author.into(),
        },
        market: market.into(),
        universe: universe.into(),
        direction,
        supersedes: None,
        revision_reason: None,
    })
}

pub(super) fn candidate_warmup(candidate: &FactorCandidateSpec) -> Result<LibraryWarmup, LabError> {
    let definition = library()?
        .definitions
        .get(&candidate.evidence.version)
        .filter(|definition| definition.expression == candidate.expression)
        .ok_or_else(|| invalid("partition warmup requires the bound library definition"))?;
    Ok(definition.warmup.clone())
}

impl AlfarsLab {
    /// Construct a declaration for the configured FactorRun route.
    /// This does not reserve a release, calculate values or access admission.
    pub fn factor_library_candidate(
        &self,
        id: &str,
        universe: &str,
        direction: FactorDirection,
    ) -> Result<FactorCandidateSpec, LabError> {
        let library = library()?;
        if let Some(source) = library.catalog.sources.iter().find(|s| s.source_id == id)
            && source.readiness != DefinitionReadiness::Ready
        {
            return Err(invalid(format!(
                "{id} is not ready: {:?}",
                source.blocking_reasons
            )));
        }
        let definition = self.factor_definition(id)?;
        if !library.catalog.sources.iter().any(|source| {
            source.readiness == DefinitionReadiness::Ready
                && source.definition_ids.contains(&definition.definition_id)
        }) {
            return Err(invalid(format!(
                "{id} is not ready; inspect its source blockers"
            )));
        }
        if matches!(
            (definition.direction, direction),
            (LibraryDirection::Positive, FactorDirection::Reverse)
                | (LibraryDirection::Negative, FactorDirection::Long)
        ) {
            return Err(invalid(format!(
                "{id}: direction contradicts published {:?} direction",
                definition.direction
            )));
        }
        let operators = OperatorRegistry::platform();
        let checked = alfars_expr::parse_checked_program(&definition.expression, &operators)
            .map_err(|e| invalid(format!("library expression: {e:?}")))?;
        let frequency = checked.root_frequency();
        let label = alfars_data::catalog_frequency_label(frequency);
        if !matches!(
            frequency,
            alfars_core::time::Frequency::D1 | alfars_core::time::Frequency::Q1
        ) {
            return Err(invalid(format!("unsupported library frequency {label}")));
        }
        let env = &self
            .data_env
            .as_ref()
            .ok_or_else(|| invalid("configured Data is required"))?
            .env;
        let dataset = env
            .routes
            .get(label)
            .ok_or_else(|| invalid(format!("missing {label} factor route")))?;
        let handle = env
            .registry
            .resolve(dataset)
            .map_err(|e| invalid(format!("factor route: {e:?}")))?;
        let descriptor = env.registry.find(&handle).ok_or_else(|| {
            invalid(format!(
                "{label} factor route must be physical, not composite"
            ))
        })?;
        if descriptor.market != "CN" || descriptor.frequency != frequency {
            return Err(invalid(if frequency == alfars_core::time::Frequency::D1 {
                "factor route must be CN daily"
            } else {
                "factor route must be CN quarterly"
            }));
        }
        let source = env
            .dataset_sources
            .get(dataset)
            .ok_or_else(|| invalid("factor route has no physical source"))?;
        // CR-201 §3.1: the Q1 route is the flat `panel_file` Parquet source,
        // not a TuShare hive source. D1 keeps the TuShare-root requirement;
        // Q1 is admitted only when the configured source has a registered
        // filesystem root and the route frequency is Q1.
        let q1_panel =
            frequency == alfars_core::time::Frequency::Q1 && env.source_roots.contains_key(source);
        if !env.tushare_roots.contains_key(source) && !q1_panel {
            return Err(invalid(
                "factor route must use TuShare or the Q1 panel file",
            ));
        }
        let prefix = format!("{label}:");
        let mut needs_adj_factor = false;
        for required in &definition.required_fields {
            let name = required
                .name
                .strip_prefix(&prefix)
                .ok_or_else(|| invalid(format!("definition field is not {label}")))?;
            let physical_name = alfars_data::raw_escape_hatch_physical_field(name).unwrap_or(name);
            if definition.price_basis == "backward_adjusted_cumulative"
                && alfars_data::is_cumulative_adjusted_field(name)
            {
                needs_adj_factor = true;
            }
            let field = descriptor
                .contract
                .fields
                .iter()
                .find(|f| f.name.as_str() == physical_name)
                .ok_or_else(|| {
                    invalid(format!("dataset {dataset} does not supply {physical_name}"))
                })?;
            if field.unit != required.unit {
                return Err(invalid(format!(
                    "{name}: expected {}, configured {}",
                    required.unit, field.unit
                )));
            }
        }
        if needs_adj_factor
            && !descriptor
                .contract
                .fields
                .iter()
                .any(|f| f.name.as_str() == "adj_factor")
        {
            return Err(invalid(format!(
                "dataset {dataset} does not supply adj_factor required by cumulative backward-adjusted definition {}",
                definition.name
            )));
        }
        let universes = self.load_universes()?;
        let selection = universes
            .get(universe)
            .ok_or_else(|| invalid(format!("universe {universe:?} is not defined")))?;
        self.configured_universe_lake()?
            .resolve_selection(selection)
            .map_err(Self::universe_err)?;
        definition_candidate(
            &definition,
            handle,
            "CN",
            universe,
            direction,
            "alfars.factor-library",
        )
    }

    pub fn factor_catalog(&self, readiness: Option<&str>) -> Result<LibraryCatalog, LabError> {
        let mut catalog = library()?.catalog.clone();
        if let Some(readiness) = readiness {
            let state = match readiness {
                "ready" => DefinitionReadiness::Ready,
                "blocked" => DefinitionReadiness::Blocked,
                "tbd" => DefinitionReadiness::Tbd,
                "excluded" => DefinitionReadiness::Excluded,
                _ => return Err(invalid("readiness must be ready|blocked|tbd|excluded")),
            };
            catalog.sources.retain(|source| source.readiness == state);
        }
        Ok(catalog)
    }

    pub fn factor_definition(&self, id: &str) -> Result<LibraryDefinition, LabError> {
        let library = library()?;
        if let Some(definition) = library.definitions.get(id) {
            return Ok(definition.clone());
        }
        let source = library
            .catalog
            .sources
            .iter()
            .find(|s| s.source_id == id)
            .ok_or_else(|| invalid(format!("unknown id {id}")))?;
        if source.definition_ids.len() != 1 {
            return Err(invalid(format!(
                "{id}: definition_ids={:?}; blocking_reasons={:?}",
                source.definition_ids, source.blocking_reasons
            )));
        }
        Ok(library.definitions[&source.definition_ids[0]].clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the preserved genuine 189-factor campaign selection"]
    fn research_partitioned_roster_real() {
        let path = std::env::var_os("ALFARS_TEST_PARTITION_SELECTION").unwrap();
        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let selected = saved["selected"].as_array().unwrap();
        assert_eq!(selected.len(), 189);
        let library = library().unwrap();
        let registry = OperatorRegistry::platform();
        let mut recursive = 0;
        let geometry: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join(".artifacts/research/full-period/ranked-union-geometry.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let dates = geometry["unique_calendar_dates"].as_u64().unwrap() as usize;
        let assets = geometry["union_symbols"].as_u64().unwrap() as usize;
        let env = alfars_data::from_config(&std::path::PathBuf::from(
            std::env::var_os("ALFARS_TEST_RANKED_CATALOG_CONFIG").unwrap(),
        ))
        .unwrap();
        let dataset = env.registry.resolve("stock_daily").unwrap();
        let mut maximum = 0;
        for item in selected {
            let definition = &library.definitions[item["definition_id"].as_str().unwrap()];
            let base =
                alfars_expr::parse_checked_program(&definition.expression, &registry).unwrap();
            let direction: FactorDirection =
                serde_json::from_value(item["direction"].clone()).unwrap();
            let expression =
                super::super::scheduler::factor_direction_expression(base, direction, &registry)
                    .unwrap();
            alfars_expr::eval::ScalarPartition::new(
                &expression,
                &registry,
                definition.warmup.minimum_observations,
                definition.warmup.all_available_history,
            )
            .unwrap_or_else(|error| panic!("{}: {error:?}", definition.name));
            recursive += usize::from(definition.warmup.all_available_history);
            let candidate = definition_candidate(
                definition,
                dataset,
                "CN",
                "free_cap_top(4000)",
                direction,
                "allocation-verification",
            )
            .unwrap();
            let allocation =
                super::super::strat_lgbm_research::library::partitioned_feature_allocation;
            let (_, exact) = allocation(
                &candidate,
                &expression,
                &registry,
                dates,
                assets,
                0,
                u64::MAX,
                None,
            )
            .unwrap();
            assert_eq!(
                allocation(
                    &candidate,
                    &expression,
                    &registry,
                    dates,
                    assets,
                    0,
                    exact,
                    None
                )
                .unwrap()
                .1,
                exact
            );
            assert!(
                allocation(
                    &candidate,
                    &expression,
                    &registry,
                    dates,
                    assets,
                    0,
                    exact - 1,
                    None
                )
                .is_err()
            );
            maximum = maximum.max(exact);
        }
        assert_eq!(recursive, 13);
        println!(
            "PARTITION_ROSTER selected=189 recursive_full_history={recursive} exact_and_short_caps=true dates={dates} assets={assets} maximum_feature_only_bytes={maximum} geometry=historical_retained_not_corrected_admission financial_values=not_evaluated"
        );
    }

    #[test]
    fn factor_library_candidate_real_config() {
        use alfars_audit::{AuditEngine, SignerHandle};
        use alfars_core::ids::StorageHandle;
        use alfars_core::time::{FrozenClock, Timestamp};
        use alfars_persistence::PersistenceStore;

        let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
            .lock()
            .unwrap();
        let (mut env, universe, _) =
            alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
        let market_handle = env.registry.resolve("daily").unwrap();
        let mut descriptor = env.registry.descriptor(&market_handle).clone();
        descriptor.name = "factor_daily".into();
        let factor_handle = env.registry.register(descriptor.clone()).unwrap();
        assert_ne!(market_handle, factor_handle);
        env.dataset_sources
            .insert("factor_daily".into(), "local_daily".into());
        env.routes.insert("1d".into(), "factor_daily".into());
        let clock = Box::new(FrozenClock::new(Timestamp::from_micros(1_000_000)));
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(1));
        let mut lab = AlfarsLab::new(
            clock,
            PersistenceStore::new(StorageHandle(1), "library-candidate".into()),
            audit,
        );
        lab.save_universes(&BTreeMap::from([(universe.name.clone(), universe)]))
            .unwrap();
        lab.bind_data_env(env);
        let library = library().unwrap();
        let definition = library
            .definitions
            .values()
            .find(|d| d.name == "technical.alpha41:root")
            .unwrap();
        let id = &definition.definition_id;
        let candidate = lab
            .factor_library_candidate(id, "csi300", FactorDirection::Long)
            .unwrap();
        assert_eq!(candidate.evidence.dependency_data, vec![factor_handle]);
        assert_eq!(candidate.evidence.author, "alfars.factor-library");
        assert_eq!(candidate.expression, definition.expression);
        assert_eq!(candidate.tags, definition.source_ids);
        assert_eq!(lab.epoch_snapshot(), None);
        for source in &library.catalog.sources {
            if source.definition_ids == [id.clone()]
                && source.readiness == DefinitionReadiness::Ready
            {
                assert_eq!(
                    lab.factor_library_candidate(
                        &source.source_id,
                        "csi300",
                        FactorDirection::Long
                    )
                    .unwrap(),
                    candidate
                );
            }
            if source.readiness != DefinitionReadiness::Ready {
                assert!(
                    lab.factor_library_candidate(
                        &source.source_id,
                        "csi300",
                        FactorDirection::Long
                    )
                    .is_err()
                );
                for blocked_id in &source.definition_ids {
                    assert!(
                        lab.factor_library_candidate(blocked_id, "csi300", FactorDirection::Long)
                            .is_err()
                    );
                }
            } else if source.definition_ids.len() > 1 {
                assert!(
                    lab.factor_library_candidate(
                        &source.source_id,
                        "csi300",
                        FactorDirection::Long
                    )
                    .is_err()
                );
            }
        }
        for (published, allowed, forbidden) in [
            (
                LibraryDirection::Positive,
                FactorDirection::Long,
                FactorDirection::Reverse,
            ),
            (
                LibraryDirection::Negative,
                FactorDirection::Reverse,
                FactorDirection::Long,
            ),
        ] {
            let fixed = library
                .definitions
                .values()
                .find(|d| d.direction == published)
                .unwrap();
            assert!(
                lab.factor_library_candidate(&fixed.definition_id, "csi300", allowed)
                    .is_ok()
            );
            assert!(
                lab.factor_library_candidate(&fixed.definition_id, "csi300", forbidden)
                    .is_err()
            );
        }
        assert!(
            lab.factor_library_candidate(id, "csi300", FactorDirection::Reverse)
                .is_ok()
        );
        assert!(
            lab.factor_library_candidate("unknown", "csi300", FactorDirection::Long)
                .is_err()
        );
        assert!(
            lab.factor_library_candidate(id, "undefined", FactorDirection::Long)
                .is_err()
        );

        // Compare the shared builder with the retained pre-refactor onboarding wire.
        let shared = definition_candidate(
            definition,
            market_handle,
            "CN",
            "csi300",
            FactorDirection::Reverse,
            "profile-actor",
        )
        .unwrap();
        let legacy = serde_json::json!({
            "name": format!("{}:Reverse", definition.name), "tags": definition.source_ids,
            "expression": definition.expression, "market": "CN", "universe": "csi300",
            "direction": "Reverse", "supersedes": null, "revision_reason": null,
            "evidence": {
                "definition_doc": format!("{}#{}", library.catalog.library_version, definition.definition_id),
                "inspection_report": serde_json::to_string(&definition.validation).unwrap(),
                "code_id": alfars_core::provenance::git_hash(),
                "dependency_data": [market_handle], "version": definition.definition_id,
                "author": "profile-actor"
            }
        });
        assert_eq!(serde_json::to_value(shared).unwrap(), legacy);

        let rejection = |lab: &AlfarsLab, expected: &str| {
            let error = lab
                .factor_library_candidate(id, "csi300", FactorDirection::Long)
                .unwrap_err();
            assert!(format!("{error:?}").contains(expected), "{error:?}");
        };
        lab.data_env.as_mut().unwrap().env.routes.remove("1d");
        rejection(&lab, "missing 1d factor route");
        lab.data_env
            .as_mut()
            .unwrap()
            .env
            .routes
            .insert("1d".into(), "unknown".into());
        rejection(&lab, "factor route");
        lab.data_env
            .as_mut()
            .unwrap()
            .env
            .routes
            .insert("1d".into(), "factor_daily".into());
        lab.data_env
            .as_mut()
            .unwrap()
            .env
            .dataset_sources
            .remove("factor_daily");
        rejection(&lab, "no physical source");
        lab.data_env
            .as_mut()
            .unwrap()
            .env
            .dataset_sources
            .insert("factor_daily".into(), "not-tushare".into());
        rejection(&lab, "must use TuShare");
        for (suffix, expected) in [("field", "does not supply high"), ("unit", "expected CNY")] {
            // Adversarial contract metadata; genuine observations are never altered.
            let mut bad = descriptor.clone();
            bad.name = format!("bad_{suffix}");
            if suffix == "field" {
                bad.contract.fields.retain(|f| f.name.as_str() != "high");
            } else {
                bad.contract
                    .fields
                    .iter_mut()
                    .find(|f| f.name.as_str() == "high")
                    .unwrap()
                    .unit = "USD".into();
            }
            let env = &mut lab.data_env.as_mut().unwrap().env;
            env.dataset_sources
                .insert(bad.name.clone(), "local_daily".into());
            env.routes.insert("1d".into(), bad.name.clone());
            env.registry.register(bad).unwrap();
            rejection(&lab, expected);
        }
        lab.data_env = None;
        rejection(&lab, "configured Data is required");
    }

    #[test]
    fn factor_library_onboarding_scalar_allocation_full_roster() {
        let library = load_library().unwrap();
        let operators = OperatorRegistry::platform();
        let ready_ids = library
            .catalog
            .sources
            .iter()
            .filter(|source| source.readiness == DefinitionReadiness::Ready)
            .flat_map(|source| source.definition_ids.iter())
            .collect::<BTreeSet<_>>();
        // Dimensions and retained bytes from the genuine 2026-09-24 public
        // plan d5cbfb396811a8aa7708cbadaa584eb3fd5109d1f5dd3181af2ee3c8c9f9446d.
        // This is an allocation-only regression, not fabricated observations.
        let (dates, instruments, retained, cap) = (5199, 949, 737_224_548, 4_294_967_296);
        let mut maximum = (0, String::new());
        let mut old_over_cap = 0;
        let mut checked = 0;
        for id in ready_ids {
            let definition = &library.definitions[id];
            let expression =
                alfars_expr::parse_checked_program(&definition.expression, &operators).unwrap();
            let bytes = crate::scheduler::onboarding_expression_allocation(
                &expression,
                dates,
                instruments,
                retained,
                cap,
            )
            .unwrap_or_else(|error| panic!("{}: {error:?}", definition.name));
            if bytes > maximum.0 {
                maximum = (bytes, definition.name.clone());
            }
            let old_bytes = (dates * instruments) as u64
                * ((expression.structural().unique_nodes() as u64 + 8) * 8
                    + expression.referenced_fields().len() as u64
                        * (std::mem::size_of::<f64>()
                            + std::mem::size_of::<
                                Option<alfars_contracts::market::missing::MissingReason>,
                            >()) as u64
                    + 64)
                + retained;
            old_over_cap += usize::from(old_bytes > cap);
            assert_eq!(
                crate::scheduler::onboarding_expression_allocation(
                    &expression,
                    dates,
                    instruments,
                    retained,
                    bytes,
                )
                .unwrap(),
                bytes
            );
            for (d, n, r, c) in [
                (dates, instruments, retained, bytes - 1),
                (usize::MAX, instruments, retained, u64::MAX),
                (dates, instruments, u64::MAX, u64::MAX),
            ] {
                assert!(matches!(
                    crate::scheduler::onboarding_expression_allocation(&expression, d, n, r, c,),
                    Err(LabError::ResourceLimit { .. })
                ));
            }
            checked += 1;
        }
        assert_eq!(checked, 585);
        println!(
            "ready definitions={checked}, old formula over cap={old_over_cap}, maximum scalar-stage allowance={} bytes ({})",
            maximum.0, maximum.1
        );
    }

    #[test]
    fn factor_library_binding_native_numerical_boundaries() {
        use alfars_contracts::domain_ids::expr::FactorId;
        use alfars_core::time::{Date, DateRange, ProdCtx, VisibilityCtx};
        use alfars_data::{FieldName, PanelPriceBasis};
        use alfars_expr::{EvalEngine, ExprInput, PreparedEvalRequest};
        let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
            .lock()
            .unwrap();
        let (mut env, universe, _) =
            alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
        let required = [("close", "CNY"), ("vwap", "CNY"), ("volume", "shares")]
            .into_iter()
            .map(|(name, unit)| (name.to_string(), unit.to_string()))
            .collect();
        let window = DateRange::new(
            Date::from_civil(2023, 1, 3).unwrap(),
            Date::from_civil(2024, 2, 8).unwrap(),
        )
        .unwrap();
        let cap = 4 * 1024 * 1024 * 1024;
        let coverage = env
            .daily_factor_coverage(&universe, &required, window, cap)
            .unwrap();
        let inputs = env
            .materialize_daily_factor_inputs(
                &coverage,
                &required,
                window,
                env.bound_calendar().unwrap().lineage().published_at(),
                &VisibilityCtx::Prod(ProdCtx),
                cap,
            )
            .unwrap();
        let operators = OperatorRegistry::platform();
        let run = |expression: &str| {
            let panel = inputs
                .panel(
                    &env,
                    &[
                        FieldName::new("close"),
                        FieldName::new("vwap"),
                        FieldName::new("volume"),
                    ],
                    PanelPriceBasis::Raw,
                    true,
                    cap - inputs.retained_allocation_bytes,
                )
                .unwrap();
            let request = PreparedEvalRequest::new(
                FactorId::from_persisted(1).unwrap(),
                alfars_expr::parse_checked_program(expression, &operators).unwrap(),
                vec![ExprInput::panel(panel)],
                "CN".into(),
                None,
                Some(alfars_expr::eval::Participation {
                    members: inputs.participation.clone(),
                    min_count: 0,
                    fingerprint: inputs.mask_fingerprint.clone(),
                }),
                &operators,
            )
            .unwrap();
            EvalEngine::new(&operators)
                .evaluate_batch(&request)
                .unwrap()
        };
        let exponent = run("ts_delta(1d:close,5)");
        let library = load_library().unwrap();
        let mut witnesses = Vec::new();
        for (name, output) in [
            ("technical.alpha81:root", "product"),
            (
                "technical.alpha84:root",
                "ts_rank(1d:vwap-ts_max(1d:vwap,15),21)",
            ),
            ("technical.alpha017:root", "s0005_cs_rank"),
        ] {
            let definition = library
                .definitions
                .values()
                .find(|d| d.name == name)
                .unwrap();
            let program = definition
                .expression
                .rsplit_once([';', '\n'])
                .map(|(prefix, _)| format!("{prefix};{output}"));
            // Alpha84 has a single expression rather than a named program.
            let value = run(program.as_deref().unwrap_or(output));
            let mut count = 0;
            let mut mature_count = 0;
            let mut first = None;
            for (index, &base) in value.values().iter().enumerate() {
                let row = index / inputs.instruments().len();
                let column = index % inputs.instruments().len();
                let power = exponent.values()[index];
                let invalid = if name.contains("alpha81:") {
                    base == 0.0
                } else {
                    base.is_finite() && power.is_finite() && base.powf(power).is_infinite()
                };
                if invalid {
                    count += 1;
                    if row + 1 < definition.warmup.minimum_observations as usize {
                        continue;
                    }
                    mature_count += 1;
                    first.get_or_insert_with(|| serde_json::json!({"date": inputs.dates()[row],
                        "instrument": coverage.symbols.iter().find(|symbol|
                            alfars_data::storage::sources::stable_instrument_id(symbol) == inputs.instruments()[column]).unwrap(),
                        "base": base, "exponent": power}));
                }
            }
            assert!(
                mature_count > 0,
                "expected genuine mature numerical boundary for {name}"
            );
            witnesses.push(serde_json::json!({"name": name, "affected_cells": count,
                "mature_affected_cells": mature_count,
                "operation": if name.contains("alpha81:") { "log" } else { "pow" }, "first": first}));
        }
        std::fs::write(
            "target/factor-library-numerical-boundaries.json",
            serde_json::to_vec_pretty(&witnesses).unwrap(),
        )
        .unwrap();
        println!("{}", serde_json::to_string(&witnesses).unwrap());
    }

    #[test]
    #[ignore = "full daily definition execution on genuine pre-holdout CSI 300 observations"]
    fn factor_library_binding_all_definitions_real_execution() {
        use alfars_contracts::domain_ids::expr::FactorId;
        use alfars_core::time::{Date, DateRange, ProdCtx, VisibilityCtx};
        use alfars_data::{FieldName, PanelPriceBasis};
        use alfars_expr::{EvalEngine, ExprInput, PreparedEvalRequest};
        let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
            .lock()
            .unwrap();
        let (mut env, universe, _) =
            alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
        let library = load_library().unwrap();
        let ready_ids = library
            .catalog
            .sources
            .iter()
            .filter(|source| source.readiness == DefinitionReadiness::Ready)
            .flat_map(|source| source.definition_ids.iter())
            .collect::<BTreeSet<_>>();
        let definitions = library
            .definitions
            .values()
            .filter(|definition| ready_ids.contains(&definition.definition_id))
            .collect::<Vec<_>>();
        let required = library
            .definitions
            .values()
            .flat_map(|definition| {
                definition.required_fields.iter().map(|field| {
                    (
                        field.name.trim_start_matches("1d:").to_string(),
                        field.unit.clone(),
                    )
                })
            })
            .collect::<BTreeMap<_, _>>();
        let window = DateRange::new(
            Date::from_civil(2023, 1, 3).unwrap(),
            Date::from_civil(2024, 2, 8).unwrap(),
        )
        .unwrap();
        let cap = 4 * 1024 * 1024 * 1024;
        let coverage = env
            .daily_factor_coverage(&universe, &required, window, cap)
            .unwrap();
        let as_of = env.bound_calendar().unwrap().lineage().published_at();
        let inputs = env
            .materialize_daily_factor_inputs(
                &coverage,
                &required,
                window,
                as_of,
                &VisibilityCtx::Prod(ProdCtx),
                cap,
            )
            .unwrap();
        let operators = OperatorRegistry::platform();
        let mut results = Vec::new();
        let mut failures = Vec::new();
        for (ordinal, definition) in definitions.iter().enumerate() {
            let expression =
                alfars_expr::parse_checked_program(&definition.expression, &operators).unwrap();
            let fields = definition
                .required_fields
                .iter()
                .map(|field| FieldName::new(field.name.trim_start_matches("1d:")))
                .collect::<Vec<_>>();
            let panel = inputs
                .panel(
                    &env,
                    &fields,
                    PanelPriceBasis::Raw,
                    true,
                    cap - inputs.retained_allocation_bytes,
                )
                .unwrap();
            let request = PreparedEvalRequest::new(
                FactorId::from_persisted(1).unwrap(),
                expression,
                vec![ExprInput::panel(panel)],
                "CN".into(),
                None,
                Some(alfars_expr::eval::Participation {
                    members: inputs.participation.clone(),
                    min_count: 0,
                    fingerprint: inputs.mask_fingerprint.clone(),
                }),
                &operators,
            )
            .unwrap();
            match EvalEngine::new(&operators).evaluate_batch(&request) {
                Ok(value) => {
                    assert_eq!(value.dates(), inputs.dates());
                    assert_eq!(value.instruments(), inputs.instruments());
                    let observed = value
                        .values()
                        .iter()
                        .zip(value.missing())
                        .filter(|(value, reason)| reason.is_none() && value.is_finite())
                        .count();
                    results.push(
                        serde_json::json!({"definition_id": definition.definition_id,
                        "name": definition.name, "observed_cells": observed,
                        "unavailable_cells": value.values().len() - observed}),
                    );
                }
                Err(error) => failures.push(format!("{}: {error:?}", definition.name)),
            }
            if (ordinal + 1) % 25 == 0 {
                println!(
                    "real definitions executed: {} / {}",
                    ordinal + 1,
                    definitions.len()
                );
            }
        }
        std::fs::write(
            "target/factor-library-real-execution.json",
            serde_json::to_vec(
                &serde_json::json!({"window": window, "dates": inputs.dates().len(),
                "instruments": inputs.instruments().len(), "results": results, "errors": failures}),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(failures.is_empty(), "{}", failures.join("\n"));
        assert_eq!(results.len(), definitions.len());
        println!(
            "real definition execution: {} succeeded, {} unavailable throughout",
            results.len(),
            results
                .iter()
                .filter(|row| row["observed_cells"] == 0)
                .count()
        );
    }

    #[test]
    fn factor_library_alpha190_policy_identity() {
        // Regression anchor: original asset at 0ce58f3740c39d9088ec76cf9c27363e7db22a72
        // and its 498-definition plan f81cc3de55d92defc34017f3e2edea57ea0927667de3423c20498cfeae02f14f.
        // These identity receipts do not establish numerical correctness.
        const SOURCE_ID: &str =
            "case-v1-1022113ca3ed2423540e6ad6e26914ca7e4e86b4d29fd4c7c3083dbf1fb35b32";
        const OLD_ID: &str =
            "daily-v1-6078fcdc849b19f8fb8ef423e693be91396f60ac8b9cd173ed7043aecd7b1883";
        let asset: Asset = serde_json::from_str(ASSET).unwrap();
        let source = asset
            .sources
            .iter()
            .find(|source| source.source_id == SOURCE_ID)
            .unwrap();
        assert_eq!(
            (&*source.source_file, source.source_ordinal),
            ("technical.md", 392)
        );
        assert_eq!(source.definitions.len(), 1);
        assert!(source.numerically_qualified);
        assert!(source.validation["receipt_profile_scope"].contains("not verification"));
        let raw = &source.definitions[0];
        let original_source = raw.source_profile["source_expression"].as_str().unwrap();
        let original_policy = raw.source_profile["source_numerical_policy"]
            .as_str()
            .unwrap();
        assert_eq!(original_policy, "source_original_no_added_epsilon");
        assert_eq!(
            format!("{:x}", Sha256::digest(original_source.as_bytes())),
            "5dc08baca3fccb749fa9497ce81ae4edbb3e4cc8c46a518420bb90487735a9ad"
        );
        assert_eq!(raw.numerical_policy, "alpha190_nonpositive_log_missing_v1");
        assert_eq!(
            raw.operator_profile,
            "alpha190_primary_asymmetric_delay1_complete20_v1"
        );
        assert!(raw.parameters.is_empty());
        assert_eq!(raw.price_basis, "backward_adjusted_cumulative");
        assert_eq!(raw.direction, LibraryDirection::Both);
        assert_eq!(raw.warmup.minimum_observations, None);
        assert!(!raw.warmup.recursive);
        assert_eq!(
            raw.required_fields,
            vec![LibraryField {
                name: "1d:close".into(),
                unit: "CNY".into(),
            }]
        );
        let operators = OperatorRegistry::platform();
        let original = alfars_expr::parse_checked_program(original_source, &operators).unwrap();
        let installed =
            checked_definition(raw, &operators, alfars_core::time::Frequency::D1).unwrap();
        let original_warmup = warmup(&original).unwrap();
        assert_eq!(original_warmup, warmup(&installed).unwrap());
        assert_ne!(original.key(), installed.key());
        // Recompute the original pre-CR-202 ID from the preserved raw expression and
        // historical "raw" price_basis, using the installed identity contract.
        let original_identity = serde_json::to_vec(&(
            original.key().0.as_str(),
            &raw.parameters,
            &raw.operator_profile,
            &raw.required_fields,
            "raw",
            original_policy,
            &original_warmup,
        ))
        .unwrap();
        assert_eq!(
            format!("daily-v1-{:x}", Sha256::digest(original_identity)),
            OLD_ID
        );

        let library = load_library().unwrap();
        assert_eq!(library.catalog.library_version, "daily-public-curated-v1");
        assert_eq!(library.catalog.counts.sources, 41);
        assert_eq!(library.catalog.counts.unique_definitions, 41);
        let installed_source = library
            .catalog
            .sources
            .iter()
            .find(|source| source.source_id == SOURCE_ID)
            .unwrap();
        assert_eq!(installed_source.readiness, DefinitionReadiness::Ready);
        let [new_id] = installed_source.definition_ids.as_slice() else {
            panic!("Alpha190 must retain one definition");
        };
        assert_ne!(new_id, OLD_ID);
        assert!(!library.definitions.contains_key(OLD_ID));
        let runnable = library
            .catalog
            .sources
            .iter()
            .filter(|source| {
                source.readiness == DefinitionReadiness::Ready && source.frequency == "D1"
            })
            .flat_map(|source| source.definition_ids.iter().cloned())
            .collect::<BTreeSet<_>>();
        assert_eq!(runnable.len(), 38);
    }

    #[test]
    fn factor_library_inventory_checked_definitions() {
        let asset: Asset = serde_json::from_str(ASSET).unwrap();
        let operators = OperatorRegistry::platform();
        let mut errors = Vec::new();
        for source in &asset.sources {
            let expected_frequency = match source.frequency.as_str() {
                "Q1" | "1Q" => alfars_core::time::Frequency::Q1,
                _ => alfars_core::time::Frequency::D1,
            };
            for definition in &source.definitions {
                match checked_definition(definition, &operators, expected_frequency) {
                    Ok(checked) => {
                        if let Err(error) = warmup(&checked) {
                            errors.push(format!("{}: {error}", definition.name));
                        }
                    }
                    Err(error) => errors.push(error),
                }
            }
        }
        assert!(errors.is_empty(), "{}", errors.join("\n"));
    }

    #[test]
    fn factor_library_inventory_all_sources_accounted() {
        let library = load_library().unwrap();
        println!(
            "{}",
            serde_json::to_string(&library.catalog.counts).unwrap()
        );
        println!(
            "maximum finite warmup: {:?}",
            library
                .definitions
                .values()
                .max_by_key(|definition| definition.warmup.minimum_observations)
                .map(|definition| (&definition.name, &definition.warmup))
        );
        assert_eq!(library.catalog.counts.sources, 41);
        assert_eq!(library.catalog.counts.unique_definitions, 41);
        let runnable = library
            .catalog
            .sources
            .iter()
            .filter(|source| source.readiness == DefinitionReadiness::Ready)
            .flat_map(|source| source.definition_ids.iter())
            .collect::<BTreeSet<_>>();
        assert_eq!(runnable.len(), 38);
        for ordinal in [160, 162, 266] {
            let source = library
                .catalog
                .sources
                .iter()
                .find(|source| {
                    source.source_file == "technical.md" && source.source_ordinal == ordinal
                })
                .unwrap();
            assert_eq!(source.readiness, DefinitionReadiness::Blocked);
            assert_eq!(source.definition_ids.len(), 1);
            assert!(!runnable.contains(&source.definition_ids[0]));
            assert!(source.numerically_qualified);
            assert!(source.validation.contains_key("production_execution"));
        }
        for source in &library.catalog.sources {
            for id in &source.definition_ids {
                assert!(
                    library.definitions[id]
                        .source_ids
                        .contains(&source.source_id)
                );
            }
        }
    }
}
