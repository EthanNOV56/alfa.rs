//! CR-115 installed definitions. Discovery checks Expr identities without a lake.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::Sha256Hasher;
use serde::{Deserialize, Serialize};

use crate::error::LabError;
use alfars_expr::{CheckedExpr, OperatorRegistry, WarmupRequirements};

const ASSET: &str = include_str!("../../../../assets/factor_library/daily-v1.json");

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
            let inferred: WarmupRequirements = checked
                .warmup_requirements(&operators)
                .map_err(|e| format!("warmup inference failed for {}: {e:?}", raw.name))?;
            let warmup = LibraryWarmup {
                minimum_observations: inferred
                    .minimum_observations
                    .max(raw.warmup.minimum_observations.unwrap_or(1)),
                all_available_history: inferred.all_available_history || raw.warmup.recursive,
            };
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
            let id = format!("daily-v1-{}", Sha256Hasher::digest_hex(canonical_identity));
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

pub(crate) fn lookup_definition_warmup(
    version: &str,
    expression: &str,
) -> Result<LibraryWarmup, LabError> {
    let definition = library()?
        .definitions
        .get(version)
        .filter(|definition| definition.expression == expression)
        .ok_or_else(|| invalid("partition warmup requires the bound library definition"))?;
    Ok(definition.warmup.clone())
}

pub(crate) fn check_ready_for_candidate(id: &str) -> Result<LibraryDefinition, LabError> {
    let library = library()?;
    if let Some(source) = library.catalog.sources.iter().find(|s| s.source_id == id)
        && source.readiness != DefinitionReadiness::Ready
    {
        return Err(invalid(format!(
            "{id} is not ready: {:?}",
            source.blocking_reasons
        )));
    }
    let definition = factor_definition(id)?;
    if !library.catalog.sources.iter().any(|source| {
        source.readiness == DefinitionReadiness::Ready
            && source.definition_ids.contains(&definition.definition_id)
    }) {
        return Err(invalid(format!(
            "{id} is not ready; inspect its source blockers"
        )));
    }
    Ok(definition)
}

pub(crate) fn factor_catalog(readiness: Option<&str>) -> Result<LibraryCatalog, LabError> {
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

pub(crate) fn factor_definition(id: &str) -> Result<LibraryDefinition, LabError> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn warmup(checked: &CheckedExpr) -> Result<LibraryWarmup, String> {
        let inferred: WarmupRequirements = checked
            .warmup_requirements(&OperatorRegistry::platform())
            .map_err(|e| format!("warmup inference failed: {e:?}"))?;
        Ok(LibraryWarmup {
            minimum_observations: inferred.minimum_observations.max(1),
            all_available_history: inferred.all_available_history,
        })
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
            Sha256Hasher::digest_hex(original_source.as_bytes()),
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
            format!("daily-v1-{}", Sha256Hasher::digest_hex(original_identity)),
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
