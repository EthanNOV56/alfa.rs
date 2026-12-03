//! CR-162: authentic research metadata, without an admission cohort.
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

use serde::{Deserialize, Serialize};

use super::factor_library::{DefinitionReadiness, LibraryDirection};
use super::factor_onboarding::{FrozenOnboarding, load_plan};
use super::factor_warehouse::OwnerBytesEncoder;
use super::{AlfarsLab, FactorCandidateSpec, LabError};
use alfars_core::resource::{
    AllocationLedger, BoundedJsonLimits, BoundedJsonValue, canonical_json_exact_len,
    canonical_json_to_vec, parse_bounded_json,
};
use alfars_core::temporal::{Date, DateRange, TradingDate};
use alfars_data::factor_coverage::DailyFactorCoverage;
use alfars_data::universe::UniverseDefinition;
use alfars_expr::{FactorCandidateId, FactorDirection, FactorReleaseId};
use alfars_persistence::{ArtifactWriteContext, FactorWarehouseStore, WarehouseForeignId};

const PREFIX: &str = "catalog-research-v1-";
const KIND: &str = "strat-catalog-research";
const VERSION: &str = "strat-catalog-research-1";
const ORIGIN: &str = "experimental_unadmitted_catalog";
// Same metadata envelope deducted by the catalog numerical consumer.
const METADATA_ALLOWANCE: usize = 32 * 1024 * 1024;

#[cfg(test)]
#[path = "strat_catalog_source_real.rs"]
mod real;

fn invalid(detail: impl std::fmt::Display) -> LabError {
    LabError::Strat(alfars_strat::StratError::InvalidRequest {
        detail: format!("catalog research declaration: {detail}"),
    })
}

fn resource(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("catalog research declaration: {detail}"),
    }
}

fn hash(value: &impl Serialize) -> Result<String, LabError> {
    let mut sink = alfars_core::resource::Sha256Sink::new();
    serde_json::to_writer(&mut sink, value).map_err(invalid)?;
    Ok(sink.finish().1.iter().map(|b| format!("{b:02x}")).collect())
}

// Schema-specific capacity preflight, before derive-based decoding. Vec growth
// is bounded by max(4, 2*n) slots. Struct inline fields are included in their
// owning root/array/map element; string backing and BTreeMap nodes are separate.
// Unknown array fields reject rather than silently acquiring an unbudgeted type.
fn admit_catalog_shape(
    value: &BoundedJsonValue,
    field: &str,
    ledger: &mut AllocationLedger,
) -> Result<(), LabError> {
    let charge = |ledger: &mut AllocationLedger, n: usize, size: usize| {
        let bytes = n
            .checked_mul(size)
            .ok_or_else(|| resource("metadata overflow"))?;
        ledger
            .charge_capacity("catalog typed metadata", bytes)
            .map_err(resource)
    };
    match value {
        BoundedJsonValue::String(s) => {
            charge(ledger, 2, s.capacity())?;
            charge(ledger, 1, size_of::<String>())?;
        }
        BoundedJsonValue::Array(values) => {
            if field == "profiles" {
                if values.len() != 2 {
                    return Err(invalid("code-history profiles require exactly two entries"));
                }
                // The fixed Pair array is inline in FrozenCatalog's snapshot;
                // only its children's backing storage needs the usual charges.
                for child in values {
                    admit_catalog_shape(child, "", ledger)?;
                }
                return Ok(());
            }
            let size = match field {
                "candidates" => size_of::<CatalogCandidate>(),
                "specifications" => size_of::<FactorCandidateSpec>(),
                "days" => size_of::<alfars_data::factor_coverage::DailyCoverageDay>(),
                "terms" => size_of::<alfars_data::ShareExchangeTerms>(),
                "dependency_data" => size_of::<alfars_data::DatasetHandle>(),
                "documents" => size_of::<(String, String)>(),
                "definition_ids"
                | "source_ids"
                | "symbols"
                | "excludes"
                | "tags"
                | "issues"
                | "supporting_source_urls"
                | "" => size_of::<String>(),
                _ => return Err(invalid("unknown metadata sequence")),
            };
            if !values.is_empty() {
                let slots = values
                    .len()
                    .checked_mul(2)
                    .ok_or_else(|| resource("metadata overflow"))?
                    .max(4);
                charge(ledger, slots, size)?;
            }
            for child in values {
                admit_catalog_shape(child, "", ledger)?;
            }
        }
        BoundedJsonValue::Object(entries) => {
            if field == "security_code_history" {
                // Conservative transient escrow for ContextWire's union/error
                // paths, issuer construction and fingerprint validation. This
                // overlaps existing root/string charges deliberately; it is
                // workspace, not another retained snapshot owner. Keep it
                // live through typed decode and the canonical check.
                ledger
                    .charge_capacity(
                        "catalog code-history decode workspace",
                        alfars_data::SNAPSHOT_DECODE_BYTES,
                    )
                    .map_err(resource)?;
            }
            let map_value = match field {
                "fields" => Some(size_of::<alfars_data::factor_coverage::DailyFieldCoverage>()),
                "observed_fields" => Some(size_of::<u64>()),
                "ingredients" | "observation_versions" | "source_identity" => {
                    Some(size_of::<String>())
                }
                _ => None,
            };
            if let Some(size) = map_value {
                charge(
                    ledger,
                    entries.len(),
                    2 * (size_of::<String>() + size + 3 * size_of::<usize>()),
                )?;
            }
            for (key, child) in entries.entries() {
                charge(ledger, 2, key.capacity())?;
                charge(ledger, 1, size_of::<String>())?;
                admit_catalog_shape(child, key, ledger)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn decode_catalog(bytes: &[u8], retained: usize) -> Result<FrozenCatalog, LabError> {
    let mut ledger = AllocationLedger::new(METADATA_ALLOWANCE);
    ledger
        .charge_capacity("catalog retained metadata", retained)
        .map_err(resource)?;
    ledger
        .charge_capacity("catalog encoded metadata", bytes.len())
        .map_err(resource)?;
    let scalar = bytes.len().max(1);
    let proxy = parse_bounded_json(
        bytes,
        BoundedJsonLimits {
            max_input_bytes: METADATA_ALLOWANCE,
            max_depth: 128,
            max_string_bytes: scalar,
            max_number_bytes: scalar,
            max_container_entries: scalar,
            max_total_entries: scalar,
            max_total_values: scalar,
        },
        &mut ledger,
    )
    .map_err(resource)?;
    ledger
        .charge_capacity("catalog typed root", size_of::<FrozenCatalog>())
        .map_err(resource)?;
    admit_catalog_shape(&proxy, "", &mut ledger)?;
    // Keep the entire bounded proxy and the admitted typed carrier live while
    // decoding. No proxy release is used to conceal the derive Vec allocation.
    ledger
        .charge_capacity("catalog JSON string scratch", bytes.len())
        .map_err(resource)?;
    let value: FrozenCatalog = serde_json::from_slice(bytes).map_err(invalid)?;
    ledger.release(bytes.len());
    let canonical =
        canonical_json_to_vec(&value, &mut ledger, "catalog canonical check").map_err(resource)?;
    if canonical != bytes {
        return Err(invalid("noncanonical declaration"));
    }
    Ok(value)
}

#[cfg(test)]
pub(super) fn verify_pair_context_metadata(context: &alfars_data::SecurityCodeHistorySnapshot) {
    use alfars_data::{SecurityCodeHistoryIssuerSnapshot, SecurityCodeHistorySnapshot};

    // Only the small, genuine context is encoded. Borrowed arrays alter its
    // metadata shape; no catalog, market observations or owned profile clones
    // are constructed. Each case drops its bytes/proxy/typed owner on return.
    #[derive(Serialize)]
    struct ContextCase<'a> {
        schema_version: &'a str,
        source_name: &'a str,
        run_cutoff_micros: u64,
        profiles: &'a [&'a SecurityCodeHistoryIssuerSnapshot],
        content_fingerprint: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        canonical_symbol: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        unexpected_profiles: Option<&'a [&'a SecurityCodeHistoryIssuerSnapshot]>,
    }

    fn check(
        payload: &impl Serialize,
        context: &SecurityCodeHistorySnapshot,
        rejection: Option<(&str, bool)>,
    ) -> usize {
        const MAX_WIRE: usize = 64 * 1024;
        assert!(canonical_json_exact_len(payload).unwrap() <= MAX_WIRE);
        let mut ledger = AllocationLedger::new(METADATA_ALLOWANCE);
        ledger
            .charge_capacity("borrowed genuine context", context.retained_bytes())
            .unwrap();
        let bytes = canonical_json_to_vec(payload, &mut ledger, "context test wire").unwrap();
        let proxy = parse_bounded_json(
            &bytes,
            BoundedJsonLimits {
                max_input_bytes: MAX_WIRE,
                max_depth: 8,
                max_string_bytes: MAX_WIRE,
                max_number_bytes: 32,
                max_container_entries: 32,
                max_total_entries: 128,
                max_total_values: 128,
            },
            &mut ledger,
        )
        .unwrap();
        ledger
            .charge_capacity(
                "context typed root",
                size_of::<SecurityCodeHistorySnapshot>(),
            )
            .unwrap();
        let mut typed_decode_started = false;
        let decoded = (|| -> Result<SecurityCodeHistorySnapshot, LabError> {
            // This is the production catalog preflight, before the same
            // Snapshot serde decoder used by FrozenCatalog's coverage field.
            admit_catalog_shape(&proxy, "security_code_history", &mut ledger)?;
            ledger
                .charge_capacity("context JSON string scratch", bytes.len())
                .map_err(resource)?;
            typed_decode_started = true;
            serde_json::from_slice(&bytes).map_err(invalid)
        })();
        if let Some((message, expected_typed)) = rejection {
            let detail = format!("{:?}", decoded.unwrap_err());
            assert!(detail.contains(message), "{detail}");
            assert_eq!(typed_decode_started, expected_typed);
        } else {
            assert!(typed_decode_started);
            let decoded = decoded.unwrap();
            assert_eq!(&decoded, context);
            decoded.validate().unwrap();
            let roundtrip =
                canonical_json_to_vec(&decoded, &mut ledger, "context roundtrip").unwrap();
            assert_eq!(roundtrip, bytes);
        }
        ledger.peak()
    }

    assert!(matches!(context, SecurityCodeHistorySnapshot::Pair(_)));
    context.validate().unwrap();
    let profiles = context.profiles();
    let original = [&profiles[0], &profiles[1]];
    let three = [&profiles[0], &profiles[1], &profiles[0]];
    let reversed = [&profiles[1], &profiles[0]];
    let mut peak = check(context, context, None);
    let mut case = ContextCase {
        schema_version: context.schema_version(),
        source_name: context.source_name(),
        run_cutoff_micros: context.run_cutoff_micros(),
        profiles: &original,
        content_fingerprint: context.content_fingerprint(),
        canonical_symbol: None,
        unexpected_profiles: None,
    };
    for malformed in [&original[..0], &original[..1], &three[..]] {
        case.profiles = malformed;
        peak = peak.max(check(
            &case,
            context,
            Some(("profiles require exactly two entries", false)),
        ));
    }
    case.profiles = &original;
    case.unexpected_profiles = Some(&original);
    peak = peak.max(check(
        &case,
        context,
        Some(("unknown metadata sequence", false)),
    ));
    case.unexpected_profiles = None;
    case.canonical_symbol = Some(profiles[0].canonical_symbol());
    peak = peak.max(check(
        &case,
        context,
        Some(("pair wire contains legacy-only fields", true)),
    ));
    case.canonical_symbol = None;
    case.profiles = &reversed;
    peak = peak.max(check(
        &case,
        context,
        Some(("pair schema/source/member order differs", true)),
    ));
    println!(
        "CATALOG_PAIR_METADATA roundtrip=1 preflight_rejections=4 typed_rejections=2 ledger_peak={peak} cap={METADATA_ALLOWANCE}"
    );
}

fn checkpoint(id: &str) -> Result<WarehouseForeignId, LabError> {
    WarehouseForeignId::parse(hash(&(VERSION, id))?).map_err(invalid)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratCatalogPlanSummary {
    pub plan_id: String,
    pub origin: String,
    pub library_version: String,
    pub definition_ids: Vec<String>,
    pub selection_window: DateRange,
    pub calculation_window: DateRange,
    pub universe: UniverseDefinition,
    pub cutoff_fingerprint: String,
    pub source_identity: BTreeMap<String, String>,
    pub source_content_fingerprint: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogCandidate {
    definition_id: String,
    source_ids: Vec<String>,
    direction: FactorDirection,
    candidate_id: FactorCandidateId,
    release_id: FactorReleaseId,
    calculation_window: DateRange,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogExecution {
    bins: usize,
    booksize: f64,
    // Version pins A-27's fixed AlphaBaseline/lag/coordinate/T2 declaration.
    version: String,
    share_exchange: Option<alfars_data::ShareExchangeSnapshot>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FrozenCatalog {
    summary: StratCatalogPlanSummary,
    candidates: Vec<CatalogCandidate>,
    specifications: Vec<FactorCandidateSpec>,
    coverage: DailyFactorCoverage,
    generation: u64,
    source_build_id: String,
    max_task_allocation_bytes: usize,
    execution: CatalogExecution,
}

impl FrozenCatalog {
    fn identity(&self) -> Result<String, LabError> {
        // The copied public ID is excluded from its own canonical digest.
        let s = &self.summary;
        Ok(format!(
            "{PREFIX}{}",
            hash(&(
                VERSION,
                (
                    &s.origin,
                    &s.library_version,
                    &s.definition_ids,
                    s.selection_window,
                    s.calculation_window,
                    &s.universe,
                    &s.cutoff_fingerprint,
                    &s.source_identity,
                    &s.source_content_fingerprint
                ),
                &self.candidates,
                &self.specifications,
                &self.coverage,
                self.generation,
                &self.source_build_id,
                self.max_task_allocation_bytes,
                &self.execution,
            ))?
        ))
    }

    fn validate(&self, id: &str) -> Result<(), LabError> {
        let s = &self.summary;
        let calc_start_bound = Date::from_civil(2005, 4, 29)
            .ok_or_else(|| invalid("invalid catalog start boundary"))?;
        let sel_end_bound =
            Date::from_civil(2020, 1, 1).ok_or_else(|| invalid("invalid catalog end boundary"))?;
        if self.identity()? != id
            || s.plan_id != id
            || s.origin != ORIGIN
            || s.universe != self.coverage.universe
            || s.source_content_fingerprint != self.coverage.content_fingerprint
            || self.candidates.len() != self.specifications.len()
            || self.candidates.len() != s.definition_ids.len()
            || s.definition_ids.is_empty()
            || !s.definition_ids.windows(2).all(|w| w[0] < w[1])
            || self.execution.version != "catalog-t2-alpha-baseline-1"
            || self.execution.bins != 5
            || !self.execution.booksize.is_finite()
            || self.execution.booksize <= 0.0
            || self.max_task_allocation_bytes == 0
            || s.calculation_window.start != calc_start_bound
            || s.calculation_window.end != s.selection_window.end
            || s.selection_window.start < s.calculation_window.start
            || s.selection_window.end >= sel_end_bound
        {
            return Err(invalid(
                "identity, chronology or execution declaration differs",
            ));
        }
        for ((id, declared), spec) in s
            .definition_ids
            .iter()
            .zip(&self.candidates)
            .zip(&self.specifications)
        {
            if id != &declared.definition_id
                || declared.calculation_window != s.calculation_window
                || declared.direction != spec.direction
                || spec.universe != s.universe.name
            {
                return Err(invalid("ordered candidate scope differs"));
            }
        }
        match &self.execution.share_exchange {
            Some(source)
                if s.source_identity
                    .get("share_exchange_fingerprint")
                    .map(String::as_str)
                    == Some(source.fingerprint())
                    && s.source_identity.contains_key("share_exchange_catalog") => {}
            None if !s.source_identity.contains_key("share_exchange_fingerprint")
                && !s.source_identity.contains_key("share_exchange_catalog") => {}
            _ => return Err(invalid("share-exchange declaration differs")),
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub(super) enum CatalogSource {
    Onboarding(Box<FrozenOnboarding>),
    Research(Box<FrozenCatalog>),
}

#[derive(Clone, Copy, Serialize)]
pub(super) enum CatalogInputs<'a> {
    Onboarding(&'a FrozenOnboarding),
    Research(&'a FrozenCatalog),
}

pub(super) struct CatalogCandidateView<'a> {
    pub definition_id: &'a String,
    pub source_ids: &'a Vec<String>,
    pub direction: FactorDirection,
    pub candidate_id: &'a FactorCandidateId,
    pub release_id: &'a FactorReleaseId,
    pub calculation_window: DateRange,
}

impl CatalogSource {
    pub(super) fn inputs(&self) -> CatalogInputs<'_> {
        match self {
            Self::Onboarding(value) => CatalogInputs::Onboarding(value),
            Self::Research(value) => CatalogInputs::Research(value),
        }
    }

    pub(super) fn load(store: &FactorWarehouseStore, id: &str) -> Result<Self, LabError> {
        if !id.starts_with("catalog-") {
            return load_plan(store, id).map(|p| Self::Onboarding(Box::new(p)));
        }
        if !id.starts_with(PREFIX) {
            return Err(invalid("unsupported research source version"));
        }
        let key = checkpoint(id)?;
        let head = store
            .checkpoint(&key)
            .map_err(AlfarsLab::research_persistence_error)?
            .ok_or_else(|| invalid("unknown research source"))?;
        if head.state.artifact_kind != KIND
            || head.state.semantic_version != VERSION
            || head.state.source_fingerprint != key.as_str()
            || !head.artifacts.is_empty()
            || head.state.total_uncompressed_bytes > store.config().max_batch_metadata_bytes as u64
            || head
                .state
                .total_uncompressed_bytes
                .checked_mul(4)
                .is_none_or(|n| n > METADATA_ALLOWANCE as u64)
        {
            return Err(invalid("checkpoint owner, version or size differs"));
        }
        let size = usize::try_from(head.state.total_uncompressed_bytes).map_err(resource)?;
        let mut ledger = AllocationLedger::new(METADATA_ALLOWANCE);
        let mut bytes = Vec::new();
        alfars_core::resource::reserve_vec_exact(
            &mut ledger,
            &mut bytes,
            size,
            "catalog encoded read",
        )
        .map_err(resource)?;
        bytes.resize(size, 0);
        let mut reader = store
            .open_checkpoint_artifact(&head, &head.state.id)
            .map_err(AlfarsLab::research_persistence_error)?;
        reader.read_exact(&mut bytes).map_err(invalid)?;
        if reader.read(&mut [0]).map_err(invalid)? != 0 {
            return Err(invalid("checkpoint length differs"));
        }
        let value = decode_catalog(&bytes, bytes.capacity() - bytes.len())?;
        value.validate(id)?;
        Ok(Self::Research(Box::new(value)))
    }
}

impl<'a> CatalogInputs<'a> {
    pub(super) fn plan_id(self) -> &'a str {
        match self {
            Self::Onboarding(p) => &p.projection.plan_id,
            Self::Research(p) => &p.summary.plan_id,
        }
    }
    pub(super) fn library_version(self) -> &'a str {
        match self {
            Self::Onboarding(p) => &p.projection.library_version,
            Self::Research(p) => &p.summary.library_version,
        }
    }
    pub(super) fn definition_ids(self) -> &'a [String] {
        match self {
            Self::Onboarding(p) => &p.projection.definition_ids,
            Self::Research(p) => &p.summary.definition_ids,
        }
    }
    pub(super) fn selection_window(self) -> DateRange {
        match self {
            Self::Onboarding(p) => p.projection.admission_window,
            Self::Research(p) => p.summary.selection_window,
        }
    }
    pub(super) fn coverage(self) -> &'a DailyFactorCoverage {
        match self {
            Self::Onboarding(p) => &p.coverage,
            Self::Research(p) => &p.coverage,
        }
    }
    pub(super) fn data_dependencies(self) -> &'a BTreeMap<String, String> {
        match self {
            Self::Onboarding(p) => &p.projection.data_dependencies,
            Self::Research(p) => &p.summary.source_identity,
        }
    }
    pub(super) fn cutoff_fingerprint(self) -> &'a str {
        match self {
            Self::Onboarding(p) => &p.cohort.cutoff_fingerprint,
            Self::Research(p) => &p.summary.cutoff_fingerprint,
        }
    }
    pub(super) fn specifications(self) -> &'a [FactorCandidateSpec] {
        match self {
            Self::Onboarding(p) => &p.request.candidates,
            Self::Research(p) => &p.specifications,
        }
    }
    pub(super) fn candidate(self, index: usize) -> CatalogCandidateView<'a> {
        match self {
            Self::Onboarding(p) => {
                let c = &p.projection.candidates[index];
                CatalogCandidateView {
                    definition_id: &c.definition_id,
                    source_ids: &c.source_ids,
                    direction: c.direction,
                    candidate_id: &c.candidate_id,
                    release_id: &c.release_id,
                    calculation_window: c.calculation_window,
                }
            }
            Self::Research(p) => {
                let c = &p.candidates[index];
                CatalogCandidateView {
                    definition_id: &c.definition_id,
                    source_ids: &c.source_ids,
                    direction: c.direction,
                    candidate_id: &c.candidate_id,
                    release_id: &c.release_id,
                    calculation_window: c.calculation_window,
                }
            }
        }
    }
    pub(super) fn candidates(self) -> impl Iterator<Item = CatalogCandidateView<'a>> {
        (0..self.specifications().len()).map(move |i| self.candidate(i))
    }
    pub(super) fn calculation_window(self, id: &str) -> Option<DateRange> {
        match self {
            Self::Onboarding(p) => p.projection.calculation_windows.get(id).copied(),
            Self::Research(p) => p
                .candidates
                .iter()
                .find(|c| c.definition_id == id)
                .map(|c| c.calculation_window),
        }
    }
    pub(super) fn validate_context(self, lab: &AlfarsLab) -> Result<(), LabError> {
        if let Self::Onboarding(p) = self {
            return lab.validate_lgbm_selection_context(p);
        }
        let Self::Research(p) = self else {
            unreachable!()
        };
        p.validate(&p.summary.plan_id)?;
        let context = lab
            .research_ctx()
            .ok_or_else(|| invalid("research cutoff is required"))?;
        let fingerprint = alfars_mine::source::simple_hash(&format!(
            "{:?}|{}",
            context.cutoff(),
            context.generation()
        ))
        .to_string();
        if lab.epoch_load_error.is_some()
            || fingerprint != p.summary.cutoff_fingerprint
            || u64::from(context.generation()) != p.generation
        {
            return Err(LabError::Lookahead {
                detail: "catalog research cutoff or generation differs".into(),
            });
        }
        if lab.factor_catalog(None)?.library_version != p.summary.library_version {
            return Err(invalid("library revision differs"));
        }
        Ok(())
    }
    pub(super) fn execution(self) -> Result<(usize, f64), LabError> {
        match self {
            Self::Onboarding(p) => {
                if AlfarsLab::strict_test_declaration(&p.request)?
                    != p.cohort.test_declaration_fingerprint
                {
                    return Err(invalid(
                        "execution declaration differs from frozen admission",
                    ));
                }
                Ok((p.request.bins, p.request.booksize))
            }
            Self::Research(p) => {
                p.validate(&p.summary.plan_id)?;
                Ok((p.execution.bins, p.execution.booksize))
            }
        }
    }
    pub(super) fn verify_exchange(
        self,
        current: &alfars_data::ShareExchangeSnapshot,
    ) -> Result<(), LabError> {
        if let Self::Research(p) = self
            && p.execution.share_exchange.as_ref().map(|s| s.fingerprint())
                != Some(current.fingerprint())
        {
            return Err(invalid("research share-exchange source changed"));
        }
        Ok(())
    }
}

impl AlfarsLab {
    pub fn plan_strat_catalog(
        &mut self,
        universe: &str,
        selection_window: DateRange,
        ids: Option<Vec<String>>,
        max_task_allocation_bytes: usize,
        share_exchange_catalog: Option<String>,
    ) -> Result<StratCatalogPlanSummary, LabError> {
        let start = Date::from_civil(2005, 4, 29)
            .ok_or_else(|| invalid("invalid catalog start boundary"))?;
        let end_bound =
            Date::from_civil(2020, 1, 1).ok_or_else(|| invalid("invalid catalog end boundary"))?;
        if selection_window.start < start
            || selection_window.end >= end_bound
            || selection_window.start > selection_window.end
        {
            return Err(invalid(
                "selection must lie between 2005-04-29 and 2019-12-31",
            ));
        }
        if max_task_allocation_bytes < 64 * 1024 * 1024 {
            return Err(resource("coverage requires at least 64 MiB"));
        }
        let store = self
            .factor_warehouse
            .clone()
            .ok_or_else(|| invalid("configured warehouse is required"))?;
        let profile = self
            .factor_research_profile
            .as_ref()
            .ok_or_else(|| invalid("configured research profile is required"))?;
        profile.validate()?;
        if profile.bins != 5 {
            return Err(invalid("research execution requires five bins"));
        }
        let booksize = profile.booksize;
        let context = self
            .research_ctx()
            .ok_or_else(|| invalid("research cutoff is required"))?;
        if self.epoch_load_error.is_some()
            || !context
                .cutoff()
                .admits_research_date(TradingDate::from_days(selection_window.end.days() as u64))
        {
            return Err(LabError::Lookahead {
                detail: "catalog selection end is outside the research epoch".into(),
            });
        }
        let generation = u64::from(context.generation());
        let cutoff_fingerprint = alfars_mine::source::simple_hash(&format!(
            "{:?}|{}",
            context.cutoff(),
            context.generation()
        ))
        .to_string();
        let catalog = self.factor_catalog(None)?;
        let ready = catalog
            .sources
            .iter()
            .filter(|s| s.readiness == DefinitionReadiness::Ready)
            .flat_map(|s| s.definition_ids.iter().cloned())
            .collect::<BTreeSet<_>>();
        let selected = match ids {
            // The daily catalog plan binds only D1 definitions. Ready Q1
            // definitions are exposed by the library but need a 1q route and
            // cannot enter a daily factor plan.
            None => catalog
                .sources
                .iter()
                .filter(|source| {
                    source.readiness == DefinitionReadiness::Ready && source.frequency == "D1"
                })
                .flat_map(|source| source.definition_ids.iter().cloned())
                .collect::<BTreeSet<_>>(),
            Some(ids) => {
                let mut selected = BTreeSet::new();
                for id in ids {
                    if let Some(source) = catalog.sources.iter().find(|s| s.source_id == id) {
                        if source.readiness != DefinitionReadiness::Ready {
                            return Err(invalid(format!("{id}: {:?}", source.blocking_reasons)));
                        }
                        selected.extend(source.definition_ids.iter().cloned());
                    } else {
                        selected.insert(self.factor_definition(&id)?.definition_id);
                    }
                }
                selected
            }
        };
        if selected.is_empty() || !selected.is_subset(&ready) {
            return Err(invalid("empty or blocked definition roster"));
        }
        let definitions = selected
            .iter()
            .map(|id| self.factor_definition(id))
            .collect::<Result<Vec<_>, _>>()?;
        let mut required = BTreeMap::new();
        for d in &definitions {
            for f in &d.required_fields {
                let field = f
                    .name
                    .strip_prefix("1d:")
                    .ok_or_else(|| invalid("nondaily field"))?;
                if required
                    .insert(field.to_string(), f.unit.clone())
                    .is_some_and(|old| old != f.unit)
                {
                    return Err(invalid("inconsistent field units"));
                }
            }
        }
        for (field, unit) in [
            ("open", "CNY"),
            ("close", "CNY"),
            ("prev_close", "CNY"),
            ("amount", "CNY"),
            ("volume", "shares"),
            ("vwap", "CNY"),
            ("adj_factor", "1"),
        ] {
            if required
                .insert(field.into(), unit.into())
                .is_some_and(|old| old != unit)
            {
                return Err(invalid("execution field unit differs"));
            }
        }
        let universe = self
            .load_universes()?
            .get(universe)
            .cloned()
            .ok_or_else(|| invalid("define the named universe first"))?;
        let env = &self
            .data_env
            .as_ref()
            .ok_or_else(|| invalid("configured Data is required"))?
            .env;
        let selection = env
            .universe_lake_as_of(Some(super::scheduler::research_panel_query(context)?.0))
            .map_err(invalid)?
            .resolve_selection(&universe)
            .map_err(invalid)?;
        if !selection.bounded_research_supported() {
            return Err(invalid(
                "requires CSI300 or free_cap_top(4000) with a supported listing-age exclusion",
            ));
        }
        let share_exchange = share_exchange_catalog
            .as_ref()
            .map(|name| {
                env.share_exchange_snapshot(
                    name,
                    &super::scheduler::research_share_exchange_query(context)?.1,
                    16 * 1024 * 1024,
                )
                .map_err(|e| super::scheduler::data_resource_error("catalog merger source", e))
            })
            .transpose()?;
        let calculation_window = DateRange::new(start, selection_window.end)
            .ok_or_else(|| invalid("invalid calculation window"))?;
        let preparation_bytes = alfars_core::resource::live_bytes(&(
            &catalog,
            &ready,
            &selected,
            &definitions,
            &required,
            &universe,
            &share_exchange,
        ))
        .map_err(resource)?;
        let coverage_grant = max_task_allocation_bytes
            .checked_sub(preparation_bytes)
            .and_then(|n| n.checked_sub(METADATA_ALLOWANCE))
            .ok_or_else(|| resource("retained preparation owners exceed cap"))?;
        let coverage = env
            .daily_factor_coverage_as_of(
                &universe,
                &required,
                calculation_window,
                coverage_grant as u64,
                super::scheduler::research_panel_query(context)?.0,
            )
            .map_err(|e| super::scheduler::data_resource_error("catalog coverage", e))?;
        if coverage.days.first().map(|d| d.date) != Some(start)
            || coverage.days.last().map(|d| d.date) != Some(selection_window.end)
            || !coverage
                .days
                .iter()
                .any(|d| d.date == selection_window.start)
            || coverage.days.iter().any(|d| !d.raw_available)
        {
            return Err(invalid(
                "genuine calculation history or selection endpoints unavailable",
            ));
        }
        let members = coverage
            .days
            .iter()
            .try_fold(0usize, |n, d| n.checked_add(d.members))
            .ok_or_else(|| resource("membership overflow"))?;
        let data_bytes = alfars_data::factor_inputs::daily_factor_input_allocation(
            coverage.days.len(),
            coverage.symbols.len(),
            required.len(),
            members,
            max_task_allocation_bytes as u64,
        )
        .map_err(|e| super::scheduler::data_resource_error("catalog input sizing", e))?;
        let data_bytes = data_bytes
            .checked_add(
                env.code_history_budget(&coverage.source, 5, max_task_allocation_bytes as u64)
                    .map_err(|e| {
                        super::scheduler::data_resource_error("catalog input context sizing", e)
                    })?,
            )
            .ok_or_else(|| resource("catalog input context allocation overflow"))?;
        if data_bytes
            .checked_add(coverage.largest_partition_allocation_bytes)
            .is_none_or(|n| n > max_task_allocation_bytes as u64)
        {
            return Err(resource("input owners and source partition exceed cap"));
        }
        let mut dependencies = BTreeMap::from([
            ("dataset".into(), coverage.dataset.clone()),
            ("source".into(), coverage.source.clone()),
            ("content".into(), coverage.content_fingerprint.clone()),
            ("calendar".into(), coverage.calendar_fingerprint.clone()),
        ]);
        if let (Some(name), Some(source)) = (share_exchange_catalog, &share_exchange) {
            dependencies.insert("share_exchange_catalog".into(), name);
            dependencies.insert(
                "share_exchange_fingerprint".into(),
                source.fingerprint().into(),
            );
        }
        let mut candidates = Vec::with_capacity(definitions.len());
        let mut specifications = Vec::with_capacity(definitions.len());
        for d in definitions {
            let direction = match d.direction {
                LibraryDirection::Negative => FactorDirection::Reverse,
                _ => FactorDirection::Long,
            };
            let spec =
                self.factor_library_candidate(&d.definition_id, &universe.name, direction)?;
            let reservation = self.reserve_factor_candidate(&spec)?;
            candidates.push(CatalogCandidate {
                definition_id: d.definition_id,
                source_ids: d.source_ids,
                direction,
                candidate_id: reservation.candidate_id,
                release_id: reservation.release_id,
                calculation_window,
            });
            specifications.push(spec);
        }
        let mut frozen = FrozenCatalog {
            summary: StratCatalogPlanSummary {
                plan_id: String::new(),
                origin: ORIGIN.into(),
                library_version: catalog.library_version,
                definition_ids: selected.into_iter().collect(),
                selection_window,
                calculation_window,
                universe,
                cutoff_fingerprint,
                source_identity: dependencies,
                source_content_fingerprint: coverage.content_fingerprint.clone(),
            },
            candidates,
            specifications,
            coverage,
            generation,
            source_build_id: alfars_core::build_info::source_build_id().into(),
            max_task_allocation_bytes,
            execution: CatalogExecution {
                bins: 5,
                booksize,
                version: "catalog-t2-alpha-baseline-1".into(),
                share_exchange,
            },
        };
        frozen.summary.plan_id = frozen.identity()?;
        let inputs = CatalogInputs::Research(&frozen);
        self.catalog_declarations(inputs)?;
        let metadata = alfars_core::resource::live_bytes(&frozen).map_err(resource)?;
        if metadata > store.config().max_batch_metadata_bytes
            || metadata
                .checked_mul(4)
                .is_none_or(|n| n > METADATA_ALLOWANCE)
            || metadata
                .checked_add(data_bytes as usize)
                .and_then(|n| {
                    n.checked_add(frozen.coverage.largest_partition_allocation_bytes as usize)
                })
                .is_none_or(|n| n > max_task_allocation_bytes)
        {
            return Err(resource("declaration metadata and Data exceed cap"));
        }
        let key = checkpoint(&frozen.summary.plan_id)?;
        let _lease = store
            .checkpoint_lease(&key)
            .map_err(Self::research_persistence_error)?;
        if store
            .checkpoint(&key)
            .map_err(Self::research_persistence_error)?
            .is_some()
        {
            let source = CatalogSource::load(&store, &frozen.summary.plan_id)?;
            let CatalogSource::Research(old) = source else {
                unreachable!()
            };
            return Ok(old.summary);
        }
        let encoded = canonical_json_exact_len(&frozen).map_err(resource)?;
        if encoded > store.config().max_batch_metadata_bytes
            || encoded
                .checked_mul(4)
                .is_none_or(|n| n > METADATA_ALLOWANCE)
        {
            return Err(resource(
                "canonical payload and decode overlap exceed metadata allowance",
            ));
        }
        let mut ledger = AllocationLedger::new(METADATA_ALLOWANCE);
        ledger
            .charge_capacity("catalog original metadata", metadata)
            .map_err(resource)?;
        let bytes = canonical_json_to_vec(&frozen, &mut ledger, "catalog encoded publication")
            .map_err(resource)?;
        // A successfully published owner must also fit the exact reopening
        // decoder. This check retains the original owner in the same allowance.
        decode_catalog(&bytes, metadata + bytes.capacity() - bytes.len())?
            .validate(&frozen.summary.plan_id)?;
        let artifact = store
            .put_artifact(
                &OwnerBytesEncoder {
                    kind: KIND,
                    semantic_version: VERSION,
                    source_fingerprint: key.as_str(),
                    bytes: &bytes,
                },
                &ArtifactWriteContext {
                    attempted_at_micros: self.clock.now().micros(),
                    code_git_hash: alfars_core::build_info::git_hash().into(),
                },
            )
            .map_err(Self::research_persistence_error)?;
        store
            .save_checkpoint(&key, None, &artifact, &[])
            .map_err(Self::research_persistence_error)?;
        Ok(frozen.summary)
    }
}
