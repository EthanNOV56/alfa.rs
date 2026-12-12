//! Clean core `FactorResearchProfile`, `ChronologicalFold`, and `FactorDateRange`
//! declarations promoted out of legacy `factor_warehouse`/`task_graph` (ADR-023 Seam B4).
//!
//! Preserves bit-for-bit identical serde JSON layout (`#[serde(deny_unknown_fields)]`)
//! and canonical SHA-256 fingerprint tag `b"alfars.factor-research-profile\0"`.

use std::path::{Path, PathBuf};

use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
use alfars_contracts::domain_ids::expr::FactorResearchScopeId;
use alfars_core::time::{Date, DateRange, Frequency, TradingDate};
use alfars_data::storage::sources::tushare::universe::ResolvedUniverseSelection;
use alfars_warehouse::{FactorWarehouseConfig, FalseDiscoveryRateMethod};

use crate::Sha256Hasher;
use crate::error::LabError;

const MAX_CONFIG_BYTES: usize = 1_048_576;

fn profile_error(detail: impl Into<String>) -> LabError {
    LabError::Internal(format!("factor warehouse config: {}", detail.into()))
}

/// Inclusive trading-date span used inside [`ChronologicalFold`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorDateRange {
    pub start: TradingDate,
    pub end: TradingDate,
}

/// Chronological train/validation fold pair inside [`FactorResearchProfile`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChronologicalFold {
    pub train: FactorDateRange,
    pub validation: FactorDateRange,
}

/// Frozen research-family policy, walk-forward fold schedule, and capacity profile
/// governing factor evaluation and distributed mining waves.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorResearchProfile {
    pub family_alias: String,
    pub family_description: String,
    pub market: String,
    pub universe: String,
    pub fdr_method: FalseDiscoveryRateMethod,
    pub fdr_alpha: f64,
    pub minimum_effect: f64,
    pub desired_power: f64,
    pub actor: String,
    pub window: DateRange,
    pub folds: Vec<ChronologicalFold>,
    pub final_holdout: DateRange,
    pub bins: usize,
    pub booksize: f64,
    pub capacity_booksize: f64,
    pub participation_cap: f64,
    pub max_task_allocation_bytes: u64,
    pub deterministic_fingerprint: String,
}

impl FactorResearchProfile {
    pub(crate) fn computed_fingerprint(&self) -> Result<String, LabError> {
        let mut unsigned = self.clone();
        unsigned.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&unsigned)
            .map_err(|error| profile_error(format!("profile encode failed: {error}")))?;
        let mut digest = Sha256Hasher::new();
        digest.update(b"alfars.factor-research-profile\0");
        digest.update((bytes.len() as u64).to_be_bytes());
        digest.update(bytes);
        Ok(digest.finalize_hex())
    }

    /// Validates all numeric bounds, required labels, fold non-emptiness, and
    /// canonical SHA-256 `deterministic_fingerprint` integrity fail-closed.
    pub fn validate(&self) -> Result<(), LabError> {
        if self.family_alias.trim().is_empty()
            || self.family_description.trim().is_empty()
            || self.market != "CN"
            || self.universe.trim().is_empty()
            || self.actor.trim().is_empty()
            || !(self.fdr_alpha.is_finite() && 0.0 < self.fdr_alpha && self.fdr_alpha < 1.0)
            || !(self.minimum_effect.is_finite() && self.minimum_effect > 0.0)
            || !(self.desired_power.is_finite()
                && 0.5 < self.desired_power
                && self.desired_power < 1.0)
            || self.folds.is_empty()
            || self.bins < 2
            || !self.booksize.is_finite()
            || self.booksize <= 0.0
            || !self.capacity_booksize.is_finite()
            || self.capacity_booksize <= 0.0
            || !self.participation_cap.is_finite()
            || self.participation_cap <= 0.0
            || self.max_task_allocation_bytes == 0
            || self.deterministic_fingerprint != self.computed_fingerprint()?
        {
            return Err(profile_error("invalid research profile declaration"));
        }
        Ok(())
    }
}

pub(super) struct CanonicalBytes(Vec<u8>);

impl CanonicalBytes {
    pub(super) fn domain(domain: &[u8]) -> Self {
        Self(domain.to_vec())
    }

    pub(super) fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub(super) fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    pub(super) fn u16(&mut self, value: u16) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    pub(super) fn u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    pub(super) fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    pub(super) fn boolean(&mut self, value: bool) {
        self.0.push(u8::from(value));
    }

    pub(super) fn len(&mut self, value: usize) -> Result<(), String> {
        self.u64(u64::try_from(value).map_err(|_| "canonical length overflow".to_string())?);
        Ok(())
    }

    pub(super) fn string(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.0.extend_from_slice(value.as_bytes());
    }
}

pub(super) fn frequency_tag(frequency: Frequency) -> u16 {
    match frequency {
        Frequency::M1 => 1,
        Frequency::M5 => 2,
        Frequency::M15 => 3,
        Frequency::M30 => 4,
        Frequency::H1 => 5,
        Frequency::D1 => 6,
        Frequency::W1 => 7,
        Frequency::MN1 => 8,
        Frequency::Q1 => 9,
        Frequency::H8 => 10,
    }
}

pub(super) fn canonical_text(value: &str, field: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(format!("{field} must be nonempty"));
    }
    if trimmed.chars().any(|ch| ch == '\0' || ch.is_control()) {
        return Err(format!("{field} contains a control scalar"));
    }
    Ok(trimmed.to_string())
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SharedConfigFile {
    version: u32,
    env: toml::Value,
    instrument: Option<toml::Value>,
    data: toml::Value,
    tushare: Option<toml::Value>,
    paths: Option<toml::Value>,
    mine: Option<toml::Value>,
    factor_warehouse: Option<RawFactorWarehouseConfig>,
    distributed_research: Option<toml::Value>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFactorWarehouseConfig {
    format_version: u16,
    research_namespace: String,
    root: PathBuf,
    max_artifact_bytes: u64,
    max_inline_metadata_bytes: usize,
    max_batch_metadata_bytes: usize,
    max_batch_metadata_rows: usize,
    max_batch_candidates: usize,
    max_query_rows: usize,
    orphan_grace_micros: u64,
    research: RawFactorResearchProfile,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFactorResearchProfile {
    family_alias: String,
    family_description: String,
    market: String,
    universe: String,
    fdr_method: String,
    fdr_alpha: f64,
    minimum_effect: f64,
    desired_power: f64,
    actor: String,
    window: [String; 2],
    folds: Vec<[[String; 2]; 2]>,
    final_holdout: [String; 2],
    bins: usize,
    booksize: f64,
    capacity_booksize: f64,
    participation_cap: f64,
    max_task_allocation_bytes: u64,
}

#[cfg(unix)]
fn read_config_file_bounded(path: &Path) -> Result<String, LabError> {
    use std::fs::File;
    use std::io::{ErrorKind, Read};

    use alfars_persistence::fs::unix::{
        UnixOpenFlags, fstat_fd, is_symlink_loop, open_dir_nofollow, openat_fd,
    };

    let file_name = path
        .file_name()
        .ok_or_else(|| profile_error("read failed: path has no file name"))?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let dir_fd = open_dir_nofollow(parent)
        .map_err(|error| profile_error(format!("parent directory open failed: {error}")))?;
    let file_fd = openat_fd(
        &dir_fd,
        file_name,
        UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
        0,
    )
    .map_err(|error| {
        if is_symlink_loop(&error) {
            profile_error("config path must not be a symlink")
        } else {
            profile_error(format!("read failed: {error}"))
        }
    })?;
    let stat =
        fstat_fd(&file_fd).map_err(|error| profile_error(format!("stat failed: {error}")))?;
    if !stat.is_file {
        return Err(profile_error("config path must be a regular file"));
    }
    let mut file = File::from(file_fd);
    let mut limited = (&mut file).take((MAX_CONFIG_BYTES as u64).saturating_add(1));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8_192];
    loop {
        match limited.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                if bytes.len().saturating_add(read) > MAX_CONFIG_BYTES {
                    return Err(LabError::ResourceLimit {
                        detail: format!(
                            "factor warehouse config exceeds {MAX_CONFIG_BYTES}-byte limit"
                        ),
                    });
                }
                bytes.extend_from_slice(&chunk[..read]);
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(profile_error(format!("read failed: {error}"))),
        }
    }
    String::from_utf8(bytes)
        .map_err(|error| profile_error(format!("config is not valid UTF-8: {error}")))
}

#[cfg(windows)]
fn read_config_file_bounded(path: &Path) -> Result<String, LabError> {
    let mut input =
        alfars_persistence::fs::windows::open_stable_input(path, MAX_CONFIG_BYTES as u64).map_err(
            |detail| {
                if detail.contains("exceeds") {
                    LabError::ResourceLimit {
                        detail: format!("factor warehouse config read failed: {detail}"),
                    }
                } else {
                    profile_error(format!("read failed: {detail}"))
                }
            },
        )?;
    let bytes = input
        .read_bytes()
        .map_err(|detail| profile_error(format!("read failed: {detail}")))?;
    String::from_utf8(bytes)
        .map_err(|error| profile_error(format!("config is not valid UTF-8: {error}")))
}

#[cfg(all(not(unix), not(windows)))]
fn read_config_file_bounded(path: &Path) -> Result<String, LabError> {
    use std::io::{ErrorKind, Read};

    let mut file = std::fs::File::open(path)
        .map_err(|error| profile_error(format!("read failed: {error}")))?;
    let mut limited = (&mut file).take((MAX_CONFIG_BYTES as u64).saturating_add(1));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8_192];
    loop {
        match limited.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                if bytes.len().saturating_add(read) > MAX_CONFIG_BYTES {
                    return Err(LabError::ResourceLimit {
                        detail: format!(
                            "factor warehouse config exceeds {MAX_CONFIG_BYTES}-byte limit"
                        ),
                    });
                }
                bytes.extend_from_slice(&chunk[..read]);
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(profile_error(format!("read failed: {error}"))),
        }
    }
    String::from_utf8(bytes)
        .map_err(|error| profile_error(format!("config is not valid UTF-8: {error}")))
}

fn parse_profile_date(value: &str) -> Result<Date, LabError> {
    let parsed = chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d")
        .map_err(|error| profile_error(format!("invalid date {value:?}: {error}")))?;
    let month = u8::try_from(chrono::Datelike::month(&parsed))
        .map_err(|_| profile_error(format!("invalid date {value:?}")))?;
    let day = u8::try_from(chrono::Datelike::day(&parsed))
        .map_err(|_| profile_error(format!("invalid date {value:?}")))?;
    Date::from_civil(chrono::Datelike::year(&parsed), month, day)
        .ok_or_else(|| profile_error(format!("invalid date {value:?}")))
}

fn parse_profile_range(values: &[String; 2]) -> Result<DateRange, LabError> {
    DateRange::new(
        parse_profile_date(&values[0])?,
        parse_profile_date(&values[1])?,
    )
    .ok_or_else(|| profile_error("date range start must not follow end"))
}

/// Load and validate the `[factor_warehouse]` section of a shared research TOML
/// configuration using bounded symlink-refusing L1 file I/O.
pub fn load_factor_warehouse_config(
    path: &Path,
) -> Result<Option<(FactorWarehouseConfig, FactorResearchProfile)>, LabError> {
    let text = read_config_file_bounded(path)?;
    let shared: SharedConfigFile = toml::from_str(&text)
        .map_err(|error| profile_error(format!("TOML parse failed: {error}")))?;
    let _ = (
        shared.env,
        shared.instrument,
        shared.data,
        shared.tushare,
        shared.paths,
        shared.mine,
        shared.distributed_research,
    );
    if shared.version != 1 {
        return Err(profile_error("shared config version must be 1"));
    }
    let Some(raw) = shared.factor_warehouse else {
        return Ok(None);
    };
    let config = FactorWarehouseConfig {
        format_version: raw.format_version,
        research_namespace: raw.research_namespace,
        root: raw.root,
        max_artifact_bytes: raw.max_artifact_bytes,
        max_inline_metadata_bytes: raw.max_inline_metadata_bytes,
        max_batch_metadata_bytes: raw.max_batch_metadata_bytes,
        max_batch_metadata_rows: raw.max_batch_metadata_rows,
        max_batch_candidates: raw.max_batch_candidates,
        max_query_rows: raw.max_query_rows,
        orphan_grace_micros: raw.orphan_grace_micros,
    };
    config
        .validate()
        .map_err(|error| profile_error(format!("store declaration invalid: {error}")))?;
    let fdr_method = match raw.research.fdr_method.as_str() {
        "bh" => FalseDiscoveryRateMethod::BenjaminiHochberg,
        "by" => FalseDiscoveryRateMethod::BenjaminiYekutieli,
        _ => return Err(profile_error("fdr_method must be bh|by")),
    };
    let folds = raw
        .research
        .folds
        .iter()
        .map(|fold| {
            let train = parse_profile_range(&fold[0])?;
            let validation = parse_profile_range(&fold[1])?;
            Ok(ChronologicalFold {
                train: FactorDateRange {
                    start: TradingDate::from(train.start()),
                    end: TradingDate::from(train.end()),
                },
                validation: FactorDateRange {
                    start: TradingDate::from(validation.start()),
                    end: TradingDate::from(validation.end()),
                },
            })
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    let mut profile = FactorResearchProfile {
        family_alias: raw.research.family_alias,
        family_description: raw.research.family_description,
        market: raw.research.market,
        universe: raw.research.universe,
        fdr_method,
        fdr_alpha: raw.research.fdr_alpha,
        minimum_effect: raw.research.minimum_effect,
        desired_power: raw.research.desired_power,
        actor: raw.research.actor,
        window: parse_profile_range(&raw.research.window)?,
        folds,
        final_holdout: parse_profile_range(&raw.research.final_holdout)?,
        bins: raw.research.bins,
        booksize: raw.research.booksize,
        capacity_booksize: raw.research.capacity_booksize,
        participation_cap: raw.research.participation_cap,
        max_task_allocation_bytes: raw.research.max_task_allocation_bytes,
        deterministic_fingerprint: String::new(),
    };
    profile.deterministic_fingerprint = profile.computed_fingerprint()?;
    profile.validate()?;
    Ok(Some((config, profile)))
}

/// Derive the canonical CN 1d [`FactorResearchScopeId`] for a resolved PIT
/// universe selection and market label using bit-for-bit stable canonical bytes.
pub fn derive_cn_daily_research_scope_id(
    selection: &ResolvedUniverseSelection,
    market: &str,
) -> Result<FactorResearchScopeId, LabError> {
    let scope_err = |detail: String| LabError::DistributedResearch {
        code: DistributedResearchErrorCode::ScopeMismatch,
        detail,
    };
    let resolved_base =
        canonical_text(selection.resolved_base(), "resolved universe base").map_err(scope_err)?;
    let sorted_excludes = selection.sorted_excludes();
    for exclusion in sorted_excludes {
        let canonical = canonical_text(exclusion, "universe exclusion").map_err(scope_err)?;
        if canonical != *exclusion {
            return Err(scope_err(
                "named-universe exclusions must be canonical, sorted, and unique".into(),
            ));
        }
    }
    if sorted_excludes
        .windows(2)
        .any(|pair| pair[0].as_bytes() >= pair[1].as_bytes())
    {
        return Err(scope_err(
            "named-universe exclusions must be strictly byte-sorted".into(),
        ));
    }
    let market_name = canonical_text(market, "market").map_err(scope_err)?;

    let mut canonical = CanonicalBytes::domain(b"alfars.factor-research-scope\0");
    // MarketParamsDecl with one market ("cn-equity-daily", 0 params).
    canonical.len(1).map_err(scope_err)?;
    canonical.string(&market_name);
    canonical.string("cn-equity-daily");
    canonical.len(0).map_err(scope_err)?;
    // UniverseSelectionDecl::NamedPit (tag 1, PublishedMembershipMinusNamedExcludes = 1).
    canonical.u16(1);
    canonical.string(&resolved_base);
    canonical.u16(1);
    canonical.len(sorted_excludes.len()).map_err(scope_err)?;
    for exclusion in sorted_excludes {
        canonical.string(exclusion);
    }
    // Frequency::D1.
    canonical.u16(frequency_tag(Frequency::D1));

    Ok(FactorResearchScopeId::from_digest(canonical.as_bytes()))
}
