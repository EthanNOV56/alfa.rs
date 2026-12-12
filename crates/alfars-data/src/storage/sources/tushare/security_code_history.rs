//! CR-179: bounded issuer evidence and an immutable, source-scoped interpretation.
//! Production configurations remain unchanged until consumer verification passes.

#[cfg(test)]
use std::fs::OpenOptions;
use std::fs::{File, Metadata};
use std::io::Read;
#[cfg(test)]
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
#[cfg(test)]
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::DataError;
use alfars_core::time::{Date, ResearchCutoff, Timestamp, VisibilityCtx};

const AUTHORITY_URL: &str = "https://static.cninfo.com.cn/finalpage/2019-12-16/1207164397.PDF";
const SOURCE_NAME: &str = "tushare_daily";
const PDF_LIMIT: usize = 16 * 1024 * 1024;
const JSON_LIMIT: usize = 64 * 1024;
const CHUNK: usize = 64 * 1024;
// One stream buffer, bounded JSON plus decoded strings, hashing and receipt
// owners. The PDF is streamed to disk and never retained as a whole allocation.
// This is the explicit Rust-owner workspace, not the HTTP/TLS runtime or total
// process footprint; the launcher separately reserves native/runtime headroom.
const WORKSPACE: usize = 512 * 1024;

// Independently reviewed original acquisition, issuer-round1 (2026-10-06).
// A caller-authored, self-consistent manifest is not an admission authority.
const MANIFEST_SHA256: &str = "cb3f466a3e4c9667539f7a9917bf18b082ad21174d26013ee5c8199608afbe29";
const AUTHORITY_SHA256: &str = "46160431c51df23c30b3be802eb140492255128fb166d103ed735a62f303ab05";
const RECEIPT_SHA256: &str = "7d7873c394151391a27325200fdcdb5a25aa3093abfb8c23d45e081e127cfada";
const AUTHORITY_BYTES: u64 = 146_097;
const ACQUISITION_STARTED: u64 = 1_791_285_288_130_218;
const AUTHORITY_OBSERVED: u64 = 1_791_285_288_204_956;
const SCHEMA: &str = "security-code-history.v1";
const RULE: &str = "tushare-security-code-history.v2";
const MANIFEST_RULE: &str = "tushare-security-code-history.v1";
const CANONICAL: &str = "001914.SZ";
const PREVIOUS: &str = "000043.SZ";
const PAIR_SCHEMA: &str = "security-code-history-context.v2";
const SECOND_CANONICAL: &str = "001872.SZ";
const SECOND_PREVIOUS: &str = "000022.SZ";
const SECOND_RULE: &str = "tushare-security-code-history-001872.v1";
pub const SECOND_MANIFEST_SHA256: &str =
    "918f4e4814aaf7341ae5189aec6ab1f45203c74e580b9e7ee3817083ef13ebb1";
pub const SECOND_AUTHORITY_OBSERVED: u64 = 1_792_148_932_144_013;

// CR-184: independently admitted actual acquisition, 2026-10-16. These
// observations are acquisition times, never the notice's effective date.
#[derive(Debug)]
struct AdmittedProfile {
    canonical: &'static str,
    previous: &'static str,
    rule: &'static str,
    manifest_rule: &'static str,
    effective: u32,
    listing: u32,
    listing_civil: i64,
    authority_url: &'static str,
    authority_sha256: &'static str,
    authority_bytes: u64,
    receipt_sha256: &'static str,
    manifest_sha256: &'static str,
    started: u64,
    observed: u64,
}

const ORIGINAL_PROFILE: AdmittedProfile = AdmittedProfile {
    canonical: CANONICAL,
    previous: PREVIOUS,
    rule: RULE,
    manifest_rule: MANIFEST_RULE,
    effective: 18246,
    listing: 9036,
    listing_civil: 19940928,
    authority_url: AUTHORITY_URL,
    authority_sha256: AUTHORITY_SHA256,
    authority_bytes: AUTHORITY_BYTES,
    receipt_sha256: RECEIPT_SHA256,
    manifest_sha256: MANIFEST_SHA256,
    started: ACQUISITION_STARTED,
    observed: AUTHORITY_OBSERVED,
};

const SECOND_PROFILE: AdmittedProfile = AdmittedProfile {
    canonical: SECOND_CANONICAL,
    previous: SECOND_PREVIOUS,
    rule: SECOND_RULE,
    manifest_rule: SECOND_RULE,
    effective: 17891,
    listing: 8525,
    listing_civil: 19930505,
    authority_url: "https://static.cninfo.com.cn/finalpage/2018-12-26/1205690369.PDF",
    authority_sha256: "bf406b1759dd7fda45cc46927e36316840b0b1152bb40677a7b52e11568d4350",
    authority_bytes: 290_962,
    receipt_sha256: "8d4fb8538bb1e6c091c64e989e32dde654d2d331d023916d7bfb945b2cf2d201",
    manifest_sha256: SECOND_MANIFEST_SHA256,
    started: 1_792_148_932_051_338,
    observed: SECOND_AUTHORITY_OBSERVED,
};

fn admitted_profile(canonical: &str) -> Result<&'static AdmittedProfile, DataError> {
    match canonical {
        CANONICAL => Ok(&ORIGINAL_PROFILE),
        SECOND_CANONICAL => Ok(&SECOND_PROFILE),
        _ => Err(invalid("unknown issuer profile")),
    }
}

fn invalid(detail: impl std::fmt::Display) -> DataError {
    DataError::Contract {
        detail: format!("security code history: {detail}"),
    }
}

fn limited(detail: impl std::fmt::Display) -> DataError {
    DataError::ResourceLimit {
        detail: format!("security code history: {detail}"),
    }
}

// A fallible String reservation alone is not a length bound. Reject before
// copying borrowed JSON strings or accepting an already-owned Value string.
// The enclosing wire reader must additionally bound input and decoder scratch.
fn bounded_text<'de, D, const LIMIT: usize>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct BoundedString<const N: usize>;
    impl<const N: usize> serde::de::Visitor<'_> for BoundedString<N> {
        type Value = String;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "a string of at most {N} bytes")
        }
        fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<String, E> {
            if value.len() > N {
                return Err(E::custom(
                    "security code history string exceeds field bound",
                ));
            }
            let owned = copy_text(value).map_err(E::custom)?;
            if owned.capacity() > N {
                return Err(E::custom(
                    "security code history string capacity exceeds field bound",
                ));
            }
            Ok(owned)
        }
        fn visit_string<E: serde::de::Error>(self, value: String) -> Result<String, E> {
            if value.len() > N {
                return Err(E::custom(
                    "security code history string exceeds field bound",
                ));
            }
            // An owned Value may have a short string with excessive capacity.
            // Do not transfer that unbounded reservation to the new owner.
            self.visit_str(&value)
        }
    }
    deserializer.deserialize_str(BoundedString::<LIMIT>)
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SecurityCodeHistoryReceipt {
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    schema_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 2048>")]
    authority_url: String,
    #[serde(deserialize_with = "bounded_text::<_, 128>")]
    authority_file: String,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    authority_sha256: String,
    authority_bytes: u64,
    started_at_micros: u64,
    observed_at_micros: u64,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SecurityCodeHistoryManifest {
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    schema_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    rule_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 256>")]
    source_name: String,
    #[serde(deserialize_with = "bounded_text::<_, 9>")]
    canonical_symbol: String,
    #[serde(deserialize_with = "bounded_text::<_, 9>")]
    previous_symbol: String,
    effective_date: Date,
    listing_date: Date,
    #[serde(deserialize_with = "bounded_text::<_, 2048>")]
    authority_url: String,
    #[serde(deserialize_with = "bounded_text::<_, 128>")]
    authority_file: String,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    authority_sha256: String,
    authority_observed_at_micros: u64,
}

/// Serialized evidence is validated on decode, but authenticating a producer
/// also requires the assembled Data owner and its original source rechecks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "SecurityCodeHistoryIssuerWire")]
pub struct SecurityCodeHistoryIssuerSnapshot {
    schema_version: String,
    rule_version: String,
    source_name: String,
    canonical_symbol: String,
    previous_symbol: String,
    effective_date: Date,
    listing_date: Date,
    authority_url: String,
    authority_sha256: String,
    authority_observed_at_micros: u64,
    manifest_sha256: String,
    run_cutoff_micros: u64,
    content_fingerprint: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SecurityCodeHistoryIssuerWire {
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    schema_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    rule_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 256>")]
    source_name: String,
    #[serde(deserialize_with = "bounded_text::<_, 9>")]
    canonical_symbol: String,
    #[serde(deserialize_with = "bounded_text::<_, 9>")]
    previous_symbol: String,
    effective_date: Date,
    listing_date: Date,
    #[serde(deserialize_with = "bounded_text::<_, 2048>")]
    authority_url: String,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    authority_sha256: String,
    authority_observed_at_micros: u64,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    manifest_sha256: String,
    run_cutoff_micros: u64,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    content_fingerprint: String,
}

impl TryFrom<SecurityCodeHistoryIssuerWire> for SecurityCodeHistoryIssuerSnapshot {
    type Error = DataError;

    fn try_from(wire: SecurityCodeHistoryIssuerWire) -> Result<Self, Self::Error> {
        let result = Self {
            schema_version: wire.schema_version,
            rule_version: wire.rule_version,
            source_name: wire.source_name,
            canonical_symbol: wire.canonical_symbol,
            previous_symbol: wire.previous_symbol,
            effective_date: wire.effective_date,
            listing_date: wire.listing_date,
            authority_url: wire.authority_url,
            authority_sha256: wire.authority_sha256,
            authority_observed_at_micros: wire.authority_observed_at_micros,
            manifest_sha256: wire.manifest_sha256,
            run_cutoff_micros: wire.run_cutoff_micros,
            content_fingerprint: wire.content_fingerprint,
        };
        result.validate()?;
        Ok(result)
    }
}

fn hash_text(hash: &mut Sha256, text: &str) {
    hash.update((text.len() as u64).to_le_bytes());
    hash.update(text.as_bytes());
}

impl SecurityCodeHistoryIssuerSnapshot {
    pub fn validate(&self) -> Result<(), DataError> {
        let profile = admitted_profile(&self.canonical_symbol)?;
        if self.schema_version != SCHEMA
            || self.rule_version != profile.rule
            || self.source_name != SOURCE_NAME
            || self.previous_symbol != profile.previous
            || self.effective_date != Date::from_days(profile.effective)
            || self.listing_date != Date::from_days(profile.listing)
            || self.authority_url != profile.authority_url
            || self.authority_sha256 != profile.authority_sha256
            || self.authority_observed_at_micros != profile.observed
            || self.manifest_sha256 != profile.manifest_sha256
            || self.run_cutoff_micros < profile.observed
            || self.content_fingerprint != self.computed_fingerprint()
        {
            return Err(invalid("snapshot is not an admitted issuer and cutoff"));
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> String {
        let mut hash = Sha256::new();
        hash_text(&mut hash, "security-code-history-snapshot.v1");
        for text in [
            &self.schema_version,
            &self.rule_version,
            &self.source_name,
            &self.canonical_symbol,
            &self.previous_symbol,
        ] {
            hash_text(&mut hash, text);
        }
        hash.update(self.effective_date.days().to_le_bytes());
        hash.update(self.listing_date.days().to_le_bytes());
        hash_text(&mut hash, &self.authority_url);
        hash_text(&mut hash, &self.authority_sha256);
        hash.update(self.authority_observed_at_micros.to_le_bytes());
        hash_text(&mut hash, &self.manifest_sha256);
        hash.update(self.run_cutoff_micros.to_le_bytes());
        format!("{:x}", hash.finalize())
    }

    /// Heap capacities only; the enclosing enum charges inline storage once.
    fn heap_bytes(&self) -> usize {
        [
            &self.schema_version,
            &self.rule_version,
            &self.source_name,
            &self.canonical_symbol,
            &self.previous_symbol,
            &self.authority_url,
            &self.authority_sha256,
            &self.manifest_sha256,
            &self.content_fingerprint,
        ]
        .iter()
        .map(|text| text.capacity())
        .sum::<usize>()
    }
}

/// Closed context wire. Legacy serialization retains the original13 fields;
/// Pair serializes its5-field envelope and both complete issuer records.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(try_from = "SecurityCodeHistoryContextWire")]
pub enum SecurityCodeHistorySnapshot {
    Legacy(Box<SecurityCodeHistoryIssuerSnapshot>),
    Pair(Box<SecurityCodeHistoryPairSnapshot>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "SecurityCodeHistoryPairWire")]
pub struct SecurityCodeHistoryPairSnapshot {
    schema_version: String,
    source_name: String,
    run_cutoff_micros: u64,
    profiles: [SecurityCodeHistoryIssuerSnapshot; 2],
    content_fingerprint: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SecurityCodeHistoryPairWire {
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    schema_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 256>")]
    source_name: String,
    run_cutoff_micros: u64,
    profiles: [SecurityCodeHistoryIssuerSnapshot; 2],
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    content_fingerprint: String,
}

fn present_value<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

fn present_text<'de, D, const LIMIT: usize>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    bounded_text::<D, LIMIT>(deserializer).map(Some)
}

// One bounded field-union decode, never a generic Value or a trial of variants.
// Explicit null fails inside present_value/present_text; derive rejects every
// duplicate/unknown key even when fields arrive before the discriminator.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SecurityCodeHistoryContextWire {
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    schema_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 256>")]
    source_name: String,
    run_cutoff_micros: u64,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    content_fingerprint: String,
    #[serde(default, deserialize_with = "present_text::<_, 64>")]
    rule_version: Option<String>,
    #[serde(default, deserialize_with = "present_text::<_, 9>")]
    canonical_symbol: Option<String>,
    #[serde(default, deserialize_with = "present_text::<_, 9>")]
    previous_symbol: Option<String>,
    #[serde(default, deserialize_with = "present_value")]
    effective_date: Option<Date>,
    #[serde(default, deserialize_with = "present_value")]
    listing_date: Option<Date>,
    #[serde(default, deserialize_with = "present_text::<_, 2048>")]
    authority_url: Option<String>,
    #[serde(default, deserialize_with = "present_text::<_, 64>")]
    authority_sha256: Option<String>,
    #[serde(default, deserialize_with = "present_value")]
    authority_observed_at_micros: Option<u64>,
    #[serde(default, deserialize_with = "present_text::<_, 64>")]
    manifest_sha256: Option<String>,
    #[serde(default, deserialize_with = "present_value")]
    profiles: Option<[SecurityCodeHistoryIssuerSnapshot; 2]>,
}

impl TryFrom<SecurityCodeHistoryContextWire> for SecurityCodeHistorySnapshot {
    type Error = DataError;

    fn try_from(wire: SecurityCodeHistoryContextWire) -> Result<Self, Self::Error> {
        let result = match wire.schema_version.as_str() {
            SCHEMA => {
                if wire.profiles.is_some() {
                    return Err(invalid("legacy wire contains pair members"));
                }
                Self::Legacy(Box::new(SecurityCodeHistoryIssuerSnapshot {
                    schema_version: wire.schema_version,
                    source_name: wire.source_name,
                    run_cutoff_micros: wire.run_cutoff_micros,
                    content_fingerprint: wire.content_fingerprint,
                    rule_version: wire
                        .rule_version
                        .ok_or_else(|| invalid("missing rule_version"))?,
                    canonical_symbol: wire
                        .canonical_symbol
                        .ok_or_else(|| invalid("missing canonical_symbol"))?,
                    previous_symbol: wire
                        .previous_symbol
                        .ok_or_else(|| invalid("missing previous_symbol"))?,
                    effective_date: wire
                        .effective_date
                        .ok_or_else(|| invalid("missing effective_date"))?,
                    listing_date: wire
                        .listing_date
                        .ok_or_else(|| invalid("missing listing_date"))?,
                    authority_url: wire
                        .authority_url
                        .ok_or_else(|| invalid("missing authority_url"))?,
                    authority_sha256: wire
                        .authority_sha256
                        .ok_or_else(|| invalid("missing authority_sha256"))?,
                    authority_observed_at_micros: wire
                        .authority_observed_at_micros
                        .ok_or_else(|| invalid("missing authority_observed_at_micros"))?,
                    manifest_sha256: wire
                        .manifest_sha256
                        .ok_or_else(|| invalid("missing manifest_sha256"))?,
                }))
            }
            PAIR_SCHEMA => {
                if wire.rule_version.is_some()
                    || wire.canonical_symbol.is_some()
                    || wire.previous_symbol.is_some()
                    || wire.effective_date.is_some()
                    || wire.listing_date.is_some()
                    || wire.authority_url.is_some()
                    || wire.authority_sha256.is_some()
                    || wire.authority_observed_at_micros.is_some()
                    || wire.manifest_sha256.is_some()
                {
                    return Err(invalid("pair wire contains legacy-only fields"));
                }
                Self::Pair(Box::new(SecurityCodeHistoryPairSnapshot {
                    schema_version: wire.schema_version,
                    source_name: wire.source_name,
                    run_cutoff_micros: wire.run_cutoff_micros,
                    profiles: wire
                        .profiles
                        .ok_or_else(|| invalid("missing pair profiles"))?,
                    content_fingerprint: wire.content_fingerprint,
                }))
            }
            _ => return Err(invalid("unsupported context schema")),
        };
        result.validate()?;
        Ok(result)
    }
}

impl Serialize for SecurityCodeHistorySnapshot {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Legacy(profile) => profile.serialize(serializer),
            Self::Pair(pair) => pair.serialize(serializer),
        }
    }
}

impl TryFrom<SecurityCodeHistoryPairWire> for SecurityCodeHistoryPairSnapshot {
    type Error = DataError;

    fn try_from(wire: SecurityCodeHistoryPairWire) -> Result<Self, Self::Error> {
        let result = Self {
            schema_version: wire.schema_version,
            source_name: wire.source_name,
            run_cutoff_micros: wire.run_cutoff_micros,
            profiles: wire.profiles,
            content_fingerprint: wire.content_fingerprint,
        };
        result.validate()?;
        Ok(result)
    }
}

impl SecurityCodeHistoryPairSnapshot {
    fn validate(&self) -> Result<(), DataError> {
        if self.schema_version != PAIR_SCHEMA
            || self.source_name != SOURCE_NAME
            || self.profiles[0].canonical_symbol != SECOND_CANONICAL
            || self.profiles[1].canonical_symbol != CANONICAL
        {
            return Err(invalid("pair schema/source/member order differs"));
        }
        for profile in &self.profiles {
            profile.validate()?;
            if profile.source_name != self.source_name
                || profile.run_cutoff_micros != self.run_cutoff_micros
            {
                return Err(invalid("pair source/cutoff differs from issuer"));
            }
        }
        if self.content_fingerprint != self.computed_fingerprint() {
            return Err(invalid("pair fingerprint differs"));
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> String {
        let mut hash = Sha256::new();
        hash_text(&mut hash, "security-code-history-context.v2");
        hash_text(&mut hash, &self.schema_version);
        hash_text(&mut hash, &self.source_name);
        hash.update(self.run_cutoff_micros.to_le_bytes());
        for profile in &self.profiles {
            hash_text(&mut hash, &profile.content_fingerprint);
        }
        format!("{:x}", hash.finalize())
    }
}

impl SecurityCodeHistorySnapshot {
    pub fn schema_version(&self) -> &str {
        match self {
            Self::Legacy(p) => &p.schema_version,
            Self::Pair(p) => &p.schema_version,
        }
    }
    pub fn source_name(&self) -> &str {
        match self {
            Self::Legacy(p) => &p.source_name,
            Self::Pair(p) => &p.source_name,
        }
    }
    pub fn run_cutoff_micros(&self) -> u64 {
        match self {
            Self::Legacy(p) => p.run_cutoff_micros,
            Self::Pair(p) => p.run_cutoff_micros,
        }
    }
    pub fn content_fingerprint(&self) -> &str {
        match self {
            Self::Legacy(p) => &p.content_fingerprint,
            Self::Pair(p) => &p.content_fingerprint,
        }
    }
    pub fn profiles(&self) -> &[SecurityCodeHistoryIssuerSnapshot] {
        match self {
            Self::Legacy(p) => std::slice::from_ref(p.as_ref()),
            Self::Pair(p) => &p.profiles,
        }
    }
    pub fn profile_for_canonical(
        &self,
        symbol: &str,
    ) -> Option<&SecurityCodeHistoryIssuerSnapshot> {
        self.profiles()
            .iter()
            .find(|profile| profile.canonical_symbol == symbol)
    }
    pub fn validate(&self) -> Result<(), DataError> {
        match self {
            Self::Legacy(profile) => {
                profile.validate()?;
                if profile.canonical_symbol != CANONICAL {
                    return Err(invalid(
                        "second issuer cannot be a standalone legacy context",
                    ));
                }
                Ok(())
            }
            Self::Pair(pair) => pair.validate(),
        }
    }
    pub fn retained_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + match self {
                Self::Legacy(profile) => {
                    std::mem::size_of::<SecurityCodeHistoryIssuerSnapshot>() + profile.heap_bytes()
                }
                Self::Pair(pair) => {
                    std::mem::size_of::<SecurityCodeHistoryPairSnapshot>()
                        + pair.schema_version.capacity()
                        + pair.source_name.capacity()
                        + pair.content_fingerprint.capacity()
                        + pair
                            .profiles
                            .iter()
                            .map(SecurityCodeHistoryIssuerSnapshot::heap_bytes)
                            .sum::<usize>()
                }
            }
    }
}

impl SecurityCodeHistoryIssuerSnapshot {
    pub fn schema_version(&self) -> &str {
        &self.schema_version
    }
    pub fn rule_version(&self) -> &str {
        &self.rule_version
    }
    pub fn source_name(&self) -> &str {
        &self.source_name
    }
    pub fn canonical_symbol(&self) -> &str {
        &self.canonical_symbol
    }
    pub fn previous_symbol(&self) -> &str {
        &self.previous_symbol
    }
    pub fn effective_date(&self) -> Date {
        self.effective_date
    }
    pub fn listing_date(&self) -> Date {
        self.listing_date
    }
    pub fn authority_url(&self) -> &str {
        &self.authority_url
    }
    pub fn authority_sha256(&self) -> &str {
        &self.authority_sha256
    }
    pub fn authority_observed_at_micros(&self) -> u64 {
        self.authority_observed_at_micros
    }
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }
    pub fn run_cutoff_micros(&self) -> u64 {
        self.run_cutoff_micros
    }
    pub fn content_fingerprint(&self) -> &str {
        &self.content_fingerprint
    }
}
#[derive(Debug)]
struct OwnedIssuer {
    manifest: SecurityCodeHistoryManifest,
    manifest_sha256: String,
    manifest_path: PathBuf,
    authority_path: PathBuf,
}

#[derive(Debug)]
enum OwnedProfiles {
    Legacy(Box<OwnedIssuer>),
    Pair(Box<[OwnedIssuer; 2]>),
}

#[derive(Debug)]
pub struct SecurityCodeHistory {
    profiles: OwnedProfiles,
    retained_bytes: usize,
}

// Each member: bounded manifest strings, manifest hash and two bounded paths.
// The enum's inline footprint, optional boxed pair, and Arc counters appear once.
const PROFILE_HEAP_MAX_BYTES: usize = 2642 + 64 + 8192;
const OWNER_MAX_BYTES: usize = std::mem::size_of::<SecurityCodeHistory>()
    + std::mem::size_of::<[OwnedIssuer; 2]>()
    + 2 * std::mem::size_of::<usize>()
    + 2 * PROFILE_HEAP_MAX_BYTES;
pub const ACQUISITION_MAX_BYTES: usize = OWNER_MAX_BYTES + WORKSPACE;
// Retain the existing1MiB Lab preflight ceiling; the compiler checks the real
// target layout rather than assuming a particular enum niche representation.
const _: () = assert!(ACQUISITION_MAX_BYTES <= 1024 * 1024);

fn copy_text(text: &str) -> Result<String, DataError> {
    let mut owned = String::new();
    owned.try_reserve_exact(text.len()).map_err(limited)?;
    owned.push_str(text);
    Ok(owned)
}

/// Serde invokes this only for a present field. Explicit null is not absence.
pub fn deserialize_present_snapshot<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<SecurityCodeHistorySnapshot>, D::Error> {
    SecurityCodeHistorySnapshot::deserialize(deserializer).map(Some)
}

pub fn snapshot_bytes(snapshot: Option<&SecurityCodeHistorySnapshot>) -> usize {
    snapshot.map_or(0, SecurityCodeHistorySnapshot::retained_bytes)
}

// E is charged once; optional boxed pair, two issuer heaps and the three envelope strings are live.
pub const SNAPSHOT_OWNER_MAX_BYTES: usize = std::mem::size_of::<SecurityCodeHistorySnapshot>()
    + std::mem::size_of::<SecurityCodeHistoryPairSnapshot>()
    + 5668;
// Bounded field-union decoding may retain both variants' field temporaries;
// this allowance covers incremental decoded text, scratch and owned copies.
// The enclosing reader separately admits and charges its complete encoded input.
pub const SNAPSHOT_DECODE_BYTES: usize = 8 * SNAPSHOT_OWNER_MAX_BYTES + (5 + 2 * 13) * 128;

/// Preserve every historical no-context preimage without an empty extension.
pub fn hash_context(
    digest: &mut Sha256,
    domain: &str,
    snapshot: Option<&SecurityCodeHistorySnapshot>,
) -> Result<(), DataError> {
    if let Some(snapshot) = snapshot {
        snapshot.validate()?;
        hash_text(digest, domain);
        hash_text(digest, snapshot.content_fingerprint());
    }
    Ok(())
}

pub fn validate_context_axis(
    snapshot: Option<&SecurityCodeHistorySnapshot>,
    assets: &[u64],
) -> Result<(), DataError> {
    if let Some(snapshot) = snapshot {
        snapshot.validate()?;
        for profile in snapshot.profiles() {
            let previous =
                crate::storage::sources::stable_instrument_id(profile.previous_symbol()).as_u64();
            if assets.contains(&previous) {
                return Err(invalid(
                    "previous code appears on a canonical economic axis",
                ));
            }
        }
    }
    Ok(())
}

pub fn validate_context_symbols<'a>(
    snapshot: Option<&SecurityCodeHistorySnapshot>,
    symbols: impl IntoIterator<Item = &'a String>,
) -> Result<(), DataError> {
    if let Some(snapshot) = snapshot {
        snapshot.validate()?;
        for symbol in symbols {
            if snapshot
                .profiles()
                .iter()
                .any(|profile| symbol == profile.previous_symbol())
            {
                return Err(invalid("previous code appears on a canonical symbol axis"));
            }
        }
    }
    Ok(())
}

impl OwnedIssuer {
    fn snapshot(
        &self,
        inclusive_as_of: Timestamp,
    ) -> Result<SecurityCodeHistoryIssuerSnapshot, DataError> {
        let admitted = admitted_profile(&self.manifest.canonical_symbol)?;
        if inclusive_as_of.micros() < self.manifest.authority_observed_at_micros {
            return Err(invalid(
                "issuer observation is beyond the inclusive research cutoff",
            ));
        }
        let mut snapshot = SecurityCodeHistoryIssuerSnapshot {
            schema_version: copy_text(&self.manifest.schema_version)?,
            rule_version: copy_text(admitted.rule)?,
            source_name: copy_text(&self.manifest.source_name)?,
            canonical_symbol: copy_text(&self.manifest.canonical_symbol)?,
            previous_symbol: copy_text(&self.manifest.previous_symbol)?,
            effective_date: self.manifest.effective_date,
            listing_date: self.manifest.listing_date,
            authority_url: copy_text(&self.manifest.authority_url)?,
            authority_sha256: copy_text(&self.manifest.authority_sha256)?,
            authority_observed_at_micros: self.manifest.authority_observed_at_micros,
            manifest_sha256: copy_text(&self.manifest_sha256)?,
            run_cutoff_micros: inclusive_as_of.micros(),
            content_fingerprint: String::new(),
        };
        snapshot.content_fingerprint = snapshot.computed_fingerprint();
        snapshot.validate()?;
        Ok(snapshot)
    }

    fn heap_bytes(&self) -> usize {
        self.manifest_sha256.capacity()
            + self.manifest_path.capacity()
            + self.authority_path.capacity()
            + [
                &self.manifest.schema_version,
                &self.manifest.rule_version,
                &self.manifest.source_name,
                &self.manifest.canonical_symbol,
                &self.manifest.previous_symbol,
                &self.manifest.authority_url,
                &self.manifest.authority_file,
                &self.manifest.authority_sha256,
            ]
            .iter()
            .map(|text| text.capacity())
            .sum::<usize>()
    }

    fn validate_sources(&self) -> Result<(), DataError> {
        let admitted = admitted_profile(&self.manifest.canonical_symbol)?;
        let manifest = read_admitted_evidence(
            &self.manifest_path,
            &self.manifest_sha256,
            &self.manifest.source_name,
            admitted,
            WORKSPACE,
        )?;
        if manifest != self.manifest
            || self
                .manifest_path
                .parent()
                .map(|parent| parent.join(&manifest.authority_file))
                != Some(self.authority_path.clone())
        {
            return Err(invalid("retained context differs from source evidence"));
        }
        Ok(())
    }
}

impl SecurityCodeHistory {
    fn members(&self) -> &[OwnedIssuer] {
        match &self.profiles {
            OwnedProfiles::Legacy(profile) => std::slice::from_ref(profile.as_ref()),
            OwnedProfiles::Pair(profiles) => profiles.as_slice(),
        }
    }

    pub fn at_cutoff(
        &self,
        inclusive_as_of: Timestamp,
    ) -> Result<SecurityCodeHistorySnapshot, DataError> {
        let result = match &self.profiles {
            OwnedProfiles::Legacy(profile) => {
                SecurityCodeHistorySnapshot::Legacy(Box::new(profile.snapshot(inclusive_as_of)?))
            }
            OwnedProfiles::Pair(profiles) => {
                let mut pair = SecurityCodeHistoryPairSnapshot {
                    schema_version: copy_text(PAIR_SCHEMA)?,
                    source_name: copy_text(SOURCE_NAME)?,
                    run_cutoff_micros: inclusive_as_of.micros(),
                    profiles: [
                        profiles[0].snapshot(inclusive_as_of)?,
                        profiles[1].snapshot(inclusive_as_of)?,
                    ],
                    content_fingerprint: String::new(),
                };
                pair.content_fingerprint = pair.computed_fingerprint();
                SecurityCodeHistorySnapshot::Pair(Box::new(pair))
            }
        };
        result.validate()?;
        if result.retained_bytes() > SNAPSHOT_OWNER_MAX_BYTES {
            return Err(limited("snapshot capacities exceed closed owner ceiling"));
        }
        Ok(result)
    }

    pub fn canonical_symbol<'a>(&'a self, source_symbol: &'a str) -> &'a str {
        self.members()
            .iter()
            .find(|profile| profile.manifest.previous_symbol == source_symbol)
            .map_or(source_symbol, |profile| {
                profile.manifest.canonical_symbol.as_str()
            })
    }
    pub fn numeric_symbol_is_selected(&self, source_symbol: &str) -> bool {
        self.members()
            .iter()
            .all(|profile| profile.manifest.previous_symbol != source_symbol)
    }
    pub fn suspension_symbol_is_selected(&self, source_symbol: &str) -> bool {
        self.numeric_symbol_is_selected(source_symbol)
    }
    pub fn canonical_slot(&self, symbol: &str) -> Option<usize> {
        self.members()
            .iter()
            .position(|profile| profile.manifest.canonical_symbol == symbol)
    }
    pub fn is_canonical_symbol(&self, symbol: &str) -> bool {
        self.canonical_slot(symbol).is_some()
    }
    pub fn previous_symbol_for(&self, symbol: &str) -> Option<&str> {
        self.canonical_slot(symbol)
            .map(|slot| self.members()[slot].manifest.previous_symbol.as_str())
    }

    /// Listing and absent terminal date are exact admitted source facts, not
    /// lifecycle inferences from a code change or a missing daily row.
    pub fn validate_primary_listing_dates(
        &self,
        dates: &std::collections::BTreeMap<String, (i64, Option<i64>)>,
    ) -> Result<(), DataError> {
        for profile in self.members() {
            let admitted = admitted_profile(&profile.manifest.canonical_symbol)?;
            let expected = (admitted.listing_civil, None);
            if dates.get(&profile.manifest.canonical_symbol) != Some(&expected)
                || dates
                    .get(&profile.manifest.previous_symbol)
                    .is_some_and(|value| *value != expected)
            {
                return Err(invalid(
                    "primary listing/terminal evidence differs from an admitted profile",
                ));
            }
        }
        Ok(())
    }
    pub fn acquisition_bytes(&self) -> usize {
        self.retained_bytes + WORKSPACE
    }
    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }
    pub fn trading_symbol<'a>(&'a self, canonical_symbol: &'a str, date: Date) -> &'a str {
        if let Some(slot) = self.canonical_slot(canonical_symbol) {
            let profile = &self.members()[slot];
            if date < profile.manifest.effective_date {
                return &profile.manifest.previous_symbol;
            }
        }
        canonical_symbol
    }
    pub fn limit_symbol<'a>(&'a self, canonical_symbol: &'a str, date: Date) -> &'a str {
        if canonical_symbol == SECOND_CANONICAL && self.is_canonical_symbol(canonical_symbol) {
            canonical_symbol
        } else {
            self.trading_symbol(canonical_symbol, date)
        }
    }
    pub fn validate_sources(&self) -> Result<(), DataError> {
        // Serial workspaces; only the bounded shared owner survives each read.
        for profile in self.members() {
            profile.validate_sources()?;
        }
        Ok(())
    }
}
/// The only normalization at a VisibilityCtx boundary. Already inclusive
/// coverage cutoffs go straight to at_cutoff and never pass this function.
pub fn inclusive_research_cutoff(ctx: &VisibilityCtx) -> Result<Timestamp, DataError> {
    if let VisibilityCtx::Research(research) = ctx
        && let ResearchCutoff::Instant(bound) = research.cutoff()
        && let Some(micros) = bound.micros().checked_sub(1)
    {
        return Ok(Timestamp::from_micros(micros));
    }
    Err(invalid(
        "code history requires a positive explicit research instant",
    ))
}

fn read_pinned_json<T: serde::de::DeserializeOwned>(
    path: &Path,
    expected_sha256: &str,
) -> Result<T, DataError> {
    let length = ordinary_path(path, false)?.len();
    if length == 0 || length > JSON_LIMIT as u64 {
        return Err(limited("empty or oversized evidence JSON"));
    }
    let mut bytes = buffer(length as usize + 1)?;
    let mut file = File::open(path).map_err(invalid)?;
    file.read_exact(&mut bytes[..length as usize])
        .map_err(invalid)?;
    if file.read(&mut bytes[length as usize..]).map_err(invalid)? != 0
        || ordinary_path(path, false)?.len() != length
    {
        return Err(invalid("evidence JSON changed while reading"));
    }
    let bytes = &bytes[..length as usize];
    if format!("{:x}", Sha256::digest(bytes)) != expected_sha256 {
        return Err(invalid("evidence JSON digest is not the reviewed digest"));
    }
    serde_json::from_slice(bytes).map_err(invalid)
}

fn read_admitted_evidence(
    manifest_path: &Path,
    expected_sha256: &str,
    source_name: &str,
    admitted: &AdmittedProfile,
    max_bytes: usize,
) -> Result<SecurityCodeHistoryManifest, DataError> {
    // Reserve this fixed envelope before allocating manifest bytes, decoded
    // strings, receipt, streaming hash buffer, retained owner and path copies.
    workspace(max_bytes)?;
    if expected_sha256 != admitted.manifest_sha256 || source_name != SOURCE_NAME {
        return Err(invalid("manifest digest/source pair has not been admitted"));
    }
    let manifest: SecurityCodeHistoryManifest =
        read_pinned_json(manifest_path, admitted.manifest_sha256)?;
    if manifest.schema_version != SCHEMA
        || manifest.rule_version != admitted.manifest_rule
        || manifest.source_name != source_name
        || manifest.canonical_symbol != admitted.canonical
        || manifest.previous_symbol != admitted.previous
        || manifest.effective_date != Date::from_days(admitted.effective)
        || manifest.listing_date != Date::from_days(admitted.listing)
        || manifest.authority_url != admitted.authority_url
        || manifest.authority_file != "issuer.pdf"
        || manifest.authority_sha256 != admitted.authority_sha256
        || manifest.authority_observed_at_micros != admitted.observed
    {
        return Err(invalid("manifest fields contradict the admitted profile"));
    }
    let parent = manifest_path
        .parent()
        .ok_or_else(|| invalid("missing evidence directory"))?;
    let receipt: SecurityCodeHistoryReceipt =
        read_pinned_json(&parent.join("receipt.json"), admitted.receipt_sha256)?;
    if receipt.schema_version != "security-code-history-receipt.v1"
        || receipt.authority_url != manifest.authority_url
        || receipt.authority_file != manifest.authority_file
        || receipt.authority_sha256 != manifest.authority_sha256
        || receipt.authority_bytes != admitted.authority_bytes
        || receipt.started_at_micros != admitted.started
        || receipt.observed_at_micros != manifest.authority_observed_at_micros
        || receipt.started_at_micros == 0
        || receipt.observed_at_micros < receipt.started_at_micros
        || receipt.observed_at_micros > now_micros()?
    {
        return Err(invalid("original acquisition receipt is inconsistent"));
    }
    let (authority_hash, authority_bytes) = hash_pdf(&parent.join(&manifest.authority_file))?;
    if authority_hash != admitted.authority_sha256 || authority_bytes != admitted.authority_bytes {
        return Err(invalid("issuer bytes differ from the reviewed original"));
    }
    Ok(manifest)
}

fn load_owned_issuer(
    manifest_path: &Path,
    expected_sha256: &str,
    source_name: &str,
    admitted: &AdmittedProfile,
) -> Result<OwnedIssuer, DataError> {
    // The caller has admitted the full closed owner plus serial workspace.
    ordinary_path(manifest_path, false)?;
    let manifest = read_admitted_evidence(
        manifest_path,
        expected_sha256,
        source_name,
        admitted,
        WORKSPACE,
    )?;
    let parent = manifest_path
        .parent()
        .ok_or_else(|| invalid("missing evidence directory"))?;
    if parent
        .as_os_str()
        .len()
        .checked_add(1 + manifest.authority_file.len())
        .is_none_or(|length| length > 4096)
    {
        return Err(limited("authority path exceeds4096bytes"));
    }
    let mut manifest_copy = PathBuf::new();
    manifest_copy
        .try_reserve_exact(manifest_path.as_os_str().len())
        .map_err(limited)?;
    manifest_copy.push(manifest_path);
    let mut authority_path = PathBuf::new();
    authority_path
        .try_reserve_exact(parent.as_os_str().len() + 1 + manifest.authority_file.len())
        .map_err(limited)?;
    authority_path.push(parent);
    authority_path.push(&manifest.authority_file);
    let result = OwnedIssuer {
        manifest,
        manifest_sha256: copy_text(expected_sha256)?,
        manifest_path: manifest_copy,
        authority_path,
    };
    if result.manifest_path.capacity() > 4096
        || result.authority_path.capacity() > 4096
        || result.heap_bytes() > PROFILE_HEAP_MAX_BYTES
    {
        return Err(limited(
            "retained issuer capacities exceed admitted ceiling",
        ));
    }
    Ok(result)
}

pub fn load_security_code_history(
    manifest_path: &Path,
    expected_sha256: &str,
    source_name: &str,
    second: Option<(&Path, &str)>,
    max_bytes: usize,
) -> Result<Arc<SecurityCodeHistory>, DataError> {
    // Includes the enum's maximum inline variant, Arc counters, both bounded
    // profile heaps and ONE acquisition/recheck workspace, before any read or
    // owned path copy. Ordinary paths/text are independently bounded below.
    if max_bytes < ACQUISITION_MAX_BYTES {
        return Err(limited(
            "closed context owner plus serial workspace exceeds grant",
        ));
    }
    if expected_sha256 != MANIFEST_SHA256
        || source_name != SOURCE_NAME
        || second.is_some_and(|(_, digest)| digest != SECOND_MANIFEST_SHA256)
    {
        return Err(invalid(
            "original/second digest and source are not admitted",
        ));
    }
    ordinary_path(manifest_path, false)?;
    if let Some((path, _)) = second {
        ordinary_path(path, false)?;
    }
    let original = load_owned_issuer(
        manifest_path,
        expected_sha256,
        source_name,
        &ORIGINAL_PROFILE,
    )?;
    let profiles = match second {
        None => OwnedProfiles::Legacy(Box::new(original)),
        Some((path, digest)) => OwnedProfiles::Pair(Box::new([
            load_owned_issuer(path, digest, source_name, &SECOND_PROFILE)?,
            original,
        ])),
    };
    let boxed_profiles_bytes = match &profiles {
        OwnedProfiles::Legacy(_) => std::mem::size_of::<OwnedIssuer>(),
        OwnedProfiles::Pair(_) => std::mem::size_of::<[OwnedIssuer; 2]>(),
    };
    let mut result = SecurityCodeHistory {
        profiles,
        retained_bytes: 0,
    };
    result.retained_bytes = std::mem::size_of::<SecurityCodeHistory>()
        + boxed_profiles_bytes
        + 2 * std::mem::size_of::<usize>()
        + result
            .members()
            .iter()
            .map(OwnedIssuer::heap_bytes)
            .sum::<usize>();
    if result.retained_bytes > OWNER_MAX_BYTES || result.acquisition_bytes() > max_bytes {
        return Err(limited(
            "retained shared context plus recheck exceeds grant",
        ));
    }
    result.validate_sources()?;
    Ok(Arc::new(result))
}
fn now_micros() -> Result<u64, DataError> {
    let micros = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(invalid)?
        .as_micros();
    u64::try_from(micros)
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| invalid("invalid observation clock"))
}

fn regular(metadata: &Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return false;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Reject junctions and other reparse points as well as symlinks.
        if metadata.file_attributes() & 0x400 != 0 {
            return false;
        }
    }
    true
}

fn ordinary_path(path: &Path, directory: bool) -> Result<Metadata, DataError> {
    if !path.is_absolute()
        || path.as_os_str().len() > 4096
        || path
            .components()
            .any(|part| matches!(part, Component::ParentDir | Component::CurDir))
    {
        return Err(invalid(
            "requires an absolute ordinary path without traversal",
        ));
    }
    let mut result = None;
    for (index, ancestor) in path.ancestors().enumerate() {
        let metadata = std::fs::symlink_metadata(ancestor).map_err(invalid)?;
        if !regular(&metadata)
            || (index > 0 && !metadata.is_dir())
            || (index == 0 && directory != metadata.is_dir())
            || (index == 0 && !directory && !metadata.is_file())
        {
            return Err(invalid("nonordinary file or directory in evidence path"));
        }
        if index == 0 {
            result = Some(metadata);
        }
    }
    result.ok_or_else(|| invalid("empty evidence path"))
}

fn workspace(max_bytes: usize) -> Result<(), DataError> {
    if max_bytes < WORKSPACE {
        return Err(limited(
            "512 KiB acquisition/decoder workspace exceeds grant",
        ));
    }
    Ok(())
}

fn buffer(length: usize) -> Result<Vec<u8>, DataError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(limited)?;
    bytes.resize(length, 0);
    Ok(bytes)
}

#[cfg(test)]
fn create_partial(destination: &Path) -> Result<(PathBuf, File), DataError> {
    let parent = destination
        .parent()
        .ok_or_else(|| invalid("missing parent"))?;
    ordinary_path(parent, true)?;
    if std::fs::symlink_metadata(destination).is_ok() {
        return Err(invalid("published evidence already exists"));
    }
    let partial = destination.with_extension("partial");
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial)
        .map_err(invalid)?;
    Ok((partial, file))
}

#[cfg(test)]
fn publish_partial(partial: &Path, destination: &Path) -> Result<(), DataError> {
    ordinary_path(partial, false)?;
    ordinary_path(
        destination
            .parent()
            .ok_or_else(|| invalid("missing parent"))?,
        true,
    )?;
    // Unlike rename on Unix, hard_link cannot replace a previously published
    // destination. Both paths are in the same ordinary evidence directory.
    std::fs::hard_link(partial, destination).map_err(invalid)?;
    std::fs::remove_file(partial).map_err(invalid)?;
    #[cfg(unix)]
    File::open(
        destination
            .parent()
            .ok_or_else(|| invalid("missing parent"))?,
    )
    .and_then(|directory| directory.sync_all())
    .map_err(invalid)?;
    // Windows has no portable directory fsync; every file was synced before
    // publication. Receipt/manifest remain the explicit completion markers.
    Ok(())
}

#[cfg(test)]
fn write_json<T: Serialize>(destination: &Path, value: &T) -> Result<String, DataError> {
    let bytes = serde_json::to_vec_pretty(value).map_err(invalid)?;
    if bytes.len() > JSON_LIMIT {
        return Err(limited("receipt or manifest exceeds 64 KiB"));
    }
    let hash = format!("{:x}", Sha256::digest(&bytes));
    let (partial, mut file) = create_partial(destination)?;
    file.write_all(&bytes).map_err(invalid)?;
    file.sync_all().map_err(invalid)?;
    drop(file);
    publish_partial(&partial, destination)?;
    Ok(hash)
}

fn hash_pdf(path: &Path) -> Result<(String, u64), DataError> {
    let metadata = ordinary_path(path, false)?;
    if metadata.len() < 5 || metadata.len() > PDF_LIMIT as u64 {
        return Err(limited("issuer PDF size outside 5 bytes..16 MiB"));
    }
    let mut file = File::open(path).map_err(invalid)?;
    let mut bytes = buffer(CHUNK)?;
    let mut hash = Sha256::new();
    let mut total = 0_u64;
    let mut header = [0_u8; 5];
    file.read_exact(&mut header).map_err(invalid)?;
    if &header != b"%PDF-" {
        return Err(invalid("issuer response is not a PDF"));
    }
    hash.update(header);
    total += 5;
    loop {
        let count = file.read(&mut bytes).map_err(invalid)?;
        if count == 0 {
            break;
        }
        total = total
            .checked_add(count as u64)
            .ok_or_else(|| limited("size overflow"))?;
        if total > metadata.len() {
            return Err(invalid("issuer file grew while hashing"));
        }
        hash.update(&bytes[..count]);
    }
    if total != metadata.len() || ordinary_path(path, false)?.len() != total {
        return Err(invalid("issuer file size changed while hashing"));
    }
    Ok((format!("{:x}", hash.finalize()), total))
}

#[cfg(test)]
fn import_security_code_history_authority(
    destination: &Path,
    max_bytes: usize,
) -> Result<PathBuf, DataError> {
    workspace(max_bytes)?;
    let parent = destination
        .parent()
        .ok_or_else(|| invalid("missing import parent"))?;
    ordinary_path(parent, true)?;
    if destination.components().any(|part| {
        matches!(part, Component::Normal(name) if name.to_string_lossy().eq_ignore_ascii_case("target"))
    }) {
        return Err(invalid("reusable authority must be outside target"));
    }
    // A failed attempt keeps its partial directory. A new attempt must name a
    // fresh destination and receives a new actual acquisition observation.
    std::fs::create_dir(destination).map_err(invalid)?;
    ordinary_path(destination, true)?;
    let started_at_micros = now_micros()?;
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(60))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(invalid)?;
    let mut response = client.get(AUTHORITY_URL).send().map_err(invalid)?;
    if response.status().as_u16() != 200 || response.url().as_str() != AUTHORITY_URL {
        return Err(invalid(format!(
            "issuer HTTP status/URL differs: {}",
            response.status()
        )));
    }
    let limit = max_bytes.min(PDF_LIMIT) as u64;
    let declared = response.content_length();
    if declared.is_some_and(|length| length < 5 || length > limit) {
        return Err(limited("issuer Content-Length exceeds the approved bound"));
    }
    let pdf = destination.join("issuer.pdf");
    let (partial, mut file) = create_partial(&pdf)?;
    let mut bytes = buffer(CHUNK)?;
    let mut total = 0_u64;
    let mut hash = Sha256::new();
    loop {
        let count = response.read(&mut bytes).map_err(invalid)?;
        if count == 0 {
            break;
        }
        total = total
            .checked_add(count as u64)
            .ok_or_else(|| limited("size overflow"))?;
        if total > limit {
            return Err(limited("issuer response exceeds the approved bound"));
        }
        file.write_all(&bytes[..count]).map_err(invalid)?;
        hash.update(&bytes[..count]);
    }
    if total < 5 || declared.is_some_and(|length| length != total) {
        return Err(invalid("incomplete issuer response"));
    }
    let observed_at_micros = now_micros()?;
    if observed_at_micros < started_at_micros {
        return Err(invalid("observation clock moved backwards"));
    }
    drop(bytes);
    drop(response);
    drop(client);
    file.sync_all().map_err(invalid)?;
    drop(file);
    let authority_sha256 = format!("{:x}", hash.finalize());
    if hash_pdf(&partial)? != (authority_sha256.clone(), total) {
        return Err(invalid("saved issuer bytes differ from received bytes"));
    }
    publish_partial(&partial, &pdf)?;
    let receipt = SecurityCodeHistoryReceipt {
        schema_version: "security-code-history-receipt.v1".into(),
        authority_url: AUTHORITY_URL.into(),
        authority_file: "issuer.pdf".into(),
        authority_sha256,
        authority_bytes: total,
        started_at_micros,
        observed_at_micros,
    };
    let receipt_path = destination.join("receipt.json");
    write_json(&receipt_path, &receipt)?;
    Ok(receipt_path)
}

#[cfg(test)]
fn publish_security_code_history_manifest(
    destination: &Path,
    source_name: &str,
    receipt_path: &Path,
    max_bytes: usize,
) -> Result<String, DataError> {
    workspace(max_bytes)?;
    ordinary_path(destination, true)?;
    if source_name != SOURCE_NAME || receipt_path != destination.join("receipt.json") {
        return Err(invalid("unsupported source or original receipt location"));
    }
    let length = ordinary_path(receipt_path, false)?.len();
    if length == 0 || length > JSON_LIMIT as u64 {
        return Err(limited("receipt exceeds 64 KiB or is empty"));
    }
    let mut bytes = buffer(length as usize + 1)?;
    let mut file = File::open(receipt_path).map_err(invalid)?;
    file.read_exact(&mut bytes[..length as usize])
        .map_err(invalid)?;
    if file.read(&mut bytes[length as usize..]).map_err(invalid)? != 0 {
        return Err(invalid("receipt grew while reading"));
    }
    let receipt: SecurityCodeHistoryReceipt =
        serde_json::from_slice(&bytes[..length as usize]).map_err(invalid)?;
    if receipt.schema_version != "security-code-history-receipt.v1"
        || receipt.authority_url != AUTHORITY_URL
        || receipt.authority_file != "issuer.pdf"
        || receipt.started_at_micros == 0
        || receipt.observed_at_micros < receipt.started_at_micros
        || receipt.observed_at_micros > now_micros()?
        || hash_pdf(&destination.join("issuer.pdf"))?
            != (receipt.authority_sha256.clone(), receipt.authority_bytes)
    {
        return Err(invalid("original receipt and issuer PDF do not agree"));
    }
    let manifest = SecurityCodeHistoryManifest {
        schema_version: "security-code-history.v1".into(),
        rule_version: "tushare-security-code-history.v1".into(),
        source_name: source_name.into(),
        canonical_symbol: "001914.SZ".into(),
        previous_symbol: "000043.SZ".into(),
        effective_date: Date::from_civil(2019, 12, 16).ok_or_else(|| invalid("profile date"))?,
        listing_date: Date::from_civil(1994, 9, 28)
            .ok_or_else(|| invalid("profile listing date"))?,
        authority_url: receipt.authority_url,
        authority_file: receipt.authority_file,
        authority_sha256: receipt.authority_sha256,
        authority_observed_at_micros: receipt.observed_at_micros,
    };
    write_json(&destination.join("manifest.json"), &manifest)
}

#[cfg(test)]
pub fn authority_test_manifest() -> Result<PathBuf, DataError> {
    std::env::var_os("ALFARS_CODE_HISTORY_MANIFEST")
        .map(PathBuf::from)
        .ok_or_else(|| invalid("ALFARS_CODE_HISTORY_MANIFEST is required"))
}

#[cfg(test)]
pub fn authority_test_second_manifest() -> Result<PathBuf, DataError> {
    std::env::var_os("ALFARS_CODE_HISTORY_SECOND_MANIFEST")
        .map(PathBuf::from)
        .ok_or_else(|| invalid("ALFARS_CODE_HISTORY_SECOND_MANIFEST is required"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Explicit reviewed CR-179 issuer acquisition; never part of ordinary tests"]
    fn security_code_history_import_authority_real() -> Result<(), DataError> {
        let destination = PathBuf::from(
            std::env::var_os("ALFARS_CODE_HISTORY_IMPORT_DIR")
                .ok_or_else(|| invalid("ALFARS_CODE_HISTORY_IMPORT_DIR is required"))?,
        );
        let source = std::env::var("ALFARS_CODE_HISTORY_SOURCE").map_err(invalid)?;
        if source != SOURCE_NAME {
            return Err(invalid("unsupported import source"));
        }
        let receipt = import_security_code_history_authority(&destination, PDF_LIMIT)?;
        let hash =
            publish_security_code_history_manifest(&destination, &source, &receipt, WORKSPACE)?;
        println!(
            "CODE_HISTORY_MANIFEST={} SHA256={hash}",
            destination.join("manifest.json").display()
        );
        Ok(())
    }

    #[test]
    #[ignore = "Genuine independently admitted two-issuer authority/wire; no market or financial acceptance"]
    fn security_code_history_two_issuer_wire_real() -> Result<(), DataError> {
        let original = authority_test_manifest()?;
        let second = authority_test_second_manifest()?;
        let pair_source = Some((second.as_path(), SECOND_MANIFEST_SHA256));
        assert!(matches!(
            load_security_code_history(
                &original,
                MANIFEST_SHA256,
                SOURCE_NAME,
                pair_source,
                ACQUISITION_MAX_BYTES - 1
            ),
            Err(DataError::ResourceLimit { .. })
        ));
        let owner = load_security_code_history(
            &original,
            MANIFEST_SHA256,
            SOURCE_NAME,
            pair_source,
            ACQUISITION_MAX_BYTES,
        )?;
        assert!(owner.retained_bytes() <= OWNER_MAX_BYTES);
        // The existing Lab1MiB preflight remains a conservative ceiling for this
        // source owner plus serial recheck; this is not whole-stage feasibility.
        assert!(ACQUISITION_MAX_BYTES <= 1024 * 1024);
        assert_eq!(owner.canonical_slot(SECOND_CANONICAL), Some(0));
        assert_eq!(owner.canonical_slot(CANONICAL), Some(1));
        assert_eq!(owner.canonical_symbol(SECOND_PREVIOUS), SECOND_CANONICAL);
        assert_eq!(owner.canonical_symbol(PREVIOUS), CANONICAL);
        for previous in [SECOND_PREVIOUS, PREVIOUS] {
            assert!(!owner.numeric_symbol_is_selected(previous));
            assert!(!owner.suspension_symbol_is_selected(previous));
        }
        assert_eq!(
            owner.trading_symbol(SECOND_CANONICAL, Date::from_days(17890)),
            SECOND_PREVIOUS
        );
        assert_eq!(
            owner.limit_symbol(SECOND_CANONICAL, Date::from_days(17890)),
            SECOND_CANONICAL
        );
        assert_eq!(
            owner.trading_symbol(SECOND_CANONICAL, Date::from_days(17891)),
            SECOND_CANONICAL
        );
        assert_eq!(
            owner.limit_symbol(CANONICAL, Date::from_days(18245)),
            PREVIOUS
        );
        assert_eq!(
            owner.limit_symbol(CANONICAL, Date::from_days(18246)),
            CANONICAL
        );
        assert!(
            owner
                .at_cutoff(Timestamp::from_micros(SECOND_AUTHORITY_OBSERVED - 1))
                .is_err()
        );
        let snapshot = owner.at_cutoff(Timestamp::from_micros(SECOND_AUTHORITY_OBSERVED))?;
        assert!(snapshot.retained_bytes() <= SNAPSHOT_OWNER_MAX_BYTES);
        assert_eq!(snapshot.schema_version(), PAIR_SCHEMA);
        let legacy_owner = load_security_code_history(
            &original,
            MANIFEST_SHA256,
            SOURCE_NAME,
            None,
            ACQUISITION_MAX_BYTES,
        )?;
        let legacy = legacy_owner.at_cutoff(Timestamp::from_micros(SECOND_AUTHORITY_OBSERVED))?;
        assert_eq!(legacy.profiles(), &snapshot.profiles()[1..]);
        // Legacy output remains the exact13-field issuer payload, without a tag.
        assert_eq!(
            serde_json::to_vec(&legacy).map_err(invalid)?,
            serde_json::to_vec(&snapshot.profiles()[1]).map_err(invalid)?
        );
        let encoded = serde_json::to_vec(&snapshot).map_err(invalid)?;
        assert!(encoded.len() <= JSON_LIMIT);
        let reopened: SecurityCodeHistorySnapshot =
            serde_json::from_slice(&encoded).map_err(invalid)?;
        assert_eq!(reopened, snapshot);
        let genuine: serde_json::Value = serde_json::from_slice(&encoded).map_err(invalid)?;
        assert_eq!(genuine.as_object().unwrap().len(), 5);
        assert_eq!(genuine["profiles"].as_array().unwrap().len(), 2);
        for profile in genuine["profiles"].as_array().unwrap() {
            assert_eq!(profile.as_object().unwrap().len(), 13);
        }
        for key in [
            "schema_version",
            "source_name",
            "run_cutoff_micros",
            "profiles",
            "content_fingerprint",
        ] {
            let mut missing = genuine.clone();
            missing.as_object_mut().unwrap().remove(key);
            assert!(serde_json::from_value::<SecurityCodeHistorySnapshot>(missing).is_err());
            let mut null = genuine.clone();
            null[key] = serde_json::Value::Null;
            assert!(serde_json::from_value::<SecurityCodeHistorySnapshot>(null).is_err());
        }
        for count in [0, 1, 3] {
            let mut changed = genuine.clone();
            changed["profiles"] = serde_json::Value::Array(
                (0..count)
                    .map(|index| genuine["profiles"][index % 2].clone())
                    .collect(),
            );
            assert!(serde_json::from_value::<SecurityCodeHistorySnapshot>(changed).is_err());
        }
        let mut reordered = genuine.clone();
        reordered["profiles"].as_array_mut().unwrap().swap(0, 1);
        assert!(serde_json::from_value::<SecurityCodeHistorySnapshot>(reordered).is_err());
        for key in ["source_name", "run_cutoff_micros", "content_fingerprint"] {
            let mut changed = genuine.clone();
            changed["profiles"][0][key] = genuine["profiles"][1][key].clone();
            if key == "source_name" || key == "run_cutoff_micros" {
                changed["profiles"][0][key] = serde_json::Value::Null;
            }
            assert!(serde_json::from_value::<SecurityCodeHistorySnapshot>(changed).is_err());
        }
        let mut hybrid = genuine.clone();
        hybrid["rule_version"] = genuine["profiles"][1]["rule_version"].clone();
        assert!(serde_json::from_value::<SecurityCodeHistorySnapshot>(hybrid).is_err());
        let mut unknown = genuine.clone();
        unknown["unreviewed_policy"] = serde_json::json!(true);
        assert!(serde_json::from_value::<SecurityCodeHistorySnapshot>(unknown).is_err());
        let duplicate = format!(
            "{{\"schema_version\":\"{PAIR_SCHEMA}\",{}",
            std::str::from_utf8(&encoded[1..]).map_err(invalid)?
        );
        assert!(serde_json::from_str::<SecurityCodeHistorySnapshot>(&duplicate).is_err());
        assert!(
            serde_json::from_value::<SecurityCodeHistorySnapshot>(genuine["profiles"][0].clone())
                .is_err()
        );
        for previous in [PREVIOUS, SECOND_PREVIOUS] {
            let id = crate::storage::sources::stable_instrument_id(previous).as_u64();
            assert!(validate_context_axis(Some(&snapshot), &[id]).is_err());
            assert!(validate_context_symbols(Some(&snapshot), &[previous.to_string()]).is_err());
        }
        let canonical = [SECOND_CANONICAL.to_string(), CANONICAL.to_string()];
        validate_context_symbols(Some(&snapshot), &canonical)?;
        let mut unchanged = Sha256::new();
        unchanged.update(b"existing-unextended-preimage");
        let before = unchanged.clone().finalize();
        hash_context(&mut unchanged, "existing-domain", None)?;
        assert_eq!(before, unchanged.finalize());
        owner.validate_sources()?;
        println!(
            "TWO_ISSUER_WIRE_OK owner_inline={} acquisition_max={} retained={} snapshot_inline={} snapshot_max={} decode={} cutoff={} fingerprint={}",
            std::mem::size_of::<SecurityCodeHistory>(),
            ACQUISITION_MAX_BYTES,
            owner.retained_bytes(),
            std::mem::size_of::<SecurityCodeHistorySnapshot>(),
            SNAPSHOT_OWNER_MAX_BYTES,
            SNAPSHOT_DECODE_BYTES,
            snapshot.run_cutoff_micros(),
            snapshot.content_fingerprint()
        );
        Ok(())
    }

    #[test]
    #[ignore = "Requires independently admitted genuine issuer evidence and a fresh output directory"]
    fn security_code_history_authority_real() -> Result<(), DataError> {
        use alfars_core::time::ResearchCtx;

        let manifest_path = authority_test_manifest()?;
        let output = PathBuf::from(
            std::env::var_os("ALFARS_CODE_HISTORY_TEST_OUTPUT")
                .ok_or_else(|| invalid("ALFARS_CODE_HISTORY_TEST_OUTPUT is required"))?,
        );
        ordinary_path(
            output
                .parent()
                .ok_or_else(|| invalid("missing output parent"))?,
            true,
        )?;
        if output.components().any(|part| {
            matches!(part, Component::Normal(name) if name.to_string_lossy().eq_ignore_ascii_case("target"))
        }) {
            return Err(invalid("authority evidence must persist outside target"));
        }
        std::fs::create_dir(&output).map_err(invalid)?;
        let owner = load_security_code_history(
            &manifest_path,
            MANIFEST_SHA256,
            SOURCE_NAME,
            None,
            ACQUISITION_MAX_BYTES,
        )?;
        assert!(owner.retained_bytes() < WORKSPACE);
        assert!(matches!(
            load_security_code_history(
                &manifest_path,
                MANIFEST_SHA256,
                SOURCE_NAME,
                None,
                ACQUISITION_MAX_BYTES - 1
            ),
            Err(DataError::ResourceLimit { .. })
        ));
        assert!(
            load_security_code_history(
                &manifest_path,
                AUTHORITY_SHA256,
                SOURCE_NAME,
                None,
                ACQUISITION_MAX_BYTES
            )
            .is_err()
        );
        assert!(
            load_security_code_history(
                &manifest_path,
                MANIFEST_SHA256,
                "another_source",
                None,
                ACQUISITION_MAX_BYTES
            )
            .is_err()
        );
        assert!(
            load_security_code_history(
                &PathBuf::from("manifest.json"),
                MANIFEST_SHA256,
                SOURCE_NAME,
                None,
                ACQUISITION_MAX_BYTES
            )
            .is_err()
        );

        // Correctness anchors: original notice and primary listing product. These
        // are the real codes/dates, not invented prices, holdings or market rows.
        assert_eq!(owner.canonical_symbol(PREVIOUS), CANONICAL);
        assert_eq!(owner.canonical_symbol(CANONICAL), CANONICAL);
        assert!(!owner.numeric_symbol_is_selected(PREVIOUS));
        assert!(owner.numeric_symbol_is_selected(CANONICAL));
        assert!(!owner.suspension_symbol_is_selected(PREVIOUS));
        assert!(owner.suspension_symbol_is_selected(CANONICAL));
        assert_eq!(
            owner.trading_symbol(CANONICAL, Date::from_days(18245)),
            PREVIOUS
        );
        assert_eq!(
            owner.trading_symbol(CANONICAL, Date::from_days(18246)),
            CANONICAL
        );
        assert_eq!(
            owner.trading_symbol(CANONICAL, Date::from_days(18247)),
            CANONICAL
        );
        let observed = owner.members()[0].manifest.authority_observed_at_micros;
        assert!(
            owner
                .at_cutoff(Timestamp::from_micros(observed - 1))
                .is_err()
        );
        let snapshot = owner.at_cutoff(Timestamp::from_micros(observed))?;
        assert_eq!(owner.members()[0].manifest.rule_version, MANIFEST_RULE);
        assert_eq!(snapshot.profiles()[0].rule_version, RULE);
        let mut obsolete = snapshot.clone();
        if let SecurityCodeHistorySnapshot::Legacy(profile) = &mut obsolete {
            profile.rule_version = MANIFEST_RULE.into();
            profile.content_fingerprint = profile.computed_fingerprint();
        }
        assert!(obsolete.validate().is_err());
        assert!(
            serde_json::from_value::<SecurityCodeHistorySnapshot>(
                serde_json::to_value(&obsolete).map_err(invalid)?
            )
            .is_err()
        );
        assert_eq!(
            snapshot.profiles()[0].listing_date,
            Date::from_civil(1994, 9, 28).unwrap()
        );
        let next = owner.at_cutoff(Timestamp::from_micros(observed + 1))?;
        assert_ne!(snapshot.content_fingerprint(), next.content_fingerprint());
        assert!(snapshot.retained_bytes() < WORKSPACE - owner.retained_bytes());
        for (exclusive, accepted) in [(0, false), (observed, false), (observed + 1, true)] {
            let ctx = VisibilityCtx::Research(ResearchCtx::new(
                ResearchCutoff::Instant(Timestamp::from_micros(exclusive)),
                1,
            ));
            let result = inclusive_research_cutoff(&ctx).and_then(|cutoff| owner.at_cutoff(cutoff));
            assert_eq!(result.is_ok(), accepted);
            if let Ok(value) = result {
                assert_eq!(value, snapshot);
            }
        }
        let date_ctx = VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::Date(alfars_core::time::TradingDate::from_days(20732)),
            1,
        ));
        assert!(inclusive_research_cutoff(&date_ctx).is_err());
        assert!(
            inclusive_research_cutoff(&VisibilityCtx::Prod(alfars_core::time::ProdCtx)).is_err()
        );
        let pseudo = VisibilityCtx::PseudoProd(alfars_core::time::PseudoProdCtx::starting_at(
            Timestamp::from_micros(observed + 1),
        ));
        assert!(inclusive_research_cutoff(&pseudo).is_err());

        let encoded = serde_json::to_vec(&snapshot).map_err(invalid)?;
        assert_eq!(
            serde_json::from_slice::<SecurityCodeHistorySnapshot>(&encoded).map_err(invalid)?,
            snapshot
        );
        let genuine: serde_json::Value = serde_json::from_slice(&encoded).map_err(invalid)?;
        let mut spare_capacity = genuine.clone();
        let mut source_with_spare_capacity = String::with_capacity(4096);
        source_with_spare_capacity.push_str(SOURCE_NAME);
        spare_capacity["source_name"] = serde_json::Value::String(source_with_spare_capacity);
        let trimmed: SecurityCodeHistorySnapshot =
            serde_json::from_value(spare_capacity).map_err(invalid)?;
        assert_eq!(trimmed, snapshot);
        assert!(trimmed.profiles()[0].source_name.capacity() <= 256);
        for (field, bound) in [
            ("schema_version", 64),
            ("rule_version", 64),
            ("source_name", 256),
            ("canonical_symbol", 9),
            ("previous_symbol", 9),
            ("authority_url", 2048),
            ("authority_sha256", 64),
            ("manifest_sha256", 64),
            ("content_fingerprint", 64),
        ] {
            let mut oversized = genuine.clone();
            oversized[field] = serde_json::Value::String("x".repeat(bound + 1));
            let json = serde_json::to_vec(&oversized).map_err(invalid)?;
            // Check the specific decoder rejection, not merely later profile mismatch.
            for error in [
                serde_json::from_slice::<SecurityCodeHistorySnapshot>(&json).unwrap_err(),
                serde_json::from_value::<SecurityCodeHistorySnapshot>(oversized).unwrap_err(),
            ] {
                assert!(
                    error.to_string().contains("exceeds field bound"),
                    "{field}: {error}"
                );
            }
        }
        // Malformed carrier controls derived from the genuine snapshot are internal
        // regression anchors; they do not substitute fabricated financial evidence.
        for key in [
            "schema_version",
            "rule_version",
            "source_name",
            "canonical_symbol",
            "previous_symbol",
            "authority_url",
            "authority_sha256",
            "manifest_sha256",
            "content_fingerprint",
        ] {
            let mut changed = genuine.clone();
            changed[key] = serde_json::Value::String(String::new());
            assert!(
                serde_json::from_value::<SecurityCodeHistorySnapshot>(changed).is_err(),
                "{key}"
            );
        }
        for key in [
            "effective_date",
            "listing_date",
            "authority_observed_at_micros",
            "run_cutoff_micros",
        ] {
            let mut changed = genuine.clone();
            changed[key] = serde_json::json!(0);
            assert!(
                serde_json::from_value::<SecurityCodeHistorySnapshot>(changed).is_err(),
                "{key}"
            );
        }
        let mut unknown = genuine.clone();
        unknown["unreviewed_policy"] = serde_json::json!(true);
        assert!(serde_json::from_value::<SecurityCodeHistorySnapshot>(unknown).is_err());
        assert!(
            serde_json::from_value::<SecurityCodeHistorySnapshot>(serde_json::Value::Null).is_err()
        );
        let mut forged = snapshot.clone();
        if let SecurityCodeHistorySnapshot::Legacy(profile) = &mut forged {
            profile.source_name = "another_source".into();
            profile.content_fingerprint = profile.computed_fingerprint();
        }
        assert!(forged.validate().is_err());

        let original_dir = manifest_path
            .parent()
            .ok_or_else(|| invalid("missing evidence directory"))?;
        for case in [
            "changed-pdf",
            "changed-receipt",
            "missing-receipt",
            "changed-manifest",
            "relocated",
        ] {
            let dir = output.join(case);
            std::fs::create_dir(&dir).map_err(invalid)?;
            for name in ["issuer.pdf", "receipt.json", "manifest.json"] {
                if case == "missing-receipt" && name == "receipt.json" {
                    continue;
                }
                std::fs::copy(original_dir.join(name), dir.join(name)).map_err(invalid)?;
            }
            let changed_file = match case {
                "changed-pdf" => Some("issuer.pdf"),
                "changed-receipt" => Some("receipt.json"),
                "changed-manifest" => Some("manifest.json"),
                _ => None,
            };
            if let Some(name) = changed_file {
                // Whitespace-only append preserves the JSON's values; exact pinned
                // bytes still must reject. PDF modification is likewise detectable.
                OpenOptions::new()
                    .append(true)
                    .open(dir.join(name))
                    .map_err(invalid)?
                    .write_all(b"\n")
                    .map_err(invalid)?;
            }
            let loaded = load_security_code_history(
                &dir.join("manifest.json"),
                MANIFEST_SHA256,
                SOURCE_NAME,
                None,
                ACQUISITION_MAX_BYTES,
            );
            if case == "relocated" {
                let relocated = loaded?;
                assert_eq!(
                    relocated.at_cutoff(Timestamp::from_micros(observed))?,
                    snapshot
                );
                // Rechecks detect source mutation after the immutable owner exists.
                OpenOptions::new()
                    .append(true)
                    .open(dir.join("issuer.pdf"))
                    .map_err(invalid)?
                    .write_all(b"\n")
                    .map_err(invalid)?;
                assert!(relocated.validate_sources().is_err());
            } else {
                assert!(loaded.is_err(), "{case}");
            }
        }
        owner.validate_sources()?;
        write_json(&output.join("snapshot.json"), &snapshot)?;
        println!(
            "AUTHORITY_OK manifest={MANIFEST_SHA256} issuer={AUTHORITY_SHA256} receipt={RECEIPT_SHA256} observed={observed} retained={} snapshot_bytes={} fingerprint={}",
            owner.retained_bytes(),
            snapshot.retained_bytes(),
            snapshot.content_fingerprint()
        );
        Ok(())
    }

    #[test]
    #[ignore = "Fresh-process reopen of the genuine authority snapshot; no model resume claim"]
    fn security_code_history_reopen_authority_real() -> Result<(), DataError> {
        let manifest_path = authority_test_manifest()?;
        let snapshot_path = PathBuf::from(
            std::env::var_os("ALFARS_CODE_HISTORY_REOPEN_SNAPSHOT")
                .ok_or_else(|| invalid("ALFARS_CODE_HISTORY_REOPEN_SNAPSHOT is required"))?,
        );
        let snapshot_hash = std::env::var("ALFARS_CODE_HISTORY_REOPEN_SHA256").map_err(invalid)?;
        workspace(WORKSPACE)?;
        let snapshot: SecurityCodeHistorySnapshot =
            read_pinned_json(&snapshot_path, &snapshot_hash)?;
        let owner = load_security_code_history(
            &manifest_path,
            MANIFEST_SHA256,
            SOURCE_NAME,
            None,
            ACQUISITION_MAX_BYTES,
        )?;
        assert_eq!(
            snapshot,
            owner.at_cutoff(Timestamp::from_micros(snapshot.run_cutoff_micros()))?
        );
        owner.validate_sources()?;
        println!(
            "AUTHORITY_REOPEN_OK manifest={MANIFEST_SHA256} fingerprint={}",
            snapshot.content_fingerprint()
        );
        Ok(())
    }
}
