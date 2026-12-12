//! Pure-leaf `SecurityCodeHistorySnapshot` wire types, bounds, and serde decoders (L1).
//!
//! Zero dependency on `schema::types` (`DataError`) or `storage::sources`, ensuring
//! `schema::types -> security_code_history::types` is strictly acyclic.

use serde::{Deserialize, Serialize};

use crate::Sha256Hasher;
use alfars_core::time::Date;

pub(super) const AUTHORITY_URL: &str =
    "https://static.cninfo.com.cn/finalpage/2019-12-16/1207164397.PDF";
pub(super) const SOURCE_NAME: &str = "tushare_daily";
pub(super) const PDF_LIMIT: usize = 16 * 1024 * 1024;
pub(super) const JSON_LIMIT: usize = 64 * 1024;
pub(super) const CHUNK: usize = 64 * 1024;
// One stream buffer, bounded JSON plus decoded strings, hashing and receipt
// owners. The PDF is streamed to disk and never retained as a whole allocation.
// This is the explicit Rust-owner workspace, not the HTTP/TLS runtime or total
// process footprint; the launcher separately reserves native/runtime headroom.
pub(super) const WORKSPACE: usize = 512 * 1024;

// Independently reviewed original acquisition, issuer-round1 (2026-10-06).
// A caller-authored, self-consistent manifest is not an admission authority.
pub(super) const MANIFEST_SHA256: &str =
    "cb3f466a3e4c9667539f7a9917bf18b082ad21174d26013ee5c8199608afbe29";
pub(super) const AUTHORITY_SHA256: &str =
    "46160431c51df23c30b3be802eb140492255128fb166d103ed735a62f303ab05";
pub(super) const RECEIPT_SHA256: &str =
    "7d7873c394151391a27325200fdcdb5a25aa3093abfb8c23d45e081e127cfada";
pub(super) const AUTHORITY_BYTES: u64 = 146_097;
pub(super) const ACQUISITION_STARTED: u64 = 1_791_285_288_130_218;
pub(super) const AUTHORITY_OBSERVED: u64 = 1_791_285_288_204_956;
pub(super) const SCHEMA: &str = "security-code-history.v1";
pub(super) const RULE: &str = "tushare-security-code-history.v2";
pub(super) const MANIFEST_RULE: &str = "tushare-security-code-history.v1";
pub(super) const CANONICAL: &str = "001914.SZ";
pub(super) const PREVIOUS: &str = "000043.SZ";
pub(super) const PAIR_SCHEMA: &str = "security-code-history-context.v2";
pub(super) const SECOND_CANONICAL: &str = "001872.SZ";
pub(super) const SECOND_PREVIOUS: &str = "000022.SZ";
pub(super) const SECOND_RULE: &str = "tushare-security-code-history-001872.v1";
pub const SECOND_MANIFEST_SHA256: &str =
    "918f4e4814aaf7341ae5189aec6ab1f45203c74e580b9e7ee3817083ef13ebb1";
pub const SECOND_AUTHORITY_OBSERVED: u64 = 1_792_148_932_144_013;

// CR-184: independently admitted actual acquisition, 2026-10-16. These
// observations are acquisition times, never the notice's effective date.
#[derive(Debug)]
pub(super) struct AdmittedProfile {
    pub(super) canonical: &'static str,
    pub(super) previous: &'static str,
    pub(super) rule: &'static str,
    pub(super) manifest_rule: &'static str,
    pub(super) effective: u32,
    pub(super) listing: u32,
    pub(super) listing_civil: i64,
    pub(super) authority_url: &'static str,
    pub(super) authority_sha256: &'static str,
    pub(super) authority_bytes: u64,
    pub(super) receipt_sha256: &'static str,
    pub(super) manifest_sha256: &'static str,
    pub(super) started: u64,
    pub(super) observed: u64,
}

pub(super) const ORIGINAL_PROFILE: AdmittedProfile = AdmittedProfile {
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

pub(super) const SECOND_PROFILE: AdmittedProfile = AdmittedProfile {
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

pub(super) fn invalid_wire(detail: impl std::fmt::Display) -> String {
    format!("security code history: {detail}")
}

pub(super) fn copy_text_wire(text: &str) -> Result<String, String> {
    let mut owned = String::new();
    owned
        .try_reserve_exact(text.len())
        .map_err(|err| format!("security code history: {err}"))?;
    owned.push_str(text);
    Ok(owned)
}

pub(super) fn admitted_profile_ref(canonical: &str) -> Result<&'static AdmittedProfile, String> {
    match canonical {
        CANONICAL => Ok(&ORIGINAL_PROFILE),
        SECOND_CANONICAL => Ok(&SECOND_PROFILE),
        _ => Err(invalid_wire("unknown issuer profile")),
    }
}

// A fallible String reservation alone is not a length bound. Reject before
// copying borrowed JSON strings or accepting an already-owned Value string.
// The enclosing wire reader must additionally bound input and decoder scratch.
pub(super) fn bounded_text<'de, D, const LIMIT: usize>(deserializer: D) -> Result<String, D::Error>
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
            let owned = copy_text_wire(value).map_err(E::custom)?;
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
pub(super) struct SecurityCodeHistoryReceipt {
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    pub(super) schema_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 2048>")]
    pub(super) authority_url: String,
    #[serde(deserialize_with = "bounded_text::<_, 128>")]
    pub(super) authority_file: String,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    pub(super) authority_sha256: String,
    pub(super) authority_bytes: u64,
    pub(super) started_at_micros: u64,
    pub(super) observed_at_micros: u64,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SecurityCodeHistoryManifest {
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    pub(super) schema_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    pub(super) rule_version: String,
    #[serde(deserialize_with = "bounded_text::<_, 256>")]
    pub(super) source_name: String,
    #[serde(deserialize_with = "bounded_text::<_, 9>")]
    pub(super) canonical_symbol: String,
    #[serde(deserialize_with = "bounded_text::<_, 9>")]
    pub(super) previous_symbol: String,
    pub(super) effective_date: Date,
    pub(super) listing_date: Date,
    #[serde(deserialize_with = "bounded_text::<_, 2048>")]
    pub(super) authority_url: String,
    #[serde(deserialize_with = "bounded_text::<_, 128>")]
    pub(super) authority_file: String,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    pub(super) authority_sha256: String,
    pub(super) authority_observed_at_micros: u64,
}

/// Serialized evidence is validated on decode, but authenticating a producer
/// also requires the assembled Data owner and its original source rechecks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "SecurityCodeHistoryIssuerWire")]
pub struct SecurityCodeHistoryIssuerSnapshot {
    pub(super) schema_version: String,
    pub(super) rule_version: String,
    pub(super) source_name: String,
    pub(super) canonical_symbol: String,
    pub(super) previous_symbol: String,
    pub(super) effective_date: Date,
    pub(super) listing_date: Date,
    pub(super) authority_url: String,
    pub(super) authority_sha256: String,
    pub(super) authority_observed_at_micros: u64,
    pub(super) manifest_sha256: String,
    pub(super) run_cutoff_micros: u64,
    pub(super) content_fingerprint: String,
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
    type Error = String;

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
        result.validate_wire()?;
        Ok(result)
    }
}

pub(super) fn hash_text(hash: &mut Sha256Hasher, text: &str) {
    hash.update((text.len() as u64).to_le_bytes());
    hash.update(text.as_bytes());
}

impl SecurityCodeHistoryIssuerSnapshot {
    pub(super) fn validate_wire(&self) -> Result<(), String> {
        let profile = admitted_profile_ref(&self.canonical_symbol)?;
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
            return Err(invalid_wire(
                "snapshot is not an admitted issuer and cutoff",
            ));
        }
        Ok(())
    }

    pub(super) fn computed_fingerprint(&self) -> String {
        let mut hash = Sha256Hasher::new();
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
        hash.finalize_hex()
    }

    /// Heap capacities only; the enclosing enum charges inline storage once.
    pub(super) fn heap_bytes(&self) -> usize {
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
    pub(super) schema_version: String,
    pub(super) source_name: String,
    pub(super) run_cutoff_micros: u64,
    pub(super) profiles: [SecurityCodeHistoryIssuerSnapshot; 2],
    pub(super) content_fingerprint: String,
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
    type Error = String;

    fn try_from(wire: SecurityCodeHistoryContextWire) -> Result<Self, Self::Error> {
        let result = match wire.schema_version.as_str() {
            SCHEMA => {
                if wire.profiles.is_some() {
                    return Err(invalid_wire("legacy wire contains pair members"));
                }
                Self::Legacy(Box::new(SecurityCodeHistoryIssuerSnapshot {
                    schema_version: wire.schema_version,
                    source_name: wire.source_name,
                    run_cutoff_micros: wire.run_cutoff_micros,
                    content_fingerprint: wire.content_fingerprint,
                    rule_version: wire
                        .rule_version
                        .ok_or_else(|| invalid_wire("missing rule_version"))?,
                    canonical_symbol: wire
                        .canonical_symbol
                        .ok_or_else(|| invalid_wire("missing canonical_symbol"))?,
                    previous_symbol: wire
                        .previous_symbol
                        .ok_or_else(|| invalid_wire("missing previous_symbol"))?,
                    effective_date: wire
                        .effective_date
                        .ok_or_else(|| invalid_wire("missing effective_date"))?,
                    listing_date: wire
                        .listing_date
                        .ok_or_else(|| invalid_wire("missing listing_date"))?,
                    authority_url: wire
                        .authority_url
                        .ok_or_else(|| invalid_wire("missing authority_url"))?,
                    authority_sha256: wire
                        .authority_sha256
                        .ok_or_else(|| invalid_wire("missing authority_sha256"))?,
                    authority_observed_at_micros: wire
                        .authority_observed_at_micros
                        .ok_or_else(|| invalid_wire("missing authority_observed_at_micros"))?,
                    manifest_sha256: wire
                        .manifest_sha256
                        .ok_or_else(|| invalid_wire("missing manifest_sha256"))?,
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
                    return Err(invalid_wire("pair wire contains legacy-only fields"));
                }
                Self::Pair(Box::new(SecurityCodeHistoryPairSnapshot {
                    schema_version: wire.schema_version,
                    source_name: wire.source_name,
                    run_cutoff_micros: wire.run_cutoff_micros,
                    profiles: wire
                        .profiles
                        .ok_or_else(|| invalid_wire("missing pair profiles"))?,
                    content_fingerprint: wire.content_fingerprint,
                }))
            }
            _ => return Err(invalid_wire("unsupported context schema")),
        };
        result.validate_wire()?;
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
    type Error = String;

    fn try_from(wire: SecurityCodeHistoryPairWire) -> Result<Self, Self::Error> {
        let result = Self {
            schema_version: wire.schema_version,
            source_name: wire.source_name,
            run_cutoff_micros: wire.run_cutoff_micros,
            profiles: wire.profiles,
            content_fingerprint: wire.content_fingerprint,
        };
        result.validate_wire()?;
        Ok(result)
    }
}

impl SecurityCodeHistoryPairSnapshot {
    pub(super) fn validate_wire(&self) -> Result<(), String> {
        if self.schema_version != PAIR_SCHEMA
            || self.source_name != SOURCE_NAME
            || self.profiles[0].canonical_symbol != SECOND_CANONICAL
            || self.profiles[1].canonical_symbol != CANONICAL
        {
            return Err(invalid_wire("pair schema/source/member order differs"));
        }
        for profile in &self.profiles {
            profile.validate_wire()?;
            if profile.source_name != self.source_name
                || profile.run_cutoff_micros != self.run_cutoff_micros
            {
                return Err(invalid_wire("pair source/cutoff differs from issuer"));
            }
        }
        if self.content_fingerprint != self.computed_fingerprint() {
            return Err(invalid_wire("pair fingerprint differs"));
        }
        Ok(())
    }

    pub(super) fn computed_fingerprint(&self) -> String {
        let mut hash = Sha256Hasher::new();
        hash_text(&mut hash, "security-code-history-context.v2");
        hash_text(&mut hash, &self.schema_version);
        hash_text(&mut hash, &self.source_name);
        hash.update(self.run_cutoff_micros.to_le_bytes());
        for profile in &self.profiles {
            hash_text(&mut hash, &profile.content_fingerprint);
        }
        hash.finalize_hex()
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
    pub(super) fn validate_wire(&self) -> Result<(), String> {
        match self {
            Self::Legacy(profile) => {
                profile.validate_wire()?;
                if profile.canonical_symbol != CANONICAL {
                    return Err(invalid_wire(
                        "second issuer cannot be a standalone legacy context",
                    ));
                }
                Ok(())
            }
            Self::Pair(pair) => pair.validate_wire(),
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
