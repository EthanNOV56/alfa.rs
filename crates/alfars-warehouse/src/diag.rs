//! Immutable Phase Two family statistics (CR-074 W2).
//!
//! This module is deliberately measurement-only.  It consumes owner-valid
//! Phase One evidence and produces stable family, attempt, multiple-testing,
//! power, OOS, and similarity records.  It does not mutate Expr, Audit, Lab,
//! or Persistence and cannot admit a factor.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use std::sync::Arc;

use serde::ser::SerializeSeq;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::storage::{
    FactorValueContentId, FactorValueId, PerformanceSnapshotId, PreparedArtifact,
    WarehouseArtifactId,
};
use alfars_core::temporal::{DateRange, TradingDate};
use alfars_data::InstrumentId;
use alfars_expr::{
    FactorCandidate, FactorCandidateId, FactorDefinitionId, FactorEvaluationId, FactorReleaseId,
    FactorReleaseInput, FactorResearchScopeId,
};

use alfars_diag::{
    ChronologicalValidation, DatedRankIc, DatedRankIcState, DiagError, EvidenceState,
    FactorLabelEvidence, InferenceDeclaration, InferenceEvidence, LabelCaliber,
    StrictFactorTestBinding, StrictFactorTestReport, hac_inference,
};

const FORMAT_VERSION: u16 = 1;
const MIN_SIMILARITY_PAIRS: usize = 20;
const MIN_VARIANCE: f64 = 1e-24;
#[path = "diag_streamed.rs"]
mod streamed;
pub use streamed::*;

#[derive(Default)]
struct CountingWriter {
    len: u64,
}

impl Write for CountingWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.len = self
            .len
            .checked_add(u64::try_from(bytes.len()).map_err(std::io::Error::other)?)
            .ok_or_else(|| std::io::Error::other("serialized length overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct DigestWriter<'a>(&'a mut Sha256);

impl Write for DigestWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct LiveBytes {
    inline: u64,
    heap: u64,
}

impl LiveBytes {
    fn total(self) -> Result<u64, DiagError> {
        self.inline
            .checked_add(self.heap)
            .ok_or(DiagError::ResourceLimit)
    }

    fn add_inline(&mut self, value: Self) -> Result<(), LiveBytesError> {
        self.inline = self
            .inline
            .checked_add(value.inline)
            .ok_or(LiveBytesError)?;
        self.heap = self.heap.checked_add(value.heap).ok_or(LiveBytesError)?;
        Ok(())
    }

    fn add_heap(&mut self, value: Self) -> Result<(), LiveBytesError> {
        self.heap = self
            .heap
            .checked_add(value.inline)
            .and_then(|total| total.checked_add(value.heap))
            .ok_or(LiveBytesError)?;
        Ok(())
    }
}

#[derive(Debug)]
struct LiveBytesError;

impl fmt::Display for LiveBytesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("W2 live-byte accounting overflow")
    }
}

impl std::error::Error for LiveBytesError {}

impl serde::ser::Error for LiveBytesError {
    fn custom<T: fmt::Display>(_message: T) -> Self {
        Self
    }
}

#[derive(Debug, Clone, Copy)]
enum LiveCompoundMode {
    Inline,
    Sequence,
    Map,
}

struct LiveBytesSerializer;

struct LiveBytesCompound {
    value: LiveBytes,
    mode: LiveCompoundMode,
    pending_map_key: Option<LiveBytes>,
}

impl LiveBytesCompound {
    fn add<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), LiveBytesError> {
        let bytes = value.serialize(LiveBytesSerializer)?;
        match self.mode {
            LiveCompoundMode::Inline => self.value.add_inline(bytes),
            LiveCompoundMode::Sequence => self.value.add_heap(bytes),
            LiveCompoundMode::Map => Err(LiveBytesError),
        }
    }
}

impl serde::Serializer for LiveBytesSerializer {
    type Ok = LiveBytes;
    type Error = LiveBytesError;
    type SerializeSeq = LiveBytesCompound;
    type SerializeTuple = LiveBytesCompound;
    type SerializeTupleStruct = LiveBytesCompound;
    type SerializeTupleVariant = LiveBytesCompound;
    type SerializeMap = LiveBytesCompound;
    type SerializeStruct = LiveBytesCompound;
    type SerializeStructVariant = LiveBytesCompound;

    fn serialize_bool(self, _value: bool) -> Result<Self::Ok, Self::Error> {
        Ok(LiveBytes {
            inline: u64::try_from(std::mem::size_of::<bool>()).map_err(|_| LiveBytesError)?,
            heap: 0,
        })
    }
    fn serialize_i8(self, _value: i8) -> Result<Self::Ok, Self::Error> {
        primitive_live::<i8>()
    }
    fn serialize_i16(self, _value: i16) -> Result<Self::Ok, Self::Error> {
        primitive_live::<i16>()
    }
    fn serialize_i32(self, _value: i32) -> Result<Self::Ok, Self::Error> {
        primitive_live::<i32>()
    }
    fn serialize_i64(self, _value: i64) -> Result<Self::Ok, Self::Error> {
        primitive_live::<i64>()
    }
    fn serialize_i128(self, _value: i128) -> Result<Self::Ok, Self::Error> {
        primitive_live::<i128>()
    }
    fn serialize_u8(self, _value: u8) -> Result<Self::Ok, Self::Error> {
        primitive_live::<u8>()
    }
    fn serialize_u16(self, _value: u16) -> Result<Self::Ok, Self::Error> {
        primitive_live::<u16>()
    }
    fn serialize_u32(self, _value: u32) -> Result<Self::Ok, Self::Error> {
        primitive_live::<u32>()
    }
    fn serialize_u64(self, _value: u64) -> Result<Self::Ok, Self::Error> {
        primitive_live::<u64>()
    }
    fn serialize_u128(self, _value: u128) -> Result<Self::Ok, Self::Error> {
        primitive_live::<u128>()
    }
    fn serialize_f32(self, value: f32) -> Result<Self::Ok, Self::Error> {
        if value.is_finite() {
            primitive_live::<f32>()
        } else {
            Err(LiveBytesError)
        }
    }
    fn serialize_f64(self, value: f64) -> Result<Self::Ok, Self::Error> {
        if value.is_finite() {
            primitive_live::<f64>()
        } else {
            Err(LiveBytesError)
        }
    }
    fn serialize_char(self, _value: char) -> Result<Self::Ok, Self::Error> {
        primitive_live::<char>()
    }
    fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
        Ok(LiveBytes {
            inline: u64::try_from(std::mem::size_of::<String>()).map_err(|_| LiveBytesError)?,
            heap: u64::try_from(value.len()).map_err(|_| LiveBytesError)?,
        })
    }
    fn serialize_bytes(self, value: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(LiveBytes {
            inline: u64::try_from(std::mem::size_of::<Vec<u8>>()).map_err(|_| LiveBytesError)?,
            heap: u64::try_from(value.len()).map_err(|_| LiveBytesError)?,
        })
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        primitive_live::<u8>()
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        let mut bytes = primitive_live::<u8>()?;
        bytes.add_inline(value.serialize(self)?)?;
        Ok(bytes)
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(LiveBytes::default())
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(LiveBytes::default())
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _index: u32,
        _variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        primitive_live::<u32>()
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _index: u32,
        _variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        let mut bytes = primitive_live::<u32>()?;
        bytes.add_inline(value.serialize(self)?)?;
        Ok(bytes)
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        live_compound(LiveCompoundMode::Sequence, std::mem::size_of::<Vec<()>>())
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        live_compound(LiveCompoundMode::Inline, 0)
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        live_compound(LiveCompoundMode::Inline, 0)
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        live_compound(LiveCompoundMode::Inline, std::mem::size_of::<u32>())
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        live_compound(
            LiveCompoundMode::Map,
            std::mem::size_of::<BTreeMap<(), ()>>(),
        )
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        live_compound(LiveCompoundMode::Inline, 0)
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        live_compound(LiveCompoundMode::Inline, std::mem::size_of::<u32>())
    }
}

fn primitive_live<T>() -> Result<LiveBytes, LiveBytesError> {
    Ok(LiveBytes {
        inline: u64::try_from(std::mem::size_of::<T>()).map_err(|_| LiveBytesError)?,
        heap: 0,
    })
}

fn live_compound(
    mode: LiveCompoundMode,
    inline: usize,
) -> Result<LiveBytesCompound, LiveBytesError> {
    Ok(LiveBytesCompound {
        value: LiveBytes {
            inline: u64::try_from(inline).map_err(|_| LiveBytesError)?,
            heap: 0,
        },
        mode,
        pending_map_key: None,
    })
}

macro_rules! live_sequence_impl {
    ($trait_name:ident, $method:ident) => {
        impl serde::ser::$trait_name for LiveBytesCompound {
            type Ok = LiveBytes;
            type Error = LiveBytesError;
            fn $method<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
                self.add(value)
            }
            fn end(self) -> Result<Self::Ok, Self::Error> {
                Ok(self.value)
            }
        }
    };
}

live_sequence_impl!(SerializeSeq, serialize_element);
live_sequence_impl!(SerializeTuple, serialize_element);
live_sequence_impl!(SerializeTupleStruct, serialize_field);
live_sequence_impl!(SerializeTupleVariant, serialize_field);

impl serde::ser::SerializeMap for LiveBytesCompound {
    type Ok = LiveBytes;
    type Error = LiveBytesError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        if self.pending_map_key.is_some() {
            return Err(LiveBytesError);
        }
        self.pending_map_key = Some(key.serialize(LiveBytesSerializer)?);
        Ok(())
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self.pending_map_key.take().ok_or(LiveBytesError)?;
        self.value.add_heap(key)?;
        self.value.add_heap(value.serialize(LiveBytesSerializer)?)?;
        self.value.heap = self
            .value
            .heap
            .checked_add(
                u64::try_from(3 * std::mem::size_of::<usize>()).map_err(|_| LiveBytesError)?,
            )
            .ok_or(LiveBytesError)?;
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        if self.pending_map_key.is_some() {
            Err(LiveBytesError)
        } else {
            Ok(self.value)
        }
    }
}

impl serde::ser::SerializeStruct for LiveBytesCompound {
    type Ok = LiveBytes;
    type Error = LiveBytesError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        _key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.add(value)
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.value)
    }
}

impl serde::ser::SerializeStructVariant for LiveBytesCompound {
    type Ok = LiveBytes;
    type Error = LiveBytesError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        _key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.add(value)
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.value)
    }
}

fn live_bytes<T: Serialize + ?Sized>(value: &T) -> Result<u64, DiagError> {
    value
        .serialize(LiveBytesSerializer)
        .map_err(|_| DiagError::ResourceLimit)?
        .total()
}

fn canonical_wire<T: Serialize>(value: &T) -> Result<Vec<u8>, DiagError> {
    let (_, _, encoder_peak) = alfars_core::owner_wire::canonical_owner_wire_allocation(value)?;
    alfars_core::owner_wire::canonical_owner_wire_bounded(value, encoder_peak)
}

fn decode_canonical_wire<T: serde::de::DeserializeOwned + Serialize>(
    bytes: &[u8],
) -> Result<T, DiagError> {
    alfars_core::owner_wire::decode_canonical_owner_wire(bytes)
}

fn complete_payload_fingerprint<T: Serialize>(
    domain: &[u8],
    value_without_fingerprint: &T,
) -> Result<String, DiagError> {
    let payload = canonical_wire(value_without_fingerprint)?;
    domain_payload_fingerprint(domain, &payload)
}

fn domain_payload_fingerprint(domain: &[u8], payload: &[u8]) -> Result<String, DiagError> {
    let payload_len = u64::try_from(payload.len()).map_err(|_| DiagError::ResourceLimit)?;
    let mut digest = Sha256::new();
    digest.update(domain);
    digest.update(payload_len.to_be_bytes());
    digest.update(payload);
    Ok(format!("{:x}", digest.finalize()))
}

pub use alfars_core::contracts::diag_ids::{
    CohortAttemptLinkId, CohortId, FamilyAliasId, FamilyPolicyId, HypothesisAttemptId,
    HypothesisFamilyId, MultipleTestingSnapshotId, OutOfSampleLedgerEntryId, SimilaritySnapshotId,
    W2StatisticalRunId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FalseDiscoveryRateMethod {
    BenjaminiHochberg,
    BenjaminiYekutieli,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FactorEffectCaliber {
    PositiveMeanHoldoutRankIc,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorFamily {
    pub format_version: u16,
    pub id: HypothesisFamilyId,
    pub research_namespace: String,
    pub research_scope_id: FactorResearchScopeId,
    pub label_caliber: LabelCaliber,
    pub effect_caliber: FactorEffectCaliber,
    pub deterministic_fingerprint: String,
}

impl FactorFamily {
    pub fn derive(
        research_namespace: impl Into<String>,
        research_scope_id: FactorResearchScopeId,
        label_caliber: LabelCaliber,
        effect_caliber: FactorEffectCaliber,
    ) -> Result<Self, DiagError> {
        let research_namespace = canonical_text(research_namespace.into())?;
        if label_caliber != LabelCaliber::SameDateCloseOverExRightPrevClose
            || effect_caliber != FactorEffectCaliber::PositiveMeanHoldoutRankIc
        {
            return Err(DiagError::InvalidInput);
        }
        let mut out = CanonicalDigest::domain(b"alfars.hypothesis-family\0");
        out.string(&research_namespace)?;
        out.string(research_scope_id.as_str())?;
        out.u16(label_caliber_tag(label_caliber));
        out.u16(effect_caliber_tag(effect_caliber));
        let id = HypothesisFamilyId::parse(out.finish())?;
        let mut value = Self {
            format_version: FORMAT_VERSION,
            id,
            research_namespace,
            research_scope_id,
            label_caliber,
            effect_caliber,
            deterministic_fingerprint: String::new(),
        };
        value.deterministic_fingerprint =
            complete_payload_fingerprint(b"alfars.factor-family-payload\0", &value)?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        validate_canonical_text(&self.research_namespace)?;
        let mut identity = CanonicalDigest::domain(b"alfars.hypothesis-family\0");
        identity.string(&self.research_namespace)?;
        identity.string(self.research_scope_id.as_str())?;
        identity.u16(label_caliber_tag(self.label_caliber));
        identity.u16(effect_caliber_tag(self.effect_caliber));
        #[derive(Serialize)]
        struct UnsignedFamily<'a> {
            format_version: u16,
            id: &'a HypothesisFamilyId,
            research_namespace: &'a str,
            research_scope_id: &'a FactorResearchScopeId,
            label_caliber: LabelCaliber,
            effect_caliber: FactorEffectCaliber,
            deterministic_fingerprint: &'static str,
        }
        if self.format_version != FORMAT_VERSION
            || self.label_caliber != LabelCaliber::SameDateCloseOverExRightPrevClose
            || self.effect_caliber != FactorEffectCaliber::PositiveMeanHoldoutRankIc
            || self.id != HypothesisFamilyId::parse(identity.finish())?
            || self.deterministic_fingerprint
                != complete_payload_fingerprint(
                    b"alfars.factor-family-payload\0",
                    &UnsignedFamily {
                        format_version: self.format_version,
                        id: &self.id,
                        research_namespace: &self.research_namespace,
                        research_scope_id: &self.research_scope_id,
                        label_caliber: self.label_caliber,
                        effect_caliber: self.effect_caliber,
                        deterministic_fingerprint: "",
                    },
                )?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorFamilyAlias {
    pub format_version: u16,
    pub id: FamilyAliasId,
    pub family_id: HypothesisFamilyId,
    pub name: String,
    pub description: String,
    pub actor: String,
    pub at_micros: u64,
    pub deterministic_fingerprint: String,
}

impl FactorFamilyAlias {
    pub fn derive(
        family_id: HypothesisFamilyId,
        name: impl Into<String>,
        description: impl Into<String>,
        actor: impl Into<String>,
        at_micros: u64,
    ) -> Result<Self, DiagError> {
        let name = canonical_text(name.into())?;
        let description = canonical_text(description.into())?;
        let actor = canonical_text(actor.into())?;
        if at_micros == 0 {
            return Err(DiagError::InvalidInput);
        }
        let mut identity = CanonicalDigest::domain(b"alfars.family-alias\0");
        identity.string(family_id.as_str())?;
        identity.string(&name)?;
        identity.string(&description)?;
        identity.string(&actor)?;
        identity.u64(at_micros);
        let id = FamilyAliasId::parse(identity.finish())?;
        let mut value = Self {
            format_version: FORMAT_VERSION,
            id,
            family_id,
            name,
            description,
            actor,
            at_micros,
            deterministic_fingerprint: String::new(),
        };
        value.deterministic_fingerprint =
            complete_payload_fingerprint(b"alfars.factor-family-alias-payload\0", &value)?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        validate_canonical_text(&self.name)?;
        validate_canonical_text(&self.description)?;
        validate_canonical_text(&self.actor)?;
        let mut identity = CanonicalDigest::domain(b"alfars.family-alias\0");
        identity.string(self.family_id.as_str())?;
        identity.string(&self.name)?;
        identity.string(&self.description)?;
        identity.string(&self.actor)?;
        identity.u64(self.at_micros);
        #[derive(Serialize)]
        struct UnsignedAlias<'a> {
            format_version: u16,
            id: &'a FamilyAliasId,
            family_id: &'a HypothesisFamilyId,
            name: &'a str,
            description: &'a str,
            actor: &'a str,
            at_micros: u64,
            deterministic_fingerprint: &'static str,
        }
        if self.format_version != FORMAT_VERSION
            || self.at_micros == 0
            || self.id != FamilyAliasId::parse(identity.finish())?
            || self.deterministic_fingerprint
                != complete_payload_fingerprint(
                    b"alfars.factor-family-alias-payload\0",
                    &UnsignedAlias {
                        format_version: self.format_version,
                        id: &self.id,
                        family_id: &self.family_id,
                        name: &self.name,
                        description: &self.description,
                        actor: &self.actor,
                        at_micros: self.at_micros,
                        deterministic_fingerprint: "",
                    },
                )?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorFamilyPolicy {
    pub format_version: u16,
    pub id: FamilyPolicyId,
    pub family_id: HypothesisFamilyId,
    pub method: FalseDiscoveryRateMethod,
    pub alpha: f64,
    pub minimum_effect: f64,
    pub desired_power: f64,
    pub revision: u64,
    pub supersedes: Option<FamilyPolicyId>,
    pub deterministic_fingerprint: String,
}

impl FactorFamilyPolicy {
    pub fn initial(
        family_id: HypothesisFamilyId,
        method: FalseDiscoveryRateMethod,
        alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
    ) -> Result<Self, DiagError> {
        Self::derive(
            family_id,
            method,
            alpha,
            minimum_effect,
            desired_power,
            1,
            None,
        )
    }

    pub fn revise(
        prior: &Self,
        method: FalseDiscoveryRateMethod,
        alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        family_has_attempts: bool,
    ) -> Result<Self, DiagError> {
        prior.validate_shape()?;
        let revision = prior
            .revision
            .checked_add(1)
            .ok_or(DiagError::InvalidInput)?;
        let next = Self::derive(
            prior.family_id.clone(),
            method,
            alpha,
            minimum_effect,
            desired_power,
            revision,
            Some(prior.id.clone()),
        )?;
        let changed = method != prior.method
            || alpha.to_bits() != prior.alpha.to_bits()
            || minimum_effect.to_bits() != prior.minimum_effect.to_bits()
            || desired_power.to_bits() != prior.desired_power.to_bits();
        if !changed
            || (family_has_attempts
                && (alpha > prior.alpha
                    || minimum_effect < prior.minimum_effect
                    || desired_power < prior.desired_power
                    || (prior.method == FalseDiscoveryRateMethod::BenjaminiYekutieli
                        && method == FalseDiscoveryRateMethod::BenjaminiHochberg)))
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(next)
    }

    fn derive(
        family_id: HypothesisFamilyId,
        method: FalseDiscoveryRateMethod,
        alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        revision: u64,
        supersedes: Option<FamilyPolicyId>,
    ) -> Result<Self, DiagError> {
        if revision == 0
            || !(alpha.is_finite() && 0.0 < alpha && alpha < 1.0)
            || !(minimum_effect.is_finite() && minimum_effect > 0.0)
            || !(desired_power.is_finite() && 0.5 < desired_power && desired_power < 1.0)
            || ((revision == 1) != supersedes.is_none())
        {
            return Err(DiagError::InvalidInput);
        }
        let mut out = CanonicalDigest::domain(b"alfars.family-policy\0");
        out.string(family_id.as_str())?;
        out.u16(fdr_method_tag(method));
        out.f64(alpha)?;
        out.f64(minimum_effect)?;
        out.f64(desired_power)?;
        out.u64(revision);
        out.option_string(supersedes.as_ref().map(FamilyPolicyId::as_str))?;
        let id = FamilyPolicyId::parse(out.finish())?;
        let mut value = Self {
            format_version: FORMAT_VERSION,
            id,
            family_id,
            method,
            alpha,
            minimum_effect,
            desired_power,
            revision,
            supersedes,
            deterministic_fingerprint: String::new(),
        };
        value.deterministic_fingerprint =
            complete_payload_fingerprint(b"alfars.factor-family-policy-payload\0", &value)?;
        Ok(value)
    }

    fn validate_shape(&self) -> Result<(), DiagError> {
        let mut identity = CanonicalDigest::domain(b"alfars.family-policy\0");
        identity.string(self.family_id.as_str())?;
        identity.u16(fdr_method_tag(self.method));
        identity.f64(self.alpha)?;
        identity.f64(self.minimum_effect)?;
        identity.f64(self.desired_power)?;
        identity.u64(self.revision);
        identity.option_string(self.supersedes.as_ref().map(FamilyPolicyId::as_str))?;
        #[derive(Serialize)]
        struct UnsignedPolicy<'a> {
            format_version: u16,
            id: &'a FamilyPolicyId,
            family_id: &'a HypothesisFamilyId,
            method: FalseDiscoveryRateMethod,
            alpha: f64,
            minimum_effect: f64,
            desired_power: f64,
            revision: u64,
            supersedes: &'a Option<FamilyPolicyId>,
            deterministic_fingerprint: &'static str,
        }
        if self.format_version != FORMAT_VERSION
            || self.revision == 0
            || !(self.alpha.is_finite() && 0.0 < self.alpha && self.alpha < 1.0)
            || !(self.minimum_effect.is_finite() && self.minimum_effect > 0.0)
            || !(self.desired_power.is_finite()
                && 0.5 < self.desired_power
                && self.desired_power < 1.0)
            || ((self.revision == 1) != self.supersedes.is_none())
            || self.id != FamilyPolicyId::parse(identity.finish())?
            || self.deterministic_fingerprint
                != complete_payload_fingerprint(
                    b"alfars.factor-family-policy-payload\0",
                    &UnsignedPolicy {
                        format_version: self.format_version,
                        id: &self.id,
                        family_id: &self.family_id,
                        method: self.method,
                        alpha: self.alpha,
                        minimum_effect: self.minimum_effect,
                        desired_power: self.desired_power,
                        revision: self.revision,
                        supersedes: &self.supersedes,
                        deterministic_fingerprint: "",
                    },
                )?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }

    pub fn validate_initial(&self) -> Result<(), DiagError> {
        self.validate_shape()?;
        if self.revision != 1 || self.supersedes.is_some() {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }

    pub fn validate_revision(
        &self,
        prior: &Self,
        family_has_attempts: bool,
    ) -> Result<(), DiagError> {
        prior.validate_shape()?;
        self.validate_shape()?;
        let expected_revision = prior
            .revision
            .checked_add(1)
            .ok_or(DiagError::InvalidInput)?;
        let changed = self.method != prior.method
            || self.alpha.to_bits() != prior.alpha.to_bits()
            || self.minimum_effect.to_bits() != prior.minimum_effect.to_bits()
            || self.desired_power.to_bits() != prior.desired_power.to_bits();
        if self.family_id != prior.family_id
            || self.revision != expected_revision
            || self.supersedes.as_ref() != Some(&prior.id)
            || !changed
            || (family_has_attempts
                && (self.alpha > prior.alpha
                    || self.minimum_effect < prior.minimum_effect
                    || self.desired_power < prior.desired_power
                    || (prior.method == FalseDiscoveryRateMethod::BenjaminiYekutieli
                        && self.method == FalseDiscoveryRateMethod::BenjaminiHochberg)))
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationDateImage {
    pub calendar_fingerprint: String,
    pub ordered_dates: Vec<TradingDate>,
    pub deterministic_fingerprint: String,
}

impl ObservationDateImage {
    pub fn derive(
        calendar_fingerprint: impl Into<String>,
        ordered_dates: Vec<TradingDate>,
    ) -> Result<Self, DiagError> {
        let calendar_fingerprint = calendar_fingerprint.into();
        validate_sha256(&calendar_fingerprint)?;
        if ordered_dates.is_empty() || ordered_dates.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(DiagError::InvalidInput);
        }
        let mut out = CanonicalDigest::domain(b"alfars.observation-date-image\0");
        out.string(&calendar_fingerprint)?;
        out.len(ordered_dates.len())?;
        for date in &ordered_dates {
            out.u64(date.days());
        }
        Ok(Self {
            calendar_fingerprint,
            ordered_dates,
            deterministic_fingerprint: out.finish(),
        })
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        validate_sha256(&self.calendar_fingerprint)?;
        if self.ordered_dates.is_empty()
            || self.ordered_dates.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(DiagError::InvalidInput);
        }
        let mut out = CanonicalDigest::domain(b"alfars.observation-date-image\0");
        out.string(&self.calendar_fingerprint)?;
        out.len(self.ordered_dates.len())?;
        for date in &self.ordered_dates {
            out.u64(date.days());
        }
        if self.deterministic_fingerprint != out.finish() {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HoldoutInference {
    pub semantic_rank_ic_source_fingerprint: String,
    pub factor_date_image: ObservationDateImage,
    pub label_observation_image: ObservationDateImage,
    pub inference: InferenceEvidence,
    pub deterministic_fingerprint: String,
}

impl HoldoutInference {
    fn derive(
        semantic_rank_ic_source_fingerprint: impl Into<String>,
        factor_date_image: ObservationDateImage,
        label_observation_image: ObservationDateImage,
        inference: InferenceEvidence,
    ) -> Result<Self, DiagError> {
        let semantic_rank_ic_source_fingerprint = semantic_rank_ic_source_fingerprint.into();
        validate_sha256(&semantic_rank_ic_source_fingerprint)?;
        factor_date_image.validate()?;
        label_observation_image.validate()?;
        validate_inference(&inference)?;
        let deterministic_fingerprint = holdout_fingerprint(
            &semantic_rank_ic_source_fingerprint,
            &factor_date_image,
            &label_observation_image,
            &inference,
        )?;
        Ok(Self {
            semantic_rank_ic_source_fingerprint,
            factor_date_image,
            label_observation_image,
            inference,
            deterministic_fingerprint,
        })
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        validate_sha256(&self.semantic_rank_ic_source_fingerprint)?;
        self.factor_date_image.validate()?;
        self.label_observation_image.validate()?;
        validate_inference(&self.inference)?;
        if self.deterministic_fingerprint
            != holdout_fingerprint(
                &self.semantic_rank_ic_source_fingerprint,
                &self.factor_date_image,
                &self.label_observation_image,
                &self.inference,
            )?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HypothesisAttempt {
    pub format_version: u16,
    pub id: HypothesisAttemptId,
    pub family_id: HypothesisFamilyId,
    pub value_content_id: FactorValueContentId,
    pub label_source_fingerprint: String,
    pub test_declaration_fingerprint: String,
    pub factor_date_image: ObservationDateImage,
    pub label_observation_image: ObservationDateImage,
    pub inference_declaration: InferenceDeclaration,
    pub holdout_inference: HoldoutInference,
    pub deterministic_fingerprint: String,
}

impl HypothesisAttempt {
    pub fn derive(
        family_id: HypothesisFamilyId,
        value_content_id: FactorValueContentId,
        label_source_fingerprint: impl Into<String>,
        test_declaration_fingerprint: impl Into<String>,
        holdout_inference: HoldoutInference,
    ) -> Result<Self, DiagError> {
        let label_source_fingerprint = label_source_fingerprint.into();
        let test_declaration_fingerprint = test_declaration_fingerprint.into();
        validate_sha256(&label_source_fingerprint)?;
        validate_sha256(&test_declaration_fingerprint)?;
        holdout_inference.validate()?;
        let factor_date_image = holdout_inference.factor_date_image.clone();
        let label_observation_image = holdout_inference.label_observation_image.clone();
        let inference_declaration = holdout_inference.inference.declaration.clone();
        let mut out = CanonicalDigest::domain(b"alfars.hypothesis-attempt\0");
        out.string(family_id.as_str())?;
        out.string(value_content_id.as_str())?;
        out.string(&label_source_fingerprint)?;
        out.string(&test_declaration_fingerprint)?;
        encode_image(&factor_date_image, &mut out)?;
        encode_image(&label_observation_image, &mut out)?;
        encode_inference_declaration(&inference_declaration, &mut out)?;
        let id = HypothesisAttemptId::parse(out.finish())?;
        let mut value = Self {
            format_version: FORMAT_VERSION,
            id,
            family_id,
            value_content_id,
            label_source_fingerprint,
            test_declaration_fingerprint,
            factor_date_image,
            label_observation_image,
            inference_declaration,
            holdout_inference,
            deterministic_fingerprint: String::new(),
        };
        value.deterministic_fingerprint =
            complete_payload_fingerprint(b"alfars.hypothesis-attempt-payload\0", &value)?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        validate_sha256(&self.label_source_fingerprint)?;
        validate_sha256(&self.test_declaration_fingerprint)?;
        self.holdout_inference.validate()?;
        if self.format_version != FORMAT_VERSION
            || self.inference_declaration != self.holdout_inference.inference.declaration
            || self.factor_date_image != self.holdout_inference.factor_date_image
            || self.label_observation_image != self.holdout_inference.label_observation_image
        {
            return Err(DiagError::InvalidInput);
        }
        let mut identity = CanonicalDigest::domain(b"alfars.hypothesis-attempt\0");
        identity.string(self.family_id.as_str())?;
        identity.string(self.value_content_id.as_str())?;
        identity.string(&self.label_source_fingerprint)?;
        identity.string(&self.test_declaration_fingerprint)?;
        encode_image(&self.factor_date_image, &mut identity)?;
        encode_image(&self.label_observation_image, &mut identity)?;
        encode_inference_declaration(&self.inference_declaration, &mut identity)?;
        if self.id != HypothesisAttemptId::parse(identity.finish())? {
            return Err(DiagError::InvalidInput);
        }
        #[derive(Serialize)]
        struct UnsignedAttempt<'a> {
            format_version: u16,
            id: &'a HypothesisAttemptId,
            family_id: &'a HypothesisFamilyId,
            value_content_id: &'a FactorValueContentId,
            label_source_fingerprint: &'a str,
            test_declaration_fingerprint: &'a str,
            factor_date_image: &'a ObservationDateImage,
            label_observation_image: &'a ObservationDateImage,
            inference_declaration: &'a InferenceDeclaration,
            holdout_inference: &'a HoldoutInference,
            deterministic_fingerprint: &'static str,
        }
        if self.deterministic_fingerprint
            != complete_payload_fingerprint(
                b"alfars.hypothesis-attempt-payload\0",
                &UnsignedAttempt {
                    format_version: self.format_version,
                    id: &self.id,
                    family_id: &self.family_id,
                    value_content_id: &self.value_content_id,
                    label_source_fingerprint: &self.label_source_fingerprint,
                    test_declaration_fingerprint: &self.test_declaration_fingerprint,
                    factor_date_image: &self.factor_date_image,
                    label_observation_image: &self.label_observation_image,
                    inference_declaration: &self.inference_declaration,
                    holdout_inference: &self.holdout_inference,
                    deterministic_fingerprint: "",
                },
            )?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ExactDuplicateBasis {
    EvaluationSemantics,
    ValueContentOnIdenticalPanel,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum W2AliasRepresentative {
    Prior {
        representative_link_id: CohortAttemptLinkId,
        representative_attempt_id: HypothesisAttemptId,
        representative_oos_entry_id: OutOfSampleLedgerEntryId,
    },
    SameCohort {
        representative_candidate_ordinal: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2ExactAliasDeclaration {
    candidate_ordinal: u32,
    candidate_id: FactorCandidateId,
    release_id: FactorReleaseId,
    value_id: FactorValueId,
    performance_id: Option<PerformanceSnapshotId>,
    representative_candidate_id: FactorCandidateId,
    representative_release_id: FactorReleaseId,
    representative_value_id: FactorValueId,
    representative_performance_id: Option<PerformanceSnapshotId>,
    expected_attempt_id: HypothesisAttemptId,
    representative: W2AliasRepresentative,
    basis: ExactDuplicateBasis,
    deterministic_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    phase_one_incomplete_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    representative_incomplete_fingerprint: Option<String>,
}

#[derive(Debug, Clone)]
pub struct W2HoldoutCompletion {
    resource_plan_fingerprint: String,
    candidate_ordinal: u32,
    candidate_id: FactorCandidateId,
    release_id: FactorReleaseId,
    value_id: FactorValueId,
    performance_id: PerformanceSnapshotId,
    report_fingerprint: String,
    binding_fingerprint: String,
    test_declaration_fingerprint: String,
    value: SimilarityValuePanel,
    strict_binding: StrictFactorTestBinding,
    attempt: HypothesisAttempt,
    holdout_receipt_fingerprint: String,
}

pub struct HoldoutAttemptInput<'a> {
    pub candidate: FactorCandidate,
    pub value: SimilarityValuePanel,
    pub report: &'a StrictFactorTestReport,
    pub binding: StrictFactorTestBinding,
}

pub struct HoldoutAttemptOutput<C = W2HoldoutCompletion> {
    pub completion: C,
    pub resource_receipt: W2StageReceipt,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorCohort {
    pub format_version: u16,
    pub id: CohortId,
    pub family_id: HypothesisFamilyId,
    pub submitted_policy_id: FamilyPolicyId,
    pub ordered_candidate_ids: Vec<FactorCandidateId>,
    pub test_declaration_fingerprint: String,
    pub cutoff_fingerprint: String,
    pub generation: u64,
    pub sequence: u64,
    pub submitted_at_micros: u64,
    pub submission_id: String,
    pub submission_fingerprint: String,
    pub deterministic_fingerprint: String,
}

impl FactorCohort {
    #[allow(clippy::too_many_arguments)]
    pub fn freeze(
        family: &FactorFamily,
        policy: &FactorFamilyPolicy,
        ordered_candidate_ids: Vec<FactorCandidateId>,
        test_declaration_fingerprint: impl Into<String>,
        cutoff_fingerprint: impl Into<String>,
        generation: u64,
        sequence: u64,
        submitted_at_micros: u64,
        submission_id: impl Into<String>,
        submission_fingerprint: impl Into<String>,
    ) -> Result<Self, DiagError> {
        family.validate()?;
        policy.validate_shape()?;
        if policy.family_id != family.id
            || ordered_candidate_ids.is_empty()
            || ordered_candidate_ids
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
            || submitted_at_micros == 0
        {
            return Err(DiagError::InvalidInput);
        }
        let test_declaration_fingerprint = test_declaration_fingerprint.into();
        let cutoff_fingerprint = cutoff_fingerprint.into();
        let submission_fingerprint = submission_fingerprint.into();
        validate_sha256(&test_declaration_fingerprint)?;
        canonical_text(cutoff_fingerprint.clone())?;
        validate_sha256(&submission_fingerprint)?;
        let submission_id = canonical_text(submission_id.into())?;
        let id = cohort_id_preimage(
            &family.id,
            &policy.id,
            &ordered_candidate_ids,
            &test_declaration_fingerprint,
            &cutoff_fingerprint,
            generation,
            sequence,
            submitted_at_micros,
            &submission_id,
            &submission_fingerprint,
        )?;
        let mut value = Self {
            format_version: FORMAT_VERSION,
            id,
            family_id: family.id.clone(),
            submitted_policy_id: policy.id.clone(),
            ordered_candidate_ids,
            test_declaration_fingerprint,
            cutoff_fingerprint,
            generation,
            sequence,
            submitted_at_micros,
            submission_id,
            submission_fingerprint,
            deterministic_fingerprint: String::new(),
        };
        value.deterministic_fingerprint =
            complete_payload_fingerprint(b"alfars.factor-cohort-payload\0", &value)?;
        Ok(value)
    }

    pub fn validate(
        &self,
        family: &FactorFamily,
        policy: &FactorFamilyPolicy,
    ) -> Result<(), DiagError> {
        self.validate_shape()?;
        family.validate()?;
        policy.validate_shape()?;
        if self.family_id != family.id
            || self.submitted_policy_id != policy.id
            || policy.family_id != family.id
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), DiagError> {
        validate_sha256(&self.test_declaration_fingerprint)?;
        validate_canonical_text(&self.cutoff_fingerprint)?;
        validate_canonical_text(&self.submission_id)?;
        validate_sha256(&self.submission_fingerprint)?;
        let expected_id = cohort_id_preimage(
            &self.family_id,
            &self.submitted_policy_id,
            &self.ordered_candidate_ids,
            &self.test_declaration_fingerprint,
            &self.cutoff_fingerprint,
            self.generation,
            self.sequence,
            self.submitted_at_micros,
            &self.submission_id,
            &self.submission_fingerprint,
        )?;
        #[derive(Serialize)]
        struct UnsignedCohort<'a> {
            format_version: u16,
            id: &'a CohortId,
            family_id: &'a HypothesisFamilyId,
            submitted_policy_id: &'a FamilyPolicyId,
            ordered_candidate_ids: &'a [FactorCandidateId],
            test_declaration_fingerprint: &'a str,
            cutoff_fingerprint: &'a str,
            generation: u64,
            sequence: u64,
            submitted_at_micros: u64,
            submission_id: &'a str,
            submission_fingerprint: &'a str,
            deterministic_fingerprint: &'static str,
        }
        if self.format_version != FORMAT_VERSION
            || self.ordered_candidate_ids.is_empty()
            || self
                .ordered_candidate_ids
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
            || self.submitted_at_micros == 0
            || self.id != expected_id
            || self.deterministic_fingerprint
                != complete_payload_fingerprint(
                    b"alfars.factor-cohort-payload\0",
                    &UnsignedCohort {
                        format_version: self.format_version,
                        id: &self.id,
                        family_id: &self.family_id,
                        submitted_policy_id: &self.submitted_policy_id,
                        ordered_candidate_ids: &self.ordered_candidate_ids,
                        test_declaration_fingerprint: &self.test_declaration_fingerprint,
                        cutoff_fingerprint: &self.cutoff_fingerprint,
                        generation: self.generation,
                        sequence: self.sequence,
                        submitted_at_micros: self.submitted_at_micros,
                        submission_id: &self.submission_id,
                        submission_fingerprint: &self.submission_fingerprint,
                        deterministic_fingerprint: "",
                    },
                )?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CohortAttemptLink {
    pub format_version: u16,
    pub id: CohortAttemptLinkId,
    pub cohort_id: CohortId,
    pub candidate_id: FactorCandidateId,
    pub release_id: FactorReleaseId,
    pub value_id: FactorValueId,
    pub performance_id: Option<PerformanceSnapshotId>,
    pub attempt_id: HypothesisAttemptId,
    pub out_of_sample_entry_id: OutOfSampleLedgerEntryId,
    pub exact_alias_basis: Option<ExactDuplicateBasis>,
    pub deterministic_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_one_incomplete_fingerprint: Option<String>,
}

impl CohortAttemptLink {
    #[allow(clippy::too_many_arguments)]
    pub fn derive(
        cohort_id: CohortId,
        candidate_id: FactorCandidateId,
        release_id: FactorReleaseId,
        value_id: FactorValueId,
        performance_id: PerformanceSnapshotId,
        attempt_id: HypothesisAttemptId,
        out_of_sample_entry_id: OutOfSampleLedgerEntryId,
        exact_alias_basis: Option<ExactDuplicateBasis>,
    ) -> Result<Self, DiagError> {
        Self::derive_with_provenance(
            cohort_id,
            candidate_id,
            release_id,
            value_id,
            Some(performance_id),
            None,
            attempt_id,
            out_of_sample_entry_id,
            exact_alias_basis,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn derive_with_provenance(
        cohort_id: CohortId,
        candidate_id: FactorCandidateId,
        release_id: FactorReleaseId,
        value_id: FactorValueId,
        performance_id: Option<PerformanceSnapshotId>,
        phase_one_incomplete_fingerprint: Option<String>,
        attempt_id: HypothesisAttemptId,
        out_of_sample_entry_id: OutOfSampleLedgerEntryId,
        exact_alias_basis: Option<ExactDuplicateBasis>,
    ) -> Result<Self, DiagError> {
        let (version, performance_or_failure) =
            match (&performance_id, &phase_one_incomplete_fingerprint) {
                (Some(performance), None) => (FORMAT_VERSION, performance.as_str()),
                (None, Some(failure)) => {
                    validate_sha256(failure)?;
                    (2, failure.as_str())
                }
                _ => return Err(DiagError::InvalidInput),
            };
        let mut out = CanonicalDigest::domain(if version == FORMAT_VERSION {
            b"alfars.cohort-attempt-link\0"
        } else {
            b"alfars.cohort-attempt-link-incomplete-2\0"
        });
        for value in [
            cohort_id.as_str(),
            candidate_id.as_str(),
            release_id.as_str(),
            value_id.as_str(),
            performance_or_failure,
            attempt_id.as_str(),
            out_of_sample_entry_id.as_str(),
        ] {
            out.string(value)?;
        }
        out.option_u16(exact_alias_basis.map(exact_basis_tag));
        let mut value = Self {
            format_version: version,
            id: CohortAttemptLinkId::parse(out.finish())?,
            cohort_id,
            candidate_id,
            release_id,
            value_id,
            performance_id,
            attempt_id,
            out_of_sample_entry_id,
            exact_alias_basis,
            deterministic_fingerprint: String::new(),
            phase_one_incomplete_fingerprint,
        };
        value.deterministic_fingerprint =
            complete_payload_fingerprint(b"alfars.cohort-attempt-link-payload\0", &value)?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        let expected = Self::derive_with_provenance(
            self.cohort_id.clone(),
            self.candidate_id.clone(),
            self.release_id.clone(),
            self.value_id.clone(),
            self.performance_id.clone(),
            self.phase_one_incomplete_fingerprint.clone(),
            self.attempt_id.clone(),
            self.out_of_sample_entry_id.clone(),
            self.exact_alias_basis,
        )?;
        if expected != *self {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct CohortTestInput<C = W2HoldoutCompletion> {
    pub family: FactorFamily,
    pub policy: FactorFamilyPolicy,
    pub cohort: FactorCohort,
    pub holdout_completions: Vec<C>,
    pub prior_attempts: Vec<HypothesisAttempt>,
    pub prior_links: Vec<CohortAttemptLink>,
    pub prior_out_of_sample_entries: Vec<OutOfSampleLedgerEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AttemptNonEvaluationReason {
    PhaseOneIncomplete,
    HoldoutInferenceUnavailable,
    HoldoutObservationReuse,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AttemptPValue {
    Evaluated { raw_two_sided_p_value: f64 },
    NotEvaluated { reason: AttemptNonEvaluationReason },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdjustedHypothesis {
    pub attempt_id: HypothesisAttemptId,
    pub p_value: AttemptPValue,
    pub effective_p_value: f64,
    pub rank: usize,
    pub adjusted_q_value: f64,
    pub selected: bool,
    pub observed_effect: Option<f64>,
    pub minimum_effect: f64,
    pub meets_minimum_effect: bool,
    pub holdout_inference_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PowerNotEvaluatedReason {
    MissingStandardError,
    NonPositiveStandardError,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PowerStatus {
    Adequate,
    InadequateForDeclaredEffect,
    NotEvaluated { reason: PowerNotEvaluatedReason },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PowerEvidence {
    pub attempt_id: HypothesisAttemptId,
    pub standard_error: Option<f64>,
    pub minimum_effect: f64,
    pub desired_power: f64,
    pub conservative_family_alpha: f64,
    pub minimum_detectable_effect: Option<f64>,
    pub status: PowerStatus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum MultipleTestingTrigger {
    Cohort(CohortId),
    PolicyRevision(FamilyPolicyId),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultipleTestingSnapshot {
    pub format_version: u16,
    pub id: MultipleTestingSnapshotId,
    pub family_id: HypothesisFamilyId,
    pub policy_id: FamilyPolicyId,
    pub trigger: MultipleTestingTrigger,
    pub method: FalseDiscoveryRateMethod,
    pub alpha: f64,
    pub ledger_attempt_count: usize,
    pub new_attempt_count: usize,
    pub hypotheses: Vec<AdjustedHypothesis>,
    pub powers: Vec<PowerEvidence>,
    pub bonferroni_selected: Vec<HypothesisAttemptId>,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum OutOfSampleVerdict {
    Fresh,
    Reused,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutOfSampleLedgerEntry {
    pub format_version: u16,
    pub id: OutOfSampleLedgerEntryId,
    pub family_id: HypothesisFamilyId,
    pub cohort_id: CohortId,
    pub attempt_id: HypothesisAttemptId,
    pub observation_image: ObservationDateImage,
    pub verdict: OutOfSampleVerdict,
    pub conflicting_entry_count: usize,
    pub first_conflicting_entry_id: Option<OutOfSampleLedgerEntryId>,
    pub conflicting_entry_set_fingerprint: String,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SimilarityMethod {
    PearsonValue,
    SpearmanValue,
    ResidualRankIc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SimilarityNotEvaluatedReason {
    InsufficientPairs,
    ConstantLeft,
    ConstantRight,
    SingularPeerRanks,
    InsufficientEligibleDates,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SimilarityResult {
    Correlation {
        statistic: f64,
    },
    ResidualRankIc {
        mean: f64,
        inference: InferenceEvidence,
    },
    NotEvaluated {
        reason: SimilarityNotEvaluatedReason,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimilarityPair {
    pub candidate_id: FactorCandidateId,
    pub candidate_attempt_id: HypothesisAttemptId,
    pub candidate_link_id: CohortAttemptLinkId,
    pub candidate_value_id: FactorValueId,
    pub peer_release_id: FactorReleaseId,
    pub peer_value_id: FactorValueId,
    pub storage_left_value_id: FactorValueId,
    pub storage_right_value_id: FactorValueId,
    pub method: SimilarityMethod,
    pub reference_window: DateRange,
    pub common_dates_fingerprint: String,
    pub common_instruments_fingerprint: String,
    pub common_cell_mask_fingerprint: String,
    pub candidate_label_fingerprint: String,
    pub code_git_hash: String,
    pub pair_count: usize,
    pub coverage: f64,
    pub result: SimilarityResult,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimilaritySnapshot {
    pub format_version: u16,
    pub id: SimilaritySnapshotId,
    pub family_id: HypothesisFamilyId,
    pub cohort_id: CohortId,
    pub similarity_measurement_fingerprint: String,
    pub selected_candidate_and_current_peer_eligibility_fingerprint: String,
    pub pairs: Vec<SimilarityPair>,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimilarityValuePanel {
    pub value_id: FactorValueId,
    pub value_content_id: FactorValueContentId,
    pub performance_id: PerformanceSnapshotId,
    pub research_scope_id: FactorResearchScopeId,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<Option<f64>>,
    pub participation: Vec<bool>,
    pub factor_panel_fingerprint: String,
    pub participation_mask_fingerprint: String,
    pub source_fingerprint: String,
}

impl SimilarityValuePanel {
    pub fn seal_from_owner(
        mut self,
        factor_value_source_fingerprint: &str,
    ) -> Result<Self, DiagError> {
        validate_sha256(factor_value_source_fingerprint)?;
        self.source_fingerprint = factor_value_source_fingerprint.to_string();
        validate_similarity_value(&self)?;
        Ok(self)
    }
}

#[derive(Debug, Clone)]
pub struct W2SelectedSimilarityCandidate {
    resource_plan_fingerprint: String,
    candidate_id: FactorCandidateId,
    attempt: HypothesisAttempt,
    value: SimilarityValuePanel,
    strict_binding: StrictFactorTestBinding,
    finalized_link: CohortAttemptLink,
}

#[derive(Debug, Clone)]
pub struct PeerSimilarityInput {
    pub release_id: FactorReleaseId,
    pub value: SimilarityValuePanel,
}

#[derive(Debug, Clone)]
pub struct SimilarityInput {
    pub family: FactorFamily,
    pub cohort: FactorCohort,
    pub multiple_testing: MultipleTestingSnapshot,
    pub candidates: Vec<W2SelectedSimilarityCandidate>,
    pub peers: Vec<PeerSimilarityInput>,
    pub reference_window: DateRange,
    pub inference_declaration: InferenceDeclaration,
    pub code_git_hash: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimilarityMeasurementSet {
    pub format_version: u16,
    pub family_id: HypothesisFamilyId,
    pub cohort_id: CohortId,
    pub multiple_testing_snapshot_id: MultipleTestingSnapshotId,
    pub multiple_testing_fingerprint: String,
    pub reference_window: DateRange,
    pub pairs: Vec<SimilarityPair>,
    pub deterministic_fingerprint: String,
}

pub struct SimilarityMeasurementOutput {
    pub measurement: SimilarityMeasurementSet,
    pub resource_receipt: W2StageReceipt,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2EvidenceArtifactRef {
    artifact_id: WarehouseArtifactId,
    artifact_kind: String,
    artifact_semantic_version: String,
    owner_fingerprint: String,
}

impl W2EvidenceArtifactRef {
    pub fn from_prepared_artifact(
        artifact: &PreparedArtifact,
        owner_kind: &str,
        owner_semantic_version: &str,
        owner_fingerprint: &str,
    ) -> Result<Self, DiagError> {
        validate_sha256(owner_fingerprint)?;
        let manifest = artifact.manifest();
        if manifest.artifact_kind != owner_kind
            || manifest.semantic_version != owner_semantic_version
            || manifest.source_fingerprint != owner_fingerprint
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(Self {
            artifact_id: artifact.id().clone(),
            artifact_kind: owner_kind.to_string(),
            artifact_semantic_version: owner_semantic_version.to_string(),
            owner_fingerprint: owner_fingerprint.to_string(),
        })
    }

    pub fn artifact_id(&self) -> &WarehouseArtifactId {
        &self.artifact_id
    }

    pub fn owner_fingerprint(&self) -> &str {
        &self.owner_fingerprint
    }

    pub fn artifact_kind(&self) -> &str {
        &self.artifact_kind
    }

    pub fn artifact_semantic_version(&self) -> &str {
        &self.artifact_semantic_version
    }

    fn validate(&self) -> Result<(), DiagError> {
        validate_sha256(&self.owner_fingerprint)?;
        canonical_text(self.artifact_kind.clone())?;
        canonical_text(self.artifact_semantic_version.clone())?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum W2StatisticalRunTrigger {
    Cohort {
        cohort_id: CohortId,
        similarity_measurement: Option<W2EvidenceArtifactRef>,
    },
    PolicyRevision {
        revised_policy_id: FamilyPolicyId,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2StatisticalRunRecord {
    pub format_version: u16,
    pub id: W2StatisticalRunId,
    pub family_id: HypothesisFamilyId,
    pub family_alias_id: FamilyAliasId,
    pub family_alias_fingerprint: String,
    pub trigger: W2StatisticalRunTrigger,
    pub multiple_testing_snapshot_id: MultipleTestingSnapshotId,
    pub multiple_testing_fingerprint: String,
    pub resource_plan: W2EvidenceArtifactRef,
    pub ordered_attempt_ids: Vec<HypothesisAttemptId>,
    pub ordered_link_ids: Vec<CohortAttemptLinkId>,
    pub ordered_oos_entry_ids: Vec<OutOfSampleLedgerEntryId>,
    pub ordered_prior_stage_outcomes: Vec<W2StageOutcomeEvidence>,
    pub code_git_hash: String,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum W2ResourceTrigger {
    Cohort {
        cohort_id: CohortId,
        policy_id: FamilyPolicyId,
        reference_window: DateRange,
        inference_declaration: InferenceDeclaration,
    },
    PolicyRevision {
        prior_policy_id: FamilyPolicyId,
        revised_policy_id: FamilyPolicyId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum W2StatisticalStage {
    HoldoutCandidate {
        candidate_ordinal: u32,
        candidate_id: FactorCandidateId,
    },
    CohortStatistics,
    SimilarityMeasurement,
    PolicyRevision,
    OwnerEncoding {
        owner_ordinal: u32,
        owner_kind: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2StageAllocation {
    pub stage: W2StatisticalStage,
    pub upper_bound_input_fingerprint: String,
    pub planned_peak_bytes: u64,
    pub allocation_budget_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2CandidateResourceBound {
    pub candidate_ordinal: u32,
    pub candidate_id: FactorCandidateId,
    pub definition_id: FactorDefinitionId,
    pub release_id: FactorReleaseId,
    pub evaluation_id: FactorEvaluationId,
    pub release_input_fingerprint: String,
    pub value_id: FactorValueId,
    pub value_content_id: FactorValueContentId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub performance_id: Option<PerformanceSnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding_fingerprint: Option<String>,
    pub test_declaration_fingerprint: String,
    pub expected_attempt_id: HypothesisAttemptId,
    pub factor_panel_fingerprint: String,
    pub participation_mask_fingerprint: String,
    pub value_source_fingerprint: String,
    pub date_count: u64,
    pub instrument_count: u64,
    pub value_cell_count: u64,
    pub label_cell_count: u64,
    pub dated_rank_ic_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formation_incomplete: Option<W2FormationIncompleteBound>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2FormationIncompleteBound {
    pub declaration_artifact_id: WarehouseArtifactId,
    pub label_source_artifact_id: WarehouseArtifactId,
    pub owner_fingerprint: String,
}

impl W2CandidateResourceBound {
    pub fn dependency_targets(&self) -> Result<Vec<(&str, &str)>, DiagError> {
        self.validate_provenance()?;
        let mut targets = vec![
            (
                self.release_id.as_str(),
                "w2-plan-depends-on-candidate-release",
            ),
            (self.value_id.as_str(), "w2-plan-depends-on-candidate-value"),
        ];
        if let Some(performance) = &self.performance_id {
            targets.push((
                performance.as_str(),
                "w2-plan-depends-on-candidate-performance",
            ));
        } else if let Some(owner) = &self.formation_incomplete {
            targets.push((
                owner.declaration_artifact_id.as_str(),
                "w2-plan-depends-on-candidate-formation",
            ));
            targets.push((
                owner.label_source_artifact_id.as_str(),
                "w2-plan-depends-on-candidate-label-source",
            ));
        }
        Ok(targets)
    }

    pub fn complete_provenance(&self) -> Result<(&PerformanceSnapshotId, &str, &str), DiagError> {
        match (
            &self.performance_id,
            &self.report_fingerprint,
            &self.binding_fingerprint,
            &self.formation_incomplete,
        ) {
            (Some(performance), Some(report), Some(binding), None) => {
                Ok((performance, report, binding))
            }
            _ => Err(DiagError::InvalidInput),
        }
    }

    fn validate_provenance(&self) -> Result<(), DiagError> {
        match (
            &self.performance_id,
            &self.report_fingerprint,
            &self.binding_fingerprint,
            &self.formation_incomplete,
        ) {
            (Some(_), Some(report), Some(binding), None) => {
                validate_sha256(report)?;
                validate_sha256(binding)
            }
            (None, None, None, Some(owner)) => validate_sha256(&owner.owner_fingerprint),
            _ => Err(DiagError::InvalidInput),
        }
    }

    pub fn holdout_owner_fingerprint(
        &self,
        stage: &W2StatisticalStage,
    ) -> Result<String, DiagError> {
        self.validate_provenance()?;
        let mut ids = vec![
            self.candidate_id.as_str(),
            self.release_id.as_str(),
            self.value_id.as_str(),
            self.value_content_id.as_str(),
        ];
        if let Some(owner) = &self.formation_incomplete {
            ids.extend([
                "formation-incomplete-1",
                owner.declaration_artifact_id.as_str(),
                owner.label_source_artifact_id.as_str(),
                owner.owner_fingerprint.as_str(),
            ]);
        } else {
            let (performance, report, binding) = self.complete_provenance()?;
            ids.extend([performance.as_str(), report, binding]);
        }
        stage_actual_fingerprint(stage, &ids)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2PeerResourceBound {
    pub release_id: FactorReleaseId,
    pub value_id: FactorValueId,
    pub value_content_id: FactorValueContentId,
    pub performance_id: PerformanceSnapshotId,
    pub research_scope_id: FactorResearchScopeId,
    pub value_source_fingerprint: String,
    pub date_count: u64,
    pub instrument_count: u64,
    pub value_cell_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2LedgerResourceBound {
    pub ordered_prior_attempt_ids: Vec<HypothesisAttemptId>,
    pub prior_attempt_set_fingerprint: String,
    pub ordered_prior_link_ids: Vec<CohortAttemptLinkId>,
    pub prior_link_set_fingerprint: String,
    pub ordered_prior_oos_entry_ids: Vec<OutOfSampleLedgerEntryId>,
    pub prior_oos_set_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2EncodingResourceBound {
    pub ordered_owner_kind_counts: Vec<(String, u64)>,
    pub ordered_owner_maximum_payload_bytes: Vec<(String, u64)>,
    pub maximum_payload_ref_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2StatisticalResourcePlan {
    pub format_version: u16,
    pub formula_version: String,
    pub family_id: HypothesisFamilyId,
    pub family_alias_id: FamilyAliasId,
    pub family_alias_fingerprint: String,
    pub trigger: W2ResourceTrigger,
    pub owner_input_fingerprint: String,
    pub code_git_hash: String,
    pub max_task_allocation_bytes: u64,
    pub candidate_bounds: Vec<W2CandidateResourceBound>,
    pub peer_bounds: Vec<W2PeerResourceBound>,
    pub ledger_bound: W2LedgerResourceBound,
    pub alias_declarations: Vec<W2ExactAliasDeclaration>,
    pub encoding_bound: W2EncodingResourceBound,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub streamed_allocation: Option<W2StreamedAllocationBound>,
    pub stages: Vec<W2StageAllocation>,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2StreamedAllocationBound {
    pub retained_input_bytes: u64,
    pub maximum_candidate_loader_bytes: u64,
    pub maximum_peer_loader_bytes: u64,
}

pub struct W2ResourceExecution {
    plan: Arc<W2StatisticalResourcePlan>,
    next_stage_index: usize,
    state: W2ExecutionState,
    completed_outcomes: Vec<W2StageOutcomeEvidence>,
    expected_owner_sequence: Option<Vec<W2ExpectedOwnerBinding>>,
    next_expected_owner: usize,
    expected_run_outputs: Option<W2ExpectedRunOutputs>,
    prepared_resource_plan_ref: Option<W2EvidenceArtifactRef>,
    prepared_similarity_ref: Option<W2EvidenceArtifactRef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct W2ExpectedOwnerBinding {
    kind: &'static str,
    owner_id: String,
    owner_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct W2ExpectedRunOutputs {
    trigger_cohort_id: Option<CohortId>,
    revised_policy_id: Option<FamilyPolicyId>,
    multiple_testing_snapshot_id: MultipleTestingSnapshotId,
    multiple_testing_fingerprint: String,
    ordered_attempt_ids: Vec<HypothesisAttemptId>,
    ordered_link_ids: Vec<CohortAttemptLinkId>,
    ordered_oos_entry_ids: Vec<OutOfSampleLedgerEntryId>,
    similarity_measurement_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum W2ExecutionState {
    Ready,
    Running,
    Poisoned,
    Complete,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2StageReceipt {
    pub resource_plan_fingerprint: String,
    pub stage: W2StatisticalStage,
    pub upper_bound_input_fingerprint: String,
    pub actual_input_fingerprint: String,
    pub allocation_budget_bytes: u64,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2CompletedStageEvidence {
    pub stage_ordinal: u32,
    pub actual_input_fingerprint: String,
    pub receipt_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum W2StageSkipReason {
    ExactAlias,
    NoSelectedSimilarity,
    AbsentSimilarityEncoding,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct W2StageSkipEvidence {
    pub stage_ordinal: u32,
    pub stage: W2StatisticalStage,
    pub reason: W2StageSkipReason,
    pub owner_proof_fingerprint: String,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum W2StageOutcomeEvidence {
    Completed { evidence: W2CompletedStageEvidence },
    Skipped { evidence: W2StageSkipEvidence },
}

pub struct W2PotentialCandidateResourceInput<'a> {
    pub candidate: &'a FactorCandidate,
    pub release: &'a FactorReleaseInput,
    pub value_content_id: &'a FactorValueContentId,
    pub report: &'a StrictFactorTestReport,
    pub binding: &'a StrictFactorTestBinding,
    pub value: &'a SimilarityValuePanel,
}

pub struct W2CohortResourcePlanInput<'a> {
    pub family: &'a FactorFamily,
    pub family_alias: &'a FactorFamilyAlias,
    pub policy: &'a FactorFamilyPolicy,
    pub cohort: &'a FactorCohort,
    pub ordered_potential_candidates: &'a [W2PotentialCandidateResourceInput<'a>],
    pub prior_attempts: &'a [HypothesisAttempt],
    pub prior_links: &'a [CohortAttemptLink],
    pub prior_out_of_sample_entries: &'a [OutOfSampleLedgerEntry],
    pub potential_peers: &'a [PeerSimilarityInput],
    pub reference_window: DateRange,
    pub inference_declaration: &'a InferenceDeclaration,
    pub max_task_allocation_bytes: u64,
    pub code_git_hash: &'a str,
}

pub struct W2PolicyResourcePlanInput<'a> {
    pub family: &'a FactorFamily,
    pub family_alias: &'a FactorFamilyAlias,
    pub prior_policy: &'a FactorFamilyPolicy,
    pub revised_policy: &'a FactorFamilyPolicy,
    pub prior_attempts: &'a [HypothesisAttempt],
    pub prior_out_of_sample_entries: &'a [OutOfSampleLedgerEntry],
    pub max_task_allocation_bytes: u64,
    pub code_git_hash: &'a str,
}

pub enum W2OwnerEncodingInput<'a> {
    Family(&'a FactorFamily),
    FamilyAlias(&'a FactorFamilyAlias),
    FamilyPolicy(&'a FactorFamilyPolicy),
    Cohort(&'a FactorCohort),
    HypothesisAttempt(&'a HypothesisAttempt),
    CohortAttemptLink(&'a CohortAttemptLink),
    MultipleTesting(&'a MultipleTestingSnapshot),
    OutOfSample(&'a OutOfSampleLedgerEntry),
    SimilarityMeasurement(&'a SimilarityMeasurementSet),
    ResourcePlan(&'a W2StatisticalResourcePlan),
}

pub struct W2StatisticalRunInput {
    pub family_id: HypothesisFamilyId,
    pub family_alias_id: FamilyAliasId,
    pub family_alias_fingerprint: String,
    pub trigger: W2StatisticalRunTrigger,
    pub multiple_testing_snapshot_id: MultipleTestingSnapshotId,
    pub multiple_testing_fingerprint: String,
    pub resource_plan: W2EvidenceArtifactRef,
    pub ordered_attempt_ids: Vec<HypothesisAttemptId>,
    pub ordered_link_ids: Vec<CohortAttemptLinkId>,
    pub ordered_oos_entry_ids: Vec<OutOfSampleLedgerEntryId>,
    pub code_git_hash: String,
}

pub struct W2PreparedOwnerEncoding<'a> {
    execution: &'a mut W2ResourceExecution,
    artifact_kind: String,
    artifact_semantic_version: String,
    owner_id: String,
    owner_fingerprint: String,
    canonical_payload: Vec<u8>,
}

impl W2PreparedOwnerEncoding<'_> {
    pub fn artifact_kind(&self) -> &str {
        &self.artifact_kind
    }

    pub fn artifact_semantic_version(&self) -> &str {
        &self.artifact_semantic_version
    }

    pub fn owner_id(&self) -> &str {
        &self.owner_id
    }

    pub fn owner_fingerprint(&self) -> &str {
        &self.owner_fingerprint
    }

    pub fn write_canonical(&self, sink: &mut dyn Write) -> Result<(), DiagError> {
        let _execution_stage = self.execution.next_stage_index;
        sink.write_all(&self.canonical_payload)
            .map_err(|_| DiagError::Internal)
    }
}

impl W2StatisticalResourcePlan {
    fn computed_fingerprint(&self) -> Result<String, DiagError> {
        #[derive(Serialize)]
        struct UnsignedPlan<'a> {
            format_version: u16,
            formula_version: &'a str,
            family_id: &'a HypothesisFamilyId,
            family_alias_id: &'a FamilyAliasId,
            family_alias_fingerprint: &'a str,
            trigger: &'a W2ResourceTrigger,
            owner_input_fingerprint: &'a str,
            code_git_hash: &'a str,
            max_task_allocation_bytes: u64,
            candidate_bounds: &'a [W2CandidateResourceBound],
            peer_bounds: &'a [W2PeerResourceBound],
            ledger_bound: &'a W2LedgerResourceBound,
            alias_declarations: &'a [W2ExactAliasDeclaration],
            encoding_bound: &'a W2EncodingResourceBound,
            #[serde(skip_serializing_if = "Option::is_none")]
            streamed_allocation: Option<&'a W2StreamedAllocationBound>,
            stages: &'a [W2StageAllocation],
            deterministic_fingerprint: &'static str,
        }
        let payload = canonical_wire(&UnsignedPlan {
            format_version: self.format_version,
            formula_version: &self.formula_version,
            family_id: &self.family_id,
            family_alias_id: &self.family_alias_id,
            family_alias_fingerprint: &self.family_alias_fingerprint,
            trigger: &self.trigger,
            owner_input_fingerprint: &self.owner_input_fingerprint,
            code_git_hash: &self.code_git_hash,
            max_task_allocation_bytes: self.max_task_allocation_bytes,
            candidate_bounds: &self.candidate_bounds,
            peer_bounds: &self.peer_bounds,
            ledger_bound: &self.ledger_bound,
            alias_declarations: &self.alias_declarations,
            encoding_bound: &self.encoding_bound,
            streamed_allocation: self.streamed_allocation.as_ref(),
            stages: &self.stages,
            deterministic_fingerprint: "",
        })?;
        domain_payload_fingerprint(b"alfars.w2-statistical-resource-plan\0", &payload)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        if self.format_version != FORMAT_VERSION
            || !matches!(
                self.formula_version.as_str(),
                "w2-statistical-memory-1"
                    | "w2-statistical-memory-streamed-1"
                    | "w2-statistical-memory-2"
                    | "w2-statistical-memory-streamed-2"
            )
            || self.max_task_allocation_bytes == 0
            || match (self.formula_version.as_str(), &self.streamed_allocation) {
                ("w2-statistical-memory-1" | "w2-statistical-memory-2", None) => false,
                (
                    "w2-statistical-memory-streamed-1" | "w2-statistical-memory-streamed-2",
                    Some(bound),
                ) => {
                    !matches!(self.trigger, W2ResourceTrigger::Cohort { .. })
                        || bound.retained_input_bytes == 0
                        || bound.maximum_candidate_loader_bytes == 0
                }
                _ => true,
            }
            || self.stages.is_empty()
            || self.family_alias_fingerprint.len() != 64
            || self.owner_input_fingerprint.len() != 64
            || self.deterministic_fingerprint != self.computed_fingerprint()?
        {
            return Err(DiagError::InvalidInput);
        }
        validate_sha256(&self.family_alias_fingerprint)?;
        validate_sha256(&self.owner_input_fingerprint)?;
        validate_sha256(&self.deterministic_fingerprint)?;
        validate_canonical_text(&self.code_git_hash)?;
        if self.owner_input_fingerprint
            != resource_owner_input_fingerprint(
                &self.family_id,
                &self.family_alias_id,
                &self.family_alias_fingerprint,
                &self.trigger,
                &self.candidate_bounds,
                &self.peer_bounds,
                &self.ledger_bound,
                &self.alias_declarations,
                &self.code_git_hash,
            )?
        {
            return Err(DiagError::InvalidInput);
        }
        let invalid_candidate_bound =
            self.candidate_bounds
                .iter()
                .enumerate()
                .find_map(|(ordinal, bound)| {
                    [
                        (
                            "ordinal",
                            usize::try_from(bound.candidate_ordinal).ok() == Some(ordinal),
                        ),
                        ("date count", bound.date_count > 0),
                        ("instrument count", bound.instrument_count > 0),
                        ("value cell count", bound.value_cell_count > 0),
                        ("label cell count", bound.label_cell_count > 0),
                        ("dated RankIC count", bound.dated_rank_ic_count > 0),
                        (
                            "release input fingerprint",
                            validate_sha256(&bound.release_input_fingerprint).is_ok(),
                        ),
                        (
                            "complete or formation-incomplete provenance",
                            bound.validate_provenance().is_ok(),
                        ),
                        (
                            "test declaration fingerprint",
                            validate_sha256(&bound.test_declaration_fingerprint).is_ok(),
                        ),
                        (
                            "factor panel fingerprint",
                            validate_sha256(&bound.factor_panel_fingerprint).is_ok(),
                        ),
                        (
                            "participation mask fingerprint",
                            validate_canonical_text(&bound.participation_mask_fingerprint).is_ok(),
                        ),
                        (
                            "value source fingerprint",
                            validate_sha256(&bound.value_source_fingerprint).is_ok(),
                        ),
                    ]
                    .into_iter()
                    .find_map(|(name, valid)| (!valid).then_some((ordinal, name)))
                });
        if let Some((ordinal, name)) = invalid_candidate_bound {
            let _ = (ordinal, name);
            return Err(DiagError::InvalidInput);
        }
        if self.peer_bounds.iter().any(|bound| {
            bound.date_count == 0
                || bound.instrument_count == 0
                || bound.value_cell_count == 0
                || validate_sha256(&bound.value_source_fingerprint).is_err()
        }) || self.peer_bounds.windows(2).any(|pair| {
            (&pair[0].release_id, &pair[0].value_id) >= (&pair[1].release_id, &pair[1].value_id)
        }) {
            return Err(DiagError::InvalidInput);
        }
        let ledger = &self.ledger_bound;
        if ledger
            .ordered_prior_attempt_ids
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
            || ledger
                .ordered_prior_link_ids
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
            || ledger
                .ordered_prior_oos_entry_ids
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
            || ledger.prior_attempt_set_fingerprint
                != id_set_fingerprint(
                    b"alfars.w2-prior-attempt-set\0",
                    ledger
                        .ordered_prior_attempt_ids
                        .iter()
                        .map(HypothesisAttemptId::as_str),
                )?
            || ledger.prior_link_set_fingerprint
                != id_set_fingerprint(
                    b"alfars.w2-prior-link-set\0",
                    ledger
                        .ordered_prior_link_ids
                        .iter()
                        .map(CohortAttemptLinkId::as_str),
                )?
            || ledger.prior_oos_set_fingerprint
                != id_set_fingerprint(
                    b"alfars.w2-prior-oos-set\0",
                    ledger
                        .ordered_prior_oos_entry_ids
                        .iter()
                        .map(OutOfSampleLedgerEntryId::as_str),
                )?
        {
            return Err(DiagError::InvalidInput);
        }
        for (alias_index, alias) in self.alias_declarations.iter().enumerate() {
            alias.validate()?;
            let bound = self
                .candidate_bounds
                .get(
                    usize::try_from(alias.candidate_ordinal)
                        .map_err(|_| DiagError::ResourceLimit)?,
                )
                .ok_or(DiagError::InvalidInput)?;
            if self.alias_declarations[..alias_index]
                .iter()
                .any(|prior| prior.candidate_ordinal == alias.candidate_ordinal)
                || alias.candidate_id != bound.candidate_id
                || alias.release_id != bound.release_id
                || alias.value_id != bound.value_id
                || alias.phase_one_incomplete_fingerprint
                    != bound
                        .formation_incomplete
                        .as_ref()
                        .map(|owner| owner.owner_fingerprint.clone())
                || alias.performance_id != bound.performance_id
                || alias.expected_attempt_id != bound.expected_attempt_id
            {
                return Err(DiagError::InvalidInput);
            }
        }
        match &self.trigger {
            W2ResourceTrigger::Cohort {
                reference_window,
                inference_declaration,
                ..
            } if !self.candidate_bounds.is_empty()
                && reference_window.start <= reference_window.end
                && !inference_declaration.method.trim().is_empty() => {}
            W2ResourceTrigger::PolicyRevision { .. }
                if self.candidate_bounds.is_empty()
                    && self.peer_bounds.is_empty()
                    && self.alias_declarations.is_empty()
                    && self.ledger_bound.ordered_prior_link_ids.is_empty() => {}
            _ => {
                return Err(DiagError::InvalidInput);
            }
        }
        if is_legacy_memory_formula(&self.formula_version)
            && (self
                .candidate_bounds
                .iter()
                .any(|bound| bound.formation_incomplete.is_some())
                || self.alias_declarations.iter().any(|alias| {
                    alias.phase_one_incomplete_fingerprint.is_some()
                        || alias.representative_incomplete_fingerprint.is_some()
                }))
        {
            return Err(DiagError::InvalidInput);
        }
        let (expected_encoding, expected_stages) = resource_layout(ResourceLayoutInput {
            formula_version: &self.formula_version,
            family_id: &self.family_id,
            family_alias_id: &self.family_alias_id,
            family_alias_fingerprint: &self.family_alias_fingerprint,
            trigger: &self.trigger,
            candidate_bounds: &self.candidate_bounds,
            peer_bounds: &self.peer_bounds,
            ledger_bound: &self.ledger_bound,
            alias_declarations: &self.alias_declarations,
            max_task_allocation_bytes: self.max_task_allocation_bytes,
            owner_input_fingerprint: &self.owner_input_fingerprint,
            code_git_hash: &self.code_git_hash,
            preflight_input_bytes: None,
            streamed_allocation: self.streamed_allocation.as_ref(),
            supplied_encoding_bound: Some(&self.encoding_bound),
        })?;
        if self.encoding_bound != expected_encoding || self.stages != expected_stages {
            #[cfg(test)]
            for (stored, recomputed) in self.stages.iter().zip(&expected_stages) {
                if stored != recomputed {
                    eprintln!(
                        "W2_LAYOUT_DIFFERENCE formula={} stage={:?} stored={} recomputed={}",
                        self.formula_version,
                        stored.stage,
                        stored.planned_peak_bytes,
                        recomputed.planned_peak_bytes
                    );
                }
            }
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }

    pub fn begin_execution(self: Arc<Self>) -> Result<W2ResourceExecution, DiagError> {
        self.validate()?;
        if is_legacy_memory_formula(&self.formula_version) {
            let additional = legacy_runtime_metadata_allowance(&self)?;
            if self.stages.iter().any(|stage| {
                stage
                    .planned_peak_bytes
                    .checked_add(additional)
                    .is_none_or(|peak| peak > self.max_task_allocation_bytes)
            }) {
                return Err(DiagError::ResourceLimit);
            }
        }
        let mut completed_outcomes = Vec::new();
        completed_outcomes
            .try_reserve_exact(self.stages.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        Ok(W2ResourceExecution {
            plan: self,
            next_stage_index: 0,
            state: W2ExecutionState::Ready,
            completed_outcomes,
            expected_owner_sequence: None,
            next_expected_owner: 0,
            expected_run_outputs: None,
            prepared_resource_plan_ref: None,
            prepared_similarity_ref: None,
        })
    }

    pub fn requires_holdout(
        &self,
        candidate_ordinal: usize,
        candidate_id: &FactorCandidateId,
    ) -> Result<bool, DiagError> {
        let bound = self
            .candidate_bounds
            .get(candidate_ordinal)
            .ok_or(DiagError::InvalidInput)?;
        if usize::try_from(bound.candidate_ordinal).ok() != Some(candidate_ordinal)
            || &bound.candidate_id != candidate_id
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(!self
            .alias_declarations
            .iter()
            .any(|declaration| declaration.candidate_ordinal == bound.candidate_ordinal))
    }

    pub fn selected_new_representative_set_fingerprint(
        &self,
        multiple_testing: &MultipleTestingSnapshot,
    ) -> Result<(bool, String), DiagError> {
        multiple_testing.validate_shape()?;
        let (cohort_id, policy_id) = match &self.trigger {
            W2ResourceTrigger::Cohort {
                cohort_id,
                policy_id,
                ..
            } => (cohort_id, policy_id),
            W2ResourceTrigger::PolicyRevision { .. } => return Err(DiagError::InvalidInput),
        };
        if multiple_testing.family_id != self.family_id
            || &multiple_testing.policy_id != policy_id
            || multiple_testing.trigger != MultipleTestingTrigger::Cohort(cohort_id.clone())
        {
            return Err(DiagError::InvalidInput);
        }
        let mut selected_count = 0_usize;
        for bound in &self.candidate_bounds {
            if self
                .alias_declarations
                .iter()
                .any(|alias| alias.candidate_ordinal == bound.candidate_ordinal)
            {
                continue;
            }
            let mut hypotheses = multiple_testing
                .hypotheses
                .iter()
                .filter(|hypothesis| hypothesis.attempt_id == bound.expected_attempt_id);
            let hypothesis = hypotheses.next().ok_or(DiagError::InvalidInput)?;
            if hypotheses.next().is_some() {
                return Err(DiagError::InvalidInput);
            }
            if hypothesis.selected {
                selected_count = selected_count
                    .checked_add(1)
                    .ok_or(DiagError::ResourceLimit)?;
            }
        }
        let field_count = selected_count
            .checked_mul(3)
            .and_then(|count| count.checked_add(3))
            .ok_or(DiagError::ResourceLimit)?;
        let stage = W2StatisticalStage::SimilarityMeasurement;
        let (_, _, encoder_peak) =
            alfars_core::owner_wire::canonical_owner_wire_allocation(&stage)?;
        let stage_payload =
            alfars_core::owner_wire::canonical_owner_wire_bounded(&stage, encoder_peak)?;
        let mut proof = CanonicalDigest::domain(b"alfars.w2-resource-stage-actual-input\0");
        proof.bytes(&stage_payload)?;
        proof.len(field_count)?;
        proof.string(&self.deterministic_fingerprint)?;
        proof.string(multiple_testing.id.as_str())?;
        proof.string(&multiple_testing.deterministic_fingerprint)?;
        for bound in &self.candidate_bounds {
            if self
                .alias_declarations
                .iter()
                .any(|alias| alias.candidate_ordinal == bound.candidate_ordinal)
            {
                continue;
            }
            let selected = multiple_testing.hypotheses.iter().any(|hypothesis| {
                hypothesis.selected && hypothesis.attempt_id == bound.expected_attempt_id
            });
            if selected {
                proof.decimal_u32(bound.candidate_ordinal)?;
                proof.string(bound.candidate_id.as_str())?;
                proof.string(bound.expected_attempt_id.as_str())?;
            }
        }
        Ok((selected_count != 0, proof.finish()))
    }
}

impl W2ResourceExecution {
    fn owner_sequence_capacity(&self) -> Result<usize, DiagError> {
        let total = self
            .plan
            .encoding_bound
            .ordered_owner_kind_counts
            .iter()
            .filter(|(kind, _)| {
                kind != "w2-statistical-resource-plan" && kind != "w2-statistical-run"
            })
            .try_fold(0_usize, |sum, (_, count)| {
                sum.checked_add(usize::try_from(*count).map_err(|_| DiagError::ResourceLimit)?)
                    .ok_or(DiagError::ResourceLimit)
            })?;
        Ok(total)
    }

    pub fn bind_cohort_owner_inputs(
        &mut self,
        family: &FactorFamily,
        family_alias: &FactorFamilyAlias,
        policy: &FactorFamilyPolicy,
        cohort: &FactorCohort,
    ) -> Result<(), DiagError> {
        family.validate()?;
        family_alias.validate()?;
        policy.validate_shape()?;
        cohort.validate(family, policy)?;
        if self.state != W2ExecutionState::Ready
            || self.next_stage_index != 0
            || self.expected_owner_sequence.is_some()
            || family.id != self.plan.family_id
            || family_alias.id != self.plan.family_alias_id
            || family_alias.family_id != family.id
            || family_alias.deterministic_fingerprint != self.plan.family_alias_fingerprint
            || !matches!(
                &self.plan.trigger,
                W2ResourceTrigger::Cohort {
                    cohort_id,
                    policy_id,
                    ..
                } if cohort_id == &cohort.id && policy_id == &policy.id
            )
        {
            return Err(DiagError::InvalidInput);
        }
        let mut sequence = Vec::new();
        sequence
            .try_reserve_exact(self.owner_sequence_capacity()?)
            .map_err(|_| DiagError::ResourceLimit)?;
        sequence.extend([
            expected_owner_binding(
                "factor-family",
                family.id.as_str(),
                &family.deterministic_fingerprint,
            )?,
            expected_owner_binding(
                "factor-family-alias",
                family_alias.id.as_str(),
                &family_alias.deterministic_fingerprint,
            )?,
            expected_owner_binding(
                "factor-family-policy",
                policy.id.as_str(),
                &policy.deterministic_fingerprint,
            )?,
            expected_owner_binding(
                "factor-cohort",
                cohort.id.as_str(),
                &cohort.deterministic_fingerprint,
            )?,
        ]);
        self.expected_owner_sequence = Some(sequence);
        Ok(())
    }

    pub fn bind_policy_owner_inputs(
        &mut self,
        family: &FactorFamily,
        family_alias: &FactorFamilyAlias,
        prior_policy: &FactorFamilyPolicy,
        revised_policy: &FactorFamilyPolicy,
    ) -> Result<(), DiagError> {
        family.validate()?;
        family_alias.validate()?;
        prior_policy.validate_shape()?;
        revised_policy.validate_revision(
            prior_policy,
            !self.plan.ledger_bound.ordered_prior_attempt_ids.is_empty(),
        )?;
        if self.state != W2ExecutionState::Ready
            || self.next_stage_index != 0
            || self.expected_owner_sequence.is_some()
            || family.id != self.plan.family_id
            || family_alias.id != self.plan.family_alias_id
            || family_alias.family_id != family.id
            || family_alias.deterministic_fingerprint != self.plan.family_alias_fingerprint
            || !matches!(
                &self.plan.trigger,
                W2ResourceTrigger::PolicyRevision {
                    prior_policy_id,
                    revised_policy_id,
                } if prior_policy_id == &prior_policy.id && revised_policy_id == &revised_policy.id
            )
        {
            return Err(DiagError::InvalidInput);
        }
        let mut sequence = Vec::new();
        sequence
            .try_reserve_exact(self.owner_sequence_capacity()?)
            .map_err(|_| DiagError::ResourceLimit)?;
        sequence.extend([
            expected_owner_binding(
                "factor-family",
                family.id.as_str(),
                &family.deterministic_fingerprint,
            )?,
            expected_owner_binding(
                "factor-family-alias",
                family_alias.id.as_str(),
                &family_alias.deterministic_fingerprint,
            )?,
            expected_owner_binding(
                "factor-family-policy",
                revised_policy.id.as_str(),
                &revised_policy.deterministic_fingerprint,
            )?,
        ]);
        self.expected_owner_sequence = Some(sequence);
        Ok(())
    }

    fn record_cohort_outputs<S>(&mut self, output: &CohortTestOutput<S>) -> Result<(), DiagError> {
        let sequence = self
            .expected_owner_sequence
            .as_mut()
            .ok_or(DiagError::InvalidInput)?;
        for attempt in &output.new_attempts {
            sequence.push(expected_owner_binding(
                "factor-hypothesis-attempt",
                attempt.id.as_str(),
                &attempt.deterministic_fingerprint,
            )?);
        }
        for link in &output.finalized_links {
            sequence.push(expected_owner_binding(
                "factor-cohort-attempt-link",
                link.id.as_str(),
                &link.deterministic_fingerprint,
            )?);
        }
        sequence.push(expected_owner_binding(
            "factor-multiple-testing-snapshot",
            output.multiple_testing.id.as_str(),
            &output.multiple_testing.deterministic_fingerprint,
        )?);
        for entry in &output.out_of_sample_entries {
            sequence.push(expected_owner_binding(
                "factor-oos-ledger-entry",
                entry.id.as_str(),
                &entry.deterministic_fingerprint,
            )?);
        }
        let mut ordered_attempt_ids = Vec::new();
        ordered_attempt_ids
            .try_reserve_exact(output.new_attempts.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        ordered_attempt_ids.extend(output.new_attempts.iter().map(|value| value.id.clone()));
        let mut ordered_link_ids = Vec::new();
        ordered_link_ids
            .try_reserve_exact(output.finalized_links.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        ordered_link_ids.extend(output.finalized_links.iter().map(|value| value.id.clone()));
        let mut ordered_oos_entry_ids = Vec::new();
        ordered_oos_entry_ids
            .try_reserve_exact(output.out_of_sample_entries.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        ordered_oos_entry_ids.extend(
            output
                .out_of_sample_entries
                .iter()
                .map(|value| value.id.clone()),
        );
        self.expected_run_outputs = Some(W2ExpectedRunOutputs {
            trigger_cohort_id: match &self.plan.trigger {
                W2ResourceTrigger::Cohort { cohort_id, .. } => Some(cohort_id.clone()),
                W2ResourceTrigger::PolicyRevision { .. } => return Err(DiagError::InvalidInput),
            },
            revised_policy_id: None,
            multiple_testing_snapshot_id: output.multiple_testing.id.clone(),
            multiple_testing_fingerprint: output.multiple_testing.deterministic_fingerprint.clone(),
            ordered_attempt_ids,
            ordered_link_ids,
            ordered_oos_entry_ids,
            similarity_measurement_fingerprint: None,
        });
        Ok(())
    }

    fn record_policy_outputs(
        &mut self,
        revised_policy_id: &FamilyPolicyId,
        multiple_testing: &MultipleTestingSnapshot,
    ) -> Result<(), DiagError> {
        let sequence = self
            .expected_owner_sequence
            .as_mut()
            .ok_or(DiagError::InvalidInput)?;
        sequence.push(expected_owner_binding(
            "factor-multiple-testing-snapshot",
            multiple_testing.id.as_str(),
            &multiple_testing.deterministic_fingerprint,
        )?);
        self.expected_run_outputs = Some(W2ExpectedRunOutputs {
            trigger_cohort_id: None,
            revised_policy_id: Some(revised_policy_id.clone()),
            multiple_testing_snapshot_id: multiple_testing.id.clone(),
            multiple_testing_fingerprint: multiple_testing.deterministic_fingerprint.clone(),
            ordered_attempt_ids: Vec::new(),
            ordered_link_ids: Vec::new(),
            ordered_oos_entry_ids: Vec::new(),
            similarity_measurement_fingerprint: None,
        });
        Ok(())
    }

    fn record_similarity_output(
        &mut self,
        measurement: &SimilarityMeasurementSet,
    ) -> Result<(), DiagError> {
        self.expected_owner_sequence
            .as_mut()
            .ok_or(DiagError::InvalidInput)?
            .push(expected_owner_binding(
                "factor-similarity-measurement",
                &measurement.deterministic_fingerprint,
                &measurement.deterministic_fingerprint,
            )?);
        let outputs = self
            .expected_run_outputs
            .as_mut()
            .ok_or(DiagError::InvalidInput)?;
        if outputs.similarity_measurement_fingerprint.is_some() {
            return Err(DiagError::InvalidInput);
        }
        outputs.similarity_measurement_fingerprint =
            Some(measurement.deterministic_fingerprint.clone());
        Ok(())
    }

    pub fn register_prepared_owner_artifact(
        &mut self,
        owner_id: &str,
        reference: &W2EvidenceArtifactRef,
    ) -> Result<(), DiagError> {
        reference.validate()?;
        match reference.artifact_kind() {
            "w2-statistical-resource-plan" => {
                if owner_id != self.plan.deterministic_fingerprint
                    || reference.artifact_semantic_version() != "w2-statistical-resource-plan-1"
                    || reference.owner_fingerprint() != self.plan.deterministic_fingerprint
                    || self.prepared_resource_plan_ref.is_some()
                {
                    return Err(DiagError::InvalidInput);
                }
                self.prepared_resource_plan_ref = Some(reference.clone());
            }
            "factor-similarity-measurement" => {
                let expected = self
                    .expected_run_outputs
                    .as_ref()
                    .and_then(|outputs| outputs.similarity_measurement_fingerprint.as_deref())
                    .ok_or(DiagError::InvalidInput)?;
                if owner_id != expected
                    || reference.artifact_semantic_version() != "factor-similarity-measurement-1"
                    || reference.owner_fingerprint() != expected
                    || self.prepared_similarity_ref.is_some()
                {
                    return Err(DiagError::InvalidInput);
                }
                self.prepared_similarity_ref = Some(reference.clone());
            }
            _ => {}
        }
        Ok(())
    }

    fn begin_matching_stage(
        &mut self,
        predicate: impl FnOnce(&W2StatisticalStage) -> bool,
    ) -> Result<W2StageAllocation, DiagError> {
        if self.state != W2ExecutionState::Ready {
            return Err(DiagError::InvalidInput);
        }
        let allocation = self
            .plan
            .stages
            .get(self.next_stage_index)
            .ok_or(DiagError::InvalidInput)?;
        if !predicate(&allocation.stage) {
            self.state = W2ExecutionState::Poisoned;
            return Err(DiagError::InvalidInput);
        }
        self.state = W2ExecutionState::Running;
        Ok(allocation.clone())
    }

    fn finish_stage(
        &mut self,
        allocation: W2StageAllocation,
        actual_input_fingerprint: String,
    ) -> Result<W2StageReceipt, DiagError> {
        if self.state != W2ExecutionState::Running
            || self.plan.stages.get(self.next_stage_index) != Some(&allocation)
        {
            self.poison();
            return Err(DiagError::InvalidInput);
        }
        validate_sha256(&actual_input_fingerprint)?;
        let mut receipt = W2StageReceipt {
            resource_plan_fingerprint: self.plan.deterministic_fingerprint.clone(),
            stage: allocation.stage.clone(),
            upper_bound_input_fingerprint: allocation.upper_bound_input_fingerprint.clone(),
            actual_input_fingerprint: actual_input_fingerprint.clone(),
            allocation_budget_bytes: allocation.allocation_budget_bytes,
            deterministic_fingerprint: String::new(),
        };
        let payload = canonical_wire(&receipt)?;
        receipt.deterministic_fingerprint =
            domain_payload_fingerprint(b"alfars.w2-resource-stage-receipt\0", &payload)?;
        self.completed_outcomes
            .try_reserve(1)
            .map_err(|_| DiagError::ResourceLimit)?;
        self.completed_outcomes
            .push(W2StageOutcomeEvidence::Completed {
                evidence: W2CompletedStageEvidence {
                    stage_ordinal: u32::try_from(self.next_stage_index)
                        .map_err(|_| DiagError::ResourceLimit)?,
                    actual_input_fingerprint,
                    receipt_fingerprint: receipt.deterministic_fingerprint.clone(),
                },
            });
        self.next_stage_index += 1;
        self.state = if self.next_stage_index == self.plan.stages.len() {
            W2ExecutionState::Complete
        } else {
            W2ExecutionState::Ready
        };
        Ok(receipt)
    }

    fn poison(&mut self) {
        self.state = W2ExecutionState::Poisoned;
    }

    pub fn poison_external(&mut self) {
        self.poison();
    }

    fn skip_stage(
        &mut self,
        predicate: impl FnOnce(&W2StatisticalStage) -> bool,
        reason: W2StageSkipReason,
        owner_proof_fingerprint: &str,
    ) -> Result<(), DiagError> {
        validate_sha256(owner_proof_fingerprint)?;
        let allocation = self.begin_matching_stage(predicate)?;
        let ordinal = u32::try_from(self.next_stage_index).map_err(|_| DiagError::ResourceLimit)?;
        let mut evidence = W2StageSkipEvidence {
            stage_ordinal: ordinal,
            stage: allocation.stage,
            reason,
            owner_proof_fingerprint: owner_proof_fingerprint.to_string(),
            deterministic_fingerprint: String::new(),
        };
        let payload = canonical_wire(&evidence)?;
        evidence.deterministic_fingerprint =
            domain_payload_fingerprint(b"alfars.w2-resource-stage-skip\0", &payload)?;
        self.completed_outcomes
            .try_reserve(1)
            .map_err(|_| DiagError::ResourceLimit)?;
        self.completed_outcomes
            .push(W2StageOutcomeEvidence::Skipped { evidence });
        self.next_stage_index += 1;
        self.state = if self.next_stage_index == self.plan.stages.len() {
            W2ExecutionState::Complete
        } else {
            W2ExecutionState::Ready
        };
        Ok(())
    }

    pub fn skip_exact_alias_holdout(
        &mut self,
        candidate_id: &FactorCandidateId,
    ) -> Result<(), DiagError> {
        let declaration = self
            .plan
            .alias_declarations
            .iter()
            .find(|declaration| &declaration.candidate_id == candidate_id)
            .ok_or(DiagError::InvalidInput)?;
        let proof = declaration.deterministic_fingerprint.clone();
        self.skip_stage(
            |stage| matches!(stage, W2StatisticalStage::HoldoutCandidate { candidate_id: planned, .. } if planned == candidate_id),
            W2StageSkipReason::ExactAlias,
            &proof,
        )
    }

    pub fn skip_no_selected_similarity(
        &mut self,
        multiple_testing: &MultipleTestingSnapshot,
    ) -> Result<(), DiagError> {
        let (has_selected_new, proof) = self
            .plan
            .selected_new_representative_set_fingerprint(multiple_testing)?;
        if has_selected_new {
            return Err(DiagError::InvalidInput);
        }
        self.skip_stage(
            |stage| matches!(stage, W2StatisticalStage::SimilarityMeasurement),
            W2StageSkipReason::NoSelectedSimilarity,
            &proof,
        )
    }

    pub fn skip_absent_similarity_encoding(
        &mut self,
        multiple_testing: &MultipleTestingSnapshot,
    ) -> Result<(), DiagError> {
        let (has_selected_new, proof) = self
            .plan
            .selected_new_representative_set_fingerprint(multiple_testing)?;
        if has_selected_new {
            return Err(DiagError::InvalidInput);
        }
        self.skip_stage(
            |stage| matches!(stage, W2StatisticalStage::OwnerEncoding { owner_kind, .. } if owner_kind == "factor-similarity-measurement"),
            W2StageSkipReason::AbsentSimilarityEncoding,
            &proof,
        )
    }
}

fn expected_owner_binding(
    kind: &'static str,
    owner_id: &str,
    owner_fingerprint: &str,
) -> Result<W2ExpectedOwnerBinding, DiagError> {
    validate_sha256(owner_id)?;
    validate_sha256(owner_fingerprint)?;
    Ok(W2ExpectedOwnerBinding {
        kind,
        owner_id: owner_id.to_string(),
        owner_fingerprint: owner_fingerprint.to_string(),
    })
}

pub fn stage_actual_fingerprint(
    stage: &W2StatisticalStage,
    ordered_fields: &[&str],
) -> Result<String, DiagError> {
    let (_, _, stage_encoder_peak) =
        alfars_core::owner_wire::canonical_owner_wire_allocation(stage)?;
    let stage_payload =
        alfars_core::owner_wire::canonical_owner_wire_bounded(stage, stage_encoder_peak)?;
    let mut canonical = CanonicalDigest::domain(b"alfars.w2-resource-stage-actual-input\0");
    canonical.bytes(&stage_payload)?;
    canonical.len(ordered_fields.len())?;
    for field in ordered_fields {
        canonical.string(field)?;
    }
    Ok(canonical.finish())
}

// The approved Diag surface keeps the complete immutable submission identity
// explicit at this boundary; collapsing it into a mutable options bag would
// weaken call-site reviewability.
#[allow(clippy::too_many_arguments)]
pub fn freeze_factor_cohort(
    family: &FactorFamily,
    policy: &FactorFamilyPolicy,
    ordered_candidate_ids: &[FactorCandidateId],
    test_declaration_fingerprint: &str,
    cutoff_fingerprint: &str,
    generation: u64,
    sequence: u64,
    submitted_at_micros: u64,
    submission_id: &str,
    submission_fingerprint: &str,
) -> Result<CohortId, DiagError> {
    Ok(FactorCohort::freeze(
        family,
        policy,
        ordered_candidate_ids.to_vec(),
        test_declaration_fingerprint,
        cutoff_fingerprint,
        generation,
        sequence,
        submitted_at_micros,
        submission_id,
        submission_fingerprint,
    )?
    .id)
}

pub fn derive_holdout_attempt(
    execution: &mut W2ResourceExecution,
    input: HoldoutAttemptInput<'_>,
) -> Result<HoldoutAttemptOutput, DiagError> {
    if !is_eager_memory_formula(&execution.plan.formula_version) {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    let allocation = execution.begin_matching_stage(|stage| {
        matches!(
            stage,
            W2StatisticalStage::HoldoutCandidate { candidate_id, .. }
                if candidate_id == &input.candidate.id
        )
    })?;
    let result = derive_holdout_attempt_inner(execution, input, &allocation);
    match result {
        Ok((mut completion, actual_input_fingerprint)) => {
            let receipt = execution.finish_stage(allocation, actual_input_fingerprint)?;
            completion.holdout_receipt_fingerprint = receipt.deterministic_fingerprint.clone();
            Ok(HoldoutAttemptOutput {
                completion,
                resource_receipt: receipt,
            })
        }
        Err(error) => {
            execution.poison();
            Err(error)
        }
    }
}

pub fn replay_holdout_from_committed_bound(
    execution: &mut W2ResourceExecution,
    candidate_ordinal: u32,
    value: SimilarityValuePanel,
    report: &StrictFactorTestReport,
    binding: StrictFactorTestBinding,
) -> Result<HoldoutAttemptOutput, DiagError> {
    if !is_eager_memory_formula(&execution.plan.formula_version) {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    replay_holdout_owner(execution, candidate_ordinal, value, report, binding)
}

fn replay_holdout_owner(
    execution: &mut W2ResourceExecution,
    candidate_ordinal: u32,
    value: SimilarityValuePanel,
    report: &StrictFactorTestReport,
    binding: StrictFactorTestBinding,
) -> Result<HoldoutAttemptOutput, DiagError> {
    let allocation = execution.begin_matching_stage(|stage| {
        matches!(
            stage,
            W2StatisticalStage::HoldoutCandidate {
                candidate_ordinal: planned,
                ..
            } if *planned == candidate_ordinal
        )
    })?;
    let result = (|| {
        let bound = execution
            .plan
            .candidate_bounds
            .get(usize::try_from(candidate_ordinal).map_err(|_| DiagError::ResourceLimit)?)
            .ok_or(DiagError::InvalidInput)?;
        report.validate()?;
        binding.validate()?;
        validate_similarity_value(&value)?;
        if bound.value_id != value.value_id
            || bound.value_content_id != value.value_content_id
            || bound.performance_id.as_ref() != Some(&value.performance_id)
            || bound.value_source_fingerprint != value.source_fingerprint
            || bound.report_fingerprint.as_deref()
                != Some(report.deterministic_fingerprint.as_str())
            || bound.binding_fingerprint.as_deref()
                != Some(binding.deterministic_fingerprint.as_str())
            || bound.test_declaration_fingerprint != binding.test_declaration_fingerprint
            || binding.strict_report_fingerprint != report.deterministic_fingerprint
            || binding.factor_panel_fingerprint != value.factor_panel_fingerprint
            || binding.participation_mask_fingerprint != value.participation_mask_fingerprint
        {
            return Err(DiagError::InvalidInput);
        }
        let attempt = derive_holdout_attempt_from_bound(
            &execution.plan.family_id,
            &bound.value_content_id,
            report,
            &binding,
        )?;
        if attempt.id != bound.expected_attempt_id {
            return Err(DiagError::InvalidInput);
        }
        let (performance, report_fp, binding_fp) = bound.complete_provenance()?;
        let actual = bound.holdout_owner_fingerprint(&allocation.stage)?;
        Ok((
            W2HoldoutCompletion {
                resource_plan_fingerprint: execution.plan.deterministic_fingerprint.clone(),
                candidate_ordinal,
                candidate_id: bound.candidate_id.clone(),
                release_id: bound.release_id.clone(),
                value_id: bound.value_id.clone(),
                performance_id: performance.clone(),
                report_fingerprint: report_fp.into(),
                binding_fingerprint: binding_fp.into(),
                test_declaration_fingerprint: bound.test_declaration_fingerprint.clone(),
                value,
                strict_binding: binding,
                attempt,
                holdout_receipt_fingerprint: String::new(),
            },
            actual,
        ))
    })();
    match result {
        Ok((mut completion, actual)) => {
            let receipt = execution.finish_stage(allocation, actual)?;
            completion.holdout_receipt_fingerprint = receipt.deterministic_fingerprint.clone();
            Ok(HoldoutAttemptOutput {
                completion,
                resource_receipt: receipt,
            })
        }
        Err(error) => {
            execution.poison();
            Err(error)
        }
    }
}

fn derive_holdout_attempt_inner(
    execution: &W2ResourceExecution,
    input: HoldoutAttemptInput<'_>,
    allocation: &W2StageAllocation,
) -> Result<(W2HoldoutCompletion, String), DiagError> {
    input.report.validate()?;
    input.binding.validate()?;
    validate_similarity_value(&input.value)?;
    let candidate_ordinal = match &allocation.stage {
        W2StatisticalStage::HoldoutCandidate {
            candidate_ordinal,
            candidate_id,
        } if candidate_id == &input.candidate.id => *candidate_ordinal,
        _ => return Err(DiagError::InvalidInput),
    };
    let bound = execution
        .plan
        .candidate_bounds
        .get(usize::try_from(candidate_ordinal).map_err(|_| DiagError::ResourceLimit)?)
        .ok_or(DiagError::InvalidInput)?;
    if bound.candidate_id != input.candidate.id
        || bound.release_id != input.candidate.release_id
        || bound.value_id != input.value.value_id
        || bound.value_content_id != input.value.value_content_id
        || bound.performance_id.as_ref() != Some(&input.value.performance_id)
        || bound.value_source_fingerprint != input.value.source_fingerprint
        || bound.report_fingerprint.as_deref()
            != Some(input.report.deterministic_fingerprint.as_str())
        || bound.binding_fingerprint.as_deref()
            != Some(input.binding.deterministic_fingerprint.as_str())
        || bound.test_declaration_fingerprint != input.binding.test_declaration_fingerprint
        || input.binding.strict_report_fingerprint != input.report.deterministic_fingerprint
        || input.binding.factor_panel_fingerprint != input.value.factor_panel_fingerprint
        || input.binding.participation_mask_fingerprint
            != input.value.participation_mask_fingerprint
        || input.binding.label.panel.dates != input.value.dates
        || input.binding.label.panel.instruments != input.value.instruments
    {
        return Err(DiagError::InvalidInput);
    }
    let attempt = derive_holdout_attempt_from_bound(
        &execution.plan.family_id,
        &input.value.value_content_id,
        input.report,
        &input.binding,
    )?;
    if attempt.id != bound.expected_attempt_id {
        return Err(DiagError::InvalidInput);
    }
    let actual_input_fingerprint = stage_actual_fingerprint(
        &allocation.stage,
        &[
            input.candidate.id.as_str(),
            input.candidate.release_id.as_str(),
            input.value.value_id.as_str(),
            input.value.value_content_id.as_str(),
            input.value.performance_id.as_str(),
            input.report.deterministic_fingerprint.as_str(),
            input.binding.deterministic_fingerprint.as_str(),
        ],
    )?;
    Ok((
        W2HoldoutCompletion {
            resource_plan_fingerprint: execution.plan.deterministic_fingerprint.clone(),
            candidate_ordinal,
            candidate_id: input.candidate.id,
            release_id: input.candidate.release_id,
            value_id: input.value.value_id.clone(),
            performance_id: input.value.performance_id.clone(),
            report_fingerprint: input.report.deterministic_fingerprint.clone(),
            binding_fingerprint: input.binding.deterministic_fingerprint.clone(),
            test_declaration_fingerprint: input.binding.test_declaration_fingerprint.clone(),
            value: input.value,
            strict_binding: input.binding,
            attempt,
            holdout_receipt_fingerprint: String::new(),
        },
        actual_input_fingerprint,
    ))
}

fn derive_holdout_attempt_from_bound(
    family_id: &HypothesisFamilyId,
    value_content_id: &FactorValueContentId,
    report: &StrictFactorTestReport,
    binding: &StrictFactorTestBinding,
) -> Result<HypothesisAttempt, DiagError> {
    report.validate()?;
    binding.validate()?;
    if binding.strict_report_fingerprint != report.deterministic_fingerprint
        || binding.label.source_input_version != report.label_input_version
        || binding.label.caliber != report.label_caliber
        || binding.label.panel.dates != report.factor_input_version.dates
    {
        return Err(DiagError::InvalidInput);
    }
    let rank_ic = match &report.rank_ic {
        EvidenceState::Evaluated { value } => value,
        _ => return Err(DiagError::InvalidInput),
    };
    let chronology = match &report.chronology {
        EvidenceState::Evaluated { value } => value,
        _ => return Err(DiagError::InvalidInput),
    };
    let states = holdout_rank_ic_states(rank_ic.series.as_slice(), chronology)?;
    let calendar_fingerprint = report
        .factor_input_version
        .calendar
        .content_fingerprint
        .clone();
    if calendar_fingerprint != report.label_input_version.calendar.content_fingerprint {
        return Err(DiagError::InvalidInput);
    }
    let holdout = holdout_inference_from_states(
        states,
        &calendar_fingerprint,
        report.inference.declaration.measured_observation_lag,
        false,
        true,
    )?;
    if holdout.inference.declaration != report.inference.declaration {
        return Err(DiagError::InvalidInput);
    }
    HypothesisAttempt::derive(
        family_id.clone(),
        value_content_id.clone(),
        binding.label.source_payload_fingerprint.clone(),
        binding.test_declaration_fingerprint.clone(),
        holdout,
    )
}

pub fn test_factor_cohort(
    execution: &mut W2ResourceExecution,
    input: CohortTestInput,
) -> Result<CohortTestOutput, DiagError> {
    if !is_eager_memory_formula(&execution.plan.formula_version) {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    let allocation = execution
        .begin_matching_stage(|stage| matches!(stage, W2StatisticalStage::CohortStatistics))?;
    let result = test_factor_cohort_inner(execution, input, &allocation);
    match result {
        Ok((mut output, actual_input_fingerprint)) => {
            let receipt = execution.finish_stage(allocation, actual_input_fingerprint)?;
            output.resource_receipt = receipt;
            if let Err(error) = execution.record_cohort_outputs(&output) {
                execution.poison();
                return Err(error);
            }
            Ok(output)
        }
        Err(error) => {
            execution.poison();
            Err(error)
        }
    }
}

pub struct CohortTestOutput<S = W2SelectedSimilarityCandidate> {
    pub multiple_testing: MultipleTestingSnapshot,
    pub new_attempts: Vec<HypothesisAttempt>,
    pub out_of_sample_entries: Vec<OutOfSampleLedgerEntry>,
    pub finalized_links: Vec<CohortAttemptLink>,
    pub selected_similarity_candidates: Vec<S>,
    pub resource_receipt: W2StageReceipt,
}

pub struct PolicyRevisionTestInput {
    pub family: FactorFamily,
    pub prior_policy: FactorFamilyPolicy,
    pub revised_policy: FactorFamilyPolicy,
    pub prior_attempts: Vec<HypothesisAttempt>,
    pub prior_out_of_sample_entries: Vec<OutOfSampleLedgerEntry>,
}

pub struct PolicyRevisionTestOutput {
    pub multiple_testing: MultipleTestingSnapshot,
    pub resource_receipt: W2StageReceipt,
}

pub fn test_factor_policy_revision(
    execution: &mut W2ResourceExecution,
    input: PolicyRevisionTestInput,
) -> Result<PolicyRevisionTestOutput, DiagError> {
    let allocation = execution
        .begin_matching_stage(|stage| matches!(stage, W2StatisticalStage::PolicyRevision))?;
    let result = (|| {
        input.family.validate()?;
        input.prior_policy.validate_shape()?;
        input.revised_policy.validate_shape()?;
        if input.prior_policy.family_id != input.family.id
            || input.revised_policy.family_id != input.family.id
            || input.revised_policy.revision != input.prior_policy.revision + 1
            || input.revised_policy.supersedes.as_ref() != Some(&input.prior_policy.id)
            || input.family.id != execution.plan.family_id
            || !matches!(
                &execution.plan.trigger,
                W2ResourceTrigger::PolicyRevision {
                    prior_policy_id,
                    revised_policy_id,
                } if prior_policy_id == &input.prior_policy.id
                    && revised_policy_id == &input.revised_policy.id
            )
        {
            return Err(DiagError::InvalidInput);
        }
        if !input
            .prior_attempts
            .iter()
            .map(|attempt| &attempt.id)
            .eq(&execution.plan.ledger_bound.ordered_prior_attempt_ids)
            || !execution
                .plan
                .ledger_bound
                .ordered_prior_link_ids
                .is_empty()
            || !input
                .prior_out_of_sample_entries
                .iter()
                .map(|entry| &entry.id)
                .eq(&execution.plan.ledger_bound.ordered_prior_oos_entry_ids)
        {
            return Err(DiagError::InvalidInput);
        }
        let ledger = canonical_attempt_refs(&input.prior_attempts, &[])?;
        let snapshot = multiple_testing_snapshot(
            &input.family,
            &input.revised_policy,
            MultipleTestingTrigger::PolicyRevision(input.revised_policy.id.clone()),
            &ledger,
            &[],
            &input.prior_out_of_sample_entries,
            None,
        )?;
        let actual = stage_actual_fingerprint(
            &allocation.stage,
            &[
                input.family.id.as_str(),
                input.prior_policy.id.as_str(),
                input.revised_policy.id.as_str(),
                execution
                    .plan
                    .ledger_bound
                    .prior_attempt_set_fingerprint
                    .as_str(),
                execution
                    .plan
                    .ledger_bound
                    .prior_oos_set_fingerprint
                    .as_str(),
                snapshot.deterministic_fingerprint.as_str(),
            ],
        )?;
        Ok((snapshot, actual))
    })();
    match result {
        Ok((multiple_testing, actual)) => {
            let resource_receipt = execution.finish_stage(allocation, actual)?;
            if let Err(error) =
                execution.record_policy_outputs(&input.revised_policy.id, &multiple_testing)
            {
                execution.poison();
                return Err(error);
            }
            Ok(PolicyRevisionTestOutput {
                resource_receipt,
                multiple_testing,
            })
        }
        Err(error) => {
            execution.poison();
            Err(error)
        }
    }
}

impl SimilaritySnapshot {
    fn derive(
        family_id: HypothesisFamilyId,
        cohort_id: CohortId,
        similarity_measurement_fingerprint: String,
        selected_candidate_and_current_peer_eligibility_fingerprint: String,
        mut pairs: Vec<SimilarityPair>,
    ) -> Result<Self, DiagError> {
        validate_sha256(&similarity_measurement_fingerprint)?;
        validate_sha256(&selected_candidate_and_current_peer_eligibility_fingerprint)?;
        for pair in &pairs {
            validate_similarity_pair(pair)?;
        }
        pairs.sort_unstable_by(|left, right| similarity_key(left).cmp(&similarity_key(right)));
        if pairs
            .windows(2)
            .any(|pair| similarity_key(&pair[0]) == similarity_key(&pair[1]))
        {
            return Err(DiagError::InvalidInput);
        }
        let mut id = CanonicalDigest::domain(b"alfars.similarity-snapshot\0");
        id.string(family_id.as_str())?;
        id.string(cohort_id.as_str())?;
        id.string(&similarity_measurement_fingerprint)?;
        id.string(&selected_candidate_and_current_peer_eligibility_fingerprint)?;
        let mut value = Self {
            format_version: FORMAT_VERSION,
            id: SimilaritySnapshotId::parse(id.finish())?,
            family_id,
            cohort_id,
            similarity_measurement_fingerprint,
            selected_candidate_and_current_peer_eligibility_fingerprint,
            pairs,
            deterministic_fingerprint: String::new(),
        };
        value.deterministic_fingerprint =
            complete_payload_fingerprint(b"alfars.similarity-snapshot-payload\0", &value)?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        if self.format_version != FORMAT_VERSION
            || self
                != &Self::derive(
                    self.family_id.clone(),
                    self.cohort_id.clone(),
                    self.similarity_measurement_fingerprint.clone(),
                    self.selected_candidate_and_current_peer_eligibility_fingerprint
                        .clone(),
                    self.pairs.clone(),
                )?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

pub fn measure_factor_similarity(
    execution: &mut W2ResourceExecution,
    input: SimilarityInput,
) -> Result<SimilarityMeasurementOutput, DiagError> {
    if !is_eager_memory_formula(&execution.plan.formula_version) {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    let allocation = execution
        .begin_matching_stage(|stage| matches!(stage, W2StatisticalStage::SimilarityMeasurement))?;
    let result = measure_factor_similarity_inner(execution, input, &allocation);
    match result {
        Ok((measurement, actual)) => {
            let resource_receipt = execution.finish_stage(allocation, actual)?;
            if let Err(error) = execution.record_similarity_output(&measurement) {
                execution.poison();
                return Err(error);
            }
            Ok(SimilarityMeasurementOutput {
                resource_receipt,
                measurement,
            })
        }
        Err(error) => {
            execution.poison();
            Err(error)
        }
    }
}

fn measure_factor_similarity_inner(
    execution: &W2ResourceExecution,
    input: SimilarityInput,
    allocation: &W2StageAllocation,
) -> Result<(SimilarityMeasurementSet, String), DiagError> {
    input.family.validate()?;
    input.cohort.validate_shape()?;
    validate_sha256(&input.multiple_testing.deterministic_fingerprint)?;
    validate_canonical_text(&input.code_git_hash)?;
    let (planned_cohort_id, planned_policy_id, planned_window, planned_inference) =
        match &execution.plan.trigger {
            W2ResourceTrigger::Cohort {
                cohort_id,
                policy_id,
                reference_window,
                inference_declaration,
            } => (
                cohort_id,
                policy_id,
                reference_window,
                inference_declaration,
            ),
            W2ResourceTrigger::PolicyRevision { .. } => return Err(DiagError::InvalidInput),
        };
    let (has_selected_new, _) = execution
        .plan
        .selected_new_representative_set_fingerprint(&input.multiple_testing)?;
    if input.family.id != execution.plan.family_id
        || input.cohort.family_id != input.family.id
        || &input.cohort.id != planned_cohort_id
        || &input.cohort.submitted_policy_id != planned_policy_id
        || input.multiple_testing.family_id != input.family.id
        || input.multiple_testing.policy_id != input.cohort.submitted_policy_id
        || &input.reference_window != planned_window
        || &input.inference_declaration != planned_inference
        || input.code_git_hash != execution.plan.code_git_hash
        || input.reference_window.start > input.reference_window.end
        || input.inference_declaration.method.trim().is_empty()
        || !has_selected_new
    {
        return Err(DiagError::InvalidInput);
    }
    if input.candidates.is_empty() {
        return Err(DiagError::InvalidInput);
    }
    let mut selected_candidate_index = 0_usize;
    for bound in &execution.plan.candidate_bounds {
        if execution
            .plan
            .alias_declarations
            .iter()
            .any(|alias| alias.candidate_ordinal == bound.candidate_ordinal)
            || !input.multiple_testing.hypotheses.iter().any(|hypothesis| {
                hypothesis.selected && hypothesis.attempt_id == bound.expected_attempt_id
            })
        {
            continue;
        }
        let candidate = input
            .candidates
            .get(selected_candidate_index)
            .ok_or(DiagError::InvalidInput)?;
        if candidate.resource_plan_fingerprint != execution.plan.deterministic_fingerprint
            || candidate.candidate_id != bound.candidate_id
            || candidate.attempt.id != bound.expected_attempt_id
            || candidate.value.value_id != bound.value_id
            || candidate.value.value_content_id != bound.value_content_id
            || Some(&candidate.value.performance_id) != bound.performance_id.as_ref()
            || candidate.value.factor_panel_fingerprint != bound.factor_panel_fingerprint
            || candidate.value.participation_mask_fingerprint
                != bound.participation_mask_fingerprint
            || candidate.value.source_fingerprint != bound.value_source_fingerprint
            || Some(candidate.strict_binding.deterministic_fingerprint.as_str())
                != bound.binding_fingerprint.as_deref()
            || checked_u64(candidate.value.dates.len())? != bound.date_count
            || checked_u64(candidate.value.instruments.len())? != bound.instrument_count
            || checked_u64(candidate.value.values.len())? != bound.value_cell_count
        {
            return Err(DiagError::InvalidInput);
        }
        selected_candidate_index = selected_candidate_index
            .checked_add(1)
            .ok_or(DiagError::ResourceLimit)?;
    }
    if selected_candidate_index != input.candidates.len()
        || input.peers.len() != execution.plan.peer_bounds.len()
    {
        return Err(DiagError::InvalidInput);
    }
    for (peer, bound) in input.peers.iter().zip(&execution.plan.peer_bounds) {
        if peer.release_id != bound.release_id
            || peer.value.value_id != bound.value_id
            || peer.value.value_content_id != bound.value_content_id
            || peer.value.performance_id != bound.performance_id
            || peer.value.research_scope_id != bound.research_scope_id
            || peer.value.source_fingerprint != bound.value_source_fingerprint
            || checked_u64(peer.value.dates.len())? != bound.date_count
            || checked_u64(peer.value.instruments.len())? != bound.instrument_count
            || checked_u64(peer.value.values.len())? != bound.value_cell_count
        {
            return Err(DiagError::InvalidInput);
        }
    }
    let pair_capacity = input
        .candidates
        .len()
        .checked_mul(input.peers.len())
        .and_then(|count| count.checked_mul(SIMILARITY_METHOD_COUNT))
        .ok_or(DiagError::ResourceLimit)?;
    let mut pairs = Vec::new();
    pairs
        .try_reserve_exact(pair_capacity)
        .map_err(|_| DiagError::ResourceLimit)?;
    for candidate in &input.candidates {
        candidate.attempt.validate()?;
        candidate.strict_binding.validate()?;
        candidate.finalized_link.validate()?;
        validate_similarity_value(&candidate.value)?;
        validate_similarity_label(&candidate.strict_binding.label)?;
        if candidate.resource_plan_fingerprint != execution.plan.deterministic_fingerprint
            || candidate.finalized_link.cohort_id != input.cohort.id
            || candidate.finalized_link.candidate_id != candidate.candidate_id
            || candidate.finalized_link.attempt_id != candidate.attempt.id
            || candidate.finalized_link.value_id != candidate.value.value_id
            || candidate.finalized_link.exact_alias_basis.is_some()
            || candidate.strict_binding.factor_panel_fingerprint
                != candidate.value.factor_panel_fingerprint
            || candidate.strict_binding.participation_mask_fingerprint
                != candidate.value.participation_mask_fingerprint
        {
            return Err(DiagError::InvalidInput);
        }
        for peer in &input.peers {
            append_similarity_pairs(
                &input.family,
                candidate,
                peer,
                input.reference_window,
                &input.inference_declaration,
                &input.code_git_hash,
                &mut pairs,
            )?;
        }
    }
    let measurement = SimilarityMeasurementSet::derive(
        input.family.id,
        input.cohort.id,
        input.multiple_testing.id,
        input.multiple_testing.deterministic_fingerprint,
        input.reference_window,
        pairs,
    )?;
    let actual = stage_actual_fingerprint(
        &allocation.stage,
        &[
            measurement.family_id.as_str(),
            measurement.cohort_id.as_str(),
            measurement.multiple_testing_snapshot_id.as_str(),
            measurement.deterministic_fingerprint.as_str(),
        ],
    )?;
    Ok((measurement, actual))
}

#[allow(clippy::too_many_arguments)]
fn append_similarity_pairs(
    family: &FactorFamily,
    candidate: &W2SelectedSimilarityCandidate,
    peer: &PeerSimilarityInput,
    reference_window: DateRange,
    inference_declaration: &InferenceDeclaration,
    code_git_hash: &str,
    pairs: &mut Vec<SimilarityPair>,
) -> Result<(), DiagError> {
    validate_similarity_value(&peer.value)?;
    if peer.value.research_scope_id != family.research_scope_id
        || candidate.value.research_scope_id != family.research_scope_id
        || peer.value.value_id == candidate.value.value_id
    {
        return Err(DiagError::InvalidInput);
    }
    let aligned = align_similarity_cells(
        &candidate.value,
        &peer.value,
        &candidate.strict_binding.label,
        reference_window,
    )?;
    let mut correlation_cells = Vec::new();
    correlation_cells
        .try_reserve_exact(aligned.value.cells.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    correlation_cells.extend(
        aligned
            .value
            .cells
            .iter()
            .map(|cell| (cell.left, cell.right)),
    );
    let (storage_left_value_id, storage_right_value_id) =
        if candidate.value.value_id < peer.value.value_id {
            (
                candidate.value.value_id.clone(),
                peer.value.value_id.clone(),
            )
        } else {
            (
                peer.value.value_id.clone(),
                candidate.value.value_id.clone(),
            )
        };
    for method in [
        SimilarityMethod::PearsonValue,
        SimilarityMethod::SpearmanValue,
    ] {
        let result = correlation_result(&correlation_cells, method)?;
        pairs.push(SimilarityPair {
            candidate_id: candidate.candidate_id.clone(),
            candidate_attempt_id: candidate.attempt.id.clone(),
            candidate_link_id: candidate.finalized_link.id.clone(),
            candidate_value_id: candidate.value.value_id.clone(),
            peer_release_id: peer.release_id.clone(),
            peer_value_id: peer.value.value_id.clone(),
            storage_left_value_id: storage_left_value_id.clone(),
            storage_right_value_id: storage_right_value_id.clone(),
            method,
            reference_window,
            common_dates_fingerprint: aligned.value.common_dates_fingerprint.clone(),
            common_instruments_fingerprint: aligned.value.common_instruments_fingerprint.clone(),
            common_cell_mask_fingerprint: aligned.value.common_cell_mask_fingerprint.clone(),
            candidate_label_fingerprint: candidate
                .strict_binding
                .label
                .deterministic_fingerprint
                .clone(),
            code_git_hash: code_git_hash.to_string(),
            pair_count: correlation_cells.len(),
            coverage: coverage(correlation_cells.len(), aligned.value.total_cells)?,
            result,
        });
    }
    let (pair_count, result) =
        residual_rank_ic_result(&aligned.residual.cells, inference_declaration)?;
    pairs.push(SimilarityPair {
        candidate_id: candidate.candidate_id.clone(),
        candidate_attempt_id: candidate.attempt.id.clone(),
        candidate_link_id: candidate.finalized_link.id.clone(),
        candidate_value_id: candidate.value.value_id.clone(),
        peer_release_id: peer.release_id.clone(),
        peer_value_id: peer.value.value_id.clone(),
        storage_left_value_id,
        storage_right_value_id,
        method: SimilarityMethod::ResidualRankIc,
        reference_window,
        common_dates_fingerprint: aligned.residual.common_dates_fingerprint,
        common_instruments_fingerprint: aligned.residual.common_instruments_fingerprint,
        common_cell_mask_fingerprint: aligned.residual.common_cell_mask_fingerprint,
        candidate_label_fingerprint: candidate
            .strict_binding
            .label
            .deterministic_fingerprint
            .clone(),
        code_git_hash: code_git_hash.to_string(),
        pair_count,
        coverage: coverage(pair_count, aligned.residual.total_cells)?,
        result,
    });
    Ok(())
}

impl SimilarityMeasurementSet {
    fn derive(
        family_id: HypothesisFamilyId,
        cohort_id: CohortId,
        multiple_testing_snapshot_id: MultipleTestingSnapshotId,
        multiple_testing_fingerprint: String,
        reference_window: DateRange,
        mut pairs: Vec<SimilarityPair>,
    ) -> Result<Self, DiagError> {
        validate_sha256(&multiple_testing_fingerprint)?;
        if reference_window.start > reference_window.end {
            return Err(DiagError::InvalidInput);
        }
        for pair in &pairs {
            validate_similarity_pair(pair)?;
        }
        pairs.sort_unstable_by(|left, right| similarity_key(left).cmp(&similarity_key(right)));
        if pairs
            .windows(2)
            .any(|window| similarity_key(&window[0]) == similarity_key(&window[1]))
        {
            return Err(DiagError::InvalidInput);
        }
        let mut value = Self {
            format_version: FORMAT_VERSION,
            family_id,
            cohort_id,
            multiple_testing_snapshot_id,
            multiple_testing_fingerprint,
            reference_window,
            pairs,
            deterministic_fingerprint: String::new(),
        };
        let payload = canonical_wire(&value)?;
        value.deterministic_fingerprint =
            domain_payload_fingerprint(b"alfars.similarity-measurement-payload\0", &payload)?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        validate_sha256(&self.multiple_testing_fingerprint)?;
        for pair in &self.pairs {
            validate_similarity_pair(pair)?;
        }
        #[derive(Serialize)]
        struct UnsignedMeasurement<'a> {
            format_version: u16,
            family_id: &'a HypothesisFamilyId,
            cohort_id: &'a CohortId,
            multiple_testing_snapshot_id: &'a MultipleTestingSnapshotId,
            multiple_testing_fingerprint: &'a str,
            reference_window: DateRange,
            pairs: &'a [SimilarityPair],
            deterministic_fingerprint: &'static str,
        }
        if self.format_version != FORMAT_VERSION
            || self.reference_window.start > self.reference_window.end
            || self
                .pairs
                .windows(2)
                .any(|window| similarity_key(&window[0]) >= similarity_key(&window[1]))
            || self.deterministic_fingerprint
                != complete_payload_fingerprint(
                    b"alfars.similarity-measurement-payload\0",
                    &UnsignedMeasurement {
                        format_version: self.format_version,
                        family_id: &self.family_id,
                        cohort_id: &self.cohort_id,
                        multiple_testing_snapshot_id: &self.multiple_testing_snapshot_id,
                        multiple_testing_fingerprint: &self.multiple_testing_fingerprint,
                        reference_window: self.reference_window,
                        pairs: &self.pairs,
                        deterministic_fingerprint: "",
                    },
                )?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

impl W2ExactAliasDeclaration {
    pub fn candidate_ordinal(&self) -> u32 {
        self.candidate_ordinal
    }

    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    #[allow(clippy::too_many_arguments)]
    fn derive(
        candidate_ordinal: u32,
        candidate_id: FactorCandidateId,
        release_id: FactorReleaseId,
        value_id: FactorValueId,
        performance_id: Option<PerformanceSnapshotId>,
        representative_candidate_id: FactorCandidateId,
        representative_release_id: FactorReleaseId,
        representative_value_id: FactorValueId,
        representative_performance_id: Option<PerformanceSnapshotId>,
        expected_attempt_id: HypothesisAttemptId,
        representative: W2AliasRepresentative,
        basis: ExactDuplicateBasis,
        phase_one_incomplete_fingerprint: Option<String>,
        representative_incomplete_fingerprint: Option<String>,
    ) -> Result<Self, DiagError> {
        if candidate_id == representative_candidate_id {
            return Err(DiagError::InvalidInput);
        }
        let mut value = Self {
            candidate_ordinal,
            candidate_id,
            release_id,
            value_id,
            performance_id,
            representative_candidate_id,
            representative_release_id,
            representative_value_id,
            representative_performance_id,
            expected_attempt_id,
            representative,
            basis,
            deterministic_fingerprint: String::new(),
            phase_one_incomplete_fingerprint,
            representative_incomplete_fingerprint,
        };
        let payload = canonical_wire(&value)?;
        value.deterministic_fingerprint =
            domain_payload_fingerprint(b"alfars.w2-exact-alias-declaration\0", &payload)?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), DiagError> {
        for (performance, incomplete) in [
            (&self.performance_id, &self.phase_one_incomplete_fingerprint),
            (
                &self.representative_performance_id,
                &self.representative_incomplete_fingerprint,
            ),
        ] {
            match (performance, incomplete) {
                (Some(_), None) => {}
                (None, Some(fingerprint)) => validate_sha256(fingerprint)?,
                _ => return Err(DiagError::InvalidInput),
            }
        }
        let expected = Self::derive(
            self.candidate_ordinal,
            self.candidate_id.clone(),
            self.release_id.clone(),
            self.value_id.clone(),
            self.performance_id.clone(),
            self.representative_candidate_id.clone(),
            self.representative_release_id.clone(),
            self.representative_value_id.clone(),
            self.representative_performance_id.clone(),
            self.expected_attempt_id.clone(),
            self.representative.clone(),
            self.basis,
            self.phase_one_incomplete_fingerprint.clone(),
            self.representative_incomplete_fingerprint.clone(),
        )?;
        if expected != *self {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

pub fn plan_w2_cohort_resources(
    input: &W2CohortResourcePlanInput<'_>,
) -> Result<W2StatisticalResourcePlan, DiagError> {
    if input.max_task_allocation_bytes == 0 {
        return Err(DiagError::ResourceLimit);
    }
    let preflight_input_bytes = cohort_preflight_input_bytes(input)?;
    input.family.validate()?;
    input.family_alias.validate()?;
    input.policy.validate_shape()?;
    input.cohort.validate(input.family, input.policy)?;
    canonical_text(input.code_git_hash.to_string())?;
    if input.family_alias.family_id != input.family.id
        || input.ordered_potential_candidates.len() != input.cohort.ordered_candidate_ids.len()
        || input.reference_window.start > input.reference_window.end
        || input.inference_declaration.method.trim().is_empty()
    {
        return Err(DiagError::InvalidInput);
    }
    validate_prior_rosters(
        input.family,
        input.prior_attempts,
        input.prior_links,
        input.prior_out_of_sample_entries,
    )?;

    let mut candidate_bounds = Vec::new();
    candidate_bounds
        .try_reserve_exact(input.ordered_potential_candidates.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    for (ordinal, candidate_input) in input.ordered_potential_candidates.iter().enumerate() {
        candidate_input
            .candidate
            .validate()
            .map_err(|_| DiagError::InvalidInput)?;
        candidate_input.report.validate()?;
        candidate_input.binding.validate()?;
        validate_similarity_value(candidate_input.value)?;
        let release_bytes = candidate_input
            .release
            .encode_canonical()
            .map_err(|_| DiagError::InvalidInput)?;
        let failed_join = [
            (
                "candidate order",
                input.cohort.ordered_candidate_ids[ordinal] == candidate_input.candidate.id,
            ),
            (
                "candidate release",
                candidate_input.candidate.release_id == candidate_input.release.release.id,
            ),
            (
                "value content",
                candidate_input.value_content_id == &candidate_input.value.value_content_id,
            ),
            (
                "research scope",
                candidate_input.value.research_scope_id == input.family.research_scope_id,
            ),
            (
                "strict report",
                candidate_input.binding.strict_report_fingerprint
                    == candidate_input.report.deterministic_fingerprint,
            ),
            (
                "factor panel",
                candidate_input.binding.factor_panel_fingerprint
                    == candidate_input.value.factor_panel_fingerprint,
            ),
            (
                "participation mask",
                candidate_input.binding.participation_mask_fingerprint
                    == candidate_input.value.participation_mask_fingerprint,
            ),
            (
                "test declaration",
                candidate_input.binding.test_declaration_fingerprint
                    == input.cohort.test_declaration_fingerprint,
            ),
        ]
        .into_iter()
        .find_map(|(name, valid)| (!valid).then_some(name));
        if let Some(name) = failed_join {
            let _ = (ordinal, name);
            return Err(DiagError::InvalidInput);
        }
        let expected_attempt = derive_holdout_attempt_from_bound(
            &input.family.id,
            candidate_input.value_content_id,
            candidate_input.report,
            candidate_input.binding,
        )?;
        let dated_rank_ic_count = match &candidate_input.report.rank_ic {
            EvidenceState::Evaluated { value } => value.series.len(),
            _ => return Err(DiagError::InvalidInput),
        };
        candidate_bounds.push(W2CandidateResourceBound {
            candidate_ordinal: u32::try_from(ordinal).map_err(|_| DiagError::ResourceLimit)?,
            candidate_id: candidate_input.candidate.id.clone(),
            definition_id: candidate_input.release.definition.id.clone(),
            release_id: candidate_input.release.release.id.clone(),
            evaluation_id: candidate_input.release.release.evaluation_id.clone(),
            release_input_fingerprint: hex_sha256(&release_bytes),
            value_id: candidate_input.value.value_id.clone(),
            value_content_id: candidate_input.value.value_content_id.clone(),
            performance_id: Some(candidate_input.value.performance_id.clone()),
            report_fingerprint: Some(candidate_input.report.deterministic_fingerprint.clone()),
            binding_fingerprint: Some(candidate_input.binding.deterministic_fingerprint.clone()),
            test_declaration_fingerprint: candidate_input
                .binding
                .test_declaration_fingerprint
                .clone(),
            expected_attempt_id: expected_attempt.id,
            factor_panel_fingerprint: candidate_input.value.factor_panel_fingerprint.clone(),
            participation_mask_fingerprint: candidate_input
                .value
                .participation_mask_fingerprint
                .clone(),
            value_source_fingerprint: candidate_input.value.source_fingerprint.clone(),
            date_count: checked_u64(candidate_input.value.dates.len())?,
            instrument_count: checked_u64(candidate_input.value.instruments.len())?,
            value_cell_count: checked_u64(candidate_input.value.values.len())?,
            label_cell_count: checked_u64(candidate_input.binding.label.panel.values.len())?,
            dated_rank_ic_count: checked_u64(dated_rank_ic_count)?,
            formation_incomplete: None,
        });
    }

    let alias_declarations = derive_alias_declarations(
        &candidate_bounds,
        input.prior_attempts,
        input.prior_links,
        input.prior_out_of_sample_entries,
    )?;
    let peer_bounds = derive_peer_bounds(input.family, input.potential_peers)?;
    let ledger_bound = derive_ledger_bound(
        input.prior_attempts,
        input.prior_links,
        input.prior_out_of_sample_entries,
    )?;
    let trigger = W2ResourceTrigger::Cohort {
        cohort_id: input.cohort.id.clone(),
        policy_id: input.policy.id.clone(),
        reference_window: input.reference_window,
        inference_declaration: input.inference_declaration.clone(),
    };
    build_resource_plan(
        input.family,
        input.family_alias,
        trigger,
        candidate_bounds,
        peer_bounds,
        ledger_bound,
        alias_declarations,
        preflight_input_bytes,
        input.max_task_allocation_bytes,
        input.code_git_hash,
        "w2-statistical-memory-2",
        None,
    )
}

pub fn plan_w2_policy_resources(
    input: &W2PolicyResourcePlanInput<'_>,
) -> Result<W2StatisticalResourcePlan, DiagError> {
    if input.max_task_allocation_bytes == 0 {
        return Err(DiagError::ResourceLimit);
    }
    let preflight_input_bytes = policy_preflight_input_bytes(input)?;
    input.family.validate()?;
    input.family_alias.validate()?;
    input.prior_policy.validate_shape()?;
    input
        .revised_policy
        .validate_revision(input.prior_policy, !input.prior_attempts.is_empty())?;
    canonical_text(input.code_git_hash.to_string())?;
    if input.family_alias.family_id != input.family.id
        || input.prior_policy.family_id != input.family.id
        || input.revised_policy.family_id != input.family.id
    {
        return Err(DiagError::InvalidInput);
    }
    validate_prior_rosters(
        input.family,
        input.prior_attempts,
        &[],
        input.prior_out_of_sample_entries,
    )?;
    let ledger_bound =
        derive_ledger_bound(input.prior_attempts, &[], input.prior_out_of_sample_entries)?;
    build_resource_plan(
        input.family,
        input.family_alias,
        W2ResourceTrigger::PolicyRevision {
            prior_policy_id: input.prior_policy.id.clone(),
            revised_policy_id: input.revised_policy.id.clone(),
        },
        Vec::new(),
        Vec::new(),
        ledger_bound,
        Vec::new(),
        preflight_input_bytes,
        input.max_task_allocation_bytes,
        input.code_git_hash,
        "w2-statistical-memory-2",
        None,
    )
}

fn checked_u64(value: usize) -> Result<u64, DiagError> {
    u64::try_from(value).map_err(|_| DiagError::ResourceLimit)
}

fn add_preflight_owner<T: Serialize + ?Sized>(
    total: &mut u64,
    value: &T,
    cap: u64,
) -> Result<(), DiagError> {
    let bytes = live_bytes(value)?;
    *total = total.checked_add(bytes).ok_or(DiagError::ResourceLimit)?;
    if bytes > cap || *total > cap {
        return Err(DiagError::ResourceLimit);
    }
    Ok(())
}

fn cohort_preflight_input_bytes(input: &W2CohortResourcePlanInput<'_>) -> Result<u64, DiagError> {
    let cap = input.max_task_allocation_bytes;
    let mut total = 0_u64;
    for value in [
        live_bytes(input.family)?,
        live_bytes(input.family_alias)?,
        live_bytes(input.policy)?,
        live_bytes(input.cohort)?,
        live_bytes(&input.reference_window)?,
        live_bytes(input.inference_declaration)?,
        live_bytes(input.code_git_hash)?,
    ] {
        total = total.checked_add(value).ok_or(DiagError::ResourceLimit)?;
        if value > cap || total > cap {
            return Err(DiagError::ResourceLimit);
        }
    }
    for candidate in input.ordered_potential_candidates {
        add_preflight_owner(
            &mut total,
            &(
                candidate.candidate.format_version,
                &candidate.candidate.id,
                &candidate.candidate.release_id,
                &candidate.candidate.canonical_name,
                &candidate.candidate.sorted_tags,
            ),
            cap,
        )?;
        // Expr owns a non-serde canonical release carrier. Lab retains those
        // exact bytes beside the decoded owner, so its measured canonical
        // length is the release-input allocation counted here.
        let release_bytes = candidate
            .release
            .canonical_len()
            .map_err(|_| DiagError::InvalidInput)?;
        total = total
            .checked_add(release_bytes)
            .ok_or(DiagError::ResourceLimit)?;
        if release_bytes > cap || total > cap {
            return Err(DiagError::ResourceLimit);
        }
        add_preflight_owner(&mut total, candidate.value_content_id, cap)?;
        add_preflight_owner(&mut total, candidate.report, cap)?;
        add_preflight_owner(&mut total, candidate.binding, cap)?;
        add_preflight_owner(&mut total, candidate.value, cap)?;
    }
    add_preflight_owner(&mut total, input.prior_attempts, cap)?;
    add_preflight_owner(&mut total, input.prior_links, cap)?;
    add_preflight_owner(&mut total, input.prior_out_of_sample_entries, cap)?;
    for peer in input.potential_peers {
        add_preflight_owner(&mut total, &peer.release_id, cap)?;
        add_preflight_owner(&mut total, &peer.value, cap)?;
    }
    let derived_capacity = input
        .ordered_potential_candidates
        .len()
        .checked_mul(
            std::mem::size_of::<W2CandidateResourceBound>()
                .checked_add(std::mem::size_of::<W2ExactAliasDeclaration>())
                .ok_or(DiagError::ResourceLimit)?,
        )
        .and_then(|bytes| {
            input
                .potential_peers
                .len()
                .checked_mul(std::mem::size_of::<W2PeerResourceBound>())
                .and_then(|peer_bytes| bytes.checked_add(peer_bytes))
        })
        .ok_or(DiagError::ResourceLimit)?;
    total = total
        .checked_add(checked_u64(derived_capacity)?)
        .ok_or(DiagError::ResourceLimit)?;
    if total > cap {
        return Err(DiagError::ResourceLimit);
    }
    Ok(total)
}

fn policy_preflight_input_bytes(input: &W2PolicyResourcePlanInput<'_>) -> Result<u64, DiagError> {
    let cap = input.max_task_allocation_bytes;
    let mut total = 0_u64;
    add_preflight_owner(&mut total, input.family, cap)?;
    add_preflight_owner(&mut total, input.family_alias, cap)?;
    add_preflight_owner(&mut total, input.prior_policy, cap)?;
    add_preflight_owner(&mut total, input.revised_policy, cap)?;
    add_preflight_owner(&mut total, input.prior_attempts, cap)?;
    add_preflight_owner(&mut total, input.prior_out_of_sample_entries, cap)?;
    add_preflight_owner(&mut total, input.code_git_hash, cap)?;
    Ok(total)
}

fn validate_prior_rosters(
    family: &FactorFamily,
    attempts: &[HypothesisAttempt],
    links: &[CohortAttemptLink],
    oos: &[OutOfSampleLedgerEntry],
) -> Result<(), DiagError> {
    if attempts.windows(2).any(|pair| pair[0].id >= pair[1].id)
        || links.windows(2).any(|pair| pair[0].id >= pair[1].id)
        || oos.windows(2).any(|pair| pair[0].id >= pair[1].id)
    {
        return Err(DiagError::InvalidInput);
    }
    for attempt in attempts {
        attempt.validate()?;
        if attempt.family_id != family.id {
            return Err(DiagError::InvalidInput);
        }
    }
    for link in links {
        link.validate()?;
    }
    for entry in oos {
        entry.validate_shape()?;
        if entry.family_id != family.id {
            return Err(DiagError::InvalidInput);
        }
    }
    Ok(())
}

fn derive_peer_bounds(
    family: &FactorFamily,
    peers: &[PeerSimilarityInput],
) -> Result<Vec<W2PeerResourceBound>, DiagError> {
    let mut prior_key: Option<(&FactorReleaseId, &FactorValueId)> = None;
    let mut output = Vec::new();
    output
        .try_reserve_exact(peers.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    for peer in peers {
        validate_similarity_value(&peer.value)?;
        let key = (&peer.release_id, &peer.value.value_id);
        if prior_key.is_some_and(|prior| prior >= key)
            || peer.value.research_scope_id != family.research_scope_id
        {
            return Err(DiagError::InvalidInput);
        }
        prior_key = Some(key);
        output.push(W2PeerResourceBound {
            release_id: peer.release_id.clone(),
            value_id: peer.value.value_id.clone(),
            value_content_id: peer.value.value_content_id.clone(),
            performance_id: peer.value.performance_id.clone(),
            research_scope_id: peer.value.research_scope_id.clone(),
            value_source_fingerprint: peer.value.source_fingerprint.clone(),
            date_count: checked_u64(peer.value.dates.len())?,
            instrument_count: checked_u64(peer.value.instruments.len())?,
            value_cell_count: checked_u64(peer.value.values.len())?,
        });
    }
    Ok(output)
}

fn derive_ledger_bound(
    attempts: &[HypothesisAttempt],
    links: &[CohortAttemptLink],
    oos: &[OutOfSampleLedgerEntry],
) -> Result<W2LedgerResourceBound, DiagError> {
    let mut attempt_ids = Vec::new();
    attempt_ids
        .try_reserve_exact(attempts.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    attempt_ids.extend(attempts.iter().map(|value| value.id.clone()));
    let mut link_ids = Vec::new();
    link_ids
        .try_reserve_exact(links.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    link_ids.extend(links.iter().map(|value| value.id.clone()));
    let mut oos_ids = Vec::new();
    oos_ids
        .try_reserve_exact(oos.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    oos_ids.extend(oos.iter().map(|value| value.id.clone()));
    Ok(W2LedgerResourceBound {
        prior_attempt_set_fingerprint: id_set_fingerprint(
            b"alfars.w2-prior-attempt-set\0",
            attempt_ids.iter().map(HypothesisAttemptId::as_str),
        )?,
        ordered_prior_attempt_ids: attempt_ids,
        prior_link_set_fingerprint: id_set_fingerprint(
            b"alfars.w2-prior-link-set\0",
            link_ids.iter().map(CohortAttemptLinkId::as_str),
        )?,
        ordered_prior_link_ids: link_ids,
        prior_oos_set_fingerprint: id_set_fingerprint(
            b"alfars.w2-prior-oos-set\0",
            oos_ids.iter().map(OutOfSampleLedgerEntryId::as_str),
        )?,
        ordered_prior_oos_entry_ids: oos_ids,
    })
}

fn id_set_fingerprint<'a>(
    domain: &[u8],
    ids: impl Iterator<Item = &'a str>,
) -> Result<String, DiagError> {
    let mut canonical = CanonicalDigest::domain(domain);
    for id in ids {
        canonical.string(id)?;
    }
    Ok(canonical.finish())
}

fn derive_alias_declarations(
    bounds: &[W2CandidateResourceBound],
    prior_attempts: &[HypothesisAttempt],
    prior_links: &[CohortAttemptLink],
    prior_oos: &[OutOfSampleLedgerEntry],
) -> Result<Vec<W2ExactAliasDeclaration>, DiagError> {
    let mut declarations = Vec::new();
    declarations
        .try_reserve_exact(bounds.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    for (ordinal, bound) in bounds.iter().enumerate() {
        if let Some(prior_attempt) = prior_attempts
            .iter()
            .find(|attempt| attempt.id == bound.expected_attempt_id)
        {
            let representative_link = prior_links
                .iter()
                .filter(|link| link.attempt_id == prior_attempt.id)
                .min_by(|left, right| {
                    (
                        &left.candidate_id,
                        &left.release_id,
                        &left.value_id,
                        &left.performance_id,
                        &left.id,
                    )
                        .cmp(&(
                            &right.candidate_id,
                            &right.release_id,
                            &right.value_id,
                            &right.performance_id,
                            &right.id,
                        ))
                })
                .ok_or(DiagError::InvalidInput)?;
            let representative_oos = prior_oos
                .iter()
                .find(|entry| entry.id == representative_link.out_of_sample_entry_id)
                .ok_or(DiagError::InvalidInput)?;
            if representative_oos.attempt_id != prior_attempt.id {
                return Err(DiagError::InvalidInput);
            }
            declarations.push(W2ExactAliasDeclaration::derive(
                bound.candidate_ordinal,
                bound.candidate_id.clone(),
                bound.release_id.clone(),
                bound.value_id.clone(),
                bound.performance_id.clone(),
                representative_link.candidate_id.clone(),
                representative_link.release_id.clone(),
                representative_link.value_id.clone(),
                representative_link.performance_id.clone(),
                bound.expected_attempt_id.clone(),
                W2AliasRepresentative::Prior {
                    representative_link_id: representative_link.id.clone(),
                    representative_attempt_id: prior_attempt.id.clone(),
                    representative_oos_entry_id: representative_oos.id.clone(),
                },
                if representative_link.release_id == bound.release_id {
                    ExactDuplicateBasis::EvaluationSemantics
                } else {
                    ExactDuplicateBasis::ValueContentOnIdenticalPanel
                },
                bound
                    .formation_incomplete
                    .as_ref()
                    .map(|owner| owner.owner_fingerprint.clone()),
                representative_link.phase_one_incomplete_fingerprint.clone(),
            )?);
            continue;
        }
        let representative = bounds
            .iter()
            .enumerate()
            .filter(|(_, candidate)| candidate.expected_attempt_id == bound.expected_attempt_id)
            .min_by(|(_, left), (_, right)| {
                (&left.definition_id, &left.release_id, &left.candidate_id).cmp(&(
                    &right.definition_id,
                    &right.release_id,
                    &right.candidate_id,
                ))
            })
            .ok_or(DiagError::InvalidInput)?;
        if representative.0 != ordinal {
            let representative_bound = representative.1;
            declarations.push(W2ExactAliasDeclaration::derive(
                bound.candidate_ordinal,
                bound.candidate_id.clone(),
                bound.release_id.clone(),
                bound.value_id.clone(),
                bound.performance_id.clone(),
                representative_bound.candidate_id.clone(),
                representative_bound.release_id.clone(),
                representative_bound.value_id.clone(),
                representative_bound.performance_id.clone(),
                bound.expected_attempt_id.clone(),
                W2AliasRepresentative::SameCohort {
                    representative_candidate_ordinal: representative_bound.candidate_ordinal,
                },
                if bound.evaluation_id == representative_bound.evaluation_id {
                    ExactDuplicateBasis::EvaluationSemantics
                } else if bound.value_content_id == representative_bound.value_content_id {
                    ExactDuplicateBasis::ValueContentOnIdenticalPanel
                } else {
                    return Err(DiagError::InvalidInput);
                },
                bound
                    .formation_incomplete
                    .as_ref()
                    .map(|owner| owner.owner_fingerprint.clone()),
                representative_bound
                    .formation_incomplete
                    .as_ref()
                    .map(|owner| owner.owner_fingerprint.clone()),
            )?);
        }
    }
    declarations.sort_by_key(|declaration| declaration.candidate_ordinal);
    for declaration in &declarations {
        declaration.validate()?;
    }
    Ok(declarations)
}

#[allow(clippy::too_many_arguments)]
fn build_resource_plan(
    family: &FactorFamily,
    family_alias: &FactorFamilyAlias,
    trigger: W2ResourceTrigger,
    candidate_bounds: Vec<W2CandidateResourceBound>,
    peer_bounds: Vec<W2PeerResourceBound>,
    ledger_bound: W2LedgerResourceBound,
    alias_declarations: Vec<W2ExactAliasDeclaration>,
    preflight_input_bytes: u64,
    max_task_allocation_bytes: u64,
    code_git_hash: &str,
    formula_version: &str,
    streamed_allocation: Option<W2StreamedAllocationBound>,
) -> Result<W2StatisticalResourcePlan, DiagError> {
    let owner_input_fingerprint = resource_owner_input_fingerprint(
        &family.id,
        &family_alias.id,
        &family_alias.deterministic_fingerprint,
        &trigger,
        &candidate_bounds,
        &peer_bounds,
        &ledger_bound,
        &alias_declarations,
        code_git_hash,
    )?;

    let (encoding_bound, stages) = resource_layout(ResourceLayoutInput {
        formula_version,
        family_id: &family.id,
        family_alias_id: &family_alias.id,
        family_alias_fingerprint: &family_alias.deterministic_fingerprint,
        trigger: &trigger,
        candidate_bounds: &candidate_bounds,
        peer_bounds: &peer_bounds,
        ledger_bound: &ledger_bound,
        alias_declarations: &alias_declarations,
        max_task_allocation_bytes,
        owner_input_fingerprint: &owner_input_fingerprint,
        code_git_hash,
        preflight_input_bytes: Some(preflight_input_bytes),
        streamed_allocation: streamed_allocation.as_ref(),
        supplied_encoding_bound: None,
    })?;
    let mut plan = W2StatisticalResourcePlan {
        format_version: FORMAT_VERSION,
        formula_version: formula_version.to_string(),
        family_id: family.id.clone(),
        family_alias_id: family_alias.id.clone(),
        family_alias_fingerprint: family_alias.deterministic_fingerprint.clone(),
        trigger,
        owner_input_fingerprint,
        code_git_hash: code_git_hash.to_string(),
        max_task_allocation_bytes,
        candidate_bounds,
        peer_bounds,
        ledger_bound,
        alias_declarations,
        encoding_bound,
        streamed_allocation,
        stages,
        deterministic_fingerprint: String::new(),
    };
    plan.deterministic_fingerprint = plan.computed_fingerprint()?;
    plan.validate()?;
    Ok(plan)
}

#[allow(clippy::too_many_arguments)]
fn resource_owner_input_fingerprint(
    family_id: &HypothesisFamilyId,
    family_alias_id: &FamilyAliasId,
    family_alias_fingerprint: &str,
    trigger: &W2ResourceTrigger,
    candidate_bounds: &[W2CandidateResourceBound],
    peer_bounds: &[W2PeerResourceBound],
    ledger_bound: &W2LedgerResourceBound,
    alias_declarations: &[W2ExactAliasDeclaration],
    code_git_hash: &str,
) -> Result<String, DiagError> {
    let mut digest = Sha256::new();
    digest.update(b"alfars.w2-resource-plan-input\0");
    update_resource_input_digest(&mut digest, family_id)?;
    update_resource_input_digest(&mut digest, family_alias_id)?;
    update_resource_input_digest(&mut digest, family_alias_fingerprint)?;
    update_resource_input_digest(&mut digest, trigger)?;
    for bound in candidate_bounds {
        update_resource_input_digest(&mut digest, bound)?;
    }
    for bound in peer_bounds {
        update_resource_input_digest(&mut digest, bound)?;
    }
    update_resource_input_digest(&mut digest, ledger_bound)?;
    for alias in alias_declarations {
        update_resource_input_digest(&mut digest, alias)?;
    }
    update_resource_input_digest(&mut digest, code_git_hash)?;
    Ok(format!("{:x}", digest.finalize()))
}

fn update_resource_input_digest<T: Serialize + ?Sized>(
    digest: &mut Sha256,
    value: &T,
) -> Result<(), DiagError> {
    // This permanent plan-input format predates the owner-wire envelope: every
    // field is framed as u64_be(compact-json-len) || compact-json.  Keep the
    // allocation-free two-pass writer byte-identical to that original format;
    // the parity anchor below rejects accidental migration to owner-wire bytes.
    let mut counter = CountingWriter::default();
    serde_json::to_writer(&mut counter, value).map_err(|_| DiagError::InvalidInput)?;
    digest.update(counter.len.to_be_bytes());
    serde_json::to_writer(DigestWriter(digest), value).map_err(|_| DiagError::InvalidInput)?;
    Ok(())
}

struct ResourceLayoutInput<'a> {
    formula_version: &'a str,
    family_id: &'a HypothesisFamilyId,
    family_alias_id: &'a FamilyAliasId,
    family_alias_fingerprint: &'a str,
    trigger: &'a W2ResourceTrigger,
    candidate_bounds: &'a [W2CandidateResourceBound],
    peer_bounds: &'a [W2PeerResourceBound],
    ledger_bound: &'a W2LedgerResourceBound,
    alias_declarations: &'a [W2ExactAliasDeclaration],
    max_task_allocation_bytes: u64,
    owner_input_fingerprint: &'a str,
    code_git_hash: &'a str,
    preflight_input_bytes: Option<u64>,
    streamed_allocation: Option<&'a W2StreamedAllocationBound>,
    supplied_encoding_bound: Option<&'a W2EncodingResourceBound>,
}

struct PlannedOwnerBindingSequence<'a>(&'a [(String, u64)]);

impl Serialize for PlannedOwnerBindingSequence<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let len = self.0.iter().try_fold(0_usize, |total, (kind, count)| {
            if kind == "w2-statistical-resource-plan" || kind == "w2-statistical-run" {
                Some(total)
            } else {
                total.checked_add(usize::try_from(*count).ok()?)
            }
        });
        let len = len.ok_or_else(|| serde::ser::Error::custom("owner binding count overflow"))?;
        let mut sequence = serializer.serialize_seq(Some(len))?;
        for (kind, count) in self.0 {
            if kind == "w2-statistical-resource-plan" || kind == "w2-statistical-run" {
                continue;
            }
            for _ in 0..*count {
                sequence.serialize_element(&(
                    kind.as_str(),
                    SHA256_PLACEHOLDER,
                    SHA256_PLACEHOLDER,
                ))?;
            }
        }
        sequence.end()
    }
}

struct PlannedShaSequence(usize);

impl Serialize for PlannedShaSequence {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut sequence = serializer.serialize_seq(Some(self.0))?;
        for _ in 0..self.0 {
            sequence.serialize_element(SHA256_PLACEHOLDER)?;
        }
        sequence.end()
    }
}

#[derive(Serialize)]
struct PlannedEvidenceArtifactRef<'a> {
    artifact_id: &'static str,
    artifact_kind: &'a str,
    artifact_semantic_version: &'a str,
    owner_fingerprint: &'static str,
}

#[derive(Serialize)]
struct PlannedRunOutputs<'a> {
    trigger_cohort_id: Option<&'static str>,
    revised_policy_id: Option<&'static str>,
    multiple_testing_snapshot_id: &'static str,
    multiple_testing_fingerprint: &'static str,
    ordered_attempt_ids: PlannedShaSequence,
    ordered_link_ids: PlannedShaSequence,
    ordered_oos_entry_ids: PlannedShaSequence,
    similarity_measurement_fingerprint: Option<&'static str>,
    _marker: std::marker::PhantomData<&'a ()>,
}

#[derive(Serialize)]
struct PlannedExecutionPersistentState<'a> {
    plan_arc_handle: usize,
    next_stage_index: usize,
    state: u8,
    completed_outcomes: PlannedShaSequence,
    expected_owner_sequence: Option<PlannedOwnerBindingSequence<'a>>,
    next_expected_owner: usize,
    expected_run_outputs: Option<PlannedRunOutputs<'a>>,
    prepared_resource_plan_ref: Option<PlannedEvidenceArtifactRef<'a>>,
    prepared_similarity_ref: Option<PlannedEvidenceArtifactRef<'a>>,
}

const SHA256_HEX_BYTES: u64 = 64;
const SIMILARITY_METHOD_COUNT: usize = 3;
const SHA256_PLACEHOLDER: &str = "0000000000000000000000000000000000000000000000000000000000000000";

fn bytes_for<T>(count: usize) -> Result<u64, DiagError> {
    checked_u64(
        count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(DiagError::ResourceLimit)?,
    )
}

fn add_bytes(values: impl IntoIterator<Item = u64>) -> Result<u64, DiagError> {
    values.into_iter().try_fold(0_u64, |total, value| {
        total.checked_add(value).ok_or(DiagError::ResourceLimit)
    })
}

fn max_bytes(values: impl IntoIterator<Item = u64>) -> u64 {
    values.into_iter().max().unwrap_or(0)
}

fn try_string(value: &str) -> Result<String, DiagError> {
    let mut output = String::new();
    output
        .try_reserve_exact(value.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    output.push_str(value);
    Ok(output)
}

fn owner_encoder_budget(maximum_payload_bytes: u64) -> Result<u64, DiagError> {
    maximum_payload_bytes
        .checked_add(
            alfars_core::owner_wire::canonical_owner_wire_scratch_upper_bound(
                maximum_payload_bytes,
            )?,
        )
        .ok_or(DiagError::ResourceLimit)
}

fn owner_maximum_payload(
    encoding_bound: &W2EncodingResourceBound,
    kind: &str,
) -> Result<u64, DiagError> {
    encoding_bound
        .ordered_owner_maximum_payload_bytes
        .iter()
        .find_map(|(candidate, bytes)| (candidate == kind).then_some(*bytes))
        .ok_or(DiagError::InvalidInput)
}

fn complete_owner_codec_phase<T: Serialize>(source: &T) -> Result<u64, DiagError> {
    let (_, _, encoder_peak) = alfars_core::owner_wire::canonical_owner_wire_allocation(source)?;
    live_bytes(source)?
        .checked_add(encoder_peak)
        .ok_or(DiagError::ResourceLimit)
}

fn stage_protocol_encoder_peak(stage: &W2StatisticalStage) -> Result<u64, DiagError> {
    #[derive(Serialize)]
    struct PlannedAllocation<'a> {
        stage: &'a W2StatisticalStage,
        upper_bound_input_fingerprint: &'static str,
        planned_peak_bytes: u64,
        allocation_budget_bytes: u64,
    }
    #[derive(Serialize)]
    struct PlannedReceipt<'a> {
        resource_plan_fingerprint: &'static str,
        stage: &'a W2StatisticalStage,
        upper_bound_input_fingerprint: &'static str,
        actual_input_fingerprint: &'static str,
        allocation_budget_bytes: u64,
        deterministic_fingerprint: &'static str,
    }
    #[derive(Serialize)]
    struct PlannedSkip<'a> {
        stage_ordinal: u32,
        stage: &'a W2StatisticalStage,
        reason: W2StageSkipReason,
        owner_proof_fingerprint: &'static str,
        deterministic_fingerprint: &'static str,
    }
    #[derive(Serialize)]
    struct PlannedCompletedEvidence {
        stage_ordinal: u32,
        actual_input_fingerprint: &'static str,
        receipt_fingerprint: &'static str,
    }

    let allocation = PlannedAllocation {
        stage,
        upper_bound_input_fingerprint: SHA256_PLACEHOLDER,
        planned_peak_bytes: u64::MAX,
        allocation_budget_bytes: u64::MAX,
    };
    let receipt = PlannedReceipt {
        resource_plan_fingerprint: SHA256_PLACEHOLDER,
        stage,
        upper_bound_input_fingerprint: SHA256_PLACEHOLDER,
        actual_input_fingerprint: SHA256_PLACEHOLDER,
        allocation_budget_bytes: u64::MAX,
        deterministic_fingerprint: "",
    };
    let completed = PlannedCompletedEvidence {
        stage_ordinal: u32::MAX,
        actual_input_fingerprint: SHA256_PLACEHOLDER,
        receipt_fingerprint: SHA256_PLACEHOLDER,
    };
    let skip = PlannedSkip {
        stage_ordinal: u32::MAX,
        stage,
        reason: W2StageSkipReason::ExactAlias,
        owner_proof_fingerprint: SHA256_PLACEHOLDER,
        deterministic_fingerprint: "",
    };
    let allocation_source = live_bytes(&allocation)?;
    let original_actual_input = live_bytes(SHA256_PLACEHOLDER)?;
    let receipt_encode_phase = add_bytes([
        allocation_source,
        original_actual_input,
        complete_owner_codec_phase(&receipt)?,
    ])?;
    let receipt_return_phase = add_bytes([
        allocation_source,
        live_bytes(&PlannedReceipt {
            deterministic_fingerprint: SHA256_PLACEHOLDER,
            ..receipt
        })?,
        live_bytes(&completed)?,
    ])?;
    let skip_phase = add_bytes([
        allocation_source,
        live_bytes(SHA256_PLACEHOLDER)?,
        complete_owner_codec_phase(&skip)?,
    ])?;
    Ok(receipt_encode_phase
        .max(receipt_return_phase)
        .max(skip_phase)
        .max(complete_owner_codec_phase(stage)?))
}

fn owner_semantic_version(kind: &str) -> Result<&'static str, DiagError> {
    match kind {
        "factor-family" => Ok("factor-family-1"),
        "factor-family-alias" => Ok("factor-family-alias-1"),
        "factor-family-policy" => Ok("factor-family-policy-1"),
        "factor-cohort" => Ok("factor-cohort-1"),
        "factor-hypothesis-attempt" => Ok("factor-hypothesis-attempt-1"),
        "factor-cohort-attempt-link" => Ok("factor-cohort-attempt-link-1"),
        "factor-multiple-testing-snapshot" => Ok("factor-multiple-testing-snapshot-1"),
        "factor-oos-ledger-entry" => Ok("factor-oos-ledger-entry-1"),
        "factor-similarity-measurement" => Ok("factor-similarity-measurement-1"),
        "w2-statistical-resource-plan" => Ok("w2-statistical-resource-plan-1"),
        "w2-statistical-run" => Ok("w2-statistical-run-1"),
        _ => Err(DiagError::InvalidInput),
    }
}

fn prepared_owner_protocol_peak(
    stage: &W2StatisticalStage,
    kind: &str,
    maximum_payload_bytes: u64,
) -> Result<u64, DiagError> {
    let metadata_and_payload = add_bytes([
        live_bytes(kind)?,
        live_bytes(owner_semantic_version(kind)?)?,
        live_bytes(SHA256_PLACEHOLDER)?,
        live_bytes(SHA256_PLACEHOLDER)?,
        bytes_for::<Vec<u8>>(1)?,
        maximum_payload_bytes,
        bytes_for::<usize>(1)?,
    ])?;
    let stage_actual_phase = add_bytes([
        metadata_and_payload,
        live_bytes(SHA256_PLACEHOLDER)?,
        complete_owner_codec_phase(stage)?,
    ])?;
    let receipt_phase = metadata_and_payload
        .checked_add(stage_protocol_encoder_peak(stage)?)
        .ok_or(DiagError::ResourceLimit)?;
    Ok(stage_actual_phase.max(receipt_phase))
}

fn sha_heap(count: usize) -> Result<u64, DiagError> {
    checked_u64(count)?
        .checked_mul(SHA256_HEX_BYTES)
        .ok_or(DiagError::ResourceLimit)
}

// These tuples freeze the complete-owner metadata layout at 8034b395.
// They are layout witnesses, not runtime owners or alternate wire formats.
type LegacyCohortLinkLayout = ([String; 9], u16, Option<ExactDuplicateBasis>);
type LegacySelectedCandidateLayout = (
    String,
    FactorCandidateId,
    HypothesisAttempt,
    SimilarityValuePanel,
    StrictFactorTestBinding,
    LegacyCohortLinkLayout,
);

fn is_legacy_memory_formula(formula: &str) -> bool {
    matches!(
        formula,
        "w2-statistical-memory-1" | "w2-statistical-memory-streamed-1"
    )
}

fn is_eager_memory_formula(formula: &str) -> bool {
    matches!(
        formula,
        "w2-statistical-memory-1" | "w2-statistical-memory-2"
    )
}

fn is_streamed_memory_formula(formula: &str) -> bool {
    matches!(
        formula,
        "w2-statistical-memory-streamed-1" | "w2-statistical-memory-streamed-2"
    )
}

fn legacy_runtime_metadata_allowance(plan: &W2StatisticalResourcePlan) -> Result<u64, DiagError> {
    let candidates = plan.candidate_bounds.len();
    let links = candidates
        .checked_add(plan.ledger_bound.ordered_prior_link_ids.len())
        .ok_or(DiagError::ResourceLimit)?;
    // Whole current bodies conservatively cover simultaneous plan, compact
    // candidate/completion/selected, loader, input/output and replay copies.
    add_bytes([
        bytes_for::<W2CandidateResourceBound>(
            candidates.checked_mul(8).ok_or(DiagError::ResourceLimit)?,
        )?,
        bytes_for::<W2ExactAliasDeclaration>(
            plan.alias_declarations
                .len()
                .checked_mul(4)
                .ok_or(DiagError::ResourceLimit)?,
        )?,
        bytes_for::<CohortAttemptLink>(links.checked_mul(8).ok_or(DiagError::ResourceLimit)?)?,
        bytes_for::<W2SelectedSimilarityCandidate>(
            candidates.checked_mul(4).ok_or(DiagError::ResourceLimit)?,
        )?,
    ])
}

#[cfg(test)]
pub fn verify_legacy_resource_cap(plan: &W2StatisticalResourcePlan) {
    assert!(is_legacy_memory_formula(&plan.formula_version));
    if legacy_runtime_metadata_allowance(plan).unwrap() == 0 {
        // Policy-only replay has no enlarged candidate/link bodies.
        return;
    }
    let mut tight = plan.clone();
    tight.max_task_allocation_bytes = tight
        .stages
        .iter()
        .map(|stage| stage.planned_peak_bytes)
        .max()
        .unwrap();
    tight.deterministic_fingerprint = tight.computed_fingerprint().unwrap();
    tight
        .validate()
        .expect("legacy saved-stage formula remains exact at its own peak");
    assert!(matches!(
        Arc::new(tight).begin_execution(),
        Err(DiagError::ResourceLimit)
    ));
}

fn resource_layout(
    input: ResourceLayoutInput<'_>,
) -> Result<(W2EncodingResourceBound, Vec<W2StageAllocation>), DiagError> {
    let ResourceLayoutInput {
        formula_version,
        family_id,
        family_alias_id,
        family_alias_fingerprint,
        trigger,
        candidate_bounds,
        peer_bounds,
        ledger_bound,
        alias_declarations,
        max_task_allocation_bytes,
        owner_input_fingerprint,
        code_git_hash,
        preflight_input_bytes,
        streamed_allocation,
        supplied_encoding_bound,
    } = input;
    let representative_count = candidate_bounds
        .len()
        .checked_sub(alias_declarations.len())
        .ok_or(DiagError::InvalidInput)?;
    let pair_count = candidate_bounds
        .len()
        .checked_mul(peer_bounds.len())
        .and_then(|value| value.checked_mul(SIMILARITY_METHOD_COUNT))
        .ok_or(DiagError::ResourceLimit)?;
    let ledger_count = ledger_bound
        .ordered_prior_attempt_ids
        .len()
        .checked_add(ledger_bound.ordered_prior_link_ids.len())
        .and_then(|value| value.checked_add(ledger_bound.ordered_prior_oos_entry_ids.len()))
        .ok_or(DiagError::ResourceLimit)?;
    let streamed = is_streamed_memory_formula(formula_version);
    if streamed != streamed_allocation.is_some() {
        return Err(DiagError::InvalidInput);
    }
    let total_cells = if streamed {
        add_bytes([
            candidate_bounds
                .iter()
                .map(|bound| bound.value_cell_count.max(bound.label_cell_count))
                .max()
                .unwrap_or(0),
            peer_bounds
                .iter()
                .map(|bound| bound.value_cell_count)
                .max()
                .unwrap_or(0),
        ])?
    } else {
        candidate_bounds
            .iter()
            .map(|bound| {
                bound
                    .value_cell_count
                    .checked_add(bound.label_cell_count)
                    .ok_or(DiagError::ResourceLimit)
            })
            .chain(peer_bounds.iter().map(|bound| Ok(bound.value_cell_count)))
            .try_fold(0_u64, |total, value| {
                total.checked_add(value?).ok_or(DiagError::ResourceLimit)
            })?
    };

    let cohort_trigger = matches!(trigger, W2ResourceTrigger::Cohort { .. });
    let owner_count_specs = [
        ("factor-family", 1),
        ("factor-family-alias", 1),
        ("factor-family-policy", 1),
        ("factor-cohort", u64::from(cohort_trigger)),
        (
            "factor-hypothesis-attempt",
            checked_u64(representative_count)?,
        ),
        (
            "factor-cohort-attempt-link",
            checked_u64(candidate_bounds.len())?,
        ),
        ("factor-multiple-testing-snapshot", 1),
        (
            "factor-oos-ledger-entry",
            checked_u64(representative_count)?,
        ),
        ("factor-similarity-measurement", u64::from(cohort_trigger)),
        ("w2-statistical-resource-plan", 1),
        ("w2-statistical-run", 1),
    ];
    let mut owner_kind_counts = Vec::new();
    owner_kind_counts
        .try_reserve_exact(owner_count_specs.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    for (kind, count) in owner_count_specs {
        if count != 0 {
            owner_kind_counts.push((try_string(kind)?, count));
        }
    }
    let plan_scale = checked_u64(
        candidate_bounds
            .len()
            .checked_add(peer_bounds.len())
            .and_then(|value| value.checked_add(ledger_count))
            .ok_or(DiagError::ResourceLimit)?,
    )?;
    let encoding_bound = if let Some(supplied) = supplied_encoding_bound {
        if supplied.ordered_owner_kind_counts != owner_kind_counts
            || supplied.ordered_owner_maximum_payload_bytes.len() != owner_kind_counts.len()
            || supplied.maximum_payload_ref_bytes != 512
            || supplied
                .ordered_owner_maximum_payload_bytes
                .iter()
                .zip(&owner_kind_counts)
                .any(|((kind, bytes), (expected_kind, _))| {
                    kind != expected_kind || *bytes == 0 || *bytes > max_task_allocation_bytes
                })
        {
            return Err(DiagError::InvalidInput);
        }
        let mut owner_counts = Vec::new();
        owner_counts
            .try_reserve_exact(supplied.ordered_owner_kind_counts.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        for (kind, count) in &supplied.ordered_owner_kind_counts {
            owner_counts.push((try_string(kind)?, *count));
        }
        let mut owner_maxima = Vec::new();
        owner_maxima
            .try_reserve_exact(supplied.ordered_owner_maximum_payload_bytes.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        for (kind, bytes) in &supplied.ordered_owner_maximum_payload_bytes {
            owner_maxima.push((try_string(kind)?, *bytes));
        }
        W2EncodingResourceBound {
            ordered_owner_kind_counts: owner_counts,
            ordered_owner_maximum_payload_bytes: owner_maxima,
            maximum_payload_ref_bytes: supplied.maximum_payload_ref_bytes,
        }
    } else {
        let base = preflight_input_bytes.ok_or(DiagError::InvalidInput)?;
        if base == 0 || base > max_task_allocation_bytes {
            return Err(DiagError::ResourceLimit);
        }
        let maximum_dated_rank_ic = candidate_bounds.iter().try_fold(
            0_usize,
            |maximum, bound| -> Result<usize, DiagError> {
                Ok(maximum.max(
                    usize::try_from(bound.dated_rank_ic_count)
                        .map_err(|_| DiagError::ResourceLimit)?,
                ))
            },
        )?;
        let attempt_scale = add_bytes([
            bytes_for::<DatedRankIc>(maximum_dated_rank_ic)?,
            bytes_for::<TradingDate>(
                maximum_dated_rank_ic
                    .checked_mul(2)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
            bytes_for::<f64>(maximum_dated_rank_ic)?,
            bytes_for::<HypothesisAttempt>(1)?,
            sha_heap(8)?,
        ])?;
        let snapshot_count = usize::try_from(plan_scale).map_err(|_| DiagError::ResourceLimit)?;
        let snapshot_scale = add_bytes([
            bytes_for::<AdjustedHypothesis>(snapshot_count)?,
            bytes_for::<PowerEvidence>(snapshot_count)?,
            bytes_for::<HypothesisAttemptId>(snapshot_count)?,
            sha_heap(
                snapshot_count
                    .checked_mul(5)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
        ])?;
        let similarity_scale = if streamed {
            // A result carries fixed identity fields and one inference, never
            // the aligned input cells. 4 KiB covers the closed fixed fields;
            // variable declaration/code text is counted separately.
            let text = add_bytes([
                alfars_core::owner_wire::canonical_owner_wire_len(trigger)?,
                checked_u64(code_git_hash.len())?,
            ])?;
            checked_u64(pair_count)?
                .checked_mul(add_bytes([4096, text])?)
                .ok_or(DiagError::ResourceLimit)?
        } else {
            add_bytes([
                bytes_for::<SimilarityPair>(pair_count)?,
                bytes_for::<SimilarityValueCell>(
                    usize::try_from(total_cells).map_err(|_| DiagError::ResourceLimit)?,
                )?,
                bytes_for::<SimilarityCell>(
                    usize::try_from(total_cells).map_err(|_| DiagError::ResourceLimit)?,
                )?,
                sha_heap(pair_count.checked_mul(8).ok_or(DiagError::ResourceLimit)?)?,
            ])?
        };
        let plan_run_count = candidate_bounds
            .len()
            .checked_add(peer_bounds.len())
            .and_then(|value| value.checked_add(ledger_count))
            .and_then(|value| value.checked_add(owner_kind_counts.len()))
            .ok_or(DiagError::ResourceLimit)?;
        let plan_run_scale = if streamed {
            // Plan bounds and run references/receipts are the only variable
            // payloads. Each owner creates one closed stage and one receipt.
            let owner_count = owner_kind_counts.iter().try_fold(0_u64, |n, (_, c)| {
                n.checked_add(*c).ok_or(DiagError::ResourceLimit)
            })?;
            let stages = add_bytes([checked_u64(candidate_bounds.len())?, owner_count, 2])?;
            add_bytes([
                alfars_core::owner_wire::canonical_owner_wire_len(&(
                    candidate_bounds,
                    peer_bounds,
                    ledger_bound,
                    alias_declarations,
                ))?,
                stages.checked_mul(4096).ok_or(DiagError::ResourceLimit)?,
            ])?
        } else {
            add_bytes([
                bytes_for::<W2StageAllocation>(plan_run_count)?,
                bytes_for::<W2StageOutcomeEvidence>(plan_run_count)?,
                sha_heap(
                    plan_run_count
                        .checked_mul(4)
                        .ok_or(DiagError::ResourceLimit)?,
                )?,
            ])?
        };
        let mut owner_maximum_payload_bytes = Vec::new();
        owner_maximum_payload_bytes
            .try_reserve_exact(owner_kind_counts.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        for (kind, _) in &owner_kind_counts {
            let extra = match kind.as_str() {
                "factor-hypothesis-attempt" => attempt_scale,
                "factor-multiple-testing-snapshot" => snapshot_scale,
                "factor-similarity-measurement" => similarity_scale,
                "w2-statistical-resource-plan" | "w2-statistical-run" => plan_run_scale,
                _ => 0,
            };
            let bytes = base.checked_add(extra).ok_or(DiagError::ResourceLimit)?;
            if bytes > max_task_allocation_bytes {
                return Err(DiagError::ResourceLimit);
            }
            owner_maximum_payload_bytes.push((try_string(kind)?, bytes));
        }
        let mut encoded_owner_counts = Vec::new();
        encoded_owner_counts
            .try_reserve_exact(owner_kind_counts.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        for (kind, count) in &owner_kind_counts {
            encoded_owner_counts.push((try_string(kind)?, *count));
        }
        W2EncodingResourceBound {
            ordered_owner_kind_counts: encoded_owner_counts,
            ordered_owner_maximum_payload_bytes: owner_maximum_payload_bytes,
            maximum_payload_ref_bytes: 512,
        }
    };
    let owner_maximum_payload_bytes = &encoding_bound.ordered_owner_maximum_payload_bytes;
    let source_input_live_bytes = if let Some(bound) = streamed_allocation {
        add_bytes([
            bound.retained_input_bytes,
            bound.maximum_candidate_loader_bytes,
            bound.maximum_peer_loader_bytes,
        ])?
    } else {
        owner_maximum_payload_bytes
            .iter()
            .find(|(kind, _)| kind == "factor-family")
            .map(|(_, bytes)| *bytes)
            .ok_or(DiagError::InvalidInput)?
    };
    let maximum_validation_encoder_peak = encoding_bound
        .ordered_owner_maximum_payload_bytes
        .iter()
        .try_fold(0_u64, |maximum, (_, payload)| {
            Ok::<u64, DiagError>(maximum.max(owner_encoder_budget(*payload)?))
        })?;
    let owner_stage_encoder =
        |kind: &str| owner_encoder_budget(owner_maximum_payload(&encoding_bound, kind)?);

    let mut stages = Vec::new();
    let stage_count_upper = candidate_bounds
        .len()
        .checked_add(2)
        .and_then(|value| {
            owner_kind_counts.iter().try_fold(value, |sum, (_, count)| {
                sum.checked_add(usize::try_from(*count).ok()?)
            })
        })
        .ok_or(DiagError::ResourceLimit)?;
    stages
        .try_reserve_exact(stage_count_upper)
        .map_err(|_| DiagError::ResourceLimit)?;
    if cohort_trigger {
        for bound in candidate_bounds {
            let measured_count =
                usize::try_from(bound.dated_rank_ic_count).map_err(|_| DiagError::ResourceLimit)?;
            let value_cell_count =
                usize::try_from(bound.value_cell_count).map_err(|_| DiagError::ResourceLimit)?;
            let label_cell_count =
                usize::try_from(bound.label_cell_count).map_err(|_| DiagError::ResourceLimit)?;
            let stage = W2StatisticalStage::HoldoutCandidate {
                candidate_ordinal: bound.candidate_ordinal,
                candidate_id: bound.candidate_id.clone(),
            };
            let attempt_encoder_peak = if alias_declarations
                .iter()
                .any(|alias| alias.candidate_ordinal == bound.candidate_ordinal)
            {
                0
            } else {
                owner_stage_encoder("factor-hypothesis-attempt")?
            };
            let derived_live_bytes = add_bytes([
                bytes_for::<DatedRankIc>(measured_count)?,
                bytes_for::<TradingDate>(
                    measured_count
                        .checked_mul(4)
                        .ok_or(DiagError::ResourceLimit)?,
                )?,
                bytes_for::<f64>(
                    measured_count
                        .checked_mul(2)
                        .ok_or(DiagError::ResourceLimit)?,
                )?,
                bytes_for::<Option<f64>>(
                    value_cell_count
                        .checked_add(label_cell_count)
                        .ok_or(DiagError::ResourceLimit)?,
                )?,
                bytes_for::<bool>(value_cell_count)?,
                bytes_for::<HypothesisAttempt>(1)?,
                bytes_for::<W2HoldoutCompletion>(1)?,
                sha_heap(16)?,
            ])?;
            let derived_phase = derived_live_bytes
                .checked_add(max_bytes([
                    stage_protocol_encoder_peak(&stage)?,
                    attempt_encoder_peak,
                ]))
                .ok_or(DiagError::ResourceLimit)?;
            let peak = source_input_live_bytes
                .checked_add(max_bytes([maximum_validation_encoder_peak, derived_phase]))
                .ok_or(DiagError::ResourceLimit)?;
            stages.push(stage_allocation(
                stage,
                peak,
                max_task_allocation_bytes,
                owner_input_fingerprint,
            )?);
        }
        let hypothesis_count = representative_count
            .checked_add(ledger_bound.ordered_prior_attempt_ids.len())
            .ok_or(DiagError::ResourceLimit)?;
        let cohort_stage = W2StatisticalStage::CohortStatistics;
        let cohort_derived_live_bytes = add_bytes([
            // Eager selection clones dense owners. Streamed selection keeps
            // compact metadata; its loader workspace is charged only once.
            streamed_allocation.map_or(source_input_live_bytes, |bound| bound.retained_input_bytes),
            bytes_for::<W2HoldoutCompletion>(representative_count)?,
            bytes_for::<HypothesisAttempt>(hypothesis_count)?,
            bytes_for::<OutOfSampleLedgerEntry>(representative_count)?,
            if is_legacy_memory_formula(formula_version) {
                bytes_for::<LegacyCohortLinkLayout>(candidate_bounds.len())?
            } else {
                bytes_for::<CohortAttemptLink>(candidate_bounds.len())?
            },
            bytes_for::<AdjustedHypothesis>(hypothesis_count)?,
            bytes_for::<PowerEvidence>(hypothesis_count)?,
            if is_legacy_memory_formula(formula_version) {
                bytes_for::<LegacySelectedCandidateLayout>(representative_count)?
            } else {
                bytes_for::<W2SelectedSimilarityCandidate>(representative_count)?
            },
            bytes_for::<&HypothesisAttempt>(hypothesis_count)?,
            bytes_for::<(
                HypothesisAttemptId,
                AttemptPValue,
                f64,
                Option<f64>,
                Option<f64>,
            )>(hypothesis_count)?,
            bytes_for::<f64>(
                hypothesis_count
                    .checked_mul(2)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
            bytes_for::<HypothesisAttemptId>(hypothesis_count)?,
            bytes_for::<OutOfSampleLedgerEntryId>(
                representative_count
                    .checked_mul(ledger_bound.ordered_prior_oos_entry_ids.len())
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
            bytes_for::<usize>(
                hypothesis_count
                    .checked_mul(3)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
            sha_heap(
                hypothesis_count
                    .checked_mul(12)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
        ])?;
        let cohort_derived_phase = cohort_derived_live_bytes
            .checked_add(max_bytes([
                stage_protocol_encoder_peak(&cohort_stage)?,
                owner_stage_encoder("factor-multiple-testing-snapshot")?,
            ]))
            .ok_or(DiagError::ResourceLimit)?;
        let cohort_peak = source_input_live_bytes
            .checked_add(max_bytes([
                maximum_validation_encoder_peak,
                cohort_derived_phase,
            ]))
            .ok_or(DiagError::ResourceLimit)?;
        stages.push(stage_allocation(
            cohort_stage,
            cohort_peak,
            max_task_allocation_bytes,
            owner_input_fingerprint,
        )?);
        let total_cell_count =
            usize::try_from(total_cells).map_err(|_| DiagError::ResourceLimit)?;
        let similarity_stage = W2StatisticalStage::SimilarityMeasurement;
        let similarity_derived_live_bytes = add_bytes([
            bytes_for::<SimilarityValueCell>(total_cell_count)?,
            bytes_for::<SimilarityCell>(total_cell_count)?,
            bytes_for::<(f64, f64)>(total_cell_count)?,
            bytes_for::<SimilarityPair>(pair_count)?,
            if is_legacy_memory_formula(formula_version) {
                bytes_for::<LegacySelectedCandidateLayout>(representative_count)?
            } else {
                bytes_for::<W2SelectedSimilarityCandidate>(representative_count)?
            },
            bytes_for::<PeerSimilarityInput>(peer_bounds.len())?,
            bytes_for::<u8>(
                total_cell_count
                    .checked_mul(4)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
            bytes_for::<(usize, f64)>(total_cell_count)?,
            bytes_for::<f64>(
                total_cell_count
                    .checked_mul(12)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
            bytes_for::<usize>(
                total_cell_count
                    .checked_mul(6)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
            sha_heap(pair_count.checked_mul(10).ok_or(DiagError::ResourceLimit)?)?,
        ])?;
        let similarity_derived_phase = similarity_derived_live_bytes
            .checked_add(max_bytes([
                stage_protocol_encoder_peak(&similarity_stage)?,
                owner_stage_encoder("factor-similarity-measurement")?,
            ]))
            .ok_or(DiagError::ResourceLimit)?;
        let similarity_peak = source_input_live_bytes
            .checked_add(max_bytes([
                maximum_validation_encoder_peak,
                similarity_derived_phase,
            ]))
            .ok_or(DiagError::ResourceLimit)?;
        stages.push(stage_allocation(
            similarity_stage,
            similarity_peak,
            max_task_allocation_bytes,
            owner_input_fingerprint,
        )?);
    } else {
        let prior_attempt_count = ledger_bound.ordered_prior_attempt_ids.len();
        let policy_stage = W2StatisticalStage::PolicyRevision;
        let policy_derived_live_bytes = add_bytes([
            bytes_for::<HypothesisAttempt>(prior_attempt_count)?,
            bytes_for::<OutOfSampleLedgerEntry>(ledger_bound.ordered_prior_oos_entry_ids.len())?,
            bytes_for::<AdjustedHypothesis>(prior_attempt_count)?,
            bytes_for::<PowerEvidence>(prior_attempt_count)?,
            bytes_for::<&HypothesisAttempt>(prior_attempt_count)?,
            bytes_for::<(
                HypothesisAttemptId,
                AttemptPValue,
                f64,
                Option<f64>,
                Option<f64>,
            )>(prior_attempt_count)?,
            bytes_for::<f64>(
                prior_attempt_count
                    .checked_mul(2)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
            bytes_for::<HypothesisAttemptId>(prior_attempt_count)?,
            bytes_for::<usize>(
                prior_attempt_count
                    .checked_mul(3)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
            sha_heap(
                prior_attempt_count
                    .checked_mul(10)
                    .ok_or(DiagError::ResourceLimit)?,
            )?,
        ])?;
        let policy_derived_phase = policy_derived_live_bytes
            .checked_add(max_bytes([
                stage_protocol_encoder_peak(&policy_stage)?,
                owner_stage_encoder("factor-multiple-testing-snapshot")?,
            ]))
            .ok_or(DiagError::ResourceLimit)?;
        let peak = source_input_live_bytes
            .checked_add(max_bytes([
                maximum_validation_encoder_peak,
                policy_derived_phase,
            ]))
            .ok_or(DiagError::ResourceLimit)?;
        stages.push(stage_allocation(
            policy_stage,
            peak,
            max_task_allocation_bytes,
            owner_input_fingerprint,
        )?);
    }
    let mut owner_ordinal = 0_u32;
    for ((kind, count), (maximum_kind, maximum)) in owner_kind_counts
        .iter()
        .zip(owner_maximum_payload_bytes.iter())
    {
        if kind != maximum_kind {
            return Err(DiagError::InvalidInput);
        }
        let encoder_budget = owner_encoder_budget(*maximum)?;
        for _ in 0..*count {
            let stage = W2StatisticalStage::OwnerEncoding {
                owner_ordinal,
                owner_kind: try_string(kind)?,
            };
            let prepared_payload_and_receipt_peak =
                prepared_owner_protocol_peak(&stage, kind, *maximum)?;
            let owner_stage_peak = source_input_live_bytes
                .checked_add(max_bytes([
                    maximum_validation_encoder_peak,
                    encoder_budget,
                    prepared_payload_and_receipt_peak,
                ]))
                .ok_or(DiagError::ResourceLimit)?;
            stages.push(stage_allocation(
                stage,
                owner_stage_peak,
                max_task_allocation_bytes,
                owner_input_fingerprint,
            )?);
            owner_ordinal = owner_ordinal
                .checked_add(1)
                .ok_or(DiagError::ResourceLimit)?;
        }
    }
    let outcome_capacity_bytes = bytes_for::<W2StageOutcomeEvidence>(stages.len())?;
    let per_completed_outcome_heap_bytes = sha_heap(2)?;
    let execution_persistent_bytes = live_bytes(&PlannedExecutionPersistentState {
        plan_arc_handle: 0,
        next_stage_index: stages.len(),
        state: 0,
        completed_outcomes: PlannedShaSequence(0),
        expected_owner_sequence: Some(PlannedOwnerBindingSequence(&owner_kind_counts)),
        next_expected_owner: usize::try_from(owner_ordinal)
            .map_err(|_| DiagError::ResourceLimit)?,
        expected_run_outputs: Some(PlannedRunOutputs {
            trigger_cohort_id: cohort_trigger.then_some(SHA256_PLACEHOLDER),
            revised_policy_id: (!cohort_trigger).then_some(SHA256_PLACEHOLDER),
            multiple_testing_snapshot_id: SHA256_PLACEHOLDER,
            multiple_testing_fingerprint: SHA256_PLACEHOLDER,
            ordered_attempt_ids: PlannedShaSequence(representative_count),
            ordered_link_ids: PlannedShaSequence(candidate_bounds.len()),
            ordered_oos_entry_ids: PlannedShaSequence(representative_count),
            similarity_measurement_fingerprint: cohort_trigger.then_some(SHA256_PLACEHOLDER),
            _marker: std::marker::PhantomData,
        }),
        prepared_resource_plan_ref: Some(PlannedEvidenceArtifactRef {
            artifact_id: SHA256_PLACEHOLDER,
            artifact_kind: "w2-statistical-resource-plan",
            artifact_semantic_version: "w2-statistical-resource-plan-1",
            owner_fingerprint: SHA256_PLACEHOLDER,
        }),
        prepared_similarity_ref: cohort_trigger.then_some(PlannedEvidenceArtifactRef {
            artifact_id: SHA256_PLACEHOLDER,
            artifact_kind: "factor-similarity-measurement",
            artifact_semantic_version: "factor-similarity-measurement-1",
            owner_fingerprint: SHA256_PLACEHOLDER,
        }),
    })?;
    #[derive(Serialize)]
    struct PlannedPersistentState<'a> {
        format_version: u16,
        formula_version: &'a str,
        family_id: &'a HypothesisFamilyId,
        family_alias_id: &'a FamilyAliasId,
        family_alias_fingerprint: &'a str,
        trigger: &'a W2ResourceTrigger,
        owner_input_fingerprint: &'a str,
        code_git_hash: &'a str,
        max_task_allocation_bytes: u64,
        candidate_bounds: &'a [W2CandidateResourceBound],
        peer_bounds: &'a [W2PeerResourceBound],
        ledger_bound: &'a W2LedgerResourceBound,
        alias_declarations: &'a [W2ExactAliasDeclaration],
        encoding_bound: &'a W2EncodingResourceBound,
        #[serde(skip_serializing_if = "Option::is_none")]
        streamed_allocation: Option<&'a W2StreamedAllocationBound>,
        stages: &'a [W2StageAllocation],
        deterministic_fingerprint: &'static str,
    }
    let plan_persistent_bytes = live_bytes(&PlannedPersistentState {
        format_version: FORMAT_VERSION,
        formula_version,
        family_id,
        family_alias_id,
        family_alias_fingerprint,
        trigger,
        owner_input_fingerprint,
        code_git_hash,
        max_task_allocation_bytes,
        candidate_bounds,
        peer_bounds,
        ledger_bound,
        alias_declarations,
        encoding_bound: &encoding_bound,
        streamed_allocation,
        stages: &stages,
        deterministic_fingerprint: SHA256_PLACEHOLDER,
    })?;
    let plan_persistent_bytes = if is_legacy_memory_formula(formula_version) {
        // LiveBytesSerializer charges one tag byte for each Some. These five
        // fields were required scalars in v1: three per bound, two per alias.
        // Complete wire bytes are unchanged; preserve the old memory formula.
        let new_option_tags = checked_u64(candidate_bounds.len())?
            .checked_mul(3)
            .and_then(|n| n.checked_add((alias_declarations.len() as u64).checked_mul(2)?))
            .ok_or(DiagError::ResourceLimit)?;
        plan_persistent_bytes
            .checked_sub(new_option_tags)
            .ok_or(DiagError::ResourceLimit)?
    } else {
        plan_persistent_bytes
    };
    for (ordinal, allocation) in stages.iter_mut().enumerate() {
        let retained_outcomes = checked_u64(ordinal)?
            .checked_mul(per_completed_outcome_heap_bytes)
            .ok_or(DiagError::ResourceLimit)?;
        let peak = allocation
            .planned_peak_bytes
            .checked_add(outcome_capacity_bytes)
            .and_then(|value| value.checked_add(retained_outcomes))
            .and_then(|value| value.checked_add(execution_persistent_bytes))
            .and_then(|value| value.checked_add(plan_persistent_bytes))
            .ok_or(DiagError::ResourceLimit)?;
        *allocation = stage_allocation(
            allocation.stage.clone(),
            peak,
            max_task_allocation_bytes,
            owner_input_fingerprint,
        )?;
    }
    Ok((encoding_bound, stages))
}

fn stage_allocation(
    stage: W2StatisticalStage,
    planned_peak_bytes: u64,
    cap: u64,
    plan_input_fingerprint: &str,
) -> Result<W2StageAllocation, DiagError> {
    if planned_peak_bytes == 0 || planned_peak_bytes > cap {
        return Err(DiagError::ResourceLimit);
    }
    let (_, _, stage_encoder_peak) =
        alfars_core::owner_wire::canonical_owner_wire_allocation(&stage)?;
    let stage_payload =
        alfars_core::owner_wire::canonical_owner_wire_bounded(&stage, stage_encoder_peak)?;
    let mut canonical = CanonicalDigest::domain(b"alfars.w2-resource-stage-input\0");
    canonical.bytes(&stage_payload)?;
    canonical.string(plan_input_fingerprint)?;
    canonical.u64(planned_peak_bytes);
    Ok(W2StageAllocation {
        stage,
        upper_bound_input_fingerprint: canonical.finish(),
        planned_peak_bytes,
        allocation_budget_bytes: planned_peak_bytes,
    })
}

pub fn prepare_next_w2_owner_encoding<'a>(
    execution: &'a mut W2ResourceExecution,
    owner: W2OwnerEncodingInput<'_>,
) -> Result<(W2PreparedOwnerEncoding<'a>, W2StageReceipt), DiagError> {
    let expected_kind = w2_owner_kind(&owner);
    let allocation = execution.begin_matching_stage(|stage| {
        matches!(stage, W2StatisticalStage::OwnerEncoding { owner_kind, .. } if owner_kind == expected_kind)
    })?;
    let (expected_kind, expected_owner_id, expected_owner_fingerprint) =
        match w2_owner_identity(&owner) {
            Ok(value) => value,
            Err(error) => {
                execution.poison();
                return Err(error);
            }
        };
    let owner_matches = if expected_kind == "w2-statistical-resource-plan" {
        expected_owner_id == execution.plan.deterministic_fingerprint
            && expected_owner_fingerprint == execution.plan.deterministic_fingerprint
    } else {
        execution
            .expected_owner_sequence
            .as_ref()
            .and_then(|sequence| sequence.get(execution.next_expected_owner))
            .is_some_and(|expected| {
                expected.kind == expected_kind
                    && expected.owner_id == expected_owner_id
                    && expected.owner_fingerprint == expected_owner_fingerprint
            })
    };
    if !owner_matches {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    let maximum_payload_bytes = execution
        .plan
        .encoding_bound
        .ordered_owner_maximum_payload_bytes
        .iter()
        .find(|(kind, _)| kind == expected_kind)
        .map(|(_, bytes)| *bytes)
        .ok_or(DiagError::InvalidInput)?;
    let (planned_payload_bytes, _encoder_scratch_bytes, encoder_peak_bytes) =
        match w2_owner_allocation(&owner) {
            Ok(value) => value,
            Err(error) => {
                execution.poison();
                return Err(error);
            }
        };
    let encoder_budget = owner_encoder_budget(maximum_payload_bytes)?;
    if planned_payload_bytes > maximum_payload_bytes || encoder_peak_bytes > encoder_budget {
        execution.poison();
        return Err(DiagError::ResourceLimit);
    }
    let (artifact_kind, artifact_semantic_version, owner_id, owner_fingerprint, payload) =
        match encode_w2_owner(owner, encoder_budget) {
            Ok(value) => value,
            Err(error) => {
                execution.poison();
                return Err(error);
            }
        };
    let payload_len = match checked_u64(payload.len()) {
        Ok(value) => value,
        Err(error) => {
            execution.poison();
            return Err(error);
        }
    };
    if payload_len != planned_payload_bytes
        || payload_len > maximum_payload_bytes
        || payload_len > encoder_budget
    {
        execution.poison();
        return Err(DiagError::ResourceLimit);
    }
    let actual = match stage_actual_fingerprint(
        &allocation.stage,
        &[
            owner_id.as_str(),
            owner_fingerprint.as_str(),
            &hex_sha256(&payload),
        ],
    ) {
        Ok(value) => value,
        Err(error) => {
            execution.poison();
            return Err(error);
        }
    };
    let receipt = execution.finish_stage(allocation, actual)?;
    if expected_kind != "w2-statistical-resource-plan" {
        execution.next_expected_owner = execution
            .next_expected_owner
            .checked_add(1)
            .ok_or(DiagError::ResourceLimit)?;
    }
    Ok((
        W2PreparedOwnerEncoding {
            execution,
            artifact_kind,
            artifact_semantic_version,
            owner_id,
            owner_fingerprint,
            canonical_payload: payload,
        },
        receipt,
    ))
}

pub fn prepare_final_w2_statistical_run<'a>(
    execution: &'a mut W2ResourceExecution,
    input: W2StatisticalRunInput,
) -> Result<(W2PreparedOwnerEncoding<'a>, W2StageReceipt), DiagError> {
    let expected_outputs = execution
        .expected_run_outputs
        .as_ref()
        .ok_or(DiagError::InvalidInput)?;
    let expected_sequence_complete = execution
        .expected_owner_sequence
        .as_ref()
        .is_some_and(|sequence| execution.next_expected_owner == sequence.len());
    let trigger_matches = match (&input.trigger, expected_outputs) {
        (
            W2StatisticalRunTrigger::Cohort {
                cohort_id,
                similarity_measurement,
            },
            W2ExpectedRunOutputs {
                trigger_cohort_id: Some(expected_cohort),
                revised_policy_id: None,
                similarity_measurement_fingerprint,
                ..
            },
        ) => {
            cohort_id == expected_cohort
                && match (similarity_measurement, similarity_measurement_fingerprint) {
                    (None, None) => execution.prepared_similarity_ref.is_none(),
                    (Some(reference), Some(expected_fingerprint)) => {
                        reference.artifact_kind() == "factor-similarity-measurement"
                            && reference.artifact_semantic_version()
                                == "factor-similarity-measurement-1"
                            && reference.owner_fingerprint() == expected_fingerprint
                            && execution.prepared_similarity_ref.as_ref() == Some(reference)
                    }
                    _ => false,
                }
        }
        (
            W2StatisticalRunTrigger::PolicyRevision { revised_policy_id },
            W2ExpectedRunOutputs {
                trigger_cohort_id: None,
                revised_policy_id: Some(expected_policy),
                similarity_measurement_fingerprint: None,
                ..
            },
        ) => revised_policy_id == expected_policy,
        _ => false,
    };
    if input.family_id != execution.plan.family_id
        || input.family_alias_id != execution.plan.family_alias_id
        || input.family_alias_fingerprint != execution.plan.family_alias_fingerprint
        || input.resource_plan.owner_fingerprint != execution.plan.deterministic_fingerprint
        || input.resource_plan.artifact_kind() != "w2-statistical-resource-plan"
        || input.resource_plan.artifact_semantic_version() != "w2-statistical-resource-plan-1"
        || execution.prepared_resource_plan_ref.as_ref() != Some(&input.resource_plan)
        || input.code_git_hash != execution.plan.code_git_hash
        || !expected_sequence_complete
        || !trigger_matches
        || input.multiple_testing_snapshot_id != expected_outputs.multiple_testing_snapshot_id
        || input.multiple_testing_fingerprint != expected_outputs.multiple_testing_fingerprint
        || input.ordered_attempt_ids != expected_outputs.ordered_attempt_ids
        || input.ordered_link_ids != expected_outputs.ordered_link_ids
        || input.ordered_oos_entry_ids != expected_outputs.ordered_oos_entry_ids
    {
        execution.poison();
        return Err(DiagError::InvalidInput);
    }
    validate_sha256(&input.multiple_testing_fingerprint)?;
    let allocation = execution.begin_matching_stage(|stage| {
        matches!(stage, W2StatisticalStage::OwnerEncoding { owner_kind, .. } if owner_kind == "w2-statistical-run")
    })?;
    let maximum_payload_bytes = execution
        .plan
        .encoding_bound
        .ordered_owner_maximum_payload_bytes
        .iter()
        .find(|(kind, _)| kind == "w2-statistical-run")
        .map(|(_, bytes)| *bytes)
        .ok_or(DiagError::InvalidInput)?;
    let encoder_budget = owner_encoder_budget(maximum_payload_bytes)?;
    let prepared = (|| {
        // Each hash pass owns at most one bounded encoder payload.  The block
        // drops that payload before the run carrier or next payload exists.
        let run_id = {
            let identity_payload = alfars_core::owner_wire::canonical_owner_wire_bounded(
                &(
                    FORMAT_VERSION,
                    &input.family_id,
                    &input.family_alias_id,
                    &input.family_alias_fingerprint,
                    &input.trigger,
                    &input.multiple_testing_snapshot_id,
                    &input.multiple_testing_fingerprint,
                    &input.resource_plan,
                    &input.ordered_attempt_ids,
                    &input.ordered_link_ids,
                    &input.ordered_oos_entry_ids,
                    &execution.completed_outcomes,
                    &input.code_git_hash,
                ),
                encoder_budget,
            )?;
            W2StatisticalRunId::parse(domain_payload_fingerprint(
                b"alfars.w2-statistical-run\0",
                &identity_payload,
            )?)?
        };
        // Transfer rather than clone the completed outcome roster into the
        // durable run.  Once final encoding begins a failure poisons this
        // execution, so retaining a second copy has no recovery value.
        let prior_outcomes = std::mem::take(&mut execution.completed_outcomes);
        let mut record = W2StatisticalRunRecord {
            format_version: FORMAT_VERSION,
            id: run_id,
            family_id: input.family_id,
            family_alias_id: input.family_alias_id,
            family_alias_fingerprint: input.family_alias_fingerprint,
            trigger: input.trigger,
            multiple_testing_snapshot_id: input.multiple_testing_snapshot_id,
            multiple_testing_fingerprint: input.multiple_testing_fingerprint,
            resource_plan: input.resource_plan,
            ordered_attempt_ids: input.ordered_attempt_ids,
            ordered_link_ids: input.ordered_link_ids,
            ordered_oos_entry_ids: input.ordered_oos_entry_ids,
            ordered_prior_stage_outcomes: prior_outcomes,
            code_git_hash: input.code_git_hash,
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = {
            let unsigned_payload =
                alfars_core::owner_wire::canonical_owner_wire_bounded(&record, encoder_budget)?;
            domain_payload_fingerprint(b"alfars.w2-statistical-run-payload\0", &unsigned_payload)?
        };
        record.validate_shape()?;
        let payload =
            alfars_core::owner_wire::canonical_owner_wire_bounded(&record, encoder_budget)?;
        let owner_id = record.id.to_string();
        let owner_fingerprint = record.deterministic_fingerprint.clone();
        let mut recycled_outcomes = std::mem::take(&mut record.ordered_prior_stage_outcomes);
        recycled_outcomes.clear();
        execution.completed_outcomes = recycled_outcomes;
        drop(record);
        Ok::<_, DiagError>((owner_id, owner_fingerprint, payload))
    })();
    let (owner_id, owner_fingerprint, payload) = match prepared {
        Ok(value) => value,
        Err(error) => {
            execution.poison();
            return Err(error);
        }
    };
    let payload_len = match checked_u64(payload.len()) {
        Ok(value) => value,
        Err(error) => {
            execution.poison();
            return Err(error);
        }
    };
    if payload_len > maximum_payload_bytes || payload_len > encoder_budget {
        execution.poison();
        return Err(DiagError::ResourceLimit);
    }
    let actual = match stage_actual_fingerprint(
        &allocation.stage,
        &[
            owner_id.as_str(),
            owner_fingerprint.as_str(),
            &hex_sha256(&payload),
        ],
    ) {
        Ok(value) => value,
        Err(error) => {
            execution.poison();
            return Err(error);
        }
    };
    let receipt = execution.finish_stage(allocation, actual)?;
    Ok((
        W2PreparedOwnerEncoding {
            execution,
            artifact_kind: "w2-statistical-run".to_string(),
            artifact_semantic_version: "w2-statistical-run-1".to_string(),
            owner_id,
            owner_fingerprint,
            canonical_payload: payload,
        },
        receipt,
    ))
}

fn w2_owner_kind(owner: &W2OwnerEncodingInput<'_>) -> &'static str {
    match owner {
        W2OwnerEncodingInput::Family(_) => "factor-family",
        W2OwnerEncodingInput::FamilyAlias(_) => "factor-family-alias",
        W2OwnerEncodingInput::FamilyPolicy(_) => "factor-family-policy",
        W2OwnerEncodingInput::Cohort(_) => "factor-cohort",
        W2OwnerEncodingInput::HypothesisAttempt(_) => "factor-hypothesis-attempt",
        W2OwnerEncodingInput::CohortAttemptLink(_) => "factor-cohort-attempt-link",
        W2OwnerEncodingInput::MultipleTesting(_) => "factor-multiple-testing-snapshot",
        W2OwnerEncodingInput::OutOfSample(_) => "factor-oos-ledger-entry",
        W2OwnerEncodingInput::SimilarityMeasurement(_) => "factor-similarity-measurement",
        W2OwnerEncodingInput::ResourcePlan(_) => "w2-statistical-resource-plan",
    }
}

fn w2_owner_allocation(owner: &W2OwnerEncodingInput<'_>) -> Result<(u64, u64, u64), DiagError> {
    match owner {
        W2OwnerEncodingInput::Family(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
        W2OwnerEncodingInput::FamilyAlias(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
        W2OwnerEncodingInput::FamilyPolicy(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
        W2OwnerEncodingInput::Cohort(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
        W2OwnerEncodingInput::HypothesisAttempt(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
        W2OwnerEncodingInput::CohortAttemptLink(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
        W2OwnerEncodingInput::MultipleTesting(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
        W2OwnerEncodingInput::OutOfSample(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
        W2OwnerEncodingInput::SimilarityMeasurement(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
        W2OwnerEncodingInput::ResourcePlan(value) => {
            alfars_core::owner_wire::canonical_owner_wire_allocation(*value)
        }
    }
}

fn w2_owner_identity(
    owner: &W2OwnerEncodingInput<'_>,
) -> Result<(&'static str, String, String), DiagError> {
    macro_rules! identity {
        ($value:expr, $validate:expr, $kind:literal, $id:expr, $fingerprint:expr) => {{
            $validate?;
            Ok(($kind, $id.to_string(), $fingerprint.to_string()))
        }};
    }
    match owner {
        W2OwnerEncodingInput::Family(value) => identity!(
            value,
            value.validate(),
            "factor-family",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::FamilyAlias(value) => identity!(
            value,
            value.validate(),
            "factor-family-alias",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::FamilyPolicy(value) => identity!(
            value,
            value.validate_shape(),
            "factor-family-policy",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::Cohort(value) => identity!(
            value,
            value.validate_shape(),
            "factor-cohort",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::HypothesisAttempt(value) => identity!(
            value,
            value.validate(),
            "factor-hypothesis-attempt",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::CohortAttemptLink(value) => identity!(
            value,
            value.validate(),
            "factor-cohort-attempt-link",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::MultipleTesting(value) => identity!(
            value,
            value.validate_shape(),
            "factor-multiple-testing-snapshot",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::OutOfSample(value) => identity!(
            value,
            value.validate_shape(),
            "factor-oos-ledger-entry",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::SimilarityMeasurement(value) => identity!(
            value,
            value.validate(),
            "factor-similarity-measurement",
            value.deterministic_fingerprint,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::ResourcePlan(value) => identity!(
            value,
            value.validate(),
            "w2-statistical-resource-plan",
            value.deterministic_fingerprint,
            value.deterministic_fingerprint
        ),
    }
}

fn encode_w2_owner(
    owner: W2OwnerEncodingInput<'_>,
    max_encoder_peak_bytes: u64,
) -> Result<(String, String, String, String, Vec<u8>), DiagError> {
    macro_rules! encoded {
        ($value:expr, $validate:expr, $kind:literal, $version:literal, $id:expr, $fingerprint:expr) => {{
            $validate?;
            let payload = alfars_core::owner_wire::canonical_owner_wire_bounded(
                $value,
                max_encoder_peak_bytes,
            )?;
            Ok((
                $kind.to_string(),
                $version.to_string(),
                $id.to_string(),
                $fingerprint.to_string(),
                payload,
            ))
        }};
    }
    match owner {
        W2OwnerEncodingInput::Family(value) => encoded!(
            value,
            value.validate(),
            "factor-family",
            "factor-family-1",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::FamilyAlias(value) => encoded!(
            value,
            value.validate(),
            "factor-family-alias",
            "factor-family-alias-1",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::FamilyPolicy(value) => encoded!(
            value,
            value.validate_shape(),
            "factor-family-policy",
            "factor-family-policy-1",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::Cohort(value) => {
            validate_sha256(&value.deterministic_fingerprint)?;
            encoded!(
                value,
                Ok::<(), DiagError>(()),
                "factor-cohort",
                "factor-cohort-1",
                value.id,
                value.deterministic_fingerprint
            )
        }
        W2OwnerEncodingInput::HypothesisAttempt(value) => encoded!(
            value,
            value.validate(),
            "factor-hypothesis-attempt",
            "factor-hypothesis-attempt-1",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::CohortAttemptLink(value) => encoded!(
            value,
            value.validate(),
            "factor-cohort-attempt-link",
            "factor-cohort-attempt-link-1",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::MultipleTesting(value) => encoded!(
            value,
            value.validate_shape(),
            "factor-multiple-testing-snapshot",
            "factor-multiple-testing-snapshot-1",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::OutOfSample(value) => encoded!(
            value,
            value.validate_shape(),
            "factor-oos-ledger-entry",
            "factor-oos-ledger-entry-1",
            value.id,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::SimilarityMeasurement(value) => encoded!(
            value,
            value.validate(),
            "factor-similarity-measurement",
            "factor-similarity-measurement-1",
            value.deterministic_fingerprint,
            value.deterministic_fingerprint
        ),
        W2OwnerEncodingInput::ResourcePlan(value) => encoded!(
            value,
            value.validate(),
            "w2-statistical-resource-plan",
            "w2-statistical-resource-plan-1",
            value.deterministic_fingerprint,
            value.deterministic_fingerprint
        ),
    }
}

fn validate_sha256(value: &str) -> Result<(), DiagError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(DiagError::InvalidInput);
    }
    Ok(())
}

fn hex_sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn canonical_text(value: String) -> Result<String, DiagError> {
    validate_canonical_text(&value)?;
    Ok(value)
}

fn validate_canonical_text(value: &str) -> Result<(), DiagError> {
    if value.is_empty()
        || value.contains('\0')
        || value.chars().any(char::is_control)
        || value.trim() != value
    {
        return Err(DiagError::InvalidInput);
    }
    Ok(())
}

fn label_caliber_tag(value: LabelCaliber) -> u16 {
    match value {
        LabelCaliber::SameDateCloseOverExRightPrevClose => 1,
    }
}

fn effect_caliber_tag(value: FactorEffectCaliber) -> u16 {
    match value {
        FactorEffectCaliber::PositiveMeanHoldoutRankIc => 1,
    }
}

fn fdr_method_tag(value: FalseDiscoveryRateMethod) -> u16 {
    match value {
        FalseDiscoveryRateMethod::BenjaminiHochberg => 1,
        FalseDiscoveryRateMethod::BenjaminiYekutieli => 2,
    }
}

fn exact_basis_tag(value: ExactDuplicateBasis) -> u16 {
    match value {
        ExactDuplicateBasis::EvaluationSemantics => 1,
        ExactDuplicateBasis::ValueContentOnIdenticalPanel => 2,
    }
}

fn validate_inference(value: &InferenceEvidence) -> Result<(), DiagError> {
    if value.declaration.method.trim().is_empty()
        || value.declaration.method_version.trim().is_empty()
        || value.declaration.roundoff_policy.trim().is_empty()
    {
        return Err(DiagError::InvalidInput);
    }
    if let EvidenceState::Evaluated { value } = &value.result
        && (!value.effect.is_finite()
            || !value.standard_error.is_finite()
            || value.standard_error <= 0.0
            || !value.statistic.is_finite()
            || !value.raw_two_sided_p_value.is_finite()
            || !(0.0..=1.0).contains(&value.raw_two_sided_p_value)
            || value.observation_count == 0)
    {
        return Err(DiagError::InvalidInput);
    }
    Ok(())
}

fn encode_image(value: &ObservationDateImage, out: &mut CanonicalDigest) -> Result<(), DiagError> {
    value.validate()?;
    out.string(&value.calendar_fingerprint)?;
    out.len(value.ordered_dates.len())?;
    for date in &value.ordered_dates {
        out.u64(date.days());
    }
    out.string(&value.deterministic_fingerprint)?;
    Ok(())
}

fn encode_inference_declaration(
    value: &InferenceDeclaration,
    out: &mut CanonicalDigest,
) -> Result<(), DiagError> {
    out.string(&value.method)?;
    out.string(&value.method_version)?;
    out.len(value.measured_observation_lag)?;
    out.string(&value.roundoff_policy)?;
    Ok(())
}

fn holdout_fingerprint(
    source: &str,
    factor_image: &ObservationDateImage,
    label_image: &ObservationDateImage,
    inference: &InferenceEvidence,
) -> Result<String, DiagError> {
    let mut out = CanonicalDigest::domain(b"alfars.holdout-inference\0");
    out.string(source)?;
    encode_image(factor_image, &mut out)?;
    encode_image(label_image, &mut out)?;
    out.bytes(&canonical_wire(inference)?)?;
    Ok(out.finish())
}

#[allow(clippy::too_many_arguments)]
fn cohort_id_preimage(
    family_id: &HypothesisFamilyId,
    policy_id: &FamilyPolicyId,
    candidates: &[FactorCandidateId],
    test_declaration_fingerprint: &str,
    cutoff_fingerprint: &str,
    generation: u64,
    sequence: u64,
    submitted_at_micros: u64,
    submission_id: &str,
    submission_fingerprint: &str,
) -> Result<CohortId, DiagError> {
    if candidates.is_empty() || candidates.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(DiagError::InvalidInput);
    }
    validate_sha256(test_declaration_fingerprint)?;
    canonical_text(cutoff_fingerprint.to_string())?;
    validate_sha256(submission_fingerprint)?;
    let mut out = CanonicalDigest::domain(b"alfars.factor-cohort\0");
    out.string(family_id.as_str())?;
    out.string(policy_id.as_str())?;
    out.len(candidates.len())?;
    for candidate in candidates {
        out.string(candidate.as_str())?;
    }
    out.string(test_declaration_fingerprint)?;
    out.string(cutoff_fingerprint)?;
    out.u64(generation);
    out.u64(sequence);
    out.u64(submitted_at_micros);
    out.string(submission_id)?;
    out.string(submission_fingerprint)?;
    CohortId::parse(out.finish())
}

fn holdout_rank_ic_states<'a>(
    series: &'a [DatedRankIc],
    chronology: &ChronologicalValidation,
) -> Result<&'a [DatedRankIc], DiagError> {
    let range = &chronology.final_holdout;
    if !chronology.within_run_non_overlap
        || !chronology.leakage_free
        || range.factor_range != range.economic_range
        || range.first_series_index > range.last_series_index
        || range.last_series_index >= series.len()
        || series[range.first_series_index].date != range.factor_range.0
        || series[range.last_series_index].date != range.factor_range.1
    {
        return Err(DiagError::InvalidInput);
    }
    let selected = &series[range.first_series_index..=range.last_series_index];
    if selected.is_empty() || selected.windows(2).any(|pair| pair[0].date >= pair[1].date) {
        return Err(DiagError::InvalidInput);
    }
    Ok(selected)
}

fn holdout_inference_from_states(
    states: &[DatedRankIc],
    calendar: &str,
    lag: usize,
    phase_one_incomplete: bool,
    allow_unmeasured: bool,
) -> Result<HoldoutInference, DiagError> {
    if states.is_empty() || states.windows(2).any(|pair| pair[0].date >= pair[1].date) {
        return Err(DiagError::InvalidInput);
    }
    let measured_points = measured_rank_ic_points(states)?;
    if measured_points.is_empty() && !allow_unmeasured {
        return Err(DiagError::InvalidInput);
    }
    let (image_points, source_fingerprint) = if measured_points.is_empty() {
        let mut out = CanonicalDigest::domain(b"alfars.holdout-unmeasured-rank-ic-states\0");
        out.bytes(&canonical_wire(&states)?)?;
        (states, out.finish())
    } else {
        (
            measured_points.as_slice(),
            rank_ic_subset_fingerprint(&measured_points)?,
        )
    };
    let mut dates = Vec::new();
    dates
        .try_reserve_exact(image_points.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    dates.extend(image_points.iter().map(|point| point.date));
    let image = ObservationDateImage::derive(calendar, dates)?;
    let inference = if phase_one_incomplete {
        InferenceEvidence {
            declaration: hac_inference(&[], lag).declaration,
            result: EvidenceState::NotApplicable {
                reason: alfars_diag::EvidenceNotApplicableReason::PhaseOneIncomplete,
            },
        }
    } else {
        let mut measured = Vec::new();
        measured
            .try_reserve_exact(measured_points.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        measured.extend(
            measured_points
                .iter()
                .filter_map(|point| match point.state {
                    DatedRankIcState::Measured { value } => Some(value),
                    DatedRankIcState::Unmeasured { .. } => None,
                }),
        );
        hac_inference(&measured, lag)
    };
    // Features were lagged upstream; both images refer to the actual same-row labels.
    HoldoutInference::derive(source_fingerprint, image.clone(), image, inference)
}

fn measured_rank_ic_points(series: &[DatedRankIc]) -> Result<Vec<DatedRankIc>, DiagError> {
    let mut measured = Vec::new();
    measured
        .try_reserve_exact(series.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    measured.extend(
        series
            .iter()
            .filter(|point| matches!(point.state, DatedRankIcState::Measured { .. }))
            .cloned(),
    );
    Ok(measured)
}

#[cfg(test)]
pub fn verify_genuine_unmeasured_holdout(
    factor: &alfars_data::PanelWire,
    label: &alfars_diag::LabelPanel,
    calendar: &str,
    start: TradingDate,
    end: TradingDate,
) {
    let actual =
        alfars_diag::factor_rank_ic_measurements(factor, label).expect("rank ic measurements"); // policy: allow-expect
    let first = actual.series.partition_point(|p| p.date < start);
    let last = actual.series.partition_point(|p| p.date <= end);
    let states = &actual.series[first..last];
    assert!(!states.is_empty());
    assert!(
        states
            .iter()
            .all(|p| matches!(p.state, DatedRankIcState::Unmeasured { .. }))
    );
    let incomplete = holdout_inference_from_states(states, calendar, 1, true, true).unwrap();
    let complete_boundary =
        holdout_inference_from_states(states, calendar, 1, false, true).unwrap();
    let inspected: Vec<_> = states.iter().map(|p| p.date).collect();
    assert_eq!(incomplete.factor_date_image.ordered_dates, inspected);
    assert_eq!(
        incomplete.label_observation_image,
        complete_boundary.label_observation_image
    );
    assert_eq!(
        incomplete.semantic_rank_ic_source_fingerprint,
        complete_boundary.semantic_rank_ic_source_fingerprint
    );
    assert_ne!(
        incomplete.inference.result,
        complete_boundary.inference.result
    );
    assert_eq!(complete_boundary.inference, hac_inference(&[], 1));
    assert!(holdout_inference_from_states(states, calendar, 1, true, false).is_err());
    assert!(holdout_inference_from_states(&[], calendar, 1, true, true).is_err());
    println!(
        "genuine unmeasured holdout: {} inspected states, exact images, distinct complete/incomplete inference; legacy and absent history reject",
        states.len()
    );
}

fn rank_ic_subset_fingerprint(series: &[DatedRankIc]) -> Result<String, DiagError> {
    if series.is_empty() {
        return Err(DiagError::InvalidInput);
    }
    let bytes = canonical_wire(&series)?;
    let mut out = CanonicalDigest::domain(b"alfars.holdout-rank-ic-subset\0");
    out.bytes(&bytes)?;
    Ok(out.finish())
}

fn canonical_attempt_refs<'a>(
    attempts: &'a [HypothesisAttempt],
    additional: &'a [HypothesisAttempt],
) -> Result<Vec<&'a HypothesisAttempt>, DiagError> {
    let capacity = attempts
        .len()
        .checked_add(additional.len())
        .ok_or(DiagError::ResourceLimit)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_| DiagError::ResourceLimit)?;
    for attempt in attempts.iter().chain(additional) {
        attempt.validate()?;
        result.push(attempt);
    }
    result.sort_unstable_by(|left, right| left.id.cmp(&right.id));
    if result.windows(2).any(|pair| pair[0].id == pair[1].id) {
        return Err(DiagError::InvalidInput);
    }
    Ok(result)
}

fn validate_cohort_input<C>(input: &CohortTestInput<C>) -> Result<(), DiagError> {
    input.family.validate()?;
    input.policy.validate_shape()?;
    input.cohort.validate(&input.family, &input.policy)?;
    if input.policy.family_id != input.family.id {
        return Err(DiagError::InvalidInput);
    }
    for link in &input.prior_links {
        link.validate()?;
    }
    let prior_attempts = canonical_attempt_refs(&input.prior_attempts, &[])?;
    if input.prior_links.iter().any(|link| {
        prior_attempts
            .binary_search_by(|attempt| attempt.id.cmp(&link.attempt_id))
            .is_err()
    }) {
        return Err(DiagError::InvalidInput);
    }
    Ok(())
}

fn test_factor_cohort_inner<C: streamed::CompletionTransport>(
    execution: &W2ResourceExecution,
    input: CohortTestInput<C>,
    allocation: &W2StageAllocation,
) -> Result<(CohortTestOutput<C::Selected>, String), DiagError> {
    validate_cohort_input(&input)?;
    if is_legacy_memory_formula(&execution.plan.formula_version)
        && input.prior_links.iter().any(|link| {
            link.phase_one_incomplete_fingerprint.is_some() || link.performance_id.is_none()
        })
    {
        return Err(DiagError::InvalidInput);
    }
    if input.family.id != execution.plan.family_id
        || !matches!(
            &execution.plan.trigger,
            W2ResourceTrigger::Cohort { cohort_id, policy_id, .. }
                if cohort_id == &input.cohort.id && policy_id == &input.policy.id
        )
    {
        return Err(DiagError::InvalidInput);
    }

    if !input
        .prior_attempts
        .iter()
        .map(|attempt| &attempt.id)
        .eq(&execution.plan.ledger_bound.ordered_prior_attempt_ids)
        || !input
            .prior_links
            .iter()
            .map(|link| &link.id)
            .eq(&execution.plan.ledger_bound.ordered_prior_link_ids)
        || !input
            .prior_out_of_sample_entries
            .iter()
            .map(|entry| &entry.id)
            .eq(&execution.plan.ledger_bound.ordered_prior_oos_entry_ids)
    {
        return Err(DiagError::InvalidInput);
    }

    let expected_completion_ordinals = execution.plan.candidate_bounds.iter().filter_map(|bound| {
        (!execution
            .plan
            .alias_declarations
            .iter()
            .any(|alias| alias.candidate_ordinal == bound.candidate_ordinal))
        .then_some(bound.candidate_ordinal)
    });
    if !expected_completion_ordinals.eq(input
        .holdout_completions
        .iter()
        .map(|completion| completion.evidence().candidate_ordinal))
    {
        return Err(DiagError::InvalidInput);
    }

    for completion in &input.holdout_completions {
        completion.validate_owner()?;
        let completion = completion.evidence();
        let bound = execution
            .plan
            .candidate_bounds
            .get(
                usize::try_from(completion.candidate_ordinal)
                    .map_err(|_| DiagError::ResourceLimit)?,
            )
            .ok_or(DiagError::InvalidInput)?;
        completion.attempt.validate()?;
        validate_sha256(completion.holdout_receipt_fingerprint)?;
        if completion.resource_plan_fingerprint != execution.plan.deterministic_fingerprint
            || completion.candidate_id != &bound.candidate_id
            || completion.release_id != &bound.release_id
            || completion.value_id != &bound.value_id
            || completion.performance_id != bound.performance_id.as_ref()
            || completion.report_fingerprint != bound.report_fingerprint.as_deref()
            || completion.binding_fingerprint != bound.binding_fingerprint.as_deref()
            || completion.test_declaration_fingerprint != bound.test_declaration_fingerprint
            || completion.phase_one_incomplete_fingerprint
                != bound
                    .formation_incomplete
                    .as_ref()
                    .map(|owner| owner.owner_fingerprint.as_str())
            || completion.attempt.id != bound.expected_attempt_id
            || completion.value_content_id != &bound.value_content_id
        {
            return Err(DiagError::InvalidInput);
        }
    }

    let mut new_attempts = Vec::new();
    new_attempts
        .try_reserve_exact(input.holdout_completions.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    new_attempts.extend(
        input
            .holdout_completions
            .iter()
            .map(|completion| completion.evidence().attempt.clone()),
    );
    if new_attempts.iter().enumerate().any(|(index, attempt)| {
        new_attempts[index + 1..]
            .iter()
            .any(|other| other.id == attempt.id)
    }) || new_attempts.iter().any(|attempt| {
        input
            .prior_attempts
            .iter()
            .any(|prior| prior.id == attempt.id)
    }) {
        return Err(DiagError::InvalidInput);
    }
    let out_of_sample_entries = classify_oos(
        &input.family.id,
        &input.cohort.id,
        &new_attempts,
        &input.prior_out_of_sample_entries,
    )?;
    let mut finalized_links = Vec::new();
    finalized_links
        .try_reserve_exact(input.cohort.ordered_candidate_ids.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    for completion in &input.holdout_completions {
        let completion = completion.evidence();
        let oos = out_of_sample_entries
            .iter()
            .find(|entry| entry.attempt_id == completion.attempt.id)
            .ok_or(DiagError::InvalidInput)?;
        finalized_links.push(CohortAttemptLink::derive_with_provenance(
            input.cohort.id.clone(),
            completion.candidate_id.clone(),
            completion.release_id.clone(),
            completion.value_id.clone(),
            completion.performance_id.cloned(),
            completion
                .phase_one_incomplete_fingerprint
                .map(str::to_owned),
            completion.attempt.id.clone(),
            oos.id.clone(),
            None,
        )?);
    }
    for alias in &execution.plan.alias_declarations {
        let (attempt_id, oos_id) = match &alias.representative {
            W2AliasRepresentative::Prior {
                representative_link_id,
                representative_attempt_id,
                representative_oos_entry_id,
            } => {
                let link = input
                    .prior_links
                    .iter()
                    .find(|link| &link.id == representative_link_id)
                    .ok_or(DiagError::InvalidInput)?;
                let oos = input
                    .prior_out_of_sample_entries
                    .iter()
                    .find(|entry| &entry.id == representative_oos_entry_id)
                    .ok_or(DiagError::InvalidInput)?;
                if link.attempt_id != *representative_attempt_id
                    || link.out_of_sample_entry_id != *representative_oos_entry_id
                    || oos.attempt_id != *representative_attempt_id
                {
                    return Err(DiagError::InvalidInput);
                }
                (
                    representative_attempt_id.clone(),
                    representative_oos_entry_id.clone(),
                )
            }
            W2AliasRepresentative::SameCohort {
                representative_candidate_ordinal,
            } => {
                let representative = input
                    .holdout_completions
                    .iter()
                    .find(|completion| {
                        completion.evidence().candidate_ordinal == *representative_candidate_ordinal
                    })
                    .ok_or(DiagError::InvalidInput)?;
                let representative = representative.evidence();
                let oos = out_of_sample_entries
                    .iter()
                    .find(|entry| entry.attempt_id == representative.attempt.id)
                    .ok_or(DiagError::InvalidInput)?;
                (representative.attempt.id.clone(), oos.id.clone())
            }
        };
        if attempt_id != alias.expected_attempt_id {
            return Err(DiagError::InvalidInput);
        }
        finalized_links.push(CohortAttemptLink::derive_with_provenance(
            input.cohort.id.clone(),
            alias.candidate_id.clone(),
            alias.release_id.clone(),
            alias.value_id.clone(),
            alias.performance_id.clone(),
            alias.phase_one_incomplete_fingerprint.clone(),
            attempt_id,
            oos_id,
            Some(alias.basis),
        )?);
    }
    finalized_links.sort_unstable_by(|left, right| {
        input
            .cohort
            .ordered_candidate_ids
            .iter()
            .position(|id| id == &left.candidate_id)
            .cmp(
                &input
                    .cohort
                    .ordered_candidate_ids
                    .iter()
                    .position(|id| id == &right.candidate_id),
            )
    });
    if finalized_links.len() != input.cohort.ordered_candidate_ids.len()
        || finalized_links
            .iter()
            .map(|link| &link.candidate_id)
            .ne(input.cohort.ordered_candidate_ids.iter())
    {
        return Err(DiagError::InvalidInput);
    }

    let ledger = canonical_attempt_refs(&input.prior_attempts, &new_attempts)?;
    let mut new_ids = Vec::new();
    new_ids
        .try_reserve_exact(new_attempts.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    new_ids.extend(new_attempts.iter().map(|attempt| attempt.id.clone()));
    new_ids.sort_unstable();
    let multiple_testing = multiple_testing_snapshot(
        &input.family,
        &input.policy,
        MultipleTestingTrigger::Cohort(input.cohort.id.clone()),
        &ledger,
        &new_ids,
        &input.prior_out_of_sample_entries,
        Some(&out_of_sample_entries),
    )?;
    let mut selected_similarity_candidates = Vec::new();
    selected_similarity_candidates
        .try_reserve_exact(input.holdout_completions.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    for completion in &input.holdout_completions {
        let evidence = completion.evidence();
        if multiple_testing
            .hypotheses
            .iter()
            .any(|hypothesis| hypothesis.selected && hypothesis.attempt_id == evidence.attempt.id)
        {
            let link = finalized_links
                .iter()
                .find(|link| {
                    &link.candidate_id == evidence.candidate_id && link.exact_alias_basis.is_none()
                })
                .ok_or(DiagError::InvalidInput)?;
            selected_similarity_candidates
                .push(completion.select(link, &execution.plan.deterministic_fingerprint));
        }
    }
    let actual_input_fingerprint = stage_actual_fingerprint(
        &allocation.stage,
        &[
            input.family.id.as_str(),
            input.policy.id.as_str(),
            input.cohort.id.as_str(),
            multiple_testing.deterministic_fingerprint.as_str(),
        ],
    )?;
    Ok((
        CohortTestOutput {
            multiple_testing,
            new_attempts,
            out_of_sample_entries,
            finalized_links,
            selected_similarity_candidates,
            resource_receipt: pending_receipt(
                allocation,
                &execution.plan.deterministic_fingerprint,
            ),
        },
        actual_input_fingerprint,
    ))
}

fn pending_receipt(allocation: &W2StageAllocation, plan_fingerprint: &str) -> W2StageReceipt {
    W2StageReceipt {
        resource_plan_fingerprint: plan_fingerprint.to_string(),
        stage: allocation.stage.clone(),
        upper_bound_input_fingerprint: allocation.upper_bound_input_fingerprint.clone(),
        actual_input_fingerprint: String::new(),
        allocation_budget_bytes: allocation.allocation_budget_bytes,
        deterministic_fingerprint: String::new(),
    }
}

fn classify_oos(
    family_id: &HypothesisFamilyId,
    cohort_id: &CohortId,
    new_attempts: &[HypothesisAttempt],
    prior_out_of_sample_entries: &[OutOfSampleLedgerEntry],
) -> Result<Vec<OutOfSampleLedgerEntry>, DiagError> {
    if new_attempts.is_empty() {
        return Ok(Vec::new());
    }
    let calendar = new_attempts
        .first()
        .map(|attempt| &attempt.label_observation_image.calendar_fingerprint)
        .ok_or(DiagError::InvalidInput)?;
    if new_attempts
        .iter()
        .any(|attempt| &attempt.label_observation_image.calendar_fingerprint != calendar)
    {
        return Err(DiagError::InvalidInput);
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(new_attempts.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    for attempt in new_attempts {
        let observation_image = &attempt.label_observation_image;
        let mut attempt_conflicts = Vec::new();
        attempt_conflicts
            .try_reserve_exact(prior_out_of_sample_entries.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        attempt_conflicts.extend(
            prior_out_of_sample_entries
                .iter()
                .filter(|entry| entry.family_id == *family_id)
                .filter(|entry| {
                    observation_images_overlap(&entry.observation_image, observation_image)
                })
                .map(|entry| entry.id.clone()),
        );
        attempt_conflicts.sort_unstable();
        attempt_conflicts.dedup();
        output.push(OutOfSampleLedgerEntry::derive(
            family_id.clone(),
            cohort_id.clone(),
            attempt.id.clone(),
            observation_image.clone(),
            attempt_conflicts,
        )?);
    }
    Ok(output)
}

#[cfg(test)]
pub fn verify_genuine_mixed_oos_images(
    family: &HypothesisFamilyId,
    cohort: &CohortId,
    attempts: &[HypothesisAttempt],
) {
    assert_eq!(attempts.len(), 2);
    assert_ne!(
        attempts[0].label_observation_image,
        attempts[1].label_observation_image
    );
    let fresh = classify_oos(family, cohort, attempts, &[]).unwrap();
    assert!(
        fresh
            .iter()
            .all(|row| row.verdict == OutOfSampleVerdict::Fresh)
    );
    // The actual inspected image remains exposure-bearing even when all its
    // observations were unusable. No market row or IC is changed for this probe.
    let replay = classify_oos(family, cohort, attempts, &fresh).unwrap();
    assert!(
        replay
            .iter()
            .all(|row| row.verdict == OutOfSampleVerdict::Reused)
    );
    println!(
        "genuine different images: {} and {} dates; siblings fresh; subsequent overlap reused",
        attempts[0].label_observation_image.ordered_dates.len(),
        attempts[1].label_observation_image.ordered_dates.len()
    );
}

fn observation_images_overlap(left: &ObservationDateImage, right: &ObservationDateImage) -> bool {
    let mut left_index = 0_usize;
    let mut right_index = 0_usize;
    while left_index < left.ordered_dates.len() && right_index < right.ordered_dates.len() {
        match left.ordered_dates[left_index].cmp(&right.ordered_dates[right_index]) {
            std::cmp::Ordering::Less => left_index += 1,
            std::cmp::Ordering::Greater => right_index += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn multiple_testing_snapshot(
    family: &FactorFamily,
    policy: &FactorFamilyPolicy,
    trigger: MultipleTestingTrigger,
    ledger: &[&HypothesisAttempt],
    new_ids: &[HypothesisAttemptId],
    prior_oos: &[OutOfSampleLedgerEntry],
    current_oos: Option<&[OutOfSampleLedgerEntry]>,
) -> Result<MultipleTestingSnapshot, DiagError> {
    if ledger.is_empty() {
        return Err(DiagError::InvalidInput);
    }
    let reused = |attempt: &HypothesisAttempt| {
        prior_oos
            .iter()
            .chain(current_oos.into_iter().flatten())
            .any(|entry| {
                entry.attempt_id == attempt.id
                    && entry.observation_image == attempt.label_observation_image
                    && entry.verdict == OutOfSampleVerdict::Reused
            })
    };
    let mut raw = Vec::new();
    raw.try_reserve_exact(ledger.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    for attempt in ledger {
        let (p_value, effect, standard_error) = if reused(attempt) {
            (
                AttemptPValue::NotEvaluated {
                    reason: AttemptNonEvaluationReason::HoldoutObservationReuse,
                },
                None,
                None,
            )
        } else if matches!(
            &attempt.holdout_inference.inference.result,
            EvidenceState::NotApplicable {
                reason: alfars_diag::EvidenceNotApplicableReason::PhaseOneIncomplete
            }
        ) {
            (
                AttemptPValue::NotEvaluated {
                    reason: AttemptNonEvaluationReason::PhaseOneIncomplete,
                },
                None,
                None,
            )
        } else if let EvidenceState::Evaluated { value } =
            &attempt.holdout_inference.inference.result
        {
            (
                AttemptPValue::Evaluated {
                    raw_two_sided_p_value: value.raw_two_sided_p_value,
                },
                Some(value.effect),
                Some(value.standard_error),
            )
        } else {
            (
                AttemptPValue::NotEvaluated {
                    reason: AttemptNonEvaluationReason::HoldoutInferenceUnavailable,
                },
                None,
                None,
            )
        };
        let effective = match p_value {
            AttemptPValue::Evaluated {
                raw_two_sided_p_value,
            } => raw_two_sided_p_value,
            AttemptPValue::NotEvaluated { .. } => 1.0,
        };
        raw.push((
            attempt.id.clone(),
            p_value,
            effective,
            effect,
            standard_error,
        ));
    }
    raw.sort_unstable_by(|left, right| {
        left.2
            .total_cmp(&right.2)
            .then_with(|| left.0.cmp(&right.0))
    });
    let m = raw.len();
    let mut effective_p_values = Vec::new();
    effective_p_values
        .try_reserve_exact(raw.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    effective_p_values.extend(raw.iter().map(|row| row.2));
    let q_values = adjusted_q_values(policy.method, &effective_p_values)?;
    let normal = Normal::new(0.0, 1.0).map_err(|_| DiagError::InvalidInput)?;
    let family_alpha = policy.alpha / m as f64;
    let critical =
        normal.inverse_cdf(1.0 - family_alpha / 2.0) + normal.inverse_cdf(policy.desired_power);
    let mut hypotheses = Vec::new();
    hypotheses
        .try_reserve_exact(m)
        .map_err(|_| DiagError::ResourceLimit)?;
    let mut powers = Vec::new();
    powers
        .try_reserve_exact(m)
        .map_err(|_| DiagError::ResourceLimit)?;
    let mut bonferroni_selected = Vec::new();
    bonferroni_selected
        .try_reserve_exact(m)
        .map_err(|_| DiagError::ResourceLimit)?;
    for (index, (attempt_id, p_value, effective, effect, standard_error)) in
        raw.into_iter().enumerate()
    {
        let selected = q_values[index] <= policy.alpha;
        let observed_effect = effect;
        let meets = observed_effect.is_some_and(|value| value >= policy.minimum_effect);
        if effective <= family_alpha {
            bonferroni_selected.push(attempt_id.clone());
        }
        let (minimum_detectable_effect, status) = match standard_error {
            Some(se) if se.is_finite() && se > 0.0 => {
                let mde = critical * se;
                (
                    Some(mde),
                    if mde <= policy.minimum_effect {
                        PowerStatus::Adequate
                    } else {
                        PowerStatus::InadequateForDeclaredEffect
                    },
                )
            }
            Some(_) => (
                None,
                PowerStatus::NotEvaluated {
                    reason: PowerNotEvaluatedReason::NonPositiveStandardError,
                },
            ),
            None => (
                None,
                PowerStatus::NotEvaluated {
                    reason: PowerNotEvaluatedReason::MissingStandardError,
                },
            ),
        };
        let attempt = ledger
            .binary_search_by(|attempt| attempt.id.cmp(&attempt_id))
            .ok()
            .and_then(|index| ledger.get(index).copied())
            .ok_or(DiagError::InvalidInput)?;
        hypotheses.push(AdjustedHypothesis {
            attempt_id: attempt_id.clone(),
            p_value,
            effective_p_value: effective,
            rank: index + 1,
            adjusted_q_value: q_values[index],
            selected,
            observed_effect,
            minimum_effect: policy.minimum_effect,
            meets_minimum_effect: meets,
            holdout_inference_fingerprint: attempt
                .holdout_inference
                .deterministic_fingerprint
                .clone(),
        });
        powers.push(PowerEvidence {
            attempt_id,
            standard_error,
            minimum_effect: policy.minimum_effect,
            desired_power: policy.desired_power,
            conservative_family_alpha: family_alpha,
            minimum_detectable_effect,
            status,
        });
    }
    let id = {
        let complete_output = canonical_wire(&(
            &trigger,
            policy.method,
            policy.alpha,
            ledger.len(),
            new_ids.len(),
            &hypotheses,
            &powers,
            &bonferroni_selected,
        ))?;
        let mut identity = CanonicalDigest::domain(b"alfars.multiple-testing-snapshot\0");
        identity.string(family.id.as_str())?;
        identity.string(policy.id.as_str())?;
        identity.bytes(&complete_output)?;
        MultipleTestingSnapshotId::parse(identity.finish())?
    };
    let mut snapshot = MultipleTestingSnapshot {
        format_version: FORMAT_VERSION,
        id,
        family_id: family.id.clone(),
        policy_id: policy.id.clone(),
        trigger,
        method: policy.method,
        alpha: policy.alpha,
        ledger_attempt_count: ledger.len(),
        new_attempt_count: new_ids.len(),
        hypotheses,
        powers,
        bonferroni_selected,
        deterministic_fingerprint: String::new(),
    };
    snapshot.deterministic_fingerprint = snapshot.computed_fingerprint()?;
    Ok(snapshot)
}

fn adjusted_q_values(
    method: FalseDiscoveryRateMethod,
    sorted_effective_p_values: &[f64],
) -> Result<Vec<f64>, DiagError> {
    if sorted_effective_p_values.is_empty()
        || sorted_effective_p_values
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        || sorted_effective_p_values
            .windows(2)
            .any(|pair| pair[0] > pair[1])
    {
        return Err(DiagError::InvalidInput);
    }
    let m = sorted_effective_p_values.len();
    let harmonic = match method {
        FalseDiscoveryRateMethod::BenjaminiHochberg => 1.0,
        FalseDiscoveryRateMethod::BenjaminiYekutieli => {
            (1..=m).map(|value| 1.0 / value as f64).sum()
        }
    };
    let mut q_values = Vec::new();
    q_values
        .try_reserve_exact(m)
        .map_err(|_| DiagError::ResourceLimit)?;
    q_values.resize(m, 1.0);
    let mut running = 1.0_f64;
    for index in (0..m).rev() {
        let rank = index + 1;
        let value = (sorted_effective_p_values[index] * m as f64 * harmonic / rank as f64).min(1.0);
        running = running.min(value);
        q_values[index] = running;
    }
    Ok(q_values)
}

impl MultipleTestingSnapshot {
    fn computed_fingerprint(&self) -> Result<String, DiagError> {
        #[derive(Serialize)]
        struct UnsignedSnapshot<'a> {
            format_version: u16,
            id: &'a MultipleTestingSnapshotId,
            family_id: &'a HypothesisFamilyId,
            policy_id: &'a FamilyPolicyId,
            trigger: &'a MultipleTestingTrigger,
            method: FalseDiscoveryRateMethod,
            alpha: f64,
            ledger_attempt_count: usize,
            new_attempt_count: usize,
            hypotheses: &'a [AdjustedHypothesis],
            powers: &'a [PowerEvidence],
            bonferroni_selected: &'a [HypothesisAttemptId],
            deterministic_fingerprint: &'static str,
        }
        let payload = canonical_wire(&UnsignedSnapshot {
            format_version: self.format_version,
            id: &self.id,
            family_id: &self.family_id,
            policy_id: &self.policy_id,
            trigger: &self.trigger,
            method: self.method,
            alpha: self.alpha,
            ledger_attempt_count: self.ledger_attempt_count,
            new_attempt_count: self.new_attempt_count,
            hypotheses: &self.hypotheses,
            powers: &self.powers,
            bonferroni_selected: &self.bonferroni_selected,
            deterministic_fingerprint: "",
        })?;
        domain_payload_fingerprint(b"alfars.multiple-testing-snapshot-payload\0", &payload)
    }

    fn validate_shape(&self) -> Result<(), DiagError> {
        if self.format_version != FORMAT_VERSION
            || self.hypotheses.is_empty()
            || self.hypotheses.len() != self.powers.len()
            || self.ledger_attempt_count != self.hypotheses.len()
            || self.hypotheses.windows(2).any(|pair| {
                pair[0].effective_p_value > pair[1].effective_p_value
                    || (pair[0].effective_p_value == pair[1].effective_p_value
                        && pair[0].attempt_id >= pair[1].attempt_id)
            })
            || self.deterministic_fingerprint != self.computed_fingerprint()?
        {
            return Err(DiagError::InvalidInput);
        }
        validate_sha256(&self.deterministic_fingerprint)
    }
}

fn validate_similarity_value(value: &SimilarityValuePanel) -> Result<(), DiagError> {
    let cells = value
        .dates
        .len()
        .checked_mul(value.instruments.len())
        .ok_or(DiagError::ResourceLimit)?;
    for fingerprint in [
        value.factor_panel_fingerprint.as_str(),
        value.source_fingerprint.as_str(),
    ] {
        validate_sha256(fingerprint)?;
    }
    validate_canonical_text(&value.participation_mask_fingerprint)?;
    if value.dates.is_empty()
        || value.instruments.is_empty()
        || value.values.len() != cells
        || value.participation.len() != cells
        || value.dates.windows(2).any(|pair| pair[0] >= pair[1])
        || value.instruments.windows(2).any(|pair| pair[0] >= pair[1])
        || value
            .values
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
    {
        return Err(DiagError::InvalidInput);
    }
    Ok(())
}

fn validate_similarity_label(value: &FactorLabelEvidence) -> Result<(), DiagError> {
    value.validate()?;
    let cells = value
        .panel
        .dates
        .len()
        .checked_mul(value.panel.instruments.len())
        .ok_or(DiagError::ResourceLimit)?;
    if value.panel.values.len() != cells {
        return Err(DiagError::InvalidInput);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct SimilarityCell {
    date: TradingDate,
    left: f64,
    right: f64,
    label: f64,
}

#[derive(Clone, Copy)]
struct SimilarityValueCell {
    left: f64,
    right: f64,
}

struct AlignedCells<T> {
    cells: Vec<T>,
    total_cells: usize,
    common_dates_fingerprint: String,
    common_instruments_fingerprint: String,
    common_cell_mask_fingerprint: String,
}

struct AlignedSimilarity {
    value: AlignedCells<SimilarityValueCell>,
    residual: AlignedCells<SimilarityCell>,
}

fn align_similarity_cells(
    left: &SimilarityValuePanel,
    right: &SimilarityValuePanel,
    label: &FactorLabelEvidence,
    window: DateRange,
) -> Result<AlignedSimilarity, DiagError> {
    let maximum_cells = left
        .dates
        .len()
        .checked_mul(left.instruments.len())
        .ok_or(DiagError::ResourceLimit)?;
    let mut value_cells = Vec::new();
    value_cells
        .try_reserve_exact(maximum_cells)
        .map_err(|_| DiagError::ResourceLimit)?;
    let mut residual_cells = Vec::new();
    residual_cells
        .try_reserve_exact(maximum_cells)
        .map_err(|_| DiagError::ResourceLimit)?;
    let mut total_cells = 0_usize;
    let mut value_date_flags = Vec::new();
    value_date_flags
        .try_reserve_exact(left.dates.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    value_date_flags.resize(left.dates.len(), 0_u8);
    let mut residual_date_flags = Vec::new();
    residual_date_flags
        .try_reserve_exact(left.dates.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    residual_date_flags.resize(left.dates.len(), 0_u8);
    let mut value_instrument_flags = Vec::new();
    value_instrument_flags
        .try_reserve_exact(left.instruments.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    value_instrument_flags.resize(left.instruments.len(), 0_u8);
    let mut residual_instrument_flags = Vec::new();
    residual_instrument_flags
        .try_reserve_exact(left.instruments.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    residual_instrument_flags.resize(left.instruments.len(), 0_u8);
    let mut value_mask = CanonicalDigest::domain(b"alfars.similarity-common-cell-mask\0");
    value_mask.string("value-only")?;
    let mut residual_mask = CanonicalDigest::domain(b"alfars.similarity-common-cell-mask\0");
    residual_mask.string("candidate-label-residual")?;
    for (left_t, date) in left.dates.iter().enumerate() {
        let day = u32::try_from(date.days()).map_err(|_| DiagError::InvalidInput)?;
        if day < window.start.days() || day > window.end.days() {
            continue;
        }
        let Ok(right_t) = right.dates.binary_search(date) else {
            continue;
        };
        let label_t = label.panel.dates.binary_search(date).ok();
        for (left_i, instrument) in left.instruments.iter().enumerate() {
            let Ok(right_i) = right.instruments.binary_search(instrument) else {
                continue;
            };
            let label_i = label.panel.instruments.binary_search(instrument).ok();
            total_cells = total_cells.checked_add(1).ok_or(DiagError::ResourceLimit)?;
            let left_value = left.values[left_t * left.instruments.len() + left_i];
            let right_value = right.values[right_t * right.instruments.len() + right_i];
            let left_participates = left.participation[left_t * left.instruments.len() + left_i];
            let right_participates =
                right.participation[right_t * right.instruments.len() + right_i];
            let label_value = match (label_t, label_i) {
                (Some(label_t), Some(label_i)) => {
                    label.panel.values[label_t * label.panel.instruments.len() + label_i]
                }
                _ => None,
            };
            let value_valid = left_participates
                && right_participates
                && left_value.is_some_and(f64::is_finite)
                && right_value.is_some_and(f64::is_finite);
            let residual_valid = value_valid && label_value.is_some_and(f64::is_finite);
            for mask in [&mut value_mask, &mut residual_mask] {
                mask.u64(date.days());
                mask.u64(instrument.as_u64());
            }
            value_mask.u16(u16::from(value_valid));
            residual_mask.u16(u16::from(residual_valid));
            if value_valid {
                let left_value = left_value.ok_or(DiagError::InvalidInput)?;
                let right_value = right_value.ok_or(DiagError::InvalidInput)?;
                value_date_flags[left_t] = 1;
                value_instrument_flags[left_i] = 1;
                value_cells.push(SimilarityValueCell {
                    left: left_value,
                    right: right_value,
                });
            }
            if residual_valid {
                residual_date_flags[left_t] = 1;
                residual_instrument_flags[left_i] = 1;
                residual_cells.push(SimilarityCell {
                    date: *date,
                    left: left_value.ok_or(DiagError::InvalidInput)?,
                    right: right_value.ok_or(DiagError::InvalidInput)?,
                    label: label_value.ok_or(DiagError::InvalidInput)?,
                });
            }
        }
    }
    let fingerprints = |date_flags: &[u8], instrument_flags: &[u8]| -> (String, String) {
        let mut date_image = CanonicalDigest::domain(b"alfars.similarity-common-dates\0");
        for (date, included) in left.dates.iter().zip(date_flags) {
            if *included != 0 {
                date_image.u64(date.days());
            }
        }
        let mut instrument_image =
            CanonicalDigest::domain(b"alfars.similarity-common-instruments\0");
        for (instrument, included) in left.instruments.iter().zip(instrument_flags) {
            if *included != 0 {
                instrument_image.u64(instrument.as_u64());
            }
        }
        (date_image.finish(), instrument_image.finish())
    };
    let (value_dates_fingerprint, value_instruments_fingerprint) =
        fingerprints(&value_date_flags, &value_instrument_flags);
    let (residual_dates_fingerprint, residual_instruments_fingerprint) =
        fingerprints(&residual_date_flags, &residual_instrument_flags);
    Ok(AlignedSimilarity {
        value: AlignedCells {
            cells: value_cells,
            total_cells,
            common_dates_fingerprint: value_dates_fingerprint,
            common_instruments_fingerprint: value_instruments_fingerprint,
            common_cell_mask_fingerprint: value_mask.finish(),
        },
        residual: AlignedCells {
            cells: residual_cells,
            total_cells,
            common_dates_fingerprint: residual_dates_fingerprint,
            common_instruments_fingerprint: residual_instruments_fingerprint,
            common_cell_mask_fingerprint: residual_mask.finish(),
        },
    })
}

fn coverage(observed: usize, total: usize) -> Result<f64, DiagError> {
    if total == 0 || observed > total {
        return Err(DiagError::InvalidInput);
    }
    Ok(observed as f64 / total as f64)
}

pub fn correlation_result(
    cells: &[(f64, f64)],
    method: SimilarityMethod,
) -> Result<SimilarityResult, DiagError> {
    if cells.len() < MIN_SIMILARITY_PAIRS {
        return Ok(SimilarityResult::NotEvaluated {
            reason: SimilarityNotEvaluatedReason::InsufficientPairs,
        });
    }
    let mut left = Vec::new();
    left.try_reserve_exact(cells.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    left.extend(cells.iter().map(|cell| cell.0));
    let mut right = Vec::new();
    right
        .try_reserve_exact(cells.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    right.extend(cells.iter().map(|cell| cell.1));
    if method == SimilarityMethod::SpearmanValue {
        left = similarity_average_ranks(&left)?;
        right = similarity_average_ranks(&right)?;
    }
    if variance(&left) <= MIN_VARIANCE {
        return Ok(SimilarityResult::NotEvaluated {
            reason: SimilarityNotEvaluatedReason::ConstantLeft,
        });
    }
    if variance(&right) <= MIN_VARIANCE {
        return Ok(SimilarityResult::NotEvaluated {
            reason: SimilarityNotEvaluatedReason::ConstantRight,
        });
    }
    let statistic = stable_pearson(&left, &right).ok_or(DiagError::InvalidInput)?;
    Ok(SimilarityResult::Correlation { statistic })
}

fn stable_pearson(left: &[f64], right: &[f64]) -> Option<f64> {
    if left.len() != right.len() || left.is_empty() {
        return None;
    }
    let left_mean = left.iter().sum::<f64>() / left.len() as f64;
    let right_mean = right.iter().sum::<f64>() / right.len() as f64;
    let mut covariance_sum = 0.0;
    let mut left_sum_squares = 0.0;
    let mut right_sum_squares = 0.0;
    for (&left_value, &right_value) in left.iter().zip(right) {
        let left_centered = left_value - left_mean;
        let right_centered = right_value - right_mean;
        covariance_sum += left_centered * right_centered;
        left_sum_squares += left_centered * left_centered;
        right_sum_squares += right_centered * right_centered;
    }
    if !covariance_sum.is_finite()
        || !left_sum_squares.is_finite()
        || !right_sum_squares.is_finite()
        || left_sum_squares <= 0.0
        || right_sum_squares <= 0.0
    {
        return None;
    }
    let denominator = left_sum_squares.sqrt() * right_sum_squares.sqrt();
    if !denominator.is_finite() || denominator <= 0.0 {
        return None;
    }
    let correlation = covariance_sum / denominator;
    correlation
        .is_finite()
        .then(|| correlation.clamp(-1.0, 1.0))
}

fn similarity_average_ranks(values: &[f64]) -> Result<Vec<f64>, DiagError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(DiagError::InvalidInput);
    }
    let mut indexed = Vec::new();
    indexed
        .try_reserve_exact(values.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    indexed.extend(values.iter().copied().enumerate());
    indexed.sort_unstable_by(|left, right| left.1.total_cmp(&right.1));
    let mut ranks = Vec::new();
    ranks
        .try_reserve_exact(indexed.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    ranks.resize(indexed.len(), 0.0);
    let mut start = 0_usize;
    while start < indexed.len() {
        let mut end = start;
        while end + 1 < indexed.len()
            && indexed[end + 1].1.total_cmp(&indexed[start].1) == std::cmp::Ordering::Equal
        {
            end += 1;
        }
        let average = (start + end) as f64 / 2.0 + 1.0;
        for &(original, _) in &indexed[start..=end] {
            ranks[original] = average;
        }
        start = end + 1;
    }
    Ok(ranks)
}

fn residual_rank_ic_result(
    cells: &[SimilarityCell],
    declaration: &InferenceDeclaration,
) -> Result<(usize, SimilarityResult), DiagError> {
    if cells.windows(2).any(|pair| pair[0].date > pair[1].date) {
        return Err(DiagError::InvalidInput);
    }
    let mut daily = Vec::new();
    daily
        .try_reserve_exact(cells.len())
        .map_err(|_| DiagError::ResourceLimit)?;
    let mut pair_count = 0_usize;
    let mut eligible_day_count = 0_usize;
    let mut singular_peer_day_count = 0_usize;
    let mut day_start = 0_usize;
    while day_start < cells.len() {
        let mut day_end = day_start + 1;
        while day_end < cells.len() && cells[day_end].date == cells[day_start].date {
            day_end += 1;
        }
        let day = &cells[day_start..day_end];
        day_start = day_end;
        if day.len() < MIN_SIMILARITY_PAIRS {
            continue;
        }
        eligible_day_count = eligible_day_count
            .checked_add(1)
            .ok_or(DiagError::ResourceLimit)?;
        let mut left = Vec::new();
        left.try_reserve_exact(day.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        left.extend(day.iter().map(|cell| cell.left));
        let mut right = Vec::new();
        right
            .try_reserve_exact(day.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        right.extend(day.iter().map(|cell| cell.right));
        let mut label = Vec::new();
        label
            .try_reserve_exact(day.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        label.extend(day.iter().map(|cell| cell.label));
        let left_ranks = similarity_average_ranks(&left)?;
        let right_ranks = similarity_average_ranks(&right)?;
        let label_ranks = similarity_average_ranks(&label)?;
        let right_variance = variance(&right_ranks);
        if right_variance <= MIN_VARIANCE {
            singular_peer_day_count = singular_peer_day_count
                .checked_add(1)
                .ok_or(DiagError::ResourceLimit)?;
            continue;
        }
        let slope = covariance(&left_ranks, &right_ranks) / right_variance;
        if !slope.is_finite() {
            continue;
        }
        let mut residual = Vec::new();
        residual
            .try_reserve_exact(day.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        residual.extend(
            left_ranks
                .iter()
                .zip(&right_ranks)
                .map(|(left, right)| left - slope * right),
        );
        let residual_ranks = similarity_average_ranks(&residual)?;
        if let Some(value) = stable_pearson(&residual_ranks, &label_ranks) {
            daily.push(value);
            pair_count = pair_count
                .checked_add(day.len())
                .ok_or(DiagError::ResourceLimit)?;
        }
    }
    if daily.len() < 2 {
        let reason = if eligible_day_count > 0 && singular_peer_day_count == eligible_day_count {
            SimilarityNotEvaluatedReason::SingularPeerRanks
        } else {
            SimilarityNotEvaluatedReason::InsufficientEligibleDates
        };
        return Ok((pair_count, SimilarityResult::NotEvaluated { reason }));
    }
    let inference = hac_inference(&daily, declaration.measured_observation_lag);
    if &inference.declaration != declaration {
        return Err(DiagError::InvalidInput);
    }
    Ok((
        pair_count,
        SimilarityResult::ResidualRankIc {
            mean: daily.iter().sum::<f64>() / daily.len() as f64,
            inference,
        },
    ))
}

fn variance(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / values.len() as f64
}

fn covariance(left: &[f64], right: &[f64]) -> f64 {
    if left.len() != right.len() || left.is_empty() {
        return f64::NAN;
    }
    let left_mean = left.iter().sum::<f64>() / left.len() as f64;
    let right_mean = right.iter().sum::<f64>() / right.len() as f64;
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - left_mean) * (right - right_mean))
        .sum::<f64>()
        / left.len() as f64
}

fn validate_similarity_pair(pair: &SimilarityPair) -> Result<(), DiagError> {
    for fingerprint in [
        pair.common_dates_fingerprint.as_str(),
        pair.common_instruments_fingerprint.as_str(),
        pair.common_cell_mask_fingerprint.as_str(),
        pair.candidate_label_fingerprint.as_str(),
    ] {
        validate_sha256(fingerprint)?;
    }
    validate_canonical_text(&pair.code_git_hash)?;
    if pair.candidate_value_id == pair.peer_value_id
        || pair.storage_left_value_id >= pair.storage_right_value_id
        || ![&pair.candidate_value_id, &pair.peer_value_id].contains(&&pair.storage_left_value_id)
        || ![&pair.candidate_value_id, &pair.peer_value_id].contains(&&pair.storage_right_value_id)
        || pair.reference_window.start > pair.reference_window.end
        || !pair.coverage.is_finite()
        || !(0.0..=1.0).contains(&pair.coverage)
    {
        return Err(DiagError::InvalidInput);
    }
    Ok(())
}

fn similarity_key(
    pair: &SimilarityPair,
) -> (
    &FactorCandidateId,
    &HypothesisAttemptId,
    &CohortAttemptLinkId,
    &FactorReleaseId,
    &FactorValueId,
    SimilarityMethod,
) {
    (
        &pair.candidate_id,
        &pair.candidate_attempt_id,
        &pair.candidate_link_id,
        &pair.peer_release_id,
        &pair.peer_value_id,
        pair.method,
    )
}

impl OutOfSampleLedgerEntry {
    #[allow(clippy::too_many_arguments)]
    fn derive(
        family_id: HypothesisFamilyId,
        cohort_id: CohortId,
        attempt_id: HypothesisAttemptId,
        observation_image: ObservationDateImage,
        conflicting_entry_ids: Vec<OutOfSampleLedgerEntryId>,
    ) -> Result<Self, DiagError> {
        observation_image.validate()?;
        if conflicting_entry_ids
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
        {
            return Err(DiagError::InvalidInput);
        }
        let mut conflict_set = CanonicalDigest::domain(b"alfars.oos-conflicting-entry-set\0");
        for conflict in &conflicting_entry_ids {
            conflict_set.string(conflict.as_str())?;
        }
        let conflicting_entry_set_fingerprint = conflict_set.finish();
        let conflicting_entry_count = conflicting_entry_ids.len();
        let first_conflicting_entry_id = conflicting_entry_ids.first().cloned();
        let verdict = if conflicting_entry_ids.is_empty() {
            OutOfSampleVerdict::Fresh
        } else {
            OutOfSampleVerdict::Reused
        };
        let mut out = CanonicalDigest::domain(b"alfars.oos-ledger-entry\0");
        out.string(family_id.as_str())?;
        out.string(cohort_id.as_str())?;
        out.string(attempt_id.as_str())?;
        encode_image(&observation_image, &mut out)?;
        out.u16(match verdict {
            OutOfSampleVerdict::Fresh => 1,
            OutOfSampleVerdict::Reused => 2,
        });
        out.len(conflicting_entry_count)?;
        match &first_conflicting_entry_id {
            Some(value) => {
                out.u16(1);
                out.string(value.as_str())?;
            }
            None => out.u16(0),
        }
        out.string(&conflicting_entry_set_fingerprint)?;
        let id = OutOfSampleLedgerEntryId::parse(out.finish())?;
        let mut value = Self {
            format_version: FORMAT_VERSION,
            id,
            family_id,
            cohort_id,
            attempt_id,
            observation_image,
            verdict,
            conflicting_entry_count,
            first_conflicting_entry_id,
            conflicting_entry_set_fingerprint,
            deterministic_fingerprint: String::new(),
        };
        value.deterministic_fingerprint =
            complete_payload_fingerprint(b"alfars.oos-ledger-entry-payload\0", &value)?;
        Ok(value)
    }

    fn validate_shape(&self) -> Result<(), DiagError> {
        self.observation_image.validate()?;
        validate_sha256(&self.conflicting_entry_set_fingerprint)?;
        match self.verdict {
            OutOfSampleVerdict::Fresh
                if self.conflicting_entry_count == 0
                    && self.first_conflicting_entry_id.is_none() => {}
            OutOfSampleVerdict::Reused
                if self.conflicting_entry_count > 0
                    && self.first_conflicting_entry_id.is_some() => {}
            _ => return Err(DiagError::InvalidInput),
        }
        let mut out = CanonicalDigest::domain(b"alfars.oos-ledger-entry\0");
        out.string(self.family_id.as_str())?;
        out.string(self.cohort_id.as_str())?;
        out.string(self.attempt_id.as_str())?;
        encode_image(&self.observation_image, &mut out)?;
        out.u16(match self.verdict {
            OutOfSampleVerdict::Fresh => 1,
            OutOfSampleVerdict::Reused => 2,
        });
        out.len(self.conflicting_entry_count)?;
        match &self.first_conflicting_entry_id {
            Some(value) => {
                out.u16(1);
                out.string(value.as_str())?;
            }
            None => out.u16(0),
        }
        out.string(&self.conflicting_entry_set_fingerprint)?;
        let expected_id = OutOfSampleLedgerEntryId::parse(out.finish())?;
        #[derive(Serialize)]
        struct UnsignedOos<'a> {
            format_version: u16,
            id: &'a OutOfSampleLedgerEntryId,
            family_id: &'a HypothesisFamilyId,
            cohort_id: &'a CohortId,
            attempt_id: &'a HypothesisAttemptId,
            observation_image: &'a ObservationDateImage,
            verdict: OutOfSampleVerdict,
            conflicting_entry_count: usize,
            first_conflicting_entry_id: &'a Option<OutOfSampleLedgerEntryId>,
            conflicting_entry_set_fingerprint: &'a str,
            deterministic_fingerprint: &'static str,
        }
        if self.format_version != FORMAT_VERSION
            || self.id != expected_id
            || self.deterministic_fingerprint
                != complete_payload_fingerprint(
                    b"alfars.oos-ledger-entry-payload\0",
                    &UnsignedOos {
                        format_version: self.format_version,
                        id: &self.id,
                        family_id: &self.family_id,
                        cohort_id: &self.cohort_id,
                        attempt_id: &self.attempt_id,
                        observation_image: &self.observation_image,
                        verdict: self.verdict,
                        conflicting_entry_count: self.conflicting_entry_count,
                        first_conflicting_entry_id: &self.first_conflicting_entry_id,
                        conflicting_entry_set_fingerprint: &self.conflicting_entry_set_fingerprint,
                        deterministic_fingerprint: "",
                    },
                )?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

impl W2StatisticalRunRecord {
    fn validate_shape(&self) -> Result<(), DiagError> {
        self.resource_plan.validate()?;
        validate_sha256(&self.family_alias_fingerprint)?;
        validate_sha256(&self.multiple_testing_fingerprint)?;
        validate_canonical_text(&self.code_git_hash)?;
        if self.format_version != FORMAT_VERSION
            || self
                .ordered_prior_stage_outcomes
                .iter()
                .enumerate()
                .any(|(ordinal, outcome)| match outcome {
                    W2StageOutcomeEvidence::Completed { evidence } => {
                        usize::try_from(evidence.stage_ordinal).ok() != Some(ordinal)
                            || validate_sha256(&evidence.actual_input_fingerprint).is_err()
                            || validate_sha256(&evidence.receipt_fingerprint).is_err()
                    }
                    W2StageOutcomeEvidence::Skipped { evidence } => {
                        usize::try_from(evidence.stage_ordinal).ok() != Some(ordinal)
                            || validate_sha256(&evidence.owner_proof_fingerprint).is_err()
                            || validate_sha256(&evidence.deterministic_fingerprint).is_err()
                    }
                })
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }

    fn identity(&self) -> Result<W2StatisticalRunId, DiagError> {
        let payload = canonical_wire(&(
            self.format_version,
            &self.family_id,
            &self.family_alias_id,
            &self.family_alias_fingerprint,
            &self.trigger,
            &self.multiple_testing_snapshot_id,
            &self.multiple_testing_fingerprint,
            &self.resource_plan,
            &self.ordered_attempt_ids,
            &self.ordered_link_ids,
            &self.ordered_oos_entry_ids,
            &self.ordered_prior_stage_outcomes,
            &self.code_git_hash,
        ))?;
        W2StatisticalRunId::parse(domain_payload_fingerprint(
            b"alfars.w2-statistical-run\0",
            &payload,
        )?)
    }

    fn computed_fingerprint(&self) -> Result<String, DiagError> {
        #[derive(Serialize)]
        struct UnsignedRun<'a> {
            format_version: u16,
            id: &'a W2StatisticalRunId,
            family_id: &'a HypothesisFamilyId,
            family_alias_id: &'a FamilyAliasId,
            family_alias_fingerprint: &'a str,
            trigger: &'a W2StatisticalRunTrigger,
            multiple_testing_snapshot_id: &'a MultipleTestingSnapshotId,
            multiple_testing_fingerprint: &'a str,
            resource_plan: &'a W2EvidenceArtifactRef,
            ordered_attempt_ids: &'a [HypothesisAttemptId],
            ordered_link_ids: &'a [CohortAttemptLinkId],
            ordered_oos_entry_ids: &'a [OutOfSampleLedgerEntryId],
            ordered_prior_stage_outcomes: &'a [W2StageOutcomeEvidence],
            code_git_hash: &'a str,
            deterministic_fingerprint: &'static str,
        }
        let payload = canonical_wire(&UnsignedRun {
            format_version: self.format_version,
            id: &self.id,
            family_id: &self.family_id,
            family_alias_id: &self.family_alias_id,
            family_alias_fingerprint: &self.family_alias_fingerprint,
            trigger: &self.trigger,
            multiple_testing_snapshot_id: &self.multiple_testing_snapshot_id,
            multiple_testing_fingerprint: &self.multiple_testing_fingerprint,
            resource_plan: &self.resource_plan,
            ordered_attempt_ids: &self.ordered_attempt_ids,
            ordered_link_ids: &self.ordered_link_ids,
            ordered_oos_entry_ids: &self.ordered_oos_entry_ids,
            ordered_prior_stage_outcomes: &self.ordered_prior_stage_outcomes,
            code_git_hash: &self.code_git_hash,
            deterministic_fingerprint: "",
        })?;
        domain_payload_fingerprint(b"alfars.w2-statistical-run-payload\0", &payload)
    }

    pub fn validate(&self) -> Result<(), DiagError> {
        self.validate_shape()?;
        if self.id != self.identity()?
            || self.deterministic_fingerprint != self.computed_fingerprint()?
        {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }

    pub fn validate_against_plan(&self, plan: &W2StatisticalResourcePlan) -> Result<(), DiagError> {
        self.validate()?;
        plan.validate()?;
        if self.family_id != plan.family_id
            || self.family_alias_id != plan.family_alias_id
            || self.family_alias_fingerprint != plan.family_alias_fingerprint
            || self.resource_plan.owner_fingerprint != plan.deterministic_fingerprint
            || self.resource_plan.artifact_kind != "w2-statistical-resource-plan"
            || self.resource_plan.artifact_semantic_version != "w2-statistical-resource-plan-1"
            || self.code_git_hash != plan.code_git_hash
            || self.ordered_prior_stage_outcomes.len().checked_add(1) != Some(plan.stages.len())
            || !matches!(
                plan.stages.last().map(|allocation| &allocation.stage),
                Some(W2StatisticalStage::OwnerEncoding { owner_kind, .. })
                    if owner_kind == "w2-statistical-run"
            )
        {
            return Err(DiagError::InvalidInput);
        }
        match (&self.trigger, &plan.trigger) {
            (
                W2StatisticalRunTrigger::Cohort { cohort_id, .. },
                W2ResourceTrigger::Cohort {
                    cohort_id: planned, ..
                },
            ) if cohort_id == planned => {}
            (
                W2StatisticalRunTrigger::PolicyRevision { revised_policy_id },
                W2ResourceTrigger::PolicyRevision {
                    revised_policy_id: planned,
                    ..
                },
            ) if revised_policy_id == planned
                && self.ordered_attempt_ids.is_empty()
                && self.ordered_link_ids.is_empty()
                && self.ordered_oos_entry_ids.is_empty() => {}
            _ => return Err(DiagError::InvalidInput),
        }
        for (ordinal, outcome) in self.ordered_prior_stage_outcomes.iter().enumerate() {
            let allocation = plan.stages.get(ordinal).ok_or(DiagError::InvalidInput)?;
            match outcome {
                W2StageOutcomeEvidence::Completed { evidence } => {
                    if usize::try_from(evidence.stage_ordinal).ok() != Some(ordinal) {
                        return Err(DiagError::InvalidInput);
                    }
                    let expected = completed_receipt_fingerprint(
                        &plan.deterministic_fingerprint,
                        allocation,
                        &evidence.actual_input_fingerprint,
                    )?;
                    if evidence.receipt_fingerprint != expected {
                        return Err(DiagError::InvalidInput);
                    }
                }
                W2StageOutcomeEvidence::Skipped { evidence } => {
                    if usize::try_from(evidence.stage_ordinal).ok() != Some(ordinal)
                        || evidence.stage != allocation.stage
                    {
                        return Err(DiagError::InvalidInput);
                    }
                    #[derive(Serialize)]
                    struct UnsignedSkip<'a> {
                        stage_ordinal: u32,
                        stage: &'a W2StatisticalStage,
                        reason: W2StageSkipReason,
                        owner_proof_fingerprint: &'a str,
                        deterministic_fingerprint: &'static str,
                    }
                    let payload = canonical_wire(&UnsignedSkip {
                        stage_ordinal: evidence.stage_ordinal,
                        stage: &evidence.stage,
                        reason: evidence.reason,
                        owner_proof_fingerprint: &evidence.owner_proof_fingerprint,
                        deterministic_fingerprint: "",
                    })?;
                    if evidence.deterministic_fingerprint
                        != domain_payload_fingerprint(b"alfars.w2-resource-stage-skip\0", &payload)?
                    {
                        return Err(DiagError::InvalidInput);
                    }
                }
            }
        }
        Ok(())
    }
}

fn completed_receipt_fingerprint(
    plan_fingerprint: &str,
    allocation: &W2StageAllocation,
    actual_input_fingerprint: &str,
) -> Result<String, DiagError> {
    validate_sha256(plan_fingerprint)?;
    validate_sha256(actual_input_fingerprint)?;
    let receipt = W2StageReceipt {
        resource_plan_fingerprint: plan_fingerprint.to_string(),
        stage: allocation.stage.clone(),
        upper_bound_input_fingerprint: allocation.upper_bound_input_fingerprint.clone(),
        actual_input_fingerprint: actual_input_fingerprint.to_string(),
        allocation_budget_bytes: allocation.allocation_budget_bytes,
        deterministic_fingerprint: String::new(),
    };
    let payload = canonical_wire(&receipt)?;
    domain_payload_fingerprint(b"alfars.w2-resource-stage-receipt\0", &payload)
}

macro_rules! owner_codec {
    ($type:ty, $validate:ident) => {
        impl $type {
            pub fn encode_canonical(&self) -> Result<Vec<u8>, DiagError> {
                self.$validate()?;
                canonical_wire(self)
            }

            pub fn decode_canonical(bytes: &[u8]) -> Result<Self, DiagError> {
                let value: Self = decode_canonical_wire(bytes)?;
                value.$validate()?;
                if value.encode_canonical()? != bytes {
                    return Err(DiagError::InvalidInput);
                }
                Ok(value)
            }
        }
    };
}

owner_codec!(FactorFamily, validate);
owner_codec!(FactorFamilyAlias, validate);
owner_codec!(FactorFamilyPolicy, validate_shape);
owner_codec!(FactorCohort, validate_shape);
owner_codec!(HypothesisAttempt, validate);
owner_codec!(CohortAttemptLink, validate);
owner_codec!(MultipleTestingSnapshot, validate_shape);
owner_codec!(OutOfSampleLedgerEntry, validate_shape);
owner_codec!(SimilaritySnapshot, validate);
owner_codec!(SimilarityMeasurementSet, validate);
owner_codec!(W2StatisticalResourcePlan, validate);
owner_codec!(W2StatisticalRunRecord, validate);

#[cfg(test)]
struct Canonical(Vec<u8>);

#[cfg(test)]
impl Canonical {
    fn domain(domain: &[u8]) -> Self {
        Self(domain.to_vec())
    }

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    fn u16(&mut self, value: u16) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    fn len(&mut self, value: usize) -> Result<(), DiagError> {
        self.u64(u64::try_from(value).map_err(|_| DiagError::ResourceLimit)?);
        Ok(())
    }

    fn string(&mut self, value: &str) -> Result<(), DiagError> {
        self.len(value.len())?;
        self.0.extend_from_slice(value.as_bytes());
        Ok(())
    }
}

/// Allocation-free twin of `Canonical` for preimages whose only consumer is
/// SHA-256.  Each method feeds the exact bytes emitted by `Canonical`, so
/// permanent ids and fingerprints retain their existing byte preimages.
struct CanonicalDigest(Sha256);

impl CanonicalDigest {
    fn domain(domain: &[u8]) -> Self {
        let mut digest = Sha256::new();
        digest.update(domain);
        Self(digest)
    }

    fn u16(&mut self, value: u16) {
        self.0.update(value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.update(value.to_be_bytes());
    }

    fn finite_f64(&mut self, value: f64) -> Result<(), DiagError> {
        if !value.is_finite() {
            return Err(DiagError::InvalidInput);
        }
        self.u64(value.to_bits());
        Ok(())
    }

    fn f64(&mut self, value: f64) -> Result<(), DiagError> {
        self.finite_f64(value)
    }

    fn len(&mut self, value: usize) -> Result<(), DiagError> {
        self.u64(u64::try_from(value).map_err(|_| DiagError::ResourceLimit)?);
        Ok(())
    }

    fn string(&mut self, value: &str) -> Result<(), DiagError> {
        self.len(value.len())?;
        self.0.update(value.as_bytes());
        Ok(())
    }

    fn decimal_u32(&mut self, value: u32) -> Result<(), DiagError> {
        let mut digits = [0_u8; 10];
        let mut cursor = digits.len();
        let mut remaining = value;
        loop {
            cursor -= 1;
            digits[cursor] =
                b'0' + u8::try_from(remaining % 10).map_err(|_| DiagError::InvalidInput)?;
            remaining /= 10;
            if remaining == 0 {
                break;
            }
        }
        self.len(digits.len() - cursor)?;
        self.0.update(&digits[cursor..]);
        Ok(())
    }

    fn bytes(&mut self, value: &[u8]) -> Result<(), DiagError> {
        self.len(value.len())?;
        self.0.update(value);
        Ok(())
    }

    fn option_u16(&mut self, value: Option<u16>) {
        match value {
            Some(value) => {
                self.0.update([1]);
                self.u16(value);
            }
            None => self.0.update([0]),
        }
    }

    fn option_string(&mut self, value: Option<&str>) -> Result<(), DiagError> {
        match value {
            Some(value) => {
                self.0.update([1]);
                self.string(value)?;
            }
            None => self.0.update([0]),
        }
        Ok(())
    }

    fn finish(self) -> String {
        format!("{:x}", self.0.finalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::temporal::Date;
    use alfars_diag::{
        EvidenceNotEvaluatedReason, EvidenceOwner, LabelMissingReason, RawInferenceResult,
    };
    use std::process::Command;

    fn sha(label: &str) -> String {
        hex_sha256(label.as_bytes())
    }

    fn family() -> FactorFamily {
        FactorFamily::derive(
            "w2-numerical-goldens",
            FactorResearchScopeId::parse(sha("research-scope")).expect("scope id"),
            LabelCaliber::SameDateCloseOverExRightPrevClose,
            FactorEffectCaliber::PositiveMeanHoldoutRankIc,
        )
        .expect("family")
    }

    fn inference(p_value: Option<f64>, effect: f64, standard_error: f64) -> InferenceEvidence {
        let declaration = InferenceDeclaration {
            method: "NeweyWestBartlettMeasuredObservation".into(),
            method_version: "newey-west-centered.v1".into(),
            measured_observation_lag: 1,
            roundoff_policy: "ScaleAware64Epsilon".into(),
        };
        let result = match p_value {
            Some(raw_two_sided_p_value) => EvidenceState::Evaluated {
                value: RawInferenceResult {
                    effect,
                    standard_error,
                    statistic: effect / standard_error,
                    observation_count: 20,
                    raw_two_sided_p_value,
                },
            },
            None => EvidenceState::NotEvaluated {
                reason: EvidenceNotEvaluatedReason::MissingRequiredEvidence,
                owner: EvidenceOwner::Diag,
            },
        };
        InferenceEvidence {
            declaration,
            result,
        }
    }

    fn attempt(
        family_id: &HypothesisFamilyId,
        seed: &str,
        dates: &[u64],
        p_value: Option<f64>,
        effect: f64,
        standard_error: f64,
    ) -> HypothesisAttempt {
        let factor_date_image = ObservationDateImage::derive(
            sha("calendar"),
            dates.iter().copied().map(TradingDate::from_days).collect(),
        )
        .expect("factor date image");
        let label_observation_image = factor_date_image.clone();
        let inference = inference(p_value, effect, standard_error);
        let holdout = HoldoutInference::derive(
            sha(&format!("rank-ic-{seed}")),
            factor_date_image,
            label_observation_image,
            inference,
        )
        .expect("holdout inference");
        HypothesisAttempt::derive(
            family_id.clone(),
            FactorValueContentId::parse(sha(&format!("content-{seed}"))).expect("content id"),
            sha("label-source"),
            sha("test-declaration"),
            holdout,
        )
        .expect("attempt")
    }

    fn assert_close(left: f64, right: f64, tolerance: f64) {
        assert!(
            (left - right).abs() <= tolerance,
            "left={left}, right={right}"
        );
    }

    fn assert_owner_wire_len<T: serde::Serialize>(value: &T) {
        let measured = alfars_core::owner_wire::canonical_owner_wire_len(value)
            .expect("allocation-free canonical owner length");
        let encoded =
            alfars_core::owner_wire::canonical_owner_wire(value).expect("canonical owner bytes");
        assert_eq!(
            measured,
            u64::try_from(encoded.len()).expect("canonical owner length fits u64")
        );
    }

    fn policy_fixture() -> (
        FactorFamily,
        FactorFamilyAlias,
        FactorFamilyPolicy,
        FactorFamilyPolicy,
        Vec<HypothesisAttempt>,
        Vec<OutOfSampleLedgerEntry>,
    ) {
        let family = family();
        let alias = FactorFamilyAlias::derive(
            family.id.clone(),
            "resource-family",
            "resource execution fixture",
            "alfars",
            1,
        )
        .expect("alias");
        let prior = FactorFamilyPolicy::initial(
            family.id.clone(),
            FalseDiscoveryRateMethod::BenjaminiHochberg,
            0.05,
            0.01,
            0.8,
        )
        .expect("prior policy");
        let revised = FactorFamilyPolicy::revise(
            &prior,
            FalseDiscoveryRateMethod::BenjaminiYekutieli,
            0.025,
            0.01,
            0.8,
            true,
        )
        .expect("revised policy");
        let mut attempts = vec![
            attempt(&family.id, "plan-a", &[1, 2], Some(0.01), 0.03, 0.01),
            attempt(&family.id, "plan-b", &[3, 4], Some(0.04), 0.02, 0.01),
        ];
        attempts.sort_by(|left, right| left.id.cmp(&right.id));
        let cohort = CohortId::parse(sha("resource-cohort")).expect("cohort id");
        let mut oos = attempts
            .iter()
            .map(|value| {
                OutOfSampleLedgerEntry::derive(
                    family.id.clone(),
                    cohort.clone(),
                    value.id.clone(),
                    value.label_observation_image.clone(),
                    Vec::new(),
                )
                .expect("OOS entry")
            })
            .collect::<Vec<_>>();
        oos.sort_by(|left, right| left.id.cmp(&right.id));
        (family, alias, prior, revised, attempts, oos)
    }

    fn policy_plan(cap: u64) -> Result<W2StatisticalResourcePlan, DiagError> {
        let (family, alias, prior, revised, attempts, oos) = policy_fixture();
        plan_w2_policy_resources(&W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &alias,
            prior_policy: &prior,
            revised_policy: &revised,
            prior_attempts: &attempts,
            prior_out_of_sample_entries: &oos,
            max_task_allocation_bytes: cap,
            code_git_hash: "test-build",
        })
    }

    fn execute_policy_through_run() -> (W2StatisticalResourcePlan, W2StatisticalRunRecord) {
        execute_policy_fixture_through_run(policy_fixture(), 64 * 1024 * 1024)
    }

    fn execute_policy_fixture_through_run(
        (family, alias, prior, revised, attempts, oos): (
            FactorFamily,
            FactorFamilyAlias,
            FactorFamilyPolicy,
            FactorFamilyPolicy,
            Vec<HypothesisAttempt>,
            Vec<OutOfSampleLedgerEntry>,
        ),
        cap: u64,
    ) -> (W2StatisticalResourcePlan, W2StatisticalRunRecord) {
        let plan = plan_w2_policy_resources(&W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &alias,
            prior_policy: &prior,
            revised_policy: &revised,
            prior_attempts: &attempts,
            prior_out_of_sample_entries: &oos,
            max_task_allocation_bytes: cap,
            code_git_hash: "test-build",
        })
        .expect("policy plan");
        let mut execution = Arc::new(plan.clone()).begin_execution().expect("execution");
        execution
            .bind_policy_owner_inputs(&family, &alias, &prior, &revised)
            .expect("bind policy owners");
        let output = test_factor_policy_revision(
            &mut execution,
            PolicyRevisionTestInput {
                family: family.clone(),
                prior_policy: prior,
                revised_policy: revised.clone(),
                prior_attempts: attempts,
                prior_out_of_sample_entries: oos,
            },
        )
        .expect("policy statistics");
        for owner in [
            W2OwnerEncodingInput::Family(&family),
            W2OwnerEncodingInput::FamilyAlias(&alias),
            W2OwnerEncodingInput::FamilyPolicy(&revised),
            W2OwnerEncodingInput::MultipleTesting(&output.multiple_testing),
            W2OwnerEncodingInput::ResourcePlan(&plan),
        ] {
            let (encoding, receipt) =
                prepare_next_w2_owner_encoding(&mut execution, owner).expect("owner encoding");
            assert!(!encoding.canonical_payload.is_empty());
            assert!(!receipt.deterministic_fingerprint.is_empty());
            drop(encoding);
        }
        let resource_plan = W2EvidenceArtifactRef {
            artifact_id: WarehouseArtifactId::parse(sha("resource-plan-artifact"))
                .expect("artifact id"),
            artifact_kind: "w2-statistical-resource-plan".into(),
            artifact_semantic_version: "w2-statistical-resource-plan-1".into(),
            owner_fingerprint: plan.deterministic_fingerprint.clone(),
        };
        execution
            .register_prepared_owner_artifact(&plan.deterministic_fingerprint, &resource_plan)
            .expect("register prepared resource plan");
        let (encoding, receipt) = prepare_final_w2_statistical_run(
            &mut execution,
            W2StatisticalRunInput {
                family_id: family.id,
                family_alias_id: alias.id,
                family_alias_fingerprint: alias.deterministic_fingerprint,
                trigger: W2StatisticalRunTrigger::PolicyRevision {
                    revised_policy_id: revised.id,
                },
                multiple_testing_snapshot_id: output.multiple_testing.id,
                multiple_testing_fingerprint: output.multiple_testing.deterministic_fingerprint,
                resource_plan,
                ordered_attempt_ids: Vec::new(),
                ordered_link_ids: Vec::new(),
                ordered_oos_entry_ids: Vec::new(),
                code_git_hash: "test-build".into(),
            },
        )
        .expect("final run encoding");
        assert!(!receipt.deterministic_fingerprint.is_empty());
        let bytes = encoding.canonical_payload.clone();
        drop(encoding);
        assert_eq!(execution.completed_outcomes.len(), 1);
        assert!(execution.completed_outcomes.capacity() >= plan.stages.len());
        let record = W2StatisticalRunRecord::decode_canonical(&bytes).expect("run decode");
        record.validate_against_plan(&plan).expect("run replay");
        (plan, record)
    }

    fn plan_with_exact_alias() -> (W2StatisticalResourcePlan, FactorCandidateId) {
        let mut plan = policy_plan(64 * 1024 * 1024).expect("base plan");
        let candidate_id = FactorCandidateId::parse(sha("alias-candidate")).expect("candidate id");
        let expected_attempt_id =
            HypothesisAttemptId::parse(sha("alias-attempt")).expect("attempt id");
        let release_id = FactorReleaseId::parse(sha("alias-release")).expect("release id");
        let value_id = FactorValueId::parse(sha("alias-value")).expect("value id");
        let performance_id =
            PerformanceSnapshotId::parse(sha("alias-performance")).expect("performance id");
        plan.candidate_bounds = vec![W2CandidateResourceBound {
            candidate_ordinal: 0,
            candidate_id: candidate_id.clone(),
            definition_id: FactorDefinitionId::parse(sha("alias-definition"))
                .expect("definition id"),
            release_id: release_id.clone(),
            evaluation_id: FactorEvaluationId::parse(sha("alias-evaluation"))
                .expect("evaluation id"),
            release_input_fingerprint: sha("alias-release-input"),
            value_id: value_id.clone(),
            value_content_id: FactorValueContentId::parse(sha("alias-content"))
                .expect("content id"),
            performance_id: Some(performance_id.clone()),
            report_fingerprint: Some(sha("alias-report")),
            binding_fingerprint: Some(sha("alias-binding")),
            formation_incomplete: None,
            test_declaration_fingerprint: sha("alias-test"),
            expected_attempt_id: expected_attempt_id.clone(),
            factor_panel_fingerprint: sha("alias-panel"),
            participation_mask_fingerprint: "owner-mask-token".into(),
            value_source_fingerprint: sha("alias-source"),
            date_count: 2,
            instrument_count: 2,
            value_cell_count: 4,
            label_cell_count: 4,
            dated_rank_ic_count: 2,
        }];
        plan.alias_declarations = vec![
            W2ExactAliasDeclaration::derive(
                0,
                candidate_id.clone(),
                release_id.clone(),
                value_id.clone(),
                Some(performance_id.clone()),
                FactorCandidateId::parse(sha("representative-candidate")).expect("candidate id"),
                release_id,
                value_id,
                Some(performance_id),
                expected_attempt_id.clone(),
                W2AliasRepresentative::Prior {
                    representative_link_id: CohortAttemptLinkId::parse(sha("representative-link"))
                        .expect("link id"),
                    representative_attempt_id: expected_attempt_id,
                    representative_oos_entry_id: OutOfSampleLedgerEntryId::parse(sha(
                        "representative-oos",
                    ))
                    .expect("OOS id"),
                },
                ExactDuplicateBasis::EvaluationSemantics,
                None,
                None,
            )
            .expect("alias declaration"),
        ];
        (plan, candidate_id)
    }

    #[test]
    fn factor_warehouse_family() {
        let value = family();
        value.validate().expect("family owner validation");
        assert_eq!(
            alfars_core::owner_wire::canonical_owner_wire_len(&value)
                .expect("allocation-free owner length"),
            u64::try_from(value.encode_canonical().expect("encode").len())
                .expect("owner length fits u64")
        );
        assert_eq!(
            FactorFamily::decode_canonical(&value.encode_canonical().expect("encode"))
                .expect("decode"),
            value
        );
    }

    #[test]
    fn factor_warehouse_closed_owner_unknown_field_rejected() {
        let value = family();
        let mut json = serde_json::to_value(&value).expect("family JSON value");
        json.as_object_mut()
            .expect("family object")
            .insert("foreign_field".into(), serde_json::Value::Bool(true));
        let bytes =
            alfars_core::owner_wire::canonical_owner_wire(&json).expect("foreign canonical bytes");
        assert!(FactorFamily::decode_canonical(&bytes).is_err());
    }

    #[test]
    fn factor_warehouse_family_scope_owner_exact() {
        let first = family();
        let second = FactorFamily::derive(
            "w2-numerical-goldens",
            FactorResearchScopeId::parse(sha("different-research-scope")).expect("scope id"),
            LabelCaliber::SameDateCloseOverExRightPrevClose,
            FactorEffectCaliber::PositiveMeanHoldoutRankIc,
        )
        .expect("second family");
        assert_ne!(first.research_scope_id, second.research_scope_id);
        assert_ne!(first.id, second.id);
    }

    #[test]
    fn factor_warehouse_w2_streaming_canonical_digest_byte_parity() {
        let domain = b"alfars.w2-streaming-parity\0";
        let mut bytes = Canonical::domain(domain);
        bytes.u16(7);
        bytes.u64(11);
        bytes.u64(0.125_f64.to_bits());
        bytes.string("stable-text").expect("canonical text");
        bytes.len(3).expect("byte length");
        bytes.0.extend_from_slice(&[1, 2, 3]);
        bytes.0.push(1);
        bytes.u16(19);
        bytes.0.push(1);
        bytes.string("optional").expect("optional string");
        bytes.string("42").expect("decimal ordinal");

        let mut streaming = CanonicalDigest::domain(domain);
        streaming.u16(7);
        streaming.u64(11);
        streaming.f64(0.125).expect("finite value");
        streaming.string("stable-text").expect("streaming text");
        streaming.bytes(&[1, 2, 3]).expect("streaming bytes");
        streaming.option_u16(Some(19));
        streaming
            .option_string(Some("optional"))
            .expect("streaming optional string");
        streaming.decimal_u32(42).expect("streaming decimal");

        assert_eq!(streaming.finish(), hex_sha256(bytes.as_bytes()));
    }

    #[test]
    fn factor_warehouse_w2_resource_plan_input_streaming_byte_parity() {
        let value = family();
        let legacy_payload = serde_json::to_vec(&value).expect("legacy compact JSON");
        let mut legacy = Sha256::new();
        legacy.update(
            u64::try_from(legacy_payload.len())
                .expect("payload length")
                .to_be_bytes(),
        );
        legacy.update(&legacy_payload);

        let mut streaming = Sha256::new();
        update_resource_input_digest(&mut streaming, &value).expect("streaming plan input");
        assert_eq!(
            format!("{:x}", streaming.finalize()),
            format!("{:x}", legacy.finalize())
        );
    }

    #[test]
    fn factor_warehouse_w2_resource_preflight_rejects_before_allocation() {
        assert!(matches!(policy_plan(4096), Err(DiagError::ResourceLimit)));
    }

    #[test]
    fn factor_warehouse_w2_resource_pre_result_upper_bound_exact() {
        let plan = policy_plan(64 * 1024 * 1024).expect("resource plan");
        assert!(plan.stages.iter().all(|stage| {
            stage.planned_peak_bytes > 0
                && stage.planned_peak_bytes == stage.allocation_budget_bytes
                && stage.allocation_budget_bytes <= plan.max_task_allocation_bytes
        }));
        assert_eq!(
            plan.encoding_bound
                .ordered_owner_kind_counts
                .last()
                .map(|row| row.0.as_str()),
            Some("w2-statistical-run")
        );
        let exact_cap = plan
            .stages
            .iter()
            .map(|stage| stage.planned_peak_bytes)
            .max()
            .expect("non-empty stage roster");
        let exact = policy_plan(exact_cap).expect("exact stage cap is accepted");
        assert_eq!(exact.max_task_allocation_bytes, exact_cap);
        assert!(matches!(
            policy_plan(exact_cap - 1),
            Err(DiagError::ResourceLimit)
        ));
    }

    #[test]
    fn factor_warehouse_w2_large_owner_bound_and_retained_outcomes_exact() {
        let (family, _, prior, revised, attempts, oos) = policy_fixture();
        let alias = FactorFamilyAlias::derive(
            family.id.clone(),
            "large-owner-family",
            "x".repeat(20 * 1024),
            "alfars",
            2,
        )
        .expect("large but valid alias");
        let make_plan = |cap| {
            plan_w2_policy_resources(&W2PolicyResourcePlanInput {
                family: &family,
                family_alias: &alias,
                prior_policy: &prior,
                revised_policy: &revised,
                prior_attempts: &attempts,
                prior_out_of_sample_entries: &oos,
                max_task_allocation_bytes: cap,
                code_git_hash: "test-build",
            })
        };
        let plan = make_plan(64 * 1024 * 1024).expect("large-owner plan");
        let alias_maximum = plan
            .encoding_bound
            .ordered_owner_maximum_payload_bytes
            .iter()
            .find(|(kind, _)| kind == "factor-family-alias")
            .map(|(_, bytes)| *bytes)
            .expect("alias bound");
        assert!(alias_maximum > 16 * 1024);
        let (alias_payload, alias_scratch, alias_encoder_peak) =
            alfars_core::owner_wire::canonical_owner_wire_allocation(&alias)
                .expect("exact bounded encoder allocation profile");
        assert!(alias_payload > 20 * 1024);
        assert!(alias_scratch > 20 * 1024);
        assert!(matches!(
            alfars_core::owner_wire::canonical_owner_wire_bounded(&alias, alias_encoder_peak - 1),
            Err(DiagError::ResourceLimit)
        ));
        assert_eq!(
            alfars_core::owner_wire::canonical_owner_wire_bounded(&alias, alias_encoder_peak)
                .expect("exact encoder peak succeeds"),
            alias.encode_canonical().expect("canonical alias")
        );
        let exact_cap = plan
            .stages
            .iter()
            .map(|stage| stage.planned_peak_bytes)
            .max()
            .expect("stage maximum");
        assert!(make_plan(exact_cap).is_ok());
        assert!(matches!(
            make_plan(exact_cap - 1),
            Err(DiagError::ResourceLimit)
        ));
        let owner_peaks = plan
            .stages
            .iter()
            .filter_map(|stage| match &stage.stage {
                W2StatisticalStage::OwnerEncoding { .. } => Some(stage.planned_peak_bytes),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(owner_peaks.windows(2).all(|pair| pair[0] < pair[1]));
        let (executed_plan, run) = execute_policy_fixture_through_run(
            (family, alias, prior, revised, attempts, oos),
            exact_cap,
        );
        assert_eq!(executed_plan.max_task_allocation_bytes, exact_cap);
        assert_eq!(
            run.resource_plan.owner_fingerprint,
            executed_plan.deterministic_fingerprint
        );
        let run_maximum = executed_plan
            .encoding_bound
            .ordered_owner_maximum_payload_bytes
            .iter()
            .find(|(kind, _)| kind == "w2-statistical-run")
            .map(|(_, bytes)| *bytes)
            .expect("run payload bound");
        let run_encoder_budget = owner_encoder_budget(run_maximum).expect("run encoder budget");
        let (run_payload, run_scratch, run_encoder_peak) =
            alfars_core::owner_wire::canonical_owner_wire_allocation(&run)
                .expect("specialized final-run encoder profile");
        assert!(run_payload <= run_maximum);
        assert!(run_scratch > 0);
        assert!(run_encoder_peak <= run_encoder_budget);
        assert!(matches!(
            alfars_core::owner_wire::canonical_owner_wire_bounded(&run, run_encoder_peak - 1),
            Err(DiagError::ResourceLimit)
        ));
        assert_eq!(
            alfars_core::owner_wire::canonical_owner_wire_bounded(&run, run_encoder_peak)
                .expect("exact final-run encoder peak succeeds"),
            run.encode_canonical().expect("canonical final run")
        );
        assert_eq!(
            run.ordered_prior_stage_outcomes.len() + 1,
            executed_plan.stages.len()
        );
    }

    #[test]
    fn factor_warehouse_w2_execution_serial_completion() {
        let (plan, record) = execute_policy_through_run();
        assert_eq!(
            record.ordered_prior_stage_outcomes.len() + 1,
            plan.stages.len()
        );
        for (ordinal, outcome) in record.ordered_prior_stage_outcomes.iter().enumerate() {
            let recorded = match outcome {
                W2StageOutcomeEvidence::Completed { evidence } => evidence.stage_ordinal,
                W2StageOutcomeEvidence::Skipped { evidence } => evidence.stage_ordinal,
            };
            assert_eq!(usize::try_from(recorded).expect("ordinal"), ordinal);
        }
    }

    #[test]
    fn factor_warehouse_w2_execution_candidate_identity() {
        let (plan, candidate_id) = plan_with_exact_alias();
        let foreign = FactorCandidateId::parse(sha("foreign-candidate")).expect("candidate id");
        assert!(
            !plan
                .requires_holdout(0, &candidate_id)
                .expect("planned candidate")
        );
        assert!(plan.requires_holdout(0, &foreign).is_err());
    }

    #[test]
    fn factor_warehouse_w2_execution_full_subset_input_exact() {
        let (family, alias, prior, revised, attempts, oos) = policy_fixture();
        let plan = plan_w2_policy_resources(&W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &alias,
            prior_policy: &prior,
            revised_policy: &revised,
            prior_attempts: &attempts,
            prior_out_of_sample_entries: &oos,
            max_task_allocation_bytes: 64 * 1024 * 1024,
            code_git_hash: "test-build",
        })
        .expect("policy plan");
        let mut execution = Arc::new(plan).begin_execution().expect("execution");
        execution
            .bind_policy_owner_inputs(&family, &alias, &prior, &revised)
            .expect("bind policy owners");
        assert!(
            test_factor_policy_revision(
                &mut execution,
                PolicyRevisionTestInput {
                    family,
                    prior_policy: prior,
                    revised_policy: revised,
                    prior_attempts: attempts[1..].to_vec(),
                    prior_out_of_sample_entries: oos,
                },
            )
            .is_err()
        );
        assert_eq!(execution.state, W2ExecutionState::Poisoned);
    }

    #[test]
    fn factor_warehouse_w2_owner_encoding_one_live_payload() {
        let (family, alias, prior, revised, attempts, oos) = policy_fixture();
        let plan = plan_w2_policy_resources(&W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &alias,
            prior_policy: &prior,
            revised_policy: &revised,
            prior_attempts: &attempts,
            prior_out_of_sample_entries: &oos,
            max_task_allocation_bytes: 64 * 1024 * 1024,
            code_git_hash: "test-build",
        })
        .expect("policy plan");
        let mut execution = Arc::new(plan).begin_execution().expect("execution");
        execution
            .bind_policy_owner_inputs(&family, &alias, &prior, &revised)
            .expect("bind policy owners");
        test_factor_policy_revision(
            &mut execution,
            PolicyRevisionTestInput {
                family: family.clone(),
                prior_policy: prior,
                revised_policy: revised,
                prior_attempts: attempts,
                prior_out_of_sample_entries: oos,
            },
        )
        .expect("policy statistics");
        let (first, _) =
            prepare_next_w2_owner_encoding(&mut execution, W2OwnerEncodingInput::Family(&family))
                .expect("family encoding");
        assert_eq!(first.artifact_kind, "factor-family");
        drop(first);
        let (second, _) = prepare_next_w2_owner_encoding(
            &mut execution,
            W2OwnerEncodingInput::FamilyAlias(&alias),
        )
        .expect("alias encoding after first payload dropped");
        assert_eq!(second.artifact_kind, "factor-family-alias");
    }

    #[test]
    fn factor_warehouse_w2_owner_encoding_exact_instance_and_final_run_join() {
        let (family, alias, prior, revised, attempts, oos) = policy_fixture();
        let plan = plan_w2_policy_resources(&W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &alias,
            prior_policy: &prior,
            revised_policy: &revised,
            prior_attempts: &attempts,
            prior_out_of_sample_entries: &oos,
            max_task_allocation_bytes: 64 * 1024 * 1024,
            code_git_hash: "test-build",
        })
        .expect("policy plan");
        let foreign_alias = FactorFamilyAlias::derive(
            family.id.clone(),
            "foreign-alias",
            "owner-valid but not plan-bound",
            "alfars",
            99,
        )
        .expect("foreign alias");
        let mut foreign_execution = Arc::new(plan.clone()).begin_execution().expect("execution");
        foreign_execution
            .bind_policy_owner_inputs(&family, &alias, &prior, &revised)
            .expect("bind policy owners");
        let foreign_output = test_factor_policy_revision(
            &mut foreign_execution,
            PolicyRevisionTestInput {
                family: family.clone(),
                prior_policy: prior.clone(),
                revised_policy: revised.clone(),
                prior_attempts: attempts.clone(),
                prior_out_of_sample_entries: oos.clone(),
            },
        )
        .expect("policy statistics");
        let (family_encoding, _) = prepare_next_w2_owner_encoding(
            &mut foreign_execution,
            W2OwnerEncodingInput::Family(&family),
        )
        .expect("family encoding");
        drop(family_encoding);
        assert!(
            prepare_next_w2_owner_encoding(
                &mut foreign_execution,
                W2OwnerEncodingInput::FamilyAlias(&foreign_alias),
            )
            .is_err()
        );
        assert_eq!(foreign_execution.state, W2ExecutionState::Poisoned);
        assert!(
            !foreign_output
                .multiple_testing
                .deterministic_fingerprint
                .is_empty()
        );

        let mut run_execution = Arc::new(plan.clone()).begin_execution().expect("execution");
        run_execution
            .bind_policy_owner_inputs(&family, &alias, &prior, &revised)
            .expect("bind policy owners");
        let output = test_factor_policy_revision(
            &mut run_execution,
            PolicyRevisionTestInput {
                family: family.clone(),
                prior_policy: prior,
                revised_policy: revised.clone(),
                prior_attempts: attempts,
                prior_out_of_sample_entries: oos,
            },
        )
        .expect("policy statistics");
        for owner in [
            W2OwnerEncodingInput::Family(&family),
            W2OwnerEncodingInput::FamilyAlias(&alias),
            W2OwnerEncodingInput::FamilyPolicy(&revised),
            W2OwnerEncodingInput::MultipleTesting(&output.multiple_testing),
            W2OwnerEncodingInput::ResourcePlan(&plan),
        ] {
            let (encoding, _) = prepare_next_w2_owner_encoding(&mut run_execution, owner)
                .expect("bound owner encoding");
            drop(encoding);
        }
        let resource_plan = W2EvidenceArtifactRef {
            artifact_id: WarehouseArtifactId::parse(sha("bound-resource-plan"))
                .expect("artifact id"),
            artifact_kind: "w2-statistical-resource-plan".into(),
            artifact_semantic_version: "w2-statistical-resource-plan-1".into(),
            owner_fingerprint: plan.deterministic_fingerprint.clone(),
        };
        run_execution
            .register_prepared_owner_artifact(&plan.deterministic_fingerprint, &resource_plan)
            .expect("register prepared resource plan");
        let mut foreign_resource_plan = resource_plan.clone();
        foreign_resource_plan.artifact_id =
            WarehouseArtifactId::parse(sha("foreign-bound-resource-plan"))
                .expect("foreign artifact id");
        assert!(
            prepare_final_w2_statistical_run(
                &mut run_execution,
                W2StatisticalRunInput {
                    family_id: family.id,
                    family_alias_id: alias.id,
                    family_alias_fingerprint: alias.deterministic_fingerprint,
                    trigger: W2StatisticalRunTrigger::PolicyRevision {
                        revised_policy_id: revised.id,
                    },
                    multiple_testing_snapshot_id: output.multiple_testing.id,
                    multiple_testing_fingerprint: output.multiple_testing.deterministic_fingerprint,
                    resource_plan: foreign_resource_plan,
                    ordered_attempt_ids: Vec::new(),
                    ordered_link_ids: Vec::new(),
                    ordered_oos_entry_ids: Vec::new(),
                    code_git_hash: "test-build".into(),
                },
            )
            .is_err()
        );
        assert_eq!(run_execution.state, W2ExecutionState::Poisoned);
    }

    #[test]
    fn factor_warehouse_w2_final_run_foreign_similarity_artifact_rejected() {
        let (family, alias, prior, revised, attempts, oos) = policy_fixture();
        let plan = plan_w2_policy_resources(&W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &alias,
            prior_policy: &prior,
            revised_policy: &revised,
            prior_attempts: &attempts,
            prior_out_of_sample_entries: &oos,
            max_task_allocation_bytes: 64 * 1024 * 1024,
            code_git_hash: "test-build",
        })
        .expect("policy plan");
        let mut execution = Arc::new(plan.clone()).begin_execution().expect("execution");
        execution
            .bind_policy_owner_inputs(&family, &alias, &prior, &revised)
            .expect("bind policy owners");
        let output = test_factor_policy_revision(
            &mut execution,
            PolicyRevisionTestInput {
                family: family.clone(),
                prior_policy: prior,
                revised_policy: revised.clone(),
                prior_attempts: attempts,
                prior_out_of_sample_entries: oos,
            },
        )
        .expect("policy statistics");
        for owner in [
            W2OwnerEncodingInput::Family(&family),
            W2OwnerEncodingInput::FamilyAlias(&alias),
            W2OwnerEncodingInput::FamilyPolicy(&revised),
            W2OwnerEncodingInput::MultipleTesting(&output.multiple_testing),
            W2OwnerEncodingInput::ResourcePlan(&plan),
        ] {
            let (encoding, _) = prepare_next_w2_owner_encoding(&mut execution, owner)
                .expect("bound owner encoding");
            drop(encoding);
        }
        let resource_plan = W2EvidenceArtifactRef {
            artifact_id: WarehouseArtifactId::parse(sha("similarity-resource-plan"))
                .expect("artifact id"),
            artifact_kind: "w2-statistical-resource-plan".into(),
            artifact_semantic_version: "w2-statistical-resource-plan-1".into(),
            owner_fingerprint: plan.deterministic_fingerprint.clone(),
        };
        execution
            .register_prepared_owner_artifact(&plan.deterministic_fingerprint, &resource_plan)
            .expect("register prepared resource plan");
        let cohort_id = CohortId::parse(sha("similarity-artifact-cohort")).expect("cohort id");
        let measurement_fingerprint = sha("prepared-similarity-owner");
        execution.expected_run_outputs = Some(W2ExpectedRunOutputs {
            trigger_cohort_id: Some(cohort_id.clone()),
            revised_policy_id: None,
            multiple_testing_snapshot_id: output.multiple_testing.id.clone(),
            multiple_testing_fingerprint: output.multiple_testing.deterministic_fingerprint.clone(),
            ordered_attempt_ids: Vec::new(),
            ordered_link_ids: Vec::new(),
            ordered_oos_entry_ids: Vec::new(),
            similarity_measurement_fingerprint: Some(measurement_fingerprint.clone()),
        });
        let prepared_similarity = W2EvidenceArtifactRef {
            artifact_id: WarehouseArtifactId::parse(sha("prepared-similarity-artifact"))
                .expect("artifact id"),
            artifact_kind: "factor-similarity-measurement".into(),
            artifact_semantic_version: "factor-similarity-measurement-1".into(),
            owner_fingerprint: measurement_fingerprint.clone(),
        };
        execution
            .register_prepared_owner_artifact(&measurement_fingerprint, &prepared_similarity)
            .expect("register prepared similarity artifact");
        let mut foreign_similarity = prepared_similarity;
        foreign_similarity.artifact_id =
            WarehouseArtifactId::parse(sha("foreign-similarity-artifact"))
                .expect("foreign artifact id");
        assert!(
            prepare_final_w2_statistical_run(
                &mut execution,
                W2StatisticalRunInput {
                    family_id: family.id,
                    family_alias_id: alias.id,
                    family_alias_fingerprint: alias.deterministic_fingerprint,
                    trigger: W2StatisticalRunTrigger::Cohort {
                        cohort_id,
                        similarity_measurement: Some(foreign_similarity),
                    },
                    multiple_testing_snapshot_id: output.multiple_testing.id,
                    multiple_testing_fingerprint: output.multiple_testing.deterministic_fingerprint,
                    resource_plan,
                    ordered_attempt_ids: Vec::new(),
                    ordered_link_ids: Vec::new(),
                    ordered_oos_entry_ids: Vec::new(),
                    code_git_hash: "test-build".into(),
                },
            )
            .is_err()
        );
        assert_eq!(execution.state, W2ExecutionState::Poisoned);
    }

    #[test]
    fn factor_warehouse_owner_payload_fingerprint_all_kinds() {
        let source = include_str!("diag.rs");
        for kind in [
            "factor-family",
            "factor-family-alias",
            "factor-family-policy",
            "factor-cohort",
            "factor-hypothesis-attempt",
            "factor-cohort-attempt-link",
            "factor-multiple-testing-snapshot",
            "factor-oos-ledger-entry",
            "factor-similarity-measurement",
            "w2-statistical-resource-plan",
            "w2-statistical-run",
        ] {
            assert!(source.contains(kind), "missing owner dispatch: {kind}");
        }
        let (family, alias, prior, revised, attempts, oos) = policy_fixture();
        let plan = plan_w2_policy_resources(&W2PolicyResourcePlanInput {
            family: &family,
            family_alias: &alias,
            prior_policy: &prior,
            revised_policy: &revised,
            prior_attempts: &attempts,
            prior_out_of_sample_entries: &oos,
            max_task_allocation_bytes: 64 * 1024 * 1024,
            code_git_hash: "test-build",
        })
        .expect("policy plan");
        let mut execution = Arc::new(plan.clone()).begin_execution().expect("execution");
        execution
            .bind_policy_owner_inputs(&family, &alias, &prior, &revised)
            .expect("bind policy owners");
        let policy_output = test_factor_policy_revision(
            &mut execution,
            PolicyRevisionTestInput {
                family: family.clone(),
                prior_policy: prior.clone(),
                revised_policy: revised.clone(),
                prior_attempts: attempts.clone(),
                prior_out_of_sample_entries: oos.clone(),
            },
        )
        .expect("policy statistics");
        let mut candidate_ids = vec![
            FactorCandidateId::parse(sha("owner-length-candidate-a")).expect("candidate id"),
            FactorCandidateId::parse(sha("owner-length-candidate-b")).expect("candidate id"),
        ];
        candidate_ids.sort();
        let cohort = FactorCohort::freeze(
            &family,
            &prior,
            candidate_ids.clone(),
            sha("owner-length-test-declaration"),
            "owner-length-cutoff",
            1,
            1,
            1,
            "owner-length-submission",
            sha("owner-length-submission-fingerprint"),
        )
        .expect("cohort owner");
        let attempt = &attempts[0];
        let entry = oos
            .iter()
            .find(|entry| entry.attempt_id == attempt.id)
            .expect("attempt OOS owner");
        let link = CohortAttemptLink::derive(
            cohort.id.clone(),
            candidate_ids[0].clone(),
            FactorReleaseId::parse(sha("owner-length-release")).expect("release id"),
            FactorValueId::parse(sha("owner-length-value")).expect("value id"),
            PerformanceSnapshotId::parse(sha("owner-length-performance")).expect("performance id"),
            attempt.id.clone(),
            entry.id.clone(),
            None,
        )
        .expect("cohort link owner");
        let similarity = SimilarityMeasurementSet::derive(
            family.id.clone(),
            cohort.id.clone(),
            policy_output.multiple_testing.id.clone(),
            policy_output
                .multiple_testing
                .deterministic_fingerprint
                .clone(),
            DateRange::new(
                Date::from_civil(2020, 1, 1).expect("window start"),
                Date::from_civil(2020, 1, 2).expect("window end"),
            )
            .expect("reference window"),
            Vec::new(),
        )
        .expect("similarity owner");
        let (_, record) = execute_policy_through_run();
        assert_owner_wire_len(&family);
        assert_owner_wire_len(&alias);
        assert_owner_wire_len(&revised);
        assert_owner_wire_len(&cohort);
        assert_owner_wire_len(attempt);
        assert_owner_wire_len(&link);
        assert_owner_wire_len(&policy_output.multiple_testing);
        assert_owner_wire_len(entry);
        assert_owner_wire_len(&similarity);
        assert_owner_wire_len(&plan);
        assert_owner_wire_len(&record);
        assert_eq!(
            record.resource_plan.owner_fingerprint,
            plan.deterministic_fingerprint
        );
    }

    #[test]
    fn factor_warehouse_w2_outcome_restart_recomputable() {
        let (plan, record) = execute_policy_through_run();
        record.validate_against_plan(&plan).expect("restart replay");
        let mut tampered = record;
        let W2StageOutcomeEvidence::Completed { evidence } =
            &mut tampered.ordered_prior_stage_outcomes[0]
        else {
            panic!("policy stage is completed");
        };
        evidence.actual_input_fingerprint = sha("foreign-actual-input");
        assert!(tampered.validate_against_plan(&plan).is_err());
    }

    #[test]
    fn factor_warehouse_w2_point_in_time_input_roster_exact() {
        let plan = policy_plan(64 * 1024 * 1024).expect("resource plan");
        assert_eq!(plan.ledger_bound.ordered_prior_attempt_ids.len(), 2);
        assert_eq!(plan.ledger_bound.ordered_prior_oos_entry_ids.len(), 2);
        assert!(plan.ledger_bound.ordered_prior_link_ids.is_empty());
    }

    #[test]
    fn factor_warehouse_holdout_resource_preflight_rejects_before_allocation() {
        let candidate_id =
            FactorCandidateId::parse(sha("holdout-candidate")).expect("candidate id");
        let stage = W2StatisticalStage::HoldoutCandidate {
            candidate_ordinal: 0,
            candidate_id,
        };
        assert!(matches!(
            stage_allocation(stage, 4097, 4096, &sha("plan-input")),
            Err(DiagError::ResourceLimit)
        ));
    }

    #[test]
    fn factor_warehouse_holdout_completion_cohort_only_input() {
        let source = include_str!("diag.rs");
        let start = source
            .find("pub struct CohortTestInput")
            .expect("cohort input");
        let end = source[start..]
            .find("pub enum AttemptNonEvaluationReason")
            .map(|offset| start + offset)
            .expect("cohort input end");
        let input = &source[start..end];
        assert!(input.contains("holdout_completions: Vec<W2HoldoutCompletion>"));
        assert!(!input.contains("StrictFactorTestReport"));
        assert!(!input.contains("StrictFactorTestBinding"));
    }

    #[test]
    fn factor_warehouse_holdout_binding_is_sole_label_source() {
        let source = include_str!("diag.rs");
        let start = source
            .find("pub struct HoldoutAttemptInput")
            .expect("holdout input");
        let end = source[start..]
            .find("pub struct HoldoutAttemptOutput")
            .map(|offset| start + offset)
            .expect("holdout input end");
        let input = &source[start..end];
        assert!(input.contains("binding: StrictFactorTestBinding"));
        assert!(input.contains("report: &'a StrictFactorTestReport"));
        assert!(!input.contains("FactorLabelEvidence"));
        assert!(!input.contains("label_source_fingerprint"));
    }

    #[test]
    fn factor_warehouse_oos_alias_links_original_entry() {
        let family = family();
        let original = attempt(&family.id, "alias-original", &[1, 2], Some(0.1), 0.1, 0.1);
        let cohort = CohortId::parse(sha("alias-cohort")).expect("cohort id");
        let entry = classify_oos(&family.id, &cohort, &[original.clone()], &[])
            .expect("original OOS")
            .remove(0);
        let link = CohortAttemptLink::derive(
            cohort,
            FactorCandidateId::parse(sha("alias-link-candidate")).expect("candidate id"),
            FactorReleaseId::parse(sha("alias-link-release")).expect("release id"),
            FactorValueId::parse(sha("alias-link-value")).expect("value id"),
            PerformanceSnapshotId::parse(sha("alias-link-performance")).expect("performance id"),
            original.id,
            entry.id.clone(),
            Some(ExactDuplicateBasis::ValueContentOnIdenticalPanel),
        )
        .expect("alias link");
        assert_eq!(link.out_of_sample_entry_id, entry.id);
        assert!(link.exact_alias_basis.is_some());
    }

    #[test]
    fn factor_warehouse_oos_same_cohort_not_self_conflicting() {
        let family = family();
        let cohort = CohortId::parse(sha("same-cohort")).expect("cohort id");
        let attempts = vec![
            attempt(&family.id, "same-cohort-a", &[1, 2], Some(0.1), 0.1, 0.1),
            attempt(&family.id, "same-cohort-b", &[1, 2], Some(0.1), 0.1, 0.1),
        ];
        let entries =
            classify_oos(&family.id, &cohort, &attempts, &[]).expect("same-cohort classification");
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().all(|entry| {
            entry.verdict == OutOfSampleVerdict::Fresh
                && entry.conflicting_entry_count == 0
                && entry.first_conflicting_entry_id.is_none()
        }));
    }

    #[test]
    fn factor_warehouse_residual_rank_ic_candidate_peer_roles() {
        let mut cells = Vec::new();
        for day in 1..=2 {
            for instrument in 0..20 {
                cells.push(SimilarityCell {
                    date: TradingDate::from_days(day),
                    left: ((instrument * instrument + day as usize * 3) % 23) as f64,
                    right: ((instrument * 5 + day as usize * 7) % 29) as f64,
                    label: ((instrument * 7 + day as usize * 11) % 31) as f64,
                });
            }
        }
        let declaration = InferenceDeclaration {
            method: "NeweyWestBartlettMeasuredObservation".into(),
            method_version: "newey-west-centered.v1".into(),
            measured_observation_lag: 1,
            roundoff_policy: "ScaleAware64Epsilon".into(),
        };
        let (pair_count, result) =
            residual_rank_ic_result(&cells, &declaration).expect("directional residual RankIC");
        assert_eq!(pair_count, 40);
        assert!(matches!(
            result,
            SimilarityResult::ResidualRankIc { .. }
                | SimilarityResult::NotEvaluated {
                    reason: SimilarityNotEvaluatedReason::InsufficientEligibleDates
                }
        ));
    }

    #[test]
    fn factor_warehouse_similarity_common_cell_different_outer_axes() {
        use alfars_data::{StableCalendarVersion, StablePanelVersion, StablePriceBasis};
        use alfars_diag::LabelPanel;

        let scope = family().research_scope_id;
        let left = SimilarityValuePanel {
            value_id: FactorValueId::parse(sha("outer-left-value")).expect("value id"),
            value_content_id: FactorValueContentId::parse(sha("outer-left-content"))
                .expect("content id"),
            performance_id: PerformanceSnapshotId::parse(sha("outer-left-performance"))
                .expect("performance id"),
            research_scope_id: scope.clone(),
            dates: vec![TradingDate::from_days(1), TradingDate::from_days(2)],
            instruments: vec![
                InstrumentId::new(1),
                InstrumentId::new(2),
                InstrumentId::new(3),
            ],
            values: vec![
                Some(1.0),
                Some(2.0),
                Some(3.0),
                Some(4.0),
                Some(5.0),
                Some(6.0),
            ],
            participation: vec![true; 6],
            factor_panel_fingerprint: sha("outer-left-panel"),
            participation_mask_fingerprint: "outer-left-mask".into(),
            source_fingerprint: String::new(),
        }
        .seal_from_owner(&sha("outer-left-factor-value"))
        .expect("left source fingerprint");
        let right = SimilarityValuePanel {
            value_id: FactorValueId::parse(sha("outer-right-value")).expect("value id"),
            value_content_id: FactorValueContentId::parse(sha("outer-right-content"))
                .expect("content id"),
            performance_id: PerformanceSnapshotId::parse(sha("outer-right-performance"))
                .expect("performance id"),
            research_scope_id: scope,
            dates: vec![TradingDate::from_days(2), TradingDate::from_days(3)],
            instruments: vec![
                InstrumentId::new(2),
                InstrumentId::new(3),
                InstrumentId::new(4),
            ],
            values: vec![
                Some(7.0),
                Some(8.0),
                Some(9.0),
                Some(10.0),
                Some(11.0),
                Some(12.0),
            ],
            participation: vec![true; 6],
            factor_panel_fingerprint: sha("outer-right-panel"),
            participation_mask_fingerprint: "outer-right-mask".into(),
            source_fingerprint: String::new(),
        }
        .seal_from_owner(&sha("outer-right-factor-value"))
        .expect("right source fingerprint");
        let label = FactorLabelEvidence {
            schema_version: "unused-by-alignment".into(),
            caliber: LabelCaliber::SameDateCloseOverExRightPrevClose,
            panel: LabelPanel {
                schema_version: "unused-by-alignment".into(),
                dates: vec![TradingDate::from_days(2)],
                instruments: vec![InstrumentId::new(2), InstrumentId::new(3)],
                values: vec![Some(0.01), None],
                missing: vec![None, Some(LabelMissingReason::CloseMissing)],
                payload_fingerprint: sha("outer-label-panel"),
            },
            source_input_version: StablePanelVersion {
                security_code_history: None,
                schema_version: "unused-by-alignment".into(),
                market: "CN".into(),
                frequency_code: "1d".into(),
                fields: Vec::new(),
                dates: vec![TradingDate::from_days(2)],
                instruments: vec![InstrumentId::new(2), InstrumentId::new(3)],
                inputs: Vec::new(),
                as_of_micros: 1,
                calendar: StableCalendarVersion {
                    source_name: "unused-by-alignment".into(),
                    market: "CN".into(),
                    calendar_kind: "unused-by-alignment".into(),
                    version_code: "unused-by-alignment".into(),
                    published_at_micros: 1,
                    rule_schema: "unused-by-alignment".into(),
                    content_fingerprint: sha("outer-calendar"),
                },
                universe: None,
                participation_fingerprint: None,
                price_basis: StablePriceBasis::Raw,
                methodology_version: None,
                fingerprint: sha("outer-label-version"),
            },
            source_payload_fingerprint: sha("outer-label-source"),
            deterministic_fingerprint: sha("outer-label-evidence"),
        };
        let aligned = align_similarity_cells(
            &left,
            &right,
            &label,
            DateRange::new(Date::from_days(1), Date::from_days(3)).expect("window"),
        )
        .expect("common-cell alignment");
        assert_eq!(aligned.value.total_cells, 2);
        assert_eq!(aligned.value.cells.len(), 2);
        assert_eq!(aligned.residual.total_cells, 2);
        assert_eq!(aligned.residual.cells.len(), 1);
        assert_ne!(
            aligned.value.common_cell_mask_fingerprint,
            aligned.residual.common_cell_mask_fingerprint
        );
        let mut expected_value_mask = Canonical::domain(b"alfars.similarity-common-cell-mask\0");
        expected_value_mask.string("value-only").expect("mask role");
        let mut expected_residual_mask = Canonical::domain(b"alfars.similarity-common-cell-mask\0");
        expected_residual_mask
            .string("candidate-label-residual")
            .expect("mask role");
        for (instrument, residual_valid) in [(2_u64, true), (3_u64, false)] {
            for mask in [&mut expected_value_mask, &mut expected_residual_mask] {
                mask.u64(TradingDate::from_days(2).days());
                mask.u64(instrument);
            }
            expected_value_mask.u16(1);
            expected_residual_mask.u16(u16::from(residual_valid));
        }
        assert_eq!(
            aligned.value.common_cell_mask_fingerprint,
            hex_sha256(expected_value_mask.as_bytes())
        );
        assert_eq!(
            aligned.residual.common_cell_mask_fingerprint,
            hex_sha256(expected_residual_mask.as_bytes())
        );
        assert_eq!(left.source_fingerprint, sha("outer-left-factor-value"));
        assert_eq!(right.source_fingerprint, sha("outer-right-factor-value"));
        let source = include_str!("diag.rs");
        for retired in [
            ["alfars.similarity-value-panel-", "source"].concat(),
            ["alfars.similarity-value-common-", "dates"].concat(),
            ["alfars.similarity-residual-common-", "dates"].concat(),
            ["alfars.w2-selected-new-representative-", "set"].concat(),
        ] {
            assert!(
                !source.contains(&retired),
                "retired durable domain: {retired}"
            );
        }
        assert!(
            aligned
                .residual
                .cells
                .iter()
                .all(|cell| cell.date == TradingDate::from_days(2))
        );
    }

    #[test]
    fn factor_warehouse_bh_r_golden_complete_q_values() {
        // R stats::p.adjust(c(.002, .01, .03, .04, 1), method="BH").
        let actual = adjusted_q_values(
            FalseDiscoveryRateMethod::BenjaminiHochberg,
            &[0.002, 0.01, 0.03, 0.04, 1.0],
        )
        .expect("BH q-values");
        let expected = [0.01, 0.025, 0.05, 0.05, 1.0];
        for (actual, expected) in actual.iter().zip(expected) {
            assert_close(*actual, expected, 1.0e-15);
        }
    }

    #[test]
    fn factor_warehouse_multiple_testing_r_complete_corpus() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/golden/math_dossier/fdr_golden.json");
        let bytes = std::fs::read(path).expect("R p.adjust corpus");
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            "0f3d1c38278f6e7daae30944e623f0de3a5516341558f0d454dd9631862229cf"
        );
        let golden: serde_json::Value = serde_json::from_slice(&bytes).expect("R p.adjust JSON");
        assert_eq!(golden["schema"], "math-dossier-fdr-golden.v1");
        let cases = golden["cases"].as_array().expect("R cases");
        assert_eq!(cases.len(), 10_452);
        for case in cases {
            let label = case["label"].as_str().expect("case label");
            let alpha = case["alpha"].as_f64().expect("case alpha");
            let mut ordered = case["p"]
                .as_array()
                .expect("case p")
                .iter()
                .enumerate()
                .map(|(index, value)| (index, value.as_f64().expect("finite p")))
                .collect::<Vec<_>>();
            if ordered.is_empty() {
                assert!(
                    case["bh_selected"]
                        .as_array()
                        .expect("BH selected")
                        .is_empty()
                );
                assert!(
                    case["bonf_selected"]
                        .as_array()
                        .expect("Bonferroni selected")
                        .is_empty()
                );
                continue;
            }
            ordered.sort_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
            let sorted = ordered.iter().map(|row| row.1).collect::<Vec<_>>();
            let q = adjusted_q_values(FalseDiscoveryRateMethod::BenjaminiHochberg, &sorted)
                .unwrap_or_else(|_| panic!("{label}: BH adjustment"));
            let mut selected = ordered
                .iter()
                .zip(&q)
                .filter_map(|((index, _), q)| (*q <= alpha).then_some(*index))
                .collect::<Vec<_>>();
            selected.sort_unstable();
            let expected = case["bh_selected"]
                .as_array()
                .expect("BH selected")
                .iter()
                .map(|value| value.as_u64().expect("selected index") as usize)
                .collect::<Vec<_>>();
            assert_eq!(selected, expected, "{label}: BH selected set");

            let family_alpha = alpha / ordered.len() as f64;
            let mut bonferroni = ordered
                .iter()
                .filter_map(|(index, p)| (*p <= family_alpha).then_some(*index))
                .collect::<Vec<_>>();
            bonferroni.sort_unstable();
            let expected = case["bonf_selected"]
                .as_array()
                .expect("Bonferroni selected")
                .iter()
                .map(|value| value.as_u64().expect("selected index") as usize)
                .collect::<Vec<_>>();
            assert_eq!(bonferroni, expected, "{label}: Bonferroni selected set");
        }
    }

    #[test]
    fn factor_warehouse_by_r_golden_complete_q_values() {
        // R stats::p.adjust(c(.002, .01, .03, .04, 1), method="BY").
        let actual = adjusted_q_values(
            FalseDiscoveryRateMethod::BenjaminiYekutieli,
            &[0.002, 0.01, 0.03, 0.04, 1.0],
        )
        .expect("BY q-values");
        let expected = [
            0.022833333333333334,
            0.05708333333333333,
            0.11416666666666667,
            0.11416666666666667,
            1.0,
        ];
        for (actual, expected) in actual.iter().zip(expected) {
            assert_close(*actual, expected, 1.0e-14);
        }
    }

    #[test]
    fn factor_warehouse_multiple_testing() {
        assert!(
            adjusted_q_values(FalseDiscoveryRateMethod::BenjaminiHochberg, &[0.2, 0.1]).is_err()
        );
        let q = adjusted_q_values(
            FalseDiscoveryRateMethod::BenjaminiHochberg,
            &[0.01, 0.02, 1.0],
        )
        .expect("complete ledger");
        assert_eq!(q.len(), 3);
        assert_eq!(q[2].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn factor_warehouse_non_evaluated_attempt_counts_as_one() {
        let family = family();
        let policy = FactorFamilyPolicy::initial(
            family.id.clone(),
            FalseDiscoveryRateMethod::BenjaminiHochberg,
            0.05,
            0.01,
            0.8,
        )
        .expect("policy");
        let evaluated = attempt(&family.id, "evaluated", &[1, 2], Some(0.01), 0.02, 0.01);
        let unavailable = attempt(&family.id, "unavailable", &[3, 4], None, 0.0, 1.0);
        let attempts = [evaluated.clone(), unavailable.clone()];
        let ledger = canonical_attempt_refs(&attempts, &[]).expect("canonical ledger");
        let snapshot = multiple_testing_snapshot(
            &family,
            &policy,
            MultipleTestingTrigger::PolicyRevision(policy.id.clone()),
            &ledger,
            &[],
            &[],
            None,
        )
        .expect("complete multiple-testing ledger");
        assert_eq!(snapshot.ledger_attempt_count, 2);
        let missing = snapshot
            .hypotheses
            .iter()
            .find(|row| row.attempt_id == unavailable.id)
            .expect("non-evaluated row");
        assert_eq!(missing.effective_p_value.to_bits(), 1.0_f64.to_bits());
        assert_eq!(missing.rank, 2);
    }

    #[test]
    fn factor_warehouse_content_test_attempt_id_cross_cohort() {
        let family = family();
        let first = attempt(&family.id, "stable", &[1, 2], Some(0.02), 0.03, 0.01);
        let second = attempt(&family.id, "stable", &[1, 2], Some(0.02), 0.03, 0.01);
        let cohort_a = CohortId::parse(sha("cross-cohort-a")).expect("cohort id");
        let cohort_b = CohortId::parse(sha("cross-cohort-b")).expect("cohort id");
        assert_ne!(cohort_a, cohort_b);
        assert_eq!(first.id, second.id);
    }

    #[test]
    fn factor_warehouse_build_only_replay_links_same_attempt() {
        let family = family();
        let before = attempt(
            &family.id,
            "build-independent",
            &[1, 2],
            Some(0.02),
            0.03,
            0.01,
        );
        let after = HypothesisAttempt::decode_canonical(
            &before.encode_canonical().expect("canonical attempt"),
        )
        .expect("replayed attempt");
        assert_eq!(before.id, after.id);
        assert_eq!(before, after);
    }

    #[test]
    fn factor_warehouse_same_attempt_semantic_output_drift_rejected() {
        let family = family();
        let value = attempt(&family.id, "tamper", &[1, 2], Some(0.02), 0.03, 0.01);
        let mut tampered = value.clone();
        let EvidenceState::Evaluated { value } = &mut tampered.holdout_inference.inference.result
        else {
            panic!("evaluated fixture");
        };
        value.effect += 0.001;
        assert!(tampered.validate().is_err());
    }

    #[test]
    fn factor_warehouse_holdout_inference_uses_recorded_subset_r_golden() {
        // R/Newey-West Bartlett lag-1 result for c(.01, .02, -.01, .03).
        let result = alfars_diag::hac_inference(&[0.01, 0.02, -0.01, 0.03], 1);
        let EvidenceState::Evaluated { value } = result.result else {
            panic!("HAC fixture must evaluate");
        };
        assert_close(value.effect, 0.0125, 1.0e-15);
        assert_close(value.standard_error, 0.0042847841252506525, 1.0e-15);
        assert_close(value.statistic, 2.917299829957891, 1.0e-12);
        assert_close(value.raw_two_sided_p_value, 0.003530761917831173, 1.0e-12);
    }

    #[test]
    fn factor_warehouse_observed_minimum_effect_gate() {
        let family = family();
        let policy = FactorFamilyPolicy::initial(
            family.id.clone(),
            FalseDiscoveryRateMethod::BenjaminiHochberg,
            0.05,
            0.02,
            0.8,
        )
        .expect("policy");
        let value = attempt(&family.id, "effect", &[1, 2], Some(0.001), 0.01, 0.001);
        let ledger = [&value];
        let snapshot = multiple_testing_snapshot(
            &family,
            &policy,
            MultipleTestingTrigger::PolicyRevision(policy.id.clone()),
            &ledger,
            &[],
            &[],
            None,
        )
        .expect("effect evidence");
        assert!(snapshot.hypotheses[0].selected);
        assert!(!snapshot.hypotheses[0].meets_minimum_effect);
    }

    #[test]
    fn factor_warehouse_power_r_qnorm_nist_golden() {
        let family = family();
        let policy = FactorFamilyPolicy::initial(
            family.id.clone(),
            FalseDiscoveryRateMethod::BenjaminiHochberg,
            0.05,
            0.30,
            0.8,
        )
        .expect("policy");
        let value = attempt(&family.id, "power", &[1, 2], Some(0.01), 0.3, 0.1);
        let ledger = [&value];
        let snapshot = multiple_testing_snapshot(
            &family,
            &policy,
            MultipleTestingTrigger::PolicyRevision(policy.id.clone()),
            &ledger,
            &[],
            &[],
            None,
        )
        .expect("power evidence");
        // NIST two-sided normal approximation: (z_.975 + z_.8) * 0.1.
        assert_close(
            snapshot.powers[0].minimum_detectable_effect.expect("MDE"),
            0.2801585218112968,
            1.0e-12,
        );
        assert_eq!(snapshot.powers[0].status, PowerStatus::Adequate);
    }

    #[test]
    fn factor_warehouse_power() {
        let q = adjusted_q_values(FalseDiscoveryRateMethod::BenjaminiYekutieli, &[0.01, 1.0])
            .expect("BY power denominator");
        assert!(q[0] > 0.01);
    }

    #[test]
    fn factor_warehouse_family_rename_policy_revision_preserves_ledger() {
        let family = family();
        let first_alias = FactorFamilyAlias::derive(
            family.id.clone(),
            "first-name",
            "first description",
            "researcher",
            1,
        )
        .expect("first alias");
        let second_alias = FactorFamilyAlias::derive(
            family.id.clone(),
            "second-name",
            "renamed description",
            "researcher",
            2,
        )
        .expect("second alias");
        assert_ne!(first_alias.id, second_alias.id);
        assert_eq!(first_alias.family_id, second_alias.family_id);
        let policy = FactorFamilyPolicy::initial(
            family.id.clone(),
            FalseDiscoveryRateMethod::BenjaminiHochberg,
            0.05,
            0.01,
            0.8,
        )
        .expect("policy");
        let value = attempt(&family.id, "rename", &[1, 2], Some(0.02), 0.03, 0.01);
        let ledger = [&value];
        let first = multiple_testing_snapshot(
            &family,
            &policy,
            MultipleTestingTrigger::PolicyRevision(policy.id.clone()),
            &ledger,
            &[],
            &[],
            None,
        )
        .expect("first snapshot");
        let second = multiple_testing_snapshot(
            &family,
            &policy,
            MultipleTestingTrigger::PolicyRevision(policy.id.clone()),
            &ledger,
            &[],
            &[],
            None,
        )
        .expect("second snapshot");
        assert_eq!(first.id, second.id);
    }

    #[test]
    fn factor_warehouse_policy_revision_cannot_relax_gates() {
        let family = family();
        let prior = FactorFamilyPolicy::initial(
            family.id,
            FalseDiscoveryRateMethod::BenjaminiYekutieli,
            0.05,
            0.02,
            0.8,
        )
        .expect("policy");
        assert!(
            FactorFamilyPolicy::revise(
                &prior,
                FalseDiscoveryRateMethod::BenjaminiHochberg,
                0.10,
                0.01,
                0.7,
                true,
            )
            .is_err()
        );
    }

    #[test]
    fn factor_warehouse_identical_attempt_idempotent() {
        let family = family();
        let first = attempt(&family.id, "idempotent", &[1, 2], Some(0.02), 0.03, 0.01);
        let second = attempt(&family.id, "idempotent", &[1, 2], Some(0.02), 0.03, 0.01);
        assert_eq!(first, second);
    }

    #[test]
    fn factor_warehouse_holdout_observation_image_measured_rows_only() {
        let series = vec![
            DatedRankIc {
                date: TradingDate::from_days(1),
                pair_count: 30,
                state: DatedRankIcState::Measured { value: 0.1 },
            },
            DatedRankIc {
                date: TradingDate::from_days(2),
                pair_count: 3,
                state: DatedRankIcState::Unmeasured {
                    reason: alfars_diag::RankIcUnmeasuredReason::InsufficientPairs,
                },
            },
            DatedRankIc {
                date: TradingDate::from_days(3),
                pair_count: 30,
                state: DatedRankIcState::Measured { value: -0.2 },
            },
        ];
        let measured = measured_rank_ic_points(&series).expect("measured points");
        assert_eq!(
            measured.iter().map(|point| point.date).collect::<Vec<_>>(),
            vec![TradingDate::from_days(1), TradingDate::from_days(3)]
        );
        assert_eq!(rank_ic_subset_fingerprint(&measured).unwrap().len(), 64);
    }

    #[test]
    fn factor_warehouse_oos_chained_partial_overlap_never_refreshes() {
        let family = family();
        let first = attempt(&family.id, "oos-a", &[1], Some(0.1), 0.1, 0.1);
        let cohort_a = CohortId::parse(sha("cohort-a")).expect("cohort id");
        let entry_a = classify_oos(&family.id, &cohort_a, &[first], &[])
            .expect("first classification")
            .remove(0);
        assert_eq!(entry_a.verdict, OutOfSampleVerdict::Fresh);

        let bridge = attempt(&family.id, "oos-ab", &[1, 2], Some(0.1), 0.1, 0.1);
        let cohort_b = CohortId::parse(sha("cohort-b")).expect("cohort id");
        let entry_b = classify_oos(&family.id, &cohort_b, &[bridge], &[entry_a.clone()])
            .expect("bridge classification")
            .remove(0);
        assert_eq!(entry_b.verdict, OutOfSampleVerdict::Reused);

        let last = attempt(&family.id, "oos-b", &[2], Some(0.1), 0.1, 0.1);
        let cohort_c = CohortId::parse(sha("cohort-c")).expect("cohort id");
        let entry_c = classify_oos(&family.id, &cohort_c, &[last], &[entry_a, entry_b.clone()])
            .expect("chained classification")
            .remove(0);
        assert_eq!(entry_c.verdict, OutOfSampleVerdict::Reused);
        assert_eq!(entry_c.first_conflicting_entry_id, Some(entry_b.id));
    }

    #[test]
    fn factor_warehouse_oos_retry_cannot_admit() {
        let family = family();
        let original = attempt(&family.id, "retry", &[7, 8], Some(0.1), 0.1, 0.1);
        let first_cohort = CohortId::parse(sha("retry-first")).expect("cohort id");
        let prior = classify_oos(&family.id, &first_cohort, &[original.clone()], &[])
            .expect("initial classification");
        let retry_cohort = CohortId::parse(sha("retry-second")).expect("cohort id");
        let retried = classify_oos(&family.id, &retry_cohort, &[original], &prior)
            .expect("retry classification");
        assert_eq!(retried[0].verdict, OutOfSampleVerdict::Reused);
    }

    #[test]
    fn factor_warehouse_oos_alias_only_and_per_attempt_images() {
        let family = family();
        let cohort = CohortId::parse(sha("alias-only-cohort")).expect("cohort id");
        assert!(
            classify_oos(&family.id, &cohort, &[], &[])
                .expect("alias-only cohort has no new exposure")
                .is_empty()
        );

        let first = attempt(&family.id, "mixed-a", &[1, 2], Some(0.1), 0.1, 0.1);
        let second = attempt(&family.id, "mixed-b", &[2, 3], Some(0.1), 0.1, 0.1);
        let prior = classify_oos(&family.id, &cohort, &[first, second], &[]).unwrap();
        assert!(
            prior
                .iter()
                .all(|row| row.verdict == OutOfSampleVerdict::Fresh)
        );
        let later = CohortId::parse(sha("mixed-later")).unwrap();
        let overlap = attempt(&family.id, "mixed-c", &[3], Some(0.1), 0.1, 0.1);
        let disjoint = attempt(&family.id, "mixed-d", &[4], Some(0.1), 0.1, 0.1);
        let rows = classify_oos(
            &family.id,
            &later,
            &[overlap.clone(), disjoint.clone()],
            &prior,
        )
        .unwrap();
        assert_eq!(
            rows.iter()
                .find(|r| r.attempt_id == overlap.id)
                .unwrap()
                .verdict,
            OutOfSampleVerdict::Reused
        );
        assert_eq!(
            rows.iter()
                .find(|r| r.attempt_id == disjoint.id)
                .unwrap()
                .verdict,
            OutOfSampleVerdict::Fresh
        );
    }

    #[test]
    fn factor_warehouse_oos() {
        let left = ObservationDateImage::derive(sha("calendar"), vec![TradingDate::from_days(1)])
            .expect("left image");
        let right = ObservationDateImage::derive(sha("calendar"), vec![TradingDate::from_days(2)])
            .expect("right image");
        assert!(!observation_images_overlap(&left, &right));
    }

    #[test]
    fn factor_warehouse_similarity() {
        let cells = (0..20)
            .map(|value| (value as f64, (value * 2) as f64))
            .collect::<Vec<_>>();
        let result =
            correlation_result(&cells, SimilarityMethod::PearsonValue).expect("Pearson similarity");
        let SimilarityResult::Correlation { statistic } = result else {
            panic!("correlation must be evaluated");
        };
        assert_close(statistic, 1.0, 1.0e-15);
    }

    #[test]
    fn factor_warehouse_similarity_scale_invariant_near_variance_floor() {
        let ordinary = (0..MIN_SIMILARITY_PAIRS)
            .map(|index| {
                let left = index as f64 - 9.5;
                (left, -3.0 * left + 2.0)
            })
            .collect::<Vec<_>>();
        let scaled = ordinary
            .iter()
            .map(|(left, right)| (left * 1.0e-12, right * 1.0e-12))
            .collect::<Vec<_>>();
        let SimilarityResult::Correlation { statistic: base } =
            correlation_result(&ordinary, SimilarityMethod::PearsonValue).expect("base Pearson")
        else {
            panic!("base Pearson must evaluate");
        };
        let SimilarityResult::Correlation { statistic: tiny } =
            correlation_result(&scaled, SimilarityMethod::PearsonValue).expect("scaled Pearson")
        else {
            panic!("scaled Pearson must evaluate above the declared variance floor");
        };
        assert_close(base, -1.0, 1.0e-15);
        assert_close(tiny, base, 1.0e-15);

        let constant = vec![(1.0, 1.0); MIN_SIMILARITY_PAIRS];
        assert_eq!(
            correlation_result(&constant, SimilarityMethod::PearsonValue)
                .expect("typed constant result"),
            SimilarityResult::NotEvaluated {
                reason: SimilarityNotEvaluatedReason::ConstantLeft,
            }
        );
    }

    #[test]
    fn factor_warehouse_residual_rank_ic_exact_twenty_and_singular_peer_boundary() {
        let declaration = InferenceDeclaration {
            method: "NeweyWestBartlettMeasuredObservation".into(),
            method_version: "newey-west-centered.v1".into(),
            measured_observation_lag: 1,
            roundoff_policy: "ScaleAware64Epsilon".into(),
        };
        let build_cells = |breadth: usize, singular_first_day: bool| {
            let mut cells = Vec::new();
            for day in 1..=3 {
                for instrument in 0..breadth {
                    let index = instrument as f64;
                    let peer = if singular_first_day && day == 1 {
                        1.0
                    } else {
                        index
                    };
                    cells.push(SimilarityCell {
                        date: TradingDate::from_days(day),
                        left: ((instrument * instrument + day as usize * 3) % 23) as f64,
                        right: peer,
                        label: ((instrument * 7 + day as usize * 5) % 29) as f64,
                    });
                }
            }
            cells
        };

        let (pairs_19, result_19) = residual_rank_ic_result(&build_cells(19, false), &declaration)
            .expect("nineteen-name boundary");
        assert_eq!(pairs_19, 0);
        assert_eq!(
            result_19,
            SimilarityResult::NotEvaluated {
                reason: SimilarityNotEvaluatedReason::InsufficientEligibleDates,
            }
        );

        let (pairs_20, result_20) = residual_rank_ic_result(&build_cells(20, false), &declaration)
            .expect("twenty-name boundary");
        assert_eq!(pairs_20, 60);
        assert!(matches!(result_20, SimilarityResult::ResidualRankIc { .. }));

        let (partly_singular_pairs, partly_singular) =
            residual_rank_ic_result(&build_cells(20, true), &declaration)
                .expect("partly singular peer ranks");
        assert_eq!(partly_singular_pairs, 40);
        assert!(matches!(
            partly_singular,
            SimilarityResult::ResidualRankIc { .. }
        ));

        let all_singular = (1..=2)
            .flat_map(|day| {
                (0..20).map(move |instrument| SimilarityCell {
                    date: TradingDate::from_days(day),
                    left: instrument as f64,
                    right: 1.0,
                    label: (instrument * 3 % 17) as f64,
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(
            residual_rank_ic_result(&all_singular, &declaration)
                .expect("all-singular typed result")
                .1,
            SimilarityResult::NotEvaluated {
                reason: SimilarityNotEvaluatedReason::SingularPeerRanks,
            }
        );
    }

    #[test]
    fn factor_warehouse_similarity_scipy_golden() {
        let left = [
            0.1, 0.4, 0.2, 0.8, 0.5, 0.9, 0.3, 0.7, 0.6, 0.0, 1.1, 1.4, 1.2, 1.8, 1.5, 1.9, 1.3,
            1.7, 1.6, 1.0,
        ];
        let right = [
            0.3, 0.2, 0.6, 0.1, 0.5, 0.8, 0.4, 0.7, 0.0, 0.9, 1.4, 1.0, 1.7, 1.2, 1.9, 1.1, 1.8,
            1.3, 1.6, 1.5,
        ];
        let cells = left.into_iter().zip(right).collect::<Vec<_>>();
        let scaled_cells = cells
            .iter()
            .map(|(left, right)| (left * 2.0e-12, right * 2.0e-12))
            .collect::<Vec<_>>();
        let SimilarityResult::Correlation { statistic: pearson } =
            correlation_result(&cells, SimilarityMethod::PearsonValue).expect("Pearson")
        else {
            panic!("Pearson must evaluate");
        };
        let SimilarityResult::Correlation {
            statistic: spearman,
        } = correlation_result(&cells, SimilarityMethod::SpearmanValue).expect("Spearman")
        else {
            panic!("Spearman must evaluate");
        };
        let SimilarityResult::Correlation {
            statistic: scaled_pearson,
        } = correlation_result(&scaled_cells, SimilarityMethod::PearsonValue)
            .expect("near-floor scaled Pearson")
        else {
            panic!("near-floor scaled Pearson must evaluate");
        };
        let SimilarityResult::Correlation {
            statistic: scaled_spearman,
        } = correlation_result(&scaled_cells, SimilarityMethod::SpearmanValue)
            .expect("scaled Spearman")
        else {
            panic!("scaled Spearman must evaluate");
        };
        let program = concat!(
            "import scipy; from scipy.stats import pearsonr, spearmanr; ",
            "x=[.1,.4,.2,.8,.5,.9,.3,.7,.6,.0,1.1,1.4,1.2,1.8,1.5,1.9,1.3,1.7,1.6,1.0]; ",
            "y=[.3,.2,.6,.1,.5,.8,.4,.7,.0,.9,1.4,1.0,1.7,1.2,1.9,1.1,1.8,1.3,1.6,1.5]; ",
            "s=2e-12; ",
            "print(scipy.__version__, format(pearsonr(x,y).statistic,'.17g'), ",
            "format(spearmanr(x,y).statistic,'.17g'), ",
            "format(pearsonr([v*s for v in x],[v*s for v in y]).statistic,'.17g'), ",
            "format(spearmanr([v*s for v in x],[v*s for v in y]).statistic,'.17g'))"
        );
        let output = Command::new(".venv/bin/python")
            .args(["-c", program])
            .output()
            .expect("pinned SciPy runtime");
        assert!(
            output.status.success(),
            "SciPy golden failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let fields = String::from_utf8(output.stdout)
            .expect("SciPy output UTF-8")
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        assert_eq!(fields.first().map(String::as_str), Some("1.17.1"));
        let expected_pearson = fields[1].parse::<f64>().expect("SciPy Pearson");
        let expected_spearman = fields[2].parse::<f64>().expect("SciPy Spearman");
        let expected_scaled_pearson = fields[3].parse::<f64>().expect("scaled SciPy Pearson");
        let expected_scaled_spearman = fields[4].parse::<f64>().expect("scaled SciPy Spearman");
        assert_close(pearson, expected_pearson, 2.0e-15);
        assert_close(spearman, expected_spearman, 2.0e-15);
        assert_close(scaled_pearson, expected_scaled_pearson, 2.0e-15);
        assert_close(scaled_spearman, expected_scaled_spearman, 2.0e-15);
    }

    #[test]
    fn factor_warehouse_empirical_similarity_never_deduplicates() {
        let cells = (0..20)
            .map(|value| (value as f64, (value * 3 + 1) as f64))
            .collect::<Vec<_>>();
        assert!(matches!(
            correlation_result(&cells, SimilarityMethod::SpearmanValue)
                .expect("Spearman similarity"),
            SimilarityResult::Correlation { statistic } if (statistic - 1.0).abs() <= 1.0e-15
        ));
    }
}
