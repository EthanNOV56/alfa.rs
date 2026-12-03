//! Allocation-model helpers shared by bounded task implementations.
//!
//! This is a logical carrier model: it counts inline Rust fields, Vec/String
//! headers, and exactly the populated heap elements/UTF-8 bytes.  It does not
//! claim allocator RSS or allocator metadata.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Write};
use std::marker::PhantomData;

use sha2::{Digest, Sha256};

/// Why a governed allocation failed.
///
/// Stable reservable carriers report `Reservation`; fixed-node failpoints
/// report `FixedNodeFailpoint`. A genuine process-global allocation failure
/// at an infallible standard-library construction remains Rust's abort
/// boundary and therefore cannot appear here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationFailure {
    Limit,
    Overflow,
    Reservation,
    FixedNodeFailpoint,
}

/// Allocation failure with the exact operation stage and numeric boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocationError {
    pub stage: &'static str,
    pub requested: u64,
    pub limit: u64,
    pub failure: AllocationFailure,
}

impl fmt::Display for AllocationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "allocation stage {} requested {} bytes with limit {} ({:?})",
            self.stage, self.requested, self.limit, self.failure
        )
    }
}

impl std::error::Error for AllocationError {}

fn allocation_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Operation-local simultaneous-live-allocation ledger.
///
/// Callers charge retained capacities, not populated lengths. `release`
/// removes scratch that is no longer live; `peak` therefore records the
/// operation's simultaneous maximum rather than cumulative work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocationLedger {
    limit: usize,
    current: usize,
    peak: usize,
}

impl AllocationLedger {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            current: 0,
            peak: 0,
        }
    }

    pub fn charge_capacity(
        &mut self,
        stage: &'static str,
        bytes: usize,
    ) -> Result<(), AllocationError> {
        let requested = self.current.checked_add(bytes).ok_or(AllocationError {
            stage,
            requested: u64::MAX,
            limit: allocation_u64(self.limit),
            failure: AllocationFailure::Overflow,
        })?;
        if requested > self.limit {
            return Err(AllocationError {
                stage,
                requested: allocation_u64(requested),
                limit: allocation_u64(self.limit),
                failure: AllocationFailure::Limit,
            });
        }
        self.current = requested;
        self.peak = self.peak.max(requested);
        Ok(())
    }

    pub fn release(&mut self, bytes: usize) {
        debug_assert!(bytes <= self.current, "allocation ledger underflow");
        self.current = self.current.saturating_sub(bytes);
    }

    pub fn peak(&self) -> usize {
        self.peak
    }

    pub fn current(&self) -> usize {
        self.current
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    fn ensure_capacity(&self, stage: &'static str, bytes: usize) -> Result<(), AllocationError> {
        let requested = self.current.checked_add(bytes).ok_or(AllocationError {
            stage,
            requested: u64::MAX,
            limit: allocation_u64(self.limit),
            failure: AllocationFailure::Overflow,
        })?;
        if requested > self.limit {
            return Err(AllocationError {
                stage,
                requested: allocation_u64(requested),
                limit: allocation_u64(self.limit),
                failure: AllocationFailure::Limit,
            });
        }
        Ok(())
    }

    fn restore_current(&mut self, current: usize) {
        debug_assert!(current <= self.peak);
        self.current = current;
    }
}

fn capacity_bytes<T>(capacity: usize, stage: &'static str) -> Result<usize, AllocationError> {
    capacity
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(AllocationError {
            stage,
            requested: u64::MAX,
            limit: u64::MAX,
            failure: AllocationFailure::Overflow,
        })
}

/// Fallibly reserve the actual `Vec` carrier and charge its retained-capacity
/// increase. An error is terminal for the attempted operation: an allocator
/// may already have granted more than the requested minimum before its actual
/// capacity is observed and rejected against the task cap.
pub fn reserve_vec_exact<T>(
    ledger: &mut AllocationLedger,
    values: &mut Vec<T>,
    additional: usize,
    stage: &'static str,
) -> Result<(), AllocationError> {
    let required = values
        .len()
        .checked_add(additional)
        .ok_or(AllocationError {
            stage,
            requested: u64::MAX,
            limit: allocation_u64(ledger.limit()),
            failure: AllocationFailure::Overflow,
        })?;
    if required <= values.capacity() {
        return Ok(());
    }

    let old_bytes = capacity_bytes::<T>(values.capacity(), stage)?;
    let minimum_bytes = capacity_bytes::<T>(required, stage)?;
    ledger.ensure_capacity(stage, minimum_bytes.saturating_sub(old_bytes))?;
    values
        .try_reserve_exact(additional)
        .map_err(|_| AllocationError {
            stage,
            requested: allocation_u64(minimum_bytes),
            limit: allocation_u64(ledger.limit()),
            failure: AllocationFailure::Reservation,
        })?;
    let new_bytes = capacity_bytes::<T>(values.capacity(), stage)?;
    ledger.charge_capacity(stage, new_bytes.saturating_sub(old_bytes))
}

pub fn reserve_string_exact(
    ledger: &mut AllocationLedger,
    value: &mut String,
    additional: usize,
    stage: &'static str,
) -> Result<(), AllocationError> {
    let required = value.len().checked_add(additional).ok_or(AllocationError {
        stage,
        requested: u64::MAX,
        limit: allocation_u64(ledger.limit()),
        failure: AllocationFailure::Overflow,
    })?;
    if required <= value.capacity() {
        return Ok(());
    }
    let old_capacity = value.capacity();
    ledger.ensure_capacity(stage, required.saturating_sub(old_capacity))?;
    value
        .try_reserve_exact(additional)
        .map_err(|_| AllocationError {
            stage,
            requested: allocation_u64(required),
            limit: allocation_u64(ledger.limit()),
            failure: AllocationFailure::Reservation,
        })?;
    ledger.charge_capacity(stage, value.capacity().saturating_sub(old_capacity))
}

pub fn reserve_bytes_exact(
    ledger: &mut AllocationLedger,
    value: &mut Vec<u8>,
    additional: usize,
    stage: &'static str,
) -> Result<(), AllocationError> {
    reserve_vec_exact(ledger, value, additional, stage)
}

pub fn copy_string(
    ledger: &mut AllocationLedger,
    source: &str,
    stage: &'static str,
) -> Result<String, AllocationError> {
    let mut output = String::new();
    reserve_string_exact(ledger, &mut output, source.len(), stage)?;
    output.push_str(source);
    Ok(output)
}

pub fn copy_bytes(
    ledger: &mut AllocationLedger,
    source: &[u8],
    stage: &'static str,
) -> Result<Vec<u8>, AllocationError> {
    let mut output = Vec::new();
    reserve_bytes_exact(ledger, &mut output, source.len(), stage)?;
    output.extend_from_slice(source);
    Ok(output)
}

/// Stable identifiers for every B23 infallible fixed-node boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedNodeSite {
    BTreeMapMaterialization,
    JsonObjectMaterialization,
}

impl FixedNodeSite {
    const COUNT: usize = 2;

    fn index(self) -> usize {
        match self {
            Self::BTreeMapMaterialization => 0,
            Self::JsonObjectMaterialization => 1,
        }
    }
}

/// Operation-local deterministic fixed-node probe.
///
/// Ordinals are zero-based per site. Production operations use `disabled`;
/// focused tests construct one explicit target without process-global state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedNodeProbe {
    fail_at: Option<(FixedNodeSite, usize)>,
    seen: [usize; FixedNodeSite::COUNT],
}

impl FixedNodeProbe {
    pub fn disabled() -> Self {
        Self {
            fail_at: None,
            seen: [0; FixedNodeSite::COUNT],
        }
    }

    #[cfg(test)]
    pub fn fail_at(site: FixedNodeSite, ordinal: usize) -> Self {
        Self {
            fail_at: Some((site, ordinal)),
            seen: [0; FixedNodeSite::COUNT],
        }
    }

    #[cfg(test)]
    fn seen(&self, site: FixedNodeSite) -> usize {
        self.seen[site.index()]
    }

    fn should_fail(&mut self, site: FixedNodeSite) -> bool {
        let index = site.index();
        let ordinal = self.seen[index];
        self.seen[index] = self.seen[index].saturating_add(1);
        self.fail_at == Some((site, ordinal))
    }
}

/// Charge and probe immediately before an infallible fixed-node construction.
pub fn before_fixed_node(
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    site: FixedNodeSite,
    logical_bytes: usize,
    stage: &'static str,
) -> Result<(), AllocationError> {
    ledger.charge_capacity(stage, logical_bytes)?;
    if probe.should_fail(site) {
        ledger.release(logical_bytes);
        return Err(AllocationError {
            stage,
            requested: allocation_u64(ledger.current().saturating_add(logical_bytes)),
            limit: allocation_u64(ledger.limit()),
            failure: AllocationFailure::FixedNodeFailpoint,
        });
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DuplicateMapKey;

impl fmt::Display for DuplicateMapKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("duplicate sorted-map key")
    }
}

impl std::error::Error for DuplicateMapKey {}

/// Fallibly allocated map proxy whose final order is raw UTF-8 key bytes.
#[derive(Debug, PartialEq)]
pub struct SortedMapProxy<V> {
    entries: Vec<(String, V)>,
}

impl<V> SortedMapProxy<V> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn try_reserve(
        &mut self,
        ledger: &mut AllocationLedger,
        additional: usize,
        stage: &'static str,
    ) -> Result<(), AllocationError> {
        reserve_vec_exact(ledger, &mut self.entries, additional, stage)
    }

    pub fn push_reserved(&mut self, key: String, value: V) {
        debug_assert!(self.entries.len() < self.entries.capacity());
        self.entries.push((key, value));
    }

    pub fn sort_unique(&mut self) -> Result<(), DuplicateMapKey> {
        self.entries
            .sort_unstable_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        if self
            .entries
            .windows(2)
            .any(|pair| pair[0].0.as_bytes() == pair[1].0.as_bytes())
        {
            return Err(DuplicateMapKey);
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn into_entries(self) -> Vec<(String, V)> {
        self.entries
    }

    pub fn entries(&self) -> &[(String, V)] {
        &self.entries
    }
}

impl<V> Default for SortedMapProxy<V> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
thread_local! {
    static FAIL_NEXT_OWNER_RESERVATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    static PENDING_DESERIALIZE_ALLOCATION: std::cell::Cell<Option<AllocationError>> = const {
        std::cell::Cell::new(None)
    };
}

fn deserialize_allocation_error<E>(error: AllocationError) -> E
where
    E: DeError,
{
    PENDING_DESERIALIZE_ALLOCATION.with(|pending| {
        debug_assert!(pending.get().is_none());
        pending.set(Some(error));
        let decoded = E::custom("resource limit: bounded owner carrier allocation failed");
        pending.set(None);
        decoded
    })
}

pub fn deserialize_reservation_error<E>(stage: &'static str, requested: usize) -> E
where
    E: DeError,
{
    deserialize_allocation_error(AllocationError {
        stage,
        requested: allocation_u64(requested),
        limit: u64::MAX,
        failure: AllocationFailure::Reservation,
    })
}

fn reserve_owner_slot<T>(values: &mut Vec<T>, stage: &'static str) -> Result<(), AllocationError> {
    if values.len() < values.capacity() {
        return Ok(());
    }
    let additional = values.capacity().max(1);
    let required = values
        .len()
        .checked_add(additional)
        .ok_or(AllocationError {
            stage,
            requested: u64::MAX,
            limit: u64::MAX,
            failure: AllocationFailure::Overflow,
        })?;
    let requested = required
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(AllocationError {
            stage,
            requested: u64::MAX,
            limit: u64::MAX,
            failure: AllocationFailure::Overflow,
        })?;
    #[cfg(test)]
    if FAIL_NEXT_OWNER_RESERVATION.with(|flag| flag.replace(false)) {
        return Err(AllocationError {
            stage,
            requested: allocation_u64(requested),
            limit: u64::MAX,
            failure: AllocationFailure::Reservation,
        });
    }
    values
        .try_reserve_exact(additional)
        .map_err(|_| AllocationError {
            stage,
            requested: allocation_u64(requested),
            limit: u64::MAX,
            failure: AllocationFailure::Reservation,
        })
}

#[cfg(test)]
pub fn fail_next_owner_reservation_for_test() {
    FAIL_NEXT_OWNER_RESERVATION.with(|flag| flag.set(true));
}

use serde::Serialize;
use serde::de::{
    Deserialize, DeserializeOwned, DeserializeSeed, Deserializer, EnumAccess, Error as DeError,
    MapAccess, SeqAccess, VariantAccess, Visitor,
};

#[derive(Debug, Clone, Copy, Default)]
struct LiveBytes {
    inline: u64,
    heap: u64,
}

impl LiveBytes {
    fn total(self) -> Result<u64, LiveBytesError> {
        self.inline.checked_add(self.heap).ok_or(LiveBytesError)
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

#[derive(Debug, Clone, Copy)]
pub struct LiveBytesError;

impl fmt::Display for LiveBytesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("logical live-byte accounting overflow")
    }
}

impl std::error::Error for LiveBytesError {}

impl serde::ser::Error for LiveBytesError {
    fn custom<T: fmt::Display>(_message: T) -> Self {
        Self
    }
}

#[derive(Debug, Clone, Copy)]
enum CompoundMode {
    Inline,
    Sequence,
    Map,
}

struct LiveSerializer;

struct Compound {
    value: LiveBytes,
    mode: CompoundMode,
    pending_map_key: Option<LiveBytes>,
}

impl Compound {
    fn add<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), LiveBytesError> {
        let bytes = value.serialize(LiveSerializer)?;
        match self.mode {
            CompoundMode::Inline => self.value.add_inline(bytes),
            CompoundMode::Sequence => self.value.add_heap(bytes),
            CompoundMode::Map => Err(LiveBytesError),
        }
    }
}

impl serde::Serializer for LiveSerializer {
    type Ok = LiveBytes;
    type Error = LiveBytesError;
    type SerializeSeq = Compound;
    type SerializeTuple = Compound;
    type SerializeTupleStruct = Compound;
    type SerializeTupleVariant = Compound;
    type SerializeMap = Compound;
    type SerializeStruct = Compound;
    type SerializeStructVariant = Compound;

    fn serialize_bool(self, _value: bool) -> Result<Self::Ok, Self::Error> {
        primitive::<bool>()
    }
    fn serialize_i8(self, _value: i8) -> Result<Self::Ok, Self::Error> {
        primitive::<i8>()
    }
    fn serialize_i16(self, _value: i16) -> Result<Self::Ok, Self::Error> {
        primitive::<i16>()
    }
    fn serialize_i32(self, _value: i32) -> Result<Self::Ok, Self::Error> {
        primitive::<i32>()
    }
    fn serialize_i64(self, _value: i64) -> Result<Self::Ok, Self::Error> {
        primitive::<i64>()
    }
    fn serialize_i128(self, _value: i128) -> Result<Self::Ok, Self::Error> {
        primitive::<i128>()
    }
    fn serialize_u8(self, _value: u8) -> Result<Self::Ok, Self::Error> {
        primitive::<u8>()
    }
    fn serialize_u16(self, _value: u16) -> Result<Self::Ok, Self::Error> {
        primitive::<u16>()
    }
    fn serialize_u32(self, _value: u32) -> Result<Self::Ok, Self::Error> {
        primitive::<u32>()
    }
    fn serialize_u64(self, _value: u64) -> Result<Self::Ok, Self::Error> {
        primitive::<u64>()
    }
    fn serialize_u128(self, _value: u128) -> Result<Self::Ok, Self::Error> {
        primitive::<u128>()
    }
    fn serialize_f32(self, value: f32) -> Result<Self::Ok, Self::Error> {
        value
            .is_finite()
            .then(primitive::<f32>)
            .ok_or(LiveBytesError)?
    }
    fn serialize_f64(self, value: f64) -> Result<Self::Ok, Self::Error> {
        value
            .is_finite()
            .then(primitive::<f64>)
            .ok_or(LiveBytesError)?
    }
    fn serialize_char(self, _value: char) -> Result<Self::Ok, Self::Error> {
        primitive::<char>()
    }
    fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
        Ok(LiveBytes {
            inline: usize_to_u64(std::mem::size_of::<String>())?,
            heap: usize_to_u64(value.len())?,
        })
    }
    fn serialize_bytes(self, value: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(LiveBytes {
            inline: usize_to_u64(std::mem::size_of::<Vec<u8>>())?,
            heap: usize_to_u64(value.len())?,
        })
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        primitive::<u8>()
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        let mut bytes = primitive::<u8>()?;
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
        primitive::<u32>()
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
        let mut bytes = primitive::<u32>()?;
        bytes.add_inline(value.serialize(self)?)?;
        Ok(bytes)
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        compound(CompoundMode::Sequence, std::mem::size_of::<Vec<()>>())
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        compound(CompoundMode::Inline, 0)
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        compound(CompoundMode::Inline, 0)
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        compound(CompoundMode::Inline, std::mem::size_of::<u32>())
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        compound(CompoundMode::Map, std::mem::size_of::<BTreeMap<(), ()>>())
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        compound(CompoundMode::Inline, 0)
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        compound(CompoundMode::Inline, std::mem::size_of::<u32>())
    }
}

fn usize_to_u64(value: usize) -> Result<u64, LiveBytesError> {
    u64::try_from(value).map_err(|_| LiveBytesError)
}

fn primitive<T>() -> Result<LiveBytes, LiveBytesError> {
    Ok(LiveBytes {
        inline: usize_to_u64(std::mem::size_of::<T>())?,
        heap: 0,
    })
}

fn compound(mode: CompoundMode, inline: usize) -> Result<Compound, LiveBytesError> {
    Ok(Compound {
        value: LiveBytes {
            inline: usize_to_u64(inline)?,
            heap: 0,
        },
        mode,
        pending_map_key: None,
    })
}

macro_rules! sequence_impl {
    ($trait_name:ident, $method:ident) => {
        impl serde::ser::$trait_name for Compound {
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

sequence_impl!(SerializeSeq, serialize_element);
sequence_impl!(SerializeTuple, serialize_element);
sequence_impl!(SerializeTupleStruct, serialize_field);
sequence_impl!(SerializeTupleVariant, serialize_field);

impl serde::ser::SerializeMap for Compound {
    type Ok = LiveBytes;
    type Error = LiveBytesError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        if self.pending_map_key.is_some() {
            return Err(LiveBytesError);
        }
        self.pending_map_key = Some(key.serialize(LiveSerializer)?);
        Ok(())
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self.pending_map_key.take().ok_or(LiveBytesError)?;
        self.value.add_heap(key)?;
        self.value.add_heap(value.serialize(LiveSerializer)?)?;
        self.value.heap = self
            .value
            .heap
            .checked_add(usize_to_u64(3 * std::mem::size_of::<usize>())?)
            .ok_or(LiveBytesError)?;
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.pending_map_key
            .map_or(Ok(self.value), |_| Err(LiveBytesError))
    }
}

impl serde::ser::SerializeStruct for Compound {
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

impl serde::ser::SerializeStructVariant for Compound {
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

pub fn live_bytes<T: Serialize + ?Sized>(value: &T) -> Result<usize, LiveBytesError> {
    let total = value.serialize(LiveSerializer)?.total()?;
    usize::try_from(total).map_err(|_| LiveBytesError)
}

/// Deserialize an owned sequence while making the allocation of the actual
/// returned `Vec` fallible.  Serde's blanket `Vec<T>` implementation uses
/// infallible `with_capacity`/`push`, which is unsuitable for governed task
/// owners decoded under a byte cap.
pub fn deserialize_vec<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct FallibleVecVisitor<T>(PhantomData<T>);

    impl<'de, T> Visitor<'de> for FallibleVecVisitor<T>
    where
        T: Deserialize<'de>,
    {
        type Value = Vec<T>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a fallibly allocated sequence")
        }

        fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut values = Vec::new();
            loop {
                match sequence.next_element()? {
                    Some(value) => {
                        reserve_owner_slot(&mut values, "typed owner sequence")
                            .map_err(deserialize_allocation_error::<A::Error>)?;
                        values.push(value);
                    }
                    None => return Ok(values),
                }
            }
        }
    }

    deserializer.deserialize_seq(FallibleVecVisitor(PhantomData))
}

struct FallibleStringSeed;

impl<'de> DeserializeSeed<'de> for FallibleStringSeed {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_string(deserializer)
    }
}

pub fn deserialize_vec_string<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct StringVecVisitor;
    impl<'de> Visitor<'de> for StringVecVisitor {
        type Value = Vec<String>;
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a fallibly allocated string sequence")
        }
        fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut values = Vec::new();
            loop {
                match sequence.next_element_seed(FallibleStringSeed)? {
                    Some(value) => {
                        reserve_owner_slot(&mut values, "typed owner string sequence")
                            .map_err(deserialize_allocation_error::<A::Error>)?;
                        values.push(value);
                    }
                    None => return Ok(values),
                }
            }
        }
    }
    deserializer.deserialize_seq(StringVecVisitor)
}

struct FallibleStringPairSeed;

impl<'de> DeserializeSeed<'de> for FallibleStringPairSeed {
    type Value = (String, String);
    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct PairVisitor;
        impl<'de> Visitor<'de> for PairVisitor {
            type Value = (String, String);
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a two-string tuple")
            }
            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let first = sequence
                    .next_element_seed(FallibleStringSeed)?
                    .ok_or_else(|| A::Error::custom("missing first string"))?;
                let second = sequence
                    .next_element_seed(FallibleStringSeed)?
                    .ok_or_else(|| A::Error::custom("missing second string"))?;
                if sequence.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(A::Error::custom("too many pair elements"));
                }
                Ok((first, second))
            }
        }
        deserializer.deserialize_tuple(2, PairVisitor)
    }
}

struct FallibleStringTripleSeed;

impl<'de> DeserializeSeed<'de> for FallibleStringTripleSeed {
    type Value = (String, String, String);
    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct TripleVisitor;
        impl<'de> Visitor<'de> for TripleVisitor {
            type Value = (String, String, String);
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a three-string tuple")
            }
            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let first = sequence
                    .next_element_seed(FallibleStringSeed)?
                    .ok_or_else(|| A::Error::custom("missing first string"))?;
                let second = sequence
                    .next_element_seed(FallibleStringSeed)?
                    .ok_or_else(|| A::Error::custom("missing second string"))?;
                let third = sequence
                    .next_element_seed(FallibleStringSeed)?
                    .ok_or_else(|| A::Error::custom("missing third string"))?;
                if sequence.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(A::Error::custom("too many triple elements"));
                }
                Ok((first, second, third))
            }
        }
        deserializer.deserialize_tuple(3, TripleVisitor)
    }
}

macro_rules! fallible_string_tuple_vec {
    ($name:ident, $seed:ident, $value:ty, $label:literal) => {
        pub fn $name<'de, D>(deserializer: D) -> Result<Vec<$value>, D::Error>
        where
            D: Deserializer<'de>,
        {
            struct TupleVecVisitor;
            impl<'de> Visitor<'de> for TupleVecVisitor {
                type Value = Vec<$value>;
                fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                    formatter.write_str($label)
                }
                fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
                where
                    A: SeqAccess<'de>,
                {
                    let mut values = Vec::new();
                    loop {
                        match sequence.next_element_seed($seed)? {
                            Some(value) => {
                                reserve_owner_slot(&mut values, "typed owner tuple sequence")
                                    .map_err(deserialize_allocation_error::<A::Error>)?;
                                values.push(value);
                            }
                            None => return Ok(values),
                        }
                    }
                }
            }
            deserializer.deserialize_seq(TupleVecVisitor)
        }
    };
}

fallible_string_tuple_vec!(
    deserialize_vec_string_pair,
    FallibleStringPairSeed,
    (String, String),
    "a fallibly allocated sequence of string pairs"
);
fallible_string_tuple_vec!(
    deserialize_vec_string_triple,
    FallibleStringTripleSeed,
    (String, String, String),
    "a fallibly allocated sequence of string triples"
);

/// Deserialize into the returned `String` after reserving that actual owner
/// carrier fallibly. This works for both byte-stream and in-memory Value
/// deserializers used by existing restart paths.
pub fn deserialize_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    struct FallibleStringVisitor;
    impl Visitor<'_> for FallibleStringVisitor {
        type Value = String;
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a fallibly allocated string")
        }
        fn visit_borrowed_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: DeError,
        {
            fallible_string_copy(value).map_err(deserialize_allocation_error::<E>)
        }
        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: DeError,
        {
            fallible_string_copy(value).map_err(deserialize_allocation_error::<E>)
        }
        fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
        where
            E: DeError,
        {
            Ok(value)
        }
    }
    deserializer.deserialize_str(FallibleStringVisitor)
}

pub fn deserialize_option_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct FallibleOptionStringVisitor;
    impl<'de> Visitor<'de> for FallibleOptionStringVisitor {
        type Value = Option<String>;
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("null or a fallibly allocated string")
        }
        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserialize_string(deserializer).map(Some)
        }
    }
    deserializer.deserialize_option(FallibleOptionStringVisitor)
}

fn fallible_string_copy(value: &str) -> Result<String, AllocationError> {
    let mut output = String::new();
    output
        .try_reserve_exact(value.len())
        .map_err(|_| AllocationError {
            stage: "typed owner string",
            requested: allocation_u64(value.len()),
            limit: u64::MAX,
            failure: AllocationFailure::Reservation,
        })?;
    output.push_str(value);
    Ok(output)
}

#[derive(Debug)]
pub enum BoundedJsonError {
    Allocation(AllocationError),
    Invalid { offset: usize, detail: &'static str },
}

impl BoundedJsonError {
    pub fn allocation(&self) -> Option<AllocationError> {
        match self {
            Self::Allocation(error) => Some(*error),
            Self::Invalid { .. } => None,
        }
    }
}

impl fmt::Display for BoundedJsonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Allocation(error) => error.fmt(formatter),
            Self::Invalid { offset, detail } => {
                write!(formatter, "invalid JSON at byte {offset}: {detail}")
            }
        }
    }
}

impl std::error::Error for BoundedJsonError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::Invalid { .. } => None,
        }
    }
}

impl From<AllocationError> for BoundedJsonError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundedJsonLimits {
    pub max_input_bytes: usize,
    /// Root is depth zero; each nested value adds one.
    pub max_depth: usize,
    pub max_string_bytes: usize,
    pub max_number_bytes: usize,
    pub max_container_entries: usize,
    pub max_total_entries: usize,
    pub max_total_values: usize,
}

impl BoundedJsonLimits {
    fn validate(self) -> Result<(), BoundedJsonError> {
        let fields = [
            ("json limit input", self.max_input_bytes),
            ("json limit depth", self.max_depth),
            ("json limit string", self.max_string_bytes),
            ("json limit number", self.max_number_bytes),
            ("json limit container entries", self.max_container_entries),
            ("json limit total entries", self.max_total_entries),
            ("json limit total values", self.max_total_values),
        ];
        for (stage, value) in fields {
            if value == 0 {
                return Err(BoundedJsonError::Allocation(AllocationError {
                    stage,
                    requested: 1,
                    limit: 0,
                    failure: AllocationFailure::Limit,
                }));
            }
        }
        Ok(())
    }
}

/// Bounded JSON proxy. Arrays and objects use only stable fallibly reservable
/// vectors; object keys are sorted and duplicate-free before return.
#[derive(Debug, PartialEq)]
pub enum BoundedJsonValue {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<BoundedJsonValue>),
    Object(SortedMapProxy<BoundedJsonValue>),
}

impl BoundedJsonValue {
    /// Consume this proxy through serde without first constructing a
    /// `serde_json::Value`.
    ///
    /// This seam moves owned strings and suppresses sequence/map size hints,
    /// but serde's blanket collection visitors still grow their final target
    /// carriers infallibly. A B23 typed owner is allocation-safe only when its
    /// variable fields use audited fallible visitors/materializers.
    pub fn deserialize_owned<T: DeserializeOwned>(
        self,
        ledger: &mut AllocationLedger,
        probe: &mut FixedNodeProbe,
    ) -> Result<T, BoundedJsonDeserializeError> {
        T::deserialize(BoundedJsonDeserializer::new(self, ledger, probe))
    }
}

/// Consume a bounded object while keeping its parsed carrier charged for the
/// entire typed-field conversion. The callback receives the same explicit
/// operation ledger used by the proxy deserializer; the proxy carrier is
/// released only after the callback returns.
pub fn deserialize_bounded_object_with<T>(
    value: BoundedJsonValue,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    decode: impl FnOnce(
        Vec<(String, BoundedJsonValue)>,
        &mut AllocationLedger,
        &mut FixedNodeProbe,
    ) -> Result<T, BoundedJsonDeserializeError>,
) -> Result<T, BoundedJsonDeserializeError> {
    let BoundedJsonValue::Object(entries) = value else {
        return Err(BoundedJsonDeserializeError::Invalid(
            BOUNDED_JSON_TYPED_INVALID,
        ));
    };
    let entries = entries.into_entries();
    let proxy_capacity_bytes = capacity_bytes::<(String, BoundedJsonValue)>(
        entries.capacity(),
        "bounded JSON typed map proxy",
    )?;
    let logical_bytes = btree_logical_bytes::<BoundedJsonValue>(
        entries.len(),
        ledger,
        "bounded JSON typed map nodes",
    )?;
    before_fixed_node(
        ledger,
        probe,
        FixedNodeSite::BTreeMapMaterialization,
        logical_bytes,
        "bounded JSON typed map nodes",
    )?;

    let decoded = decode(entries, ledger, probe);
    ledger.release(proxy_capacity_bytes);
    decoded
}

/// Decode an actual typed `Vec` through the bounded proxy while charging its
/// allocator-reported capacity before any proxy element is consumed. The
/// parsed array therefore overlaps the final owner carrier in the task ledger,
/// and the final carrier charge remains live after the proxy is released.
pub fn deserialize_bounded_vec<T: DeserializeOwned>(
    value: BoundedJsonValue,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    stage: &'static str,
) -> Result<Vec<T>, BoundedJsonDeserializeError> {
    let BoundedJsonValue::Array(values) = value else {
        return Err(BoundedJsonDeserializeError::Invalid(
            BOUNDED_JSON_TYPED_INVALID,
        ));
    };
    let proxy_capacity_bytes =
        capacity_bytes::<BoundedJsonValue>(values.capacity(), "bounded JSON typed sequence proxy")?;
    let mut decoded = Vec::new();
    if let Err(error) = reserve_vec_exact(ledger, &mut decoded, values.len(), stage) {
        drop(values);
        ledger.release(proxy_capacity_bytes);
        return Err(error.into());
    }
    let decoded_capacity_bytes = capacity_bytes::<T>(decoded.capacity(), stage)?;
    let conversion = values.into_iter().try_for_each(|value| {
        decoded.push(value.deserialize_owned(ledger, probe)?);
        Ok::<(), BoundedJsonDeserializeError>(())
    });
    ledger.release(proxy_capacity_bytes);
    match conversion {
        Ok(()) => Ok(decoded),
        Err(error) => {
            drop(decoded);
            ledger.release(decoded_capacity_bytes);
            Err(error)
        }
    }
}

const BOUNDED_JSON_TYPED_INVALID: &str = "bounded JSON typed deserialization failed";

#[derive(Debug)]
pub enum BoundedJsonDeserializeError {
    Allocation(AllocationError),
    Invalid(&'static str),
}

impl fmt::Display for BoundedJsonDeserializeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Allocation(error) => error.fmt(formatter),
            Self::Invalid(detail) => formatter.write_str(detail),
        }
    }
}

impl std::error::Error for BoundedJsonDeserializeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::Invalid(_) => None,
        }
    }
}

impl DeError for BoundedJsonDeserializeError {
    fn custom<T: fmt::Display>(_message: T) -> Self {
        if let Some(error) = PENDING_DESERIALIZE_ALLOCATION.with(|pending| pending.replace(None)) {
            return Self::Allocation(error);
        }
        // Do not allocate a diagnostic String on the bounded path.
        Self::Invalid(BOUNDED_JSON_TYPED_INVALID)
    }
}

impl From<AllocationError> for BoundedJsonDeserializeError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

/// Owned serde deserializer over a bounded JSON proxy.
pub const BOUNDED_JSON_VALUE_NEWTYPE: &str = "alfars.bounded-json-value.v1";

pub struct BoundedJsonDeserializer<'a> {
    value: BoundedJsonValue,
    ledger: &'a mut AllocationLedger,
    probe: &'a mut FixedNodeProbe,
}

impl<'a> BoundedJsonDeserializer<'a> {
    pub fn new(
        value: BoundedJsonValue,
        ledger: &'a mut AllocationLedger,
        probe: &'a mut FixedNodeProbe,
    ) -> Self {
        Self {
            value,
            ledger,
            probe,
        }
    }

    fn invalid(detail: &'static str) -> BoundedJsonDeserializeError {
        BoundedJsonDeserializeError::Invalid(detail)
    }

    fn visit_array<'de, V>(
        values: Vec<BoundedJsonValue>,
        ledger: &'a mut AllocationLedger,
        probe: &'a mut FixedNodeProbe,
        visitor: V,
    ) -> Result<V::Value, BoundedJsonDeserializeError>
    where
        V: Visitor<'de>,
    {
        let proxy_capacity_bytes = capacity_bytes::<BoundedJsonValue>(
            values.capacity(),
            "bounded JSON typed sequence proxy",
        )?;
        visitor.visit_seq(BoundedJsonSeqAccess {
            values: values.into_iter(),
            ledger,
            probe,
            proxy_capacity_bytes,
        })
    }

    fn visit_object<'de, V>(
        entries: SortedMapProxy<BoundedJsonValue>,
        ledger: &'a mut AllocationLedger,
        probe: &'a mut FixedNodeProbe,
        visitor: V,
    ) -> Result<V::Value, BoundedJsonDeserializeError>
    where
        V: Visitor<'de>,
    {
        let entries = entries.into_entries();
        let proxy_capacity_bytes = capacity_bytes::<(String, BoundedJsonValue)>(
            entries.capacity(),
            "bounded JSON typed map proxy",
        )?;
        let logical_bytes = btree_logical_bytes::<BoundedJsonValue>(
            entries.len(),
            ledger,
            "bounded JSON typed map nodes",
        )?;
        before_fixed_node(
            ledger,
            probe,
            FixedNodeSite::BTreeMapMaterialization,
            logical_bytes,
            "bounded JSON typed map nodes",
        )?;
        visitor.visit_map(BoundedJsonMapAccess {
            entries: entries.into_iter(),
            pending_value: None,
            ledger,
            probe,
            proxy_capacity_bytes,
        })
    }
}

impl<'de> Deserializer<'de> for BoundedJsonDeserializer<'_> {
    type Error = BoundedJsonDeserializeError;

    fn deserialize_any<V>(self, visitor: V) -> Result<V::Value, Self::Error>
    where
        V: Visitor<'de>,
    {
        let Self {
            value,
            ledger,
            probe,
        } = self;
        match value {
            BoundedJsonValue::Null => visitor.visit_unit(),
            BoundedJsonValue::Bool(value) => visitor.visit_bool(value),
            BoundedJsonValue::Number(value) => {
                if let Some(value) = value.as_i64() {
                    visitor.visit_i64(value)
                } else if let Some(value) = value.as_u64() {
                    visitor.visit_u64(value)
                } else if let Some(value) = value.as_f64() {
                    visitor.visit_f64(value)
                } else {
                    Err(Self::invalid("bounded JSON number is not representable"))
                }
            }
            BoundedJsonValue::String(value) => visitor.visit_string(value),
            BoundedJsonValue::Array(values) => Self::visit_array(values, ledger, probe, visitor),
            BoundedJsonValue::Object(entries) => {
                Self::visit_object(entries, ledger, probe, visitor)
            }
        }
    }

    fn deserialize_option<V>(self, visitor: V) -> Result<V::Value, Self::Error>
    where
        V: Visitor<'de>,
    {
        let Self {
            value,
            ledger,
            probe,
        } = self;
        match value {
            BoundedJsonValue::Null => visitor.visit_none(),
            value => visitor.visit_some(Self::new(value, ledger, probe)),
        }
    }

    fn deserialize_newtype_struct<V>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error>
    where
        V: Visitor<'de>,
    {
        let Self {
            value,
            ledger,
            probe,
        } = self;
        if name == BOUNDED_JSON_VALUE_NEWTYPE && matches!(&value, BoundedJsonValue::Object(_)) {
            before_fixed_node(
                ledger,
                probe,
                FixedNodeSite::JsonObjectMaterialization,
                std::mem::size_of::<serde_json::Value>(),
                "bounded JSON value object wrapper",
            )?;
        }
        visitor.visit_newtype_struct(Self::new(value, ledger, probe))
    }

    fn deserialize_enum<V>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error>
    where
        V: Visitor<'de>,
    {
        let Self {
            value,
            ledger,
            probe,
        } = self;
        match value {
            BoundedJsonValue::String(variant) => visitor.visit_enum(BoundedJsonEnumAccess {
                variant,
                value: None,
                ledger,
                probe,
            }),
            BoundedJsonValue::Object(entries) if entries.len() == 1 => {
                let entries = entries.into_entries();
                let proxy_capacity_bytes = capacity_bytes::<(String, BoundedJsonValue)>(
                    entries.capacity(),
                    "bounded JSON enum proxy",
                )?;
                let logical_bytes = btree_logical_bytes::<BoundedJsonValue>(
                    entries.len(),
                    ledger,
                    "bounded JSON enum map node",
                )?;
                before_fixed_node(
                    ledger,
                    probe,
                    FixedNodeSite::BTreeMapMaterialization,
                    logical_bytes,
                    "bounded JSON enum map node",
                )?;
                let mut entries = entries.into_iter();
                let (variant, value) = entries
                    .next()
                    .ok_or_else(|| Self::invalid("bounded JSON enum object is empty"))?;
                drop(entries);
                ledger.release(proxy_capacity_bytes);
                visitor.visit_enum(BoundedJsonEnumAccess {
                    variant,
                    value: Some(value),
                    ledger,
                    probe,
                })
            }
            _ => Err(Self::invalid(
                "bounded JSON enum requires a string or one-entry object",
            )),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct seq tuple tuple_struct map struct identifier ignored_any
    }
}

struct BoundedJsonSeqAccess<'a> {
    values: std::vec::IntoIter<BoundedJsonValue>,
    ledger: &'a mut AllocationLedger,
    probe: &'a mut FixedNodeProbe,
    proxy_capacity_bytes: usize,
}

impl Drop for BoundedJsonSeqAccess<'_> {
    fn drop(&mut self) {
        self.ledger.release(self.proxy_capacity_bytes);
    }
}

impl<'de> SeqAccess<'de> for BoundedJsonSeqAccess<'_> {
    type Error = BoundedJsonDeserializeError;

    fn next_element_seed<T>(&mut self, seed: T) -> Result<Option<T::Value>, Self::Error>
    where
        T: DeserializeSeed<'de>,
    {
        let Some(value) = self.values.next() else {
            return Ok(None);
        };
        seed.deserialize(BoundedJsonDeserializer::new(
            value,
            &mut *self.ledger,
            &mut *self.probe,
        ))
        .map(Some)
    }

    fn size_hint(&self) -> Option<usize> {
        None
    }
}

struct BoundedJsonMapAccess<'a> {
    entries: std::vec::IntoIter<(String, BoundedJsonValue)>,
    pending_value: Option<BoundedJsonValue>,
    ledger: &'a mut AllocationLedger,
    probe: &'a mut FixedNodeProbe,
    proxy_capacity_bytes: usize,
}

impl Drop for BoundedJsonMapAccess<'_> {
    fn drop(&mut self) {
        self.ledger.release(self.proxy_capacity_bytes);
    }
}

impl<'de> MapAccess<'de> for BoundedJsonMapAccess<'_> {
    type Error = BoundedJsonDeserializeError;

    fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error>
    where
        K: DeserializeSeed<'de>,
    {
        if self.pending_value.is_some() {
            return Err(BoundedJsonDeserializer::invalid(
                "bounded JSON map value was not consumed",
            ));
        }
        let Some((key, value)) = self.entries.next() else {
            return Ok(None);
        };
        self.pending_value = Some(value);
        seed.deserialize(BoundedJsonDeserializer::new(
            BoundedJsonValue::String(key),
            &mut *self.ledger,
            &mut *self.probe,
        ))
        .map(Some)
    }

    fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Self::Error>
    where
        V: DeserializeSeed<'de>,
    {
        let value = self
            .pending_value
            .take()
            .ok_or_else(|| BoundedJsonDeserializer::invalid("bounded JSON map value has no key"))?;
        seed.deserialize(BoundedJsonDeserializer::new(
            value,
            &mut *self.ledger,
            &mut *self.probe,
        ))
    }

    fn size_hint(&self) -> Option<usize> {
        None
    }
}

struct BoundedJsonEnumAccess<'a> {
    variant: String,
    value: Option<BoundedJsonValue>,
    ledger: &'a mut AllocationLedger,
    probe: &'a mut FixedNodeProbe,
}

impl<'de, 'a> EnumAccess<'de> for BoundedJsonEnumAccess<'a> {
    type Error = BoundedJsonDeserializeError;
    type Variant = BoundedJsonVariantAccess<'a>;

    fn variant_seed<V>(self, seed: V) -> Result<(V::Value, Self::Variant), Self::Error>
    where
        V: DeserializeSeed<'de>,
    {
        let Self {
            variant,
            value,
            ledger,
            probe,
        } = self;
        let variant = seed.deserialize(BoundedJsonDeserializer::new(
            BoundedJsonValue::String(variant),
            &mut *ledger,
            &mut *probe,
        ))?;
        Ok((
            variant,
            BoundedJsonVariantAccess {
                value,
                ledger,
                probe,
            },
        ))
    }
}

struct BoundedJsonVariantAccess<'a> {
    value: Option<BoundedJsonValue>,
    ledger: &'a mut AllocationLedger,
    probe: &'a mut FixedNodeProbe,
}

impl<'de> VariantAccess<'de> for BoundedJsonVariantAccess<'_> {
    type Error = BoundedJsonDeserializeError;

    fn unit_variant(self) -> Result<(), Self::Error> {
        match self.value {
            None | Some(BoundedJsonValue::Null) => Ok(()),
            Some(_) => Err(BoundedJsonDeserializer::invalid(
                "bounded JSON unit variant has a value",
            )),
        }
    }

    fn newtype_variant_seed<T>(self, seed: T) -> Result<T::Value, Self::Error>
    where
        T: DeserializeSeed<'de>,
    {
        let value = self.value.ok_or_else(|| {
            BoundedJsonDeserializer::invalid("bounded JSON newtype variant has no value")
        })?;
        seed.deserialize(BoundedJsonDeserializer::new(value, self.ledger, self.probe))
    }

    fn tuple_variant<V>(self, _len: usize, visitor: V) -> Result<V::Value, Self::Error>
    where
        V: Visitor<'de>,
    {
        let value = self.value.ok_or_else(|| {
            BoundedJsonDeserializer::invalid("bounded JSON tuple variant has no value")
        })?;
        Deserializer::deserialize_seq(
            BoundedJsonDeserializer::new(value, self.ledger, self.probe),
            visitor,
        )
    }

    fn struct_variant<V>(
        self,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error>
    where
        V: Visitor<'de>,
    {
        let value = self.value.ok_or_else(|| {
            BoundedJsonDeserializer::invalid("bounded JSON struct variant has no value")
        })?;
        Deserializer::deserialize_map(
            BoundedJsonDeserializer::new(value, self.ledger, self.probe),
            visitor,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonArrayState {
    FirstOrEnd,
    Value,
    AwaitingValue,
    CommaOrEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonObjectState {
    FirstKeyOrEnd,
    Key,
    AwaitingValue,
    CommaOrEnd,
}

enum JsonFrame {
    Array {
        values: Vec<BoundedJsonValue>,
        state: JsonArrayState,
    },
    Object {
        entries: SortedMapProxy<BoundedJsonValue>,
        pending_key: Option<String>,
        state: JsonObjectState,
    },
}

enum JsonValueStart {
    Complete(BoundedJsonValue),
    Frame(JsonFrame),
}

enum JsonParserAction {
    Continue,
    StartValue,
    CloseArray,
    CloseObject,
}

/// Parse one complete JSON document without constructing an infallible
/// `Value::Object`/`BTreeMap`. Parsing is iterative; the explicit frame stack
/// is fallibly reserved and governed by both depth and task limits.
pub fn parse_bounded_json(
    input: &[u8],
    limits: BoundedJsonLimits,
    ledger: &mut AllocationLedger,
) -> Result<BoundedJsonValue, BoundedJsonError> {
    limits.validate()?;
    if input.len() > limits.max_input_bytes {
        return Err(json_limit_error(
            "json input bytes",
            input.len(),
            limits.max_input_bytes,
        ));
    }
    let original_current = ledger.current();
    let result = parse_bounded_json_inner(input, limits, ledger);
    if result.is_err() {
        ledger.restore_current(original_current);
    }
    result
}

fn parse_bounded_json_inner(
    input: &[u8],
    limits: BoundedJsonLimits,
    ledger: &mut AllocationLedger,
) -> Result<BoundedJsonValue, BoundedJsonError> {
    let mut cursor = JsonCursor::new(input);
    let mut stack: Vec<JsonFrame> = Vec::new();
    let mut total_entries = 0usize;
    let mut total_values = 0usize;
    let mut started = false;
    let mut completed: Option<BoundedJsonValue> = None;

    loop {
        if let Some(value) = completed.take() {
            match stack.last_mut() {
                Some(JsonFrame::Array { values, state }) => {
                    if *state != JsonArrayState::AwaitingValue {
                        return Err(cursor.invalid("array value arrived in invalid state"));
                    }
                    debug_assert!(values.len() < values.capacity());
                    values.push(value);
                    *state = JsonArrayState::CommaOrEnd;
                    continue;
                }
                Some(JsonFrame::Object {
                    entries,
                    pending_key,
                    state,
                }) => {
                    if *state != JsonObjectState::AwaitingValue {
                        return Err(cursor.invalid("object value arrived in invalid state"));
                    }
                    let key = pending_key
                        .take()
                        .ok_or_else(|| cursor.invalid("object value has no key"))?;
                    entries.push_reserved(key, value);
                    *state = JsonObjectState::CommaOrEnd;
                    continue;
                }
                None => {
                    cursor.skip_whitespace();
                    if !cursor.is_eof() {
                        return Err(cursor.invalid("trailing bytes after root value"));
                    }
                    let stack_bytes =
                        capacity_bytes::<JsonFrame>(stack.capacity(), "json frame stack")?;
                    ledger.release(stack_bytes);
                    return Ok(value);
                }
            }
        }

        if !started {
            started = true;
            match start_json_value(&mut cursor, 0, &limits, ledger, &mut total_values)? {
                JsonValueStart::Complete(value) => completed = Some(value),
                JsonValueStart::Frame(frame) => {
                    reserve_vec_exact(ledger, &mut stack, 1, "json frame stack")?;
                    stack.push(frame);
                }
            }
            continue;
        }

        let action = match stack.last_mut() {
            Some(JsonFrame::Array { values, state }) => match *state {
                JsonArrayState::FirstOrEnd => {
                    cursor.skip_whitespace();
                    if cursor.consume_if(b']') {
                        JsonParserAction::CloseArray
                    } else {
                        prepare_json_entry(
                            values.len(),
                            &mut total_entries,
                            &limits,
                            ledger,
                            values,
                            "json array entries",
                        )?;
                        *state = JsonArrayState::AwaitingValue;
                        JsonParserAction::StartValue
                    }
                }
                JsonArrayState::Value => {
                    prepare_json_entry(
                        values.len(),
                        &mut total_entries,
                        &limits,
                        ledger,
                        values,
                        "json array entries",
                    )?;
                    *state = JsonArrayState::AwaitingValue;
                    JsonParserAction::StartValue
                }
                JsonArrayState::AwaitingValue => {
                    return Err(cursor.invalid("array is awaiting a child value"));
                }
                JsonArrayState::CommaOrEnd => {
                    cursor.skip_whitespace();
                    if cursor.consume_if(b']') {
                        JsonParserAction::CloseArray
                    } else if cursor.consume_if(b',') {
                        *state = JsonArrayState::Value;
                        JsonParserAction::Continue
                    } else {
                        return Err(cursor.invalid("expected comma or array end"));
                    }
                }
            },
            Some(JsonFrame::Object {
                entries,
                pending_key,
                state,
            }) => match *state {
                JsonObjectState::FirstKeyOrEnd => {
                    cursor.skip_whitespace();
                    if cursor.consume_if(b'}') {
                        JsonParserAction::CloseObject
                    } else {
                        prepare_json_object_entry(entries, &mut total_entries, &limits, ledger)?;
                        let key = cursor.parse_string(&limits, ledger, "json object key bytes")?;
                        cursor.skip_whitespace();
                        cursor.expect(b':', "expected colon after object key")?;
                        *pending_key = Some(key);
                        *state = JsonObjectState::AwaitingValue;
                        JsonParserAction::StartValue
                    }
                }
                JsonObjectState::Key => {
                    prepare_json_object_entry(entries, &mut total_entries, &limits, ledger)?;
                    cursor.skip_whitespace();
                    let key = cursor.parse_string(&limits, ledger, "json object key bytes")?;
                    cursor.skip_whitespace();
                    cursor.expect(b':', "expected colon after object key")?;
                    *pending_key = Some(key);
                    *state = JsonObjectState::AwaitingValue;
                    JsonParserAction::StartValue
                }
                JsonObjectState::AwaitingValue => {
                    return Err(cursor.invalid("object is awaiting a child value"));
                }
                JsonObjectState::CommaOrEnd => {
                    cursor.skip_whitespace();
                    if cursor.consume_if(b'}') {
                        JsonParserAction::CloseObject
                    } else if cursor.consume_if(b',') {
                        *state = JsonObjectState::Key;
                        JsonParserAction::Continue
                    } else {
                        return Err(cursor.invalid("expected comma or object end"));
                    }
                }
            },
            None => return Err(cursor.invalid("root value did not complete")),
        };

        match action {
            JsonParserAction::Continue => {}
            JsonParserAction::StartValue => {
                let depth = stack.len();
                match start_json_value(&mut cursor, depth, &limits, ledger, &mut total_values)? {
                    JsonValueStart::Complete(value) => completed = Some(value),
                    JsonValueStart::Frame(frame) => {
                        reserve_vec_exact(ledger, &mut stack, 1, "json frame stack")?;
                        stack.push(frame);
                    }
                }
            }
            JsonParserAction::CloseArray => match stack.pop() {
                Some(JsonFrame::Array { values, .. }) => {
                    completed = Some(BoundedJsonValue::Array(values));
                }
                _ => return Err(cursor.invalid("array close mismatched the frame stack")),
            },
            JsonParserAction::CloseObject => match stack.pop() {
                Some(JsonFrame::Object { mut entries, .. }) => {
                    entries
                        .sort_unique()
                        .map_err(|_| cursor.invalid("duplicate object key"))?;
                    completed = Some(BoundedJsonValue::Object(entries));
                }
                _ => return Err(cursor.invalid("object close mismatched the frame stack")),
            },
        }
    }
}

fn start_json_value(
    cursor: &mut JsonCursor<'_>,
    depth: usize,
    limits: &BoundedJsonLimits,
    ledger: &mut AllocationLedger,
    total_values: &mut usize,
) -> Result<JsonValueStart, BoundedJsonError> {
    if depth > limits.max_depth {
        return Err(json_limit_error(
            "json nesting depth",
            depth,
            limits.max_depth,
        ));
    }
    *total_values = total_values
        .checked_add(1)
        .ok_or_else(|| json_overflow_error("json total values", limits.max_total_values))?;
    if *total_values > limits.max_total_values {
        return Err(json_limit_error(
            "json total values",
            *total_values,
            limits.max_total_values,
        ));
    }

    cursor.skip_whitespace();
    let byte = cursor
        .peek()
        .ok_or_else(|| cursor.invalid("expected a JSON value"))?;
    match byte {
        b'n' => {
            cursor.consume_literal(b"null")?;
            Ok(JsonValueStart::Complete(BoundedJsonValue::Null))
        }
        b't' => {
            cursor.consume_literal(b"true")?;
            Ok(JsonValueStart::Complete(BoundedJsonValue::Bool(true)))
        }
        b'f' => {
            cursor.consume_literal(b"false")?;
            Ok(JsonValueStart::Complete(BoundedJsonValue::Bool(false)))
        }
        b'"' => Ok(JsonValueStart::Complete(BoundedJsonValue::String(
            cursor.parse_string(limits, ledger, "json string bytes")?,
        ))),
        b'[' => {
            cursor.advance(1);
            Ok(JsonValueStart::Frame(JsonFrame::Array {
                values: Vec::new(),
                state: JsonArrayState::FirstOrEnd,
            }))
        }
        b'{' => {
            cursor.advance(1);
            Ok(JsonValueStart::Frame(JsonFrame::Object {
                entries: SortedMapProxy::new(),
                pending_key: None,
                state: JsonObjectState::FirstKeyOrEnd,
            }))
        }
        b'-' | b'0'..=b'9' => Ok(JsonValueStart::Complete(BoundedJsonValue::Number(
            cursor.parse_number(limits)?,
        ))),
        _ => Err(cursor.invalid("unexpected byte at value start")),
    }
}

fn prepare_json_entry(
    current_len: usize,
    total_entries: &mut usize,
    limits: &BoundedJsonLimits,
    ledger: &mut AllocationLedger,
    values: &mut Vec<BoundedJsonValue>,
    stage: &'static str,
) -> Result<(), BoundedJsonError> {
    check_json_entry_count(current_len, total_entries, limits)?;
    reserve_vec_exact(ledger, values, 1, stage)?;
    Ok(())
}

fn prepare_json_object_entry(
    entries: &mut SortedMapProxy<BoundedJsonValue>,
    total_entries: &mut usize,
    limits: &BoundedJsonLimits,
    ledger: &mut AllocationLedger,
) -> Result<(), BoundedJsonError> {
    check_json_entry_count(entries.len(), total_entries, limits)?;
    entries.try_reserve(ledger, 1, "json object entries")?;
    Ok(())
}

fn check_json_entry_count(
    current_len: usize,
    total_entries: &mut usize,
    limits: &BoundedJsonLimits,
) -> Result<(), BoundedJsonError> {
    let requested_container = current_len.checked_add(1).ok_or_else(|| {
        json_overflow_error("json container entries", limits.max_container_entries)
    })?;
    if requested_container > limits.max_container_entries {
        return Err(json_limit_error(
            "json container entries",
            requested_container,
            limits.max_container_entries,
        ));
    }
    *total_entries = total_entries
        .checked_add(1)
        .ok_or_else(|| json_overflow_error("json total entries", limits.max_total_entries))?;
    if *total_entries > limits.max_total_entries {
        return Err(json_limit_error(
            "json total entries",
            *total_entries,
            limits.max_total_entries,
        ));
    }
    Ok(())
}

fn json_limit_error(stage: &'static str, requested: usize, limit: usize) -> BoundedJsonError {
    BoundedJsonError::Allocation(AllocationError {
        stage,
        requested: allocation_u64(requested),
        limit: allocation_u64(limit),
        failure: AllocationFailure::Limit,
    })
}

fn json_overflow_error(stage: &'static str, limit: usize) -> BoundedJsonError {
    BoundedJsonError::Allocation(AllocationError {
        stage,
        requested: u64::MAX,
        limit: allocation_u64(limit),
        failure: AllocationFailure::Overflow,
    })
}

struct JsonCursor<'a> {
    input: &'a [u8],
    position: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self { input, position: 0 }
    }

    fn is_eof(&self) -> bool {
        self.position == self.input.len()
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.position).copied()
    }

    fn advance(&mut self, bytes: usize) {
        self.position = self.position.saturating_add(bytes);
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.position += 1;
        }
    }

    fn consume_if(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, byte: u8, detail: &'static str) -> Result<(), BoundedJsonError> {
        if self.consume_if(byte) {
            Ok(())
        } else {
            Err(self.invalid(detail))
        }
    }

    fn consume_literal(&mut self, literal: &[u8]) -> Result<(), BoundedJsonError> {
        let end = self
            .position
            .checked_add(literal.len())
            .ok_or_else(|| self.invalid("literal position overflow"))?;
        if self.input.get(self.position..end) != Some(literal) {
            return Err(self.invalid("invalid JSON literal"));
        }
        self.position = end;
        Ok(())
    }

    fn invalid(&self, detail: &'static str) -> BoundedJsonError {
        BoundedJsonError::Invalid {
            offset: self.position,
            detail,
        }
    }

    fn invalid_at(&self, offset: usize, detail: &'static str) -> BoundedJsonError {
        BoundedJsonError::Invalid { offset, detail }
    }

    fn parse_string(
        &mut self,
        limits: &BoundedJsonLimits,
        ledger: &mut AllocationLedger,
        stage: &'static str,
    ) -> Result<String, BoundedJsonError> {
        self.expect(b'"', "expected JSON string")?;
        let content_start = self.position;
        let (closing_quote, decoded_len) = scan_json_string(self.input, content_start)?;
        if decoded_len > limits.max_string_bytes {
            return Err(json_limit_error(
                "json decoded string bytes",
                decoded_len,
                limits.max_string_bytes,
            ));
        }

        let mut output = String::new();
        reserve_string_exact(ledger, &mut output, decoded_len, stage)?;
        decode_json_string(self.input, content_start, closing_quote, &mut output)?;
        debug_assert_eq!(output.len(), decoded_len);
        self.position = closing_quote + 1;
        Ok(output)
    }

    fn parse_number(
        &mut self,
        limits: &BoundedJsonLimits,
    ) -> Result<serde_json::Number, BoundedJsonError> {
        let start = self.position;
        if self.consume_if(b'-') && self.peek().is_none() {
            return Err(self.invalid("number ends after minus sign"));
        }

        match self.peek() {
            Some(b'0') => self.position += 1,
            Some(b'1'..=b'9') => {
                self.position += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.position += 1;
                }
            }
            _ => return Err(self.invalid("number requires an integer part")),
        }

        if self.consume_if(b'.') {
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.invalid("fraction requires at least one digit"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.position += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.position += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.position += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.invalid("exponent requires at least one digit"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.position += 1;
            }
        }

        let token_len = self.position - start;
        if token_len > limits.max_number_bytes {
            return Err(json_limit_error(
                "json number bytes",
                token_len,
                limits.max_number_bytes,
            ));
        }
        serde_json::from_slice(&self.input[start..self.position])
            .map_err(|_| self.invalid_at(start, "invalid JSON number"))
    }
}

fn scan_json_string(input: &[u8], mut position: usize) -> Result<(usize, usize), BoundedJsonError> {
    let mut decoded_len = 0usize;
    loop {
        let byte = input
            .get(position)
            .copied()
            .ok_or(BoundedJsonError::Invalid {
                offset: position,
                detail: "unterminated JSON string",
            })?;
        match byte {
            b'"' => return Ok((position, decoded_len)),
            b'\\' => {
                let (character, next) = decode_json_escape(input, position)?;
                decoded_len = decoded_len.checked_add(character.len_utf8()).ok_or(
                    BoundedJsonError::Allocation(AllocationError {
                        stage: "json decoded string bytes",
                        requested: u64::MAX,
                        limit: u64::MAX,
                        failure: AllocationFailure::Overflow,
                    }),
                )?;
                position = next;
            }
            0x00..=0x1f => {
                return Err(BoundedJsonError::Invalid {
                    offset: position,
                    detail: "unescaped control byte in JSON string",
                });
            }
            0x20..=0x7f => {
                decoded_len = decoded_len
                    .checked_add(1)
                    .ok_or(BoundedJsonError::Allocation(AllocationError {
                        stage: "json decoded string bytes",
                        requested: u64::MAX,
                        limit: u64::MAX,
                        failure: AllocationFailure::Overflow,
                    }))?;
                position += 1;
            }
            _ => {
                let width = utf8_sequence_width(byte).ok_or(BoundedJsonError::Invalid {
                    offset: position,
                    detail: "invalid UTF-8 leading byte in JSON string",
                })?;
                let end = position
                    .checked_add(width)
                    .ok_or(BoundedJsonError::Invalid {
                        offset: position,
                        detail: "UTF-8 position overflow",
                    })?;
                let bytes = input.get(position..end).ok_or(BoundedJsonError::Invalid {
                    offset: position,
                    detail: "truncated UTF-8 sequence in JSON string",
                })?;
                std::str::from_utf8(bytes).map_err(|_| BoundedJsonError::Invalid {
                    offset: position,
                    detail: "invalid UTF-8 sequence in JSON string",
                })?;
                decoded_len =
                    decoded_len
                        .checked_add(width)
                        .ok_or(BoundedJsonError::Allocation(AllocationError {
                            stage: "json decoded string bytes",
                            requested: u64::MAX,
                            limit: u64::MAX,
                            failure: AllocationFailure::Overflow,
                        }))?;
                position = end;
            }
        }
    }
}

fn decode_json_string(
    input: &[u8],
    mut position: usize,
    closing_quote: usize,
    output: &mut String,
) -> Result<(), BoundedJsonError> {
    while position < closing_quote {
        match input[position] {
            b'\\' => {
                let (character, next) = decode_json_escape(input, position)?;
                output.push(character);
                position = next;
            }
            byte @ 0x20..=0x7f => {
                output.push(char::from(byte));
                position += 1;
            }
            byte => {
                let width = utf8_sequence_width(byte).ok_or(BoundedJsonError::Invalid {
                    offset: position,
                    detail: "invalid UTF-8 leading byte in JSON string",
                })?;
                let end = position + width;
                let value = std::str::from_utf8(&input[position..end]).map_err(|_| {
                    BoundedJsonError::Invalid {
                        offset: position,
                        detail: "invalid UTF-8 sequence in JSON string",
                    }
                })?;
                output.push_str(value);
                position = end;
            }
        }
    }
    Ok(())
}

fn decode_json_escape(input: &[u8], slash: usize) -> Result<(char, usize), BoundedJsonError> {
    let escaped = input
        .get(slash + 1)
        .copied()
        .ok_or(BoundedJsonError::Invalid {
            offset: slash,
            detail: "truncated JSON escape",
        })?;
    let simple = match escaped {
        b'"' => Some('"'),
        b'\\' => Some('\\'),
        b'/' => Some('/'),
        b'b' => Some('\u{0008}'),
        b'f' => Some('\u{000c}'),
        b'n' => Some('\n'),
        b'r' => Some('\r'),
        b't' => Some('\t'),
        b'u' => None,
        _ => {
            return Err(BoundedJsonError::Invalid {
                offset: slash,
                detail: "unknown JSON escape",
            });
        }
    };
    if let Some(character) = simple {
        return Ok((character, slash + 2));
    }

    let (first, next) = parse_hex_quad(input, slash + 2)?;
    if (0xd800..=0xdbff).contains(&first) {
        if input.get(next..next + 2) != Some(b"\\u") {
            return Err(BoundedJsonError::Invalid {
                offset: next,
                detail: "high surrogate lacks a low surrogate",
            });
        }
        let (second, final_position) = parse_hex_quad(input, next + 2)?;
        if !(0xdc00..=0xdfff).contains(&second) {
            return Err(BoundedJsonError::Invalid {
                offset: next,
                detail: "invalid low surrogate",
            });
        }
        let scalar = 0x1_0000 + ((u32::from(first) - 0xd800) << 10) + (u32::from(second) - 0xdc00);
        return char::from_u32(scalar)
            .map(|value| (value, final_position))
            .ok_or(BoundedJsonError::Invalid {
                offset: slash,
                detail: "invalid surrogate scalar",
            });
    }
    if (0xdc00..=0xdfff).contains(&first) {
        return Err(BoundedJsonError::Invalid {
            offset: slash,
            detail: "unpaired low surrogate",
        });
    }
    char::from_u32(u32::from(first))
        .map(|value| (value, next))
        .ok_or(BoundedJsonError::Invalid {
            offset: slash,
            detail: "invalid unicode escape",
        })
}

fn parse_hex_quad(input: &[u8], start: usize) -> Result<(u16, usize), BoundedJsonError> {
    let end = start.checked_add(4).ok_or(BoundedJsonError::Invalid {
        offset: start,
        detail: "unicode escape position overflow",
    })?;
    let digits = input.get(start..end).ok_or(BoundedJsonError::Invalid {
        offset: start,
        detail: "truncated unicode escape",
    })?;
    let mut value = 0u16;
    for (index, digit) in digits.iter().copied().enumerate() {
        let nibble = match digit {
            b'0'..=b'9' => u16::from(digit - b'0'),
            b'a'..=b'f' => u16::from(digit - b'a' + 10),
            b'A'..=b'F' => u16::from(digit - b'A' + 10),
            _ => {
                return Err(BoundedJsonError::Invalid {
                    offset: start + index,
                    detail: "non-hex digit in unicode escape",
                });
            }
        };
        value = (value << 4) | nibble;
    }
    Ok((value, end))
}

fn utf8_sequence_width(first: u8) -> Option<usize> {
    match first {
        0xc2..=0xdf => Some(2),
        0xe0..=0xef => Some(3),
        0xf0..=0xf4 => Some(4),
        _ => None,
    }
}

fn btree_logical_bytes<V>(
    entries: usize,
    ledger: &AllocationLedger,
    stage: &'static str,
) -> Result<usize, AllocationError> {
    let per_node = std::mem::size_of::<(String, V)>()
        .checked_add(3 * std::mem::size_of::<usize>())
        .ok_or(AllocationError {
            stage,
            requested: u64::MAX,
            limit: allocation_u64(ledger.limit()),
            failure: AllocationFailure::Overflow,
        })?;
    entries.checked_mul(per_node).ok_or(AllocationError {
        stage,
        requested: u64::MAX,
        limit: allocation_u64(ledger.limit()),
        failure: AllocationFailure::Overflow,
    })
}

#[derive(Debug)]
pub enum CanonicalJsonError {
    Allocation(AllocationError),
    Serialization(serde_json::Error),
    LengthOverflow,
    OutputTooSmall { required: usize, available: usize },
    LengthMismatch { expected: usize, written: usize },
}

impl fmt::Display for CanonicalJsonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Allocation(error) => error.fmt(formatter),
            Self::Serialization(error) => error.fmt(formatter),
            Self::LengthOverflow => formatter.write_str("canonical JSON length overflow"),
            Self::OutputTooSmall {
                required,
                available,
            } => write!(
                formatter,
                "canonical JSON requires {required} bytes, output has {available}"
            ),
            Self::LengthMismatch { expected, written } => write!(
                formatter,
                "canonical JSON counted {expected} bytes but wrote {written}"
            ),
        }
    }
}

impl std::error::Error for CanonicalJsonError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::Serialization(error) => Some(error),
            Self::LengthOverflow | Self::OutputTooSmall { .. } | Self::LengthMismatch { .. } => {
                None
            }
        }
    }
}

impl From<AllocationError> for CanonicalJsonError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

struct CountingSink {
    length: u64,
    overflowed: bool,
}

impl CountingSink {
    fn new() -> Self {
        Self {
            length: 0,
            overflowed: false,
        }
    }
}

impl Write for CountingSink {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        match self.length.checked_add(allocation_u64(buffer.len())) {
            Some(length) => self.length = length,
            None => {
                self.overflowed = true;
                return Err(io::ErrorKind::FileTooLarge.into());
            }
        }
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct SliceSink<'a> {
    output: &'a mut [u8],
    position: usize,
}

impl Write for SliceSink<'_> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let end = self
            .position
            .checked_add(buffer.len())
            .ok_or(io::ErrorKind::FileTooLarge)?;
        let target = self
            .output
            .get_mut(self.position..end)
            .ok_or(io::ErrorKind::WriteZero)?;
        target.copy_from_slice(buffer);
        self.position = end;
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Counting SHA-256 sink usable by canonical JSON and raw archive writers.
pub struct Sha256Sink {
    hasher: Sha256,
    length: u64,
}

impl Sha256Sink {
    pub fn new() -> Self {
        Self {
            hasher: Sha256::new(),
            length: 0,
        }
    }

    pub fn finish(self) -> (u64, [u8; 32]) {
        let digest = self.hasher.finalize();
        let mut output = [0u8; 32];
        output.copy_from_slice(&digest);
        (self.length, output)
    }
}

impl Default for Sha256Sink {
    fn default() -> Self {
        Self::new()
    }
}

impl Write for Sha256Sink {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.length = self
            .length
            .checked_add(allocation_u64(buffer.len()))
            .ok_or(io::ErrorKind::FileTooLarge)?;
        self.hasher.update(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Count the exact compact serde JSON bytes without allocating an output.
/// Callers must use canonical carriers (struct declaration order and sorted
/// map proxies/BTreeMaps); this helper deliberately does not reorder an
/// arbitrary serializer implementation.
pub fn canonical_json_exact_len<T: Serialize + ?Sized>(
    value: &T,
) -> Result<usize, CanonicalJsonError> {
    let mut sink = CountingSink::new();
    if let Err(error) = serde_json::to_writer(&mut sink, value) {
        return if sink.overflowed {
            Err(CanonicalJsonError::LengthOverflow)
        } else {
            Err(CanonicalJsonError::Serialization(error))
        };
    }
    usize::try_from(sink.length).map_err(|_| CanonicalJsonError::LengthOverflow)
}

/// Count first, then write exact compact JSON into caller-owned storage.
pub fn canonical_json_write_to<T: Serialize + ?Sized>(
    value: &T,
    output: &mut [u8],
) -> Result<usize, CanonicalJsonError> {
    let required = canonical_json_exact_len(value)?;
    if output.len() < required {
        return Err(CanonicalJsonError::OutputTooSmall {
            required,
            available: output.len(),
        });
    }
    let mut sink = SliceSink {
        output,
        position: 0,
    };
    serde_json::to_writer(&mut sink, value).map_err(CanonicalJsonError::Serialization)?;
    if sink.position != required {
        return Err(CanonicalJsonError::LengthMismatch {
            expected: required,
            written: sink.position,
        });
    }
    Ok(required)
}

pub fn canonical_json_to_vec<T: Serialize + ?Sized>(
    value: &T,
    ledger: &mut AllocationLedger,
    stage: &'static str,
) -> Result<Vec<u8>, CanonicalJsonError> {
    let required = canonical_json_exact_len(value)?;
    let mut output = Vec::new();
    reserve_bytes_exact(ledger, &mut output, required, stage)?;
    output.resize(required, 0);
    let written = canonical_json_write_to(value, &mut output)?;
    if written != output.len() {
        return Err(CanonicalJsonError::LengthMismatch {
            expected: output.len(),
            written,
        });
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use sha2::{Digest, Sha256};

    use super::*;

    #[derive(Debug, PartialEq, serde::Deserialize)]
    struct DecodeProbe {
        #[serde(deserialize_with = "super::deserialize_string")]
        owner: String,
        #[serde(deserialize_with = "super::deserialize_vec")]
        cells: Vec<u64>,
        #[serde(deserialize_with = "super::deserialize_vec_string")]
        codecs: Vec<String>,
    }

    #[test]
    fn bounded_owner_decode_reserves_actual_carriers() {
        let decoded: DecodeProbe = serde_json::from_str(
            r#"{"owner":"lab.t3.run.\u0031","cells":[1,2,3],"codecs":["account-v1"]}"#,
        )
        .expect("fallible owner decode");
        assert_eq!(decoded.owner, "lab.t3.run.1");
        assert_eq!(decoded.cells, [1, 2, 3]);

        super::FAIL_NEXT_OWNER_RESERVATION.with(|flag| flag.set(true));
        let error = serde_json::from_str::<DecodeProbe>(
            r#"{"owner":"lab.t3.run.1","cells":[1],"codecs":[]}"#,
        )
        .expect_err("injected actual-carrier reservation failure");
        assert!(error.to_string().contains("resource limit"));
    }

    fn json_limits() -> BoundedJsonLimits {
        BoundedJsonLimits {
            max_input_bytes: 1_024,
            max_depth: 8,
            max_string_bytes: 128,
            max_number_bytes: 32,
            max_container_entries: 16,
            max_total_entries: 32,
            max_total_values: 64,
        }
    }

    #[test]
    fn allocation_ledger_tracks_actual_capacity_and_refuses_over_limit() {
        let mut ledger = AllocationLedger::new(1_024);
        let mut values = Vec::<u64>::new();
        reserve_vec_exact(&mut ledger, &mut values, 4, "test vector").expect("reserve vector");

        let charged = values.capacity() * std::mem::size_of::<u64>();
        assert_eq!(ledger.current(), charged);
        assert_eq!(ledger.peak(), charged);
        ledger.release(charged);
        assert_eq!(ledger.current(), 0);
        assert_eq!(ledger.peak(), charged);

        let mut limited = AllocationLedger::new(3);
        let error = copy_bytes(&mut limited, b"four", "test bytes").expect_err("byte cap");
        assert_eq!(error.failure, AllocationFailure::Limit);
        assert_eq!(error.stage, "test bytes");
        assert_eq!(error.requested, 4);
        assert_eq!(error.limit, 3);

        let mut impossible = Vec::<u8>::new();
        let mut unlimited = AllocationLedger::new(usize::MAX);
        let error = reserve_vec_exact(
            &mut unlimited,
            &mut impossible,
            usize::MAX,
            "impossible vector",
        )
        .expect_err("capacity overflow must be reported");
        assert_eq!(error.failure, AllocationFailure::Reservation);
    }

    #[test]
    fn fixed_node_probe_is_operation_local_and_zero_based() {
        let mut ledger = AllocationLedger::new(1_024);
        let mut probe = FixedNodeProbe::fail_at(FixedNodeSite::BTreeMapMaterialization, 1);
        before_fixed_node(
            &mut ledger,
            &mut probe,
            FixedNodeSite::BTreeMapMaterialization,
            4,
            "test map node",
        )
        .expect("first map node");

        let error = before_fixed_node(
            &mut ledger,
            &mut probe,
            FixedNodeSite::BTreeMapMaterialization,
            4,
            "test map node",
        )
        .expect_err("second map node failpoint");
        assert_eq!(error.failure, AllocationFailure::FixedNodeFailpoint);
        assert_eq!(probe.seen(FixedNodeSite::BTreeMapMaterialization), 2);
        assert_eq!(ledger.current(), 4);

        let mut separate_probe = FixedNodeProbe::disabled();
        before_fixed_node(
            &mut ledger,
            &mut separate_probe,
            FixedNodeSite::JsonObjectMaterialization,
            8,
            "test object wrapper",
        )
        .expect("separate operation has no failpoint");
        assert_eq!(
            separate_probe.seen(FixedNodeSite::JsonObjectMaterialization),
            1
        );
    }

    #[test]
    fn bounded_json_decodes_unicode_and_sorts_object_keys() {
        let mut ledger = AllocationLedger::new(64 * 1_024);
        let value = parse_bounded_json(
            br#"{"z":[true,null,-1.25e2],"a":"x\uD83D\uDE00"}"#,
            json_limits(),
            &mut ledger,
        )
        .expect("bounded JSON");

        let BoundedJsonValue::Object(object) = value else {
            panic!("root is not an object");
        };
        let entries = object.into_entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].0, "a");
        assert_eq!(entries[1].0, "z");
        assert!(matches!(
            &entries[0].1,
            BoundedJsonValue::String(value) if value == "x😀"
        ));
        let BoundedJsonValue::Array(array) = &entries[1].1 else {
            panic!("z is not an array");
        };
        assert!(matches!(&array[0], BoundedJsonValue::Bool(true)));
        assert!(matches!(&array[1], BoundedJsonValue::Null));
        assert!(matches!(
            &array[2],
            BoundedJsonValue::Number(number) if number.as_f64() == Some(-125.0)
        ));
        assert!(ledger.peak() >= ledger.current());
        assert!(ledger.current() > 0);
    }

    #[test]
    fn bounded_json_rejects_duplicate_keys_and_each_structural_cap() {
        let cases = [
            (
                br#"{"a":1,"a":2}"#.as_slice(),
                json_limits(),
                "duplicate object key",
            ),
            (
                br#""four""#.as_slice(),
                BoundedJsonLimits {
                    max_string_bytes: 3,
                    ..json_limits()
                },
                "json decoded string bytes",
            ),
            (
                br#"[1,2]"#.as_slice(),
                BoundedJsonLimits {
                    max_container_entries: 1,
                    ..json_limits()
                },
                "json container entries",
            ),
            (
                br#"[[0]]"#.as_slice(),
                BoundedJsonLimits {
                    max_depth: 1,
                    ..json_limits()
                },
                "json nesting depth",
            ),
            (
                br#"1234"#.as_slice(),
                BoundedJsonLimits {
                    max_number_bytes: 3,
                    ..json_limits()
                },
                "json number bytes",
            ),
        ];

        for (input, limits, expected) in cases {
            let mut ledger = AllocationLedger::new(64 * 1_024);
            let error = parse_bounded_json(input, limits, &mut ledger).expect_err(expected);
            assert!(
                error.to_string().contains(expected),
                "{error} did not contain {expected}"
            );
            assert_eq!(
                ledger.current(),
                0,
                "failed parse releases its ledger charges"
            );
        }

        for input in [br#"[[]]"#.as_slice(), br#"{"a":{}}"#.as_slice()] {
            let mut ledger = AllocationLedger::new(1);
            let error = parse_bounded_json(input, json_limits(), &mut ledger)
                .expect_err("nested empty carrier still consumes task budget");
            assert_eq!(
                error.allocation().map(|failure| failure.failure),
                Some(AllocationFailure::Limit)
            );
            assert_eq!(ledger.current(), 0);
            assert!(ledger.peak() <= ledger.limit());
        }
    }

    #[test]
    fn bounded_json_owned_deserializer_moves_fields_and_probes_maps() {
        let input = br#"{"owner":"lab.t3.run.1","cells":[1,2,3],"codecs":["account-v1"]}"#;
        let mut ledger = AllocationLedger::new(64 * 1_024);
        let proxy = parse_bounded_json(input, json_limits(), &mut ledger).expect("JSON proxy");
        let mut probe = FixedNodeProbe::disabled();
        let decoded: DecodeProbe = proxy
            .deserialize_owned(&mut ledger, &mut probe)
            .expect("owned typed decode");
        assert_eq!(decoded.owner, "lab.t3.run.1");
        assert_eq!(decoded.cells, [1, 2, 3]);
        assert_eq!(decoded.codecs, ["account-v1"]);
        assert_eq!(probe.seen(FixedNodeSite::BTreeMapMaterialization), 1);

        let mut reservation_ledger = AllocationLedger::new(64 * 1_024);
        let reservation_proxy = parse_bounded_json(input, json_limits(), &mut reservation_ledger)
            .expect("reservation JSON proxy");
        fail_next_owner_reservation_for_test();
        let reservation_error = reservation_proxy
            .deserialize_owned::<DecodeProbe>(
                &mut reservation_ledger,
                &mut FixedNodeProbe::disabled(),
            )
            .expect_err("typed final Vec reservation failpoint");
        assert!(matches!(
            reservation_error,
            BoundedJsonDeserializeError::Allocation(AllocationError {
                failure: AllocationFailure::Reservation,
                ..
            })
        ));

        let mut rejected_ledger = AllocationLedger::new(64 * 1_024);
        let rejected_proxy = parse_bounded_json(input, json_limits(), &mut rejected_ledger)
            .expect("second JSON proxy");
        let mut rejected_probe = FixedNodeProbe::fail_at(FixedNodeSite::BTreeMapMaterialization, 0);
        let error = rejected_proxy
            .deserialize_owned::<DecodeProbe>(&mut rejected_ledger, &mut rejected_probe)
            .expect_err("typed map fixed-node failpoint");
        assert!(matches!(
            error,
            BoundedJsonDeserializeError::Allocation(AllocationError {
                failure: AllocationFailure::FixedNodeFailpoint,
                ..
            })
        ));
    }

    #[derive(serde::Serialize)]
    struct CanonicalProbe<'a> {
        format: &'a str,
        members: BTreeMap<&'a str, u8>,
    }

    #[test]
    fn canonical_json_counts_writes_and_sha_sink_match_identical_bytes() {
        let value = CanonicalProbe {
            format: "research",
            members: BTreeMap::from([("b", 2), ("a", 1)]),
        };
        let expected = br#"{"format":"research","members":{"a":1,"b":2}}"#;

        assert_eq!(
            canonical_json_exact_len(&value).expect("count JSON"),
            expected.len()
        );
        let mut output = [0u8; 64];
        let written = canonical_json_write_to(&value, &mut output).expect("write JSON");
        assert_eq!(&output[..written], expected);
        assert!(matches!(
            canonical_json_write_to(&value, &mut output[..expected.len() - 1]),
            Err(CanonicalJsonError::OutputTooSmall { .. })
        ));

        let mut ledger = AllocationLedger::new(1_024);
        let owned =
            canonical_json_to_vec(&value, &mut ledger, "canonical test bytes").expect("owned JSON");
        assert_eq!(owned, expected);
        assert_eq!(ledger.current(), owned.capacity());

        let expected_sha = Sha256::digest(expected);
        let mut sha_bytes = [0u8; 32];
        sha_bytes.copy_from_slice(&expected_sha);

        let mut sha_sink = Sha256Sink::new();
        sha_sink.write_all(expected).expect("raw SHA sink");
        assert_eq!(sha_sink.finish(), (expected.len() as u64, sha_bytes));
    }
}
