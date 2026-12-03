//! Closed, deterministic canonical owner-wire binary encoder/decoder.

mod codec;

#[derive(Debug, Clone, PartialEq)]
pub enum DiagError {
    CutoffViolation,
    UnknownSubject,
    OosReuse,
    InvalidInput,
    ResourceLimit,
    Internal,
}

/// Closed, deterministic binary projection for durable Diag owner payloads.
///
/// The format is deliberately not serde JSON: it writes a typed value tree
/// with fixed tags, big-endian lengths/numerics, byte-sorted object keys, and
/// an exact re-encode check on decode. The persisted artifact semantic version
/// owns compatibility; callers must still run the concrete owner's validator.
pub fn canonical_owner_wire<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, DiagError> {
    codec::encode(value, u64::MAX)
}

pub fn canonical_owner_wire_bounded<T: serde::Serialize + ?Sized>(
    value: &T,
    max_peak_bytes: u64,
) -> Result<Vec<u8>, DiagError> {
    codec::encode(value, max_peak_bytes)
}

pub fn canonical_owner_wire_allocation<T: serde::Serialize + ?Sized>(
    value: &T,
) -> Result<(u64, u64, u64), DiagError> {
    let allocation = codec::allocation(value)?;
    Ok((
        allocation.payload_bytes,
        allocation.scratch_bytes,
        allocation.peak_bytes,
    ))
}

pub fn canonical_owner_wire_scratch_upper_bound(payload_bytes: u64) -> Result<u64, DiagError> {
    codec::scratch_upper_bound(payload_bytes)
}

pub fn json_owner_wire_heap_profile(bytes: &[u8]) -> Result<u64, DiagError> {
    codec::json_heap_profile(bytes)
}

/// Computes the exact byte length of `canonical_owner_wire` without building
/// either its intermediate value tree or output buffer. Object-key order does
/// not affect length, so this pass is safe to use as a pre-allocation gate.
pub fn canonical_owner_wire_len<T: serde::Serialize + ?Sized>(value: &T) -> Result<u64, DiagError> {
    let len = value
        .serialize(OwnerWireLenSerializer)
        .map_err(|_| DiagError::InvalidInput)?;
    u64::try_from(len).map_err(|_| DiagError::ResourceLimit)
}

#[derive(Debug)]
struct OwnerWireLenError;

impl std::fmt::Display for OwnerWireLenError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("owner wire length overflow or unsupported map key")
    }
}

impl std::error::Error for OwnerWireLenError {}

impl serde::ser::Error for OwnerWireLenError {
    fn custom<T: std::fmt::Display>(_message: T) -> Self {
        Self
    }
}

fn owner_len_add(left: usize, right: usize) -> Result<usize, OwnerWireLenError> {
    left.checked_add(right).ok_or(OwnerWireLenError)
}

fn owner_string_len(value: &str) -> Result<usize, OwnerWireLenError> {
    owner_len_add(9, value.len())
}

struct OwnerWireLenSerializer;

struct OwnerWireLenCompound {
    total: usize,
    field_keys: bool,
}

impl OwnerWireLenCompound {
    fn add_value<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), OwnerWireLenError> {
        self.total = owner_len_add(self.total, value.serialize(OwnerWireLenSerializer)?)?;
        Ok(())
    }

    fn add_field<T: ?Sized + serde::Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), OwnerWireLenError> {
        if !self.field_keys {
            return Err(OwnerWireLenError);
        }
        self.total = owner_len_add(self.total, owner_len_add(8, key.len())?)?;
        self.add_value(value)
    }
}

impl serde::Serializer for OwnerWireLenSerializer {
    type Ok = usize;
    type Error = OwnerWireLenError;
    type SerializeSeq = OwnerWireLenCompound;
    type SerializeTuple = OwnerWireLenCompound;
    type SerializeTupleStruct = OwnerWireLenCompound;
    type SerializeTupleVariant = OwnerWireLenCompound;
    type SerializeMap = OwnerWireLenCompound;
    type SerializeStruct = OwnerWireLenCompound;
    type SerializeStructVariant = OwnerWireLenCompound;

    fn serialize_bool(self, _value: bool) -> Result<Self::Ok, Self::Error> {
        Ok(1)
    }

    fn serialize_i8(self, value: i8) -> Result<Self::Ok, Self::Error> {
        self.serialize_i64(i64::from(value))
    }

    fn serialize_i16(self, value: i16) -> Result<Self::Ok, Self::Error> {
        self.serialize_i64(i64::from(value))
    }

    fn serialize_i32(self, value: i32) -> Result<Self::Ok, Self::Error> {
        self.serialize_i64(i64::from(value))
    }

    fn serialize_i64(self, _value: i64) -> Result<Self::Ok, Self::Error> {
        Ok(9)
    }

    fn serialize_i128(self, value: i128) -> Result<Self::Ok, Self::Error> {
        i64::try_from(value).map_err(|_| OwnerWireLenError)?;
        Ok(9)
    }

    fn serialize_u8(self, value: u8) -> Result<Self::Ok, Self::Error> {
        self.serialize_u64(u64::from(value))
    }

    fn serialize_u16(self, value: u16) -> Result<Self::Ok, Self::Error> {
        self.serialize_u64(u64::from(value))
    }

    fn serialize_u32(self, value: u32) -> Result<Self::Ok, Self::Error> {
        self.serialize_u64(u64::from(value))
    }

    fn serialize_u64(self, _value: u64) -> Result<Self::Ok, Self::Error> {
        Ok(9)
    }

    fn serialize_u128(self, value: u128) -> Result<Self::Ok, Self::Error> {
        u64::try_from(value).map_err(|_| OwnerWireLenError)?;
        Ok(9)
    }

    fn serialize_f32(self, value: f32) -> Result<Self::Ok, Self::Error> {
        self.serialize_f64(f64::from(value))
    }

    fn serialize_f64(self, value: f64) -> Result<Self::Ok, Self::Error> {
        if value.is_finite() {
            Ok(9)
        } else {
            Err(OwnerWireLenError)
        }
    }

    fn serialize_char(self, value: char) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(value.encode_utf8(&mut [0; 4]))
    }

    fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
        owner_string_len(value)
    }

    fn serialize_bytes(self, value: &[u8]) -> Result<Self::Ok, Self::Error> {
        owner_len_add(9, value.len().checked_mul(9).ok_or(OwnerWireLenError)?)
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(1)
    }

    fn serialize_some<T: ?Sized + serde::Serialize>(
        self,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(1)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(1)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        owner_string_len(variant)
    }

    fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        owner_len_add(
            owner_len_add(9, owner_len_add(8, variant.len())?)?,
            value.serialize(self)?,
        )
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(OwnerWireLenCompound {
            total: 9,
            field_keys: false,
        })
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(None)
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(None)
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(OwnerWireLenCompound {
            total: owner_len_add(owner_len_add(9, owner_len_add(8, variant.len())?)?, 9)?,
            field_keys: false,
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(OwnerWireLenCompound {
            total: 9,
            field_keys: true,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.serialize_map(None)
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(OwnerWireLenCompound {
            total: owner_len_add(owner_len_add(9, owner_len_add(8, variant.len())?)?, 9)?,
            field_keys: true,
        })
    }
}

impl serde::ser::SerializeSeq for OwnerWireLenCompound {
    type Ok = usize;
    type Error = OwnerWireLenError;

    fn serialize_element<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.add_value(value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.total)
    }
}

impl serde::ser::SerializeTuple for OwnerWireLenCompound {
    type Ok = usize;
    type Error = OwnerWireLenError;

    fn serialize_element<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.add_value(value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.total)
    }
}

impl serde::ser::SerializeTupleStruct for OwnerWireLenCompound {
    type Ok = usize;
    type Error = OwnerWireLenError;

    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.add_value(value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.total)
    }
}

impl serde::ser::SerializeTupleVariant for OwnerWireLenCompound {
    type Ok = usize;
    type Error = OwnerWireLenError;

    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.add_value(value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.total)
    }
}

struct OwnerMapKeyLenSerializer;

impl serde::Serializer for OwnerMapKeyLenSerializer {
    type Ok = usize;
    type Error = OwnerWireLenError;
    type SerializeSeq = serde::ser::Impossible<usize, OwnerWireLenError>;
    type SerializeTuple = serde::ser::Impossible<usize, OwnerWireLenError>;
    type SerializeTupleStruct = serde::ser::Impossible<usize, OwnerWireLenError>;
    type SerializeTupleVariant = serde::ser::Impossible<usize, OwnerWireLenError>;
    type SerializeMap = serde::ser::Impossible<usize, OwnerWireLenError>;
    type SerializeStruct = serde::ser::Impossible<usize, OwnerWireLenError>;
    type SerializeStructVariant = serde::ser::Impossible<usize, OwnerWireLenError>;

    fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
        owner_len_add(8, value.len())
    }

    fn serialize_char(self, value: char) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(value.encode_utf8(&mut [0; 4]))
    }

    fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_bool(self, _value: bool) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_i8(self, _value: i8) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_i16(self, _value: i16) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_i32(self, _value: i32) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_i64(self, _value: i64) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_i128(self, _value: i128) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_u8(self, _value: u8) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_u16(self, _value: u16) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_u32(self, _value: u32) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_u64(self, _value: u64) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_u128(self, _value: u128) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_f32(self, _value: f32) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_f64(self, _value: f64) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_bytes(self, _value: &[u8]) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_some<T: ?Sized + serde::Serialize>(
        self,
        _value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(variant)
    }
    fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(OwnerWireLenError)
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(OwnerWireLenError)
    }
}

impl serde::ser::SerializeMap for OwnerWireLenCompound {
    type Ok = usize;
    type Error = OwnerWireLenError;

    fn serialize_key<T: ?Sized + serde::Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        self.total = owner_len_add(self.total, key.serialize(OwnerMapKeyLenSerializer)?)?;
        Ok(())
    }

    fn serialize_value<T: ?Sized + serde::Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.add_value(value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.total)
    }
}

impl serde::ser::SerializeStruct for OwnerWireLenCompound {
    type Ok = usize;
    type Error = OwnerWireLenError;

    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.add_field(key, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.total)
    }
}

impl serde::ser::SerializeStructVariant for OwnerWireLenCompound {
    type Ok = usize;
    type Error = OwnerWireLenError;

    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.add_field(key, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.total)
    }
}

pub fn decode_canonical_owner_wire<T: serde::de::DeserializeOwned + serde::Serialize>(
    bytes: &[u8],
) -> Result<T, DiagError> {
    let mut cursor = OwnerWireCursor { bytes, offset: 0 };
    let value = cursor.value(0)?;
    if cursor.offset != bytes.len() {
        return Err(DiagError::InvalidInput);
    }
    let decoded = serde_json::from_value(value).map_err(|_| DiagError::InvalidInput)?;
    if canonical_owner_wire(&decoded)? != bytes {
        return Err(DiagError::InvalidInput);
    }
    Ok(decoded)
}

struct OwnerWireCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

/// Allocation-free scan before a warehouse loader decodes a binding. Arrays
/// charge full node slots, including nulls. Object keys use the existing
/// conservative codec bound; their child arrays are counted independently.
pub fn canonical_owner_wire_decode_allocation(bytes: &[u8]) -> Result<u64, DiagError> {
    let mut cursor = OwnerWireCursor { bytes, offset: 0 };
    let heap = cursor.allocation_profile(0)?;
    if cursor.offset != bytes.len() {
        return Err(DiagError::InvalidInput);
    }
    // A typed binding, the transient decoder/encoder tree and validation
    // copies can overlap. Scalar typed vector slots fit within a node slot.
    heap.checked_mul(4)
        .and_then(|n| n.checked_add(bytes.len() as u64))
        .ok_or(DiagError::ResourceLimit)
}

impl OwnerWireCursor<'_> {
    fn allocation_profile(&mut self, depth: usize) -> Result<u64, DiagError> {
        if depth > 128 {
            return Err(DiagError::InvalidInput);
        }
        let add = |a: u64, b: u64| a.checked_add(b).ok_or(DiagError::ResourceLimit);
        match self.take(1)?[0] {
            0..=2 => Ok(0),
            3..=5 => {
                self.take(8)?;
                Ok(0)
            }
            6 => {
                let len = self.len()?;
                std::str::from_utf8(self.take(len)?).map_err(|_| DiagError::InvalidInput)?;
                Ok(len as u64)
            }
            7 => {
                let len = self.len()?;
                if len > self.bytes.len() - self.offset {
                    return Err(DiagError::InvalidInput);
                }
                let mut heap = (len as u64)
                    .checked_mul(codec::allocation_slot_bytes() as u64)
                    .ok_or(DiagError::ResourceLimit)?;
                for _ in 0..len {
                    heap = add(heap, self.allocation_profile(depth + 1)?)?;
                }
                Ok(heap)
            }
            8 => {
                let len = self.len()?;
                if len > (self.bytes.len() - self.offset) / 9 {
                    return Err(DiagError::InvalidInput);
                }
                let mut heap = 0;
                let mut previous: Option<(usize, usize)> = None;
                for _ in 0..len {
                    let key_len = self.len()?;
                    let start = self.offset;
                    std::str::from_utf8(self.take(key_len)?)
                        .map_err(|_| DiagError::InvalidInput)?;
                    if previous
                        .is_some_and(|(a, b)| self.bytes[a..b] >= self.bytes[start..self.offset])
                    {
                        return Err(DiagError::InvalidInput);
                    }
                    previous = Some((start, self.offset));
                    heap = add(
                        heap,
                        canonical_owner_wire_scratch_upper_bound(add(key_len as u64, 9)?)?,
                    )?;
                    heap = add(heap, self.allocation_profile(depth + 1)?)?;
                }
                Ok(heap)
            }
            _ => Err(DiagError::InvalidInput),
        }
    }
    fn take(&mut self, len: usize) -> Result<&[u8], DiagError> {
        let end = self
            .offset
            .checked_add(len)
            .filter(|end| *end <= self.bytes.len())
            .ok_or(DiagError::InvalidInput)?;
        let value = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(value)
    }

    fn u64(&mut self) -> Result<u64, DiagError> {
        Ok(u64::from_be_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| DiagError::InvalidInput)?,
        ))
    }

    fn len(&mut self) -> Result<usize, DiagError> {
        usize::try_from(self.u64()?).map_err(|_| DiagError::ResourceLimit)
    }

    fn string(&mut self) -> Result<String, DiagError> {
        let len = self.len()?;
        String::from_utf8(self.take(len)?.to_vec()).map_err(|_| DiagError::InvalidInput)
    }

    fn value(&mut self, depth: usize) -> Result<serde_json::Value, DiagError> {
        if depth > 128 {
            return Err(DiagError::InvalidInput);
        }
        let tag = *self.take(1)?.first().ok_or(DiagError::InvalidInput)?;
        match tag {
            0 => Ok(serde_json::Value::Null),
            1 => Ok(serde_json::Value::Bool(false)),
            2 => Ok(serde_json::Value::Bool(true)),
            3 => {
                let value = i64::from_be_bytes(
                    self.take(8)?
                        .try_into()
                        .map_err(|_| DiagError::InvalidInput)?,
                );
                Ok(serde_json::Value::Number(value.into()))
            }
            4 => Ok(serde_json::Value::Number(self.u64()?.into())),
            5 => {
                let bits = self.u64()?;
                let value = f64::from_bits(bits);
                let number = serde_json::Number::from_f64(value).ok_or(DiagError::InvalidInput)?;
                Ok(serde_json::Value::Number(number))
            }
            6 => Ok(serde_json::Value::String(self.string()?)),
            7 => {
                let len = self.len()?;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(len)
                    .map_err(|_| DiagError::ResourceLimit)?;
                for _ in 0..len {
                    values.push(self.value(depth + 1)?);
                }
                Ok(serde_json::Value::Array(values))
            }
            8 => {
                let len = self.len()?;
                let mut values = serde_json::Map::new();
                let mut previous: Option<String> = None;
                for _ in 0..len {
                    let key = self.string()?;
                    if previous
                        .as_ref()
                        .is_some_and(|prior| prior.as_bytes() >= key.as_bytes())
                    {
                        return Err(DiagError::InvalidInput);
                    }
                    let value = self.value(depth + 1)?;
                    previous = Some(key.clone());
                    if values.insert(key, value).is_some() {
                        return Err(DiagError::InvalidInput);
                    }
                }
                Ok(serde_json::Value::Object(values))
            }
            _ => Err(DiagError::InvalidInput),
        }
    }
}
