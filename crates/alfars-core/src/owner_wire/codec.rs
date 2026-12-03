use serde::Serialize;
use serde::ser::{
    SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};

use super::{DiagError, canonical_owner_wire_len};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OwnerWireAllocation {
    pub payload_bytes: u64,
    pub scratch_bytes: u64,
    pub peak_bytes: u64,
}

enum OwnerNode {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    String(String),
    Array(Vec<OwnerNode>),
    Object(Vec<(String, OwnerNode)>),
}

pub(super) fn allocation_slot_bytes() -> usize {
    std::mem::size_of::<OwnerNode>().max(std::mem::size_of::<serde_json::Value>())
}

#[derive(Debug)]
struct OwnerWireError;

impl std::fmt::Display for OwnerWireError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("bounded canonical owner-wire serialization failed")
    }
}

impl std::error::Error for OwnerWireError {}

impl serde::ser::Error for OwnerWireError {
    fn custom<T: std::fmt::Display>(_message: T) -> Self {
        Self
    }
}

fn reserve_vec<T>(len: usize) -> Result<Vec<T>, OwnerWireError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| OwnerWireError)?;
    Ok(values)
}

fn owned_string(value: &str) -> Result<String, OwnerWireError> {
    let mut output = String::new();
    output
        .try_reserve_exact(value.len())
        .map_err(|_| OwnerWireError)?;
    output.push_str(value);
    Ok(output)
}

enum NodeCompoundKind {
    Sequence(Vec<OwnerNode>),
    Object {
        entries: Vec<(String, OwnerNode)>,
        pending_key: Option<String>,
    },
    TupleVariant {
        variant: String,
        values: Vec<OwnerNode>,
    },
    StructVariant {
        variant: String,
        entries: Vec<(String, OwnerNode)>,
    },
}

struct OwnerNodeCompound {
    kind: NodeCompoundKind,
    expected_len: usize,
}

impl OwnerNodeCompound {
    fn sequence(len: Option<usize>) -> Result<Self, OwnerWireError> {
        let len = len.ok_or(OwnerWireError)?;
        Ok(Self {
            kind: NodeCompoundKind::Sequence(reserve_vec(len)?),
            expected_len: len,
        })
    }

    fn object(len: Option<usize>) -> Result<Self, OwnerWireError> {
        let len = len.ok_or(OwnerWireError)?;
        Ok(Self {
            kind: NodeCompoundKind::Object {
                entries: reserve_vec(len)?,
                pending_key: None,
            },
            expected_len: len,
        })
    }

    fn finish_object(
        mut entries: Vec<(String, OwnerNode)>,
        expected_len: usize,
    ) -> Result<OwnerNode, OwnerWireError> {
        if entries.len() != expected_len {
            return Err(OwnerWireError);
        }
        // Canonical object order does not depend on the relative order of
        // duplicate keys (duplicates reject immediately below), so use the
        // allocation-free unstable sort.  A stable slice sort may allocate an
        // auxiliary merge buffer that is outside the closed encoder profile.
        entries.sort_unstable_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        if entries.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(OwnerWireError);
        }
        Ok(OwnerNode::Object(entries))
    }
}

struct OwnerNodeSerializer;

impl serde::Serializer for OwnerNodeSerializer {
    type Ok = OwnerNode;
    type Error = OwnerWireError;
    type SerializeSeq = OwnerNodeCompound;
    type SerializeTuple = OwnerNodeCompound;
    type SerializeTupleStruct = OwnerNodeCompound;
    type SerializeTupleVariant = OwnerNodeCompound;
    type SerializeMap = OwnerNodeCompound;
    type SerializeStruct = OwnerNodeCompound;
    type SerializeStructVariant = OwnerNodeCompound;

    fn serialize_bool(self, value: bool) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNode::Bool(value))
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
    fn serialize_i64(self, value: i64) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNode::I64(value))
    }
    fn serialize_i128(self, value: i128) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNode::I64(
            i64::try_from(value).map_err(|_| OwnerWireError)?,
        ))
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
    fn serialize_u64(self, value: u64) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNode::U64(value))
    }
    fn serialize_u128(self, value: u128) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNode::U64(
            u64::try_from(value).map_err(|_| OwnerWireError)?,
        ))
    }
    fn serialize_f32(self, value: f32) -> Result<Self::Ok, Self::Error> {
        self.serialize_f64(f64::from(value))
    }
    fn serialize_f64(self, value: f64) -> Result<Self::Ok, Self::Error> {
        if value.is_finite() {
            Ok(OwnerNode::F64(value))
        } else {
            Err(OwnerWireError)
        }
    }
    fn serialize_char(self, value: char) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(value.encode_utf8(&mut [0; 4]))
    }
    fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNode::String(owned_string(value)?))
    }
    fn serialize_bytes(self, value: &[u8]) -> Result<Self::Ok, Self::Error> {
        let mut values = reserve_vec(value.len())?;
        values.extend(value.iter().map(|byte| OwnerNode::U64(u64::from(*byte))));
        Ok(OwnerNode::Array(values))
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNode::Null)
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNode::Null)
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNode::Null)
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(variant)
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
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        let mut entries = reserve_vec(1)?;
        entries.push((owned_string(variant)?, value.serialize(self)?));
        Ok(OwnerNode::Object(entries))
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        OwnerNodeCompound::sequence(len)
    }
    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        OwnerNodeCompound::sequence(Some(len))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        OwnerNodeCompound::sequence(Some(len))
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(OwnerNodeCompound {
            kind: NodeCompoundKind::TupleVariant {
                variant: owned_string(variant)?,
                values: reserve_vec(len)?,
            },
            expected_len: len,
        })
    }
    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        OwnerNodeCompound::object(len)
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        OwnerNodeCompound::object(Some(len))
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(OwnerNodeCompound {
            kind: NodeCompoundKind::StructVariant {
                variant: owned_string(variant)?,
                entries: reserve_vec(len)?,
            },
            expected_len: len,
        })
    }
}

impl SerializeSeq for OwnerNodeCompound {
    type Ok = OwnerNode;
    type Error = OwnerWireError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let NodeCompoundKind::Sequence(values) = &mut self.kind else {
            return Err(OwnerWireError);
        };
        values.push(value.serialize(OwnerNodeSerializer)?);
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        let NodeCompoundKind::Sequence(values) = self.kind else {
            return Err(OwnerWireError);
        };
        if values.len() != self.expected_len {
            return Err(OwnerWireError);
        }
        Ok(OwnerNode::Array(values))
    }
}

impl SerializeTuple for OwnerNodeCompound {
    type Ok = OwnerNode;
    type Error = OwnerWireError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for OwnerNodeCompound {
    type Ok = OwnerNode;
    type Error = OwnerWireError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleVariant for OwnerNodeCompound {
    type Ok = OwnerNode;
    type Error = OwnerWireError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let NodeCompoundKind::TupleVariant { values, .. } = &mut self.kind else {
            return Err(OwnerWireError);
        };
        values.push(value.serialize(OwnerNodeSerializer)?);
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        let NodeCompoundKind::TupleVariant { variant, values } = self.kind else {
            return Err(OwnerWireError);
        };
        if values.len() != self.expected_len {
            return Err(OwnerWireError);
        }
        let mut entries = reserve_vec(1)?;
        entries.push((variant, OwnerNode::Array(values)));
        Ok(OwnerNode::Object(entries))
    }
}

impl SerializeMap for OwnerNodeCompound {
    type Ok = OwnerNode;
    type Error = OwnerWireError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        let NodeCompoundKind::Object { pending_key, .. } = &mut self.kind else {
            return Err(OwnerWireError);
        };
        if pending_key.is_some() {
            return Err(OwnerWireError);
        }
        *pending_key = Some(key.serialize(OwnerMapKeySerializer)?);
        Ok(())
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let NodeCompoundKind::Object {
            entries,
            pending_key,
        } = &mut self.kind
        else {
            return Err(OwnerWireError);
        };
        let key = pending_key.take().ok_or(OwnerWireError)?;
        entries.push((key, value.serialize(OwnerNodeSerializer)?));
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        let NodeCompoundKind::Object {
            entries,
            pending_key,
        } = self.kind
        else {
            return Err(OwnerWireError);
        };
        if pending_key.is_some() {
            return Err(OwnerWireError);
        }
        OwnerNodeCompound::finish_object(entries, self.expected_len)
    }
}

impl SerializeStruct for OwnerNodeCompound {
    type Ok = OwnerNode;
    type Error = OwnerWireError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        let NodeCompoundKind::Object { entries, .. } = &mut self.kind else {
            return Err(OwnerWireError);
        };
        entries.push((owned_string(key)?, value.serialize(OwnerNodeSerializer)?));
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeMap::end(self)
    }
}

impl SerializeStructVariant for OwnerNodeCompound {
    type Ok = OwnerNode;
    type Error = OwnerWireError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        let NodeCompoundKind::StructVariant { entries, .. } = &mut self.kind else {
            return Err(OwnerWireError);
        };
        entries.push((owned_string(key)?, value.serialize(OwnerNodeSerializer)?));
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        let NodeCompoundKind::StructVariant { variant, entries } = self.kind else {
            return Err(OwnerWireError);
        };
        let inner = OwnerNodeCompound::finish_object(entries, self.expected_len)?;
        let mut outer = reserve_vec(1)?;
        outer.push((variant, inner));
        Ok(OwnerNode::Object(outer))
    }
}

struct OwnerMapKeySerializer;

impl serde::Serializer for OwnerMapKeySerializer {
    type Ok = String;
    type Error = OwnerWireError;
    type SerializeSeq = serde::ser::Impossible<String, OwnerWireError>;
    type SerializeTuple = serde::ser::Impossible<String, OwnerWireError>;
    type SerializeTupleStruct = serde::ser::Impossible<String, OwnerWireError>;
    type SerializeTupleVariant = serde::ser::Impossible<String, OwnerWireError>;
    type SerializeMap = serde::ser::Impossible<String, OwnerWireError>;
    type SerializeStruct = serde::ser::Impossible<String, OwnerWireError>;
    type SerializeStructVariant = serde::ser::Impossible<String, OwnerWireError>;
    fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
        owned_string(value)
    }
    fn serialize_char(self, value: char) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(value.encode_utf8(&mut [0; 4]))
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(variant)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_bool(self, _value: bool) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i8(self, _value: i8) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i16(self, _value: i16) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i32(self, _value: i32) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i64(self, _value: i64) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i128(self, _value: i128) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u8(self, _value: u8) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u16(self, _value: u16) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u32(self, _value: u32) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u64(self, _value: u64) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u128(self, _value: u128) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_f32(self, _value: f32) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_f64(self, _value: f64) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_bytes(self, _value: &[u8]) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _value: &T) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(OwnerWireError)
    }
}

#[derive(Clone, Copy)]
struct OwnerNodeProfile {
    heap_bytes: u64,
}

// Profile the same tree as OwnerProfileSerializer without materializing JSON
// values. serde may retain escape scratch; callers precharge the source bytes.
impl<'de> serde::Deserialize<'de> for OwnerNodeProfile {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ProfileVisitor;
        impl<'de> serde::de::Visitor<'de> for ProfileVisitor {
            type Value = OwnerNodeProfile;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an owner JSON value")
            }

            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(OwnerNodeProfile { heap_bytes: 0 })
            }
            fn visit_bool<E: serde::de::Error>(self, _value: bool) -> Result<Self::Value, E> {
                self.visit_unit()
            }
            fn visit_i64<E: serde::de::Error>(self, _value: i64) -> Result<Self::Value, E> {
                self.visit_unit()
            }
            fn visit_u64<E: serde::de::Error>(self, _value: u64) -> Result<Self::Value, E> {
                self.visit_unit()
            }
            fn visit_f64<E: serde::de::Error>(self, _value: f64) -> Result<Self::Value, E> {
                self.visit_unit()
            }
            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(OwnerNodeProfile {
                    heap_bytes: u64::try_from(value.len()).map_err(E::custom)?,
                })
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut sequence: A,
            ) -> Result<Self::Value, A::Error> {
                use serde::de::Error;
                let mut count = 0_usize;
                let mut heap = 0_u64;
                while let Some(child) = sequence.next_element::<OwnerNodeProfile>()? {
                    count = count
                        .checked_add(1)
                        .ok_or_else(|| A::Error::custom(OwnerWireError))?;
                    heap = checked_heap_add(heap, child.heap_bytes).map_err(A::Error::custom)?;
                }
                sequence_profile(count, heap).map_err(A::Error::custom)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut object: A,
            ) -> Result<Self::Value, A::Error> {
                use serde::de::Error;
                let mut count = 0_usize;
                let mut heap = 0_u64;
                while let Some((key, value)) =
                    object.next_entry::<OwnerNodeProfile, OwnerNodeProfile>()?
                {
                    count = count
                        .checked_add(1)
                        .ok_or_else(|| A::Error::custom(OwnerWireError))?;
                    heap = checked_heap_add(heap, key.heap_bytes)
                        .and_then(|heap| checked_heap_add(heap, value.heap_bytes))
                        .map_err(A::Error::custom)?;
                }
                object_profile(count, heap).map_err(A::Error::custom)
            }
        }
        deserializer.deserialize_any(ProfileVisitor)
    }
}

pub(super) fn json_heap_profile(bytes: &[u8]) -> Result<u64, DiagError> {
    // Keep serde's default recursion limit, matching the canonical codec's
    // bounded nesting. No Vec, map, String owner or output tree is constructed.
    let profile: OwnerNodeProfile = serde_json::from_slice(bytes).map_err(|error| {
        if error.is_data() {
            DiagError::ResourceLimit
        } else {
            DiagError::InvalidInput
        }
    })?;
    Ok(profile.heap_bytes)
}

struct OwnerProfileSerializer;

enum ProfileCompoundKind {
    Sequence,
    Object { pending_key_bytes: Option<u64> },
    TupleVariant { variant_bytes: u64 },
    StructVariant { variant_bytes: u64 },
}

struct OwnerProfileCompound {
    kind: ProfileCompoundKind,
    expected_len: usize,
    count: usize,
    heap_bytes: u64,
}

fn u64_size<T>() -> Result<u64, OwnerWireError> {
    u64::try_from(std::mem::size_of::<T>()).map_err(|_| OwnerWireError)
}

fn checked_heap_add(left: u64, right: u64) -> Result<u64, OwnerWireError> {
    left.checked_add(right).ok_or(OwnerWireError)
}

fn checked_heap_mul(left: usize, right: u64) -> Result<u64, OwnerWireError> {
    u64::try_from(left)
        .map_err(|_| OwnerWireError)?
        .checked_mul(right)
        .ok_or(OwnerWireError)
}

fn sequence_profile(len: usize, children: u64) -> Result<OwnerNodeProfile, OwnerWireError> {
    Ok(OwnerNodeProfile {
        heap_bytes: checked_heap_add(checked_heap_mul(len, u64_size::<OwnerNode>()?)?, children)?,
    })
}

fn object_profile(len: usize, key_and_child_heap: u64) -> Result<OwnerNodeProfile, OwnerWireError> {
    Ok(OwnerNodeProfile {
        heap_bytes: checked_heap_add(
            checked_heap_mul(len, u64_size::<(String, OwnerNode)>()?)?,
            key_and_child_heap,
        )?,
    })
}

impl serde::Serializer for OwnerProfileSerializer {
    type Ok = OwnerNodeProfile;
    type Error = OwnerWireError;
    type SerializeSeq = OwnerProfileCompound;
    type SerializeTuple = OwnerProfileCompound;
    type SerializeTupleStruct = OwnerProfileCompound;
    type SerializeTupleVariant = OwnerProfileCompound;
    type SerializeMap = OwnerProfileCompound;
    type SerializeStruct = OwnerProfileCompound;
    type SerializeStructVariant = OwnerProfileCompound;
    fn serialize_bool(self, _value: bool) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_i8(self, _value: i8) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_i16(self, _value: i16) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_i32(self, _value: i32) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_i64(self, _value: i64) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_i128(self, value: i128) -> Result<Self::Ok, Self::Error> {
        i64::try_from(value).map_err(|_| OwnerWireError)?;
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_u8(self, _value: u8) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_u16(self, _value: u16) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_u32(self, _value: u32) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_u64(self, _value: u64) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_u128(self, value: u128) -> Result<Self::Ok, Self::Error> {
        u64::try_from(value).map_err(|_| OwnerWireError)?;
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_f32(self, value: f32) -> Result<Self::Ok, Self::Error> {
        self.serialize_f64(f64::from(value))
    }
    fn serialize_f64(self, value: f64) -> Result<Self::Ok, Self::Error> {
        if value.is_finite() {
            Ok(OwnerNodeProfile { heap_bytes: 0 })
        } else {
            Err(OwnerWireError)
        }
    }
    fn serialize_char(self, value: char) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(value.encode_utf8(&mut [0; 4]))
    }
    fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile {
            heap_bytes: u64::try_from(value.len()).map_err(|_| OwnerWireError)?,
        })
    }
    fn serialize_bytes(self, value: &[u8]) -> Result<Self::Ok, Self::Error> {
        sequence_profile(value.len(), 0)
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(OwnerNodeProfile { heap_bytes: 0 })
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(variant)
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
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        object_profile(
            1,
            checked_heap_add(
                u64::try_from(variant.len()).map_err(|_| OwnerWireError)?,
                value.serialize(self)?.heap_bytes,
            )?,
        )
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(OwnerProfileCompound {
            kind: ProfileCompoundKind::Sequence,
            expected_len: len.ok_or(OwnerWireError)?,
            count: 0,
            heap_bytes: 0,
        })
    }
    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(OwnerProfileCompound {
            kind: ProfileCompoundKind::TupleVariant {
                variant_bytes: u64::try_from(variant.len()).map_err(|_| OwnerWireError)?,
            },
            expected_len: len,
            count: 0,
            heap_bytes: 0,
        })
    }
    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(OwnerProfileCompound {
            kind: ProfileCompoundKind::Object {
                pending_key_bytes: None,
            },
            expected_len: len.ok_or(OwnerWireError)?,
            count: 0,
            heap_bytes: 0,
        })
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.serialize_map(Some(len))
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(OwnerProfileCompound {
            kind: ProfileCompoundKind::StructVariant {
                variant_bytes: u64::try_from(variant.len()).map_err(|_| OwnerWireError)?,
            },
            expected_len: len,
            count: 0,
            heap_bytes: 0,
        })
    }
}

impl OwnerProfileCompound {
    fn add_child<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), OwnerWireError> {
        self.heap_bytes = checked_heap_add(
            self.heap_bytes,
            value.serialize(OwnerProfileSerializer)?.heap_bytes,
        )?;
        self.count = self.count.checked_add(1).ok_or(OwnerWireError)?;
        Ok(())
    }
}

impl SerializeSeq for OwnerProfileCompound {
    type Ok = OwnerNodeProfile;
    type Error = OwnerWireError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.add_child(value)
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        if self.count != self.expected_len {
            return Err(OwnerWireError);
        }
        sequence_profile(self.count, self.heap_bytes)
    }
}
impl SerializeTuple for OwnerProfileCompound {
    type Ok = OwnerNodeProfile;
    type Error = OwnerWireError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.add_child(value)
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}
impl SerializeTupleStruct for OwnerProfileCompound {
    type Ok = OwnerNodeProfile;
    type Error = OwnerWireError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.add_child(value)
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}
impl SerializeTupleVariant for OwnerProfileCompound {
    type Ok = OwnerNodeProfile;
    type Error = OwnerWireError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.add_child(value)
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        let ProfileCompoundKind::TupleVariant { variant_bytes } = self.kind else {
            return Err(OwnerWireError);
        };
        if self.count != self.expected_len {
            return Err(OwnerWireError);
        }
        let inner = sequence_profile(self.count, self.heap_bytes)?;
        object_profile(1, checked_heap_add(variant_bytes, inner.heap_bytes)?)
    }
}
impl SerializeMap for OwnerProfileCompound {
    type Ok = OwnerNodeProfile;
    type Error = OwnerWireError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        let ProfileCompoundKind::Object { pending_key_bytes } = &mut self.kind else {
            return Err(OwnerWireError);
        };
        if pending_key_bytes.is_some() {
            return Err(OwnerWireError);
        }
        *pending_key_bytes = Some(key.serialize(OwnerMapKeyProfileSerializer)?);
        Ok(())
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let ProfileCompoundKind::Object { pending_key_bytes } = &mut self.kind else {
            return Err(OwnerWireError);
        };
        let key = pending_key_bytes.take().ok_or(OwnerWireError)?;
        self.heap_bytes = checked_heap_add(
            self.heap_bytes,
            checked_heap_add(key, value.serialize(OwnerProfileSerializer)?.heap_bytes)?,
        )?;
        self.count = self.count.checked_add(1).ok_or(OwnerWireError)?;
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        let ProfileCompoundKind::Object { pending_key_bytes } = self.kind else {
            return Err(OwnerWireError);
        };
        if pending_key_bytes.is_some() || self.count != self.expected_len {
            return Err(OwnerWireError);
        }
        object_profile(self.count, self.heap_bytes)
    }
}
impl SerializeStruct for OwnerProfileCompound {
    type Ok = OwnerNodeProfile;
    type Error = OwnerWireError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.heap_bytes = checked_heap_add(
            self.heap_bytes,
            checked_heap_add(
                u64::try_from(key.len()).map_err(|_| OwnerWireError)?,
                value.serialize(OwnerProfileSerializer)?.heap_bytes,
            )?,
        )?;
        self.count = self.count.checked_add(1).ok_or(OwnerWireError)?;
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        if self.count != self.expected_len {
            return Err(OwnerWireError);
        }
        object_profile(self.count, self.heap_bytes)
    }
}
impl SerializeStructVariant for OwnerProfileCompound {
    type Ok = OwnerNodeProfile;
    type Error = OwnerWireError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.heap_bytes = checked_heap_add(
            self.heap_bytes,
            checked_heap_add(
                u64::try_from(key.len()).map_err(|_| OwnerWireError)?,
                value.serialize(OwnerProfileSerializer)?.heap_bytes,
            )?,
        )?;
        self.count = self.count.checked_add(1).ok_or(OwnerWireError)?;
        Ok(())
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        let ProfileCompoundKind::StructVariant { variant_bytes } = self.kind else {
            return Err(OwnerWireError);
        };
        if self.count != self.expected_len {
            return Err(OwnerWireError);
        }
        let inner = object_profile(self.count, self.heap_bytes)?;
        object_profile(1, checked_heap_add(variant_bytes, inner.heap_bytes)?)
    }
}

struct OwnerMapKeyProfileSerializer;
impl serde::Serializer for OwnerMapKeyProfileSerializer {
    type Ok = u64;
    type Error = OwnerWireError;
    type SerializeSeq = serde::ser::Impossible<u64, OwnerWireError>;
    type SerializeTuple = serde::ser::Impossible<u64, OwnerWireError>;
    type SerializeTupleStruct = serde::ser::Impossible<u64, OwnerWireError>;
    type SerializeTupleVariant = serde::ser::Impossible<u64, OwnerWireError>;
    type SerializeMap = serde::ser::Impossible<u64, OwnerWireError>;
    type SerializeStruct = serde::ser::Impossible<u64, OwnerWireError>;
    type SerializeStructVariant = serde::ser::Impossible<u64, OwnerWireError>;
    fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
        u64::try_from(value.len()).map_err(|_| OwnerWireError)
    }
    fn serialize_char(self, value: char) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(value.encode_utf8(&mut [0; 4]))
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(variant)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_bool(self, _value: bool) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i8(self, _value: i8) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i16(self, _value: i16) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i32(self, _value: i32) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i64(self, _value: i64) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_i128(self, _value: i128) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u8(self, _value: u8) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u16(self, _value: u16) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u32(self, _value: u32) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u64(self, _value: u64) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_u128(self, _value: u128) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_f32(self, _value: f32) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_f64(self, _value: f64) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_bytes(self, _value: &[u8]) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _value: &T) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(OwnerWireError)
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(OwnerWireError)
    }
}

pub(super) fn allocation<T: Serialize + ?Sized>(
    value: &T,
) -> Result<OwnerWireAllocation, DiagError> {
    let payload_bytes = canonical_owner_wire_len(value)?;
    let scratch_bytes = value
        .serialize(OwnerProfileSerializer)
        .map_err(|_| DiagError::InvalidInput)?
        .heap_bytes;
    let peak_bytes = scratch_bytes
        .checked_add(payload_bytes)
        .ok_or(DiagError::ResourceLimit)?;
    Ok(OwnerWireAllocation {
        payload_bytes,
        scratch_bytes,
        peak_bytes,
    })
}

pub(super) fn scratch_upper_bound(payload_bytes: u64) -> Result<u64, DiagError> {
    let per_payload_byte = std::mem::size_of::<OwnerNode>()
        .max(std::mem::size_of::<(String, OwnerNode)>())
        .checked_add(2)
        .ok_or(DiagError::ResourceLimit)?;
    payload_bytes
        .checked_mul(u64::try_from(per_payload_byte).map_err(|_| DiagError::ResourceLimit)?)
        .ok_or(DiagError::ResourceLimit)
}

pub(super) fn encode<T: Serialize + ?Sized>(
    value: &T,
    max_peak_bytes: u64,
) -> Result<Vec<u8>, DiagError> {
    let allocation = allocation(value)?;
    if allocation.peak_bytes > max_peak_bytes {
        return Err(DiagError::ResourceLimit);
    }
    let node = value
        .serialize(OwnerNodeSerializer)
        .map_err(|_| DiagError::ResourceLimit)?;
    let payload_len =
        usize::try_from(allocation.payload_bytes).map_err(|_| DiagError::ResourceLimit)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(payload_len)
        .map_err(|_| DiagError::ResourceLimit)?;
    encode_node(&node, &mut output, 0)?;
    if output.len() != payload_len {
        return Err(DiagError::InvalidInput);
    }
    Ok(output)
}

fn encode_node(node: &OwnerNode, output: &mut Vec<u8>, depth: usize) -> Result<(), DiagError> {
    if depth > 128 {
        return Err(DiagError::InvalidInput);
    }
    match node {
        OwnerNode::Null => output.push(0),
        OwnerNode::Bool(false) => output.push(1),
        OwnerNode::Bool(true) => output.push(2),
        OwnerNode::I64(value) => {
            output.push(3);
            output.extend_from_slice(&value.to_be_bytes());
        }
        OwnerNode::U64(value) => {
            output.push(4);
            output.extend_from_slice(&value.to_be_bytes());
        }
        OwnerNode::F64(value) => {
            if !value.is_finite() {
                return Err(DiagError::InvalidInput);
            }
            output.push(5);
            output.extend_from_slice(&value.to_bits().to_be_bytes());
        }
        OwnerNode::String(value) => {
            output.push(6);
            write_len(value.len(), output)?;
            output.extend_from_slice(value.as_bytes());
        }
        OwnerNode::Array(values) => {
            output.push(7);
            write_len(values.len(), output)?;
            for value in values {
                encode_node(value, output, depth + 1)?;
            }
        }
        OwnerNode::Object(entries) => {
            output.push(8);
            write_len(entries.len(), output)?;
            for (key, value) in entries {
                write_len(key.len(), output)?;
                output.extend_from_slice(key.as_bytes());
                encode_node(value, output, depth + 1)?;
            }
        }
    }
    Ok(())
}

fn write_len(value: usize, output: &mut Vec<u8>) -> Result<(), DiagError> {
    output.extend_from_slice(
        &u64::try_from(value)
            .map_err(|_| DiagError::ResourceLimit)?
            .to_be_bytes(),
    );
    Ok(())
}
