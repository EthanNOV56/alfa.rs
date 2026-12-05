//! Canonical binary wire exact length counting and serialization.

use std::fmt;
use std::marker::PhantomData;

use serde::Serialize;
use serde::ser::{
    Impossible, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
};

use super::{
    MAX_WIRE_DEPTH, TAG_ARRAY, TAG_F64, TAG_FALSE, TAG_I64, TAG_NULL, TAG_OBJECT, TAG_STRING,
    TAG_TRUE, TAG_U64, WireError,
};

/// Computes the exact byte length of [`canonical_wire`] without building either
/// the intermediate value tree or output buffer.
pub fn canonical_wire_len<T: Serialize + ?Sized>(value: &T) -> Result<usize, WireError> {
    value
        .serialize(WireSerializer::<WireLen>(PhantomData))
        .map(|len| len.0)
        .map_err(|err| err.0)
}

/// Encodes `value` into closed canonical binary wire bytes.
pub fn canonical_wire<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, WireError> {
    canonical_wire_bounded(value, usize::MAX)
}

/// Encodes `value` into closed canonical binary wire bytes, rejecting payloads
/// larger than `max_bytes` before allocating the output buffer.
pub fn canonical_wire_bounded<T: Serialize + ?Sized>(
    value: &T,
    max_bytes: usize,
) -> Result<Vec<u8>, WireError> {
    let payload_len = canonical_wire_len(value)?;
    if payload_len > max_bytes {
        return Err(WireError::SizeLimit);
    }
    let node = value
        .serialize(WireSerializer::<WireNode>(PhantomData))
        .map_err(|err| err.0)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(payload_len)
        .map_err(|_| WireError::SizeLimit)?;
    encode_node(&node, &mut output, 0)?;
    if output.len() != payload_len {
        return Err(WireError::Internal);
    }
    Ok(output)
}

#[derive(Debug)]
struct SerError(WireError);

impl fmt::Display for SerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for SerError {}

impl serde::ser::Error for SerError {
    fn custom<T: fmt::Display>(_message: T) -> Self {
        Self(WireError::InvalidInput)
    }
}

const fn len_add(left: usize, right: usize) -> Result<usize, SerError> {
    match left.checked_add(right) {
        Some(total) => Ok(total),
        None => Err(SerError(WireError::SizeLimit)),
    }
}

/// Shared backend abstraction unifying zero-allocation byte counting ([`WireLen`])
/// and canonical tree construction ([`WireNode`]) over a single `serde::Serializer`.
trait WireBuilder: Sized {
    type Key;
    type Seq;
    type Map;

    fn null() -> Self;
    fn bool_val(value: bool) -> Self;
    fn i64_val(value: i64) -> Self;
    fn u64_val(value: u64) -> Self;
    fn f64_val(value: f64) -> Self;
    fn string_val(value: &str) -> Result<Self, SerError>;
    fn bytes_val(value: &[u8]) -> Result<Self, SerError>;
    fn map_key(value: &str) -> Result<Self::Key, SerError>;
    fn begin_seq(len: Option<usize>) -> Self::Seq;
    fn push_seq(seq: &mut Self::Seq, value: Self) -> Result<(), SerError>;
    fn end_seq(seq: Self::Seq) -> Result<Self, SerError>;
    fn begin_map(len: Option<usize>) -> Self::Map;
    fn push_map(map: &mut Self::Map, key: Self::Key, value: Self) -> Result<(), SerError>;
    fn end_map(map: Self::Map) -> Result<Self, SerError>;
    fn wrap_variant(variant: Self::Key, inner: Self) -> Result<Self, SerError>;
}

struct WireLen(usize);

impl WireBuilder for WireLen {
    type Key = usize;
    type Seq = usize;
    type Map = usize;

    fn null() -> Self {
        Self(1)
    }
    fn bool_val(_: bool) -> Self {
        Self(1)
    }
    fn i64_val(_: i64) -> Self {
        Self(9)
    }
    fn u64_val(_: u64) -> Self {
        Self(9)
    }
    fn f64_val(_: f64) -> Self {
        Self(9)
    }
    fn string_val(value: &str) -> Result<Self, SerError> {
        len_add(9, value.len()).map(Self)
    }
    fn bytes_val(value: &[u8]) -> Result<Self, SerError> {
        let elements = value
            .len()
            .checked_mul(9)
            .ok_or(SerError(WireError::SizeLimit))?;
        len_add(9, elements).map(Self)
    }
    fn map_key(value: &str) -> Result<usize, SerError> {
        len_add(8, value.len())
    }
    fn begin_seq(_: Option<usize>) -> usize {
        9
    }
    fn push_seq(seq: &mut usize, value: Self) -> Result<(), SerError> {
        *seq = len_add(*seq, value.0)?;
        Ok(())
    }
    fn end_seq(seq: usize) -> Result<Self, SerError> {
        Ok(Self(seq))
    }
    fn begin_map(_: Option<usize>) -> usize {
        9
    }
    fn push_map(map: &mut usize, key: usize, value: Self) -> Result<(), SerError> {
        *map = len_add(len_add(*map, key)?, value.0)?;
        Ok(())
    }
    fn end_map(map: usize) -> Result<Self, SerError> {
        Ok(Self(map))
    }
    fn wrap_variant(variant: usize, inner: Self) -> Result<Self, SerError> {
        len_add(len_add(9, variant)?, inner.0).map(Self)
    }
}

enum WireNode {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    String(String),
    Array(Vec<WireNode>),
    Object(Vec<(String, WireNode)>),
}

impl WireBuilder for WireNode {
    type Key = String;
    type Seq = Vec<Self>;
    type Map = Vec<(String, Self)>;

    fn null() -> Self {
        Self::Null
    }
    fn bool_val(value: bool) -> Self {
        Self::Bool(value)
    }
    fn i64_val(value: i64) -> Self {
        Self::I64(value)
    }
    fn u64_val(value: u64) -> Self {
        Self::U64(value)
    }
    fn f64_val(value: f64) -> Self {
        Self::F64(value)
    }
    fn string_val(value: &str) -> Result<Self, SerError> {
        Ok(Self::String(value.to_owned()))
    }
    fn bytes_val(value: &[u8]) -> Result<Self, SerError> {
        Ok(Self::Array(
            value.iter().map(|b| Self::U64(u64::from(*b))).collect(),
        ))
    }
    fn map_key(value: &str) -> Result<String, SerError> {
        Ok(value.to_owned())
    }
    fn begin_seq(len: Option<usize>) -> Vec<Self> {
        Vec::with_capacity(len.unwrap_or(0))
    }
    fn push_seq(seq: &mut Vec<Self>, value: Self) -> Result<(), SerError> {
        seq.push(value);
        Ok(())
    }
    fn end_seq(seq: Vec<Self>) -> Result<Self, SerError> {
        Ok(Self::Array(seq))
    }
    fn begin_map(len: Option<usize>) -> Vec<(String, Self)> {
        Vec::with_capacity(len.unwrap_or(0))
    }
    fn push_map(map: &mut Vec<(String, Self)>, key: String, value: Self) -> Result<(), SerError> {
        map.push((key, value));
        Ok(())
    }
    fn end_map(mut entries: Vec<(String, Self)>) -> Result<Self, SerError> {
        entries.sort_unstable_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        if entries.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(SerError(WireError::NonCanonical));
        }
        Ok(Self::Object(entries))
    }
    fn wrap_variant(variant: String, inner: Self) -> Result<Self, SerError> {
        Ok(Self::Object(vec![(variant, inner)]))
    }
}

struct WireSerializer<B>(PhantomData<B>);
struct MapKeySerializer<B>(PhantomData<B>);

enum WireCompound<B: WireBuilder> {
    Seq {
        variant: Option<B::Key>,
        seq: B::Seq,
    },
    Map {
        variant: Option<B::Key>,
        map: B::Map,
        pending_key: Option<B::Key>,
    },
}

impl<B: WireBuilder> serde::Serializer for WireSerializer<B> {
    type Ok = B;
    type Error = SerError;
    type SerializeSeq = WireCompound<B>;
    type SerializeTuple = WireCompound<B>;
    type SerializeTupleStruct = WireCompound<B>;
    type SerializeTupleVariant = WireCompound<B>;
    type SerializeMap = WireCompound<B>;
    type SerializeStruct = WireCompound<B>;
    type SerializeStructVariant = WireCompound<B>;

    fn serialize_bool(self, value: bool) -> Result<B, SerError> {
        Ok(B::bool_val(value))
    }
    fn serialize_i8(self, value: i8) -> Result<B, SerError> {
        Ok(B::i64_val(i64::from(value)))
    }
    fn serialize_i16(self, value: i16) -> Result<B, SerError> {
        Ok(B::i64_val(i64::from(value)))
    }
    fn serialize_i32(self, value: i32) -> Result<B, SerError> {
        Ok(B::i64_val(i64::from(value)))
    }
    fn serialize_i64(self, value: i64) -> Result<B, SerError> {
        Ok(B::i64_val(value))
    }
    fn serialize_i128(self, value: i128) -> Result<B, SerError> {
        Ok(B::i64_val(
            i64::try_from(value).map_err(|_| SerError(WireError::InvalidInput))?,
        ))
    }
    fn serialize_u8(self, value: u8) -> Result<B, SerError> {
        Ok(B::u64_val(u64::from(value)))
    }
    fn serialize_u16(self, value: u16) -> Result<B, SerError> {
        Ok(B::u64_val(u64::from(value)))
    }
    fn serialize_u32(self, value: u32) -> Result<B, SerError> {
        Ok(B::u64_val(u64::from(value)))
    }
    fn serialize_u64(self, value: u64) -> Result<B, SerError> {
        Ok(B::u64_val(value))
    }
    fn serialize_u128(self, value: u128) -> Result<B, SerError> {
        Ok(B::u64_val(
            u64::try_from(value).map_err(|_| SerError(WireError::InvalidInput))?,
        ))
    }
    fn serialize_f32(self, value: f32) -> Result<B, SerError> {
        self.serialize_f64(f64::from(value))
    }
    fn serialize_f64(self, value: f64) -> Result<B, SerError> {
        if value.is_finite() {
            Ok(B::f64_val(value))
        } else {
            Err(SerError(WireError::InvalidInput))
        }
    }
    fn serialize_char(self, value: char) -> Result<B, SerError> {
        B::string_val(value.encode_utf8(&mut [0; 4]))
    }
    fn serialize_str(self, value: &str) -> Result<B, SerError> {
        B::string_val(value)
    }
    fn serialize_bytes(self, value: &[u8]) -> Result<B, SerError> {
        B::bytes_val(value)
    }
    fn serialize_none(self) -> Result<B, SerError> {
        Ok(B::null())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<B, SerError> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<B, SerError> {
        Ok(B::null())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<B, SerError> {
        Ok(B::null())
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
    ) -> Result<B, SerError> {
        B::string_val(variant)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<B, SerError> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<B, SerError> {
        B::wrap_variant(B::map_key(variant)?, value.serialize(self)?)
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<WireCompound<B>, SerError> {
        Ok(WireCompound::Seq {
            variant: None,
            seq: B::begin_seq(len),
        })
    }
    fn serialize_tuple(self, len: usize) -> Result<WireCompound<B>, SerError> {
        self.serialize_seq(Some(len))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        len: usize,
    ) -> Result<WireCompound<B>, SerError> {
        self.serialize_seq(Some(len))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<WireCompound<B>, SerError> {
        Ok(WireCompound::Seq {
            variant: Some(B::map_key(variant)?),
            seq: B::begin_seq(Some(len)),
        })
    }
    fn serialize_map(self, len: Option<usize>) -> Result<WireCompound<B>, SerError> {
        Ok(WireCompound::Map {
            variant: None,
            map: B::begin_map(len),
            pending_key: None,
        })
    }
    fn serialize_struct(self, _: &'static str, len: usize) -> Result<WireCompound<B>, SerError> {
        self.serialize_map(Some(len))
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<WireCompound<B>, SerError> {
        Ok(WireCompound::Map {
            variant: Some(B::map_key(variant)?),
            map: B::begin_map(Some(len)),
            pending_key: None,
        })
    }
}

impl<B: WireBuilder> SerializeSeq for WireCompound<B> {
    type Ok = B;
    type Error = SerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerError> {
        let Self::Seq { seq, .. } = self else {
            return Err(SerError(WireError::Internal));
        };
        B::push_seq(seq, value.serialize(WireSerializer::<B>(PhantomData))?)
    }
    fn end(self) -> Result<B, SerError> {
        let Self::Seq { variant, seq } = self else {
            return Err(SerError(WireError::Internal));
        };
        let inner = B::end_seq(seq)?;
        match variant {
            Some(key) => B::wrap_variant(key, inner),
            None => Ok(inner),
        }
    }
}

impl<B: WireBuilder> SerializeTuple for WireCompound<B> {
    type Ok = B;
    type Error = SerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerError> {
        SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> Result<B, SerError> {
        SerializeSeq::end(self)
    }
}

impl<B: WireBuilder> SerializeTupleStruct for WireCompound<B> {
    type Ok = B;
    type Error = SerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerError> {
        SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> Result<B, SerError> {
        SerializeSeq::end(self)
    }
}

impl<B: WireBuilder> SerializeTupleVariant for WireCompound<B> {
    type Ok = B;
    type Error = SerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerError> {
        SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> Result<B, SerError> {
        SerializeSeq::end(self)
    }
}

impl<B: WireBuilder> SerializeMap for WireCompound<B> {
    type Ok = B;
    type Error = SerError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), SerError> {
        let Self::Map { pending_key, .. } = self else {
            return Err(SerError(WireError::Internal));
        };
        if pending_key.is_some() {
            return Err(SerError(WireError::InvalidInput));
        }
        *pending_key = Some(key.serialize(MapKeySerializer::<B>(PhantomData))?);
        Ok(())
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerError> {
        let Self::Map {
            map, pending_key, ..
        } = self
        else {
            return Err(SerError(WireError::Internal));
        };
        let key = pending_key
            .take()
            .ok_or(SerError(WireError::InvalidInput))?;
        B::push_map(map, key, value.serialize(WireSerializer::<B>(PhantomData))?)
    }
    fn end(self) -> Result<B, SerError> {
        let Self::Map {
            variant,
            map,
            pending_key,
        } = self
        else {
            return Err(SerError(WireError::Internal));
        };
        if pending_key.is_some() {
            return Err(SerError(WireError::InvalidInput));
        }
        let inner = B::end_map(map)?;
        match variant {
            Some(key) => B::wrap_variant(key, inner),
            None => Ok(inner),
        }
    }
}

impl<B: WireBuilder> SerializeStruct for WireCompound<B> {
    type Ok = B;
    type Error = SerError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), SerError> {
        let Self::Map { map, .. } = self else {
            return Err(SerError(WireError::Internal));
        };
        B::push_map(
            map,
            B::map_key(key)?,
            value.serialize(WireSerializer::<B>(PhantomData))?,
        )
    }
    fn end(self) -> Result<B, SerError> {
        SerializeMap::end(self)
    }
}

impl<B: WireBuilder> SerializeStructVariant for WireCompound<B> {
    type Ok = B;
    type Error = SerError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), SerError> {
        SerializeStruct::serialize_field(self, key, value)
    }
    fn end(self) -> Result<B, SerError> {
        SerializeMap::end(self)
    }
}

macro_rules! unsupported_key_methods {
    ($($method:ident($($arg:ty),*)),* $(,)?) => {
        $(
            fn $method(self, $(_: $arg),*) -> Result<B::Key, SerError> {
                Err(SerError(WireError::InvalidInput))
            }
        )*
    };
}

impl<B: WireBuilder> serde::Serializer for MapKeySerializer<B> {
    type Ok = B::Key;
    type Error = SerError;
    type SerializeSeq = Impossible<B::Key, SerError>;
    type SerializeTuple = Impossible<B::Key, SerError>;
    type SerializeTupleStruct = Impossible<B::Key, SerError>;
    type SerializeTupleVariant = Impossible<B::Key, SerError>;
    type SerializeMap = Impossible<B::Key, SerError>;
    type SerializeStruct = Impossible<B::Key, SerError>;
    type SerializeStructVariant = Impossible<B::Key, SerError>;

    fn serialize_str(self, value: &str) -> Result<B::Key, SerError> {
        B::map_key(value)
    }
    fn serialize_char(self, value: char) -> Result<B::Key, SerError> {
        B::map_key(value.encode_utf8(&mut [0; 4]))
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
    ) -> Result<B::Key, SerError> {
        B::map_key(variant)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<B::Key, SerError> {
        value.serialize(self)
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<B::Key, SerError> {
        Err(SerError(WireError::InvalidInput))
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<B::Key, SerError> {
        Err(SerError(WireError::InvalidInput))
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, SerError> {
        Err(SerError(WireError::InvalidInput))
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, SerError> {
        Err(SerError(WireError::InvalidInput))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, SerError> {
        Err(SerError(WireError::InvalidInput))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, SerError> {
        Err(SerError(WireError::InvalidInput))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, SerError> {
        Err(SerError(WireError::InvalidInput))
    }
    fn serialize_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStruct, SerError> {
        Err(SerError(WireError::InvalidInput))
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, SerError> {
        Err(SerError(WireError::InvalidInput))
    }
    unsupported_key_methods!(
        serialize_bool(bool),
        serialize_i8(i8),
        serialize_i16(i16),
        serialize_i32(i32),
        serialize_i64(i64),
        serialize_i128(i128),
        serialize_u8(u8),
        serialize_u16(u16),
        serialize_u32(u32),
        serialize_u64(u64),
        serialize_u128(u128),
        serialize_f32(f32),
        serialize_f64(f64),
        serialize_bytes(&[u8]),
        serialize_none(),
        serialize_unit(),
        serialize_unit_struct(&'static str),
    );
}

fn encode_node(node: &WireNode, output: &mut Vec<u8>, depth: usize) -> Result<(), WireError> {
    if depth > MAX_WIRE_DEPTH {
        return Err(WireError::InvalidInput);
    }
    match node {
        WireNode::Null => output.push(TAG_NULL),
        WireNode::Bool(false) => output.push(TAG_FALSE),
        WireNode::Bool(true) => output.push(TAG_TRUE),
        WireNode::I64(value) => {
            output.push(TAG_I64);
            output.extend_from_slice(&value.to_be_bytes());
        }
        WireNode::U64(value) => {
            output.push(TAG_U64);
            output.extend_from_slice(&value.to_be_bytes());
        }
        WireNode::F64(value) => {
            if !value.is_finite() {
                return Err(WireError::InvalidInput);
            }
            output.push(TAG_F64);
            output.extend_from_slice(&value.to_bits().to_be_bytes());
        }
        WireNode::String(value) => {
            output.push(TAG_STRING);
            write_len(value.len(), output)?;
            output.extend_from_slice(value.as_bytes());
        }
        WireNode::Array(values) => {
            output.push(TAG_ARRAY);
            write_len(values.len(), output)?;
            for value in values {
                encode_node(value, output, depth + 1)?;
            }
        }
        WireNode::Object(entries) => {
            output.push(TAG_OBJECT);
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

fn write_len(value: usize, output: &mut Vec<u8>) -> Result<(), WireError> {
    let encoded = u64::try_from(value).map_err(|_| WireError::SizeLimit)?;
    output.extend_from_slice(&encoded.to_be_bytes());
    Ok(())
}
