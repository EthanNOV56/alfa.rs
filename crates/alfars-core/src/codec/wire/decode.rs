//! Canonical binary wire decoding with strict round-trip canonical verification.

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Number, Value};

use super::encode::canonical_wire;
use super::{
    MAX_WIRE_DEPTH, TAG_ARRAY, TAG_F64, TAG_FALSE, TAG_I64, TAG_NULL, TAG_OBJECT, TAG_STRING,
    TAG_TRUE, TAG_U64, WireError,
};

/// Decodes closed canonical binary wire bytes into `T` and verifies bit-exact canonical re-encoding.
pub fn decode_canonical_wire<T: DeserializeOwned + Serialize>(
    bytes: &[u8],
) -> Result<T, WireError> {
    decode_canonical_wire_bounded(bytes, usize::MAX)
}

/// Decodes closed canonical binary wire bytes under an explicit input byte cap.
pub fn decode_canonical_wire_bounded<T: DeserializeOwned + Serialize>(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<T, WireError> {
    if bytes.len() > max_bytes {
        return Err(WireError::SizeLimit);
    }
    let mut cursor = WireCursor { bytes, offset: 0 };
    let value = cursor.value(0)?;
    if cursor.offset != bytes.len() {
        return Err(WireError::InvalidInput);
    }
    let decoded: T = serde_json::from_value(value).map_err(|_| WireError::InvalidInput)?;
    if canonical_wire(&decoded)? != bytes {
        return Err(WireError::NonCanonical);
    }
    Ok(decoded)
}

struct WireCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl WireCursor<'_> {
    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn take(&mut self, len: usize) -> Result<&[u8], WireError> {
        let end = self
            .offset
            .checked_add(len)
            .filter(|&end| end <= self.bytes.len())
            .ok_or(WireError::InvalidInput)?;
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn read_u64(&mut self) -> Result<u64, WireError> {
        let raw: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| WireError::InvalidInput)?;
        Ok(u64::from_be_bytes(raw))
    }

    fn read_len(&mut self) -> Result<usize, WireError> {
        usize::try_from(self.read_u64()?).map_err(|_| WireError::SizeLimit)
    }

    fn read_string(&mut self) -> Result<String, WireError> {
        let len = self.read_len()?;
        let slice = self.take(len)?;
        std::str::from_utf8(slice)
            .map(str::to_owned)
            .map_err(|_| WireError::InvalidInput)
    }

    fn value(&mut self, depth: usize) -> Result<Value, WireError> {
        if depth > MAX_WIRE_DEPTH {
            return Err(WireError::InvalidInput);
        }
        let tag = *self.take(1)?.first().ok_or(WireError::InvalidInput)?;
        match tag {
            TAG_NULL => Ok(Value::Null),
            TAG_FALSE => Ok(Value::Bool(false)),
            TAG_TRUE => Ok(Value::Bool(true)),
            TAG_I64 => {
                let raw: [u8; 8] = self
                    .take(8)?
                    .try_into()
                    .map_err(|_| WireError::InvalidInput)?;
                Ok(Value::Number(i64::from_be_bytes(raw).into()))
            }
            TAG_U64 => Ok(Value::Number(self.read_u64()?.into())),
            TAG_F64 => {
                let value = f64::from_bits(self.read_u64()?);
                Number::from_f64(value)
                    .map(Value::Number)
                    .ok_or(WireError::InvalidInput)
            }
            TAG_STRING => Ok(Value::String(self.read_string()?)),
            TAG_ARRAY => {
                let len = self.read_len()?;
                if len > self.remaining() {
                    return Err(WireError::InvalidInput);
                }
                let mut values = Vec::new();
                values
                    .try_reserve_exact(len)
                    .map_err(|_| WireError::SizeLimit)?;
                for _ in 0..len {
                    values.push(self.value(depth + 1)?);
                }
                Ok(Value::Array(values))
            }
            TAG_OBJECT => {
                let len = self.read_len()?;
                if len > self.remaining() / 9 {
                    return Err(WireError::InvalidInput);
                }
                let mut values = Map::new();
                let mut previous: Option<String> = None;
                for _ in 0..len {
                    let key = self.read_string()?;
                    if previous
                        .as_ref()
                        .is_some_and(|prior| prior.as_bytes() >= key.as_bytes())
                    {
                        return Err(WireError::NonCanonical);
                    }
                    let val = self.value(depth + 1)?;
                    previous = Some(key.clone());
                    if values.insert(key, val).is_some() {
                        return Err(WireError::NonCanonical);
                    }
                }
                Ok(Value::Object(values))
            }
            _ => Err(WireError::InvalidInput),
        }
    }
}
