//! Lightweight strict bounded JSON parser delegating syntax decoding to `serde_json`.
//!
//! Enforces `max_input_bytes`, `max_depth`, and strict duplicate-key rejection across
//! all object nesting levels without maintaining a hand-rolled JSON lexer.

use std::fmt;

use serde::de::{DeserializeOwned, DeserializeSeed, Error as _, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

/// Structural caps enforced when parsing untrusted JSON bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonLimits {
    /// Maximum allowed UTF-8 input length in bytes.
    pub max_input_bytes: usize,
    /// Maximum allowed container nesting depth (root scalar = 0, `[1]` = 1, `[[1]]` = 2).
    pub max_depth: usize,
}

impl JsonLimits {
    /// Default conservative nesting limit matching `serde_json`'s recursion guard.
    pub const DEFAULT_MAX_DEPTH: usize = 64;

    /// Constructs a [`JsonLimits`] value.
    #[must_use]
    pub const fn new(max_input_bytes: usize, max_depth: usize) -> Self {
        Self {
            max_input_bytes,
            max_depth,
        }
    }
}

/// Errors produced by [`parse_json_bounded`] and [`deserialize_json_bounded`].
#[derive(Debug)]
pub enum JsonError {
    /// Input slice exceeded `JsonLimits::max_input_bytes`.
    InputTooLarge { actual: usize, limit: usize },
    /// Container nesting exceeded `JsonLimits::max_depth`.
    DepthLimitExceeded { limit: usize },
    /// An object contained a duplicate key.
    DuplicateKey { key: String },
    /// Underlying `serde_json` syntax or typed deserialization failure.
    InvalidJson(serde_json::Error),
}

impl fmt::Display for JsonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge { actual, limit } => {
                write!(
                    formatter,
                    "JSON input length {actual} exceeds limit {limit}"
                )
            }
            Self::DepthLimitExceeded { limit } => {
                write!(formatter, "JSON nesting depth exceeds limit {limit}")
            }
            Self::DuplicateKey { key } => {
                write!(formatter, "duplicate object key in JSON: {key:?}")
            }
            Self::InvalidJson(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for JsonError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidJson(error) => Some(error),
            Self::InputTooLarge { .. }
            | Self::DepthLimitExceeded { .. }
            | Self::DuplicateKey { .. } => None,
        }
    }
}

struct StrictValueSeed<'a> {
    depth: usize,
    max_depth: usize,
    reject_reason: &'a mut Option<JsonError>,
}

impl<'de> DeserializeSeed<'de> for StrictValueSeed<'_> {
    type Value = Value;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StrictValueSeed<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Self::Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Self::Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Self::Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Self::Value, E> {
        Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite JSON number"))
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(Value::String(value))
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let Some(next_depth) = self.depth.checked_add(1).filter(|&d| d <= self.max_depth) else {
            *self.reject_reason = Some(JsonError::DepthLimitExceeded {
                limit: self.max_depth,
            });
            return Err(A::Error::custom("JSON nesting depth exceeded"));
        };
        let mut values = Vec::new();
        while let Some(element) = seq.next_element_seed(StrictValueSeed {
            depth: next_depth,
            max_depth: self.max_depth,
            reject_reason: self.reject_reason,
        })? {
            values.push(element);
        }
        Ok(Value::Array(values))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
        let Some(next_depth) = self.depth.checked_add(1).filter(|&d| d <= self.max_depth) else {
            *self.reject_reason = Some(JsonError::DepthLimitExceeded {
                limit: self.max_depth,
            });
            return Err(A::Error::custom("JSON nesting depth exceeded"));
        };
        let mut map = Map::new();
        while let Some(key) = access.next_key::<String>()? {
            if map.contains_key(&key) {
                *self.reject_reason = Some(JsonError::DuplicateKey { key });
                return Err(A::Error::custom("duplicate object key"));
            }
            let value = access.next_value_seed(StrictValueSeed {
                depth: next_depth,
                max_depth: self.max_depth,
                reject_reason: self.reject_reason,
            })?;
            map.insert(key, value);
        }
        Ok(Value::Object(map))
    }
}

/// Parses `input` into a `serde_json::Value` while enforcing `limits` and rejecting duplicate keys.
pub fn parse_json_bounded(input: &[u8], limits: JsonLimits) -> Result<Value, JsonError> {
    if input.len() > limits.max_input_bytes {
        return Err(JsonError::InputTooLarge {
            actual: input.len(),
            limit: limits.max_input_bytes,
        });
    }
    let mut deserializer = serde_json::Deserializer::from_slice(input);
    let mut reject_reason = None;
    let seed = StrictValueSeed {
        depth: 0,
        max_depth: limits.max_depth,
        reject_reason: &mut reject_reason,
    };
    let parsed = seed.deserialize(&mut deserializer);
    if let Some(error) = reject_reason {
        return Err(error);
    }
    let value = parsed.map_err(JsonError::InvalidJson)?;
    deserializer.end().map_err(JsonError::InvalidJson)?;
    Ok(value)
}

/// Parses and deserializes `input` into `T` under `limits`, rejecting duplicate object keys.
pub fn deserialize_json_bounded<T: DeserializeOwned>(
    input: &[u8],
    limits: JsonLimits,
) -> Result<T, JsonError> {
    let value = parse_json_bounded(input, limits)?;
    serde_json::from_value(value).map_err(JsonError::InvalidJson)
}
