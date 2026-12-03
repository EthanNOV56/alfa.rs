//! Model version/snapshot (L3-P2, cr-l3-006 A-03).

use crate::model::model_ref::ModelId;
use crate::version::SynthesisParamVersionId;
use crate::weight::WeightAdjustmentRecord;
use crate::{StratError, StratOwnerSynthesisRecord, SynthesisVersionGovernance};
use alfars_core::temporal::DateRange;
use serde::de::{DeserializeSeed, Error as DeError, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

struct FallibleJsonValueSeed;

impl<'de> DeserializeSeed<'de> for FallibleJsonValueSeed {
    type Value = serde_json::Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_json_value(deserializer)
    }
}

struct FallibleJsonStringSeed;

impl<'de> DeserializeSeed<'de> for FallibleJsonStringSeed {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        alfars_core::resource::deserialize_string(deserializer)
    }
}

fn deserialize_json_value<'de, D>(deserializer: D) -> Result<serde_json::Value, D::Error>
where
    D: Deserializer<'de>,
{
    struct FallibleJsonValueVisitor;
    struct BoundedJsonValueNewtypeVisitor;

    impl<'de> Visitor<'de> for FallibleJsonValueVisitor {
        type Value = serde_json::Value;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a fallibly materialized JSON value")
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Null)
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Null)
        }

        fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Bool(value))
        }

        fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Number(value.into()))
        }

        fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Number(value.into()))
        }

        fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
        where
            E: DeError,
        {
            serde_json::Number::from_f64(value)
                .map(serde_json::Value::Number)
                .ok_or_else(|| E::custom("non-finite JSON number"))
        }

        fn visit_borrowed_str<E>(self, value: &'de str) -> Result<Self::Value, E>
        where
            E: DeError,
        {
            let mut output = String::new();
            output.try_reserve_exact(value.len()).map_err(|_| {
                alfars_core::resource::deserialize_reservation_error::<E>(
                    "model JSON string",
                    value.len(),
                )
            })?;
            output.push_str(value);
            Ok(serde_json::Value::String(output))
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: DeError,
        {
            let mut output = String::new();
            output.try_reserve_exact(value.len()).map_err(|_| {
                alfars_core::resource::deserialize_reservation_error::<E>(
                    "model JSON string",
                    value.len(),
                )
            })?;
            output.push_str(value);
            Ok(serde_json::Value::String(output))
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
            Ok(serde_json::Value::String(value))
        }

        fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut output = Vec::new();
            while let Some(value) = sequence.next_element_seed(FallibleJsonValueSeed)? {
                if output.len() == output.capacity() {
                    let additional = output.capacity().max(1);
                    let requested = output
                        .len()
                        .checked_add(additional)
                        .and_then(|capacity| {
                            capacity.checked_mul(std::mem::size_of::<serde_json::Value>())
                        })
                        .unwrap_or(usize::MAX);
                    output.try_reserve_exact(additional).map_err(|_| {
                        alfars_core::resource::deserialize_reservation_error::<A::Error>(
                            "model JSON array",
                            requested,
                        )
                    })?;
                }
                output.push(value);
            }
            Ok(serde_json::Value::Array(output))
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            // BoundedJsonDeserializer charges and probes the fixed map nodes
            // before this visitor performs the required infallible inserts.
            let mut output = serde_json::Map::new();
            while let Some(key) = map.next_key_seed(FallibleJsonStringSeed)? {
                let value = map.next_value_seed(FallibleJsonValueSeed)?;
                if output.insert(key, value).is_some() {
                    return Err(A::Error::custom("duplicate JSON object key"));
                }
            }
            Ok(serde_json::Value::Object(output))
        }
    }

    impl<'de> Visitor<'de> for BoundedJsonValueNewtypeVisitor {
        type Value = serde_json::Value;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a bounded JSON value newtype")
        }

        fn visit_newtype_struct<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_any(FallibleJsonValueVisitor)
        }
    }

    deserializer.deserialize_newtype_struct(
        alfars_core::resource::BOUNDED_JSON_VALUE_NEWTYPE,
        BoundedJsonValueNewtypeVisitor,
    )
}

/// Opaque hyperparameter container (canonical JSON payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelHyperparams(
    #[serde(deserialize_with = "deserialize_json_value")] pub serde_json::Value,
);

impl Default for ModelHyperparams {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelHyperparams {
    pub fn new() -> Self {
        Self(serde_json::json!({}))
    }

    pub fn insert(&mut self, key: &str, value: serde_json::Value) {
        self.0
            .as_object_mut()
            .expect("hyperparams object")
            .insert(key.to_string(), value);
    }

    #[allow(dead_code)] // DEBT-040: strat seam/contract surface (DEBT-049 or global-seam CR)
    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.0.get(key)
    }
}

/// Opaque fitted-parameter container (canonical JSON payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelParams(#[serde(deserialize_with = "deserialize_json_value")] pub serde_json::Value);

impl Default for ModelParams {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelParams {
    pub fn new() -> Self {
        Self(serde_json::json!({}))
    }

    pub fn insert(&mut self, key: &str, value: serde_json::Value) {
        self.0
            .as_object_mut()
            .expect("params object")
            .insert(key.to_string(), value);
    }

    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.0.get(key)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSnapshot {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub code_commit: String,
    pub data_window: DateRange,
    pub hyperparams: ModelHyperparams,
    pub seed: u64,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub framework_version: String,
    pub params: ModelParams,
}

impl ModelSnapshot {
    pub fn new(
        code_commit: &str,
        data_window: DateRange,
        hyperparams: ModelHyperparams,
        seed: u64,
        framework_version: &str,
        params: ModelParams,
    ) -> Self {
        Self {
            code_commit: code_commit.to_string(),
            data_window,
            hyperparams,
            seed,
            framework_version: framework_version.to_string(),
            params,
        }
    }

    /// B4 fingerprint: canonical JSON over all six fields.
    pub fn fingerprint(&self) -> String {
        serde_json::to_string(&(
            &self.code_commit,
            &self.data_window,
            &self.hyperparams,
            self.seed,
            &self.framework_version,
            &self.params,
        ))
        .expect("snapshot fingerprint")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelVersion {
    pub id: SynthesisParamVersionId,
    pub model: ModelId,
    pub snapshot: ModelSnapshot,
    pub record: SynthesisVersionGovernance,
}

impl ModelVersion {
    /// Constructor requires the adjustment record (B44 type-level enforcement).
    pub fn new(model: ModelId, snapshot: ModelSnapshot, record: WeightAdjustmentRecord) -> Self {
        let id =
            SynthesisParamVersionId::new(format!("{}#{}", model.as_str(), snapshot.fingerprint()));
        Self {
            id,
            model,
            snapshot,
            record: SynthesisVersionGovernance::Adjustment(record),
        }
    }

    pub fn from_native_artifact(
        model: ModelId,
        snapshot: ModelSnapshot,
        governance: StratOwnerSynthesisRecord,
    ) -> Result<Self, StratError> {
        governance.validate()?;
        let id =
            SynthesisParamVersionId::new(format!("{}#{}", model.as_str(), snapshot.fingerprint()));
        Ok(Self {
            id,
            model,
            snapshot,
            record: SynthesisVersionGovernance::OwnerSynthesis(governance),
        })
    }
}
