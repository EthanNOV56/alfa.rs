//! Rust-owned fit, persistence and serving contract for native LightGBM.

use crate::{
    LgbmArtifactSeries, ModelContract, ModelFitInput, ModelInputSchema, ModelOutputKind,
    ModelOutputSchema, ModelPredictInput, ModelSnapshot, ModelVersion,
    NATIVE_LGBM_REGISTRY_MEMORY_FLOOR_BYTES, ResourceDecl, StratError,
};
use alfars_contracts::alpha::signal::SignalValues;
use alfars_core::time::{Date, DateRange};
use alfars_data::FieldName;
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceStore};

pub struct NativeLightgbmModel {
    persistence: PersistenceStore,
    input: ModelInputSchema,
    output: ModelOutputSchema,
    resources: ResourceDecl,
}

impl NativeLightgbmModel {
    pub fn new(persistence: PersistenceStore) -> Self {
        Self {
            persistence,
            input: ModelInputSchema {
                features: Vec::<FieldName>::new(),
                window: DateRange::new(Date::from_days(0), Date::from_days(0))
                    .expect("fixed native-model schema range is valid"),
            },
            output: ModelOutputSchema {
                kind: ModelOutputKind::Signal,
            },
            resources: ResourceDecl {
                // Registry readiness floor only. Each concrete synthesis run
                // is admitted by its persisted StratResourcePlan.
                memory_bytes: NATIVE_LGBM_REGISTRY_MEMORY_FLOOR_BYTES,
                compute: "rust-lightgbm-c-api".into(),
            },
        }
    }
}

impl ModelContract for NativeLightgbmModel {
    fn fit(&self, _input: &ModelFitInput) -> Result<ModelSnapshot, StratError> {
        Err(StratError::FitInput {
            detail: "walk-forward LightGBM fitting is owned by Lab preparation".into(),
        })
    }

    fn predict(
        &self,
        input: &ModelPredictInput,
        version: &ModelVersion,
    ) -> Result<SignalValues, StratError> {
        let series_fingerprint = version
            .snapshot
            .params
            .get("series_fingerprint")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| StratError::ArtifactMismatch {
                detail: "model version lacks series fingerprint".into(),
            })?;
        let ordinal = version
            .snapshot
            .params
            .get("window_ordinal")
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| StratError::ArtifactMismatch {
                detail: "model version lacks window ordinal".into(),
            })?;
        let bytes = CheckpointStore::new(&self.persistence)
            .load(&Checkpoint::new(format!(
                "lab.strat.model.{series_fingerprint}"
            )))
            .map_err(|error| StratError::ArtifactMismatch {
                detail: format!("stored model series is unavailable: {error}"),
            })?;
        let series: LgbmArtifactSeries =
            serde_json::from_slice(&bytes).map_err(|error| StratError::ArtifactMismatch {
                detail: format!("stored model series decode failed: {error}"),
            })?;
        series.validate_identity()?;
        if series.deterministic_fingerprint != series_fingerprint {
            return Err(StratError::ArtifactMismatch {
                detail: "stored model series key/owner mismatch".into(),
            });
        }
        let window = series
            .windows
            .get(ordinal)
            .ok_or_else(|| StratError::ArtifactMismatch {
                detail: "model window ordinal is absent".into(),
            })?;
        if window.inference_window != input.window {
            return Err(StratError::ArtifactMismatch {
                detail: "model version and prediction window differ".into(),
            });
        }
        let cells = input
            .features
            .dates()
            .len()
            .checked_mul(input.features.instruments().len())
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: u64::MAX - 1,
                stage: crate::StratStage::SignalAssembly,
            })?;
        if window.predictions.len() != cells {
            return Err(StratError::ArtifactMismatch {
                detail: "stored prediction plane does not match inference features".into(),
            });
        }
        let (feature_count, _, _) = input.features.shape();
        let mut row_major = Vec::new();
        row_major
            .try_reserve_exact(cells.saturating_mul(feature_count))
            .map_err(|_| StratError::ResourceLimit {
                requested: cells.saturating_mul(feature_count) as u64,
                limit: cells.saturating_mul(feature_count).saturating_sub(1) as u64,
                stage: crate::StratStage::SignalAssembly,
            })?;
        let channels = (0..feature_count)
            .map(|channel| {
                input.features.channel_values(channel).map_err(|error| {
                    StratError::ArtifactMismatch {
                        detail: format!("native LightGBM feature channel failed: {error:?}"),
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        for cell in 0..cells {
            for channel in &channels {
                row_major.push(channel[cell]);
            }
        }
        let recomputed =
            super::gbdt::predict_model(&window.model_bytes, &row_major, feature_count)?;
        if recomputed.len() != window.predictions.len()
            || recomputed
                .iter()
                .zip(&window.predictions)
                .any(|(actual, expected)| {
                    expected.is_some_and(|expected| actual.to_bits() != expected.to_bits())
                })
        {
            return Err(StratError::ArtifactMismatch {
                detail: "native LightGBM stored predictions differ from model replay".into(),
            });
        }
        let values = recomputed
            .into_iter()
            .zip(&window.predictions)
            .map(|(value, expected)| expected.map_or(0.0, |_| value))
            .collect();
        Ok(SignalValues::new(
            input.features.dates().to_vec(),
            input.features.instruments().to_vec(),
            values,
            window
                .predictions
                .iter()
                .map(|value| {
                    value
                        .is_none()
                        .then_some(alfars_contracts::market::missing::MissingReason::Missing)
                })
                .collect(),
        )?)
    }

    fn input_schema(&self) -> &ModelInputSchema {
        &self.input
    }

    fn output_schema(&self) -> &ModelOutputSchema {
        &self.output
    }

    fn resources(&self) -> &ResourceDecl {
        &self.resources
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        LgbmWindowArtifact, ModelHyperparams, ModelParams, ModelRegistry,
        NATIVE_LGBM_PACKAGE_VERSION, StratOwnerSynthesisRecord, native_lightgbm_model_id,
    };
    use alfars_contracts::domain_ids::audit::DecisionEventId;
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::ids::{InstrumentId, StorageHandle};
    use alfars_core::time::TradingDate;
    use alfars_persistence::CheckpointStore;

    fn series() -> LgbmArtifactSeries {
        let training_features = (0..80)
            .flat_map(|row| [row as f64 / 80.0, (row % 7) as f64])
            .collect::<Vec<_>>();
        let labels = (0..80)
            .map(|row| (row as f32 / 80.0) + (row % 7) as f32 * 0.05)
            .collect::<Vec<_>>();
        let dataset = lightgbm3::Dataset::from_slice(&training_features, &labels, 2, true)
            .expect("native LightGBM test Dataset");
        let booster = lightgbm3::Booster::train(
            dataset,
            &serde_json::json!({
                "objective": "regression",
                "metric": "l2",
                "boosting_type": "gbdt",
                "num_iterations": 3,
                "num_leaves": 4,
                "max_depth": 3,
                "learning_rate": 0.1,
                "min_data_in_leaf": 20,
                "max_bin": 255,
                "feature_fraction": 1.0,
                "bagging_fraction": 1.0,
                "bagging_freq": 0,
                "lambda_l1": 0.0,
                "lambda_l2": 0.0,
                "deterministic": true,
                "force_col_wise": true,
                "feature_pre_filter": false,
                "seed": 7,
                "num_threads": 1,
                "verbosity": -1
            }),
        )
        .expect("native LightGBM test model");
        let inference = vec![1.0; 8];
        let predictions = booster
            .predict_with_params(&inference, 2, true, "num_threads=1")
            .expect("native LightGBM test prediction");
        LgbmArtifactSeries {
            format_version: 1,
            preparation_id: "preparation".into(),
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "test-build".into(),
            windows: vec![LgbmWindowArtifact {
                ordinal: 0,
                training_window: DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
                inference_window: DateRange::new(Date::from_days(3), Date::from_days(4)).unwrap(),
                model_bytes: booster
                    .save_string()
                    .expect("native LightGBM test model bytes")
                    .into_bytes(),
                predictions: predictions.into_iter().map(Some).collect(),
                feature_importance: booster
                    .feature_importance(lightgbm3::ImportanceType::Gain)
                    .expect("native LightGBM test importance"),
                deterministic_fingerprint: String::new(),
            }],
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap()
    }

    fn version(
        series: &LgbmArtifactSeries,
        supersedes: Option<crate::SynthesisParamVersionId>,
        seed: u64,
    ) -> ModelVersion {
        let mut params = ModelParams::new();
        params.insert(
            "series_fingerprint",
            series.deterministic_fingerprint.clone().into(),
        );
        params.insert("window_ordinal", 0_u64.into());
        let governance = StratOwnerSynthesisRecord {
            input_snapshot_fingerprint: "a".repeat(64),
            ordered_release_decision_event_ids: vec![
                DecisionEventId::parse("b".repeat(64)).unwrap(),
                DecisionEventId::parse("c".repeat(64)).unwrap(),
            ],
            effective_date: TradingDate::from_days(3),
            supersedes,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        ModelVersion::from_native_artifact(
            native_lightgbm_model_id(),
            ModelSnapshot::new(
                "test-build",
                DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
                ModelHyperparams::new(),
                seed,
                NATIVE_LGBM_PACKAGE_VERSION,
                params,
            ),
            governance,
        )
        .unwrap()
    }

    #[test]
    fn strat_lgbm_imported_predictions_bitwise_served() {
        let persistence = PersistenceStore::new(StorageHandle(1), "strat-test".into());
        let series = series();
        CheckpointStore::new(&persistence)
            .save(
                &Checkpoint::new(format!(
                    "lab.strat.model.{}",
                    series.deterministic_fingerprint
                )),
                &serde_json::to_vec(&series).unwrap(),
            )
            .unwrap();
        let model = NativeLightgbmModel::new(persistence);
        let features = alfars_data::PanelCore::try_new(
            2,
            vec![TradingDate::from_days(3), TradingDate::from_days(4)],
            vec![InstrumentId(1), InstrumentId(2)],
            vec![1.0; 8],
            vec![None::<MissingReason>; 8],
        )
        .unwrap();
        let predicted = model
            .predict(
                &ModelPredictInput {
                    features,
                    window: series.windows[0].inference_window,
                },
                &version(&series, None, 7),
            )
            .unwrap();
        assert_eq!(
            predicted
                .values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            series.windows[0]
                .predictions
                .iter()
                .flatten()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(predicted.missing.iter().all(Option::is_none));
    }

    #[test]
    fn strat_native_lightgbm_fit_predict_restart_exact() {
        strat_lgbm_imported_predictions_bitwise_served();
    }

    #[test]
    fn strat_native_lightgbm_all_feature_missing_signal_exact() {
        let persistence = PersistenceStore::new(StorageHandle(1), "strat-missing-test".into());
        let mut series = series();
        series.windows[0].predictions[0] = None;
        series = series.seal().unwrap();
        CheckpointStore::new(&persistence)
            .save(
                &Checkpoint::new(format!(
                    "lab.strat.model.{}",
                    series.deterministic_fingerprint
                )),
                &serde_json::to_vec(&series).unwrap(),
            )
            .unwrap();
        let model = NativeLightgbmModel::new(persistence);
        let features = alfars_data::PanelCore::try_new(
            2,
            vec![TradingDate::from_days(3), TradingDate::from_days(4)],
            vec![InstrumentId(1), InstrumentId(2)],
            vec![f64::NAN, 1.0, 1.0, 1.0, f64::NAN, 1.0, 1.0, 1.0],
            vec![
                Some(MissingReason::Missing),
                None,
                None,
                None,
                Some(MissingReason::Missing),
                None,
                None,
                None,
            ],
        )
        .unwrap();
        let predicted = model
            .predict(
                &ModelPredictInput {
                    features,
                    window: series.windows[0].inference_window,
                },
                &version(&series, None, 7),
            )
            .unwrap();
        assert_eq!(predicted.values[0], 0.0);
        assert_eq!(predicted.missing[0], Some(MissingReason::Missing));
        assert!(predicted.missing[1..].iter().all(Option::is_none));
    }

    #[test]
    fn strat_named_model_registry_restart_exact() {
        let persistence = PersistenceStore::new(StorageHandle(1), "strat-test".into());
        let series = series();
        let first = version(&series, None, 7);
        let mut registry = ModelRegistry::with_named(
            native_lightgbm_model_id(),
            Box::new(NativeLightgbmModel::new(persistence.clone())),
        );
        registry.restore_version(first.clone()).unwrap();
        let mut restarted = ModelRegistry::with_named(
            native_lightgbm_model_id(),
            Box::new(NativeLightgbmModel::new(persistence)),
        );
        restarted.restore_version(first.clone()).unwrap();
        assert_eq!(
            registry.versions(&native_lightgbm_model_id()),
            restarted.versions(&native_lightgbm_model_id())
        );
    }

    #[test]
    fn strat_owner_synthesis_version_chain_exact() {
        let persistence = PersistenceStore::new(StorageHandle(1), "strat-test".into());
        let series = series();
        let first = version(&series, None, 7);
        let second = version(&series, Some(first.id.clone()), 8);
        let mut registry = ModelRegistry::with_named(
            native_lightgbm_model_id(),
            Box::new(NativeLightgbmModel::new(persistence)),
        );
        registry.restore_version(first.clone()).unwrap();
        registry.restore_version(second.clone()).unwrap();
        assert_eq!(
            registry.versions(&native_lightgbm_model_id()),
            &[first, second]
        );

        let foreign_predecessor = crate::SynthesisParamVersionId::new("foreign");
        assert!(
            registry
                .restore_version(version(&series, Some(foreign_predecessor), 9))
                .is_err()
        );
    }
}
