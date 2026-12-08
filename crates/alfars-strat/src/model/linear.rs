//! Reference model: LinearModel (Ridge via Gram + Cholesky, cr-l3-006 A-05/A-06).
//! Reference/validation implementation; production semantics per algo A-12.

use crate::error::StratError;
use crate::model::contract::{
    ModelContract, ModelFitInput, ModelInputSchema, ModelOutputKind, ModelOutputSchema,
    ModelPredictInput, ResourceDecl,
};
use crate::model::version::{ModelHyperparams, ModelParams, ModelSnapshot, ModelVersion};
use crate::signal::SignalValues;
use alfars_data::{ColumnSlice, PanelCore};
use ndarray::Array2;

pub struct LinearModel {
    schema: ModelInputSchema,
    resources: ResourceDecl,
    alpha: f64,
}

impl LinearModel {
    pub fn new(schema: ModelInputSchema, resources: ResourceDecl, alpha: f64) -> Self {
        Self {
            schema,
            resources,
            alpha,
        }
    }
}

fn panel_dims(panel: &PanelCore) -> Result<(usize, usize, usize), String> {
    let (features, days, assets) = panel.shape();
    if features == 0 {
        return Err("feature panel has no channels".into());
    }
    Ok((days, assets, features))
}

fn returns_from_slice(slice: &ColumnSlice, assets: usize) -> Result<Vec<f64>, String> {
    let values = slice
        .columns
        .first()
        .map(|(_, v)| v)
        .ok_or_else(|| "forward_returns has no columns".to_string())?;
    if values.len() != slice.rows.len() * assets {
        return Err("forward_returns length mismatch".into());
    }
    Ok(values.clone())
}

impl ModelContract for LinearModel {
    fn fit(&self, input: &ModelFitInput) -> Result<ModelSnapshot, StratError> {
        let (_, assets, features) =
            panel_dims(&input.features).map_err(|e| StratError::FitInput { detail: e })?;
        if features != self.schema.features.len() {
            return Err(StratError::FitInput {
                detail: "feature count does not match input schema".into(),
            });
        }
        let y = returns_from_slice(&input.forward_returns, assets)
            .map_err(|e| StratError::FitInput { detail: e })?;
        let p = features;
        let mut xtx = vec![0.0; p * p];
        let mut xty = vec![0.0; p];
        let mut clean = 0u64;
        let feature_channels: Vec<&[f64]> = (0..features)
            .map(|channel| {
                input
                    .features
                    .channel_values(channel)
                    .map_err(|error| StratError::FitInput {
                        detail: format!("feature channel unavailable: {error:?}"),
                    })
            })
            .collect::<Result<_, _>>()?;
        for d in 0..input.features.dates().len() {
            for a in 0..input.features.instruments().len() {
                let mut row = vec![0.0; p];
                let mut ok = true;
                for (f, channel) in feature_channels.iter().enumerate() {
                    let v = channel[d * assets + a];
                    row[f] = v;
                    ok &= v.is_finite();
                }
                let yy = y[d * assets + a];
                ok &= yy.is_finite();
                if !ok {
                    continue;
                }
                clean += 1;
                for i in 0..p {
                    for j in i..p {
                        let v = row[i] * row[j];
                        xtx[i * p + j] += v;
                        if j != i {
                            xtx[j * p + i] += v;
                        }
                    }
                    xty[i] += row[i] * yy;
                }
            }
        }
        if clean < p as u64 {
            return Err(StratError::FitInput {
                detail: "insufficient clean samples for linear model".into(),
            });
        }
        let mut a_mat = Array2::from_shape_vec((p, p), xtx).map_err(|e| StratError::FitInput {
            detail: format!("gram matrix shape mismatch: {e}"),
        })?;
        for i in 0..p {
            a_mat[[i, i]] += self.alpha + 1e-10;
        }
        let (a_slice, _) = a_mat.into_raw_vec_and_offset();
        let a_na = nalgebra::DMatrix::from_vec(p, p, a_slice);
        let b_na = nalgebra::DVector::from_vec(xty);
        let chol = nalgebra::linalg::Cholesky::new(a_na).ok_or_else(|| StratError::FitInput {
            detail: "gram matrix not positive definite".into(),
        })?;
        let w = chol.solve(&b_na);
        let weights: Vec<f64> = w.as_slice().to_vec();

        let mut hyper = ModelHyperparams::new();
        hyper.insert("alpha", serde_json::json!(self.alpha));
        let mut params = ModelParams::new();
        params.insert("weights", serde_json::json!(weights));
        Ok(ModelSnapshot::new(
            "dev",
            input.forward_returns.window,
            hyper,
            0,
            "nalgebra",
            params,
        ))
    }

    fn predict(
        &self,
        input: &ModelPredictInput,
        version: &ModelVersion,
    ) -> Result<SignalValues, StratError> {
        // A-01 causality invariant: inference window strictly later than
        // training window; overlap/reverse rejected (no lookahead).
        if input.window.start() <= version.snapshot.data_window.end() {
            return Err(StratError::Model {
                detail: format!(
                    "inference window {:?} must be strictly later than training window {:?}",
                    input.window, version.snapshot.data_window
                ),
            });
        }
        let (days, assets, features) =
            panel_dims(&input.features).map_err(|e| StratError::Model { detail: e })?;
        if features != self.schema.features.len() {
            return Err(StratError::Model {
                detail: "feature count does not match input schema".into(),
            });
        }
        let weights: Vec<f64> = version
            .snapshot
            .params
            .get("weights")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .ok_or_else(|| StratError::Model {
                detail: "weights missing from model version".into(),
            })?;
        if weights.len() != features {
            return Err(StratError::Model {
                detail: "weight count mismatch".into(),
            });
        }
        let cells = days * assets;
        let mut values = vec![f64::NAN; cells];
        let mut missing = vec![None; cells];
        let feature_channels: Vec<&[f64]> = (0..features)
            .map(|channel| {
                input
                    .features
                    .channel_values(channel)
                    .map_err(|error| StratError::Model {
                        detail: format!("feature channel unavailable: {error:?}"),
                    })
            })
            .collect::<Result<_, _>>()?;
        for d in 0..input.features.dates().len() {
            for a in 0..input.features.instruments().len() {
                let mut s = 0.0;
                let mut ok = true;
                for (f, channel) in feature_channels.iter().enumerate() {
                    let v = channel[d * assets + a];
                    if v.is_finite() {
                        s += v * weights[f];
                    } else {
                        ok = false;
                        break;
                    }
                }
                let i = d * assets + a;
                if ok {
                    values[i] = s;
                } else {
                    missing[i] = Some(alfars_contracts::market::missing::MissingReason::Missing);
                }
            }
        }
        Ok(SignalValues::new(
            input.features.dates().to_vec(),
            input.features.instruments().to_vec(),
            values,
            missing,
        )?)
    }

    fn input_schema(&self) -> &ModelInputSchema {
        &self.schema
    }

    fn output_schema(&self) -> &ModelOutputSchema {
        &ModelOutputSchema {
            kind: ModelOutputKind::Signal,
        }
    }

    fn resources(&self) -> &ResourceDecl {
        &self.resources
    }
}
