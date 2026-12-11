//! Durable multi-Book Portfolio/T4 orchestration (B22).

use std::io::{self, Write};

use serde::{Deserialize, Serialize};

use super::{AlfarsLab, GateKind, GateRequest, GateVerdict, LabError, PlanId};
use alfars_core::time::{ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx};
use alfars_data::legacy::execution::LegacyExecutionEnvExt;
use alfars_data::legacy::execution::portfolio_pricing::PortfolioSizingPriceProjection;
use alfars_executor::ExecutionBenchmark;
use alfars_persistence::{Checkpoint, CheckpointInsert, PersistenceError};
use alfars_portfolio::{
    PortfolioBookBinding, PortfolioBookBindingInit, PortfolioCommittedBookSource,
    PortfolioDependencyEdge, PortfolioDependencyRole, PortfolioError, PortfolioExecutionRecord,
    PortfolioPreparationRecord, PortfolioResourceInputs, PortfolioResourcePlan, PortfolioRunId,
    PortfolioRunRecord, PortfolioRunRequest, PortfolioTargetSnapshot, PreparedPortfolioRun,
    ResolvedPortfolioBook, build_portfolio_target, project_long_only_weights,
};

const OWNER_VERSION: u16 = 1;
const REQUEST_CODEC: &str = "alfars-portfolio-request-v1";
const TARGET_CODEC: &str = "alfars-portfolio-target-v1";
const MARKET_CHUNK_CODEC: &str = "alfars-portfolio-market-chunk-v1";
const MARKET_CODEC: &str = "alfars-portfolio-market-v1";
const PRICE_CODEC: &str = "alfars-portfolio-price-v1";
const RULE_CODEC: &str = "alfars-portfolio-rules-v1";
const PREPARATION_CODEC: &str = "alfars-portfolio-preparation-v1";
const EXECUTION_CODEC: &str = "alfars-portfolio-execution-v1";
const RUN_CODEC: &str = "alfars-portfolio-run-v1";
const OPT_RUN_CODEC: &str = "alfars-opt-run-v1";
const STRAT_RUN_CODEC: &str = "alfars-strat-run-v1";

pub fn portfolio_price_projection(
    request: &PortfolioRunRequest,
) -> Result<PortfolioSizingPriceProjection, LabError> {
    match request.execution().sizing_source() {
        alfars_portfolio::PortfolioSizingSourceDecl::PreviousSessionCloseV1 => {
            match request.execution().order_execution_model().benchmark {
                ExecutionBenchmark::CanonicalDailyVwap
                | ExecutionBenchmark::Open
                | ExecutionBenchmark::Close
                | ExecutionBenchmark::Vwap { .. }
                | ExecutionBenchmark::Twap { .. } => {
                    Ok(PortfolioSizingPriceProjection::PreviousSessionClose)
                }
            }
        }
        alfars_portfolio::PortfolioSizingSourceDecl::HistoricalReplayBenchmarkV1 => {
            match request.execution().order_execution_model().benchmark {
                ExecutionBenchmark::CanonicalDailyVwap => Ok(
                    PortfolioSizingPriceProjection::HistoricalReplayVolumeWeightedAll,
                ),
                ExecutionBenchmark::Open | ExecutionBenchmark::Close => Ok(
                    PortfolioSizingPriceProjection::HistoricalReplayWithoutVolumeObservation,
                ),
                ExecutionBenchmark::Vwap { start, end } => {
                    PortfolioSizingPriceProjection::historical_replay_volume_weighted_window(
                        start.0, end.0,
                    )
                    .map_err(LabError::Portfolio)
                }
                ExecutionBenchmark::Twap { .. } => {
                    Err(LabError::Portfolio(PortfolioError::UnsupportedCapability {
                        detail: "HistoricalReplayBenchmarkV1 + Twap requires a governed realized-price sampling rule"
                            .into(),
                    }))
                }
            }
        }
    }
}

#[derive(Serialize)]
#[serde(deny_unknown_fields)]
struct PortfolioOwnerEnvelopeRef<'a, T> {
    format: &'a str,
    version: u16,
    payload: &'a T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PortfolioOwnerEnvelope<T> {
    format: String,
    version: u16,
    payload: T,
}

#[derive(Deserialize)]
struct PortfolioRunBootstrapEnvelope<'a> {
    #[serde(borrow)]
    format: &'a str,
    version: u16,
    payload: PortfolioRunBootstrap,
}

#[derive(Deserialize)]
struct PortfolioRunBootstrap {
    request: PortfolioRunBootstrapRequest,
}

#[derive(Deserialize)]
struct PortfolioRunBootstrapRequest {
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
}

struct PortfolioOwnerLength(usize);

impl Write for PortfolioOwnerLength {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("Portfolio owner length overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn portfolio_owner_encoded_len<T: Serialize>(format: &str, value: &T) -> Result<usize, LabError> {
    let mut length = PortfolioOwnerLength(0);
    serde_json::to_writer(
        &mut length,
        &PortfolioOwnerEnvelopeRef {
            format,
            version: OWNER_VERSION,
            payload: value,
        },
    )
    .map_err(|error| LabError::Internal(format!("Portfolio owner sizing failed: {error}")))?;
    Ok(length.0)
}

fn put_portfolio_owner<T: Serialize>(
    lab: &AlfarsLab,
    key: String,
    format: &str,
    value: &T,
    maximum_bytes: usize,
) -> Result<usize, LabError> {
    let envelope = PortfolioOwnerEnvelopeRef {
        format,
        version: OWNER_VERSION,
        payload: value,
    };
    let encoded_len = portfolio_owner_encoded_len(format, value)?;
    if encoded_len > maximum_bytes {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: format!(
                "Portfolio owner requires {encoded_len} bytes, artifact cap is {maximum_bytes}"
            ),
        }));
    }
    let mut encoded = Vec::new();
    encoded.try_reserve_exact(encoded_len).map_err(|_| {
        LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: format!("unable to reserve {encoded_len} Portfolio owner bytes"),
        })
    })?;
    serde_json::to_writer(&mut encoded, &envelope)
        .map_err(|error| LabError::Internal(format!("Portfolio owner encode failed: {error}")))?;
    if encoded.len() != encoded_len {
        return Err(LabError::Internal(
            "Portfolio owner changed between sizing and encoding".into(),
        ));
    }
    lab.checkpoint_store()
        .insert_if_absent_owned_exact(Checkpoint::new(key), encoded)
        .map(|_: CheckpointInsert| encoded_len)
        .map_err(portfolio_checkpoint_error)
}

fn verify_portfolio_owner_exact<T: Serialize>(
    lab: &AlfarsLab,
    key: String,
    format: &str,
    value: &T,
    maximum_encoded_bytes: usize,
    maximum_task_bytes: usize,
    retained_bytes: usize,
) -> Result<usize, LabError> {
    let envelope = PortfolioOwnerEnvelopeRef {
        format,
        version: OWNER_VERSION,
        payload: value,
    };
    let encoded_len = portfolio_owner_encoded_len(format, value)?;
    if encoded_len > maximum_encoded_bytes {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: format!(
                "Portfolio owner requires {encoded_len} bytes, artifact cap is {maximum_encoded_bytes}"
            ),
        }));
    }
    let exact_peak = portfolio_checked_add(
        "Portfolio exact-checkpoint verification",
        &[retained_bytes, encoded_len],
    )?;
    if exact_peak > maximum_task_bytes {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: "Portfolio exact-checkpoint verification exceeds the task cap".into(),
        }));
    }
    let mut encoded = Vec::new();
    encoded.try_reserve_exact(encoded_len).map_err(|_| {
        LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: format!("unable to reserve {encoded_len} Portfolio verification bytes"),
        })
    })?;
    serde_json::to_writer(&mut encoded, &envelope).map_err(|error| {
        LabError::Internal(format!("Portfolio verification encode failed: {error}"))
    })?;
    if encoded.len() != encoded_len {
        return Err(LabError::Internal(
            "Portfolio owner changed between verification sizing and encoding".into(),
        ));
    }
    let checkpoint = Checkpoint::new(key);
    lab.checkpoint_store()
        .verify_exact(&checkpoint, &encoded)
        .map_err(|error| match error {
            PersistenceError::NotFound => {
                LabError::Portfolio(PortfolioError::MissingOwner { id: checkpoint.0 })
            }
            other => portfolio_checkpoint_error(other),
        })?;
    Ok(exact_peak)
}

fn load_portfolio_owner<T: serde::de::DeserializeOwned + Serialize>(
    lab: &AlfarsLab,
    key: String,
    expected_format: &str,
    maximum_encoded_bytes: usize,
    maximum_task_bytes: usize,
    retained_bytes: usize,
) -> Result<T, LabError> {
    let remaining = maximum_task_bytes
        .checked_sub(retained_bytes)
        .ok_or_else(|| {
            LabError::Portfolio(PortfolioError::ResourceLimit {
                detail: "Portfolio retained owners already exceed the task cap".into(),
            })
        })?;
    let bytes = lab
        .checkpoint_store()
        .load_bounded(
            &Checkpoint::new(key.clone()),
            maximum_encoded_bytes.min(remaining),
        )
        .map_err(|error| match error {
            PersistenceError::NotFound => {
                LabError::Portfolio(PortfolioError::MissingOwner { id: key.clone() })
            }
            other => portfolio_checkpoint_error(other),
        })?;
    decode_portfolio_owner_bytes(bytes, expected_format, maximum_task_bytes, retained_bytes)
}

fn decode_portfolio_owner_bytes<T: serde::de::DeserializeOwned + Serialize>(
    bytes: Vec<u8>,
    expected_format: &str,
    maximum_task_bytes: usize,
    retained_bytes: usize,
) -> Result<T, LabError> {
    let decoded_upper_bound = bytes
        .len()
        .checked_mul(16)
        .and_then(|value| value.checked_add(std::mem::size_of::<T>()))
        .ok_or_else(|| {
            LabError::Portfolio(PortfolioError::ResourceLimit {
                detail: "Portfolio decoded-owner upper bound overflow".into(),
            })
        })?;
    let predecode_peak = portfolio_checked_add(
        "Portfolio pre-decode peak",
        &[retained_bytes, bytes.len(), decoded_upper_bound],
    )?;
    if predecode_peak > maximum_task_bytes {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: "Portfolio pre-decode peak exceeds the task cap".into(),
        }));
    }
    let envelope: PortfolioOwnerEnvelope<T> = serde_json::from_slice(&bytes).map_err(|error| {
        let detail = error.to_string();
        if detail.contains("resource limit:") {
            LabError::Portfolio(PortfolioError::ResourceLimit {
                detail: format!("Portfolio owner decode failed: {detail}"),
            })
        } else {
            LabError::Portfolio(PortfolioError::UnsupportedFormat {
                found: "non-JSON-or-legacy Portfolio owner".into(),
            })
        }
    })?;
    if envelope.format != expected_format || envelope.version != OWNER_VERSION {
        return Err(LabError::Portfolio(PortfolioError::UnsupportedFormat {
            found: format!("{}@{}", envelope.format, envelope.version),
        }));
    }
    let decoded_bytes = portfolio_live_bytes("Portfolio decoded owner", &envelope.payload)?;
    if decoded_bytes > decoded_upper_bound {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: "Portfolio decoded owner exceeds its preflight bound".into(),
        }));
    }
    Ok(envelope.payload)
}

fn load_portfolio_run_owner(
    lab: &AlfarsLab,
    id: &PortfolioRunId,
    retained_bytes: usize,
) -> Result<PortfolioRunRecord, LabError> {
    let key = format!("lab.portfolio.run.{}", id.as_str());
    let checkpoint = Checkpoint::new(key.clone());
    let bytes = lab
        .checkpoint_store()
        .load_bounded_with(&checkpoint, |stored| {
            let bootstrap: PortfolioRunBootstrapEnvelope<'_> = serde_json::from_slice(stored)
                .map_err(|error| {
                    PersistenceError::Integrity(format!(
                        "Portfolio run bootstrap decode failed: {error}"
                    ))
                })?;
            let artifact_cap = bootstrap.payload.request.max_artifact_bytes;
            let task_cap = bootstrap.payload.request.max_task_allocation_bytes;
            if bootstrap.format != RUN_CODEC
                || bootstrap.version != OWNER_VERSION
                || artifact_cap == 0
                || task_cap == 0
            {
                return Err(PersistenceError::Integrity(
                    "Portfolio run bootstrap format/cap is invalid".into(),
                ));
            }
            let available = task_cap.checked_sub(retained_bytes).ok_or_else(|| {
                PersistenceError::LimitExceeded(
                    "Portfolio retained owners already exceed the run task cap".into(),
                )
            })?;
            Ok(artifact_cap.min(available))
        })
        .map_err(|error| match error {
            PersistenceError::NotFound => {
                LabError::Portfolio(PortfolioError::MissingOwner { id: key.clone() })
            }
            PersistenceError::Integrity(_) => {
                LabError::Portfolio(PortfolioError::UnsupportedFormat {
                    found: "malformed Portfolio run bootstrap".into(),
                })
            }
            other => portfolio_checkpoint_error(other),
        })?;
    let bootstrap: PortfolioRunBootstrapEnvelope<'_> =
        serde_json::from_slice(&bytes).map_err(|_| {
            LabError::Portfolio(PortfolioError::UnsupportedFormat {
                found: "non-JSON-or-legacy Portfolio run".into(),
            })
        })?;
    let task_cap = bootstrap.payload.request.max_task_allocation_bytes;
    decode_portfolio_owner_bytes(bytes, RUN_CODEC, task_cap, retained_bytes)
}

fn portfolio_checkpoint_error(error: PersistenceError) -> LabError {
    AlfarsLab::map_persistence_error(error, |error| match error {
        PersistenceError::Conflict(detail) | PersistenceError::Collision(detail) => {
            LabError::Portfolio(PortfolioError::OwnerConflict { detail })
        }
        PersistenceError::LimitExceeded(detail) => {
            LabError::Portfolio(PortfolioError::ResourceLimit { detail })
        }
        other => LabError::Internal(format!("Portfolio checkpoint operation failed: {other}")),
    })
}

fn portfolio_error_from_lab(error: LabError) -> PortfolioError {
    match error {
        LabError::Portfolio(error) => error,
        LabError::ResourceLimit { detail } => PortfolioError::ResourceLimit { detail },
        LabError::UnsupportedFormat { found } => PortfolioError::UnsupportedFormat { found },
        other => PortfolioError::Internal {
            reason: format!("Portfolio chunk publication failed: {other}"),
        },
    }
}

fn publish_portfolio_market_chunk(
    lab: &AlfarsLab,
    request: &PortfolioRunRequest,
    chunk: &alfars_data::legacy::execution::lob_replay::PortfolioMarketEventChunk,
) -> Result<alfars_data::legacy::execution::lob_replay::PortfolioChunkPublication, PortfolioError> {
    let chunk_live = chunk.allocation_live_bytes()?;
    let encoded_bytes =
        portfolio_owner_encoded_len(MARKET_CHUNK_CODEC, chunk).map_err(portfolio_error_from_lab)?;
    let publication_peak_bytes = portfolio_checked_add(
        "Portfolio chunk publication peak",
        &[chunk_live, encoded_bytes],
    )
    .map_err(portfolio_error_from_lab)?;
    if publication_peak_bytes > request.max_task_allocation_bytes() {
        return Err(PortfolioError::ResourceLimit {
            detail: "Portfolio chunk publication peak exceeds the task cap".into(),
        });
    }
    let persisted = put_portfolio_owner(
        lab,
        format!("lab.portfolio.market-chunk.{}", chunk.id().as_str()),
        MARKET_CHUNK_CODEC,
        chunk,
        request.max_artifact_bytes(),
    )
    .map_err(portfolio_error_from_lab)?;
    if persisted != encoded_bytes {
        return Err(PortfolioError::Internal {
            reason: "Portfolio chunk publication length changed after preflight".into(),
        });
    }
    Ok(
        alfars_data::legacy::execution::lob_replay::PortfolioChunkPublication {
            encoded_bytes,
            publication_peak_bytes,
        },
    )
}

fn load_portfolio_market_chunk(
    lab: &AlfarsLab,
    expected: &alfars_data::legacy::execution::lob_replay::PortfolioMarketChunkRef,
    maximum_encoded_bytes: usize,
    maximum_task_bytes: usize,
    retained_bytes: usize,
) -> Result<alfars_data::legacy::execution::lob_replay::PortfolioMarketEventChunk, PortfolioError> {
    let chunk: alfars_data::legacy::execution::lob_replay::PortfolioMarketEventChunk =
        load_portfolio_owner(
            lab,
            format!("lab.portfolio.market-chunk.{}", expected.id.as_str()),
            MARKET_CHUNK_CODEC,
            maximum_encoded_bytes,
            maximum_task_bytes,
            retained_bytes,
        )
        .map_err(portfolio_error_from_lab)?;
    if chunk.as_ref() != *expected {
        return Err(PortfolioError::OwnerConflict {
            detail: "committed Portfolio market chunk differs from the manifest".into(),
        });
    }
    Ok(chunk)
}

pub struct ResolvedPortfolioPreparationInputs {
    pub target: PortfolioTargetSnapshot,
    pub market: alfars_data::legacy::execution::lob_replay::CapturedPortfolioMarketReplay,
    pub price: alfars_data::legacy::execution::portfolio_pricing::PortfolioPriceSnapshot,
    pub rules: alfars_data::legacy::execution::execution_rules::PortfolioRuleSnapshot,
}

pub struct ReopenedPortfolioPreparation {
    pub request: PortfolioRunRequest,
    pub resolved: ResolvedPortfolioPreparationInputs,
    pub preparation: PortfolioPreparationRecord,
}

fn portfolio_live_bytes<T: Serialize>(label: &str, value: &T) -> Result<usize, LabError> {
    alfars_core::codec::canonical_json::canonical_json_exact_len(value).map_err(|error| {
        LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: format!("{label} live-byte accounting failed: {error}"),
        })
    })
}

fn portfolio_checked_add(label: &str, values: &[usize]) -> Result<usize, LabError> {
    values.iter().try_fold(0usize, |sum, value| {
        sum.checked_add(*value).ok_or_else(|| {
            LabError::Portfolio(PortfolioError::ResourceLimit {
                detail: format!("{label} resource arithmetic overflow"),
            })
        })
    })
}

fn portfolio_bounded_add(
    label: &str,
    values: &[usize],
    task_cap: usize,
) -> Result<usize, LabError> {
    let total = portfolio_checked_add(label, values)?;
    if total > task_cap {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: format!("{label} exceeds the task cap"),
        }));
    }
    Ok(total)
}

fn portfolio_checked_product(label: &str, left: usize, right: usize) -> Result<usize, LabError> {
    left.checked_mul(right).ok_or_else(|| {
        LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: format!("{label} resource arithmetic overflow"),
        })
    })
}

fn retain_portfolio_owner<T: Serialize>(
    retained_bytes: &mut usize,
    task_cap: usize,
    label: &str,
    value: &T,
) -> Result<(), LabError> {
    *retained_bytes = portfolio_checked_add(
        "Portfolio retained owner",
        &[*retained_bytes, portfolio_live_bytes(label, value)?],
    )?;
    if *retained_bytes > task_cap {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: format!("{label} makes retained Portfolio owners exceed the task cap"),
        }));
    }
    Ok(())
}

fn portfolio_preparation_record(
    request: &PortfolioRunRequest,
    resolved: &ResolvedPortfolioPreparationInputs,
) -> Result<PortfolioPreparationRecord, LabError> {
    request.validate().map_err(LabError::Portfolio)?;
    resolved
        .target
        .validate_owner()
        .map_err(LabError::Portfolio)?;
    resolved
        .market
        .snapshot
        .validate_owner()
        .map_err(LabError::Portfolio)?;
    resolved
        .price
        .validate_owner()
        .map_err(LabError::Portfolio)?;
    resolved
        .rules
        .validate_owner()
        .map_err(LabError::Portfolio)?;

    let request_fingerprint = request
        .deterministic_fingerprint()
        .map_err(LabError::Portfolio)?;
    let input_binding_fingerprints = resolved
        .target
        .input_binding_fingerprints()
        .map_err(LabError::Portfolio)?;
    let mut unique_strat_runs = Vec::<&str>::new();
    unique_strat_runs
        .try_reserve_exact(resolved.target.input_binding_count())
        .map_err(|_| {
            LabError::Portfolio(PortfolioError::ResourceLimit {
                detail: "unable to reserve Portfolio Strat dependency roster".into(),
            })
        })?;
    for binding in resolved.target.input_bindings() {
        if !unique_strat_runs.contains(&binding.strat_run_id()) {
            unique_strat_runs.push(binding.strat_run_id());
        }
    }
    let dependency_edges = portfolio_checked_add(
        "Portfolio dependency-edge count",
        &[
            6,
            resolved.market.snapshot.chunks().len(),
            resolved.target.input_binding_count(),
            unique_strat_runs.len(),
        ],
    )?;
    if dependency_edges > request.max_dependency_edges() {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: "Portfolio dependency-edge count exceeds the request cap".into(),
        }));
    }

    let release_schedule_cells = portfolio_checked_product(
        "Portfolio release schedule",
        resolved.target.dates().len(),
        resolved.target.instruments().len(),
    )?;
    if release_schedule_cells > request.max_release_schedule_cells() {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: "Portfolio release schedule exceeds the request cap".into(),
        }));
    }

    let mut largest_encoded_checkpoint_bytes = 0usize;
    let mut largest_decoded_checkpoint_bytes = 0usize;
    macro_rules! measure_owner {
        ($format:expr, $value:expr, $label:expr) => {{
            largest_encoded_checkpoint_bytes =
                largest_encoded_checkpoint_bytes.max(portfolio_owner_encoded_len($format, $value)?);
            largest_decoded_checkpoint_bytes =
                largest_decoded_checkpoint_bytes.max(portfolio_live_bytes($label, $value)?);
        }};
    }
    measure_owner!(REQUEST_CODEC, request, "Portfolio request");
    measure_owner!(TARGET_CODEC, &resolved.target, "Portfolio target");
    largest_encoded_checkpoint_bytes = largest_encoded_checkpoint_bytes
        .max(resolved.market.resources.largest_chunk_encoded_bytes());
    largest_decoded_checkpoint_bytes =
        largest_decoded_checkpoint_bytes.max(resolved.market.resources.largest_chunk_live_bytes());
    measure_owner!(
        MARKET_CODEC,
        &resolved.market.snapshot,
        "Portfolio market manifest"
    );
    measure_owner!(PRICE_CODEC, &resolved.price, "Portfolio price snapshot");
    measure_owner!(RULE_CODEC, &resolved.rules, "Portfolio rule snapshot");

    let target_peak_bytes = portfolio_live_bytes(
        "Portfolio target phase",
        &(request, &resolved.target, &input_binding_fingerprints),
    )?;
    let retained_data_owner_bytes = portfolio_live_bytes(
        "Portfolio retained Data owners",
        &(
            request,
            &resolved.target,
            &resolved.market.snapshot,
            &resolved.market.mark_sessions,
            &resolved.price,
            &resolved.rules,
        ),
    )?;
    let minimum_replay_capture_peak = resolved
        .market
        .resources
        .largest_source_batch_live_bytes()
        .max(
            resolved
                .market
                .resources
                .largest_chunk_publication_peak_bytes(),
        );
    let data_capture_peak_bytes = if let Some(reopened_peak) =
        resolved.market.resources.reopened_data_capture_peak_bytes()
    {
        if reopened_peak < retained_data_owner_bytes || reopened_peak < minimum_replay_capture_peak
        {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "committed Portfolio capture peak is smaller than its validated carriers"
                    .into(),
            }));
        }
        reopened_peak
    } else {
        let replay_capture_peak = resolved.market.resources.replay_capture_peak_bytes();
        let price_build_peak = resolved.market.resources.price_build_peak_bytes();
        let rule_build_peak = resolved.market.resources.rule_build_peak_bytes();
        if replay_capture_peak < minimum_replay_capture_peak
            || price_build_peak == 0
            || rule_build_peak == 0
        {
            return Err(LabError::Portfolio(PortfolioError::Internal {
                reason: "Portfolio capture phase accounting is incomplete".into(),
            }));
        }
        retained_data_owner_bytes
            .max(replay_capture_peak)
            .max(price_build_peak)
            .max(rule_build_peak)
    };
    let order_bytes = portfolio_checked_product(
        "Portfolio order capacity",
        request.max_orders(),
        std::mem::size_of::<alfars_portfolio::PortfolioOrderRecord>() + 5 * 64,
    )?;
    let fill_bytes = portfolio_checked_product(
        "Portfolio fill capacity",
        request.max_fills(),
        std::mem::size_of::<alfars_portfolio::PortfolioFillRecord>() + 3 * 64,
    )?;
    let target_position_bytes = portfolio_checked_product(
        "Portfolio target-position capacity",
        request.max_target_cells(),
        std::mem::size_of::<alfars_portfolio::PortfolioTargetPositionRecord>() + 3 * 64,
    )?;
    let daily_bytes = portfolio_checked_product(
        "Portfolio daily capacity",
        resolved.price.mark_session_count(),
        std::mem::size_of::<alfars_portfolio::PortfolioDailySnapshot>()
            + portfolio_checked_product(
                "Portfolio daily position capacity",
                resolved.target.instruments().len(),
                2 * std::mem::size_of::<(alfars_core::ids::InstrumentId, u64)>(),
            )?,
    )?;
    let retained_result_bytes = portfolio_checked_add(
        "Portfolio retained result",
        &[target_position_bytes, order_bytes, fill_bytes, daily_bytes],
    )?;
    let execution_peak_bytes = portfolio_checked_add(
        "Portfolio execution peak",
        &[
            data_capture_peak_bytes,
            retained_result_bytes,
            largest_decoded_checkpoint_bytes,
        ],
    )?;
    let restart_peak_bytes = portfolio_checked_add(
        "Portfolio restart peak",
        &[
            data_capture_peak_bytes,
            retained_result_bytes,
            largest_encoded_checkpoint_bytes,
            largest_decoded_checkpoint_bytes,
        ],
    )?;

    let base_inputs = PortfolioResourceInputs {
        sleeves: request.sleeves().len(),
        input_books: resolved.target.input_binding_count(),
        rebalance_dates: resolved.target.dates().len(),
        assets: resolved.target.instruments().len(),
        target_cells: resolved.target.weights().len(),
        reconstruction_segments: resolved.market.snapshot.reconstruction_segment_count(),
        market_events: resolved.market.snapshot.event_count(),
        event_chunks: resolved.market.snapshot.chunks().len(),
        book_levels: request.max_book_levels(),
        reconciliation_snapshots: resolved.market.snapshot.reconciliation_snapshot_count(),
        sizing_price_cells: resolved.price.target_cell_count(),
        mark_sessions: resolved.price.mark_session_count(),
        mark_price_cells: resolved.price.mark_cell_count(),
        release_schedule_cells,
        orders: request.max_orders(),
        fills: request.max_fills(),
        dependency_edges,
        largest_encoded_checkpoint_bytes,
        largest_decoded_checkpoint_bytes,
        opt_replay_peak_bytes: target_peak_bytes,
        target_peak_bytes,
        data_capture_peak_bytes,
        execution_peak_bytes,
        restart_peak_bytes,
        retained_result_bytes,
        encoder_scratch_bytes: largest_encoded_checkpoint_bytes,
        max_task_allocation_bytes: request.max_task_allocation_bytes(),
    };

    let mut inputs = base_inputs;
    for _ in 0..4 {
        let resource_plan =
            PortfolioResourcePlan::from_inputs(inputs).map_err(LabError::Portfolio)?;
        let preparation = PortfolioPreparationRecord::new(
            request_fingerprint.clone(),
            resolved.target.id().clone(),
            resolved.target.deterministic_fingerprint().to_string(),
            resolved.market.snapshot.id().clone(),
            resolved
                .market
                .snapshot
                .deterministic_fingerprint()
                .to_string(),
            resolved.price.id().clone(),
            resolved.price.deterministic_fingerprint().to_string(),
            resolved.rules.id().clone(),
            resolved.rules.deterministic_fingerprint().to_string(),
            resource_plan,
            input_binding_fingerprints.clone(),
        )
        .map_err(LabError::Portfolio)?;
        let encoded = portfolio_owner_encoded_len(PREPARATION_CODEC, &preparation)?;
        let decoded = portfolio_live_bytes("Portfolio preparation", &preparation)?;
        if encoded <= inputs.largest_encoded_checkpoint_bytes
            && decoded <= inputs.largest_decoded_checkpoint_bytes
        {
            return Ok(preparation);
        }
        inputs.largest_encoded_checkpoint_bytes =
            inputs.largest_encoded_checkpoint_bytes.max(encoded);
        inputs.largest_decoded_checkpoint_bytes =
            inputs.largest_decoded_checkpoint_bytes.max(decoded);
        inputs.encoder_scratch_bytes = inputs.largest_encoded_checkpoint_bytes;
        inputs.restart_peak_bytes = portfolio_checked_add(
            "Portfolio preparation restart peak",
            &[
                restart_peak_bytes,
                inputs.largest_encoded_checkpoint_bytes,
                inputs.largest_decoded_checkpoint_bytes,
            ],
        )?;
    }
    Err(LabError::Internal(
        "Portfolio preparation resource fixed point did not converge".into(),
    ))
}

fn portfolio_owned_string(value: &str, label: &str) -> Result<String, LabError> {
    let mut owned = String::new();
    owned.try_reserve_exact(value.len()).map_err(|_| {
        LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: format!("unable to reserve Portfolio {label}"),
        })
    })?;
    owned.push_str(value);
    Ok(owned)
}

fn push_portfolio_dependency_edge(
    edges: &mut Vec<PortfolioDependencyEdge>,
    semantic_commitment: &str,
    role: PortfolioDependencyRole,
    to_kind: &str,
    to_id: &str,
    to_fingerprint: &str,
) -> Result<(), LabError> {
    let ordinal = u32::try_from(edges.len()).map_err(|_| {
        LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: "Portfolio dependency-edge ordinal exceeds u32".into(),
        })
    })?;
    edges.push(
        PortfolioDependencyEdge::new(
            portfolio_owned_string(semantic_commitment, "edge source")?,
            ordinal,
            role,
            portfolio_owned_string(to_kind, "edge kind")?,
            portfolio_owned_string(to_id, "edge target id")?,
            portfolio_owned_string(to_fingerprint, "edge target fingerprint")?,
        )
        .map_err(LabError::Portfolio)?,
    );
    Ok(())
}

fn exact_portfolio_dependency_edges(
    request: &PortfolioRunRequest,
    resolved: &ResolvedPortfolioPreparationInputs,
    preparation: &PortfolioPreparationRecord,
    execution: &PortfolioExecutionRecord,
) -> Result<Vec<PortfolioDependencyEdge>, LabError> {
    let semantic_commitment = PortfolioRunRecord::semantic_commitment_for(
        preparation,
        request,
        &resolved.target,
        execution,
    )
    .map_err(LabError::Portfolio)?;
    let expected_edges = preparation.resource_plan().dependency_edges();
    if expected_edges > request.max_dependency_edges() {
        return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: "Portfolio dependency-edge roster exceeds the request cap".into(),
        }));
    }
    let mut edges = Vec::new();
    edges.try_reserve_exact(expected_edges).map_err(|_| {
        LabError::Portfolio(PortfolioError::ResourceLimit {
            detail: "unable to reserve exact Portfolio dependency-edge roster".into(),
        })
    })?;

    let request_fingerprint = request
        .deterministic_fingerprint()
        .map_err(LabError::Portfolio)?;
    push_portfolio_dependency_edge(
        &mut edges,
        &semantic_commitment,
        PortfolioDependencyRole::Request,
        REQUEST_CODEC,
        &request_fingerprint,
        &request_fingerprint,
    )?;
    push_portfolio_dependency_edge(
        &mut edges,
        &semantic_commitment,
        PortfolioDependencyRole::Target,
        TARGET_CODEC,
        resolved.target.id().as_str(),
        resolved.target.deterministic_fingerprint(),
    )?;
    push_portfolio_dependency_edge(
        &mut edges,
        &semantic_commitment,
        PortfolioDependencyRole::MarketReplay,
        MARKET_CODEC,
        resolved.market.snapshot.id().as_str(),
        resolved.market.snapshot.deterministic_fingerprint(),
    )?;
    for chunk in resolved.market.snapshot.chunks() {
        push_portfolio_dependency_edge(
            &mut edges,
            &semantic_commitment,
            PortfolioDependencyRole::MarketChunk,
            MARKET_CHUNK_CODEC,
            chunk.id.as_str(),
            &chunk.deterministic_fingerprint,
        )?;
    }
    push_portfolio_dependency_edge(
        &mut edges,
        &semantic_commitment,
        PortfolioDependencyRole::PriceSnapshot,
        PRICE_CODEC,
        resolved.price.id().as_str(),
        resolved.price.deterministic_fingerprint(),
    )?;
    push_portfolio_dependency_edge(
        &mut edges,
        &semantic_commitment,
        PortfolioDependencyRole::RuleSnapshot,
        RULE_CODEC,
        resolved.rules.id().as_str(),
        resolved.rules.deterministic_fingerprint(),
    )?;
    for binding in resolved.target.input_bindings() {
        push_portfolio_dependency_edge(
            &mut edges,
            &semantic_commitment,
            PortfolioDependencyRole::InputOptRun,
            OPT_RUN_CODEC,
            binding.opt_run_id().as_str(),
            binding.opt_run_id().as_str(),
        )?;
    }
    for (index, binding) in resolved.target.input_bindings().iter().enumerate() {
        if resolved.target.input_bindings()[..index]
            .iter()
            .any(|prior| prior.strat_run_id() == binding.strat_run_id())
        {
            continue;
        }
        push_portfolio_dependency_edge(
            &mut edges,
            &semantic_commitment,
            PortfolioDependencyRole::InputStratRun,
            STRAT_RUN_CODEC,
            binding.strat_run_id(),
            binding.strat_run_id(),
        )?;
    }
    push_portfolio_dependency_edge(
        &mut edges,
        &semantic_commitment,
        PortfolioDependencyRole::Execution,
        EXECUTION_CODEC,
        execution.id().as_str(),
        execution.deterministic_fingerprint(),
    )?;
    if edges.len() != expected_edges {
        return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
            detail: "Portfolio dependency-edge roster differs from its resource plan".into(),
        }));
    }
    Ok(edges)
}

impl AlfarsLab {
    pub fn prepare_portfolio(
        &mut self,
        request: PortfolioRunRequest,
    ) -> Result<PreparedPortfolioRun, LabError> {
        request.validate().map_err(LabError::Portfolio)?;
        let request_fingerprint = request
            .deterministic_fingerprint()
            .map_err(LabError::Portfolio)?;
        let resolved = self.resolve_portfolio_preparation_inputs(&request)?;
        let preparation = portfolio_preparation_record(&request, &resolved)?;
        let artifact_cap = request.max_artifact_bytes();

        put_portfolio_owner(
            self,
            format!("lab.portfolio.request.{request_fingerprint}"),
            REQUEST_CODEC,
            &request,
            artifact_cap,
        )?;
        put_portfolio_owner(
            self,
            format!("lab.portfolio.target.{}", resolved.target.id().as_str()),
            TARGET_CODEC,
            &resolved.target,
            artifact_cap,
        )?;
        put_portfolio_owner(
            self,
            format!(
                "lab.portfolio.market.{}",
                resolved.market.snapshot.id().as_str()
            ),
            MARKET_CODEC,
            &resolved.market.snapshot,
            artifact_cap,
        )?;
        put_portfolio_owner(
            self,
            format!("lab.portfolio.price.{}", resolved.price.id().as_str()),
            PRICE_CODEC,
            &resolved.price,
            artifact_cap,
        )?;
        put_portfolio_owner(
            self,
            format!("lab.portfolio.rules.{}", resolved.rules.id().as_str()),
            RULE_CODEC,
            &resolved.rules,
            artifact_cap,
        )?;
        put_portfolio_owner(
            self,
            format!("lab.portfolio.preparation.{}", preparation.id().as_str()),
            PREPARATION_CODEC,
            &preparation,
            artifact_cap,
        )?;
        Ok(PreparedPortfolioRun::new(preparation))
    }

    pub fn complete_portfolio(
        &mut self,
        prepared: PreparedPortfolioRun,
    ) -> Result<PortfolioRunRecord, LabError> {
        let id = {
            let preparation = prepared.into_preparation().map_err(LabError::Portfolio)?;
            let task_cap = preparation.resource_plan().max_task_allocation_bytes();
            let owner_cap = preparation
                .resource_plan()
                .largest_encoded_checkpoint_bytes();
            let preparation_bytes =
                portfolio_live_bytes("Portfolio prepared capability", &preparation)?;
            verify_portfolio_owner_exact(
                self,
                format!("lab.portfolio.preparation.{}", preparation.id().as_str()),
                PREPARATION_CODEC,
                &preparation,
                owner_cap,
                task_cap,
                preparation_bytes,
            )?;

            let reopened = self.reopen_portfolio_preparation(preparation, 0)?;
            let artifact_cap = reopened.request.max_artifact_bytes();
            let execution = alfars_executor::portfolio_t4::execute_portfolio_t4(
                &reopened.request,
                &reopened.preparation,
                &reopened.resolved.target,
                &reopened.resolved.market,
                &reopened.resolved.price,
                &reopened.resolved.rules,
                |expected| load_portfolio_market_chunk(self, expected, artifact_cap, task_cap, 0),
            )
            .map_err(LabError::Portfolio)?;
            put_portfolio_owner(
                self,
                format!("lab.portfolio.execution.{}", execution.id().as_str()),
                EXECUTION_CODEC,
                &execution,
                artifact_cap,
            )?;

            let dependency_edges = exact_portfolio_dependency_edges(
                &reopened.request,
                &reopened.resolved,
                &reopened.preparation,
                &execution,
            )?;
            let root = PortfolioRunRecord::new(
                &reopened.preparation,
                reopened.request,
                reopened.resolved.target,
                execution,
                dependency_edges,
            )
            .map_err(LabError::Portfolio)?;
            let id = root.id().clone();
            let completion_peak_bytes = portfolio_live_bytes(
                "Portfolio completion root peak",
                &(
                    &id,
                    &reopened.preparation,
                    &reopened.resolved.market.snapshot,
                    &reopened.resolved.market.mark_sessions,
                    &reopened.resolved.price,
                    &reopened.resolved.rules,
                    &root,
                ),
            )?;
            if completion_peak_bytes > task_cap {
                return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
                    detail: "Portfolio completion root peak exceeds the task cap".into(),
                }));
            }
            put_portfolio_owner(
                self,
                format!("lab.portfolio.run.{}", root.id().as_str()),
                RUN_CODEC,
                &root,
                artifact_cap,
            )?;
            id
        };
        self.get_portfolio(&id)
    }

    pub fn get_portfolio(&self, id: &PortfolioRunId) -> Result<PortfolioRunRecord, LabError> {
        let committed_root = load_portfolio_run_owner(self, id, 0)?;
        committed_root
            .validate_owner()
            .map_err(LabError::Portfolio)?;
        if committed_root.id() != id {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "Portfolio run key/id mismatch".into(),
            }));
        }
        let artifact_cap = committed_root.request().max_artifact_bytes();
        let task_cap = committed_root.request().max_task_allocation_bytes();
        let preparation_id = committed_root.preparation_id().clone();
        let execution_id = committed_root.execution_id().clone();
        let restart_join_bytes = portfolio_live_bytes(
            "Portfolio restart identity join",
            &(&preparation_id, &execution_id),
        )?;
        if restart_join_bytes > task_cap {
            return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
                detail: "Portfolio restart identity join exceeds the task cap".into(),
            }));
        }
        drop(committed_root);

        let preparation: PortfolioPreparationRecord = load_portfolio_owner(
            self,
            format!("lab.portfolio.preparation.{}", preparation_id.as_str()),
            PREPARATION_CODEC,
            artifact_cap,
            task_cap,
            restart_join_bytes,
        )?;
        preparation.validate_owner().map_err(LabError::Portfolio)?;
        if preparation.id() != &preparation_id {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "Portfolio root preparation key/id mismatch".into(),
            }));
        }
        drop(preparation_id);

        let execution_join_bytes =
            portfolio_live_bytes("Portfolio execution identity join", &execution_id)?;
        let reopened = self.reopen_portfolio_preparation(preparation, execution_join_bytes)?;
        let recomputed_root = {
            let ReopenedPortfolioPreparation {
                request,
                resolved,
                preparation,
            } = reopened;
            let ResolvedPortfolioPreparationInputs {
                target,
                market,
                price,
                rules,
            } = resolved;
            let endpoint_bytes = portfolio_live_bytes(
                "Portfolio restart endpoints",
                &(
                    &request,
                    &preparation,
                    &target,
                    &market.snapshot,
                    &market.mark_sessions,
                    &price,
                    &rules,
                ),
            )?;
            let retained_endpoint_bytes = portfolio_bounded_add(
                "Portfolio restart endpoint liveness",
                &[execution_join_bytes, endpoint_bytes],
                task_cap,
            )?;
            let recomputed_execution = alfars_executor::portfolio_t4::execute_portfolio_t4(
                &request,
                &preparation,
                &target,
                &market,
                &price,
                &rules,
                |expected| load_portfolio_market_chunk(self, expected, artifact_cap, task_cap, 0),
            )
            .map_err(LabError::Portfolio)?;
            recomputed_execution
                .validate_for_request(&request)
                .map_err(LabError::Portfolio)?;
            if recomputed_execution.id() != &execution_id {
                return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                    detail: "Portfolio execution does not recompute to the committed identity"
                        .into(),
                }));
            }
            let execution_bytes =
                portfolio_live_bytes("Portfolio recomputed execution", &recomputed_execution)?;
            let retained_execution_bytes = portfolio_bounded_add(
                "Portfolio restart execution liveness",
                &[retained_endpoint_bytes, execution_bytes],
                task_cap,
            )?;
            verify_portfolio_owner_exact(
                self,
                format!("lab.portfolio.execution.{}", execution_id.as_str()),
                EXECUTION_CODEC,
                &recomputed_execution,
                artifact_cap,
                task_cap,
                retained_execution_bytes,
            )?;

            let resolved = ResolvedPortfolioPreparationInputs {
                target,
                market,
                price,
                rules,
            };
            let dependency_edges = exact_portfolio_dependency_edges(
                &request,
                &resolved,
                &preparation,
                &recomputed_execution,
            )?;
            let dependency_bytes =
                portfolio_live_bytes("Portfolio restart dependency edges", &dependency_edges)?;
            portfolio_bounded_add(
                "Portfolio restart root inputs",
                &[retained_execution_bytes, dependency_bytes],
                task_cap,
            )?;
            let root = PortfolioRunRecord::new(
                &preparation,
                request,
                resolved.target,
                recomputed_execution,
                dependency_edges,
            )
            .map_err(LabError::Portfolio)?;
            if root.id() != id {
                return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                    detail: "Portfolio root does not recompute from committed endpoints".into(),
                }));
            }
            let root_peak_bytes = portfolio_live_bytes(
                "Portfolio recomputed root peak",
                &(
                    &execution_id,
                    &preparation,
                    &resolved.market.snapshot,
                    &resolved.market.mark_sessions,
                    &resolved.price,
                    &resolved.rules,
                    &root,
                ),
            )?;
            if root_peak_bytes > task_cap {
                return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
                    detail: "Portfolio recomputed root peak exceeds the task cap".into(),
                }));
            }
            root
        };
        drop(execution_id);
        Ok(recomputed_root)
    }

    /// Project one already-computed T4 target row into the durable paper-plan
    /// form. This method validates the complete owner graph and copies the
    /// executor-owned share/value projection; it performs no portfolio sizing.
    pub fn refresh_portfolio(
        &mut self,
        id: &PortfolioRunId,
        at: Timestamp,
    ) -> Result<PlanId, LabError> {
        self.ensure_role("refresh")?;
        let gate = self.gate(&GateRequest {
            kind: GateKind::SubmitGate,
            inputs: vec![id.as_str().to_string()],
        });
        if let GateVerdict::Block { reason } = gate.verdict {
            return Err(LabError::GateBlocked { reason });
        }

        let root = self.get_portfolio(id)?;
        let target = root.target().ok_or_else(|| {
            LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "validated Portfolio root has no resolved target".into(),
            })
        })?;
        let execution = root.execution().ok_or_else(|| {
            LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "validated Portfolio root has no resolved execution".into(),
            })
        })?;
        let target_ordinal = target.dates().binary_search(&at).map_err(|_| {
            LabError::Portfolio(PortfolioError::SourceMismatch {
                detail: "refresh instant is not an exact Portfolio target binding".into(),
            })
        })?;
        let date_binding_fingerprint = target
            .date_binding_fingerprint(target_ordinal)
            .map_err(LabError::Portfolio)?;
        let positions = execution.target_positions();
        let first = positions.partition_point(|position| position.at() < at);
        let end = positions.partition_point(|position| position.at() <= at);
        let selected = positions.get(first..end).ok_or_else(|| {
            LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "Portfolio target-position projection range is invalid".into(),
            })
        })?;
        if selected.len() != target.instruments().len()
            || selected
                .iter()
                .zip(target.instruments())
                .any(|(position, instrument)| {
                    position.instrument() != *instrument
                        || position.date_binding_fingerprint() != date_binding_fingerprint
                })
        {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "Portfolio target-position projection differs from its exact target row"
                    .into(),
            }));
        }

        let replay: alfars_data::legacy::execution::lob_replay::PortfolioMarketReplaySnapshot =
            load_portfolio_owner(
                self,
                format!("lab.portfolio.market.{}", root.market_replay_id().as_str()),
                MARKET_CODEC,
                root.request().max_artifact_bytes(),
                root.request().max_task_allocation_bytes(),
                0,
            )?;
        replay.validate_owner().map_err(LabError::Portfolio)?;
        if replay.id() != root.market_replay_id()
            || replay.deterministic_fingerprint() != root.market_replay_fingerprint()
        {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "Portfolio refresh replay owner differs from the validated root".into(),
            }));
        }

        let mut stored_targets = Vec::new();
        stored_targets
            .try_reserve_exact(selected.len())
            .map_err(|_| {
                LabError::Portfolio(PortfolioError::ResourceLimit {
                    detail: "unable to reserve Portfolio refresh plan targets".into(),
                })
            })?;
        stored_targets.extend(
            selected
                .iter()
                .map(|position| crate::records::StoredTarget {
                    instrument: position.instrument().as_u64(),
                    quantity: position.plan_quantity(),
                    at: position.at().micros(),
                    value: position.value_cny(),
                }),
        );

        let plan_id = PlanId(format!("plan-{}", self.next_plan));
        let stored = crate::records::StoredPlanJson {
            plan_id: plan_id.as_str().to_string(),
            format_version: "v2".into(),
            source: crate::records::StoredPlanSource::PortfolioT4 {
                portfolio_run_id: id.clone(),
                target_id: root.target_id().clone(),
                target_fingerprint: root.target_fingerprint().to_string(),
                date_binding_fingerprint: date_binding_fingerprint.to_string(),
            },
            data_version: replay.data_version().fingerprint.clone(),
            targets: stored_targets,
            at: at.micros(),
        };
        stored.validate_source_version().map_err(|reason| {
            LabError::Portfolio(PortfolioError::OwnerConflict { detail: reason })
        })?;
        let json = serde_json::to_vec(&stored).map_err(|error| {
            LabError::Internal(format!("Portfolio plan serialize failed: {error}"))
        })?;
        self.checkpoint_store()
            .save(
                &Checkpoint::new(format!("lab.plan.{}", plan_id.as_str())),
                &json,
            )
            .map_err(|error| {
                LabError::Internal(format!("Portfolio plan persist failed: {error}"))
            })?;
        self.next_plan = self.next_plan.checked_add(1).ok_or_else(|| {
            LabError::Portfolio(PortfolioError::ResourceLimit {
                detail: "Portfolio plan sequence overflow".into(),
            })
        })?;
        self.append_ritual(
            &format!("refresh-portfolio:ok:{}:{}", id.as_str(), plan_id.as_str()),
            &alfars_audit::AuditEventKind::ParamChange,
        )?;
        Ok(plan_id)
    }

    pub fn reopen_portfolio_preparation(
        &self,
        preparation: PortfolioPreparationRecord,
        retained_baseline_bytes: usize,
    ) -> Result<ReopenedPortfolioPreparation, LabError> {
        preparation.validate_owner().map_err(LabError::Portfolio)?;
        let task_cap = preparation.resource_plan().max_task_allocation_bytes();
        let owner_cap = preparation
            .resource_plan()
            .largest_encoded_checkpoint_bytes();
        if retained_baseline_bytes > task_cap {
            return Err(LabError::Portfolio(PortfolioError::ResourceLimit {
                detail: "Portfolio restart baseline exceeds the preparation task cap".into(),
            }));
        }
        let mut retained_bytes = retained_baseline_bytes;
        retain_portfolio_owner(
            &mut retained_bytes,
            task_cap,
            "Portfolio preparation",
            &preparation,
        )?;

        let request: PortfolioRunRequest = load_portfolio_owner(
            self,
            format!(
                "lab.portfolio.request.{}",
                preparation.request_fingerprint()
            ),
            REQUEST_CODEC,
            owner_cap,
            task_cap,
            retained_bytes,
        )?;
        request.validate().map_err(LabError::Portfolio)?;
        let request_fingerprint = request
            .deterministic_fingerprint()
            .map_err(LabError::Portfolio)?;
        if request_fingerprint != preparation.request_fingerprint()
            || request.max_task_allocation_bytes() != task_cap
            || request.max_artifact_bytes() < owner_cap
        {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "committed Portfolio request differs from the preparation bounds".into(),
            }));
        }
        retain_portfolio_owner(&mut retained_bytes, task_cap, "Portfolio request", &request)?;

        let target: PortfolioTargetSnapshot = load_portfolio_owner(
            self,
            format!("lab.portfolio.target.{}", preparation.target_id().as_str()),
            TARGET_CODEC,
            request.max_artifact_bytes(),
            task_cap,
            retained_bytes,
        )?;
        target.validate_owner().map_err(LabError::Portfolio)?;
        retain_portfolio_owner(&mut retained_bytes, task_cap, "Portfolio target", &target)?;
        let binding_fingerprints = target
            .input_binding_fingerprints()
            .map_err(LabError::Portfolio)?;
        let binding_comparison_bytes = portfolio_live_bytes(
            "Portfolio binding-fingerprint comparison",
            &binding_fingerprints,
        )?;
        portfolio_bounded_add(
            "Portfolio binding-fingerprint comparison",
            &[retained_bytes, binding_comparison_bytes],
            task_cap,
        )?;
        if target.id() != preparation.target_id()
            || target.deterministic_fingerprint() != preparation.target_fingerprint()
            || target.request_fingerprint() != request_fingerprint
            || binding_fingerprints != preparation.input_binding_fingerprints()
        {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "committed Portfolio target differs from its preparation".into(),
            }));
        }
        drop(binding_fingerprints);

        for (binding_ordinal, binding) in target.input_bindings().iter().enumerate() {
            let reopen_strat = !target.input_bindings()[..binding_ordinal]
                .iter()
                .any(|prior| prior.strat_run_id() == binding.strat_run_id());
            let strat_fingerprint = {
                let projection = self.get_opt_committed_for_account(
                    binding.opt_run_id(),
                    request.max_artifact_bytes(),
                    task_cap,
                    retained_bytes,
                )?;
                let rebalance_at =
                    projection
                        .run
                        .book()
                        .neutral_rebalance_at()
                        .ok_or_else(|| {
                            LabError::Portfolio(PortfolioError::SourceMismatch {
                                detail: format!(
                                    "committed OptRun {} has no exact neutral rebalance instant",
                                    binding.opt_run_id().as_str()
                                ),
                            })
                        })?;
                if !binding.matches_committed_source(&PortfolioCommittedBookSource {
                    opt_run_id: projection.run.id(),
                    rebalance_at,
                    book_id: projection.run.book().fingerprint(),
                    weight_artifact_id: projection.run.weights_artifact().as_str(),
                    strat_run_id: &projection.strat_fingerprint,
                    opt_source_commitment: &projection.source_commitment,
                    research_cutoff_micros: projection.research_cutoff_micros,
                    research_scope_id: &projection.research_scope_id,
                    market: "CN",
                    calendar_fingerprint: &projection.calendar_fingerprint,
                    return_dataset_name: &projection.return_dataset_name,
                    source_name: &projection.source_name,
                    source_configuration_fingerprint: &projection.source_configuration_fingerprint,
                }) {
                    return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                        detail: format!(
                            "Portfolio target binding for OptRun {} differs from its committed endpoints",
                            binding.opt_run_id().as_str()
                        ),
                    }));
                }
                reopen_strat.then_some(projection.strat_fingerprint)
            };
            if let Some(strat_fingerprint) = strat_fingerprint {
                let strat_fingerprint_bytes =
                    portfolio_live_bytes("Portfolio Strat identity join", &strat_fingerprint)?;
                let strat_retained_bytes = portfolio_bounded_add(
                    "Portfolio Strat identity join",
                    &[retained_bytes, strat_fingerprint_bytes],
                    task_cap,
                )?;
                self.reopen_strat_committed_for_portfolio(
                    &strat_fingerprint,
                    request.max_artifact_bytes(),
                    task_cap,
                    strat_retained_bytes,
                )?;
            }
        }

        let replay: alfars_data::legacy::execution::lob_replay::PortfolioMarketReplaySnapshot =
            load_portfolio_owner(
                self,
                format!(
                    "lab.portfolio.market.{}",
                    preparation.market_replay_id().as_str()
                ),
                MARKET_CODEC,
                request.max_artifact_bytes(),
                task_cap,
                retained_bytes,
            )?;
        replay.validate_owner().map_err(LabError::Portfolio)?;
        if replay.id() != preparation.market_replay_id()
            || replay.deterministic_fingerprint() != preparation.market_replay_fingerprint()
            || replay.request_fingerprint() != request_fingerprint
        {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "committed Portfolio replay manifest differs from its preparation".into(),
            }));
        }
        retain_portfolio_owner(
            &mut retained_bytes,
            task_cap,
            "Portfolio replay manifest",
            &replay,
        )?;

        let mut largest_chunk_live_bytes = 0usize;
        let mut largest_chunk_encoded_bytes = 0usize;
        let mut largest_chunk_publication_peak_bytes = 0usize;
        let mut reopened_event_count = 0usize;
        let mut previous_event = None;
        for expected_chunk in replay.chunks() {
            let chunk = load_portfolio_market_chunk(
                self,
                expected_chunk,
                request.max_artifact_bytes(),
                task_cap,
                retained_bytes,
            )
            .map_err(LabError::Portfolio)?;
            chunk
                .validate_owner_bounded(request.max_artifact_bytes(), task_cap)
                .map_err(LabError::Portfolio)?;
            let chunk_live = chunk.allocation_live_bytes().map_err(LabError::Portfolio)?;
            let chunk_encoded = portfolio_owner_encoded_len(MARKET_CHUNK_CODEC, &chunk)?;
            portfolio_bounded_add(
                "Portfolio one-chunk restart liveness",
                &[retained_bytes, chunk_live, chunk_encoded],
                task_cap,
            )?;
            let chunk_publication_peak = portfolio_checked_add(
                "Portfolio one-chunk publication peak",
                &[chunk_live, chunk_encoded],
            )?;
            largest_chunk_live_bytes = largest_chunk_live_bytes.max(chunk_live);
            largest_chunk_encoded_bytes = largest_chunk_encoded_bytes.max(chunk_encoded);
            largest_chunk_publication_peak_bytes =
                largest_chunk_publication_peak_bytes.max(chunk_publication_peak);
            for event in chunk.events() {
                let key = (event.at, event.source_ordinal);
                if previous_event.is_some_and(|previous| previous >= key) {
                    return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                        detail: "committed Portfolio chunks are not globally event-ordered".into(),
                    }));
                }
                reopened_event_count = reopened_event_count.checked_add(1).ok_or_else(|| {
                    LabError::Portfolio(PortfolioError::ResourceLimit {
                        detail: "committed Portfolio event count overflow".into(),
                    })
                })?;
                previous_event = Some(key);
            }
        }
        if reopened_event_count != replay.event_count() {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "committed Portfolio chunks differ from the manifest event count".into(),
            }));
        }

        let price: alfars_data::legacy::execution::portfolio_pricing::PortfolioPriceSnapshot =
            load_portfolio_owner(
                self,
                format!(
                    "lab.portfolio.price.{}",
                    preparation.price_snapshot_id().as_str()
                ),
                PRICE_CODEC,
                request.max_artifact_bytes(),
                task_cap,
                retained_bytes,
            )?;
        price.validate_owner().map_err(LabError::Portfolio)?;
        if price.id() != preparation.price_snapshot_id()
            || price.deterministic_fingerprint() != preparation.price_snapshot_fingerprint()
            || price.request_fingerprint() != request_fingerprint
            || price.target_id() != target.id()
            || price.market_replay_id() != replay.id()
        {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "committed Portfolio price owner differs from its preparation".into(),
            }));
        }
        retain_portfolio_owner(
            &mut retained_bytes,
            task_cap,
            "Portfolio price snapshot",
            &price,
        )?;

        let rules: alfars_data::legacy::execution::execution_rules::PortfolioRuleSnapshot =
            load_portfolio_owner(
                self,
                format!(
                    "lab.portfolio.rules.{}",
                    preparation.rule_snapshot_id().as_str()
                ),
                RULE_CODEC,
                request.max_artifact_bytes(),
                task_cap,
                retained_bytes,
            )?;
        rules.validate_owner().map_err(LabError::Portfolio)?;
        if rules.id() != preparation.rule_snapshot_id()
            || rules.deterministic_fingerprint() != preparation.rule_snapshot_fingerprint()
            || rules.request_fingerprint() != request_fingerprint
        {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "committed Portfolio rule owner differs from its preparation".into(),
            }));
        }
        retain_portfolio_owner(
            &mut retained_bytes,
            task_cap,
            "Portfolio rule snapshot",
            &rules,
        )?;

        let mut mark_sessions = Vec::new();
        mark_sessions
            .try_reserve_exact(price.mark_sessions().len())
            .map_err(|_| {
                LabError::Portfolio(PortfolioError::ResourceLimit {
                    detail: "unable to reserve committed Portfolio mark sessions".into(),
                })
            })?;
        mark_sessions.extend_from_slice(price.mark_sessions());
        portfolio_bounded_add(
            "Portfolio captured mark sessions",
            &[
                retained_bytes,
                portfolio_live_bytes("Portfolio captured mark sessions", &mark_sessions)?,
            ],
            task_cap,
        )?;
        let market = alfars_data::legacy::execution::lob_replay::CapturedPortfolioMarketReplay {
            snapshot: replay,
            mark_sessions,
            resources: alfars_data::legacy::execution::lob_replay::PortfolioReplayCaptureResources::reopened(
                preparation.resource_plan().data_capture_peak_bytes(),
                largest_chunk_live_bytes,
                largest_chunk_encoded_bytes,
                largest_chunk_publication_peak_bytes,
            ),
        };
        let resolved = ResolvedPortfolioPreparationInputs {
            target,
            market,
            price,
            rules,
        };
        let reopened_owner_bytes = portfolio_live_bytes(
            "Portfolio reopened owner graph",
            &(
                &request,
                &preparation,
                &resolved.target,
                &resolved.market.snapshot,
                &resolved.market.mark_sessions,
                &resolved.price,
                &resolved.rules,
            ),
        )?;
        let exact_retained_bytes = portfolio_bounded_add(
            "Portfolio reopened owner graph",
            &[retained_baseline_bytes, reopened_owner_bytes],
            task_cap,
        )?;
        let recomputed = portfolio_preparation_record(&request, &resolved)?;
        let recomputed_bytes =
            portfolio_live_bytes("Portfolio recomputed preparation", &recomputed)?;
        portfolio_bounded_add(
            "Portfolio preparation recomputation",
            &[exact_retained_bytes, recomputed_bytes],
            task_cap,
        )?;
        if recomputed != preparation {
            return Err(LabError::Portfolio(PortfolioError::OwnerConflict {
                detail: "committed Portfolio preparation does not recompute from its endpoints"
                    .into(),
            }));
        }
        drop(recomputed);
        Ok(ReopenedPortfolioPreparation {
            request,
            resolved,
            preparation,
        })
    }

    pub fn resolve_portfolio_preparation_inputs(
        &self,
        request: &PortfolioRunRequest,
    ) -> Result<ResolvedPortfolioPreparationInputs, LabError> {
        let target = self.resolve_portfolio_target(request)?;
        let data = self.data_env.as_ref().ok_or_else(|| {
            LabError::Portfolio(alfars_portfolio::PortfolioError::SourceMismatch {
                detail: "Portfolio T4 requires an assembled Data environment".into(),
            })
        })?;
        let visibility = VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::at(request.research_cutoff()),
            self.generation,
        ));
        let symbols = data
            .env
            .resolve_account_instrument_symbols(
                request.data().market_dataset(),
                &visibility,
                target.instruments(),
                request.max_task_allocation_bytes(),
            )
            .map_err(portfolio_data_error)?;
        let mut chunk_sink =
            |chunk: &alfars_data::legacy::execution::lob_replay::PortfolioMarketEventChunk| {
                publish_portfolio_market_chunk(self, request, chunk)
            };
        let price_projection = portfolio_price_projection(request)?;
        let capture = data
            .env
            .capture_portfolio_market_replay(
                request,
                &target,
                symbols,
                price_projection,
                &mut chunk_sink,
            )
            .map_err(LabError::Portfolio)?;
        let mut market = capture.replay;
        let pricing = capture.pricing;
        let daily_market = data
            .env
            .account_market_snapshot(
                request.data().market_dataset(),
                request.window(),
                &visibility,
                target.instruments(),
                0,
                request.max_mark_sessions(),
                request.max_mark_cells(),
                request.max_task_allocation_bytes(),
            )
            .map_err(portfolio_data_error)?;
        let mut price_sessions = Vec::new();
        price_sessions
            .try_reserve_exact(market.mark_sessions.len())
            .map_err(|_| {
                LabError::Portfolio(PortfolioError::ResourceLimit {
                    detail: "unable to reserve Portfolio price-session axis".into(),
                })
            })?;
        price_sessions.extend_from_slice(&market.mark_sessions);
        let price_build = pricing
            .build_price_snapshot(
                request,
                &target,
                &market.snapshot,
                &daily_market,
                price_sessions,
            )
            .map_err(LabError::Portfolio)?;
        let price_session_owner_bytes = portfolio_live_bytes(
            "Portfolio retained market-session axis during price construction",
            &market.mark_sessions,
        )?;
        let price_build_peak_bytes = portfolio_bounded_add(
            "Portfolio price construction phase",
            &[price_build.peak_live_bytes, price_session_owner_bytes],
            request.max_task_allocation_bytes(),
        )?;
        market
            .resources
            .include_price_build_peak_bytes(price_build_peak_bytes);
        let price = price_build.snapshot;
        drop(daily_market);
        let account_rules = data
            .env
            .account_rule_snapshot(
                request.data().rule_catalog(),
                &visibility,
                &market.mark_sessions,
                target.instruments(),
                request.data().market_dataset(),
                request.max_task_allocation_bytes(),
            )
            .map_err(portfolio_data_error)?;
        let maxima = account_rules
            .rules
            .iter()
            .map(portfolio_rule_maxima)
            .collect::<Result<Vec<_>, _>>()?;
        let rules =
            alfars_data::legacy::execution::execution_rules::PortfolioRuleSnapshot::from_account(
                request
                    .deterministic_fingerprint()
                    .map_err(LabError::Portfolio)?,
                &account_rules,
                &maxima,
                request.max_artifact_bytes(),
            )
            .map_err(LabError::Portfolio)?;
        let rule_build_live_bytes = portfolio_live_bytes(
            "Portfolio rule construction carriers",
            &(
                request,
                &target,
                &market.snapshot,
                &market.mark_sessions,
                &price,
                &account_rules,
                &maxima,
                &rules,
            ),
        )?;
        let rule_build_peak_bytes = portfolio_bounded_add(
            "Portfolio rule construction phase",
            &[
                rule_build_live_bytes,
                portfolio_owner_encoded_len(RULE_CODEC, &rules)?,
            ],
            request.max_task_allocation_bytes(),
        )?;
        market
            .resources
            .include_rule_build_peak_bytes(rule_build_peak_bytes);
        drop(maxima);
        drop(account_rules);
        Ok(ResolvedPortfolioPreparationInputs {
            target,
            market,
            price,
            rules,
        })
    }

    pub fn resolve_portfolio_target(
        &self,
        request: &PortfolioRunRequest,
    ) -> Result<PortfolioTargetSnapshot, LabError> {
        let mut resolved_sleeves = Vec::new();
        resolved_sleeves
            .try_reserve_exact(request.sleeves().len())
            .map_err(|_| {
                LabError::Portfolio(alfars_portfolio::PortfolioError::ResourceLimit {
                    detail: "unable to reserve resolved Portfolio sleeves".into(),
                })
            })?;
        let mut retained_bytes = 0usize;
        for (sleeve_ordinal, sleeve) in request.sleeves().iter().enumerate() {
            let mut resolved_books = Vec::new();
            resolved_books
                .try_reserve_exact(sleeve.ordered_opt_runs().len())
                .map_err(|_| {
                    LabError::Portfolio(alfars_portfolio::PortfolioError::ResourceLimit {
                        detail: "unable to reserve resolved Portfolio Books".into(),
                    })
                })?;
            for (book_ordinal, run_id) in sleeve.ordered_opt_runs().iter().enumerate() {
                let projection = self.get_opt_committed_for_account(
                    run_id,
                    request.max_artifact_bytes(),
                    request.max_task_allocation_bytes(),
                    retained_bytes,
                )?;
                let effective = project_long_only_weights(projection.run.weights())
                    .map_err(LabError::Portfolio)?;
                let rebalance_at =
                    projection
                        .run
                        .book()
                        .neutral_rebalance_at()
                        .ok_or_else(|| {
                            LabError::Portfolio(alfars_portfolio::PortfolioError::SourceMismatch {
                                detail: format!(
                                    "OptRun {} has no exact neutral rebalance instant",
                                    run_id.as_str()
                                ),
                            })
                        })?;
                let binding = PortfolioBookBinding::from_committed(PortfolioBookBindingInit {
                    sleeve_ordinal: sleeve_ordinal as u32,
                    sleeve_name: sleeve.name().to_string(),
                    sleeve_book_ordinal: book_ordinal as u32,
                    opt_run_id: projection.run.id().clone(),
                    rebalance_at,
                    book_id: projection.run.book().fingerprint().to_string(),
                    weight_artifact_id: projection.run.weights_artifact().as_str().to_string(),
                    strat_run_id: projection.strat_fingerprint,
                    opt_source_commitment: projection.source_commitment,
                    research_cutoff_micros: projection.research_cutoff_micros,
                    research_scope_id: projection.research_scope_id,
                    market: "CN".into(),
                    calendar_fingerprint: projection.calendar_fingerprint,
                    return_dataset_name: projection.return_dataset_name,
                    source_name: projection.source_name,
                    source_configuration_fingerprint: projection.source_configuration_fingerprint,
                });
                let owner_bytes = projection
                    .run
                    .book()
                    .assets()
                    .len()
                    .checked_mul(std::mem::size_of::<alfars_core::ids::InstrumentId>())
                    .and_then(|bytes| {
                        bytes.checked_add(effective.len().checked_mul(std::mem::size_of::<f64>())?)
                    })
                    .ok_or_else(|| {
                        LabError::Portfolio(alfars_portfolio::PortfolioError::ResourceLimit {
                            detail: "resolved Portfolio Book liveness overflow".into(),
                        })
                    })?;
                retained_bytes = retained_bytes.checked_add(owner_bytes).ok_or_else(|| {
                    LabError::Portfolio(alfars_portfolio::PortfolioError::ResourceLimit {
                        detail: "resolved Portfolio retained liveness overflow".into(),
                    })
                })?;
                if retained_bytes > request.max_task_allocation_bytes() {
                    return Err(LabError::Portfolio(
                        alfars_portfolio::PortfolioError::ResourceLimit {
                            detail: "resolved Portfolio Books exceed the task allocation cap"
                                .into(),
                        },
                    ));
                }
                resolved_books.push(ResolvedPortfolioBook::new(
                    binding,
                    projection.run.book().assets().to_vec(),
                    effective,
                ));
            }
            resolved_sleeves.push(resolved_books);
        }
        build_portfolio_target(request, &resolved_sleeves).map_err(LabError::Portfolio)
    }
}

fn portfolio_data_error(error: alfars_data::DataError) -> LabError {
    match error {
        alfars_data::DataError::ResourceLimit { detail } => LabError::ResourceLimit { detail },
        other => LabError::Portfolio(alfars_portfolio::PortfolioError::SourceMismatch {
            detail: format!("Portfolio Data input failed: {other}"),
        }),
    }
}

fn portfolio_rule_maxima(
    rule: &alfars_data::legacy::execution::AccountExecutionRule,
) -> Result<(u32, u32), LabError> {
    match (rule.venue.as_str(), rule.board.as_str()) {
        ("SSE", "Main") | ("SZSE", "Main") => Ok((1_000_000, 1_000_000)),
        ("SSE", "STAR") => Ok((50_000, 100_000)),
        ("SZSE", "ChiNext") => Ok((150_000, 300_000)),
        _ => Err(LabError::Portfolio(
            alfars_portfolio::PortfolioError::UnsupportedCapability {
                detail: format!(
                    "no date-effective T4 order maximum for {}/{}",
                    rule.venue, rule.board
                ),
            },
        )),
    }
}

#[cfg(test)]
mod tests {
    use crate::opt_run::CommittedOptAccountProjection;
    use alfars_core::time::{DateRange, Timestamp};
    use alfars_executor::matching::{LocalTimeOfDay, SessionDecl, TriggerSemanticsDecl};
    use alfars_executor::{
        AuctionDecl, BarPathDecl, BlockBasketDecl, CrossBookDecl, DeadlinePolicy,
        ExecutionBenchmark, LimitMoveDecl, MatchMode, MatchingDecl, OrderExecutionModel,
        ParticipationDecl, QueueingDecl, ReopeningDecl, SizingPolicy, ZeroSharePolicy,
    };
    use alfars_portfolio::{
        PortfolioAllocationDecl, PortfolioBookBinding, PortfolioBookBindingInit,
        PortfolioBookReconstructionDecl, PortfolioCostDecl, PortfolioError, PortfolioMarkPolicy,
        PortfolioMarketDataDecl, PortfolioReconstructionSegmentDecl, PortfolioRunLimits,
        PortfolioRunRequest, PortfolioSizingSourceDecl, PortfolioSleeveInput, PortfolioT4Decl,
        ResolvedPortfolioBook, build_portfolio_target, project_long_only_weights,
    };

    fn matching() -> MatchingDecl {
        MatchingDecl {
            mode: MatchMode::TickLob,
            participation: ParticipationDecl::Clamp { max_ratio: 0.1 },
            limit_move: LimitMoveDecl::Enabled,
            auction_inclusion: AuctionDecl::Exclude,
            reopening_assumption: ReopeningDecl::ContinuousFromFirstTrade,
            zero_share_policy: ZeroSharePolicy::RoundToBoardLot,
            trigger_semantics: TriggerSemanticsDecl {
                trigger_separate_from_fill: true,
            },
            deadline_policy: DeadlinePolicy::Carry,
            queueing: QueueingDecl::Fifo,
            cross_book: CrossBookDecl::SelfCrossGuard,
            bar_path: BarPathDecl::BarClose,
            block_basket: BlockBasketDecl::Exclude,
            sessions: SessionDecl {
                market: "CN".into(),
                continuous: vec![
                    (
                        LocalTimeOfDay::from_hms(9, 30, 0),
                        LocalTimeOfDay::from_hms(11, 30, 0),
                    ),
                    (
                        LocalTimeOfDay::from_hms(13, 0, 0),
                        LocalTimeOfDay::from_hms(15, 0, 0),
                    ),
                ],
            },
        }
    }

    #[cfg(target_os = "linux")]
    struct AcceptedProjectionPair {
        first: CommittedOptAccountProjection,
        second: CommittedOptAccountProjection,
    }

    #[cfg(target_os = "linux")]
    fn try_request_for(
        projections: &AcceptedProjectionPair,
        cutoff: Timestamp,
        market_dataset: &str,
        max_assets: usize,
        max_target_cells: usize,
    ) -> Result<PortfolioRunRequest, PortfolioError> {
        let at = projections
            .first
            .run
            .book()
            .neutral_rebalance_at()
            .expect("accepted B19 neutral Book carries its exact rebalance instant");
        assert_eq!(
            projections.second.run.book().neutral_rebalance_at(),
            Some(at),
            "recursive accepted OptRun shares the exact rebalance instant"
        );
        let window = DateRange::new(at.date(), at.date()).expect("one-day accepted B19 window");
        PortfolioRunRequest::new(
            vec![
                PortfolioSleeveInput::new("alpha".into(), vec![projections.first.run.id().clone()])
                    .expect("accepted alpha sleeve"),
                PortfolioSleeveInput::new("beta".into(), vec![projections.second.run.id().clone()])
                    .expect("accepted beta sleeve"),
            ],
            PortfolioAllocationDecl::Fixed {
                weights: vec![0.5, 0.5],
            },
            window,
            cutoff,
            PortfolioMarketDataDecl::new(
                market_dataset.into(),
                "portfolio_tick".into(),
                "cn_cash_equity_v1".into(),
                vec![
                    PortfolioReconstructionSegmentDecl::new(
                        window,
                        PortfolioBookReconstructionDecl::DepthSnapshot10,
                    )
                    .expect("snapshot segment"),
                ],
            )
            .expect("Portfolio data declaration"),
            PortfolioT4Decl::historical_cn_v1(
                matching(),
                OrderExecutionModel {
                    benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                    sizing: SizingPolicy::FixedAtDecision,
                },
                PortfolioSizingSourceDecl::PreviousSessionCloseV1,
                PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
                PortfolioCostDecl::new(0.0003, 5.0, 0.0, 0.0005)
                    .expect("finite T4 cost declaration"),
                1_000_000.0,
            )
            .expect("historical CN T4 declaration"),
            PortfolioRunLimits {
                max_sleeves: 2,
                max_input_books: 2,
                max_rebalance_dates: 1,
                max_assets,
                max_target_cells,
                max_reconstruction_segments: 1,
                max_market_events: 2_000_000,
                max_event_chunks: 256,
                max_events_per_chunk: 10_000,
                max_book_levels: 100,
                max_reconciliation_snapshots: 1,
                max_mark_sessions: 1,
                max_mark_cells: max_assets,
                max_release_schedule_cells: 160_000,
                max_orders: 100_000,
                max_fills: 100_000,
                max_dependency_edges: 64,
                max_artifact_bytes: 512 * 1024 * 1024,
                max_task_allocation_bytes: 2 * 1024 * 1024 * 1024,
            },
        )
    }

    #[cfg(target_os = "linux")]
    fn request_for(
        projections: &AcceptedProjectionPair,
        cutoff: Timestamp,
        market_dataset: &str,
        max_assets: usize,
        max_target_cells: usize,
    ) -> PortfolioRunRequest {
        try_request_for(
            projections,
            cutoff,
            market_dataset,
            max_assets,
            max_target_cells,
        )
        .expect("construct composed-evidence Portfolio request")
    }

    #[cfg(target_os = "linux")]
    fn resolved_book(
        projection: &CommittedOptAccountProjection,
        sleeve_ordinal: u32,
        sleeve_name: &str,
        scope_override: Option<&str>,
        calendar_override: Option<&str>,
        source_override: Option<&str>,
    ) -> ResolvedPortfolioBook {
        let run = &projection.run;
        let binding = PortfolioBookBinding::from_committed(PortfolioBookBindingInit {
            sleeve_ordinal,
            sleeve_name: sleeve_name.into(),
            sleeve_book_ordinal: 0,
            opt_run_id: run.id().clone(),
            rebalance_at: run
                .book()
                .neutral_rebalance_at()
                .expect("accepted B19 neutral rebalance"),
            book_id: run.book().fingerprint().into(),
            weight_artifact_id: run.weights_artifact().as_str().into(),
            strat_run_id: projection.strat_fingerprint.clone(),
            opt_source_commitment: projection.source_commitment.clone(),
            research_cutoff_micros: projection.research_cutoff_micros,
            research_scope_id: scope_override
                .unwrap_or(&projection.research_scope_id)
                .into(),
            market: "CN".into(),
            calendar_fingerprint: calendar_override
                .unwrap_or(&projection.calendar_fingerprint)
                .into(),
            return_dataset_name: projection.return_dataset_name.clone(),
            source_name: projection.source_name.clone(),
            source_configuration_fingerprint: source_override
                .unwrap_or(&projection.source_configuration_fingerprint)
                .into(),
        });
        ResolvedPortfolioBook::new(
            binding,
            run.book().assets().to_vec(),
            project_long_only_weights(run.weights())
                .expect("accepted B19 weights pass the shared numerical bridge"),
        )
    }

    #[cfg(target_os = "linux")]
    fn resolved_sleeves(projections: &AcceptedProjectionPair) -> Vec<Vec<ResolvedPortfolioBook>> {
        vec![
            vec![resolved_book(
                &projections.first,
                0,
                "alpha",
                None,
                None,
                None,
            )],
            vec![resolved_book(
                &projections.second,
                1,
                "beta",
                None,
                None,
                None,
            )],
        ]
    }

    #[cfg(target_os = "linux")]
    fn accepted_projection(
        lab: &super::super::AlfarsLab,
        id: &alfars_contracts::domain_ids::opt::OptRunId,
    ) -> CommittedOptAccountProjection {
        lab.get_opt_committed_for_account(id, 512 * 1024 * 1024, 2 * 1024 * 1024 * 1024, 0)
            .expect("accepted B19 Opt/Strat owner graph reopens without current Data")
    }

    #[cfg(target_os = "linux")]
    fn projections_for(
        lab: &super::super::AlfarsLab,
        first_id: &alfars_contracts::domain_ids::opt::OptRunId,
        second_id: &alfars_contracts::domain_ids::opt::OptRunId,
    ) -> AcceptedProjectionPair {
        let first = accepted_projection(lab, first_id);
        let second = accepted_projection(lab, second_id);
        assert_ne!(first.run.id(), second.run.id());
        assert_eq!(
            first.run.book().neutral_rebalance_at(),
            second.run.book().neutral_rebalance_at()
        );
        assert_eq!(first.research_cutoff_micros, second.research_cutoff_micros);
        assert_eq!(first.research_scope_id, second.research_scope_id);
        assert_eq!(first.calendar_fingerprint, second.calendar_fingerprint);
        assert_eq!(first.return_dataset_name, second.return_dataset_name);
        assert_eq!(first.source_name, second.source_name);
        assert_eq!(
            first.source_configuration_fingerprint,
            second.source_configuration_fingerprint
        );
        AcceptedProjectionPair { first, second }
    }

    #[cfg(target_os = "linux")]
    fn accepted_projections(
        fixture: &mut crate::opt_run::tests::RealOptFixture,
    ) -> AcceptedProjectionPair {
        let first_id = fixture.run.id().clone();
        let second = crate::opt_run::tests::complete_recursive_real_opt(fixture);
        projections_for(&fixture.lab, &first_id, second.id())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn portfolio_t4_composed_research_chain_exact() {
        let mut fixture = crate::opt_run::tests::real_opt_fixture();
        let accepted = fixture
            .lab
            .get_opt(fixture.run.id())
            .expect("accepted B19 real Factor/native-LightGBM/Opt restart");
        assert_eq!(accepted, fixture.run);

        let projections = accepted_projections(&mut fixture);
        let request = request_for(
            &projections,
            Timestamp::from_micros(projections.first.research_cutoff_micros),
            &projections.first.return_dataset_name,
            projections.first.run.book().assets().len(),
            projections.first.run.book().assets().len(),
        );
        let target = build_portfolio_target(&request, &resolved_sleeves(&projections))
            .expect("accepted B19 Books cross the Portfolio target builder");
        assert_eq!(target.input_binding_count(), 2);
        assert_eq!(target.active_opt_runs(0).expect("target date").len(), 2);
        assert_eq!(target.dates().len(), 1);
        assert_eq!(
            target.dates()[0],
            projections
                .first
                .run
                .book()
                .neutral_rebalance_at()
                .expect("accepted B19 rebalance")
        );

        let tick_root =
            alfars_data::testkit::require_tick_root("portfolio_t4_composed_research_chain_exact");
        assert!(tick_root.join("20170103").is_dir());
        assert!(tick_root.join("20251231").is_dir());
        assert!(
            !tick_root.join("20240520").exists(),
            "DEBT-094 forbids relabeling the available tick products onto B19's date"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn portfolio_t4_opt_restart_target_projection_and_current_drift() {
        let mut fixture = crate::opt_run::tests::real_opt_fixture();
        let before_projections = accepted_projections(&mut fixture);
        let first_id = before_projections.first.run.id().clone();
        let second_id = before_projections.second.run.id().clone();
        let request = request_for(
            &before_projections,
            Timestamp::from_micros(before_projections.first.research_cutoff_micros),
            &before_projections.first.return_dataset_name,
            before_projections.first.run.book().assets().len(),
            before_projections.first.run.book().assets().len(),
        );
        let before = build_portfolio_target(&request, &resolved_sleeves(&before_projections))
            .expect("accepted deterministic target projection before drift");

        let retained_data = fixture.lab.data_env.take();
        let retained_warehouse = fixture.lab.factor_warehouse.take();
        let retained_profile = fixture.lab.factor_research_profile.take();
        let retained_cutoff = fixture.lab.cutoff;
        let retained_generation = fixture.lab.generation;
        fixture.lab.cutoff = Some(
            Timestamp::from_civil_utc(2026, 8, 29, 12, 0, 0, 0)
                .expect("valid current-state drift timestamp"),
        );
        let after_projections = projections_for(&fixture.lab, &first_id, &second_id);
        for projection in [&after_projections.first, &after_projections.second] {
            fixture
                .lab
                .reopen_strat_committed_for_portfolio(
                    &projection.strat_fingerprint,
                    512 * 1024 * 1024,
                    2 * 1024 * 1024 * 1024,
                    0,
                )
                .expect("accepted B19 committed Strat graph reopens without current Data");
        }
        let after = build_portfolio_target(&request, &resolved_sleeves(&after_projections))
            .expect("deterministic target projection ignores current Data/config/cutoff drift");
        fixture.lab.data_env = retained_data;
        fixture.lab.factor_warehouse = retained_warehouse;
        fixture.lab.factor_research_profile = retained_profile;
        fixture.lab.cutoff = retained_cutoff;
        assert_eq!(fixture.lab.generation, retained_generation);

        assert_eq!(after_projections.first.run, before_projections.first.run);
        assert_eq!(after_projections.second.run, before_projections.second.run);
        assert_eq!(after, before);
        assert!(
            after
                .input_bindings()
                .iter()
                .all(|binding| binding.strat_run_id() == after_projections.first.strat_fingerprint)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn portfolio_t4_cross_source_scope_cutoff_reject() {
        let mut fixture = crate::opt_run::tests::real_opt_fixture();
        let projections = accepted_projections(&mut fixture);
        let n = projections.first.run.book().assets().len();
        let cutoff = Timestamp::from_micros(projections.first.research_cutoff_micros);
        let valid = request_for(
            &projections,
            cutoff,
            &projections.first.return_dataset_name,
            n,
            n,
        );

        let wrong_cutoff = request_for(
            &projections,
            Timestamp::from_micros(
                projections
                    .first
                    .research_cutoff_micros
                    .checked_add(1)
                    .expect("cutoff successor"),
            ),
            &projections.first.return_dataset_name,
            n,
            n,
        );
        assert!(matches!(
            build_portfolio_target(&wrong_cutoff, &resolved_sleeves(&projections)),
            Err(PortfolioError::SourceMismatch { .. })
        ));

        let wrong_dataset = request_for(&projections, cutoff, "foreign_daily", n, n);
        assert!(matches!(
            build_portfolio_target(&wrong_dataset, &resolved_sleeves(&projections)),
            Err(PortfolioError::SourceMismatch { .. })
        ));

        for hostile in [
            resolved_book(
                &projections.second,
                1,
                "beta",
                Some("foreign-scope"),
                None,
                None,
            ),
            resolved_book(
                &projections.second,
                1,
                "beta",
                None,
                Some("foreign-calendar"),
                None,
            ),
            resolved_book(
                &projections.second,
                1,
                "beta",
                None,
                None,
                Some("foreign-source-config"),
            ),
        ] {
            let sleeves = vec![
                vec![resolved_book(
                    &projections.first,
                    0,
                    "alpha",
                    None,
                    None,
                    None,
                )],
                vec![hostile],
            ];
            assert!(matches!(
                build_portfolio_target(&valid, &sleeves),
                Err(PortfolioError::SourceMismatch { .. })
            ));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn portfolio_t4_target_caps_and_request_decode_failpoint() {
        let mut fixture = crate::opt_run::tests::real_opt_fixture();
        let projections = accepted_projections(&mut fixture);
        let n = projections.first.run.book().assets().len();
        let cutoff = Timestamp::from_micros(projections.first.research_cutoff_micros);
        let exact = request_for(
            &projections,
            cutoff,
            &projections.first.return_dataset_name,
            n,
            n,
        );
        let target = build_portfolio_target(&exact, &resolved_sleeves(&projections))
            .expect("real accepted target succeeds at exact D*N and N caps");
        assert_eq!(target.instruments().len(), n);
        assert_eq!(target.weights().len(), n);

        let below_assets = try_request_for(
            &projections,
            cutoff,
            &projections.first.return_dataset_name,
            n.checked_sub(1).expect("nonempty accepted axis"),
            n,
        )
        .expect("request shape remains constructible below the realized N asset axis");
        assert!(matches!(
            build_portfolio_target(&below_assets, &resolved_sleeves(&projections)),
            Err(PortfolioError::InvalidRequest { .. })
        ));

        assert!(matches!(
            try_request_for(
                &projections,
                cutoff,
                &projections.first.return_dataset_name,
                n,
                n.checked_sub(1).expect("nonempty accepted target"),
            ),
            Err(PortfolioError::InvalidRequest { .. })
        ));

        let encoded = serde_json::to_vec(&super::PortfolioOwnerEnvelopeRef {
            format: super::REQUEST_CODEC,
            version: super::OWNER_VERSION,
            payload: &exact,
        })
        .expect("encode bounded Portfolio request owner");
        let tight_cap = encoded.len().saturating_sub(1);
        assert!(matches!(
            super::decode_portfolio_owner_bytes::<PortfolioRunRequest>(
                encoded,
                super::REQUEST_CODEC,
                tight_cap,
                0,
            ),
            Err(super::LabError::Portfolio(
                PortfolioError::ResourceLimit { .. }
            ))
        ));
    }
}
