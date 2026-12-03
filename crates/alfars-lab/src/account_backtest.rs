//! Owner-complete Lab orchestration for T3 account/bar execution.

use std::borrow::Cow;
use std::io::{self, Write};

use serde::{Deserialize, Serialize};

use alfars_core::resource::{
    AllocationLedger, BoundedJsonDeserializeError, BoundedJsonLimits, FixedNodeProbe,
    parse_bounded_json,
};
use alfars_core::temporal::{ResearchCtx, ResearchCutoff, VisibilityCtx};
use alfars_data::{AccountMarketSnapshot, AccountRuleSnapshot, DataError};
use alfars_executor::account_matrix::{
    AccountMatrixBook, plan_account_matrix, preflight_account_matrix_dimensions, run_account_matrix,
};
use alfars_executor::{
    AccountBacktestId, AccountBacktestRecord, AccountBacktestRequest, AccountBacktestResourcePlan,
    AccountImpactDecl, AccountPreparationId, ExecError,
};
use alfars_persistence::{Checkpoint, CheckpointInsert};

use super::{AlfarsLab, LabError};

const OWNER_VERSION: u16 = 1;
pub(super) const ACCOUNT_RUN_KEY_PREFIX: &str = "lab.t3.run.";
pub(super) const ACCOUNT_REQUEST_KEY_PREFIX: &str = "lab.t3.request.";
pub(super) const ACCOUNT_MARKET_KEY_PREFIX: &str = "lab.t3.market.";
pub(super) const ACCOUNT_RULES_KEY_PREFIX: &str = "lab.t3.rules.";
pub(super) const ACCOUNT_RUN_CODEC: &str = "alfars-account-backtest-v1";
pub(super) const ACCOUNT_REQUEST_CODEC: &str = "alfars-account-backtest-request-v1";
pub(super) const ACCOUNT_MARKET_CODEC: &str = "alfars-account-market-v2";
pub(super) const ACCOUNT_RULES_CODEC: &str = "alfars-account-rules-v1";
#[cfg(test)]
const T3_OPT_BOUND_ZERO_TOLERANCE: f64 = 1e-12;

/// One fully validated immutable T3 owner node. Its ordered Opt roots are
/// traversed separately by the shared iterative committed-Opt walker.
pub(super) struct CommittedAccountBacktestProjection {
    pub(super) run: AccountBacktestRecord,
    pub(super) request: AccountBacktestRequest,
    pub(super) market: AccountMarketSnapshot,
    pub(super) rules: AccountRuleSnapshot,
    pub(super) effective_artifact_cap: usize,
    pub(super) effective_task_cap: usize,
    pub(super) live_bytes: usize,
    pub(super) replay_phase_bytes: usize,
}

impl CommittedAccountBacktestProjection {
    pub(super) fn visit_materialized_endpoints(
        &self,
        mut visit: impl FnMut(&'static str, &str, &'static str),
    ) {
        visit(
            ACCOUNT_RUN_KEY_PREFIX,
            self.run.id().as_str(),
            ACCOUNT_RUN_CODEC,
        );
        visit(
            ACCOUNT_REQUEST_KEY_PREFIX,
            self.run.request_fingerprint(),
            ACCOUNT_REQUEST_CODEC,
        );
        visit(
            ACCOUNT_MARKET_KEY_PREFIX,
            self.run.market_fingerprint(),
            ACCOUNT_MARKET_CODEC,
        );
        visit(
            ACCOUNT_RULES_KEY_PREFIX,
            self.run.rule_fingerprint(),
            ACCOUNT_RULES_CODEC,
        );
    }
}

fn account_data_error(context: &str, error: DataError) -> LabError {
    match error {
        DataError::ResourceLimit { detail } => LabError::ResourceLimit {
            detail: format!("{context}: {detail}"),
        },
        other => LabError::Internal(format!("{context}: {other:?}")),
    }
}

fn account_exec_error(context: &str, error: ExecError) -> LabError {
    match error {
        ExecError::ResourceLimit(detail) => LabError::ResourceLimit {
            detail: format!("{context}: {detail}"),
        },
        other => LabError::Internal(format!("{context}: {other}")),
    }
}
#[derive(Serialize)]
#[serde(deny_unknown_fields)]
struct OwnerEnvelopeRef<'a, T> {
    format: &'a str,
    version: u16,
    payload: &'a T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OwnerEnvelope<T> {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    format: String,
    version: u16,
    payload: T,
}

fn put_owner<T: Serialize>(
    lab: &AlfarsLab,
    key: String,
    format: &str,
    value: &T,
    maximum_bytes: usize,
) -> Result<(), LabError> {
    let envelope = OwnerEnvelopeRef {
        format,
        version: OWNER_VERSION,
        payload: value,
    };
    let encoded_bytes = owner_encoded_len(&envelope)?;
    if encoded_bytes > maximum_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "account owner requires {encoded_bytes} bytes, above its {maximum_bytes}-byte reservation"
            ),
        });
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(encoded_bytes)
        .map_err(|_| LabError::ResourceLimit {
            detail: format!("account owner reservation failed for {encoded_bytes} bytes"),
        })?;
    serde_json::to_writer(&mut bytes, &envelope)
        .map_err(|error| LabError::Internal(format!("account owner encode failed: {error}")))?;
    if bytes.len() != encoded_bytes {
        return Err(LabError::Internal(
            "account owner changed between sizing and encoding".into(),
        ));
    }
    lab.checkpoint_store()
        .insert_if_absent_exact(&Checkpoint::new(key), &bytes)
        .map(|_: CheckpointInsert| ())
        .map_err(|error| {
            AlfarsLab::map_persistence_error(error, |error| {
                LabError::Internal(format!("account immutable owner write failed: {error}"))
            })
        })
}

struct OwnerLength(usize);

impl Write for OwnerLength {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("account owner length overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn owner_encoded_len<T: Serialize>(value: &T) -> Result<usize, LabError> {
    let mut length = OwnerLength(0);
    serde_json::to_writer(&mut length, value)
        .map_err(|error| LabError::Internal(format!("account owner sizing failed: {error}")))?;
    Ok(length.0)
}

fn owner_envelope_len<T: Serialize>(format: &str, value: &T) -> Result<usize, LabError> {
    owner_encoded_len(&OwnerEnvelopeRef {
        format,
        version: OWNER_VERSION,
        payload: value,
    })
}

fn account_checkpoint_error(error: alfars_persistence::PersistenceError) -> LabError {
    AlfarsLab::map_persistence_error(error, |error| match error {
        alfars_persistence::PersistenceError::LimitExceeded(detail) => {
            LabError::ResourceLimit { detail }
        }
        other => LabError::Internal(format!("account owner bounded load failed: {other}")),
    })
}

fn committed_account_json_error(context: &'static str, error: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("committed account {context}: {error}"),
    }
}

fn decode_committed_account_owner_bytes<T>(
    bytes: Cow<'_, [u8]>,
    expected_format: &str,
    artifact_cap: usize,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
) -> Result<(T, usize, usize), LabError>
where
    T: serde::de::DeserializeOwned + Serialize,
{
    let encoded_len = bytes.len();
    if encoded_len > artifact_cap {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "committed account owner requires {encoded_len} bytes above the {artifact_cap}-byte artifact cap"
            ),
        });
    }
    let before = ledger.current();
    let owned_capacity = match &bytes {
        Cow::Borrowed(_) => 0,
        Cow::Owned(value) => value.capacity(),
    };
    if owned_capacity != 0 {
        ledger
            .charge_capacity("committed account encoded owner", owned_capacity)
            .map_err(|error| committed_account_json_error("encoded owner admission", error))?;
    }
    let scalar_bound = encoded_len.max(1);
    let proxy = parse_bounded_json(
        bytes.as_ref(),
        BoundedJsonLimits {
            max_input_bytes: artifact_cap,
            max_depth: scalar_bound,
            max_string_bytes: scalar_bound,
            max_number_bytes: scalar_bound,
            max_container_entries: scalar_bound,
            max_total_entries: scalar_bound,
            max_total_values: scalar_bound,
        },
        ledger,
    )
    .map_err(|error| {
        if error.allocation().is_some() {
            committed_account_json_error("bounded JSON preflight", error)
        } else {
            LabError::UnsupportedFormat {
                found: "non-JSON-or-legacy account owner".into(),
            }
        }
    })?;
    let envelope = proxy
        .deserialize_owned::<OwnerEnvelope<T>>(ledger, probe)
        .map_err(|error| match error {
            BoundedJsonDeserializeError::Allocation(_) => {
                committed_account_json_error("bounded owner decode", error)
            }
            BoundedJsonDeserializeError::Invalid(_) => LabError::UnsupportedFormat {
                found: "non-JSON-or-legacy account owner".into(),
            },
        })?;
    if owned_capacity != 0 {
        ledger.release(owned_capacity);
    }
    if envelope.format != expected_format || envelope.version != OWNER_VERSION {
        return Err(LabError::UnsupportedFormat {
            found: format!("{}@{}", envelope.format, envelope.version),
        });
    }
    let logical_live = alfars_core::resource::live_bytes(&envelope.payload)
        .map_err(|error| committed_account_json_error("decoded-owner accounting failed", error))?;
    let charged = ledger
        .current()
        .checked_sub(before)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "committed account decoded-owner ledger underflow".into(),
        })?;
    if charged < logical_live {
        ledger
            .charge_capacity("committed account decoded owner", logical_live - charged)
            .map_err(|error| committed_account_json_error("decoded owner admission", error))?;
    }
    Ok((envelope.payload, ledger.current() - before, encoded_len))
}

fn load_committed_account_projection(
    lab: &AlfarsLab,
    id: &AccountBacktestId,
    artifact_cap: usize,
    task_cap: usize,
) -> Result<CommittedAccountBacktestProjection, LabError> {
    if artifact_cap == 0 || task_cap == 0 {
        return Err(LabError::ResourceLimit {
            detail: "committed account reopen received invalid resource bounds".into(),
        });
    }
    let mut ledger = AllocationLedger::new(task_cap);
    let mut probe = FixedNodeProbe::disabled();
    decode_committed_account_projection_from_source(
        id,
        artifact_cap,
        &mut ledger,
        &mut probe,
        |key, maximum_bytes| {
            lab.checkpoint_store()
                .load_bounded(&Checkpoint::new(key), maximum_bytes)
                .map(Cow::Owned)
                .map_err(account_checkpoint_error)
        },
    )
}

/// Decode and validate one exact T3 owner node from caller-provided checkpoint
/// bytes. Borrowed input is the authoritative post-snapshot path; owned input
/// is the compatible committed lookup path.
pub(super) fn decode_committed_account_projection_from_source<'a, F>(
    id: &AccountBacktestId,
    caller_artifact_cap: usize,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    mut source: F,
) -> Result<CommittedAccountBacktestProjection, LabError>
where
    F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>,
{
    if caller_artifact_cap == 0 || ledger.limit() == 0 || ledger.current() > ledger.limit() {
        return Err(LabError::ResourceLimit {
            detail: "committed account decoder received invalid resource bounds".into(),
        });
    }
    let starting_live = ledger.current();
    let caller_task_budget = ledger.limit() - starting_live;
    let run_key = format!("{ACCOUNT_RUN_KEY_PREFIX}{}", id.as_str());
    let run_bytes = source(&run_key, caller_artifact_cap.min(caller_task_budget))?;
    let (run, _run_live, run_encoded_len): (AccountBacktestRecord, _, _) =
        decode_committed_account_owner_bytes(
            run_bytes,
            ACCOUNT_RUN_CODEC,
            caller_artifact_cap,
            ledger,
            probe,
        )?;
    run.validate_owner()
        .map_err(|error| LabError::Internal(format!("account run owner: {error}")))?;
    if run.id() != id {
        return Err(LabError::Internal("account run key/id mismatch".into()));
    }
    let stored_artifact_cap = run.request().max_artifact_bytes;
    let stored_task_cap = run.request().max_task_allocation_bytes;
    if stored_artifact_cap == 0 || stored_task_cap == 0 {
        return Err(LabError::ResourceLimit {
            detail: "committed account owner declares zero resource bounds".into(),
        });
    }
    let effective_artifact_cap = caller_artifact_cap.min(stored_artifact_cap);
    let effective_task_cap = caller_task_budget.min(stored_task_cap);
    let operation_live =
        ledger
            .current()
            .checked_sub(starting_live)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "committed account run ledger underflow".into(),
            })?;
    if run_encoded_len > effective_artifact_cap || operation_live > effective_task_cap {
        return Err(LabError::ResourceLimit {
            detail: "committed account run exceeds the tightened stored resource bounds".into(),
        });
    }

    macro_rules! load_endpoint {
        ($owner:ty, $key:expr, $codec:expr, $label:literal) => {{
            let key = $key;
            let operation_live = ledger.current().checked_sub(starting_live).ok_or_else(|| {
                LabError::ResourceLimit {
                    detail: concat!("committed account ", $label, " ledger underflow").into(),
                }
            })?;
            let operation_available =
                effective_task_cap
                    .checked_sub(operation_live)
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: concat!("committed account ", $label, " has no task budget").into(),
                    })?;
            let global_available =
                ledger
                    .limit()
                    .checked_sub(ledger.current())
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: concat!("committed account ", $label, " exceeds global budget")
                            .into(),
                    })?;
            let bytes = source(
                &key,
                effective_artifact_cap
                    .min(operation_available)
                    .min(global_available),
            )?;
            let (owner, _live, _encoded): ($owner, _, _) = decode_committed_account_owner_bytes(
                bytes,
                $codec,
                effective_artifact_cap,
                ledger,
                probe,
            )?;
            owner
        }};
    }

    let request: AccountBacktestRequest = load_endpoint!(
        AccountBacktestRequest,
        format!("{ACCOUNT_REQUEST_KEY_PREFIX}{}", run.request_fingerprint()),
        ACCOUNT_REQUEST_CODEC,
        "request"
    );
    if request != *run.request() {
        return Err(LabError::Internal(
            "account request endpoint differs from the final owner".into(),
        ));
    }
    let market: AccountMarketSnapshot = load_endpoint!(
        AccountMarketSnapshot,
        format!("{ACCOUNT_MARKET_KEY_PREFIX}{}", run.market_fingerprint()),
        ACCOUNT_MARKET_CODEC,
        "market"
    );
    let rules: AccountRuleSnapshot = load_endpoint!(
        AccountRuleSnapshot,
        format!("{ACCOUNT_RULES_KEY_PREFIX}{}", run.rule_fingerprint()),
        ACCOUNT_RULES_CODEC,
        "rules"
    );
    market
        .validate_owner()
        .map_err(|error| LabError::Internal(format!("account market reopen: {error:?}")))?;
    rules
        .validate_owner()
        .map_err(|error| LabError::Internal(format!("account rules reopen: {error:?}")))?;

    let live_bytes =
        ledger
            .current()
            .checked_sub(starting_live)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "committed account projection ledger underflow".into(),
            })?;
    if live_bytes > effective_task_cap {
        return Err(LabError::ResourceLimit {
            detail: "committed account projection exceeds the tightened task cap".into(),
        });
    }
    Ok(CommittedAccountBacktestProjection {
        run,
        request,
        market,
        rules,
        effective_artifact_cap,
        effective_task_cap,
        live_bytes,
        replay_phase_bytes: ledger.peak().saturating_sub(starting_live),
    })
}

#[derive(Deserialize)]
struct AccountRunBootstrapEnvelope<'a> {
    #[serde(borrow)]
    format: &'a str,
    version: u16,
    payload: AccountRunBootstrap,
}

#[derive(Deserialize)]
struct AccountRunBootstrap {
    request: AccountRunBootstrapRequest,
}

#[derive(Deserialize)]
struct AccountRunBootstrapRequest {
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
}

fn decode_account_run_bootstrap(
    stored: &[u8],
) -> Result<AccountRunBootstrapEnvelope<'_>, alfars_persistence::PersistenceError> {
    let mut deserializer = serde_json::Deserializer::from_slice(stored);
    let bootstrap =
        AccountRunBootstrapEnvelope::deserialize(&mut deserializer).map_err(|error| {
            alfars_persistence::PersistenceError::Integrity(format!(
                "account run bootstrap decode failed: {error}"
            ))
        })?;
    deserializer.end().map_err(|error| {
        alfars_persistence::PersistenceError::Integrity(format!(
            "account run bootstrap has trailing input: {error}"
        ))
    })?;
    Ok(bootstrap)
}

fn load_account_run_caps(
    lab: &AlfarsLab,
    id: &AccountBacktestId,
) -> Result<(usize, usize), LabError> {
    let checkpoint = Checkpoint::new(format!("{ACCOUNT_RUN_KEY_PREFIX}{}", id.as_str()));
    let bytes = lab
        .checkpoint_store()
        .load_bounded_with(&checkpoint, |stored| {
            let bootstrap = decode_account_run_bootstrap(stored)?;
            if bootstrap.format != AccountBacktestRecord::codec()
                || bootstrap.version != OWNER_VERSION
                || bootstrap.payload.request.max_artifact_bytes == 0
                || bootstrap.payload.request.max_task_allocation_bytes == 0
            {
                return Err(alfars_persistence::PersistenceError::Integrity(
                    "account run bootstrap format/cap is invalid".into(),
                ));
            }
            Ok(bootstrap
                .payload
                .request
                .max_artifact_bytes
                .min(bootstrap.payload.request.max_task_allocation_bytes))
        })
        .map_err(account_checkpoint_error)?;
    let bootstrap = decode_account_run_bootstrap(&bytes).map_err(account_checkpoint_error)?;
    Ok((
        bootstrap.payload.request.max_artifact_bytes,
        bootstrap.payload.request.max_task_allocation_bytes,
    ))
}

#[derive(Debug, Serialize)]
#[serde(deny_unknown_fields)]
struct PreparationIdentity<'a> {
    request_fingerprint: &'a str,
    market_fingerprint: &'a str,
    rule_fingerprint: &'a str,
    books: &'a [AccountMatrixBook],
    resource_plan: &'a AccountBacktestResourcePlan,
}

/// Sealed by-value capability.  It is intentionally neither Clone nor a
/// persisted wire type; completion consumes the exact prepared owners.
pub struct PreparedAccountBacktest {
    preparation_id: AccountPreparationId,
    request_fingerprint: String,
    request: AccountBacktestRequest,
    market: AccountMarketSnapshot,
    rules: AccountRuleSnapshot,
    books: Vec<AccountMatrixBook>,
    resource_plan: AccountBacktestResourcePlan,
}

impl PreparedAccountBacktest {
    pub fn preparation_id(&self) -> &AccountPreparationId {
        &self.preparation_id
    }

    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }

    pub fn resource_plan(&self) -> &AccountBacktestResourcePlan {
        &self.resource_plan
    }
}

fn effective_t3_weights(original: &[f64]) -> Result<Vec<f64>, LabError> {
    alfars_portfolio::project_long_only_weights(original).map_err(|error| match error {
        alfars_portfolio::PortfolioError::ResourceLimit { detail } => {
            LabError::ResourceLimit { detail }
        }
        other => LabError::Internal(other.to_string()),
    })
}

fn to_matrix_book(
    projection: super::opt_run::CommittedOptAccountProjection,
) -> Result<AccountMatrixBook, LabError> {
    let research_scope_id = projection.research_scope_id;
    let calendar_fingerprint = projection.calendar_fingerprint;
    let return_dataset_name = projection.return_dataset_name;
    let research_cutoff_micros = projection.research_cutoff_micros;
    let source_name = projection.source_name;
    let source_configuration_fingerprint = projection.source_configuration_fingerprint;
    let opt_replay_phase_bytes = projection.replay_phase_bytes;
    let run = projection.run;
    let book = run.book();
    let dates = book.rebalance_dates();
    if dates.len() != 1
        || book.assets().len() != run.weights().len()
        || book.source() != alfars_book::BookSource::Optimized
        || !book.relax_events().is_empty()
    {
        return Err(LabError::Internal(format!(
            "T3 requires one verified long-only fully-invested neutral Book per OptRun: dates={}, assets={}, weights={}, source={:?}, relax_events={}",
            dates.len(),
            book.assets().len(),
            run.weights().len(),
            book.source(),
            book.relax_events().len(),
        )));
    }
    let effective_weights = effective_t3_weights(run.weights())?;
    let mut instruments = Vec::new();
    instruments
        .try_reserve_exact(book.assets().len())
        .map_err(|_| LabError::ResourceLimit {
            detail: "account Book asset-axis allocation failed".into(),
        })?;
    instruments.extend_from_slice(book.assets());
    Ok(AccountMatrixBook {
        opt_run_id: run.id().clone(),
        book_fingerprint: book.fingerprint().to_string(),
        weight_artifact_id: run.weights_artifact().as_str().to_string(),
        research_scope_id,
        calendar_fingerprint,
        return_dataset_name,
        research_cutoff_micros,
        source_name,
        source_configuration_fingerprint,
        opt_replay_phase_bytes,
        date: dates[0],
        instruments,
        weights: effective_weights,
    })
}

impl AlfarsLab {
    pub fn prepare_account_backtest(
        &mut self,
        request: AccountBacktestRequest,
    ) -> Result<PreparedAccountBacktest, LabError> {
        request
            .validate()
            .map_err(|error| LabError::Internal(format!("account request rejected: {error}")))?;
        let request_fingerprint = request
            .fingerprint()
            .map_err(|error| LabError::Internal(format!("account request identity: {error}")))?;
        let mut books = Vec::new();
        books
            .try_reserve_exact(request.ordered_opt_runs.len())
            .map_err(|_| LabError::ResourceLimit {
                detail: "account Book roster allocation failed".into(),
            })?;
        for id in &request.ordered_opt_runs {
            let retained =
                alfars_core::resource::live_bytes(&(&request, &books)).map_err(|error| {
                    LabError::ResourceLimit {
                        detail: format!("account Opt metadata accounting failed: {error}"),
                    }
                })?;
            let projection = self.get_opt_committed_for_account(
                id,
                request.max_artifact_bytes,
                request.max_task_allocation_bytes,
                retained,
            )?;
            let book = to_matrix_book(projection)?;
            if book.date.date() < request.window.start || book.date.date() > request.window.end {
                return Err(LabError::Internal(
                    "Opt Book rebalance date lies outside account request window".into(),
                ));
            }
            books.push(book);
        }
        if !books.windows(2).all(|pair| pair[0].date < pair[1].date) {
            return Err(LabError::Internal(
                "ordered Opt Book dates must be strictly increasing".into(),
            ));
        }
        let union_capacity = books.iter().try_fold(0usize, |total, book| {
            total
                .checked_add(book.instruments.len())
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "account union-axis size overflow".into(),
                })
        })?;
        let mut union = Vec::new();
        union
            .try_reserve_exact(union_capacity)
            .map_err(|_| LabError::ResourceLimit {
                detail: "account union-axis allocation failed".into(),
            })?;
        for book in &books {
            union.extend_from_slice(&book.instruments);
        }
        union.sort_unstable();
        union.dedup();
        if union.len() > request.max_assets {
            return Err(LabError::ResourceLimit {
                detail: "account union axis exceeds max_assets".into(),
            });
        }
        let warmup_span = match request.execution.cost.impact {
            AccountImpactDecl::FlatBps { .. } => 0,
            AccountImpactDecl::SquareRoot {
                volatility_ewma_span,
                ..
            } => volatility_ewma_span,
        };
        let data_env = self.data_env.as_ref().ok_or_else(|| {
            LabError::Internal("account backtest requires AlfarsLab.from_config".into())
        })?;
        let visibility = VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::at(request.research_cutoff),
            0,
        ));
        let axes = data_env
            .env
            .account_market_axes(
                &request.data.market_dataset,
                request.window,
                &visibility,
                &union,
                warmup_span,
                request.max_dates,
                request.max_cells,
            )
            .map_err(|error| account_data_error("account market axes", error))?;
        preflight_account_matrix_dimensions(
            &request,
            axes.dates.len(),
            axes.warmup_dates.len(),
            &union,
            &books,
        )
        .map_err(|error| account_exec_error("account pre-Data resource plan", error))?;
        drop(axes);
        let retained_before_market = alfars_core::resource::live_bytes(&(&request, &books, &union))
            .map_err(|error| {
                LabError::Internal(format!("account retained-byte accounting: {error}"))
            })?;
        let market_budget = request
            .max_task_allocation_bytes
            .checked_sub(retained_before_market)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "account request/Book owners exhaust the task cap before Data".into(),
            })?;
        let market = data_env
            .env
            .account_market_snapshot(
                &request.data.market_dataset,
                request.window,
                &visibility,
                &union,
                warmup_span,
                request.max_dates,
                request.max_cells,
                market_budget,
            )
            .map_err(|error| account_data_error("account market owner", error))?;
        if books.iter().any(|book| {
            book.calendar_fingerprint != market.calendar_fingerprint
                || book.research_scope_id != books[0].research_scope_id
                || book.return_dataset_name != market.market_dataset
                || book.research_cutoff_micros != market.research_cutoff_micros
                || book.source_name != market.source_name
                || book.source_configuration_fingerprint != market.source_configuration_fingerprint
        }) {
            return Err(LabError::Internal(
                "Opt Books do not share the account market source/calendar/scope/cutoff".into(),
            ));
        }
        let retained_before_rules =
            alfars_core::resource::live_bytes(&(&request, &books, &union, &market)).map_err(
                |error| LabError::Internal(format!("account retained-byte accounting: {error}")),
            )?;
        let rule_budget = request
            .max_task_allocation_bytes
            .checked_sub(retained_before_rules)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "account market/Book owners exhaust the task cap before rules".into(),
            })?;
        let rules = data_env
            .env
            .account_rule_snapshot(
                &request.data.rule_catalog,
                &visibility,
                &market.dates,
                &market.instruments,
                &request.data.market_dataset,
                rule_budget,
            )
            .map_err(|error| account_data_error("account rule owner", error))?;
        let resource_plan = plan_account_matrix(&request, &market, &rules, &books)
            .map_err(|error| account_exec_error("account resource plan", error))?;
        let identity = PreparationIdentity {
            request_fingerprint: &request_fingerprint,
            market_fingerprint: market.fingerprint(),
            rule_fingerprint: rules.fingerprint(),
            books: &books,
            resource_plan: &resource_plan,
        };
        let preparation_id = AccountPreparationId::derive(&identity).map_err(|error| {
            LabError::Internal(format!("account preparation identity: {error}"))
        })?;
        Ok(PreparedAccountBacktest {
            preparation_id,
            request_fingerprint,
            request,
            market,
            rules,
            books,
            resource_plan,
        })
    }

    pub fn complete_account_backtest(
        &mut self,
        prepared: PreparedAccountBacktest,
    ) -> Result<AccountBacktestRecord, LabError> {
        let identity = PreparationIdentity {
            request_fingerprint: &prepared.request_fingerprint,
            market_fingerprint: prepared.market.fingerprint(),
            rule_fingerprint: prepared.rules.fingerprint(),
            books: &prepared.books,
            resource_plan: &prepared.resource_plan,
        };
        let expected = AccountPreparationId::derive(&identity).map_err(|error| {
            LabError::Internal(format!("account preparation identity: {error}"))
        })?;
        if expected != prepared.preparation_id {
            return Err(LabError::Internal(
                "sealed account preparation identity changed".into(),
            ));
        }
        let market_key = prepared.market.fingerprint().to_string();
        let rule_key = prepared.rules.fingerprint().to_string();
        let request_key = prepared.request_fingerprint.clone();
        let artifact_cap = prepared.request.max_artifact_bytes;
        let record = run_account_matrix(
            &prepared.request,
            &prepared.market,
            &prepared.rules,
            &prepared.books,
            prepared.resource_plan,
        )
        .map_err(|error| account_exec_error("account execution failed", error))?;
        let request_encoded =
            owner_envelope_len("alfars-account-backtest-request-v1", &prepared.request)?;
        let market_encoded = owner_envelope_len(AccountMarketSnapshot::codec(), &prepared.market)?;
        let rule_encoded = owner_envelope_len(AccountRuleSnapshot::codec(), &prepared.rules)?;
        let run_encoded = owner_envelope_len(AccountBacktestRecord::codec(), &record)?;
        if [request_encoded, market_encoded, rule_encoded, run_encoded]
            .into_iter()
            .any(|bytes| bytes > artifact_cap)
            || run_encoded > record.resource_plan().result_owner_bytes
            || request_encoded
                .max(market_encoded)
                .max(rule_encoded)
                .max(run_encoded)
                > record.resource_plan().largest_encoding_scratch_bytes
        {
            return Err(LabError::ResourceLimit {
                detail: "account encoded owner exceeds the pre-execution resource plan".into(),
            });
        }
        put_owner(
            self,
            format!("lab.t3.request.{request_key}"),
            "alfars-account-backtest-request-v1",
            &prepared.request,
            artifact_cap,
        )?;
        put_owner(
            self,
            format!("lab.t3.market.{market_key}"),
            AccountMarketSnapshot::codec(),
            &prepared.market,
            artifact_cap,
        )?;
        put_owner(
            self,
            format!("lab.t3.rules.{rule_key}"),
            AccountRuleSnapshot::codec(),
            &prepared.rules,
            artifact_cap,
        )?;
        put_owner(
            self,
            format!("lab.t3.run.{}", record.id().as_str()),
            AccountBacktestRecord::codec(),
            &record,
            artifact_cap.min(record.resource_plan().result_owner_bytes),
        )?;
        let id = record.id().clone();
        drop(record);
        self.get_account_backtest(&id)
    }

    pub fn get_account_backtest(
        &self,
        id: &AccountBacktestId,
    ) -> Result<AccountBacktestRecord, LabError> {
        let (artifact_cap, task_cap) = load_account_run_caps(self, id)?;
        self.reopen_committed_account_backtest_with_limits(id, artifact_cap, task_cap)
    }

    pub fn reopen_committed_account_backtest_with_limits(
        &self,
        id: &AccountBacktestId,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<AccountBacktestRecord, LabError> {
        let projection = load_committed_account_projection(
            self,
            id,
            max_artifact_bytes,
            max_task_allocation_bytes,
        )?;
        let artifact_cap = projection.effective_artifact_cap;
        let task_cap = projection.effective_task_cap;
        if projection.replay_phase_bytes > task_cap {
            return Err(LabError::ResourceLimit {
                detail: "account restart owner decode exceeds the tightened task cap".into(),
            });
        }
        let mut books = Vec::new();
        books
            .try_reserve_exact(projection.run.ordered_opt_runs().len())
            .map_err(|_| LabError::ResourceLimit {
                detail: "account restart Book roster allocation failed".into(),
            })?;
        for run_id in projection.run.ordered_opt_runs() {
            let book_live = alfars_core::resource::live_bytes(&books).map_err(|error| {
                LabError::ResourceLimit {
                    detail: format!("account restart Book accounting failed: {error}"),
                }
            })?;
            let retained = projection
                .live_bytes
                .checked_add(book_live)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "account restart Opt retained-byte overflow".into(),
                })?;
            if retained > task_cap {
                return Err(LabError::ResourceLimit {
                    detail: "account restart owners exceed the tightened task cap".into(),
                });
            }
            let opt =
                self.get_opt_committed_for_account(run_id, artifact_cap, task_cap, retained)?;
            books.push(to_matrix_book(opt)?);
        }
        let recomputed_plan = plan_account_matrix(
            &projection.request,
            &projection.market,
            &projection.rules,
            &books,
        )
        .map_err(|error| account_exec_error("account restart plan", error))?;
        let recomputed = run_account_matrix(
            &projection.request,
            &projection.market,
            &projection.rules,
            &books,
            recomputed_plan,
        )
        .map_err(|error| account_exec_error("account restart execution", error))?;
        if recomputed != projection.run {
            return Err(LabError::Internal(
                "account run changed under committed restart recomputation".into(),
            ));
        }
        Ok(projection.run)
    }

    pub fn run_account_backtest_task(
        &mut self,
        node_id: &super::TaskId,
        inputs: &[String],
        outputs: &[String],
    ) -> Result<super::scheduler::TaskOutcome, LabError> {
        if inputs.len() != 1 {
            return Err(LabError::Internal(
                "typed BacktestRun requires exactly one AccountBacktestRequest".into(),
            ));
        }
        let request: AccountBacktestRequest =
            serde_json::from_str(&inputs[0]).map_err(|error| {
                LabError::Internal(format!("account request decode failed: {error}"))
            })?;
        let fingerprint = request
            .fingerprint()
            .map_err(|error| LabError::Internal(format!("account request identity: {error}")))?;
        if node_id.as_str() != format!("account-backtest-{fingerprint}")
            || outputs != [format!("account-backtest-result-{fingerprint}")]
        {
            return Err(LabError::Internal(
                "AccountBacktest task id/output role mismatch".into(),
            ));
        }
        let prepared = self.prepare_account_backtest(request)?;
        let run = self.complete_account_backtest(prepared)?;
        Ok(super::scheduler::TaskOutcome {
            artifacts: vec![format!("account-backtest:{}", run.id().as_str())],
            audit_ids: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use alfars_core::resource::{AllocationLedger, FixedNodeProbe};
    use serde::{Deserialize, Serialize};

    use super::{
        LabError, OWNER_VERSION, OwnerEnvelopeRef, T3_OPT_BOUND_ZERO_TOLERANCE,
        decode_committed_account_owner_bytes, effective_t3_weights,
    };

    #[derive(Debug, Serialize, Deserialize)]
    struct DecodeOwnerProbe {
        #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
        cells: Vec<u64>,
    }

    fn next_up_positive(value: f64) -> f64 {
        assert!(value.is_finite() && value >= 0.0);
        f64::from_bits(value.to_bits() + 1)
    }

    #[test]
    fn account_matrix_opt_bound_numerical_zero_exact() {
        let original = [-1.9300949757342225e-15, -0.0, 0.4, 0.6];
        let original_bits = original.map(f64::to_bits);
        let effective = effective_t3_weights(&original).expect("measured solver residue");
        assert_eq!(original.map(f64::to_bits), original_bits);
        assert_eq!(effective[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(effective[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(effective[2].to_bits(), original[2].to_bits());
        assert_eq!(effective[3].to_bits(), original[3].to_bits());

        let at_cell_and_mass = [-T3_OPT_BOUND_ZERO_TOLERANCE, 0.5, 0.5];
        let at_effective = effective_t3_weights(&at_cell_and_mass)
            .expect("inclusive per-cell and aggregate boundary");
        assert_eq!(at_effective, [0.0, 0.5, 0.5]);

        let below_cell = -next_up_positive(T3_OPT_BOUND_ZERO_TOLERANCE);
        assert!(effective_t3_weights(&[below_cell, 0.5, 0.5]).is_err());
        assert!(effective_t3_weights(&[-6.0e-13, -6.0e-13, 0.5, 0.5]).is_err());

        let mut inside_sum = 1.0_f64;
        loop {
            let candidate = next_up_positive(inside_sum);
            if candidate - 1.0 > T3_OPT_BOUND_ZERO_TOLERANCE {
                break;
            }
            inside_sum = candidate;
        }
        let outside_sum = next_up_positive(inside_sum);
        assert!(inside_sum - 1.0 <= T3_OPT_BOUND_ZERO_TOLERANCE);
        assert!(outside_sum - 1.0 > T3_OPT_BOUND_ZERO_TOLERANCE);
        assert_eq!(
            effective_t3_weights(&[inside_sum]).expect("representable inclusive sum boundary"),
            [inside_sum]
        );
        assert!(effective_t3_weights(&[outside_sum]).is_err());
    }

    #[test]
    fn account_owner_decode_reservation_failure_is_typed() {
        let payload = DecodeOwnerProbe { cells: vec![1] };
        let bytes = serde_json::to_vec(&OwnerEnvelopeRef {
            format: "alfars-account-decode-probe-v1",
            version: OWNER_VERSION,
            payload: &payload,
        })
        .expect("probe owner encode");
        alfars_core::resource::fail_next_owner_reservation_for_test();
        let mut ledger = AllocationLedger::new(1024 * 1024);
        let error = decode_committed_account_owner_bytes::<DecodeOwnerProbe>(
            Cow::Owned(bytes),
            "alfars-account-decode-probe-v1",
            1024 * 1024,
            &mut ledger,
            &mut FixedNodeProbe::disabled(),
        )
        .expect_err("injected owner reservation must fail");
        assert!(matches!(error, LabError::ResourceLimit { .. }));
    }
}
