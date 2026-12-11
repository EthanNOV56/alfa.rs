# `alfars-mine::{external, llm, provider}` & L1 Credential Convergence Specification

> Layer: **L3 Business / Expression Mining Plane (`alfars-mine`, Depth-0 L3 Leaf · Third Decomposed L3 Crate · Target 100% Legacy-Free)** · Architecture: [alfars-mine.md](../../../architecture/modules/l3/alfars-mine.md) · Governing ADR: [ADR-019](../../../decisions/ADR-019-l3-expression-mining-plane-decomposition.md) (amends [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md) strictly within L1 credential ownership)

This specification defines the caller-first public and crate-internal contracts for:
1. The **L1 upstream credential amendment** (`alfars_persistence::fs::credential::SecretBytes::from_bytes`) enabling `alfars-mine` to exit `tools/policy.toml [architecture.heavy_deps].zeroize` (`3 → 2` crates);
2. The crate-internal shared external HTTP/credential/envelope module (**`external`**) that eliminates transport, bounded-read, secret-handling, and OpenAI JSON envelope duplication while closing **both** baseline credential security defects (`llm::Secret` un-zeroized memory & `"Bearer "` header leak; `provider.rs:513` raw `.env` `std::fs::File::open` filesystem bypass);
3. The **External LLM v1 protocol (`llm`)** serving `alfars-lab::scheduler` over L1 `CheckpointStore` with 100% byte-level compatibility with the `v1_compatibility_witness` harness;
4. The **External LLM v2 named provider protocol (`provider`)** serving `alfars-lab::local_mine` over TOML profiles, L1-secured `.env` credentials, and 3-state CAS checkpoints, including Stage 2 vertically absorbed `MineProviderSelection`, `inspect_provider_checkpoint`, and `verify_completed_provider_source`; and
5. **`Future Extensions (Do Not Implement Yet)`**.

Companion specification:
- [core-gp-search-and-distributed.md](core-gp-search-and-distributed.md) — Core acyclic modules (`error`, `hash`, `grammar`, `records`, `evaluator`, `gp`, `search`, `distributed`), `lib.rs` facade, Stage 1 deletion/relocation/diet/ratchet/CI manifest, and Stage 3 Python core surface.

## Compliance Baseline

- **Strict Peer Orthogonality (`llm ⊥ provider`)**:
  - `external` (`pub(crate) mod external;`) depends strictly on `crate::{error, hash, grammar, records}`, L0a `alfars_core::time::Timestamp`, clean core L1 `alfars_persistence::{PersistenceError, fs::credential::{CredentialReadPolicy, SecretBytes, read_secret_bytes}}`, `reqwest`, `serde`, and `serde_json`.
  - `llm` → `{error, hash, grammar, records, external}` (+ clean core L1 `alfars_persistence::{Checkpoint, CheckpointInsert, CheckpointStore, PersistenceError, PersistenceStore}` + clean core L2 `alfars_expr::OperatorRegistry`).
  - `provider` → `{error, hash, grammar, records, external}` (+ clean core L2 `alfars_expr::OperatorRegistry` + `toml`).
  - Moving `SYSTEM_PROMPT` into `external` and `classify_candidate` into `grammar` eliminates the baseline `provider → llm` cross-edge, establishing strict peer orthogonality `llm ⊥ provider` and `{external, llm, provider} ⊥ {evaluator, gp, search, distributed}`.
- **Zero `zeroize` & Zero Raw Secret File Opens in `alfars-mine`**:
  - `zeroize` is removed from `crates/alfars-mine/Cargo.toml` (`tools/policy.toml [architecture.heavy_deps].zeroize` shrinks `3 → 2`: `["alfars-persistence", "alfars-distributed"]`).
  - **Every** credential buffer — file-loaded tokens, environment-variable tokens, `.env` file contents, and temporary `"Bearer <token>"` authorization header bytes — lives strictly inside L1 `alfars_persistence::fs::credential::SecretBytes` (scrubbed on drop via L1's `Zeroizing<Vec<u8>>`).
  - **Every** secret file read (both v1 `api_key_file` and v2 `.env` files) routes strictly through L1 `alfars_persistence::fs::credential::read_secret_bytes` (zero raw `std::fs::File::open` on credential paths).
- **Single-Attempt Fail-Closed Transport**:
  - Both v1 and v2 share `external::build_blocking_client` enforcing `Policy::none()` (no HTTP redirects), `retry::never()` (no automatic retries on paid requests), and bounded byte reads (never calling `.text()` on HTTP responses).

---

## 1. L1 Upstream Amendment: `SecretBytes::from_bytes` (`alfars-persistence`)

In `crates/alfars-persistence/src/fs/credential.rs` (amending [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md) strictly inside L1's authoritative credential owner):

### 1.1 Public Addition

```rust
impl SecretBytes {
    /// Wraps an owned secret byte vector in a redacted, automatically zeroized
    /// [`SecretBytes`] buffer.
    ///
    /// Ownership of `bytes` moves into `Zeroizing<Vec<u8>>` without copying or
    /// reallocating; every byte in the backing buffer is scrubbed on drop.
    #[must_use]
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self {
            inner: Zeroizing::new(bytes),
        }
    }

    /// Borrows the secret payload bytes. (Existing API, unchanged.)
    pub fn as_slice(&self) -> &[u8] {
        self.inner.as_slice()
    }
}
```

### 1.2 Guarantees & Caller-First Audit (`SecretBytes::from_bytes`)

- **Memory Hygiene**: Moving `Vec<u8>` directly (including `std::env::var(...).into_bytes()`) transfers ownership of the exact heap allocation into `Zeroizing<Vec<u8>>` without leaving un-zeroized intermediate copies; `Debug` unconditionally prints `"SecretBytes([REDACTED])"`.
- **Concrete Cross-Crate Production Callers (Stage 1)**:
  - `crates/alfars-mine/src/external.rs`:
    1. `bearer_authorization_header` — wraps the temporary `b"Bearer " || token` `Vec<u8>` buffer in `SecretBytes::from_bytes` before constructing `reqwest::header::HeaderValue` (`set_sensitive(true)`), scrubbing the temporary buffer immediately on drop.
    2. `read_trimmed_secret_file` — copies the trimmed ASCII token slice from L1 `read_secret_bytes` into a freshly reserved `SecretBytes::from_bytes` buffer (closing un-zeroized `llm::Secret(Vec<u8>)`).
    3. `secret_from_env_var` & `secret_from_trimmed_ascii` — wraps `std::env::var(&name)?.into_bytes()` and parsed `.env` credential literals directly in `SecretBytes::from_bytes` with zero direct `zeroize` dependency in `alfars-mine`.

---

## 2. `external` — Crate-Internal Shared HTTP, Credential & Envelope Layer

`external` (`crates/alfars-mine/src/external.rs`, strictly `pub(crate) mod external;`, **`0` external `pub` symbols**) deduplicates every shared transport, bounded I/O, credential, and OpenAI chat-completions JSON concern between `llm` (v1) and `provider` (v2).

### 2.1 Crate-Internal Constants & Error Adapter

```rust
pub(crate) const SYSTEM_PROMPT: &str = "You generate quantitative factor expressions for alfars. Return one JSON object with exactly this shape: {\"candidates\":[{\"expression\":\"ts_mean(1d:close, 5)\",\"rationale\":\"optional text\"}],\"error\":null}. Use only the supplied fields and operators. Do not return Markdown, prose outside JSON, or any field other than candidates and error.";

pub(crate) const MAX_SECRET_BYTES: usize = 16_384;
pub(crate) const MAX_ENV_BYTES: usize = 1_048_576;

/// Unified crate-internal failure category mapped losslessly to both
/// `ExternalRuntimeError` (v1) and `ProviderError` (v2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BoundedReadError {
    Overflow,
    AllocFailed,
    ReadFailed,
    ExceededCap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CredentialLoadError {
    Resource(&'static str),
    Invalid(&'static str),
}
```

### 2.2 Shared Non-Redirect / Non-Retry HTTP Client & `read_bounded`

```rust
/// Builds the single authoritative blocking HTTP client for external LLM requests.
///
/// Guarantees:
/// - Explicit timeout `Duration::from_micros(timeout_micros)`
/// - `reqwest::redirect::Policy::none()` (never follows 3xx redirects with Bearer auth)
/// - `reqwest::retry::never()` (never silently duplicates paid inference requests)
pub(crate) fn build_blocking_client(
    timeout_micros: u64,
) -> Result<reqwest::blocking::Client, &'static str>;

/// Reads at most `cap` bytes from `reader`, probing `cap + 1` bytes via
/// `try_reserve_exact` + `Read::take` and rejecting oversize payloads *before*
/// any UTF-8 or JSON parsing.
pub(crate) fn read_bounded(
    reader: impl std::io::Read,
    cap: usize,
) -> Result<Vec<u8>, BoundedReadError>;
```

- **Invariants**:
  - Neither `external.rs`, `llm.rs`, nor `provider.rs` may ever call `.text()` on a `reqwest::blocking::Response` (enforced by unit test `mine_external_one_send_no_redirect_or_retry` inspecting both `external.rs` and `llm.rs`).
  - `read_bounded` replaces both duplicate implementations (`llm.rs:679–695` and `provider.rs:574–592`).

### 2.3 Unified L1 Credential Loading & Zeroized Authorization Headers (Security Defects #1 & #2)

```rust
/// Constructs a sensitive `Authorization: Bearer <secret>` HTTP header using a
/// zeroized L1 `SecretBytes::from_bytes` staging buffer scrubbed immediately on drop.
pub(crate) fn bearer_authorization_header(
    secret: &SecretBytes,
) -> Result<reqwest::header::HeaderValue, CredentialLoadError>;

/// Expands leading `~` / `~/` (and `~\` on Windows) using `HOME` (Unix) or
/// `USERPROFILE` falling back to `HOME` (Windows); rejects relative non-home paths.
pub(crate) fn expand_home_path(locator: &str) -> Result<std::path::PathBuf, &'static str>;

/// Reads a private credential file strictly through L1
/// `alfars_persistence::fs::credential::read_secret_bytes`:
/// - `max_bytes`: caller cap (`MAX_SECRET_BYTES = 16_384` for v1 key files; `MAX_ENV_BYTES = 1_048_576` for v2 `.env` files)
/// - `allowed_unix_modes`: `&[0o400, 0o600]`
/// - `require_same_owner`: `true`
/// - `reject_nul_bytes`: `true`
///
/// Enforces Unix `O_NOFOLLOW | O_CLOEXEC`, regular file, `nlink == 1`, `uid == geteuid()`,
/// private owner-only mode, and pre/post-open `(dev, ino)` anti-TOCTOU verification, and
/// Windows NTFS fixed-volume non-reparse owner-only DACL checks.
pub(crate) fn read_private_credential_file(
    path: &std::path::Path,
    max_bytes: usize,
) -> Result<SecretBytes, CredentialLoadError>;

/// Trims ASCII whitespace from a v1 key file loaded via `read_private_credential_file`,
/// returning an owned zeroized `SecretBytes` buffer (rejects empty payloads).
pub(crate) fn load_trimmed_secret_file(locator: &str) -> Result<SecretBytes, CredentialLoadError>;

/// Validates a v2 credential value (trimmed non-empty, `<= MAX_SECRET_BYTES`, strictly
/// printable non-whitespace ASCII `b'!'..=b'~'`) and stores it in `SecretBytes::from_bytes`.
pub(crate) fn secret_from_printable_ascii(raw: &str) -> Result<SecretBytes, CredentialLoadError>;
```

- **Security Defect #1 Closed (`llm::Secret` & `"Bearer "` header leak)**:
  - Baseline `llm::Secret(Vec<u8>)` never zeroized token memory on drop, and `Secret::authorization_header` allocated an un-zeroized `Vec<u8>` containing `"Bearer " + secret`.
  - Both are replaced by L1 `SecretBytes` + `external::bearer_authorization_header`, zeroizing every byte on drop while keeping `zeroize` strictly out of `alfars-mine`.
- **Security Defect #2 Closed (`provider.rs:513` raw `.env` `std::fs::File::open`)**:
  - Baseline `provider.rs:513` called `std::fs::File::open(path)` directly on `.env` files, allowing symlinks, hardlinks, group/world-readable modes (`0o644`), foreign owners, and open-time TOCTOU swaps.
  - Stage 1 replaces `File::open(path)` with `external::read_private_credential_file(path, MAX_ENV_BYTES)` backed by L1 `read_secret_bytes`. Any symlink, hardlink, permissive mode, wrong owner, NUL byte, or oversize `.env` file fails closed with `ProviderError::Credential` (or `ProviderError::Resource` on size cap) before any paid attempt checkpoint is created!
  - `std::env::var(&profile.api_key_env)` immediately transfers ownership via `SecretBytes::from_bytes(value.into_bytes())` so the raw env string is also zeroized on drop.

### 2.4 Shared OpenAI Chat-Completions JSON Envelope Decoder & Candidate Provenance Builder

```rust
pub(crate) struct DecodedChatCompletion<U> {
    pub(crate) id: String,
    pub(crate) model: String,
    pub(crate) finish_reason: String,
    pub(crate) usage: Option<U>,
    pub(crate) candidates: Vec<RawCandidateEntry>,
}

pub(crate) struct RawCandidateEntry {
    pub(crate) expression: String,
    pub(crate) rationale: Option<String>,
}

/// Decodes an OpenAI-compatible chat-completions JSON body and its nested JSON candidate envelope.
///
/// Validation enforced across both v1 and v2:
/// - `outer.choices.len() == 1`
/// - `outer.choices[0].finish_reason == "stop"`
/// - `outer.model == expected_model`
/// - `outer.id` non-empty trimmed (`<= 4096`, no NUL)
/// - Inner `message.content` parses as `{"candidates": [...], "error": null}`:
///   - `strict_inner_fields == false` (v1): tolerates omitted `error` / `rationale` via `#[serde(default)]` (preserves v1 witness parity).
///   - `strict_inner_fields == true` (v2): enforces `#[serde(deny_unknown_fields)]` on both envelope and candidate items.
/// - Rejects `inner.error.is_some()`, `inner.candidates.is_empty()`, or `inner.candidates.len() as u64 > max_candidates`.
pub(crate) fn decode_chat_completion<U: serde::de::DeserializeOwned>(
    bytes: &[u8],
    expected_model: &str,
    max_candidates: u64,
    strict_inner_fields: bool,
) -> Result<DecodedChatCompletion<U>, &'static str>;

/// Shared conversion from accepted `MineExternalCandidateEvidence` rows into
/// `Vec<CandidateExpr>` with `SourceKind::ExternalModel` provenance and
/// `("source_ordinal", ordinal)` metadata (deduplicates `llm.rs:577–596` & `provider.rs:1026–1045`).
pub(crate) fn accepted_candidates_to_exprs(
    candidates: &[MineExternalCandidateEvidence],
    provider_response_id: &str,
    returned_model: &str,
    prompt_hash: &str,
) -> Vec<CandidateExpr>;
```

---

## 3. `llm` — External LLM v1 Protocol (`alfars-lab::scheduler`)

`llm` (`crates/alfars-mine/src/llm.rs`) owns the v1 external LLM protocol over L1 `CheckpointStore`, maintaining **100% byte-level compatibility** with baseline requests, prompts, source batches, and checkpoints (verified by the inlined `#[cfg(test)] mod v1_compatibility_witness`, eliminating standalone `#[path = "provider_v1_witness.rs"]`).

### 3.1 Public Contract

```rust
use std::fmt;

use alfars_persistence::PersistenceStore;
use alfars_persistence::fs::credential::SecretBytes;

pub use crate::error::ExternalRuntimeError;
use crate::grammar::CandidateExpr;
use crate::records::{
    MineExternalModelDecl, MineExternalRequestPlan, MineExternalSourceBatch, MineRunRequest,
};

/// Redacted, automatically zeroized v1 API credential wrapping L1 [`SecretBytes`]
/// (fixes baseline un-zeroized `Secret(Vec<u8>)`).
pub struct Secret(SecretBytes);

impl fmt::Debug for Secret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Secret([REDACTED])")
    }
}

/// Transport seam for v1 single-attempt external LLM execution.
pub trait ExternalWire: Send + Sync {
    fn send_once(
        &self,
        declaration: &MineExternalModelDecl,
        body: &[u8],
        secret: &Secret,
    ) -> Result<Vec<u8>, ExternalRuntimeError>;
}

/// Production synchronous HTTP wire backed by `external::build_blocking_client`
/// (no redirects, no retries, zeroized Bearer header, `external::read_bounded`).
pub struct ReqwestExternalWire;
impl ExternalWire for ReqwestExternalWire { /* ... */ }

#[derive(Clone)]
pub struct PreparedExternalRequest {
    pub plan: MineExternalRequestPlan,
    body: Vec<u8>,
}
impl PreparedExternalRequest {
    #[must_use]
    pub fn body_len(&self) -> usize;
}

#[derive(Clone, Copy)]
pub struct ExternalExecution<'a> {
    pub graph_id: &'a str,
    pub graph_submitted_at_micros: u64,
    pub task_id: &'a str,
    pub execution_instance_id: &'a str,
    pub request_fingerprint: &'a str,
}

pub enum ExternalSourcePreflight {
    Completed(Box<MineExternalSourceBatch>),
    Ready(Secret),
}

/// Validates `(request, declaration)`, serializes the canonical OpenAI JSON prompt/body
/// using `hash::format_date_range_iso` (zero `chrono`), checks `mine_task_allocation_plan`,
/// and computes `prompt_hash` (`b"alfars.mine.external-prompt\0"`) and
/// `request_body_fingerprint` (`b"alfars.mine.external-request-body\0"`) via `hash`.
pub fn prepare_external_request(
    request: &MineRunRequest,
    declaration: &MineExternalModelDecl,
) -> Result<PreparedExternalRequest, ExternalRuntimeError>;

/// Checks L1 `CheckpointStore` key `"lab.mine.external.<execution_instance_id>"`:
/// - Existing `Completed` matching execution/plan → `Ok(ExternalSourcePreflight::Completed(_))` (no credential read!).
/// - Existing `Running` → `Err(ExternalRuntimeError::Ambiguous(local_request_id))` (never resends!).
/// - Absent (`NotFound`) → loads and trims credential via `external::load_trimmed_secret_file(&declaration.api_key_file)`
///   → `Ok(ExternalSourcePreflight::Ready(Secret))`.
pub fn preflight_external_source(
    persistence: &PersistenceStore,
    execution: ExternalExecution<'_>,
    declaration: &MineExternalModelDecl,
    prepared: &PreparedExternalRequest,
) -> Result<ExternalSourcePreflight, ExternalRuntimeError>;

/// Completes a preflighted v1 external request under 2-state L1 CAS (`Running → Completed`).
///
/// Fails closed without resending if an insert race observes an existing `Running` checkpoint
/// (`ExternalRuntimeError::Ambiguous`), or replays an existing `Completed` batch directly.
#[allow(
    clippy::too_many_arguments,
    reason = "Preserves frozen v1 external-source preflighted completion contract consumed by alfars-lab::scheduler"
)]
pub fn complete_external_source_preflighted(
    persistence: &PersistenceStore,
    execution: ExternalExecution<'_>,
    request: &MineRunRequest,
    declaration: &MineExternalModelDecl,
    prepared: &PreparedExternalRequest,
    preflight: ExternalSourcePreflight,
    wire: &dyn ExternalWire,
) -> Result<MineExternalSourceBatch, ExternalRuntimeError>;

/// Extracts accepted candidates with `SourceKind::ExternalModel` provenance via `external::accepted_candidates_to_exprs`.
#[must_use]
pub fn accepted_external_candidates(source: &MineExternalSourceBatch) -> Vec<CandidateExpr>;

/// Re-validates a persisted/replayed `MineExternalSourceBatch` against `(request, prepared)`
/// and re-runs `grammar::classify_candidate` on every candidate to detect nested disposition drift.
pub fn validate_external_source_against_request(
    source: &MineExternalSourceBatch,
    request: &MineRunRequest,
    prepared: &PreparedExternalRequest,
) -> Result<(), ExternalRuntimeError>;
```

### 3.2 Stage 1 Cleanup & Caller-First Audit (`llm`)

- **Eliminated Production `unreachable!` (`llm.rs:401`)**: `complete_external_source_preflighted` uses an exhaustive `let secret = match preflight { ExternalSourcePreflight::Completed(source) => return Ok(*source), ExternalSourcePreflight::Ready(secret) => secret };`.
- **Demoted / Moved Symbols (`0` external callers)**:
  - `SYSTEM_PROMPT` → moved to `external.rs` (`pub(crate)`), breaking `provider → llm`.
  - `classify_candidate` → moved to `grammar.rs` (`pub fn`), unifying grammar admission.
  - `load_secret` → demoted to private helper inside `llm.rs` delegating to `external::load_trimmed_secret_file` (`0` external callers).
  - `complete_external_source` (`#[cfg(test)]`) → remains `#[cfg(test)]` private test convenience wrapper inside `llm.rs`.
  - `provider_v1_witness.rs` → inlined as `#[cfg(test)] mod v1_compatibility_witness` (deleting `#[path]`).

| `pub` Symbol | Concrete Cross-File Production Callers (`crate/file:line`) |
|---|---|
| `ExternalRuntimeError` | `crates/alfars-lab/src/scheduler.rs:2445–2457,7511,7693,7777` |
| `Secret`, `ExternalWire`, `ReqwestExternalWire` | `crates/alfars-lab/src/scheduler.rs:2481,2494,7505–7510,7687–7692,7771–7776` |
| `PreparedExternalRequest`, `PreparedExternalRequest::body_len` | `crates/alfars-lab/src/scheduler.rs:2534,2542` |
| `ExternalExecution`, `ExternalSourcePreflight` | `crates/alfars-lab/src/scheduler.rs:2563,2587,2759` |
| `prepare_external_request` | `crates/alfars-lab/src/scheduler.rs:2534,3037` |
| `preflight_external_source` | `crates/alfars-lab/src/scheduler.rs:2561` |
| `complete_external_source_preflighted` | `crates/alfars-lab/src/scheduler.rs:2757` |
| `accepted_external_candidates` | `crates/alfars-lab/src/scheduler.rs:2775,3041` |
| `validate_external_source_against_request` | `crates/alfars-lab/src/scheduler.rs:2773,3039` |

---

## 4. `provider` — External LLM v2 Named Profiles, 3-State CAS & Stage 2 Absorption

`provider` (`crates/alfars-mine/src/provider.rs`) owns the v2 named provider protocol (`format_version = 2`), serving `alfars-lab::local_mine` and `alfars-lab::local_mine_named`. It enforces a **3-state durable CAS lifecycle (`Running → Received → Completed`)** so a paid HTTP response is durably committed *before* JSON decoding or candidate admission, ensuring decoding errors or process crashes never trigger a duplicate paid API call.

### 4.1 Stage 1 Core Public Contract

```rust
use std::path::Path;

use serde::{Deserialize, Serialize};

pub use crate::error::ProviderError;
use crate::grammar::CandidateExpr;
use crate::records::{MineExternalCandidateEvidence, MineRunRequest};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineProviderTransport {
    #[serde(rename = "openai_json")]
    OpenAiJson,
    #[serde(rename = "deepseek_json")]
    DeepSeekJson,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MineProviderThinking {
    Enabled,
    Disabled,
}

/// Frozen named provider configuration (never holds a secret value; only `api_key_env` name).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineProviderProfileV2 {
    pub format_version: u16,
    pub name: String,
    pub transport: MineProviderTransport,
    pub endpoint: String,
    pub model: String,
    pub expected_returned_model: String,
    pub api_key_env: String,
    pub request_template: String,
    pub max_candidates: u64,
    pub timeout_micros: u64,
    pub temperature: Option<f64>,
    pub max_tokens: u64,
    pub max_response_bytes: u64,
    pub max_requests: u64,
    pub thinking: Option<MineProviderThinking>,
    pub reasoning_effort: Option<String>,
}
impl MineProviderProfileV2 {
    /// Reads TOML config bounded by `MAX_CONFIG_BYTES = 4_194_304` via `external::read_bounded`
    /// and selects `[mine.providers.<name>]`. Never leaks TOML parser diagnostics.
    pub fn from_config_file(path: &Path, name: &str) -> Result<Self, ProviderError>;
    pub fn from_toml(text: &str, name: &str) -> Result<Self, ProviderError>;
    /// Enforces transport-specific option matrices:
    /// - `OpenAiJson`: finite `temperature ∈ [0.0, 2.0]`, `thinking.is_none()`, `reasoning_effort.is_none()`
    /// - `DeepSeekJson` + `Disabled`: finite `temperature ∈ [0.0, 2.0]`, `reasoning_effort.is_none()`, `max_tokens <= 393_216`
    /// - `DeepSeekJson` + `Enabled`: `temperature.is_none()`, `reasoning_effort ∈ {"low", "high", "max"}`, `max_tokens <= 393_216`
    /// Plus `format_version == 2`, `max_candidates ∈ 1..=16`, `max_requests == 1`, `max_response_bytes ∈ 1..=1_048_576`,
    /// strict HTTPS `/chat/completions` URL with no auth/query/fragment.
    pub fn validate(&self) -> Result<(), ProviderError>;
    pub fn deterministic_fingerprint(&self) -> Result<String, ProviderError>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineProviderRequestPlanV2 {
    pub format_version: u16,
    pub profile: MineProviderProfileV2,
    pub profile_fingerprint: String,
    pub request_fingerprint: String,
    pub prompt_hash: String,
    pub request_body_fingerprint: String,
    pub planned_peak_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct PreparedProviderRequestV2 {
    pub plan: MineProviderRequestPlanV2,
    body: Vec<u8>,
}
impl PreparedProviderRequestV2 {
    /// Derives `"mine.provider.v2.<sha256>"` over domain `"alfars.mine.provider-owner.v2\0"`.
    pub fn checkpoint_key(&self, owner: &str) -> Result<String, ProviderError>;
    #[must_use]
    pub fn planned_peak_bytes(&self) -> u64;
    /// Checked checkpoint byte cap: `max_response_bytes * 16 + 65_536`.
    #[must_use]
    pub fn checkpoint_byte_cap(&self) -> u64;
}

/// Atomic durable checkpoint port implemented by `alfars-lab` warehouse journals.
/// A `false` return from `insert_if_absent` or `compare_exchange` indicates a lost race
/// and NEVER authorizes resending a paid request.
pub trait ProviderCheckpointStore {
    fn load(&self, key: &str) -> Result<Option<Vec<u8>>, String>;
    fn insert_if_absent(&self, key: &str, bytes: &[u8]) -> Result<bool, String>;
    fn compare_exchange(&self, key: &str, expected: &[u8], next: &[u8]) -> Result<bool, String>;
}

/// Complete HTTP response or bounded prefix observed prior to a body read error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderResponseV2 {
    pub status: u16,
    pub body: Vec<u8>,
    pub body_complete: bool,
}
impl ProviderResponseV2 {
    pub fn deterministic_fingerprint(&self) -> Result<String, ProviderError>;
}

/// Optional token counters (`None` means unreported by provider, never zero).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderTokenUsageV2 {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub prompt_cache_hit_tokens: Option<u64>,
    pub prompt_cache_miss_tokens: Option<u64>,
    pub completion_tokens_details: Option<ProviderCompletionTokensV2>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCompletionTokensV2 {
    pub reasoning_tokens: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderSourceBatchV2 { /* 17 frozen fields */ }
impl ProviderSourceBatchV2 {
    pub fn validate(&self) -> Result<(), ProviderError>;
    pub fn encode_canonical(&self) -> Result<Vec<u8>, ProviderError>;
    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, ProviderError>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProviderRequestStateV2 {
    Running,
    Received,
    Completed { source_batch: Box<ProviderSourceBatchV2> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderRequestCheckpointV2 {
    pub format_version: u16,
    pub owner: String,
    pub plan: MineProviderRequestPlanV2,
    pub response: Option<ProviderResponseV2>,
    pub state: ProviderRequestStateV2,
    pub deterministic_fingerprint: String,
}
impl ProviderRequestCheckpointV2 {
    pub fn validate(&self) -> Result<(), ProviderError>;
    pub fn encode_canonical(&self) -> Result<Vec<u8>, ProviderError>;
    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, ProviderError>;
}

/// Prepares a neutral GP scoring adapter (`request.source == Gp && request.test.is_none()`)
/// and v2 profile into a frozen, allocation-checked [`PreparedProviderRequestV2`].
pub fn prepare_provider_request(
    request: &MineRunRequest,
    profile: &MineProviderProfileV2,
) -> Result<PreparedProviderRequestV2, ProviderError>;

/// Executes or replays a v2 provider request under 3-state durable CAS
/// (`Running → Received → Completed`), loading credentials via environment variable
/// (moved immediately into L1 `SecretBytes::from_bytes`) or fallback explicit `.env` file
/// opened strictly via L1 `read_secret_bytes` (`0o400`/`0o600`, `O_NOFOLLOW`, owner check).
pub fn complete_provider_request(
    store: &dyn ProviderCheckpointStore,
    owner: &str,
    request: &MineRunRequest,
    prepared: &PreparedProviderRequestV2,
    env_file: Option<&Path>,
) -> Result<ProviderSourceBatchV2, ProviderError>;

/// Extracts accepted candidates with `SourceKind::ExternalModel` provenance via `external::accepted_candidates_to_exprs`.
#[must_use]
pub fn accepted_provider_candidates(source: &ProviderSourceBatchV2) -> Vec<CandidateExpr>;
```

### 4.2 Stage 1 Security, Lint & Visibility Fixes (`provider`)

1. **L1 `.env` Credential Hardening (Security Defect #2)**:
   - Credential resolution order preserved identically:
     1. `std::env::var(&profile.api_key_env)` — if present, immediately wrapped via `SecretBytes::from_bytes(value.into_bytes())` and validated as printable ASCII (`external::secret_from_printable_ascii`); if `NotUnicode`, fails closed with `ProviderError::Credential`.
     2. If `NotPresent`, requires `Some(path) = env_file`; reads `path` via `external::read_private_credential_file(path, MAX_ENV_BYTES)` (**L1 `read_secret_bytes`** — replacing raw `std::fs::File::open(path)` at `provider.rs:513`), parses strict literal `KEY=VALUE` / `export KEY=VALUE` without shell interpolation or duplicate keys, and returns `SecretBytes`.
2. **Eliminated Production `unreachable!` (`provider.rs:1192`)**:
   - `observe_provider_checkpoint` folds `ProviderRequestStateV2::Running => return Err(ProviderError::Ambiguous(key.into()))` directly into a single exhaustive `match &checkpoint.state`.
3. **Internalized Zero-External-Caller Items**:
   - `ProviderSecret` (`0` external callers) → deleted and replaced internally by L1 `SecretBytes`.
   - `ProviderWire` & `complete_provider_request_with_wire` (`0` external callers) → demoted to private inside `provider.rs` (exercised by inlined `#[cfg(test)] mod tests`).
   - `provider_tests.rs` → inlined as `#[cfg(test)] mod tests` (eliminating `#[path = "provider_tests.rs"]`, repairing stale `current_exe()` filter at line `281` to `"provider::tests::local_mine_provider_environment_precedence"`, keeping `"1 passed"` check, and applying `0o600` Unix permissions on the temporary `.env` fixture so L1 `read_secret_bytes` accepts it!).

### 4.3 Stage 2 Vertically Absorbed Group 3 (`Replace-Don't-Append`)

Stage 2 vertically absorbs Provider V2 selection, read-only checkpoint inspection, and completed-source verification from `crates/alfars-lab/src/{local_mine.rs, local_mine_named.rs}` and deletes the upstream copies in the same commit:

```rust
/// Named TOML profile selector relocated from `crates/alfars-lab/src/local_mine.rs:248–253`
/// (re-exported by `alfars-lab` for compatibility and imported by `alfars-py`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineProviderSelection {
    pub config_path: String,
    pub profile_name: String,
}

impl MineProviderSelection {
    /// Validates non-empty trimmed `config_path` and `profile_name`, then loads and validates
    /// the selected [`MineProviderProfileV2`] via `MineProviderProfileV2::from_config_file`.
    pub fn load_profile(&self) -> Result<MineProviderProfileV2, ProviderError>;
}

/// Read-only inspection of a durable Provider V2 checkpoint for `(owner, request, profile)`.
///
/// Behavior:
/// 1. Prepares the deterministic plan via `prepare_provider_request(request, profile)?`
///    and derives `key = prepared.checkpoint_key(owner)?`.
/// 2. Loads `store.load(&key)` (never writes, never sends network traffic).
/// 3. Returns `Ok(None)` if absent; otherwise verifies `bytes.len() as u64 <= prepared.checkpoint_byte_cap()`,
///    decodes `ProviderRequestCheckpointV2::decode_canonical(&bytes)?`, checks
///    `checkpoint.owner == owner && checkpoint.plan == prepared.plan`, and returns `Ok(Some(checkpoint))`.
pub fn inspect_provider_checkpoint(
    store: &dyn ProviderCheckpointStore,
    owner: &str,
    request: &MineRunRequest,
    profile: &MineProviderProfileV2,
) -> Result<Option<ProviderRequestCheckpointV2>, ProviderError>;

/// Verifies that a durable Provider V2 checkpoint exists in `store` for `(owner, request, profile)`,
/// is in [`ProviderRequestStateV2::Completed`], and matches `expected_source` byte-for-byte.
///
/// Behavior:
/// 1. Validates `expected_source.validate()?`.
/// 2. Calls `inspect_provider_checkpoint(store, owner, request, profile)?`; returns
///    `Err(ProviderError::Invalid("completed provider attempt missing"))` if `None`.
/// 3. Requires `ProviderRequestStateV2::Completed { source_batch }` with
///    `source_batch.as_ref() == expected_source`, failing closed with
///    `ProviderError::Invalid` otherwise. Never triggers network I/O or writes to `store`.
pub fn verify_completed_provider_source(
    store: &dyn ProviderCheckpointStore,
    owner: &str,
    request: &MineRunRequest,
    profile: &MineProviderProfileV2,
    expected_source: &ProviderSourceBatchV2,
) -> Result<(), ProviderError>;
```

### 4.4 Caller-First Audit (`provider`)

| `pub` Symbol | Stage | Concrete Cross-File Production Callers (`crate/file:line`) |
|---|---|---|
| `ProviderError` | 1 | `crates/alfars-lab/src/{local_mine.rs:211–218, local_mine_named.rs:245,252,850,871, local_mine_named_records.rs:449,611}` |
| `MineProviderTransport`, `MineProviderThinking`, `MineProviderProfileV2` | 1 | `crates/alfars-lab/src/{local_mine.rs:17,367,701,716, local_mine_named_records.rs:39,447, local_mine_provider_test.rs:6,65}` |
| `MineProviderRequestPlanV2`, `PreparedProviderRequestV2` (`checkpoint_key`, `planned_peak_bytes`, `checkpoint_byte_cap`) | 1 | `crates/alfars-lab/src/{local_mine.rs:747,1020–1033,1144,1219–1234, local_mine_named.rs:244–253,849–854, local_mine_named_records.rs:448,610–617}` |
| `ProviderCheckpointStore` | 1 | `crates/alfars-lab/src/{local_mine.rs:17,1026,1226, local_mine_named.rs:226,248,855, local_mine_provider_test.rs:95,100}` |
| `ProviderResponseV2`, `ProviderTokenUsageV2`, `ProviderCompletionTokensV2` | 1 | `ProviderRequestCheckpointV2::response` (`crates/alfars-lab/src/local_mine_provider_test.rs:103`), `ProviderSourceBatchV2::usage` (`local_mine_provider_test.rs:137`) |
| `ProviderSourceBatchV2`, `ProviderRequestStateV2`, `ProviderRequestCheckpointV2` | 1 | `crates/alfars-lab/src/{local_mine.rs:400,1029,1039,1230,1238, local_mine_named.rs:251,257, local_mine_named_records.rs:15,81}` |
| `prepare_provider_request`, `complete_provider_request`, `accepted_provider_candidates` | 1 | `crates/alfars-lab/src/{local_mine.rs:747,1020,1144,1149,1159,1219, local_mine_named.rs:244,849,864,874, local_mine_named_records.rs:448,610}` |
| `MineProviderSelection` (+ `load_profile`) | 2 | Replaces definition at `crates/alfars-lab/src/local_mine.rs:248–253`; called by `crates/alfars-lab/src/local_mine.rs:246,704–712`, `crates/alfars-lab/src/lib.rs:170`, `crates/alfars-py/src/mine.rs:17,29` |
| `inspect_provider_checkpoint` | 2 | Replaces inline checkpoint inspection at `crates/alfars-lab/src/local_mine.rs:1016–1048`, `crates/alfars-lab/src/local_mine_named.rs:848–857`, and intra-crate `verify_completed_provider_source` |
| `verify_completed_provider_source` | 2 | Replaces both duplicate completion verifiers at `crates/alfars-lab/src/local_mine.rs:1216–1247` and `crates/alfars-lab/src/local_mine_named.rs:234–266` (`result_provider_complete`) |

---

## 5. Future Extensions (Do Not Implement Yet)

The following capabilities are deliberately **excluded** from ADR-019 Stages 1–3 and MUST NOT be added speculatively (zero supply-side APIs ahead of concrete demand):

1. **`DirectedMineCandidate`, `directed_definition`, and `expand_directed_definitions` Absorption** (`crates/alfars-lab/src/local_mine.rs:63–205`):
   - Deferred to the future `alfars-lab` L3 decomposition ADR because `directed_definition` currently imports `alfars_expr::legacy::{factor_warehouse, registry}`. Absorbing it into `alfars-mine` prior to retiring those L2 legacy dependencies would immediately break `alfars-mine`'s 100% legacy-free Depth-0 invariant.
2. **Async HTTP & Streaming Provider Transport**:
   - `alfars-mine` intentionally drops `tokio` and retains synchronous `reqwest::blocking` with `Policy::none()`, `retry::never()`, and `read_bounded` so memory bounds and single-attempt paid semantics remain trivially auditable. Async or streaming transports require a dedicated RFC with bounded backpressure and durable partial-stream checkpointing.
3. **Thread-Safe (`Sync`) `PanelFitnessEvaluator`**:
   - `PanelFitnessEvaluator` currently uses `RefCell<PanelCache>` and `Cell<u64>` counters (`!Sync`), matching single-threaded deterministic `run_gp_search` and `run_external_search`. If a future multi-threaded shared evaluator is warranted, migrate interior mutability to `std::sync::Mutex` / `AtomicU64` while strictly preserving canonical deterministic evaluation order.
4. **Consolidating External LLM v1 (`llm`) and Provider v2 (`provider`) Wire Formats**:
   - Both protocols remain active peer modules over the shared `external` transport layer (`llm ⊥ provider`) until `alfars-lab::scheduler` retires the v1 `MineExternalModelDecl` / `CheckpointStore` workflow in its own L3 ADR.
