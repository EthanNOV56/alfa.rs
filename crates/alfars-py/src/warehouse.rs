//! Stateless L4 Python core entrypoints for `alfars-warehouse` (ADR-018 Stage 3).
//!
//! Exposes three 3-place synchronized functions giving clean core L3 `promotion`
//! and `retention` direct L4 production callers:
//! - `verify_artifact_closure`: canonical sealing / integrity verification proving
//!   `materialized_cache_hint` exclusion and fail-closed single-field tamper rejection.
//! - `promote_warehouse_closure`: end-to-end `ResearchRw` -> `AuditEngine` (WAL or
//!   in-memory) -> L1 `CheckpointStore` -> `ProductionRo` admission pipeline.
//! - `sweep_warehouse_blobs`: mode-guarded L3 Mark (`BlobRetentionPolicy` +
//!   `ResearchBlobPin`) -> L1 Sweep (`BlobStore::sweep_unreferenced`) reclamation.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

use pyo3::exceptions::{
    PyFileNotFoundError, PyKeyError, PyPermissionError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyList, PyString};

use alfars_audit::{AuditEngine, AuditError, AuditWalConfig, SignerHandle};
use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::domain_ids::warehouse::WarehouseBatchId;
use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, ArtifactClosureId, ArtifactClosureInput, ArtifactKind, ClosureError,
    WarehouseMode,
};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{FrozenClock, Timestamp};
use alfars_persistence::blob::{BlobStore, BlobStoreConfig};
use alfars_persistence::wal::WalOpenMode;
use alfars_persistence::{CheckpointStore, PersistenceError, PersistenceStore};
#[cfg(target_os = "linux")]
use alfars_persistence::{
    PersistenceLimits, ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore,
};
use alfars_warehouse::{
    ARTIFACT_CHUNK_BYTES, BlobRetentionPolicy, FactorWarehouseConfig, FactorWarehouseStore,
    ResearchBlobPin, WAREHOUSE_FORMAT_VERSION, admit_promoted_closure, closure_persistence_key,
    promote_closure,
};

use super::AlfarsError;

const UNSEALED_CLOSURE_KEYS: &[&str] = &[
    "kind",
    "source_namespace",
    "source_artifact_id",
    "source_batch_id",
    "dependency_ids",
    "recipe_canonical_json",
    "preprocessing_params_json",
    "code_git_hash",
    "created_at_micros",
    "payload",
    "materialized_cache_hint",
];

const SEALED_ONLY_CLOSURE_KEYS: &[&str] =
    &["format_version", "id", "payload_sha256", "payload_bytes"];

fn normalize_abs_path(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<PathBuf> {
    if obj.is_instance_of::<PyBool>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be a str or os.PathLike[str]"
        )));
    }
    let raw: PathBuf = obj
        .extract()
        .map_err(|_| PyTypeError::new_err(format!("{field} must be a str or os.PathLike[str]")))?;
    if raw.as_os_str().is_empty() || raw.to_str().is_some_and(|s| s.trim().is_empty()) {
        return Err(PyValueError::new_err(format!("{field} must be non-empty")));
    }
    let abs = if raw.is_absolute() {
        raw
    } else {
        std::env::current_dir()
            .map_err(|err| AlfarsError::new_err(format!("failed to resolve cwd: {err}")))?
            .join(raw)
    };
    let mut normalized = PathBuf::new();
    for component in abs.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(PyValueError::new_err(format!(
                        "{field} cannot traverse above filesystem root"
                    )));
                }
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    if normalized == Path::new("/") {
        return Err(PyValueError::new_err(format!(
            "{field} must not be the filesystem root"
        )));
    }
    Ok(normalized)
}

fn default_warehouse_config(root: PathBuf, namespace: String) -> FactorWarehouseConfig {
    FactorWarehouseConfig {
        format_version: WAREHOUSE_FORMAT_VERSION,
        research_namespace: namespace,
        root,
        max_artifact_bytes: 2 * ARTIFACT_CHUNK_BYTES as u64,
        max_inline_metadata_bytes: 64 * 1024,
        max_batch_metadata_bytes: 256 * 1024,
        max_batch_metadata_rows: 64,
        max_batch_candidates: 64,
        max_query_rows: 32,
        orphan_grace_micros: 60_000_000,
    }
}

fn parse_warehouse_mode(raw: &str, field: &str) -> PyResult<WarehouseMode> {
    match raw {
        "research_rw" => Ok(WarehouseMode::ResearchRw),
        "production_ro" => Ok(WarehouseMode::ProductionRo),
        other => Err(PyValueError::new_err(format!(
            "{field} must be 'research_rw' or 'production_ro' (got {other:?})"
        ))),
    }
}

fn open_warehouse_store(
    config: &FactorWarehouseConfig,
    mode: WarehouseMode,
) -> PyResult<FactorWarehouseStore> {
    let res = match mode {
        WarehouseMode::ResearchRw => FactorWarehouseStore::open_research_rw(config),
        WarehouseMode::ProductionRo => FactorWarehouseStore::open_production_ro(config),
    };
    res.map_err(map_persistence_py_err)
}

fn mapping_get<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
    context: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Ok(d) = obj.cast::<PyDict>() {
        return d.get_item(key);
    }
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || !obj.hasattr("keys")?
        || !obj.hasattr("__getitem__")?
    {
        return Err(PyTypeError::new_err(format!("{context} must be a mapping")));
    }
    match obj.get_item(key) {
        Ok(val) => Ok(Some(val)),
        Err(err) if err.is_instance_of::<PyKeyError>(obj.py()) => Ok(None),
        Err(err) => Err(err),
    }
}

fn mapping_keys(obj: &Bound<'_, PyAny>, context: &str) -> PyResult<HashSet<String>> {
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut keys = HashSet::with_capacity(d.len());
        for k in d.keys() {
            let s: String = k
                .extract()
                .map_err(|_| PyTypeError::new_err(format!("{context} keys must be strings")))?;
            keys.insert(s);
        }
        return Ok(keys);
    }
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || !obj.hasattr("keys")?
        || !obj.hasattr("__getitem__")?
    {
        return Err(PyTypeError::new_err(format!("{context} must be a mapping")));
    }
    let keys_iter = obj.call_method0("keys")?;
    let mut keys = HashSet::new();
    for k in keys_iter.try_iter()? {
        let s: String = k?
            .extract()
            .map_err(|_| PyTypeError::new_err(format!("{context} keys must be strings")))?;
        keys.insert(s);
    }
    Ok(keys)
}

fn require_mapping_field<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
    context: &str,
) -> PyResult<Bound<'py, PyAny>> {
    mapping_get(obj, key, context)?
        .ok_or_else(|| PyValueError::new_err(format!("{context} missing required field '{key}'")))
}

fn extract_str_field(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<String> {
    obj.extract::<String>()
        .map_err(|_| PyTypeError::new_err(format!("{field} must be a str")))
}

fn extract_opt_str_field(obj: Option<Bound<'_, PyAny>>, field: &str) -> PyResult<Option<String>> {
    match obj {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => extract_str_field(&v, field).map(Some),
    }
}

fn extract_u64_field(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<u64> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be a non-negative int, not bool"
        )));
    }
    if let Ok(v) = obj.extract::<u64>() {
        return Ok(v);
    }
    if let Ok(signed) = obj.extract::<i64>() {
        if signed < 0 {
            return Err(PyValueError::new_err(format!(
                "{field} must be >= 0 (got {signed})"
            )));
        }
        return u64::try_from(signed)
            .map_err(|_| PyValueError::new_err(format!("{field} out of u64 range")));
    }
    Err(PyTypeError::new_err(format!(
        "{field} must be a non-negative int"
    )))
}

fn extract_u16_field(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<u16> {
    let val = extract_u64_field(obj, field)?;
    u16::try_from(val)
        .map_err(|_| PyValueError::new_err(format!("{field} out of u16 range (got {val})")))
}

fn extract_payload_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "payload must be bytes, bytearray, or a sequence of ints in 0..=255",
        ));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(b.as_bytes().to_vec());
    }
    if let Ok(ba) = obj.cast::<PyByteArray>() {
        return Ok(ba.to_vec());
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("payload must be bytes, bytearray, or a sequence of ints in 0..=255")
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if elem.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "payload sequence elements must be ints in 0..=255, not bool",
            ));
        }
        let val = elem.extract::<i64>().map_err(|_| {
            PyTypeError::new_err("payload sequence elements must be ints in 0..=255")
        })?;
        let byte = u8::try_from(val).map_err(|_| {
            PyValueError::new_err(format!("payload byte out of range 0..=255 (got {val})"))
        })?;
        out.push(byte);
    }
    Ok(out)
}

fn parse_artifact_kind(raw: &str) -> PyResult<ArtifactKind> {
    match raw {
        "factor" => Ok(ArtifactKind::Factor),
        "model" => Ok(ArtifactKind::Model),
        "alpha" => Ok(ArtifactKind::Alpha),
        "book" => Ok(ArtifactKind::Book),
        "run" => Ok(ArtifactKind::Run),
        "trial_ledger" => Ok(ArtifactKind::TrialLedger),
        "release_package" => Ok(ArtifactKind::ReleasePackage),
        other => Err(PyValueError::new_err(format!(
            "unknown artifact kind {other:?} (expected 'factor', 'model', 'alpha', 'book', 'run', 'trial_ledger', or 'release_package')"
        ))),
    }
}

fn parse_dependency_ids(obj: Option<Bound<'_, PyAny>>) -> PyResult<Vec<ArtifactClosureId>> {
    let Some(val) = obj else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    if val.is_instance_of::<PyString>() || val.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "dependency_ids must be a sequence of 64-char lowercase hex strings",
        ));
    }
    let iter = val.try_iter().map_err(|_| {
        PyTypeError::new_err("dependency_ids must be a sequence of 64-char lowercase hex strings")
    })?;
    let mut deps = Vec::new();
    for item in iter {
        let dep_str = extract_str_field(&item?, "dependency_ids[]")?;
        let parsed = ArtifactClosureId::parse(dep_str)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        deps.push(parsed);
    }
    Ok(deps)
}

fn parse_closure(obj: &Bound<'_, PyAny>, allow_unsealed: bool) -> PyResult<ArtifactClosure> {
    if let Ok(s) = obj.cast::<PyString>() {
        let text = s.to_str()?;
        return serde_json::from_str::<ArtifactClosure>(text)
            .map_err(|err| PyValueError::new_err(format!("invalid artifact closure JSON: {err}")));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        let text = std::str::from_utf8(b.as_bytes()).map_err(|err| {
            PyValueError::new_err(format!("artifact closure bytes are not valid UTF-8: {err}"))
        })?;
        return serde_json::from_str::<ArtifactClosure>(text)
            .map_err(|err| PyValueError::new_err(format!("invalid artifact closure JSON: {err}")));
    }

    if obj.is_instance_of::<PyBool>() || !obj.hasattr("keys")? || !obj.hasattr("__getitem__")? {
        return Err(PyTypeError::new_err(
            "closure must be a JSON str, bytes, or Mapping",
        ));
    }

    let keys = mapping_keys(obj, "closure")?;
    for key in &keys {
        if !UNSEALED_CLOSURE_KEYS.contains(&key.as_str())
            && !SEALED_ONLY_CLOSURE_KEYS.contains(&key.as_str())
        {
            return Err(PyValueError::new_err(format!(
                "unknown artifact closure field {key:?}"
            )));
        }
    }

    let has_sealed_fields = SEALED_ONLY_CLOSURE_KEYS.iter().any(|k| keys.contains(*k));

    let kind_str = extract_str_field(&require_mapping_field(obj, "kind", "closure")?, "kind")?;
    let kind = parse_artifact_kind(&kind_str)?;
    let source_namespace = extract_str_field(
        &require_mapping_field(obj, "source_namespace", "closure")?,
        "source_namespace",
    )?;
    let source_artifact_id = extract_str_field(
        &require_mapping_field(obj, "source_artifact_id", "closure")?,
        "source_artifact_id",
    )?;
    let source_batch_id = match extract_opt_str_field(
        mapping_get(obj, "source_batch_id", "closure")?,
        "source_batch_id",
    )? {
        None => None,
        Some(raw) => Some(
            WarehouseBatchId::parse(raw)
                .map_err(|err| PyValueError::new_err(format!("invalid source_batch_id: {err}")))?,
        ),
    };
    let dependency_ids = parse_dependency_ids(mapping_get(obj, "dependency_ids", "closure")?)?;
    let recipe_canonical_json = extract_str_field(
        &require_mapping_field(obj, "recipe_canonical_json", "closure")?,
        "recipe_canonical_json",
    )?;
    let preprocessing_params_json = extract_str_field(
        &require_mapping_field(obj, "preprocessing_params_json", "closure")?,
        "preprocessing_params_json",
    )?;
    let code_git_hash = extract_str_field(
        &require_mapping_field(obj, "code_git_hash", "closure")?,
        "code_git_hash",
    )?;
    let created_at_micros = extract_u64_field(
        &require_mapping_field(obj, "created_at_micros", "closure")?,
        "created_at_micros",
    )?;
    let payload = extract_payload_bytes(&require_mapping_field(obj, "payload", "closure")?)?;
    let materialized_cache_hint = extract_opt_str_field(
        mapping_get(obj, "materialized_cache_hint", "closure")?,
        "materialized_cache_hint",
    )?;

    if has_sealed_fields {
        let format_version = extract_u16_field(
            &require_mapping_field(obj, "format_version", "closure")?,
            "format_version",
        )?;
        let id_str = extract_str_field(&require_mapping_field(obj, "id", "closure")?, "id")?;
        let id = ArtifactClosureId::parse(id_str)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let payload_sha256 = extract_str_field(
            &require_mapping_field(obj, "payload_sha256", "closure")?,
            "payload_sha256",
        )?;
        let payload_bytes = extract_u64_field(
            &require_mapping_field(obj, "payload_bytes", "closure")?,
            "payload_bytes",
        )?;
        Ok(ArtifactClosure {
            format_version,
            id,
            kind,
            source_namespace,
            source_artifact_id,
            source_batch_id,
            dependency_ids,
            recipe_canonical_json,
            preprocessing_params_json,
            payload_sha256,
            payload_bytes,
            code_git_hash,
            created_at_micros,
            payload,
            materialized_cache_hint,
        })
    } else if allow_unsealed {
        let sealed = ArtifactClosure::seal(ArtifactClosureInput {
            kind,
            source_namespace,
            source_artifact_id,
            source_batch_id,
            dependency_ids,
            recipe_canonical_json,
            preprocessing_params_json,
            code_git_hash,
            created_at_micros,
            payload,
        })
        .map_err(map_closure_py_err)?;
        Ok(sealed.with_materialized_cache_hint(materialized_cache_hint))
    } else {
        Err(PyValueError::new_err(
            "sealed artifact closure requires 'format_version', 'id', 'payload_sha256', and 'payload_bytes'",
        ))
    }
}

fn parse_approval_id(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<ApprovalId>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "approval_id must be a non-negative int, decimal str, or None, not bool",
        ));
    }
    if let Ok(s) = val.cast::<PyString>() {
        let text = s.to_str()?;
        if text.is_empty() || text.trim() != text || !text.bytes().all(|b| b.is_ascii_digit()) {
            return Err(PyValueError::new_err(format!(
                "approval_id string must be canonical unsigned digits (got {text:?})"
            )));
        }
        let parsed = text.parse::<u64>().map_err(|_| {
            PyValueError::new_err(format!("approval_id out of u64 range (got {text:?})"))
        })?;
        return Ok(Some(ApprovalId::new(parsed)));
    }
    let v = extract_u64_field(val, "approval_id")?;
    Ok(Some(ApprovalId::new(v)))
}

fn map_closure_py_err(err: ClosureError) -> PyErr {
    match err {
        ClosureError::InvalidField(_)
        | ClosureError::InvalidDependencyOrder(_)
        | ClosureError::IntegrityMismatch(_) => PyValueError::new_err(err.to_string()),
        ClosureError::ReadOnlyViolation(_)
        | ClosureError::UnsignedPromotion(_)
        | ClosureError::ModeMismatch(_) => PyPermissionError::new_err(err.to_string()),
        ClosureError::PersistenceConflict(_)
        | ClosureError::AuditBindingMismatch(_)
        | ClosureError::AuditError(_)
        | ClosureError::PersistenceError(_)
        | ClosureError::SerializationError(_) => AlfarsError::new_err(err.to_string()),
    }
}

fn map_persistence_py_err(err: PersistenceError) -> PyErr {
    match err {
        PersistenceError::NotFound => PyFileNotFoundError::new_err(err.to_string()),
        PersistenceError::ReadOnlyViolation(_) => PyPermissionError::new_err(err.to_string()),
        PersistenceError::InvalidConfig(_)
        | PersistenceError::InvalidWarehouseConfig(_)
        | PersistenceError::Integrity(_)
        | PersistenceError::FingerprintMismatch => PyValueError::new_err(err.to_string()),
        other => AlfarsError::new_err(other.to_string()),
    }
}

fn map_audit_py_err(err: AuditError) -> PyErr {
    match err {
        AuditError::UnsignedEvent => PyPermissionError::new_err(err.to_string()),
        AuditError::ValidationFailed => PyValueError::new_err(err.to_string()),
        AuditError::StorageUnavailable(msg) | AuditError::Internal(msg) => {
            AlfarsError::new_err(msg)
        }
    }
}

#[cfg(target_os = "linux")]
fn open_durable_checkpoint_store(
    checkpoint_root: &Path,
    max_admit_bytes: usize,
) -> PyResult<CheckpointStore> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

    match std::fs::symlink_metadata(checkpoint_root) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(PyValueError::new_err(format!(
                    "checkpoint_root must not be a symlink: {}",
                    checkpoint_root.display()
                )));
            }
            if !meta.is_dir() {
                return Err(PyValueError::new_err(format!(
                    "checkpoint_root is not a directory: {}",
                    checkpoint_root.display()
                )));
            }
            let is_empty = std::fs::read_dir(checkpoint_root)
                .map_err(|err| {
                    AlfarsError::new_err(format!("failed to inspect checkpoint_root: {err}"))
                })?
                .next()
                .is_none();
            if is_empty && (meta.permissions().mode() & 0o7777) != 0o700 {
                std::fs::set_permissions(checkpoint_root, std::fs::Permissions::from_mode(0o700))
                    .map_err(|err| {
                    AlfarsError::new_err(format!(
                        "failed to enforce 0700 mode on fresh checkpoint_root: {err}"
                    ))
                })?;
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = checkpoint_root.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    AlfarsError::new_err(format!("failed to create checkpoint_root parent: {e}"))
                })?;
            }
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            builder.create(checkpoint_root).map_err(|e| {
                AlfarsError::new_err(format!("failed to create checkpoint_root: {e}"))
            })?;
            std::fs::set_permissions(checkpoint_root, std::fs::Permissions::from_mode(0o700))
                .map_err(|e| {
                    AlfarsError::new_err(format!("failed to set checkpoint_root mode 0700: {e}"))
                })?;
        }
        Err(err) => {
            return Err(AlfarsError::new_err(format!(
                "failed to stat checkpoint_root: {err}"
            )));
        }
    }

    let record_cap = u64::try_from(max_admit_bytes)
        .unwrap_or(u64::MAX)
        .max(16 * 1024 * 1024);
    let state_cap = record_cap.saturating_mul(4).max(64 * 1024 * 1024);
    let task_cap = max_admit_bytes.saturating_mul(4).max(64 * 1024 * 1024);
    let cfg = ResearchLocalPersistenceConfig {
        root: checkpoint_root.to_path_buf(),
        limits: PersistenceLimits {
            max_key_bytes: 512,
            max_record_bytes: record_cap,
            max_records: 4096,
            max_state_bytes: state_cap,
            max_stale_tmp_entries: 64,
            max_task_allocation_bytes: task_cap,
        },
    };
    let local =
        ResearchLocalPersistenceStore::open(&cfg, "alfars.warehouse.promotion.v1".to_string())
            .map_err(map_persistence_py_err)?;
    Ok(CheckpointStore::from_research_local(&local))
}

#[cfg(not(target_os = "linux"))]
fn open_durable_checkpoint_store(
    _checkpoint_root: &Path,
    _max_admit_bytes: usize,
) -> PyResult<CheckpointStore> {
    let mem = PersistenceStore::new(
        StorageHandle(1),
        "alfars.warehouse.promotion.v1".to_string(),
    );
    Ok(CheckpointStore::new(&mem))
}

fn count_dir_entries(path: &Path) -> PyResult<usize> {
    match std::fs::read_dir(path) {
        Ok(iter) => {
            let mut count = 0usize;
            for entry in iter {
                entry.map_err(|err| {
                    AlfarsError::new_err(format!(
                        "failed reading directory entry under {}: {err}",
                        path.display()
                    ))
                })?;
                count = count.saturating_add(1);
            }
            Ok(count)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(err) => Err(AlfarsError::new_err(format!(
            "failed reading directory {}: {err}",
            path.display()
        ))),
    }
}

/// Seal (when unsealed) and verify canonical ``ArtifactClosure`` integrity.
///
/// Accepts a strict JSON ``str``/``bytes`` or Python ``Mapping`` representing either a
/// sealed ``ArtifactClosure`` or an unsealed ``ArtifactClosureInput`` (sealed via
/// ``ArtifactClosure::seal``). Explicitly excludes ``materialized_cache_hint`` from
/// canonical closure identity and fails closed with ``ValueError`` on any tamper,
/// unknown field, invalid JSON, or unsorted/duplicate ``dependency_ids``.
#[pyfunction]
#[pyo3(signature = (closure))]
pub fn verify_artifact_closure<'py>(
    py: Python<'py>,
    closure: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed = parse_closure(closure, true)?;
    parsed.verify_integrity().map_err(map_closure_py_err)?;
    let persistence_key = closure_persistence_key(&parsed.id);

    let deps: Vec<&str> = parsed
        .dependency_ids
        .iter()
        .map(ArtifactClosureId::as_str)
        .collect();
    let out = PyDict::new(py);
    out.set_item("verified", true)?;
    out.set_item("format_version", parsed.format_version)?;
    out.set_item("closure_id", parsed.id.as_str())?;
    out.set_item("kind", parsed.kind.as_str())?;
    out.set_item("source_namespace", &parsed.source_namespace)?;
    out.set_item("source_artifact_id", &parsed.source_artifact_id)?;
    out.set_item(
        "source_batch_id",
        parsed
            .source_batch_id
            .as_ref()
            .map(WarehouseBatchId::as_str),
    )?;
    out.set_item("dependency_ids", PyList::new(py, deps)?)?;
    out.set_item("payload_sha256", &parsed.payload_sha256)?;
    out.set_item("payload_bytes", parsed.payload_bytes)?;
    out.set_item("code_git_hash", &parsed.code_git_hash)?;
    out.set_item("created_at_micros", parsed.created_at_micros)?;
    out.set_item("persistence_key", persistence_key)?;
    out.set_item(
        "materialized_cache_hint",
        parsed.materialized_cache_hint.as_deref(),
    )?;
    Ok(out)
}

/// Promote a sealed (or unsealed-input) ``ArtifactClosure`` from a ``ResearchRw`` warehouse
/// through signed L3 ``AuditEngine`` (WAL-backed when ``audit_wal_path`` is provided, or
/// in-memory when ``None``) and L1 ``CheckpointStore``, optionally verifying zero-write
/// ``ProductionRo`` admission when ``production_root`` is supplied.
#[pyfunction]
#[pyo3(signature = (
    source_root,
    checkpoint_root,
    audit_wal_path,
    closure,
    target_namespace,
    actor,
    *,
    source_namespace = None,
    source_mode = "research_rw",
    approval_id = None,
    production_root = None,
    max_admit_bytes = 16_777_216,
    signer_enabled = true,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Matches ADR-018 Stage 3 stateless promotion and read-only admission entrypoint signature"
)]
pub fn promote_warehouse_closure<'py>(
    py: Python<'py>,
    source_root: &Bound<'py, PyAny>,
    checkpoint_root: &Bound<'py, PyAny>,
    audit_wal_path: Option<&Bound<'py, PyAny>>,
    closure: &Bound<'py, PyAny>,
    target_namespace: &str,
    actor: &str,
    source_namespace: Option<&str>,
    source_mode: &str,
    approval_id: Option<&Bound<'py, PyAny>>,
    production_root: Option<&Bound<'py, PyAny>>,
    max_admit_bytes: i64,
    signer_enabled: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_mode = parse_warehouse_mode(source_mode, "source_mode")?;
    if max_admit_bytes < 1 {
        return Err(PyValueError::new_err(format!(
            "max_admit_bytes must be >= 1 (got {max_admit_bytes})"
        )));
    }
    let max_admit_usize = usize::try_from(max_admit_bytes).map_err(|_| {
        PyValueError::new_err(format!(
            "max_admit_bytes out of range (got {max_admit_bytes})"
        ))
    })?;

    let source_path = normalize_abs_path(source_root, "source_root")?;
    let checkpoint_path = normalize_abs_path(checkpoint_root, "checkpoint_root")?;
    let wal_path = match audit_wal_path {
        Some(obj) if !obj.is_none() => Some(normalize_abs_path(obj, "audit_wal_path")?),
        _ => None,
    };
    let prod_path = match production_root {
        Some(obj) if !obj.is_none() => Some(normalize_abs_path(obj, "production_root")?),
        _ => None,
    };

    let approval = parse_approval_id(approval_id)?;
    let parsed_closure = parse_closure(closure, true)?;

    let src_ns = source_namespace
        .unwrap_or(&parsed_closure.source_namespace)
        .to_string();
    let source_cfg = default_warehouse_config(source_path, src_ns);
    let source_store = open_warehouse_store(&source_cfg, parsed_mode)?;

    let signer = if signer_enabled {
        SignerHandle::new()
    } else {
        SignerHandle::disabled()
    };
    let clock = FrozenClock::new(Timestamp(parsed_closure.created_at_micros.max(1)));

    // Fail closed on ProductionRo or tampered closure before creating checkpoint/WAL files.
    if source_store.mode() != WarehouseMode::ResearchRw {
        let mut mem_audit = AuditEngine::new(&clock, signer, StorageHandle(1));
        let mem_store = PersistenceStore::new(
            StorageHandle(1),
            "alfars.warehouse.promotion.v1".to_string(),
        );
        let mem_checkpoints = CheckpointStore::new(&mem_store);
        return match promote_closure(
            &source_store,
            &parsed_closure,
            target_namespace,
            actor,
            approval,
            &mut mem_audit,
            &mem_checkpoints,
        ) {
            Err(err) => Err(map_closure_py_err(err)),
            Ok(_) => Err(PyPermissionError::new_err(
                "promote_closure requires a ResearchRw source warehouse",
            )),
        };
    }
    parsed_closure
        .verify_integrity()
        .map_err(map_closure_py_err)?;

    let mut audit = match wal_path {
        Some(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|err| {
                    AlfarsError::new_err(format!("failed creating audit_wal_path parent: {err}"))
                })?;
            }
            let wal_cfg = AuditWalConfig::for_path(path, WalOpenMode::ReadWriteStrict);
            let (engine, _report) =
                AuditEngine::with_wal(&clock, signer, wal_cfg).map_err(map_audit_py_err)?;
            engine
        }
        None => AuditEngine::new(&clock, signer, StorageHandle(1)),
    };

    let checkpoints = open_durable_checkpoint_store(&checkpoint_path, max_admit_usize)?;

    let receipt = promote_closure(
        &source_store,
        &parsed_closure,
        target_namespace,
        actor,
        approval,
        &mut audit,
        &checkpoints,
    )
    .map_err(map_closure_py_err)?;

    let (admitted, final_closure) = match prod_path {
        Some(path) => {
            let target_cfg = default_warehouse_config(path, target_namespace.to_string());
            let target_store = open_warehouse_store(&target_cfg, WarehouseMode::ProductionRo)?;
            let admitted_closure = admit_promoted_closure(
                &target_store,
                &receipt,
                &audit,
                &checkpoints,
                max_admit_usize,
            )
            .map_err(map_closure_py_err)?;
            (true, admitted_closure)
        }
        None => (false, parsed_closure),
    };

    let closure_json = serde_json::to_string(&final_closure).map_err(|err| {
        AlfarsError::new_err(format!("failed serializing promoted closure JSON: {err}"))
    })?;

    let out = PyDict::new(py);
    out.set_item("closure_id", receipt.closure_id.as_str())?;
    out.set_item("kind", receipt.kind.as_str())?;
    out.set_item("payload_sha256", &receipt.payload_sha256)?;
    out.set_item("source_namespace", &receipt.source_namespace)?;
    out.set_item("target_namespace", &receipt.target_namespace)?;
    out.set_item("actor", &receipt.actor)?;
    out.set_item("approval_id", receipt.approval.as_ref().map(|a| a.0))?;
    out.set_item("audit_event_id", receipt.audit_event_id)?;
    out.set_item("audit_signature_id", receipt.audit_signature_id)?;
    out.set_item("audit_timestamp", receipt.audit_timestamp)?;
    out.set_item("persistence_key", &receipt.persistence_key)?;
    out.set_item("receipt_digest", &receipt.receipt_digest)?;
    out.set_item("admitted", admitted)?;
    out.set_item("closure_json", closure_json)?;
    Ok(out)
}

/// Execute mode-guarded L3 Mark (``BlobRetentionPolicy`` + ``ResearchBlobPin``) followed by
/// L1 physical Sweep (``BlobStore::sweep_unreferenced``) over a content-addressed blob root.
///
/// Fails closed with ``PermissionError`` when ``mode="production_ro"``, ``FileNotFoundError``
/// if ``blob_root`` does not exist, and ``ValueError`` on any tampered closure, invalid pin or
/// digest, or Phase-1 illegal entry inside ``<blob_root>/blobs/sha256/`` — performing zero
/// deletions on any error.
#[pyfunction]
#[pyo3(signature = (
    warehouse_root,
    blob_root,
    *,
    mode = "research_rw",
    research_namespace = "default",
    production_closures = None,
    research_pins = None,
    explicit_digests = None,
    max_blob_bytes = 67_108_864,
    max_total_bytes = 1_073_741_824,
    max_blob_count = 65_536,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Matches ADR-018 Stage 3 stateless L3 Mark + L1 Sweep blob retention entrypoint signature"
)]
pub fn sweep_warehouse_blobs<'py>(
    py: Python<'py>,
    warehouse_root: &Bound<'py, PyAny>,
    blob_root: &Bound<'py, PyAny>,
    mode: &str,
    research_namespace: &str,
    production_closures: Option<&Bound<'py, PyAny>>,
    research_pins: Option<&Bound<'py, PyAny>>,
    explicit_digests: Option<&Bound<'py, PyAny>>,
    max_blob_bytes: i64,
    max_total_bytes: i64,
    max_blob_count: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_mode = parse_warehouse_mode(mode, "mode")?;
    let warehouse_path = normalize_abs_path(warehouse_root, "warehouse_root")?;
    let blob_path = normalize_abs_path(blob_root, "blob_root")?;

    if max_blob_bytes < 1 {
        return Err(PyValueError::new_err(format!(
            "max_blob_bytes must be >= 1 (got {max_blob_bytes})"
        )));
    }
    if max_total_bytes < max_blob_bytes {
        return Err(PyValueError::new_err(format!(
            "max_total_bytes ({max_total_bytes}) must be >= max_blob_bytes ({max_blob_bytes})"
        )));
    }
    if max_blob_count < 1 {
        return Err(PyValueError::new_err(format!(
            "max_blob_count must be >= 1 (got {max_blob_count})"
        )));
    }
    let max_blob_u64 = u64::try_from(max_blob_bytes)
        .map_err(|_| PyValueError::new_err("max_blob_bytes out of u64 range"))?;
    let max_total_u64 = u64::try_from(max_total_bytes)
        .map_err(|_| PyValueError::new_err("max_total_bytes out of u64 range"))?;
    let max_count_usize = usize::try_from(max_blob_count)
        .map_err(|_| PyValueError::new_err("max_blob_count out of usize range"))?;

    if !blob_path.exists() {
        return Err(PyFileNotFoundError::new_err(format!(
            "blob_root does not exist: {}",
            blob_path.display()
        )));
    }
    if !blob_path.is_dir() {
        return Err(PyValueError::new_err(format!(
            "blob_root is not a directory: {}",
            blob_path.display()
        )));
    }

    let wh_cfg = default_warehouse_config(warehouse_path, research_namespace.to_string());
    let warehouse = open_warehouse_store(&wh_cfg, parsed_mode)?;

    let mut policy = BlobRetentionPolicy::new();

    if let Some(closures_obj) = production_closures
        && !closures_obj.is_none()
    {
        if closures_obj.is_instance_of::<PyString>() || closures_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(
                "production_closures must be a sequence of artifact closures",
            ));
        }
        let iter = closures_obj.try_iter().map_err(|_| {
            PyTypeError::new_err("production_closures must be a sequence of artifact closures")
        })?;
        for item in iter {
            let closure = parse_closure(&item?, true)?;
            policy = policy.with_production_closure(closure);
        }
    }

    if let Some(pins_obj) = research_pins
        && !pins_obj.is_none()
    {
        if pins_obj.is_instance_of::<PyString>() || pins_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(
                "research_pins must be a sequence of (label, sha256) pairs or {'label', 'sha256'} mappings",
            ));
        }
        let iter = pins_obj.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "research_pins must be a sequence of (label, sha256) pairs or {'label', 'sha256'} mappings",
            )
        })?;
        for item in iter {
            let entry = item?;
            let (label, sha256) = if entry.hasattr("keys")? && entry.hasattr("__getitem__")? {
                let l = extract_str_field(
                    &require_mapping_field(&entry, "label", "research_pins[]")?,
                    "research_pins[].label",
                )?;
                let d = extract_str_field(
                    &require_mapping_field(&entry, "sha256", "research_pins[]")?,
                    "research_pins[].sha256",
                )?;
                (l, d)
            } else if entry.is_instance_of::<PyString>() || entry.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(
                    "research_pins entries must be (label, sha256) pairs or mappings",
                ));
            } else {
                let parts: Vec<Bound<'_, PyAny>> = entry
                    .try_iter()
                    .map_err(|_| {
                        PyTypeError::new_err(
                            "research_pins entries must be (label, sha256) pairs or mappings",
                        )
                    })?
                    .collect::<PyResult<Vec<_>>>()?;
                if parts.len() != 2 {
                    return Err(PyTypeError::new_err(format!(
                        "research_pins tuple entry must have length 2 (got {})",
                        parts.len()
                    )));
                }
                let l = extract_str_field(&parts[0], "research_pins[][0]")?;
                let d = extract_str_field(&parts[1], "research_pins[][1]")?;
                (l, d)
            };
            let pin = ResearchBlobPin::new(label, sha256).map_err(map_persistence_py_err)?;
            policy = policy.with_research_pin(pin);
        }
    }

    if let Some(digests_obj) = explicit_digests
        && !digests_obj.is_none()
    {
        if digests_obj.is_instance_of::<PyString>() || digests_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(
                "explicit_digests must be a sequence of 64-char lowercase hex strings",
            ));
        }
        let iter = digests_obj.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "explicit_digests must be a sequence of 64-char lowercase hex strings",
            )
        })?;
        for item in iter {
            let digest = extract_str_field(&item?, "explicit_digests[]")?;
            policy = policy.with_explicit_digest(digest);
        }
    }

    // Fail closed on ProductionRo or tampered/invalid Mark policy BEFORE opening BlobStore
    // so zero blobs and zero staging entries are touched on error.
    if warehouse.mode() != WarehouseMode::ResearchRw {
        return Err(PyPermissionError::new_err(
            "blob retention sweep requires a ResearchRw warehouse deployment",
        ));
    }
    let _ = policy
        .compute_reachable_digests()
        .map_err(map_persistence_py_err)?;

    let blob_cfg = BlobStoreConfig {
        root: blob_path.clone(),
        max_blob_bytes: max_blob_u64,
        max_total_bytes: max_total_u64,
        max_blob_count: max_count_usize,
        buffer_bytes: 8 * 1024,
        max_task_allocation_bytes: 1024 * 1024,
    };
    let blob_store = BlobStore::open(&blob_cfg).map_err(map_persistence_py_err)?;
    let outcome = policy
        .sweep_for_warehouse(&warehouse, &blob_store)
        .map_err(map_persistence_py_err)?;
    let skipped_staging = count_dir_entries(&blob_path.join("staging"))?;

    let out = PyDict::new(py);
    out.set_item("reachable_count", outcome.reachable_count)?;
    out.set_item("scanned", outcome.report.scanned)?;
    out.set_item("kept", outcome.report.kept)?;
    out.set_item("deleted", outcome.report.deleted)?;
    out.set_item("reclaimed_bytes", outcome.report.reclaimed_bytes)?;
    out.set_item("skipped_staging", skipped_staging)?;
    Ok(out)
}
