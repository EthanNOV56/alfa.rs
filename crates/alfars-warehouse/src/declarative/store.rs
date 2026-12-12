//! Durable JSON catalog persistence, file-stamp caching, and reservation commits.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, UNIX_EPOCH};

use alfars_contracts::governance::artifact_closure::WarehouseMode;
use alfars_persistence::PersistenceError;
use alfars_persistence::atomic::lock::ExclusiveFileLock;
use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use alfars_persistence::fs::{open_regular_nofollow, read_regular_file_bounded};

use super::eval::{canonicalize_candidate, count_unique_alpha_attempts};
use super::types::{
    DeclarativeAliasRecord, DeclarativeCandidateInput, DeclarativeFactorRecord,
    DeclarativeFreshness, DeclarativeLifecycle, DeclarativeReservation, DeclarativeWarehouseConfig,
    DeclarativeWarehouseError, DeclarativeWarehouseState, FactorRole, WAREHOUSE_FILE_NAME,
    WAREHOUSE_SCHEMA_VERSION, normalize_opt_text, now_micros, sanitize_asset_class, sha256_hex,
};

const MAX_WAREHOUSE_STATE_BYTES: usize = 64 * 1024 * 1024;
const WAREHOUSE_LOCK_TIMEOUT: Duration = Duration::from_secs(10);
const WAREHOUSE_LOCK_INITIAL_BACKOFF: Duration = Duration::from_millis(1);
const WAREHOUSE_LOCK_MAX_BACKOFF: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    mtime_nanos: Option<u128>,
    file_len: u64,
    #[cfg(unix)]
    ino: u64,
}

fn file_stamp_from_metadata(meta: &fs::Metadata) -> FileStamp {
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos());
    #[cfg(unix)]
    let ino = {
        use std::os::unix::fs::MetadataExt;
        meta.ino()
    };
    FileStamp {
        mtime_nanos,
        file_len: meta.len(),
        #[cfg(unix)]
        ino,
    }
}

fn read_file_stamp_nofollow(path: &Path) -> Result<FileStamp, DeclarativeWarehouseError> {
    let file = open_regular_nofollow(path).map_err(|e| {
        DeclarativeWarehouseError::Storage(format!(
            "declarative FactorWarehouse open failed ({}): {e}",
            path.display()
        ))
    })?;
    let meta = file.metadata().map_err(|e| {
        DeclarativeWarehouseError::Storage(format!(
            "declarative FactorWarehouse metadata failed ({}): {e}",
            path.display()
        ))
    })?;
    Ok(file_stamp_from_metadata(&meta))
}

fn parse_state_from_open_file(
    path: &Path,
    file: &mut fs::File,
) -> Result<DeclarativeWarehouseState, DeclarativeWarehouseError> {
    let raw = read_regular_file_bounded(file, MAX_WAREHOUSE_STATE_BYTES).map_err(|e| {
        DeclarativeWarehouseError::Storage(format!(
            "declarative FactorWarehouse bounded read failed ({}): {e}",
            path.display()
        ))
    })?;
    let state: DeclarativeWarehouseState = serde_json::from_slice(&raw).map_err(|e| {
        DeclarativeWarehouseError::Storage(format!(
            "declarative FactorWarehouse JSON parse failed ({}): {e}",
            path.display()
        ))
    })?;
    if state.schema_version != 1 && state.schema_version != WAREHOUSE_SCHEMA_VERSION {
        return Err(DeclarativeWarehouseError::Storage(format!(
            "unsupported declarative FactorWarehouse schema_version {} (expected 1 or {WAREHOUSE_SCHEMA_VERSION})",
            state.schema_version
        )));
    }
    Ok(state)
}

fn acquire_file_lock_with_timeout(
    lock_path: &Path,
    timeout: Duration,
) -> Result<ExclusiveFileLock, DeclarativeWarehouseError> {
    if let Some(parent) = lock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "declarative FactorWarehouse create lock dir failed ({}): {e}",
                parent.display()
            ))
        })?;
    }
    let deadline = Instant::now() + timeout;
    let mut backoff = WAREHOUSE_LOCK_INITIAL_BACKOFF;
    loop {
        match ExclusiveFileLock::try_acquire(lock_path) {
            Ok(lock) => return Ok(lock),
            Err(PersistenceError::Busy(reason)) => {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return Err(DeclarativeWarehouseError::Storage(format!(
                        "declarative FactorWarehouse cross-process lock timed out ({}): {reason}",
                        lock_path.display()
                    )));
                };
                if remaining.is_zero() {
                    return Err(DeclarativeWarehouseError::Storage(format!(
                        "declarative FactorWarehouse cross-process lock timed out ({}): {reason}",
                        lock_path.display()
                    )));
                }
                std::thread::sleep(backoff.min(remaining));
                backoff = backoff.saturating_mul(2).min(WAREHOUSE_LOCK_MAX_BACKOFF);
            }
            Err(err) => {
                return Err(DeclarativeWarehouseError::Storage(format!(
                    "declarative FactorWarehouse cross-process lock failed ({}): {err}",
                    lock_path.display()
                )));
            }
        }
    }
}

pub(super) struct CachedWarehouseState {
    stamp: FileStamp,
    state: DeclarativeWarehouseState,
}

fn config_from_persisted_state(
    store_dir: PathBuf,
    asset_class: &str,
    state: &DeclarativeWarehouseState,
) -> DeclarativeWarehouseConfig {
    let mut cfg = DeclarativeWarehouseConfig {
        store_dir,
        asset_class: if state.asset_class.trim().is_empty() {
            asset_class.trim().to_string()
        } else {
            state.asset_class.clone()
        },
        is_val_max_date: state.is_val_max_date.clone(),
        ..Default::default()
    };
    if let Some(latest_policy) = state.policies.values().max_by_key(|p| p.updated_at_micros) {
        cfg.fdr_method = latest_policy.fdr_method.clone();
        cfg.fdr_alpha = latest_policy.fdr_alpha;
        cfg.minimum_effect = latest_policy.minimum_effect;
        cfg.desired_power = latest_policy.desired_power;
        cfg.min_monotonicity = latest_policy.min_monotonicity;
        cfg.min_coverage = latest_policy.min_coverage;
        cfg.min_finite_ratio = latest_policy.min_finite_ratio;
        cfg.require_truncation_audit = latest_policy.require_truncation_audit;
        cfg.actor = latest_policy.actor.clone();
        cfg.family = latest_policy.family_alias.clone();
    }
    cfg
}

/// Thread-safe handle to a passive declarative `FactorWarehouse` enforcing
/// physical [`WarehouseMode::ResearchRw`] / [`WarehouseMode::ProductionRo`] isolation.
pub struct DeclarativeFactorWarehouse {
    pub(super) config: DeclarativeWarehouseConfig,
    pub(super) sanitized_asset: String,
    pub(super) mode: WarehouseMode,
    pub(super) state_lock: Mutex<Option<CachedWarehouseState>>,
}

impl DeclarativeFactorWarehouse {
    /// Construct and validate a read-write (`WarehouseMode::ResearchRw`) declarative catalog handle.
    pub fn new(config: DeclarativeWarehouseConfig) -> Result<Self, DeclarativeWarehouseError> {
        config.validate()?;
        let sanitized_asset = sanitize_asset_class(&config.asset_class)?;
        Ok(Self {
            config,
            sanitized_asset,
            mode: WarehouseMode::ResearchRw,
            state_lock: Mutex::new(None),
        })
    }

    /// Open an existing declarative catalog strictly in `WarehouseMode::ProductionRo` (`AF-111`).
    ///
    /// Requires zero market-data dependencies and fails closed if `store_dir`
    /// or `<store_dir>/<asset_class>/factor_warehouse_v1.json` does not exist.
    pub fn open_readonly(
        store_dir: PathBuf,
        asset_class: &str,
    ) -> Result<Self, DeclarativeWarehouseError> {
        if store_dir.as_os_str().is_empty() || !store_dir.exists() {
            return Err(DeclarativeWarehouseError::NotFound(format!(
                "FactorWarehouse store_dir does not exist (not found): {}",
                store_dir.display()
            )));
        }
        if !store_dir.is_dir() {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouse store_dir is not a directory: {}",
                store_dir.display()
            )));
        }
        let sanitized_asset = sanitize_asset_class(asset_class)?;
        let state_path = store_dir.join(&sanitized_asset).join(WAREHOUSE_FILE_NAME);
        let mut file = open_regular_nofollow(&state_path).map_err(|e| match e {
            PersistenceError::NotFound => DeclarativeWarehouseError::NotFound(format!(
                "FactorWarehouse asset_class {asset_class:?} not found (state file does not exist: {})",
                state_path.display()
            )),
            other => DeclarativeWarehouseError::Storage(format!(
                "FactorWarehouse open failed ({}): {other}",
                state_path.display()
            )),
        })?;
        let meta = file.metadata().map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "declarative FactorWarehouse metadata failed ({}): {e}",
                state_path.display()
            ))
        })?;
        let stamp = file_stamp_from_metadata(&meta);
        let state = parse_state_from_open_file(&state_path, &mut file)?;
        let config = config_from_persisted_state(store_dir, asset_class, &state);
        Ok(Self {
            config,
            sanitized_asset,
            mode: WarehouseMode::ProductionRo,
            state_lock: Mutex::new(Some(CachedWarehouseState { stamp, state })),
        })
    }

    /// Discover sorted asset-class subdirectories under `store_dir` containing a persisted
    /// `factor_warehouse_v1.json` warehouse (`AF-111`). Fails closed if `store_dir` is missing.
    pub fn list_asset_classes(store_dir: &Path) -> Result<Vec<String>, DeclarativeWarehouseError> {
        if store_dir.as_os_str().is_empty() || !store_dir.exists() {
            return Err(DeclarativeWarehouseError::NotFound(format!(
                "FactorWarehouse store_dir does not exist (not found): {}",
                store_dir.display()
            )));
        }
        if !store_dir.is_dir() {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouse store_dir is not a directory: {}",
                store_dir.display()
            )));
        }
        let entries = fs::read_dir(store_dir).map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "FactorWarehouse list_asset_classes read_dir failed ({}): {e}",
                store_dir.display()
            ))
        })?;
        let mut assets = Vec::new();
        for entry_res in entries {
            let entry = entry_res.map_err(|e| {
                DeclarativeWarehouseError::Storage(format!(
                    "FactorWarehouse list_asset_classes entry failed ({}): {e}",
                    store_dir.display()
                ))
            })?;
            let path = entry.path();
            if path.is_dir() && path.join(WAREHOUSE_FILE_NAME).is_file() {
                let fname = entry.file_name();
                if let Some(name) = fname.to_str()
                    && !name.is_empty()
                {
                    assets.push(name.to_string());
                }
            }
        }
        assets.sort();
        Ok(assets)
    }

    /// Active warehouse isolation mode (`ResearchRw` or `ProductionRo`).
    #[must_use]
    pub fn mode(&self) -> WarehouseMode {
        self.mode
    }

    /// Returns `true` when this handle was opened via `open_readonly` (`ProductionRo`).
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.mode.is_read_only()
    }

    #[must_use]
    pub fn config(&self) -> &DeclarativeWarehouseConfig {
        &self.config
    }

    pub(super) fn ensure_writable(&self) -> Result<(), DeclarativeWarehouseError> {
        if self.mode.is_read_only() {
            return Err(DeclarativeWarehouseError::ReadOnlyViolation(
                "FactorWarehouse opened in read-only mode; mutations are forbidden".into(),
            ));
        }
        Ok(())
    }

    fn state_path(&self) -> PathBuf {
        self.config
            .store_dir
            .join(&self.sanitized_asset)
            .join(WAREHOUSE_FILE_NAME)
    }

    pub(super) fn acquire_file_lock(&self) -> Result<ExclusiveFileLock, DeclarativeWarehouseError> {
        let lock_path = self
            .config
            .store_dir
            .join(&self.sanitized_asset)
            .join(format!("{WAREHOUSE_FILE_NAME}.lock"));
        acquire_file_lock_with_timeout(&lock_path, WAREHOUSE_LOCK_TIMEOUT)
    }

    pub(super) fn load_state_cached(
        &self,
        cache_slot: &mut Option<CachedWarehouseState>,
    ) -> Result<(DeclarativeWarehouseState, bool), DeclarativeWarehouseError> {
        let path = self.state_path();
        let mut file = match open_regular_nofollow(&path) {
            Ok(file) => file,
            Err(PersistenceError::NotFound) => {
                if self.mode.is_read_only() {
                    return Err(DeclarativeWarehouseError::NotFound(format!(
                        "declarative FactorWarehouse state file not found ({})",
                        path.display()
                    )));
                }
                let was_cached = cache_slot.take().is_some();
                return Ok((
                    DeclarativeWarehouseState::empty(&self.config.asset_class),
                    was_cached,
                ));
            }
            Err(other) => {
                return Err(DeclarativeWarehouseError::Storage(format!(
                    "declarative FactorWarehouse open failed ({}): {other}",
                    path.display()
                )));
            }
        };
        let meta = file.metadata().map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "declarative FactorWarehouse metadata failed ({}): {e}",
                path.display()
            ))
        })?;
        let stamp = file_stamp_from_metadata(&meta);
        if let Some(cached) = cache_slot.as_ref()
            && cached.stamp == stamp
        {
            return Ok((cached.state.clone(), false));
        }
        let state = parse_state_from_open_file(&path, &mut file)?;
        *cache_slot = Some(CachedWarehouseState {
            stamp,
            state: state.clone(),
        });
        Ok((state, true))
    }

    /// Check underlying state-file metadata and reload from disk if modified (`AF-111`).
    ///
    /// Returns `Ok(true)` if fresh state was loaded from disk, `Ok(false)` if unchanged.
    pub fn reload(&self) -> Result<bool, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (_state, reloaded) = self.load_state_cached(&mut cache_slot)?;
        Ok(reloaded)
    }

    pub(super) fn save_state_atomic(
        &self,
        state: &mut DeclarativeWarehouseState,
        cache_slot: &mut Option<CachedWarehouseState>,
    ) -> Result<(), DeclarativeWarehouseError> {
        self.ensure_writable()?;
        state.schema_version = WAREHOUSE_SCHEMA_VERSION;
        state.last_updated_micros = now_micros();
        if self.config.is_val_max_date.is_some() {
            state.is_val_max_date = self.config.is_val_max_date.clone();
        }
        let path = self.state_path();
        let encoded = serde_json::to_vec_pretty(state).map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "declarative FactorWarehouse encode failed: {e}"
            ))
        })?;
        let options = AtomicWriteOptions {
            create_parents: true,
            unix_mode: Some(0o600),
            sync_parent: true,
        };
        write_bytes_atomic(&path, &encoded, &options).map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "declarative FactorWarehouse atomic save failed ({}): {e}",
                path.display()
            ))
        })?;
        *cache_slot = read_file_stamp_nofollow(&path)
            .ok()
            .map(|stamp| CachedWarehouseState {
                stamp,
                state: state.clone(),
            });
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Derives canonical definition, release, and candidate SHA-256 IDs from normalized inputs"
    )]
    fn derive_ids(
        &self,
        ast_hash: &str,
        direction: &str,
        role: FactorRole,
        universe: &str,
        revision: u32,
        name: &str,
        tags: &[String],
    ) -> (String, String, String) {
        let def_id = sha256_hex(&format!(
            "def:v1|{}|{}|{}",
            ast_hash,
            direction,
            role.as_str()
        ));
        let rel_id = sha256_hex(&format!(
            "rel:v1|{}|{}|{}|{}",
            def_id, universe, self.config.asset_class, revision
        ));
        let cand_id = sha256_hex(&format!(
            "cand:v1|{}|{}|{}",
            rel_id,
            name.trim(),
            tags.join(",")
        ));
        (def_id, rel_id, cand_id)
    }

    /// Load a cloned snapshot of the current persisted state without holding the internal
    /// mutex across external market evaluation (consumed by `alfars-lab` batch runners).
    pub fn load_state_snapshot(
        &self,
    ) -> Result<DeclarativeWarehouseState, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Ok(state)
    }

    /// Reserve a candidate inside a caller-owned transactional [`DeclarativeWarehouseState`].
    ///
    /// Rejects `ProductionRo` handles fail-closed.
    pub fn reserve_in_state(
        &self,
        state: &mut DeclarativeWarehouseState,
        input: &DeclarativeCandidateInput,
    ) -> Result<DeclarativeReservation, DeclarativeWarehouseError> {
        self.ensure_writable()?;
        let (_canonical_expr, ast_hash, universe, direction, tags) = canonicalize_candidate(input)?;
        let revision = if let Some(ref sup) = input.supersedes {
            if let Some(prev) = state.current.get(sup) {
                let prev_count = state.history.get(&prev.release_id).map_or(1, Vec::len);
                u32::try_from(prev_count.saturating_add(1)).unwrap_or(2)
            } else {
                return Err(DeclarativeWarehouseError::NotFound(format!(
                    "factor supersedes release_id {sup:?} not found in warehouse"
                )));
            }
        } else {
            1
        };

        let (def_id, rel_id, cand_id) = self.derive_ids(
            &ast_hash,
            &direction,
            input.role,
            &universe,
            revision,
            &input.name,
            &tags,
        );
        let lookup_key = format!("{def_id}|{universe}");
        let existing_release = state.def_universe_to_release.get(&lookup_key).cloned();

        let norm_pillar = normalize_opt_text(&input.pillar);
        let norm_hypothesis = normalize_opt_text(&input.hypothesis);

        if let Some(existing_rel_id) = existing_release
            && input.supersedes.is_none()
            && let Some(rec) = state.current.get_mut(&existing_rel_id)
        {
            if rec.pillar.is_none() && norm_pillar.is_some() {
                rec.pillar = norm_pillar.clone();
            }
            if rec.hypothesis.is_none() && norm_hypothesis.is_some() {
                rec.hypothesis = norm_hypothesis.clone();
            }
            let alias_list = state.aliases.entry(existing_rel_id.clone()).or_default();
            let already_alias = alias_list
                .iter()
                .any(|a| a.candidate_id == cand_id || a.name == input.name.trim());
            if !already_alias {
                alias_list.push(DeclarativeAliasRecord {
                    candidate_id: cand_id.clone(),
                    release_id: existing_rel_id.clone(),
                    name: input.name.trim().to_string(),
                    expression: input.expression.trim().to_string(),
                    universe: universe.clone(),
                    direction: direction.clone(),
                    role: input.role,
                    tags: tags.clone(),
                    market: input.market.clone(),
                    supersedes: input.supersedes.clone(),
                    revision_reason: input.revision_reason.clone(),
                    pillar: norm_pillar,
                    hypothesis: norm_hypothesis,
                    registered_at_micros: now_micros(),
                });
                rec.alias_count = alias_list.len();
            }
            return Ok(DeclarativeReservation {
                candidate_id: cand_id,
                definition_id: def_id,
                release_id: existing_rel_id,
                factor_id: rec.factor_id,
                existing_definition_alias: true,
                role: input.role,
                canonical_ast_hash: ast_hash,
            });
        }

        let factor_id = state.next_factor_id;
        state.next_factor_id = state.next_factor_id.saturating_add(1);
        let event_seq = state.next_event_seq;
        state.next_event_seq = state.next_event_seq.saturating_add(1);
        let at = now_micros();
        let family_id = self.config.family_id(&self.config.family);
        let policy_id = self.config.policy_id(&family_id);
        let batch_id = sha256_hex(&format!("reserve-batch|{}|{}", rel_id, event_seq));
        let event_id = sha256_hex(&format!("event|{}|{}|reserve", rel_id, event_seq));

        let alias_entry = DeclarativeAliasRecord {
            candidate_id: cand_id.clone(),
            release_id: rel_id.clone(),
            name: input.name.trim().to_string(),
            expression: input.expression.trim().to_string(),
            universe: universe.clone(),
            direction: direction.clone(),
            role: input.role,
            tags: tags.clone(),
            market: input.market.clone(),
            supersedes: input.supersedes.clone(),
            revision_reason: input.revision_reason.clone(),
            pillar: norm_pillar.clone(),
            hypothesis: norm_hypothesis.clone(),
            registered_at_micros: at,
        };
        state.aliases.insert(rel_id.clone(), vec![alias_entry]);

        let m_cum = count_unique_alpha_attempts(
            &state.alpha_attempts,
            &state.external_ledger_trials,
            &family_id,
        );
        let record = DeclarativeFactorRecord {
            release_id: rel_id.clone(),
            definition_id: def_id.clone(),
            display_name: input.name.trim().to_string(),
            expression: input.expression.trim().to_string(),
            canonical_ast_hash: ast_hash.clone(),
            universe: universe.clone(),
            direction,
            role: input.role,
            asset_class: self.config.asset_class.clone(),
            alias_count: 1,
            tags,
            factor_id,
            family_id,
            policy_id,
            cohort_id: None,
            attempt_id: None,
            warehouse_batch_id: batch_id,
            decision_event_id: event_id,
            decision: "reserve".to_string(),
            admission_rejections: Vec::new(),
            lifecycle: DeclarativeLifecycle::Candidate,
            freshness: DeclarativeFreshness::Due,
            disposition: None,
            eval_window: None,
            mean_ic: None,
            hac_t: None,
            raw_p_value: None,
            effective_p_value: 1.0,
            adjusted_q_value: None,
            observed_effect: None,
            minimum_effect: self.config.minimum_effect,
            meets_minimum_effect: false,
            monotonicity: None,
            coverage: None,
            finite_ratio: None,
            truncation_max_diff: input.truncation_max_diff,
            paper_return_ann: None,
            live_return_ann: None,
            paper_vs_live_gap: if input.role == FactorRole::Context {
                None
            } else {
                input.paper_vs_live_gap
            },
            max_peer_corr: input.max_peer_corr,
            power_status: None,
            out_of_sample_verdict: None,
            m_cum,
            actor: self.config.actor.clone(),
            reason: "reserve candidate".to_string(),
            event_sequence: event_seq,
            at_micros: at,
            is_current: true,
            pillar: norm_pillar,
            hypothesis: norm_hypothesis,
            ic_decay: None,
            rank_autocorr: None,
            yearly_ic: None,
            quantile_profile: None,
            nearest_peers: Vec::new(),
            distribution_summary: None,
        };

        state
            .def_universe_to_release
            .insert(lookup_key, rel_id.clone());
        state.current.insert(rel_id.clone(), record.clone());
        state
            .history
            .entry(rel_id.clone())
            .or_default()
            .push(record);

        Ok(DeclarativeReservation {
            candidate_id: cand_id,
            definition_id: def_id,
            release_id: rel_id,
            factor_id,
            existing_definition_alias: false,
            role: input.role,
            canonical_ast_hash: ast_hash,
        })
    }

    /// Atomically persist a caller-updated [`DeclarativeWarehouseState`] under both
    /// the in-process mutex and cross-process L1 [`ExclusiveFileLock`] via
    /// `write_bytes_atomic`, refreshing the in-memory stamp cache. Rejects `ProductionRo`.
    pub fn commit_state_atomic(
        &self,
        state: &mut DeclarativeWarehouseState,
    ) -> Result<(), DeclarativeWarehouseError> {
        self.ensure_writable()?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let _file_lock = self.acquire_file_lock()?;
        self.save_state_atomic(state, &mut cache_slot)
    }

    /// Execute a locked reload-merge-commit transaction under both the in-process mutex
    /// and cross-process L1 [`ExclusiveFileLock`], preventing concurrent writers or long
    /// batch evaluations from overwriting freshly landed reservations or `M_cum` attempts.
    pub fn commit_with_locked_reload<T, F>(&self, mutate: F) -> Result<T, DeclarativeWarehouseError>
    where
        F: FnOnce(&mut DeclarativeWarehouseState) -> Result<T, DeclarativeWarehouseError>,
    {
        self.ensure_writable()?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let _file_lock = self.acquire_file_lock()?;
        let (mut state, _) = self.load_state_cached(&mut cache_slot)?;
        let out = mutate(&mut state)?;
        self.save_state_atomic(&mut state, &mut cache_slot)?;
        Ok(out)
    }

    /// Reserve a factor candidate (performing canonical AST synonym deduplication).
    ///
    /// Rejects `ProductionRo` handles fail-closed before touching the lock or disk.
    pub fn reserve(
        &self,
        input: &DeclarativeCandidateInput,
    ) -> Result<DeclarativeReservation, DeclarativeWarehouseError> {
        self.ensure_writable()?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let _file_lock = self.acquire_file_lock()?;
        let (mut state, _) = self.load_state_cached(&mut cache_slot)?;
        let res = self.reserve_in_state(&mut state, input)?;
        self.save_state_atomic(&mut state, &mut cache_slot)?;
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    fn synth_candidate(name: &str, expr: &str) -> DeclarativeCandidateInput {
        DeclarativeCandidateInput {
            name: name.to_string(),
            expression: expr.to_string(),
            universe: Some("all_a".to_string()),
            direction: "long".to_string(),
            role: FactorRole::Alpha,
            tags: Vec::new(),
            market: "CN".to_string(),
            supersedes: None,
            revision_reason: None,
            truncation_max_diff: Some(0.0),
            paper_vs_live_gap: None,
            max_peer_corr: None,
            pillar: None,
            hypothesis: None,
        }
    }

    #[test]
    fn sibling_warehouses_serialize_mutations_via_exclusive_file_lock_without_lost_updates() {
        let dir = tempfile::tempdir().unwrap();
        let n_threads = 6usize;
        let per_thread = 5usize;
        let barrier = Arc::new(Barrier::new(n_threads));
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let store_dir = dir.path().to_path_buf();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                // Separate handle per thread simulates independent processes sharing store_dir.
                let wh = DeclarativeFactorWarehouse::new(DeclarativeWarehouseConfig {
                    store_dir,
                    asset_class: "cn_stock".to_string(),
                    ..Default::default()
                })
                .unwrap();
                barrier.wait();
                for k in 0..per_thread {
                    let window = (tid * per_thread + k + 2) as u32;
                    let name = format!("f_{tid}_{k}");
                    let expr = format!("ts_mean(1d:close, {window})");
                    wh.reserve(&synth_candidate(&name, &expr)).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let reader =
            DeclarativeFactorWarehouse::open_readonly(dir.path().to_path_buf(), "cn_stock")
                .unwrap();
        let snap = reader.load_state_snapshot().unwrap();
        assert_eq!(snap.current.len(), n_threads * per_thread);
        assert_eq!(snap.next_factor_id, (n_threads * per_thread + 1) as u64);
    }

    #[cfg(unix)]
    #[test]
    fn declarative_warehouse_open_rejects_symlink_state_file() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real_state.json");
        std::fs::write(&real, b"{}").unwrap();
        let asset_dir = dir.path().join("cn_stock");
        std::fs::create_dir_all(&asset_dir).unwrap();
        symlink(&real, asset_dir.join(WAREHOUSE_FILE_NAME)).unwrap();

        assert!(
            DeclarativeFactorWarehouse::open_readonly(dir.path().to_path_buf(), "cn_stock")
                .is_err()
        );
    }
}
