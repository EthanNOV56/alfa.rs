//! Read-only discovery queries, correlation snapshot filtering, summaries, and policy revision.

use std::collections::BTreeMap;

use super::eval::{
    compute_fdr_map, count_unique_alpha_attempts, count_unique_alpha_attempts_all,
    estimate_power_status, evaluate_alpha_rejections, transition_lifecycle,
};
use super::store::DeclarativeFactorWarehouse;
use super::types::{
    AlphaAttemptRecord, DeclarativeAliasRecord, DeclarativeFactorBatchReport,
    DeclarativeFactorHistory, DeclarativeFactorPage, DeclarativeFactorRecord,
    DeclarativeFamilyPolicy, DeclarativeFreshness, DeclarativeLifecycle, DeclarativeWarehouseError,
    DeclarativeWarehouseState, DeclarativeWarehouseSummary, FactorRole, PersistedCorrMatrixView,
    PersistedCorrSnapshot, format_utc_rfc3339_from_micros, now_micros, sha256_hex,
};

struct KeptCorrEntry {
    orig_idx: usize,
    release_id: String,
    display_name: String,
    pillar: Option<String>,
    role: FactorRole,
}

/// Filter a persisted correlation snapshot by optional `role` and `status_filter`,
/// refreshing metadata from `state.current` and returning `None` if `< 2` factors match.
fn filter_corr_snapshot(
    snap: &PersistedCorrSnapshot,
    current: &BTreeMap<String, DeclarativeFactorRecord>,
    role: Option<FactorRole>,
    status_filter: Option<DeclarativeLifecycle>,
) -> Option<PersistedCorrMatrixView> {
    let mut kept: Vec<KeptCorrEntry> = Vec::new();
    for (idx, rel_id) in snap.release_ids.iter().enumerate() {
        let (disp, pillar, eff_role, eff_status) = if let Some(rec) = current.get(rel_id) {
            (
                rec.display_name.clone(),
                rec.pillar.clone(),
                rec.role,
                rec.lifecycle,
            )
        } else {
            let disp = snap
                .display_names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| rel_id.clone());
            let pillar = snap.pillars.get(idx).cloned().flatten();
            let eff_role = snap.roles.get(idx).copied().unwrap_or(FactorRole::Alpha);
            let eff_status = snap
                .statuses
                .get(idx)
                .copied()
                .unwrap_or(DeclarativeLifecycle::Candidate);
            (disp, pillar, eff_role, eff_status)
        };

        if let Some(req_role) = role
            && eff_role != req_role
        {
            continue;
        }
        if let Some(req_status) = status_filter
            && eff_status != req_status
        {
            continue;
        }
        kept.push(KeptCorrEntry {
            orig_idx: idx,
            release_id: rel_id.clone(),
            display_name: disp,
            pillar,
            role: eff_role,
        });
    }

    let k = kept.len();
    if k < 2 {
        return None;
    }

    let mut release_ids = Vec::with_capacity(k);
    let mut display_names = Vec::with_capacity(k);
    let mut pillars = Vec::with_capacity(k);
    let mut roles = Vec::with_capacity(k);
    let mut orig_indices = Vec::with_capacity(k);
    for entry in kept {
        orig_indices.push(entry.orig_idx);
        release_ids.push(entry.release_id);
        display_names.push(entry.display_name);
        pillars.push(entry.pillar);
        roles.push(entry.role);
    }

    let mut matrix = Vec::with_capacity(k);
    let mut n_obs = Vec::with_capacity(k);
    let mut max_abs_offdiag = f64::NAN;

    for (i, &oi) in orig_indices.iter().enumerate() {
        let mut row_v = Vec::with_capacity(k);
        let mut row_n = Vec::with_capacity(k);
        for (j, &oj) in orig_indices.iter().enumerate() {
            let v = snap
                .matrix
                .get(oi)
                .and_then(|r| r.get(oj))
                .copied()
                .unwrap_or(f64::NAN);
            let n = snap
                .n_obs
                .get(oi)
                .and_then(|r| r.get(oj))
                .copied()
                .unwrap_or(0);
            if i != j && v.is_finite() {
                let abs_v = v.abs();
                if max_abs_offdiag.is_nan() || abs_v > max_abs_offdiag {
                    max_abs_offdiag = abs_v;
                }
            }
            row_v.push(v);
            row_n.push(n);
        }
        matrix.push(row_v);
        n_obs.push(row_n);
    }

    Some(PersistedCorrMatrixView {
        release_ids,
        display_names,
        pillars,
        roles,
        matrix,
        n_obs,
        method: "spearman".to_string(),
        computed_window: snap.computed_window.clone(),
        max_abs_offdiag,
    })
}

impl DeclarativeFactorWarehouse {
    /// Retrieve current record for `release_id`.
    pub fn get(
        &self,
        release_id: &str,
    ) -> Result<DeclarativeFactorRecord, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        state.current.get(release_id).cloned().ok_or_else(|| {
            DeclarativeWarehouseError::NotFound(format!(
                "factor release_id {release_id:?} not found in declarative FactorWarehouse"
            ))
        })
    }

    fn build_history(
        state: &DeclarativeWarehouseState,
        release_id: &str,
        after_event_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorHistory, DeclarativeWarehouseError> {
        let current = state.current.get(release_id).cloned().ok_or_else(|| {
            DeclarativeWarehouseError::NotFound(format!(
                "factor release_id {release_id:?} not found in declarative FactorWarehouse"
            ))
        })?;
        let all_events = state.history.get(release_id).cloned().unwrap_or_default();
        let start_idx = if let Some(cursor) = after_event_id {
            all_events
                .iter()
                .position(|r| r.decision_event_id == cursor)
                .map_or(0, |p| p + 1)
        } else {
            0
        };
        let eff_limit = limit.max(1);
        let slice: Vec<DeclarativeFactorRecord> = all_events
            .iter()
            .skip(start_idx)
            .take(eff_limit)
            .cloned()
            .collect();
        let next_event_id = if start_idx + slice.len() < all_events.len() {
            slice.last().map(|r| r.decision_event_id.clone())
        } else {
            None
        };
        Ok(DeclarativeFactorHistory {
            release_id: release_id.to_string(),
            records: slice,
            current,
            next_event_id,
        })
    }

    fn build_aliases(
        state: &DeclarativeWarehouseState,
        release_id: &str,
        after_candidate_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DeclarativeAliasRecord>, DeclarativeWarehouseError> {
        if !state.current.contains_key(release_id) {
            return Err(DeclarativeWarehouseError::NotFound(format!(
                "factor release_id {release_id:?} not found in declarative FactorWarehouse"
            )));
        }
        let all = state.aliases.get(release_id).cloned().unwrap_or_default();
        let start_idx = if let Some(cursor) = after_candidate_id {
            all.iter()
                .position(|a| a.candidate_id == cursor)
                .map_or(0, |p| p + 1)
        } else {
            0
        };
        Ok(all.into_iter().skip(start_idx).take(limit.max(1)).collect())
    }

    /// Paginated chronological decision history for `release_id`.
    pub fn history(
        &self,
        release_id: &str,
        after_event_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorHistory, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Self::build_history(&state, release_id, after_event_id, limit)
    }

    /// Paginated synonym aliases registered under `release_id`.
    pub fn aliases(
        &self,
        release_id: &str,
        after_candidate_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DeclarativeAliasRecord>, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Self::build_aliases(&state, release_id, after_candidate_id, limit)
    }

    /// Single-snapshot atomic read of `(record, history, aliases)` for `release_id`
    /// under one `state_lock` acquisition, eliminating torn multi-lock detail views
    /// in `alfars-lab::governance::factor_board` (`ADR-020` Stage 1b Defect #5).
    pub fn detail_snapshot(
        &self,
        release_id: &str,
        history_limit: usize,
        aliases_limit: usize,
    ) -> Result<
        (
            DeclarativeFactorRecord,
            DeclarativeFactorHistory,
            Vec<DeclarativeAliasRecord>,
        ),
        DeclarativeWarehouseError,
    > {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        let history = Self::build_history(&state, release_id, None, history_limit)?;
        let record = history.current.clone();
        let aliases = Self::build_aliases(&state, release_id, None, aliases_limit)?;
        Ok((record, history, aliases))
    }

    /// Filtered keyset-paginated listing across lifecycle, freshness, family, tags, and role.
    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves established multi-axis catalog filter API consumed by alfars-lab and alfars-py"
    )]
    pub fn list(
        &self,
        status: Option<DeclarativeLifecycle>,
        freshness: Option<DeclarativeFreshness>,
        family_id: Option<&str>,
        tags: &[String],
        role: Option<FactorRole>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorPage, DeclarativeWarehouseError> {
        let status_str = status.map_or("any", DeclarativeLifecycle::as_str);
        let freshness_str = freshness.map_or("any", DeclarativeFreshness::as_str);
        let tags_opt = if tags.is_empty() { None } else { Some(tags) };
        self.list_filtered(
            status_str,
            freshness_str,
            family_id,
            tags_opt,
            role,
            None,
            None,
            after_release_id,
            limit,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Shared single-snapshot filter builder invoked by list_filtered and summary_and_list_filtered"
    )]
    fn build_list_filtered(
        &self,
        state: &DeclarativeWarehouseState,
        status_filter: Option<DeclarativeLifecycle>,
        freshness_filter: Option<DeclarativeFreshness>,
        family_id: Option<&str>,
        tags: Option<&[String]>,
        role: Option<FactorRole>,
        pillar: Option<&str>,
        search: Option<&str>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> DeclarativeFactorPage {
        let resolved_family_filter = family_id.map(|raw| {
            if state.policies.contains_key(raw)
                || state.current.values().any(|r| r.family_id == raw)
                || state.alpha_attempts.iter().any(|a| a.family_id == raw)
            {
                raw.to_string()
            } else {
                let candidate_hash = self.config.family_id(raw);
                if state.policies.contains_key(&candidate_hash)
                    || state
                        .current
                        .values()
                        .any(|r| r.family_id == candidate_hash)
                    || state
                        .alpha_attempts
                        .iter()
                        .any(|a| a.family_id == candidate_hash)
                {
                    candidate_hash
                } else {
                    raw.to_string()
                }
            }
        });

        let m_cum = if let Some(ref fam) = resolved_family_filter {
            count_unique_alpha_attempts(&state.alpha_attempts, &state.external_ledger_trials, fam)
        } else {
            let default_fam = self.config.family_id(&self.config.family);
            if state.policies.contains_key(&default_fam)
                || state
                    .alpha_attempts
                    .iter()
                    .any(|a| a.family_id == default_fam)
            {
                count_unique_alpha_attempts(
                    &state.alpha_attempts,
                    &state.external_ledger_trials,
                    &default_fam,
                )
            } else {
                count_unique_alpha_attempts_all(
                    &state.alpha_attempts,
                    &state.external_ledger_trials,
                )
            }
        };

        let pillar_needle = pillar
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let search_needle = search
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let req_tags = tags.unwrap_or(&[]);

        let mut matching: Vec<DeclarativeFactorRecord> = state
            .current
            .values()
            .filter(|rec| {
                if let Some(st) = status_filter
                    && rec.lifecycle != st
                {
                    return false;
                }
                if let Some(fr) = freshness_filter
                    && rec.freshness != fr
                {
                    return false;
                }
                if let Some(ref fam) = resolved_family_filter
                    && rec.family_id != *fam
                {
                    return false;
                }
                if let Some(r) = role
                    && rec.role != r
                {
                    return false;
                }
                if !req_tags.is_empty()
                    && !req_tags.iter().all(|t| rec.tags.iter().any(|rt| rt == t))
                {
                    return false;
                }
                if let Some(ref p_target) = pillar_needle
                    && !rec
                        .pillar
                        .as_deref()
                        .is_some_and(|rp| rp.trim().to_lowercase() == *p_target)
                {
                    return false;
                }
                if let Some(ref needle) = search_needle {
                    let hit = rec.display_name.to_lowercase().contains(needle)
                        || rec.release_id.to_lowercase().contains(needle)
                        || rec.expression.to_lowercase().contains(needle)
                        || rec
                            .pillar
                            .as_deref()
                            .is_some_and(|p| p.to_lowercase().contains(needle))
                        || rec
                            .hypothesis
                            .as_deref()
                            .is_some_and(|h| h.to_lowercase().contains(needle))
                        || rec.tags.iter().any(|t| t.to_lowercase().contains(needle));
                    if !hit {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();

        matching.sort_by(|a, b| a.release_id.cmp(&b.release_id));

        let start_idx = if let Some(cursor) = after_release_id {
            matching
                .iter()
                .position(|r| r.release_id.as_str() > cursor)
                .unwrap_or(matching.len())
        } else {
            0
        };

        let eff_limit = limit.max(1);
        let records: Vec<DeclarativeFactorRecord> = matching
            .iter()
            .skip(start_idx)
            .take(eff_limit)
            .cloned()
            .collect();
        let next_after_release_id = if start_idx + records.len() < matching.len() {
            records.last().map(|r| r.release_id.clone())
        } else {
            None
        };

        let asset_class = if state.asset_class.trim().is_empty() {
            self.config.asset_class.clone()
        } else {
            state.asset_class.clone()
        };

        DeclarativeFactorPage {
            records,
            next_after_release_id,
            m_cum,
            asset_class,
        }
    }

    fn build_summary(&self, state: &DeclarativeWarehouseState) -> DeclarativeWarehouseSummary {
        let asset_class = if state.asset_class.trim().is_empty() {
            self.config.asset_class.clone()
        } else {
            state.asset_class.clone()
        };
        let is_val_max_date = state
            .is_val_max_date
            .clone()
            .or_else(|| self.config.is_val_max_date.clone());
        let active_policies: Vec<DeclarativeFamilyPolicy> =
            state.policies.values().cloned().collect();
        let m_cum =
            count_unique_alpha_attempts_all(&state.alpha_attempts, &state.external_ledger_trials);

        let mut admitted_alpha_count = 0usize;
        let mut admitted_context_count = 0usize;
        let mut graveyard_count = 0usize;
        for rec in state.current.values() {
            match (rec.role, rec.lifecycle) {
                (FactorRole::Alpha, DeclarativeLifecycle::Registered) => {
                    admitted_alpha_count += 1;
                }
                (FactorRole::Context, DeclarativeLifecycle::Registered) => {
                    admitted_context_count += 1;
                }
                (_, DeclarativeLifecycle::Rejected) => {
                    graveyard_count += 1;
                }
                _ => {}
            }
        }
        let total_releases = state.current.len();

        let last_updated_micros = if state.last_updated_micros > 0 {
            state.last_updated_micros
        } else {
            let max_rec = state
                .current
                .values()
                .map(|r| r.at_micros)
                .max()
                .unwrap_or(0);
            let max_pol = state
                .policies
                .values()
                .map(|p| p.updated_at_micros)
                .max()
                .unwrap_or(0);
            max_rec.max(max_pol)
        };
        let last_updated_iso = format_utc_rfc3339_from_micros(last_updated_micros);

        DeclarativeWarehouseSummary {
            asset_class,
            is_val_max_date,
            active_policies,
            m_cum,
            admitted_alpha_count,
            admitted_context_count,
            graveyard_count,
            total_releases,
            last_updated_micros,
            last_updated_iso,
        }
    }

    /// Extended filtered keyset-paginated listing adding `pillar` (exact case-insensitive)
    /// and `search` (case-insensitive substring over name/id/expression/pillar/hypothesis/tags)
    /// (`AF-111`).
    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves established AF-111 catalog filter API with pillar and substring search"
    )]
    pub fn list_filtered(
        &self,
        status: &str,
        freshness: &str,
        family_id: Option<&str>,
        tags: Option<&[String]>,
        role: Option<FactorRole>,
        pillar: Option<&str>,
        search: Option<&str>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorPage, DeclarativeWarehouseError> {
        let status_filter = DeclarativeLifecycle::parse_filter(status)?;
        let freshness_filter = DeclarativeFreshness::parse_filter(freshness)?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Ok(self.build_list_filtered(
            &state,
            status_filter,
            freshness_filter,
            family_id,
            tags,
            role,
            pillar,
            search,
            after_release_id,
            limit,
        ))
    }

    /// Single-snapshot atomic read of `(summary, filtered_page)` under one
    /// `state_lock` acquisition, guaranteeing consistent `summary` and `records`
    /// for `alfars-lab::governance::factor_board` (`ADR-020` Stage 1b Defect #5).
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches list_filtered filter axis signature for single-snapshot HTTP serving"
    )]
    pub fn summary_and_list_filtered(
        &self,
        status: &str,
        freshness: &str,
        family_id: Option<&str>,
        tags: Option<&[String]>,
        role: Option<FactorRole>,
        pillar: Option<&str>,
        search: Option<&str>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> Result<(DeclarativeWarehouseSummary, DeclarativeFactorPage), DeclarativeWarehouseError>
    {
        let status_filter = DeclarativeLifecycle::parse_filter(status)?;
        let freshness_filter = DeclarativeFreshness::parse_filter(freshness)?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        let summary = self.build_summary(&state);
        let page = self.build_list_filtered(
            &state,
            status_filter,
            freshness_filter,
            family_id,
            tags,
            role,
            pillar,
            search,
            after_release_id,
            limit,
        );
        Ok((summary, page))
    }

    /// Return a read-only overview summary for this warehouse (`AF-111`).
    pub fn summary(&self) -> Result<DeclarativeWarehouseSummary, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Ok(self.build_summary(&state))
    }

    /// Read the persisted Train-only pairwise Spearman correlation matrix filtered by
    /// `role` and `status` (`"any"` or lifecycle state), returning `Ok(None)` if no
    /// snapshot exists or `< 2` factors match (`AF-111`). Zero market-data access.
    pub fn corr_matrix_with_meta(
        &self,
        role: Option<FactorRole>,
        status: &str,
    ) -> Result<Option<PersistedCorrMatrixView>, DeclarativeWarehouseError> {
        let status_filter = DeclarativeLifecycle::parse_filter(status)?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        let Some(ref snap) = state.corr_snapshot else {
            return Ok(None);
        };
        Ok(filter_corr_snapshot(
            snap,
            &state.current,
            role,
            status_filter,
        ))
    }

    /// Revise multiple-testing / admission policy for a family and re-score all persisted attempts
    /// without re-evaluating market data.
    ///
    /// `extra_external_trials` merges any live `TrialLedger` records (`(ledger_match_key, p_value)`)
    /// with persisted external trials so `M_cum` can never shrink across policy revisions.
    /// Rejects `ProductionRo` handles fail-closed.
    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves explicit declarative policy-revision contract with external trial merge"
    )]
    pub fn revise_policy_with_external_trials(
        &self,
        family_id: &str,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        min_monotonicity: Option<f64>,
        actor: &str,
        reason: &str,
        extra_external_trials: &[(String, f64)],
    ) -> Result<DeclarativeFactorBatchReport, DeclarativeWarehouseError> {
        self.ensure_writable()?;
        if !matches!(fdr_method, "bh" | "by") {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "fdr_method must be 'bh' or 'by' (got {fdr_method:?})"
            )));
        }
        if !(fdr_alpha.is_finite() && fdr_alpha > 0.0 && fdr_alpha < 1.0) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "fdr_alpha must be in (0, 1) (got {fdr_alpha})"
            )));
        }
        if !(minimum_effect.is_finite() && minimum_effect >= 0.0) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "minimum_effect must be finite >= 0 (got {minimum_effect})"
            )));
        }
        if !(desired_power.is_finite() && desired_power > 0.0 && desired_power < 1.0) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "desired_power must be in (0, 1) (got {desired_power})"
            )));
        }
        if let Some(mono) = min_monotonicity
            && !(mono.is_finite() && (-1.0..=1.0).contains(&mono))
        {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "min_monotonicity must be in [-1, 1] (got {mono})"
            )));
        }
        if actor.trim().is_empty() || reason.trim().is_empty() {
            return Err(DeclarativeWarehouseError::InvalidInput(
                "actor and reason must be non-empty".into(),
            ));
        }

        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let _file_lock = self.acquire_file_lock()?;
        let (mut state, _) = self.load_state_cached(&mut cache_slot)?;

        for (k, p) in extra_external_trials {
            let clamped = if p.is_finite() {
                p.clamp(0.0, 1.0)
            } else {
                1.0
            };
            state.external_ledger_trials.insert(k.clone(), clamped);
        }

        let resolved_family_id = if state.policies.contains_key(family_id) {
            family_id.to_string()
        } else {
            let candidate_hash = self.config.family_id(family_id);
            if state.policies.contains_key(&candidate_hash)
                || state
                    .alpha_attempts
                    .iter()
                    .any(|a| a.family_id == candidate_hash)
            {
                candidate_hash
            } else {
                family_id.to_string()
            }
        };

        let existing_policy = state.policies.get(&resolved_family_id).cloned();
        let eff_mono = min_monotonicity.unwrap_or_else(|| {
            existing_policy
                .as_ref()
                .map_or(self.config.min_monotonicity, |p| p.min_monotonicity)
        });
        let eff_cov = existing_policy
            .as_ref()
            .map_or(self.config.min_coverage, |p| p.min_coverage);
        let eff_fin = existing_policy
            .as_ref()
            .map_or(self.config.min_finite_ratio, |p| p.min_finite_ratio);
        let eff_trunc = existing_policy
            .as_ref()
            .map_or(self.config.require_truncation_audit, |p| {
                p.require_truncation_audit
            });
        let fam_alias = existing_policy
            .as_ref()
            .map_or_else(|| self.config.family.clone(), |p| p.family_alias.clone());

        let new_policy_id = sha256_hex(&format!(
            "policy:v1|{}|{}|{:.8}|{:.8}|{:.8}|{:.8}|{:.8}|{:.8}|{}",
            resolved_family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            eff_mono,
            eff_cov,
            eff_fin,
            eff_trunc
        ));
        let at = now_micros();
        let batch_id = sha256_hex(&format!(
            "policy-rev|{}|{}|{}",
            resolved_family_id, new_policy_id, at
        ));

        let new_policy = DeclarativeFamilyPolicy {
            family_id: resolved_family_id.clone(),
            family_alias: fam_alias,
            policy_id: new_policy_id.clone(),
            fdr_method: fdr_method.to_string(),
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity: eff_mono,
            min_coverage: eff_cov,
            min_finite_ratio: eff_fin,
            require_truncation_audit: eff_trunc,
            actor: actor.trim().to_string(),
            reason: reason.trim().to_string(),
            updated_at_micros: at,
        };
        state
            .policies
            .insert(resolved_family_id.clone(), new_policy.clone());

        let family_attempts: Vec<&AlphaAttemptRecord> = state
            .alpha_attempts
            .iter()
            .filter(|a| a.family_id == resolved_family_id)
            .collect();
        let persisted_ext: Vec<(String, f64)> = state
            .external_ledger_trials
            .iter()
            .map(|(k, &p)| (k.clone(), p))
            .collect();
        let (m_cum, q_by_hyp) = compute_fdr_map(&family_attempts, &persisted_ext, fdr_method);

        let mut lifecycle_updates = Vec::new();
        let mut decision_event_ids = Vec::new();

        let mut latest_attempt_by_release: BTreeMap<String, AlphaAttemptRecord> = BTreeMap::new();
        for att in state
            .alpha_attempts
            .iter()
            .filter(|a| a.family_id == resolved_family_id)
        {
            latest_attempt_by_release.insert(att.release_id.clone(), att.clone());
        }

        let release_ids: Vec<String> = latest_attempt_by_release.keys().cloned().collect();
        for rel_id in release_ids {
            let Some(att) = latest_attempt_by_release.get(&rel_id) else {
                continue;
            };
            let Some(prev_rec) = state.current.get(&rel_id).cloned() else {
                continue;
            };
            if prev_rec.role != FactorRole::Alpha {
                continue;
            }
            let q_val = q_by_hyp.get(&att.hypothesis_key()).copied().unwrap_or(1.0);
            let power_status = match (att.mean_ic, att.std_rank_ic, att.scored_days) {
                (Some(mic), Some(sic), Some(days)) => {
                    estimate_power_status(mic, sic, days, fdr_alpha, desired_power)
                }
                _ => att.power_status,
            };
            let rejections = evaluate_alpha_rejections(
                att.mean_ic,
                q_val,
                att.monotonicity,
                att.coverage,
                att.finite_ratio,
                att.truncation_max_diff,
                power_status,
                att.out_of_sample_verdict,
                att.evaluation_failed,
                &new_policy,
            );
            let passed = rejections.is_empty();
            let (new_lifecycle, new_freshness, new_decision, new_disp) =
                transition_lifecycle(prev_rec.lifecycle, prev_rec.freshness, passed);

            let seq = state.next_event_seq;
            state.next_event_seq = state.next_event_seq.saturating_add(1);
            let event_id = sha256_hex(&format!("event|{}|{}|{}", rel_id, seq, new_decision));

            if let Some(hist) = state.history.get_mut(&rel_id) {
                for old in hist.iter_mut() {
                    old.is_current = false;
                }
            }

            let mut updated = prev_rec;
            updated.policy_id = new_policy_id.clone();
            updated.warehouse_batch_id = batch_id.clone();
            updated.decision_event_id = event_id.clone();
            updated.decision = new_decision.to_string();
            updated.admission_rejections = rejections;
            updated.lifecycle = new_lifecycle;
            updated.freshness = new_freshness;
            updated.disposition = Some(new_disp);
            updated.adjusted_q_value = Some(q_val);
            updated.minimum_effect = minimum_effect;
            updated.meets_minimum_effect = att
                .mean_ic
                .is_some_and(|ic| ic.is_finite() && ic >= minimum_effect);
            updated.power_status = Some(power_status);
            updated.m_cum = m_cum;
            updated.actor = actor.trim().to_string();
            updated.reason = reason.trim().to_string();
            updated.event_sequence = seq;
            updated.at_micros = at;
            updated.is_current = true;

            state.current.insert(rel_id.clone(), updated.clone());
            state
                .history
                .entry(rel_id)
                .or_default()
                .push(updated.clone());
            decision_event_ids.push(event_id);
            lifecycle_updates.push(updated);
        }

        self.save_state_atomic(&mut state, &mut cache_slot)?;
        Ok(DeclarativeFactorBatchReport {
            family_id: resolved_family_id,
            policy_id: new_policy_id,
            trigger: "policy_revision".to_string(),
            cohort_id: None,
            warehouse_batch_id: batch_id,
            eval_window: None,
            m_cum,
            entries: Vec::new(),
            lifecycle_updates,
            decision_event_ids,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Thin convenience wrapper over revise_policy_with_external_trials"
    )]
    pub fn revise_policy(
        &self,
        family_id: &str,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        min_monotonicity: Option<f64>,
        actor: &str,
        reason: &str,
    ) -> Result<DeclarativeFactorBatchReport, DeclarativeWarehouseError> {
        self.revise_policy_with_external_trials(
            family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity,
            actor,
            reason,
            &[],
        )
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use alfars_contracts::governance::artifact_closure::WarehouseMode;

    use super::super::types::*;
    use super::*;

    fn sample_candidate(name: &str, expr: &str, role: FactorRole) -> DeclarativeCandidateInput {
        DeclarativeCandidateInput {
            name: name.to_string(),
            expression: expr.to_string(),
            universe: Some("U_entry".to_string()),
            direction: "long".to_string(),
            role,
            tags: vec!["val".to_string(), "alpha_tag".to_string()],
            market: "cn_cb".to_string(),
            supersedes: None,
            revision_reason: None,
            truncation_max_diff: Some(0.0),
            paper_vs_live_gap: Some(0.01),
            max_peer_corr: None,
            pillar: Some("Valuation".to_string()),
            hypothesis: Some("Mean reversion on convertible spread".to_string()),
        }
    }

    #[test]
    fn canonical_sha256_golden_digests_match_standard_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = DeclarativeWarehouseConfig {
            store_dir: dir.path().to_path_buf(),
            asset_class: "cn_cb".to_string(),
            family: "cb_alpha".to_string(),
            ..Default::default()
        };
        let fam_id = cfg.family_id("cb_alpha");
        assert_eq!(
            fam_id,
            "0322a4cac6682ca2251df2021c1fb24ee689036ab65c8b2ef1c7b47cc4aa1834"
        );
        let pol_id = cfg.policy_id(&fam_id);
        assert_eq!(
            pol_id,
            "98875d5723782c9ba13106156899d94c770deefe89ef90d98f496f39e8c56447"
        );

        let wh = DeclarativeFactorWarehouse::new(cfg).unwrap();
        let cand = sample_candidate("f_alpha", "cs_rank(close)", FactorRole::Alpha);
        let res = wh.reserve(&cand).unwrap();
        let expected_def = sha256_hex(&format!("def:v1|{}|long|alpha", res.canonical_ast_hash));
        let expected_rel = sha256_hex(&format!("rel:v1|{expected_def}|U_entry|cn_cb|1"));
        let expected_cand = sha256_hex(&format!("cand:v1|{expected_rel}|f_alpha|alpha_tag,val"));
        assert_eq!(res.definition_id, expected_def);
        assert_eq!(res.release_id, expected_rel);
        assert_eq!(res.candidate_id, expected_cand);
    }

    #[test]
    fn reserve_deduplicates_aliases_isolates_roles_bumps_supersedes_and_blocks_lookahead() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = DeclarativeWarehouseConfig {
            store_dir: dir.path().to_path_buf(),
            asset_class: "cn_cb".to_string(),
            ..Default::default()
        };
        let wh = DeclarativeFactorWarehouse::new(cfg).unwrap();
        assert_eq!(wh.mode(), WarehouseMode::ResearchRw);
        assert!(!wh.is_read_only());

        // Lookahead firewall rejects fwd_ret / fwd_ret_c2c fail-closed.
        let leak = sample_candidate("leak", "fwd_ret(close, 5)", FactorRole::Alpha);
        assert!(matches!(
            wh.reserve(&leak),
            Err(DeclarativeWarehouseError::Lookahead(_))
        ));
        let leak_c2c = sample_candidate("leak2", "fwd_ret_c2c(close, 1)", FactorRole::Alpha);
        assert!(matches!(
            wh.reserve(&leak_c2c),
            Err(DeclarativeWarehouseError::Lookahead(_))
        ));

        let c1 = sample_candidate("alpha_v1", "cs_rank(close)", FactorRole::Alpha);
        let r1 = wh.reserve(&c1).unwrap();
        assert!(!r1.existing_definition_alias);

        // Whitespace/parentheses synonym -> exact alias reuse.
        let mut c2 = c1.clone();
        c2.name = "alpha_v1_syn".to_string();
        c2.expression = "cs_rank( (close) )".to_string();
        let r2 = wh.reserve(&c2).unwrap();
        assert!(r2.existing_definition_alias);
        assert_eq!(r2.release_id, r1.release_id);
        assert_eq!(r2.factor_id, r1.factor_id);
        assert_eq!(wh.aliases(&r1.release_id, None, 100).unwrap().len(), 2);

        // Role isolation: same expression under Context creates a separate release.
        let mut c3 = c1.clone();
        c3.name = "ctx_close".to_string();
        c3.role = FactorRole::Context;
        let r3 = wh.reserve(&c3).unwrap();
        assert!(!r3.existing_definition_alias);
        assert_ne!(r3.release_id, r1.release_id);

        // Supersedes bumps revision deterministically and rejects missing predecessor.
        let mut c4 = c1.clone();
        c4.name = "alpha_v2".to_string();
        c4.supersedes = Some(r1.release_id.clone());
        let r4 = wh.reserve(&c4).unwrap();
        assert!(!r4.existing_definition_alias);
        assert_ne!(r4.release_id, r1.release_id);
        assert_eq!(r4.definition_id, r1.definition_id);

        let mut bad_sup = c1;
        bad_sup.supersedes = Some("missing_release".to_string());
        assert!(matches!(
            wh.reserve(&bad_sup),
            Err(DeclarativeWarehouseError::NotFound(_))
        ));
    }

    #[test]
    fn production_ro_mode_forbids_all_mutations_and_supports_atomic_reload() {
        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("wh");

        // Missing store_dir / asset_class / traversal fail closed.
        assert!(matches!(
            DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), "cn_cb"),
            Err(DeclarativeWarehouseError::NotFound(_))
        ));
        assert!(matches!(
            DeclarativeFactorWarehouse::list_asset_classes(&store_dir),
            Err(DeclarativeWarehouseError::NotFound(_))
        ));

        let rw = DeclarativeFactorWarehouse::new(DeclarativeWarehouseConfig {
            store_dir: store_dir.clone(),
            asset_class: "cn_cb".to_string(),
            is_val_max_date: Some("2023-12-29".to_string()),
            ..Default::default()
        })
        .unwrap();
        let r1 = rw
            .reserve(&sample_candidate("f1", "cs_rank(close)", FactorRole::Alpha))
            .unwrap();

        assert!(matches!(
            DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), ".."),
            Err(DeclarativeWarehouseError::InvalidInput(_))
        ));
        assert!(matches!(
            DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), "missing"),
            Err(DeclarativeWarehouseError::NotFound(_))
        ));
        assert_eq!(
            DeclarativeFactorWarehouse::list_asset_classes(&store_dir).unwrap(),
            vec!["cn_cb".to_string()]
        );

        let ro = DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), "cn_cb").unwrap();
        assert_eq!(ro.mode(), WarehouseMode::ProductionRo);
        assert!(ro.is_read_only());

        let state_file = store_dir.join("cn_cb").join(WAREHOUSE_FILE_NAME);
        let bytes_before = fs::read(&state_file).unwrap();

        // Every mutating method fails closed with ReadOnlyViolation.
        assert!(matches!(
            ro.reserve(&sample_candidate("f2", "cs_rank(open)", FactorRole::Alpha)),
            Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
        ));
        assert!(matches!(
            ro.revise_policy("default", "bh", 0.05, 0.02, 0.80, None, "a", "r"),
            Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
        ));
        let mut snap = ro.load_state_snapshot().unwrap();
        assert!(matches!(
            ro.reserve_in_state(
                &mut snap,
                &sample_candidate("f3", "cs_rank(high)", FactorRole::Alpha)
            ),
            Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
        ));
        assert!(matches!(
            ro.commit_state_atomic(&mut snap),
            Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
        ));
        assert_eq!(fs::read(&state_file).unwrap(), bytes_before);

        // Reload detects unchanged vs externally updated atomic commit.
        assert!(!ro.reload().unwrap());
        let r2 = rw
            .reserve(&sample_candidate("f2", "cs_rank(open)", FactorRole::Alpha))
            .unwrap();
        assert!(ro.reload().unwrap());
        assert!(!ro.reload().unwrap());
        assert_eq!(ro.get(&r1.release_id).unwrap().display_name, "f1");
        assert_eq!(ro.get(&r2.release_id).unwrap().display_name, "f2");
        let summary = ro.summary().unwrap();
        assert_eq!(summary.total_releases, 2);
        assert_eq!(summary.is_val_max_date.as_deref(), Some("2023-12-29"));
        assert!(summary.last_updated_iso.is_some());
    }

    #[test]
    fn bh_by_fdr_power_and_policy_revision_lifecycle_transitions() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = DeclarativeWarehouseConfig {
            store_dir: dir.path().to_path_buf(),
            asset_class: "cn_cb".to_string(),
            family: "cb_alpha".to_string(),
            fdr_alpha: 0.05,
            minimum_effect: 0.02,
            desired_power: 0.80,
            min_monotonicity: 0.50,
            ..Default::default()
        };
        let fam_id = cfg.family_id("cb_alpha");
        let wh = DeclarativeFactorWarehouse::new(cfg).unwrap();

        let r1 = wh
            .reserve(&sample_candidate(
                "strong_a",
                "cs_rank(close)",
                FactorRole::Alpha,
            ))
            .unwrap();
        let r2 = wh
            .reserve(&sample_candidate(
                "weak_b",
                "cs_rank(open)",
                FactorRole::Alpha,
            ))
            .unwrap();

        let mut state = wh.load_state_snapshot().unwrap();
        let make_attempt =
            |res: &DeclarativeReservation, p: f64, ic: f64, mono: f64| AlphaAttemptRecord {
                attempt_id: format!("att-{}", res.release_id),
                release_id: res.release_id.clone(),
                definition_id: res.definition_id.clone(),
                canonical_ast_hash: res.canonical_ast_hash.clone(),
                universe: "U_entry".to_string(),
                family_id: fam_id.clone(),
                eval_window: ("2020-01-02".into(), "2022-12-30".into()),
                effective_p_value: p,
                raw_p_value: Some(p),
                mean_ic: Some(ic),
                std_rank_ic: Some(0.08),
                scored_days: Some(250),
                hac_t: Some(3.5),
                monotonicity: Some(mono),
                coverage: Some(1.0),
                finite_ratio: Some(1.0),
                truncation_max_diff: Some(0.0),
                paper_return_ann: Some(0.15),
                live_return_ann: Some(0.12),
                paper_vs_live_gap: Some(0.03),
                max_peer_corr: None,
                power_status: estimate_power_status(ic, 0.08, 250, 0.05, 0.80),
                out_of_sample_verdict: DeclarativeOosVerdict::Fresh,
                evaluation_failed: false,
                recorded_at_micros: 100,
            };
        let a1 = make_attempt(&r1, 0.001, 0.06, 0.90);
        let a2 = make_attempt(&r2, 0.40, 0.01, 0.20);
        let k1 = a1.hypothesis_key();
        let k2 = a2.hypothesis_key();
        let refs = vec![&a1, &a2];

        // Analytic BH & BY check.
        let (m_bh, bh) = compute_fdr_map(&refs, &[], "bh");
        assert_eq!(m_bh, 2);
        assert!((bh[&k1] - 0.002).abs() < 1e-12);
        assert!((bh[&k2] - 0.40).abs() < 1e-12);

        let c2 = 1.5; // H_2 = 1 + 1/2
        let (m_by, by) = compute_fdr_map(&refs, &[], "by");
        assert_eq!(m_by, 2);
        assert!((by[&k1] - (2.0 * c2 * 0.001)).abs() < 1e-12);
        assert!((by[&k2] - (2.0 * c2 / 2.0 * 0.40)).abs() < 1e-12);

        state.alpha_attempts.push(a1.clone());
        state.alpha_attempts.push(a2);
        wh.commit_state_atomic(&mut state).unwrap();

        // Revise policy with external trial (overlap counted once + 1 new external => M_cum = 3).
        let ext = vec![
            (a1.ledger_match_key(), 0.001),
            ("2020-01-02|2022-12-30|external_hash".to_string(), 0.80),
        ];
        let rev1 = wh
            .revise_policy_with_external_trials(
                "cb_alpha",
                "bh",
                0.05,
                0.02,
                0.80,
                Some(0.50),
                "pm",
                "initial admission",
                &ext,
            )
            .unwrap();
        assert_eq!(rev1.m_cum, 3);
        let rec1 = wh.get(&r1.release_id).unwrap();
        let rec2 = wh.get(&r2.release_id).unwrap();
        assert_eq!(rec1.lifecycle, DeclarativeLifecycle::Registered);
        assert_eq!(rec1.freshness, DeclarativeFreshness::Valid);
        assert_eq!(rec1.power_status, Some(DeclarativePowerStatus::Adequate));
        assert_eq!(rec2.lifecycle, DeclarativeLifecycle::Rejected);
        assert_eq!(rec2.freshness, DeclarativeFreshness::Invalid);
        assert!(!rec2.admission_rejections.is_empty());

        // Tighten minimum_effect above 0.06 -> Registered+Valid transitions to Registered+Due.
        let rev2 = wh
            .revise_policy(
                "cb_alpha",
                "by",
                0.05,
                0.10,
                0.80,
                Some(0.50),
                "pm",
                "tighten effect",
            )
            .unwrap();
        assert_eq!(rev2.m_cum, 3); // External trial persisted; M_cum never shrinks!
        let rec1_due = wh.get(&r1.release_id).unwrap();
        assert_eq!(rec1_due.lifecycle, DeclarativeLifecycle::Registered);
        assert_eq!(rec1_due.freshness, DeclarativeFreshness::Due);
        assert_eq!(
            rec1_due.disposition,
            Some(DeclarativeDisposition::MarkedDue)
        );

        // Relax back to 0.02 -> Registered+Due transitions to Registered+Valid (Revalidated).
        let rev3 = wh
            .revise_policy(
                "cb_alpha",
                "bh",
                0.05,
                0.02,
                0.80,
                Some(0.50),
                "pm",
                "relax effect",
            )
            .unwrap();
        assert_eq!(rev3.m_cum, 3);
        let rec1_reval = wh.get(&r1.release_id).unwrap();
        assert_eq!(rec1_reval.freshness, DeclarativeFreshness::Valid);
        assert_eq!(
            rec1_reval.disposition,
            Some(DeclarativeDisposition::Revalidated)
        );
        let hist = wh.history(&r1.release_id, None, 20).unwrap();
        assert_eq!(hist.records.len(), 4); // reserve + 3 policy revisions
        assert!(hist.records[..3].iter().all(|r| !r.is_current));
        assert!(hist.records[3].is_current);
    }

    #[test]
    fn utc_rfc3339_formatting_and_iso_date_validation_without_chrono() {
        assert_eq!(format_utc_rfc3339_from_micros(0), None);
        assert_eq!(
            format_utc_rfc3339_from_micros(1_700_000_000_000_000).as_deref(),
            Some("2023-11-14T22:13:20+00:00")
        );
        // 2024-02-29T12:34:56.000789+00:00 (leap day check)
        let leap_days: u64 = 19_782; // 2024-02-29 days since 1970-01-01
        let leap_us = (leap_days * 86_400 + 12 * 3_600 + 34 * 60 + 56) * 1_000_000 + 789;
        assert_eq!(
            format_utc_rfc3339_from_micros(leap_us).as_deref(),
            Some("2024-02-29T12:34:56.000789+00:00")
        );

        assert!(validate_iso_date("2024-02-29", "d").is_ok());
        assert!(validate_iso_date("2023-02-29", "d").is_err());
        assert!(validate_iso_date("2024/02/28", "d").is_err());
        assert!(validate_iso_date("2024-2-08", "d").is_err());
    }
}
