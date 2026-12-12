//! Content-addressed PIT mining snapshot materialization (Depth-3 submodule, ADR-021).

use std::collections::BTreeSet;
use std::io::Cursor;
use std::path::PathBuf;

use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
use alfars_contracts::domain_ids::expr::FactorResearchScopeId;
use alfars_data::storage::sources::tushare::mining_snapshot::{
    MiningDataSnapshotId, MiningDataSnapshotRequest, MiningDateImage, MiningDateImageRole,
};
use alfars_data::storage::sources::tushare::universe::UniverseLake;
use alfars_lab::data::data_env::sync_dataset;
use alfars_lab::{AlfarsLab, FactorResearchProfile, LabError, derive_cn_daily_research_scope_id};

use crate::coordinator::DistributedResearchCoordinator;
use crate::error::{FORMAT_VERSION, distributed_error, hash_canonical, sha256_hex_bytes};
use crate::transfer::{ResearchTransferBlobDescriptor, ResearchTransferMediaType};
use crate::types::DistributedTaskLimits;

impl DistributedResearchCoordinator {
    pub fn create_mining_snapshot(
        &mut self,
        lab: &mut AlfarsLab,
        dataset: &str,
        profile: &FactorResearchProfile,
        limits: &DistributedTaskLimits,
    ) -> Result<(MiningDataSnapshotId, FactorResearchScopeId, Vec<u64>), LabError> {
        profile.validate()?;
        limits.validate()?;
        if lab.factor_research_profile().ok().as_ref() != Some(profile) {
            return Err(distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "snapshot profile does not match the bound authority profile",
            ));
        }
        let research = lab.research_ctx().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "create_mining_snapshot requires an adjudicated research cutoff",
            )
        })?;
        let visibility = alfars_core::time::VisibilityCtx::Research(research);
        let definitions = lab.load_universes()?;
        let definition = definitions.get(&profile.universe).ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "profile universe is not defined in this Lab",
            )
        })?;
        let cutoff = lab.epoch_cutoff().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "research cutoff is missing",
            )
        })?;
        let epoch_generation = u64::from(lab.epoch_generation());
        let data_env = lab.data_env_mut().ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                "distributed authority has no assembled Data environment",
            )
        })?;
        let dataset_handle = data_env
            .env
            .datasets
            .iter()
            .find_map(|(name, handle)| (name == dataset).then_some(*handle))
            .ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::NotFound,
                    format!("mining dataset {dataset:?} is not registered"),
                )
            })?;
        let root = alfars_data::configured_tushare_dataset_root(
            &data_env.env.dataset_sources,
            &data_env.env.tushare_roots,
            dataset,
        )
        .ok_or_else(|| {
            distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "mining dataset is not the registered Tushare source",
            )
        })?;
        let lake = UniverseLake::from_root(PathBuf::from(root));
        let selection = lake
            .resolve_selection(definition)
            .map_err(AlfarsLab::universe_err_map)?;
        let calendar = data_env.env.bound_calendar().map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                format!("mining calendar unavailable: {error}"),
            )
        })?;
        let dates = calendar
            .semantics()
            .trading_days_in(profile.window)
            .iter()
            .copied()
            .map(alfars_core::time::Date::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    format!("calendar trading date out of range: {e}"),
                )
            })?;
        let participation = lake
            .participation(
                selection.resolved_base(),
                selection.sorted_excludes(),
                &dates,
            )
            .map_err(AlfarsLab::universe_err_map)?;
        let mut symbols = BTreeSet::new();
        for (_, members) in &participation {
            symbols.extend(members.iter().cloned());
        }
        if symbols.is_empty() {
            return Err(distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "mining universe has no admitted instruments",
            ));
        }
        let mut instrument_bindings = symbols
            .iter()
            .map(|symbol| {
                (
                    alfars_data::storage::sources::stable_instrument_id(symbol).as_u64(),
                    symbol.clone(),
                )
            })
            .collect::<Vec<_>>();
        instrument_bindings.sort_unstable();
        if instrument_bindings
            .windows(2)
            .any(|pair| pair[0].0 == pair[1].0)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::Integrity,
                "mining universe contains a stable instrument-id collision",
            ));
        }
        for (instrument, symbol) in &instrument_bindings {
            match data_env.env.symbol_ids.get(instrument) {
                Some(existing) if existing != symbol => {
                    return Err(distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        "mining universe conflicts with the Data symbol authority",
                    ));
                }
                Some(_) => {}
                None => {
                    data_env.env.symbol_ids.insert(*instrument, symbol.clone());
                }
            }
        }
        data_env
            .pool
            .bind_panel_authority(
                data_env.env.bound_calendar.clone(),
                data_env.env.symbol_ids.clone(),
            )
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    format!("binding panel authority failed: {error}"),
                )
            })?;
        if data_env
            .env
            .archive
            .try_current_version(&dataset_handle)
            .is_none()
        {
            sync_dataset(
                data_env,
                dataset,
                Some(profile.window),
                alfars_data::SyncMode::Incremental,
            )
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("mining snapshot Data materialization failed: {error}"),
                )
            })?;
        }
        let instrument_ids = instrument_bindings
            .into_iter()
            .map(|(instrument, _)| instrument)
            .collect::<Vec<_>>();
        let universe_selection_fingerprint = hash_canonical(
            b"alfars.distributed-universe-selection\0",
            &(
                selection.resolved_base(),
                selection.sorted_excludes(),
                &participation,
                &instrument_ids,
            ),
        )?;
        let research_scope_id = derive_cn_daily_research_scope_id(&selection, &profile.market)?;
        let mut date_images = Vec::new();
        date_images
            .try_reserve_exact(profile.folds.len().saturating_mul(2).saturating_add(1))
            .map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "date-image roster reservation failed",
                )
            })?;
        for (ordinal, fold) in profile.folds.iter().enumerate() {
            let ordinal = u32::try_from(ordinal).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "fold ordinal exceeds u32",
                )
            })?;
            let fold_train_start =
                alfars_core::time::Date::try_from(fold.train.start).map_err(|e| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        format!("invalid profile train fold start: {e}"),
                    )
                })?;
            let fold_train_end =
                alfars_core::time::Date::try_from(fold.train.end).map_err(|e| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        format!("invalid profile train fold end: {e}"),
                    )
                })?;
            date_images.push(MiningDateImage {
                role: MiningDateImageRole::Train,
                fold_ordinal: Some(ordinal),
                range: alfars_core::time::DateRange::new(fold_train_start, fold_train_end)
                    .ok_or_else(|| {
                        distributed_error(
                            DistributedResearchErrorCode::InvalidRequest,
                            "invalid profile train fold",
                        )
                    })?,
            });
            let fold_val_start =
                alfars_core::time::Date::try_from(fold.validation.start).map_err(|e| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        format!("invalid profile validation fold start: {e}"),
                    )
                })?;
            let fold_val_end =
                alfars_core::time::Date::try_from(fold.validation.end).map_err(|e| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        format!("invalid profile validation fold end: {e}"),
                    )
                })?;
            date_images.push(MiningDateImage {
                role: MiningDateImageRole::Validation,
                fold_ordinal: Some(ordinal),
                range: alfars_core::time::DateRange::new(fold_val_start, fold_val_end).ok_or_else(
                    || {
                        distributed_error(
                            DistributedResearchErrorCode::InvalidRequest,
                            "invalid profile validation fold",
                        )
                    },
                )?,
            });
        }
        date_images.push(MiningDateImage {
            role: MiningDateImageRole::FinalHoldout,
            fold_ordinal: None,
            range: profile.final_holdout,
        });
        let manifest = data_env
            .env
            .mining_data_snapshot(
                &visibility,
                &MiningDataSnapshotRequest {
                    format_version: FORMAT_VERSION,
                    dataset: dataset_handle,
                    range: profile.window,
                    cutoff,
                    generation: epoch_generation,
                    market: profile.market.clone(),
                    frequency: alfars_core::time::Frequency::D1,
                    universe_selection_fingerprint,
                    instrument_ids: instrument_ids.clone(),
                    date_images,
                    max_manifest_members: limits.max_manifest_members,
                    max_manifest_bytes: limits.max_manifest_bytes,
                    max_snapshot_bytes: limits.max_snapshot_bytes,
                    max_task_allocation_bytes: limits.max_task_allocation_bytes,
                },
            )
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Integrity,
                    format!("mining snapshot construction failed: {error}"),
                )
            })?;
        let bytes = manifest.canonical_bytes().map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Integrity,
                format!("mining manifest encode failed: {error}"),
            )
        })?;
        let descriptor = ResearchTransferBlobDescriptor {
            format_version: FORMAT_VERSION,
            sha256: sha256_hex_bytes(&bytes)?,
            byte_len: u64::try_from(bytes.len()).map_err(|_| {
                distributed_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "mining manifest length exceeds u64",
                )
            })?,
            media_type: ResearchTransferMediaType::DataSnapshotManifest,
        };
        for member in &manifest.members {
            let mut reader = data_env
                .env
                .open_mining_data_member(
                    &visibility,
                    &manifest,
                    &member.relative_name,
                    limits.max_task_allocation_bytes,
                )
                .map_err(|error| {
                    distributed_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("snapshot member admission failed: {error}"),
                    )
                })?;
            self.transfer_store.admit(
                &ResearchTransferBlobDescriptor {
                    format_version: FORMAT_VERSION,
                    sha256: member.sha256.clone(),
                    byte_len: member.byte_len,
                    media_type: ResearchTransferMediaType::DataSnapshotMember,
                },
                &mut reader,
            )?;
        }
        self.transfer_store
            .admit(&descriptor, &mut Cursor::new(bytes))?;
        match self.snapshots.get(&manifest.id) {
            Some(existing)
                if existing == &manifest
                    && self.journal.snapshot_datasets.get(&manifest.id)
                        == Some(&dataset_handle) => {}
            Some(_) => {
                return Err(distributed_error(
                    DistributedResearchErrorCode::Conflict,
                    "snapshot id already identifies different manifest bytes",
                ));
            }
            None => {
                let mut next = self.journal.clone();
                next.snapshot_descriptors
                    .insert(manifest.id.clone(), descriptor);
                next.snapshot_datasets
                    .insert(manifest.id.clone(), dataset_handle);
                self.persist_journal(&next)?;
                self.journal = next;
                self.snapshots.insert(manifest.id.clone(), manifest.clone());
            }
        }
        Ok((manifest.id, research_scope_id, instrument_ids))
    }
}
