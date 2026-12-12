//! PIT listing-age evidence for Tushare universes. This context is not execution-state authority.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use alfars_core::time::{Date, Timestamp};

use crate::Sha256Hasher;

use super::pit_helpers::{
    FetchLock, compact_cutoff, file_allocation, inspect_file, observed_at_micros,
};
use super::universe::{UniverseError, UniverseLake, add_civil_years, ymd_to_date};
use super::{backup_listings, factor_state, hive};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListingSource {
    pub as_of: Timestamp,
    pub fingerprint: String,
    pub latest_observation_micros: u64,
}

pub(super) struct ListingContext {
    dates: BTreeMap<String, (i64, Option<i64>)>,
    supplementary: BTreeMap<String, i64>,
    source: ListingSource,
    retained_bytes: usize,
    cap: usize,
    // Public construction owns the lease. Internal construction borrows the
    // enclosing acquisition's lifetime, which already owns this same lock.
    lease: Option<FetchLock>,
}

impl std::fmt::Debug for ListingContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ListingContext")
            .field("source", &self.source)
            .field("retained_bytes", &self.retained_bytes)
            .field("owns_lease", &self.lease.is_some())
            .finish()
    }
}

pub(super) fn error(detail: impl std::fmt::Display) -> UniverseError {
    UniverseError::Coverage {
        detail: format!("listing-age context: {detail}"),
    }
}

pub(super) fn validate_excludes(excludes: &[String]) -> Result<(), UniverseError> {
    let mut age = None;
    for entry in excludes {
        let years = entry
            .strip_prefix("listed_lt:")
            .and_then(|s| s.strip_suffix('y'))
            .and_then(|s| s.parse::<i32>().ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                UniverseError::vocabulary(
                    "bounded research supports one valid listed_lt:Ny exclusion",
                )
            })?;
        if age.is_some_and(|prior| prior != years) {
            return Err(UniverseError::vocabulary(
                "different listing-age exclusions are ambiguous",
            ));
        }
        age = Some(years);
    }
    Ok(())
}

impl ListingContext {
    pub(super) fn membership_grant(&self) -> usize {
        self.cap - self.retained_bytes
    }

    pub(super) fn subnew(
        &self,
        candidates: &BTreeSet<String>,
        day: Date,
        years: i32,
    ) -> Result<BTreeSet<String>, UniverseError> {
        let mut young = BTreeSet::new();
        for code in candidates {
            let listed = self
                .dates
                .get(code)
                .map(|d| d.0)
                .or_else(|| self.supplementary.get(code).copied())
                .ok_or_else(|| {
                    error(format!(
                        "stock_basic and bak_basic lack listing date for {code}"
                    ))
                })?;
            let anniversary = ymd_to_date(listed)
                .and_then(|d| add_civil_years(d, years))
                .ok_or_else(|| error(format!("invalid listing anniversary for {code}")))?;
            if day < anniversary {
                young.insert(code.clone());
            }
        }
        Ok(young)
    }

    fn load(
        root: &Path,
        as_of: Timestamp,
        cap: usize,
        lease: Option<FetchLock>,
        planned: bool,
    ) -> Result<Self, UniverseError> {
        if cap < 8 * 1024 * 1024 {
            return Err(error("listing workspace needs at least 8 MiB"));
        }
        let cutoff = compact_cutoff(as_of.micros()).map_err(error)?;
        let mut hash = Sha256Hasher::new();
        hash.update(b"alfars.universe-listing.v1\0");
        hash.update(as_of.micros().to_le_bytes());
        let logical = hive::full_logical_path("stock_basic").map_err(error)?;
        let (observed, path) =
            hive::pit_file_as_of(&root.join("pit"), "stock_basic", &logical, &cutoff)
                .map_err(error)?
                .ok_or_else(|| error("stock_basic not observed by cutoff"))?;
        let primary_bound = inspect_file(
            &path,
            "stock_basic listing",
            &mut hash,
            (if planned { cap } else { cap / 2 }) as u64,
        )
        .map_err(error)?;
        let trade_cal_path = hive::full_product(&root.join("hive"), "trade_cal").map_err(error)?;
        let calendar_bytes = inspect_file(
            &trade_cal_path,
            "trade_cal",
            &mut hash,
            (if planned { cap } else { cap / 2 }) as u64,
        )
        .map_err(error)? as usize;
        let (dates, primary_identity) = factor_state::daily_listing_dates(
            root,
            &cutoff,
            if planned {
                primary_bound
            } else {
                (cap / 4) as u64
            },
            false,
        )
        .map_err(error)?;
        let primary_map = dates
            .len()
            .checked_mul(512)
            .ok_or_else(|| error("listing allocation overflow"))?;
        let primary_bytes = (if planned {
            primary_bound as usize
        } else {
            primary_map
        })
        .checked_add(calendar_bytes + 65536)
        .ok_or_else(|| error("listing allocation overflow"))?;
        let remaining = cap
            .checked_sub(primary_bytes)
            .ok_or_else(|| error("listing map exceeds grant"))?;
        let (supplementary, backup_identity, _, backup_observed) =
            backup_listings::scan_listing_dates(root, &cutoff, remaining, |s| {
                !dates.contains_key(s)
            })
            .map_err(error)?;
        let latest = observed_at_micros(&observed)
            .map_err(error)?
            .max(backup_observed);
        if latest > as_of.micros() {
            return Err(error("listing observation exceeds research cutoff"));
        }
        hash.update(
            serde_json::to_vec(&(primary_identity, backup_identity, latest)).map_err(error)?,
        );
        let retained_bytes = supplementary
            .len()
            .checked_mul(512)
            .and_then(|n| n.checked_add(primary_bytes))
            .ok_or_else(|| error("listing allocation overflow"))?;
        if retained_bytes >= cap {
            return Err(error("listing owners exceed allocation grant"));
        }
        Ok(Self {
            dates,
            supplementary,
            source: ListingSource {
                as_of,
                fingerprint: hash.finalize_hex(),
                latest_observation_micros: latest,
            },
            retained_bytes,
            cap,
            lease,
        })
    }
}

impl UniverseLake {
    // The source-wide listing owner is independent of the selected market
    // axis. Footer bounds cover all primary rows and every selected backup.
    pub fn listing_workspace(
        &self,
        as_of: Timestamp,
        cap: usize,
    ) -> Result<(u64, u64), UniverseError> {
        let cutoff = compact_cutoff(as_of.micros()).map_err(error)?;
        let logical = hive::full_logical_path("stock_basic").map_err(error)?;
        let (_, path) =
            hive::pit_file_as_of(&self.root.join("pit"), "stock_basic", &logical, &cutoff)
                .map_err(error)?
                .ok_or_else(|| error("stock_basic not observed by cutoff"))?;
        let (_, primary) =
            file_allocation(&path, "stock_basic listing", cap as u64).map_err(error)?;
        let trade_cal_path =
            hive::full_product(&self.root.join("hive"), "trade_cal").map_err(error)?;
        let (_, calendar) =
            file_allocation(&trade_cal_path, "trade_cal", cap as u64).map_err(error)?;
        let (backup_retained, backup_peak) =
            backup_listings::listing_workspace(&self.root, &cutoff, None, cap).map_err(error)?;
        let base = primary
            .checked_add(calendar)
            .and_then(|v| v.checked_add(65536))
            .ok_or_else(|| error("listing workspace overflow"))?;
        let retained = base
            .checked_add(backup_retained)
            .ok_or_else(|| error("listing retained overflow"))?;
        let peak = base
            .checked_add(backup_peak)
            .zip(primary.checked_mul(2))
            .map(|(backup, pair)| backup.max(pair).max(calendar))
            .ok_or_else(|| error("listing peak overflow"))?;
        Ok((retained, peak.max(8 * 1024 * 1024)))
    }

    pub fn with_listing_cutoff_planned(
        self,
        as_of: Timestamp,
        cap: usize,
        _lease: &FetchLock,
    ) -> Result<Self, UniverseError> {
        let (_, peak) = self.listing_workspace(as_of, cap)?;
        if peak > cap as u64 {
            return Err(error(format!(
                "listing construction needs {peak}; grant {cap}"
            )));
        }
        self.bind_listing_mode(as_of, cap, None, true)
    }

    pub fn age_eligible_members(
        &self,
        symbols: &BTreeSet<String>,
        day: Date,
        excludes: &[String],
    ) -> Result<BTreeSet<String>, UniverseError> {
        validate_excludes(excludes)?;
        let mut eligible = symbols.clone();
        for exclusion in excludes {
            let years = exclusion
                .strip_prefix("listed_lt:")
                .and_then(|s| s.strip_suffix('y'))
                .and_then(|s| s.parse::<i32>().ok())
                .ok_or_else(|| error("invalid age exclusion"))?;
            let context = self
                .listing_context
                .as_ref()
                .ok_or_else(|| error("missing listing context"))?;
            for young in context.subnew(symbols, day, years)? {
                eligible.remove(&young);
            }
        }
        Ok(eligible)
    }

    pub fn with_listing_cutoff(
        self,
        as_of: Timestamp,
        max_allocation_bytes: usize,
    ) -> Result<Self, UniverseError> {
        let lease = FetchLock::acquire(&self.root).map_err(error)?;
        self.bind_listing(as_of, max_allocation_bytes, Some(lease))
    }

    pub fn with_listing_cutoff_under_lease(
        self,
        as_of: Timestamp,
        cap: usize,
        _lease: &FetchLock,
    ) -> Result<Self, UniverseError> {
        self.bind_listing(as_of, cap, None)
    }

    fn bind_listing(
        self,
        as_of: Timestamp,
        cap: usize,
        lease: Option<FetchLock>,
    ) -> Result<Self, UniverseError> {
        self.bind_listing_mode(as_of, cap, lease, false)
    }

    fn bind_listing_mode(
        self,
        as_of: Timestamp,
        cap: usize,
        lease: Option<FetchLock>,
        planned: bool,
    ) -> Result<Self, UniverseError> {
        if self.listing_context.is_some() {
            return Err(error("listing context is already bound"));
        }
        self.require_code_history_cutoff()?;
        if self.security_code_history.is_some() && self.security_code_history_as_of != Some(as_of) {
            return Err(error("listing and code-history cutoffs differ"));
        }
        // A live lake may have cached observations before the source lease.
        // Start fresh so its calendar/metadata agree with the leased evidence.
        let mut bound = Self::from_root(self.root);
        bound.security_code_history = self.security_code_history;
        bound.security_code_history_as_of = self.security_code_history_as_of;
        let context = ListingContext::load(&bound.root, as_of, cap, lease, planned)?;
        if let Some(owner) = &bound.security_code_history {
            owner
                .validate_primary_listing_dates(&context.dates)
                .map_err(error)?;
        }
        bound.listing_context = Some(std::sync::Arc::new(context));
        Ok(bound)
    }

    pub fn listing_source(&self) -> Option<&ListingSource> {
        self.listing_context.as_ref().map(|c| &c.source)
    }

    pub fn listing_retained_bytes(&self) -> usize {
        self.listing_context
            .as_ref()
            .map_or(0, |c| c.retained_bytes)
    }
}
