//! CR-163 listing-age evidence. This context is not execution-state authority.
use super::*;
use crate::legacy::execution::account_market;
use crate::legacy::research::lake_lock::FetchLock;
use crate::legacy::research::{backup_listings, factor_coverage, factor_state};
use crate::storage::sources::tushare::hive;
use alfars_core::time::Timestamp;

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
        let cutoff = account_market::compact_cutoff(as_of.micros()).map_err(error)?;
        let mut hash = Sha256::new();
        hash.update(b"alfars.universe-listing.v1\0");
        hash.update(as_of.micros().to_le_bytes());
        let logical = hive::full_logical_path("stock_basic").map_err(error)?;
        let (observed, path) =
            hive::pit_file_as_of(&root.join("pit"), "stock_basic", &logical, &cutoff)
                .map_err(error)?
                .ok_or_else(|| error("stock_basic not observed by cutoff"))?;
        let primary_bound = factor_coverage::inspect_file(
            &path,
            "stock_basic listing",
            &mut hash,
            (if planned { cap } else { cap / 2 }) as u64,
        )
        .map_err(error)?;
        let calendar_bytes = factor_coverage::inspect_file(
            &hive::full_product(&root.join("hive"), "trade_cal"),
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
        let latest = account_market::observed_at_micros(&observed)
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
                fingerprint: format!("{:x}", hash.finalize()),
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
        let cutoff = account_market::compact_cutoff(as_of.micros()).map_err(error)?;
        let logical = hive::full_logical_path("stock_basic").map_err(error)?;
        let (_, path) =
            hive::pit_file_as_of(&self.root.join("pit"), "stock_basic", &logical, &cutoff)
                .map_err(error)?
                .ok_or_else(|| error("stock_basic not observed by cutoff"))?;
        let (_, primary) =
            factor_coverage::file_allocation(&path, "stock_basic listing", cap as u64)
                .map_err(error)?;
        let (_, calendar) = factor_coverage::file_allocation(
            &hive::full_product(&self.root.join("hive"), "trade_cal"),
            "trade_cal",
            cap as u64,
        )
        .map_err(error)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn now() -> Timestamp {
        Timestamp::from_micros(chrono::Utc::now().timestamp_micros().try_into().unwrap())
    }

    #[test]
    fn universe_listing_context_real() {
        let _guard = crate::legacy::research::factor_coverage::tests::REAL_LAKE
            .lock()
            .unwrap();
        let root = crate::testkit::require_tushare_root("universe_listing_context_real");
        let cap = 512 * 1024 * 1024;
        let at = now();
        assert!(
            UniverseLake::from_root(root.clone())
                .with_listing_cutoff(at, 1)
                .is_err()
        );
        let old = Timestamp::from_micros(1_420_070_400_000_000);
        assert!(
            UniverseLake::from_root(root.clone())
                .with_listing_cutoff(old, cap)
                .is_err()
        );
        let live = UniverseLake::from_root(root.clone());
        assert!(
            live.is_trading_day(Date::from_civil(2012, 8, 27).unwrap())
                .unwrap()
        );
        assert!(live.trade_cal_cache.read().unwrap().is_some());
        let lake = live.with_listing_cutoff(at, cap).unwrap();
        // Internal lower-bound anchor: a context must discard pre-lease caches.
        assert!(lake.trade_cal_cache.read().unwrap().is_none());
        let context = lake.listing_context.as_ref().unwrap();
        assert!(context.source.latest_observation_micros <= at.micros());
        for (code, listed) in [
            ("000022.SZ", 19930505),
            ("000043.SZ", 19940928),
            ("300114.SZ", 20100827),
        ] {
            assert_eq!(
                context
                    .dates
                    .get(code)
                    .map(|d| d.0)
                    .or_else(|| context.supplementary.get(code).copied()),
                Some(listed)
            );
        }
        assert!(
            context
                .supplementary
                .keys()
                .all(|s| !context.dates.contains_key(s))
        );
        let excludes = vec!["listed_lt:2y".to_owned()];
        let before = Date::from_civil(2012, 8, 24).unwrap();
        let on = Date::from_civil(2012, 8, 27).unwrap();
        let after = Date::from_civil(2012, 8, 28).unwrap();
        let id = "300114.SZ".to_owned();
        assert!(
            !lake
                .members("free_cap_top(4000)", &excludes, before)
                .unwrap()
                .contains(&id)
        );
        for day in [on, after] {
            let members = lake.members("free_cap_top(4000)", &excludes, day).unwrap();
            assert!(members.contains(&id));
            assert!(members.len() < 4000);
            assert!(members.windows(2).all(|p| p[0] < p[1]));
        }
        // Lower-bound route: binding age evidence does not alter unfiltered ranks.
        let live = UniverseLake::from_root(root.clone());
        assert_eq!(
            lake.members("free_cap_top(4000)", &[], on).unwrap(),
            live.members("free_cap_top(4000)", &[], on).unwrap()
        );
        for bad in [
            vec!["listed_lt:2147483648y".into()],
            vec!["listed_lt:1y".into(), "listed_lt:2y".into()],
        ] {
            assert!(lake.members("free_cap_top(4000)", &bad, on).is_err());
        }
        assert!(FetchLock::acquire(&root).is_err());
        let source = lake.listing_source().unwrap().clone();
        let clone = lake.clone();
        drop(lake);
        assert!(FetchLock::acquire(&root).is_err());
        drop(clone);
        let reopened = UniverseLake::from_root(root)
            .with_listing_cutoff(at, cap)
            .unwrap();
        assert_eq!(reopened.listing_source(), Some(&source));
    }

    #[test]
    #[ignore = "exports the complete genuine 2010–2025 membership to durable artifacts"]
    fn ranked_listing_history_export_real() {
        use std::io::Write;
        let _guard = crate::legacy::research::factor_coverage::tests::REAL_LAKE
            .lock()
            .unwrap();
        let (env, _, root) = crate::legacy::research::factor_coverage::tests::configured_fixture();
        let lake = UniverseLake::from_root(root)
            .with_listing_cutoff(now(), 512 * 1024 * 1024)
            .unwrap();
        let output = Path::new(".artifacts/research/full-period/top4000-listed-2y");
        std::fs::create_dir_all(output).unwrap();
        let final_path = output.join("membership.jsonl");
        assert!(!final_path.exists(), "preserve the prior completed export");
        let partial = output.join("membership.incomplete.jsonl");
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&partial).unwrap());
        let bound_calendar = env.bound_calendar().unwrap();
        let calendar = bound_calendar
            .semantics()
            .trading_days_in(
                alfars_core::time::DateRange::new(
                    Date::from_civil(2009, 12, 1).unwrap(),
                    Date::from_civil(2025, 12, 31).unwrap(),
                )
                .unwrap(),
            )
            .into_iter()
            .map(|d| d.date())
            .collect::<Vec<_>>();
        assert!(calendar.windows(2).all(|w| w[0] < w[1]));
        let start = calendar
            .iter()
            .position(|d| *d >= Date::from_civil(2010, 1, 1).unwrap())
            .unwrap();
        assert!(start > 0);
        let excludes = vec!["listed_lt:2y".to_owned()];
        let mut union = BTreeSet::new();
        let mut years = BTreeMap::<i32, (usize, usize, usize, usize)>::new();
        let mut digest = Sha256::new();
        let mut total = 0;
        for i in start..calendar.len() {
            let decision = calendar[i].as_naive().to_string();
            let ranking = calendar[i - 1].as_naive().to_string();
            let members = match lake.members("free_cap_top(4000)", &excludes, calendar[i - 1]) {
                Ok(members) => members,
                Err(error) => {
                    writer.flush().unwrap();
                    std::fs::write(output.join("progress.json"), serde_json::to_vec_pretty(&serde_json::json!({
                        "status":"failed", "completed":i-start, "decision_date":decision, "ranking_date":ranking,
                        "error":error.to_string()
                    })).unwrap()).unwrap();
                    panic!("{error}");
                }
            };
            assert!(members.len() <= 4000 && members.windows(2).all(|w| w[0] < w[1]));
            let year = calendar[i].as_naive().year();
            let summary = years.entry(year).or_insert((0, usize::MAX, 0, 0));
            summary.0 += 1;
            summary.1 = summary.1.min(members.len());
            summary.2 = summary.2.max(members.len());
            summary.3 += members.len();
            total += members.len();
            union.extend(members.iter().cloned());
            let row = serde_json::to_vec(&serde_json::json!({"decision_date":decision, "ranking_date":ranking, "symbols":members})).unwrap();
            writer.write_all(&row).unwrap();
            writer.write_all(b"\n").unwrap();
            digest.update(&row);
            digest.update(b"\n");
            if (i - start + 1) % 250 == 0 || i + 1 == calendar.len() {
                let progress = serde_json::json!({"status":"running", "completed":i-start+1, "total":calendar.len()-start, "last_decision_date":decision});
                std::fs::write(
                    output.join("progress.json"),
                    serde_json::to_vec_pretty(&progress).unwrap(),
                )
                .unwrap();
                println!("{progress}");
            }
        }
        writer.flush().unwrap();
        writer.get_ref().sync_all().unwrap();
        drop(writer);
        let summary = serde_json::json!({"status":"complete", "base":"free_cap_top(4000)", "exclude":excludes,
            "source":"Data UniverseLake", "calendar_fingerprint":bound_calendar.lineage().content_fingerprint(), "listing_source":lake.listing_source(), "sessions":calendar.len()-start,
            "first_decision_date":calendar[start].as_naive().to_string(), "last_decision_date":calendar.last().unwrap().as_naive().to_string(),
            "member_rows":total, "historical_union":union, "membership_fingerprint":format!("{:x}",digest.finalize()),
            "years":years.iter().map(|(year,(sessions,min,max,rows))| serde_json::json!({"year":year,"sessions":sessions,"minimum":min,"maximum":max,"member_rows":rows,"mean":*rows as f64 / *sessions as f64})).collect::<Vec<_>>(),
            "qualification":"Shared daily eligibility export for raw and optimized LightGBM, equal-weighted factors and IC-weighted factors; not strategy performance or an importable numerical authority."});
        std::fs::rename(&partial, &final_path).unwrap();
        std::fs::write(
            output.join("summary.json"),
            serde_json::to_vec_pretty(&summary).unwrap(),
        )
        .unwrap();
        std::fs::write(output.join("progress.json"),serde_json::to_vec_pretty(&serde_json::json!({"status":"complete","completed":calendar.len()-start,"total":calendar.len()-start})).unwrap()).unwrap();
        println!(
            "sessions={}, historical_union={}, member_rows={total}",
            calendar.len() - start,
            union.len()
        );
    }
}
