//! `UniverseLake` selection, benchmark-weight/universe queries, and PIT Shenwan industry panels (L1).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use alfars_core::time::{Date, TradingDate};
use arrow::util::display::array_value_to_string;

use super::types::{
    ResolvedUniverseSelection, ShenwanIndustryPanel, ShenwanLevel, UniverseDefinition,
    UniverseError, UniverseLake, cell_date_ymd, cell_f64, cell_str, date_to_ymd, exclude_is_valid,
    industry_code, listing_error, membership_active_on, prev_close_lt_threshold, shanghai_date,
    visibility_cutoff, ymd_to_date,
};
use crate::{InstrumentId, Sha256Hasher};

impl UniverseLake {
    /// Resolve a persisted named-universe definition into the only carrier
    /// accepted by stable factor-release identity construction.
    pub fn resolve_selection(
        &self,
        definition: &UniverseDefinition,
    ) -> Result<ResolvedUniverseSelection, UniverseError> {
        let resolved_base = self.resolve_base(&definition.base_alias)?;
        if resolved_base != definition.base {
            return Err(UniverseError::vocabulary(format!(
                "universe definition base mismatch: declared {:?} resolves to {:?}, stored {:?}",
                definition.base_alias, resolved_base, definition.base
            )));
        }
        let mut sorted_excludes = definition.excludes.clone();
        for exclusion in &sorted_excludes {
            if !exclude_is_valid(exclusion) {
                return Err(UniverseError::vocabulary(format!(
                    "unknown universe exclusion {exclusion:?}"
                )));
            }
        }
        let _ = prev_close_lt_threshold(&sorted_excludes)?;
        sorted_excludes.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        sorted_excludes.dedup();
        Ok(ResolvedUniverseSelection {
            resolved_base,
            sorted_excludes,
        })
    }

    pub fn from_root(root: PathBuf) -> Self {
        Self {
            root,
            code_change_catalog: None,
            security_code_history: None,
            security_code_history_as_of: None,
            listing_context: None,
            projection_pit_cache: None,
            stock_basic_cache: std::sync::Arc::new(std::sync::RwLock::new(None)),
            delist_cache: std::sync::Arc::new(std::sync::RwLock::new(None)),
            trade_cal_cache: std::sync::Arc::new(std::sync::RwLock::new(None)),
            index_members_cache: std::sync::Arc::new(std::sync::RwLock::new(BTreeMap::new())),
            namechange_cache: std::sync::Arc::new(std::sync::RwLock::new(
                std::collections::HashMap::new(),
            )),
        }
    }

    pub fn with_code_change_catalog(
        mut self,
        catalog: Option<std::sync::Arc<crate::CodeChangeCatalog>>,
    ) -> Self {
        self.code_change_catalog = catalog;
        self
    }

    pub fn with_security_code_history(
        mut self,
        context: Option<std::sync::Arc<super::super::security_code_history::SecurityCodeHistory>>,
        inclusive_as_of: Option<alfars_core::time::Timestamp>,
    ) -> Result<Self, UniverseError> {
        if let (Some(owner), Some(as_of)) = (&context, inclusive_as_of) {
            owner.at_cutoff(as_of).map_err(listing_error)?;
            owner.validate_sources().map_err(listing_error)?;
        }
        self.security_code_history = context;
        self.security_code_history_as_of = inclusive_as_of;
        Ok(self)
    }

    pub(in super::super) fn require_code_history_cutoff(&self) -> Result<(), UniverseError> {
        if self.security_code_history.is_some() && self.security_code_history_as_of.is_none() {
            return Err(listing_error(
                "code-history numerical read requires an explicit inclusive cutoff",
            ));
        }
        Ok(())
    }

    pub fn code_history_snapshot(
        &self,
    ) -> Result<
        Option<super::super::security_code_history::SecurityCodeHistorySnapshot>,
        UniverseError,
    > {
        self.require_code_history_cutoff()?;
        self.security_code_history
            .as_ref()
            .map(|owner| {
                owner
                    .at_cutoff(
                        self.security_code_history_as_of
                            .ok_or_else(|| listing_error("checked context cutoff absent"))?,
                    )
                    .map_err(listing_error)
            })
            .transpose()
    }

    pub(super) fn code_history_visibility(
        &self,
        ctx: &alfars_core::time::VisibilityCtx,
    ) -> Result<(), UniverseError> {
        self.require_code_history_cutoff()?;
        if self.security_code_history.is_some() {
            let as_of = super::super::security_code_history::inclusive_research_cutoff(ctx)
                .map_err(listing_error)?;
            if self.security_code_history_as_of != Some(as_of) {
                return Err(listing_error("code-history and visibility cutoffs differ"));
            }
        }
        Ok(())
    }

    pub(super) fn canonical_code<'a>(&'a self, symbol: &'a str) -> &'a str {
        if let Some(owner) = &self.security_code_history {
            return owner.canonical_symbol(symbol);
        }
        self.code_change_catalog
            .as_ref()
            .map_or(symbol, |catalog| catalog.canonical_symbol(symbol))
    }

    pub(super) fn selected_numeric_code(&self, symbol: &str) -> bool {
        self.security_code_history
            .as_ref()
            .is_none_or(|owner| owner.numeric_symbol_is_selected(symbol))
            && self
                .code_change_catalog
                .as_ref()
                .is_none_or(|catalog| !catalog.is_previous_symbol(symbol))
    }

    /// Resolve the lake root through the Tushare config chain
    /// (explicit path > `~/.alfars/config.toml` > `<cwd>/.data/tushare`).
    pub fn from_config_root() -> Result<Self, UniverseError> {
        let save_dir =
            crate::storage::sources::tushare::pit_helpers::default_save_dir().map_err(|e| {
                UniverseError::Coverage {
                    detail: format!("tushare config load failed: {e:#}"),
                }
            })?;
        Ok(Self::from_root(save_dir))
    }

    /// Resolve the benchmark axis, SW2021-L2 membership and benchmark weights
    /// from the immutable PIT store, then let Pool construct the explicit
    /// snapshot.  No caller-supplied axis or current-file fallback enters the
    /// returned owner.
    pub fn benchmark_universe(
        &self,
        pool: &crate::Pool,
        ctx: &alfars_core::time::VisibilityCtx,
        selection: &ResolvedUniverseSelection,
        at: alfars_core::time::Timestamp,
    ) -> Result<super::super::pit_neutral_snapshots::types::BenchmarkUniverseSnapshot, UniverseError>
    {
        self.benchmark_universe_with_industry(pool, ctx, selection, at, false, false)
    }

    /// Reconstructed dated industry history. The legacy era is explicitly
    /// industry-index membership; SW2021 retains its original owner identity.
    pub fn historical_benchmark_universe(
        &self,
        pool: &crate::Pool,
        ctx: &alfars_core::time::VisibilityCtx,
        selection: &ResolvedUniverseSelection,
        at: alfars_core::time::Timestamp,
    ) -> Result<super::super::pit_neutral_snapshots::types::BenchmarkUniverseSnapshot, UniverseError>
    {
        let day = date_to_ymd(shanghai_date(at)?);
        self.benchmark_universe_with_industry(
            pool,
            ctx,
            selection,
            at,
            day < 20210730,
            (20100101..=20251231).contains(&day),
        )
    }

    fn benchmark_universe_with_industry(
        &self,
        pool: &crate::Pool,
        ctx: &alfars_core::time::VisibilityCtx,
        selection: &ResolvedUniverseSelection,
        at: alfars_core::time::Timestamp,
        legacy_sw2014: bool,
        official_gaps: bool,
    ) -> Result<super::super::pit_neutral_snapshots::types::BenchmarkUniverseSnapshot, UniverseError>
    {
        if !selection.sorted_excludes().is_empty() {
            return Err(UniverseError::Coverage {
                detail: "benchmark-relative optimization requires an exclusion-free published index universe"
                    .into(),
            });
        }
        ctx.check_query_point(at)
            .map_err(|error| UniverseError::Coverage {
                detail: format!("benchmark query point violates visibility: {error}"),
            })?;
        let day = shanghai_date(at)?;
        if !self.is_trading_day(day)? {
            return Err(UniverseError::NotTradingDay {
                day: date_to_ymd(day).to_string(),
            });
        }
        let (benchmark, source_code_by_asset) =
            self.benchmark_weights_at(ctx, at, selection.resolved_base())?;
        let asset_keys = benchmark.asset_keys().to_vec();
        let industries = self.industry_membership_with_policy(
            ctx,
            at,
            &source_code_by_asset,
            legacy_sw2014,
            official_gaps,
            false,
        )?;
        let members = asset_keys.iter().copied().map(InstrumentId::new).collect();
        let contract = crate::PoolContract {
            base: crate::PoolBase::Explicit(members),
            include_delisted: false,
            permission_floor: crate::Permission::Full,
            mask_fingerprint: Some(industries.fingerprint().to_string()),
        };
        let pool_snapshot =
            pool.snapshot(ctx, at, &contract)
                .map_err(|error| UniverseError::Coverage {
                    detail: format!("explicit benchmark PoolSnapshot failed: {error}"),
                })?;
        let mut selection_hash = Sha256Hasher::new();
        selection_hash.update(b"alfars.opt-resolved-universe-selection\0");
        selection_hash.update((selection.resolved_base().len() as u64).to_be_bytes());
        selection_hash.update(selection.resolved_base().as_bytes());
        for exclusion in selection.sorted_excludes() {
            selection_hash.update((exclusion.len() as u64).to_be_bytes());
            selection_hash.update(exclusion.as_bytes());
        }
        let selection_fingerprint = selection_hash.finalize_hex();
        let root = std::fs::canonicalize(&self.root).unwrap_or_else(|_| self.root.clone());
        let mut root_hash = Sha256Hasher::new();
        root_hash.update(b"alfars.opt-data-root\0");
        root_hash.update(root.to_string_lossy().as_bytes());
        let root_fingerprint = root_hash.finalize_hex();
        super::super::pit_neutral_snapshots::types::BenchmarkUniverseSnapshot::from_owner_parts(
            pool_snapshot,
            industries,
            benchmark,
            selection_fingerprint,
            root_fingerprint,
        )
    }

    pub fn enable_projection_cache(&mut self) {
        self.projection_pit_cache =
            Some(std::sync::Arc::new(std::sync::RwLock::new(BTreeMap::new())));
    }

    fn projection_pit(
        &self,
        table: &str,
        unit: Option<&str>,
        cutoff: &str,
        root: &Path,
    ) -> anyhow::Result<Option<crate::storage::sources::tushare::hive::PitSnapshot>> {
        let key = (table.to_owned(), unit.map(str::to_owned), cutoff.to_owned());
        if let Some(cache) = &self.projection_pit_cache {
            let guard = cache
                .read()
                .map_err(|_| anyhow::anyhow!("projection_pit_cache lock poisoned"))?;
            if let Some(snapshot) = guard.get(&key) {
                return Ok(Some(snapshot.clone()));
            }
        }
        let query = if let Some(unit) = unit {
            crate::storage::sources::tushare::pit_helpers::PitQuery::checkpoint(
                table, unit, cutoff,
            )?
        } else {
            crate::storage::sources::tushare::pit_helpers::PitQuery::full(table, cutoff)?
        };
        let result = query.run(root)?;
        if let (Some(cache), Some(snapshot)) = (&self.projection_pit_cache, &result) {
            cache
                .write()
                .map_err(|_| anyhow::anyhow!("projection_pit_cache lock poisoned"))?
                .insert(key, snapshot.clone());
        }
        Ok(result)
    }

    pub fn benchmark_weights_at(
        &self,
        ctx: &alfars_core::time::VisibilityCtx,
        at: alfars_core::time::Timestamp,
        base: &str,
    ) -> Result<
        (
            super::super::pit_neutral_snapshots::types::BenchmarkWeightSnapshot,
            BTreeMap<u64, String>,
        ),
        UniverseError,
    > {
        self.code_history_visibility(ctx)?;
        ctx.check_query_point(at)
            .map_err(|e| UniverseError::Coverage {
                detail: e.to_string(),
            })?;
        let day = shanghai_date(at)?;
        let target_ymd = date_to_ymd(day);
        let cutoff = visibility_cutoff(ctx)?;
        let cfg = self.root.clone();

        let weight_snapshot = self
            .projection_pit("index_weight", Some(base), &cutoff, &cfg)
            .map_err(|error| UniverseError::Coverage {
                detail: format!("benchmark PIT read failed: {error:#}"),
            })?
            .ok_or_else(|| UniverseError::IngredientMissing {
                what: format!("index_weight/{} PIT", base),
                path: self.root.join("pit/index_weight"),
            })?;
        if weight_snapshot.is_deleted {
            return Err(UniverseError::Coverage {
                detail: "benchmark PIT checkpoint is tombstoned at the cutoff".into(),
            });
        }
        let weight_source =
            super::super::pit_neutral_snapshots::types::PitSourceIdentity::from_snapshot(
                format!("index_weight/checkpoint/{}.parquet", base),
                &weight_snapshot,
            )?;
        let mut selected_date = None;
        for row in 0..weight_snapshot.batch.num_rows() {
            let Some(value) = cell_date_ymd(&weight_snapshot.batch, "trade_date", row)? else {
                return Err(UniverseError::Coverage {
                    detail: format!("index_weight row {row} has invalid trade_date"),
                });
            };
            if value <= target_ymd {
                selected_date =
                    Some(selected_date.map_or(value, |current: i64| current.max(value)));
            }
        }
        let selected_date = selected_date.ok_or_else(|| UniverseError::Coverage {
            detail: format!("index_weight/{} has no row at or before {target_ymd}", base),
        })?;
        let mut weights_by_asset = BTreeMap::new();
        let mut source_code_by_asset = BTreeMap::new();
        for row in 0..weight_snapshot.batch.num_rows() {
            if cell_date_ymd(&weight_snapshot.batch, "trade_date", row)? != Some(selected_date) {
                continue;
            }
            let code = cell_str(&weight_snapshot.batch, "con_code", row).ok_or_else(|| {
                UniverseError::Coverage {
                    detail: format!("index_weight row {row} has no con_code"),
                }
            })?;
            let weight = cell_f64(&weight_snapshot.batch, "weight", row).ok_or_else(|| {
                UniverseError::Coverage {
                    detail: format!("index_weight row {row} has no numeric weight"),
                }
            })?;
            let code = self.canonical_code(&code).to_owned();
            let asset = crate::storage::sources::stable_instrument_id(&code).as_u64();
            if weights_by_asset.insert(asset, weight).is_some()
                || source_code_by_asset.insert(asset, code).is_some()
            {
                return Err(UniverseError::Coverage {
                    detail: "duplicate constituent or instrument-id collision in benchmark".into(),
                });
            }
        }
        let asset_keys: Vec<u64> = weights_by_asset.keys().copied().collect();
        let raw_weights: Vec<f64> = weights_by_asset.values().copied().collect();
        let selected_source_date =
            ymd_to_date(selected_date).ok_or_else(|| UniverseError::Coverage {
                detail: format!("selected benchmark date {selected_date} is invalid"),
            })?;
        let trade_date = TradingDate::from_days(selected_source_date.days() as u64);
        let benchmark =
            super::super::pit_neutral_snapshots::types::BenchmarkWeightSnapshot::from_owner_rows(
                base.to_string(),
                cutoff.clone(),
                asset_keys.clone(),
                raw_weights,
                trade_date,
                weight_source,
                self.code_history_snapshot()?,
            )?;

        Ok((benchmark, source_code_by_asset))
    }

    pub fn historical_industries(
        &self,
        ctx: &alfars_core::time::VisibilityCtx,
        at: alfars_core::time::Timestamp,
        source_code_by_asset: &BTreeMap<u64, String>,
    ) -> Result<super::super::pit_neutral_snapshots::types::IndustryMembershipSnapshot, UniverseError>
    {
        let day = date_to_ymd(shanghai_date(at)?);
        self.industry_membership_with_policy(
            ctx,
            at,
            source_code_by_asset,
            day < 20210730,
            (20100101..=20251231).contains(&day),
            true,
        )
    }

    fn industry_membership_with_policy(
        &self,
        ctx: &alfars_core::time::VisibilityCtx,
        at: alfars_core::time::Timestamp,
        source_code_by_asset: &BTreeMap<u64, String>,
        legacy_sw2014: bool,
        official_gaps: bool,
        allow_missing: bool,
    ) -> Result<super::super::pit_neutral_snapshots::types::IndustryMembershipSnapshot, UniverseError>
    {
        self.code_history_visibility(ctx)?;
        ctx.check_query_point(at)
            .map_err(|e| UniverseError::Coverage {
                detail: e.to_string(),
            })?;
        let day = shanghai_date(at)?;
        let target_ymd = date_to_ymd(day);
        let cutoff = visibility_cutoff(ctx)?;
        let cfg = super::super::pit_helpers::pit_config(self.root.to_str().ok_or_else(|| {
            UniverseError::Coverage {
                detail: "non-UTF8 Data root".into(),
            }
        })?);
        let (taxonomy, member_table, source, revision) = if legacy_sw2014 {
            (
                "index_classify_sw2014",
                "index_member",
                "SW2014",
                crate::storage::sources::tushare::legacy_industry::REVISION,
            )
        } else {
            ("index_classify", "index_member_all", "SW2021", "SW2021")
        };
        let classify = self
            .projection_pit(taxonomy, None, &cutoff, &cfg)
            .map_err(|error| UniverseError::Coverage {
                detail: format!("{taxonomy} PIT read failed: {error:#}"),
            })?
            .ok_or_else(|| UniverseError::IngredientMissing {
                what: format!("{taxonomy} PIT"),
                path: self.root.join("pit").join(taxonomy),
            })?;
        if classify.is_deleted {
            return Err(UniverseError::Coverage {
                detail: format!("{taxonomy} PIT product is tombstoned at the cutoff"),
            });
        }
        let classify_source =
            super::super::pit_neutral_snapshots::types::PitSourceIdentity::from_snapshot(
                format!("{taxonomy}/{taxonomy}.parquet"),
                &classify,
            )?;
        let mut l2_codes = BTreeSet::new();
        for row in 0..classify.batch.num_rows() {
            let level = cell_str(&classify.batch, "level", row).unwrap_or_default();
            let row_source = cell_str(&classify.batch, "src", row).unwrap_or_default();
            if legacy_sw2014
                && (row_source != source || !matches!(level.as_str(), "L1" | "L2" | "L3"))
            {
                return Err(UniverseError::Coverage {
                    detail: format!("{taxonomy} row {row} has invalid src/level"),
                });
            }
            if level.eq_ignore_ascii_case("l2") && row_source.eq_ignore_ascii_case(source) {
                let code = cell_str(&classify.batch, "index_code", row).ok_or_else(|| {
                    UniverseError::Coverage {
                        detail: format!("{taxonomy} L2 row {row} has no index_code"),
                    }
                })?;
                if legacy_sw2014
                    && !code
                        .strip_suffix(".SI")
                        .is_some_and(|v| v.len() == 6 && v.bytes().all(|b| b.is_ascii_digit()))
                {
                    return Err(UniverseError::Coverage {
                        detail: format!("{taxonomy} row {row} has invalid index_code"),
                    });
                }
                l2_codes.insert(code);
            }
        }
        if l2_codes.is_empty() {
            return Err(UniverseError::Coverage {
                detail: format!("{taxonomy} has no {source}-L2 rows"),
            });
        }
        if legacy_sw2014 {
            crate::storage::sources::tushare::legacy_industry::extend_codes(&mut l2_codes);
        }
        let wanted_codes: BTreeSet<&str> =
            source_code_by_asset.values().map(String::as_str).collect();
        let mut membership_by_code: BTreeMap<String, String> = BTreeMap::new();
        let mut membership_sources = vec![classify_source];
        let mut seen_membership_rows: BTreeMap<(String, String, i64, Option<i64>), String> =
            BTreeMap::new();
        for l2_code in l2_codes {
            for is_new in ["N", "Y"] {
                let unit = format!("l2_{l2_code}_{is_new}");
                let snapshot = self
                    .projection_pit(member_table, Some(&unit), &cutoff, &cfg)
                    .map_err(|error| UniverseError::Coverage {
                        detail: format!("membership PIT read failed: {error:#}"),
                    })?;
                let Some(snapshot) = snapshot else {
                    return Err(UniverseError::IngredientMissing {
                        what: format!("{member_table}/{unit} PIT"),
                        path: self.root.join("pit").join(member_table),
                    });
                };
                membership_sources.push(
                    super::super::pit_neutral_snapshots::types::PitSourceIdentity::from_snapshot(
                        format!("{member_table}/checkpoint/{unit}.parquet"),
                        &snapshot,
                    )?,
                );
                // A tombstone is an authoritative observed-empty unit, not a
                // missing product and not permission to fall back.
                if snapshot.is_deleted {
                    continue;
                }
                for row in 0..snapshot.batch.num_rows() {
                    if legacy_sw2014
                        && cell_str(&snapshot.batch, "index_code", row).as_deref()
                            != Some(l2_code.as_str())
                    {
                        return Err(UniverseError::Coverage {
                            detail: format!(
                                "membership unit {unit:?} row {row} has wrong index_code"
                            ),
                        });
                    }
                    let code = if legacy_sw2014 {
                        cell_str(&snapshot.batch, "con_code", row)
                    } else {
                        cell_str(&snapshot.batch, "ts_code", row)
                            .or_else(|| cell_str(&snapshot.batch, "con_code", row))
                    }
                    .ok_or_else(|| UniverseError::Coverage {
                        detail: format!("membership unit {unit:?} row {row} lacks ts_code"),
                    })?;
                    let code = self.canonical_code(&code).to_owned();
                    if !wanted_codes.contains(code.as_str()) {
                        continue;
                    }
                    let in_date =
                        cell_date_ymd(&snapshot.batch, "in_date", row)?.ok_or_else(|| {
                            UniverseError::Coverage {
                                detail: format!("membership unit {unit:?} row {row} lacks in_date"),
                            }
                        })?;
                    let out_date = cell_date_ymd(&snapshot.batch, "out_date", row)?;
                    if out_date.is_some_and(|value| value < in_date) {
                        return Err(UniverseError::Coverage {
                            detail: format!(
                                "membership unit {unit:?} row {row} ends before it begins"
                            ),
                        });
                    }
                    let mut canonical = String::new();
                    let schema = snapshot.batch.schema();
                    let mut fields = schema
                        .fields()
                        .iter()
                        .enumerate()
                        .filter(|(_, field)| field.name() != "is_new")
                        .collect::<Vec<_>>();
                    fields.sort_by(|(_, left), (_, right)| left.name().cmp(right.name()));
                    for (column, field) in fields {
                        canonical.push_str(field.name());
                        canonical.push('=');
                        canonical.push_str(
                            &array_value_to_string(snapshot.batch.column(column).as_ref(), row)
                                .map_err(|error| UniverseError::Coverage {
                                    detail: format!(
                                        "membership row canonicalization failed: {error}"
                                    ),
                                })?,
                        );
                        canonical.push('\0');
                    }
                    let semantic_key = (l2_code.clone(), code.clone(), in_date, out_date);
                    if let Some(previous) = seen_membership_rows.get(&semantic_key) {
                        if previous == &canonical {
                            continue;
                        }
                        return Err(UniverseError::Coverage {
                            detail: format!(
                                "membership row {semantic_key:?} has conflicting duplicate bytes"
                            ),
                        });
                    }
                    seen_membership_rows.insert(semantic_key, canonical);
                    if membership_active_on(in_date, out_date, target_ymd, legacy_sw2014)
                        && membership_by_code
                            .insert(code.clone(), l2_code.clone())
                            .is_some()
                    {
                        return Err(UniverseError::Coverage {
                            detail: format!(
                                "constituent {code} has multiple active {revision}-L2 memberships"
                            ),
                        });
                    }
                }
            }
        }
        let missing_assets = source_code_by_asset
            .iter()
            .filter(|(_, code)| !membership_by_code.contains_key(*code))
            .map(|(asset, code)| (*asset, code.clone()))
            .collect::<Vec<_>>();
        let supplemented = if official_gaps && !missing_assets.is_empty() {
            let official =
                super::super::official_industry::OfficialHistory::load(&self.root, &cutoff)?;
            let mut taxonomy_rows = BTreeMap::new();
            for row in 0..classify.batch.num_rows() {
                if cell_str(&classify.batch, "src", row).as_deref() != Some(source) {
                    return Err(UniverseError::Coverage {
                        detail: "supplement taxonomy has a foreign source revision".into(),
                    });
                }
                let level = cell_str(&classify.batch, "level", row).unwrap_or_default();
                let code = industry_code(&classify.batch, "industry_code", row)?;
                if !matches!(level.as_str(), "L1" | "L2" | "L3")
                    || code.is_empty()
                    || taxonomy_rows.insert((level, code), row).is_some()
                {
                    return Err(UniverseError::Coverage {
                        detail: "supplement taxonomy contains invalid/duplicate mapping".into(),
                    });
                }
            }
            for (_, symbol) in &missing_assets {
                let entry = if allow_missing {
                    official.optional_entry(symbol, target_ymd)?
                } else {
                    Some(official.entry(symbol, target_ymd)?)
                };
                let Some((industry, identity)) = entry else {
                    continue;
                };
                let l3 = taxonomy_rows.get(&("L3".into(), industry.into()));
                let parent = l3
                    .map(|row| industry_code(&classify.batch, "parent_code", *row))
                    .transpose()?;
                let l2 = parent.and_then(|parent| taxonomy_rows.get(&("L2".into(), parent)));
                let index_code = l2.and_then(|row| cell_str(&classify.batch, "index_code", *row));
                let index_code = index_code.ok_or_else(|| UniverseError::Coverage {
                    detail: format!(
                        "no explicit {source} L3/L2 parent mapping for {symbol}/{industry}"
                    ),
                })?;
                membership_by_code.insert(symbol.clone(), index_code);
                membership_sources.push(identity);
            }
            missing_assets
                .iter()
                .filter(|(_, symbol)| membership_by_code.contains_key(symbol))
                .map(|(asset, _)| *asset)
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let source_code_by_asset: BTreeMap<_, _> = source_code_by_asset
            .iter()
            .filter(|(_, symbol)| !allow_missing || membership_by_code.contains_key(*symbol))
            .map(|(key, symbol)| (*key, symbol.clone()))
            .collect();
        let asset_keys: Vec<_> = source_code_by_asset.keys().copied().collect();
        let industries: Vec<String> = source_code_by_asset
            .values()
            .map(|code| {
                membership_by_code
                    .get(code)
                    .cloned()
                    .ok_or_else(|| UniverseError::Coverage {
                        detail: format!(
                            "constituent {code} has no active {revision}-L2 membership"
                        ),
                    })
            })
            .collect::<Result<_, _>>()?;
        let industries = if legacy_sw2014 || !supplemented.is_empty() {
            super::super::pit_neutral_snapshots::types::IndustryMembershipSnapshot::from_revision_rows(
                TradingDate::from_days(day.days() as u64),
                cutoff.clone(),
                asset_keys.clone(),
                industries,
                membership_sources,
                &if supplemented.is_empty() {
                    revision.to_string()
                } else {
                    format!("{revision}+SW-official")
                },
                self.code_history_snapshot()?,
            )
        } else {
            super::super::pit_neutral_snapshots::types::IndustryMembershipSnapshot::from_owner_rows(
                TradingDate::from_days(day.days() as u64),
                cutoff.clone(),
                asset_keys.clone(),
                industries,
                membership_sources,
                self.code_history_snapshot()?,
            )
        }?;
        let industries = if supplemented.is_empty() {
            industries
        } else {
            industries.with_official_supplement_assets(supplemented)?
        };
        Ok(industries)
    }

    /// Bulk PIT Shenwan industry panel (`D x N` compact `i16` codes + label table)
    /// for cross-sectional factor neutralization.
    ///
    /// Strictly applies historical `SW2014` (`index_classify_sw2014` and `index_member`,
    /// inclusive `out_date`) for dates `<= 2021-12-10`, and `SW2021` (`index_classify`
    /// and `index_member_all`, exclusive `out_date`) for dates `>= 2021-12-13`.
    /// Each PIT checkpoint is read once at the research cutoff, then swept across all
    /// requested dates in O(D * N) in memory.
    pub fn pit_shenwan_industry_panel(
        &self,
        ctx: &alfars_core::time::VisibilityCtx,
        dates: &[TradingDate],
        symbols: &[String],
        level: ShenwanLevel,
    ) -> Result<ShenwanIndustryPanel, UniverseError> {
        self.code_history_visibility(ctx)?;
        if dates.is_empty() || symbols.is_empty() {
            let mut h = Sha256Hasher::new();
            h.update(b"pit-shenwan-source-digest.v1\0empty");
            return Ok(ShenwanIndustryPanel {
                codes: vec![-1_i16; dates.len() * symbols.len()],
                labels: Vec::new(),
                source_digest: h.finalize_hex(),
            });
        }
        let last_at = alfars_core::time::Timestamp::from_micros(
            dates[dates.len() - 1].days().saturating_mul(86_400_000_000),
        );
        ctx.check_query_point(last_at)
            .map_err(|e| UniverseError::Coverage {
                detail: e.to_string(),
            })?;

        let cutoff = visibility_cutoff(ctx)?;
        let cfg = super::super::pit_helpers::pit_config(self.root.to_str().ok_or_else(|| {
            UniverseError::Coverage {
                detail: "non-UTF8 Data root".into(),
            }
        })?);

        const SW2021_START_YMD: i64 = 20_211_213;
        let date_ymds: Vec<i64> = dates
            .iter()
            .map(|d| {
                Date::try_from(*d)
                    .map(date_to_ymd)
                    .map_err(|e| UniverseError::Coverage {
                        detail: e.to_string(),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let need_sw2014 = date_ymds.iter().any(|&y| y < SW2021_START_YMD);
        let need_sw2021 = date_ymds.iter().any(|&y| y >= SW2021_START_YMD);

        let mut source_hasher = Sha256Hasher::new();
        source_hasher.update(b"pit-shenwan-source-digest.v2\0");
        source_hasher.update(match level {
            ShenwanLevel::L1 => b"L1\0".as_slice(),
            ShenwanLevel::L2 => b"L2\0".as_slice(),
        });
        source_hasher.update(if need_sw2014 { b"1" } else { b"0" });
        source_hasher.update(if need_sw2021 { b"1" } else { b"0" });
        if let Some(catalog) = &self.code_change_catalog {
            source_hasher.update(b"ccc:");
            source_hasher.update(catalog.content_sha256().as_bytes());
            source_hasher.update(b"\0");
        } else {
            source_hasher.update(b"ccc:none\0");
        }
        let code_history_snap = self.code_history_snapshot()?;
        super::super::security_code_history::hash_context(
            &mut source_hasher,
            "pit-shenwan-code-history.v1",
            code_history_snap.as_ref(),
        )
        .map_err(|e| UniverseError::Coverage {
            detail: format!("PIT Shenwan code-history hash failed: {e:?}"),
        })?;
        let mut feed_pit_source = |logical_path: String,
                                   snapshot: &crate::storage::sources::tushare::PitSnapshot|
         -> Result<(), UniverseError> {
            let ident =
                super::super::pit_neutral_snapshots::types::PitSourceIdentity::from_snapshot(
                    logical_path,
                    snapshot,
                )?;
            let encoded = serde_json::to_vec(&ident).map_err(|error| UniverseError::Coverage {
                detail: format!("PIT source identity encode failed: {error}"),
            })?;
            source_hasher.update((encoded.len() as u64).to_le_bytes());
            source_hasher.update(&encoded);
            Ok(())
        };

        let mut symbol_to_cols: std::collections::HashMap<String, Vec<usize>> =
            std::collections::HashMap::with_capacity(symbols.len());
        for (col, sym) in symbols.iter().enumerate() {
            let canon = self.canonical_code(sym).to_owned();
            symbol_to_cols.entry(canon).or_default().push(col);
        }

        let mut label_to_id: BTreeMap<String, i16> = BTreeMap::new();
        let mut labels: Vec<String> = Vec::new();
        let mut intern_label = |code: &str| -> Result<i16, UniverseError> {
            if let Some(&id) = label_to_id.get(code) {
                return Ok(id);
            }
            let id = i16::try_from(labels.len()).map_err(|_| UniverseError::Coverage {
                detail: "industry label count exceeds i16 capacity".into(),
            })?;
            labels.push(code.to_string());
            label_to_id.insert(code.to_string(), id);
            Ok(id)
        };

        // Per-asset membership intervals: `(in_ymd, out_ymd, bucket_id)`.
        let n_assets = symbols.len();
        let mut sw2014_intervals: Vec<Vec<(i64, Option<i64>, i16)>> = if need_sw2014 {
            vec![Vec::new(); n_assets]
        } else {
            Vec::new()
        };
        let mut sw2021_intervals: Vec<Vec<(i64, Option<i64>, i16)>> = if need_sw2021 {
            vec![Vec::new(); n_assets]
        } else {
            Vec::new()
        };

        // Helper to load one Shenwan revision's taxonomy & L2 membership intervals.
        for (legacy_sw2014, needed) in [(true, need_sw2014), (false, need_sw2021)] {
            if !needed {
                continue;
            }
            let (taxonomy, member_table, source) = if legacy_sw2014 {
                ("index_classify_sw2014", "index_member", "SW2014")
            } else {
                ("index_classify", "index_member_all", "SW2021")
            };
            let classify = self
                .projection_pit(taxonomy, None, &cutoff, &cfg)
                .map_err(|error| UniverseError::Coverage {
                    detail: format!("{taxonomy} PIT read failed: {error:#}"),
                })?
                .ok_or_else(|| UniverseError::IngredientMissing {
                    what: format!("{taxonomy} PIT"),
                    path: self.root.join("pit").join(taxonomy),
                })?;
            if classify.is_deleted {
                return Err(UniverseError::Coverage {
                    detail: format!("{taxonomy} PIT product is tombstoned at the cutoff"),
                });
            }
            feed_pit_source(format!("{taxonomy}.parquet"), &classify)?;

            // Build `L1 industry_code -> L1 index_code` and `L2 index_code -> L1 index_code`.
            let mut l1_ind_to_idx: BTreeMap<String, String> = BTreeMap::new();
            let mut l2_codes: BTreeSet<String> = BTreeSet::new();
            let mut l2_parent_ind: BTreeMap<String, String> = BTreeMap::new();

            for row in 0..classify.batch.num_rows() {
                let row_src = cell_str(&classify.batch, "src", row).unwrap_or_default();
                if !row_src.eq_ignore_ascii_case(source) {
                    continue;
                }
                let lvl = cell_str(&classify.batch, "level", row).unwrap_or_default();
                let idx_code = match cell_str(&classify.batch, "index_code", row) {
                    Some(c) if !c.is_empty() => c,
                    _ => continue,
                };
                if lvl.eq_ignore_ascii_case("l1") {
                    if let Ok(ind_c) = industry_code(&classify.batch, "industry_code", row)
                        && !ind_c.is_empty()
                    {
                        l1_ind_to_idx.insert(ind_c, idx_code);
                    }
                } else if lvl.eq_ignore_ascii_case("l2") {
                    l2_codes.insert(idx_code.clone());
                    if let Ok(parent_c) = industry_code(&classify.batch, "parent_code", row)
                        && !parent_c.is_empty()
                    {
                        l2_parent_ind.insert(idx_code, parent_c);
                    }
                }
            }

            if l2_codes.is_empty() {
                return Err(UniverseError::Coverage {
                    detail: format!("{taxonomy} has no {source}-L2 rows"),
                });
            }
            let mut l2_to_l1: BTreeMap<String, String> = BTreeMap::new();
            for (l2_idx, parent_ind) in l2_parent_ind {
                if let Some(l1_idx) = l1_ind_to_idx.get(&parent_ind) {
                    l2_to_l1.insert(l2_idx, l1_idx.clone());
                }
            }
            if legacy_sw2014 {
                crate::storage::sources::tushare::legacy_industry::extend_codes(&mut l2_codes);
                // Exact published SW2014 L1 parent mapping for the 11 retired TuShare L2 codes
                // verified directly against `index_member` `index_name` + SW2014 L1 taxonomy.
                for (retired_l2, parent_l1) in [
                    ("801031.SI", "801030.SI"), // 化工新材料Ⅱ -> 化工
                    ("801052.SI", "801050.SI"), // 有色金属冶炼与加工 -> 有色金属
                    ("801061.SI", "801710.SI"), // 建筑材料 -> 建筑材料
                    ("801062.SI", "801720.SI"), // 建筑装饰 -> 建筑装饰
                    ("801071.SI", "801730.SI"), // 电气设备 -> 电气设备
                    ("801091.SI", "801890.SI"), // 非汽车交运设备 -> 机械设备
                    ("801121.SI", "801120.SI"), // 食品加工 -> 食品饮料
                    ("801122.SI", "801120.SI"), // 食品制造 -> 食品饮料
                    ("801201.SI", "801200.SI"), // 零售 -> 商业贸易
                    ("801221.SI", "801760.SI"), // 传媒 -> 传媒
                    ("801224.SI", "801760.SI"), // 网络服务 -> 传媒
                ] {
                    l2_to_l1
                        .entry(retired_l2.to_string())
                        .or_insert_with(|| parent_l1.to_string());
                }
            }

            let target_intervals = if legacy_sw2014 {
                &mut sw2014_intervals
            } else {
                &mut sw2021_intervals
            };

            for l2_code in l2_codes {
                for is_new in ["N", "Y"] {
                    let unit = format!("l2_{l2_code}_{is_new}");
                    let snapshot = self
                        .projection_pit(member_table, Some(&unit), &cutoff, &cfg)
                        .map_err(|error| UniverseError::Coverage {
                            detail: format!(
                                "membership PIT read failed ({member_table}/{unit}): {error:#}"
                            ),
                        })?;
                    let Some(snapshot) = snapshot else {
                        return Err(UniverseError::IngredientMissing {
                            what: format!("{member_table}/{unit} PIT"),
                            path: self.root.join("pit").join(member_table),
                        });
                    };
                    feed_pit_source(
                        format!("{member_table}/checkpoint/{unit}.parquet"),
                        &snapshot,
                    )?;
                    if snapshot.is_deleted {
                        continue;
                    }
                    for row in 0..snapshot.batch.num_rows() {
                        let raw_sym = if legacy_sw2014 {
                            cell_str(&snapshot.batch, "con_code", row)
                        } else {
                            cell_str(&snapshot.batch, "ts_code", row)
                                .or_else(|| cell_str(&snapshot.batch, "con_code", row))
                        }
                        .ok_or_else(|| UniverseError::Coverage {
                            detail: format!(
                                "membership unit {member_table}/{unit} row {row} lacks ts_code"
                            ),
                        })?;
                        let canon = self.canonical_code(&raw_sym);
                        let Some(cols) = symbol_to_cols.get(canon) else {
                            continue;
                        };
                        let in_ymd = cell_date_ymd(&snapshot.batch, "in_date", row)?.ok_or_else(
                            || UniverseError::Coverage {
                                detail: format!(
                                    "membership unit {member_table}/{unit} row {row} lacks in_date"
                                ),
                            },
                        )?;
                        let out_ymd = cell_date_ymd(&snapshot.batch, "out_date", row)?;
                        if out_ymd.is_some_and(|end| end < in_ymd) {
                            return Err(UniverseError::Coverage {
                                detail: format!(
                                    "membership unit {member_table}/{unit} row {row} ends before it begins"
                                ),
                            });
                        }
                        let bucket_code: String = match level {
                            ShenwanLevel::L2 => format!("{source}:{l2_code}"),
                            ShenwanLevel::L1 => {
                                let l1 = if !legacy_sw2014 {
                                    cell_str(&snapshot.batch, "l1_code", row)
                                        .filter(|s| !s.is_empty())
                                        .or_else(|| l2_to_l1.get(&l2_code).cloned())
                                } else {
                                    l2_to_l1.get(&l2_code).cloned()
                                }
                                .ok_or_else(|| UniverseError::Coverage {
                                    detail: format!(
                                        "{taxonomy} lacks L1 parent mapping for {source}-L2 {l2_code}"
                                    ),
                                })?;
                                format!("{source}:{l1}")
                            }
                        };
                        let bucket_id = intern_label(&bucket_code)?;
                        for &col in cols {
                            target_intervals[col].push((in_ymd, out_ymd, bucket_id));
                        }
                    }
                }
            }
            for ivs in target_intervals.iter_mut() {
                ivs.sort_unstable();
                ivs.dedup();
            }
        }

        let n_dates = dates.len();
        let mut codes = vec![-1_i16; n_dates * n_assets];
        for (t, &ymd) in date_ymds.iter().enumerate() {
            let legacy = ymd < SW2021_START_YMD;
            let ivs_by_asset = if legacy {
                &sw2014_intervals
            } else {
                &sw2021_intervals
            };
            let row_off = t * n_assets;
            for (col, ivs) in ivs_by_asset.iter().enumerate() {
                let mut matched: Option<i16> = None;
                for &(in_d, out_d, id) in ivs {
                    if membership_active_on(in_d, out_d, ymd, legacy) {
                        if let Some(prev) = matched {
                            if prev != id {
                                return Err(UniverseError::Coverage {
                                    detail: format!(
                                        "constituent {} has multiple active Shenwan memberships on {ymd} ({} vs {})",
                                        symbols[col], labels[prev as usize], labels[id as usize]
                                    ),
                                });
                            }
                        } else {
                            matched = Some(id);
                        }
                    }
                }
                if let Some(id) = matched {
                    codes[row_off + col] = id;
                }
            }
        }

        let source_digest: String = source_hasher.finalize_hex();
        Ok(ShenwanIndustryPanel {
            codes,
            labels,
            source_digest,
        })
    }

    /// Compute the exact PIT Shenwan source digest at `ctx` cutoff for `dates`
    /// and `level` without allocating or sweeping the `D x N` industry matrix.
    /// Runs the exact same cutoff, taxonomy, and checkpoint fail-closed checks
    /// as `pit_shenwan_industry_panel` and produces the identical `source_digest`.
    pub fn pit_shenwan_source_digest(
        &self,
        ctx: &alfars_core::time::VisibilityCtx,
        dates: &[TradingDate],
        level: ShenwanLevel,
    ) -> Result<String, UniverseError> {
        self.code_history_visibility(ctx)?;
        if dates.is_empty() {
            let mut h = Sha256Hasher::new();
            h.update(b"pit-shenwan-source-digest.v1\0empty");
            return Ok(h.finalize_hex());
        }
        let last_at = alfars_core::time::Timestamp::from_micros(
            dates[dates.len() - 1].days().saturating_mul(86_400_000_000),
        );
        ctx.check_query_point(last_at)
            .map_err(|e| UniverseError::Coverage {
                detail: e.to_string(),
            })?;
        let cutoff = visibility_cutoff(ctx)?;
        let cfg = super::super::pit_helpers::pit_config(self.root.to_str().ok_or_else(|| {
            UniverseError::Coverage {
                detail: "non-UTF8 Data root".into(),
            }
        })?);

        const SW2021_START_YMD: i64 = 20_211_213;
        let date_ymds: Vec<i64> = dates
            .iter()
            .map(|d| {
                Date::try_from(*d)
                    .map(date_to_ymd)
                    .map_err(|e| UniverseError::Coverage {
                        detail: e.to_string(),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let need_sw2014 = date_ymds.iter().any(|&y| y < SW2021_START_YMD);
        let need_sw2021 = date_ymds.iter().any(|&y| y >= SW2021_START_YMD);

        let mut source_hasher = Sha256Hasher::new();
        source_hasher.update(b"pit-shenwan-source-digest.v2\0");
        source_hasher.update(match level {
            ShenwanLevel::L1 => b"L1\0".as_slice(),
            ShenwanLevel::L2 => b"L2\0".as_slice(),
        });
        source_hasher.update(if need_sw2014 { b"1" } else { b"0" });
        source_hasher.update(if need_sw2021 { b"1" } else { b"0" });
        if let Some(catalog) = &self.code_change_catalog {
            source_hasher.update(b"ccc:");
            source_hasher.update(catalog.content_sha256().as_bytes());
            source_hasher.update(b"\0");
        } else {
            source_hasher.update(b"ccc:none\0");
        }
        let code_history_snap = self.code_history_snapshot()?;
        super::super::security_code_history::hash_context(
            &mut source_hasher,
            "pit-shenwan-code-history.v1",
            code_history_snap.as_ref(),
        )
        .map_err(|e| UniverseError::Coverage {
            detail: format!("PIT Shenwan code-history hash failed: {e:?}"),
        })?;
        let mut feed_pit_source = |logical_path: String,
                                   snapshot: &crate::storage::sources::tushare::PitSnapshot|
         -> Result<(), UniverseError> {
            let ident =
                super::super::pit_neutral_snapshots::types::PitSourceIdentity::from_snapshot(
                    logical_path,
                    snapshot,
                )?;
            let encoded = serde_json::to_vec(&ident).map_err(|error| UniverseError::Coverage {
                detail: format!("PIT source identity encode failed: {error}"),
            })?;
            source_hasher.update((encoded.len() as u64).to_le_bytes());
            source_hasher.update(&encoded);
            Ok(())
        };

        for (legacy_sw2014, needed) in [(true, need_sw2014), (false, need_sw2021)] {
            if !needed {
                continue;
            }
            let (taxonomy, member_table, source) = if legacy_sw2014 {
                ("index_classify_sw2014", "index_member", "SW2014")
            } else {
                ("index_classify", "index_member_all", "SW2021")
            };
            let classify = self
                .projection_pit(taxonomy, None, &cutoff, &cfg)
                .map_err(|error| UniverseError::Coverage {
                    detail: format!("{taxonomy} PIT read failed: {error:#}"),
                })?
                .ok_or_else(|| UniverseError::IngredientMissing {
                    what: format!("{taxonomy} PIT"),
                    path: self.root.join("pit").join(taxonomy),
                })?;
            if classify.is_deleted {
                return Err(UniverseError::Coverage {
                    detail: format!("{taxonomy} PIT product is tombstoned at the cutoff"),
                });
            }
            feed_pit_source(format!("{taxonomy}.parquet"), &classify)?;

            let mut l2_codes: BTreeSet<String> = BTreeSet::new();
            for row in 0..classify.batch.num_rows() {
                let row_src = cell_str(&classify.batch, "src", row).unwrap_or_default();
                if !row_src.eq_ignore_ascii_case(source) {
                    continue;
                }
                let lvl = cell_str(&classify.batch, "level", row).unwrap_or_default();
                if lvl.eq_ignore_ascii_case("l2")
                    && let Some(idx_code) = cell_str(&classify.batch, "index_code", row)
                    && !idx_code.is_empty()
                {
                    l2_codes.insert(idx_code);
                }
            }
            if l2_codes.is_empty() {
                return Err(UniverseError::Coverage {
                    detail: format!("{taxonomy} has no {source}-L2 rows"),
                });
            }
            if legacy_sw2014 {
                crate::storage::sources::tushare::legacy_industry::extend_codes(&mut l2_codes);
            }
            for l2_code in l2_codes {
                for is_new in ["N", "Y"] {
                    let unit = format!("l2_{l2_code}_{is_new}");
                    let snapshot = self
                        .projection_pit(member_table, Some(&unit), &cutoff, &cfg)
                        .map_err(|error| UniverseError::Coverage {
                            detail: format!(
                                "membership PIT read failed ({member_table}/{unit}): {error:#}"
                            ),
                        })?
                        .ok_or_else(|| UniverseError::IngredientMissing {
                            what: format!("{member_table}/{unit} PIT"),
                            path: self.root.join("pit").join(member_table),
                        })?;
                    feed_pit_source(
                        format!("{member_table}/checkpoint/{unit}.parquet"),
                        &snapshot,
                    )?;
                }
            }
        }

        Ok(source_hasher.finalize_hex())
    }
}
