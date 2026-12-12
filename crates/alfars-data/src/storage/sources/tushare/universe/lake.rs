//! `UniverseLake` ingredient caches, daily membership resolution, participation, and `AssembledDataEnv` hook (L1).

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

use alfars_core::time::Date;
use arrow::array::{Int32Array, Int64Array};
use arrow::record_batch::RecordBatch;

use super::super::hive::{count_rows, full_product, partition_file, validate_path_component};
#[cfg(test)]
use super::types::cell_date_ymd;
use super::types::{
    BASE_ALIASES, RankBase, UniverseError, UniverseLake, add_civil_years, cell_f64, cell_i64,
    cell_str, date_to_ymd, exclude_is_valid, is_raw_index_code, listed_lt_years, listing_error,
    parse_rank_base, prev_close_lt_threshold, ranked_members_budget, read_batch, validate_excludes,
    ymd_to_date,
};
use crate::Sha256Hasher;

impl UniverseLake {
    pub(super) fn hive(&self) -> PathBuf {
        self.root.join("hive")
    }

    // -- axis ------------------------------------------------------------

    pub(super) fn stock_basic(&self) -> Result<std::sync::Arc<RecordBatch>, UniverseError> {
        // cr-066 §2.6: read once per organ lifetime (the participation mask
        // over a window calls members() per day and stock_basic feeds both
        // the sub-new layer and the delist map on every one of them).
        if let Some(batch) = self
            .stock_basic_cache
            .read()
            .map_err(|_| UniverseError::Coverage {
                detail: "stock_basic_cache lock poisoned".into(),
            })?
            .as_ref()
        {
            return Ok(batch.clone());
        }
        let stock_basic_path =
            full_product(&self.hive(), "stock_basic").map_err(|e| UniverseError::Coverage {
                detail: format!("invalid stock_basic path: {e}"),
            })?;
        let batch = std::sync::Arc::new(read_batch(&stock_basic_path, "stock_basic")?);
        if let Some(context) = &self.security_code_history {
            let mut dates = BTreeMap::new();
            for row in 0..batch.num_rows() {
                let Some(code) = cell_str(&batch, "ts_code", row) else {
                    continue;
                };
                if !context.is_canonical_symbol(context.canonical_symbol(&code)) {
                    continue;
                }
                let listed = cell_i64(&batch, "list_date", row)
                    .ok_or_else(|| listing_error("mapped primary listing date is absent"))?;
                if dates
                    .insert(code, (listed, cell_i64(&batch, "delist_date", row)))
                    .is_some()
                {
                    return Err(listing_error("duplicate mapped primary listing row"));
                }
            }
            context
                .validate_primary_listing_dates(&dates)
                .map_err(listing_error)?;
        }
        *self
            .stock_basic_cache
            .write()
            .map_err(|_| UniverseError::Coverage {
                detail: "stock_basic_cache lock poisoned".into(),
            })? = Some(batch.clone());
        Ok(batch)
    }

    /// The trade_cal full product, read once per organ lifetime (the
    /// trading-day check runs for every day of a participation axis).
    pub(super) fn trade_cal(&self) -> Result<std::sync::Arc<RecordBatch>, UniverseError> {
        if let Some(batch) = self
            .trade_cal_cache
            .read()
            .map_err(|_| UniverseError::Coverage {
                detail: "trade_cal_cache lock poisoned".into(),
            })?
            .as_ref()
        {
            return Ok(batch.clone());
        }
        let trade_cal_path =
            full_product(&self.hive(), "trade_cal").map_err(|e| UniverseError::Coverage {
                detail: format!("invalid trade_cal path: {e}"),
            })?;
        let batch = std::sync::Arc::new(read_batch(&trade_cal_path, "trade_cal")?);
        *self
            .trade_cal_cache
            .write()
            .map_err(|_| UniverseError::Coverage {
                detail: "trade_cal_cache lock poisoned".into(),
            })? = Some(batch.clone());
        Ok(batch)
    }

    /// A symbol's namechange batch, read at most once per organ lifetime
    /// (None = the file does not exist; remembered to keep the st layer
    /// from re-probing the filesystem on every day of the axis).
    pub(super) fn namechange_batch(
        &self,
        code: &str,
    ) -> Result<Option<std::sync::Arc<RecordBatch>>, UniverseError> {
        if let Some(hit) = self
            .namechange_cache
            .read()
            .map_err(|_| UniverseError::Coverage {
                detail: "namechange_cache lock poisoned".into(),
            })?
            .get(code)
        {
            return Ok(hit.clone());
        }
        let path = self.root.join("namechange").join(format!("{code}.parquet"));
        let loaded = if path.exists() {
            Some(std::sync::Arc::new(read_batch(
                &path,
                &format!("namechange/{code}"),
            )?))
        } else {
            None
        };
        self.namechange_cache
            .write()
            .map_err(|_| UniverseError::Coverage {
                detail: "namechange_cache lock poisoned".into(),
            })?
            .insert(code.to_string(), loaded.clone());
        Ok(loaded)
    }

    /// Total symbol axis: every ts_code in stock_basic (all list statuses,
    /// delisted included), sorted lexicographically. Append-only across
    /// refreshes; the alignment authority for membership projection.
    pub fn axis(&self) -> Result<Vec<String>, UniverseError> {
        self.require_code_history_cutoff()?;
        let batch = self.stock_basic()?;
        let mut codes = BTreeSet::new();
        for row in 0..batch.num_rows() {
            match cell_str(&batch, "ts_code", row) {
                Some(code) => {
                    codes.insert(self.canonical_code(&code).to_owned());
                }
                None => {
                    return Err(UniverseError::Coverage {
                        detail: format!("stock_basic row {row}: ts_code null"),
                    });
                }
            }
        }
        Ok(codes.into_iter().collect())
    }

    pub fn axis_fingerprint(&self) -> Result<String, UniverseError> {
        let axis = self.axis()?;
        let mut hasher = DefaultHasher::new();
        for code in &axis {
            code.hash(&mut hasher);
        }
        Ok(format!("n={}:h={:016x}", axis.len(), hasher.finish()))
    }

    // -- calendar ----------------------------------------------------------

    /// SSE trading-day authority (trade_cal full product; int is_open).
    pub fn is_trading_day(&self, day: Date) -> Result<bool, UniverseError> {
        let cal = self.trade_cal()?;
        let target = date_to_ymd(day);
        let array = cal
            .column_by_name("is_open")
            .ok_or_else(|| UniverseError::Coverage {
                detail: "trade_cal is_open column absent".to_string(),
            })?;
        for row in 0..cal.num_rows() {
            if cell_i64(&cal, "cal_date", row) == Some(target) {
                if array.is_null(row) {
                    return Ok(false);
                }
                return match array.data_type() {
                    arrow::datatypes::DataType::Int32 => Ok(array
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .map(|a| a.value(row))
                        == Some(1)),
                    arrow::datatypes::DataType::Int64 => Ok(array
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .map(|a| a.value(row))
                        == Some(1)),
                    other => Err(UniverseError::Coverage {
                        detail: format!("trade_cal is_open has unsupported type {other}"),
                    }),
                };
            }
        }
        // trade_cal covers 19901219→fetch horizon; outside = no authority.
        Err(UniverseError::Coverage {
            detail: format!("trade_cal has no row for {target} (outside calendar coverage)"),
        })
    }

    // -- base resolution ----------------------------------------------------

    /// Resolve a declared base (fixed alias > exact index_basic name — SSE
    /// side preferred > raw index code passthrough). Fail-closed otherwise.
    pub fn resolve_base(&self, declared: &str) -> Result<String, UniverseError> {
        for (alias, code) in BASE_ALIASES {
            if declared == alias {
                return Ok(code.to_string());
            }
        }
        // cr-065: rank-base forms pass through verbatim (parsed at
        // members() time).
        if parse_rank_base(declared).is_some() {
            return Ok(declared.to_string());
        }
        if is_raw_index_code(declared) {
            validate_path_component("index code", declared)
                .map_err(|e| UniverseError::vocabulary(format!("index code rejected: {e}")))?;
            return Ok(declared.to_string());
        }
        // Exact index_basic name match (both exchanges publish the CSI
        // cross-market indices; prefer the SSE row, ambiguity without an
        // SSE row = explicit Err).
        let index_basic_path =
            full_product(&self.hive(), "index_basic").map_err(|e| UniverseError::Coverage {
                detail: format!("invalid index_basic path: {e}"),
            })?;
        if !index_basic_path.is_file() {
            return Err(UniverseError::vocabulary(format!(
                "unknown base {declared:?}: not a built-in alias ({:?}), not a rank base \
                 (cap_top(N)/free_cap_top(N)), not a raw index code, and index_basic table is \
                 missing from the configured Tushare lake root (configure a Tushare source via \
                 AlfarsLab.from_config(...) or ~/.alfars/config.toml [paths].save_dir)",
                BASE_ALIASES.map(|(a, _)| a)
            )));
        }
        let batch = read_batch(&index_basic_path, "index_basic")?;
        let mut matches: Vec<(String, String)> = Vec::new();
        for row in 0..batch.num_rows() {
            if cell_str(&batch, "name", row).as_deref() == Some(declared)
                && let Some(code) = cell_str(&batch, "ts_code", row)
            {
                matches.push((code, cell_str(&batch, "market", row).unwrap_or_default()));
            }
        }
        match matches.len() {
            0 => Err(UniverseError::vocabulary(format!(
                "unknown base {declared:?}: not an alias ({:?}), not a raw index code, \
                 not an index_basic name",
                BASE_ALIASES.map(|(a, _)| a)
            ))),
            1 => Ok(matches.remove(0).0),
            _ => {
                if let Some((code, _)) = matches.iter().find(|(_, m)| m == "SSE") {
                    return Ok(code.clone());
                }
                Err(UniverseError::vocabulary(format!(
                    "base {declared:?} is ambiguous across markets: {matches:?}"
                )))
            }
        }
    }

    // -- membership -----------------------------------------------------------

    /// Index members at `day`: the latest `index_weight` revision with
    /// trade_date ≤ day (deterministic PIT lookup; a revision is valid from
    /// its trade_date until the next revision).
    fn index_members(&self, base: &str, day: Date) -> Result<BTreeSet<String>, UniverseError> {
        // Like the calendar/name caches, this timeline lives for one organ
        // operation. Re-reading the whole shard once per trading day made
        // multi-year participation quadratic in the membership history.
        if !self
            .index_members_cache
            .read()
            .map_err(|_| UniverseError::Coverage {
                detail: "index_members_cache lock poisoned".into(),
            })?
            .contains_key(base)
        {
            let path = self
                .root
                .join("index_weight")
                .join(format!("{base}.parquet"));
            let batch = read_batch(&path, &format!("index_weight/{base}"))?;
            let mut revisions = BTreeMap::<i64, Vec<String>>::new();
            for row in 0..batch.num_rows() {
                if cell_str(&batch, "index_code", row).as_deref() != Some(base) {
                    continue;
                }
                if let Some(day) = cell_i64(&batch, "trade_date", row) {
                    let members = revisions.entry(day).or_default();
                    if let Some(member) = cell_str(&batch, "con_code", row) {
                        members.push(member);
                    }
                }
            }
            self.index_members_cache
                .write()
                .map_err(|_| UniverseError::Coverage {
                    detail: "index_members_cache lock poisoned".into(),
                })?
                .insert(base.into(), revisions);
        }
        let guard = self
            .index_members_cache
            .read()
            .map_err(|_| UniverseError::Coverage {
                detail: "index_members_cache lock poisoned".into(),
            })?;
        match guard[base].range(..=date_to_ymd(day)).next_back() {
            Some((_, members)) => {
                // A revision outside the selected date has no authority over
                // this query. Preserve physical rows until after PIT selection.
                let mut selected = BTreeSet::new();
                for member in members {
                    if !selected.insert(self.canonical_code(member).to_owned())
                        && self.security_code_history.is_some()
                    {
                        return Err(listing_error("duplicate canonical index constituent"));
                    }
                }
                Ok(selected)
            }
            None => Err(UniverseError::Coverage {
                detail: format!(
                    "index_weight/{base} has no revision with trade_date ≤ {} \
                     (coverage starts at the first revision)",
                    date_to_ymd(day)
                ),
            }),
        }
    }

    /// ST set at `day` among `candidates` (namechange authority): a symbol
    /// is ST when its in-effect name at day (start_date ≤ day ≤ end_date —
    /// end_date is the LAST effective day, the next segment starts at
    /// end+1; end_date null = open-ended, terminated by delist_date at the
    /// latest) contains "ST". The inclusive end was pinned by the
    /// namechange×stock_st full-matrix audit (cr-061: half-open intervals
    /// drop each segment's final day; stock_st confirms those days as ST).
    /// Missing per-symbol file = no name-change records ever (documented
    /// edge: incidence = symbols never covered by the per-symbol fetch).
    pub fn st_set(
        &self,
        candidates: &BTreeSet<String>,
        day: Date,
    ) -> Result<BTreeSet<String>, UniverseError> {
        let target = date_to_ymd(day);
        // Open-ended segments (end_date null) terminate at delist_date at
        // the latest — a delisted stock's final ST-era name must not mark
        // it ST for all eternity (namechange×stock_st matrix audit, cr-061).
        let delist = self.delist_map()?;
        let mut st = BTreeSet::new();
        for code in candidates {
            if let Some(context) = &self.security_code_history
                && context.is_canonical_symbol(code)
            {
                // Metadata retains its original intervals under either code;
                // the active trading key is not a name-change filter.
                let mut selected_state = None;
                for source_code in
                    std::iter::once(code.as_str()).chain(context.previous_symbol_for(code))
                {
                    let Some(batch) = self.namechange_batch(source_code)? else {
                        continue;
                    };
                    for row in 0..batch.num_rows() {
                        let (Some(start), Some(name)) = (
                            cell_i64(&batch, "start_date", row),
                            cell_str(&batch, "name", row),
                        ) else {
                            continue;
                        };
                        let end = cell_i64(&batch, "end_date", row);
                        if start > target
                            || end.is_some_and(|end| target > end)
                            || (end.is_none() && delist.get(code).is_some_and(|end| target >= *end))
                        {
                            continue;
                        }
                        let value = name.contains("ST");
                        if selected_state
                            .replace(value)
                            .is_some_and(|old| old != value)
                        {
                            return Err(listing_error(
                                "mapped name-change intervals disagree on ST state",
                            ));
                        }
                        // Preserve each source's existing first effective row rule.
                        break;
                    }
                }
                if selected_state == Some(true) {
                    st.insert(code.clone());
                }
                continue;
            }
            if let Some(catalog) = &self.code_change_catalog
                && catalog.is_canonical_symbol(code)
            {
                let mut selected_state = None;
                for source_code in
                    std::iter::once(code.as_str()).chain(catalog.all_previous_symbols(code))
                {
                    let Some(batch) = self.namechange_batch(source_code)? else {
                        continue;
                    };
                    for row in 0..batch.num_rows() {
                        let (Some(start), Some(name)) = (
                            cell_i64(&batch, "start_date", row),
                            cell_str(&batch, "name", row),
                        ) else {
                            continue;
                        };
                        let end = cell_i64(&batch, "end_date", row);
                        if start > target
                            || end.is_some_and(|end| target > end)
                            || (end.is_none() && delist.get(code).is_some_and(|end| target >= *end))
                        {
                            continue;
                        }
                        selected_state = Some(name.contains("ST"));
                        break;
                    }
                    // Canonical-first: stop once canonical (or most-recent alias) supplies an interval.
                    if selected_state.is_some() {
                        break;
                    }
                }
                if selected_state == Some(true) {
                    st.insert(code.clone());
                }
                continue;
            }
            let Some(batch) = self.namechange_batch(code)? else {
                continue;
            };
            for row in 0..batch.num_rows() {
                let (Some(start), Some(name)) = (
                    cell_i64(&batch, "start_date", row),
                    cell_str(&batch, "name", row),
                ) else {
                    continue;
                };
                if start > target {
                    continue;
                }
                let end = cell_i64(&batch, "end_date", row);
                if let Some(e) = end {
                    if target > e {
                        continue;
                    }
                } else if let Some(d) = delist.get(code)
                    && target >= *d
                {
                    continue;
                }
                if name.contains("ST") {
                    st.insert(code.clone());
                }
                break;
            }
        }
        Ok(st)
    }

    /// ts_code → delist_date (YYYYMMDD) from stock_basic (D-status rows).
    fn delist_map(&self) -> Result<std::sync::Arc<BTreeMap<String, i64>>, UniverseError> {
        if let Some(map) = self
            .delist_cache
            .read()
            .map_err(|_| UniverseError::Coverage {
                detail: "delist_cache lock poisoned".into(),
            })?
            .as_ref()
        {
            return Ok(map.clone());
        }
        let batch = self.stock_basic()?;
        let mut out = BTreeMap::new();
        for row in 0..batch.num_rows() {
            if let (Some(code), Some(d)) = (
                cell_str(&batch, "ts_code", row),
                cell_i64(&batch, "delist_date", row),
            ) {
                out.insert(code, d);
            }
        }
        let out = std::sync::Arc::new(out);
        *self
            .delist_cache
            .write()
            .map_err(|_| UniverseError::Coverage {
                detail: "delist_cache lock poisoned".into(),
            })? = Some(out.clone());
        Ok(out)
    }

    /// Suspended set at `day` (suspend_d partition; partitions match open
    /// trading days one-for-one — a missing partition on a trading day is a
    /// fetch gap = fail-closed).
    fn suspended_set(&self, day: Date) -> Result<BTreeSet<String>, UniverseError> {
        let day_ymd = date_to_ymd(day);
        let ymd = day_ymd.to_string();
        let path = partition_file(&self.hive(), "suspend_d", "trade_date", &ymd).map_err(|e| {
            UniverseError::Coverage {
                detail: format!("invalid suspend_d path: {e}"),
            }
        })?;
        if !path.exists() {
            return Err(UniverseError::IngredientMissing {
                what: format!("suspend_d partition for trading day {ymd}"),
                path,
            });
        }
        let batch = read_batch(&path, "suspend_d partition")?;
        let mut out = BTreeSet::new();
        let mut fallback = BTreeSet::new();
        for row in 0..batch.num_rows() {
            if let Some(code) = cell_str(&batch, "ts_code", row) {
                if let Some(context) = &self.security_code_history {
                    let canonical = context.canonical_symbol(&code);
                    if context.suspension_symbol_is_selected(&code) {
                        out.insert(canonical.to_owned());
                    }
                } else if let Some(catalog) = &self.code_change_catalog {
                    if !catalog.is_previous_symbol(&code) {
                        out.insert(code);
                    } else if let Some(canonical) = catalog.fallback_target(&code, day_ymd) {
                        fallback.insert(canonical.to_owned());
                    }
                } else {
                    out.insert(code);
                }
            }
        }
        for canonical in fallback {
            out.insert(canonical);
        }
        Ok(out)
    }

    /// The SSE trading days within [start, end], ascending (cr-066: the
    /// participation-mask date axis for a factor-run window; cached
    /// trade_cal read).
    pub fn trading_days_range(&self, start: Date, end: Date) -> Result<Vec<Date>, UniverseError> {
        // DEBT-102: this legacy helper lacks exchange filtering. Numerical
        // decision axes use the canonical bound Data calendar instead.
        let cal = self.trade_cal()?;
        let (lo, hi) = (date_to_ymd(start), date_to_ymd(end));
        let mut out = Vec::new();
        for row in 0..cal.num_rows() {
            let Some(day) = cell_i64(&cal, "cal_date", row) else {
                continue;
            };
            if day < lo || day > hi {
                continue;
            }
            let open = cal
                .column_by_name("is_open")
                .ok_or_else(|| UniverseError::Coverage {
                    detail: "trade_cal is_open column absent".to_string(),
                })?;
            let is_open = !open.is_null(row)
                && match open.data_type() {
                    arrow::datatypes::DataType::Int32 => open
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .is_some_and(|a| a.value(row) != 0),
                    arrow::datatypes::DataType::Int64 => open
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .is_some_and(|a| a.value(row) != 0),
                    _ => false,
                };
            if is_open && let Some(date) = ymd_to_date(day) {
                out.push(date);
            }
        }
        out.sort();
        Ok(out)
    }

    /// PIT membership at `day` projected onto the total axis order. Pure
    /// function of (base, excludes, day, lake content) — deterministic.
    /// `day` must be an SSE trading day; excludes must be within the closed
    /// vocabulary.
    pub fn members(
        &self,
        base: &str,
        excludes: &[String],
        day: Date,
    ) -> Result<Vec<String>, UniverseError> {
        self.require_code_history_cutoff()?;
        if let Some(context) = &self.listing_context {
            validate_excludes(excludes)?;
            if parse_rank_base(base).is_some() {
                ranked_members_budget(&self.root, &[day], 0, context.membership_grant() as u64)
                    .map_err(listing_error)?;
            }
        }
        // cr-064 (N-1 ruling): a static all-period symbol LIST is not a
        // universe form (survivorship bias) — reject list-shaped bases with
        // timeline guidance instead of parsing them as a raw code.
        if base.contains(',') || base.split_whitespace().count() > 1 {
            return Err(UniverseError::vocabulary(
                "a static symbol list is not a universe form (survivorship bias, cr-064 N-1): \
                 declare a member TIMELINE (per-symbol [start, end] effective segments) instead",
            ));
        }
        for e in excludes {
            if !exclude_is_valid(e) {
                return Err(UniverseError::vocabulary(format!(
                    "unknown exclude {e:?}: closed vocabulary [\"st\", \"suspended\", \"bse\", \"listed_lt:<N>y\" (cr-065), \"prev_close_lt:<P>\" (cr-204)]"
                )));
            }
        }
        let prev_close_floor = prev_close_lt_threshold(excludes)?;
        if !self.is_trading_day(day)? {
            return Err(UniverseError::NotTradingDay {
                day: date_to_ymd(day).to_string(),
            });
        }
        // cr-065 / cr-204: exclude FIRST, then rank — the candidate pool is the
        // day's whole market minus the exclude layers; a rank base takes
        // the top N OF THE POOL (pool < N → the whole pool; early markets
        // are simply small). Index bases keep the cr-061 projection shape
        // (members of the day, excludes applied after — same arithmetic:
        // both end as pool-minus-excludes / top-N-of-pool respectively).
        let rank_opt = parse_rank_base(base);
        let (mut pool, daily_basic_batch): (Vec<String>, Option<RecordBatch>) =
            if rank_opt.is_some() {
                let (p, batch) = self.rank_pool_whole_market_with_batch(day)?;
                (p, Some(batch))
            } else {
                (self.index_members(base, day)?.into_iter().collect(), None)
            };
        if excludes.iter().any(|e| e.as_str() == "bse") {
            pool.retain(|m| !m.ends_with(".BJ"));
        }
        if excludes.iter().any(|e| e.as_str() == "st") {
            let pool_set: BTreeSet<String> = pool.iter().cloned().collect();
            let st = self.st_set(&pool_set, day)?;
            pool.retain(|m| !st.contains(m));
        }
        if excludes.iter().any(|e| e.as_str() == "suspended") {
            let suspended = self.suspended_set(day)?;
            pool.retain(|m| !suspended.contains(m));
        }
        if let Some(years) = listed_lt_years(excludes) {
            let pool_set: BTreeSet<String> = pool.iter().cloned().collect();
            let subnew = if rank_opt.is_some() {
                // Rank pools: the daily_basic cross-section is the pool
                // authority; a stock_basic hole (real lake: 300114.SZ on
                // 20240603) means the listing age is UNPROVABLE — drop the
                // symbol conservatively (treat as sub-new) instead of
                // starving the whole query. Index pools keep the Err.
                self.subnew_set_years_excluding_unknown(&pool_set, day, years)?
            } else {
                self.subnew_set_years(&pool_set, day, years)?
            };
            pool.retain(|m| !subnew.contains(m));
        }
        if let Some(min_price) = prev_close_floor {
            let eligible = self.prev_close_eligible_set(day, min_price)?;
            pool.retain(|m| eligible.contains(m));
        }
        if let Some(rank) = rank_opt {
            let batch = daily_basic_batch.ok_or_else(|| UniverseError::Coverage {
                detail: "rank base requires loaded daily_basic batch".into(),
            })?;
            pool = self.rank_take_top_from_batch(&pool, day, &rank, &batch)?;
        }
        // Total-axis discipline: members return in axis (dictionary) order
        // regardless of the pool's internal order (rank score order).
        pool.sort();
        Ok(pool)
    }

    /// cr-204: symbols whose nominal `daily.pre_close` on `day` is finite and
    /// `>= min_price`. Missing or non-finite `pre_close` is excluded conservatively.
    fn prev_close_eligible_set(
        &self,
        day: Date,
        min_price: f64,
    ) -> Result<BTreeSet<String>, UniverseError> {
        let ymd = date_to_ymd(day);
        let path =
            partition_file(&self.hive(), "daily", "trade_date", &ymd.to_string()).map_err(|e| {
                UniverseError::Coverage {
                    detail: format!("invalid daily path: {e}"),
                }
            })?;
        let batch = read_batch(&path, "daily").map_err(|e| match &e {
            UniverseError::Coverage { .. } => UniverseError::Coverage {
                detail: format!(
                    "daily has no trade_date={ymd} partition (prev_close_lt requires the day's \
                     nominal pre_close cross-section; a pull gap is fail-closed)"
                ),
            },
            other => other.clone(),
        })?;
        let mut eligible = BTreeSet::new();
        let mut canonical_seen = BTreeSet::new();
        let mut fallback_rows: Vec<(String, f64)> = Vec::new();
        let mut selected_seen = [false; 2];
        for row in 0..batch.num_rows() {
            let Some(code) = cell_str(&batch, "ts_code", row) else {
                continue;
            };
            let Some(pre_close) = cell_f64(&batch, "pre_close", row) else {
                continue;
            };
            if !pre_close.is_finite() {
                continue;
            }
            if self.selected_numeric_code(&code) {
                if let Some(slot) = self
                    .security_code_history
                    .as_ref()
                    .and_then(|owner| owner.canonical_slot(&code))
                {
                    if selected_seen[slot] {
                        return Err(listing_error(
                            "duplicate selected daily pre_close candidate",
                        ));
                    }
                    selected_seen[slot] = true;
                }
                if self.code_change_catalog.is_some() {
                    canonical_seen.insert(code.clone());
                }
                if pre_close >= min_price {
                    eligible.insert(code);
                }
            } else if let Some(catalog) = &self.code_change_catalog
                && let Some(canonical) = catalog.fallback_target(&code, ymd)
            {
                fallback_rows.push((canonical.to_owned(), pre_close));
            }
        }
        for (canonical, pre_close) in fallback_rows {
            if !canonical_seen.contains(&canonical) && pre_close >= min_price {
                eligible.insert(canonical);
            }
        }
        Ok(eligible)
    }

    /// The day's whole-market pool (every symbol with a daily_basic row)
    /// minus the BSE (`.BJ`) — ranking universes
    /// are A-share main boards only (5341 − 249 BJ = 5092 on 20240603).
    fn rank_pool_whole_market_with_batch(
        &self,
        day: Date,
    ) -> Result<(Vec<String>, RecordBatch), UniverseError> {
        let ymd = date_to_ymd(day);
        let path = partition_file(&self.hive(), "daily_basic", "trade_date", &ymd.to_string())
            .map_err(|e| UniverseError::Coverage {
                detail: format!("invalid daily_basic path: {e}"),
            })?;
        let batch = read_batch(&path, "daily_basic").map_err(|e| {
            // Surface a missing partition as the same fail-closed family
            // the suspended layer uses (a pull gap, not an empty pool).
            match &e {
                UniverseError::Coverage { .. } => UniverseError::Coverage {
                    detail: format!(
                        "daily_basic has no trade_date={ymd} partition (rank base \
                         needs the day's cross-section; a pull gap is fail-closed)"
                    ),
                },
                other => other.clone(),
            }
        })?;
        let mut pool = Vec::with_capacity(batch.num_rows());
        let mut seen_codes: BTreeSet<String> = BTreeSet::new();
        let mut fallback_candidates: Vec<String> = Vec::new();
        let mut selected_seen = [false; 2];
        for row in 0..batch.num_rows() {
            let Some(code) = cell_str(&batch, "ts_code", row) else {
                continue;
            };
            if code.ends_with(".BJ") {
                continue;
            }
            if self.selected_numeric_code(&code) {
                if let Some(slot) = self
                    .security_code_history
                    .as_ref()
                    .and_then(|owner| owner.canonical_slot(&code))
                {
                    if selected_seen[slot] {
                        return Err(listing_error("duplicate selected daily_basic candidate"));
                    }
                    selected_seen[slot] = true;
                }
                if self.code_change_catalog.is_some() {
                    seen_codes.insert(code.clone());
                }
                pool.push(code);
            } else if let Some(catalog) = &self.code_change_catalog
                && let Some(canonical) = catalog.fallback_target(&code, ymd)
                && !canonical.ends_with(".BJ")
            {
                fallback_candidates.push(canonical.to_owned());
            }
        }
        for canonical in fallback_candidates {
            if seen_codes.insert(canonical.clone()) {
                pool.push(canonical);
            }
        }
        Ok((pool, batch))
    }

    /// Top N of the (already-excluded) pool by the rank column; ties break
    /// by ts_code lexicographic order (declared determinism).
    fn rank_take_top_from_batch(
        &self,
        pool: &[String],
        day: Date,
        rank: &RankBase,
        batch: &RecordBatch,
    ) -> Result<Vec<String>, UniverseError> {
        let n = match rank {
            RankBase::CapTop(n) | RankBase::FloatCapTop(n) | RankBase::FreeCapTop(n) => *n,
        };
        let ymd = date_to_ymd(day);
        // value = the ranking metric per symbol (null metric = unrankable,
        // drops out of the top-N contention).
        let mut scored: Vec<(f64, String)> = Vec::with_capacity(pool.len());
        let mut canonical_scored: BTreeSet<String> = BTreeSet::new();
        let mut fallback_scored: Vec<(f64, String)> = Vec::new();
        let pool_set: std::collections::BTreeSet<&str> = pool.iter().map(|s| s.as_str()).collect();
        let mut selected_seen = [false; 2];
        for row in 0..batch.num_rows() {
            let Some(code) = cell_str(batch, "ts_code", row) else {
                continue;
            };
            let (target_code, is_fallback) = if self.selected_numeric_code(&code) {
                if !pool_set.contains(code.as_str()) {
                    continue;
                }
                (code, false)
            } else if let Some(catalog) = &self.code_change_catalog
                && let Some(canonical) = catalog.fallback_target(&code, ymd)
                && pool_set.contains(canonical)
            {
                (canonical.to_owned(), true)
            } else {
                continue;
            };
            if !is_fallback
                && let Some(slot) = self
                    .security_code_history
                    .as_ref()
                    .and_then(|owner| owner.canonical_slot(&target_code))
            {
                if selected_seen[slot] {
                    return Err(listing_error(
                        "duplicate selected daily_basic rank observation",
                    ));
                }
                selected_seen[slot] = true;
            }
            let metric = match rank {
                RankBase::CapTop(_) => cell_f64(batch, "total_mv", row),
                RankBase::FloatCapTop(_) => cell_f64(batch, "circ_mv", row),
                RankBase::FreeCapTop(_) => {
                    match (
                        cell_f64(batch, "close", row),
                        cell_f64(batch, "free_share", row),
                    ) {
                        (Some(close), Some(free)) => Some(close * free),
                        _ => None,
                    }
                }
            };
            if let Some(value) = metric {
                if is_fallback {
                    fallback_scored.push((value, target_code));
                } else {
                    if self.code_change_catalog.is_some() {
                        canonical_scored.insert(target_code.clone());
                    }
                    scored.push((value, target_code));
                }
            }
        }
        for (value, canonical) in fallback_scored {
            if canonical_scored.insert(canonical.clone()) {
                scored.push((value, canonical));
            }
        }
        // Sort by (metric DESC, code ASC) — the declared tie-break.
        scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        Ok(scored.into_iter().take(n).map(|(_, code)| code).collect())
    }

    /// The listed_lt layer over a RANK pool: unprovable listing age
    /// (stock_basic hole) excludes conservatively instead of erroring —
    /// ONLY the missing-symbol Coverage; every other failure propagates.
    fn subnew_set_years_excluding_unknown(
        &self,
        candidates: &BTreeSet<String>,
        day: Date,
        years: i32,
    ) -> Result<BTreeSet<String>, UniverseError> {
        if let Some(context) = &self.listing_context {
            return context.subnew(candidates, day, years);
        }
        match self.subnew_set_years(candidates, day, years) {
            Ok(set) => Ok(set),
            Err(UniverseError::Coverage { detail })
                if detail.contains("missing from stock_basic") =>
            {
                // Re-derive the sub-new set with the holes treated as
                // sub-new (unprovable age ⇒ conservatively excluded).
                let batch = self.stock_basic()?;
                let mut listed: BTreeMap<String, Option<i64>> = BTreeMap::new();
                for row in 0..batch.num_rows() {
                    if let Some(code) = cell_str(&batch, "ts_code", row) {
                        listed.insert(code, cell_i64(&batch, "list_date", row));
                    }
                }
                let mut subnew = BTreeSet::new();
                for code in candidates {
                    let entry = listed.get(code);
                    let sub = match entry {
                        None | Some(None) => true, // the hole: unprovable age
                        Some(Some(list_ymd)) => ymd_to_date(*list_ymd)
                            .and_then(|ld| add_civil_years(ld, years))
                            .is_some_and(|threshold| day < threshold),
                    };
                    if sub {
                        subnew.insert(code.clone());
                    }
                }
                Ok(subnew)
            }
            Err(e) => Err(e),
        }
    }

    /// cr-065: sub-new with a parameterized year count (the `1y` form
    /// keeps its behavior; 2y = the default quickstart shape).
    fn subnew_set_years(
        &self,
        candidates: &BTreeSet<String>,
        day: Date,
        years: i32,
    ) -> Result<BTreeSet<String>, UniverseError> {
        if let Some(context) = &self.listing_context {
            return context.subnew(candidates, day, years);
        }
        let batch = self.stock_basic()?;
        let mut listed: BTreeMap<String, Option<i64>> = BTreeMap::new();
        for row in 0..batch.num_rows() {
            if let Some(code) = cell_str(&batch, "ts_code", row) {
                listed.insert(code, cell_i64(&batch, "list_date", row));
            }
        }
        let mut missing = Vec::new();
        let mut subnew = BTreeSet::new();
        for code in candidates {
            match listed.get(code) {
                None => missing.push(code.clone()),
                Some(None) => missing.push(format!("{code}(list_date null)")),
                Some(Some(list_ymd)) => {
                    if let Some(list_date) = ymd_to_date(*list_ymd)
                        && let Some(threshold) = add_civil_years(list_date, years)
                        && day < threshold
                    {
                        subnew.insert(code.clone());
                    }
                }
            }
        }
        if !missing.is_empty() {
            return Err(UniverseError::Coverage {
                detail: format!("rank pool symbols missing from stock_basic: {missing:?}"),
            });
        }
        Ok(subnew)
    }

    /// Define-time ingredient provenance: per-table (rows/extents)
    /// fingerprints. Documentation of what was seen, not a hard gate.
    /// cr-064 (B10-7): per-day participation mask over a date axis — the
    /// eval-layer consumption of I-54's pure projection (one members()
    /// call per unique date; revision-segment batching is a scale
    /// optimization, deferred with the m-7 partition-pushdown family).
    pub fn participation(
        &self,
        base: &str,
        excludes: &[String],
        dates: &[Date],
    ) -> Result<Vec<(Date, std::collections::BTreeSet<String>)>, UniverseError> {
        self.participation_bounded(base, excludes, dates, Some(1))
    }

    /// Parallel participation mask resolution bounded by `max_threads`.
    /// Pre-warms shared organ metadata once, then resolves unique trading days
    /// in parallel and reassembles results in exact caller date order.
    pub fn participation_bounded(
        &self,
        base: &str,
        excludes: &[String],
        dates: &[Date],
        max_threads: Option<usize>,
    ) -> Result<Vec<(Date, std::collections::BTreeSet<String>)>, UniverseError> {
        let mut unique: Vec<Date> = Vec::new();
        let mut seen_days: std::collections::HashSet<Date> = std::collections::HashSet::new();
        for &day in dates {
            if seen_days.insert(day) {
                unique.push(day);
            }
        }
        let threads = max_threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            })
            .clamp(1, unique.len().max(1));
        if threads <= 1 || unique.len() <= 1 {
            let mut seen: std::collections::HashMap<Date, std::collections::BTreeSet<String>> =
                std::collections::HashMap::with_capacity(unique.len());
            for day in unique {
                let members: std::collections::BTreeSet<String> =
                    self.members(base, excludes, day)?.into_iter().collect();
                seen.insert(day, members);
            }
            return Ok(dates.iter().map(|d| (*d, seen[d].clone())).collect());
        }
        // Pre-warm shared immutable caches on the main thread before fanning out.
        let _ = self.trade_cal()?;
        if excludes
            .iter()
            .any(|e| e == "st" || e.starts_with("listed_lt:"))
        {
            let _ = self.stock_basic()?;
            let _ = self.delist_map()?;
        }
        if parse_rank_base(base).is_none()
            && let Some(&first_day) = unique.first()
        {
            let _ = self.index_members(base, first_day);
        }
        use rayon::prelude::*;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| UniverseError::Coverage {
                detail: format!("participation worker pool build failed: {e}"),
            })?;
        let computed: Result<Vec<(Date, std::collections::BTreeSet<String>)>, UniverseError> = pool
            .install(|| {
                unique
                    .par_iter()
                    .map(|&day| {
                        let members: std::collections::BTreeSet<String> =
                            self.members(base, excludes, day)?.into_iter().collect();
                        Ok((day, members))
                    })
                    .collect()
            });
        let seen: std::collections::HashMap<Date, std::collections::BTreeSet<String>> =
            computed?.into_iter().collect();
        Ok(dates.iter().map(|d| (*d, seen[d].clone())).collect())
    }

    /// cr-064 (B10-7): the mask fingerprint — hash over the definition,
    /// the axis, and the per-day member sets (same lake + same definition
    /// ⇒ same fingerprint; any drift is detectable).
    pub fn participation_fingerprint(
        base: &str,
        excludes: &[String],
        mask: &[(Date, std::collections::BTreeSet<String>)],
    ) -> String {
        Self::participation_fingerprint_rows(
            base,
            excludes,
            mask.iter()
                .map(|(day, members)| (*day, members.iter().map(String::as_str))),
        )
    }

    pub fn participation_fingerprint_rows<'a, I, M>(
        base: &str,
        excludes: &[String],
        mask: I,
    ) -> String
    where
        I: IntoIterator<Item = (Date, M)>,
        M: IntoIterator<Item = &'a str>,
    {
        let mut hasher = Sha256Hasher::new();
        let mut count = 0;
        hasher.update(base.as_bytes());
        for e in excludes {
            hasher.update(b"|x:");
            hasher.update(e.as_bytes());
        }
        for (day, members) in mask {
            count += 1;
            hasher.update(format!("|d:{}", day.days()).as_bytes());
            for symbol in members {
                hasher.update(b"m:");
                hasher.update(symbol.as_bytes());
            }
        }
        format!("n={count}:h={}", hasher.finalize_hex())
    }

    pub fn ingredient_fingerprints(
        &self,
        base: &str,
    ) -> Result<BTreeMap<String, String>, UniverseError> {
        let mut out = BTreeMap::new();
        if let Some(context) = self.code_history_snapshot()? {
            out.insert(
                "security_code_history".into(),
                context.content_fingerprint().to_owned(),
            );
        }
        let stock_basic = self.stock_basic()?;
        out.insert(
            "stock_basic".to_string(),
            format!("rows={}", stock_basic.num_rows()),
        );
        let cal = self.trade_cal()?;
        out.insert("trade_cal".to_string(), format!("rows={}", cal.num_rows()));
        // cr-065: rank bases fingerprint the daily_basic cross-section
        // extent instead of an index_weight file.
        let (iw_path, what) = if parse_rank_base(base).is_some() {
            (self.hive().join("daily_basic"), "daily_basic/".to_string())
        } else {
            (
                self.root
                    .join("index_weight")
                    .join(format!("{base}.parquet")),
                format!("index_weight/{base}"),
            )
        };
        if parse_rank_base(base).is_some() {
            // Rank bases: extent only (daily_basic tree row count via the
            // footer-only scanner); no index revision scan applies.
            let count_hive_rows = |root_dir: &Path, label: &str| -> Result<u64, UniverseError> {
                let mut total = 0u64;
                if !root_dir.is_dir() {
                    return Ok(0);
                }
                let day_entries =
                    std::fs::read_dir(root_dir).map_err(|e| UniverseError::IngredientMissing {
                        what: format!("{label} directory read failed: {e}"),
                        path: root_dir.to_path_buf(),
                    })?;
                for entry in day_entries {
                    let entry = entry.map_err(|e| UniverseError::IngredientMissing {
                        what: format!("{label} directory entry failed: {e}"),
                        path: root_dir.to_path_buf(),
                    })?;
                    let day_dir = entry.path();
                    if !day_dir.is_dir() {
                        continue;
                    }
                    let file_entries = std::fs::read_dir(&day_dir).map_err(|e| {
                        UniverseError::IngredientMissing {
                            what: format!("{label} partition read failed: {e}"),
                            path: day_dir.clone(),
                        }
                    })?;
                    for f in file_entries {
                        let f = f.map_err(|e| UniverseError::IngredientMissing {
                            what: format!("{label} partition entry failed: {e}"),
                            path: day_dir.clone(),
                        })?;
                        let p = f.path();
                        if p.extension().and_then(|e| e.to_str()) == Some("parquet")
                            && let Ok(n) = count_rows(&p)
                        {
                            total += n;
                        }
                    }
                }
                Ok(total)
            };
            let rows = count_hive_rows(&iw_path, "daily_basic")?;
            out.insert("daily_basic".to_string(), format!("rows={rows}"));
            let daily_path = self.hive().join("daily");
            if daily_path.is_dir() {
                let daily_rows = count_hive_rows(&daily_path, "daily")?;
                out.insert("daily".to_string(), format!("rows={daily_rows}"));
            }
            return Ok(out);
        }
        let iw = read_batch(&iw_path, &what)?;
        let mut iw_max: Option<i64> = None;
        for row in 0..iw.num_rows() {
            if let Some(d) = cell_i64(&iw, "trade_date", row) {
                iw_max = Some(iw_max.map_or(d, |m: i64| m.max(d)));
            }
        }
        out.insert(
            format!("index_weight/{base}"),
            format!(
                "rows={}:max_trade_date={}",
                iw.num_rows(),
                iw_max.unwrap_or(0)
            ),
        );
        // namechange = 5.8k per-symbol files; footer-only row counts.
        let nc_dir = self.root.join("namechange");
        let mut nc_files = 0u64;
        let mut nc_rows = 0u64;
        if nc_dir.is_dir() {
            for entry in std::fs::read_dir(&nc_dir)
                .map_err(|e| UniverseError::Coverage {
                    detail: format!("namechange scan failed: {e}"),
                })?
                .flatten()
            {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("parquet") {
                    nc_files += 1;
                    nc_rows += count_rows(&p).map_err(|e| UniverseError::Coverage {
                        detail: format!("namechange footer read failed: {e:?}"),
                    })?;
                }
            }
        }
        out.insert(
            "namechange".to_string(),
            format!("files={nc_files}:rows={nc_rows}"),
        );
        let sd_dir = self.hive().join("suspend_d");
        let sd_parts = std::fs::read_dir(&sd_dir).map(|rd| rd.count()).unwrap_or(0);
        out.insert("suspend_d".to_string(), format!("partitions={sd_parts}"));
        Ok(out)
    }
}

pub(crate) trait UniverseEnvImpl {
    fn universe_lake_as_of_impl(
        &self,
        inclusive_as_of: Option<alfars_core::time::Timestamp>,
    ) -> Result<UniverseLake, crate::DataError>;
}

impl UniverseEnvImpl for crate::AssembledDataEnv {
    fn universe_lake_as_of_impl(
        &self,
        inclusive_as_of: Option<alfars_core::time::Timestamp>,
    ) -> Result<UniverseLake, crate::DataError> {
        let calendar = self.bound_calendar()?;
        let source = calendar.lineage().source();
        let root = self
            .tushare_roots
            .get(source)
            .ok_or_else(|| crate::DataError::Contract {
                detail: format!(
                    "config: universe calendar source {source:?} is not a configured Tushare lake"
                ),
            })?;
        UniverseLake::from_root(root.into())
            .with_code_change_catalog(self.code_change_catalog(source).cloned())
            .with_security_code_history(
                self.security_code_history(source).cloned(),
                inclusive_as_of,
            )
            .map_err(|error| crate::DataError::Contract {
                detail: format!("config: {error}"),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real-lake anchor root: `ALFARS_TEST_TUSHARE_ROOT` > TushareConfig
    /// default chain. No synthetic fallback (real-data discipline).
    fn lake() -> UniverseLake {
        match std::env::var("ALFARS_TEST_TUSHARE_ROOT") {
            Ok(root) => UniverseLake::from_root(PathBuf::from(root)),
            Err(_) => UniverseLake::from_config_root().expect("tushare lake reachable"),
        }
    }

    fn day(y: i32, m: u8, d: u8) -> Date {
        Date::from_civil(y, m, d).expect("valid civil date")
    }

    #[test]
    fn opt_neutral_pit_malformed_dates_reject() {
        use arrow::array::{ArrayRef, Int64Array};

        let invalid: ArrayRef = std::sync::Arc::new(Int64Array::from(vec![Some(20_240_230)]));
        let batch = RecordBatch::try_from_iter(vec![("in_date", invalid)])
            .expect("well-shaped malformed PIT row");
        assert!(matches!(
            cell_date_ymd(&batch, "in_date", 0),
            Err(UniverseError::Coverage { .. })
        ));
        assert!(matches!(
            cell_date_ymd(&batch, "out_date", 0),
            Err(UniverseError::Coverage { .. })
        ));
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn universe_axis_total_sorted_real_lake() {
        let axis = lake().axis().expect("axis");
        assert!(
            axis.len() > 5000,
            "total supply incl. delisted: {}",
            axis.len()
        );
        assert!(axis.windows(2).all(|w| w[0] < w[1]), "sorted, unique");
    }

    #[test]
    fn universe_base_resolution_closed_vocabulary() {
        use arrow::array::StringArray;
        use arrow::datatypes::{DataType, Field, Schema};

        let dir = tempfile::tempdir().unwrap();
        let index_basic = RecordBatch::try_new(
            std::sync::Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("name", DataType::Utf8, false),
                Field::new("market", DataType::Utf8, false),
            ])),
            vec![
                std::sync::Arc::new(StringArray::from(vec!["000300.SH", "399300.SZ"])),
                std::sync::Arc::new(StringArray::from(vec!["沪深300", "沪深300"])),
                std::sync::Arc::new(StringArray::from(vec!["SSE", "SZSE"])),
            ],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &dir.path().join("hive/index_basic/index_basic.parquet"),
            &index_basic,
        )
        .unwrap();
        let lake = UniverseLake::from_root(dir.path().to_path_buf());
        assert_eq!(lake.resolve_base("hs300").unwrap(), "000300.SH");
        assert_eq!(lake.resolve_base("000905.SH").unwrap(), "000905.SH");
        assert_eq!(lake.resolve_base("沪深300").unwrap(), "000300.SH");
        assert!(matches!(
            lake.resolve_base("nope"),
            Err(UniverseError::Vocabulary { .. })
        ));
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn universe_members_hs300_real_count_deterministic() {
        // External anchor: CSI publishes 沪深300 as exactly 300 constituents
        // (csindex.com.cn, index code 000300) — base-only membership must
        // equal 300 at any revision date.
        let lake = lake();
        let d = day(2024, 6, 3);
        let m1 = lake.members("000300.SH", &[], d).expect("members");
        let m2 = lake
            .members("000300.SH", &[], d)
            .expect("members (re-query)");
        assert_eq!(m1, m2, "deterministic PIT lookup");
        assert_eq!(m1.len(), 300, "CSI official constituent count");
        assert!(m1.windows(2).all(|w| w[0] < w[1]), "axis order");
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn universe_members_excludes_apply_real_lake() {
        // 2018-06-01 is a probed date where all three exclusions bite on
        // real hs300 membership (stock_st ∩ hs300 = 2, suspended = 15,
        // sub-new = 1 — recomputed from the lake on 2026-08-16; the clean
        // dates like 2024-06-03 exclude nothing and prove nothing).
        let lake = lake();
        let d = day(2018, 6, 1);
        let base = lake.members("000300.SH", &[], d).unwrap();
        let filtered = lake
            .members(
                "000300.SH",
                &["st", "suspended", "listed_lt:1y"].map(String::from),
                d,
            )
            .unwrap();
        assert!(
            filtered.len() < base.len(),
            "exclusions remove real members (base {}, filtered {})",
            base.len(),
            filtered.len()
        );
        // Layer-exact assertions (each layer pinned independently — the
        // sum-only form let the 7-digit date-bound bug slip through):
        // probed 2018-06-01 — ST∩hs300 = 2, suspended∩hs300 = 15,
        // sub-new∩hs300 = 1 (recomputed from the lake 2026-08-16).
        let st_only = lake
            .members("000300.SH", &["st".to_string()], d)
            .unwrap()
            .len();
        let susp_only = lake
            .members("000300.SH", &["suspended".to_string()], d)
            .unwrap()
            .len();
        let subnew_only = lake
            .members("000300.SH", &["listed_lt:1y".to_string()], d)
            .unwrap()
            .len();
        assert_eq!(st_only, 300 - 2, "ST layer removes exactly 2");
        assert_eq!(susp_only, 300 - 15, "suspended layer removes exactly 15");
        assert_eq!(subnew_only, 300 - 1, "sub-new layer removes exactly 1");
        // Suspended members must be exactly absent: recompute from the
        // partition rows (recompute, don't recite).
        let suspended = lake.suspended_set(d).unwrap();
        assert!(
            !suspended.is_empty(),
            "probe premise: real suspensions exist"
        );
        for code in &filtered {
            assert!(
                !suspended.contains(code),
                "suspended {code} survived the filter"
            );
        }
        let base_set: BTreeSet<String> = base.into_iter().collect();
        assert!(filtered.iter().all(|c| base_set.contains(c)));
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn universe_members_trading_day_and_coverage_fail_closed() {
        let lake = lake();
        assert!(matches!(
            lake.members("000300.SH", &[], day(2024, 6, 8)),
            Err(UniverseError::NotTradingDay { .. })
        ));
        assert!(matches!(
            lake.members("000300.SH", &["bad".to_string()], day(2024, 6, 3)),
            Err(UniverseError::Vocabulary { .. })
        ));
        assert!(matches!(
            lake.members("000300.SH", &[], day(1998, 1, 5)),
            Err(UniverseError::Coverage { .. })
        ));
    }

    /// cr-065: cap_top(4000) exclude-first on the real lake — count == 4000
    /// (pool 20240603 = 5341 − excludes ≈ 4702 ≥ 4000) and the member set
    /// matches an independent pyarrow recomputation bit-for-bit (arrow-cpp
    /// vs arrow-rs: the external correctness form).
    /// cr-065: a missing daily_basic partition = fail-closed Coverage (a
    /// pull gap, not an empty pool). Constructed via a fixture root
    /// (ALFARS_TEST_TUSHARE_ROOT-style copy) with the probe partition
    /// deleted — the real lake has 0 gaps (8705/8705).
    #[test]
    fn universe_rank_base_missing_partition_fail_closed() {
        use arrow::array::{Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};

        let fixture = tempfile::tempdir().unwrap();
        let trade_cal = RecordBatch::try_new(
            std::sync::Arc::new(Schema::new(vec![
                Field::new("cal_date", DataType::Int64, false),
                Field::new("is_open", DataType::Int64, false),
            ])),
            vec![
                std::sync::Arc::new(Int64Array::from(vec![20_240_603])),
                std::sync::Arc::new(Int64Array::from(vec![1])),
            ],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &fixture.path().join("hive/trade_cal/trade_cal.parquet"),
            &trade_cal,
        )
        .unwrap();
        let stock_basic = RecordBatch::try_new(
            std::sync::Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("list_date", DataType::Int64, false),
            ])),
            vec![
                std::sync::Arc::new(StringArray::from(vec!["000001.SZ"])),
                std::sync::Arc::new(Int64Array::from(vec![19_910_403])),
            ],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &fixture.path().join("hive/stock_basic/stock_basic.parquet"),
            &stock_basic,
        )
        .unwrap();
        let lake = UniverseLake::from_root(fixture.path().to_path_buf());
        let err = lake
            .members("cap_top(400)", &[], day(2024, 6, 3))
            .expect_err("missing partition must fail closed");
        let text = format!("{err:?}");
        // Either the remapped Coverage ("pull gap is fail-closed") or the
        // raw IngredientMissing naming the daily_basic path — both are
        // fail-closed forms that identify the missing cross-section.
        assert!(
            text.contains("daily_basic"),
            "error must name the missing cross-section, got {text}"
        );
        assert!(
            text.contains("fail-closed") || text.contains("IngredientMissing"),
            "error must be a fail-closed variant, got {text}"
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn universe_cap_top_4000_real_data() {
        let lake = UniverseLake::from_config_root().expect("organ");
        let day = day(2024, 6, 3);
        let excludes = [
            "st".to_string(),
            "suspended".to_string(),
            "listed_lt:2y".to_string(),
        ];
        let members = lake
            .members("cap_top(4000)", &excludes, day)
            .expect("cap_top(4000) membership");
        assert_eq!(members.len(), 4000, "pool >= N ⇒ exactly N members");
        assert_eq!(members, {
            let mut sorted = members.clone();
            sorted.sort();
            sorted
        });
    }

    /// cr-065: float/free variants share the exclude-first pipeline and
    /// the declared tie-break; free uses the derived close × free_share
    /// metric (NO free <= circ assertion — the lake has 214/5341 rows the
    /// other way, free_share basis).
    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn universe_free_float_cap_top_real_data() {
        let lake = UniverseLake::from_config_root().expect("organ");
        let day = day(2024, 6, 3);
        let excludes = ["st".to_string()];
        for base in ["float_cap_top(3000)", "free_cap_top(3000)"] {
            let members = lake
                .members(base, &excludes, day)
                .unwrap_or_else(|e| panic!("{base} membership: {e:?}"));
            assert_eq!(members.len(), 3000, "{base}: pool >= N ⇒ N members");
        }
        // Different metrics ⇒ (almost surely) different top sets.
        let float_set: std::collections::BTreeSet<String> = lake
            .members("float_cap_top(3000)", &excludes, day)
            .unwrap()
            .into_iter()
            .collect();
        let free_set: std::collections::BTreeSet<String> = lake
            .members("free_cap_top(3000)", &excludes, day)
            .unwrap()
            .into_iter()
            .collect();
        assert_ne!(float_set, free_set, "circ_mv and close×free_share diverge");
    }

    /// cr-065: listed_lt:2y boundary — a symbol listed exactly 2 civil
    /// years before the probe day ENTERS (day >= list_date + 2y); the
    /// parameterized family keeps 1y behavior (regression via the
    /// existing cr-061 sub-new anchors).
    #[test]
    fn universe_listed_lt_2y_boundary() {
        use arrow::array::{Float64Array, Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};

        let dir = tempfile::tempdir().unwrap();
        let trade_cal = RecordBatch::try_new(
            std::sync::Arc::new(Schema::new(vec![
                Field::new("cal_date", DataType::Int64, false),
                Field::new("is_open", DataType::Int64, false),
            ])),
            vec![
                std::sync::Arc::new(Int64Array::from(vec![20_240_603])),
                std::sync::Arc::new(Int64Array::from(vec![1])),
            ],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &dir.path().join("hive/trade_cal/trade_cal.parquet"),
            &trade_cal,
        )
        .unwrap();
        let stock_basic = RecordBatch::try_new(
            std::sync::Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("list_date", DataType::Int64, false),
            ])),
            vec![
                std::sync::Arc::new(StringArray::from(vec!["000001.SZ", "301234.SZ"])),
                std::sync::Arc::new(Int64Array::from(vec![19_910_403, 20_230_601])),
            ],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &dir.path().join("hive/stock_basic/stock_basic.parquet"),
            &stock_basic,
        )
        .unwrap();
        let daily_basic = RecordBatch::try_new(
            std::sync::Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("total_mv", DataType::Float64, false),
            ])),
            vec![
                std::sync::Arc::new(StringArray::from(vec!["000001.SZ", "301234.SZ"])),
                std::sync::Arc::new(Float64Array::from(vec![200_000.0, 100_000.0])),
            ],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &dir.path()
                .join("hive/daily_basic/trade_date=20240603/20240603.parquet"),
            &daily_basic,
        )
        .unwrap();
        let lake = UniverseLake::from_root(dir.path().to_path_buf());
        let day_2024 = day(2024, 6, 3);
        let inside = lake
            .members("cap_top(50)", &["listed_lt:2y".to_string()], day_2024)
            .expect("2y membership");
        let no_rule = lake
            .members("cap_top(50)", &[], day_2024)
            .expect("no-exclude membership");
        assert_eq!(no_rule, vec!["000001.SZ", "301234.SZ"]);
        assert_eq!(inside, vec!["000001.SZ"]);
        // Vocabulary: parameterized family accepted, garbage rejected.
        assert!(super::exclude_is_valid("listed_lt:2y"));
        assert!(super::exclude_is_valid("listed_lt:1y"));
        assert!(!super::exclude_is_valid("listed_lt:y"));
        assert!(!super::exclude_is_valid("listed_lt:0y"));
    }

    #[test]
    fn static_list_universe_rejected_as_timeline_guidance() {
        let dir = tempfile::tempdir().unwrap();
        let lake = UniverseLake::from_root(dir.path().to_path_buf());
        for list_form in ["600731.SH,000001.SZ", "600731.SH 000001.SZ"] {
            let err = lake
                .members(list_form, &[], Date::from_days(19000))
                .expect_err("static list bases must be rejected");
            let text = format!("{err:?}");
            assert!(
                text.contains("static symbol list") && text.contains("TIMELINE"),
                "rejection must carry timeline guidance, got {text}"
            );
        }
    }

    #[test]
    fn universe_missing_namechange_file_means_no_records() {
        use arrow::array::{Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};

        let dir = tempfile::tempdir().unwrap();
        let stock_basic = RecordBatch::try_new(
            std::sync::Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("list_date", DataType::Int64, false),
                Field::new("delist_date", DataType::Int64, true),
            ])),
            vec![
                std::sync::Arc::new(StringArray::from(vec!["000001.SZ"])),
                std::sync::Arc::new(Int64Array::from(vec![19_910_403])),
                std::sync::Arc::new(Int64Array::from(vec![None])),
            ],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &dir.path().join("hive/stock_basic/stock_basic.parquet"),
            &stock_basic,
        )
        .unwrap();
        let lake = UniverseLake::from_root(dir.path().to_path_buf());
        let candidates: BTreeSet<String> = ["T999999.SH".to_string()].into_iter().collect();
        let st = lake.st_set(&candidates, day(2024, 6, 3)).unwrap();
        assert!(st.is_empty(), "absent file = no records, not ST");
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn universe_st_namechange_vs_stock_st_overlap_agree() {
        // 2016+ overlap cross-check: the namechange authority and the
        // stock_st table must agree on ST status for symbols both cover
        // (independent Tushare tables, real data). stock_st is partitioned
        // by trade_date; the date rides the partition key, not the rows.
        // 2018-06-01 is a probed date with real ST members in hs300
        // ({600074.SH, 600871.SH} — both tables, recomputed 2026-08-16).
        let lake = lake();
        let d = day(2018, 6, 1);
        let base: BTreeSet<String> = lake
            .members("000300.SH", &[], d)
            .unwrap()
            .into_iter()
            .collect();
        let st = lake.st_set(&base, d).unwrap();
        let ymd = date_to_ymd(d).to_string();
        let batch = read_batch(
            &partition_file(&lake.hive(), "stock_st", "trade_date", &ymd).unwrap(),
            "stock_st partition",
        )
        .expect("stock_st partition");
        let mut stock_st: BTreeSet<String> = BTreeSet::new();
        for row in 0..batch.num_rows() {
            if let Some(code) = cell_str(&batch, "ts_code", row) {
                stock_st.insert(code);
            }
        }
        let in_axis: BTreeSet<String> = stock_st.intersection(&base).cloned().collect();
        assert_eq!(st, in_axis, "two independent tables agree on ST set");
        assert!(!st.is_empty(), "real ST members exist at {ymd}");
    }

    #[test]
    fn cr204_exclude_vocab_bse_and_prev_close_lt_validation() {
        assert!(super::exclude_is_valid("bse"));
        assert!(super::exclude_is_valid("prev_close_lt:4"));
        assert!(super::exclude_is_valid("prev_close_lt:4.5"));
        assert!(super::exclude_is_valid("prev_close_lt:0.01"));
        assert!(!super::exclude_is_valid("prev_close_lt:"));
        assert!(!super::exclude_is_valid("prev_close_lt:0"));
        assert!(!super::exclude_is_valid("prev_close_lt:0.0"));
        assert!(!super::exclude_is_valid("prev_close_lt:-4"));
        assert!(!super::exclude_is_valid("prev_close_lt:NaN"));
        assert!(!super::exclude_is_valid("prev_close_lt:inf"));
        assert!(!super::exclude_is_valid("prev_close_lt:4."));
        assert!(!super::exclude_is_valid("prev_close_lt:.5"));
        assert!(!super::exclude_is_valid("prev_close_lt:4y"));
        assert!(
            super::prev_close_lt_threshold(&["prev_close_lt:4".into(), "prev_close_lt:5".into(),])
                .is_err()
        );
        assert_eq!(
            super::prev_close_lt_threshold(&["st".into(), "prev_close_lt:4".into(), "bse".into(),])
                .unwrap(),
            Some(4.0)
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn cr204_prev_close_lt_and_parallel_participation_real_lake() {
        let lake = lake();
        let days = [day(2024, 6, 3), day(2024, 6, 4), day(2024, 6, 5)];
        let base_ex: Vec<String> = ["st", "suspended", "listed_lt:2y"]
            .into_iter()
            .map(String::from)
            .collect();
        let cr204_ex: Vec<String> = ["st", "suspended", "listed_lt:2y", "bse", "prev_close_lt:4"]
            .into_iter()
            .map(String::from)
            .collect();

        let seq = lake
            .participation("free_cap_top(4000)", &cr204_ex, &days)
            .expect("sequential participation");
        let par = lake
            .participation_bounded("free_cap_top(4000)", &cr204_ex, &days, Some(3))
            .expect("parallel participation");
        assert_eq!(
            seq, par,
            "parallel participation must match sequential identically"
        );

        // Verify no .BJ symbols and every retained symbol has daily.pre_close >= 4.0.
        let (d0, ref m0) = seq[0];
        assert!(!m0.is_empty());
        assert!(m0.iter().all(|s| !s.ends_with(".BJ")));
        let ymd = date_to_ymd(d0).to_string();
        let batch = read_batch(
            &partition_file(&lake.hive(), "daily", "trade_date", &ymd).unwrap(),
            "daily",
        )
        .expect("daily partition");
        let mut pre_closes = BTreeMap::new();
        for row in 0..batch.num_rows() {
            if let (Some(c), Some(p)) = (
                cell_str(&batch, "ts_code", row),
                cell_f64(&batch, "pre_close", row),
            ) {
                pre_closes.insert(c, p);
            }
        }
        for sym in m0 {
            let pc = pre_closes.get(sym).copied().unwrap_or(f64::NAN);
            assert!(
                pc >= 4.0,
                "retained member {sym} on {ymd} must have pre_close >= 4.0, got {pc}"
            );
        }
        // Excluding low-price names before top4000 must remove at least one real stock vs base.
        let m_base: BTreeSet<String> = lake
            .members("free_cap_top(4000)", &base_ex, d0)
            .expect("base members")
            .into_iter()
            .collect();
        assert_ne!(
            m0, &m_base,
            "prev_close_lt:4 must filter real low-price stocks on {ymd}"
        );
    }
}
