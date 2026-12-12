//! Zero-disk sidecar table attachment and physical future-truncation cloning
//! over retained in-memory session state (`ADR-020` Stage 2, Cluster #1).

use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::NaiveDate;

use alfars_data::panel::dataspec::{
    DataTable, TableSource, left_join_sidecar_table, load_calendar_dates,
};
use alfars_strat::StratError;

use super::lab::AlfarsLab;
use super::state::{
    DataSpecOrigin, InMemoryLabState, compute_effective_data_range, filter_table_by_date_bounds,
};
use crate::data::dataspec::{DirectLabOptions, data_err};
use crate::error::LabError;

impl InMemoryLabState {
    /// Physically truncate this in-memory table snapshot to `date <= t_star` completely
    /// in memory (zero temp Parquet files), re-discovering symbols solely from `<= t_star`
    /// rows and truncating calendar dates to `<= t_star` while preserving `full_calendar_days`
    /// (`AF-066`).
    pub(crate) fn clone_truncated_lab(
        &self,
        t_star: NaiveDate,
    ) -> Result<(AlfarsLab, Option<(NaiveDate, NaiveDate)>), LabError> {
        let trunc_table = filter_table_by_date_bounds(
            (*self.table).clone(),
            &self.physical_date_col,
            None,
            Some(t_star),
        );
        if trunc_table.is_empty() {
            return Err(LabError::Strat(StratError::InvalidRequest {
                detail: format!("physical truncation at {t_star} produced 0 rows"),
            }));
        }

        let mut trunc_opts = self.env_opts.clone();
        // Re-discover symbols solely from rows <= t_star (zero future-symbol leakage).
        trunc_opts.symbols = None;
        trunc_opts.precomputed_symbols = None;
        trunc_opts.cutoff = Some(t_star);

        // Physically truncate calendar to <= t_star as well.
        if let Some(ref cal_path) = trunc_opts.calendar_source {
            let cal_src = TableSource::new(cal_path);
            let cal_dates = load_calendar_dates(&cal_src, Some(t_star)).map_err(data_err)?;
            trunc_opts.calendar_source = None;
            trunc_opts.calendar_dates = Some(cal_dates);
        } else if let Some(ref cal_dates) = trunc_opts.calendar_dates {
            trunc_opts.calendar_dates =
                Some(cal_dates.iter().copied().filter(|&d| d <= t_star).collect());
        }

        let mut built = AlfarsLab::from_data_table(
            trunc_table,
            DirectLabOptions {
                env_opts: trunc_opts.clone(),
                data_range: None,
            },
        )?;

        if self.full_calendar_days.is_some() {
            built
                .lab
                .set_static_calendar_days(self.full_calendar_days.clone());
        }

        let eff_session_range = compute_effective_data_range(
            &built.table,
            &built.meta.physical_date_col,
            None,
            Some(t_star),
        );
        let new_state = InMemoryLabState {
            table: built.table,
            table_generation: 0,
            env_opts: trunc_opts,
            physical_date_col: built.meta.physical_date_col,
            physical_symbol_col: built.meta.physical_symbol_col,
            full_calendar_days: self.full_calendar_days.clone(),
        };
        built.lab.set_in_memory_state(new_state);
        Ok((built.lab, eff_session_range))
    }
}

impl DataSpecOrigin {
    /// Re-materialize this `DataSpec` origin at physical truncation date `t_star`
    /// completely in memory without touching any cache directory.
    pub(crate) fn clone_truncated_lab(
        &self,
        t_star: NaiveDate,
    ) -> Result<(AlfarsLab, Option<(NaiveDate, NaiveDate)>), LabError> {
        let (built, _, _, _) = AlfarsLab::from_data_spec_direct(
            &self.spec,
            Some(t_star),
            self.warmup_start,
            None,
            None,
            &self.market,
            &self.scope,
        )?;
        let eff_range = built.lab.data_range().and_then(|dr| {
            let s = NaiveDate::try_from(dr.start()).ok()?;
            let e = NaiveDate::try_from(dr.end()).ok()?;
            Some((s, e))
        });
        Ok((built.lab, eff_range))
    }
}

impl AlfarsLab {
    /// Attach or replace retained in-memory table state for zero-disk sidecar joins
    /// and physical future-truncation audits.
    pub fn set_in_memory_state(&mut self, state: InMemoryLabState) {
        self.in_memory_state = Some(state);
    }

    /// Inspect retained in-memory table state if this Lab was direct-booted.
    pub fn in_memory_state(&self) -> Option<&InMemoryLabState> {
        self.in_memory_state.as_ref()
    }

    pub(crate) fn data_spec_origin(&self) -> Option<&DataSpecOrigin> {
        self.data_spec_origin.as_ref()
    }

    /// Left-join `side_table` onto the retained in-memory primary table, update `env_opts`
    /// (`custom_fields`, `fields`, `rename`, `allow_custom_fields`), increment `table_generation`,
    /// rebind `self.data_env`, and return the attached column names.
    pub fn attach_sidecar_table(
        &mut self,
        side_table: &DataTable,
        on: &[String],
        fields: Option<&[String]>,
        aliases: Option<&BTreeMap<String, String>>,
    ) -> Result<Vec<String>, LabError> {
        self.ensure_open()?;
        let (joined, attached_cols, new_opts) = {
            let st = self.in_memory_state.as_ref().ok_or_else(|| {
                LabError::Internal(
                    "lab.data.attach() requires a Lab built via AlfarsLab.from_parquet(...) or AlfarsLab.from_dataframe(...)"
                        .into(),
                )
            })?;

            let (joined, attached_cols) =
                left_join_sidecar_table(&st.table, side_table, on, fields, aliases)
                    .map_err(data_err)?;

            let mut new_opts = st.env_opts.clone();
            if !new_opts.allow_custom_fields {
                let mut merged = new_opts.custom_fields.clone().unwrap_or_default();
                for c in &attached_cols {
                    if !merged.contains(c) {
                        merged.push(c.clone());
                    }
                }
                new_opts.custom_fields = Some(merged);
            }
            if let Some(ref mut flds) = new_opts.fields {
                for c in &attached_cols {
                    if !flds.contains(c) {
                        flds.push(c.clone());
                    }
                }
            }
            if let Some(ref mut ren) = new_opts.rename {
                for c in &attached_cols {
                    ren.entry(c.clone()).or_insert_with(|| c.clone());
                }
            }
            if new_opts.custom_fields.is_none() {
                new_opts.allow_custom_fields = true;
            }
            (joined, attached_cols, new_opts)
        };

        let joined_arc = Arc::new(joined);
        self.rebind_data_table(Arc::clone(&joined_arc), &new_opts)?;

        if let Some(st) = self.in_memory_state.as_mut() {
            st.table = joined_arc;
            st.table_generation = st.table_generation.wrapping_add(1);
            st.env_opts = new_opts;
        }
        Ok(attached_cols)
    }

    /// Clone a direct-booted Lab physically truncated to `date <= t_star` completely in memory
    /// (zero temp Parquet files): for `DataSpec`-booted labs with no post-boot sidecar attaches,
    /// re-materializes the `DataSpec` at `cutoff = t_star`; otherwise filters the retained
    /// `DataTable` in memory, re-discovers symbols solely from `<= t_star` rows (zero
    /// future-symbol leakage), truncates calendar dates to `<= t_star`, sets `cutoff = t_star`,
    /// and preserves `full_calendar_days` for `cal_trading_days_between` (`AF-066`).
    pub fn clone_truncated_in_memory(
        &self,
        t_star: NaiveDate,
    ) -> Result<(AlfarsLab, Option<(NaiveDate, NaiveDate)>), LabError> {
        self.ensure_open()?;
        if let Some(ref origin) = self.data_spec_origin
            && self
                .in_memory_state
                .as_ref()
                .is_none_or(|st| st.table_generation == 0)
        {
            return origin.clone_truncated_lab(t_star);
        }
        let st = self.in_memory_state.as_ref().ok_or_else(|| {
            LabError::Internal(
                "clone_truncated_in_memory requires a Lab built via AlfarsLab.from_data_spec(...), \
                 AlfarsLab.from_parquet(...), or AlfarsLab.from_dataframe(...)"
                    .into(),
            )
        })?;
        st.clone_truncated_lab(t_star)
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::StringArray;
    use chrono::NaiveDate;

    use alfars_data::panel::dataspec::{ColumnData, DataTable};

    use super::super::state::{compute_effective_data_range, filter_table_by_date_bounds};

    #[test]
    fn filter_table_and_effective_data_range_clamp_to_cutoff() {
        let tbl = DataTable::try_new(vec![
            (
                "trade_date".into(),
                ColumnData::Str(StringArray::from(vec![
                    "20240102", "20240103", "20240104", "20240105",
                ])),
            ),
            (
                "ts_code".into(),
                ColumnData::Str(StringArray::from(vec!["A", "A", "A", "A"])),
            ),
            (
                "close".into(),
                ColumnData::f64_non_null(vec![10.0, 11.0, 12.0, 13.0]),
            ),
        ])
        .expect("table");

        let d0 = NaiveDate::from_ymd_opt(2024, 1, 2).expect("d0");
        let d1 = NaiveDate::from_ymd_opt(2024, 1, 3).expect("d1");
        let d2 = NaiveDate::from_ymd_opt(2024, 1, 4).expect("d2");
        let d_future = NaiveDate::from_ymd_opt(2024, 1, 10).expect("d_future");

        let filtered = filter_table_by_date_bounds(tbl.clone(), "trade_date", Some(d1), Some(d2));
        assert_eq!(filtered.num_rows(), 2);

        // Omitted request derives exact [first_avail, last_avail <= cutoff].
        assert_eq!(
            compute_effective_data_range(&tbl, "trade_date", None, Some(d2)),
            Some((d0, d2))
        );
        // Requested end beyond available table max (yet <= cutoff) clamps to last_avail.
        let d3 = NaiveDate::from_ymd_opt(2024, 1, 5).expect("d3");
        assert_eq!(
            compute_effective_data_range(&tbl, "trade_date", Some((d0, d_future)), Some(d_future)),
            Some((d0, d3))
        );
    }
}
