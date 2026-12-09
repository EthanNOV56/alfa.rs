//! Bounded raw Mine inputs for a fresh process. Canonical financial conversion
//! remains in Feed; no market history is inserted into the shared Pool.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use sha2::{Digest, Sha256};

use super::factor_coverage::inspect_file;
use super::factor_inputs::daily_factor_input_allocation;
use super::{LegacyResearchEnvExt, LegacyResearchTushareSourceExt};
use crate::legacy::research::lake_lock::FetchLock;
use crate::storage::sources::tushare::hive::{checked_partition_file, full_product};
use crate::storage::sources::tushare::source::TushareHiveSource;
use crate::*;
use alfars_core::time::{DateRange, Frequency, Timestamp, VisibilityCtx};

fn invalid(detail: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: format!("local Mine inputs: {}", detail.into()),
    }
}

/// Inspect the exact files consumed by the existing source before decoding.
/// A daily and adjustment batch coexist; sum their conservative bounds.
fn snapshot(
    root: &Path,
    dates: &[alfars_core::time::TradingDate],
    basic: bool,
    observation: &[(String, String)],
    cap: u64,
) -> Result<(String, u64), DataError> {
    let mut digest = Sha256::new();
    digest.update(b"alfars.local-mine-raw-inputs.v2\0");
    digest.update(serde_json::to_vec(observation).map_err(|e| invalid(e.to_string()))?);
    let mut largest = 0;
    for table in ["stock_basic", "trade_cal"] {
        largest = largest.max(inspect_file(
            &full_product(&root.join("hive"), table),
            table,
            &mut digest,
            cap,
        )?);
    }
    for date in dates {
        let ymd = alfars_core::time::Date::try_from(*date)
            .and_then(chrono::NaiveDate::try_from)
            .map_err(|e| invalid(e.to_string()))?
            .format("%Y%m%d")
            .to_string();
        let mut partition = 0_u64;
        for table in ["daily", "adj_factor"]
            .into_iter()
            .chain(basic.then_some("daily_basic"))
        {
            let path = checked_partition_file(&root.join("hive"), table, "trade_date", &ymd)
                .map_err(|e| invalid(e.to_string()))?;
            if !path.is_file() {
                return Err(invalid(format!(
                    "missing {table} partition for trading date {ymd}"
                )));
            }
            partition = partition
                .checked_add(inspect_file(
                    &path,
                    &format!("{table}/{ymd}"),
                    &mut digest,
                    cap,
                )?)
                .ok_or_else(|| invalid("partition allocation overflow"))?;
        }
        largest = largest.max(partition);
    }
    if largest > cap {
        return Err(DataError::ResourceLimit {
            detail: format!("local Mine canonical partition requires {largest} bytes; grant {cap}"),
        });
    }
    Ok((format!("{:x}", digest.finalize()), largest))
}

pub(super) trait LocalMineInputsEnvImpl {
    fn local_mine_symbols_impl(
        &self,
        instruments: &[InstrumentId],
        coverage: Option<&super::factor_coverage::DailyFactorCoverage>,
    ) -> Result<Vec<String>, DataError>;

    fn local_mine_raw_panels_impl(
        &self,
        fields: &[String],
        universe: (
            &[InstrumentId],
            Option<&super::factor_coverage::DailyFactorCoverage>,
        ),
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        cap: u64,
    ) -> Result<(Panel, Panel), DataError>;
}

impl LocalMineInputsEnvImpl for AssembledDataEnv {
    /// Resolve explicit Mine IDs from the Data-owned historical universe.
    /// Fresh processes need not populate the legacy Pool symbol table first.
    fn local_mine_symbols_impl(
        &self,
        instruments: &[InstrumentId],
        coverage: Option<&super::factor_coverage::DailyFactorCoverage>,
    ) -> Result<Vec<String>, DataError> {
        let scope = coverage.map(|coverage| {
            coverage
                .symbols
                .iter()
                .map(|symbol| {
                    (
                        crate::storage::sources::stable_instrument_id(symbol).as_u64(),
                        symbol.clone(),
                    )
                })
                .collect::<BTreeMap<_, _>>()
        });
        let scope = scope.as_ref().unwrap_or(&self.symbol_ids);
        instruments
            .iter()
            .map(|id| {
                scope
                    .get(&id.as_u64())
                    .cloned()
                    .ok_or_else(|| invalid("instrument is outside the admitted Data universe"))
            })
            .collect()
    }

    /// Exact explicit-universe raw candidate and close/prev_close panels.
    /// Full calendar axes and Feed's ordinary strict join semantics match
    /// legacy Mine. An incomplete physical date fails instead of disappearing.
    fn local_mine_raw_panels_impl(
        &self,
        fields: &[String],
        universe: (
            &[InstrumentId],
            Option<&super::factor_coverage::DailyFactorCoverage>,
        ),
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        cap: u64,
    ) -> Result<(Panel, Panel), DataError> {
        let (instruments, coverage) = universe;
        visibility
            .check_query_point(as_of)
            .map_err(|e| invalid(e.to_string()))?;
        if instruments.is_empty() || instruments.windows(2).any(|p| p[0] >= p[1]) {
            return Err(invalid(
                "instrument axis must be nonempty, ordered and unique",
            ));
        }
        let fields = fields.iter().map(FieldName::new).collect::<Vec<_>>();
        if fields.is_empty() || fields.windows(2).any(|p| p[0].as_str() >= p[1].as_str()) {
            return Err(invalid(
                "candidate fields must be nonempty, ordered and unique",
            ));
        }
        let binding = self.market_input("CN", Frequency::D1)?;
        let handle = self.registry.resolve(binding.dataset())?;
        let descriptor = self.registry.descriptor(&handle);
        for field in fields
            .iter()
            .map(FieldName::as_str)
            .chain(["close", "prev_close"])
        {
            if !descriptor
                .contract
                .fields
                .iter()
                .any(|decl| decl.name.as_str() == field)
            {
                return Err(invalid(format!(
                    "registered market dataset does not supply {field}"
                )));
            }
        }
        let source_name = self
            .dataset_sources
            .get(binding.dataset())
            .ok_or_else(|| invalid("dataset source binding absent"))?;
        let root = Path::new(
            self.tushare_roots
                .get(source_name)
                .ok_or_else(|| invalid("Mine requires the configured Tushare daily source"))?,
        );
        let _lease =
            FetchLock::acquire(root).map_err(|e| invalid(format!("source is busy: {e}")))?;
        let calendar = self.bound_calendar()?;
        let as_of_day = calendar
            .semantics()
            .trading_date_of(as_of)
            .map_err(|e| invalid(format!("calendar cutoff: {e}")))?;
        if calendar.lineage().source() != source_name
            || alfars_core::time::TradingDate::from(window.end()) > as_of_day
        {
            return Err(invalid("calendar source or observation cutoff differs"));
        }
        let dates = calendar
            .semantics()
            .trading_days_in(window)
            .iter()
            .copied()
            .filter(|date| visibility.admits_day(*date))
            .collect::<Vec<_>>();
        if dates.is_empty() {
            return Err(invalid("empty trading-date axis"));
        }
        let symbols = self.local_mine_symbols(instruments, coverage)?;
        let capabilities = self.feed.inspect_source_capabilities(descriptor.source)?;
        let source = TushareHiveSource::new(descriptor.source, root)
            .with_schema_map(capabilities.schema_map)
            .with_derived_fields(capabilities.derived_fields)
            .with_symbols(symbols);
        let observation = source.bounded_observation_snapshot(
            usize::try_from(cap).map_err(|_| invalid("allocation cap exceeds address space"))?,
        )?;
        let basic = observation.iter().any(|(table, _)| table == "daily_basic");
        let cells = dates
            .len()
            .checked_mul(instruments.len())
            .ok_or_else(|| invalid("axis overflow"))?;
        let retained = daily_factor_input_allocation(
            dates.len(),
            instruments.len(),
            fields
                .len()
                .checked_add(2)
                .ok_or_else(|| invalid("field count overflow"))?,
            0,
            cap,
        )?;
        let scratch = cap
            .checked_sub(retained)
            .ok_or_else(|| invalid("dense input grant exceeded"))?;
        let (fingerprint, _) = snapshot(root, &dates, basic, &observation, scratch)?;
        if source.bound_calendar(source_name)?.lineage() != calendar.lineage() {
            return Err(invalid(
                "configured calendar is stale; reopen Data before planning",
            ));
        }
        let read = source.begin_bounded_read(window)?;
        if read.len() != dates.len() {
            return Err(invalid("source and bound calendar date axes differ"));
        }
        let mut candidate_values = vec![f64::NAN; cells * fields.len()];
        let mut candidate_missing = vec![Some(MissingReason::Missing); cells * fields.len()];
        let mut label_values = vec![f64::NAN; cells * 2];
        let mut label_missing = vec![Some(MissingReason::Missing); cells * 2];
        let instrument_index = instruments
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect::<BTreeMap<_, _>>();
        let field_index = fields
            .iter()
            .enumerate()
            .map(|(i, f)| (f.as_str(), i))
            .collect::<BTreeMap<_, _>>();
        for (t, date) in dates.iter().enumerate() {
            let expected_ymd = alfars_core::time::Date::try_from(*date)
                .and_then(chrono::NaiveDate::try_from)
                .map_err(|e| invalid(e.to_string()))?
                .format("%Y%m%d")
                .to_string();
            if read.date(t) != Some(expected_ymd.as_str()) {
                return Err(invalid("source trading date differs"));
            }
            let clean = self.feed.project_expr_corpus_batch(
                descriptor.source,
                handle,
                source.pull_bounded_date(&read, t)?,
            )?;
            let CleanRows::Numeric(rows) = clean.rows else {
                return Err(invalid("canonical source is not numeric"));
            };
            let mut seen = BTreeSet::new();
            for row in rows {
                let i = *instrument_index
                    .get(&row.instrument)
                    .ok_or_else(|| invalid("source row outside explicit universe"))?;
                if !seen.insert(row.instrument) {
                    return Err(invalid("duplicate instrument/date row"));
                }
                for (field, value) in row.fields {
                    if value.is_infinite() {
                        return Err(invalid("infinite canonical observation"));
                    }
                    let missing = if value.is_nan() {
                        Some(row.missing.clone().unwrap_or(MissingReason::Missing))
                    } else {
                        None
                    };
                    if let Some(f) = field_index.get(field.as_str()) {
                        let offset = f * cells + t * instruments.len() + i;
                        candidate_values[offset] = value;
                        candidate_missing[offset] = missing.clone();
                    }
                    let label = match field.as_str() {
                        "close" => Some(0),
                        "prev_close" => Some(1),
                        _ => None,
                    };
                    if let Some(f) = label {
                        let offset = f * cells + t * instruments.len() + i;
                        label_values[offset] = value;
                        label_missing[offset] = missing;
                    }
                }
            }
        }
        source.finish_bounded_read(&read)?;
        if snapshot(root, &dates, basic, &observation, scratch)?.0 != fingerprint {
            return Err(invalid("physical inputs changed during bounded capture"));
        }
        let version = DataVersion {
            dataset: handle,
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint,
            created_at: read.received_at(),
            supersedes: None,
        };
        let universe = PoolContract {
            base: PoolBase::Explicit(instruments.to_vec()),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        let universe = Some(PoolSnapshotVersion::ExplicitContract {
            fingerprint: crate::feed::pool::pool_contract_fingerprint(&universe)?,
        });
        let make_panel = |fields: Vec<FieldName>, values, missing| {
            let core = PanelCore::try_new(
                fields.len(),
                dates.clone(),
                instruments.to_vec(),
                values,
                missing,
            )?;
            let lineages = instruments
                .iter()
                .map(|id| PanelInputLineage::new(*id, fields.clone(), version.clone()))
                .collect();
            let panel_version = PanelVersion::try_new(
                &self.registry,
                fields,
                lineages,
                as_of,
                calendar.lineage().clone(),
                universe.clone(),
                PanelPriceBasis::Raw,
                &core,
            )?;
            Panel::try_new(core, vec![], panel_version)
        };
        Ok((
            make_panel(fields, candidate_values, candidate_missing)?,
            make_panel(
                vec![FieldName::new("close"), FieldName::new("prev_close")],
                label_values,
                label_missing,
            )?,
        ))
    }
}
