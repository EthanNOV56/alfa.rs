#[cfg(test)]
mod research_driver {
    //! C0 research driver: a JSON request (path in `FACTOR_MATRIX_REQUEST`)
    //! runs the matrix core and writes an atomic `factor-matrix-manifest.v1`
    //! plus per-expression `FMV1` binary matrices. It is compiled only in the
    //! lib-test harness and is not a Python/Rust public API.

    use std::fs::{self, File};
    use std::io::{BufWriter, Write};
    use std::path::{Path, PathBuf};

    use crate::Sha256Hasher;

    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion, StorageHandle};
    use alfars_core::time::{
        Clock, Date, DateRange, Frequency, SystemClock, Timestamp, TradingDate,
    };
    use alfars_data::{DataPool, catalog_frequency_label, from_config};
    use alfars_expr::OperatorRegistry;
    use alfars_expr::legacy::registry::GateEvidence;
    use alfars_persistence::PersistenceStore;

    use super::super::lab_methods::{LegacyLabTaskGraphExt, LegacyTaskGraphState};
    use super::super::records::FactorValueRecord;
    use super::super::scheduler;
    use crate::error::LabError;
    use crate::factors::matrix::{
        FactorMatrixCandidate, FactorMatrixFailure, FactorMatrixPanelMeta, FactorMatrixRequest,
        FactorMatrixResource, FactorMatrixTimings, FactorMatrixValue, FactorMatrixValueMeta,
        direction_of, run_factor_matrix,
    };
    use crate::legacy::factor_warehouse::FactorCandidateSpec;
    use crate::session::AlfarsLab;

    const REQUEST_SCHEMA: &str = "factor-matrix-request.v1";
    const MANIFEST_SCHEMA: &str = "factor-matrix-manifest.v1";
    const VALUE_MAGIC: &[u8; 4] = b"FMV1";

    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct UniverseSpec {
        name: String,
        base: String,
        #[serde(default)]
        exclude: Vec<String>,
    }

    #[derive(Debug, Clone, serde::Deserialize)]
    #[serde(untagged)]
    enum CutoffSpec {
        Text(String),
        Micros(u64),
    }

    #[derive(Debug, Clone, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct DriverRequest {
        schema_version: String,
        config: String,
        #[serde(default)]
        config_sha256: Option<String>,
        cutoff: CutoffSpec,
        data_range: [String; 2],
        market: String,
        frequency: String,
        universe: Option<UniverseSpec>,
        candidates: Vec<FactorMatrixCandidate>,
        max_task_allocation_bytes: u64,
        output_dir: String,
        #[serde(default)]
        output_dates: serde_json::Value,
        #[serde(default)]
        evidence: Option<GateEvidence>,
        /// Keys whose matrix values are compared against a per-expression
        /// FactorRun in the same process (pilot parity gate). Empty skips it.
        #[serde(default)]
        parity_keys: Vec<String>,
        #[serde(default)]
        request_id: String,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct CandidateIdentity {
        key: String,
        expression: String,
        direction: String,
        class: Option<String>,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct RequestIdentity {
        schema_version: String,
        config_sha256: String,
        code_git_hash: String,
        cutoff_micros: u64,
        data_range: [String; 2],
        market: String,
        frequency: String,
        universe: Option<UniverseSpec>,
        candidates: Vec<CandidateIdentity>,
        max_task_allocation_bytes: u64,
        output_dates: Vec<String>,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct ManifestValue {
        #[serde(flatten)]
        meta: FactorMatrixValueMeta,
        /// Process-local reservation id, if the request carried evidence.
        /// This is provenance for the contract gate, not a matrix identity.
        #[serde(skip_serializing_if = "Option::is_none")]
        reserved_factor_id: Option<u64>,
        path: String,
        format: &'static str,
        dates_emitted: usize,
        full_dates: usize,
        full_instruments: usize,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct Summary {
        expressions: usize,
        succeeded: usize,
        failed: usize,
        groups: usize,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct ParityResult {
        key: String,
        expression: String,
        factor_id: u64,
        values_equal: bool,
        missing_equal: bool,
        dates_equal: bool,
        instruments_equal: bool,
        max_abs_diff: Option<f64>,
        finite_cells: usize,
        matrix_fingerprint: String,
        factor_run_fingerprint: String,
        factor_run_seconds: f64,
    }

    struct MatrixSnapshot {
        values: Vec<Option<f64>>,
        missing: Vec<Option<MissingReason>>,
        dates: Vec<TradingDate>,
        instruments: Vec<alfars_core::ids::InstrumentId>,
        matrix_fingerprint: String,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct Manifest {
        schema_version: &'static str,
        request_id: String,
        request_fingerprint: String,
        code_git_hash: String,
        config_sha256: String,
        market: String,
        frequency: String,
        window: [String; 2],
        cutoff_micros: u64,
        data_range: [String; 2],
        universe: Option<UniverseSpec>,
        panel: FactorMatrixPanelMeta,
        values: Vec<ManifestValue>,
        failures: Vec<FactorMatrixFailure>,
        parity: Vec<ParityResult>,
        resource: FactorMatrixResource,
        timings: FactorMatrixTimings,
        summary: Summary,
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        Sha256Hasher::digest_hex(bytes)
    }

    fn parse_cutoff(spec: &CutoffSpec) -> Result<Timestamp, LabError> {
        match spec {
            CutoffSpec::Micros(micros) => Ok(Timestamp::from_micros(*micros)),
            CutoffSpec::Text(text) => {
                if let Ok(micros) = text.parse::<u64>() {
                    return Ok(Timestamp::from_micros(micros));
                }
                let parsed = chrono::DateTime::parse_from_rfc3339(text).map_err(|error| {
                    LabError::Internal(format!(
                        "factor matrix cutoff {text:?} is neither microseconds nor RFC3339: {error}"
                    ))
                })?;
                let micros = parsed.timestamp_micros();
                if micros < 0 {
                    return Err(LabError::Internal(
                        "factor matrix cutoff precedes the Unix epoch".into(),
                    ));
                }
                Ok(Timestamp::from_micros(micros as u64))
            }
        }
    }

    fn parse_frequency(label: &str) -> Result<Frequency, LabError> {
        match label {
            "1d" => Ok(Frequency::D1),
            "1q" => Ok(Frequency::Q1),
            other => Err(LabError::Internal(format!(
                "factor matrix frequency {other:?} is not executable (accepts \"1d\" and \"1q\")"
            ))),
        }
    }

    fn parse_date(text: &str) -> Result<Date, LabError> {
        let mut parts = text.split('-');
        let year = parts
            .next()
            .and_then(|value| value.parse::<i32>().ok())
            .ok_or_else(|| LabError::Internal(format!("factor matrix invalid date {text:?}")))?;
        let month = parts
            .next()
            .and_then(|value| value.parse::<u8>().ok())
            .ok_or_else(|| LabError::Internal(format!("factor matrix invalid date {text:?}")))?;
        let day = parts
            .next()
            .and_then(|value| value.parse::<u8>().ok())
            .ok_or_else(|| LabError::Internal(format!("factor matrix invalid date {text:?}")))?;
        if parts.next().is_some() {
            return Err(LabError::Internal(format!(
                "factor matrix invalid date {text:?}"
            )));
        }
        Date::from_civil(year, month, day)
            .ok_or_else(|| LabError::Internal(format!("factor matrix invalid date {text:?}")))
    }

    fn parse_output_dates(value: &serde_json::Value) -> Result<Vec<u32>, LabError> {
        match value {
            serde_json::Value::Null => Ok(Vec::new()),
            serde_json::Value::String(text) if text == "all" => Ok(Vec::new()),
            serde_json::Value::Array(items) => {
                let mut days = Vec::new();
                for item in items {
                    let text = item.as_str().ok_or_else(|| {
                        LabError::Internal(
                            "factor matrix output_dates entries must be YYYY-MM-DD strings".into(),
                        )
                    })?;
                    days.push(parse_date(text)?.days());
                }
                days.sort_unstable();
                days.dedup();
                Ok(days)
            }
            other => Err(LabError::Internal(format!(
                "factor matrix output_dates must be \"all\" or a date array, got {other}"
            ))),
        }
    }

    fn build_research_lab(config: &Path) -> Result<AlfarsLab, LabError> {
        let env = from_config(config).map_err(|error| {
            LabError::Internal(format!("factor matrix config startup failed: {error:?}"))
        })?;
        let clock: Box<dyn Clock> = Box::new(SystemClock::new());
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(0));
        let mut lab = AlfarsLab::new(
            clock,
            PersistenceStore::new(
                StorageHandle::new(0),
                format!("factor-matrix-{}", std::process::id()),
            ),
            audit,
        );
        let route_1d = env
            .routes
            .get("1d")
            .cloned()
            .unwrap_or_else(|| "none".to_string());
        let version = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("factor-matrix:{}:{}", env.scope, route_1d),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        lab.bind_data_pool(DataPool::new(version));
        lab.bind_profile(&env.scope, None);
        lab.bind_data_env(env);
        Ok(lab)
    }

    fn reserve_candidates(
        lab: &mut AlfarsLab,
        universe: &UniverseSpec,
        candidates: &[FactorMatrixCandidate],
        evidence: &GateEvidence,
    ) -> Result<std::collections::BTreeMap<String, u64>, LabError> {
        let mut reserved = std::collections::BTreeMap::new();
        for candidate in candidates {
            let direction = direction_of(candidate)?;
            let spec = FactorCandidateSpec {
                name: candidate.name.clone(),
                tags: candidate.aliases.clone(),
                expression: candidate.expression.clone(),
                evidence: evidence.clone(),
                market: "CN".to_string(),
                universe: universe.name.clone(),
                direction,
                supersedes: None,
                revision_reason: None,
            };
            let reservation = lab.reserve_factor_candidate(&spec)?;
            // The reservation is the contract/evidence validation step. The
            // matrix result is not a stable-release stamp (no warehouse id,
            // no stable owner binding), so the process-local reservation id
            // is reported in the manifest but never used as the evaluation
            // identity; `run_factor_run`'s stable-release scope revalidation
            // applies to its own stamped records, not to this research path.
            reserved.insert(candidate.key.clone(), reservation.local_factor_id.as_u64());
        }
        Ok(reserved)
    }

    fn missing_code(reason: Option<MissingReason>) -> u8 {
        match reason {
            None => 0,
            Some(MissingReason::Missing) => 1,
            Some(MissingReason::NotTradable) => 2,
            Some(MissingReason::Zero) => 3,
            Some(MissingReason::NotInUniverse) => 4,
        }
    }

    fn write_value_file(
        path: &Path,
        value: &FactorMatrixValue,
        selected_days: &[u32],
    ) -> std::io::Result<usize> {
        let record = &value.record;
        let panel = record.panel();
        let dates = record.dates();
        let instruments = record.instruments();
        let columns = instruments.len();
        let selected: Vec<usize> = dates
            .iter()
            .enumerate()
            .filter(|(_, date)| {
                selected_days.is_empty()
                    || alfars_core::time::Date::try_from(**date)
                        .is_ok_and(|d| selected_days.contains(&d.days()))
            })
            .map(|(index, _)| index)
            .collect();
        let mut writer = BufWriter::new(File::create(path)?);
        writer.write_all(VALUE_MAGIC)?;
        writer.write_all(&(dates.len() as u32).to_le_bytes())?;
        writer.write_all(&(instruments.len() as u32).to_le_bytes())?;
        writer.write_all(&(selected.len() as u32).to_le_bytes())?;
        for index in &selected {
            let day = alfars_core::time::Date::try_from(dates[*index])
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
            writer.write_all(&day.days().to_le_bytes())?;
        }
        for instrument in instruments {
            writer.write_all(&instrument.as_u64().to_le_bytes())?;
        }
        for index in &selected {
            let start = index * columns;
            for cell in start..start + columns {
                let value = panel.values[cell].unwrap_or(f64::NAN);
                writer.write_all(&value.to_le_bytes())?;
            }
        }
        for index in &selected {
            let start = index * columns;
            for missing in &panel.missing[start..start + columns] {
                writer.write_all(&[missing_code(missing.clone())])?;
            }
        }
        writer.flush()?;
        let bytes = fs::metadata(path)?.len() as usize;
        Ok(bytes)
    }

    fn safe_filename(index: usize, key: &str) -> String {
        let sanitized: String = key
            .chars()
            .map(|ch| {
                if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                    ch
                } else {
                    '_'
                }
            })
            .collect();
        let sanitized = if sanitized.is_empty() {
            "expression".to_string()
        } else {
            sanitized
        };
        format!("{index:03}-{sanitized}.fmv")
    }

    fn write_manifest(path: &Path, manifest: &Manifest) -> Result<(), LabError> {
        let bytes = serde_json::to_vec_pretty(manifest).map_err(|error| {
            LabError::Internal(format!("factor matrix manifest encode failed: {error}"))
        })?;
        fs::write(path, bytes).map_err(|error| {
            LabError::Internal(format!(
                "factor matrix manifest write failed at {}: {error}",
                path.display()
            ))
        })
    }

    fn run_parity(
        lab: &mut AlfarsLab,
        candidates: &[FactorMatrixCandidate],
        parity_keys: &[String],
        reserved: &std::collections::BTreeMap<String, u64>,
        universe: Option<&UniverseSpec>,
        frequency: Frequency,
        market: &str,
        cap: u64,
        snapshots: &std::collections::BTreeMap<String, MatrixSnapshot>,
    ) -> Result<Vec<ParityResult>, LabError> {
        let mut results = Vec::new();
        for key in parity_keys {
            let candidate = candidates
                .iter()
                .find(|candidate| &candidate.key == key)
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "factor matrix parity key {key:?} is not in the request"
                    ))
                })?;
            let factor_id = *reserved.get(key).ok_or_else(|| {
                LabError::Internal(format!(
                    "factor matrix parity key {key:?} has no reservation (evidence required)"
                ))
            })?;
            let snapshot = snapshots.get(key).ok_or_else(|| {
                LabError::Internal(format!(
                    "factor matrix parity key {key:?} has no matrix value"
                ))
            })?;
            let expression = alfars_expr::parse_checked_program(
                &candidate.expression,
                &OperatorRegistry::platform(),
            )
            .map_err(|error| {
                LabError::Internal(format!(
                    "factor matrix parity expression parse failed: {error:?}"
                ))
            })?;
            let mut refs = lab.factor_run_data_refs_for_fields(
                expression.referenced_fields(),
                frequency,
                universe.map(|universe| universe.name.as_str()),
            )?;
            refs.direction = Some(candidate.direction.clone());
            refs.max_task_allocation_bytes = Some(cap);
            let inputs = [
                factor_id.to_string(),
                candidate.expression.clone(),
                market.to_string(),
                serde_json::to_string(&refs).map_err(|error| {
                    LabError::Internal(format!("factor matrix parity refs encode failed: {error}"))
                })?,
            ];
            let research_ctx = lab.research_ctx().ok_or_else(|| {
                LabError::Internal("factor matrix parity requires set_cutoff".into())
            })?;
            let task_id = scheduler::TaskId::new(format!("factor-matrix-parity-{}", candidate.key));
            let started = std::time::Instant::now();
            let artifact = {
                let (audit, _clock, data_env, slots) = lab.legacy_execution_parts_mut();
                let state = slots.get_or_insert_with(LegacyTaskGraphState::default);
                scheduler::run_factor_run(
                    &inputs,
                    &state.registry,
                    data_env,
                    audit,
                    &task_id,
                    research_ctx,
                )?
            };
            let factor_run_seconds = started.elapsed().as_secs_f64();
            let json = artifact.strip_prefix("factorvalue:").ok_or_else(|| {
                LabError::Internal("factor matrix parity FactorRun artifact missing".into())
            })?;
            let registry = &lab
                .data_env_ref()
                .ok_or_else(|| LabError::Internal("factor matrix data environment missing".into()))?
                .env
                .registry;
            let record = FactorValueRecord::decode(json, Some(registry)).map_err(|error| {
                LabError::Internal(format!(
                    "factor matrix parity record decode failed: {error:?}"
                ))
            })?;
            let values_equal = record.values() == snapshot.values.as_slice();
            let missing_equal = record.panel().missing == snapshot.missing;
            let dates_equal = record.dates() == snapshot.dates.as_slice();
            let instruments_equal = record.instruments() == snapshot.instruments.as_slice();
            let max_abs_diff = record
                .values()
                .iter()
                .zip(&snapshot.values)
                .filter_map(|(left, right)| match (left, right) {
                    (Some(left), Some(right)) => Some((left - right).abs()),
                    _ => None,
                })
                .fold(None, |max: Option<f64>, diff| {
                    Some(max.map_or(diff, |current| current.max(diff)))
                });
            if !(values_equal && missing_equal && dates_equal && instruments_equal) {
                return Err(LabError::Internal(format!(
                    "factor matrix parity failed for {key:?}: values={values_equal} missing={missing_equal} dates={dates_equal} instruments={instruments_equal} max_abs_diff={max_abs_diff:?}"
                )));
            }
            results.push(ParityResult {
                key: candidate.key.clone(),
                expression: candidate.expression.clone(),
                factor_id,
                values_equal,
                missing_equal,
                dates_equal,
                instruments_equal,
                max_abs_diff,
                finite_cells: record
                    .values()
                    .iter()
                    .filter(|value| value.is_some())
                    .count(),
                matrix_fingerprint: snapshot.matrix_fingerprint.clone(),
                factor_run_fingerprint: record.deterministic_fingerprint().to_string(),
                factor_run_seconds,
            });
        }
        Ok(results)
    }

    fn run_driver(request: DriverRequest) -> Result<(), LabError> {
        if request.schema_version != REQUEST_SCHEMA {
            return Err(LabError::Internal(format!(
                "factor matrix request schema must be {REQUEST_SCHEMA:?}, got {:?}",
                request.schema_version
            )));
        }
        let config_path = PathBuf::from(&request.config);
        let config_bytes = fs::read(&config_path).map_err(|error| {
            LabError::Internal(format!(
                "factor matrix config {} read failed: {error}",
                config_path.display()
            ))
        })?;
        let config_sha256 = sha256_hex(&config_bytes);
        if let Some(expected) = &request.config_sha256
            && expected.to_ascii_lowercase() != config_sha256
        {
            return Err(LabError::Internal(format!(
                "factor matrix config_sha256 mismatch: request {expected}, file {config_sha256}"
            )));
        }
        let cutoff = parse_cutoff(&request.cutoff)?;
        let range_start = parse_date(&request.data_range[0])?;
        let range_end = parse_date(&request.data_range[1])?;
        let data_range = DateRange::new(range_start, range_end).ok_or_else(|| {
            LabError::Internal("factor matrix data_range start is after end".into())
        })?;
        let frequency = parse_frequency(&request.frequency)?;
        let selected_days = parse_output_dates(&request.output_dates)?;
        let mut universe = request.universe.clone();
        if let Some(universe) = &mut universe {
            universe.exclude.sort();
            universe.exclude.dedup();
        }
        let candidates = request.candidates.clone();
        let identity_candidates: Vec<CandidateIdentity> = candidates
            .iter()
            .map(|candidate| CandidateIdentity {
                key: candidate.key.clone(),
                expression: candidate.expression.clone(),
                direction: candidate.direction.clone(),
                class: candidate.class.clone(),
            })
            .collect();
        let identity = RequestIdentity {
            schema_version: REQUEST_SCHEMA.to_string(),
            config_sha256: config_sha256.clone(),
            code_git_hash: alfars_core::provenance::git_hash().to_string(),
            cutoff_micros: cutoff.micros(),
            data_range: request.data_range.clone(),
            market: request.market.clone(),
            frequency: request.frequency.clone(),
            universe: universe.clone(),
            candidates: identity_candidates,
            max_task_allocation_bytes: request.max_task_allocation_bytes,
            output_dates: if selected_days.is_empty() {
                vec!["all".to_string()]
            } else {
                selected_days
                    .iter()
                    .map(|days| {
                        chrono::NaiveDate::try_from(Date::from_days(*days)).map_or_else(
                            |_| format!("day({days})"),
                            |nd| nd.format("%Y-%m-%d").to_string(),
                        )
                    })
                    .collect()
            },
        };
        let identity_bytes = serde_json::to_vec(&identity).map_err(|error| {
            LabError::Internal(format!(
                "factor matrix request identity encode failed: {error}"
            ))
        })?;
        let request_fingerprint = sha256_hex(&identity_bytes);

        let output_dir = PathBuf::from(&request.output_dir);
        if output_dir.exists() {
            if !output_dir.is_dir() {
                return Err(LabError::Internal(format!(
                    "factor matrix output_dir {} is not a directory",
                    output_dir.display()
                )));
            }
            if output_dir
                .read_dir()
                .map_err(|error| {
                    LabError::Internal(format!(
                        "factor matrix output_dir {} read failed: {error}",
                        output_dir.display()
                    ))
                })?
                .next()
                .is_some()
            {
                return Err(LabError::Internal(format!(
                    "factor matrix output_dir {} must be empty or absent",
                    output_dir.display()
                )));
            }
            fs::remove_dir(&output_dir).map_err(|error| {
                LabError::Internal(format!(
                    "factor matrix empty output_dir {} removal failed: {error}",
                    output_dir.display()
                ))
            })?;
        }
        let tmp_dir = PathBuf::from(format!(
            "{}.tmp.{}",
            output_dir.display(),
            std::process::id()
        ));
        if tmp_dir.exists() {
            return Err(LabError::Internal(format!(
                "factor matrix temporary output {} already exists",
                tmp_dir.display()
            )));
        }
        fs::create_dir_all(tmp_dir.join("values")).map_err(|error| {
            LabError::Internal(format!(
                "factor matrix temporary output {} create failed: {error}",
                tmp_dir.display()
            ))
        })?;
        let result = (|| -> Result<(), LabError> {
            let mut lab = build_research_lab(&config_path)?;
            lab.set_cutoff(cutoff)?;
            lab.set_data_range(data_range)?;
            if let Some(universe) = &universe {
                lab.universe_define(
                    &universe.name,
                    &universe.base,
                    universe.exclude.clone(),
                    None,
                )?;
            }
            let reserved = if let Some(evidence) = &request.evidence {
                let universe = universe.as_ref().ok_or_else(|| {
                    LabError::Internal(
                        "factor matrix evidence/reservation requires an explicit universe".into(),
                    )
                })?;
                reserve_candidates(&mut lab, universe, &candidates, evidence)?
            } else {
                std::collections::BTreeMap::new()
            };
            let run_request = FactorMatrixRequest {
                universe: universe.as_ref().map(|universe| universe.name.as_str()),
                mask: None,
                frequency,
                market: &request.market,
                candidates: &candidates,
                max_task_allocation_bytes: request.max_task_allocation_bytes,
                max_threads: None,
                cache_dir: None,
                caller_retained_bytes: 0,
            };
            let mut paths = std::collections::BTreeMap::new();
            let mut snapshots = std::collections::BTreeMap::new();
            let parity_keys: std::collections::BTreeSet<String> =
                request.parity_keys.iter().cloned().collect();
            let mut write_seconds = 0.0;
            let mut outcome = run_factor_matrix(&mut lab, &run_request, &mut |value| {
                if parity_keys.contains(&value.meta.key) {
                    snapshots.insert(
                        value.meta.key.clone(),
                        MatrixSnapshot {
                            values: value.record.panel().values.clone(),
                            missing: value.record.panel().missing.clone(),
                            dates: value.record.dates().to_vec(),
                            instruments: value.record.instruments().to_vec(),
                            matrix_fingerprint: value.meta.matrix_value_fingerprint.clone(),
                        },
                    );
                }
                let index = paths.len();
                let filename = safe_filename(index, &value.meta.key);
                let write_started = std::time::Instant::now();
                write_value_file(
                    &tmp_dir.join("values").join(&filename),
                    &value,
                    &selected_days,
                )
                .map_err(|error| {
                    LabError::Internal(format!(
                        "factor matrix value write failed for {:?}: {error}",
                        value.meta.key
                    ))
                })?;
                write_seconds += write_started.elapsed().as_secs_f64();
                paths.insert(value.meta.key.clone(), format!("values/{filename}"));
                Ok(())
            })?;
            outcome.timings.write_seconds = write_seconds;
            let parity = run_parity(
                &mut lab,
                &candidates,
                &request.parity_keys,
                &reserved,
                universe.as_ref(),
                frequency,
                &request.market,
                request.max_task_allocation_bytes,
                &snapshots,
            )?;
            let values: Vec<ManifestValue> = outcome
                .values
                .iter()
                .map(|meta| {
                    let path = paths.get(&meta.key).cloned().ok_or_else(|| {
                        LabError::Internal(format!(
                            "factor matrix value path missing for {:?}",
                            meta.key
                        ))
                    })?;
                    let dates_emitted = if selected_days.is_empty() {
                        meta.dates
                    } else {
                        selected_days.len().min(meta.dates)
                    };
                    Ok(ManifestValue {
                        meta: meta.clone(),
                        reserved_factor_id: reserved.get(&meta.key).copied(),
                        path,
                        format: "FMV1-long-binary",
                        dates_emitted,
                        full_dates: meta.dates,
                        full_instruments: meta.instruments,
                    })
                })
                .collect::<Result<Vec<_>, LabError>>()?;
            let manifest = Manifest {
                schema_version: MANIFEST_SCHEMA,
                request_id: request.request_id.clone(),
                request_fingerprint,
                code_git_hash: alfars_core::provenance::git_hash().to_string(),
                config_sha256,
                market: request.market.clone(),
                frequency: catalog_frequency_label(frequency).to_string(),
                window: outcome.panel.window.clone(),
                cutoff_micros: cutoff.micros(),
                data_range: request.data_range.clone(),
                universe,
                panel: outcome.panel.clone(),
                values,
                failures: outcome.failures.clone(),
                parity,
                resource: outcome.resource.clone(),
                timings: outcome.timings.clone(),
                summary: Summary {
                    expressions: candidates.len(),
                    succeeded: outcome.values.len(),
                    failed: outcome.failures.len(),
                    groups: 1,
                },
            };
            write_manifest(&tmp_dir.join("manifest.json"), &manifest)?;
            Ok(())
        })();
        match result {
            Ok(()) => {
                fs::rename(&tmp_dir, &output_dir).map_err(|error| {
                    LabError::Internal(format!(
                        "factor matrix output rename {} -> {} failed: {error}",
                        tmp_dir.display(),
                        output_dir.display()
                    ))
                })?;
                Ok(())
            }
            Err(error) => {
                let _ = fs::remove_dir_all(&tmp_dir);
                Err(error)
            }
        }
    }

    fn driver_from_request_json(bytes: &[u8]) -> Result<(), LabError> {
        let request: DriverRequest = serde_json::from_slice(bytes).map_err(|error| {
            LabError::Internal(format!("factor matrix request JSON invalid: {error}"))
        })?;
        run_driver(request)
    }

    #[test]
    #[ignore = "research matrix job; run explicitly with FACTOR_MATRIX_REQUEST"]
    fn research_factor_matrix_sweep() {
        let bytes = match std::env::var_os("FACTOR_MATRIX_REQUEST") {
            Some(path) => fs::read(&path).unwrap_or_else(|error| {
                panic!(
                    "FACTOR_MATRIX_REQUEST {} read failed: {error}",
                    Path::new(&path).display()
                )
            }),
            None => std::env::var("FACTOR_MATRIX_REQUEST_JSON")
                .expect(
                    "set FACTOR_MATRIX_REQUEST to an absolute request JSON path or \
                     FACTOR_MATRIX_REQUEST_JSON to the request document",
                )
                .into_bytes(),
        };
        driver_from_request_json(&bytes).unwrap_or_else(|error| {
            panic!("factor matrix research driver failed: {error}");
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::lab_methods::{
        LegacyLabTaskGraphExt, LegacyTaskGraphState, Report, task_state_mut,
    };
    use super::super::records as legacy_records;
    use super::super::scheduler as legacy_scheduler;
    use crate::error::LabError;
    use crate::factors::matrix::{
        FactorMatrixCandidate, FactorMatrixOutcome, FactorMatrixRequest, FactorMatrixValue,
        run_factor_matrix,
    };
    use crate::session::AlfarsLab;
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion, StorageHandle};
    use alfars_core::time::{Clock, DateRange, Frequency, SystemClock, Timestamp, TradingDate};
    use alfars_data::DataPool;
    use alfars_data::testkit::tushare_daily_two_symbols_three_days;
    use alfars_persistence::PersistenceStore;

    #[derive(Debug, Clone, PartialEq)]
    struct Snapshot {
        values: Vec<Option<f64>>,
        missing: Vec<Option<MissingReason>>,
        dates: Vec<TradingDate>,
        instruments: Vec<alfars_core::ids::InstrumentId>,
        factor_fingerprint: String,
        matrix_fingerprint: String,
        input_version_fingerprint: String,
        panel_fingerprint: String,
    }

    fn snapshot(value: &FactorMatrixValue) -> Snapshot {
        Snapshot {
            values: value.record.panel().values.clone(),
            missing: value.record.panel().missing.clone(),
            dates: value.record.dates().to_vec(),
            instruments: value.record.instruments().to_vec(),
            factor_fingerprint: value.meta.factor_value_fingerprint.clone(),
            matrix_fingerprint: value.meta.matrix_value_fingerprint.clone(),
            input_version_fingerprint: value.meta.input_version_fingerprint.clone(),
            panel_fingerprint: value.meta.panel_fingerprint.clone(),
        }
    }

    struct FixtureMeta {
        dataset: String,
        symbols: Vec<String>,
        window: DateRange,
    }

    fn fixture_lab(anchor: &str) -> (AlfarsLab, FixtureMeta) {
        let fixture = tushare_daily_two_symbols_three_days(anchor);
        let window = fixture.window;
        let meta = FixtureMeta {
            dataset: fixture.table.0.clone(),
            symbols: fixture.symbols.clone(),
            window,
        };
        let cutoff = Timestamp::from_micros((window.end().days() as u64 + 1) * 86_400_000_000);
        let clock: Box<dyn Clock> = Box::new(SystemClock::new());
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(7));
        let mut lab = AlfarsLab::new(
            clock,
            PersistenceStore::new(
                StorageHandle::new(7),
                format!("factor-matrix-test-{anchor}"),
            ),
            audit,
        );
        lab.set_cutoff(cutoff).expect("test cutoff");
        lab.set_data_range(window).expect("test data range");
        let mut env = fixture.env;
        let route_1d = fixture.table.0.clone();
        env.routes.insert("1d".to_string(), route_1d.clone());
        let version = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("factor-matrix-test:{}:{route_1d}", env.scope),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        lab.bind_data_pool(DataPool::new(version));
        lab.bind_profile(&env.scope, None);
        lab.bind_data_env(env);
        (lab, meta)
    }

    fn candidate(key: &str, expression: &str) -> FactorMatrixCandidate {
        FactorMatrixCandidate {
            key: key.to_string(),
            aliases: Vec::new(),
            name: key.to_string(),
            expression: expression.to_string(),
            direction: "long".to_string(),
            class: None,
            factor_id: None,
        }
    }

    fn run_collect(
        lab: &mut AlfarsLab,
        candidates: &[FactorMatrixCandidate],
        cap: u64,
    ) -> Result<(FactorMatrixOutcome, Vec<Snapshot>), LabError> {
        let request = FactorMatrixRequest {
            universe: None,
            mask: None,
            frequency: Frequency::D1,
            market: "CN",
            candidates,
            max_task_allocation_bytes: cap,
            max_threads: None,
            cache_dir: None,
            caller_retained_bytes: 0,
        };
        let mut captured = Vec::new();
        let outcome = run_factor_matrix(lab, &request, &mut |value| {
            captured.push(snapshot(&value));
            Ok(())
        })?;
        Ok((outcome, captured))
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn factor_matrix_batch_matches_single_expressions() {
        let (mut lab, _meta) = fixture_lab("factor_matrix_batch_matches_single_expressions");
        let expressions = [
            ("ts", "ts_mean(1d:close,2)"),
            ("cs", "cs_rank(1d:close)"),
            ("mix", "1d:close / 1d:open"),
        ];
        let batch: Vec<FactorMatrixCandidate> = expressions
            .iter()
            .map(|(key, expression)| candidate(key, expression))
            .collect();
        let (batch_outcome, batch_values) =
            run_collect(&mut lab, &batch, 8 * 1024 * 1024 * 1024).expect("batch matrix");
        assert_eq!(batch_outcome.values.len(), expressions.len());
        assert!(batch_outcome.failures.is_empty());
        for (index, (key, expression)) in expressions.iter().enumerate() {
            let single = [candidate(key, expression)];
            let (single_outcome, single_values) =
                run_collect(&mut lab, &single, 8 * 1024 * 1024 * 1024).expect("single matrix");
            assert_eq!(single_outcome.values.len(), 1);
            assert_eq!(batch_values[index].values, single_values[0].values);
            assert_eq!(batch_values[index].missing, single_values[0].missing);
            assert_eq!(batch_values[index].dates, single_values[0].dates);
            assert_eq!(
                batch_values[index].instruments,
                single_values[0].instruments
            );
            assert_eq!(
                batch_values[index].matrix_fingerprint,
                single_values[0].matrix_fingerprint
            );
            // The union panel fingerprint legitimately differs from a
            // single-expression panel (PanelVersion commits the field set).
            // The cohort-independent value identity above is what must match.
            assert_eq!(
                batch_values[index].panel_fingerprint,
                batch_outcome.panel.panel_fingerprint
            );
            assert_eq!(
                single_values[0].panel_fingerprint,
                single_outcome.panel.panel_fingerprint
            );
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn factor_matrix_expression_error_isolation() {
        let (mut lab, _meta) = fixture_lab("factor_matrix_expression_error_isolation");
        let candidates = [
            candidate("ok", "1d:close / 1d:open"),
            candidate("broken", "1d:close +"),
            candidate("ok2", "ts_mean(1d:close,2)"),
        ];
        let (outcome, values) =
            run_collect(&mut lab, &candidates, 8 * 1024 * 1024 * 1024).expect("matrix");
        assert_eq!(outcome.values.len(), 2);
        assert_eq!(outcome.failures.len(), 1);
        assert_eq!(outcome.failures[0].key, "broken");
        assert_eq!(outcome.failures[0].stage, "validate");
        assert_eq!(values.len(), 2);
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn factor_matrix_ts_cs_share_one_panel() {
        let (mut lab, _meta) = fixture_lab("factor_matrix_ts_cs_share_one_panel");
        let candidates = [
            candidate("ts", "ts_mean(1d:close,2)"),
            candidate("cs", "cs_rank(1d:close)"),
        ];
        let (outcome, values) =
            run_collect(&mut lab, &candidates, 8 * 1024 * 1024 * 1024).expect("matrix");
        assert_eq!(outcome.values.len(), 2);
        assert!(outcome.failures.is_empty());
        assert_eq!(values[0].panel_fingerprint, values[1].panel_fingerprint);
        assert_eq!(
            values[0].input_version_fingerprint,
            values[1].input_version_fingerprint
        );
        assert_eq!(values[0].panel_fingerprint, outcome.panel.panel_fingerprint);
        assert_eq!(outcome.panel.field_union, vec!["close".to_string()]);
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn factor_matrix_cap_precedes_assembly() {
        let (mut lab, _meta) = fixture_lab("factor_matrix_cap_precedes_assembly");
        let candidates = [candidate("ts", "ts_mean(1d:close,2)")];
        let error = run_collect(&mut lab, &candidates, 1).expect_err("cap must reject");
        assert!(
            matches!(error, LabError::ResourceLimit { ref detail } if detail.contains("planned peak")),
            "unexpected cap error: {error:?}"
        );
    }

    fn register_factor(lab: &mut AlfarsLab, expression: &str) -> u64 {
        let evidence = serde_json::json!({
            "definition_doc": "factor matrix unit test",
            "inspection_report": "factor matrix unit test",
            "code_id": "factor_matrix",
            "dependency_data": [],
            "version": "v1",
            "author": "tester",
        })
        .to_string();
        let state = task_state_mut(lab);
        let artifact = legacy_scheduler::run_factor_register(
            &[
                expression.to_string(),
                evidence,
                "CN".to_string(),
                "[]".to_string(),
            ],
            &mut state.registry,
            &mut state.tags,
        )
        .expect("factor register");
        artifact
            .strip_prefix("factor:")
            .expect("factor artifact")
            .parse()
            .expect("factor id")
    }

    fn factor_run_record(
        lab: &mut AlfarsLab,
        meta: &FixtureMeta,
        factor_id: u64,
        expression: &str,
        columns: &[&str],
    ) -> legacy_records::FactorValueRecord {
        let refs = legacy_scheduler::FactorDataRefs {
            direction: Some("long".to_string()),
            universe: None,
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: meta
                .symbols
                .iter()
                .map(|symbol| legacy_scheduler::FactorPoolInput {
                    pool: legacy_scheduler::PoolRef {
                        dataset: meta.dataset.clone(),
                        instrument: symbol.clone(),
                        window: (
                            chrono::NaiveDate::try_from(meta.window.start()).map_or_else(
                                |_| format!("day({})", meta.window.start().days()),
                                |nd| nd.format("%Y-%m-%d").to_string(),
                            ),
                            chrono::NaiveDate::try_from(meta.window.end()).map_or_else(
                                |_| format!("day({})", meta.window.end().days()),
                                |nd| nd.format("%Y-%m-%d").to_string(),
                            ),
                        ),
                        columns: columns.iter().map(|column| (*column).to_string()).collect(),
                    },
                })
                .collect(),
        };
        let inputs = [
            factor_id.to_string(),
            expression.to_string(),
            "CN".to_string(),
            serde_json::to_string(&refs).expect("refs json"),
        ];
        let research_ctx = lab.research_ctx().expect("research ctx");
        let task_id = legacy_scheduler::TaskId::new("factor-matrix-parity");
        let artifact = {
            let (audit, _clock, data_env, slots) = lab.legacy_execution_parts_mut();
            let state = slots.get_or_insert_with(LegacyTaskGraphState::default);
            legacy_scheduler::run_factor_run(
                &inputs,
                &state.registry,
                data_env,
                audit,
                &task_id,
                research_ctx,
            )
        }
        .expect("FactorRun");
        let json = artifact.strip_prefix("factorvalue:").expect("factorvalue");
        let registry = &lab.data_env_ref().expect("data env").env.registry;
        legacy_records::FactorValueRecord::decode(json, Some(registry)).expect("decode")
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn factor_matrix_values_match_factor_run() {
        let (mut lab, meta) = fixture_lab("factor_matrix_values_match_factor_run");
        let expressions = [
            ("ts", "ts_mean(1d:close,2)", vec!["close"]),
            ("cs", "cs_rank(1d:close)", vec!["close"]),
            ("mix", "1d:close / 1d:open", vec!["close", "open"]),
        ];
        let mut candidates = Vec::new();
        let mut factor_ids = Vec::new();
        for (key, expression, _columns) in &expressions {
            let factor_id = register_factor(&mut lab, expression);
            factor_ids.push(factor_id);
            let mut candidate = candidate(key, expression);
            candidate.factor_id = Some(factor_id);
            candidates.push(candidate);
        }
        // The registered contract must match the expression: register check
        // already ran, and the matrix core re-checks it per candidate.
        let (batch_outcome, batch_values) =
            run_collect(&mut lab, &candidates, 8 * 1024 * 1024 * 1024).expect("matrix");
        assert!(batch_outcome.failures.is_empty());
        for (index, (_, expression, columns)) in expressions.iter().enumerate() {
            let record = factor_run_record(&mut lab, &meta, factor_ids[index], expression, columns);
            assert_eq!(batch_values[index].values, record.values());
            assert_eq!(batch_values[index].missing, record.panel().missing);
            assert_eq!(batch_values[index].dates, record.dates());
            assert_eq!(batch_values[index].instruments, record.instruments());
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn factor_matrix_single_expression_record_matches_factor_run() {
        let (mut lab, meta) =
            fixture_lab("factor_matrix_single_expression_record_matches_factor_run");
        let expression = "ts_mean(1d:close,2)";
        let factor_id = register_factor(&mut lab, expression);
        let mut candidate = candidate("ts", expression);
        candidate.factor_id = Some(factor_id);
        let (outcome, values) =
            run_collect(&mut lab, &[candidate], 8 * 1024 * 1024 * 1024).expect("matrix");
        assert!(outcome.failures.is_empty());
        let record = factor_run_record(&mut lab, &meta, factor_id, expression, &["close"]);
        assert_eq!(values[0].values, record.values());
        assert_eq!(values[0].missing, record.panel().missing);
        assert_eq!(
            values[0].input_version_fingerprint,
            record.input_version().fingerprint
        );
        assert_eq!(
            values[0].factor_fingerprint,
            record.raw_factor_fingerprint()
        );
    }
    #[test]
    #[ignore = "requires local Tushare lake"]
    fn factor_matrix_execute_node_injection_matches_direct_factor_run() {
        use alfars_core::time::Duration;
        use legacy_scheduler::{ErrorClass, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskSpec};

        let (mut lab, meta) =
            fixture_lab("factor_matrix_execute_node_injection_matches_direct_factor_run");
        let expression = "ts_mean(1d:close,2)";
        let factor_id = register_factor(&mut lab, expression);
        let graph = TaskGraph {
            tasks: vec![TaskSpec {
                id: TaskId::new("matrix-injection-parity"),
                kind: TaskKind::FactorRun,
                inputs: vec![
                    factor_id.to_string(),
                    expression.to_string(),
                    "CN".to_string(),
                    serde_json::json!({"direction": "long"}).to_string(),
                ],
                outputs: vec!["factorvalue".to_string()],
                retry: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
                depends_on: Vec::new(),
            }],
            edges: Vec::new(),
            version: "v1".to_string(),
            concurrency_rules: Vec::new(),
        };
        let graph_id = lab.submit(&graph).expect("submit FactorRun graph");
        let report = lab.rerun(&graph_id).expect("rerun FactorRun graph");
        assert_eq!(report.state, legacy_scheduler::TaskState::Succeeded);
        let record = match lab.result(&graph_id).expect("FactorRun result") {
            Report::FactorRun(record) => record,
            other => panic!("unexpected report: {other:?}"),
        };
        let mut candidate = candidate("ts", expression);
        candidate.factor_id = Some(factor_id);
        let (outcome, values) =
            run_collect(&mut lab, &[candidate], 8 * 1024 * 1024 * 1024).expect("matrix");
        assert!(outcome.failures.is_empty());
        assert_eq!(values[0].values, record.values());
        assert_eq!(values[0].missing, record.panel().missing);
        assert_eq!(values[0].dates, record.dates());
        assert_eq!(values[0].instruments, record.instruments());
        assert_eq!(
            values[0].factor_fingerprint,
            record.raw_factor_fingerprint()
        );
        let _ = meta;
    }
}
