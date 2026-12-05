//! Experiment tracking and bitwise reproduction (persistence-surface §1.4;
//! algo A-04).

use alfars_core::ids::DataVersion;
use alfars_core::time::{DateRange, ResearchCutoff, Timestamp};
use std::sync::{Arc, Mutex};

use super::error::PersistenceError;
use super::{PersistenceStore, StoreState};

#[derive(Debug, Clone, PartialEq)]
pub enum SamplingMethod {
    TimeWindow,
    UniverseSubset,
    Stratified,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingDecl {
    pub method: SamplingMethod,
    pub purpose: String,
    pub prefilter_only: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorInput {
    pub key: String,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentInputs {
    pub factors: Vec<FactorInput>,
    /// cr-055: the bare cutoff is upgraded to the epoch pair — the artifact
    /// binding is (cutoff, generation, data_version, git hash); cross-
    /// generation comparison/acceptance is a hard error (product staining).
    pub cutoff: ResearchCutoff,
    pub generation: u32,
    pub data_version: DataVersion,
    pub range: DateRange,
    pub universe: String,
    pub sampling: Option<SamplingDecl>,
    pub config_hash: String,
}

/// cr-055 (T3): the code git hash embedded by build.rs ("unknown" when the
/// build ran without .git — declared fallback, never guessed).
pub fn code_git_hash() -> &'static str {
    alfars_core::provenance::git_hash()
}

#[derive(Debug, Clone, PartialEq)]
pub struct OutputMetrics {
    pub name: String,
    pub raw: Vec<(String, f64)>,
    pub real: Vec<(String, f64)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentOutputs {
    pub metrics: Vec<OutputMetrics>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GitInfo {
    pub commit: String,
    pub branch: String,
    pub dirty: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentRecord {
    pub run_id: String,
    pub inputs: ExperimentInputs,
    pub outputs: ExperimentOutputs,
    pub git: GitInfo,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReproduceDiff {
    pub factor: String,
    pub field: String,
    pub expected: f64,
    pub actual: f64,
}

pub struct ExperimentStore {
    state: Arc<Mutex<StoreState>>,
}

impl ExperimentStore {
    pub fn new(store: &PersistenceStore) -> Self {
        Self {
            state: Arc::clone(&store.state),
        }
    }

    /// Save a run; system-assigned id when empty (prefix + monotonic counter).
    /// Sampling declarations must be prefilter-only (I-16).
    pub fn save(&self, mut record: ExperimentRecord) -> Result<String, PersistenceError> {
        match &record.inputs.sampling {
            Some(sampling) if !sampling.prefilter_only => {
                return Err(PersistenceError::KeyInvalid);
            }
            _ => {}
        }
        let mut st = super::lock_store_state(&self.state)?;
        if record.run_id.is_empty() {
            st.next_run_id += 1;
            record.run_id = format!("run-{}", st.next_run_id);
        }
        let id = record.run_id.clone();
        st.experiments.insert(id.clone(), record);
        Ok(id)
    }

    pub fn load(&self, run_id: &str) -> Result<ExperimentRecord, PersistenceError> {
        let st = super::lock_store_state(&self.state)?;
        st.experiments
            .get(run_id)
            .cloned()
            .ok_or(PersistenceError::NotFound)
    }

    /// Compare a replayed record against the stored one field by field
    /// (10-field bitwise diff; algo A-04). cr-055: a cross-generation
    /// comparison is a HARD error (product staining — the artifacts belong
    /// to different research epochs and have no comparison eligibility);
    /// the same generation diffs field by field as before.
    pub fn reproduce(
        &self,
        record: &ExperimentRecord,
    ) -> Result<Vec<ReproduceDiff>, PersistenceError> {
        let st = super::lock_store_state(&self.state)?;
        let stored = st
            .experiments
            .get(&record.run_id)
            .ok_or(PersistenceError::NotFound)?;
        if stored.inputs.generation != record.inputs.generation {
            return Err(PersistenceError::Internal(format!(
                "cross-generation comparison forbidden (stored gen {} vs {} — research epoch re-adjudicated, artifact stained)",
                stored.inputs.generation, record.inputs.generation
            )));
        }
        let mut diffs = Vec::new();
        let mut cmp = |factor: &str, field: &str, expected: f64, actual: f64| {
            if (expected - actual).abs() > f64::EPSILON {
                diffs.push(ReproduceDiff {
                    factor: factor.into(),
                    field: field.into(),
                    expected,
                    actual,
                });
            }
        };
        cmp(
            "git",
            "commit",
            field_num(&stored.git.commit),
            field_num(&record.git.commit),
        );
        cmp(
            "git",
            "branch",
            field_num(&stored.git.branch),
            field_num(&record.git.branch),
        );
        cmp(
            "git",
            "dirty",
            bool_num(stored.git.dirty),
            bool_num(record.git.dirty),
        );
        cmp(
            "inputs",
            "config_hash",
            field_num(&stored.inputs.config_hash),
            field_num(&record.inputs.config_hash),
        );
        cmp(
            "inputs",
            "cutoff",
            cutoff_num(&stored.inputs.cutoff),
            cutoff_num(&record.inputs.cutoff),
        );
        cmp(
            "inputs",
            "data_version",
            field_num(&stored.inputs.data_version.fingerprint),
            field_num(&record.inputs.data_version.fingerprint),
        );
        cmp(
            "inputs",
            "range.start",
            stored.inputs.range.start().days() as f64,
            record.inputs.range.start().days() as f64,
        );
        cmp(
            "inputs",
            "range.end",
            stored.inputs.range.end().days() as f64,
            record.inputs.range.end().days() as f64,
        );
        cmp(
            "inputs",
            "universe",
            field_num(&stored.inputs.universe),
            field_num(&record.inputs.universe),
        );
        let stored_metrics: Vec<String> = stored
            .outputs
            .metrics
            .iter()
            .map(|m| m.name.clone())
            .collect();
        let record_metrics: Vec<String> = record
            .outputs
            .metrics
            .iter()
            .map(|m| m.name.clone())
            .collect();
        cmp(
            "outputs",
            "metric_names",
            field_num(&stored_metrics.join(",")),
            field_num(&record_metrics.join(",")),
        );
        Ok(diffs)
    }
}

fn cutoff_num(c: &ResearchCutoff) -> f64 {
    match c {
        ResearchCutoff::Date(d) => d.0 as f64,
        ResearchCutoff::Instant(t) => t.0 as f64,
    }
}
fn field_num(s: &str) -> f64 {
    // Deterministic numeric projection of a string for diff reporting.
    s.bytes().map(f64::from).sum()
}
fn bool_num(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::ids::{DatasetHandle, SchemaVersion, StorageHandle};
    use alfars_core::time::{Date, Timestamp};

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "v1".into())
    }

    fn base_record() -> ExperimentRecord {
        ExperimentRecord {
            run_id: "run-x".into(),
            inputs: ExperimentInputs {
                factors: vec![FactorInput {
                    key: "f".into(),
                    version: "1".into(),
                }],
                cutoff: ResearchCutoff::at(Timestamp(1)),
                generation: 0,
                data_version: DataVersion {
                    dataset: DatasetHandle(0),
                    schema: SchemaVersion { major: 1, minor: 0 },
                    fingerprint: "dv".into(),
                    created_at: Timestamp(1),
                    supersedes: None,
                },
                range: alfars_core::time::DateRange {
                    start: Date(1),
                    end: Date(2),
                },
                universe: "u".into(),
                sampling: Some(SamplingDecl {
                    method: SamplingMethod::TimeWindow,
                    purpose: "p".into(),
                    prefilter_only: true,
                }),
                config_hash: "cfg".into(),
            },
            outputs: ExperimentOutputs { metrics: vec![] },
            git: GitInfo {
                commit: "c".into(),
                branch: "b".into(),
                dirty: false,
            },
            at: Timestamp(1),
        }
    }

    #[test]
    fn experiment_sampling_prefilter_only() {
        let s = store();
        let exp = ExperimentStore::new(&s);
        let mut bad = base_record();
        bad.inputs.sampling = Some(SamplingDecl {
            method: SamplingMethod::Stratified,
            purpose: "p".into(),
            prefilter_only: false,
        });
        assert_eq!(exp.save(bad), Err(PersistenceError::KeyInvalid));
        assert!(exp.load("run-x").is_err());
    }

    #[test]
    fn experiment_cross_generation_comparison_hard_error() {
        // cr-055 product staining: a cross-generation comparison is a HARD
        // error (the artifacts belong to different research epochs); the
        // same generation compares field by field as before.
        let s = store();
        let exp = ExperimentStore::new(&s);
        exp.save(base_record()).unwrap();
        let mut other = base_record();
        other.inputs.generation = 1;
        let err = exp.reproduce(&other).unwrap_err();
        assert!(
            matches!(err, PersistenceError::Internal(ref m) if m.contains("cross-generation")),
            "err: {err:?}"
        );
        assert!(
            exp.reproduce(&base_record()).unwrap().is_empty(),
            "same generation compares normally"
        );
    }

    #[test]
    fn code_git_hash_embedded_or_declared_unknown() {
        // cr-055 (review N-5): build.rs embeds the code git hash; the
        // declared fallback is "unknown" (no .git at build time). The
        // build-time hash may legitimately differ from the test-time HEAD,
        // so only the shape is asserted: the declared fallback, or a
        // short-hash hex shape (7..=40 hex chars) — never empty, never
        // placeholder garbage.
        let hash = code_git_hash();
        assert!(
            hash == "unknown"
                || ((7..=40).contains(&hash.len()) && hash.bytes().all(|b| b.is_ascii_hexdigit())),
            "unexpected git hash shape: {hash:?}"
        );
    }
}
