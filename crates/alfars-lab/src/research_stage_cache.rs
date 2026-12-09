//! Internal restart cache for complete expensive units, separate from admission.
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::LabError;
use alfars_persistence::atomic::AtomicStageDir;
use alfars_strat::NativeLgbmFit;

const IO_BYTES: usize = 64 * 1024;
const MODEL_LIMIT: usize = 4 * 1024 * 1024;

pub(super) fn invalid(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("research stage cache: {detail}"),
    }
}

/// CR-200: the operator may assert that a build change cannot alter computed
/// values (an execution-only fix, for example). Setting
/// `ALFARS_RESEARCH_CACHE_PRODUCER` makes every key use that producer, so the
/// units that build published are reused instead of recomputed. Unset means the
/// compiled producer, which is the default and the only safe choice whenever the
/// assertion is not true.
fn producer_from(override_value: Option<&str>) -> String {
    match override_value.map(str::trim) {
        Some(value) if !value.is_empty() => value.to_string(),
        _ => alfars_core::provenance::source_build_id().to_string(),
    }
}

fn producer() -> String {
    producer_from(
        std::env::var("ALFARS_RESEARCH_CACHE_PRODUCER")
            .ok()
            .as_deref(),
    )
}

pub(super) fn key(value: &impl Serialize) -> Result<String, LabError> {
    producer_key(&producer(), value)
}

fn producer_key(producer: &str, value: &impl Serialize) -> Result<String, LabError> {
    let mut sink = alfars_core::codec::canonical_json::Sha256Sink::new();
    serde_json::to_writer(&mut sink, &("research-units-v1", producer, value)).map_err(invalid)?;
    Ok(sink.finish().1.iter().map(|b| format!("{b:02x}")).collect())
}

/// Constructible only from a loaded, integrity-checked Research catalog.
#[derive(Debug)]
pub(super) struct Compatibility {
    producer: &'static str,
}

impl Compatibility {
    pub(super) fn for_inputs(
        _inputs: super::strat_catalog_source::CatalogInputs<'_>,
    ) -> Option<Self> {
        None
    }
    pub(super) fn key(&self, value: &impl Serialize) -> Result<String, LabError> {
        producer_key(self.producer, value)
    }
}

pub(super) struct Unit {
    path: PathBuf,
    identity: String,
    producer: &'static str,
}

impl Unit {
    pub(super) fn optional(
        kind: &str,
        identity: &impl Serialize,
        compatibility: Option<&Compatibility>,
    ) -> Result<Option<Self>, LabError> {
        Self::optional_identity(
            kind,
            identity,
            compatibility.map(|_| identity),
            compatibility,
        )
    }

    fn optional_identity<T: Serialize>(
        kind: &str,
        identity: &T,
        previous_identity: Option<&T>,
        compatibility: Option<&Compatibility>,
    ) -> Result<Option<Self>, LabError> {
        let Some(root) = std::env::var_os("ALFARS_RESEARCH_CACHE") else {
            if std::env::var("ALFARS_RESEARCH_CACHE_MODE").as_deref() == Ok("require-hit") {
                return Err(invalid("require-hit needs a cache root"));
            }
            return Ok(None);
        };
        let root = PathBuf::from(root);
        fs::create_dir_all(&root).map_err(invalid)?;
        let root = root.canonicalize().map_err(invalid)?;
        if root.components().any(|c| {
            c.as_os_str()
                .as_encoded_bytes()
                .eq_ignore_ascii_case(b"target")
        }) {
            return Err(invalid("cache must be outside target"));
        }
        let mut unit_identity = key(&(kind, identity))?;
        let mut path = root.join(format!("{kind}-{unit_identity}"));
        let mut producer = alfars_core::provenance::source_build_id();
        if !path.exists()
            && let (Some(permit), Some(previous)) = (compatibility, previous_identity)
        {
            let historical = permit.key(&(kind, previous))?;
            let historical_path = root.join(format!("{kind}-{historical}"));
            if historical_path.exists() {
                producer = permit.producer;
                unit_identity = historical;
                path = historical_path;
            }
        }
        if std::env::var("ALFARS_RESEARCH_CACHE_MODE").as_deref() == Ok("require-hit")
            && !path.exists()
        {
            return Err(invalid(format!("required completed {kind} unit is absent")));
        }
        Ok(Some(Self {
            path,
            identity: unit_identity,
            producer,
        }))
    }

    pub(super) fn log_hit(&self, kind: &str) {
        eprintln!(
            "RESEARCH_CACHE_IDENTITY kind={kind} producer={} consumer={} unit={}",
            self.producer,
            alfars_core::provenance::source_build_id(),
            self.identity
        );
    }

    pub(super) fn completed(&self) -> Option<&Path> {
        self.path.exists().then_some(self.path.as_path())
    }

    pub(super) fn check_payload(&self, payload_digest: &str) -> Result<(), LabError> {
        let file = File::open(self.path.join("unit")).map_err(invalid)?;
        if file.metadata().map_err(invalid)?.len() != 64 {
            return Err(invalid("unit completion marker"));
        }
        let mut committed = String::new();
        file.take(64)
            .read_to_string(&mut committed)
            .map_err(invalid)?;
        if committed != producer_key(self.producer, &(&self.identity, payload_digest))? {
            return Err(invalid(
                "completed payload belongs to a different input or was changed",
            ));
        }
        Ok(())
    }

    pub(super) fn publish(
        &self,
        write: impl FnOnce(&Path) -> Result<String, LabError>,
    ) -> Result<(), LabError> {
        if self.producer != alfars_core::provenance::source_build_id() {
            return Err(invalid("historical units are read-only"));
        }
        let parent = self
            .path
            .parent()
            .ok_or_else(|| invalid("cache unit has no parent directory"))?;
        let final_name = self
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| invalid("cache unit has no UTF-8 name"))?;
        let stage = AtomicStageDir::create(parent, final_name).map_err(invalid)?;
        let payload_digest = write(stage.stage_path())?;
        let marker = key(&(&self.identity, &payload_digest))?;
        stage.commit_unit(&marker).map_err(invalid)
    }
}

fn fit_digest(producer: &str, fit: &NativeLgbmFit) -> Result<String, LabError> {
    producer_key(
        producer,
        &(&fit.model_bytes, &fit.predictions, &fit.feature_importance),
    )
}

pub(super) fn fit<T: Serialize>(
    identity: &T,
    previous_identity: Option<&T>,
    compatibility: Option<&Compatibility>,
    rows: usize,
    features: usize,
    calculate: impl FnOnce() -> Result<NativeLgbmFit, LabError>,
) -> Result<NativeLgbmFit, LabError> {
    let Some(unit) = Unit::optional_identity("fit", identity, previous_identity, compatibility)?
    else {
        return calculate();
    };
    if let Some(path) = unit.completed() {
        let model_file = File::open(path.join("model.txt")).map_err(invalid)?;
        let model_len =
            usize::try_from(model_file.metadata().map_err(invalid)?.len()).map_err(invalid)?;
        if model_len == 0 || model_len > MODEL_LIMIT {
            return Err(invalid("model size"));
        }
        let count = rows
            .checked_add(features)
            .ok_or_else(|| invalid("fit shape overflow"))?;
        let file = File::open(path.join("predictions.f64")).map_err(invalid)?;
        if file.metadata().map_err(invalid)?.len()
            != (count as u64)
                .checked_mul(8)
                .ok_or_else(|| invalid("fit byte overflow"))?
        {
            return Err(invalid("fit plane length"));
        }
        let mut result = NativeLgbmFit {
            model_bytes: Vec::new(),
            predictions: Vec::new(),
            feature_importance: Vec::new(),
        };
        result
            .model_bytes
            .try_reserve_exact(model_len)
            .map_err(invalid)?;
        model_file
            .take(model_len as u64)
            .read_to_end(&mut result.model_bytes)
            .map_err(invalid)?;
        result
            .predictions
            .try_reserve_exact(rows)
            .map_err(invalid)?;
        result
            .feature_importance
            .try_reserve_exact(features)
            .map_err(invalid)?;
        let mut reader = BufReader::with_capacity(IO_BYTES, file);
        for i in 0..count {
            let mut bytes = [0; 8];
            reader.read_exact(&mut bytes).map_err(invalid)?;
            let value = f64::from_le_bytes(bytes);
            if !value.is_finite() {
                return Err(invalid("nonfinite fit payload"));
            }
            if i < rows {
                result.predictions.push(value);
            } else {
                result.feature_importance.push(value);
            }
        }
        unit.check_payload(&fit_digest(unit.producer, &result)?)?;
        #[cfg(test)]
        if std::env::var_os("ALFARS_TEST_STAGE_REUSE_REJECTIONS").is_some() {
            verify_fit_rejections(identity, previous_identity, compatibility, &unit, &result)?;
        }
        unit.log_hit("fit");
        eprintln!("RESEARCH_CACHE_HIT kind=fit rows={rows}");
        return Ok(result);
    }
    if std::env::var("ALFARS_RESEARCH_CACHE_MODE").as_deref() == Ok("require-hit") {
        return Err(invalid("fitting forbidden in require-hit mode"));
    }
    let result = calculate()?;
    if result.model_bytes.len() > MODEL_LIMIT
        || result.predictions.len() != rows
        || result.feature_importance.len() != features
    {
        return Err(invalid("computed fit shape"));
    }
    unit.publish(|path| {
        let mut model = File::create(path.join("model.txt")).map_err(invalid)?;
        model.write_all(&result.model_bytes).map_err(invalid)?;
        model.sync_all().map_err(invalid)?;
        let mut output = BufWriter::with_capacity(
            IO_BYTES,
            File::create(path.join("predictions.f64")).map_err(invalid)?,
        );
        for value in result.predictions.iter().chain(&result.feature_importance) {
            output.write_all(&value.to_le_bytes()).map_err(invalid)?;
        }
        output.flush().map_err(invalid)?;
        output.get_ref().sync_all().map_err(invalid)?;
        fit_digest(alfars_core::provenance::source_build_id(), &result)
    })?;
    eprintln!("RESEARCH_CACHE_PUBLISHED kind=fit rows={rows}");
    Ok(result)
}

#[cfg(test)]
fn verify_fit_rejections<T: Serialize>(
    identity: &T,
    previous_identity: Option<&T>,
    compatibility: Option<&Compatibility>,
    unit: &Unit,
    fit: &NativeLgbmFit,
) -> Result<(), LabError> {
    // Alter only identities/checksums of an actual restored unit. No invented
    // observation, training row, weight or return enters a computation.
    let mut changed = serde_json::to_value(identity).map_err(invalid)?;
    let mut old_changed = previous_identity
        .map(serde_json::to_value)
        .transpose()
        .map_err(invalid)?;
    for value in std::iter::once(&mut changed).chain(old_changed.iter_mut()) {
        let array = value
            .as_array_mut()
            .ok_or_else(|| invalid("fit witness identity shape"))?;
        array[0] = serde_json::json!(format!("{}-changed-parameters", array[0]));
    }
    assert!(Unit::optional_identity("fit", &changed, old_changed.as_ref(), compatibility).is_err());
    let payload = fit_digest(unit.producer, fit)?;
    let altered = format!("{payload}-corrupt");
    assert!(unit.check_payload(&altered).is_err());
    let copy = tempfile::tempdir().map_err(invalid)?;
    fs::copy(unit.path.join("unit"), copy.path().join("unit")).map_err(invalid)?;
    let corrupt = Unit {
        path: copy.path().to_owned(),
        identity: unit.identity.clone(),
        producer: unit.producer,
    };
    fs::write(copy.path().join("unit"), b"incomplete").map_err(invalid)?;
    assert!(corrupt.check_payload(&payload).is_err());
    let wrong = Unit {
        path: unit.path.clone(),
        identity: unit.identity.clone(),
        producer: "wrong-producer",
    };
    assert!(wrong.check_payload(&payload).is_err());
    println!(
        "RESEARCH_CACHE_REJECTIONS changed_parameters=true corrupt_copy=true wrong_producer=true original_preserved=true"
    );
    Ok(())
}

#[cfg(test)]
mod producer_tests {
    use super::producer_from;

    #[test]
    fn override_wins_only_when_non_empty() {
        assert_eq!(producer_from(Some("abc")), "abc");
        assert_eq!(
            producer_from(Some("  ")),
            alfars_core::provenance::source_build_id()
        );
        assert_eq!(
            producer_from(None),
            alfars_core::provenance::source_build_id()
        );
    }
}
