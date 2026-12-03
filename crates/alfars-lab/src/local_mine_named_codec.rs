//! Temporary CR-193 compilation scaffold, deliberately not an allocation proof.
//! Every operation refuses until the audited typed codec and retained-artifact
//! accounting are installed. This module enables unrelated metadata diagnostics
//! to compile; it must not be interpreted as completed workflow implementation.
use super::*;

fn unavailable<T, C>(stage: &str, context: C) -> Result<T, LabError> {
    // Parameters are intentionally consumed without inspection: the missing
    // implementation is the resource proof itself, so no input earns admission.
    drop(context);
    Err(resource(format!(
        "named codec admission incomplete ({stage}); dense typed decoding, live allocation and retained artifact bounds are not implemented"
    )))
}

pub(super) fn require_ready() -> Result<(), LabError> {
    unavailable("workflow readiness", ())
}

pub(super) fn encode<T: Serialize + ?Sized>(
    kind: NamedCodecKind,
    value: &T,
    limits: &NamedMineLimitsV1,
    retained_bytes: u64,
) -> Result<Vec<u8>, LabError> {
    unavailable("encode", (kind, value, limits, retained_bytes))
}

pub(super) fn decode<T: DeserializeOwned + Serialize>(
    kind: NamedCodecKind,
    bytes: &[u8],
    limits: &NamedMineLimitsV1,
    retained_bytes: u64,
) -> Result<T, LabError> {
    unavailable("decode", (kind, bytes, limits, retained_bytes))
}

pub(super) fn retained<T: Serialize + ?Sized>(
    kind: NamedCodecKind,
    value: &T,
) -> Result<u64, LabError> {
    unavailable("retained owner accounting", (kind, value))
}

pub(super) fn admit_read(
    kind: NamedCodecKind,
    journal: &Journal,
    key: &WarehouseForeignId,
    limits: &NamedMineLimitsV1,
    retained_bytes: u64,
) -> Result<(), LabError> {
    unavailable(
        "artifact read",
        (kind, journal, key, limits, retained_bytes),
    )
}

pub(super) fn admit_artifact_write(
    kind: NamedCodecKind,
    journal: &Journal,
    key: &WarehouseForeignId,
    expected: Option<&[u8]>,
    bytes: &[u8],
    limits: &NamedMineLimitsV1,
) -> Result<(), LabError> {
    unavailable(
        "retained artifact publication",
        (kind, journal, key, expected, bytes, limits),
    )
}

pub(super) fn admit_provider_read(
    journal: &Journal,
    key: &WarehouseForeignId,
    limits: &NamedMineLimitsV1,
) -> Result<(), LabError> {
    unavailable("provider checkpoint read", (journal, key, limits))
}

pub(super) fn admit_provider_write(
    journal: &Journal,
    key: &WarehouseForeignId,
    expected: Option<&[u8]>,
    bytes: &[u8],
    limits: &NamedMineLimitsV1,
) -> Result<(), LabError> {
    unavailable(
        "provider checkpoint publication",
        (journal, key, expected, bytes, limits),
    )
}

pub(super) fn admit_phase_capture(
    request: &MineRunRequest,
    coverage: &DailyFactorCoverage,
    limits: &NamedMineLimitsV1,
) -> Result<(), LabError> {
    unavailable("phase capture", (request, coverage, limits))
}

pub(super) fn admit_phase_validation(
    phase: &NamedMinePhaseV1,
    limits: &NamedMineLimitsV1,
) -> Result<(), LabError> {
    unavailable("phase validation", (phase, limits))
}

pub(super) fn admit_phase_replay(
    plan: &NamedMinePlanV1,
    phase: &NamedMinePhaseV1,
    retained_bytes: u64,
) -> Result<(), LabError> {
    unavailable(
        "readonly phase replay and metadata witness",
        (plan, phase, retained_bytes),
    )
}

pub(super) fn admit_discovery(
    plan: &NamedMinePlanV1,
    train: &NamedMinePhaseV1,
    validation: &NamedMinePhaseV1,
) -> Result<(), LabError> {
    unavailable("discovery", (plan, train, validation))
}
