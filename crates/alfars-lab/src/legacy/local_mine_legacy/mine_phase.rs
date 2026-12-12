//! Lab-owned mining phase input records, input checkpoints, and deterministic hash helper
//! (relocated from `alfars-mine` under ADR-019 Stage 1).

use std::io::Write;

use serde::{Deserialize, Serialize};

use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::Sha256Hex;
use alfars_core::time::DateRange;
use alfars_data::PanelWire;
use alfars_data::legacy::research::StablePanelVersion;
use alfars_diag::legacy::factor_evidence::FactorLabelEvidence;
use alfars_mine::{MinePhase, MineSourcePlanDecl};

const RUN_FORMAT: u16 = 1;

/// Deterministic SHA-256 hash truncated to a big-endian `u64`.
pub(crate) fn simple_hash(s: &str) -> u64 {
    let mut sink = Sha256Sink::new();
    let _ = sink.write_all(s.as_bytes());
    let (_, digest) = sink.finish();
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

fn domain_digest(domain: &[u8], bytes: &[u8]) -> Result<String, String> {
    let len = u64::try_from(bytes.len()).map_err(|_| "payload length exceeds u64".to_string())?;
    let mut sink = Sha256Sink::new();
    sink.write_all(domain).map_err(|error| error.to_string())?;
    sink.write_all(&len.to_be_bytes())
        .map_err(|error| error.to_string())?;
    sink.write_all(bytes).map_err(|error| error.to_string())?;
    let (_, digest) = sink.finish();
    Ok(Sha256Hex::<()>::from_bytes(digest).into_inner())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MinePhaseInputRecord {
    pub(crate) format_version: u16,
    pub(crate) phase: MinePhase,
    pub(crate) window: DateRange,
    pub(crate) request_fingerprint: String,
    pub(crate) cutoff_micros: u64,
    pub(crate) generation: u64,
    pub(crate) candidate_input_version: StablePanelVersion,
    pub(crate) candidate_panel: PanelWire,
    pub(crate) label_input_version: StablePanelVersion,
    pub(crate) label_evidence: FactorLabelEvidence,
    pub(crate) deterministic_fingerprint: String,
}

struct UnsignedMinePhaseInput<'a>(&'a MinePhaseInputRecord);

impl Serialize for UnsignedMinePhaseInput<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let value = self.0;
        let mut state = serializer.serialize_struct("MinePhaseInputRecord", 11)?;
        state.serialize_field("format_version", &value.format_version)?;
        state.serialize_field("phase", &value.phase)?;
        state.serialize_field("window", &value.window)?;
        state.serialize_field("request_fingerprint", &value.request_fingerprint)?;
        state.serialize_field("cutoff_micros", &value.cutoff_micros)?;
        state.serialize_field("generation", &value.generation)?;
        state.serialize_field("candidate_input_version", &value.candidate_input_version)?;
        state.serialize_field("candidate_panel", &value.candidate_panel)?;
        state.serialize_field("label_input_version", &value.label_input_version)?;
        state.serialize_field("label_evidence", &value.label_evidence)?;
        state.serialize_field("deterministic_fingerprint", "")?;
        state.end()
    }
}

impl MinePhaseInputRecord {
    pub(crate) fn recompute_fingerprint(&self) -> Result<String, String> {
        let unsigned = UnsignedMinePhaseInput(self);
        let length = alfars_core::codec::canonical_json::canonical_json_exact_len(&unsigned)
            .map_err(|error| error.to_string())?;
        let length_u64 =
            u64::try_from(length).map_err(|_| "Mine phase input length exceeds u64".to_string())?;
        let mut sink = Sha256Sink::new();
        sink.write_all(b"alfars.mine-phase-input\0")
            .map_err(|error| error.to_string())?;
        sink.write_all(&length_u64.to_be_bytes())
            .map_err(|error| error.to_string())?;
        serde_json::to_writer(&mut sink, &unsigned).map_err(|error| error.to_string())?;
        let (_, digest) = sink.finish();
        Ok(Sha256Hex::<()>::from_bytes(digest).into_inner())
    }

    #[cfg(test)]
    pub(crate) fn assert_legacy_fingerprint_parity_for_test(&self) -> Result<(), String> {
        struct CompareWriter<'a> {
            expected: &'a [u8],
            position: usize,
        }

        impl std::io::Write for CompareWriter<'_> {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                let end = self
                    .position
                    .checked_add(bytes.len())
                    .ok_or_else(|| std::io::Error::other("phase stream length overflow"))?;
                if self.expected.get(self.position..end) != Some(bytes) {
                    return Err(std::io::Error::other(
                        "phase stream differs from legacy bytes",
                    ));
                }
                self.position = end;
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut legacy = self.clone();
        legacy.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&legacy).map_err(|error| error.to_string())?;
        let mut comparison = CompareWriter {
            expected: &bytes,
            position: 0,
        };
        serde_json::to_writer(&mut comparison, &UnsignedMinePhaseInput(self))
            .map_err(|error| error.to_string())?;
        assert_eq!(comparison.position, bytes.len());
        assert_eq!(
            alfars_core::codec::canonical_json::canonical_json_exact_len(&UnsignedMinePhaseInput(
                self
            ))
            .map_err(|error| error.to_string())?,
            bytes.len()
        );
        assert_eq!(
            self.recompute_fingerprint()?,
            domain_digest(b"alfars.mine-phase-input\0", &bytes)?
        );
        Ok(())
    }

    pub(crate) fn seal(mut self) -> Result<Self, String> {
        self.deterministic_fingerprint = self.recompute_fingerprint()?;
        self.validate()?;
        Ok(self)
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        self.label_evidence
            .validate()
            .map_err(|error| format!("invalid Mine label evidence: {error:?}"))?;
        let cells = self
            .candidate_panel
            .dates
            .len()
            .checked_mul(self.candidate_panel.instruments.len())
            .and_then(|cells| cells.checked_mul(self.candidate_panel.channel_count))
            .ok_or_else(|| "Mine phase panel shape overflow".to_string())?;
        if self.format_version != RUN_FORMAT
            || self.request_fingerprint.is_empty()
            || self.candidate_panel.channel_count == 0
            || self.candidate_panel.values.len() != cells
            || self.candidate_panel.missing.len() != cells
            || self.candidate_panel.dates != self.label_evidence.panel.dates
            || self.candidate_panel.instruments != self.label_evidence.panel.instruments
            || self.candidate_input_version.dates != self.candidate_panel.dates
            || self.candidate_input_version.instruments != self.candidate_panel.instruments
            || self.label_input_version != self.label_evidence.source_input_version
            || self.recompute_fingerprint()? != self.deterministic_fingerprint
        {
            return Err("invalid Mine phase input".into());
        }
        Ok(())
    }

    pub(crate) fn encode_canonical(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|error| error.to_string())
    }

    pub(crate) fn decode_canonical(bytes: &[u8]) -> Result<Self, String> {
        let value: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err("non-canonical Mine phase input".into());
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MineInputCheckpoint {
    pub(crate) format_version: u16,
    pub(crate) execution_instance_id: String,
    pub(crate) stored_graph_id: String,
    pub(crate) graph_submitted_at_micros: u64,
    pub(crate) stored_node_task_id: String,
    pub(crate) request_fingerprint: String,
    pub(crate) execution_fingerprint: String,
    pub(crate) cutoff_micros: u64,
    pub(crate) generation: u64,
    pub(crate) market: String,
    pub(crate) calendar_fingerprint: String,
    pub(crate) source_plan: MineSourcePlanDecl,
    pub(crate) train: MinePhaseInputRecord,
    pub(crate) validation: MinePhaseInputRecord,
    pub(crate) deterministic_fingerprint: String,
}

impl MineInputCheckpoint {
    pub(crate) fn recompute_fingerprint(&self) -> Result<String, String> {
        let mut value = self.clone();
        value.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&value).map_err(|error| error.to_string())?;
        domain_digest(b"alfars.mine-input-checkpoint\0", &bytes)
    }

    pub(crate) fn seal(mut self) -> Result<Self, String> {
        self.deterministic_fingerprint = self.recompute_fingerprint()?;
        self.validate()?;
        Ok(self)
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        self.train.validate()?;
        self.validation.validate()?;
        if self.format_version != RUN_FORMAT
            || self.execution_instance_id.is_empty()
            || self.stored_graph_id.is_empty()
            || self.stored_node_task_id.is_empty()
            || self.request_fingerprint.is_empty()
            || self.execution_fingerprint.is_empty()
            || self.market != "CN"
            || self.calendar_fingerprint.is_empty()
            || self.train.phase != MinePhase::Train
            || self.validation.phase != MinePhase::Validation
            || self.train.request_fingerprint != self.request_fingerprint
            || self.validation.request_fingerprint != self.request_fingerprint
            || self.train.cutoff_micros != self.cutoff_micros
            || self.validation.cutoff_micros != self.cutoff_micros
            || self.train.generation != self.generation
            || self.validation.generation != self.generation
            || self.recompute_fingerprint()? != self.deterministic_fingerprint
        {
            return Err("invalid Mine input checkpoint".into());
        }
        Ok(())
    }

    pub(crate) fn encode_canonical(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|error| error.to_string())
    }

    pub(crate) fn decode_canonical(bytes: &[u8]) -> Result<Self, String> {
        let value: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err("non-canonical Mine input checkpoint".into());
        }
        Ok(value)
    }
}
