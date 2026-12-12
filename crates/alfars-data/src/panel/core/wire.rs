//! Deterministic `PanelWire` JSON codec and bounded serialization for `PanelCore` (L1).

use std::io::{self, Write};

use alfars_core::time::TradingDate;
use serde::Serialize;
use serde::ser::{SerializeSeq, Serializer};

use crate::schema::types::{DataError, InstrumentId, MissingReason, PanelCore, PanelWire};

use super::types::{
    PANEL_LAYOUT, PANEL_WIRE_MAX_SCALAR_WRITE_BYTES, PANEL_WIRE_SCHEMA, panel_error,
};

impl PanelWire {
    pub fn from_core(core: &PanelCore) -> Self {
        let values = core
            .values
            .iter()
            .zip(&core.missing)
            .map(|(value, reason)| reason.is_none().then_some(*value))
            .collect();
        Self {
            schema_version: PANEL_WIRE_SCHEMA.to_string(),
            layout: PANEL_LAYOUT.to_string(),
            channel_count: core.channel_count,
            dates: core.dates.clone(),
            instruments: core.instruments.clone(),
            values,
            missing: core.missing.clone(),
        }
    }

    pub fn try_into_core(self) -> Result<PanelCore, DataError> {
        if self.schema_version != PANEL_WIRE_SCHEMA {
            return Err(panel_error(format!(
                "unsupported panel schema {:?}",
                self.schema_version
            )));
        }
        if self.layout != PANEL_LAYOUT {
            return Err(panel_error(format!(
                "unsupported panel layout {:?}",
                self.layout
            )));
        }
        if self.values.len() != self.missing.len() {
            return Err(panel_error(format!(
                "PanelWire value/missing length mismatch: {} vs {}",
                self.values.len(),
                self.missing.len()
            )));
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(self.values.len())
            .map_err(|e| panel_error(format!("PanelWire allocation failed: {e}")))?;
        for (offset, (value, reason)) in self.values.into_iter().zip(&self.missing).enumerate() {
            match (value, reason) {
                (Some(value), None) if value.is_finite() => values.push(value),
                (None, Some(_)) => values.push(f64::NAN),
                _ => {
                    return Err(panel_error(format!(
                        "PanelWire value/missing mismatch at offset {offset}"
                    )));
                }
            }
        }
        PanelCore::try_new(
            self.channel_count,
            self.dates,
            self.instruments,
            values,
            self.missing,
        )
    }
}

/// Borrowed view of the `PanelWire.values` JSON sequence.
///
/// This intentionally serializes one scalar at a time.  Factor identity can
/// therefore count and hash the canonical wire without first cloning a
/// `PanelWire` or allocating the complete JSON document.
struct PanelWireValues<'a> {
    values: &'a [f64],
    missing: &'a [Option<MissingReason>],
}

impl Serialize for PanelWireValues<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut sequence = serializer.serialize_seq(Some(self.values.len()))?;
        for (value, reason) in self.values.iter().zip(self.missing) {
            if reason.is_none() {
                sequence.serialize_element(&Some(*value))?;
            } else {
                sequence.serialize_element(&Option::<f64>::None)?;
            }
        }
        sequence.end()
    }
}

#[derive(Serialize)]
struct BorrowedPanelWire<'a> {
    schema_version: &'static str,
    layout: &'static str,
    channel_count: usize,
    dates: &'a [TradingDate],
    instruments: &'a [InstrumentId],
    values: PanelWireValues<'a>,
    missing: &'a [Option<MissingReason>],
}

struct BoundedPanelWireWriter<W> {
    inner: W,
}

impl<W: Write> Write for BoundedPanelWireWriter<W> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        if buffer.len() > PANEL_WIRE_MAX_SCALAR_WRITE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "canonical PanelWire serializer exceeded its scalar write bound",
            ));
        }
        self.inner.write(buffer)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl PanelCore {
    pub const CANONICAL_WIRE_MAX_WRITE_BYTES: usize = PANEL_WIRE_MAX_SCALAR_WRITE_BYTES;

    /// Additional logical scratch for the shared borrowed writer path.
    /// Existing serializer allowances and physical-frame qualifications remain.
    pub fn canonical_wire_shared_scratch_bytes() -> Option<usize> {
        use std::mem::size_of;

        size_of::<&mut dyn Write>()
            .checked_mul(3)?
            .checked_add(size_of::<serde_json::Serializer<&mut dyn Write>>())?
            .checked_add(size_of::<&PanelCore>())?
            .checked_add(size_of::<&mut &mut dyn Write>())?
            .checked_add(size_of::<&[u8]>())?
            .checked_add(size_of::<io::Result<usize>>())?
            .checked_add(size_of::<serde_json::Result<()>>().checked_mul(2)?)
    }

    /// Stream the exact canonical `PanelWire` JSON representation.
    ///
    /// `PanelCore::try_new` establishes every value/missing invariant.  The
    /// borrowed serializer preserves the `PanelWire` field order and scalar
    /// encoding while avoiding all dense intermediate ownership.
    pub fn write_canonical_wire(&self, writer: impl Write) -> Result<(), DataError> {
        let mut writer = BoundedPanelWireWriter { inner: writer };
        let result = self.write_canonical_wire_shared(&mut writer);
        // Preserve the consumed writer's drop before formatting any error.
        drop(writer);
        result.map_err(|error| panel_error(format!("PanelWire serialization failed: {error}")))
    }

    #[inline(never)]
    fn write_canonical_wire_shared(&self, writer: &mut dyn Write) -> serde_json::Result<()> {
        let borrowed = BorrowedPanelWire {
            schema_version: PANEL_WIRE_SCHEMA,
            layout: PANEL_LAYOUT,
            channel_count: self.channel_count,
            dates: &self.dates,
            instruments: &self.instruments,
            values: PanelWireValues {
                values: &self.values,
                missing: &self.missing,
            },
            missing: &self.missing,
        };
        serde_json::to_writer(writer, &borrowed)
    }
}
