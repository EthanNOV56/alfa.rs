//! Private replay owner accounting; helpers and the execution kernel retain
//! their own admission guards. Public score projection allowances are upstream.
use super::{LabError, resource};
use alfars_contracts::market::missing::MissingReason;
use alfars_data::legacy::research::VersionedPanelInput;

pub(super) fn add(a: usize, b: usize) -> Result<usize, LabError> {
    a.checked_add(b)
        .ok_or_else(|| resource("replay allocation addition overflow"))
}

pub(super) fn mul(a: usize, b: usize) -> Result<usize, LabError> {
    a.checked_mul(b)
        .ok_or_else(|| resource("replay allocation multiplication overflow"))
}

pub(super) fn sum(values: &[usize]) -> Result<usize, LabError> {
    values.iter().try_fold(0, |a, b| add(a, *b))
}

pub(super) fn panel_bytes(panel: &VersionedPanelInput) -> Result<usize, LabError> {
    let core = &panel.core;
    // Typed capacities cover dense buffers; the established metadata multiplier
    // also covers version serialization and stable source lineage copies.
    sum(&[
        std::mem::size_of_val(panel),
        mul(core.values.capacity(), std::mem::size_of::<f64>())?,
        mul(
            core.missing.capacity(),
            std::mem::size_of::<Option<MissingReason>>(),
        )?,
        mul(
            core.dates.capacity(),
            std::mem::size_of::<alfars_core::time::TradingDate>(),
        )?,
        mul(
            core.instruments.capacity(),
            std::mem::size_of::<alfars_core::ids::InstrumentId>(),
        )?,
        mul(
            alfars_core::codec::canonical_json::canonical_json_exact_len(&panel.version)
                .map_err(resource)?,
            8,
        )?,
    ])
}

pub(super) struct ReplayAllocation {
    cap: usize,
    held: usize,
    peak: usize,
}

impl ReplayAllocation {
    pub(super) fn new(cap: usize, held: usize) -> Result<Self, LabError> {
        let mut budget = Self {
            cap,
            held: 0,
            peak: 0,
        };
        budget.retain(held)?;
        Ok(budget)
    }

    pub(super) fn retain(&mut self, bytes: usize) -> Result<(), LabError> {
        let held = add(self.held, bytes)?;
        if held > self.cap {
            return Err(resource(format!(
                "replay retained owners need {held}; cap {}",
                self.cap
            )));
        }
        self.held = held;
        self.peak = self.peak.max(held);
        Ok(())
    }

    pub(super) fn release(&mut self, bytes: usize) -> Result<(), LabError> {
        self.held = self
            .held
            .checked_sub(bytes)
            .ok_or_else(|| resource("replay owner release exceeds retained allowance"))?;
        Ok(())
    }

    pub(super) fn observe(&mut self, temporary: usize) -> Result<(), LabError> {
        let peak = add(self.held, temporary)?;
        if peak > self.cap {
            return Err(resource(format!(
                "replay phase needs {peak}; cap {}",
                self.cap
            )));
        }
        self.peak = self.peak.max(peak);
        Ok(())
    }

    pub(super) fn grant(&self, phase: &str) -> usize {
        let grant = self.cap - self.held;
        tracing::debug!(
            "REPLAY_BUDGET phase={phase} cap={} retained={} grant={grant}",
            self.cap,
            self.held
        );
        grant
    }

    pub(super) fn held(&self) -> usize {
        self.held
    }
    pub(super) fn peak(&self) -> usize {
        self.peak
    }
}
