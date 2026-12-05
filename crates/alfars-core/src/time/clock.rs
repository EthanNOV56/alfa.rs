//! Wall-clock and deterministic frozen-clock abstractions.

use chrono::Utc;

use super::primitive::Timestamp;

/// Read-only clock abstraction for wall time or deterministic test/replay clocks.
pub trait Clock: Send + Sync {
    #[must_use]
    fn now(&self) -> Timestamp;
}

/// System UTC wall clock.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl SystemClock {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Timestamp {
        let micros = Utc::now().timestamp_micros();
        Timestamp::from_micros(u64::try_from(micros).unwrap_or(0))
    }
}

/// Deterministic clock fixed at a single `Timestamp`.
#[derive(Debug, Clone, Copy)]
pub struct FrozenClock {
    frozen: Timestamp,
}

impl FrozenClock {
    #[must_use]
    pub const fn new(frozen: Timestamp) -> Self {
        Self { frozen }
    }
}

impl Clock for FrozenClock {
    fn now(&self) -> Timestamp {
        self.frozen
    }
}
