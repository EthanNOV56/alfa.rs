//! Alpha and signal handoff contracts (unidirectional dependency on `market::missing`).

pub mod signal;

pub use signal::{
    InfoSet, MappingShape, SignConvention, Signal, SignalArtifactRef, SignalCtx, SignalError,
    SignalHealth, SignalMapping, SignalValues,
};
