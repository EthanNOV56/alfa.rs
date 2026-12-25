//! Thin explicit facade re-exporting pure walk-forward schedulers from L2a `alfars-learn`.

pub use alfars_learn::schedule::{
    DateWalkForwardChunk, FitMode, LiveRefitMode, RefitCadence, WalkForwardBounds,
    WalkForwardWindow, build_walkforward_schedule, build_walkforward_schedule_with_cadence,
    resolve_live_refit_train_window, resolve_walkforward_windows, walk_forward_windows,
};
