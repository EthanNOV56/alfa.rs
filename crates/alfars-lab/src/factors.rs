//! Declarative factor plane: static library catalog, `.afac` content-addressed
//! disk cache, parallel multi-factor matrix & dynamic universe evaluation,
//! cross-sectional postprocessing, and pairwise correlation reporting.

pub mod cache;
pub mod corr;
pub mod library;
pub mod matrix;
pub mod orth_ic;
pub mod postprocess;
pub(crate) mod postprocess_kernel;
