//! Native Rust `#[pyclass]` namespace handles returned by `AlfarsLab` properties:
//! `lab.universe`, `lab.data`, `lab.factor`, `lab.strat`, `lab.opt`,
//! `lab.cluster`, and `lab.ml`.

pub(crate) mod cluster;
pub(crate) mod data;
pub(crate) mod factor;
pub(crate) mod factor_ops;
pub(crate) mod ml;
pub(crate) mod opt;
pub(crate) mod strat;
pub(crate) mod universe;

pub(crate) use cluster::PyClusterNS;
pub(crate) use data::PyDataNS;
pub(crate) use factor::{PyBatchOrthIcReport, PyFactorCorrMatrix, PyFactorNS};
pub(crate) use ml::{PyMlNS, PyRemoteHttpBackend};
pub(crate) use opt::PyOptNS;
pub(crate) use strat::{PyOnlineExpertResult, PyStratNS};
pub(crate) use universe::PyUniverseNS;
