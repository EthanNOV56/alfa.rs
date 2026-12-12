//! Thin legacy forwarding shim over core `crate::session::tushare_hooks`
//! retained until ADR-024 deletes `legacy::task_graph`.

use alfars_data::AssembledDataEnv;
use alfars_data::legacy::research::universe::UniverseLake;

use crate::data::research_panel_query;
use crate::error::LabError;
use crate::session::AlfarsLab;
pub(crate) use crate::session::tushare_hooks::{
    UNIVERSES_KEY, configured_universe_lake_from_env, default_tushare_hooks,
    load_universes_from_store, save_universes_to_store, universe_err,
};

pub(crate) fn configured_universe_lake_for_lab(lab: &AlfarsLab) -> Result<UniverseLake, LabError> {
    let as_of = lab
        .research_ctx()
        .map(research_panel_query)
        .transpose()?
        .map(|(as_of, _)| as_of);
    configured_universe_lake_from_env(lab.data_env_ref(), as_of)
}

pub(crate) fn install_default_tushare_hooks(lab: &mut AlfarsLab) {
    lab.install_tushare_hooks(default_tushare_hooks());
}

/// Extension trait for binding Tushare-configured data environments onto
/// `AlfarsLab` with Tushare hooks installed.
pub trait LegacyLabDataExt {
    /// Bind a config-assembled `AssembledDataEnv` (delegates directly to core
    /// [`AlfarsLab::bind_data_env`]).
    fn bind_tushare_data_env(&mut self, data_env: AssembledDataEnv);
}

impl LegacyLabDataExt for AlfarsLab {
    fn bind_tushare_data_env(&mut self, data_env: AssembledDataEnv) {
        self.bind_data_env(data_env);
    }
}
