//! Model contract surface (L3-P2, cr-l3-006 A-01/A-02).

use crate::error::StratError;
use crate::model::version::{ModelSnapshot, ModelVersion};
use crate::signal::SignalValues;
use alfars_core::temporal::DateRange;
use alfars_data::{ColumnSlice, FieldName, PanelCore};

pub trait ModelContract: Send + Sync {
    fn fit(&self, input: &ModelFitInput) -> Result<ModelSnapshot, StratError>;
    fn predict(
        &self,
        input: &ModelPredictInput,
        version: &ModelVersion,
    ) -> Result<SignalValues, StratError>;
    fn input_schema(&self) -> &ModelInputSchema;
    fn output_schema(&self) -> &ModelOutputSchema;
    fn resources(&self) -> &ResourceDecl;
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInputSchema {
    pub features: Vec<FieldName>,
    /// Declared model window. Feature channels are derived values whose
    /// meaning and order are owned by `features`; they are not a canonical
    /// data `PanelSpec`.
    pub window: DateRange,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelOutputSchema {
    pub kind: ModelOutputKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelOutputKind {
    Signal,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResourceDecl {
    pub memory_bytes: usize,
    pub compute: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelStreaming {
    Feedforward,
    Stateful,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelFitInput {
    pub features: PanelCore,
    pub forward_returns: ColumnSlice,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelPredictInput {
    pub features: PanelCore,
    /// Inference window (DateRange, temporal axis); L3-P2 field finalization
    /// Causality invariant: training window
    /// must be strictly earlier.
    pub window: DateRange,
}
