//! Model registry (L3-P2, cr-l3-006 A-02/A-04).

use crate::error::StratError;
use crate::model::contract::ModelContract;
use crate::model::model_ref::ModelId;
use crate::model::version::ModelVersion;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

type ContractMap = HashMap<ModelId, Arc<dyn ModelContract>>;
type VersionMap = HashMap<ModelId, Vec<ModelVersion>>;
type ListenerList = Vec<Box<dyn FnMut(&ModelVersion) + Send>>;

pub struct ModelRegistry {
    next_id: u64,
    models: ContractMap,
    signatures: HashMap<ModelId, String>,
    versions: VersionMap,
    listeners: RefCell<ListenerList>,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            models: HashMap::new(),
            signatures: HashMap::new(),
            versions: HashMap::new(),
            listeners: RefCell::new(Vec::new()),
        }
    }

    pub fn with_named(id: ModelId, contract: Box<dyn ModelContract>) -> Self {
        let signature = contract_signature(contract.as_ref());
        let mut registry = Self::new();
        registry.models.insert(id.clone(), Arc::from(contract));
        registry.signatures.insert(id.clone(), signature);
        registry.versions.insert(id, Vec::new());
        registry
    }

    pub fn register(&mut self, contract: Box<dyn ModelContract>) -> Result<ModelId, StratError> {
        let res = contract.resources();
        if res.memory_bytes == 0 || res.compute.trim().is_empty() {
            return Err(StratError::Model {
                detail: "resource declaration missing (memory_bytes=0 or empty compute) — cr-l3-006 A-02 I-14".into(),
            });
        }
        let id = ModelId::new(&format!("m{}", self.next_id));
        self.next_id += 1;
        let signature = contract_signature(contract.as_ref());
        self.models.insert(id.clone(), Arc::from(contract));
        self.signatures.insert(id.clone(), signature);
        self.versions.insert(id.clone(), Vec::new());
        Ok(id)
    }

    pub fn register_named(
        &mut self,
        id: ModelId,
        contract: Box<dyn ModelContract>,
    ) -> Result<(), StratError> {
        let resources = contract.resources();
        if id.as_str().trim().is_empty()
            || resources.memory_bytes == 0
            || resources.compute.trim().is_empty()
        {
            return Err(StratError::Model {
                detail: "named model registration requires identity and resources".into(),
            });
        }
        let signature = contract_signature(contract.as_ref());
        if let Some(existing) = self.signatures.get(&id) {
            if existing == &signature {
                return Ok(());
            }
            return Err(StratError::ModelRegistrationConflict { id });
        }
        self.models.insert(id.clone(), Arc::from(contract));
        self.signatures.insert(id.clone(), signature);
        self.versions.insert(id, Vec::new());
        Ok(())
    }

    pub fn restore_version(&mut self, version: ModelVersion) -> Result<(), StratError> {
        if !self.models.contains_key(&version.model) {
            return Err(StratError::UnknownModel(version.model.clone()));
        }
        let chain = self.versions.entry(version.model.clone()).or_default();
        if let Some(existing) = chain.iter().find(|item| item.id == version.id) {
            if existing == &version {
                return Ok(());
            }
            return Err(StratError::WeightConflict {
                detail: "same model-version id has different bytes".into(),
            });
        }
        if let Some(predecessor) = version.record.supersedes() {
            if !chain.iter().any(|item| &item.id == predecessor) {
                return Err(StratError::WeightConflict {
                    detail: "model-version predecessor is absent".into(),
                });
            }
        } else if matches!(
            version.record,
            crate::SynthesisVersionGovernance::Adjustment(_)
        ) && !chain.is_empty()
        {
            return Err(StratError::WeightConflict {
                detail: "legacy model-version predecessor chain is not contiguous".into(),
            });
        }
        chain.push(version);
        Ok(())
    }

    pub fn append_version(&mut self, version: ModelVersion) -> Result<(), StratError> {
        self.restore_version(version.clone())?;
        self.notify_downstream(&version);
        Ok(())
    }

    pub fn resolve(&self, r: &ModelId) -> Result<&dyn ModelContract, StratError> {
        self.models
            .get(r)
            .map(|b| b.as_ref())
            .ok_or_else(|| StratError::UnknownModel(r.clone()))
    }

    pub fn resolve_arc(&self, r: &ModelId) -> Result<Arc<dyn ModelContract>, StratError> {
        self.models
            .get(r)
            .map(Arc::clone)
            .ok_or_else(|| StratError::UnknownModel(r.clone()))
    }

    pub fn versions(&self, r: &ModelId) -> &[ModelVersion] {
        self.versions.get(r).map(|v| v.as_slice()).unwrap_or(&[])
    }

    pub fn notify_downstream(&self, version: &ModelVersion) {
        for listener in self.listeners.borrow_mut().iter_mut() {
            listener(version);
        }
    }

    /// Push a fitted version onto the model's version chain and notify (B13).
    #[allow(dead_code)] // DEBT-040: strat seam/contract surface (DEBT-049 or global-seam CR)
    pub fn push_version(&mut self, version: ModelVersion) {
        let key = version.model.clone();
        if let Some(chain) = self.versions.get_mut(&key) {
            chain.push(version.clone());
        }
        self.notify_downstream(&version);
    }

    #[allow(dead_code)] // DEBT-040: strat seam/contract surface (DEBT-049 or global-seam CR)
    pub fn subscribe(&mut self, listener: Box<dyn FnMut(&ModelVersion) + Send>) {
        self.listeners.borrow_mut().push(listener);
    }
}

fn contract_signature(contract: &dyn ModelContract) -> String {
    let input = contract.input_schema();
    let output = contract.output_schema();
    let resources = contract.resources();
    format!(
        "{:?}|{:?}|{:?}|{}|{}",
        input.features, input.window, output.kind, resources.memory_bytes, resources.compute
    )
}
