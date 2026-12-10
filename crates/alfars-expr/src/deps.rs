//! Minimal dependency declaration and internal forward-edge graph
//! (retained for Stage 1b quarantine into `legacy::registry`).

use std::collections::{HashMap, HashSet, VecDeque};

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_core::ids::DatasetHandle;

#[derive(Debug, Clone, PartialEq)]
pub struct Dependency {
    pub kind: DependencyKind,
    pub role: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DependencyKind {
    Factor(FactorId),
    Data(DatasetHandle),
}

#[derive(Clone)]
pub struct DependencyGraph {
    /// factor -> direct dependents (forward edges).
    forward: HashMap<FactorId, Vec<FactorId>>,
}

impl Default for DependencyGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl DependencyGraph {
    pub fn new() -> Self {
        Self {
            forward: HashMap::new(),
        }
    }

    pub(crate) fn register_factor_edges(&mut self, dependent: &FactorId, deps: &[Dependency]) {
        for dep in deps {
            if let DependencyKind::Factor(upstream) = &dep.kind {
                let dependents = self.forward.entry(upstream.clone()).or_default();
                if !dependents.contains(dependent) {
                    dependents.push(dependent.clone());
                }
            }
        }
    }

    pub(crate) fn transitive_dependents(&self, seed: &FactorId) -> Vec<FactorId> {
        let mut queue: VecDeque<FactorId> = VecDeque::from([seed.clone()]);
        let mut visited: HashSet<FactorId> = HashSet::new();
        let mut order: Vec<FactorId> = Vec::new();
        while let Some(f) = queue.pop_front() {
            if !visited.insert(f.clone()) {
                continue;
            }
            order.push(f.clone());
            if let Some(deps) = self.forward.get(&f) {
                for d in deps {
                    if !visited.contains(d) {
                        queue.push_back(d.clone());
                    }
                }
            }
        }
        order
    }
}
