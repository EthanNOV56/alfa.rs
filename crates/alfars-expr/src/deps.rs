//! Dependency graph (L2-P3; cr-l2-009 A-18).

use std::collections::{HashMap, HashSet, VecDeque};

use alfars_core::ids::DatasetHandle;
use alfars_core::time::Timestamp;

use super::registry::FactorContract;
use super::registry::FactorId;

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

#[derive(Debug, Clone, PartialEq)]
pub struct UpstreamChange {
    pub kind: ChangeKind,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChangeKind {
    Data(DatasetHandle),
    Operator(super::operator::OperatorId),
    Factor(FactorId),
}

#[derive(Clone)]
pub struct DependencyGraph {
    /// factor → direct dependents (forward edges).
    forward: HashMap<FactorId, Vec<FactorId>>,
    /// canonical operator name → factors using it (reverse index, F-1).
    by_operator: HashMap<String, Vec<FactorId>>,
    /// dataset ordinal → factors depending on it.
    by_data: HashMap<u64, Vec<FactorId>>,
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
            by_operator: HashMap::new(),
            by_data: HashMap::new(),
        }
    }

    pub fn register(&mut self, contract: &FactorContract) {
        for dep in &contract.dependencies {
            match &dep.kind {
                DependencyKind::Factor(f) => {
                    let dependents = self.forward.entry(f.clone()).or_default();
                    if !dependents.contains(&contract.id) {
                        dependents.push(contract.id.clone());
                    }
                }
                DependencyKind::Data(ds) => {
                    let dependents = self.by_data.entry(ds.0).or_default();
                    if !dependents.contains(&contract.id) {
                        dependents.push(contract.id.clone());
                    }
                }
            }
        }
        for op in &contract.operator_refs {
            let dependents = self.by_operator.entry(op.0.clone()).or_default();
            if !dependents.contains(&contract.id) {
                dependents.push(contract.id.clone());
            }
        }
    }

    pub fn dependents(&self, id: &FactorId) -> Vec<FactorId> {
        let mut dependents = self.forward.get(id).cloned().unwrap_or_default();
        dependents.sort_by_key(FactorId::as_u64);
        dependents
    }

    /// Mark downstream factors stale and return the recompute candidate set
    /// (BFS transitive closure; no recompute execution here, A-18.3).
    pub fn invalidate(&mut self, change: &UpstreamChange) -> Vec<FactorId> {
        let seeds: Vec<FactorId> = match &change.kind {
            ChangeKind::Data(ds) => self.by_data.get(&ds.0).cloned().unwrap_or_default(),
            ChangeKind::Operator(op) => self.by_operator.get(&op.0).cloned().unwrap_or_default(),
            ChangeKind::Factor(f) => vec![f.clone()],
        };
        let mut queue: VecDeque<FactorId> = seeds.into_iter().collect();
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
