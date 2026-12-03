//! Versioned config storage with traceable layered merging
//! (persistence-surface §1.6; algo A-04).

use alfars_core::temporal::Timestamp;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use super::error::PersistenceError;
use super::{PersistenceStore, StoreState};

#[derive(Debug, Clone, PartialEq)]
pub struct ConfigVersion {
    pub id: String,
    pub layers: Vec<ConfigLayer>,
    pub merged: String,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConfigLayer {
    pub name: String,
    pub content: String,
    pub source: String,
    pub version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigMergeMode {
    Override,
    Prepend,
    Append,
    RejectConflict,
}

pub struct ConfigStore {
    state: Arc<Mutex<StoreState>>,
}

impl ConfigStore {
    pub fn new(store: &PersistenceStore) -> Self {
        Self {
            state: Arc::clone(&store.state),
        }
    }

    pub fn save(&self, version: &ConfigVersion) -> Result<(), PersistenceError> {
        let mut st = super::lock_store_state(&self.state)?;
        st.configs.insert(version.id.clone(), version.clone());
        Ok(())
    }

    pub fn load(&self, id: &str) -> Result<ConfigVersion, PersistenceError> {
        let st = super::lock_store_state(&self.state)?;
        st.configs
            .get(id)
            .cloned()
            .ok_or(PersistenceError::NotFound)
    }

    /// Merge layers into effective content; layer list stays traceable via
    /// `ConfigVersion.layers`. Lines are `key=value` (algo A-04).
    pub fn merge(
        &self,
        layers: &[ConfigLayer],
        mode: ConfigMergeMode,
    ) -> Result<String, PersistenceError> {
        match mode {
            ConfigMergeMode::Override => {
                let mut map: BTreeMap<String, String> = BTreeMap::new();
                for layer in layers {
                    for (k, v) in parse_lines(&layer.content) {
                        map.insert(k, v);
                    }
                }
                Ok(map
                    .into_iter()
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect::<Vec<_>>()
                    .join("\n"))
            }
            ConfigMergeMode::Append => Ok(layers
                .iter()
                .map(|l| l.content.clone())
                .collect::<Vec<_>>()
                .join("\n")),
            ConfigMergeMode::Prepend => Ok(layers
                .iter()
                .rev()
                .map(|l| l.content.clone())
                .collect::<Vec<_>>()
                .join("\n")),
            ConfigMergeMode::RejectConflict => {
                let mut seen: BTreeMap<String, String> = BTreeMap::new();
                let mut out = Vec::new();
                for layer in layers {
                    for (k, v) in parse_lines(&layer.content) {
                        match seen.get(&k) {
                            Some(prev) if prev != &v => {
                                return Err(PersistenceError::Internal(format!(
                                    "conflicting key {k} across layers"
                                )));
                            }
                            _ => {}
                        }
                        seen.insert(k.clone(), v.clone());
                        out.push(format!("{k}={v}"));
                    }
                }
                Ok(out.join("\n"))
            }
        }
    }
}

fn parse_lines(content: &str) -> Vec<(String, String)> {
    content
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let (k, v) = line.split_once('=')?;
            Some((k.trim().to_string(), v.trim().to_string()))
        })
        .collect()
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::ids::StorageHandle;
    use alfars_core::temporal::Timestamp;

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "v1".into())
    }

    fn layer(name: &str, content: &str) -> ConfigLayer {
        ConfigLayer {
            name: name.into(),
            content: content.into(),
            source: "test".into(),
            version: "1".into(),
        }
    }

    #[test]
    fn config_merge_traceable() {
        let s = store();
        let cs = ConfigStore::new(&s);
        let l1 = layer("base", "a=1\nb=2");
        let l2 = layer("override", "b=9\nc=3");
        let merged = cs
            .merge(&[l1.clone(), l2.clone()], ConfigMergeMode::Override)
            .unwrap();
        assert_eq!(merged, "a=1\nb=9\nc=3");
        // Traceability: save version keeps both layers and the merged output.
        let version = ConfigVersion {
            id: "cfg-1".into(),
            layers: vec![l1, l2],
            merged: merged.clone(),
            at: Timestamp(1),
        };
        cs.save(&version).unwrap();
        let loaded = cs.load("cfg-1").unwrap();
        assert_eq!(loaded.layers.len(), 2);
        assert_eq!(loaded.merged, merged);
        // Conflict rejection is explicit, not silent.
        let conflict = cs.merge(
            &[layer("a", "k=1"), layer("b", "k=2")],
            ConfigMergeMode::RejectConflict,
        );
        assert!(conflict.is_err());
    }
}
