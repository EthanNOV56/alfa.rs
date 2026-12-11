//! Policy-quarantined legacy warehouse stacks (`["alfars-lab"]` allowlist only).
//!
//! One-way quarantine: core modules never import `crate::legacy::*`, crate root
//! `lib.rs` never re-exports `legacy::*`, and `tools/policy.toml` mechanically
//! forbids inherent `impl <CoreType>` blocks inside this subtree.

pub mod execution_storage;
pub mod w2_diag;
