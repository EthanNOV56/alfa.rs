//! Bounded JSON parsing, canonical JSON serialization, and closed canonical binary wire codec.

pub mod canonical_json;
pub mod json;
pub mod wire;

#[cfg(test)]
mod tests;
