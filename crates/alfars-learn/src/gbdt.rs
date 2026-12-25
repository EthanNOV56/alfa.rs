//! Pure-Rust ArborSum GBDT isolation subtree (`params` <- `booster`, LightGBM `.txt`
//! serialization interop) and zero-I/O `FeatureColumnSource` trait port (`L2a`).

use crate::error::LearnError;

pub mod booster;
pub mod params;

/// Zero-I/O, read-only columnar feature source consumed by bounded streaming GBDT training.
///
/// Object-safe so callers may supply either stack-backed in-memory matrices or L3 disk-spilled
/// column stores without coupling `alfars-learn` to filesystem or scratch-directory primitives.
pub trait FeatureColumnSource {
    /// Number of feature columns.
    fn features(&self) -> usize;

    /// Total number of rows addressable in `0..self.rows()`.
    fn rows(&self) -> usize;

    /// Verify internal invariants (integrity hashes, sealed state, or buffer bounds) prior to
    /// and immediately following streaming GBDT training.
    fn validate(&self) -> Result<(), LearnError>;

    /// Stream `(sample_position, value)` pairs for `feature` at each row index in `rows`.
    fn gather_column(
        &self,
        feature: usize,
        rows: &[usize],
        consume: &mut dyn FnMut(usize, f64),
    ) -> Result<(), LearnError>;

    /// Materialize a contiguous row-major `(rows.len() x self.features())` block for streaming
    /// quantization and inference.
    fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, LearnError>;
}
