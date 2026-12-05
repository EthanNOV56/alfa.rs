//! Exact-length canonical JSON serialization and streaming SHA-256 hashing.

use std::fmt;
use std::io::{self, Write};

use serde::Serialize;
use sha2::{Digest, Sha256};

/// Errors produced by exact canonical JSON sizing and serialization.
#[derive(Debug)]
pub enum CanonicalJsonError {
    /// `serde_json` failed to serialize the value.
    Serialization(serde_json::Error),
    /// Serialized output would exceed the caller's byte cap.
    SizeLimit { required: usize, limit: usize },
    /// Byte counter overflowed `u64` or `usize`.
    LengthOverflow,
    /// Caller-provided slice is smaller than the counted length.
    OutputTooSmall { required: usize, available: usize },
    /// Second pass wrote a different byte count than the counting pass.
    LengthMismatch { expected: usize, written: usize },
}

impl fmt::Display for CanonicalJsonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serialization(error) => error.fmt(formatter),
            Self::SizeLimit { required, limit } => {
                write!(
                    formatter,
                    "canonical JSON requires {required} bytes, limit is {limit}"
                )
            }
            Self::LengthOverflow => formatter.write_str("canonical JSON length overflow"),
            Self::OutputTooSmall {
                required,
                available,
            } => write!(
                formatter,
                "canonical JSON requires {required} bytes, output has {available}"
            ),
            Self::LengthMismatch { expected, written } => write!(
                formatter,
                "canonical JSON counted {expected} bytes but wrote {written}"
            ),
        }
    }
}

impl std::error::Error for CanonicalJsonError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Serialization(error) => Some(error),
            Self::SizeLimit { .. }
            | Self::LengthOverflow
            | Self::OutputTooSmall { .. }
            | Self::LengthMismatch { .. } => None,
        }
    }
}

struct CountingSink {
    length: u64,
    overflowed: bool,
}

impl CountingSink {
    const fn new() -> Self {
        Self {
            length: 0,
            overflowed: false,
        }
    }
}

impl Write for CountingSink {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let added = u64::try_from(buffer.len()).map_err(|_| {
            self.overflowed = true;
            io::Error::from(io::ErrorKind::FileTooLarge)
        })?;
        match self.length.checked_add(added) {
            Some(length) => self.length = length,
            None => {
                self.overflowed = true;
                return Err(io::ErrorKind::FileTooLarge.into());
            }
        }
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct SliceSink<'a> {
    output: &'a mut [u8],
    position: usize,
}

impl Write for SliceSink<'_> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let end = self
            .position
            .checked_add(buffer.len())
            .ok_or(io::ErrorKind::FileTooLarge)?;
        let target = self
            .output
            .get_mut(self.position..end)
            .ok_or(io::ErrorKind::WriteZero)?;
        target.copy_from_slice(buffer);
        self.position = end;
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Counting SHA-256 sink usable by canonical JSON and raw archive writers.
pub struct Sha256Sink {
    hasher: Sha256,
    length: u64,
}

impl fmt::Debug for Sha256Sink {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Sha256Sink")
            .field("length", &self.length)
            .finish_non_exhaustive()
    }
}

impl Sha256Sink {
    /// Creates an empty SHA-256 streaming sink.
    #[must_use]
    pub fn new() -> Self {
        Self {
            hasher: Sha256::new(),
            length: 0,
        }
    }

    /// Finalizes the stream and returns `(total_bytes, sha256_digest)`.
    #[must_use]
    pub fn finish(self) -> (u64, [u8; 32]) {
        let digest = self.hasher.finalize();
        let mut output = [0u8; 32];
        output.copy_from_slice(&digest);
        (self.length, output)
    }
}

impl Default for Sha256Sink {
    fn default() -> Self {
        Self::new()
    }
}

impl Write for Sha256Sink {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let added = u64::try_from(buffer.len())
            .map_err(|_| io::Error::from(io::ErrorKind::FileTooLarge))?;
        self.length = self
            .length
            .checked_add(added)
            .ok_or(io::ErrorKind::FileTooLarge)?;
        self.hasher.update(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Counts exact compact `serde_json` bytes without allocating an output buffer.
///
/// Callers must pass canonical carriers (struct declaration order and `BTreeMap`s);
/// this helper does not reorder an arbitrary `Serialize` implementation.
pub fn canonical_json_exact_len<T: Serialize + ?Sized>(
    value: &T,
) -> Result<usize, CanonicalJsonError> {
    let mut sink = CountingSink::new();
    if let Err(error) = serde_json::to_writer(&mut sink, value) {
        return if sink.overflowed {
            Err(CanonicalJsonError::LengthOverflow)
        } else {
            Err(CanonicalJsonError::Serialization(error))
        };
    }
    usize::try_from(sink.length).map_err(|_| CanonicalJsonError::LengthOverflow)
}

/// Counts first, then writes exact compact JSON into caller-owned storage.
pub fn canonical_json_write_to<T: Serialize + ?Sized>(
    value: &T,
    output: &mut [u8],
) -> Result<usize, CanonicalJsonError> {
    let required = canonical_json_exact_len(value)?;
    if output.len() < required {
        return Err(CanonicalJsonError::OutputTooSmall {
            required,
            available: output.len(),
        });
    }
    let mut sink = SliceSink {
        output,
        position: 0,
    };
    serde_json::to_writer(&mut sink, value).map_err(CanonicalJsonError::Serialization)?;
    if sink.position != required {
        return Err(CanonicalJsonError::LengthMismatch {
            expected: required,
            written: sink.position,
        });
    }
    Ok(required)
}

/// Serializes `value` to exact compact JSON in an allocated `Vec<u8>`.
pub fn canonical_json_to_vec<T: Serialize + ?Sized>(
    value: &T,
) -> Result<Vec<u8>, CanonicalJsonError> {
    canonical_json_to_vec_bounded(value, usize::MAX)
}

/// Serializes `value` to exact compact JSON, rejecting outputs exceeding `max_bytes` before allocation.
pub fn canonical_json_to_vec_bounded<T: Serialize + ?Sized>(
    value: &T,
    max_bytes: usize,
) -> Result<Vec<u8>, CanonicalJsonError> {
    let required = canonical_json_exact_len(value)?;
    if required > max_bytes {
        return Err(CanonicalJsonError::SizeLimit {
            required,
            limit: max_bytes,
        });
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(required)
        .map_err(|_| CanonicalJsonError::SizeLimit {
            required,
            limit: max_bytes,
        })?;
    output.resize(required, 0);
    let written = canonical_json_write_to(value, &mut output)?;
    if written != output.len() {
        return Err(CanonicalJsonError::LengthMismatch {
            expected: output.len(),
            written,
        });
    }
    Ok(output)
}
