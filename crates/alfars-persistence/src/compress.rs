//! Pure byte-level LZ4 compression and bounded decompression primitives
//! (ADR-009 Domain 1b).
//!
//! Exclusively encapsulates `lz4` (`lz4-sys` C-FFI) with zero OS filesystem
//! dependencies and zero container/domain format knowledge (`fs ⊥ compress`).
//! Provides anti-decompression-bomb ceilings for both raw blocks and LZ4 frame streams.

use std::io::{self, Read, Write};

use crate::error::PersistenceError;

const MIN_EXPLICIT_LEVEL: u32 = 1;
const MAX_EXPLICIT_LEVEL: u32 = 12;
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Compression effort level for LZ4 block and frame codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionLevel {
    /// LZ4 default fast compression mode.
    Fast,
    /// Explicit HC/frame compression level (`1..=12`).
    Level(u32),
}

impl CompressionLevel {
    fn validate(self) -> Result<Option<u32>, PersistenceError> {
        match self {
            Self::Fast => Ok(None),
            Self::Level(level) if (MIN_EXPLICIT_LEVEL..=MAX_EXPLICIT_LEVEL).contains(&level) => {
                Ok(Some(level))
            }
            Self::Level(level) => Err(PersistenceError::InvalidConfig(format!(
                "LZ4 compression level {level} is outside valid range {MIN_EXPLICIT_LEVEL}..={MAX_EXPLICIT_LEVEL}"
            ))),
        }
    }
}

/// Compresses `input` into a raw LZ4 block (without a length prefix).
///
/// Fails closed with `LimitExceeded` if `input.len() > i32::MAX` before
/// crossing the LZ4 C-FFI boundary.
pub fn compress_block(input: &[u8], level: CompressionLevel) -> Result<Vec<u8>, PersistenceError> {
    let explicit_level = level.validate()?;
    if i32::try_from(input.len()).is_err() {
        return Err(PersistenceError::LimitExceeded(format!(
            "LZ4 block input size {} exceeds i32::MAX",
            input.len()
        )));
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let mode = match explicit_level {
        None => Some(lz4::block::CompressionMode::DEFAULT),
        Some(lvl) => {
            let lvl_i32 = i32::try_from(lvl)
                .map_err(|_| PersistenceError::InvalidConfig(format!("invalid LZ4 level {lvl}")))?;
            Some(lz4::block::CompressionMode::HIGHCOMPRESSION(lvl_i32))
        }
    };
    lz4::block::compress(input, mode, false).map_err(|error| {
        PersistenceError::CompressionFailed(format!("LZ4 block compress: {error}"))
    })
}

/// Memory-bounded raw LZ4 block decompression when the exact expected
/// uncompressed byte length is known (e.g., from an authenticated header).
///
/// Fails closed **before** allocation if `expected_len > max_uncompressed_bytes`
/// (`DecompressionLimitExceeded`) or if lengths exceed `i32::MAX` (`LimitExceeded`).
/// Verifies that the decoded byte count equals `expected_len` exactly.
pub fn decompress_block_exact(
    compressed: &[u8],
    expected_len: usize,
    max_uncompressed_bytes: usize,
) -> Result<Vec<u8>, PersistenceError> {
    if expected_len > max_uncompressed_bytes {
        return Err(PersistenceError::DecompressionLimitExceeded {
            requested: u64::try_from(expected_len).unwrap_or(u64::MAX),
            limit: u64::try_from(max_uncompressed_bytes).unwrap_or(u64::MAX),
        });
    }
    if i32::try_from(compressed.len()).is_err() {
        return Err(PersistenceError::LimitExceeded(format!(
            "LZ4 compressed block length {} exceeds i32::MAX",
            compressed.len()
        )));
    }
    let expected_i32 = i32::try_from(expected_len).map_err(|_| {
        PersistenceError::LimitExceeded(format!(
            "LZ4 expected uncompressed length {expected_len} exceeds i32::MAX"
        ))
    })?;
    if expected_len == 0 {
        return if compressed.is_empty() {
            Ok(Vec::new())
        } else {
            Err(PersistenceError::DecompressionFailed(
                "non-empty LZ4 block cannot decode to zero expected bytes".into(),
            ))
        };
    }
    if compressed.is_empty() {
        return Err(PersistenceError::DecompressionFailed(
            "empty LZ4 block cannot decode to non-zero expected bytes".into(),
        ));
    }

    let mut out = Vec::new();
    out.try_reserve_exact(expected_len).map_err(|_| {
        PersistenceError::LimitExceeded(format!(
            "failed to allocate {expected_len} bytes for LZ4 block decompression"
        ))
    })?;
    out.resize(expected_len, 0);

    let decoded = lz4::block::decompress_to_buffer(compressed, Some(expected_i32), &mut out)
        .map_err(|error| {
            PersistenceError::DecompressionFailed(format!("LZ4 block decompress failed: {error}"))
        })?;
    if decoded != expected_len {
        return Err(PersistenceError::DecompressionFailed(format!(
            "LZ4 block decoded {decoded} bytes != expected {expected_len}"
        )));
    }
    Ok(out)
}

/// Memory-bounded raw LZ4 block decompression when only an upper safety ceiling
/// `max_uncompressed_bytes` is known.
///
/// Allocates strictly at most `max_uncompressed_bytes` bytes (growing
/// geometrically from an initial estimate up to the ceiling) and fails closed
/// if the block is malformed or would expand past `max_uncompressed_bytes`.
pub fn decompress_block_bounded(
    compressed: &[u8],
    max_uncompressed_bytes: usize,
) -> Result<Vec<u8>, PersistenceError> {
    if i32::try_from(compressed.len()).is_err() {
        return Err(PersistenceError::LimitExceeded(format!(
            "LZ4 compressed block length {} exceeds i32::MAX",
            compressed.len()
        )));
    }
    if i32::try_from(max_uncompressed_bytes).is_err() {
        return Err(PersistenceError::LimitExceeded(format!(
            "LZ4 max_uncompressed_bytes {max_uncompressed_bytes} exceeds i32::MAX"
        )));
    }
    if compressed.is_empty() {
        return Ok(Vec::new());
    }
    if max_uncompressed_bytes == 0 {
        return Err(PersistenceError::DecompressionLimitExceeded {
            requested: 1,
            limit: 0,
        });
    }

    let mut capacity = compressed
        .len()
        .saturating_mul(4)
        .clamp(64, max_uncompressed_bytes);
    loop {
        let cap_i32 = i32::try_from(capacity).map_err(|_| {
            PersistenceError::LimitExceeded(format!(
                "LZ4 decode buffer size {capacity} exceeds i32::MAX"
            ))
        })?;
        let mut out = Vec::new();
        out.try_reserve_exact(capacity).map_err(|_| {
            PersistenceError::LimitExceeded(format!(
                "failed to allocate {capacity} bytes for bounded LZ4 block decompression"
            ))
        })?;
        out.resize(capacity, 0);
        match lz4::block::decompress_to_buffer(compressed, Some(cap_i32), &mut out) {
            Ok(decoded) => {
                out.truncate(decoded);
                return Ok(out);
            }
            Err(_) if capacity < max_uncompressed_bytes => {
                capacity = capacity.saturating_mul(2).min(max_uncompressed_bytes);
            }
            Err(error) => {
                return Err(PersistenceError::DecompressionFailed(format!(
                    "bounded LZ4 block decompression failed (corrupt or exceeded {max_uncompressed_bytes}-byte ceiling): {error}"
                )));
            }
        }
    }
}

/// Streaming LZ4 frame encoder wrapping any `W: std::io::Write`.
pub struct Lz4StreamEncoder<W: Write> {
    inner: lz4::Encoder<W>,
}

impl<W: Write> Lz4StreamEncoder<W> {
    /// Creates a new LZ4 frame encoder writing compressed frames into `writer`.
    pub fn new(writer: W, level: CompressionLevel) -> Result<Self, PersistenceError> {
        let explicit_level = level.validate()?;
        let mut builder = lz4::EncoderBuilder::new();
        if let Some(lvl) = explicit_level {
            builder.level(lvl);
        }
        let inner = builder.build(writer).map_err(|error| {
            PersistenceError::CompressionFailed(format!("LZ4 stream encoder init failed: {error}"))
        })?;
        Ok(Self { inner })
    }

    /// Flushes buffered data, writes the LZ4 frame end-mark, and returns the
    /// underlying writer.
    pub fn finish(mut self) -> Result<W, PersistenceError> {
        self.inner.flush().map_err(|error| {
            PersistenceError::CompressionFailed(format!("LZ4 stream flush failed: {error}"))
        })?;
        let (writer, result) = self.inner.finish();
        result.map_err(|error| {
            PersistenceError::CompressionFailed(format!("LZ4 stream finish failed: {error}"))
        })?;
        Ok(writer)
    }
}

impl<W: Write> Write for Lz4StreamEncoder<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Memory-bounded streaming LZ4 frame decoder wrapping any `R: std::io::Read`.
///
/// Tracks cumulative emitted uncompressed bytes and immediately aborts if the
/// stream attempts to emit beyond `max_uncompressed_bytes`.
pub struct Lz4StreamDecoder<R: Read> {
    inner: lz4::Decoder<R>,
    max_uncompressed_bytes: u64,
    emitted: u64,
    limit_exceeded_requested: Option<u64>,
}

/// Specification alias for [`Lz4StreamDecoder`].
pub type BoundedLz4StreamDecoder<R> = Lz4StreamDecoder<R>;

impl<R: Read> Lz4StreamDecoder<R> {
    /// Creates a bounded LZ4 frame decoder permitting at most
    /// `max_uncompressed_bytes` uncompressed bytes to be emitted.
    pub fn new(reader: R, max_uncompressed_bytes: u64) -> Result<Self, PersistenceError> {
        let inner = lz4::Decoder::new(reader).map_err(|error| {
            PersistenceError::DecompressionFailed(format!(
                "LZ4 stream decoder init failed: {error}"
            ))
        })?;
        Ok(Self {
            inner,
            max_uncompressed_bytes,
            emitted: 0,
            limit_exceeded_requested: None,
        })
    }

    /// Returns the total uncompressed bytes emitted so far.
    pub fn bytes_read(&self) -> u64 {
        self.emitted
    }

    /// Consumes the decoder, verifying that the LZ4 frame end-mark and stream
    /// checksum were cleanly reached, and returns the underlying reader.
    pub fn finish(self) -> Result<R, PersistenceError> {
        if let Some(requested) = self.limit_exceeded_requested {
            return Err(PersistenceError::DecompressionLimitExceeded {
                requested,
                limit: self.max_uncompressed_bytes,
            });
        }
        let (reader, result) = self.inner.finish();
        result.map_err(|error| {
            PersistenceError::DecompressionFailed(format!(
                "LZ4 stream incomplete or checksum mismatch: {error}"
            ))
        })?;
        Ok(reader)
    }

    /// Drains the LZ4 frame stream into a `Vec<u8>`, enforcing
    /// `max_uncompressed_bytes`, fallible memory reservation, and strict
    /// LZ4 frame end-mark/checksum verification via [`Self::finish`].
    pub fn read_all_bounded(mut self) -> Result<Vec<u8>, PersistenceError> {
        let mut out = Vec::new();
        let mut chunk = [0u8; STREAM_CHUNK_BYTES];
        loop {
            match self.read(&mut chunk) {
                Ok(0) => {
                    let _ = self.finish()?;
                    return Ok(out);
                }
                Ok(n) => {
                    out.try_reserve(n).map_err(|_| {
                        PersistenceError::LimitExceeded(format!(
                            "failed to grow bounded LZ4 stream buffer by {n} bytes"
                        ))
                    })?;
                    out.extend_from_slice(&chunk[..n]);
                }
                Err(error) => {
                    if let Some(requested) = self.limit_exceeded_requested {
                        return Err(PersistenceError::DecompressionLimitExceeded {
                            requested,
                            limit: self.max_uncompressed_bytes,
                        });
                    }
                    return Err(PersistenceError::DecompressionFailed(format!(
                        "LZ4 stream decode failed: {error}"
                    )));
                }
            }
        }
    }
}

impl<R: Read> Read for Lz4StreamDecoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(requested) = self.limit_exceeded_requested {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "LZ4 stream decompression limit exceeded: requested {requested}, limit {}",
                    self.max_uncompressed_bytes
                ),
            ));
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let remaining = self.max_uncompressed_bytes.saturating_sub(self.emitted);
        if remaining == 0 {
            let mut probe = [0u8; 1];
            let n = self.inner.read(&mut probe)?;
            if n == 0 {
                return Ok(0);
            }
            let requested = self.emitted.saturating_add(n as u64);
            self.limit_exceeded_requested = Some(requested);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "LZ4 stream decompression limit exceeded: requested {requested}, limit {}",
                    self.max_uncompressed_bytes
                ),
            ));
        }
        let allowed = usize::try_from(remaining)
            .unwrap_or(usize::MAX)
            .min(buf.len());
        let n = self.inner.read(&mut buf[..allowed])?;
        if n == 0 {
            return Ok(0);
        }
        let next = self.emitted.saturating_add(n as u64);
        if next > self.max_uncompressed_bytes {
            self.limit_exceeded_requested = Some(next);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "LZ4 stream decompression limit exceeded: requested {next}, limit {}",
                    self.max_uncompressed_bytes
                ),
            ));
        }
        self.emitted = next;
        Ok(n)
    }
}

/// Convenience helper that decodes an entire LZ4 frame stream from `reader`
/// while strictly bounding total uncompressed output to `max_uncompressed_bytes`.
pub fn read_stream_bounded<R: Read>(
    reader: R,
    max_uncompressed_bytes: u64,
) -> Result<Vec<u8>, PersistenceError> {
    Lz4StreamDecoder::new(reader, max_uncompressed_bytes)?.read_all_bounded()
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn block_compress_and_decompress_roundtrip_fast_and_hc() {
        let payload = b"quantitative-alpha-factor-plane-".repeat(256);
        for level in [
            CompressionLevel::Fast,
            CompressionLevel::Level(4),
            CompressionLevel::Level(12),
        ] {
            let compressed = compress_block(&payload, level).unwrap();
            assert!(compressed.len() < payload.len());
            let exact = decompress_block_exact(&compressed, payload.len(), payload.len()).unwrap();
            assert_eq!(exact, payload);
            let bounded = decompress_block_bounded(&compressed, payload.len() * 2).unwrap();
            assert_eq!(bounded, payload);
        }

        // Empty roundtrip.
        let empty = compress_block(&[], CompressionLevel::Fast).unwrap();
        assert!(empty.is_empty());
        assert!(decompress_block_exact(&empty, 0, 16).unwrap().is_empty());
        assert!(decompress_block_bounded(&empty, 16).unwrap().is_empty());
    }

    #[test]
    fn block_rejects_invalid_level_decompression_bomb_and_corruption() {
        assert!(matches!(
            compress_block(b"abc", CompressionLevel::Level(0)),
            Err(PersistenceError::InvalidConfig(_))
        ));
        assert!(matches!(
            compress_block(b"abc", CompressionLevel::Level(13)),
            Err(PersistenceError::InvalidConfig(_))
        ));

        // 1 MiB zero bomb compresses to a few KiB.
        let bomb_plain = vec![0u8; 1024 * 1024];
        let bomb = compress_block(&bomb_plain, CompressionLevel::Fast).unwrap();
        assert!(bomb.len() < 8 * 1024);

        // Exact API fails BEFORE allocation when expected > max.
        assert!(matches!(
            decompress_block_exact(&bomb, bomb_plain.len(), 64 * 1024),
            Err(PersistenceError::DecompressionLimitExceeded {
                requested: 1_048_576,
                limit: 65_536
            })
        ));

        // Bounded API refuses to expand past 64 KiB.
        assert!(matches!(
            decompress_block_bounded(&bomb, 64 * 1024),
            Err(PersistenceError::DecompressionFailed(_))
        ));

        // Corrupted/truncated block fails closed.
        let truncated = &bomb[..bomb.len() / 2];
        assert!(matches!(
            decompress_block_exact(truncated, bomb_plain.len(), bomb_plain.len()),
            Err(PersistenceError::DecompressionFailed(_))
        ));
    }

    #[test]
    fn stream_encoder_decoder_roundtrip_and_bomb_protection() {
        let payload = b"tushare-raw-envelope-line-0123456789\n".repeat(4000);
        let mut enc = Lz4StreamEncoder::new(Vec::new(), CompressionLevel::Level(4)).unwrap();
        enc.write_all(&payload).unwrap();
        let compressed = enc.finish().unwrap();
        assert!(compressed.len() < payload.len() / 5);

        let decoded = read_stream_bounded(Cursor::new(&compressed), payload.len() as u64).unwrap();
        assert_eq!(decoded, payload);

        // Exact-limit + 1 byte excess triggers DecompressionLimitExceeded immediately.
        let tiny_limit = (payload.len() as u64) - 1;
        assert!(matches!(
            read_stream_bounded(Cursor::new(&compressed), tiny_limit),
            Err(PersistenceError::DecompressionLimitExceeded { limit, .. }) if limit == tiny_limit
        ));

        // Decompression bomb: 4 MiB of zeros vs 16 KiB limit.
        let mut bomb_enc = Lz4StreamEncoder::new(Vec::new(), CompressionLevel::Fast).unwrap();
        let zeros = vec![0u8; 64 * 1024];
        for _ in 0..64 {
            bomb_enc.write_all(&zeros).unwrap();
        }
        let bomb_stream = bomb_enc.finish().unwrap();
        assert!(bomb_stream.len() < 32 * 1024);
        assert!(matches!(
            read_stream_bounded(Cursor::new(&bomb_stream), 16 * 1024),
            Err(PersistenceError::DecompressionLimitExceeded { limit: 16_384, .. })
        ));

        // Truncated stream fails closed with DecompressionFailed.
        let bad_stream = &compressed[..compressed.len() / 2];
        assert!(matches!(
            read_stream_bounded(Cursor::new(bad_stream), payload.len() as u64 * 2),
            Err(PersistenceError::DecompressionFailed(_))
        ));
    }
}
