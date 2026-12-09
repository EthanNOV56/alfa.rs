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

/// Decodes an entire LZ4 frame stream from `reader` while strictly bounding
/// total emitted uncompressed output to `max_uncompressed_bytes` and verifying
/// the LZ4 frame end-mark and stream checksum.
pub fn read_stream_bounded<R: Read>(
    reader: R,
    max_uncompressed_bytes: u64,
) -> Result<Vec<u8>, PersistenceError> {
    let mut decoder = lz4::Decoder::new(reader).map_err(|error| {
        PersistenceError::DecompressionFailed(format!("LZ4 stream decoder init failed: {error}"))
    })?;
    let mut out = Vec::new();
    let mut chunk = [0u8; STREAM_CHUNK_BYTES];
    let mut emitted = 0u64;

    loop {
        let remaining = max_uncompressed_bytes.saturating_sub(emitted);
        if remaining == 0 {
            let mut probe = [0u8; 1];
            let n = decoder.read(&mut probe).map_err(|error| {
                PersistenceError::DecompressionFailed(format!("LZ4 stream decode failed: {error}"))
            })?;
            if n == 0 {
                break;
            }
            return Err(PersistenceError::DecompressionLimitExceeded {
                requested: emitted.saturating_add(n as u64),
                limit: max_uncompressed_bytes,
            });
        }
        let allowed = usize::try_from(remaining)
            .unwrap_or(usize::MAX)
            .min(chunk.len());
        let n = decoder.read(&mut chunk[..allowed]).map_err(|error| {
            PersistenceError::DecompressionFailed(format!("LZ4 stream decode failed: {error}"))
        })?;
        if n == 0 {
            break;
        }
        let next = emitted.saturating_add(n as u64);
        if next > max_uncompressed_bytes {
            return Err(PersistenceError::DecompressionLimitExceeded {
                requested: next,
                limit: max_uncompressed_bytes,
            });
        }
        out.try_reserve(n).map_err(|_| {
            PersistenceError::LimitExceeded(format!(
                "failed to grow bounded LZ4 stream buffer by {n} bytes"
            ))
        })?;
        out.extend_from_slice(&chunk[..n]);
        emitted = next;
    }

    let (_reader, result) = decoder.finish();
    result.map_err(|error| {
        PersistenceError::DecompressionFailed(format!(
            "LZ4 stream incomplete or checksum mismatch: {error}"
        ))
    })?;
    Ok(out)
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
        }

        // Empty roundtrip.
        let empty = compress_block(&[], CompressionLevel::Fast).unwrap();
        assert!(empty.is_empty());
        assert!(decompress_block_exact(&empty, 0, 16).unwrap().is_empty());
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
