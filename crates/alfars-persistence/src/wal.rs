//! Pure physical append-only SHA-256 hash-chained Write-Ahead Log (ADR-009 Domain 5).
//!
//! Depends strictly on `{atomic, fs, error}` (`blob ⊥ checkpoint ⊥ wal`; zero
//! `legacy`, zero business event DTO coupling).
//!
//! ## Wire Format (Little-Endian, Zero `unsafe`)
//! - **File Header (16 bytes at offset `0`)**:
//!   `b"AFWAL001"` (8B) | `version = 1u16` (2B) | `flags = 0u16` (2B) | `reserved = 0u32` (4B)
//! - **Frame Layout (`84 + payload_len` bytes)**:
//!   `b"WFRM"` (4B) | `ver = 1u16` (2B) | `flags = 0u16` (2B) | `seq: u64` (8B) |
//!   `payload_len: u32` (4B) | `prev_hash: [u8; 32]` (32B) | `payload: [u8; payload_len]` |
//!   `frame_hash: [u8; 32]` (32B)
//! - **Domain-Separated Hash Chain**:
//!   `H_i = SHA-256(b"alfars.wal.frame.v1\0" || ver_LE || flags_LE || seq_LE || payload_len_LE || prev_hash || payload)`
//!   with genesis `H_{-1} = [0u8; 32]`.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::atomic::lock::ExclusiveFileLock;
use crate::error::PersistenceError;

const FILE_HEADER_MAGIC: &[u8; 8] = b"AFWAL001";
const FILE_HEADER_BYTES: u64 = 16;
const FILE_FORMAT_VERSION: u16 = 1;

const FRAME_MAGIC: &[u8; 4] = b"WFRM";
const FRAME_VERSION: u16 = 1;
const FRAME_HEADER_BYTES: usize = 52;
const FRAME_TRAILER_BYTES: usize = 32;
const FRAME_OVERHEAD_BYTES: u64 = (FRAME_HEADER_BYTES + FRAME_TRAILER_BYTES) as u64; // 84 bytes
const FRAME_HASH_DOMAIN: &[u8] = b"alfars.wal.frame.v1\0";

/// Monotonic 0-based logical frame sequence number within a WAL stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WalSeq(pub u64);

/// Physical byte offset of a frame header from byte 0 of the WAL file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WalOffset(pub u64);

/// Policy governing how [`WalStore::open`] handles a trailing incomplete frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalOpenMode {
    /// Fail closed on any trailing incomplete frame (zero mutations; suitable for forensic audits).
    ReadOnlyStrict,
    /// Open for appending; fail closed even on trailing incomplete frames without truncating.
    ReadWriteStrict,
    /// Open for appending; if and only if the final frame at EOF is a torn/incomplete write
    /// (with zero preceding corruption), truncate back to the last valid frame boundary and `fsync`.
    ReadWriteRecoverTail,
}

/// Physical sync cadence for appended frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalSyncPolicy {
    /// Call `file.sync_all()` before returning from every `append` / `append_batch`.
    EveryWrite,
    /// Write to OS page cache; caller explicitly invokes [`WalStore::sync`] at commit boundaries.
    ExplicitSync,
}

/// Mandatory bounds and physical durability configuration for a WAL file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalConfig {
    pub path: PathBuf,
    pub open_mode: WalOpenMode,
    pub sync_policy: WalSyncPolicy,
    pub max_frame_payload_bytes: usize,
    pub max_file_bytes: u64,
    pub unix_mode: u32,
}

impl WalConfig {
    /// Validates all WAL configuration bounds fail-closed.
    pub fn validate(&self) -> Result<(PathBuf, String), PersistenceError> {
        if !self.path.is_absolute()
            || self
                .path
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
        {
            return Err(PersistenceError::InvalidConfig(
                "WalConfig::path must be an absolute, lexically normalized path".into(),
            ));
        }
        let parent = self.path.parent().ok_or_else(|| {
            PersistenceError::InvalidConfig("WalConfig::path must have a parent directory".into())
        })?;
        let file_name = self
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                PersistenceError::InvalidConfig(
                    "WalConfig::path must end with a valid UTF-8 filename".into(),
                )
            })?;
        if file_name.is_empty()
            || file_name == "."
            || file_name == ".."
            || file_name.contains('/')
            || file_name.contains('\\')
            || file_name.contains('\0')
        {
            return Err(PersistenceError::InvalidConfig(format!(
                "WalConfig filename {file_name:?} must be a single literal component"
            )));
        }
        if self.max_frame_payload_bytes == 0 || u32::try_from(self.max_frame_payload_bytes).is_err()
        {
            return Err(PersistenceError::InvalidConfig(
                "WalConfig::max_frame_payload_bytes must be in 1..=u32::MAX".into(),
            ));
        }
        let min_file_bytes = FILE_HEADER_BYTES
            .saturating_add(FRAME_OVERHEAD_BYTES)
            .saturating_add(self.max_frame_payload_bytes as u64);
        if self.max_file_bytes < min_file_bytes {
            return Err(PersistenceError::InvalidConfig(format!(
                "WalConfig::max_file_bytes {} must be >= {min_file_bytes} (16B header + 84B frame overhead + max_frame_payload_bytes)",
                self.max_file_bytes
            )));
        }
        Ok((parent.to_path_buf(), file_name.to_owned()))
    }
}

/// One verified decoded frame returned during append or replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecord {
    pub seq: WalSeq,
    pub offset: WalOffset,
    pub prev_hash: [u8; 32],
    pub frame_hash: [u8; 32],
    pub payload: Vec<u8>,
}

/// Summary produced when opening, recovering, or verifying a WAL file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecoveryReport {
    pub valid_frames: u64,
    pub valid_bytes: u64,
    pub last_seq: Option<WalSeq>,
    pub head_hash: [u8; 32],
    pub truncated_tail_bytes: u64,
}

/// Current live WAL telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalStats {
    pub frame_count: u64,
    pub file_bytes: u64,
    pub next_seq: WalSeq,
    pub head_hash: [u8; 32],
}

/// Pure physical append-only hash-chained Write-Ahead Log handle.
pub struct WalStore {
    file: File,
    _lock: Option<ExclusiveFileLock>,
    config: WalConfig,
    stats: WalStats,
    healthy: bool,
}

fn encode_file_header() -> [u8; 16] {
    let mut header = [0u8; 16];
    header[0..8].copy_from_slice(FILE_HEADER_MAGIC);
    header[8..10].copy_from_slice(&FILE_FORMAT_VERSION.to_le_bytes());
    header[10..12].copy_from_slice(&0u16.to_le_bytes());
    header[12..16].copy_from_slice(&0u32.to_le_bytes());
    header
}

fn compute_frame_hash(
    ver: u16,
    flags: u16,
    seq: u64,
    payload_len: u32,
    prev_hash: &[u8; 32],
    payload: &[u8],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(FRAME_HASH_DOMAIN);
    hasher.update(ver.to_le_bytes());
    hasher.update(flags.to_le_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(payload_len.to_le_bytes());
    hasher.update(prev_hash);
    hasher.update(payload);
    hasher.finalize().into()
}

fn encode_frame_into(
    buf: &mut Vec<u8>,
    seq: u64,
    prev_hash: &[u8; 32],
    payload: &[u8],
) -> Result<[u8; 32], PersistenceError> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        PersistenceError::LimitExceeded("WAL frame payload length exceeds u32::MAX".into())
    })?;
    let frame_hash = compute_frame_hash(FRAME_VERSION, 0, seq, payload_len, prev_hash, payload);
    buf.extend_from_slice(FRAME_MAGIC);
    buf.extend_from_slice(&FRAME_VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&seq.to_le_bytes());
    buf.extend_from_slice(&payload_len.to_le_bytes());
    buf.extend_from_slice(prev_hash);
    buf.extend_from_slice(payload);
    buf.extend_from_slice(&frame_hash);
    Ok(frame_hash)
}

fn open_wal_readonly(path: &Path) -> Result<File, PersistenceError> {
    let parent = path.parent().ok_or_else(|| {
        PersistenceError::InvalidConfig("WAL path has no parent directory".into())
    })?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| PersistenceError::InvalidConfig("WAL path has non-UTF-8 filename".into()))?;

    #[cfg(unix)]
    {
        let dir = crate::fs::unix::UnixStableDirectory::open(parent)?;
        dir.open_regular_nofollow(name, None)
    }
    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;

        let _ = name;
        let _guard = crate::fs::windows::WindowsStableDirectory::open(parent)
            .map_err(PersistenceError::Io)?;
        let meta = std::fs::symlink_metadata(path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else {
                PersistenceError::Io(format!("WAL stat failed: {error}"))
            }
        })?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(PersistenceError::Integrity(
                "WAL path must be a non-symlink regular file".into(),
            ));
        }
        OpenOptions::new()
            .read(true)
            .custom_flags(0x0020_0000)
            .open(path)
            .map_err(|error| PersistenceError::Io(format!("WAL open readonly failed: {error}")))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (parent, name);
        Err(PersistenceError::UnsupportedFilesystem(
            "WAL is unsupported on this platform".into(),
        ))
    }
}

fn open_or_create_wal_rw(
    parent: &Path,
    file_name: &str,
    unix_mode: u32,
) -> Result<(File, bool), PersistenceError> {
    #[cfg(unix)]
    {
        let dir = crate::fs::unix::UnixStableDirectory::open(parent)?;
        match dir.stat_nofollow(file_name) {
            Ok(meta) => {
                if meta.is_symlink || !meta.is_file || meta.nlink != 1 {
                    return Err(PersistenceError::Integrity(format!(
                        "WAL file {file_name:?} must be a single-link regular file"
                    )));
                }
                let file =
                    crate::fs::unix::open_or_create_regular_nofollow(&dir, file_name, unix_mode)?;
                Ok((file, false))
            }
            Err(PersistenceError::NotFound) => {
                let mut file = dir.create_exclusive_temp(file_name, unix_mode)?;
                let header = encode_file_header();
                if let Err(error) = file.write_all(&header).and_then(|()| file.sync_all()) {
                    drop(file);
                    let _ = dir.unlink_at(file_name, false);
                    return Err(PersistenceError::Io(format!(
                        "WAL header initialization failed: {error}"
                    )));
                }
                dir.sync_all()?;
                Ok((file, true))
            }
            Err(other) => Err(other),
        }
    }
    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;

        let _ = unix_mode;
        let dir_guard = crate::fs::windows::WindowsStableDirectory::open(parent)
            .map_err(PersistenceError::Io)?;
        let path = parent.join(file_name);
        match std::fs::symlink_metadata(&path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_file() {
                    return Err(PersistenceError::Integrity(
                        "WAL path must be a non-symlink regular file".into(),
                    ));
                }
                let file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(0x0020_0000)
                    .open(&path)
                    .map_err(|error| {
                        PersistenceError::Io(format!("WAL open rw failed: {error}"))
                    })?;
                Ok((file, false))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let mut file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .custom_flags(0x0020_0000)
                    .open(&path)
                    .map_err(|error| PersistenceError::Io(format!("WAL create failed: {error}")))?;
                let header = encode_file_header();
                if let Err(error) = file.write_all(&header).and_then(|()| file.sync_all()) {
                    drop(file);
                    let _ = std::fs::remove_file(&path);
                    return Err(PersistenceError::Io(format!(
                        "WAL header initialization failed: {error}"
                    )));
                }
                dir_guard.sync_all().map_err(PersistenceError::Io)?;
                Ok((file, true))
            }
            Err(error) => Err(PersistenceError::Io(format!("WAL stat failed: {error}"))),
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (parent, file_name, unix_mode);
        Err(PersistenceError::UnsupportedFilesystem(
            "WAL is unsupported on this platform".into(),
        ))
    }
}

enum ScanDisposition {
    Clean,
    RecoverableTail { valid_bytes: u64 },
}

fn scan_wal_stream(
    file: &mut File,
    max_frame_payload_bytes: usize,
    allow_tail_recovery: bool,
    mut collect: Option<(WalSeq, usize, usize, &mut Vec<WalRecord>)>,
) -> Result<(WalRecoveryReport, ScanDisposition), PersistenceError> {
    let file_len = file
        .metadata()
        .map_err(|error| PersistenceError::Io(format!("WAL metadata failed: {error}")))?
        .len();
    if file_len < FILE_HEADER_BYTES {
        return Err(PersistenceError::WalCorruption {
            offset: 0,
            seq: None,
            detail: format!("WAL file length {file_len} is smaller than 16-byte file header"),
        });
    }

    file.seek(SeekFrom::Start(0))
        .map_err(|error| PersistenceError::Io(format!("WAL seek header failed: {error}")))?;
    let mut header = [0u8; 16];
    file.read_exact(&mut header)
        .map_err(|error| PersistenceError::Io(format!("WAL read header failed: {error}")))?;

    if &header[0..8] != FILE_HEADER_MAGIC {
        return Err(PersistenceError::UnsupportedFormat(
            "WAL file magic mismatch (expected AFWAL001)".into(),
        ));
    }
    let format_ver = u16::from_le_bytes([header[8], header[9]]);
    let format_flags = u16::from_le_bytes([header[10], header[11]]);
    let format_reserved = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    if format_ver != FILE_FORMAT_VERSION || format_flags != 0 || format_reserved != 0 {
        return Err(PersistenceError::UnsupportedFormat(format!(
            "unsupported WAL header (version={format_ver}, flags={format_flags}, reserved={format_reserved})"
        )));
    }

    let mut offset = FILE_HEADER_BYTES;
    let mut expected_seq = 0u64;
    let mut prev_hash = [0u8; 32];
    let mut last_seq: Option<WalSeq> = None;
    let mut valid_frames = 0u64;
    let mut scratch_payload: Vec<u8> = Vec::new();
    let mut collected_payload_bytes = 0usize;

    while offset < file_len {
        let remaining = file_len - offset;
        if remaining < FRAME_HEADER_BYTES as u64 {
            if allow_tail_recovery {
                return Ok((
                    WalRecoveryReport {
                        valid_frames,
                        valid_bytes: offset,
                        last_seq,
                        head_hash: prev_hash,
                        truncated_tail_bytes: remaining,
                    },
                    ScanDisposition::RecoverableTail {
                        valid_bytes: offset,
                    },
                ));
            }
            return Err(PersistenceError::WalCorruption {
                offset,
                seq: Some(expected_seq),
                detail: format!(
                    "truncated frame header at EOF ({remaining} bytes < {FRAME_HEADER_BYTES})"
                ),
            });
        }

        let mut fhdr = [0u8; FRAME_HEADER_BYTES];
        file.read_exact(&mut fhdr).map_err(|error| {
            PersistenceError::Io(format!("WAL read frame header at {offset} failed: {error}"))
        })?;

        let magic = &fhdr[0..4];
        let ver = u16::from_le_bytes([fhdr[4], fhdr[5]]);
        let flags = u16::from_le_bytes([fhdr[6], fhdr[7]]);
        let seq = u64::from_le_bytes([
            fhdr[8], fhdr[9], fhdr[10], fhdr[11], fhdr[12], fhdr[13], fhdr[14], fhdr[15],
        ]);
        let payload_len = u32::from_le_bytes([fhdr[16], fhdr[17], fhdr[18], fhdr[19]]);
        let mut frame_prev_hash = [0u8; 32];
        frame_prev_hash.copy_from_slice(&fhdr[20..52]);

        if magic != FRAME_MAGIC {
            return Err(PersistenceError::WalCorruption {
                offset,
                seq: Some(expected_seq),
                detail: "invalid WAL frame magic".into(),
            });
        }
        if ver != FRAME_VERSION || flags != 0 {
            return Err(PersistenceError::WalCorruption {
                offset,
                seq: Some(expected_seq),
                detail: format!("invalid WAL frame version={ver} or flags={flags}"),
            });
        }
        if seq != expected_seq {
            return Err(PersistenceError::WalCorruption {
                offset,
                seq: Some(seq),
                detail: format!("WAL sequence discontinuity: expected {expected_seq}, found {seq}"),
            });
        }
        if frame_prev_hash != prev_hash {
            return Err(PersistenceError::WalCorruption {
                offset,
                seq: Some(seq),
                detail: "WAL prev_hash chain linkage mismatch".into(),
            });
        }
        let payload_len_usize = payload_len as usize;
        if payload_len_usize > max_frame_payload_bytes {
            return Err(PersistenceError::WalCorruption {
                offset,
                seq: Some(seq),
                detail: format!(
                    "WAL frame payload length {payload_len_usize} exceeds configured ceiling {max_frame_payload_bytes}"
                ),
            });
        }

        let frame_total = FRAME_OVERHEAD_BYTES
            .checked_add(u64::from(payload_len))
            .ok_or_else(|| PersistenceError::WalCorruption {
                offset,
                seq: Some(seq),
                detail: "WAL frame size overflow".into(),
            })?;
        let frame_end =
            offset
                .checked_add(frame_total)
                .ok_or_else(|| PersistenceError::WalCorruption {
                    offset,
                    seq: Some(seq),
                    detail: "WAL frame end offset overflow".into(),
                })?;

        if frame_end > file_len {
            if allow_tail_recovery {
                return Ok((
                    WalRecoveryReport {
                        valid_frames,
                        valid_bytes: offset,
                        last_seq,
                        head_hash: prev_hash,
                        truncated_tail_bytes: file_len - offset,
                    },
                    ScanDisposition::RecoverableTail {
                        valid_bytes: offset,
                    },
                ));
            }
            return Err(PersistenceError::WalCorruption {
                offset,
                seq: Some(seq),
                detail: format!(
                    "truncated frame payload/trailer at EOF (expected end {frame_end}, file len {file_len})"
                ),
            });
        }

        // Reuse bounded scratch payload buffer without unbounded allocation.
        if scratch_payload.capacity() < payload_len_usize {
            scratch_payload.clear();
            scratch_payload
                .try_reserve_exact(payload_len_usize)
                .map_err(|_| {
                    PersistenceError::LimitExceeded(format!(
                        "failed to allocate {payload_len_usize}-byte WAL payload scratch"
                    ))
                })?;
        }
        scratch_payload.resize(payload_len_usize, 0);
        if payload_len_usize > 0 {
            file.read_exact(&mut scratch_payload).map_err(|error| {
                PersistenceError::Io(format!("WAL read payload at {offset} failed: {error}"))
            })?;
        }

        let mut stored_hash = [0u8; FRAME_TRAILER_BYTES];
        file.read_exact(&mut stored_hash).map_err(|error| {
            PersistenceError::Io(format!("WAL read trailer at {offset} failed: {error}"))
        })?;

        let computed_hash = compute_frame_hash(
            ver,
            flags,
            seq,
            payload_len,
            &frame_prev_hash,
            &scratch_payload,
        );
        if computed_hash != stored_hash {
            // Strictly distinguish interior frame corruption from a torn final frame at EOF.
            if frame_end == file_len && allow_tail_recovery {
                return Ok((
                    WalRecoveryReport {
                        valid_frames,
                        valid_bytes: offset,
                        last_seq,
                        head_hash: prev_hash,
                        truncated_tail_bytes: file_len - offset,
                    },
                    ScanDisposition::RecoverableTail {
                        valid_bytes: offset,
                    },
                ));
            }
            return Err(PersistenceError::WalCorruption {
                offset,
                seq: Some(seq),
                detail: if frame_end < file_len {
                    "interior WAL frame SHA-256 hash verification failed".into()
                } else {
                    "final WAL frame SHA-256 hash verification failed".into()
                },
            });
        }

        if let Some((from_seq, max_records, max_total_bytes, ref mut out)) = collect
            && seq >= from_seq.0
            && out.len() < max_records
        {
            let next_total = collected_payload_bytes
                .checked_add(payload_len_usize)
                .ok_or_else(|| {
                    PersistenceError::LimitExceeded("WAL replay payload byte count overflow".into())
                })?;
            if next_total > max_total_bytes {
                // Stop collecting without truncating verified chain scan.
            } else {
                let mut owned_payload = Vec::new();
                owned_payload
                    .try_reserve_exact(payload_len_usize)
                    .map_err(|_| {
                        PersistenceError::LimitExceeded(format!(
                            "WAL replay allocation failed for {payload_len_usize} bytes"
                        ))
                    })?;
                owned_payload.extend_from_slice(&scratch_payload);
                collected_payload_bytes = next_total;
                out.push(WalRecord {
                    seq: WalSeq(seq),
                    offset: WalOffset(offset),
                    prev_hash: frame_prev_hash,
                    frame_hash: stored_hash,
                    payload: owned_payload,
                });
            }
        }

        offset = frame_end;
        prev_hash = stored_hash;
        last_seq = Some(WalSeq(seq));
        expected_seq =
            expected_seq
                .checked_add(1)
                .ok_or_else(|| PersistenceError::WalCorruption {
                    offset,
                    seq: Some(seq),
                    detail: "WAL sequence number overflow".into(),
                })?;
        valid_frames += 1;
    }

    Ok((
        WalRecoveryReport {
            valid_frames,
            valid_bytes: offset,
            last_seq,
            head_hash: prev_hash,
            truncated_tail_bytes: 0,
        },
        ScanDisposition::Clean,
    ))
}

impl WalStore {
    /// Opens (or initializes on RW mode) a WAL file, verifies the entire SHA-256
    /// hash chain from offset 0, and applies `config.open_mode` recovery semantics.
    pub fn open(config: WalConfig) -> Result<(Self, WalRecoveryReport), PersistenceError> {
        let (parent, file_name) = config.validate()?;

        let (mut file, lock) = match config.open_mode {
            WalOpenMode::ReadOnlyStrict => {
                let file = open_wal_readonly(&config.path)?;
                (file, None)
            }
            WalOpenMode::ReadWriteStrict | WalOpenMode::ReadWriteRecoverTail => {
                let lock_path = parent.join(format!("{file_name}.lock"));
                let lock = ExclusiveFileLock::try_acquire(&lock_path)?;
                let (file, _created) =
                    open_or_create_wal_rw(&parent, &file_name, config.unix_mode)?;
                (file, Some(lock))
            }
        };

        let allow_tail_recovery = matches!(config.open_mode, WalOpenMode::ReadWriteRecoverTail);
        let (report, disposition) = scan_wal_stream(
            &mut file,
            config.max_frame_payload_bytes,
            allow_tail_recovery,
            None,
        )?;

        if let ScanDisposition::RecoverableTail { valid_bytes } = disposition {
            file.set_len(valid_bytes).map_err(|error| {
                PersistenceError::Io(format!("WAL tail recovery truncate failed: {error}"))
            })?;
            file.sync_all().map_err(|error| {
                PersistenceError::Io(format!("WAL tail recovery fsync failed: {error}"))
            })?;
        }

        file.seek(SeekFrom::Start(report.valid_bytes))
            .map_err(|error| PersistenceError::Io(format!("WAL seek to end failed: {error}")))?;

        let stats = WalStats {
            frame_count: report.valid_frames,
            file_bytes: report.valid_bytes,
            next_seq: WalSeq(report.valid_frames),
            head_hash: report.head_hash,
        };

        Ok((
            Self {
                file,
                _lock: lock,
                config,
                stats,
                healthy: true,
            },
            report,
        ))
    }

    /// Appends one opaque byte frame, chaining onto `head_hash` and enforcing
    /// `max_frame_payload_bytes`, `max_file_bytes`, and `sync_policy`.
    pub fn append(&mut self, payload: &[u8]) -> Result<WalRecord, PersistenceError> {
        let mut records = self.append_batch(&[payload])?;
        records.pop().ok_or_else(|| {
            PersistenceError::Internal(
                "append_batch returned zero records for single payload".into(),
            )
        })
    }

    /// Appends multiple opaque payloads sequentially with a single amortized
    /// `sync_all()` under [`WalSyncPolicy::EveryWrite`]. Pre-validates all
    /// lengths and total file budget before writing the first byte.
    pub fn append_batch(&mut self, payloads: &[&[u8]]) -> Result<Vec<WalRecord>, PersistenceError> {
        self.ensure_writable()?;
        if payloads.is_empty() {
            return Ok(Vec::new());
        }

        // Pre-flight validation: zero bytes written if any item violates limits.
        let mut delta_bytes = 0u64;
        for payload in payloads {
            if payload.len() > self.config.max_frame_payload_bytes {
                return Err(PersistenceError::LimitExceeded(format!(
                    "WAL payload size {} exceeds max_frame_payload_bytes {}",
                    payload.len(),
                    self.config.max_frame_payload_bytes
                )));
            }
            let frame_bytes = FRAME_OVERHEAD_BYTES
                .checked_add(u64::try_from(payload.len()).unwrap_or(u64::MAX))
                .ok_or_else(|| PersistenceError::LimitExceeded("WAL frame size overflow".into()))?;
            delta_bytes = delta_bytes
                .checked_add(frame_bytes)
                .ok_or_else(|| PersistenceError::LimitExceeded("WAL batch size overflow".into()))?;
        }
        let prospective_file_bytes = self
            .stats
            .file_bytes
            .checked_add(delta_bytes)
            .ok_or_else(|| PersistenceError::LimitExceeded("WAL file size overflow".into()))?;
        if prospective_file_bytes > self.config.max_file_bytes {
            return Err(PersistenceError::LimitExceeded(format!(
                "WAL file bytes {prospective_file_bytes} exceeds max_file_bytes {}",
                self.config.max_file_bytes
            )));
        }

        let staging_len = usize::try_from(delta_bytes).map_err(|_| {
            PersistenceError::LimitExceeded("WAL batch staging buffer exceeds usize".into())
        })?;
        let mut staging = Vec::new();
        staging.try_reserve_exact(staging_len).map_err(|_| {
            PersistenceError::LimitExceeded(format!(
                "failed to reserve {staging_len}-byte WAL batch staging buffer"
            ))
        })?;

        let mut records = Vec::new();
        records.try_reserve_exact(payloads.len()).map_err(|_| {
            PersistenceError::LimitExceeded("failed to reserve WAL batch record output".into())
        })?;

        let mut cur_offset = self.stats.file_bytes;
        let mut cur_seq = self.stats.next_seq.0;
        let mut cur_prev_hash = self.stats.head_hash;

        for &payload in payloads {
            let frame_hash = encode_frame_into(&mut staging, cur_seq, &cur_prev_hash, payload)?;
            let mut owned_payload = Vec::new();
            owned_payload
                .try_reserve_exact(payload.len())
                .map_err(|_| {
                    PersistenceError::LimitExceeded("failed to reserve WAL record payload".into())
                })?;
            owned_payload.extend_from_slice(payload);
            records.push(WalRecord {
                seq: WalSeq(cur_seq),
                offset: WalOffset(cur_offset),
                prev_hash: cur_prev_hash,
                frame_hash,
                payload: owned_payload,
            });
            cur_offset += FRAME_OVERHEAD_BYTES + payload.len() as u64;
            cur_seq = cur_seq
                .checked_add(1)
                .ok_or_else(|| PersistenceError::LimitExceeded("WAL sequence overflow".into()))?;
            cur_prev_hash = frame_hash;
        }

        let prev_valid_bytes = self.stats.file_bytes;
        let write_res = self
            .file
            .seek(SeekFrom::Start(prev_valid_bytes))
            .and_then(|_| self.file.write_all(&staging));
        if let Err(error) = write_res {
            let rollback_res = self
                .file
                .set_len(prev_valid_bytes)
                .and_then(|()| self.file.sync_all());
            if let Err(rb_err) = rollback_res {
                self.healthy = false;
                return Err(PersistenceError::RecoveryRequired(format!(
                    "WAL write failed ({error}) and rollback failed ({rb_err})"
                )));
            }
            return Err(PersistenceError::Io(format!(
                "WAL write failed (rolled back): {error}"
            )));
        }

        if matches!(self.config.sync_policy, WalSyncPolicy::EveryWrite)
            && let Err(error) = self.file.sync_all()
        {
            self.healthy = false;
            return Err(PersistenceError::WriteIndeterminate(format!(
                "WAL fsync failed after write: {error}"
            )));
        }

        self.stats = WalStats {
            frame_count: cur_seq,
            file_bytes: cur_offset,
            next_seq: WalSeq(cur_seq),
            head_hash: cur_prev_hash,
        };
        Ok(records)
    }

    /// Replays up to `max_records` verified frames starting at `from_seq`,
    /// strictly bounded by `max_total_payload_bytes`. Re-verifies the full hash
    /// chain from offset 0 without disturbing the writer's cursor.
    ///
    /// Returns `Ok(Vec::new())` when `from_seq` is at or past the end of the WAL.
    pub fn replay_from(
        &self,
        from_seq: WalSeq,
        max_records: usize,
        max_total_payload_bytes: usize,
    ) -> Result<Vec<WalRecord>, PersistenceError> {
        self.ensure_healthy()?;
        let mut reader = open_wal_readonly(&self.config.path)?;
        let mut records = Vec::new();
        let (_report, _disp) = scan_wal_stream(
            &mut reader,
            self.config.max_frame_payload_bytes,
            false,
            Some((from_seq, max_records, max_total_payload_bytes, &mut records)),
        )?;
        Ok(records)
    }

    /// Re-reads and cryptographically verifies the entire on-disk hash chain
    /// from byte offset 0 in strict mode (fails closed on any corruption or torn tail).
    pub fn verify_chain(&self) -> Result<WalRecoveryReport, PersistenceError> {
        self.ensure_healthy()?;
        let mut reader = open_wal_readonly(&self.config.path)?;
        let (report, _disp) = scan_wal_stream(
            &mut reader,
            self.config.max_frame_payload_bytes,
            false,
            None,
        )?;
        Ok(report)
    }

    /// Explicitly flushes OS buffers to durable storage (`file.sync_all()`).
    pub fn sync(&mut self) -> Result<(), PersistenceError> {
        self.ensure_writable()?;
        self.file.sync_all().map_err(|error| {
            self.healthy = false;
            PersistenceError::WriteIndeterminate(format!("WAL explicit sync failed: {error}"))
        })
    }

    /// Returns current frame count, file byte length, next sequence number, and head hash.
    pub fn stats(&self) -> WalStats {
        self.stats
    }

    fn ensure_healthy(&self) -> Result<(), PersistenceError> {
        if !self.healthy {
            return Err(PersistenceError::RecoveryRequired(
                "WAL handle is unhealthy and must be closed and reopened".into(),
            ));
        }
        Ok(())
    }

    fn ensure_writable(&self) -> Result<(), PersistenceError> {
        self.ensure_healthy()?;
        if matches!(self.config.open_mode, WalOpenMode::ReadOnlyStrict) {
            return Err(PersistenceError::ReadOnlyViolation(
                "cannot mutate WAL opened in ReadOnlyStrict mode".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};

    use super::*;

    fn test_config(path: PathBuf, open_mode: WalOpenMode) -> WalConfig {
        WalConfig {
            path,
            open_mode,
            sync_policy: WalSyncPolicy::EveryWrite,
            max_frame_payload_bytes: 64 * 1024,
            max_file_bytes: 1024 * 1024,
            unix_mode: 0o600,
        }
    }

    #[test]
    fn wal_append_batch_replay_and_hash_chain_verification() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("audit.wal");

        let (mut wal, init_report) =
            WalStore::open(test_config(path.clone(), WalOpenMode::ReadWriteStrict)).unwrap();
        assert_eq!(init_report.valid_frames, 0);
        assert_eq!(init_report.valid_bytes, 16);
        assert_eq!(init_report.head_hash, [0u8; 32]);
        assert_eq!(init_report.truncated_tail_bytes, 0);

        let r0 = wal.append(b"frame-zero").unwrap();
        assert_eq!(r0.seq, WalSeq(0));
        assert_eq!(r0.offset, WalOffset(16));
        assert_eq!(r0.prev_hash, [0u8; 32]);
        let expected_h0 = compute_frame_hash(1, 0, 0, 10, &[0u8; 32], b"frame-zero");
        assert_eq!(r0.frame_hash, expected_h0);

        let batch = wal.append_batch(&[b"frame-one", b"frame-two"]).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].seq, WalSeq(1));
        assert_eq!(batch[0].prev_hash, r0.frame_hash);
        assert_eq!(batch[1].seq, WalSeq(2));
        assert_eq!(batch[1].prev_hash, batch[0].frame_hash);

        let stats = wal.stats();
        assert_eq!(stats.frame_count, 3);
        assert_eq!(stats.next_seq, WalSeq(3));
        assert_eq!(stats.head_hash, batch[1].frame_hash);

        // Replay from seq 1.
        let replayed = wal.replay_from(WalSeq(1), 10, 4096).unwrap();
        assert_eq!(replayed.len(), 2);
        assert_eq!(replayed[0].payload, b"frame-one");
        assert_eq!(replayed[1].payload, b"frame-two");

        // Past-end replay returns empty Vec, never error.
        assert!(wal.replay_from(WalSeq(99), 10, 4096).unwrap().is_empty());

        // Full chain verification passes.
        let verified = wal.verify_chain().unwrap();
        assert_eq!(verified.valid_frames, 3);
        assert_eq!(verified.head_hash, batch[1].frame_hash);
        drop(wal);

        // Reopen in ReadOnlyStrict succeeds and rejects mutations.
        let (mut ro, ro_report) =
            WalStore::open(test_config(path, WalOpenMode::ReadOnlyStrict)).unwrap();
        assert_eq!(ro_report.valid_frames, 3);
        assert!(matches!(
            ro.append(b"forbidden"),
            Err(PersistenceError::ReadOnlyViolation(_))
        ));
    }

    #[test]
    fn wal_exclusive_lock_prevents_concurrent_writers() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("locked.wal");

        let (_writer1, _) =
            WalStore::open(test_config(path.clone(), WalOpenMode::ReadWriteStrict)).unwrap();
        assert!(matches!(
            WalStore::open(test_config(path.clone(), WalOpenMode::ReadWriteStrict)),
            Err(PersistenceError::Busy(_))
        ));
        assert!(matches!(
            WalStore::open(test_config(path, WalOpenMode::ReadWriteRecoverTail)),
            Err(PersistenceError::Busy(_))
        ));
    }

    #[test]
    fn wal_recovers_torn_tail_but_strict_modes_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("torn.wal");

        let (mut wal, _) =
            WalStore::open(test_config(path.clone(), WalOpenMode::ReadWriteRecoverTail)).unwrap();
        let r0 = wal.append(b"committed-0").unwrap();
        let r1 = wal.append(b"committed-1").unwrap();
        let r2 = wal.append(b"torn-last-frame-payload").unwrap();
        let full_len = wal.stats().file_bytes;
        let valid_before_r2 = r2.offset.0;
        drop(wal);

        // Case A: Truncate mid-trailer of final frame r2 (10 bytes cut off).
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(full_len - 10).unwrap();
        f.sync_all().unwrap();
        drop(f);

        // Strict modes MUST fail closed without truncating.
        assert!(matches!(
            WalStore::open(test_config(path.clone(), WalOpenMode::ReadOnlyStrict)),
            Err(PersistenceError::WalCorruption { seq: Some(2), .. })
        ));
        assert!(matches!(
            WalStore::open(test_config(path.clone(), WalOpenMode::ReadWriteStrict)),
            Err(PersistenceError::WalCorruption { seq: Some(2), .. })
        ));
        assert_eq!(std::fs::metadata(&path).unwrap().len(), full_len - 10);

        // ReadWriteRecoverTail truncates back to exact boundary of r1 and syncs.
        let (mut recovered, report) =
            WalStore::open(test_config(path.clone(), WalOpenMode::ReadWriteRecoverTail)).unwrap();
        assert_eq!(report.valid_frames, 2);
        assert_eq!(report.valid_bytes, valid_before_r2);
        assert_eq!(report.last_seq, Some(WalSeq(1)));
        assert_eq!(report.head_hash, r1.frame_hash);
        assert_eq!(
            report.truncated_tail_bytes,
            (full_len - 10) - valid_before_r2
        );
        assert_eq!(std::fs::metadata(&path).unwrap().len(), valid_before_r2);

        // Appending after recovery continues cleanly from seq 2 chained onto r1!
        let r2_new = recovered.append(b"recovered-frame-2").unwrap();
        assert_eq!(r2_new.seq, WalSeq(2));
        assert_eq!(r2_new.prev_hash, r1.frame_hash);
        assert_eq!(r0.seq, WalSeq(0));
        drop(recovered);

        // Case B: Torn final frame with exact length but corrupted trailing digest at EOF.
        let len_after_new = std::fs::metadata(&path).unwrap().len();
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        f.seek(SeekFrom::Start(len_after_new - 1)).unwrap();
        let mut last = [0u8; 1];
        f.read_exact(&mut last).unwrap();
        f.seek(SeekFrom::Start(len_after_new - 1)).unwrap();
        f.write_all(&[last[0] ^ 0xFF]).unwrap();
        f.sync_all().unwrap();
        drop(f);

        let (_rec2, report2) =
            WalStore::open(test_config(path, WalOpenMode::ReadWriteRecoverTail)).unwrap();
        assert_eq!(report2.valid_frames, 2);
        assert_eq!(report2.valid_bytes, valid_before_r2);
        assert_eq!(
            report2.truncated_tail_bytes,
            len_after_new - valid_before_r2
        );
    }

    #[test]
    fn wal_interior_corruption_fails_closed_even_in_recover_tail_mode() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tampered.wal");

        let (mut wal, _) =
            WalStore::open(test_config(path.clone(), WalOpenMode::ReadWriteStrict)).unwrap();
        let r0 = wal.append(b"alpha-record").unwrap();
        let _r1 = wal.append(b"beta-record").unwrap();
        let _r2 = wal.append(b"gamma-record").unwrap();
        let orig_len = wal.stats().file_bytes;
        drop(wal);

        // Flip 1 bit inside frame 0's payload (interior frame!).
        let flip_pos = r0.offset.0 + FRAME_HEADER_BYTES as u64 + 2;
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        f.seek(SeekFrom::Start(flip_pos)).unwrap();
        let mut byte = [0u8; 1];
        f.read_exact(&mut byte).unwrap();
        f.seek(SeekFrom::Start(flip_pos)).unwrap();
        f.write_all(&[byte[0] ^ 0x01]).unwrap();
        f.sync_all().unwrap();
        drop(f);

        // MUST fail closed in ALL modes including ReadWriteRecoverTail with ZERO truncation!
        for mode in [
            WalOpenMode::ReadOnlyStrict,
            WalOpenMode::ReadWriteStrict,
            WalOpenMode::ReadWriteRecoverTail,
        ] {
            let res = WalStore::open(test_config(path.clone(), mode));
            assert!(
                matches!(
                    res,
                    Err(PersistenceError::WalCorruption {
                        offset: 16,
                        seq: Some(0),
                        ..
                    })
                ),
                "mode {mode:?} must fail closed on interior corruption"
            );
            assert_eq!(
                std::fs::metadata(&path).unwrap().len(),
                orig_len,
                "interior corruption must NEVER truncate WAL file"
            );
        }
    }

    #[test]
    fn wal_rejects_bad_header_truncated_header_and_oversize_payload() {
        let tmp = tempfile::tempdir().unwrap();

        // Bad magic -> UnsupportedFormat.
        let bad_magic = tmp.path().join("foreign.wal");
        std::fs::write(&bad_magic, b"NOTAWAL100000000").unwrap();
        assert!(matches!(
            WalStore::open(test_config(bad_magic, WalOpenMode::ReadWriteRecoverTail)),
            Err(PersistenceError::UnsupportedFormat(_))
        ));

        // Truncated header -> WalCorruption (never overwritten).
        let short_hdr = tmp.path().join("short.wal");
        std::fs::write(&short_hdr, b"AFWAL").unwrap();
        assert!(matches!(
            WalStore::open(test_config(
                short_hdr.clone(),
                WalOpenMode::ReadWriteRecoverTail
            )),
            Err(PersistenceError::WalCorruption {
                offset: 0,
                seq: None,
                ..
            })
        ));
        assert_eq!(std::fs::metadata(&short_hdr).unwrap().len(), 5);

        // Oversize payload pre-flight leaves file completely untouched.
        let bounded = tmp.path().join("bounded.wal");
        let mut cfg = test_config(bounded, WalOpenMode::ReadWriteStrict);
        cfg.max_frame_payload_bytes = 16;
        cfg.max_file_bytes = 256;
        let (mut wal, _) = WalStore::open(cfg).unwrap();
        assert!(matches!(
            wal.append(&[7u8; 17]),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(wal.stats().frame_count, 0);
        assert_eq!(wal.stats().file_bytes, 16);
    }
}
