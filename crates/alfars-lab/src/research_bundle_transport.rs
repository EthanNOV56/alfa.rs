//! Closed classic Stored-ZIP transport for ResearchBundle v1.
//!
//! This module is deliberately wire-level.  The sibling bundle module owns
//! manifest and checkpoint semantics; this module owns descriptor admission,
//! exact ZIP bytes, two-pass transport integrity, and durable publication.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::OwnedFd;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use alfars_core::resource::{
    AllocationLedger, Sha256Sink, copy_string, reserve_string_exact, reserve_vec_exact,
};

use super::{ResearchBundleError, ResearchBundleLimits};

const MANIFEST_NAME: &str = "manifest.json";
const BLOB_PREFIX: &str = "blobs/sha256/";
const BLOB_NAME_BYTES: usize = BLOB_PREFIX.len() + 64;
const LOCAL_HEADER_BYTES: u64 = 30;
const CENTRAL_HEADER_BYTES: u64 = 46;
const EOCD_BYTES: u64 = 22;
const LOCAL_SIGNATURE: u32 = 0x0403_4b50;
const CENTRAL_SIGNATURE: u32 = 0x0201_4b50;
const EOCD_SIGNATURE: u32 = 0x0605_4b50;
const VERSION_NEEDED: u16 = 10;
const VERSION_MADE_BY: u16 = 0x030a;
const DOS_TIME: u16 = 0;
const DOS_DATE: u16 = 0x0021;
const EXTERNAL_ATTRIBUTES: u32 = 0x8124_0000;
const IO_CHUNK_BYTES: usize = 64 * 1024;
const TEMP_ATTEMPTS: u64 = 128;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One caller-owned member in exact archive order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ResearchBundleArchiveMember {
    pub(super) name: String,
    pub(super) bytes: Vec<u8>,
}

/// Owned transport result. Manifest/domain validation remains with Lab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ValidatedResearchBundleArchive {
    pub(super) manifest_bytes: Vec<u8>,
    /// `(lowercase SHA-256 digest, exact payload bytes)`, digest-sorted.
    pub(super) blobs: Vec<(String, Vec<u8>)>,
}

impl ValidatedResearchBundleArchive {
    pub(super) fn release_allocation_charge(&self, ledger: &mut AllocationLedger) {
        let mut bytes = self.manifest_bytes.capacity();
        bytes = bytes.saturating_add(
            self.blobs
                .capacity()
                .saturating_mul(std::mem::size_of::<(String, Vec<u8>)>()),
        );
        for (digest, payload) in &self.blobs {
            bytes = bytes.saturating_add(digest.capacity());
            bytes = bytes.saturating_add(payload.capacity());
        }
        ledger.release(bytes);
    }
}

#[derive(Debug, PartialEq, Eq)]
struct RawEntry {
    name: String,
    crc32: u32,
    size: u32,
    local_offset: u32,
    payload_offset: u64,
}

#[derive(Debug)]
struct RawPreflight {
    entries: Vec<RawEntry>,
    central_sha256: [u8; 32],
}

impl RawPreflight {
    fn release_allocation_charge(&self, ledger: &mut AllocationLedger) {
        let mut bytes = self
            .entries
            .capacity()
            .saturating_mul(std::mem::size_of::<RawEntry>());
        for entry in &self.entries {
            bytes = bytes.saturating_add(entry.name.capacity());
        }
        ledger.release(bytes);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileIdentity {
    device: u64,
    inode: u64,
    size: u64,
    modified_seconds: i128,
    modified_nanoseconds: i128,
    changed_seconds: i128,
    changed_nanoseconds: i128,
}

impl FileIdentity {
    fn read(file: &File, limit: u64) -> Result<Self, ResearchBundleError> {
        let stat = rustix::fs::fstat(file)
            .map_err(|error| io_error(format!("archive fstat failed: {error}")))?;
        if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::RegularFile
            || stat.st_nlink != 1
        {
            return Err(integrity("archive is not a single-link regular file"));
        }
        let size = u64::try_from(stat.st_size)
            .map_err(|_| integrity("archive reports a negative byte length"))?;
        if size > limit {
            return Err(resource_limit("bundle_archive_bytes", size, limit));
        }
        Ok(Self {
            device: stat.st_dev,
            inode: stat.st_ino,
            size,
            modified_seconds: i128::from(stat.st_mtime),
            modified_nanoseconds: i128::from(stat.st_mtime_nsec),
            changed_seconds: i128::from(stat.st_ctime),
            changed_nanoseconds: i128::from(stat.st_ctime_nsec),
        })
    }
}

#[derive(Clone, Copy)]
struct WriteEntry<'a> {
    name: &'a str,
    bytes: &'a [u8],
    crc32: u32,
    local_offset: u32,
}

struct WritePlan<'a> {
    entries: Vec<WriteEntry<'a>>,
    central_offset: u32,
    central_size: u32,
    archive_size: u64,
}

impl WritePlan<'_> {
    fn release_allocation_charge(&self, ledger: &mut AllocationLedger) {
        ledger.release(
            self.entries
                .capacity()
                .saturating_mul(std::mem::size_of::<WriteEntry<'_>>()),
        );
    }
}

/// Emit, reopen-validate, and durably publish one exact bundle without
/// replacing a different destination.
pub(super) fn write_bundle_atomic(
    destination: &Path,
    members: &[ResearchBundleArchiveMember],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<(), ResearchBundleError> {
    limits.validate()?;
    validate_bundle_path(destination)?;
    let plan = plan_archive_charged(members, limits, ledger)?;
    let result = write_bundle_with_plan(destination, &plan, limits, ledger);
    plan.release_allocation_charge(ledger);
    result
}

fn write_bundle_with_plan(
    destination: &Path,
    plan: &WritePlan<'_>,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<(), ResearchBundleError> {
    let parent = open_parent_directory(destination)?;
    validate_local_filesystem(&parent)?;
    let parent_stat = validate_parent_directory(&parent)?;
    rustix::fs::fsync(&parent)
        .map_err(|error| io_error(format!("bundle parent fsync probe failed: {error}")))?;
    let destination_name = destination
        .file_name()
        .ok_or_else(|| invalid_request("bundle destination has no file name"))?;
    let expected_archive_sha256 = planned_archive_sha256(plan)?;

    let (temp_name, temp_fd) = create_unique_temp(&parent, parent_stat.st_dev, ledger)?;
    let write_result = write_temp_archive(temp_fd, plan);
    if let Err(error) = write_result {
        let cleanup = cleanup_temp_durable(&parent, &temp_name);
        ledger.release(temp_name.capacity());
        return cleanup.and(Err(error));
    }

    let validate_result = (|| {
        let temp = open_archive_at(&parent, Path::new(&temp_name), parent_stat.st_dev, limits)?;
        validate_open_archive(temp, limits, ledger, false, |_, _| {
            Ok(((), Vec::<String>::new()))
        })?;
        let mut temp = open_archive_at(&parent, Path::new(&temp_name), parent_stat.st_dev, limits)?;
        let size = FileIdentity::read(&temp, limits.max_archive_bytes)?.size;
        if hash_file(&mut temp, size)? != expected_archive_sha256 {
            return Err(integrity(
                "reopened bundle bytes differ from the requested member roster",
            ));
        }
        Ok(())
    })();
    if let Err(error) = validate_result {
        let cleanup = cleanup_temp_durable(&parent, &temp_name);
        ledger.release(temp_name.capacity());
        return cleanup.and(Err(error));
    }
    if let Err(error) = preflight_archive_entry(
        &parent,
        Path::new(&temp_name),
        parent_stat.st_dev,
        limits,
        false,
    ) {
        let cleanup = cleanup_temp_durable(&parent, &temp_name);
        ledger.release(temp_name.capacity());
        return cleanup.and(Err(error));
    }

    let publication = rustix::fs::renameat_with(
        &parent,
        Path::new(&temp_name),
        &parent,
        destination_name,
        rustix::fs::RenameFlags::NOREPLACE,
    );
    let result = match publication {
        Ok(()) => rustix::fs::fsync(&parent).map_err(|error| {
            recovery_required(format!(
                "bundle was installed but parent-directory fsync failed: {error}"
            ))
        }),
        Err(error) if error == rustix::io::Errno::EXIST => {
            let result = existing_destination_is_exact(
                &parent,
                destination_name,
                Path::new(&temp_name),
                parent_stat.st_dev,
                limits,
            );
            let cleanup = cleanup_temp_durable(&parent, &temp_name);
            match cleanup.and(result) {
                Ok(true) => Ok(()),
                Ok(false) => Err(ResearchBundleError::Conflict {
                    detail: "bundle destination exists with different bytes".into(),
                }),
                Err(error) => Err(error),
            }
        }
        Err(error) => {
            let cleanup = cleanup_temp_durable(&parent, &temp_name);
            cleanup.and(Err(io_error(format!(
                "no-clobber bundle publication failed: {error}"
            ))))
        }
    };

    ledger.release(temp_name.capacity());
    result
}

/// Admit and validate an archive twice without extracting any member.
///
/// `manifest_preflight` receives the verified manifest bytes and returns the
/// caller-validated value plus its exact digest-sorted blob roster. Transport
/// compares that roster before any blob carrier or blob payload is allocated.
pub(super) fn read_validate_bundle<T>(
    source: &Path,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    manifest_preflight: impl FnOnce(
        &[u8],
        &mut AllocationLedger,
    ) -> Result<(T, Vec<String>), ResearchBundleError>,
) -> Result<(ValidatedResearchBundleArchive, T), ResearchBundleError> {
    limits.validate()?;
    validate_bundle_path(source)?;
    let parent = open_parent_directory(source)?;
    validate_local_filesystem(&parent)?;
    let parent_stat = validate_parent_directory(&parent)?;
    let source_name = source
        .file_name()
        .ok_or_else(|| invalid_request("bundle source has no file name"))?;
    preflight_archive_entry(
        &parent,
        Path::new(source_name),
        parent_stat.st_dev,
        limits,
        true,
    )?;
    let file = match rustix::fs::openat(
        &parent,
        source_name,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::NONBLOCK
            | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    ) {
        Ok(fd) => File::from(fd),
        Err(error) if error == rustix::io::Errno::NOENT => {
            return Err(ResearchBundleError::SourceNotFound);
        }
        Err(error) if error == rustix::io::Errno::LOOP => {
            return Err(integrity("bundle source is a symbolic link"));
        }
        Err(error) => return Err(io_error(format!("bundle source open failed: {error}"))),
    };
    validate_open_file_shape(&file, parent_stat.st_dev, limits)?;
    let (archive, manifest_preflight) =
        validate_open_archive(file, limits, ledger, true, manifest_preflight)?;
    match (archive, manifest_preflight) {
        (Some(archive), Some(manifest_preflight)) => Ok((archive, manifest_preflight)),
        _ => Err(integrity(
            "transport validator completed without returning owned archive members",
        )),
    }
}

fn validate_open_archive<T>(
    mut file: File,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    retain_payloads: bool,
    manifest_preflight: impl FnOnce(
        &[u8],
        &mut AllocationLedger,
    ) -> Result<(T, Vec<String>), ResearchBundleError>,
) -> Result<(Option<ValidatedResearchBundleArchive>, Option<T>), ResearchBundleError> {
    let first_identity = FileIdentity::read(&file, limits.max_archive_bytes)?;
    let first = raw_preflight_charged(&mut file, first_identity.size, limits, ledger)?;
    let first_result: Result<_, ResearchBundleError> = (|| {
        zip_secondary_validate(&file, &first)?;
        let archive_sha256 = hash_file(&mut file, first_identity.size)?;
        let manifest_sha256 = verify_payload_pass(&mut file, &first, None)?;
        Ok((archive_sha256, manifest_sha256, first.central_sha256))
    })();
    first.release_allocation_charge(ledger);
    drop(first);
    let (first_archive_sha256, first_manifest_sha256, first_central_sha256) = first_result?;

    let middle_identity = FileIdentity::read(&file, limits.max_archive_bytes)?;
    if middle_identity != first_identity {
        return Err(integrity("bundle source changed between validation passes"));
    }
    let second = raw_preflight_charged(&mut file, middle_identity.size, limits, ledger)?;
    if second.central_sha256 != first_central_sha256 {
        second.release_allocation_charge(ledger);
        return Err(integrity(
            "bundle central directory changed between validation passes",
        ));
    }
    let second_result: Result<_, ResearchBundleError> = (|| {
        zip_secondary_validate(&file, &second)?;
        let (owned, manifest_preflight, owned_charge) = if retain_payloads {
            let (archive, manifest_preflight, charge) = read_owned_payloads_pending(
                &mut file,
                &second,
                first_manifest_sha256,
                limits,
                ledger,
                manifest_preflight,
            )?;
            (Some(archive), Some(manifest_preflight), charge)
        } else {
            let second_manifest_sha256 =
                verify_payload_pass(&mut file, &second, Some(first_manifest_sha256))?;
            if second_manifest_sha256 != first_manifest_sha256 {
                return Err(integrity("manifest changed between validation passes"));
            }
            (None, None, 0)
        };
        let second_archive_sha256 = hash_file(&mut file, middle_identity.size)?;
        let final_identity = FileIdentity::read(&file, limits.max_archive_bytes)?;
        if final_identity != first_identity || second_archive_sha256 != first_archive_sha256 {
            return Err(integrity("bundle source changed during validation"));
        }
        Ok((owned, manifest_preflight, owned_charge))
    })();
    let (owned, manifest_preflight, owned_charge) = match second_result {
        Ok(value) => value,
        Err(error) => {
            second.release_allocation_charge(ledger);
            return Err(error);
        }
    };
    if owned_charge != 0
        && let Err(error) = ledger.charge_capacity("bundle_owned_archive", owned_charge)
    {
        second.release_allocation_charge(ledger);
        return Err(error.into());
    }
    second.release_allocation_charge(ledger);
    Ok((owned, manifest_preflight))
}

fn raw_preflight(
    file: &mut File,
    archive_size: u64,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<RawPreflight, ResearchBundleError> {
    if archive_size < EOCD_BYTES {
        return Err(integrity("bundle is shorter than the classic ZIP EOCD"));
    }
    let eocd_offset = archive_size - EOCD_BYTES;
    let mut eocd = [0_u8; EOCD_BYTES as usize];
    read_exact_at(file, eocd_offset, &mut eocd)?;
    if le_u32(&eocd, 0) != EOCD_SIGNATURE {
        return Err(integrity("bundle EOCD signature is absent at exact EOF"));
    }
    if le_u16(&eocd, 4) != 0 || le_u16(&eocd, 6) != 0 {
        return Err(integrity("multi-disk ZIP archives are unsupported"));
    }
    let entries_on_disk = le_u16(&eocd, 8);
    let entry_count = le_u16(&eocd, 10);
    if entries_on_disk != entry_count || entry_count == 0 || entry_count == u16::MAX {
        return Err(integrity("bundle EOCD entry count is invalid"));
    }
    if le_u16(&eocd, 20) != 0 {
        return Err(integrity("bundle EOCD comments are forbidden"));
    }
    let maximum_members = limits.max_entries.checked_add(1).ok_or_else(|| {
        resource_limit(
            "bundle_member_count",
            u64::MAX,
            usize_u64(limits.max_entries),
        )
    })?;
    if usize::from(entry_count) > maximum_members {
        return Err(resource_limit(
            "bundle_member_count",
            u64::from(entry_count),
            usize_u64(maximum_members),
        ));
    }
    let central_size_u32 = le_u32(&eocd, 12);
    let central_offset_u32 = le_u32(&eocd, 16);
    if central_size_u32 == u32::MAX || central_offset_u32 == u32::MAX {
        return Err(integrity(
            "ZIP64-sized central directory fields are forbidden",
        ));
    }
    let central_size = u64::from(central_size_u32);
    let central_offset = u64::from(central_offset_u32);
    let central_end = central_offset
        .checked_add(central_size)
        .ok_or_else(|| integrity("central-directory range overflows"))?;
    if central_end != eocd_offset {
        return Err(integrity(
            "central directory is not immediately followed by the exact EOCD",
        ));
    }

    let mut entries: Vec<RawEntry> = Vec::new();
    reserve_vec_exact(
        ledger,
        &mut entries,
        usize::from(entry_count),
        "bundle_raw_entry_table",
    )?;
    let mut cursor = central_offset;
    let mut payload_bytes = 0_u64;
    for index in 0..usize::from(entry_count) {
        let mut fixed = [0_u8; CENTRAL_HEADER_BYTES as usize];
        read_exact_at(file, cursor, &mut fixed)?;
        validate_central_fixed(&fixed)?;
        let name_len = usize::from(le_u16(&fixed, 28));
        if name_len > limits.max_name_bytes {
            return Err(resource_limit(
                "bundle_member_name_bytes",
                usize_u64(name_len),
                usize_u64(limits.max_name_bytes),
            ));
        }
        if name_len > BLOB_NAME_BYTES {
            return Err(integrity("bundle contains an unknown member name"));
        }
        let mut name_buffer = [0_u8; BLOB_NAME_BYTES];
        let name_offset = cursor
            .checked_add(CENTRAL_HEADER_BYTES)
            .ok_or_else(|| integrity("central member-name offset overflows"))?;
        read_exact_at(file, name_offset, &mut name_buffer[..name_len])?;
        let name = validate_roster_name(
            index,
            &name_buffer[..name_len],
            entries.last().map(|entry| entry.name.as_str()),
        )?;
        let owned_name = copy_string(ledger, name, "bundle_raw_member_name")?;
        let size = le_u32(&fixed, 24);
        if size == u32::MAX || le_u32(&fixed, 20) != size {
            return Err(integrity(
                "bundle member uses ZIP64 size or is not exactly Stored",
            ));
        }
        if index == 0 {
            if u64::from(size) > limits.max_manifest_bytes {
                return Err(resource_limit(
                    "bundle_manifest_bytes",
                    u64::from(size),
                    limits.max_manifest_bytes,
                ));
            }
        } else {
            if u64::from(size) > limits.max_blob_bytes {
                return Err(resource_limit(
                    "bundle_blob_bytes",
                    u64::from(size),
                    limits.max_blob_bytes,
                ));
            }
            payload_bytes = payload_bytes.checked_add(u64::from(size)).ok_or_else(|| {
                resource_limit("bundle_payload_bytes", u64::MAX, limits.max_payload_bytes)
            })?;
            if payload_bytes > limits.max_payload_bytes {
                return Err(resource_limit(
                    "bundle_payload_bytes",
                    payload_bytes,
                    limits.max_payload_bytes,
                ));
            }
        }
        entries.push(RawEntry {
            name: owned_name,
            crc32: le_u32(&fixed, 16),
            size,
            local_offset: le_u32(&fixed, 42),
            payload_offset: 0,
        });
        cursor = name_offset
            .checked_add(usize_u64(name_len))
            .ok_or_else(|| integrity("central member range overflows"))?;
    }
    if cursor != central_end {
        return Err(integrity(
            "central directory contains gaps, extras, or a wrong declared size",
        ));
    }

    let mut expected_local_offset = 0_u64;
    for entry in &mut entries {
        if u64::from(entry.local_offset) != expected_local_offset || entry.local_offset == u32::MAX
        {
            return Err(integrity(
                "local headers are prefixed, reordered, overlapping, or non-contiguous",
            ));
        }
        let mut fixed = [0_u8; LOCAL_HEADER_BYTES as usize];
        read_exact_at(file, expected_local_offset, &mut fixed)?;
        validate_local_fixed(&fixed, entry)?;
        let name_len = usize::from(le_u16(&fixed, 26));
        if name_len != entry.name.len() {
            return Err(integrity("local and central member-name lengths differ"));
        }
        let mut name_buffer = [0_u8; BLOB_NAME_BYTES];
        let name_offset = expected_local_offset
            .checked_add(LOCAL_HEADER_BYTES)
            .ok_or_else(|| integrity("local member-name offset overflows"))?;
        read_exact_at(file, name_offset, &mut name_buffer[..name_len])?;
        if name_buffer[..name_len] != *entry.name.as_bytes() {
            return Err(integrity("local and central member names differ"));
        }
        entry.payload_offset = name_offset
            .checked_add(usize_u64(name_len))
            .ok_or_else(|| integrity("member payload offset overflows"))?;
        expected_local_offset = entry
            .payload_offset
            .checked_add(u64::from(entry.size))
            .ok_or_else(|| integrity("member payload range overflows"))?;
    }
    if expected_local_offset != central_offset {
        return Err(integrity(
            "local members do not end exactly at the central directory",
        ));
    }
    let central_sha256 = hash_range(file, central_offset, central_size)?;
    Ok(RawPreflight {
        entries,
        central_sha256,
    })
}

fn raw_preflight_charged(
    file: &mut File,
    archive_size: u64,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<RawPreflight, ResearchBundleError> {
    let baseline = ledger.current();
    let remaining = ledger.limit().saturating_sub(baseline);
    let mut scratch = AllocationLedger::new(remaining);
    let result = raw_preflight(file, archive_size, limits, &mut scratch)
        .map_err(|error| rebase_subledger_error(error, baseline, ledger.limit()))?;
    ledger.charge_capacity("bundle_raw_preflight", scratch.current())?;
    Ok(result)
}

fn validate_central_fixed(
    fixed: &[u8; CENTRAL_HEADER_BYTES as usize],
) -> Result<(), ResearchBundleError> {
    if le_u32(fixed, 0) != CENTRAL_SIGNATURE
        || le_u16(fixed, 4) != VERSION_MADE_BY
        || le_u16(fixed, 6) != VERSION_NEEDED
        || le_u16(fixed, 8) != 0
        || le_u16(fixed, 10) != 0
        || le_u16(fixed, 12) != DOS_TIME
        || le_u16(fixed, 14) != DOS_DATE
        || le_u16(fixed, 30) != 0
        || le_u16(fixed, 32) != 0
        || le_u16(fixed, 34) != 0
        || le_u16(fixed, 36) != 0
        || le_u32(fixed, 38) != EXTERNAL_ATTRIBUTES
    {
        return Err(integrity(
            "central header violates the closed ResearchBundle ZIP profile",
        ));
    }
    Ok(())
}

fn validate_local_fixed(
    fixed: &[u8; LOCAL_HEADER_BYTES as usize],
    entry: &RawEntry,
) -> Result<(), ResearchBundleError> {
    if le_u32(fixed, 0) != LOCAL_SIGNATURE
        || le_u16(fixed, 4) != VERSION_NEEDED
        || le_u16(fixed, 6) != 0
        || le_u16(fixed, 8) != 0
        || le_u16(fixed, 10) != DOS_TIME
        || le_u16(fixed, 12) != DOS_DATE
        || le_u32(fixed, 14) != entry.crc32
        || le_u32(fixed, 18) != entry.size
        || le_u32(fixed, 22) != entry.size
        || le_u16(fixed, 28) != 0
    {
        return Err(integrity(
            "local header disagrees with the exact central metadata",
        ));
    }
    Ok(())
}

fn validate_roster_name<'a>(
    index: usize,
    raw: &'a [u8],
    previous: Option<&str>,
) -> Result<&'a str, ResearchBundleError> {
    if raw.iter().any(|byte| !byte.is_ascii()) {
        return Err(integrity("bundle member name is not ASCII"));
    }
    let name = std::str::from_utf8(raw)
        .map_err(|_| integrity("bundle member name is not valid ASCII UTF-8"))?;
    validate_name_grammar(name)?;
    if index == 0 {
        if name != MANIFEST_NAME {
            return Err(integrity("manifest.json is not the first archive member"));
        }
    } else {
        if !is_blob_name(name) {
            return Err(integrity("bundle contains an unknown member name"));
        }
        if index > 1 {
            let previous =
                previous.ok_or_else(|| integrity("bundle member ordering is invalid"))?;
            if previous.as_bytes() >= name.as_bytes() {
                return Err(integrity(
                    "blob members are duplicated, aliased, or not digest-sorted",
                ));
            }
        }
    }
    Ok(name)
}

fn validate_name_grammar(name: &str) -> Result<(), ResearchBundleError> {
    if name.is_empty()
        || name.starts_with('/')
        || name.contains('\0')
        || name.contains('\\')
        || name.contains(':')
        || name
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(integrity(
            "bundle member name violates the closed path grammar",
        ));
    }
    Ok(())
}

fn is_blob_name(name: &str) -> bool {
    let Some(digest) = name.strip_prefix(BLOB_PREFIX) else {
        return false;
    };
    digest.len() == 64
        && digest
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

fn zip_secondary_validate(file: &File, raw: &RawPreflight) -> Result<(), ResearchBundleError> {
    let clone = file
        .try_clone()
        .map_err(|error| io_error(format!("archive descriptor clone failed: {error}")))?;
    let mut archive = zip::ZipArchive::new(clone).map_err(|error| {
        integrity(format!(
            "zip-rs rejected the raw-preflighted archive: {error}"
        ))
    })?;
    if archive.len() != raw.entries.len() || !archive.comment().is_empty() {
        return Err(integrity("zip-rs archive roster or comment disagrees"));
    }
    for (index, expected) in raw.entries.iter().enumerate() {
        let member = archive
            .by_index(index)
            .map_err(|error| integrity(format!("zip-rs member lookup failed: {error}")))?;
        if member.enclosed_name().is_none()
            || member.name_raw() != expected.name.as_bytes()
            || member.compression() != zip::CompressionMethod::Stored
            || member.compressed_size() != u64::from(expected.size)
            || member.size() != u64::from(expected.size)
            || member.crc32() != expected.crc32
            || member.is_dir()
            || member.unix_mode() != Some(0o100444)
            || !member.comment().is_empty()
            || member.extra_data().is_some_and(|extra| !extra.is_empty())
        {
            return Err(integrity(
                "zip-rs secondary metadata differs from the closed raw profile",
            ));
        }
    }
    Ok(())
}

fn verify_payload_pass(
    file: &mut File,
    raw: &RawPreflight,
    expected_manifest_sha256: Option<[u8; 32]>,
) -> Result<[u8; 32], ResearchBundleError> {
    let mut manifest_sha256 = [0_u8; 32];
    for (index, entry) in raw.entries.iter().enumerate() {
        let (sha256, crc32) = hash_member(file, entry)?;
        if crc32 != entry.crc32 {
            return Err(integrity("bundle member CRC32 does not match its header"));
        }
        if index == 0 {
            manifest_sha256 = sha256;
            if expected_manifest_sha256.is_some_and(|expected| expected != sha256) {
                return Err(integrity("manifest changed between validation passes"));
            }
        } else if !digest_matches_hex(&sha256, &entry.name[BLOB_PREFIX.len()..]) {
            return Err(integrity(
                "bundle blob SHA-256 does not match its member name",
            ));
        }
    }
    Ok(manifest_sha256)
}

fn read_owned_payloads_pending<T>(
    file: &mut File,
    raw: &RawPreflight,
    expected_manifest_sha256: [u8; 32],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    manifest_preflight: impl FnOnce(
        &[u8],
        &mut AllocationLedger,
    ) -> Result<(T, Vec<String>), ResearchBundleError>,
) -> Result<(ValidatedResearchBundleArchive, T, usize), ResearchBundleError> {
    let baseline = ledger.current();
    let remaining = ledger.limit().saturating_sub(baseline);
    let mut scratch = AllocationLedger::new(remaining);
    let (archive, manifest_preflight) = read_owned_payloads(
        file,
        raw,
        expected_manifest_sha256,
        limits,
        &mut scratch,
        manifest_preflight,
    )
    .map_err(|error| rebase_subledger_error(error, baseline, ledger.limit()))?;
    Ok((archive, manifest_preflight, scratch.current()))
}

fn validate_manifest_blob_roster(
    raw: &RawPreflight,
    expected_blob_digests: &[String],
) -> Result<(), ResearchBundleError> {
    let raw_blob_count = raw
        .entries
        .len()
        .checked_sub(1)
        .ok_or_else(|| integrity("bundle transport roster omits manifest.json"))?;
    if raw_blob_count != expected_blob_digests.len() {
        return Err(integrity(
            "bundle member roster differs from the canonical manifest blob count",
        ));
    }
    for (entry, expected_digest) in raw.entries.iter().skip(1).zip(expected_blob_digests) {
        if entry.name.strip_prefix(BLOB_PREFIX) != Some(expected_digest.as_str()) {
            return Err(integrity(
                "bundle member roster differs from the canonical manifest blob digests",
            ));
        }
    }
    Ok(())
}

fn string_vec_allocation_charge(
    values: &Vec<String>,
    stage: &str,
) -> Result<usize, ResearchBundleError> {
    let mut bytes = values
        .capacity()
        .checked_mul(std::mem::size_of::<String>())
        .ok_or_else(|| resource_limit(stage, u64::MAX, u64::MAX))?;
    for value in values {
        bytes = bytes
            .checked_add(value.capacity())
            .ok_or_else(|| resource_limit(stage, u64::MAX, u64::MAX))?;
    }
    Ok(bytes)
}

fn read_owned_payloads<T>(
    file: &mut File,
    raw: &RawPreflight,
    expected_manifest_sha256: [u8; 32],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    manifest_preflight: impl FnOnce(
        &[u8],
        &mut AllocationLedger,
    ) -> Result<(T, Vec<String>), ResearchBundleError>,
) -> Result<(ValidatedResearchBundleArchive, T), ResearchBundleError> {
    let manifest_entry = raw
        .entries
        .first()
        .ok_or_else(|| integrity("bundle transport roster omits manifest.json"))?;
    let manifest_size = usize::try_from(manifest_entry.size).map_err(|_| {
        resource_limit(
            "bundle_member_host_bytes",
            u64::from(manifest_entry.size),
            usize_u64(usize::MAX),
        )
    })?;
    let mut manifest_bytes = Vec::new();
    reserve_vec_exact(
        ledger,
        &mut manifest_bytes,
        manifest_size,
        "bundle_owned_manifest_bytes",
    )?;
    manifest_bytes.resize(manifest_size, 0);
    read_exact_at(file, manifest_entry.payload_offset, &mut manifest_bytes)?;
    let manifest_sha256 = sha256_bytes(&manifest_bytes);
    if crc32fast::hash(&manifest_bytes) != manifest_entry.crc32 {
        return Err(integrity("bundle member CRC32 changed on the owned pass"));
    }
    if manifest_sha256 != expected_manifest_sha256 {
        return Err(integrity("manifest changed between validation passes"));
    }
    if u64::try_from(manifest_bytes.len()).unwrap_or(u64::MAX) > limits.max_manifest_bytes {
        return Err(resource_limit(
            "bundle_manifest_bytes",
            u64::try_from(manifest_bytes.len()).unwrap_or(u64::MAX),
            limits.max_manifest_bytes,
        ));
    }

    let (manifest_preflight, expected_blob_digests) = manifest_preflight(&manifest_bytes, ledger)?;
    validate_manifest_blob_roster(raw, &expected_blob_digests)?;
    let roster_charge = string_vec_allocation_charge(
        &expected_blob_digests,
        "bundle_manifest_blob_roster_live_bytes",
    )?;
    drop(expected_blob_digests);
    ledger.release(roster_charge);

    let mut blobs = Vec::new();
    reserve_vec_exact(
        ledger,
        &mut blobs,
        raw.entries.len().saturating_sub(1),
        "bundle_owned_blob_table",
    )?;
    for entry in raw.entries.iter().skip(1) {
        let size = usize::try_from(entry.size).map_err(|_| {
            resource_limit(
                "bundle_member_host_bytes",
                u64::from(entry.size),
                usize_u64(usize::MAX),
            )
        })?;
        let mut payload = Vec::new();
        reserve_vec_exact(ledger, &mut payload, size, "bundle_owned_blob_bytes")?;
        payload.resize(size, 0);
        read_exact_at(file, entry.payload_offset, &mut payload)?;
        let sha256 = sha256_bytes(&payload);
        let crc32 = crc32fast::hash(&payload);
        if crc32 != entry.crc32 {
            return Err(integrity("bundle member CRC32 changed on the owned pass"));
        }
        if !digest_matches_hex(&sha256, &entry.name[BLOB_PREFIX.len()..]) {
            return Err(integrity("bundle blob changed on the owned pass"));
        }
        let digest = copy_string(
            ledger,
            &entry.name[BLOB_PREFIX.len()..],
            "bundle_owned_blob_digest",
        )?;
        blobs.push((digest, payload));
    }
    Ok((
        ValidatedResearchBundleArchive {
            manifest_bytes,
            blobs,
        },
        manifest_preflight,
    ))
}

fn hash_member(file: &mut File, entry: &RawEntry) -> Result<([u8; 32], u32), ResearchBundleError> {
    file.seek(SeekFrom::Start(entry.payload_offset))
        .map_err(|error| io_error(format!("member seek failed: {error}")))?;
    let mut sha256 = Sha256::new();
    let mut crc32 = crc32fast::Hasher::new();
    let mut remaining = u64::from(entry.size);
    let mut buffer = [0_u8; IO_CHUNK_BYTES];
    while remaining != 0 {
        let length = usize::try_from(remaining.min(buffer.len() as u64)).unwrap_or(buffer.len());
        read_exact_stream(file, &mut buffer[..length])?;
        sha256.update(&buffer[..length]);
        crc32.update(&buffer[..length]);
        remaining -= length as u64;
    }
    Ok((finalize_sha256(sha256), crc32.finalize()))
}

fn plan_archive<'a>(
    members: &'a [ResearchBundleArchiveMember],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<WritePlan<'a>, ResearchBundleError> {
    if members.is_empty() {
        return Err(invalid_request("bundle member roster is empty"));
    }
    let maximum_members = limits.max_entries.checked_add(1).ok_or_else(|| {
        resource_limit(
            "bundle_member_count",
            u64::MAX,
            usize_u64(limits.max_entries),
        )
    })?;
    if members.len() > maximum_members || members.len() >= usize::from(u16::MAX) {
        return Err(resource_limit(
            "bundle_member_count",
            usize_u64(members.len()),
            usize_u64(maximum_members.min(usize::from(u16::MAX) - 1)),
        ));
    }
    let mut entries = Vec::new();
    reserve_vec_exact(
        ledger,
        &mut entries,
        members.len(),
        "bundle_write_entry_table",
    )?;
    let mut local_cursor = 0_u64;
    let mut payload_bytes = 0_u64;
    for (index, member) in members.iter().enumerate() {
        if member.name.len() > limits.max_name_bytes {
            return Err(resource_limit(
                "bundle_member_name_bytes",
                usize_u64(member.name.len()),
                usize_u64(limits.max_name_bytes),
            ));
        }
        validate_roster_name(
            index,
            member.name.as_bytes(),
            entries.last().map(|entry: &WriteEntry<'_>| entry.name),
        )?;
        let size = u64::try_from(member.bytes.len()).map_err(|_| {
            resource_limit("bundle_member_bytes", u64::MAX, limits.max_archive_bytes)
        })?;
        if size >= u64::from(u32::MAX) {
            return Err(resource_limit(
                "bundle_member_classic_zip_bytes",
                size,
                u64::from(u32::MAX) - 1,
            ));
        }
        if index == 0 {
            if size > limits.max_manifest_bytes {
                return Err(resource_limit(
                    "bundle_manifest_bytes",
                    size,
                    limits.max_manifest_bytes,
                ));
            }
        } else {
            if size > limits.max_blob_bytes {
                return Err(resource_limit(
                    "bundle_blob_bytes",
                    size,
                    limits.max_blob_bytes,
                ));
            }
            payload_bytes = payload_bytes.checked_add(size).ok_or_else(|| {
                resource_limit("bundle_payload_bytes", u64::MAX, limits.max_payload_bytes)
            })?;
            if payload_bytes > limits.max_payload_bytes {
                return Err(resource_limit(
                    "bundle_payload_bytes",
                    payload_bytes,
                    limits.max_payload_bytes,
                ));
            }
            let expected = &member.name[BLOB_PREFIX.len()..];
            if !digest_matches_hex(&sha256_bytes(&member.bytes), expected) {
                return Err(integrity(
                    "bundle writer blob name does not match its payload SHA-256",
                ));
            }
        }
        if local_cursor >= u64::from(u32::MAX) {
            return Err(resource_limit(
                "bundle_local_header_offset",
                local_cursor,
                u64::from(u32::MAX) - 1,
            ));
        }
        let local_offset = u32::try_from(local_cursor).map_err(|_| {
            resource_limit(
                "bundle_local_header_offset",
                local_cursor,
                u64::from(u32::MAX) - 1,
            )
        })?;
        local_cursor =
            checked_add_archive(local_cursor, LOCAL_HEADER_BYTES, limits.max_archive_bytes)?;
        local_cursor = checked_add_archive(
            local_cursor,
            usize_u64(member.name.len()),
            limits.max_archive_bytes,
        )?;
        local_cursor = checked_add_archive(local_cursor, size, limits.max_archive_bytes)?;
        entries.push(WriteEntry {
            name: &member.name,
            bytes: &member.bytes,
            crc32: crc32fast::hash(&member.bytes),
            local_offset,
        });
    }
    if local_cursor >= u64::from(u32::MAX) {
        return Err(resource_limit(
            "bundle_central_directory_offset",
            local_cursor,
            u64::from(u32::MAX) - 1,
        ));
    }
    let central_offset = u32::try_from(local_cursor).map_err(|_| {
        resource_limit(
            "bundle_central_directory_offset",
            local_cursor,
            u64::from(u32::MAX) - 1,
        )
    })?;
    let mut central_size = 0_u64;
    for entry in &entries {
        central_size =
            checked_add_archive(central_size, CENTRAL_HEADER_BYTES, limits.max_archive_bytes)?;
        central_size = checked_add_archive(
            central_size,
            usize_u64(entry.name.len()),
            limits.max_archive_bytes,
        )?;
    }
    if central_size >= u64::from(u32::MAX) {
        return Err(resource_limit(
            "bundle_central_directory_bytes",
            central_size,
            u64::from(u32::MAX) - 1,
        ));
    }
    let archive_size = checked_add_archive(
        checked_add_archive(local_cursor, central_size, limits.max_archive_bytes)?,
        EOCD_BYTES,
        limits.max_archive_bytes,
    )?;
    Ok(WritePlan {
        entries,
        central_offset,
        central_size: u32::try_from(central_size).expect("prechecked classic central size"),
        archive_size,
    })
}

fn plan_archive_charged<'a>(
    members: &'a [ResearchBundleArchiveMember],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<WritePlan<'a>, ResearchBundleError> {
    let baseline = ledger.current();
    let remaining = ledger.limit().saturating_sub(baseline);
    let mut scratch = AllocationLedger::new(remaining);
    let plan = plan_archive(members, limits, &mut scratch)
        .map_err(|error| rebase_subledger_error(error, baseline, ledger.limit()))?;
    ledger.charge_capacity("bundle_write_plan", scratch.current())?;
    Ok(plan)
}

fn write_temp_archive(fd: OwnedFd, plan: &WritePlan<'_>) -> Result<(), ResearchBundleError> {
    let mut file = File::from(fd);
    emit_archive(&mut file, plan)?;
    let written = file
        .stream_position()
        .map_err(|error| io_error(format!("bundle final position query failed: {error}")))?;
    if written != plan.archive_size {
        return Err(integrity(
            "bundle writer produced a non-canonical byte length",
        ));
    }
    rustix::fs::fchmod(
        &file,
        rustix::fs::Mode::RUSR | rustix::fs::Mode::RGRP | rustix::fs::Mode::ROTH,
    )
    .map_err(|error| {
        io_error(format!(
            "bundle temp permission finalization failed: {error}"
        ))
    })?;
    file.sync_all()
        .map_err(|error| io_error(format!("bundle temp fsync failed: {error}")))
}

fn planned_archive_sha256(plan: &WritePlan<'_>) -> Result<[u8; 32], ResearchBundleError> {
    let mut sink = Sha256Sink::new();
    emit_archive(&mut sink, plan)?;
    let (length, digest) = sink.finish();
    if length != plan.archive_size {
        return Err(integrity(
            "planned bundle digest length differs from canonical archive arithmetic",
        ));
    }
    Ok(digest)
}

fn emit_archive(output: &mut impl Write, plan: &WritePlan<'_>) -> Result<(), ResearchBundleError> {
    for entry in &plan.entries {
        let size = u32::try_from(entry.bytes.len()).expect("write plan checked member size");
        let name_len = u16::try_from(entry.name.len()).expect("closed member name fits u16");
        let mut header = [0_u8; LOCAL_HEADER_BYTES as usize];
        put_u32(&mut header, 0, LOCAL_SIGNATURE);
        put_u16(&mut header, 4, VERSION_NEEDED);
        put_u16(&mut header, 10, DOS_TIME);
        put_u16(&mut header, 12, DOS_DATE);
        put_u32(&mut header, 14, entry.crc32);
        put_u32(&mut header, 18, size);
        put_u32(&mut header, 22, size);
        put_u16(&mut header, 26, name_len);
        output
            .write_all(&header)
            .and_then(|()| output.write_all(entry.name.as_bytes()))
            .and_then(|()| output.write_all(entry.bytes))
            .map_err(|error| io_error(format!("bundle local-member write failed: {error}")))?;
    }
    for entry in &plan.entries {
        let size = u32::try_from(entry.bytes.len()).expect("write plan checked member size");
        let name_len = u16::try_from(entry.name.len()).expect("closed member name fits u16");
        let mut header = [0_u8; CENTRAL_HEADER_BYTES as usize];
        put_u32(&mut header, 0, CENTRAL_SIGNATURE);
        put_u16(&mut header, 4, VERSION_MADE_BY);
        put_u16(&mut header, 6, VERSION_NEEDED);
        put_u16(&mut header, 12, DOS_TIME);
        put_u16(&mut header, 14, DOS_DATE);
        put_u32(&mut header, 16, entry.crc32);
        put_u32(&mut header, 20, size);
        put_u32(&mut header, 24, size);
        put_u16(&mut header, 28, name_len);
        put_u32(&mut header, 38, EXTERNAL_ATTRIBUTES);
        put_u32(&mut header, 42, entry.local_offset);
        output
            .write_all(&header)
            .and_then(|()| output.write_all(entry.name.as_bytes()))
            .map_err(|error| io_error(format!("bundle central-member write failed: {error}")))?;
    }
    let mut eocd = [0_u8; EOCD_BYTES as usize];
    put_u32(&mut eocd, 0, EOCD_SIGNATURE);
    let count = u16::try_from(plan.entries.len()).expect("write plan checked member count");
    put_u16(&mut eocd, 8, count);
    put_u16(&mut eocd, 10, count);
    put_u32(&mut eocd, 12, plan.central_size);
    put_u32(&mut eocd, 16, plan.central_offset);
    output
        .write_all(&eocd)
        .map_err(|error| io_error(format!("bundle EOCD write failed: {error}")))
}

fn open_parent_directory(path: &Path) -> Result<OwnedFd, ResearchBundleError> {
    let parent_path = path
        .parent()
        .ok_or_else(|| invalid_request("bundle path has no parent directory"))?;
    let absolute = parent_path.is_absolute();
    let anchor = if absolute {
        Path::new("/")
    } else {
        Path::new(".")
    };
    let mut current = rustix::fs::openat(
        rustix::fs::CWD,
        anchor,
        directory_flags(),
        rustix::fs::Mode::empty(),
    )
    .map_err(|error| io_error(format!("bundle parent anchor open failed: {error}")))?;
    for component in parent_path.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(name) => {
                current = rustix::fs::openat(
                    &current,
                    name,
                    directory_flags(),
                    rustix::fs::Mode::empty(),
                )
                .map_err(|error| {
                    io_error(format!("bundle parent component open failed: {error}"))
                })?;
            }
            _ => {
                return Err(invalid_request(
                    "bundle path parent must be lexically normalized without dot components",
                ));
            }
        }
    }
    Ok(current)
}

fn directory_flags() -> rustix::fs::OFlags {
    rustix::fs::OFlags::RDONLY
        | rustix::fs::OFlags::DIRECTORY
        | rustix::fs::OFlags::NOFOLLOW
        | rustix::fs::OFlags::CLOEXEC
}

fn validate_parent_directory(parent: &OwnedFd) -> Result<rustix::fs::Stat, ResearchBundleError> {
    let stat = rustix::fs::fstat(parent)
        .map_err(|error| io_error(format!("bundle parent fstat failed: {error}")))?;
    if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory {
        return Err(integrity("bundle parent is not a directory"));
    }
    Ok(stat)
}

fn validate_local_filesystem(fd: &OwnedFd) -> Result<(), ResearchBundleError> {
    let stats = rustix::fs::fstatfs(fd)
        .map_err(|error| io_error(format!("bundle parent fstatfs failed: {error}")))?;
    let kind = stats.f_type as i64 as u64;
    let rejected = [
        0x0000_6969,
        0x517b,
        0xff53_4d42,
        0x6573_5546,
        0x794c_7630,
        0x0000_9fa0,
        0x6265_6572,
        0x1cd1,
        0x7363_6673,
        0x6462_6720,
        0x6367_7270,
    ];
    if rejected.contains(&kind) {
        return Err(ResearchBundleError::Io {
            detail: format!(
                "bundle filesystem magic 0x{kind:x} is not a supported local filesystem"
            ),
        });
    }
    Ok(())
}

fn validate_bundle_path(path: &Path) -> Result<(), ResearchBundleError> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid_request("bundle path must have a UTF-8 file name"))?;
    if !name.ends_with(".alfars-bundle") || name == ".alfars-bundle" {
        return Err(invalid_request(
            "bundle path suffix must be exactly .alfars-bundle",
        ));
    }
    Ok(())
}

fn create_unique_temp(
    parent: &OwnedFd,
    expected_device: u64,
    ledger: &mut AllocationLedger,
) -> Result<(String, OwnedFd), ResearchBundleError> {
    for _ in 0..TEMP_ATTEMPTS {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = rustix::process::getpid().as_raw_nonzero().get();
        let required = 32 + decimal_digits_i32(pid) + decimal_digits_u64(counter);
        let mut name = String::new();
        reserve_string_exact(ledger, &mut name, required, "bundle_temp_name")?;
        write!(&mut name, ".alfars-bundle.{pid}.{counter}.tmp")
            .map_err(|_| integrity("bundle temp-name formatting failed"))?;
        let opened = rustix::fs::openat(
            parent,
            Path::new(&name),
            rustix::fs::OFlags::WRONLY
                | rustix::fs::OFlags::CREATE
                | rustix::fs::OFlags::EXCL
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        );
        match opened {
            Ok(fd) => {
                let stat = match rustix::fs::fstat(&fd) {
                    Ok(stat) => stat,
                    Err(error) => {
                        drop(fd);
                        cleanup_temp_best_effort(parent, &name);
                        ledger.release(name.capacity());
                        return Err(io_error(format!("bundle temp fstat failed: {error}")));
                    }
                };
                if rustix::fs::FileType::from_raw_mode(stat.st_mode)
                    != rustix::fs::FileType::RegularFile
                    || stat.st_nlink != 1
                    || stat.st_dev != expected_device
                {
                    drop(fd);
                    cleanup_temp_best_effort(parent, &name);
                    ledger.release(name.capacity());
                    return Err(integrity(
                        "new bundle temp is not a same-filesystem single-link regular file",
                    ));
                }
                return Ok((name, fd));
            }
            Err(error) if error == rustix::io::Errno::EXIST => {
                ledger.release(name.capacity());
            }
            Err(error) => {
                ledger.release(name.capacity());
                return Err(io_error(format!("bundle temp creation failed: {error}")));
            }
        }
    }
    Err(io_error("could not allocate a unique bundle temp name"))
}

fn open_archive_at(
    parent: &OwnedFd,
    name: &Path,
    expected_device: u64,
    limits: &ResearchBundleLimits,
) -> Result<File, ResearchBundleError> {
    preflight_archive_entry(parent, name, expected_device, limits, false)?;
    let fd = match rustix::fs::openat(
        parent,
        name,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::NONBLOCK
            | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    ) {
        Ok(fd) => fd,
        Err(error) if error == rustix::io::Errno::LOOP => {
            return Err(integrity("bundle destination is a symbolic link"));
        }
        Err(error) => return Err(io_error(format!("bundle reopen failed: {error}"))),
    };
    let file = File::from(fd);
    validate_open_file_shape(&file, expected_device, limits)?;
    Ok(file)
}

fn preflight_archive_entry(
    parent: &OwnedFd,
    name: &Path,
    expected_device: u64,
    limits: &ResearchBundleLimits,
    missing_is_source_not_found: bool,
) -> Result<(), ResearchBundleError> {
    let stat = match rustix::fs::statat(parent, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => stat,
        Err(error) if error == rustix::io::Errno::NOENT && missing_is_source_not_found => {
            return Err(ResearchBundleError::SourceNotFound);
        }
        Err(error) => return Err(io_error(format!("bundle entry stat failed: {error}"))),
    };
    if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::RegularFile
        || stat.st_nlink != 1
        || stat.st_dev != expected_device
    {
        return Err(integrity(
            "bundle entry is not a same-filesystem single-link regular file",
        ));
    }
    let size = u64::try_from(stat.st_size)
        .map_err(|_| integrity("bundle entry reports a negative size"))?;
    if size > limits.max_archive_bytes {
        return Err(resource_limit(
            "bundle_archive_bytes",
            size,
            limits.max_archive_bytes,
        ));
    }
    Ok(())
}

fn validate_open_file_shape(
    file: &File,
    expected_device: u64,
    limits: &ResearchBundleLimits,
) -> Result<(), ResearchBundleError> {
    let stat = rustix::fs::fstat(file)
        .map_err(|error| io_error(format!("bundle file fstat failed: {error}")))?;
    if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::RegularFile
        || stat.st_nlink != 1
        || stat.st_dev != expected_device
    {
        return Err(integrity(
            "bundle file is not a same-filesystem single-link regular file",
        ));
    }
    let size = u64::try_from(stat.st_size)
        .map_err(|_| integrity("bundle file reports a negative size"))?;
    if size > limits.max_archive_bytes {
        return Err(resource_limit(
            "bundle_archive_bytes",
            size,
            limits.max_archive_bytes,
        ));
    }
    Ok(())
}

fn existing_destination_is_exact(
    parent: &OwnedFd,
    destination_name: &std::ffi::OsStr,
    temp_name: &Path,
    expected_device: u64,
    limits: &ResearchBundleLimits,
) -> Result<bool, ResearchBundleError> {
    let mut destination =
        open_archive_at(parent, Path::new(destination_name), expected_device, limits)?;
    let mut temp = open_archive_at(parent, temp_name, expected_device, limits)?;
    let destination_size = FileIdentity::read(&destination, limits.max_archive_bytes)?.size;
    let temp_size = FileIdentity::read(&temp, limits.max_archive_bytes)?.size;
    if destination_size != temp_size {
        return Ok(false);
    }
    destination
        .seek(SeekFrom::Start(0))
        .and_then(|_| temp.seek(SeekFrom::Start(0)))
        .map_err(|error| io_error(format!("bundle comparison seek failed: {error}")))?;
    let mut left = [0_u8; IO_CHUNK_BYTES];
    let mut right = [0_u8; IO_CHUNK_BYTES];
    let mut remaining = destination_size;
    while remaining != 0 {
        let length = usize::try_from(remaining.min(left.len() as u64)).unwrap_or(left.len());
        read_exact_stream(&mut destination, &mut left[..length])?;
        read_exact_stream(&mut temp, &mut right[..length])?;
        if left[..length] != right[..length] {
            return Ok(false);
        }
        remaining -= length as u64;
    }
    Ok(true)
}

fn cleanup_temp_durable(parent: &OwnedFd, name: &str) -> Result<(), ResearchBundleError> {
    rustix::fs::unlinkat(parent, Path::new(name), rustix::fs::AtFlags::empty())
        .map_err(|error| io_error(format!("bundle temp cleanup failed: {error}")))?;
    rustix::fs::fsync(parent)
        .map_err(|error| io_error(format!("bundle temp cleanup fsync failed: {error}")))
}

fn cleanup_temp_best_effort(parent: &OwnedFd, name: &str) {
    let _ = rustix::fs::unlinkat(parent, Path::new(name), rustix::fs::AtFlags::empty());
    let _ = rustix::fs::fsync(parent);
}

fn hash_file(file: &mut File, size: u64) -> Result<[u8; 32], ResearchBundleError> {
    hash_range(file, 0, size)
}

fn hash_range(file: &mut File, offset: u64, size: u64) -> Result<[u8; 32], ResearchBundleError> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|error| io_error(format!("archive hash seek failed: {error}")))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; IO_CHUNK_BYTES];
    let mut remaining = size;
    while remaining != 0 {
        let length = usize::try_from(remaining.min(buffer.len() as u64)).unwrap_or(buffer.len());
        read_exact_stream(file, &mut buffer[..length])?;
        hasher.update(&buffer[..length]);
        remaining -= length as u64;
    }
    Ok(finalize_sha256(hasher))
}

fn read_exact_at(
    file: &mut File,
    offset: u64,
    output: &mut [u8],
) -> Result<(), ResearchBundleError> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|error| io_error(format!("archive seek failed: {error}")))?;
    read_exact_stream(file, output)
}

fn read_exact_stream(file: &mut File, output: &mut [u8]) -> Result<(), ResearchBundleError> {
    file.read_exact(output).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            integrity("bundle is truncated")
        } else {
            io_error(format!("bundle read failed: {error}"))
        }
    })
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut output = [0_u8; 32];
    output.copy_from_slice(&digest);
    output
}

fn finalize_sha256(hasher: Sha256) -> [u8; 32] {
    let digest = hasher.finalize();
    let mut output = [0_u8; 32];
    output.copy_from_slice(&digest);
    output
}

fn digest_matches_hex(digest: &[u8; 32], expected: &str) -> bool {
    if expected.len() != 64 {
        return false;
    }
    for (index, byte) in digest.iter().copied().enumerate() {
        if expected.as_bytes()[index * 2] != hex_digit(byte >> 4)
            || expected.as_bytes()[index * 2 + 1] != hex_digit(byte & 0x0f)
        {
            return false;
        }
    }
    true
}

fn hex_digit(value: u8) -> u8 {
    if value < 10 {
        b'0' + value
    } else {
        b'a' + (value - 10)
    }
}

fn le_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn le_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn checked_add_archive(
    current: u64,
    additional: u64,
    limit: u64,
) -> Result<u64, ResearchBundleError> {
    let requested = current
        .checked_add(additional)
        .ok_or_else(|| resource_limit("bundle_archive_bytes", u64::MAX, limit))?;
    if requested > limit {
        return Err(resource_limit("bundle_archive_bytes", requested, limit));
    }
    Ok(requested)
}

fn decimal_digits_u64(mut value: u64) -> usize {
    let mut digits = 1;
    while value >= 10 {
        value /= 10;
        digits += 1;
    }
    digits
}

fn decimal_digits_i32(value: i32) -> usize {
    if value < 0 {
        1 + decimal_digits_u64(u64::from(value.unsigned_abs()))
    } else {
        decimal_digits_u64(value as u64)
    }
}

fn usize_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn invalid_request(detail: impl Into<String>) -> ResearchBundleError {
    ResearchBundleError::InvalidRequest {
        detail: detail.into(),
    }
}

fn integrity(detail: impl Into<String>) -> ResearchBundleError {
    ResearchBundleError::Integrity {
        detail: detail.into(),
    }
}

fn resource_limit(stage: &str, requested: u64, limit: u64) -> ResearchBundleError {
    ResearchBundleError::ResourceLimit {
        stage: stage.into(),
        requested,
        limit,
    }
}

fn rebase_subledger_error(
    error: ResearchBundleError,
    baseline: usize,
    full_limit: usize,
) -> ResearchBundleError {
    match error {
        ResearchBundleError::ResourceLimit {
            stage, requested, ..
        } if matches!(
            stage.as_str(),
            "bundle_raw_entry_table"
                | "bundle_raw_member_name"
                | "bundle_owned_blob_table"
                | "bundle_owned_manifest_bytes"
                | "bundle_owned_blob_bytes"
                | "bundle_owned_blob_digest"
                | "bundle_write_entry_table"
        ) =>
        {
            ResearchBundleError::ResourceLimit {
                stage,
                requested: usize_u64(baseline).saturating_add(requested),
                limit: usize_u64(full_limit),
            }
        }
        other => other,
    }
}

fn io_error(detail: impl Into<String>) -> ResearchBundleError {
    ResearchBundleError::Io {
        detail: detail.into(),
    }
}

fn recovery_required(detail: impl Into<String>) -> ResearchBundleError {
    ResearchBundleError::RecoveryRequired {
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    const TRANSPORT_PAYLOAD_DIGEST: &str =
        "9f8c6ac6b5c28cb4ee2252bb531121a3d29ba244b97a522988cd1a8f5974a59a";

    fn limits() -> ResearchBundleLimits {
        ResearchBundleLimits {
            max_roots: 8,
            max_entries: 32,
            max_edges: 128,
            max_code_hashes: 32,
            max_depth: 32,
            max_name_bytes: 128,
            max_manifest_bytes: 16 * 1024,
            max_blob_bytes: 64 * 1024,
            max_archive_bytes: 256 * 1024,
            max_payload_bytes: 128 * 1024,
            max_task_allocation_bytes: 512 * 1024,
        }
    }

    fn members() -> Vec<ResearchBundleArchiveMember> {
        let payload = b"transport-profile-payload".to_vec();
        vec![
            ResearchBundleArchiveMember {
                name: MANIFEST_NAME.into(),
                bytes: b"{\"transport\":1}\n".to_vec(),
            },
            ResearchBundleArchiveMember {
                name: format!("{BLOB_PREFIX}{TRANSPORT_PAYLOAD_DIGEST}"),
                bytes: payload,
            },
        ]
    }

    fn admitted_blob_digests(
        ledger: &mut AllocationLedger,
    ) -> Result<Vec<String>, ResearchBundleError> {
        let mut digests = Vec::new();
        reserve_vec_exact(ledger, &mut digests, 1, "bundle_test_manifest_blob_roster")?;
        digests.push(copy_string(
            ledger,
            TRANSPORT_PAYLOAD_DIGEST,
            "bundle_test_manifest_blob_digest",
        )?);
        Ok(digests)
    }

    fn destination(directory: &tempfile::TempDir, name: &str) -> std::path::PathBuf {
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700))
            .expect("set test directory mode");
        directory.path().join(format!("{name}.alfars-bundle"))
    }

    fn read_transport(
        source: &Path,
        limits: &ResearchBundleLimits,
        ledger: &mut AllocationLedger,
    ) -> Result<ValidatedResearchBundleArchive, ResearchBundleError> {
        read_validate_bundle(source, limits, ledger, |_, ledger| {
            Ok(((), admitted_blob_digests(ledger)?))
        })
        .map(|(archive, ())| archive)
    }

    #[test]
    fn research_bundle_transport_exact_raw_profile_and_roundtrip() {
        let directory = tempfile::tempdir().expect("create transport directory");
        let path = destination(&directory, "exact");
        let limits = limits();
        let mut ledger = AllocationLedger::new(limits.max_task_allocation_bytes);
        write_bundle_atomic(&path, &members(), &limits, &mut ledger).expect("publish bundle");
        let (archive, manifest_bytes) =
            read_validate_bundle(&path, &limits, &mut ledger, |manifest, manifest_ledger| {
                assert_eq!(manifest, b"{\"transport\":1}\n");
                assert_eq!(manifest_ledger.current(), manifest.len());
                Ok((manifest.len(), admitted_blob_digests(manifest_ledger)?))
            })
            .expect("read bundle");
        assert_eq!(manifest_bytes, archive.manifest_bytes.len());
        assert_eq!(archive.manifest_bytes, b"{\"transport\":1}\n");
        assert_eq!(archive.blobs.len(), 1);

        let bytes = std::fs::read(&path).expect("read raw archive");
        assert_eq!(le_u32(&bytes, 0), LOCAL_SIGNATURE);
        assert_eq!(&bytes[4..6], &[0x0a, 0x00]);
        let central = bytes
            .windows(4)
            .position(|window| window == CENTRAL_SIGNATURE.to_le_bytes())
            .expect("central signature");
        assert_eq!(&bytes[central + 4..central + 8], &[0x0a, 0x03, 0x0a, 0x00]);
        assert_eq!(le_u32(&bytes, central + 38), EXTERNAL_ATTRIBUTES);
        assert_eq!(
            le_u32(&bytes, bytes.len() - EOCD_BYTES as usize),
            EOCD_SIGNATURE
        );
        archive.release_allocation_charge(&mut ledger);
        assert_eq!(ledger.current(), 0);
    }

    #[test]
    fn research_bundle_transport_rejects_each_version_plane_and_trailer() {
        let directory = tempfile::tempdir().expect("create transport directory");
        let path = destination(&directory, "hostile");
        let limits = limits();
        let mut ledger = AllocationLedger::new(limits.max_task_allocation_bytes);
        write_bundle_atomic(&path, &members(), &limits, &mut ledger).expect("publish bundle");
        let original = std::fs::read(&path).expect("read archive");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
            .expect("make hostile archive writable");
        let central = original
            .windows(4)
            .position(|window| window == CENTRAL_SIGNATURE.to_le_bytes())
            .expect("central signature");
        for offset in [4, 5, central + 4, central + 5, central + 6, central + 7] {
            let mut mutated = original.clone();
            mutated[offset] ^= 1;
            std::fs::write(&path, mutated).expect("write mutation");
            assert!(matches!(
                read_transport(&path, &limits, &mut ledger),
                Err(ResearchBundleError::Integrity { .. })
            ));
            assert_eq!(ledger.current(), 0);
        }

        let mut coherent_v20 = original.clone();
        let local_offsets: Vec<_> = original
            .windows(4)
            .enumerate()
            .filter_map(|(offset, bytes)| {
                (bytes == LOCAL_SIGNATURE.to_le_bytes()).then_some(offset)
            })
            .collect();
        let central_offsets: Vec<_> = original
            .windows(4)
            .enumerate()
            .filter_map(|(offset, bytes)| {
                (bytes == CENTRAL_SIGNATURE.to_le_bytes()).then_some(offset)
            })
            .collect();
        for offset in local_offsets {
            coherent_v20[offset + 4..offset + 6].copy_from_slice(&[0x14, 0x00]);
        }
        for offset in central_offsets {
            coherent_v20[offset + 4..offset + 8].copy_from_slice(&[0x14, 0x03, 0x14, 0x00]);
        }
        std::fs::write(&path, coherent_v20).expect("write coherent v20 mutation");
        assert!(matches!(
            read_transport(&path, &limits, &mut ledger),
            Err(ResearchBundleError::Integrity { .. })
        ));

        let mut aliased_name = original.clone();
        aliased_name[LOCAL_HEADER_BYTES as usize] = b'M';
        aliased_name[central + CENTRAL_HEADER_BYTES as usize] = b'M';
        std::fs::write(&path, aliased_name).expect("write name alias");
        assert!(matches!(
            read_transport(&path, &limits, &mut ledger),
            Err(ResearchBundleError::Integrity { .. })
        ));

        let mut link_metadata = original.clone();
        put_u32(&mut link_metadata, central + 38, 0xa1ff_0000);
        std::fs::write(&path, link_metadata).expect("write link metadata");
        assert!(matches!(
            read_transport(&path, &limits, &mut ledger),
            Err(ResearchBundleError::Integrity { .. })
        ));

        let mut excessive_count = original.clone();
        let eocd = excessive_count.len() - EOCD_BYTES as usize;
        put_u16(&mut excessive_count, eocd + 8, 1_000);
        put_u16(&mut excessive_count, eocd + 10, 1_000);
        std::fs::write(&path, excessive_count).expect("write hostile member count");
        assert!(matches!(
            read_transport(&path, &limits, &mut ledger),
            Err(ResearchBundleError::ResourceLimit { .. })
        ));

        let mut trailer = original.clone();
        trailer.push(0);
        std::fs::write(&path, trailer).expect("write trailer");
        assert!(matches!(
            read_transport(&path, &limits, &mut ledger),
            Err(ResearchBundleError::Integrity { .. })
        ));

        let symlink_path = destination(&directory, "symlink");
        std::os::unix::fs::symlink(&path, &symlink_path).expect("create source symlink");
        assert!(matches!(
            read_transport(&symlink_path, &limits, &mut ledger),
            Err(ResearchBundleError::Integrity { .. })
        ));

        let hard_source = destination(&directory, "hard-source");
        let hard_alias = destination(&directory, "hard-alias");
        std::fs::write(&hard_source, &original).expect("write hard-link source");
        std::fs::hard_link(&hard_source, &hard_alias).expect("create hard-link alias");
        assert!(matches!(
            read_transport(&hard_source, &limits, &mut ledger),
            Err(ResearchBundleError::Integrity { .. })
        ));
        assert_eq!(ledger.current(), 0);
    }

    #[test]
    fn research_bundle_transport_caps_precede_payload_allocation_and_conflict_is_exact() {
        let directory = tempfile::tempdir().expect("create transport directory");
        let path = destination(&directory, "caps");
        let limits = limits();
        let values = members();
        let mut ledger = AllocationLedger::new(limits.max_task_allocation_bytes);
        write_bundle_atomic(&path, &values, &limits, &mut ledger).expect("publish bundle");
        write_bundle_atomic(&path, &values, &limits, &mut ledger).expect("idempotent publish");

        let mut different = values;
        different[0].bytes.push(b' ');
        assert!(matches!(
            write_bundle_atomic(&path, &different, &limits, &mut ledger),
            Err(ResearchBundleError::Conflict { .. })
        ));

        let archive_len = std::fs::metadata(&path).expect("archive metadata").len();
        let mut exact_archive = limits.clone();
        exact_archive.max_archive_bytes = archive_len;
        let exact =
            read_transport(&path, &exact_archive, &mut ledger).expect("exact archive cap succeeds");
        exact.release_allocation_charge(&mut ledger);
        let mut capped = limits.clone();
        capped.max_archive_bytes = archive_len - 1;
        assert!(matches!(
            read_transport(&path, &capped, &mut ledger),
            Err(ResearchBundleError::ResourceLimit { .. })
        ));

        let cap_mutations: [fn(&mut ResearchBundleLimits); 4] = [
            |limits: &mut ResearchBundleLimits| limits.max_name_bytes = MANIFEST_NAME.len() - 1,
            |limits: &mut ResearchBundleLimits| limits.max_manifest_bytes = 1,
            |limits: &mut ResearchBundleLimits| limits.max_blob_bytes = 1,
            |limits: &mut ResearchBundleLimits| limits.max_payload_bytes = 1,
        ];
        for mutate in cap_mutations {
            let mut capped = limits.clone();
            mutate(&mut capped);
            assert!(matches!(
                read_transport(&path, &capped, &mut ledger),
                Err(ResearchBundleError::ResourceLimit { .. })
            ));
        }

        let mut probe = AllocationLedger::new(limits.max_task_allocation_bytes);
        let archive = read_transport(&path, &limits, &mut probe).expect("probe task peak");
        let exact_task_bytes = probe.peak();
        archive.release_allocation_charge(&mut probe);
        assert_eq!(probe.current(), 0);

        let mut exact_task = limits.clone();
        exact_task.max_task_allocation_bytes = exact_task_bytes;
        let mut exact_ledger = AllocationLedger::new(exact_task_bytes);
        let archive =
            read_transport(&path, &exact_task, &mut exact_ledger).expect("exact task cap succeeds");
        archive.release_allocation_charge(&mut exact_ledger);
        assert_eq!(exact_ledger.current(), 0);

        let mut short_task = exact_task;
        short_task.max_task_allocation_bytes = exact_task_bytes - 1;
        let mut short_ledger = AllocationLedger::new(exact_task_bytes - 1);
        assert!(matches!(
            read_transport(&path, &short_task, &mut short_ledger),
            Err(ResearchBundleError::ResourceLimit { .. })
        ));
        assert_eq!(short_ledger.current(), 0);
        assert_eq!(ledger.current(), 0);
    }
}
