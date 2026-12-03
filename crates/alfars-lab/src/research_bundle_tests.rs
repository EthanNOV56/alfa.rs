use super::*;

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::opt_run::tests::{complete_real_research_bundle_roots, real_opt_fixture};
use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::resource::{AllocationLedger, FixedNodeProbe, FixedNodeSite};
use alfars_core::temporal::{FrozenClock, Timestamp};
use alfars_data::StorageHandle;
use alfars_executor::AccountBacktestRecord;
use alfars_persistence::{PersistenceLimits, ResearchLocalPersistenceConfig};
use alfars_strat::StratRecord;

use super::super::research_bundle_transport::{
    ResearchBundleArchiveMember, ValidatedResearchBundleArchive, read_validate_bundle,
    write_bundle_atomic,
};

const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * MIB;
const TEST_TASK_BYTES: usize = 3 * GIB;
const TEST_SCHEMA: &str = "research-bundle-v1-authentic";
const CHILD_MODE: &str = "ALFARS_RESEARCH_BUNDLE_FRESH_CHILD";
const CHILD_ROOT: &str = "ALFARS_RESEARCH_BUNDLE_FRESH_ROOT";
const CHILD_BUNDLE_ID: &str = "ALFARS_RESEARCH_BUNDLE_FRESH_BUNDLE_ID";
const CHILD_STRAT_DIGEST: &str = "ALFARS_RESEARCH_BUNDLE_FRESH_STRAT_DIGEST";
const CHILD_OPT_DIGEST: &str = "ALFARS_RESEARCH_BUNDLE_FRESH_OPT_DIGEST";
const CHILD_ACCOUNT_DIGEST: &str = "ALFARS_RESEARCH_BUNDLE_FRESH_ACCOUNT_DIGEST";
const GOLDEN_ARCHIVE: &str = "tests/golden/research_bundle_v1.alfars-bundle";
const GOLDEN_PROVENANCE: &str = "tests/golden/research_bundle_v1.provenance.json";

struct AuthenticBundleFixture {
    _directory: tempfile::TempDir,
    archive: PathBuf,
    manifest: ResearchBundleManifest,
    roots_in_caller_order: Vec<ResearchBundleRoot>,
    strat: StratRecord,
    recursive_opt: OptRunRecord,
    account: AccountBacktestRecord,
    limits: ResearchBundleLimits,
}

#[derive(Clone, Debug)]
struct AuthenticZipEntryLayout {
    local_offset: usize,
    central_offset: usize,
    name_len: usize,
}

#[derive(Clone, Debug)]
struct AuthenticZipLayout {
    eocd_offset: usize,
    central_offset: usize,
    central_size: usize,
    entries: Vec<AuthenticZipEntryLayout>,
}

static AUTHENTIC_BUNDLE: OnceLock<Mutex<AuthenticBundleFixture>> = OnceLock::new();

fn generous_limits() -> ResearchBundleLimits {
    ResearchBundleLimits {
        max_roots: 16,
        max_entries: 4_096,
        max_edges: 65_536,
        max_code_hashes: 4_096,
        max_depth: 64,
        max_name_bytes: 4_096,
        max_manifest_bytes: 64 * MIB as u64,
        max_blob_bytes: GIB as u64,
        max_archive_bytes: TEST_TASK_BYTES as u64,
        max_payload_bytes: TEST_TASK_BYTES as u64,
        max_task_allocation_bytes: TEST_TASK_BYTES,
    }
}

fn build_authentic_bundle() -> AuthenticBundleFixture {
    let limits = generous_limits();
    let directory = tempfile::tempdir().expect("authentic ResearchBundle directory");
    let archive = directory.path().join("authentic.alfars-bundle");
    let mut source = real_opt_fixture();
    let completed = complete_real_research_bundle_roots(&mut source);
    let strat = source
        .lab
        .committed_strat(
            &completed.strat_fingerprint,
            usize::try_from(limits.max_blob_bytes).expect("blob cap fits usize"),
            limits.max_task_allocation_bytes,
        )
        .expect("reopen authentic committed Strat root");
    let roots_in_caller_order = vec![
        ResearchBundleRoot::from_account_backtest(&completed.account),
        ResearchBundleRoot::from_opt(&completed.recursive_opt),
        ResearchBundleRoot::from_strat(&strat),
    ];
    let manifest = source
        .lab
        .export_research_bundle(&roots_in_caller_order, &archive, &limits)
        .expect("export one authentic composed ResearchBundle fixture");
    AuthenticBundleFixture {
        _directory: directory,
        archive,
        manifest,
        roots_in_caller_order,
        strat,
        recursive_opt: completed.recursive_opt,
        account: completed.account,
        limits,
    }
}

fn authentic_bundle() -> MutexGuard<'static, AuthenticBundleFixture> {
    AUTHENTIC_BUNDLE
        .get_or_init(|| Mutex::new(build_authentic_bundle()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn persistence_config(root: &Path) -> ResearchLocalPersistenceConfig {
    ResearchLocalPersistenceConfig {
        root: root.to_path_buf(),
        limits: PersistenceLimits {
            max_key_bytes: 4_096,
            max_record_bytes: GIB as u64,
            max_records: 8_192,
            max_state_bytes: TEST_TASK_BYTES as u64,
            max_stale_tmp_entries: 64,
            max_task_allocation_bytes: TEST_TASK_BYTES,
        },
    }
}

fn durable_lab(root: &Path, storage_id: u64) -> AlfarsLab {
    fs::set_permissions(root, fs::Permissions::from_mode(0o700))
        .expect("make the durable research root private");
    let clock = Box::new(FrozenClock::new(Timestamp::from_micros(
        1_000_000_u64.saturating_add(storage_id),
    )));
    let audit = AuditEngine::new(
        clock.as_ref(),
        SignerHandle::new(),
        StorageHandle::new(storage_id),
    );
    AlfarsLab::from_research_store(clock, &persistence_config(root), TEST_SCHEMA.into(), audit)
        .expect("open isolated durable research Lab")
}

fn canonical_roots_for_test(roots: &[ResearchBundleRoot]) -> Vec<ResearchBundleRoot> {
    let mut roots = roots.to_vec();
    roots.sort_unstable();
    roots
}

fn record_digest<T: serde::Serialize>(value: &T) -> String {
    use sha2::{Digest as _, Sha256};

    let encoded = serde_json::to_vec(value).expect("serialize authentic root record");
    format!("{:x}", Sha256::digest(encoded))
}

fn record_sha256(bytes: &[u8]) -> String {
    use sha2::{Digest as _, Sha256};

    format!("{:x}", Sha256::digest(bytes))
}

fn test_le_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        bytes[offset..offset + 2]
            .try_into()
            .expect("test ZIP u16 field"),
    )
}

fn test_le_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("test ZIP u32 field"),
    )
}

fn test_put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn test_put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn authentic_zip_layout(bytes: &[u8]) -> AuthenticZipLayout {
    const CENTRAL_HEADER_BYTES: usize = 46;
    const EOCD_BYTES: usize = 22;
    const CENTRAL_SIGNATURE: u32 = 0x0201_4b50;
    const EOCD_SIGNATURE: u32 = 0x0605_4b50;

    let eocd_offset = bytes
        .len()
        .checked_sub(EOCD_BYTES)
        .expect("Golden-6 contains a classic EOCD");
    assert_eq!(test_le_u32(bytes, eocd_offset), EOCD_SIGNATURE);
    let central_offset =
        usize::try_from(test_le_u32(bytes, eocd_offset + 16)).expect("central offset fits usize");
    let central_size =
        usize::try_from(test_le_u32(bytes, eocd_offset + 12)).expect("central size fits usize");
    let count = usize::from(test_le_u16(bytes, eocd_offset + 10));
    let mut cursor = central_offset;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        assert_eq!(test_le_u32(bytes, cursor), CENTRAL_SIGNATURE);
        let name_len = usize::from(test_le_u16(bytes, cursor + 28));
        let local_offset =
            usize::try_from(test_le_u32(bytes, cursor + 42)).expect("local offset fits usize");
        assert_eq!(usize::from(test_le_u16(bytes, local_offset + 26)), name_len);
        entries.push(AuthenticZipEntryLayout {
            local_offset,
            central_offset: cursor,
            name_len,
        });
        cursor = cursor
            .checked_add(CENTRAL_HEADER_BYTES)
            .and_then(|value| value.checked_add(name_len))
            .expect("Golden-6 central cursor remains bounded");
    }
    assert_eq!(cursor, central_offset + central_size);
    assert_eq!(cursor, eocd_offset);
    AuthenticZipLayout {
        eocd_offset,
        central_offset,
        central_size,
        entries,
    }
}

fn mutate_entry_name(
    bytes: &mut [u8],
    entry: &AuthenticZipEntryLayout,
    mutate: impl Fn(&mut [u8]),
) {
    const LOCAL_HEADER_BYTES: usize = 30;
    const CENTRAL_HEADER_BYTES: usize = 46;

    let local_start = entry.local_offset + LOCAL_HEADER_BYTES;
    let central_start = entry.central_offset + CENTRAL_HEADER_BYTES;
    let mut name = bytes[local_start..local_start + entry.name_len].to_vec();
    mutate(&mut name);
    assert_eq!(name.len(), entry.name_len);
    bytes[local_start..local_start + entry.name_len].copy_from_slice(&name);
    bytes[central_start..central_start + entry.name_len].copy_from_slice(&name);
}

fn reject_authentic_raw_mutation(
    lab: &AlfarsLab,
    hostile_path: &Path,
    authentic_bytes: &[u8],
    layout: &AuthenticZipLayout,
    limits: &ResearchBundleLimits,
    case: &str,
    mutate: impl FnOnce(&mut Vec<u8>, &AuthenticZipLayout),
) {
    let mut bytes = authentic_bytes.to_vec();
    mutate(&mut bytes, layout);
    fs::write(hostile_path, bytes)
        .unwrap_or_else(|error| panic!("write Golden-6 hostile case {case:?}: {error}"));
    let error = match lab.import_research_bundle(hostile_path, limits) {
        Ok(_) => panic!("Golden-6 hostile case {case:?} must reject"),
        Err(error) => error,
    };
    assert!(
        matches!(
            error,
            LabError::ResearchBundle(
                ResearchBundleError::Integrity { .. } | ResearchBundleError::ResourceLimit { .. }
            )
        ),
        "Golden-6 hostile case {case:?} returned {error:?}"
    );
}

fn assert_resource_limit(error: LabError) {
    assert!(
        matches!(
            error,
            LabError::ResourceLimit { .. }
                | LabError::ResearchBundle(ResearchBundleError::ResourceLimit { .. })
        ),
        "expected typed resource limit, got {error:?}"
    );
}

fn read_authentic_archive(
    source: &Path,
    limits: &ResearchBundleLimits,
) -> (ValidatedResearchBundleArchive, ResearchBundleManifest) {
    let mut ledger = AllocationLedger::new(limits.max_task_allocation_bytes);
    read_validate_bundle(source, limits, &mut ledger, |manifest_bytes, ledger| {
        let mut probe = FixedNodeProbe::disabled();
        let manifest = decode_manifest(manifest_bytes, limits, ledger, &mut probe)?;
        validate_manifest_bytes(&manifest, manifest_bytes, limits, ledger)?;
        let roster = manifest_blob_digest_roster(&manifest, ledger)?;
        Ok((manifest, roster))
    })
    .expect("read authentic ResearchBundle archive")
}

fn archive_owner_bytes<'a>(
    archive: &'a ValidatedResearchBundleArchive,
    manifest: &ResearchBundleManifest,
    key: &str,
    maximum_bytes: usize,
) -> Result<Cow<'a, [u8]>, LabError> {
    let descriptor = manifest
        .owners
        .iter()
        .find(|owner| owner.key == key)
        .ok_or_else(|| {
            LabError::ResearchBundle(ResearchBundleError::MissingOwner { id: key.into() })
        })?;
    let (_, bytes) = archive
        .blobs
        .iter()
        .find(|(digest, _)| digest == &descriptor.sha256)
        .ok_or_else(|| {
            LabError::ResearchBundle(ResearchBundleError::MissingOwner { id: key.into() })
        })?;
    if bytes.len() > maximum_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "authentic archive owner {key:?} requires {} bytes above the {maximum_bytes}-byte cap",
                bytes.len()
            ),
        });
    }
    Ok(Cow::Borrowed(bytes))
}

fn archive_members(
    manifest_bytes: Vec<u8>,
    archive: ValidatedResearchBundleArchive,
) -> Vec<ResearchBundleArchiveMember> {
    let mut members = Vec::with_capacity(archive.blobs.len() + 1);
    members.push(ResearchBundleArchiveMember {
        name: "manifest.json".into(),
        bytes: manifest_bytes,
    });
    members.extend(
        archive
            .blobs
            .into_iter()
            .map(|(digest, bytes)| ResearchBundleArchiveMember {
                name: format!("blobs/sha256/{digest}"),
                bytes,
            }),
    );
    members
}

fn write_archive_with_manifest(
    destination: &Path,
    source: &Path,
    limits: &ResearchBundleLimits,
    mut manifest: ResearchBundleManifest,
) -> ResearchBundleManifest {
    let (archive, _) = read_authentic_archive(source, limits);
    manifest.bundle_id.clear();
    let mut ledger = AllocationLedger::new(limits.max_task_allocation_bytes);
    let (manifest_bytes, manifest_digest) =
        seal_manifest(&mut manifest, limits, &mut ledger).expect("seal hostile authentic manifest");
    ledger.release(manifest_digest.capacity());
    let members = archive_members(manifest_bytes, archive);
    write_bundle_atomic(destination, &members, limits, &mut ledger)
        .expect("write hostile authentic ResearchBundle archive");
    manifest
}

fn write_archive_with_raw_manifest(
    destination: &Path,
    source: &Path,
    limits: &ResearchBundleLimits,
    mutate: impl FnOnce(Vec<u8>) -> Vec<u8>,
) {
    let (archive, _) = read_authentic_archive(source, limits);
    let manifest_bytes = mutate(archive.manifest_bytes.clone());
    let members = archive_members(manifest_bytes, archive);
    let mut ledger = AllocationLedger::new(limits.max_task_allocation_bytes);
    write_bundle_atomic(destination, &members, limits, &mut ledger)
        .expect("write serialized hostile authentic ResearchBundle archive");
}

fn write_archive_with_unchecked_manifest(
    destination: &Path,
    source: &Path,
    limits: &ResearchBundleLimits,
    mut manifest: ResearchBundleManifest,
) {
    let (archive, _) = read_authentic_archive(source, limits);
    manifest.canonicalize();
    manifest.bundle_id.clear();
    let mut ledger = AllocationLedger::new(limits.max_task_allocation_bytes);
    manifest.bundle_id = bundle_identity_id(&manifest, limits, &mut ledger)
        .expect("derive hostile canonical manifest identity");
    let manifest_bytes = alfars_core::resource::canonical_json_to_vec(
        &manifest,
        &mut ledger,
        "hostile_bundle_manifest_json_bytes",
    )
    .expect("encode hostile canonical manifest without shape admission");
    let members = archive_members(manifest_bytes, archive);
    write_bundle_atomic(destination, &members, limits, &mut ledger)
        .expect("write unchecked hostile authentic ResearchBundle archive");
}

fn recompute_manifest_blob_totals(manifest: &mut ResearchBundleManifest) {
    let mut seen = BTreeSet::new();
    manifest.blob_count = 0;
    manifest.payload_bytes = 0;
    for owner in &manifest.owners {
        if seen.insert(owner.sha256.clone()) {
            manifest.blob_count += 1;
            manifest.payload_bytes = manifest
                .payload_bytes
                .checked_add(owner.size)
                .expect("authentic hostile payload total remains bounded");
        }
    }
}

fn replace_manifest_once(bytes: Vec<u8>, needle: &str, replacement: &str) -> Vec<u8> {
    let text = String::from_utf8(bytes).expect("canonical manifest is UTF-8");
    let offset = text
        .find(needle)
        .unwrap_or_else(|| panic!("authentic manifest lacks {needle:?}"));
    let mut output = String::with_capacity(text.len() - needle.len() + replacement.len());
    output.push_str(&text[..offset]);
    output.push_str(replacement);
    output.push_str(&text[offset + needle.len()..]);
    output.into_bytes()
}

fn replace_serialized_root_kind(bytes: Vec<u8>, needle: &str, replacement: &str) -> Vec<u8> {
    let text = String::from_utf8(bytes).expect("canonical manifest is UTF-8");
    let roots_offset = text
        .find("\"roots\":[")
        .expect("authentic manifest declares roots");
    let relative = text[roots_offset..]
        .find(needle)
        .unwrap_or_else(|| panic!("authentic root roster lacks {needle:?}"));
    let offset = roots_offset + relative;
    let mut output = String::with_capacity(text.len() - needle.len() + replacement.len());
    output.push_str(&text[..offset]);
    output.push_str(replacement);
    output.push_str(&text[offset + needle.len()..]);
    output.into_bytes()
}

fn assert_rejected_without_mutation(
    archive: &Path,
    authentic_archive: &Path,
    limits: &ResearchBundleLimits,
    owner_count: usize,
    storage_id: u64,
) {
    let directory = tempfile::tempdir().expect("hostile import destination");
    let lab = durable_lab(directory.path(), storage_id);
    lab.import_research_bundle(archive, limits)
        .expect_err("hostile authentic archive must reject");
    let receipt = lab
        .import_research_bundle(authentic_archive, limits)
        .expect("authentic import after rejection");
    assert_eq!(receipt.inserted_owners as usize, owner_count);
    assert_eq!(receipt.reused_owners, 0);
}

fn reject_unchecked_manifest_mutation(
    lab: &AlfarsLab,
    hostile_directory: &Path,
    authentic_archive: &Path,
    base: &ResearchBundleManifest,
    limits: &ResearchBundleLimits,
    case: &str,
    mutate: impl FnOnce(&mut ResearchBundleManifest),
) {
    let mut manifest = base.clone();
    mutate(&mut manifest);
    let archive = hostile_directory.join(format!("{case}.alfars-bundle"));
    write_archive_with_unchecked_manifest(&archive, authentic_archive, limits, manifest);
    let error = lab
        .import_research_bundle(&archive, limits)
        .expect_err("unchecked hostile manifest must reject");
    assert!(
        matches!(
            error,
            LabError::ResearchBundle(
                ResearchBundleError::Integrity { .. }
                    | ResearchBundleError::MissingOwner { .. }
                    | ResearchBundleError::UnsupportedFormat { .. }
                    | ResearchBundleError::InvalidRequest { .. }
            )
        ),
        "Golden-6 manifest case {case:?} returned {error:?}"
    );
}

fn manifest_string_maximum(manifest: &ResearchBundleManifest) -> usize {
    let mut maximum = "blobs/sha256/".len() + 64;
    let mut admit = |value: &str| maximum = maximum.max(value.len());
    admit(&manifest.format);
    admit(&manifest.media_type);
    admit(&manifest.bundle_id);
    for root in &manifest.roots {
        match root {
            ResearchBundleRoot::StratRun { fingerprint } => admit(fingerprint),
            ResearchBundleRoot::OptRun { id } => admit(id.as_str()),
            ResearchBundleRoot::AccountBacktest { id } => admit(id.as_str()),
        }
    }
    for owner in &manifest.owners {
        admit(&owner.id);
        admit(&owner.key);
        admit(owner.codec.as_str());
        admit(&owner.sha256);
    }
    for edge in &manifest.edges {
        admit(&edge.from_key);
        match &edge.target {
            ResearchBundleEdgeTarget::Checkpoint { key } => admit(key),
            ResearchBundleEdgeTarget::External {
                id,
                codec,
                fingerprint,
            } => {
                admit(id);
                admit(codec);
                admit(fingerprint);
            }
        }
    }
    for code_hash in &manifest.code_hashes {
        admit(&code_hash.owner_key);
        admit(&code_hash.value);
    }
    maximum
}

fn root_permutations(roots: &[ResearchBundleRoot]) -> Vec<Vec<ResearchBundleRoot>> {
    assert_eq!(roots.len(), 3, "Golden-6 fixes exactly three roots");
    [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ]
    .into_iter()
    .map(|order| {
        order
            .into_iter()
            .map(|index| roots[index].clone())
            .collect()
    })
    .collect()
}

fn import_into_new_root(
    archive: &Path,
    limits: &ResearchBundleLimits,
    storage_id: u64,
) -> (
    tempfile::TempDir,
    AlfarsLab,
    Result<ResearchBundleImportReceipt, LabError>,
) {
    let directory = tempfile::tempdir().expect("durable ResearchBundle destination");
    let lab = durable_lab(directory.path(), storage_id);
    let receipt = lab.import_research_bundle(archive, limits);
    (directory, lab, receipt)
}

#[test]
fn lab_research_bundle_v1_owner_closure_exact() {
    let fixture = authentic_bundle();
    let expected_roots = canonical_roots_for_test(&fixture.roots_in_caller_order);
    assert_eq!(fixture.manifest.roots, expected_roots);

    let owner_keys = fixture
        .manifest
        .owners
        .iter()
        .map(|owner| owner.key.as_str())
        .collect::<BTreeSet<_>>();
    assert_eq!(owner_keys.len(), fixture.manifest.owners.len());
    assert_eq!(
        fixture
            .manifest
            .owners
            .iter()
            .filter(|owner| owner.kind == ResearchBundleOwnerKind::OptRun)
            .count(),
        2,
        "the recursive Opt root and the T3/base Opt dependency are exact and deduplicated"
    );
    assert!(
        fixture
            .manifest
            .owners
            .iter()
            .all(|owner| !owner.key.starts_with("lab.factor.")
                && !owner.key.starts_with("lab.portfolio.")),
        "FactorWarehouse and T4 payloads are semantic leaves, not bundle owners"
    );
    for edge in &fixture.manifest.edges {
        assert!(owner_keys.contains(edge.from_key.as_str()));
        if let ResearchBundleEdgeTarget::Checkpoint { key } = &edge.target {
            assert!(
                owner_keys.contains(key.as_str()),
                "checkpoint edge target {key:?} must be in the exact closure"
            );
        }
    }

    let (archive, decoded) = read_authentic_archive(&fixture.archive, &fixture.limits);
    assert_eq!(decoded, fixture.manifest);
    assert_eq!(archive.blobs.len() as u64, fixture.manifest.blob_count);
    for owner in &fixture.manifest.owners {
        let (_, bytes) = archive
            .blobs
            .iter()
            .find(|(digest, _)| digest == &owner.sha256)
            .expect("every exact owner digest is an archive member");
        assert_eq!(u64::try_from(bytes.len()).unwrap(), owner.size);
        assert_eq!(record_sha256(bytes), owner.sha256);
    }
}

#[test]
fn research_bundle_v1_export_exact_closure_bounded() {
    let fixture = authentic_bundle();
    let export_directory = tempfile::tempdir().expect("bounded re-export directory");
    let destination = export_directory.path().join("exact-closure.alfars-bundle");
    let source = real_opt_fixture();
    let manifest = source
        .lab
        .export_research_bundle(
            &fixture.roots_in_caller_order,
            &destination,
            &fixture.limits,
        )
        .expect("bounded exact-closure re-export");
    assert_eq!(manifest, fixture.manifest);
    assert_eq!(
        fs::read(destination).expect("read bounded re-export"),
        fs::read(&fixture.archive).expect("read cached authentic archive")
    );

    let mut missing_cap = fixture.limits.clone();
    missing_cap.max_entries = fixture.manifest.owners.len() - 1;
    let rejected = export_directory
        .path()
        .join("owner-cap-minus-one.alfars-bundle");
    let error = source
        .lab
        .export_research_bundle(&fixture.roots_in_caller_order, &rejected, &missing_cap)
        .expect_err("owner cap minus one must reject exact closure discovery");
    assert_resource_limit(error);
    assert!(!rejected.exists());
}

#[test]
fn research_bundle_v1_import_atomic_idempotent() {
    let fixture = authentic_bundle();
    let (_directory, lab, first) = import_into_new_root(&fixture.archive, &fixture.limits, 91_001);
    let first = first.expect("first authentic import");
    assert_eq!(first.bundle_id, fixture.manifest.bundle_id);
    assert_eq!(first.roots, fixture.manifest.roots);
    assert_eq!(
        first.inserted_owners as usize,
        fixture.manifest.owners.len()
    );
    assert_eq!(first.reused_owners, 0);
    assert_eq!(first.verified_blobs, fixture.manifest.blob_count);
    assert_eq!(first.payload_bytes, fixture.manifest.payload_bytes);

    let second = lab
        .import_research_bundle(&fixture.archive, &fixture.limits)
        .expect("idempotent authentic replay");
    assert_eq!(second.bundle_id, first.bundle_id);
    assert_eq!(second.manifest_sha256, first.manifest_sha256);
    assert_eq!(second.roots, first.roots);
    assert_eq!(second.inserted_owners, 0);
    assert_eq!(second.reused_owners as usize, fixture.manifest.owners.len());
}

#[test]
fn lab_research_bundle_v1_import_uses_no_current_state() {
    let fixture = authentic_bundle();
    let directory = tempfile::tempdir().expect("state-free import root");
    let lab = durable_lab(directory.path(), 91_002);
    assert!(lab.data_env.is_none());
    assert!(lab.factor_warehouse.is_none());
    assert!(lab.cutoff.is_none());
    assert!(lab.universe.is_none());

    let receipt = lab
        .import_research_bundle(&fixture.archive, &fixture.limits)
        .expect("state-free authentic import");
    let imported = lab
        .research_bundle_manifest(
            &receipt.bundle_id,
            usize::try_from(fixture.limits.max_blob_bytes).unwrap(),
            fixture.limits.max_task_allocation_bytes,
        )
        .expect("load durable marker without current state");
    assert_eq!(imported, fixture.manifest);
    for root in &imported.roots {
        lab.reopen_research_bundle_root(
            &imported,
            root,
            usize::try_from(fixture.limits.max_blob_bytes).unwrap(),
            fixture.limits.max_task_allocation_bytes,
        )
        .expect("reopen imported root without current state");
    }
}

#[test]
fn lab_research_bundle_v1_account_backtest_reopen_caller_caps() {
    let fixture = authentic_bundle();
    let directory = tempfile::tempdir().expect("durable caller-cap bundle destination");
    let lab = durable_lab(directory.path(), 91_009);
    lab.import_research_bundle(&fixture.archive, &fixture.limits)
        .expect("import authentic bundle before public reopen cap probe");
    let root = fixture
        .manifest
        .roots
        .iter()
        .find(|root| {
            matches!(
                root,
                ResearchBundleRoot::AccountBacktest { id } if id == fixture.account.id()
            )
        })
        .expect("authentic manifest declares its T3 root");

    let assert_account = |record: ResearchBundleRootRecord| match record {
        ResearchBundleRootRecord::AccountBacktest(record) => assert_eq!(record, fixture.account),
        other => panic!("public bundle reopen returned the wrong root variant: {other:?}"),
    };
    let upper_artifact = usize::try_from(fixture.limits.max_blob_bytes).unwrap();
    let upper_task = fixture.limits.max_task_allocation_bytes;
    assert_account(
        lab.reopen_research_bundle_root(&fixture.manifest, root, upper_artifact, upper_task)
            .expect("authentic durable marker, closure and T3 recomputation admit upper caps"),
    );

    let mut artifact_lower = 1_usize;
    let mut artifact_upper = upper_artifact;
    let mut artifact_iterations = 0_usize;
    while artifact_lower < artifact_upper {
        artifact_iterations += 1;
        assert!(
            artifact_iterations <= usize::BITS as usize,
            "public bundle artifact-cap search must remain logarithmically bounded"
        );
        let middle = artifact_lower + (artifact_upper - artifact_lower) / 2;
        match lab.reopen_research_bundle_root(&fixture.manifest, root, middle, upper_task) {
            Ok(record) => {
                assert_account(record);
                artifact_upper = middle;
            }
            Err(
                LabError::ResourceLimit { .. }
                | LabError::ResearchBundle(ResearchBundleError::ResourceLimit { .. }),
            ) => artifact_lower = middle + 1,
            Err(error) => {
                panic!("public bundle artifact-cap search returned a non-resource error: {error:?}")
            }
        }
    }
    let exact_artifact = artifact_lower;
    assert!(
        exact_artifact > 1,
        "authentic bundle reopen has a nontrivial artifact cap"
    );

    let mut task_lower = 1_usize;
    let mut task_upper = upper_task;
    let mut task_iterations = 0_usize;
    while task_lower < task_upper {
        task_iterations += 1;
        assert!(
            task_iterations <= usize::BITS as usize,
            "public bundle task-cap search must remain logarithmically bounded"
        );
        let middle = task_lower + (task_upper - task_lower) / 2;
        match lab.reopen_research_bundle_root(&fixture.manifest, root, exact_artifact, middle) {
            Ok(record) => {
                assert_account(record);
                task_upper = middle;
            }
            Err(
                LabError::ResourceLimit { .. }
                | LabError::ResearchBundle(ResearchBundleError::ResourceLimit { .. }),
            ) => task_lower = middle + 1,
            Err(error) => {
                panic!("public bundle task-cap search returned a non-resource error: {error:?}")
            }
        }
    }
    let exact_task = task_lower;
    assert!(
        exact_task > 1,
        "authentic bundle reopen has a nontrivial task cap"
    );
    assert_account(
        lab.reopen_research_bundle_root(&fixture.manifest, root, exact_artifact, exact_task)
            .expect("exact public bundle artifact/task caps admit marker, closure and T3"),
    );
    assert_resource_limit(
        lab.reopen_research_bundle_root(&fixture.manifest, root, exact_artifact - 1, upper_task)
            .expect_err("public bundle artifact cap minus one"),
    );
    assert_resource_limit(
        lab.reopen_research_bundle_root(&fixture.manifest, root, exact_artifact, exact_task - 1)
            .expect_err("public bundle task cap minus one"),
    );
}

#[test]
fn lab_research_bundle_v1_missing_extra_foreign_edge_rejected() {
    let fixture = authentic_bundle();
    assert!(!fixture.manifest.edges.is_empty());
    let hostile_directory = tempfile::tempdir().expect("hostile edge archives");
    let golden_archive = Path::new(GOLDEN_ARCHIVE);

    let mut missing_manifest = fixture.manifest.clone();
    missing_manifest
        .edges
        .pop()
        .expect("authentic closure has an edge to remove");
    let missing = hostile_directory.path().join("missing-edge.alfars-bundle");
    write_archive_with_manifest(&missing, golden_archive, &fixture.limits, missing_manifest);
    assert_rejected_without_mutation(
        &missing,
        golden_archive,
        &fixture.limits,
        fixture.manifest.owners.len(),
        91_010,
    );

    let mut extra_manifest = fixture.manifest.clone();
    let mut extra = extra_manifest
        .edges
        .last()
        .expect("authentic closure has an edge to extend")
        .clone();
    extra.ordinal = extra
        .ordinal
        .checked_add(1)
        .expect("authentic edge ordinal has room");
    extra_manifest.edges.push(extra);
    let extra_path = hostile_directory.path().join("extra-edge.alfars-bundle");
    write_archive_with_manifest(&extra_path, golden_archive, &fixture.limits, extra_manifest);
    assert_rejected_without_mutation(
        &extra_path,
        golden_archive,
        &fixture.limits,
        fixture.manifest.owners.len(),
        91_011,
    );

    let mut foreign_manifest = fixture.manifest.clone();
    let edge = foreign_manifest
        .edges
        .iter_mut()
        .find(|edge| matches!(edge.target, ResearchBundleEdgeTarget::External { .. }))
        .expect("authentic closure has a semantic external edge");
    if let ResearchBundleEdgeTarget::External {
        id, fingerprint, ..
    } = &mut edge.target
    {
        let foreign = if fingerprint.bytes().all(|byte| byte == b'0') {
            "1".repeat(64)
        } else {
            "0".repeat(64)
        };
        *id = foreign.clone();
        *fingerprint = foreign;
    }
    let foreign = hostile_directory.path().join("foreign-edge.alfars-bundle");
    write_archive_with_manifest(&foreign, golden_archive, &fixture.limits, foreign_manifest);
    assert_rejected_without_mutation(
        &foreign,
        golden_archive,
        &fixture.limits,
        fixture.manifest.owners.len(),
        91_012,
    );

    let matrix_destination = tempfile::tempdir().expect("closure matrix destination");
    let matrix_lab = durable_lab(matrix_destination.path(), 91_013);
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "duplicate-owner",
        |manifest| {
            manifest
                .owners
                .push(manifest.owners.first().expect("authentic owner").clone());
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "duplicate-edge",
        |manifest| {
            manifest
                .edges
                .push(manifest.edges.first().expect("authentic edge").clone());
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "duplicate-code-hash",
        |manifest| {
            manifest.code_hashes.push(
                manifest
                    .code_hashes
                    .first()
                    .expect("authentic code hash")
                    .clone(),
            );
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "duplicate-root",
        |manifest| {
            manifest
                .roots
                .push(manifest.roots.first().expect("authentic root").clone());
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "cyclic-checkpoint-edge",
        |manifest| {
            let edge = manifest
                .edges
                .iter_mut()
                .find(|edge| matches!(edge.target, ResearchBundleEdgeTarget::Checkpoint { .. }))
                .expect("authentic checkpoint edge");
            edge.target = ResearchBundleEdgeTarget::Checkpoint {
                key: edge.from_key.clone(),
            };
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "wrong-owner-kind",
        |manifest| {
            let owner = manifest
                .owners
                .iter_mut()
                .find(|owner| owner.kind == ResearchBundleOwnerKind::StratInput)
                .expect("authentic Strat input owner");
            owner.kind = ResearchBundleOwnerKind::StratComparison;
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "wrong-owner-id",
        |manifest| {
            manifest.owners[0].id.push_str("-hostile");
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "wrong-owner-key",
        |manifest| {
            manifest.owners[0].key.push_str("-hostile");
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "wrong-owner-codec",
        |manifest| {
            manifest.owners[0].codec = ResearchBundleOwnerCodec::AccountRulesV1;
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "wrong-owner-version",
        |manifest| {
            manifest.owners[0].version = manifest.owners[0]
                .version
                .checked_add(1)
                .expect("authentic owner version has room");
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "wrong-owner-sha256",
        |manifest| {
            let replacement = if manifest.owners[0].sha256.starts_with('0') {
                "1"
            } else {
                "0"
            };
            manifest.owners[0].sha256.replace_range(..1, replacement);
            recompute_manifest_blob_totals(manifest);
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "wrong-edge-ordinal",
        |manifest| {
            manifest.edges[0].ordinal = manifest.edges[0]
                .ordinal
                .checked_add(1)
                .expect("authentic edge ordinal has room");
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "wrong-code-hash-value",
        |manifest| {
            manifest.code_hashes[0].value.push_str("-hostile");
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "wrong-code-hash-ordinal",
        |manifest| {
            manifest.code_hashes[0].ordinal = manifest.code_hashes[0]
                .ordinal
                .checked_add(1)
                .expect("authentic code-hash ordinal has room");
        },
    );
    reject_unchecked_manifest_mutation(
        &matrix_lab,
        hostile_directory.path(),
        golden_archive,
        &fixture.manifest,
        &fixture.limits,
        "foreign-code-hash-owner",
        |manifest| {
            manifest.code_hashes[0].owner_key.push_str("-hostile");
        },
    );
    let receipt = matrix_lab
        .import_research_bundle(golden_archive, &fixture.limits)
        .expect("Golden-6 import after the complete hostile closure matrix");
    assert_eq!(
        receipt.inserted_owners as usize,
        fixture.manifest.owners.len(),
        "no hostile closure case may insert an owner"
    );
    assert_eq!(receipt.reused_owners, 0);
}

#[test]
fn research_bundle_v1_unsupported_factor_t4_root_reject() {
    let fixture = authentic_bundle();
    let hostile_directory = tempfile::tempdir().expect("unsupported root archives");
    let cases = [
        (
            "factor-root.alfars-bundle",
            "\"kind\":\"strat_run\"",
            "\"kind\":\"factor\"",
        ),
        (
            "t4-root.alfars-bundle",
            "\"kind\":\"account_backtest\"",
            "\"kind\":\"portfolio_run\"",
        ),
    ];
    for (ordinal, (name, needle, replacement)) in cases.into_iter().enumerate() {
        let path = hostile_directory.path().join(name);
        write_archive_with_raw_manifest(&path, &fixture.archive, &fixture.limits, |bytes| {
            replace_serialized_root_kind(bytes, needle, replacement)
        });
        assert_rejected_without_mutation(
            &path,
            &fixture.archive,
            &fixture.limits,
            fixture.manifest.owners.len(),
            91_020 + ordinal as u64,
        );
    }
}

#[test]
fn research_bundle_v1_corruption_path_platform_rejected() {
    use std::os::unix::fs::symlink;

    let fixture = authentic_bundle();
    let hostile_directory = tempfile::tempdir().expect("transport hostile archives");
    let authentic_bytes = fs::read(&fixture.archive).expect("read authentic archive bytes");

    let corruption = hostile_directory.path().join("corrupt.alfars-bundle");
    let mut corrupt_bytes = authentic_bytes.clone();
    let middle = corrupt_bytes.len() / 2;
    corrupt_bytes[middle] ^= 0x01;
    fs::write(&corruption, corrupt_bytes).expect("write corrupted authentic archive");
    assert_rejected_without_mutation(
        &corruption,
        &fixture.archive,
        &fixture.limits,
        fixture.manifest.owners.len(),
        91_030,
    );

    let truncated = hostile_directory.path().join("truncated.alfars-bundle");
    fs::write(&truncated, &authentic_bytes[..authentic_bytes.len() - 1])
        .expect("write truncated authentic archive");
    assert_rejected_without_mutation(
        &truncated,
        &fixture.archive,
        &fixture.limits,
        fixture.manifest.owners.len(),
        91_031,
    );

    let trailing = hostile_directory.path().join("trailing.alfars-bundle");
    let mut trailing_bytes = authentic_bytes;
    trailing_bytes.push(0);
    fs::write(&trailing, trailing_bytes).expect("write authentic archive with trailer");
    assert_rejected_without_mutation(
        &trailing,
        &fixture.archive,
        &fixture.limits,
        fixture.manifest.owners.len(),
        91_032,
    );

    let symlink_path = hostile_directory.path().join("symlink.alfars-bundle");
    symlink(&fixture.archive, &symlink_path).expect("create hostile archive symlink");
    assert_rejected_without_mutation(
        &symlink_path,
        &fixture.archive,
        &fixture.limits,
        fixture.manifest.owners.len(),
        91_033,
    );

    let hardlink_path = hostile_directory.path().join("hardlink.alfars-bundle");
    fs::hard_link(&fixture.archive, &hardlink_path).expect("create hostile archive hard link");
    let hardlink_destination = tempfile::tempdir().expect("hardlink rejection destination");
    let hardlink_lab = durable_lab(hardlink_destination.path(), 91_034);
    hardlink_lab
        .import_research_bundle(&hardlink_path, &fixture.limits)
        .expect_err("multi-link archive must reject");
    fs::remove_file(&hardlink_path).expect("remove extra archive link");
    let hardlink_receipt = hardlink_lab
        .import_research_bundle(&fixture.archive, &fixture.limits)
        .expect("hardlink rejection must not mutate destination");
    assert_eq!(
        hardlink_receipt.inserted_owners as usize,
        fixture.manifest.owners.len()
    );

    let platform = hostile_directory
        .path()
        .join("foreign-platform.alfars-bundle");
    let current_width = fixture.manifest.producer.pointer_width_bits;
    let foreign_width = if current_width == 64 { 32 } else { 64 };
    write_archive_with_raw_manifest(&platform, &fixture.archive, &fixture.limits, |bytes| {
        replace_manifest_once(
            bytes,
            &format!("\"pointer_width_bits\":{current_width}"),
            &format!("\"pointer_width_bits\":{foreign_width}"),
        )
    });
    let directory = tempfile::tempdir().expect("platform rejection destination");
    let lab = durable_lab(directory.path(), 91_035);
    let error = lab
        .import_research_bundle(&platform, &fixture.limits)
        .expect_err("foreign producer tuple must reject");
    assert!(matches!(
        error,
        LabError::ResearchBundle(ResearchBundleError::PlatformIncompatible { .. })
    ));
    let receipt = lab
        .import_research_bundle(&fixture.archive, &fixture.limits)
        .expect("platform rejection must not mutate destination");
    assert_eq!(
        receipt.inserted_owners as usize,
        fixture.manifest.owners.len()
    );

    let golden_archive = Path::new(GOLDEN_ARCHIVE);
    let golden_bytes = fs::read(golden_archive).expect("read immutable Golden-6 archive");
    let layout = authentic_zip_layout(&golden_bytes);
    assert!(
        layout.entries.len() >= 3,
        "Golden-6 must contain manifest plus at least two blobs"
    );
    let raw_destination = tempfile::tempdir().expect("raw hostile matrix destination");
    let raw_lab = durable_lab(raw_destination.path(), 91_036);
    let raw_path = hostile_directory.path().join("raw-matrix.alfars-bundle");
    let first = &layout.entries[0];

    let local_scalars = [
        ("local-signature", first.local_offset),
        ("local-flags", first.local_offset + 6),
        ("local-method", first.local_offset + 8),
        ("local-dos-time", first.local_offset + 10),
        ("local-dos-date", first.local_offset + 12),
        ("local-crc32", first.local_offset + 14),
        ("local-compressed-size", first.local_offset + 18),
        ("local-uncompressed-size", first.local_offset + 22),
        ("local-name-length", first.local_offset + 26),
        ("local-extra-length", first.local_offset + 28),
    ];
    for (case, offset) in local_scalars {
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, _| bytes[offset] ^= 1,
        );
    }
    for (case, offset) in [
        ("local-version-low-byte", first.local_offset + 4),
        ("local-version-high-byte", first.local_offset + 5),
    ] {
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, _| bytes[offset] ^= 1,
        );
    }

    let central_scalars = [
        ("central-signature", first.central_offset),
        ("central-flags", first.central_offset + 8),
        ("central-method", first.central_offset + 10),
        ("central-dos-time", first.central_offset + 12),
        ("central-dos-date", first.central_offset + 14),
        ("central-crc32", first.central_offset + 16),
        ("central-compressed-size", first.central_offset + 20),
        ("central-uncompressed-size", first.central_offset + 24),
        ("central-name-length", first.central_offset + 28),
        ("central-extra-length", first.central_offset + 30),
        ("central-comment-length", first.central_offset + 32),
        ("central-disk-start", first.central_offset + 34),
        ("central-internal-attributes", first.central_offset + 36),
        ("central-external-attributes", first.central_offset + 38),
        ("central-local-offset", first.central_offset + 42),
    ];
    for (case, offset) in central_scalars {
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, _| bytes[offset] ^= 1,
        );
    }
    for (case, offset) in [
        ("central-made-by-low-byte", first.central_offset + 4),
        ("central-made-by-high-byte", first.central_offset + 5),
        ("central-version-low-byte", first.central_offset + 6),
        ("central-version-high-byte", first.central_offset + 7),
    ] {
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, _| bytes[offset] ^= 1,
        );
    }

    let eocd_scalars = [
        ("eocd-signature", layout.eocd_offset),
        ("eocd-disk", layout.eocd_offset + 4),
        ("eocd-central-disk", layout.eocd_offset + 6),
        ("eocd-entries-on-disk", layout.eocd_offset + 8),
        ("eocd-total-entries", layout.eocd_offset + 10),
        ("eocd-central-size", layout.eocd_offset + 12),
        ("eocd-central-offset", layout.eocd_offset + 16),
        ("eocd-comment-length", layout.eocd_offset + 20),
    ];
    for (case, offset) in eocd_scalars {
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, _| bytes[offset] ^= 1,
        );
    }

    for (case, flag) in [
        ("coherent-encryption-flag", 0x0001),
        ("coherent-unknown-flag", 0x0002),
        ("coherent-data-descriptor-flag", 0x0008),
        ("coherent-utf8-flag", 0x0800),
    ] {
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, layout| {
                let entry = &layout.entries[0];
                test_put_u16(bytes, entry.local_offset + 6, flag);
                test_put_u16(bytes, entry.central_offset + 8, flag);
            },
        );
    }
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherent-deflate-method",
        |bytes, layout| {
            let entry = &layout.entries[0];
            test_put_u16(bytes, entry.local_offset + 8, 8);
            test_put_u16(bytes, entry.central_offset + 10, 8);
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherent-version-20",
        |bytes, layout| {
            for entry in &layout.entries {
                test_put_u16(bytes, entry.local_offset + 4, 20);
                test_put_u16(bytes, entry.central_offset + 4, 0x0314);
                test_put_u16(bytes, entry.central_offset + 6, 20);
            }
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherent-wrong-crc32",
        |bytes, layout| {
            let entry = &layout.entries[0];
            let wrong = test_le_u32(bytes, entry.central_offset + 16) ^ 1;
            test_put_u32(bytes, entry.local_offset + 14, wrong);
            test_put_u32(bytes, entry.central_offset + 16, wrong);
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherent-wrong-sizes",
        |bytes, layout| {
            let entry = &layout.entries[0];
            let wrong = test_le_u32(bytes, entry.central_offset + 24)
                .checked_add(1)
                .expect("Golden-6 member size has room");
            for offset in [entry.local_offset + 18, entry.local_offset + 22] {
                test_put_u32(bytes, offset, wrong);
            }
            for offset in [entry.central_offset + 20, entry.central_offset + 24] {
                test_put_u32(bytes, offset, wrong);
            }
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherent-wrong-name-lengths",
        |bytes, layout| {
            let entry = &layout.entries[0];
            let wrong = u16::try_from(entry.name_len - 1).expect("manifest name length fits u16");
            test_put_u16(bytes, entry.local_offset + 26, wrong);
            test_put_u16(bytes, entry.central_offset + 28, wrong);
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherent-wrong-timestamps",
        |bytes, layout| {
            let entry = &layout.entries[0];
            test_put_u16(bytes, entry.local_offset + 10, 1);
            test_put_u16(bytes, entry.central_offset + 12, 1);
        },
    );

    for (case, delta) in [
        ("coherent-count-minus-one", -1_i32),
        ("coherent-count-plus-one", 1_i32),
    ] {
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, layout| {
                let count = i32::from(test_le_u16(bytes, layout.eocd_offset + 10));
                let wrong = u16::try_from(count + delta).expect("hostile count remains a u16");
                test_put_u16(bytes, layout.eocd_offset + 8, wrong);
                test_put_u16(bytes, layout.eocd_offset + 10, wrong);
            },
        );
    }
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherent-wrong-central-range",
        |bytes, layout| {
            test_put_u32(
                bytes,
                layout.eocd_offset + 12,
                u32::try_from(layout.central_size + 1).expect("central size plus one fits u32"),
            );
            test_put_u32(
                bytes,
                layout.eocd_offset + 16,
                u32::try_from(layout.central_offset - 1)
                    .expect("central offset minus one fits u32"),
            );
        },
    );

    for (case, mutate) in [
        ("zip64-central-size-sentinel", 12_usize),
        ("zip64-central-offset-sentinel", 16_usize),
    ] {
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, layout| test_put_u32(bytes, layout.eocd_offset + mutate, u32::MAX),
        );
    }
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "zip64-member-size-sentinels",
        |bytes, layout| {
            let entry = &layout.entries[0];
            for offset in [entry.local_offset + 18, entry.local_offset + 22] {
                test_put_u32(bytes, offset, u32::MAX);
            }
            for offset in [entry.central_offset + 20, entry.central_offset + 24] {
                test_put_u32(bytes, offset, u32::MAX);
            }
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "zip64-entry-count-sentinel",
        |bytes, layout| {
            test_put_u16(bytes, layout.eocd_offset + 8, u16::MAX);
            test_put_u16(bytes, layout.eocd_offset + 10, u16::MAX);
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "zip64-eocd-and-locator",
        |bytes, layout| {
            let mut records = vec![0_u8; 76];
            test_put_u32(&mut records, 0, 0x0606_4b50);
            test_put_u32(&mut records, 56, 0x0706_4b50);
            bytes.splice(layout.eocd_offset..layout.eocd_offset, records);
        },
    );

    for (case, offset) in [
        ("multi-disk-current-disk", 4_usize),
        ("multi-disk-central-disk", 6_usize),
    ] {
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, layout| test_put_u16(bytes, layout.eocd_offset + offset, 1),
        );
    }
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "multi-disk-central-entry-start",
        |bytes, layout| test_put_u16(bytes, layout.entries[0].central_offset + 34, 1),
    );

    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "duplicate-raw-member-name",
        |bytes, layout| {
            let source = &layout.entries[1];
            let source_name = bytes
                [source.local_offset + 30..source.local_offset + 30 + source.name_len]
                .to_vec();
            mutate_entry_name(bytes, &layout.entries[2], |name| {
                name.copy_from_slice(&source_name)
            });
        },
    );

    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "empty-member-name",
        |bytes, layout| {
            let entry = &layout.entries[0];
            test_put_u16(bytes, entry.local_offset + 26, 0);
            test_put_u16(bytes, entry.central_offset + 28, 0);
        },
    );
    let name_cases: [(&str, fn(&mut [u8])); 10] = [
        ("nul-member-name", |name| name[0] = 0),
        ("non-ascii-member-name", |name| name[0] = 0x80),
        ("absolute-member-name", |name| name[0] = b'/'),
        ("backslash-member-name", |name| name[0] = b'\\'),
        ("drive-colon-member-name", |name| {
            name[0] = b'C';
            name[1] = b':';
        }),
        ("manifest-alias", |name| name[0] = b'M'),
        ("repeated-slash-component", |name| name[6] = b'/'),
        ("dot-component", |name| {
            name[6..12].copy_from_slice(b"./a256")
        }),
        ("parent-component", |name| {
            name[6..12].copy_from_slice(b"../256")
        }),
        ("terminal-slash", |name| {
            let last = name.len() - 1;
            name[last] = b'/';
        }),
    ];
    for (case, mutate_name) in name_cases {
        let entry_index = usize::from(matches!(
            case,
            "repeated-slash-component" | "dot-component" | "parent-component" | "terminal-slash"
        ));
        reject_authentic_raw_mutation(
            &raw_lab,
            &raw_path,
            &golden_bytes,
            &layout,
            &fixture.limits,
            case,
            |bytes, layout| mutate_entry_name(bytes, &layout.entries[entry_index], mutate_name),
        );
    }
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "case-colliding-member-name",
        |bytes, layout| {
            let source = &layout.entries[1];
            let mut source_name = bytes
                [source.local_offset + 30..source.local_offset + 30 + source.name_len]
                .to_vec();
            let digest_byte = source_name["blobs/sha256/".len()..]
                .iter_mut()
                .find(|byte| (b'a'..=b'f').contains(byte))
                .expect("Golden-6 first blob digest contains a lowercase hex letter");
            *digest_byte = digest_byte.to_ascii_uppercase();
            mutate_entry_name(bytes, &layout.entries[2], |name| {
                name.copy_from_slice(&source_name)
            });
        },
    );

    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherently-adjusted-prefix",
        |bytes, layout| {
            bytes.insert(0, 0);
            for entry in &layout.entries {
                test_put_u32(
                    bytes,
                    entry.central_offset + 1 + 42,
                    u32::try_from(entry.local_offset + 1).expect("prefixed local offset fits u32"),
                );
            }
            test_put_u32(
                bytes,
                layout.eocd_offset + 1 + 16,
                u32::try_from(layout.central_offset + 1).expect("prefixed central offset fits u32"),
            );
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherently-adjusted-local-gap",
        |bytes, layout| {
            let gap = layout.entries[1].local_offset;
            bytes.insert(gap, 0);
            for (index, entry) in layout.entries.iter().enumerate() {
                let adjusted = entry.local_offset + usize::from(index != 0);
                test_put_u32(
                    bytes,
                    entry.central_offset + 1 + 42,
                    u32::try_from(adjusted).expect("gapped local offset fits u32"),
                );
            }
            test_put_u32(
                bytes,
                layout.eocd_offset + 1 + 16,
                u32::try_from(layout.central_offset + 1).expect("gapped central offset fits u32"),
            );
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "coherently-adjusted-central-gap",
        |bytes, layout| {
            bytes.insert(layout.central_offset, 0);
            test_put_u32(
                bytes,
                layout.eocd_offset + 1 + 16,
                u32::try_from(layout.central_offset + 1).expect("gapped central offset fits u32"),
            );
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "central-directory-padding",
        |bytes, layout| {
            bytes.insert(layout.eocd_offset, 0);
            test_put_u32(
                bytes,
                layout.eocd_offset + 1 + 12,
                u32::try_from(layout.central_size + 1).expect("padded central size fits u32"),
            );
        },
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "eocd-leading-padding",
        |bytes, layout| bytes.insert(layout.eocd_offset, 0),
    );
    reject_authentic_raw_mutation(
        &raw_lab,
        &raw_path,
        &golden_bytes,
        &layout,
        &fixture.limits,
        "trailing-padding",
        |bytes, _| bytes.push(0),
    );
    let raw_receipt = raw_lab
        .import_research_bundle(golden_archive, &fixture.limits)
        .expect("Golden-6 import after the complete raw hostile matrix");
    assert_eq!(
        raw_receipt.inserted_owners as usize,
        fixture.manifest.owners.len(),
        "no hostile raw case may insert an owner"
    );
    assert_eq!(raw_receipt.reused_owners, 0);
}

#[test]
fn research_bundle_v1_cap_boundary() {
    let fixture = authentic_bundle();
    let (archive, decoded) = read_authentic_archive(&fixture.archive, &fixture.limits);
    assert_eq!(decoded, fixture.manifest);
    let archive_bytes = fs::metadata(&fixture.archive)
        .expect("authentic archive metadata")
        .len();
    let manifest_bytes = u64::try_from(archive.manifest_bytes.len()).unwrap();
    let blob_bytes = archive
        .blobs
        .iter()
        .map(|(_, bytes)| u64::try_from(bytes.len()).unwrap())
        .max()
        .expect("authentic archive contains a blob");

    let mut exact = fixture.limits.clone();
    exact.max_roots = fixture.manifest.roots.len();
    exact.max_entries = fixture.manifest.owners.len();
    exact.max_edges = fixture.manifest.edges.len();
    exact.max_code_hashes = fixture.manifest.code_hashes.len();
    exact.max_name_bytes = manifest_string_maximum(&fixture.manifest);
    exact.max_manifest_bytes = manifest_bytes;
    exact.max_blob_bytes = blob_bytes;
    exact.max_archive_bytes = archive_bytes;
    exact.max_payload_bytes = fixture.manifest.payload_bytes;

    let mut depth_lower = 1_usize;
    let mut depth_upper = fixture.limits.max_depth;
    let mut depth_iterations = 0_usize;
    while depth_lower < depth_upper {
        depth_iterations += 1;
        assert!(
            depth_iterations <= usize::BITS as usize,
            "whole-import depth-cap search must remain logarithmically bounded"
        );
        let middle = depth_lower + (depth_upper - depth_lower) / 2;
        let mut candidate = exact.clone();
        candidate.max_depth = middle;
        let (_directory, _lab, result) = import_into_new_root(
            &fixture.archive,
            &candidate,
            91_040 + depth_iterations as u64,
        );
        match result {
            Ok(_) => depth_upper = middle,
            Err(
                LabError::ResourceLimit { .. }
                | LabError::ResearchBundle(ResearchBundleError::ResourceLimit { .. }),
            ) => depth_lower = middle + 1,
            Err(error) => {
                panic!("whole-import depth-cap search returned a non-resource error: {error:?}")
            }
        }
    }
    assert!(
        depth_lower > 1,
        "authentic whole import has a nontrivial closure depth"
    );
    exact.max_depth = depth_lower;

    let mut task_lower = 1_usize;
    let mut task_upper = fixture.limits.max_task_allocation_bytes;
    let mut task_iterations = 0_usize;
    while task_lower < task_upper {
        task_iterations += 1;
        assert!(
            task_iterations <= usize::BITS as usize,
            "whole-import task-cap search must remain logarithmically bounded"
        );
        let middle = task_lower + (task_upper - task_lower) / 2;
        let mut candidate = exact.clone();
        candidate.max_task_allocation_bytes = middle;
        let (_directory, _lab, result) = import_into_new_root(
            &fixture.archive,
            &candidate,
            91_080 + task_iterations as u64,
        );
        match result {
            Ok(_) => task_upper = middle,
            Err(
                LabError::ResourceLimit { .. }
                | LabError::ResearchBundle(ResearchBundleError::ResourceLimit { .. }),
            ) => task_lower = middle + 1,
            Err(error) => {
                panic!("whole-import task-cap search returned a non-resource error: {error:?}")
            }
        }
    }
    assert!(
        task_lower > 1,
        "authentic whole import has a nontrivial task peak"
    );
    exact.max_task_allocation_bytes = task_lower;

    let (_directory, _lab, receipt) = import_into_new_root(&fixture.archive, &exact, 91_120);
    receipt.expect("all constructible exact bundle caps succeed together");

    let mut cap_minus_one = Vec::<(&str, ResearchBundleLimits)>::new();
    let mut limits = exact.clone();
    limits.max_roots -= 1;
    cap_minus_one.push(("roots", limits));
    let mut limits = exact.clone();
    limits.max_entries -= 1;
    cap_minus_one.push(("owners", limits));
    let mut limits = exact.clone();
    limits.max_edges -= 1;
    cap_minus_one.push(("edges", limits));
    let mut limits = exact.clone();
    limits.max_code_hashes -= 1;
    cap_minus_one.push(("code hashes", limits));
    let mut limits = exact.clone();
    limits.max_name_bytes -= 1;
    cap_minus_one.push(("names", limits));
    let mut limits = exact.clone();
    limits.max_manifest_bytes -= 1;
    cap_minus_one.push(("manifest bytes", limits));
    let mut limits = exact.clone();
    limits.max_blob_bytes -= 1;
    cap_minus_one.push(("blob bytes", limits));
    let mut limits = exact.clone();
    limits.max_archive_bytes -= 1;
    cap_minus_one.push(("archive bytes", limits));
    let mut limits = exact.clone();
    limits.max_payload_bytes -= 1;
    cap_minus_one.push(("payload bytes", limits));
    let mut limits = exact.clone();
    limits.max_depth -= 1;
    cap_minus_one.push(("closure depth", limits));
    let mut limits = exact;
    limits.max_task_allocation_bytes -= 1;
    cap_minus_one.push(("whole-import task allocation", limits));

    for (ordinal, (label, limits)) in cap_minus_one.into_iter().enumerate() {
        let (_directory, _lab, result) =
            import_into_new_root(&fixture.archive, &limits, 91_130 + ordinal as u64);
        let error = match result {
            Ok(_) => panic!("{label} cap minus one must reject"),
            Err(error) => error,
        };
        assert_resource_limit(error);
    }

    let hostile_directory = tempfile::tempdir().expect("hostile count archive");
    let hostile = hostile_directory.path().join("hostile-count.alfars-bundle");
    let blob_count = fixture.manifest.blob_count;
    write_archive_with_raw_manifest(&hostile, &fixture.archive, &fixture.limits, |bytes| {
        replace_manifest_once(
            bytes,
            &format!("\"blob_count\":{blob_count}"),
            &format!("\"blob_count\":{}", blob_count.saturating_mul(1_000)),
        )
    });
    assert_rejected_without_mutation(
        &hostile,
        &fixture.archive,
        &fixture.limits,
        fixture.manifest.owners.len(),
        91_160,
    );
}

#[test]
fn research_bundle_v1_fixed_node_preallocation_failpoint() {
    let fixture = authentic_bundle();
    let (archive, _) = read_authentic_archive(&fixture.archive, &fixture.limits);

    let mut map_ledger = AllocationLedger::new(fixture.limits.max_task_allocation_bytes);
    let mut map_probe = FixedNodeProbe::fail_at(FixedNodeSite::BTreeMapMaterialization, 0);
    let map_error = decode_manifest(
        &archive.manifest_bytes,
        &fixture.limits,
        &mut map_ledger,
        &mut map_probe,
    )
    .expect_err("authentic manifest map fixed-node failpoint");
    assert!(matches!(
        map_error,
        ResearchBundleError::ResourceLimit { .. }
    ));

    let source = real_opt_fixture();
    let mut value_ledger = AllocationLedger::new(fixture.limits.max_task_allocation_bytes);
    let mut value_probe = FixedNodeProbe::fail_at(FixedNodeSite::JsonObjectMaterialization, 0);
    let value_error = match source.lab.decode_committed_strat_projection(
        &fixture.strat.deterministic_fingerprint,
        usize::try_from(fixture.limits.max_blob_bytes).unwrap(),
        &mut value_ledger,
        &mut value_probe,
        |key, maximum_bytes| archive_owner_bytes(&archive, &fixture.manifest, key, maximum_bytes),
    ) {
        Ok(_) => panic!("authentic model Value::Object fixed-node failpoint must reject"),
        Err(error) => error,
    };
    assert_resource_limit(value_error);
}

#[test]
fn research_bundle_v1_manifest_root_independent() {
    let limits = generous_limits();
    let golden_archive = Path::new(env!("CARGO_MANIFEST_DIR")).join(GOLDEN_ARCHIVE);
    let golden_provenance = Path::new(env!("CARGO_MANIFEST_DIR")).join(GOLDEN_PROVENANCE);
    assert!(
        golden_archive.is_file() && golden_provenance.is_file(),
        "Golden-6 must be captured once and checked in; it is never regenerated by this assertion"
    );

    let golden_bytes = fs::read(&golden_archive).expect("read immutable Golden-6 archive");
    let provenance: serde_json::Value = serde_json::from_slice(
        &fs::read(&golden_provenance).expect("read immutable Golden-6 provenance"),
    )
    .expect("decode Golden-6 provenance sidecar");
    assert_eq!(
        provenance.get("format").and_then(serde_json::Value::as_str),
        Some("alfars-research-bundle-golden-provenance-v1")
    );
    assert_eq!(
        provenance
            .get("provenance_class")
            .and_then(serde_json::Value::as_str),
        Some("regression/lower-bound")
    );
    assert_eq!(
        provenance
            .get("source_test")
            .and_then(serde_json::Value::as_str),
        Some("lab_opt_to_account_backtest_real_data_restart + complete_real_research_bundle_roots")
    );
    assert_eq!(
        provenance
            .get("research_cutoff")
            .and_then(serde_json::Value::as_str),
        Some("2026-08-27T23:59:59.999999Z")
    );
    assert!(
        provenance
            .get("accepted_commit")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| !value.is_empty())
    );
    assert!(
        provenance
            .get("captured_at_utc")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| !value.is_empty())
    );
    let (golden_archive_contents, golden_manifest) =
        read_authentic_archive(&golden_archive, &limits);
    let expected_producer = serde_json::to_value(&golden_manifest.producer).unwrap();
    let expected_roots = serde_json::to_value(&golden_manifest.roots).unwrap();
    assert_eq!(provenance.get("producer"), Some(&expected_producer));
    assert_eq!(provenance.get("roots"), Some(&expected_roots));
    let expected_checkpoints = golden_manifest
        .owners
        .iter()
        .map(|owner| {
            serde_json::json!({
                "key": owner.key,
                "length": owner.size,
                "sha256": owner.sha256,
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(
        provenance.get("checkpoints"),
        Some(&serde_json::Value::Array(expected_checkpoints))
    );
    let golden_manifest_sha256 = record_sha256(&golden_archive_contents.manifest_bytes);
    assert_eq!(
        provenance
            .get("manifest_sha256")
            .and_then(serde_json::Value::as_str),
        Some(golden_manifest_sha256.as_str())
    );
    assert_eq!(
        provenance
            .get("manifest_bytes")
            .and_then(serde_json::Value::as_str)
            .map(str::as_bytes),
        Some(golden_archive_contents.manifest_bytes.as_slice())
    );
    assert_eq!(
        provenance
            .get("archive_length")
            .and_then(serde_json::Value::as_u64),
        Some(u64::try_from(golden_bytes.len()).unwrap())
    );
    let golden_sha256 = record_sha256(&golden_bytes);
    assert_eq!(
        provenance
            .get("archive_sha256")
            .and_then(serde_json::Value::as_str),
        Some(golden_sha256.as_str())
    );

    // Golden-6 is the fixed authentic input captured at its accepted producer
    // commit. Rebuilding the financial graph under a later ALFARS_GIT_HASH
    // correctly creates different owner identities, so root independence must
    // be tested by importing and re-exporting the frozen committed owners.
    let imported_directory = tempfile::tempdir().expect("Golden-6 imported owner store");
    let imported = durable_lab(imported_directory.path(), 91_071);
    let receipt = imported
        .import_research_bundle(&golden_archive, &limits)
        .expect("import immutable Golden-6 before root-order re-export");
    assert_eq!(
        receipt.inserted_owners as usize,
        golden_manifest.owners.len()
    );
    let export_directory = tempfile::tempdir().expect("Golden-6 root-order exports");
    for (ordinal, roots) in root_permutations(&golden_manifest.roots)
        .into_iter()
        .enumerate()
    {
        let destination = export_directory
            .path()
            .join(format!("root-order-{ordinal}.alfars-bundle"));
        let manifest = imported
            .export_research_bundle(&roots, &destination, &limits)
            .expect("root-order-independent Golden-6 export");
        assert_eq!(manifest, golden_manifest);
        assert_eq!(
            fs::read(destination).expect("read root-order export"),
            golden_bytes
        );
    }
}

fn fresh_process_child() {
    let root = PathBuf::from(std::env::var(CHILD_ROOT).expect("fresh child durable root"));
    let bundle_id = std::env::var(CHILD_BUNDLE_ID).expect("fresh child bundle id");
    let lab = durable_lab(&root, 91_070);
    assert!(lab.data_env.is_none());
    assert!(lab.factor_warehouse.is_none());
    assert!(lab.cutoff.is_none());
    assert!(lab.universe.is_none());
    let manifest = lab
        .research_bundle_manifest(&bundle_id, GIB, TEST_TASK_BYTES)
        .expect("fresh child durable marker");
    assert_eq!(manifest.bundle_id, bundle_id);
    for root in &manifest.roots {
        let record = lab
            .reopen_research_bundle_root(&manifest, root, GIB, TEST_TASK_BYTES)
            .expect("fresh child destination-only root reopen");
        match record {
            ResearchBundleRootRecord::StratRun(record) => assert_eq!(
                record_digest(&record),
                std::env::var(CHILD_STRAT_DIGEST).unwrap()
            ),
            ResearchBundleRootRecord::OptRun(record) => assert_eq!(
                record_digest(&record),
                std::env::var(CHILD_OPT_DIGEST).unwrap()
            ),
            ResearchBundleRootRecord::AccountBacktest(record) => assert_eq!(
                record_digest(&record),
                std::env::var(CHILD_ACCOUNT_DIGEST).unwrap()
            ),
        }
    }
}

#[test]
fn research_bundle_v1_strat_opt_t3_composed_real_data_fresh_process() {
    if std::env::var_os(CHILD_MODE).is_some() {
        fresh_process_child();
        return;
    }

    let fixture = authentic_bundle();
    let source_directory = tempfile::tempdir().expect("fresh-process source copy");
    let source_archive = source_directory.path().join("handoff.alfars-bundle");
    fs::copy(&fixture.archive, &source_archive).expect("copy authentic handoff source");
    let destination = tempfile::tempdir().expect("fresh-process durable destination");
    let lab = durable_lab(destination.path(), 91_071);
    let receipt = lab
        .import_research_bundle(&source_archive, &fixture.limits)
        .expect("import composed authentic handoff");
    assert_eq!(receipt.roots, fixture.manifest.roots);
    let bundle_id = receipt.bundle_id;
    let strat_digest = record_digest(&fixture.strat);
    let opt_digest = record_digest(&fixture.recursive_opt);
    let account_digest = record_digest(&fixture.account);
    drop(lab);
    fs::remove_file(&source_archive).expect("remove handoff archive before fresh reopen");
    drop(source_directory);
    drop(fixture);

    let output = Command::new(std::env::current_exe().expect("current Rust test executable"))
        .arg("--exact")
        .arg(
            "lab::research_bundle::tests::research_bundle_v1_strat_opt_t3_composed_real_data_fresh_process",
        )
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env(CHILD_MODE, "1")
        .env(CHILD_ROOT, destination.path())
        .env(CHILD_BUNDLE_ID, bundle_id)
        .env(CHILD_STRAT_DIGEST, strat_digest)
        .env(CHILD_OPT_DIGEST, opt_digest)
        .env(CHILD_ACCOUNT_DIGEST, account_digest)
        .output()
        .expect("spawn fresh-process durable reopen");
    assert!(
        output.status.success(),
        "fresh-process reopen failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}
