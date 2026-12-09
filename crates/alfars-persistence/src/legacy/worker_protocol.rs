//! Quarantined Windows worker provisioning & executable-shape protocols (ADR-009 Stage 1).
//!
//! Policy-allowlisted exclusively for `alfars-distributed`. Depends strictly one-way
//! on physical primitives in `crate::windows_worker_fs` with zero inherent `impl`
//! blocks on core types.

#[cfg(any(windows, test))]
use crate::windows_worker_fs::{
    WindowsAccessContract, WindowsFileIdentity, WindowsNodeKind, WindowsObjectFacts,
    require_same_windows_identity, validate_windows_physical_facts,
};

#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowsCredentialDeletionAcl {
    FileAllAccess,
    FileReadSynchronize,
}

#[cfg(any(windows, test))]
fn base64url_index(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

#[cfg(any(windows, test))]
fn validate_windows_credential_canonical_bytes(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() != 43 || !bytes.iter().all(|byte| base64url_index(*byte).is_some()) {
        return Err("Windows worker credential must be 43 unpadded base64url bytes".into());
    }
    if base64url_index(bytes[42]).is_none_or(|index| index & 0b11 != 0) {
        return Err(
            "Windows worker credential is not the canonical base64url encoding of 32 bytes".into(),
        );
    }
    Ok(())
}

#[cfg(any(windows, test))]
fn is_windows_credential_temp_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() == 12 + 32 + 4
        && bytes.starts_with(b".credential-")
        && bytes.ends_with(b".tmp")
        && bytes[12..44]
            .iter()
            .copied()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(any(windows, test))]
fn validate_windows_credential_deletion_facts(
    facts: &WindowsObjectFacts,
    expected_sid: &str,
    expected_volume: u64,
    expected_identity: Option<WindowsFileIdentity>,
) -> Result<(WindowsFileIdentity, WindowsCredentialDeletionAcl), String> {
    let identity =
        validate_windows_physical_facts(facts, WindowsNodeKind::File, Some(expected_volume))?;
    if facts.owner_sid.as_deref() != Some(expected_sid) {
        return Err("credential deletion owner is not the process-token user SID".into());
    }
    let read_sddl = format!(
        "D:P(A;;{};;;{expected_sid})",
        WindowsAccessContract::FileReadSynchronize.sddl_right()
    );
    let all_sddl = format!(
        "D:P(A;;{};;;{expected_sid})",
        WindowsAccessContract::FileAllAccess.sddl_right()
    );
    let access = match facts.dacl_sddl.as_deref() {
        Some(observed) if observed == read_sddl => {
            WindowsCredentialDeletionAcl::FileReadSynchronize
        }
        Some(observed) if observed == all_sddl => WindowsCredentialDeletionAcl::FileAllAccess,
        _ => {
            return Err(
                "credential deletion DACL is not an exact approved protected current-user grant"
                    .into(),
            );
        }
    };
    if let Some(expected_identity) = expected_identity {
        require_same_windows_identity(
            expected_identity,
            identity,
            "credential deletion admission",
        )?;
    }
    Ok((identity, access))
}

#[cfg(windows)]
mod platform {
    use std::fs::File;
    use std::io::{self, Read, Seek, SeekFrom, Write};
    use std::path::{Path, PathBuf};

    use rand::RngCore;
    use sha2::{Digest, Sha256};
    use zeroize::Zeroizing;

    use crate::windows_worker_fs::{
        DirectoryChain, ExactSecurityObservation, WindowsAccessContract, WindowsCacheContext,
        WindowsFileIdentity, WindowsLexicalPath, WindowsNodeKind, WindowsStableInput,
        combine_errors, create_credential, credential_deletion_facts,
        credential_error_after_rebind, current_process_sid_string, error_after_parent_rebind,
        fixed_drive_lexical, inspect_owner_sid, inspect_physical_object, inspect_protected_object,
        observe_exact_security, open_credential_with_identity, open_delete_on_close,
        open_directory, open_directory_chain_parts, open_exclusive_regular, open_sealing_directory,
        open_stable_input_with_validator, os_error, rebind_credential_parent,
        require_same_windows_identity, set_exact_dacl, stable_identity,
    };

    use super::{
        WindowsCredentialDeletionAcl, is_windows_credential_temp_name,
        validate_windows_credential_canonical_bytes, validate_windows_credential_deletion_facts,
    };

    const MAX_CREDENTIAL_ROOT_ENTRIES: usize = 4_096;
    const MAX_CREDENTIAL_TEMP_ATTEMPTS: usize = 16;

    fn inspect_approved_credential_for_deletion(
        file: &File,
        sid: &str,
        expected_volume: u64,
        expected_identity: Option<WindowsFileIdentity>,
    ) -> Result<(WindowsFileIdentity, WindowsCredentialDeletionAcl), String> {
        validate_windows_credential_deletion_facts(
            &credential_deletion_facts(file)?,
            sid,
            expected_volume,
            expected_identity,
        )
    }

    fn require_empty_directory(path: &Path, stage: &str) -> Result<(), String> {
        let mut entries = std::fs::read_dir(path)
            .map_err(|error| os_error(&format!("{stage}: Windows root scan failed"), error))?;
        match entries.next() {
            None => Ok(()),
            Some(Ok(_)) => Err(format!("{stage}: Windows worker root is not empty")),
            Some(Err(error)) => Err(os_error(
                &format!("{stage}: Windows root entry read failed"),
                error,
            )),
        }
    }

    fn worker_root_error_after_rebind(
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        expected: &DirectoryChain,
        primary: String,
    ) -> String {
        error_after_parent_rebind(lexical, parent_count, expected, "worker root", primary)
    }

    fn credential_failure_after_cleanup(
        root_context: &WindowsCacheContext,
        primary: String,
        cleanup: Result<(), String>,
    ) -> String {
        let mut error = match cleanup {
            Ok(()) => primary,
            Err(cleanup) => combine_errors(primary, cleanup),
        };
        if let Err(root) = root_context.revalidate_root() {
            error = combine_errors(error, root);
        }
        error
    }

    pub fn seal_worker_root(root: &Path) -> Result<WindowsCacheContext, String> {
        let sid = current_process_sid_string()?;
        let lexical = fixed_drive_lexical(root)?;
        let parent_count = lexical
            .members
            .len()
            .checked_sub(1)
            .ok_or_else(|| "Windows worker root has no directory member".to_string())?;
        let parent_chain = open_directory_chain_parts(&lexical, parent_count)?;
        let mut directory = open_sealing_directory(root).map_err(|error| {
            worker_root_error_after_rebind(
                &lexical,
                parent_count,
                &parent_chain,
                os_error("Windows worker-root sealing open failed", error),
            )
        })?;
        let root_identity = inspect_physical_object(
            &directory,
            WindowsNodeKind::Directory,
            Some(parent_chain.identity.volume_serial),
        )
        .map_err(|error| {
            worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
        })?;
        let owner = inspect_owner_sid(&directory).map_err(|error| {
            worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
        })?;
        if owner != sid {
            return Err(worker_root_error_after_rebind(
                &lexical,
                parent_count,
                &parent_chain,
                "Windows worker-root owner is not the process-token user SID".into(),
            ));
        }
        require_empty_directory(root, "before sealing").map_err(|error| {
            worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
        })?;
        set_exact_dacl(&mut directory, &sid, WindowsAccessContract::FileAllAccess).map_err(
            |error| worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error),
        )?;
        let sealed_identity = inspect_protected_object(
            &directory,
            WindowsNodeKind::Directory,
            WindowsAccessContract::FileAllAccess,
            &sid,
            Some(parent_chain.identity.volume_serial),
        )
        .map_err(|error| {
            worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
        })?;
        require_same_windows_identity(root_identity, sealed_identity, "worker-root sealing")
            .map_err(|error| {
                worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
            })?;
        require_empty_directory(root, "after sealing").map_err(|error| {
            worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
        })?;

        let reopened =
            open_directory_chain_parts(&lexical, lexical.members.len()).map_err(|error| {
                worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
            })?;
        if reopened.identities.len() != parent_chain.identities.len() + 1
            || !reopened.identities.starts_with(&parent_chain.identities)
        {
            return Err("Windows worker-root parent identity changed during sealing".into());
        }
        let reopened_guard = reopened
            .guards
            .last()
            .ok_or_else(|| "Windows sealed root directory chain is empty".to_string())?;
        let reopened_identity = inspect_protected_object(
            reopened_guard,
            WindowsNodeKind::Directory,
            WindowsAccessContract::FileAllAccess,
            &sid,
            Some(root_identity.volume_serial),
        )
        .map_err(|error| {
            worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
        })?;
        require_same_windows_identity(root_identity, reopened_identity, "worker-root reopen")
            .map_err(|error| {
                worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
            })?;
        require_empty_directory(root, "after reopen").map_err(|error| {
            worker_root_error_after_rebind(&lexical, parent_count, &parent_chain, error)
        })?;
        drop(directory);

        Ok(WindowsCacheContext::from_sealed_root(
            root.to_path_buf(),
            lexical,
            sid,
            root_identity,
            reopened.identities,
            reopened.guards,
        ))
    }

    pub fn inspect_pe_shape(file: &mut File, length: u64) -> Result<(), String> {
        const DOS_HEADER_LENGTH: usize = 64;
        if length < DOS_HEADER_LENGTH as u64 {
            return Err("Windows executable input is shorter than a DOS header".into());
        }
        let mut dos_header = [0_u8; DOS_HEADER_LENGTH];
        file.seek(SeekFrom::Start(0))
            .map_err(|error| os_error("Windows executable header seek failed", error))?;
        file.read_exact(&mut dos_header)
            .map_err(|error| os_error("Windows executable DOS-header read failed", error))?;
        if &dos_header[..2] != b"MZ" {
            return Err("Windows executable input has no MZ signature".into());
        }
        let pe_offset = u32::from_le_bytes([
            dos_header[0x3c],
            dos_header[0x3d],
            dos_header[0x3e],
            dos_header[0x3f],
        ]) as u64;
        if pe_offset < DOS_HEADER_LENGTH as u64
            || pe_offset.checked_add(4).is_none_or(|end| end > length)
        {
            return Err("Windows executable input has an invalid PE-header offset".into());
        }
        let mut signature = [0_u8; 4];
        file.seek(SeekFrom::Start(pe_offset))
            .map_err(|error| os_error("Windows executable PE-header seek failed", error))?;
        file.read_exact(&mut signature)
            .map_err(|error| os_error("Windows executable PE-signature read failed", error))?;
        if signature != *b"PE\0\0" {
            return Err("Windows executable input has no PE signature".into());
        }
        Ok(())
    }

    pub fn open_stable_executable_input(
        path: &Path,
        max_bytes: u64,
    ) -> Result<WindowsStableInput, String> {
        open_stable_input_with_validator(path, max_bytes, true, false, inspect_pe_shape)
    }

    fn prepare_created_credential_for_deletion(
        file: &mut File,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        expected_identity: Option<WindowsFileIdentity>,
        sid: &str,
    ) -> Result<WindowsFileIdentity, String> {
        let (identity, access) = inspect_approved_credential_for_deletion(
            file,
            sid,
            parent_chain.identity.volume_serial,
            expected_identity,
        )?;
        if access == WindowsCredentialDeletionAcl::FileReadSynchronize {
            set_exact_dacl(file, sid, WindowsAccessContract::FileAllAccess)?;
        }
        let writable_identity = inspect_protected_object(
            file,
            WindowsNodeKind::File,
            WindowsAccessContract::FileAllAccess,
            sid,
            Some(parent_chain.identity.volume_serial),
        )?;
        require_same_windows_identity(
            identity,
            writable_identity,
            "credential cleanup DACL transition",
        )?;
        rebind_credential_parent(lexical, parent_count, parent_chain)?;
        Ok(identity)
    }

    fn reseal_credential_handle(
        file: &mut File,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        expected_identity: Option<WindowsFileIdentity>,
        sid: &str,
    ) -> Result<WindowsFileIdentity, String> {
        let identity = inspect_physical_object(
            file,
            WindowsNodeKind::File,
            Some(parent_chain.identity.volume_serial),
        )?;
        if let Some(expected_identity) = expected_identity {
            require_same_windows_identity(expected_identity, identity, "credential preservation")?;
        }
        if inspect_owner_sid(file)? != sid {
            return Err(
                "Windows credential preservation owner is not the process-token user SID".into(),
            );
        }
        set_exact_dacl(file, sid, WindowsAccessContract::FileReadSynchronize)?;
        let resealed_identity = inspect_protected_object(
            file,
            WindowsNodeKind::File,
            WindowsAccessContract::FileReadSynchronize,
            sid,
            Some(parent_chain.identity.volume_serial),
        )?;
        require_same_windows_identity(
            identity,
            resealed_identity,
            "credential preservation DACL transition",
        )?;
        rebind_credential_parent(lexical, parent_count, parent_chain)?;
        Ok(identity)
    }

    fn preserve_unverifiable_credential(
        root_context: &WindowsCacheContext,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        expected_identity: Option<WindowsFileIdentity>,
        sid: &str,
        mut file: File,
        primary: String,
    ) -> String {
        let reseal = (|| {
            reseal_credential_handle(
                &mut file,
                lexical,
                parent_count,
                parent_chain,
                expected_identity,
                sid,
            )?;
            root_context.revalidate_root().map(|_| ())
        })();
        match reseal {
            Ok(()) => primary,
            Err(reseal) => combine_errors(primary, reseal),
        }
    }

    fn reseal_reserved_credential_path(
        path: &Path,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        expected_identity: Option<WindowsFileIdentity>,
        sid: &str,
    ) -> Result<(), String> {
        let mut file = match open_exclusive_regular(path, true) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                rebind_credential_parent(lexical, parent_count, parent_chain)?;
                return Ok(());
            }
            Err(error) => {
                return Err(credential_error_after_rebind(
                    lexical,
                    parent_count,
                    parent_chain,
                    os_error("Windows credential cleanup reseal open failed", error),
                ));
            }
        };
        reseal_credential_handle(
            &mut file,
            lexical,
            parent_count,
            parent_chain,
            expected_identity,
            sid,
        )
        .map(|_| ())
    }

    fn delete_reserved_credential_path(
        path: &Path,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        expected_identity: WindowsFileIdentity,
        sid: &str,
    ) -> Result<(), String> {
        rebind_credential_parent(lexical, parent_count, parent_chain)?;
        let mut admitted = match open_exclusive_regular(path, true) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                rebind_credential_parent(lexical, parent_count, parent_chain)?;
                return Ok(());
            }
            Err(error) => {
                let primary = credential_error_after_rebind(
                    lexical,
                    parent_count,
                    parent_chain,
                    os_error("Windows credential pre-delete admission failed", error),
                );
                return Err(primary);
            }
        };
        let admission = prepare_created_credential_for_deletion(
            &mut admitted,
            lexical,
            parent_count,
            parent_chain,
            Some(expected_identity),
            sid,
        );
        let admitted_identity = match admission {
            Ok(identity) => identity,
            Err(primary) => {
                let preserve = reseal_credential_handle(
                    &mut admitted,
                    lexical,
                    parent_count,
                    parent_chain,
                    Some(expected_identity),
                    sid,
                );
                drop(admitted);
                return Err(match preserve {
                    Ok(_) => primary,
                    Err(preserve) => combine_errors(primary, preserve),
                });
            }
        };
        drop(admitted);

        let guard = match open_delete_on_close(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let primary = credential_error_after_rebind(
                    lexical,
                    parent_count,
                    parent_chain,
                    "Windows credential disappeared after exact pre-delete admission".into(),
                );
                return match reseal_reserved_credential_path(
                    path,
                    lexical,
                    parent_count,
                    parent_chain,
                    Some(admitted_identity),
                    sid,
                ) {
                    Ok(()) => Err(primary),
                    Err(reseal) => Err(combine_errors(primary, reseal)),
                };
            }
            Err(error) => {
                let primary = credential_error_after_rebind(
                    lexical,
                    parent_count,
                    parent_chain,
                    os_error(
                        "Windows credential delete-on-close acquisition failed",
                        error,
                    ),
                );
                return match reseal_reserved_credential_path(
                    path,
                    lexical,
                    parent_count,
                    parent_chain,
                    Some(admitted_identity),
                    sid,
                ) {
                    Ok(()) => Err(primary),
                    Err(reseal) => Err(combine_errors(primary, reseal)),
                };
            }
        };
        let deletion_identity = inspect_protected_object(
            &guard,
            WindowsNodeKind::File,
            WindowsAccessContract::FileAllAccess,
            sid,
            Some(parent_chain.identity.volume_serial),
        );
        let admission = deletion_identity.and_then(|identity| {
            require_same_windows_identity(admitted_identity, identity, "credential delete-on-close")
        });
        let during = rebind_credential_parent(lexical, parent_count, parent_chain);
        drop(guard);
        let after = rebind_credential_parent(lexical, parent_count, parent_chain);
        let absence = match open_exclusive_regular(path, false) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Ok(_) => Err(
                "a replacement leaf appeared at the reserved credential path after delete-on-close"
                    .to_string(),
            ),
            Err(error) => Err(os_error(
                "Windows credential delete-on-close absence check failed",
                error,
            )),
        };
        let mut error = admission.err();
        for result in [during.map(|_| ()), after.map(|_| ()), absence] {
            if let Err(next) = result {
                error = Some(match error {
                    Some(primary) => combine_errors(primary, next),
                    None => next,
                });
            }
        }
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn cleanup_admitted_credential(
        path: &Path,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        expected_identity: Option<WindowsFileIdentity>,
        sid: &str,
        mut admitted: File,
    ) -> Result<(), String> {
        let admitted_identity = match prepare_created_credential_for_deletion(
            &mut admitted,
            lexical,
            parent_count,
            parent_chain,
            expected_identity,
            sid,
        ) {
            Ok(identity) => identity,
            Err(primary) => {
                let preserve = reseal_credential_handle(
                    &mut admitted,
                    lexical,
                    parent_count,
                    parent_chain,
                    expected_identity,
                    sid,
                );
                drop(admitted);
                return Err(match preserve {
                    Ok(_) => primary,
                    Err(preserve) => combine_errors(primary, preserve),
                });
            }
        };
        drop(admitted);
        delete_reserved_credential_path(
            path,
            lexical,
            parent_count,
            parent_chain,
            admitted_identity,
            sid,
        )
    }

    fn cleanup_created_credential_with_handle(
        path: &Path,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        created_identity: WindowsFileIdentity,
        sid: &str,
        admitted: File,
    ) -> Result<(), String> {
        cleanup_admitted_credential(
            path,
            lexical,
            parent_count,
            parent_chain,
            Some(created_identity),
            sid,
            admitted,
        )
    }

    fn cleanup_created_credential_by_path(
        path: &Path,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        created_identity: WindowsFileIdentity,
        sid: &str,
    ) -> Result<(), String> {
        let admitted = match open_exclusive_regular(path, true) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                rebind_credential_parent(lexical, parent_count, parent_chain)?;
                return Ok(());
            }
            Err(error) => {
                return Err(credential_error_after_rebind(
                    lexical,
                    parent_count,
                    parent_chain,
                    os_error("Windows credential cleanup admission failed", error),
                ));
            }
        };
        cleanup_admitted_credential(
            path,
            lexical,
            parent_count,
            parent_chain,
            Some(created_identity),
            sid,
            admitted,
        )
    }

    fn cleanup_identity_unavailable_credential(
        path: &Path,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        file: File,
        sid: &str,
    ) -> Result<(), String> {
        cleanup_admitted_credential(path, lexical, parent_count, parent_chain, None, sid, file)
    }

    fn random_credential_temp_path(root: &Path) -> PathBuf {
        const HEX: &[u8; 16] = b"0123456789abcdef";

        let mut nonce = [0_u8; 16];
        rand::rngs::OsRng.fill_bytes(&mut nonce);
        let mut name = String::with_capacity(48);
        name.push_str(".credential-");
        for byte in nonce {
            name.push(char::from(HEX[usize::from(byte >> 4)]));
            name.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
        name.push_str(".tmp");
        root.join(name)
    }

    fn recover_stale_credential_temps(
        root_context: &WindowsCacheContext,
        root: &Path,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        sid: &str,
    ) -> Result<(), String> {
        let _before = root_context.revalidate_root()?;
        let entries = std::fs::read_dir(root)
            .map_err(|error| os_error("Windows credential-root scan failed", error))?;
        let mut stale = Vec::new();
        for (index, entry) in entries.enumerate() {
            if index == MAX_CREDENTIAL_ROOT_ENTRIES {
                return Err("Windows credential root exceeds its bounded entry cap".into());
            }
            let entry = entry
                .map_err(|error| os_error("Windows credential-root entry read failed", error))?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| "Windows credential root contains a non-Unicode entry".to_string())?;
            if is_windows_credential_temp_name(&name) {
                stale.push(root.join(name));
            }
        }
        for path in stale {
            let file = match open_exclusive_regular(&path, true) {
                Ok(file) => file,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    rebind_credential_parent(lexical, parent_count, parent_chain)?;
                    continue;
                }
                Err(error) => {
                    return Err(credential_error_after_rebind(
                        lexical,
                        parent_count,
                        parent_chain,
                        os_error("Windows stale credential-temp admission failed", error),
                    ));
                }
            };
            cleanup_identity_unavailable_credential(
                &path,
                lexical,
                parent_count,
                parent_chain,
                file,
                sid,
            )?;
        }
        let _after = root_context.revalidate_root()?;
        Ok(())
    }

    fn recover_completed_or_remove_invalid_credential(
        root_context: &WindowsCacheContext,
        path: &Path,
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        parent_chain: &DirectoryChain,
        sid: &str,
    ) -> Result<Option<String>, String> {
        let mut file = match open_exclusive_regular(path, true) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                rebind_credential_parent(lexical, parent_count, parent_chain)?;
                return Ok(None);
            }
            Err(error) => {
                return Err(credential_error_after_rebind(
                    lexical,
                    parent_count,
                    parent_chain,
                    os_error("Windows existing credential admission failed", error),
                ));
            }
        };
        let identity = match inspect_physical_object(
            &file,
            WindowsNodeKind::File,
            Some(parent_chain.identity.volume_serial),
        ) {
            Ok(identity) => identity,
            Err(primary) => {
                return Err(preserve_unverifiable_credential(
                    root_context,
                    lexical,
                    parent_count,
                    parent_chain,
                    None,
                    sid,
                    file,
                    primary,
                ));
            }
        };
        match observe_exact_security(&file, WindowsAccessContract::FileReadSynchronize, sid) {
            Ok(ExactSecurityObservation::Exact) => {}
            Ok(ExactSecurityObservation::ProvenInvalid(_)) => {
                cleanup_created_credential_with_handle(
                    path,
                    lexical,
                    parent_count,
                    parent_chain,
                    identity,
                    sid,
                    file,
                )?;
                let _after = root_context.revalidate_root()?;
                return Ok(None);
            }
            Err(primary) => {
                return Err(preserve_unverifiable_credential(
                    root_context,
                    lexical,
                    parent_count,
                    parent_chain,
                    Some(identity),
                    sid,
                    file,
                    primary,
                ));
            }
        }
        let length = match file.metadata() {
            Ok(metadata) => metadata.len(),
            Err(error) => {
                return Err(preserve_unverifiable_credential(
                    root_context,
                    lexical,
                    parent_count,
                    parent_chain,
                    Some(identity),
                    sid,
                    file,
                    os_error("Windows recovered credential metadata query failed", error),
                ));
            }
        };
        if length != 43 {
            cleanup_created_credential_with_handle(
                path,
                lexical,
                parent_count,
                parent_chain,
                identity,
                sid,
                file,
            )?;
            let _after = root_context.revalidate_root()?;
            return Ok(None);
        }
        if let Err(error) = file.seek(SeekFrom::Start(0)) {
            return Err(preserve_unverifiable_credential(
                root_context,
                lexical,
                parent_count,
                parent_chain,
                Some(identity),
                sid,
                file,
                os_error("Windows recovered credential rewind failed", error),
            ));
        }
        let mut observed = Zeroizing::new([0_u8; 43]);
        if let Err(error) = file.read_exact(&mut observed[..]) {
            return Err(preserve_unverifiable_credential(
                root_context,
                lexical,
                parent_count,
                parent_chain,
                Some(identity),
                sid,
                file,
                os_error(
                    "Windows recovered credential verification read failed",
                    error,
                ),
            ));
        }
        if validate_windows_credential_canonical_bytes(&observed[..]).is_err() {
            cleanup_created_credential_with_handle(
                path,
                lexical,
                parent_count,
                parent_chain,
                identity,
                sid,
                file,
            )?;
            let _after = root_context.revalidate_root()?;
            return Ok(None);
        }
        if let Err(primary) = rebind_credential_parent(lexical, parent_count, parent_chain) {
            return Err(preserve_unverifiable_credential(
                root_context,
                lexical,
                parent_count,
                parent_chain,
                Some(identity),
                sid,
                file,
                primary,
            ));
        }
        if let Err(primary) = root_context.revalidate_root() {
            return Err(preserve_unverifiable_credential(
                root_context,
                lexical,
                parent_count,
                parent_chain,
                Some(identity),
                sid,
                file,
                primary,
            ));
        }
        Ok(Some(format!("{:x}", Sha256::digest(&observed[..]))))
    }

    fn provision_worker_credential_inner(
        root: &Path,
        canonical_bytes: &[u8; 43],
        identity_probe: impl FnOnce(&File) -> Result<(WindowsFileIdentity, u64), String>,
        after_sync: impl FnOnce() -> Result<(), String>,
        after_publish: impl FnOnce() -> Result<(), String>,
    ) -> Result<String, String> {
        validate_windows_credential_canonical_bytes(canonical_bytes)?;
        let root_context = WindowsCacheContext::open(root)?;
        let sid = root_context.sid().to_string();
        let path = root.join("credential");
        let lexical = root_context.require_member(&path)?;
        if lexical.members.len() != root_context.root_lexical().members.len() + 1
            || lexical.members.last().map(String::as_str) != Some("credential")
        {
            return Err("Windows credential must use the fixed direct-root leaf credential".into());
        }
        let parent_count = lexical
            .members
            .len()
            .checked_sub(1)
            .ok_or_else(|| "Windows credential path has no file member".to_string())?;
        let parent_chain = open_directory_chain_parts(&lexical, parent_count)?;
        if parent_chain.identities != root_context.ancestor_identities() {
            return Err("Windows credential parent differs from the sealed worker root".into());
        }
        let _root_before = root_context.revalidate_root()?;
        recover_stale_credential_temps(
            &root_context,
            root,
            &lexical,
            parent_count,
            &parent_chain,
            &sid,
        )?;
        if let Some(recovered_sha256) = recover_completed_or_remove_invalid_credential(
            &root_context,
            &path,
            &lexical,
            parent_count,
            &parent_chain,
            &sid,
        )? {
            return Ok(recovered_sha256);
        }

        let (temp_path, mut file) = {
            let mut created = None;
            for _ in 0..MAX_CREDENTIAL_TEMP_ATTEMPTS {
                let candidate = random_credential_temp_path(root);
                root_context.require_member(&candidate)?;
                root_context.ensure_temp_registration_available(&candidate)?;
                match create_credential(&candidate) {
                    Ok(file) => {
                        created = Some((candidate, file));
                        break;
                    }
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => {
                        let primary = credential_error_after_rebind(
                            &lexical,
                            parent_count,
                            &parent_chain,
                            os_error("Windows credential temp CREATE_NEW failed", error),
                        );
                        return Err(credential_failure_after_cleanup(
                            &root_context,
                            primary,
                            Ok(()),
                        ));
                    }
                }
            }
            created.ok_or_else(|| {
                "Windows credential temp nonce collided at its fixed attempt cap".to_string()
            })?
        };
        let created_identity = match identity_probe(&file) {
            Ok((identity, _)) => identity,
            Err(primary) => {
                let cleanup = cleanup_identity_unavailable_credential(
                    &temp_path,
                    &lexical,
                    parent_count,
                    &parent_chain,
                    file,
                    &sid,
                );
                return Err(credential_failure_after_cleanup(
                    &root_context,
                    primary,
                    cleanup,
                ));
            }
        };
        let initial_physical = inspect_physical_object(
            &file,
            WindowsNodeKind::File,
            Some(parent_chain.identity.volume_serial),
        )
        .and_then(|observed| {
            require_same_windows_identity(created_identity, observed, "credential CREATE_NEW")
        });
        if let Err(primary) = initial_physical {
            let cleanup = cleanup_created_credential_with_handle(
                &temp_path,
                &lexical,
                parent_count,
                &parent_chain,
                created_identity,
                &sid,
                file,
            );
            return Err(credential_failure_after_cleanup(
                &root_context,
                primary,
                cleanup,
            ));
        }
        if let Err(primary) = root_context.register_temp_identity(&temp_path, created_identity) {
            let cleanup = cleanup_created_credential_with_handle(
                &temp_path,
                &lexical,
                parent_count,
                &parent_chain,
                created_identity,
                &sid,
                file,
            );
            return Err(credential_failure_after_cleanup(
                &root_context,
                primary,
                cleanup,
            ));
        }
        let expected_sha256 = format!("{:x}", Sha256::digest(canonical_bytes));
        let write_result = (|| {
            let owner = inspect_owner_sid(&file)?;
            if owner != sid {
                return Err(
                    "Windows created credential owner is not the process-token user SID".into(),
                );
            }
            set_exact_dacl(&mut file, &sid, WindowsAccessContract::FileReadSynchronize)?;
            let protected_identity = inspect_protected_object(
                &file,
                WindowsNodeKind::File,
                WindowsAccessContract::FileReadSynchronize,
                &sid,
                Some(created_identity.volume_serial),
            )?;
            require_same_windows_identity(
                created_identity,
                protected_identity,
                "credential DACL installation",
            )?;
            if file
                .metadata()
                .map_err(|error| {
                    os_error("Windows credential pre-write length query failed", error)
                })?
                .len()
                != 0
            {
                return Err("Windows CREATE_NEW credential was not empty before writing".into());
            }
            let _before_secret = rebind_credential_parent(&lexical, parent_count, &parent_chain)?;
            file.write_all(canonical_bytes)
                .map_err(|error| os_error("Windows credential write failed", error))?;
            file.sync_all()
                .map_err(|error| os_error("Windows credential sync failed", error))?;
            if file
                .metadata()
                .map_err(|error| os_error("Windows credential length query failed", error))?
                .len()
                != 43
            {
                return Err("Windows credential durable length is not 43 bytes".into());
            }
            let _after_secret = rebind_credential_parent(&lexical, parent_count, &parent_chain)?;
            after_sync()?;
            Ok(())
        })();
        if let Err(primary) = write_result {
            let cleanup = cleanup_created_credential_with_handle(
                &temp_path,
                &lexical,
                parent_count,
                &parent_chain,
                created_identity,
                &sid,
                file,
            );
            return Err(credential_failure_after_cleanup(
                &root_context,
                primary,
                cleanup,
            ));
        }
        drop(file);

        let (mut reopened, reopened_identity) =
            match open_credential_with_identity(&temp_path, true) {
                Ok(opened) => opened,
                Err(primary) => {
                    let cleanup = cleanup_created_credential_by_path(
                        &temp_path,
                        &lexical,
                        parent_count,
                        &parent_chain,
                        created_identity,
                        &sid,
                    );
                    return Err(credential_failure_after_cleanup(
                        &root_context,
                        primary,
                        cleanup,
                    ));
                }
            };
        if let Err(primary) = require_same_windows_identity(
            created_identity,
            reopened_identity,
            "credential protected reopen",
        ) {
            let cleanup = cleanup_created_credential_with_handle(
                &temp_path,
                &lexical,
                parent_count,
                &parent_chain,
                created_identity,
                &sid,
                reopened.into_file(),
            );
            return Err(credential_failure_after_cleanup(
                &root_context,
                primary,
                cleanup,
            ));
        }
        let verify_result = (|| {
            let mut observed = Zeroizing::new([0_u8; 44]);
            reopened
                .read_exact(&mut observed[..43])
                .map_err(|error| os_error("Windows credential verification read failed", error))?;
            let extra = reopened
                .read(&mut observed[43..])
                .map_err(|error| os_error("Windows credential verification read failed", error))?;
            if extra != 0 || observed[..43] != canonical_bytes[..] {
                return Err("Windows credential verification bytes differ".into());
            }
            let observed_sha256 = format!("{:x}", Sha256::digest(&observed[..43]));
            if observed_sha256 != expected_sha256 {
                return Err("Windows credential verification hash differs".into());
            }
            let _after_verify = rebind_credential_parent(&lexical, parent_count, &parent_chain)?;
            Ok(())
        })();
        if let Err(primary) = verify_result {
            let cleanup = cleanup_created_credential_with_handle(
                &temp_path,
                &lexical,
                parent_count,
                &parent_chain,
                created_identity,
                &sid,
                reopened.into_file(),
            );
            return Err(credential_failure_after_cleanup(
                &root_context,
                primary,
                cleanup,
            ));
        }
        drop(reopened);
        if let Err(primary) = root_context.revalidate_root() {
            let cleanup = cleanup_created_credential_by_path(
                &temp_path,
                &lexical,
                parent_count,
                &parent_chain,
                created_identity,
                &sid,
            );
            return Err(credential_failure_after_cleanup(
                &root_context,
                primary,
                cleanup,
            ));
        }

        if let Err(publication) = root_context.publish_no_replace(&temp_path, &path) {
            let primary = publication.to_string();
            let cleanup = cleanup_created_credential_by_path(
                &temp_path,
                &lexical,
                parent_count,
                &parent_chain,
                created_identity,
                &sid,
            );
            if cleanup.is_ok() {
                match recover_completed_or_remove_invalid_credential(
                    &root_context,
                    &path,
                    &lexical,
                    parent_count,
                    &parent_chain,
                    &sid,
                ) {
                    Ok(Some(recovered_sha256)) => return Ok(recovered_sha256),
                    Ok(None) => {}
                    Err(recovery) => {
                        return Err(credential_failure_after_cleanup(
                            &root_context,
                            format!("{primary}; completed-final recovery also failed: {recovery}"),
                            cleanup,
                        ));
                    }
                }
            }
            return Err(credential_failure_after_cleanup(
                &root_context,
                primary,
                cleanup,
            ));
        }

        if let Err(primary) = after_publish() {
            let cleanup = cleanup_created_credential_by_path(
                &path,
                &lexical,
                parent_count,
                &parent_chain,
                created_identity,
                &sid,
            );
            return Err(credential_failure_after_cleanup(
                &root_context,
                primary,
                cleanup,
            ));
        }

        let (mut final_file, final_identity) = match open_credential_with_identity(&path, true) {
            Ok(opened) => opened,
            Err(primary) => {
                let cleanup = cleanup_created_credential_by_path(
                    &path,
                    &lexical,
                    parent_count,
                    &parent_chain,
                    created_identity,
                    &sid,
                );
                return Err(credential_failure_after_cleanup(
                    &root_context,
                    primary,
                    cleanup,
                ));
            }
        };
        let final_verification = (|| {
            require_same_windows_identity(
                created_identity,
                final_identity,
                "published credential final",
            )?;
            let mut observed = Zeroizing::new([0_u8; 44]);
            final_file
                .read_exact(&mut observed[..43])
                .map_err(|error| {
                    os_error(
                        "Windows published credential verification read failed",
                        error,
                    )
                })?;
            let extra = final_file.read(&mut observed[43..]).map_err(|error| {
                os_error("Windows published credential trailing read failed", error)
            })?;
            if extra != 0 || observed[..43] != canonical_bytes[..] {
                return Err("Windows published credential bytes differ".into());
            }
            if format!("{:x}", Sha256::digest(&observed[..43])) != expected_sha256 {
                return Err("Windows published credential hash differs".into());
            }
            let _after_parent = rebind_credential_parent(&lexical, parent_count, &parent_chain)?;
            let _after_root = root_context.revalidate_root()?;
            Ok(())
        })();
        match final_verification {
            Ok(()) => Ok(expected_sha256),
            Err(primary) => {
                let cleanup = cleanup_created_credential_with_handle(
                    &path,
                    &lexical,
                    parent_count,
                    &parent_chain,
                    created_identity,
                    &sid,
                    final_file.into_file(),
                );
                Err(credential_failure_after_cleanup(
                    &root_context,
                    primary,
                    cleanup,
                ))
            }
        }
    }

    pub fn provision_worker_credential(
        root: &Path,
        canonical_bytes: &[u8; 43],
    ) -> Result<String, String> {
        provision_worker_credential_inner(
            root,
            canonical_bytes,
            stable_identity,
            || Ok(()),
            || Ok(()),
        )
    }

    pub fn secure_test_cache_root(path: &Path) -> Result<(), String> {
        fixed_drive_lexical(path)?;
        let sid = current_process_sid_string()?;
        let mut directory = open_directory(path, true)
            .map_err(|error| os_error("Windows test cache-root open failed", error))?;
        set_exact_dacl(&mut directory, &sid, WindowsAccessContract::FileAllAccess)
    }

    pub fn secure_test_cache_root_read_only(path: &Path) -> Result<(), String> {
        fixed_drive_lexical(path)?;
        let sid = current_process_sid_string()?;
        let mut directory = open_directory(path, true)
            .map_err(|error| os_error("Windows test cache-root open failed", error))?;
        set_exact_dacl(
            &mut directory,
            &sid,
            WindowsAccessContract::FileReadSynchronize,
        )
    }

    pub fn secure_test_credential(path: &Path) -> Result<(), String> {
        fixed_drive_lexical(path)?;
        let sid = current_process_sid_string()?;
        let mut file = open_exclusive_regular(path, true)
            .map_err(|error| os_error("Windows test credential open failed", error))?;
        set_exact_dacl(&mut file, &sid, WindowsAccessContract::FileReadSynchronize)
    }

    #[cfg(test)]
    mod tests {
        use std::fs::OpenOptions;
        use std::io::{Read, Write};

        use crate::windows_worker_fs::open_credential;

        use super::*;

        fn secure_path(path: &Path, kind: WindowsNodeKind, access: WindowsAccessContract) {
            let sid = current_process_sid_string().unwrap();
            let mut file = match kind {
                WindowsNodeKind::File => open_exclusive_regular(path, true).unwrap(),
                WindowsNodeKind::Directory => open_directory(path, true).unwrap(),
            };
            set_exact_dacl(&mut file, &sid, access).unwrap();
        }

        fn write_new(path: &Path, bytes: &[u8]) {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .unwrap();
            file.write_all(bytes).unwrap();
            file.sync_all().unwrap();
        }

        #[test]
        fn distributed_mining_windows_endpoint_provisioning_real_filesystem_contract() {
            let parent = tempfile::tempdir().unwrap();
            let absent = parent.path().join("absent-root");
            assert!(seal_worker_root(&absent).is_err());
            assert!(!absent.exists());

            let root = parent.path().join("worker-root");
            std::fs::create_dir(&root).unwrap();
            let mut context = seal_worker_root(&root).unwrap();
            let expected_guards = fixed_drive_lexical(&root).unwrap().members.len() + 1;
            assert_eq!(context.retained_guard_count(), expected_guards);
            let control = root.join("control");
            std::fs::create_dir(&control).unwrap();
            context.admit_existing_directory(&control).unwrap();
            assert_eq!(context.retained_guard_count(), expected_guards + 1);
            context.admit_existing_directory(&control).unwrap();
            assert_eq!(context.retained_guard_count(), expected_guards + 1);
            assert!(
                context
                    .admit_existing_directory(&control.join("nested"))
                    .unwrap_err()
                    .contains("direct root child")
            );
            let second = WindowsCacheContext::open(&root).unwrap();
            assert!(context.same_physical_root(&second).unwrap());
            secure_test_cache_root(&control).unwrap();
            let nested = WindowsCacheContext::open(&control).unwrap();
            assert!(context.roots_overlap(&nested).unwrap());
            drop(context);
            drop(second);
            drop(nested);

            let other_root = parent.path().join("other-worker-root");
            std::fs::create_dir(&other_root).unwrap();
            let other = seal_worker_root(&other_root).unwrap();
            let root_context = WindowsCacheContext::open(&root).unwrap();
            assert!(!root_context.same_physical_root(&other).unwrap());
            drop(root_context);
            drop(other);

            let nonempty = parent.path().join("nonempty-root");
            std::fs::create_dir(&nonempty).unwrap();
            write_new(&nonempty.join("owned-entry"), b"existing bytes");
            let error = match seal_worker_root(&nonempty) {
                Ok(_) => panic!("nonempty Windows worker root was admitted"),
                Err(error) => error,
            };
            assert!(error.contains("not empty"));
            assert_eq!(
                std::fs::read(nonempty.join("owned-entry")).unwrap(),
                b"existing bytes"
            );

            let canonical = [b'A'; 43];
            let credential = root.join("credential");
            assert_eq!(
                provision_worker_credential(&root, &canonical).unwrap(),
                "0f007385b6f9d4b7eeb2748605afe1a984a0a3bfa3f014d09e2a784ce9e5cd1a"
            );
            let mut admitted = open_credential(&credential).unwrap();
            let mut observed = Zeroizing::new(Vec::new());
            admitted.read_to_end(&mut observed).unwrap();
            assert_eq!(observed.as_slice(), canonical);
            drop(admitted);
            let different_canonical = [b'E'; 43];
            assert_eq!(
                provision_worker_credential(&root, &different_canonical).unwrap(),
                "0f007385b6f9d4b7eeb2748605afe1a984a0a3bfa3f014d09e2a784ce9e5cd1a"
            );
            assert_eq!(std::fs::read(&credential).unwrap(), canonical);
            let recovery_link = root.join("credential-recovery-link");
            std::fs::hard_link(&credential, &recovery_link).unwrap();
            assert!(
                provision_worker_credential(&root, &different_canonical)
                    .unwrap_err()
                    .contains("exactly one link")
            );
            assert!(credential.exists());
            assert!(recovery_link.exists());
            std::fs::remove_file(recovery_link).unwrap();
            assert_eq!(
                provision_worker_credential(&root, &different_canonical).unwrap(),
                "0f007385b6f9d4b7eeb2748605afe1a984a0a3bfa3f014d09e2a784ce9e5cd1a"
            );
            secure_path(
                &credential,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&credential).unwrap();

            let stale = root.join(".credential-00000000000000000000000000000000.tmp");
            write_new(&stale, b"partial secret");
            let stale_error = provision_worker_credential(&root, &canonical).unwrap_err();
            assert!(stale_error.contains("exact approved protected current-user grant"));
            assert!(stale.exists());
            provision_worker_credential(&root, &canonical).unwrap();
            assert!(!stale.exists());
            assert_eq!(std::fs::read(&credential).unwrap(), canonical);
            secure_path(
                &credential,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&credential).unwrap();

            write_new(&credential, b"invalid legacy credential");
            let invalid_error = provision_worker_credential(&root, &canonical).unwrap_err();
            assert!(invalid_error.contains("exact approved protected current-user grant"));
            assert_eq!(
                std::fs::read(&credential).unwrap(),
                b"invalid legacy credential"
            );
            provision_worker_credential(&root, &canonical).unwrap();
            assert_eq!(std::fs::read(&credential).unwrap(), canonical);
            secure_path(
                &credential,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&credential).unwrap();

            let cleanup = root.join("credential");
            let cleanup_error = provision_worker_credential_inner(
                &root,
                &canonical,
                stable_identity,
                || Err("injected post-sync verification failure".into()),
                || Ok(()),
            )
            .unwrap_err();
            assert!(cleanup_error.contains("injected post-sync"));
            assert!(!cleanup.exists());
            provision_worker_credential(&root, &canonical).unwrap();
            secure_path(
                &cleanup,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&cleanup).unwrap();

            let identity_failure = root.join("credential");
            let identity_error = provision_worker_credential_inner(
                &root,
                &canonical,
                |_| Err("injected stable identity failure".into()),
                || Ok(()),
                || Ok(()),
            )
            .unwrap_err();
            assert!(identity_error.contains("injected stable identity failure"));
            assert!(!identity_failure.exists());
            let preserved_identity_failure = std::fs::read_dir(&root)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .find(|name| is_windows_credential_temp_name(name))
                .unwrap();
            assert!(root.join(&preserved_identity_failure).exists());
            provision_worker_credential(&root, &canonical).unwrap();
            assert!(!root.join(preserved_identity_failure).exists());
            secure_path(
                &identity_failure,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&identity_failure).unwrap();

            let publish_error = provision_worker_credential_inner(
                &root,
                &canonical,
                stable_identity,
                || Ok(()),
                || Err("injected lost-ack boundary failure".into()),
            )
            .unwrap_err();
            assert!(publish_error.contains("injected lost-ack boundary failure"));
            assert!(!credential.exists());
            provision_worker_credential(&root, &canonical).unwrap();
            secure_path(
                &credential,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&credential).unwrap();

            let mut noncanonical = canonical;
            noncanonical[42] = b'B';
            assert!(provision_worker_credential(&root, &noncanonical).is_err());
            assert!(!root.join("credential").exists());

            let unsealed_root = parent.path().join("unsealed-credential-root");
            std::fs::create_dir(&unsealed_root).unwrap();
            assert!(provision_worker_credential(&unsealed_root, &canonical).is_err());
            assert!(!unsealed_root.join("credential").exists());
        }

        #[test]
        fn distributed_mining_windows_credential_cleanup_preserves_unadmitted_objects() {
            fn cleanup_stale(path: &Path, sid: &str, wrong_volume: bool) -> Result<(), String> {
                let lexical = fixed_drive_lexical(path)?;
                let parent_count = lexical
                    .members
                    .len()
                    .checked_sub(1)
                    .ok_or_else(|| "test credential path has no parent".to_string())?;
                let mut parent_chain = open_directory_chain_parts(&lexical, parent_count)?;
                if wrong_volume {
                    parent_chain.identity.volume_serial = parent_chain
                        .identity
                        .volume_serial
                        .checked_add(1)
                        .ok_or_else(|| "test volume identity overflowed".to_string())?;
                }
                let file = open_exclusive_regular(path, true)
                    .map_err(|error| os_error("test cleanup admission failed", error))?;
                cleanup_identity_unavailable_credential(
                    path,
                    &lexical,
                    parent_count,
                    &parent_chain,
                    file,
                    sid,
                )
            }

            let parent = tempfile::tempdir().unwrap();
            let root = parent.path().join("worker-root");
            std::fs::create_dir(&root).unwrap();
            let context = seal_worker_root(&root).unwrap();
            let sid = current_process_sid_string().unwrap();

            let wrong_acl = root.join(".credential-00000000000000000000000000000001.tmp");
            write_new(&wrong_acl, b"wrong acl");
            assert!(
                cleanup_stale(&wrong_acl, &sid, false)
                    .unwrap_err()
                    .contains("exact approved protected current-user grant")
            );
            assert!(wrong_acl.exists());
            assert!(open_credential(&wrong_acl).is_ok());

            let hardlink = root.join(".credential-00000000000000000000000000000002.tmp");
            let hardlink_alias = root.join("hardlink-alias");
            write_new(&hardlink, b"hardlink");
            secure_path(
                &hardlink,
                WindowsNodeKind::File,
                WindowsAccessContract::FileReadSynchronize,
            );
            std::fs::hard_link(&hardlink, &hardlink_alias).unwrap();
            assert!(
                cleanup_stale(&hardlink, &sid, false)
                    .unwrap_err()
                    .contains("exactly one link")
            );
            assert!(hardlink.exists());
            assert!(hardlink_alias.exists());

            let wrong_owner = root.join(".credential-00000000000000000000000000000003.tmp");
            write_new(&wrong_owner, b"wrong owner");
            secure_path(
                &wrong_owner,
                WindowsNodeKind::File,
                WindowsAccessContract::FileReadSynchronize,
            );
            assert!(
                cleanup_stale(&wrong_owner, "S-1-5-18", false)
                    .unwrap_err()
                    .contains("owner is not the process-token user SID")
            );
            assert!(wrong_owner.exists());

            let wrong_volume = root.join(".credential-00000000000000000000000000000004.tmp");
            write_new(&wrong_volume, b"wrong volume");
            secure_path(
                &wrong_volume,
                WindowsNodeKind::File,
                WindowsAccessContract::FileReadSynchronize,
            );
            assert!(
                cleanup_stale(&wrong_volume, &sid, true)
                    .unwrap_err()
                    .contains("crosses the admitted cache volume")
            );
            assert!(wrong_volume.exists());

            let reparse_target = parent.path().join("reparse-target");
            write_new(&reparse_target, b"reparse target");
            let reparse = root.join(".credential-00000000000000000000000000000005.tmp");
            std::os::windows::fs::symlink_file(&reparse_target, &reparse).unwrap();
            assert!(
                cleanup_stale(&reparse, &sid, false)
                    .unwrap_err()
                    .contains("reparse points are unsupported")
            );
            assert!(reparse.exists());
            assert_eq!(std::fs::read(&reparse_target).unwrap(), b"reparse target");

            drop(context);
            std::fs::remove_file(&reparse).unwrap();
            secure_path(
                &wrong_volume,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&wrong_volume).unwrap();
            secure_path(
                &wrong_owner,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&wrong_owner).unwrap();
            std::fs::remove_file(&hardlink_alias).unwrap();
            secure_path(
                &hardlink,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&hardlink).unwrap();
            secure_path(
                &wrong_acl,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            std::fs::remove_file(&wrong_acl).unwrap();
        }

        #[test]
        fn distributed_mining_windows_executable_pe_shape_contract() {
            let root = tempfile::tempdir().unwrap();
            let malformed_executable = root.path().join("malformed.exe");
            write_new(&malformed_executable, &[0_u8; 64]);
            assert!(
                open_stable_executable_input(&malformed_executable, 64)
                    .unwrap_err()
                    .contains("MZ signature")
            );

            let executable = root.path().join("alfars-worker.exe");
            std::fs::copy(std::env::current_exe().unwrap(), &executable).unwrap();
            let mut executable_input =
                open_stable_executable_input(&executable, 512 * 1024 * 1024).unwrap();
            let first = executable_input.sha256().unwrap();
            executable_input.revalidate().unwrap();
            assert_eq!(executable_input.sha256().unwrap(), first);
        }
    }
}

#[cfg(windows)]
pub use platform::{
    inspect_pe_shape, open_stable_executable_input, provision_worker_credential, seal_worker_root,
    secure_test_cache_root, secure_test_cache_root_read_only, secure_test_credential,
};

#[cfg(test)]
mod tests {
    use crate::windows_worker_fs::WindowsPathKind;

    use super::*;

    fn exact_facts() -> WindowsObjectFacts {
        WindowsObjectFacts {
            path_kind: WindowsPathKind::FixedLocalDrive,
            node_kind: WindowsNodeKind::File,
            reparse_point: false,
            link_count: Some(1),
            volume_serial: Some(17),
            file_index: Some(23),
            owner_sid: Some("S-1-5-21-7".into()),
            dacl_sddl: Some("D:P(A;;FR;;;S-1-5-21-7)".into()),
        }
    }

    #[test]
    fn distributed_mining_windows_credential_deletion_admission_is_closed() {
        let identity = WindowsFileIdentity {
            volume_serial: 17,
            file_index: 23,
        };
        assert_eq!(
            validate_windows_credential_deletion_facts(
                &exact_facts(),
                "S-1-5-21-7",
                17,
                Some(identity),
            )
            .unwrap(),
            (identity, WindowsCredentialDeletionAcl::FileReadSynchronize)
        );
        let mut all_access = exact_facts();
        all_access.dacl_sddl = Some("D:P(A;;FA;;;S-1-5-21-7)".into());
        assert_eq!(
            validate_windows_credential_deletion_facts(
                &all_access,
                "S-1-5-21-7",
                17,
                Some(identity),
            )
            .unwrap(),
            (identity, WindowsCredentialDeletionAcl::FileAllAccess)
        );

        let hostile_mutations: &[fn(&mut WindowsObjectFacts)] = &[
            |facts| facts.path_kind = WindowsPathKind::NetworkOrUnc,
            |facts| facts.node_kind = WindowsNodeKind::Directory,
            |facts| facts.reparse_point = true,
            |facts| facts.link_count = Some(2),
            |facts| facts.volume_serial = Some(18),
            |facts| facts.owner_sid = Some("S-1-5-21-8".into()),
            |facts| facts.dacl_sddl = Some("D:P(A;;FW;;;S-1-5-21-7)".into()),
            |facts| facts.dacl_sddl = Some("D:(A;;FA;;;S-1-5-21-7)".into()),
        ];
        for mutate in hostile_mutations {
            let mut facts = exact_facts();
            mutate(&mut facts);
            assert!(
                validate_windows_credential_deletion_facts(
                    &facts,
                    "S-1-5-21-7",
                    17,
                    Some(identity),
                )
                .is_err()
            );
        }
        assert!(
            validate_windows_credential_deletion_facts(
                &exact_facts(),
                "S-1-5-21-7",
                17,
                Some(WindowsFileIdentity {
                    volume_serial: 17,
                    file_index: 24,
                }),
            )
            .is_err()
        );
    }

    #[test]
    fn distributed_mining_windows_filesystem_rejects_every_raw_ace_flag() {
        let identity = WindowsFileIdentity {
            volume_serial: 17,
            file_index: 23,
        };
        for flag in ["OI", "CI", "NP", "IO", "ID", "SA", "FA", "TP", "CR"] {
            let mut facts = exact_facts();
            facts.dacl_sddl = Some(format!("D:P(A;{flag};FR;;;S-1-5-21-7)"));
            assert!(
                validate_windows_credential_deletion_facts(
                    &facts,
                    "S-1-5-21-7",
                    17,
                    Some(identity),
                )
                .is_err(),
                "unexpectedly admitted {flag}"
            );
        }
    }

    #[test]
    fn distributed_mining_windows_credential_bytes_are_canonical_base64url() {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        const CANONICAL_TAILS: &[u8; 16] = b"AEIMQUYcgkosw048";

        for final_byte in CANONICAL_TAILS {
            let mut credential = [b'A'; 43];
            credential[42] = *final_byte;
            validate_windows_credential_canonical_bytes(&credential).unwrap();
        }

        assert!(validate_windows_credential_canonical_bytes(&[b'A'; 42]).is_err());
        assert!(validate_windows_credential_canonical_bytes(&[b'A'; 44]).is_err());
        for invalid in [b'=', b'+', b'/', b' ', 0, 0x7f] {
            let mut credential = [b'A'; 43];
            credential[20] = invalid;
            assert!(validate_windows_credential_canonical_bytes(&credential).is_err());
        }
        for canonical_tail in CANONICAL_TAILS {
            let index = usize::from(base64url_index(*canonical_tail).unwrap());
            for adjacent in [index.checked_sub(1), (index < 63).then_some(index + 1)]
                .into_iter()
                .flatten()
            {
                let mut credential = [b'A'; 43];
                credential[42] = ALPHABET[adjacent];
                assert!(
                    validate_windows_credential_canonical_bytes(&credential).is_err(),
                    "unexpectedly accepted adjacent tail {}",
                    char::from(ALPHABET[adjacent])
                );
            }
        }
    }

    #[test]
    fn distributed_mining_windows_credential_temp_name_is_closed() {
        assert!(is_windows_credential_temp_name(
            ".credential-0123456789abcdef0123456789abcdef.tmp"
        ));
        for invalid in [
            "credential-0123456789abcdef0123456789abcdef.tmp",
            ".credential-0123456789ABCDEF0123456789ABCDEF.tmp",
            ".credential-0123456789abcdef0123456789abcdeg.tmp",
            ".credential-0123456789abcdef0123456789abcdef.part",
            ".credential-0123456789abcdef.tmp",
            ".credential-0123456789abcdef0123456789abcé.tmp",
        ] {
            assert!(!is_windows_credential_temp_name(invalid));
        }
    }
}
