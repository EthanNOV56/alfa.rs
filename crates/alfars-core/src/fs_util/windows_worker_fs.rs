//! Closed Windows filesystem predicate for the reconstructible worker cache.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowsPathKind {
    FixedLocalDrive,
    NetworkOrUnc,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowsNodeKind {
    File,
    Directory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowsAccessContract {
    FileAllAccess,
    FileReadSynchronize,
}

#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowsCredentialDeletionAcl {
    FileAllAccess,
    FileReadSynchronize,
}

impl WindowsAccessContract {
    fn sddl_right(self) -> &'static str {
        match self {
            Self::FileAllAccess => "FA",
            Self::FileReadSynchronize => "FR",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowsLexicalPath {
    drive: u8,
    members: Vec<String>,
}

fn reserved_dos_basename(member: &str) -> bool {
    let stem = member
        .split('.')
        .next()
        .unwrap_or(member)
        .trim_end_matches([' ', '.'])
        .to_ascii_uppercase();
    matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CLOCK$" | "CONIN$" | "CONOUT$"
    ) || stem
        .strip_prefix("COM")
        .or_else(|| stem.strip_prefix("LPT"))
        .is_some_and(|suffix| {
            matches!(
                suffix,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        })
}

pub fn parse_windows_fixed_path_text(value: &str) -> Result<WindowsLexicalPath, String> {
    let bytes = value.as_bytes();
    if bytes.len() < 4 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' || bytes[2] != b'\\' {
        return Err("Windows worker path must use ordinary X:\\name drive syntax".into());
    }
    if value.contains('/') {
        return Err("Windows worker path must not contain forward slashes".into());
    }
    if value.ends_with('\\') {
        return Err("Windows worker path must not have a trailing separator".into());
    }
    let mut members = Vec::new();
    for member in value[3..].split('\\') {
        if member.is_empty() {
            return Err("Windows worker path must not contain duplicate separators".into());
        }
        if matches!(member, "." | "..") {
            return Err("Windows worker path must not contain dot members".into());
        }
        if member.ends_with(['.', ' ']) {
            return Err("Windows worker path member must not end in dot or space".into());
        }
        if member.chars().any(char::is_control)
            || member
                .chars()
                .any(|value| matches!(value, ':' | '<' | '>' | '"' | '|' | '?' | '*'))
        {
            return Err("Windows worker path member contains an unsupported character".into());
        }
        if reserved_dos_basename(member) {
            return Err("Windows worker path contains a reserved DOS device basename".into());
        }
        members.push(member.to_string());
    }
    Ok(WindowsLexicalPath {
        drive: bytes[0].to_ascii_uppercase(),
        members,
    })
}

#[cfg(any(windows, test))]
fn strict_descendant(root: &WindowsLexicalPath, member: &WindowsLexicalPath) -> bool {
    root.drive == member.drive
        && member.members.len() > root.members.len()
        && root
            .members
            .iter()
            .zip(&member.members)
            .all(|(root, member)| root == member)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowsFileIdentity {
    pub volume_serial: u64,
    pub file_index: u64,
}

#[cfg(any(windows, test))]
fn require_same_windows_identity(
    expected: WindowsFileIdentity,
    observed: WindowsFileIdentity,
    stage: &str,
) -> Result<(), String> {
    if expected != observed {
        return Err(format!("{stage}: Windows volume/file identity changed"));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowsObjectFacts {
    pub path_kind: WindowsPathKind,
    pub node_kind: WindowsNodeKind,
    pub reparse_point: bool,
    pub link_count: Option<u64>,
    pub volume_serial: Option<u64>,
    pub file_index: Option<u64>,
    pub owner_sid: Option<String>,
    pub dacl_sddl: Option<String>,
}

#[cfg(windows)]
#[derive(Debug)]
pub struct WindowsPublishError {
    detail: String,
    final_may_be_visible: bool,
}

#[cfg(windows)]
impl WindowsPublishError {
    pub fn final_may_be_visible(&self) -> bool {
        self.final_may_be_visible
    }
}

#[cfg(windows)]
impl std::fmt::Display for WindowsPublishError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

#[cfg(windows)]
#[derive(Debug)]
pub struct WindowsCredentialFile {
    file: std::fs::File,
    before_guards: Vec<std::fs::File>,
    after_guards: Vec<std::fs::File>,
}

#[cfg(windows)]
impl WindowsCredentialFile {
    fn into_file(self) -> std::fs::File {
        self.file
    }
}

#[cfg(windows)]
impl std::io::Read for WindowsCredentialFile {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if self.before_guards.is_empty() || self.after_guards.is_empty() {
            return Err(std::io::Error::other(
                "Windows credential ancestor guards are incomplete",
            ));
        }
        std::io::Read::read(&mut self.file, buffer)
    }
}

pub fn validate_windows_physical_facts(
    facts: &WindowsObjectFacts,
    expected_kind: WindowsNodeKind,
    expected_volume: Option<u64>,
) -> Result<WindowsFileIdentity, String> {
    if facts.path_kind != WindowsPathKind::FixedLocalDrive {
        return Err("path is not on a fixed local drive".into());
    }
    if facts.node_kind != expected_kind {
        return Err("object kind does not match the Windows worker contract".into());
    }
    if facts.reparse_point {
        return Err("reparse points are unsupported".into());
    }
    if facts.link_count != Some(1) {
        return Err("object must have exactly one link".into());
    }
    let volume_serial = facts
        .volume_serial
        .ok_or_else(|| "filesystem did not report a volume identity".to_string())?;
    if expected_volume.is_some_and(|expected| expected != volume_serial) {
        return Err("object crosses the admitted cache volume".into());
    }
    let file_index = facts
        .file_index
        .ok_or_else(|| "filesystem did not report a file identity".to_string())?;
    Ok(WindowsFileIdentity {
        volume_serial,
        file_index,
    })
}

pub fn validate_windows_object_facts(
    facts: &WindowsObjectFacts,
    expected_kind: WindowsNodeKind,
    expected_access: WindowsAccessContract,
    expected_sid: &str,
    expected_volume: Option<u64>,
) -> Result<WindowsFileIdentity, String> {
    let expected_sddl = format!("D:P(A;;{};;;{expected_sid})", expected_access.sddl_right());
    validate_windows_object_facts_with_sddl(
        facts,
        expected_kind,
        expected_sid,
        &expected_sddl,
        expected_volume,
    )
}

fn validate_windows_object_facts_with_sddl(
    facts: &WindowsObjectFacts,
    expected_kind: WindowsNodeKind,
    expected_sid: &str,
    expected_sddl: &str,
    expected_volume: Option<u64>,
) -> Result<WindowsFileIdentity, String> {
    let identity = validate_windows_physical_facts(facts, expected_kind, expected_volume)?;
    if facts.owner_sid.as_deref() != Some(expected_sid) {
        return Err("object owner is not the process-token user SID".into());
    }
    if facts.dacl_sddl.as_deref() != Some(expected_sddl) {
        return Err("object DACL is not the exact protected current-user grant".into());
    }
    Ok(identity)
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
    use std::collections::BTreeMap;
    use std::fs::{File, OpenOptions, ReadDir};
    use std::io::{self, Read, Seek, SeekFrom, Write};
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    use windows_permissions::constants::{SeObjectType, SecurityInformation};
    use windows_permissions::{LocalBox, SecurityDescriptor, Sid, wrappers};

    use rand::RngCore;
    use sha2::{Digest, Sha256};
    use zeroize::Zeroizing;

    use super::{
        WindowsAccessContract, WindowsCredentialDeletionAcl, WindowsCredentialFile,
        WindowsFileIdentity, WindowsLexicalPath, WindowsNodeKind, WindowsObjectFacts,
        WindowsPathKind, WindowsPublishError, is_windows_credential_temp_name,
        parse_windows_fixed_path_text, require_same_windows_identity, strict_descendant,
        validate_windows_credential_canonical_bytes, validate_windows_credential_deletion_facts,
        validate_windows_physical_facts,
    };

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const READ_CONTROL: u32 = 0x0002_0000;
    const DELETE: u32 = 0x0001_0000;
    const WRITE_DAC: u32 = 0x0004_0000;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_READ_WRITE: u32 = 0x0000_0003;
    const MAX_RETAINED_DIRECTORIES: usize = 4_096;
    const MAX_REGISTERED_TEMPS: usize = 4_096;
    const MAX_CREDENTIAL_ROOT_ENTRIES: usize = 4_096;
    const MAX_CREDENTIAL_TEMP_ATTEMPTS: usize = 16;

    fn os_error(stage: &str, error: impl std::fmt::Display) -> String {
        format!("{stage}: {error}")
    }

    fn combine_errors(primary: String, cleanup: String) -> String {
        format!("{primary}; cleanup/revalidation also failed: {cleanup}")
    }

    fn sid_string(sid: &Sid) -> Result<String, String> {
        wrappers::ConvertSidToStringSid(sid)
            .map_err(|error| os_error("Windows SID conversion failed", error))?
            .into_string()
            .map_err(|_| "Windows returned a non-Unicode SID".to_string())
    }

    fn current_process_sid_string() -> Result<String, String> {
        let sid = windows_permissions::utilities::current_process_sid()
            .map_err(|error| os_error("current process-token SID lookup failed", error))?;
        sid_string(&sid)
    }

    fn drive_root(lexical: &WindowsLexicalPath) -> String {
        format!("{}:\\", char::from(lexical.drive))
    }

    fn fixed_drive_lexical(path: &Path) -> Result<WindowsLexicalPath, String> {
        let value = path
            .to_str()
            .ok_or_else(|| "Windows worker paths must be Unicode".to_string())?;
        let lexical = parse_windows_fixed_path_text(value)?;
        let root = drive_root(&lexical);
        let drive_type = winsafe::GetDriveType(Some(&root));
        if drive_type == winsafe::co::DRIVE::REMOTE {
            return Err("UNC and network roots are unsupported".into());
        }
        if drive_type != winsafe::co::DRIVE::FIXED {
            return Err("Windows worker path is not on a fixed local drive".into());
        }
        Ok(lexical)
    }

    fn open_directory(path: &Path, write_dacl: bool) -> io::Result<File> {
        let mut options = OpenOptions::new();
        let mut access = READ_CONTROL | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
        if write_dacl {
            access |= WRITE_DAC;
        }
        options
            .read(true)
            .access_mode(access)
            .share_mode(FILE_SHARE_READ_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT);
        options.open(path)
    }

    fn open_sealing_directory(path: &Path) -> io::Result<File> {
        let mut options = OpenOptions::new();
        options
            .read(true)
            .access_mode(READ_CONTROL | WRITE_DAC | FILE_READ_ATTRIBUTES | SYNCHRONIZE)
            .share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT);
        options.open(path)
    }

    fn open_directory_delete_on_close(path: &Path) -> io::Result<File> {
        let mut options = OpenOptions::new();
        options
            .read(true)
            .access_mode(READ_CONTROL | DELETE | FILE_READ_ATTRIBUTES | SYNCHRONIZE)
            .share_mode(0)
            .custom_flags(
                FILE_FLAG_BACKUP_SEMANTICS
                    | FILE_FLAG_OPEN_REPARSE_POINT
                    | FILE_FLAG_DELETE_ON_CLOSE,
            );
        options.open(path)
    }

    fn open_immutable(path: &Path) -> io::Result<File> {
        let mut options = OpenOptions::new();
        options
            .read(true)
            .access_mode(GENERIC_READ)
            .share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        options.open(path)
    }

    fn open_exclusive_regular(path: &Path, write_dacl: bool) -> io::Result<File> {
        let mut options = OpenOptions::new();
        let mut access = GENERIC_READ;
        if write_dacl {
            access |= WRITE_DAC;
        }
        options
            .read(true)
            .access_mode(access)
            .share_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        options.open(path)
    }

    fn open_delete_on_close(path: &Path) -> io::Result<File> {
        let mut options = OpenOptions::new();
        options
            .read(true)
            .access_mode(GENERIC_READ | DELETE)
            .share_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_DELETE_ON_CLOSE);
        options.open(path)
    }

    fn create_regular(path: &Path) -> io::Result<File> {
        let mut options = OpenOptions::new();
        options
            .create_new(true)
            .read(true)
            .write(true)
            .access_mode(GENERIC_READ | GENERIC_WRITE | READ_CONTROL)
            .share_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        options.open(path)
    }

    fn create_credential(path: &Path) -> io::Result<File> {
        let mut options = OpenOptions::new();
        options
            .create_new(true)
            .read(true)
            .write(true)
            .access_mode(GENERIC_READ | GENERIC_WRITE | READ_CONTROL | WRITE_DAC | SYNCHRONIZE)
            .share_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        options.open(path)
    }

    fn stable_identity(file: &File) -> Result<(WindowsFileIdentity, u64), String> {
        let cap_file = cap_std::fs::File::from_std(
            file.try_clone()
                .map_err(|error| os_error("Windows handle clone failed", error))?,
        );
        let metadata = cap_file
            .metadata()
            .map_err(|error| os_error("Windows by-handle metadata failed", error))?;
        Ok((
            WindowsFileIdentity {
                volume_serial: cap_fs_ext::MetadataExt::dev(&metadata),
                file_index: cap_fs_ext::MetadataExt::ino(&metadata),
            },
            cap_fs_ext::MetadataExt::nlink(&metadata),
        ))
    }

    fn physical_facts(file: &File) -> Result<WindowsObjectFacts, String> {
        let metadata = file
            .metadata()
            .map_err(|error| os_error("Windows object metadata failed", error))?;
        let node_kind = if metadata.is_file() {
            WindowsNodeKind::File
        } else if metadata.is_dir() {
            WindowsNodeKind::Directory
        } else {
            return Err("Windows object is not a regular file or directory".into());
        };
        let (identity, link_count) = stable_identity(file)?;
        Ok(WindowsObjectFacts {
            path_kind: WindowsPathKind::FixedLocalDrive,
            node_kind,
            reparse_point: metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0,
            link_count: Some(link_count),
            volume_serial: Some(identity.volume_serial),
            file_index: Some(identity.file_index),
            owner_sid: None,
            dacl_sddl: None,
        })
    }

    pub fn inspect_physical_object(
        file: &File,
        node_kind: WindowsNodeKind,
        expected_volume: Option<u64>,
    ) -> Result<WindowsFileIdentity, String> {
        validate_windows_physical_facts(&physical_facts(file)?, node_kind, expected_volume)
    }

    fn inspect_owner_sid(file: &File) -> Result<String, String> {
        let sd = wrappers::GetSecurityInfo(
            file,
            SeObjectType::SE_FILE_OBJECT,
            SecurityInformation::Owner,
        )
        .map_err(|error| os_error("Windows object owner query failed", error))?;
        sd.owner()
            .ok_or_else(|| "Windows object has no owner SID".to_string())
            .and_then(sid_string)
    }

    fn dacl_sddl(sd: &SecurityDescriptor) -> Result<String, String> {
        wrappers::ConvertSecurityDescriptorToStringSecurityDescriptor(sd, SecurityInformation::Dacl)
            .map_err(|error| os_error("Windows DACL SDDL conversion failed", error))?
            .into_string()
            .map_err(|_| "Windows returned non-Unicode DACL SDDL".to_string())
    }

    fn credential_deletion_facts(file: &File) -> Result<WindowsObjectFacts, String> {
        let mut facts = physical_facts(file)?;
        let sd = wrappers::GetSecurityInfo(
            file,
            SeObjectType::SE_FILE_OBJECT,
            SecurityInformation::Owner | SecurityInformation::Dacl,
        )
        .map_err(|error| os_error("Windows credential deletion security query failed", error))?;
        facts.owner_sid = sd.owner().map(sid_string).transpose()?;
        facts.dacl_sddl = Some(dacl_sddl(&sd)?);
        Ok(facts)
    }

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

    fn canonical_exact_dacl(sid: &str, access: WindowsAccessContract) -> Result<String, String> {
        let source = format!("D:P(A;;{};;;{sid})", access.sddl_right());
        let sd: LocalBox<SecurityDescriptor> = source
            .parse()
            .map_err(|error| os_error("Windows exact DACL construction failed", error))?;
        dacl_sddl(&sd)
    }

    enum ExactSecurityObservation {
        Exact,
        ProvenInvalid(String),
    }

    fn observe_exact_security(
        file: &File,
        access: WindowsAccessContract,
        expected_sid: &str,
    ) -> Result<ExactSecurityObservation, String> {
        let sd = wrappers::GetSecurityInfo(
            file,
            SeObjectType::SE_FILE_OBJECT,
            SecurityInformation::Owner | SecurityInformation::Dacl,
        )
        .map_err(|error| os_error("Windows object security query failed", error))?;
        let owner = sd.owner().map(sid_string).transpose()?;
        if owner.as_deref() != Some(expected_sid) {
            return Ok(ExactSecurityObservation::ProvenInvalid(
                "object owner is not the process-token user SID".into(),
            ));
        }
        let observed = dacl_sddl(&sd)?;
        let expected = canonical_exact_dacl(expected_sid, access)?;
        if observed != expected {
            return Ok(ExactSecurityObservation::ProvenInvalid(
                "object DACL is not the exact protected current-user grant".into(),
            ));
        }
        Ok(ExactSecurityObservation::Exact)
    }

    fn inspect_exact_security(
        file: &File,
        access: WindowsAccessContract,
        expected_sid: &str,
    ) -> Result<(), String> {
        match observe_exact_security(file, access, expected_sid)? {
            ExactSecurityObservation::Exact => Ok(()),
            ExactSecurityObservation::ProvenInvalid(error) => Err(error),
        }
    }

    fn inspect_protected_object(
        file: &File,
        node_kind: WindowsNodeKind,
        access: WindowsAccessContract,
        expected_sid: &str,
        expected_volume: Option<u64>,
    ) -> Result<WindowsFileIdentity, String> {
        let identity =
            validate_windows_physical_facts(&physical_facts(file)?, node_kind, expected_volume)?;
        inspect_exact_security(file, access, expected_sid)?;
        Ok(identity)
    }

    fn set_exact_dacl(
        file: &mut File,
        sid: &str,
        access: WindowsAccessContract,
    ) -> Result<(), String> {
        let sddl = format!("D:P(A;;{};;;{sid})", access.sddl_right());
        let sd: LocalBox<SecurityDescriptor> = sddl
            .parse()
            .map_err(|error| os_error("Windows exact DACL construction failed", error))?;
        let dacl = sd
            .dacl()
            .ok_or_else(|| "Windows exact DACL construction returned no DACL".to_string())?;
        wrappers::SetSecurityInfo(
            file,
            SeObjectType::SE_FILE_OBJECT,
            SecurityInformation::Dacl | SecurityInformation::ProtectedDacl,
            None,
            None,
            Some(dacl),
            None,
        )
        .map_err(|error| os_error("Windows protected DACL installation failed", error))
    }

    struct DirectoryChain {
        identity: WindowsFileIdentity,
        identities: Vec<WindowsFileIdentity>,
        guards: Vec<File>,
    }

    fn open_directory_chain_parts(
        lexical: &WindowsLexicalPath,
        member_count: usize,
    ) -> Result<DirectoryChain, String> {
        open_directory_chain_parts_with_access(lexical, member_count, false)
    }

    fn open_directory_chain_parts_with_access(
        lexical: &WindowsLexicalPath,
        member_count: usize,
        source_guard: bool,
    ) -> Result<DirectoryChain, String> {
        let open_guard = |path: &Path| {
            if source_guard {
                // Metadata-only directory opens do not enforce the expected
                // delete-sharing exclusion on Windows. GENERIC_READ includes
                // FILE_LIST_DIRECTORY and makes this a sharing guard as well
                // as a retained physical identity. Worker ACL access is unchanged.
                OpenOptions::new()
                    .read(true)
                    .access_mode(GENERIC_READ)
                    .share_mode(FILE_SHARE_READ_WRITE)
                    .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
                    .open(path)
            } else {
                open_directory(path, false)
            }
        };
        let root = drive_root(lexical);
        let drive_type = winsafe::GetDriveType(Some(&root));
        if drive_type == winsafe::co::DRIVE::REMOTE {
            return Err("UNC and network roots are unsupported".into());
        }
        if drive_type != winsafe::co::DRIVE::FIXED {
            return Err("Windows worker path is not on a fixed local drive".into());
        }
        let mut current = PathBuf::from(root);
        let mut directory = open_guard(&current)
            .map_err(|error| os_error("Windows drive-root open failed", error))?;
        let mut identity = inspect_physical_object(&directory, WindowsNodeKind::Directory, None)?;
        let volume = identity.volume_serial;
        let mut identities = vec![identity];
        let mut guards = vec![directory];
        for member in lexical.members.iter().take(member_count) {
            current.push(member);
            directory = open_guard(&current)
                .map_err(|error| os_error("Windows directory-chain open failed", error))?;
            identity =
                inspect_physical_object(&directory, WindowsNodeKind::Directory, Some(volume))?;
            identities.push(identity);
            guards.push(directory);
        }
        Ok(DirectoryChain {
            identity,
            identities,
            guards,
        })
    }

    fn open_directory_chain(path: &Path) -> Result<(WindowsLexicalPath, DirectoryChain), String> {
        let lexical = fixed_drive_lexical(path)?;
        let chain = open_directory_chain_parts(&lexical, lexical.members.len())?;
        Ok((lexical, chain))
    }

    /// Physical source-directory binding; no worker credential ACL is required.
    pub struct WindowsStableDirectory {
        lexical: WindowsLexicalPath,
        chain: DirectoryChain,
    }

    // CR-183a uses borrowed path geometry before any path/String/guard allocation.
    // This is a closed inventory, not a depth-independent workspace allowance.
    #[derive(Debug)]
    pub enum WindowsExecutionError {
        Allocation(crate::resource::AllocationError),
        Capacity(&'static str),
        Io(std::io::Error),
        Filesystem(String),
    }

    impl From<String> for WindowsExecutionError {
        fn from(value: String) -> Self {
            Self::Filesystem(value)
        }
    }

    impl From<&str> for WindowsExecutionError {
        fn from(value: &str) -> Self {
            Self::Filesystem(value.to_owned())
        }
    }

    #[derive(Clone, Copy)]
    pub struct WindowsExecutionPathShape {
        pub path_bytes: usize,
        pub member_count: usize,
        pub member_bytes: usize,
    }

    fn execution_size_add(left: usize, right: usize) -> Result<usize, WindowsExecutionError> {
        left.checked_add(right)
            .ok_or(WindowsExecutionError::Capacity(
                "Windows execution allocation overflow",
            ))
    }

    fn execution_size_mul(left: usize, right: usize) -> Result<usize, WindowsExecutionError> {
        left.checked_mul(right)
            .ok_or(WindowsExecutionError::Capacity(
                "Windows execution allocation overflow",
            ))
    }

    fn execution_charge(
        ledger: &mut crate::resource::AllocationLedger,
        bytes: usize,
    ) -> Result<(), WindowsExecutionError> {
        ledger
            .charge_capacity("execution Windows path owners", bytes)
            .map_err(WindowsExecutionError::Allocation)
    }

    fn execution_rollback(ledger: &mut crate::resource::AllocationLedger, start: usize) {
        ledger.release(ledger.current() - start);
    }

    fn execution_vec<T>(
        ledger: &mut crate::resource::AllocationLedger,
        count: usize,
    ) -> Result<Vec<T>, WindowsExecutionError> {
        let requested = execution_size_mul(count, std::mem::size_of::<T>())?;
        execution_charge(ledger, requested)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| WindowsExecutionError::Capacity("Windows execution reserve failed"))?;
        let actual = execution_size_mul(values.capacity(), std::mem::size_of::<T>())?;
        execution_charge(
            ledger,
            actual
                .checked_sub(requested)
                .ok_or(WindowsExecutionError::Capacity(
                    "Windows execution capacity below request",
                ))?,
        )?;
        Ok(values)
    }

    fn execution_string(
        ledger: &mut crate::resource::AllocationLedger,
        value: &str,
    ) -> Result<String, WindowsExecutionError> {
        execution_charge(ledger, value.len())?;
        let mut output = String::new();
        output.try_reserve_exact(value.len()).map_err(|_| {
            WindowsExecutionError::Capacity("Windows execution string reserve failed")
        })?;
        execution_charge(
            ledger,
            output
                .capacity()
                .checked_sub(value.len())
                .ok_or(WindowsExecutionError::Capacity(
                    "Windows execution string capacity below request",
                ))?,
        )?;
        output.push_str(value);
        Ok(output)
    }

    fn execution_path(
        ledger: &mut crate::resource::AllocationLedger,
        bytes: usize,
    ) -> Result<PathBuf, WindowsExecutionError> {
        execution_charge(
            ledger,
            execution_size_add(std::mem::size_of::<PathBuf>(), bytes)?,
        )?;
        let mut output = PathBuf::new();
        output.try_reserve_exact(bytes).map_err(|_| {
            WindowsExecutionError::Capacity("Windows execution path reserve failed")
        })?;
        execution_charge(
            ledger,
            output
                .capacity()
                .checked_sub(bytes)
                .ok_or(WindowsExecutionError::Capacity(
                    "Windows execution path capacity below request",
                ))?,
        )?;
        Ok(output)
    }

    fn execution_member(member: &str) -> Result<(), WindowsExecutionError> {
        let stem = member
            .split('.')
            .next()
            .unwrap_or(member)
            .trim_end_matches([' ', '.']);
        let reserved = ["CON", "PRN", "AUX", "NUL", "CLOCK$", "CONIN$", "CONOUT$"]
            .iter()
            .any(|value| stem.eq_ignore_ascii_case(value))
            || ((stem.get(..3).is_some_and(|value| {
                value.eq_ignore_ascii_case("COM") || value.eq_ignore_ascii_case("LPT")
            })) && stem.get(3..).is_some_and(|value| {
                matches!(
                    value,
                    "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                )
            }));
        if member.is_empty()
            || matches!(member, "." | "..")
            || member.ends_with(['.', ' '])
            || reserved
            || member.chars().any(|value| {
                value.is_control()
                    || matches!(value, ':' | '<' | '>' | '"' | '|' | '?' | '*' | '/' | '\\')
            })
        {
            return Err("Windows execution path has an unsupported member".into());
        }
        Ok(())
    }

    impl WindowsExecutionPathShape {
        pub fn derive(root: &Path, suffix: &[&str]) -> Result<Self, WindowsExecutionError> {
            let text = root
                .to_str()
                .ok_or_else(|| "Windows execution path must be Unicode".to_string())?;
            let bytes = text.as_bytes();
            if bytes.len() < 3
                || !bytes[0].is_ascii_alphabetic()
                || bytes[1] != b':'
                || bytes[2] != b'\\'
                || text.contains('/')
                || (bytes.len() > 3 && text.ends_with('\\'))
            {
                return Err(
                    "Windows execution path must be an ordinary absolute drive path".into(),
                );
            }
            let mut shape = Self {
                path_bytes: text.len(),
                member_count: 0,
                member_bytes: 0,
            };
            if text.len() > 3 {
                for member in text[3..].split('\\') {
                    execution_member(member)?;
                    shape.member_count = execution_size_add(shape.member_count, 1)?;
                    shape.member_bytes = execution_size_add(shape.member_bytes, member.len())?;
                }
            }
            for member in suffix {
                execution_member(member)?;
                shape.path_bytes = execution_size_add(
                    shape.path_bytes,
                    execution_size_add(usize::from(shape.member_count > 0), member.len())?,
                )?;
                shape.member_count = execution_size_add(shape.member_count, 1)?;
                shape.member_bytes = execution_size_add(shape.member_bytes, member.len())?;
            }
            Ok(shape)
        }

        pub fn native_bytes(self) -> Result<usize, WindowsExecutionError> {
            execution_size_add(execution_size_mul(6, self.path_bytes)?, 1038)
        }

        pub fn directory_owned_bytes(self) -> Result<usize, WindowsExecutionError> {
            execution_size_add(
                std::mem::size_of::<WindowsStableDirectory>(),
                execution_size_add(
                    execution_size_mul(self.member_count, std::mem::size_of::<String>())?,
                    execution_size_add(self.member_bytes, self.chain_heap_bytes()?)?,
                )?,
            )
        }

        fn chain_heap_bytes(self) -> Result<usize, WindowsExecutionError> {
            execution_size_mul(
                execution_size_add(self.member_count, 1)?,
                execution_size_add(
                    std::mem::size_of::<WindowsFileIdentity>(),
                    std::mem::size_of::<File>(),
                )?,
            )
        }

        pub fn rebound_bytes(self) -> Result<usize, WindowsExecutionError> {
            execution_size_add(
                std::mem::size_of::<DirectoryChain>(),
                execution_size_add(
                    self.chain_heap_bytes()?,
                    execution_size_add(
                        std::mem::size_of::<PathBuf>(),
                        execution_size_add(
                            self.path_bytes,
                            execution_size_add(
                                self.native_bytes()?,
                                execution_size_add(std::mem::size_of::<winsafe::WString>(), 8)?,
                            )?,
                        )?,
                    )?,
                )?,
            )
        }
    }

    fn execution_query_scratch_bytes() -> Result<usize, WindowsExecutionError> {
        execution_size_add(
            std::mem::size_of::<winsafe::BY_HANDLE_FILE_INFORMATION>(),
            execution_size_mul(3, std::mem::size_of::<u32>())?,
        )
    }

    pub fn execution_metadata_scratch_bytes() -> Result<usize, WindowsExecutionError> {
        execution_size_add(
            std::mem::size_of::<std::fs::Metadata>(),
            execution_query_scratch_bytes()?,
        )
    }

    pub fn execution_identity_scratch_bytes() -> Result<usize, WindowsExecutionError> {
        let ext_fields = [
            (std::mem::size_of::<u32>(), std::mem::align_of::<u32>()),
            (std::mem::size_of::<u64>(), std::mem::align_of::<u64>()),
            (std::mem::size_of::<u64>(), std::mem::align_of::<u64>()),
            (std::mem::size_of::<u64>(), std::mem::align_of::<u64>()),
            (std::mem::size_of::<u64>(), std::mem::align_of::<u64>()),
            (
                std::mem::size_of::<Option<u32>>(),
                std::mem::align_of::<Option<u32>>(),
            ),
            (
                std::mem::size_of::<Option<u32>>(),
                std::mem::align_of::<Option<u32>>(),
            ),
            (
                std::mem::size_of::<Option<u64>>(),
                std::mem::align_of::<Option<u64>>(),
            ),
        ];
        let alignment = ext_fields.iter().map(|field| field.1).max().unwrap_or(1);
        let ext_size = ext_fields
            .iter()
            .try_fold(0usize, |sum, field| execution_size_add(sum, field.0))?;
        let ext_layout = execution_size_add(
            ext_size,
            execution_size_mul(ext_fields.len(), alignment - 1)?,
        )?;
        [
            execution_size_mul(2, std::mem::size_of::<std::fs::Metadata>())?,
            std::mem::size_of::<cap_std::fs::File>(),
            std::mem::size_of::<cap_std::fs::Metadata>(),
            std::mem::size_of::<WindowsObjectFacts>(),
            std::mem::size_of::<(WindowsFileIdentity, u64)>(),
            ext_layout,
            execution_size_mul(2, std::mem::size_of::<Option<u32>>())?,
            std::mem::size_of::<Option<u64>>(),
            std::mem::size_of::<cap_std::fs::FileType>(),
            std::mem::size_of::<std::fs::FileType>(),
            execution_size_mul(2, execution_query_scratch_bytes()?)?,
        ]
        .into_iter()
        .try_fold(0usize, execution_size_add)
    }

    pub fn execution_inspect_physical_object(
        file: &File,
        node_kind: WindowsNodeKind,
        expected_volume: Option<u64>,
        ledger: &mut crate::resource::AllocationLedger,
    ) -> Result<WindowsFileIdentity, WindowsExecutionError> {
        let scratch = execution_identity_scratch_bytes()?;
        execution_charge(ledger, scratch)?;
        let result = inspect_physical_object(file, node_kind, expected_volume);
        ledger.release(scratch);
        result.map_err(WindowsExecutionError::Filesystem)
    }
    fn execution_chain_owned(chain: &DirectoryChain) -> Result<usize, WindowsExecutionError> {
        execution_size_add(
            std::mem::size_of::<DirectoryChain>(),
            execution_size_add(
                execution_size_mul(
                    chain.identities.capacity(),
                    std::mem::size_of::<WindowsFileIdentity>(),
                )?,
                execution_size_mul(chain.guards.capacity(), std::mem::size_of::<File>())?,
            )?,
        )
    }

    fn execution_open_chain(
        lexical: &WindowsLexicalPath,
        source_guard: bool,
        ledger: &mut crate::resource::AllocationLedger,
    ) -> Result<DirectoryChain, WindowsExecutionError> {
        execution_charge(ledger, std::mem::size_of::<DirectoryChain>())?;
        let count = execution_size_add(lexical.members.len(), 1)?;
        let mut identities = execution_vec(ledger, count)?;
        let mut guards = execution_vec(ledger, count)?;
        let length = lexical.members.iter().try_fold(3usize, |bytes, member| {
            execution_size_add(
                bytes,
                execution_size_add(member.len(), usize::from(bytes > 3))?,
            )
        })?;
        let mut current = execution_path(ledger, length)?;
        let root = [lexical.drive, b':', b'\\'];
        let root = std::str::from_utf8(&root)
            .map_err(|_| "Windows execution drive is invalid".to_string())?;
        let drive_scratch = execution_size_add(std::mem::size_of::<winsafe::WString>(), 8)?;
        execution_charge(ledger, drive_scratch)?;
        let drive_type = winsafe::GetDriveType(Some(root));
        ledger.release(drive_scratch);
        if drive_type != winsafe::co::DRIVE::FIXED {
            return Err("Windows execution path is not a fixed local drive".into());
        }
        current.push(root);
        for index in 0..count {
            if index > 0 {
                current.push(&lexical.members[index - 1]);
            }
            let native = WindowsExecutionPathShape::derive(&current, &[])?.native_bytes()?;
            execution_charge(ledger, native)?;
            let opened = if source_guard {
                OpenOptions::new()
                    .read(true)
                    .access_mode(GENERIC_READ)
                    .share_mode(FILE_SHARE_READ_WRITE)
                    .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
                    .open(&current)
            } else {
                open_directory(&current, false)
            };
            ledger.release(native);
            let file = opened.map_err(WindowsExecutionError::Io)?;
            let volume = identities
                .first()
                .map(|value: &WindowsFileIdentity| value.volume_serial);
            identities.push(execution_inspect_physical_object(
                &file,
                WindowsNodeKind::Directory,
                volume,
                ledger,
            )?);
            guards.push(file);
        }
        let path_owned = execution_size_add(std::mem::size_of::<PathBuf>(), current.capacity())?;
        drop(current);
        ledger.release(path_owned);
        Ok(DirectoryChain {
            identity: *identities.last().expect("drive guard"),
            identities,
            guards,
        })
    }

    impl WindowsStableDirectory {
        pub fn open_execution(
            path: &Path,
            ledger: &mut crate::resource::AllocationLedger,
        ) -> Result<Self, WindowsExecutionError> {
            let start = ledger.current();
            let result: Result<_, WindowsExecutionError> = (|| {
                let shape = WindowsExecutionPathShape::derive(path, &[])?;
                execution_charge(ledger, std::mem::size_of::<Self>())?;
                let text = path.to_str().expect("validated Unicode path");
                let mut members = execution_vec(ledger, shape.member_count)?;
                if text.len() > 3 {
                    for member in text[3..].split('\\') {
                        members.push(execution_string(ledger, member)?);
                    }
                }
                let lexical = WindowsLexicalPath {
                    drive: text.as_bytes()[0].to_ascii_uppercase(),
                    members,
                };
                let chain = execution_open_chain(&lexical, true, ledger)?;
                // The completed chain header moves into Self, already counted.
                ledger.release(std::mem::size_of::<DirectoryChain>());
                let binding = Self { lexical, chain };
                binding.revalidate_execution(ledger)?;
                Ok(binding)
            })();
            if result.is_err() {
                execution_rollback(ledger, start);
            }
            result
        }

        pub fn revalidate_execution(
            &self,
            ledger: &mut crate::resource::AllocationLedger,
        ) -> Result<(), WindowsExecutionError> {
            let start = ledger.current();
            let result: Result<_, WindowsExecutionError> = (|| {
                if self.chain.guards.len() != self.chain.identities.len()
                    || self.chain.guards.len() != self.lexical.members.len() + 1
                {
                    return Err("Windows execution directory has incomplete guards".into());
                }
                for (guard, expected) in self.chain.guards.iter().zip(&self.chain.identities) {
                    let observed = execution_inspect_physical_object(
                        guard,
                        WindowsNodeKind::Directory,
                        Some(self.chain.identity.volume_serial),
                        ledger,
                    )?;
                    require_same_windows_identity(
                        *expected,
                        observed,
                        "execution directory ancestor",
                    )?;
                }
                let rebound = execution_open_chain(&self.lexical, false, ledger)?;
                let matches = rebound.identities == self.chain.identities;
                let owned = execution_chain_owned(&rebound)?;
                drop(rebound);
                ledger.release(owned);
                if !matches {
                    return Err("Windows execution directory path identity changed".into());
                }
                Ok(())
            })();
            if result.is_err() {
                execution_rollback(ledger, start);
            }
            result
        }

        pub fn sync_all_execution(
            &self,
            ledger: &mut crate::resource::AllocationLedger,
        ) -> Result<(), WindowsExecutionError> {
            let start = ledger.current();
            let result: Result<_, WindowsExecutionError> = (|| {
                self.revalidate_execution(ledger)?;
                let length = self
                    .lexical
                    .members
                    .iter()
                    .try_fold(3usize, |bytes, member| {
                        execution_size_add(
                            bytes,
                            execution_size_add(member.len(), usize::from(bytes > 3))?,
                        )
                    })?;
                let mut path = execution_path(ledger, length)?;
                let root = [self.lexical.drive, b':', b'\\'];
                path.push(std::str::from_utf8(&root).expect("ASCII drive"));
                for member in &self.lexical.members {
                    path.push(member);
                }
                let native = WindowsExecutionPathShape::derive(&path, &[])?.native_bytes()?;
                execution_charge(
                    ledger,
                    execution_size_add(native, std::mem::size_of::<File>())?,
                )?;
                let opened = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .access_mode(GENERIC_READ | GENERIC_WRITE)
                    .share_mode(FILE_SHARE_READ_WRITE)
                    .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
                    .open(&path);
                ledger.release(native);
                let directory = opened
                    .map_err(|error| os_error("open execution directory for flush", error))?;
                let observed = execution_inspect_physical_object(
                    &directory,
                    WindowsNodeKind::Directory,
                    Some(self.chain.identity.volume_serial),
                    ledger,
                )?;
                require_same_windows_identity(
                    self.chain.identity,
                    observed,
                    "execution directory flush",
                )?;
                directory
                    .sync_all()
                    .map_err(|error| os_error("flush execution directory", error))?;
                drop(directory);
                ledger.release(std::mem::size_of::<File>());
                let owned = execution_size_add(std::mem::size_of::<PathBuf>(), path.capacity())?;
                drop(path);
                ledger.release(owned);
                self.revalidate_execution(ledger)
            })();
            if result.is_err() {
                execution_rollback(ledger, start);
            }
            result
        }

        pub fn create_all_execution(
            path: &Path,
            ledger: &mut crate::resource::AllocationLedger,
        ) -> Result<Self, WindowsExecutionError> {
            let start = ledger.current();
            let result: Result<_, WindowsExecutionError> = (|| {
                let shape = WindowsExecutionPathShape::derive(path, &[])?;
                let text = path.to_str().expect("validated Unicode path");
                let mut current = execution_path(ledger, shape.path_bytes)?;
                current.push(&text[..3]);
                let mut binding = Self::open_execution(&current, ledger)?;
                if text.len() > 3 {
                    for member in text[3..].split('\\') {
                        binding.revalidate_execution(ledger)?;
                        current.push(member);
                        let native =
                            WindowsExecutionPathShape::derive(&current, &[])?.native_bytes()?;
                        execution_charge(ledger, native)?;
                        let created = std::fs::create_dir(&current);
                        ledger.release(native);
                        let created = match created {
                            Ok(()) => true,
                            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => false,
                            Err(error) => {
                                return Err(os_error("create execution directory", error).into());
                            }
                        };
                        let next = Self::open_execution(&current, ledger)?;
                        if created {
                            binding.sync_all_execution(ledger)?;
                            next.sync_all_execution(ledger)?;
                        }
                        let old = binding.retained_allocation_bytes().map_err(|_| {
                            WindowsExecutionError::Capacity("Windows directory capacity overflow")
                        })?;
                        drop(binding);
                        ledger.release(old);
                        binding = next;
                    }
                }
                let owned = execution_size_add(std::mem::size_of::<PathBuf>(), current.capacity())?;
                drop(current);
                ledger.release(owned);
                Ok(binding)
            })();
            if result.is_err() {
                execution_rollback(ledger, start);
            }
            result
        }
    }

    impl WindowsStableDirectory {
        /// Create missing components while retaining every admitted ancestor.
        /// This does not apply the reconstructible worker cache's ACL policy.
        pub fn create_all(path: &Path) -> Result<Self, String> {
            let lexical = fixed_drive_lexical(path)?;
            if path.exists() {
                return Self::open(path);
            }
            let mut binding = Self {
                chain: open_directory_chain_parts_with_access(&lexical, 0, true)?,
                lexical: WindowsLexicalPath {
                    drive: lexical.drive,
                    members: Vec::new(),
                },
            };
            let mut current = PathBuf::from(drive_root(&lexical));
            for member in lexical.members {
                binding.revalidate()?;
                current.push(&member);
                let created = match std::fs::create_dir(&current) {
                    Ok(()) => true,
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => false,
                    Err(error) => return Err(os_error("create guarded Windows directory", error)),
                };
                let next = Self::open(&current)?;
                if created {
                    binding.sync_all()?;
                    next.sync_all()?;
                }
                binding = next;
            }
            Ok(binding)
        }

        // The caller separately counts an Arc control block, if any. Headers
        // already inline in Self must not be charged twice.
        pub fn retained_allocation_bytes(&self) -> Result<usize, String> {
            let mut bytes = std::mem::size_of::<Self>();
            for (count, width) in [
                (
                    self.lexical.members.capacity(),
                    std::mem::size_of::<String>(),
                ),
                (
                    self.chain.identities.capacity(),
                    std::mem::size_of::<WindowsFileIdentity>(),
                ),
                (self.chain.guards.capacity(), std::mem::size_of::<File>()),
            ] {
                bytes = bytes
                    .checked_add(
                        count
                            .checked_mul(width)
                            .ok_or_else(|| "Windows directory capacity overflow".to_string())?,
                    )
                    .ok_or_else(|| "Windows directory capacity overflow".to_string())?;
            }
            for member in &self.lexical.members {
                bytes = bytes
                    .checked_add(member.capacity())
                    .ok_or_else(|| "Windows directory capacity overflow".to_string())?;
            }
            Ok(bytes)
        }
        pub fn identity(&self) -> WindowsFileIdentity {
            self.chain.identity
        }

        pub fn open(path: &Path) -> Result<Self, String> {
            let lexical = fixed_drive_lexical(path)?;
            let chain =
                open_directory_chain_parts_with_access(&lexical, lexical.members.len(), true)?;
            let binding = Self { lexical, chain };
            binding.revalidate()?;
            Ok(binding)
        }

        pub fn revalidate(&self) -> Result<(), String> {
            if self.chain.guards.len() != self.chain.identities.len()
                || self.chain.guards.len() != self.lexical.members.len() + 1
            {
                return Err("Windows source directory has incomplete ancestor guards".into());
            }
            for (guard, expected) in self.chain.guards.iter().zip(&self.chain.identities) {
                let observed = inspect_physical_object(
                    guard,
                    WindowsNodeKind::Directory,
                    Some(self.chain.identity.volume_serial),
                )?;
                require_same_windows_identity(*expected, observed, "source directory ancestor")?;
            }
            let rebound = open_directory_chain_parts(&self.lexical, self.lexical.members.len())?;
            if rebound.identities != self.chain.identities {
                return Err("Windows source directory path identity changed".into());
            }
            Ok(())
        }

        pub fn volume_serial(&self) -> u64 {
            self.chain.identity.volume_serial
        }

        /// Flush the bound directory through a writable handle. Windows rejects
        /// FlushFileBuffers on the read-only ancestor guards; keep those guards
        /// alive while opening and checking the additional flush handle.
        pub fn sync_all(&self) -> Result<(), String> {
            self.revalidate()?;
            let mut path = PathBuf::from(drive_root(&self.lexical));
            path.extend(&self.lexical.members);
            let directory = OpenOptions::new()
                .read(true)
                .write(true)
                .access_mode(GENERIC_READ | GENERIC_WRITE)
                .share_mode(FILE_SHARE_READ_WRITE)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
                .open(&path)
                .map_err(|error| os_error("open Windows directory for flush", error))?;
            let observed = inspect_physical_object(
                &directory,
                WindowsNodeKind::Directory,
                Some(self.chain.identity.volume_serial),
            )?;
            require_same_windows_identity(self.chain.identity, observed, "directory flush")?;
            directory
                .sync_all()
                .map_err(|error| os_error("flush Windows directory", error))?;
            self.revalidate()
        }
    }

    pub struct WindowsCacheContext {
        root: PathBuf,
        root_lexical: WindowsLexicalPath,
        sid: String,
        root_identity: WindowsFileIdentity,
        ancestor_identities: Vec<WindowsFileIdentity>,
        ancestor_guards: Vec<File>,
        directory_guards: Vec<(PathBuf, File, WindowsFileIdentity)>,
        staged_identities: Mutex<BTreeMap<PathBuf, WindowsFileIdentity>>,
        cleanup_poisoned: AtomicBool,
    }

    impl WindowsCacheContext {
        pub fn open(root: &Path) -> Result<Self, String> {
            let sid = current_process_sid_string()?;
            let (root_lexical, chain) = open_directory_chain(root)?;
            let root_guard = chain
                .guards
                .last()
                .ok_or_else(|| "Windows root directory chain is empty".to_string())?;
            let root_identity = inspect_protected_object(
                root_guard,
                WindowsNodeKind::Directory,
                WindowsAccessContract::FileAllAccess,
                &sid,
                Some(chain.identity.volume_serial),
            )?;
            Ok(Self {
                root: root.to_path_buf(),
                root_lexical,
                sid,
                root_identity,
                ancestor_identities: chain.identities,
                ancestor_guards: chain.guards,
                directory_guards: Vec::new(),
                staged_identities: Mutex::new(BTreeMap::new()),
                cleanup_poisoned: AtomicBool::new(false),
            })
        }

        pub fn cleanup_poisoned(&self) -> bool {
            self.cleanup_poisoned.load(Ordering::Acquire)
        }

        fn ensure_temp_registration_available(&self, path: &Path) -> Result<(), String> {
            let staged = self
                .staged_identities
                .lock()
                .map_err(|_| "Windows staged-identity registry mutex is poisoned".to_string())?;
            if staged.contains_key(path) {
                return Err("Windows cache temp path is already registered".into());
            }
            if staged.len() == MAX_REGISTERED_TEMPS {
                return Err("Windows staged-identity registry reached its fixed cap".into());
            }
            Ok(())
        }

        fn register_temp_identity(
            &self,
            path: &Path,
            identity: WindowsFileIdentity,
        ) -> Result<(), String> {
            let mut staged = self
                .staged_identities
                .lock()
                .map_err(|_| "Windows staged-identity registry mutex is poisoned".to_string())?;
            if staged.len() == MAX_REGISTERED_TEMPS {
                return Err("Windows staged-identity registry reached its fixed cap".into());
            }
            if staged.insert(path.to_path_buf(), identity).is_some() {
                return Err("Windows cache temp path was registered concurrently".into());
            }
            Ok(())
        }

        fn registered_temp_identity(
            &self,
            path: &Path,
        ) -> Result<Option<WindowsFileIdentity>, String> {
            self.staged_identities
                .lock()
                .map_err(|_| "Windows staged-identity registry mutex is poisoned".to_string())
                .map(|staged| staged.get(path).copied())
        }

        fn clear_temp_identity(&self, path: &Path) -> Result<(), String> {
            self.staged_identities
                .lock()
                .map_err(|_| "Windows staged-identity registry mutex is poisoned".to_string())?
                .remove(path);
            Ok(())
        }

        fn poison_preserved_temp(&self, path: &Path, primary: String) -> String {
            self.cleanup_poisoned.store(true, Ordering::Release);
            match self.clear_temp_identity(path) {
                Ok(()) => primary,
                Err(clear) => combine_errors(primary, clear),
            }
        }

        pub fn same_physical_root(&self, other: &Self) -> Result<bool, String> {
            let _self_guards = self.revalidate_root()?;
            let _other_guards = other.revalidate_root()?;
            Ok(self.root_identity == other.root_identity)
        }

        pub fn roots_overlap(&self, other: &Self) -> Result<bool, String> {
            let _self_guards = self.revalidate_root()?;
            let _other_guards = other.revalidate_root()?;
            Ok(self
                .ancestor_identities
                .iter()
                .any(|identity| *identity == other.root_identity)
                || other
                    .ancestor_identities
                    .iter()
                    .any(|identity| *identity == self.root_identity))
        }

        fn require_member(&self, path: &Path) -> Result<WindowsLexicalPath, String> {
            let lexical = fixed_drive_lexical(path)?;
            if !strict_descendant(&self.root_lexical, &lexical) {
                return Err("Windows cache member escapes its admitted root".into());
            }
            Ok(lexical)
        }

        fn revalidate_root(&self) -> Result<Vec<File>, String> {
            if self.ancestor_guards.len() != self.ancestor_identities.len()
                || self.ancestor_guards.is_empty()
            {
                return Err("Windows retained ancestor chain is incomplete".into());
            }
            for (guard, expected) in self.ancestor_guards.iter().zip(&self.ancestor_identities) {
                let observed = inspect_physical_object(
                    guard,
                    WindowsNodeKind::Directory,
                    Some(self.root_identity.volume_serial),
                )?;
                if observed != *expected {
                    return Err("Windows retained ancestor identity changed".into());
                }
            }
            for (path, guard, expected) in &self.directory_guards {
                let observed = inspect_physical_object(
                    guard,
                    WindowsNodeKind::Directory,
                    Some(self.root_identity.volume_serial),
                )?;
                if observed != *expected {
                    return Err("Windows retained cache-directory identity changed".into());
                }
                let rebound = open_directory(path, false).map_err(|error| {
                    os_error("Windows retained cache-directory path rebind failed", error)
                })?;
                let rebound_identity = inspect_physical_object(
                    &rebound,
                    WindowsNodeKind::Directory,
                    Some(self.root_identity.volume_serial),
                )?;
                if rebound_identity != *expected {
                    return Err("Windows retained cache-directory path identity changed".into());
                }
            }
            let (lexical, chain) = open_directory_chain(&self.root)?;
            if lexical != self.root_lexical {
                return Err("Windows cache root lexical identity changed".into());
            }
            if chain.identities != self.ancestor_identities {
                return Err("Windows cache ancestor identity changed".into());
            }
            let root_guard = chain
                .guards
                .last()
                .ok_or_else(|| "Windows root revalidation chain is empty".to_string())?;
            let identity = inspect_protected_object(
                root_guard,
                WindowsNodeKind::Directory,
                WindowsAccessContract::FileAllAccess,
                &self.sid,
                Some(self.root_identity.volume_serial),
            )?;
            if identity != self.root_identity {
                return Err("Windows cache root volume/file identity changed".into());
            }
            Ok(chain.guards)
        }

        fn revalidate_after_error(&self, primary: String) -> String {
            match self.revalidate_root() {
                Ok(_) => primary,
                Err(after) => combine_errors(primary, after),
            }
        }

        fn retain_directory_guard(
            &mut self,
            path: &Path,
            guard: File,
            identity: WindowsFileIdentity,
        ) -> Result<(), String> {
            if let Some((_, _, expected)) = self
                .directory_guards
                .iter()
                .find(|(retained, _, _)| retained == path)
            {
                return require_same_windows_identity(
                    *expected,
                    identity,
                    "retained cache directory",
                );
            }
            if self.directory_guards.len() == MAX_RETAINED_DIRECTORIES {
                return Err("Windows retained cache-directory guard cap was reached".into());
            }
            self.directory_guards
                .push((path.to_path_buf(), guard, identity));
            Ok(())
        }

        fn ensure_directory_guard_available(&self, path: &Path) -> Result<(), String> {
            if self
                .directory_guards
                .iter()
                .any(|(retained, _, _)| retained == path)
            {
                return Ok(());
            }
            if self.directory_guards.len() == MAX_RETAINED_DIRECTORIES {
                return Err("Windows retained cache-directory guard cap was reached".into());
            }
            Ok(())
        }

        pub fn create_or_open_directory(&mut self, path: &Path) -> Result<(), String> {
            self.require_member(path)?;
            let _before = self.revalidate_root()?;
            self.ensure_directory_guard_available(path)?;
            let created = match std::fs::create_dir(path) {
                Ok(()) => true,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => false,
                Err(error) => {
                    return Err(self.revalidate_after_error(os_error(
                        "Windows cache directory creation failed",
                        error,
                    )));
                }
            };
            let result = (|| {
                let directory = open_directory(path, false).map_err(|error| {
                    self.revalidate_after_error(os_error(
                        "Windows cache directory open failed",
                        error,
                    ))
                })?;
                let identity = inspect_physical_object(
                    &directory,
                    WindowsNodeKind::Directory,
                    Some(self.root_identity.volume_serial),
                )
                .map_err(|error| self.revalidate_after_error(error))?;
                let _after = self.revalidate_root()?;
                Ok((directory, identity))
            })();
            match result {
                Ok((directory, identity)) => self.retain_directory_guard(path, directory, identity),
                Err(primary) if created => match self.remove_dir(path) {
                    Ok(()) => Err(primary),
                    Err(cleanup) => Err(combine_errors(primary, cleanup)),
                },
                Err(primary) => Err(primary),
            }
        }

        pub fn admit_existing_directory(&mut self, path: &Path) -> Result<(), String> {
            let lexical = self.require_member(path)?;
            if lexical.members.len() != self.root_lexical.members.len() + 1 {
                return Err(
                    "Windows retained control directory must be a direct root child".into(),
                );
            }
            let _before = self.revalidate_root()?;
            self.ensure_directory_guard_available(path)?;
            let directory = open_directory(path, false).map_err(|error| {
                self.revalidate_after_error(os_error(
                    "Windows existing control-directory open failed",
                    error,
                ))
            })?;
            let identity = inspect_physical_object(
                &directory,
                WindowsNodeKind::Directory,
                Some(self.root_identity.volume_serial),
            )
            .map_err(|error| self.revalidate_after_error(error))?;
            let _after = self.revalidate_root()?;
            self.retain_directory_guard(path, directory, identity)
        }

        fn try_open_with(&self, path: &Path, exclusive: bool) -> Result<Option<File>, String> {
            self.require_member(path)?;
            let _before = self.revalidate_root()?;
            let opened = if exclusive {
                open_exclusive_regular(path, false)
            } else {
                open_immutable(path)
            };
            let file = match opened {
                Ok(file) => file,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    let _after = self.revalidate_root()?;
                    return Ok(None);
                }
                Err(error) => {
                    return Err(self.revalidate_after_error(os_error(
                        "Windows cache file open failed",
                        error,
                    )));
                }
            };
            inspect_physical_object(
                &file,
                WindowsNodeKind::File,
                Some(self.root_identity.volume_serial),
            )
            .map_err(|error| self.revalidate_after_error(error))?;
            let _after = self.revalidate_root()?;
            Ok(Some(file))
        }

        pub fn try_open_file(&self, path: &Path) -> Result<Option<File>, String> {
            self.try_open_with(path, false)
        }

        pub fn open_file(&self, path: &Path) -> Result<File, String> {
            self.try_open_file(path)?
                .ok_or_else(|| "Windows cache file is absent".to_string())
        }

        pub fn open_stale_temp(&self, path: &Path) -> Result<File, String> {
            self.try_open_with(path, true)?
                .ok_or_else(|| "Windows stale cache temp is absent".to_string())
        }

        pub fn create_temp(&self, path: &Path) -> Result<File, String> {
            self.require_member(path)?;
            self.ensure_temp_registration_available(path)?;
            let _before = self.revalidate_root()?;
            let file = match create_regular(path) {
                Ok(file) => file,
                Err(error) => {
                    return Err(self.revalidate_after_error(os_error(
                        "Windows cache temp CREATE_NEW failed",
                        error,
                    )));
                }
            };
            let identity = match inspect_physical_object(
                &file,
                WindowsNodeKind::File,
                Some(self.root_identity.volume_serial),
            ) {
                Ok(identity) => identity,
                Err(primary) => {
                    return Err(self.poison_preserved_temp(
                        path,
                        format!(
                            "{primary}; cleanup poisoned: created temp identity is unavailable and its leaf was retained"
                        ),
                    ));
                }
            };
            if let Err(primary) = self.revalidate_root() {
                return Err(self.poison_preserved_temp(
                    path,
                    format!(
                        "{primary}; cleanup poisoned: created temp was retained after root revalidation failed"
                    ),
                ));
            }
            if let Err(primary) = self.register_temp_identity(path, identity) {
                return Err(self.poison_preserved_temp(
                    path,
                    format!(
                        "{primary}; cleanup poisoned: created temp was retained without a registry entry"
                    ),
                ));
            }
            Ok(file)
        }

        pub fn read_directory(&self, path: &Path) -> Result<ReadDir, String> {
            self.require_member(path)?;
            let _before = self.revalidate_root()?;
            let guard = open_directory(path, false).map_err(|error| {
                self.revalidate_after_error(os_error(
                    "Windows cache scan-directory open failed",
                    error,
                ))
            })?;
            inspect_physical_object(
                &guard,
                WindowsNodeKind::Directory,
                Some(self.root_identity.volume_serial),
            )
            .map_err(|error| self.revalidate_after_error(error))?;
            let directory = std::fs::read_dir(path).map_err(|error| {
                self.revalidate_after_error(os_error("Windows cache directory scan failed", error))
            })?;
            let _after = self.revalidate_root()?;
            drop(guard);
            Ok(directory)
        }

        pub fn remove_file(&self, path: &Path) -> Result<(), String> {
            let result = (|| {
                self.require_member(path)?;
                let _before = self.revalidate_root()?;
                let guard = match open_delete_on_close(path) {
                    Ok(file) => file,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        return Err(self.poison_preserved_temp(
                            path,
                            "cleanup poisoned: cache path is absent but deletion of its registered physical identity is indeterminate"
                                .into(),
                        ));
                    }
                    Err(error) => {
                        return Err(self.revalidate_after_error(os_error(
                            "Windows cache delete-on-close admission failed",
                            error,
                        )));
                    }
                };
                let identity = inspect_physical_object(
                    &guard,
                    WindowsNodeKind::File,
                    Some(self.root_identity.volume_serial),
                )
                .map_err(|primary| {
                    self.poison_preserved_temp(
                        path,
                        format!(
                            "{primary}; cleanup poisoned: the reserved cleanup leaf was marked delete-on-close before validation failed"
                        ),
                    )
                })?;
                if let Some(expected) = self.registered_temp_identity(path)? {
                    if let Err(primary) = require_same_windows_identity(
                        expected,
                        identity,
                        "cache preserved-temp cleanup",
                    ) {
                        return Err(self.poison_preserved_temp(
                            path,
                            format!(
                                "{primary}; cleanup poisoned: the substituted reserved cleanup leaf was marked delete-on-close and the registered identity is indeterminate"
                            ),
                        ));
                    }
                }
                if let Err(primary) = self.revalidate_root() {
                    return Err(self.poison_preserved_temp(
                        path,
                        format!(
                            "{primary}; cleanup poisoned: the reserved cleanup leaf was marked delete-on-close before root revalidation failed"
                        ),
                    ));
                }
                drop(guard);
                if let Err(primary) = self.revalidate_root() {
                    return Err(self.poison_preserved_temp(path, primary));
                }
                match open_exclusive_regular(path, false) {
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        self.clear_temp_identity(path)?;
                        Ok(())
                    }
                    Ok(_) => Err(self.poison_preserved_temp(
                        path,
                        "cleanup poisoned: a replacement leaf appeared after exact handle deletion"
                            .into(),
                    )),
                    Err(error) => Err(self.poison_preserved_temp(
                        path,
                        os_error("Windows cache delete-on-close absence check failed", error),
                    )),
                }
            })();
            if result.is_err() {
                self.cleanup_poisoned.store(true, Ordering::Release);
            }
            result
        }

        fn remove_dir(&self, path: &Path) -> Result<(), String> {
            let result = (|| {
                self.require_member(path)?;
                let _before = self.revalidate_root()?;
                let guard = open_directory_delete_on_close(path).map_err(|error| {
                    self.revalidate_after_error(os_error(
                        "Windows cache directory delete-on-close admission failed",
                        error,
                    ))
                })?;
                inspect_physical_object(
                    &guard,
                    WindowsNodeKind::Directory,
                    Some(self.root_identity.volume_serial),
                )
                .map_err(|error| self.revalidate_after_error(error))?;
                let _bound = self.revalidate_root()?;
                drop(guard);
                let _after = self.revalidate_root()?;
                match open_directory(path, false) {
                    Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
                    Ok(_) => Err(
                        "cleanup poisoned: a directory leaf remains after exact delete-on-close"
                            .into(),
                    ),
                    Err(error) => Err(self.revalidate_after_error(os_error(
                        "Windows directory delete-on-close absence check failed",
                        error,
                    ))),
                }
            })();
            if result.is_err() {
                self.cleanup_poisoned.store(true, Ordering::Release);
            }
            result
        }

        pub fn publish_no_replace(
            &self,
            temp_path: &Path,
            final_path: &Path,
        ) -> Result<(), WindowsPublishError> {
            let (temp_lexical, final_lexical) = self
                .require_member(temp_path)
                .and_then(|temp| {
                    self.require_member(final_path)
                        .map(|final_path| (temp, final_path))
                })
                .map_err(|detail| WindowsPublishError {
                    detail,
                    final_may_be_visible: false,
                })?;
            if temp_lexical.members[..temp_lexical.members.len() - 1]
                != final_lexical.members[..final_lexical.members.len() - 1]
            {
                return Err(WindowsPublishError {
                    detail: "Windows cache publication requires a same-directory temp".into(),
                    final_may_be_visible: false,
                });
            }
            let expected_identity = self
                .registered_temp_identity(temp_path)
                .map_err(|detail| WindowsPublishError {
                    detail,
                    final_may_be_visible: false,
                })?
                .ok_or_else(|| WindowsPublishError {
                    detail: "Windows cache publication rejected an unregistered temp".into(),
                    final_may_be_visible: false,
                })?;
            let temp = self
                .try_open_with(temp_path, true)
                .map_err(|detail| WindowsPublishError {
                    detail,
                    final_may_be_visible: false,
                })?
                .ok_or_else(|| WindowsPublishError {
                    detail: self.poison_preserved_temp(
                        temp_path,
                        "cleanup poisoned: registered temp path is absent before publication and its physical identity is indeterminate"
                            .into(),
                    ),
                    final_may_be_visible: false,
                })?;
            let observed_identity = inspect_physical_object(
                &temp,
                WindowsNodeKind::File,
                Some(self.root_identity.volume_serial),
            )
            .map_err(|detail| WindowsPublishError {
                detail: self.poison_preserved_temp(temp_path, detail),
                final_may_be_visible: false,
            })?;
            if let Err(primary) = require_same_windows_identity(
                expected_identity,
                observed_identity,
                "cache publication registered temp",
            ) {
                return Err(WindowsPublishError {
                    detail: self.poison_preserved_temp(
                        temp_path,
                        format!("{primary}; cleanup poisoned: substituted temp was not modified"),
                    ),
                    final_may_be_visible: false,
                });
            }
            drop(temp);
            let _before = self
                .revalidate_root()
                .map_err(|detail| WindowsPublishError {
                    detail,
                    final_may_be_visible: false,
                })?;
            let temp_text = temp_path.to_str().ok_or_else(|| WindowsPublishError {
                detail: "Windows cache temp path is not Unicode".into(),
                final_may_be_visible: false,
            })?;
            let final_text = final_path.to_str().ok_or_else(|| WindowsPublishError {
                detail: "Windows cache final path is not Unicode".into(),
                final_may_be_visible: false,
            })?;
            if let Err(error) = winsafe::MoveFileEx(
                temp_text,
                Some(final_text),
                winsafe::co::MOVEFILE::WRITE_THROUGH,
            ) {
                let detail = self.revalidate_after_error(os_error(
                    "MoveFileExW(MOVEFILE_WRITE_THROUGH) failed",
                    error,
                ));
                let (final_is_exact, final_is_unknown) = match self.try_open_file(final_path) {
                    Ok(Some(file)) => (
                        inspect_physical_object(
                            &file,
                            WindowsNodeKind::File,
                            Some(expected_identity.volume_serial),
                        )
                        .is_ok_and(|identity| identity == expected_identity),
                        false,
                    ),
                    Ok(None) => (false, false),
                    Err(_) => (false, true),
                };
                let final_may_be_visible = final_is_exact || final_is_unknown;
                let temp_remains_exact = match self.try_open_file(temp_path) {
                    Ok(Some(file)) => inspect_physical_object(
                        &file,
                        WindowsNodeKind::File,
                        Some(expected_identity.volume_serial),
                    )
                    .is_ok_and(|identity| identity == expected_identity),
                    Ok(None) | Err(_) => false,
                };
                let detail = if final_is_exact {
                    match self.clear_temp_identity(temp_path) {
                        Ok(()) => detail,
                        Err(clear) => combine_errors(detail, clear),
                    }
                } else if final_is_unknown {
                    self.poison_preserved_temp(
                        temp_path,
                        combine_errors(
                            detail,
                            "publication final state could not be rebound".into(),
                        ),
                    )
                } else if temp_remains_exact {
                    detail
                } else {
                    self.poison_preserved_temp(
                        temp_path,
                        combine_errors(
                            detail,
                            "registered temp identity is absent from both expected paths".into(),
                        ),
                    )
                };
                return Err(WindowsPublishError {
                    detail,
                    final_may_be_visible,
                });
            }
            if let Err(primary) = self.revalidate_root() {
                return Err(WindowsPublishError {
                    detail: self.poison_preserved_temp(
                        temp_path,
                        format!("Windows cache root changed after publication: {primary}"),
                    ),
                    final_may_be_visible: true,
                });
            }
            let final_file = self
                .try_open_file(final_path)
                .map_err(|detail| WindowsPublishError {
                    detail: self.poison_preserved_temp(
                        temp_path,
                        format!("Windows cache final rebind failed: {detail}"),
                    ),
                    final_may_be_visible: true,
                })?
                .ok_or_else(|| WindowsPublishError {
                    detail: self.poison_preserved_temp(
                        temp_path,
                        "Windows cache final is absent after successful publication".into(),
                    ),
                    final_may_be_visible: true,
                })?;
            let final_identity = inspect_physical_object(
                &final_file,
                WindowsNodeKind::File,
                Some(expected_identity.volume_serial),
            )
            .map_err(|detail| WindowsPublishError {
                detail: self.poison_preserved_temp(temp_path, detail),
                final_may_be_visible: true,
            })?;
            if let Err(primary) = require_same_windows_identity(
                expected_identity,
                final_identity,
                "cache publication final rebind",
            ) {
                return Err(WindowsPublishError {
                    detail: self.poison_preserved_temp(temp_path, primary),
                    final_may_be_visible: true,
                });
            }
            self.clear_temp_identity(temp_path)
                .map_err(|detail| WindowsPublishError {
                    detail,
                    final_may_be_visible: true,
                })
        }

        #[cfg(test)]
        fn retained_guard_count(&self) -> usize {
            self.ancestor_guards.len() + self.directory_guards.len()
        }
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

        Ok(WindowsCacheContext {
            root: root.to_path_buf(),
            root_lexical: lexical,
            sid,
            root_identity,
            ancestor_identities: reopened.identities,
            ancestor_guards: reopened.guards,
            directory_guards: Vec::new(),
            staged_identities: Mutex::new(BTreeMap::new()),
            cleanup_poisoned: AtomicBool::new(false),
        })
    }

    fn rebind_parent(
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        expected: &DirectoryChain,
        subject: &str,
    ) -> Result<DirectoryChain, String> {
        let after = open_directory_chain_parts(lexical, parent_count)?;
        if after.identities != expected.identities {
            return Err(format!(
                "Windows {subject} parent identity changed during operation"
            ));
        }
        Ok(after)
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct WindowsStableMetadata {
        file_attributes: u32,
        creation_time: u64,
        last_write_time: u64,
        length: u64,
    }

    fn stable_metadata(file: &File) -> Result<WindowsStableMetadata, String> {
        let metadata = file
            .metadata()
            .map_err(|error| os_error("Windows stable-input metadata query failed", error))?;
        Ok(WindowsStableMetadata {
            file_attributes: metadata.file_attributes(),
            creation_time: metadata.creation_time(),
            last_write_time: metadata.last_write_time(),
            length: metadata.file_size(),
        })
    }

    fn inspect_pe_shape(file: &mut File, length: u64) -> Result<(), String> {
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
        let pe_offset = u32::from_le_bytes(
            dos_header[0x3c..0x40]
                .try_into()
                .expect("fixed DOS-header range"),
        ) as u64;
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

    fn hash_stable_input_pass(file: &mut File, length: u64) -> Result<String, String> {
        file.seek(SeekFrom::Start(0))
            .map_err(|error| os_error("Windows stable-input hash seek failed", error))?;
        let mut remaining = length;
        let mut buffer = [0_u8; 64 * 1024];
        let mut hasher = Sha256::new();
        while remaining != 0 {
            let requested = usize::try_from(remaining.min(buffer.len() as u64))
                .expect("bounded stable-input read size");
            let read = file
                .read(&mut buffer[..requested])
                .map_err(|error| os_error("Windows stable-input hash read failed", error))?;
            if read == 0 {
                return Err("Windows stable input became shorter during hashing".into());
            }
            hasher.update(&buffer[..read]);
            remaining -= read as u64;
        }
        let mut extra = [0_u8; 1];
        if file
            .read(&mut extra)
            .map_err(|error| os_error("Windows stable-input trailing read failed", error))?
            != 0
        {
            return Err("Windows stable input became longer during hashing".into());
        }
        Ok(format!("{:x}", hasher.finalize()))
    }

    #[derive(Debug)]
    pub struct WindowsStableInput {
        path: PathBuf,
        lexical: WindowsLexicalPath,
        parent_count: usize,
        identity: WindowsFileIdentity,
        metadata: WindowsStableMetadata,
        parent_identities: Vec<WindowsFileIdentity>,
        before_guards: Vec<File>,
        after_guards: Vec<File>,
        file: File,
    }

    impl WindowsStableInput {
        /// Read the admitted byte length and authenticate that same buffer
        /// against separate held-handle passes before releasing the binding.
        pub fn read_bytes(&mut self) -> Result<Vec<u8>, String> {
            self.revalidate()?;
            let length = usize::try_from(self.metadata.length)
                .map_err(|_| "Windows source byte length exceeds addressable memory".to_string())?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(length).map_err(|error| {
                os_error(
                    "Windows source byte allocation exceeds available memory",
                    error,
                )
            })?;
            bytes.resize(length, 0);
            self.file
                .seek(SeekFrom::Start(0))
                .map_err(|error| os_error("Windows source read seek failed", error))?;
            self.file
                .read_exact(&mut bytes)
                .map_err(|error| os_error("Windows source byte read failed", error))?;
            let mut extra = [0_u8; 1];
            if self
                .file
                .read(&mut extra)
                .map_err(|error| os_error("Windows source trailing read failed", error))?
                != 0
            {
                return Err("Windows source length changed during byte read".into());
            }
            if format!("{:x}", Sha256::digest(&bytes)) != self.sha256()? {
                return Err("Windows source bytes differ from held-handle hash passes".into());
            }
            self.revalidate()?;
            Ok(bytes)
        }

        fn revalidate_guard_set(&self, guards: &[File], stage: &str) -> Result<(), String> {
            if guards.len() != self.parent_identities.len() || guards.is_empty() {
                return Err(format!(
                    "Windows stable-input {stage} parent guards are incomplete"
                ));
            }
            for (guard, expected) in guards.iter().zip(&self.parent_identities) {
                let observed = inspect_physical_object(
                    guard,
                    WindowsNodeKind::Directory,
                    Some(self.identity.volume_serial),
                )?;
                require_same_windows_identity(
                    *expected,
                    observed,
                    &format!("stable-input retained {stage} parent"),
                )?;
            }
            Ok(())
        }

        pub fn revalidate(&self) -> Result<(), String> {
            self.revalidate_guard_set(&self.before_guards, "initial")?;
            self.revalidate_guard_set(&self.after_guards, "rebound")?;
            let held_identity = inspect_physical_object(
                &self.file,
                WindowsNodeKind::File,
                Some(self.identity.volume_serial),
            )?;
            require_same_windows_identity(
                self.identity,
                held_identity,
                "stable-input retained handle",
            )?;
            if stable_metadata(&self.file)? != self.metadata {
                return Err("Windows stable-input retained metadata changed".into());
            }
            let rebound = open_directory_chain_parts(&self.lexical, self.parent_count)?;
            if rebound.identities != self.parent_identities {
                return Err("Windows stable-input parent identity changed".into());
            }
            let path_file = open_immutable(&self.path)
                .map_err(|error| os_error("Windows stable-input path rebind failed", error))?;
            let path_identity = inspect_physical_object(
                &path_file,
                WindowsNodeKind::File,
                Some(self.identity.volume_serial),
            )?;
            require_same_windows_identity(
                self.identity,
                path_identity,
                "stable-input path rebind",
            )?;
            if stable_metadata(&path_file)? != self.metadata {
                return Err("Windows stable-input path metadata changed".into());
            }
            Ok(())
        }

        pub fn sha256(&mut self) -> Result<String, String> {
            self.revalidate()?;
            let first = hash_stable_input_pass(&mut self.file, self.metadata.length)?;
            if stable_metadata(&self.file)? != self.metadata {
                return Err("Windows stable-input metadata changed after first hash".into());
            }
            let second = hash_stable_input_pass(&mut self.file, self.metadata.length)?;
            if first != second {
                return Err("Windows stable-input bytes changed between hash passes".into());
            }
            if stable_metadata(&self.file)? != self.metadata {
                return Err("Windows stable-input metadata changed after second hash".into());
            }
            self.revalidate()?;
            Ok(first)
        }
    }

    pub fn open_stable_input(
        path: &Path,
        max_bytes: u64,
        require_executable: bool,
    ) -> Result<WindowsStableInput, String> {
        open_stable_input_inner(path, max_bytes, require_executable, true, false)
    }

    const MAX_SOURCE_BYTES: u64 = 16 * 1024 * 1024;

    /// Source files may be empty, but never exceed 16 MiB. The caller's declared
    /// or observed length can tighten this ceiling, never expand it. Existing
    /// worker input admission retains its own size policy.
    pub fn open_stable_source_input(
        path: &Path,
        max_bytes: u64,
    ) -> Result<WindowsStableInput, String> {
        open_stable_input_inner(path, max_bytes.min(MAX_SOURCE_BYTES), false, false, true)
    }

    fn open_stable_input_inner(
        path: &Path,
        max_bytes: u64,
        require_executable: bool,
        require_nonempty: bool,
        source_guards: bool,
    ) -> Result<WindowsStableInput, String> {
        if max_bytes == 0 && require_nonempty {
            return Err("Windows stable-input size cap must be positive".into());
        }
        let lexical = fixed_drive_lexical(path)?;
        let parent_count = lexical
            .members
            .len()
            .checked_sub(1)
            .ok_or_else(|| "Windows stable-input path has no file member".to_string())?;
        let before = open_directory_chain_parts_with_access(&lexical, parent_count, source_guards)?;
        let mut file = open_immutable(path)
            .map_err(|error| os_error("Windows stable-input open failed", error))?;
        let identity = inspect_physical_object(
            &file,
            WindowsNodeKind::File,
            Some(before.identity.volume_serial),
        )?;
        let metadata = stable_metadata(&file)?;
        if metadata.length == 0 && require_nonempty {
            return Err("Windows stable input must not be empty".into());
        }
        if metadata.length > max_bytes {
            return Err(format!(
                "Windows stable input exceeds the {max_bytes}-byte admission cap"
            ));
        }
        if require_executable {
            inspect_pe_shape(&mut file, metadata.length)?;
        }
        let after = rebind_parent(&lexical, parent_count, &before, "stable-input")?;
        let path_file = open_immutable(path)
            .map_err(|error| os_error("Windows stable-input path reopen failed", error))?;
        let path_identity = inspect_physical_object(
            &path_file,
            WindowsNodeKind::File,
            Some(identity.volume_serial),
        )?;
        require_same_windows_identity(identity, path_identity, "stable-input admission reopen")?;
        if stable_metadata(&path_file)? != metadata {
            return Err("Windows stable-input metadata changed during admission".into());
        }
        let held_identity =
            inspect_physical_object(&file, WindowsNodeKind::File, Some(identity.volume_serial))?;
        require_same_windows_identity(identity, held_identity, "stable-input admitted handle")?;
        if stable_metadata(&file)? != metadata {
            return Err("Windows stable-input retained metadata changed during admission".into());
        }
        Ok(WindowsStableInput {
            path: path.to_path_buf(),
            lexical,
            parent_count,
            identity,
            metadata,
            parent_identities: before.identities,
            before_guards: before.guards,
            after_guards: after.guards,
            file,
        })
    }

    fn error_after_parent_rebind(
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        expected: &DirectoryChain,
        subject: &str,
        primary: String,
    ) -> String {
        match rebind_parent(lexical, parent_count, expected, subject) {
            Ok(_) => primary,
            Err(after) => combine_errors(primary, after),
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

    fn rebind_credential_parent(
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        expected: &DirectoryChain,
    ) -> Result<DirectoryChain, String> {
        rebind_parent(lexical, parent_count, expected, "credential")
    }

    fn credential_error_after_rebind(
        lexical: &WindowsLexicalPath,
        parent_count: usize,
        expected: &DirectoryChain,
        primary: String,
    ) -> String {
        error_after_parent_rebind(lexical, parent_count, expected, "credential", primary)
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

    fn open_credential_with_identity(
        path: &Path,
        write_dacl: bool,
    ) -> Result<(WindowsCredentialFile, WindowsFileIdentity), String> {
        let sid = current_process_sid_string()?;
        let lexical = fixed_drive_lexical(path)?;
        let parent_count = lexical
            .members
            .len()
            .checked_sub(1)
            .ok_or_else(|| "Windows credential path has no file member".to_string())?;
        let parent_chain = open_directory_chain_parts(&lexical, parent_count)?;
        let file = match open_exclusive_regular(path, write_dacl) {
            Ok(file) => file,
            Err(error) => {
                return Err(credential_error_after_rebind(
                    &lexical,
                    parent_count,
                    &parent_chain,
                    os_error("Windows credential open failed", error),
                ));
            }
        };
        let identity = match inspect_protected_object(
            &file,
            WindowsNodeKind::File,
            WindowsAccessContract::FileReadSynchronize,
            &sid,
            Some(parent_chain.identity.volume_serial),
        ) {
            Ok(identity) => identity,
            Err(error) => {
                return Err(credential_error_after_rebind(
                    &lexical,
                    parent_count,
                    &parent_chain,
                    error,
                ));
            }
        };
        let after = rebind_credential_parent(&lexical, parent_count, &parent_chain)?;
        Ok((
            WindowsCredentialFile {
                file,
                before_guards: parent_chain.guards,
                after_guards: after.guards,
            },
            identity,
        ))
    }

    pub fn open_credential(path: &Path) -> Result<WindowsCredentialFile, String> {
        open_credential_with_identity(path, false).map(|(file, _)| file)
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
        let sid = root_context.sid.clone();
        let path = root.join("credential");
        let lexical = root_context.require_member(&path)?;
        if lexical.members.len() != root_context.root_lexical.members.len() + 1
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
        if parent_chain.identities != root_context.ancestor_identities {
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

    #[cfg(test)]
    pub fn secure_test_cache_root(path: &Path) -> Result<(), String> {
        fixed_drive_lexical(path)?;
        let sid = current_process_sid_string()?;
        let mut directory = open_directory(path, true)
            .map_err(|error| os_error("Windows test cache-root open failed", error))?;
        set_exact_dacl(&mut directory, &sid, WindowsAccessContract::FileAllAccess)
    }

    #[cfg(test)]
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

    #[cfg(test)]
    pub fn secure_test_credential(path: &Path) -> Result<(), String> {
        fixed_drive_lexical(path)?;
        let sid = current_process_sid_string()?;
        let mut file = open_exclusive_regular(path, true)
            .map_err(|error| os_error("Windows test credential open failed", error))?;
        set_exact_dacl(&mut file, &sid, WindowsAccessContract::FileReadSynchronize)
    }

    #[cfg(test)]
    mod tests {
        use std::io::{Read, Seek, SeekFrom, Write};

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
        fn distributed_mining_windows_cache_real_filesystem_contract() {
            let root = tempfile::tempdir().unwrap();
            secure_test_cache_root(root.path()).unwrap();
            let mut cache = WindowsCacheContext::open(root.path()).unwrap();
            let blobs = root.path().join("blobs");
            cache.create_or_open_directory(&blobs).unwrap();
            let sha = blobs.join("sha256");
            cache.create_or_open_directory(&sha).unwrap();
            assert!(cache.retained_guard_count() >= 5);

            let other = root.path().join("other");
            cache.create_or_open_directory(&other).unwrap();
            let cross_directory = other.join(".blob.cross.tmp");
            let mut cross = cache.create_temp(&cross_directory).unwrap();
            cross.write_all(b"cross-directory-bytes").unwrap();
            cross.sync_all().unwrap();
            drop(cross);
            assert!(
                cache
                    .publish_no_replace(&cross_directory, &sha.join("cross"))
                    .unwrap_err()
                    .to_string()
                    .contains("same-directory")
            );
            cache.remove_file(&cross_directory).unwrap();
            assert!(!cross_directory.exists());

            let temp = sha.join(".blob.real.tmp");
            let final_path = sha.join("ab");
            let mut file = cache.create_temp(&temp).unwrap();
            file.write_all(b"real-windows-cache-bytes").unwrap();
            assert!(File::open(&temp).is_err());
            assert!(OpenOptions::new().write(true).open(&temp).is_err());
            file.seek(SeekFrom::Start(0)).unwrap();
            let mut staged = Vec::new();
            file.read_to_end(&mut staged).unwrap();
            assert_eq!(staged, b"real-windows-cache-bytes");
            file.sync_all().unwrap();
            drop(file);
            cache.publish_no_replace(&temp, &final_path).unwrap();
            let mut reopened = cache.open_file(&final_path).unwrap();
            assert!(reopened.set_len(0).is_err());
            assert!(OpenOptions::new().write(true).open(&final_path).is_err());
            let mut bytes = Vec::new();
            reopened.read_to_end(&mut bytes).unwrap();
            assert_eq!(bytes, b"real-windows-cache-bytes");

            let collision = sha.join(".blob.collision.tmp");
            let mut colliding = cache.create_temp(&collision).unwrap();
            colliding.write_all(b"different-bytes").unwrap();
            colliding.sync_all().unwrap();
            drop(colliding);
            assert!(cache.publish_no_replace(&collision, &final_path).is_err());
            assert!(collision.exists());
            cache.remove_file(&collision).unwrap();
            assert!(!collision.exists());

            let stale = sha.join(".blob.restart.tmp");
            write_new(&stale, b"crash residue");
            cache.remove_file(&stale).unwrap();
            assert!(!stale.exists());

            let substituted = sha.join(".blob.substituted.tmp");
            let substituted_final = sha.join("substituted");
            let mut original = cache.create_temp(&substituted).unwrap();
            original.write_all(b"same-bytes").unwrap();
            original.sync_all().unwrap();
            drop(original);
            let replacement_path = substituted.clone();
            std::thread::spawn(move || {
                std::fs::remove_file(&replacement_path).unwrap();
                write_new(&replacement_path, b"same-bytes");
            })
            .join()
            .unwrap();
            let substitution_error = cache
                .publish_no_replace(&substituted, &substituted_final)
                .unwrap_err();
            assert!(substitution_error.to_string().contains("identity changed"));
            assert!(!substituted_final.exists());
            std::fs::remove_file(&substituted).unwrap();
            assert!(
                cache
                    .publish_no_replace(&substituted, &substituted_final)
                    .unwrap_err()
                    .to_string()
                    .contains("unregistered")
            );
        }

        #[test]
        fn distributed_mining_windows_credential_real_acl_link_and_share_contract() {
            let root = tempfile::tempdir().unwrap();
            let credential = root.path().join("credential");
            write_new(&credential, b"0123456789012345678901234567890123456789012");
            secure_path(
                &credential,
                WindowsNodeKind::File,
                WindowsAccessContract::FileReadSynchronize,
            );
            let admitted = open_credential(&credential).unwrap();
            assert!(OpenOptions::new().write(true).open(&credential).is_err());
            drop(admitted);

            let linked = root.path().join("credential.link");
            std::fs::hard_link(&credential, &linked).unwrap();
            assert!(
                open_credential(&credential)
                    .unwrap_err()
                    .contains("exactly one link")
            );
            std::fs::remove_file(linked).unwrap();

            secure_path(
                &credential,
                WindowsNodeKind::File,
                WindowsAccessContract::FileAllAccess,
            );
            assert!(
                open_credential(&credential)
                    .unwrap_err()
                    .contains("exact protected current-user grant")
            );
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
        fn expr_windows_source_binding_preserves_bytes_and_retains_ancestors() {
            let root = tempfile::tempdir().unwrap();
            let directory = root.path().join("source");
            std::fs::create_dir(&directory).unwrap();
            let binding = WindowsStableDirectory::open(&directory).unwrap();
            assert!(std::fs::rename(&directory, root.path().join("moved")).is_err());
            assert!(std::fs::remove_dir(&directory).is_err());
            binding.revalidate().unwrap();

            let text = include_bytes!("corpus_fs.rs");
            let source = directory.join("operator.rs");
            write_new(&source, text);
            let mut input = open_stable_source_input(&source, text.len() as u64).unwrap();
            assert_eq!(input.read_bytes().unwrap(), text);
            assert!(OpenOptions::new().write(true).open(&source).is_err());
            assert!(std::fs::remove_file(&source).is_err());
            input.revalidate().unwrap();
            assert!(open_stable_source_input(&source, text.len() as u64 - 1).is_err());
            drop(input);

            let alias = directory.join("alias.rs");
            std::fs::hard_link(&source, &alias).unwrap();
            assert!(open_stable_source_input(&source, text.len() as u64).is_err());
            std::fs::remove_file(&alias).unwrap();

            let empty = directory.join("empty.rs");
            write_new(&empty, b"");
            assert!(
                open_stable_source_input(&empty, 0)
                    .unwrap()
                    .read_bytes()
                    .unwrap()
                    .is_empty()
            );
            assert!(open_stable_input(&empty, 1, false).is_err());
            binding.revalidate().unwrap();
            drop(binding);
            std::fs::rename(&directory, root.path().join("moved")).unwrap();
        }

        #[test]
        fn expr_windows_source_binding_rejects_oversized_files_before_reading() {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("oversized.rs");
            let file = File::create(&path).unwrap();
            file.set_len(MAX_SOURCE_BYTES + 1).unwrap();
            drop(file);
            for declared_limit in [MAX_SOURCE_BYTES + 1, u64::MAX] {
                let error = open_stable_source_input(&path, declared_limit).unwrap_err();
                assert_eq!(
                    error,
                    format!(
                        "Windows stable input exceeds the {MAX_SOURCE_BYTES}-byte admission cap"
                    )
                );
            }
        }

        #[test]
        fn expr_windows_source_binding_rejects_reparse_parents_and_members() {
            use std::os::windows::process::CommandExt;

            fn junction(path: &Path, target: &Path) {
                // Junctions exercise real reparse objects without requiring
                // SeCreateSymbolicLinkPrivilege or changing Developer Mode.
                let command = format!(
                    "New-Item -ItemType Junction -Path '{}' -Target '{}' -ErrorAction Stop | Out-Null",
                    path.to_str().unwrap().replace('\'', "''"),
                    target.to_str().unwrap().replace('\'', "''"),
                );
                let output = std::process::Command::new("powershell.exe")
                    .args(["-NoProfile", "-NonInteractive", "-Command", &command])
                    .creation_flags(0x0800_0000)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }

            let root = tempfile::tempdir().unwrap();
            let actual = root.path().join("actual");
            std::fs::create_dir(&actual).unwrap();
            let source = actual.join("operator.rs");
            let text = include_bytes!("corpus_fs.rs");
            write_new(&source, text);
            let link = root.path().join("linked");
            junction(&link, &actual);
            assert!(WindowsStableDirectory::open(&link).is_err());
            assert!(
                open_stable_source_input(&link.join("operator.rs"), text.len() as u64).is_err()
            );
            assert!(open_stable_source_input(&link, text.len() as u64).is_err());
            let member_link = actual.join("alias");
            junction(&member_link, &actual);
            assert!(WindowsStableDirectory::open(&member_link).is_err());
            assert!(
                open_stable_source_input(&member_link.join("operator.rs"), text.len() as u64)
                    .is_err()
            );
            assert_eq!(std::fs::read(&source).unwrap(), text);
        }

        #[test]
        fn distributed_mining_windows_stable_input_real_filesystem_contract() {
            let root = tempfile::tempdir().unwrap();
            let input_path = root.path().join("operator-config.json");
            write_new(&input_path, b"abc");
            let mut input = open_stable_input(&input_path, 3, false).unwrap();
            assert_eq!(
                input.sha256().unwrap(),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            );
            input.revalidate().unwrap();
            assert!(OpenOptions::new().write(true).open(&input_path).is_err());
            assert!(std::fs::remove_file(&input_path).is_err());
            drop(input);

            let linked = root.path().join("linked-config.json");
            std::fs::hard_link(&input_path, &linked).unwrap();
            assert!(
                open_stable_input(&input_path, 3, false)
                    .unwrap_err()
                    .contains("exactly one link")
            );
            std::fs::remove_file(&linked).unwrap();

            let malformed_executable = root.path().join("malformed.exe");
            write_new(&malformed_executable, &[0_u8; 64]);
            assert!(
                open_stable_input(&malformed_executable, 64, true)
                    .unwrap_err()
                    .contains("MZ signature")
            );

            let executable = root.path().join("alfars-worker.exe");
            std::fs::copy(std::env::current_exe().unwrap(), &executable).unwrap();
            let mut executable_input =
                open_stable_input(&executable, 512 * 1024 * 1024, true).unwrap();
            let first = executable_input.sha256().unwrap();
            executable_input.revalidate().unwrap();
            assert_eq!(executable_input.sha256().unwrap(), first);
        }
    }
}

#[cfg(windows)]
pub use platform::{
    WindowsCacheContext, WindowsExecutionError, WindowsExecutionPathShape, WindowsStableDirectory,
    WindowsStableInput, execution_identity_scratch_bytes, execution_inspect_physical_object,
    execution_metadata_scratch_bytes, inspect_physical_object, open_credential, open_stable_input,
    open_stable_source_input, provision_worker_credential, seal_worker_root,
};
#[cfg(all(windows, test))]
pub use platform::{
    secure_test_cache_root, secure_test_cache_root_read_only, secure_test_credential,
};

#[cfg(test)]
mod tests {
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

    fn validate(facts: &WindowsObjectFacts) -> Result<WindowsFileIdentity, String> {
        validate_windows_object_facts(
            facts,
            WindowsNodeKind::File,
            WindowsAccessContract::FileReadSynchronize,
            "S-1-5-21-7",
            Some(17),
        )
    }

    #[test]
    fn distributed_mining_windows_filesystem_facts_exact_contract() {
        assert_eq!(
            validate(&exact_facts()).unwrap(),
            WindowsFileIdentity {
                volume_serial: 17,
                file_index: 23,
            }
        );
        let mut root = exact_facts();
        root.node_kind = WindowsNodeKind::Directory;
        root.dacl_sddl = Some("D:P(A;;FA;;;S-1-5-21-7)".into());
        assert_eq!(
            validate_windows_object_facts(
                &root,
                WindowsNodeKind::Directory,
                WindowsAccessContract::FileAllAccess,
                "S-1-5-21-7",
                Some(17),
            )
            .unwrap(),
            WindowsFileIdentity {
                volume_serial: 17,
                file_index: 23,
            }
        );
        let mut child = exact_facts();
        child.owner_sid = None;
        child.dacl_sddl = None;
        assert_eq!(
            validate_windows_physical_facts(&child, WindowsNodeKind::File, Some(17)).unwrap(),
            WindowsFileIdentity {
                volume_serial: 17,
                file_index: 23,
            }
        );
    }

    #[test]
    fn distributed_mining_windows_filesystem_facts_reject_every_relaxation() {
        let mutations: Vec<Box<dyn Fn(&mut WindowsObjectFacts)>> = vec![
            Box::new(|facts| facts.path_kind = WindowsPathKind::NetworkOrUnc),
            Box::new(|facts| facts.path_kind = WindowsPathKind::Unsupported),
            Box::new(|facts| facts.node_kind = WindowsNodeKind::Directory),
            Box::new(|facts| facts.reparse_point = true),
            Box::new(|facts| facts.link_count = Some(2)),
            Box::new(|facts| facts.link_count = None),
            Box::new(|facts| facts.volume_serial = Some(18)),
            Box::new(|facts| facts.volume_serial = None),
            Box::new(|facts| facts.file_index = None),
            Box::new(|facts| facts.owner_sid = Some("S-1-5-21-8".into())),
            Box::new(|facts| facts.dacl_sddl = Some("D:(A;;FR;;;S-1-5-21-7)".into())),
            Box::new(|facts| facts.dacl_sddl = Some("D:P(A;CI;FR;;;S-1-5-21-7)".into())),
            Box::new(|facts| facts.dacl_sddl = Some("D:P(A;CR;FR;;;S-1-5-21-7)".into())),
            Box::new(|facts| {
                facts.dacl_sddl = Some("D:P(A;;FR;;;S-1-5-21-7)(A;;FR;;;S-1-5-18)".into())
            }),
            Box::new(|facts| facts.dacl_sddl = Some("D:P(D;;FR;;;S-1-5-21-7)".into())),
            Box::new(|facts| facts.dacl_sddl = Some("D:P(A;;FA;;;S-1-5-21-7)".into())),
        ];
        for mutate in mutations {
            let mut facts = exact_facts();
            mutate(&mut facts);
            assert!(validate(&facts).is_err());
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

        let hostile_mutations: Vec<Box<dyn Fn(&mut WindowsObjectFacts)>> = vec![
            Box::new(|facts| facts.path_kind = WindowsPathKind::NetworkOrUnc),
            Box::new(|facts| facts.node_kind = WindowsNodeKind::Directory),
            Box::new(|facts| facts.reparse_point = true),
            Box::new(|facts| facts.link_count = Some(2)),
            Box::new(|facts| facts.volume_serial = Some(18)),
            Box::new(|facts| facts.owner_sid = Some("S-1-5-21-8".into())),
            Box::new(|facts| facts.dacl_sddl = Some("D:P(A;;FW;;;S-1-5-21-7)".into())),
            Box::new(|facts| facts.dacl_sddl = Some("D:(A;;FA;;;S-1-5-21-7)".into())),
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
        for flag in ["OI", "CI", "NP", "IO", "ID", "SA", "FA", "TP", "CR"] {
            let mut facts = exact_facts();
            facts.dacl_sddl = Some(format!("D:P(A;{flag};FR;;;S-1-5-21-7)"));
            assert!(validate(&facts).is_err(), "unexpectedly admitted {flag}");
        }
    }

    #[test]
    fn distributed_mining_windows_path_lexical_grammar_is_closed() {
        for accepted in [r"C:\alfars-cache", r"z:\private.dir\worker-1_credential"] {
            assert!(
                parse_windows_fixed_path_text(accepted).is_ok(),
                "{accepted}"
            );
        }
        for rejected in [
            r"\\?\C:\cache",
            r"\\.\C:\cache",
            r"\\server\share\cache",
            r"C:cache",
            r"cache",
            r"C:/cache",
            r"C:\\cache",
            r"C:\cache\.",
            r"C:\cache\..",
            "C:\\cache\\",
            r"C:\cache\member:stream",
            r"C:\cache\member.",
            r"C:\cache\member ",
            "C:\\cache\\line\nfeed",
            r"C:\cache\CON",
            r"C:\cache\con.txt",
            r"C:\cache\PRN.log",
            r"C:\cache\AuX",
            r"C:\cache\NUL.bin",
            r"C:\cache\COM1.json",
            r"C:\cache\COM¹.json",
            r"C:\cache\lpt9.data",
            r"C:\cache\LPT².data",
            r"C:\cache\CON .txt",
            r"C:\cache\name*alias",
        ] {
            assert!(
                parse_windows_fixed_path_text(rejected).is_err(),
                "unexpectedly admitted {rejected:?}"
            );
        }
    }

    #[test]
    fn distributed_mining_windows_path_members_are_strict_descendants() {
        let root = parse_windows_fixed_path_text(r"C:\Alfars\cache").unwrap();
        assert!(strict_descendant(
            &root,
            &parse_windows_fixed_path_text(r"c:\Alfars\cache\blobs").unwrap()
        ));
        assert!(!strict_descendant(&root, &root));
        assert!(!strict_descendant(
            &root,
            &parse_windows_fixed_path_text(r"D:\Alfars\cache\blobs").unwrap()
        ));
        assert!(!strict_descendant(
            &root,
            &parse_windows_fixed_path_text(r"C:\alfars\cache\blobs").unwrap()
        ));
        assert!(!strict_descendant(
            &root,
            &parse_windows_fixed_path_text(r"C:\Alfars\cache-other\blobs").unwrap()
        ));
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

    #[test]
    fn distributed_mining_windows_rebind_requires_exact_physical_identity() {
        let expected = WindowsFileIdentity {
            volume_serial: 17,
            file_index: 23,
        };
        require_same_windows_identity(expected, expected, "test rebind").unwrap();
        assert!(
            require_same_windows_identity(
                expected,
                WindowsFileIdentity {
                    volume_serial: 18,
                    file_index: 23,
                },
                "test rebind",
            )
            .is_err()
        );
        assert!(
            require_same_windows_identity(
                expected,
                WindowsFileIdentity {
                    volume_serial: 17,
                    file_index: 24,
                },
                "test rebind",
            )
            .is_err()
        );
    }
}
