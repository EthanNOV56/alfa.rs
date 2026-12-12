//! Windows physical file identity, protected DACL inspection, and stable directory chains.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use windows_permissions::constants::{SeObjectType, SecurityInformation};
use windows_permissions::{LocalBox, SecurityDescriptor, Sid, wrappers};

use super::path::{
    WindowsAccessContract, WindowsFileIdentity, WindowsLexicalPath, WindowsNodeKind,
    WindowsObjectFacts, WindowsPathKind, parse_windows_fixed_path_text,
    require_same_windows_identity, validate_windows_physical_facts,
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
pub(super) const MAX_RETAINED_DIRECTORIES: usize = 4_096;
pub(super) const MAX_REGISTERED_TEMPS: usize = 4_096;

pub(super) fn os_error(stage: &str, error: impl std::fmt::Display) -> String {
    format!("{stage}: {error}")
}

pub(super) fn combine_errors(primary: String, cleanup: String) -> String {
    format!("{primary}; cleanup/revalidation also failed: {cleanup}")
}

fn sid_string(sid: &Sid) -> Result<String, String> {
    wrappers::ConvertSidToStringSid(sid)
        .map_err(|error| os_error("Windows SID conversion failed", error))?
        .into_string()
        .map_err(|_| "Windows returned a non-Unicode SID".to_string())
}

pub(super) fn current_process_sid_string() -> Result<String, String> {
    let sid = windows_permissions::utilities::current_process_sid()
        .map_err(|error| os_error("current process-token SID lookup failed", error))?;
    sid_string(&sid)
}

fn drive_root(lexical: &WindowsLexicalPath) -> String {
    format!("{}:\\", char::from(lexical.drive))
}

pub(super) fn fixed_drive_lexical(path: &Path) -> Result<WindowsLexicalPath, String> {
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

pub(super) fn open_directory(path: &Path, write_dacl: bool) -> io::Result<File> {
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

pub(super) fn open_directory_delete_on_close(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options
        .read(true)
        .access_mode(READ_CONTROL | DELETE | FILE_READ_ATTRIBUTES | SYNCHRONIZE)
        .share_mode(0)
        .custom_flags(
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_DELETE_ON_CLOSE,
        );
    options.open(path)
}

pub(super) fn open_immutable(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options
        .read(true)
        .access_mode(GENERIC_READ)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    options.open(path)
}

pub(super) fn open_exclusive_regular(path: &Path, write_dacl: bool) -> io::Result<File> {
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

pub(super) fn open_delete_on_close(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options
        .read(true)
        .access_mode(GENERIC_READ | DELETE)
        .share_mode(0)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_DELETE_ON_CLOSE);
    options.open(path)
}

pub(super) fn create_regular(path: &Path) -> io::Result<File> {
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
    })
}

pub(crate) fn inspect_physical_object(
    file: &File,
    node_kind: WindowsNodeKind,
    expected_volume: Option<u64>,
) -> Result<WindowsFileIdentity, String> {
    validate_windows_physical_facts(&physical_facts(file)?, node_kind, expected_volume)
}

fn dacl_sddl(sd: &SecurityDescriptor) -> Result<String, String> {
    wrappers::ConvertSecurityDescriptorToStringSecurityDescriptor(sd, SecurityInformation::Dacl)
        .map_err(|error| os_error("Windows DACL SDDL conversion failed", error))?
        .into_string()
        .map_err(|_| "Windows returned non-Unicode DACL SDDL".to_string())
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

pub(super) fn inspect_protected_object(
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

pub(super) fn set_exact_dacl(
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

pub(super) struct DirectoryChain {
    pub(super) identity: WindowsFileIdentity,
    pub(super) identities: Vec<WindowsFileIdentity>,
    pub(super) guards: Vec<File>,
}

pub(super) fn open_directory_chain_parts(
    lexical: &WindowsLexicalPath,
    member_count: usize,
) -> Result<DirectoryChain, String> {
    open_directory_chain_parts_with_access(lexical, member_count, false)
}

pub(super) fn open_directory_chain_parts_with_access(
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
    let mut directory =
        open_guard(&current).map_err(|error| os_error("Windows drive-root open failed", error))?;
    let mut identity = inspect_physical_object(&directory, WindowsNodeKind::Directory, None)?;
    let volume = identity.volume_serial;
    let mut identities = vec![identity];
    let mut guards = vec![directory];
    for member in lexical.members.iter().take(member_count) {
        current.push(member);
        directory = open_guard(&current)
            .map_err(|error| os_error("Windows directory-chain open failed", error))?;
        identity = inspect_physical_object(&directory, WindowsNodeKind::Directory, Some(volume))?;
        identities.push(identity);
        guards.push(directory);
    }
    Ok(DirectoryChain {
        identity,
        identities,
        guards,
    })
}

pub(super) fn open_directory_chain(
    path: &Path,
) -> Result<(WindowsLexicalPath, DirectoryChain), String> {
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

fn execution_vec<T>(count: usize) -> Result<Vec<T>, WindowsExecutionError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| WindowsExecutionError::Capacity("Windows execution reserve failed"))?;
    Ok(values)
}

fn execution_string(value: &str) -> Result<String, WindowsExecutionError> {
    let mut output = String::new();
    output
        .try_reserve_exact(value.len())
        .map_err(|_| WindowsExecutionError::Capacity("Windows execution string reserve failed"))?;
    output.push_str(value);
    Ok(output)
}

fn execution_path(bytes: usize) -> Result<PathBuf, WindowsExecutionError> {
    let mut output = PathBuf::new();
    output
        .try_reserve_exact(bytes)
        .map_err(|_| WindowsExecutionError::Capacity("Windows execution path reserve failed"))?;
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
            return Err("Windows execution path must be an ordinary absolute drive path".into());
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

pub(crate) fn execution_inspect_physical_object(
    file: &File,
    node_kind: WindowsNodeKind,
    expected_volume: Option<u64>,
) -> Result<WindowsFileIdentity, WindowsExecutionError> {
    inspect_physical_object(file, node_kind, expected_volume)
        .map_err(WindowsExecutionError::Filesystem)
}

fn execution_open_chain(
    lexical: &WindowsLexicalPath,
    source_guard: bool,
) -> Result<DirectoryChain, WindowsExecutionError> {
    let count = execution_size_add(lexical.members.len(), 1)?;
    let mut identities = execution_vec(count)?;
    let mut guards = execution_vec(count)?;
    let length = lexical.members.iter().try_fold(3usize, |bytes, member| {
        execution_size_add(
            bytes,
            execution_size_add(member.len(), usize::from(bytes > 3))?,
        )
    })?;
    let mut current = execution_path(length)?;
    let root = [lexical.drive, b':', b'\\'];
    let root =
        std::str::from_utf8(&root).map_err(|_| "Windows execution drive is invalid".to_string())?;
    let drive_type = winsafe::GetDriveType(Some(root));
    if drive_type != winsafe::co::DRIVE::FIXED {
        return Err("Windows execution path is not a fixed local drive".into());
    }
    current.push(root);
    for index in 0..count {
        if index > 0 {
            current.push(&lexical.members[index - 1]);
        }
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
        let file = opened.map_err(WindowsExecutionError::Io)?;
        let volume = identities
            .first()
            .map(|value: &WindowsFileIdentity| value.volume_serial);
        identities.push(execution_inspect_physical_object(
            &file,
            WindowsNodeKind::Directory,
            volume,
        )?);
        guards.push(file);
    }
    let identity = *identities
        .last()
        .ok_or(WindowsExecutionError::Capacity("missing drive guard"))?;
    Ok(DirectoryChain {
        identity,
        identities,
        guards,
    })
}

impl WindowsStableDirectory {
    pub fn open_execution(path: &Path) -> Result<Self, WindowsExecutionError> {
        let shape = WindowsExecutionPathShape::derive(path, &[])?;
        let text = path
            .to_str()
            .ok_or_else(|| "Windows execution path must be Unicode".to_string())?;
        let mut members = execution_vec(shape.member_count)?;
        if text.len() > 3 {
            for member in text[3..].split('\\') {
                members.push(execution_string(member)?);
            }
        }
        let lexical = WindowsLexicalPath {
            drive: text.as_bytes()[0].to_ascii_uppercase(),
            members,
        };
        let chain = execution_open_chain(&lexical, true)?;
        let binding = Self { lexical, chain };
        binding.revalidate_execution()?;
        Ok(binding)
    }

    pub fn revalidate_execution(&self) -> Result<(), WindowsExecutionError> {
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
            )?;
            require_same_windows_identity(*expected, observed, "execution directory ancestor")?;
        }
        let rebound = execution_open_chain(&self.lexical, false)?;
        if rebound.identities != self.chain.identities {
            return Err("Windows execution directory path identity changed".into());
        }
        Ok(())
    }

    pub fn sync_all_execution(&self) -> Result<(), WindowsExecutionError> {
        self.revalidate_execution()?;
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
        let mut path = execution_path(length)?;
        let root = [self.lexical.drive, b':', b'\\'];
        let root_str = std::str::from_utf8(&root)
            .map_err(|_| "Windows execution drive is invalid".to_string())?;
        path.push(root_str);
        for member in &self.lexical.members {
            path.push(member);
        }
        let directory = OpenOptions::new()
            .read(true)
            .write(true)
            .access_mode(GENERIC_READ | GENERIC_WRITE)
            .share_mode(FILE_SHARE_READ_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&path)
            .map_err(|error| os_error("open execution directory for flush", error))?;
        let observed = execution_inspect_physical_object(
            &directory,
            WindowsNodeKind::Directory,
            Some(self.chain.identity.volume_serial),
        )?;
        require_same_windows_identity(self.chain.identity, observed, "execution directory flush")?;
        directory
            .sync_all()
            .map_err(|error| os_error("flush execution directory", error))?;
        self.revalidate_execution()
    }

    pub fn create_all_execution(path: &Path) -> Result<Self, WindowsExecutionError> {
        let shape = WindowsExecutionPathShape::derive(path, &[])?;
        let text = path
            .to_str()
            .ok_or_else(|| "Windows execution path must be Unicode".to_string())?;
        let mut current = execution_path(shape.path_bytes)?;
        current.push(&text[..3]);
        let mut binding = Self::open_execution(&current)?;
        if text.len() > 3 {
            for member in text[3..].split('\\') {
                binding.revalidate_execution()?;
                current.push(member);
                let created = match std::fs::create_dir(&current) {
                    Ok(()) => true,
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => false,
                    Err(error) => {
                        return Err(os_error("create execution directory", error).into());
                    }
                };
                let next = Self::open_execution(&current)?;
                if created {
                    binding.sync_all_execution()?;
                    next.sync_all_execution()?;
                }
                binding = next;
            }
        }
        Ok(binding)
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
        let chain = open_directory_chain_parts_with_access(&lexical, lexical.members.len(), true)?;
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
