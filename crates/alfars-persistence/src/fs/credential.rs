//! Cross-platform private credential loading with zeroized memory (ADR-009 Domain 1).
//!
//! Strictly format-agnostic: enforces physical OS ownership, permission,
//! no-symlink, single-link, anti-TOCTOU, and bounded-read invariants without
//! encoding any upper-layer token format or filename conventions.

use std::fmt;
use std::io::Read;
use std::path::Path;

use zeroize::Zeroizing;

use crate::error::PersistenceError;

/// Redacted, automatically zeroized secret byte buffer.
pub struct SecretBytes {
    inner: Zeroizing<Vec<u8>>,
}

impl SecretBytes {
    /// Borrows the secret payload bytes.
    pub fn as_slice(&self) -> &[u8] {
        self.inner.as_slice()
    }

    /// Length of the secret payload in bytes.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if the secret payload is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Consumes the wrapper and returns the underlying `Zeroizing<Vec<u8>>`.
    pub fn into_zeroizing(self) -> Zeroizing<Vec<u8>> {
        self.inner
    }
}

impl AsRef<[u8]> for SecretBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl fmt::Debug for SecretBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretBytes([REDACTED])")
    }
}

/// Configurable physical read policy for private credential files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CredentialReadPolicy {
    pub max_bytes: usize,
    pub allowed_unix_modes: &'static [u32],
    pub require_same_owner: bool,
    pub reject_nul_bytes: bool,
}

impl CredentialReadPolicy {
    /// Strict private credential policy allowing Unix modes `0o400` and `0o600`
    /// owned by the current effective user.
    pub const fn private(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            allowed_unix_modes: &[0o400, 0o600],
            require_same_owner: true,
            reject_nul_bytes: false,
        }
    }
}

/// Reads a private credential file with strict OS-level ownership, permission,
/// no-symlink, single-link (`nlink == 1`), anti-TOCTOU, and size-bound checks.
///
/// - **Unix**: requires `is_file && nlink == 1 && uid == geteuid() && (mode & 0o177 == 0)`.
/// - **Windows**: delegates to `fs::windows::open_credential` (NTFS fixed volume,
///   non-reparse, owner SID + protected owner-only DACL).
pub fn read_private_credential(
    path: &Path,
    max_bytes: usize,
) -> Result<SecretBytes, PersistenceError> {
    read_secret_bytes(path, &CredentialReadPolicy::private(max_bytes))
}

/// Reads a secret credential file according to `policy`, returning a zeroized buffer.
pub fn read_secret_bytes(
    path: &Path,
    policy: &CredentialReadPolicy,
) -> Result<SecretBytes, PersistenceError> {
    if policy.max_bytes == 0 {
        return Err(PersistenceError::InvalidConfig(
            "credential max_bytes must be strictly positive".into(),
        ));
    }

    #[cfg(unix)]
    let mut file = open_credential_unix(path, policy)?;

    #[cfg(windows)]
    let mut file = crate::fs::windows::open_credential(path).map_err(|reason| {
        PersistenceError::Integrity(format!("credential open rejected: {reason}"))
    })?;

    #[cfg(not(any(unix, windows)))]
    let mut file: std::fs::File = {
        let _ = path;
        return Err(PersistenceError::UnsupportedFilesystem(
            "private credential reading is unsupported on this platform".into(),
        ));
    };

    let raw = read_bounded_secret(&mut file, policy.max_bytes)?;
    if policy.reject_nul_bytes && raw.contains(&0) {
        return Err(PersistenceError::Integrity(
            "credential payload contains forbidden NUL byte".into(),
        ));
    }
    Ok(SecretBytes { inner: raw })
}

#[cfg(unix)]
fn open_credential_unix(
    path: &Path,
    policy: &CredentialReadPolicy,
) -> Result<std::fs::File, PersistenceError> {
    use std::os::unix::fs::MetadataExt;

    let path_meta = std::fs::symlink_metadata(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            PersistenceError::NotFound
        } else {
            PersistenceError::Io(format!("credential symlink_metadata failed: {error}"))
        }
    })?;
    if path_meta.file_type().is_symlink() {
        return Err(PersistenceError::Integrity(
            "credential path must not be a symlink".into(),
        ));
    }
    validate_unix_credential_metadata(&path_meta, policy)?;

    let fd = rustix::fs::open(
        path,
        rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .map_err(|error| {
        if error == rustix::io::Errno::LOOP {
            PersistenceError::Integrity("credential open rejected symlink".into())
        } else if error == rustix::io::Errno::NOENT {
            PersistenceError::NotFound
        } else {
            PersistenceError::Io(format!("credential no-follow open failed: {error}"))
        }
    })?;

    let file = std::fs::File::from(fd);
    let opened_meta = file
        .metadata()
        .map_err(|error| PersistenceError::Io(format!("credential fstat failed: {error}")))?;
    validate_unix_credential_metadata(&opened_meta, policy)?;
    if opened_meta.dev() != path_meta.dev() || opened_meta.ino() != path_meta.ino() {
        return Err(PersistenceError::Integrity(
            "credential path changed between pre-check and open (TOCTOU detected)".into(),
        ));
    }
    Ok(file)
}

#[cfg(unix)]
fn validate_unix_credential_metadata(
    meta: &std::fs::Metadata,
    policy: &CredentialReadPolicy,
) -> Result<(), PersistenceError> {
    use std::os::unix::fs::MetadataExt;

    if !meta.is_file() {
        return Err(PersistenceError::Integrity(
            "credential path must be a regular file".into(),
        ));
    }
    if meta.nlink() != 1 {
        return Err(PersistenceError::Integrity(format!(
            "credential file must have exactly one link (observed {})",
            meta.nlink()
        )));
    }
    if policy.require_same_owner {
        let euid = rustix::process::geteuid().as_raw();
        if meta.uid() != euid {
            return Err(PersistenceError::Integrity(format!(
                "credential owner uid {} does not match process euid {euid}",
                meta.uid()
            )));
        }
    }
    let mode = meta.mode() & 0o777;
    if (mode & 0o177) != 0 || !policy.allowed_unix_modes.contains(&mode) {
        return Err(PersistenceError::Integrity(format!(
            "credential permissions 0o{mode:03o} violate private mode policy"
        )));
    }
    Ok(())
}

fn read_bounded_secret<R: Read>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Zeroizing<Vec<u8>>, PersistenceError> {
    let mut out = Zeroizing::new(Vec::new());
    let mut chunk = Zeroizing::new([0u8; 4096]);
    loop {
        let n = match reader.read(&mut chunk[..]) {
            Ok(n) => n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(PersistenceError::Io(format!(
                    "credential read failed: {error}"
                )));
            }
        };
        if n == 0 {
            break;
        }
        let next_len = out.len().checked_add(n).ok_or_else(|| {
            PersistenceError::LimitExceeded(format!(
                "credential size overflow above limit {max_bytes}"
            ))
        })?;
        if next_len > max_bytes {
            return Err(PersistenceError::LimitExceeded(format!(
                "credential exceeds maximum allowed {max_bytes} bytes"
            )));
        }
        out.try_reserve(n).map_err(|_| {
            PersistenceError::LimitExceeded(format!(
                "credential buffer allocation failed at {next_len} bytes"
            ))
        })?;
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use std::fs::{File, Permissions};
    use std::io::Write;
    use std::os::unix::fs::{PermissionsExt, symlink};

    use super::*;

    fn write_mode(path: &Path, bytes: &[u8], mode: u32) {
        let mut f = File::create(path).unwrap();
        f.write_all(bytes).unwrap();
        f.sync_all().unwrap();
        std::fs::set_permissions(path, Permissions::from_mode(mode)).unwrap();
    }

    #[test]
    fn credential_reads_0600_and_0400_and_redacts_debug() {
        let tmp = tempfile::tempdir().unwrap();
        let p600 = tmp.path().join("tok600");
        write_mode(&p600, b"super-secret-key", 0o600);
        let secret = read_private_credential(&p600, 128).unwrap();
        assert_eq!(secret.as_slice(), b"super-secret-key");
        assert_eq!(format!("{secret:?}"), "SecretBytes([REDACTED])");

        let p400 = tmp.path().join("tok400");
        write_mode(&p400, b"readonly-secret", 0o400);
        let secret2 = read_private_credential(&p400, 128).unwrap();
        assert_eq!(secret2.as_slice(), b"readonly-secret");
        // Restore write permission so tempdir cleanup succeeds cleanly.
        std::fs::set_permissions(&p400, Permissions::from_mode(0o600)).unwrap();
    }

    #[test]
    fn credential_rejects_permissive_mode_symlink_hardlink_oversize_and_nul() {
        let tmp = tempfile::tempdir().unwrap();

        let bad_mode = tmp.path().join("world");
        write_mode(&bad_mode, b"leak", 0o644);
        assert!(matches!(
            read_private_credential(&bad_mode, 64),
            Err(PersistenceError::Integrity(_))
        ));

        let good = tmp.path().join("good");
        write_mode(&good, b"secret-12345", 0o600);

        // Symlink rejected.
        let sym = tmp.path().join("sym");
        symlink(&good, &sym).unwrap();
        assert!(matches!(
            read_private_credential(&sym, 64),
            Err(PersistenceError::Integrity(_))
        ));

        // Hardlink rejected with explicit "exactly one link" wording.
        let alias = tmp.path().join("alias");
        std::fs::hard_link(&good, &alias).unwrap();
        let hardlink_err = read_private_credential(&good, 64).unwrap_err();
        assert!(matches!(hardlink_err, PersistenceError::Integrity(_)));
        assert!(hardlink_err.to_string().contains("exactly one link"));
        std::fs::remove_file(&alias).unwrap();

        // Mode-0600-only policy rejects 0o400 files.
        let p400 = tmp.path().join("only400");
        write_mode(&p400, b"readonly-only", 0o400);
        let strict_600 = CredentialReadPolicy {
            max_bytes: 64,
            allowed_unix_modes: &[0o600],
            require_same_owner: true,
            reject_nul_bytes: false,
        };
        assert!(matches!(
            read_secret_bytes(&p400, &strict_600),
            Err(PersistenceError::Integrity(_))
        ));
        std::fs::set_permissions(&p400, Permissions::from_mode(0o600)).unwrap();

        // Oversize rejected.
        assert!(matches!(
            read_private_credential(&good, 4),
            Err(PersistenceError::LimitExceeded(_))
        ));

        // NUL rejection when enabled.
        let with_nul = tmp.path().join("nul_key");
        write_mode(&with_nul, b"abc\0def", 0o600);
        let mut policy = CredentialReadPolicy::private(64);
        policy.reject_nul_bytes = true;
        assert!(matches!(
            read_secret_bytes(&with_nul, &policy),
            Err(PersistenceError::Integrity(_))
        ));
    }
}
