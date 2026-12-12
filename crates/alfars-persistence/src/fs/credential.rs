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
    /// Wraps an owned secret byte vector in a redacted, automatically zeroized
    /// [`SecretBytes`] buffer.
    ///
    /// Ownership of `bytes` moves into `Zeroizing<Vec<u8>>` without copying or
    /// reallocating; every byte in the backing buffer is scrubbed on drop.
    #[must_use]
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self {
            inner: Zeroizing::new(bytes),
        }
    }

    /// Borrows the secret payload bytes.
    pub fn as_slice(&self) -> &[u8] {
        self.inner.as_slice()
    }

    /// Borrows the underlying zeroized byte buffer mutably for bounded in-place
    /// reads without reallocating.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.inner.as_mut_slice()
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

/// Reads a secret credential file according to `policy`, returning a zeroized buffer.
///
/// - **Unix**: enforces `is_file && nlink == 1`, optional `uid == geteuid()`,
///   `(mode & 0o177 == 0)` + `allowed_unix_modes`, `O_NOFOLLOW | O_CLOEXEC`,
///   and pre/post-open `(dev, ino)` anti-TOCTOU verification.
/// - **Windows**: delegates to `fs::windows::open_credential` (NTFS fixed volume,
///   non-reparse, owner SID + protected owner-only DACL).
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

    let fd = crate::fs::unix::open_path_nofollow(path).map_err(|error| {
        if crate::fs::unix::is_symlink_loop(&error) {
            PersistenceError::Integrity("credential open rejected symlink".into())
        } else if error.kind() == std::io::ErrorKind::NotFound {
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
        let euid = crate::fs::unix::current_euid();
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
mod from_bytes_tests {
    use super::SecretBytes;

    #[test]
    fn secret_bytes_from_bytes_preserves_slice_and_redacts_debug() {
        let mut secret = SecretBytes::from_bytes(b"ephemeral-bearer-token".to_vec());
        assert_eq!(secret.as_slice(), b"ephemeral-bearer-token");
        assert_eq!(secret.as_ref(), b"ephemeral-bearer-token");
        secret.as_mut_slice()[0] = b'E';
        assert_eq!(&secret.as_slice()[..9], b"Ephemeral");
        let debug = format!("{secret:?}");
        assert_eq!(debug, "SecretBytes([REDACTED])");
        assert!(!debug.contains("phemeral"));
    }
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use std::fs::{File, Permissions};
    use std::io::Write;
    use std::os::unix::fs::{PermissionsExt, symlink};

    use super::*;

    fn private_policy(max_bytes: usize) -> CredentialReadPolicy {
        CredentialReadPolicy {
            max_bytes,
            allowed_unix_modes: &[0o400, 0o600],
            require_same_owner: true,
            reject_nul_bytes: false,
        }
    }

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
        let secret = read_secret_bytes(&p600, &private_policy(128)).unwrap();
        assert_eq!(secret.as_slice(), b"super-secret-key");
        assert_eq!(format!("{secret:?}"), "SecretBytes([REDACTED])");

        let p400 = tmp.path().join("tok400");
        write_mode(&p400, b"readonly-secret", 0o400);
        let secret2 = read_secret_bytes(&p400, &private_policy(128)).unwrap();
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
            read_secret_bytes(&bad_mode, &private_policy(64)),
            Err(PersistenceError::Integrity(_))
        ));

        let good = tmp.path().join("good");
        write_mode(&good, b"secret-12345", 0o600);

        // Symlink rejected.
        let sym = tmp.path().join("sym");
        symlink(&good, &sym).unwrap();
        assert!(matches!(
            read_secret_bytes(&sym, &private_policy(64)),
            Err(PersistenceError::Integrity(_))
        ));

        // Hardlink rejected with explicit "exactly one link" wording.
        let alias = tmp.path().join("alias");
        std::fs::hard_link(&good, &alias).unwrap();
        let hardlink_err = read_secret_bytes(&good, &private_policy(64)).unwrap_err();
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
            read_secret_bytes(&good, &private_policy(4)),
            Err(PersistenceError::LimitExceeded(_))
        ));

        // NUL rejection when enabled.
        let with_nul = tmp.path().join("nul_key");
        write_mode(&with_nul, b"abc\0def", 0o600);
        let mut policy = private_policy(64);
        policy.reject_nul_bytes = true;
        assert!(matches!(
            read_secret_bytes(&with_nul, &policy),
            Err(PersistenceError::Integrity(_))
        ));
    }
}
