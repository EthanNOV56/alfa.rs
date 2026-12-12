//! Windows cache publishing context, stable input hashing, and protected credential opens.

use std::collections::BTreeMap;
use std::fs::{File, ReadDir};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use sha2::{Digest, Sha256};

use super::identity::{
    DirectoryChain, MAX_REGISTERED_TEMPS, MAX_RETAINED_DIRECTORIES, combine_errors, create_regular,
    current_process_sid_string, fixed_drive_lexical, inspect_physical_object,
    inspect_protected_object, open_delete_on_close, open_directory, open_directory_chain,
    open_directory_chain_parts, open_directory_chain_parts_with_access,
    open_directory_delete_on_close, open_exclusive_regular, open_immutable, os_error,
    set_exact_dacl,
};
use super::path::{
    WindowsAccessContract, WindowsFileIdentity, WindowsLexicalPath, WindowsNodeKind,
    require_same_windows_identity, strict_descendant,
};

#[derive(Debug)]
pub struct WindowsPublishError {
    detail: String,
    final_may_be_visible: bool,
}

impl WindowsPublishError {
    pub fn final_may_be_visible(&self) -> bool {
        self.final_may_be_visible
    }
}

impl std::fmt::Display for WindowsPublishError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

#[derive(Debug)]
pub struct WindowsCredentialFile {
    file: std::fs::File,
    before_guards: Vec<std::fs::File>,
    after_guards: Vec<std::fs::File>,
}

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

    fn registered_temp_identity(&self, path: &Path) -> Result<Option<WindowsFileIdentity>, String> {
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
            return require_same_windows_identity(*expected, identity, "retained cache directory");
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
                self.revalidate_after_error(os_error("Windows cache directory open failed", error))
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
            return Err("Windows retained control directory must be a direct root child".into());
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
                return Err(
                    self.revalidate_after_error(os_error("Windows cache file open failed", error))
                );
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
            self.revalidate_after_error(os_error("Windows cache scan-directory open failed", error))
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
                    "cleanup poisoned: a directory leaf remains after exact delete-on-close".into(),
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

fn hash_stable_input_pass(file: &mut File, length: u64) -> Result<String, String> {
    file.seek(SeekFrom::Start(0))
        .map_err(|error| os_error("Windows stable-input hash seek failed", error))?;
    let mut remaining = length;
    let mut buffer = [0_u8; 64 * 1024];
    let mut hasher = Sha256::new();
    while remaining != 0 {
        let requested = usize::try_from(remaining.min(buffer.len() as u64))
            .map_err(|_| "Windows stable-input read size exceeds platform usize".to_string())?;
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
        require_same_windows_identity(self.identity, path_identity, "stable-input path rebind")?;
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

pub fn open_stable_input(path: &Path, max_bytes: u64) -> Result<WindowsStableInput, String> {
    open_stable_input_with_validator(path, max_bytes, true, false, |_, _| Ok(()))
}

const MAX_SOURCE_BYTES: u64 = 16 * 1024 * 1024;

/// Source files may be empty, but never exceed 16 MiB. The caller's declared
/// or observed length can tighten this ceiling, never expand it. Existing
/// worker input admission retains its own size policy.
pub fn open_stable_source_input(path: &Path, max_bytes: u64) -> Result<WindowsStableInput, String> {
    open_stable_input_with_validator(
        path,
        max_bytes.min(MAX_SOURCE_BYTES),
        false,
        true,
        |_, _| Ok(()),
    )
}

fn open_stable_input_with_validator(
    path: &Path,
    max_bytes: u64,
    require_nonempty: bool,
    source_guards: bool,
    validate_content: impl FnOnce(&mut File, u64) -> Result<(), String>,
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
    validate_content(&mut file, metadata.length)?;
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

pub(crate) fn open_credential(path: &Path) -> Result<WindowsCredentialFile, String> {
    open_credential_with_identity(path, false).map(|(file, _)| file)
}

/// Applies the exact protected current-user `FILE_ALL_ACCESS` DACL to a Windows
/// fixed-drive test cache directory.
pub fn secure_test_cache_root(path: &Path) -> Result<(), String> {
    fixed_drive_lexical(path)?;
    let sid = current_process_sid_string()?;
    let mut directory = open_directory(path, true)
        .map_err(|error| os_error("Windows test cache-root open failed", error))?;
    set_exact_dacl(&mut directory, &sid, WindowsAccessContract::FileAllAccess)
}

/// Applies the exact protected current-user read-only (`FILE_READ | SYNCHRONIZE`)
/// DACL to a Windows fixed-drive test cache directory (negative ACL test fixture).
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

/// Applies the exact protected current-user read-only (`FILE_READ | SYNCHRONIZE`)
/// DACL to a Windows fixed-drive test credential file.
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

    use std::fs::OpenOptions;

    use super::super::identity::WindowsStableDirectory;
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
        secure_path(
            root.path(),
            WindowsNodeKind::Directory,
            WindowsAccessContract::FileAllAccess,
        );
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
    fn expr_windows_source_binding_preserves_bytes_and_retains_ancestors() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("source");
        std::fs::create_dir(&directory).unwrap();
        let binding = WindowsStableDirectory::open(&directory).unwrap();
        assert!(std::fs::rename(&directory, root.path().join("moved")).is_err());
        assert!(std::fs::remove_dir(&directory).is_err());
        binding.revalidate().unwrap();

        let text = include_bytes!("../fs.rs");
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
        assert!(open_stable_input(&empty, 1).is_err());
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
                format!("Windows stable input exceeds the {MAX_SOURCE_BYTES}-byte admission cap")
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
        let text = include_bytes!("../fs.rs");
        write_new(&source, text);
        let link = root.path().join("linked");
        junction(&link, &actual);
        assert!(WindowsStableDirectory::open(&link).is_err());
        assert!(open_stable_source_input(&link.join("operator.rs"), text.len() as u64).is_err());
        assert!(open_stable_source_input(&link, text.len() as u64).is_err());
        let member_link = actual.join("alias");
        junction(&member_link, &actual);
        assert!(WindowsStableDirectory::open(&member_link).is_err());
        assert!(
            open_stable_source_input(&member_link.join("operator.rs"), text.len() as u64).is_err()
        );
        assert_eq!(std::fs::read(&source).unwrap(), text);
    }

    #[test]
    fn distributed_mining_windows_stable_input_real_filesystem_contract() {
        let root = tempfile::tempdir().unwrap();
        let input_path = root.path().join("operator-config.json");
        write_new(&input_path, b"abc");
        let mut input = open_stable_input(&input_path, 3).unwrap();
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
            open_stable_input(&input_path, 3)
                .unwrap_err()
                .contains("exactly one link")
        );
        std::fs::remove_file(&linked).unwrap();
    }
}
