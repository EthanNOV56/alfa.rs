//! Closed Windows filesystem predicate for the reconstructible worker cache.

#[cfg(windows)]
mod identity;
mod path;
#[cfg(windows)]
mod publish;
#[cfg(windows)]
mod storage;

#[cfg(windows)]
pub(crate) use path::parse_windows_fixed_path_text;
pub use path::{WindowsFileIdentity, WindowsNodeKind};

#[cfg(windows)]
pub use identity::{
    WindowsExecutionError, WindowsExecutionPathShape, WindowsStableDirectory,
    execution_identity_scratch_bytes, execution_metadata_scratch_bytes,
};
#[cfg(windows)]
pub(crate) use identity::{execution_inspect_physical_object, inspect_physical_object};

#[cfg(windows)]
pub(crate) use publish::open_credential;
#[cfg(windows)]
pub use publish::{
    WindowsCacheContext, WindowsCredentialFile, WindowsPublishError, WindowsStableInput,
    open_stable_input, open_stable_source_input,
};
#[cfg(windows)]
#[doc(hidden)]
pub use publish::{
    secure_test_cache_root, secure_test_cache_root_read_only, secure_test_credential,
};

#[cfg(windows)]
pub use storage::{
    WINDOWS_SHARE_READ, WindowsStableFile, create_ntfs_directories, execution_create_directories,
    execution_join_path, execution_move_verified_file, execution_path_exists_nofollow,
    execution_remove_verified_file_optional, execution_sync_directory,
    execution_write_verified_atomic_file_with_hook, move_verified_file,
    normalize_absolute_fixed_path, remove_verified_file, validate_fixed_ntfs_volume,
    windows_wide_string_size_bytes, write_verified_atomic_file_with_hook,
};
