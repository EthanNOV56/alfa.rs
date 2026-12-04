//! Process-local anonymous files under a guarded warehouse child; no publications.
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

pub(super) struct ScratchDirectory {
    path: PathBuf,
    #[cfg(windows)]
    child: Option<alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory>,
    #[cfg(windows)]
    root: alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory,
    #[cfg(unix)]
    chain: Vec<File>,
}

impl ScratchDirectory {
    pub(super) fn new(root: &Path) -> io::Result<Self> {
        #[cfg(windows)]
        let root = alfars_core::fs_util::corpus_fs::windows_lexical_absolute(root)
            .map_err(io::Error::other)?;
        #[cfg(not(windows))]
        let root = std::path::absolute(root)?;
        if root.components().any(|part| {
            part.as_os_str()
                .as_encoded_bytes()
                .eq_ignore_ascii_case(b"target")
        }) {
            return Err(io::Error::other("scratch must be outside Cargo target"));
        }
        #[cfg(windows)]
        {
            use alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory;
            let root_guard = WindowsStableDirectory::open(&root).map_err(io::Error::other)?;
            let temporary = tempfile::Builder::new()
                .prefix("research-columns-")
                .tempdir_in(&root)?;
            // After creation never use recursive TempDir cleanup on a rebound name.
            let path = temporary.keep();
            let child = WindowsStableDirectory::open(&path).map_err(io::Error::other)?;
            Ok(Self {
                path,
                root: root_guard,
                child: Some(child),
            })
        }
        #[cfg(unix)]
        {
            use rustix::fs::{CWD, Mode, OFlags, openat};
            let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
            let mut chain = vec![File::from(openat(CWD, "/", flags, Mode::empty())?)];
            for component in root.components() {
                match component {
                    std::path::Component::RootDir => {}
                    std::path::Component::Normal(name) => {
                        let parent = chain
                            .last()
                            .ok_or_else(|| io::Error::other("empty scratch directory chain"))?;
                        chain.push(File::from(openat(parent, name, flags, Mode::empty())?));
                    }
                    _ => return Err(io::Error::other("nonliteral scratch root")),
                }
            }
            let name = format!("research-columns-{}", uuid::Uuid::new_v4());
            let parent = chain
                .last()
                .ok_or_else(|| io::Error::other("empty scratch directory chain"))?;
            rustix::fs::mkdirat(parent, name.as_str(), Mode::RWXU)?;
            let child = File::from(openat(parent, name.as_str(), flags, Mode::empty())?);
            chain.push(child);
            let result = Self {
                path: root.join(name),
                chain,
            };
            result.validate()?;
            Ok(result)
        }
        #[cfg(not(any(unix, windows)))]
        Err(io::Error::other("unsupported scratch filesystem"))
    }

    #[cfg(test)]
    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn validate(&self) -> io::Result<()> {
        #[cfg(windows)]
        {
            self.root.revalidate().map_err(io::Error::other)?;
            self.child
                .as_ref()
                .ok_or_else(|| io::Error::other("closed scratch child"))?
                .revalidate()
                .map_err(io::Error::other)
        }
        #[cfg(unix)]
        {
            let mut path = PathBuf::from("/");
            let names = self.path.components().filter_map(|component| {
                if let std::path::Component::Normal(name) = component {
                    Some(name)
                } else {
                    None
                }
            });
            for (index, name) in names.enumerate() {
                path.push(name);
                let current = rustix::fs::statat(
                    rustix::fs::CWD,
                    &path,
                    rustix::fs::AtFlags::SYMLINK_NOFOLLOW,
                )?;
                let held = rustix::fs::fstat(&self.chain[index + 1])?;
                if current.st_dev != held.st_dev
                    || current.st_ino != held.st_ino
                    || rustix::fs::FileType::from_raw_mode(current.st_mode)
                        != rustix::fs::FileType::Directory
                {
                    return Err(io::Error::other("scratch directory ownership changed"));
                }
            }
            Ok(())
        }
        #[cfg(not(any(unix, windows)))]
        Err(io::Error::other("unsupported scratch filesystem"))
    }

    pub(super) fn file(&self) -> io::Result<File> {
        self.validate()?;
        #[cfg(windows)]
        {
            // tempfile uses an exclusive DELETE_ON_CLOSE file on Windows. The
            // held ancestor chain prevents redirecting its containing directory.
            tempfile::tempfile_in(&self.path)
        }
        #[cfg(unix)]
        {
            use rustix::fs::{AtFlags, Mode, OFlags};
            let directory = self
                .chain
                .last()
                .ok_or_else(|| io::Error::other("empty scratch directory chain"))?;
            let name = uuid::Uuid::new_v4().to_string();
            let file = rustix::fs::openat(
                directory,
                name.as_str(),
                OFlags::RDWR | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::RUSR | Mode::WUSR,
            )?;
            rustix::fs::unlinkat(directory, name.as_str(), AtFlags::empty())?;
            self.validate()?;
            Ok(File::from(file))
        }
        #[cfg(not(any(unix, windows)))]
        Err(io::Error::other("unsupported scratch filesystem"))
    }
}

impl Drop for ScratchDirectory {
    fn drop(&mut self) {
        if self.validate().is_err() {
            return;
        }
        #[cfg(windows)]
        {
            drop(self.child.take());
            // Only an empty generated child can be removed; never traverse it.
            let _ = std::fs::remove_dir(&self.path);
        }
        #[cfg(unix)]
        {
            if let (Some(parent), Some(name)) = (
                self.chain
                    .len()
                    .checked_sub(2)
                    .and_then(|idx| self.chain.get(idx)),
                self.path.file_name(),
            ) {
                let _ = rustix::fs::unlinkat(parent, name, rustix::fs::AtFlags::REMOVEDIR);
            }
        }
    }
}
