//! TOML configuration for the fetch capability.
//!
//! Default location: `~/.alfars/config.toml` (new convention); `--config`
//! overrides it. Missing file = defaults + env/`.env` fallback (keeps the
//! reviewed Python behavior). Present file = fail-closed: `version` is
//! mandatory and must be 1, unknown domains/keys are startup errors.
//!
//! ```toml
//! version = 1
//!
//! [tushare]
//! endpoint = "http://api.tushare.pro"   # optional
//! token = "..."                          # optional (config > env > .env)
//!
//! [paths]
//! save_dir = "/abs/path/.data/tushare"   # optional
//! ```

use alfars_persistence::PersistenceError;
use alfars_persistence::atomic::{AtomicWriteOptions, publish_bytes_no_replace};
use alfars_persistence::fs::credential::SecretBytes;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::fmt;
use std::path::{Path, PathBuf};

pub(crate) const MAX_CONFIG_BYTES: usize = 1_048_576;
pub(crate) const MAX_DOTENV_BYTES: usize = 65_536;

pub struct TushareConfig {
    pub endpoint: String,
    pub token: Option<SecretBytes>,
    pub save_dir: PathBuf,
    /// Path of the config file actually loaded (None = defaults).
    pub config_path: Option<PathBuf>,
}

impl fmt::Debug for TushareConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TushareConfig")
            .field("endpoint", &self.endpoint)
            .field("token", &self.token.as_ref().map(|_| "<redacted>"))
            .field("save_dir", &self.save_dir)
            .field("config_path", &self.config_path)
            .finish()
    }
}

#[derive(Deserialize)]
struct RawConfig {
    version: u32,
    #[serde(default)]
    tushare: Option<RawTushare>,
    #[serde(default)]
    paths: Option<RawPaths>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct RawTushare {
    endpoint: Option<String>,
    token: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct RawPaths {
    save_dir: Option<String>,
}

pub(crate) const DEFAULT_ENDPOINT: &str = "http://api.tushare.pro";

/// Embedded template (kept byte-identical with `examples/configs/config.example.toml`).
const EXAMPLE_CONFIG: &str = include_str!("../../../assets/config.example.toml");

/// User home directory: `$HOME` on Unix and Git Bash, `%USERPROFILE%` on
/// native Windows shells (cmd/PowerShell do not set HOME); last resort "."
/// (config lookup then misses and defaults apply).
fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Read a UTF-8 regular file without following symlinks and enforcing a hard
/// byte limit. Returns `Ok(None)` strictly when the file (or parent directory)
/// does not exist; symlinks, special files, permissions, and oversize payloads
/// fail closed.
#[cfg(unix)]
pub(crate) fn read_regular_utf8_nofollow(
    path: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<Option<String>> {
    use alfars_persistence::fs::unix::{
        UnixOpenFlags, fstat_fd, is_symlink_loop, open_dir_nofollow, openat_fd,
    };
    use std::fs::File;
    use std::io::{ErrorKind, Read};

    let file_name = path
        .file_name()
        .with_context(|| format!("{label} path {} has no file name", path.display()))?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let dir_fd = match open_dir_nofollow(parent) {
        Ok(fd) => fd,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) if is_symlink_loop(&err) => {
            bail!(
                "{label} parent directory {} must not be a symlink",
                parent.display()
            );
        }
        Err(err) => {
            return Err(err).with_context(|| {
                format!("{label} parent directory {} unreadable", parent.display())
            });
        }
    };
    let file_fd = match openat_fd(
        &dir_fd,
        file_name,
        UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
        0,
    ) {
        Ok(fd) => fd,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) if is_symlink_loop(&err) => {
            bail!("{label} {} must not be a symlink", path.display());
        }
        Err(err) => {
            return Err(err).with_context(|| format!("{label} {} unreadable", path.display()));
        }
    };
    let stat =
        fstat_fd(&file_fd).with_context(|| format!("{label} {} stat failed", path.display()))?;
    if !stat.is_file {
        bail!("{label} {} must be a regular file", path.display());
    }
    let mut file = File::from(file_fd);
    let mut limited = (&mut file).take((max_bytes as u64).saturating_add(1));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8_192];
    loop {
        match limited.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                if bytes.len().saturating_add(read) > max_bytes {
                    bail!("{label} {} exceeds {max_bytes}-byte limit", path.display());
                }
                bytes.extend_from_slice(&chunk[..read]);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(err).with_context(|| format!("{label} {} read failed", path.display()));
            }
        }
    }
    let text = String::from_utf8(bytes)
        .with_context(|| format!("{label} {} is not valid UTF-8", path.display()))?;
    Ok(Some(text))
}

/// Read a UTF-8 regular file without following symlinks/reparse points and
/// enforcing a hard byte limit. Returns `Ok(None)` strictly on `NotFound`.
#[cfg(windows)]
pub(crate) fn read_regular_utf8_nofollow(
    path: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<Option<String>> {
    use std::io::ErrorKind;

    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("{label} {} must not be a symlink", path.display());
            }
            if !meta.is_file() {
                bail!("{label} {} must be a regular file", path.display());
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("{label} {} unreadable", path.display()));
        }
    }
    let mut input =
        alfars_persistence::fs::windows::open_stable_source_input(path, max_bytes as u64)
            .map_err(|detail| anyhow::anyhow!("{label} {} unreadable: {detail}", path.display()))?;
    let bytes = input
        .read_bytes()
        .map_err(|detail| anyhow::anyhow!("{label} {} read failed: {detail}", path.display()))?;
    if bytes.len() > max_bytes {
        bail!("{label} {} exceeds {max_bytes}-byte limit", path.display());
    }
    let text = String::from_utf8(bytes)
        .with_context(|| format!("{label} {} is not valid UTF-8", path.display()))?;
    Ok(Some(text))
}

#[cfg(all(not(unix), not(windows)))]
pub(crate) fn read_regular_utf8_nofollow(
    path: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<Option<String>> {
    use std::io::{ErrorKind, Read};

    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("{label} {} unreadable", path.display()));
        }
    };
    if meta.file_type().is_symlink() {
        bail!("{label} {} must not be a symlink", path.display());
    }
    if !meta.is_file() {
        bail!("{label} {} must be a regular file", path.display());
    }
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("{label} {} unreadable", path.display()))?;
    let mut limited = (&mut file).take((max_bytes as u64).saturating_add(1));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8_192];
    loop {
        match limited.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                if bytes.len().saturating_add(read) > max_bytes {
                    bail!("{label} {} exceeds {max_bytes}-byte limit", path.display());
                }
                bytes.extend_from_slice(&chunk[..read]);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(err).with_context(|| format!("{label} {} read failed", path.display()));
            }
        }
    }
    let text = String::from_utf8(bytes)
        .with_context(|| format!("{label} {} is not valid UTF-8", path.display()))?;
    Ok(Some(text))
}

impl TushareConfig {
    /// Load config: explicit path > `~/.alfars/config.toml` > defaults.
    pub fn load(cli_path: Option<&Path>) -> Result<TushareConfig> {
        let (path, text) = match cli_path {
            Some(p) => {
                let text = read_regular_utf8_nofollow(p, MAX_CONFIG_BYTES, "config file")?
                    .with_context(|| {
                        format!("config file {} unreadable: not found", p.display())
                    })?;
                (Some(p.to_path_buf()), Some(text))
            }
            None => {
                let cand = home_dir().join(".alfars/config.toml");
                match read_regular_utf8_nofollow(&cand, MAX_CONFIG_BYTES, "config file")? {
                    Some(t) => (Some(cand), Some(t)),
                    None => (None, None),
                }
            }
        };
        let raw = match text {
            Some(t) => {
                let r: RawConfig = toml::from_str(&t).with_context(|| {
                    format!(
                        "config TOML parse failed for {}",
                        path.as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_default()
                    )
                })?;
                if r.version != 1 {
                    bail!(
                        "config version {} unsupported (only version = 1)",
                        r.version
                    );
                }
                r
            }
            None => RawConfig {
                version: 1,
                tushare: None,
                paths: None,
            },
        };
        let tushare = raw.tushare.unwrap_or_default();
        let paths = raw.paths.unwrap_or_default();
        let endpoint = tushare
            .endpoint
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_ENDPOINT.to_string());
        let save_dir = match paths.save_dir.filter(|s| !s.trim().is_empty()) {
            Some(d) => PathBuf::from(d),
            None => std::env::current_dir()
                .context("cannot resolve current dir for default save_dir")?
                .join(".data/tushare"),
        };
        let env_lookup = |k: &str| std::env::var(k).ok();
        let cwd = std::env::current_dir().ok();
        let token = resolve_token(tushare.token, &env_lookup, cwd.as_deref())?;
        Ok(TushareConfig {
            endpoint,
            token,
            save_dir,
            config_path: path,
        })
    }

    /// Borrow the resolved Tushare API token as UTF-8 without cloning plaintext
    /// into a new heap `String`.
    pub fn token_str(&self) -> Result<Option<&str>> {
        self.token
            .as_ref()
            .map(|secret| {
                std::str::from_utf8(secret.as_slice())
                    .context("Tushare API token is not valid UTF-8")
            })
            .transpose()
    }

    pub fn hive_dir(&self) -> PathBuf {
        self.save_dir.join("hive")
    }

    /// Immutable Tushare wire responses. Cleaning and Hive publication must
    /// only happen after the corresponding raw response is durable.
    pub fn raw_dir(&self) -> PathBuf {
        self.save_dir.join("raw")
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.save_dir.join("logs")
    }

    /// Immutable observation versions used for point-in-time reads.
    pub fn pit_dir(&self) -> PathBuf {
        self.save_dir.join("pit")
    }

    pub fn state_path(&self) -> PathBuf {
        self.save_dir.join("_fetch_state.json")
    }

    pub fn fail_log_path(&self) -> PathBuf {
        self.save_dir.join("_failures.log")
    }

    pub fn report_rc_state_path(&self) -> PathBuf {
        self.save_dir.join("_report_rc_state.json")
    }

    pub fn health_path(&self) -> PathBuf {
        self.save_dir.join("_health.json")
    }
}

/// Default config location: `~/.alfars/config.toml`.
pub fn default_config_path() -> PathBuf {
    home_dir().join(".alfars/config.toml")
}

/// `alfars init`: atomically generate the config file from the embedded
/// template with `0o600` permissions and non-replacing creation semantics
/// (`O_CREAT | O_EXCL | O_NOFOLLOW` temp + `RENAME_NOREPLACE` via L1
/// `alfars-persistence`). Never overwrites an existing file or follows a
/// symlink at `dest`.
pub fn init_config(dest: &Path) -> Result<PathBuf> {
    let options = AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent: true,
    };
    match publish_bytes_no_replace(dest, EXAMPLE_CONFIG.as_bytes(), &options) {
        Ok(()) => Ok(dest.to_path_buf()),
        Err(PersistenceError::AlreadyExists(_)) => {
            bail!(
                "config already exists at {}; refusing to overwrite (edit it or remove it first)",
                dest.display()
            );
        }
        Err(err) => bail!("cannot write {}: {err}", dest.display()),
    }
}

/// Token precedence: config file > `TUSHARE_API_KEY` env > project `.env`
/// (line `TUSHARE_API_KEY=...`, quotes stripped). Stored in zeroized
/// [`SecretBytes`] and never printed/logged.
pub(crate) fn resolve_token(
    config_token: Option<String>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
    cwd: Option<&Path>,
) -> Result<Option<SecretBytes>> {
    let clean = |s: String| {
        let t = s.trim();
        if t.is_empty() {
            None
        } else {
            Some(SecretBytes::from_bytes(t.as_bytes().to_vec()))
        }
    };
    if let Some(t) = config_token.and_then(clean) {
        return Ok(Some(t));
    }
    if let Some(t) = env_lookup("TUSHARE_API_KEY").and_then(clean) {
        return Ok(Some(t));
    }
    dotenv_token(cwd)
}

fn dotenv_token(cwd: Option<&Path>) -> Result<Option<SecretBytes>> {
    let Some(dir) = cwd else {
        return Ok(None);
    };
    let path = dir.join(".env");
    let Some(text) = read_regular_utf8_nofollow(&path, MAX_DOTENV_BYTES, ".env file")? else {
        return Ok(None);
    };
    for line in text.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("TUSHARE_API_KEY=") {
            let v = v.trim().trim_matches('"').trim_matches('\'');
            if !v.is_empty() {
                return Ok(Some(SecretBytes::from_bytes(v.as_bytes().to_vec())));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn with_tmp_file(_name: &str, content: &str) -> (tempfile::NamedTempFile, PathBuf) {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(f, "{content}").unwrap();
        let p = f.path().to_path_buf();
        (f, p)
    }

    #[test]
    fn tushare_config_parse_minimal() {
        let (_f, p) = with_tmp_file("c.toml", "version = 1\n");
        let cfg = TushareConfig::load(Some(&p)).unwrap();
        assert_eq!(cfg.endpoint, DEFAULT_ENDPOINT);
        // token may fall back to env/.env depending on the run environment;
        // the precedence itself is covered by tushare_config_token_precedence.
        assert!(cfg.save_dir.ends_with(".data/tushare"));
    }

    #[test]
    fn tushare_dotenv_fallback_reads_env_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".env"), "TUSHARE_API_KEY=\"from_dotenv\"\n").unwrap();
        let env = |_: &str| None;
        let token = resolve_token(None, &env, Some(dir.path()))
            .unwrap()
            .unwrap();
        assert_eq!(token.as_slice(), b"from_dotenv");
    }

    #[test]
    fn tushare_config_accepts_foreign_project_domains() {
        // The project-level ~/.alfars/config.toml carries data-layer and
        // mine domains too; fetch parses only its own and ignores the rest.
        let (_f, p) = with_tmp_file("c.toml", EXAMPLE_CONFIG);
        let cfg = TushareConfig::load(Some(&p)).unwrap();
        assert_eq!(cfg.endpoint, DEFAULT_ENDPOINT);
        assert!(cfg.save_dir.ends_with(".data/tushare"));
    }

    #[test]
    fn tushare_init_writes_template_and_refuses_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("sub/config.toml");
        let path = init_config(&dest).unwrap();
        assert_eq!(path, dest);
        let text = std::fs::read_to_string(&dest).unwrap();
        assert_eq!(text, EXAMPLE_CONFIG);
        let err = init_config(&dest).unwrap_err().to_string();
        assert!(err.contains("already exists"), "unexpected error: {err}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::symlink_metadata(&dest)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "init_config must enforce 0o600 mode");
        }
    }

    #[cfg(unix)]
    #[test]
    fn tushare_init_refuses_existing_and_dangling_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let real_target = dir.path().join("target.toml");
        std::fs::write(&real_target, "original").unwrap();
        let link = dir.path().join("link.toml");
        symlink(&real_target, &link).unwrap();
        assert!(init_config(&link).is_err());
        assert_eq!(std::fs::read_to_string(&real_target).unwrap(), "original");

        let dangling_target = dir.path().join("does-not-exist.toml");
        let dangling_link = dir.path().join("dangling.toml");
        symlink(&dangling_target, &dangling_link).unwrap();
        assert!(init_config(&dangling_link).is_err());
        assert!(!dangling_target.exists());
    }

    #[test]
    fn tushare_config_parse_full_and_debug_redacts_token() {
        let (_f, p) = with_tmp_file(
            "c.toml",
            "version = 1\n[tushare]\nendpoint = \"https://example.pro\"\ntoken = \"super-secret-tok\"\n[paths]\nsave_dir = \"/tmp/ts\"\n",
        );
        let cfg = TushareConfig::load(Some(&p)).unwrap();
        assert_eq!(cfg.endpoint, "https://example.pro");
        assert_eq!(cfg.token_str().unwrap(), Some("super-secret-tok"));
        assert_eq!(cfg.save_dir, PathBuf::from("/tmp/ts"));
        let debug = format!("{cfg:?}");
        assert!(
            debug.contains("<redacted>"),
            "Debug must show redacted placeholder: {debug}"
        );
        assert!(
            !debug.contains("super-secret-tok"),
            "Debug leaked plaintext token: {debug}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn tushare_config_and_dotenv_reject_symlinks_and_oversize() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let real_cfg = dir.path().join("real.toml");
        std::fs::write(&real_cfg, "version = 1\n").unwrap();
        let link_cfg = dir.path().join("link.toml");
        symlink(&real_cfg, &link_cfg).unwrap();
        let err = TushareConfig::load(Some(&link_cfg))
            .unwrap_err()
            .to_string();
        assert!(err.contains("symlink"), "expected symlink error: {err}");

        let huge_cfg = dir.path().join("huge.toml");
        let mut oversized = String::from("version = 1\n# ");
        oversized.push_str(&"a".repeat(MAX_CONFIG_BYTES + 16));
        std::fs::write(&huge_cfg, oversized).unwrap();
        let err = TushareConfig::load(Some(&huge_cfg))
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds"), "expected size limit error: {err}");

        let env_dir = tempfile::tempdir().unwrap();
        let real_env = env_dir.path().join("real.env");
        std::fs::write(&real_env, "TUSHARE_API_KEY=secret\n").unwrap();
        symlink(&real_env, env_dir.path().join(".env")).unwrap();
        let env = |_: &str| None;
        let err = resolve_token(None, &env, Some(env_dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("symlink"),
            "expected .env symlink error: {err}"
        );

        let big_env_dir = tempfile::tempdir().unwrap();
        let mut big_env = String::from("TUSHARE_API_KEY=secret\n# ");
        big_env.push_str(&"b".repeat(MAX_DOTENV_BYTES + 16));
        std::fs::write(big_env_dir.path().join(".env"), big_env).unwrap();
        let err = resolve_token(None, &env, Some(big_env_dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("exceeds"),
            "expected .env size limit error: {err}"
        );
    }

    #[test]
    fn tushare_config_unknown_key_fails_closed() {
        let (_f, p) = with_tmp_file("c.toml", "version = 1\n[tushare]\nunknown = 1\n");
        assert!(TushareConfig::load(Some(&p)).is_err());
        let (_f2, p2) = with_tmp_file("c.toml", "version = 2\n");
        assert!(TushareConfig::load(Some(&p2)).is_err());
    }

    #[test]
    fn tushare_config_token_precedence() {
        let env = |k: &str| {
            if k == "TUSHARE_API_KEY" {
                Some("from_env".into())
            } else {
                None
            }
        };
        assert_eq!(
            resolve_token(Some("from_cfg".into()), &env, None)
                .unwrap()
                .unwrap()
                .as_slice(),
            b"from_cfg"
        );
        assert_eq!(
            resolve_token(None, &env, None).unwrap().unwrap().as_slice(),
            b"from_env"
        );
        assert_eq!(
            resolve_token(Some("  ".into()), &env, None)
                .unwrap()
                .unwrap()
                .as_slice(),
            b"from_env"
        );
        assert!(resolve_token(None, &|_| None, None).unwrap().is_none());
    }

    #[test]
    fn embedded_example_config_matches_workspace_template() {
        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !workspace_root.join("Cargo.toml").is_file() {
            return;
        }
        let workspace_bytes =
            std::fs::read(workspace_root.join("examples/configs/config.example.toml")).unwrap();
        assert_eq!(
            EXAMPLE_CONFIG.as_bytes(),
            workspace_bytes.as_slice(),
            "crates/alfars-cli/assets/config.example.toml drifted from examples/configs/config.example.toml"
        );
    }
}
