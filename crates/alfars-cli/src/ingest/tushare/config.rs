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

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TushareConfig {
    pub endpoint: String,
    pub token: Option<String>,
    pub save_dir: PathBuf,
    /// Path of the config file actually loaded (None = defaults).
    pub config_path: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    version: u32,
    #[serde(default)]
    tushare: Option<RawTushare>,
    #[serde(default)]
    paths: Option<RawPaths>,
}

#[derive(Debug, Default, Deserialize)]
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

pub const DEFAULT_ENDPOINT: &str = "http://api.tushare.pro";

/// Embedded template (single source of truth with `examples/configs/config.example.toml`).
pub const EXAMPLE_CONFIG: &str =
    include_str!("../../../../../examples/configs/config.example.toml");

/// User home directory: `$HOME` on Unix and Git Bash, `%USERPROFILE%` on
/// native Windows shells (cmd/PowerShell do not set HOME); last resort "."
/// (config lookup then misses and defaults apply).
fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

impl TushareConfig {
    /// Load config: explicit path > `~/.alfars/config.toml` > defaults.
    pub fn load(cli_path: Option<&Path>) -> Result<TushareConfig> {
        let (path, text) = match cli_path {
            Some(p) => (
                Some(p.to_path_buf()),
                Some(
                    std::fs::read_to_string(p)
                        .with_context(|| format!("config file {} unreadable", p.display()))?,
                ),
            ),
            None => {
                let cand = home_dir().join(".alfars/config.toml");
                match std::fs::read_to_string(&cand) {
                    Ok(t) => (Some(cand), Some(t)),
                    Err(_) => (None, None),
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
        let token = resolve_token(tushare.token, &env_lookup, cwd.as_deref());
        Ok(TushareConfig {
            endpoint,
            token,
            save_dir,
            config_path: path,
        })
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

    pub fn lock_path(&self) -> PathBuf {
        self.save_dir.join("_fetch.lock")
    }

    pub fn health_path(&self) -> PathBuf {
        self.save_dir.join("_health.json")
    }
}

/// Default config location: `~/.alfars/config.toml`.
pub fn default_config_path() -> PathBuf {
    home_dir().join(".alfars/config.toml")
}

/// `fetch-tushare init`: generate the config file from the embedded
/// template. Fail-closed on existing file (never overwrite a user config).
pub fn init_config(dest: &Path) -> Result<PathBuf> {
    if dest.exists() {
        bail!(
            "config already exists at {}; refusing to overwrite (edit it or remove it first)",
            dest.display()
        );
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    std::fs::write(dest, EXAMPLE_CONFIG)
        .with_context(|| format!("cannot write {}", dest.display()))?;
    Ok(dest.to_path_buf())
}

/// Token precedence: config file > `TUSHARE_API_KEY` env > project `.env`
/// (line `TUSHARE_API_KEY=...`, quotes stripped). Never printed/logged.
pub fn resolve_token(
    config_token: Option<String>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
    cwd: Option<&Path>,
) -> Option<String> {
    let clean = |s: String| {
        let t = s.trim().to_string();
        if t.is_empty() { None } else { Some(t) }
    };
    if let Some(t) = config_token.and_then(clean) {
        return Some(t);
    }
    if let Some(t) = env_lookup("TUSHARE_API_KEY").and_then(clean) {
        return Some(t);
    }
    dotenv_token(cwd)
}

fn dotenv_token(cwd: Option<&Path>) -> Option<String> {
    let path = cwd?.join(".env");
    let text = std::fs::read_to_string(path).ok()?;
    for line in text.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("TUSHARE_API_KEY=") {
            let v = v.trim().trim_matches('"').trim_matches('\'').to_string();
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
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
        assert_eq!(
            resolve_token(None, &env, Some(dir.path())).as_deref(),
            Some("from_dotenv")
        );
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
        assert!(init_config(&dest).is_err());
    }

    #[test]
    fn tushare_config_parse_full() {
        let (_f, p) = with_tmp_file(
            "c.toml",
            "version = 1\n[tushare]\nendpoint = \"https://example.pro\"\ntoken = \"tok\"\n[paths]\nsave_dir = \"/tmp/ts\"\n",
        );
        let cfg = TushareConfig::load(Some(&p)).unwrap();
        assert_eq!(cfg.endpoint, "https://example.pro");
        assert_eq!(cfg.token.as_deref(), Some("tok"));
        assert_eq!(cfg.save_dir, PathBuf::from("/tmp/ts"));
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
            resolve_token(Some("from_cfg".into()), &env, None).as_deref(),
            Some("from_cfg")
        );
        assert_eq!(resolve_token(None, &env, None).as_deref(), Some("from_env"));
        assert_eq!(
            resolve_token(Some("  ".into()), &env, None).as_deref(),
            Some("from_env")
        );
        assert_eq!(resolve_token(None, &|_| None, None), None);
    }
}
