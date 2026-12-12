//! `fetch-tushare` logging initialization.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use time::UtcOffset;
use time::format_description::well_known::Rfc3339;
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt::time::OffsetTime;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Log timestamps in China Standard Time (UTC+8), keeping the RFC3339 shape
/// (`2026-08-17T09:49:58.316887+08:00`) so existing log tooling still parses.
fn log_timer() -> Result<OffsetTime<Rfc3339>> {
    let offset = UtcOffset::from_hms(8, 0, 0).context("+08:00 must be a valid UTC offset")?;
    Ok(OffsetTime::new(offset, Rfc3339))
}

fn file_appender(logs_dir: &Path, prefix: &str) -> Result<RollingFileAppender> {
    RollingFileAppender::builder()
        .rotation(Rotation::DAILY)
        .filename_prefix(prefix)
        .filename_suffix("log")
        .build(logs_dir)
        .with_context(|| format!("cannot open rolling log under {}", logs_dir.display()))
}

/// Initialize console and daily rolling-file logging under `<save_dir>/logs`
/// with the default `fetch-tushare` filename prefix.
pub fn init(logs_dir: &Path) -> Result<PathBuf> {
    init_with_prefix(logs_dir, "fetch-tushare")
}

/// Initialize console and daily rolling-file logging under `<save_dir>/logs`
/// with a caller-specified binary filename prefix (reused by `fetch-tushare`
/// and `fetch-akshare`).
pub fn init_with_prefix(logs_dir: &Path, prefix: &str) -> Result<PathBuf> {
    let file_appender = file_appender(logs_dir, prefix)?;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        EnvFilter::new(
            "warn,alfars_cli::ingest=info,alfars_data::storage::sources=info,fetch_tushare=info,fetch_akshare=info",
        )
    });
    let stderr_timer = log_timer()?;
    let file_timer = log_timer()?;

    tracing_subscriber::registry()
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_timer(stderr_timer)
                .with_writer(std::io::stderr)
                .with_ansi(false)
                .with_target(false),
        )
        .with(
            tracing_subscriber::fmt::layer()
                .with_timer(file_timer)
                .with_writer(file_appender)
                .with_ansi(false)
                .with_target(false),
        )
        .try_init()
        .with_context(|| format!("cannot initialize {prefix} logging"))?;

    INITIALIZED.store(true, Ordering::Release);
    Ok(logs_dir.to_path_buf())
}

/// Whether the process logger is ready to receive fatal startup errors.
pub fn is_initialized() -> bool {
    INITIALIZED.load(Ordering::Acquire)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_missing_log_directory() {
        let root = tempfile::tempdir().unwrap();
        let logs_dir = root.path().join("nested/logs");
        assert!(!logs_dir.exists());
        let appender = file_appender(&logs_dir, "fetch-tushare").unwrap();
        drop(appender);
        assert!(logs_dir.is_dir());
        let files: Vec<_> = std::fs::read_dir(logs_dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(files.len(), 1);
        assert!(files[0].to_string_lossy().starts_with("fetch-tushare."));
        assert!(files[0].to_string_lossy().ends_with(".log"));
    }

    #[test]
    fn rejects_log_directory_that_is_a_file() {
        let root = tempfile::tempdir().unwrap();
        let invalid = root.path().join("logs");
        std::fs::write(&invalid, b"not a directory").unwrap();
        let error = file_appender(&invalid, "fetch-tushare")
            .unwrap_err()
            .to_string();
        assert!(error.contains("cannot open rolling log"));
    }
}
