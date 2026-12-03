# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability, credential leak, or unsafe memory/FFI
issue in `alfa.rs`, please report it privately rather than opening a public
GitHub issue:

- **Private Advisory**: [GitHub Security Advisories](https://github.com/EthanNOV56/alfa.rs/security/advisories/new)
- **Maintainer Contact**: `EthanNOV56@users.noreply.github.com` (Subject: `[SECURITY] alfa.rs: <short summary>`)

Please include:
- A clear description of the issue and affected crate/module.
- Minimal reproduction steps or proof-of-concept.
- Potential impact (e.g., memory unsafety across PyO3 FFI, credential exposure, supply-chain advisory).

## Scope & Built-in Defenses

- Workspace-wide `#![deny(unsafe_code)]`, `unwrap_used = "deny"`, and `panic = "deny"` baselines enforced by `Cargo.toml` and `tools/check_policy.py`.
- Supply-chain, RustSec advisory, crate-ban, registry-pinning, and license enforcement via `deny.toml` (`cargo deny check advisories bans sources licenses`).
- Market-data credentials must reside exclusively in local gitignored `.env` files or environment variables and are never logged or archived.
