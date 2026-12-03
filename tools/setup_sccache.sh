#!/usr/bin/env bash
# Configure machine-local sccache in ~/.cargo/config.toml (keeping repo
# .cargo/config.toml portable) with a bounded disk cache to speed up rebuilds.
set -euo pipefail

CACHE_SIZE="${SCCACHE_CACHE_SIZE:-8G}"
CARGO_CONFIG="${HOME}/.cargo/config.toml"

if ! command -v sccache >/dev/null 2>&1; then
    echo "sccache is not installed yet." >&2
    echo "Install it first (e.g. on Ubuntu/Debian):" >&2
    echo "  sudo apt install -y sccache" >&2
    echo "Then re-run: tools/setup_sccache.sh" >&2
    exit 1
fi

mkdir -p "$(dirname "$CARGO_CONFIG")"
touch "$CARGO_CONFIG"

python3 - "$CARGO_CONFIG" "$CACHE_SIZE" <<'PY'
import re
import sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
cache_size = sys.argv[2]
text = cfg_path.read_text(encoding="utf-8")

if re.search(r"^\s*rustc-wrapper\s*=", text, re.MULTILINE):
    print(f"~/.cargo/config.toml already sets rustc-wrapper; leaving [build] unchanged.")
else:
    if re.search(r"^\s*\[build\]\s*$", text, re.MULTILINE):
        text = re.sub(
            r"(^\s*\[build\]\s*$)",
            r'\1\nrustc-wrapper = "sccache"',
            text,
            count=1,
            flags=re.MULTILINE,
        )
    else:
        text = text.rstrip() + '\n\n[build]\nrustc-wrapper = "sccache"\n'

if re.search(r"^\s*SCCACHE_CACHE_SIZE\s*=", text, re.MULTILINE):
    print(f"~/.cargo/config.toml already sets SCCACHE_CACHE_SIZE; leaving [env] unchanged.")
else:
    if re.search(r"^\s*\[env\]\s*$", text, re.MULTILINE):
        text = re.sub(
            r"(^\s*\[env\]\s*$)",
            rf'\1\nSCCACHE_CACHE_SIZE = "{cache_size}"',
            text,
            count=1,
            flags=re.MULTILINE,
        )
    else:
        text = text.rstrip() + f'\n\n[env]\nSCCACHE_CACHE_SIZE = "{cache_size}"\n'

cfg_path.write_text(text.lstrip("\n"), encoding="utf-8")
print(f"Updated {cfg_path} with rustc-wrapper = \"sccache\" and SCCACHE_CACHE_SIZE = \"{cache_size}\".")
PY

sccache --show-stats
