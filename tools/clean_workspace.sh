#!/usr/bin/env bash
# Tiered workspace resource monitor and safe cleanup helper for alfa.rs.
# Never deletes .data/, .artifacts/, .venv/, or the newest built wheels.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_WHEEL_DIR="$REPO_ROOT/py-alfars/dist"
WHEEL_DIR="${ALFARS_WHEEL_DIR:-$DEFAULT_WHEEL_DIR}"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"

MODE="status"
DRY_RUN=0
KEEP_WHEELS=2
STALE_DAYS=7
WARN_TARGET_GB=15
WARN_FREE_GB=50

usage() {
    cat <<'EOF'
Usage: tools/clean_workspace.sh [OPTIONS]

Inspect disk/RAM/target water levels or safely prune build artifacts.

Modes (mutually exclusive; default: --status):
  --status            Print disk, RAM/swap, target/, wheels/, and sccache status
  --soft              Remove target/maturin, prune incremental dirs older than
                      --stale-days, and prune old alfars-*.whl keeping newest N
  --prune-debug       Remove target/debug and target/maturin (keeps target/release)
  --all               Run `cargo clean` and remove target/maturin

Options:
  --dry-run           Show what would be removed without deleting anything
  --keep-wheels <N>   Number of newest wheels to keep in wheels/ (default: 2)
  --stale-days <N>    Age threshold (days) for pruning incremental caches (default: 7)
  -h, --help          Show this help message

Protected paths (never deleted):
  .data/, .artifacts/, .venv/, and the newest N wheel(s).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --status)
            MODE="status"
            shift
            ;;
        --soft)
            MODE="soft"
            shift
            ;;
        --prune-debug)
            MODE="prune-debug"
            shift
            ;;
        --all)
            MODE="all"
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --keep-wheels)
            KEEP_WHEELS="$2"
            shift 2
            ;;
        --stale-days)
            STALE_DAYS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

human_size() {
    local path="$1"
    if [[ -e "$path" ]]; then
        du -sh "$path" 2>/dev/null | awk '{print $1}'
    else
        echo "0B"
    fi
}

size_gb() {
    local path="$1"
    if [[ -e "$path" ]]; then
        du -s -BG "$path" 2>/dev/null | awk '{gsub(/G/, "", $1); print $1}'
    else
        echo "0"
    fi
}

free_disk_gb() {
    df -BG "$REPO_ROOT" | awk 'NR==2 {gsub(/G/, "", $4); print $4}'
}

print_status() {
    local free_gb target_gb
    free_gb="$(free_disk_gb)"
    target_gb="$(size_gb "$TARGET_DIR")"

    echo "=== alfa.rs Resource Water-Level Status ==="
    echo "[Disk]"
    df -h "$REPO_ROOT" | awk 'NR==1 || NR==2 {print "  " $0}'
    echo
    echo "[Memory / Swap]"
    free -h | sed 's/^/  /'
    echo
    echo "[Build Artifacts: $TARGET_DIR]"
    echo "  total:   $(human_size "$TARGET_DIR")"
    echo "  debug:   $(human_size "$TARGET_DIR/debug")"
    echo "  release: $(human_size "$TARGET_DIR/release")"
    echo "  maturin: $(human_size "$TARGET_DIR/maturin")"
    echo "  debug/incremental: $(human_size "$TARGET_DIR/debug/incremental")"
    echo
    echo "[Shared Wheel Cache: $WHEEL_DIR]"
    if [[ -d "$WHEEL_DIR" ]]; then
        local whl_count
        whl_count="$(find "$WHEEL_DIR" -maxdepth 1 -type f -name 'alfars-*.whl' | wc -l)"
        echo "  total: $(human_size "$WHEEL_DIR") ($whl_count wheel(s))"
    else
        echo "  (directory not created yet)"
    fi
    echo
    echo "[Compiler Cache: sccache]"
    if command -v sccache >/dev/null 2>&1; then
        sccache --show-stats 2>/dev/null | grep -E 'Compile requests|Cache hits|Cache size|Max cache size' | sed 's/^/  /' || echo "  sccache installed (daemon idle)"
    else
        echo "  NOT installed (optional: sudo apt install -y sccache && tools/setup_sccache.sh)"
    fi
    echo

    local alerts=0
    if (( target_gb > WARN_TARGET_GB )); then
        echo "ALERT: target/ is ${target_gb}G (> ${WARN_TARGET_GB}G threshold). Run: tools/clean_workspace.sh --soft"
        alerts=1
    fi
    if (( free_gb < WARN_FREE_GB )); then
        echo "ALERT: free disk is ${free_gb}G (< ${WARN_FREE_GB}G threshold). Run: tools/clean_workspace.sh --soft (or --prune-debug)"
        alerts=1
    fi
    if (( alerts == 0 )); then
        echo "Status: OK (target=${target_gb}G <= ${WARN_TARGET_GB}G, free_disk=${free_gb}G >= ${WARN_FREE_GB}G)."
    fi
}

rm_path() {
    local target="$1"
    if [[ ! -e "$target" ]]; then
        return 0
    fi
    local sz
    sz="$(human_size "$target")"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[dry-run] would remove: $target ($sz)"
    else
        echo "Removing: $target ($sz)"
        rm -rf "$target"
    fi
}

prune_old_wheels() {
    if [[ ! -d "$WHEEL_DIR" ]]; then
        return 0
    fi
    mapfile -t wheels < <(find "$WHEEL_DIR" -maxdepth 1 -type f -name 'alfars-*.whl' -printf '%T@ %p\n' | sort -nr | awk '{print $2}')
    local total="${#wheels[@]}"
    if (( total <= KEEP_WHEELS )); then
        echo "Wheels: $total <= keep($KEEP_WHEELS), nothing to prune."
        return 0
    fi
    for (( i=KEEP_WHEELS; i<total; i++ )); do
        rm_path "${wheels[$i]}"
    done
}

run_soft() {
    echo "=== Running --soft cleanup (dry_run=$DRY_RUN, stale_days=$STALE_DAYS, keep_wheels=$KEEP_WHEELS) ==="
    rm_path "$TARGET_DIR/maturin"

    if [[ -d "$TARGET_DIR" ]]; then
        local found_stale=0
        while IFS= read -r stale_dir; do
            [[ -z "$stale_dir" ]] && continue
            found_stale=1
            rm_path "$stale_dir"
        done < <(find "$TARGET_DIR" -path '*/incremental/*' -maxdepth 4 -mindepth 3 -type d -mtime +"$STALE_DAYS" 2>/dev/null)
        if (( found_stale == 0 )); then
            echo "Incremental caches: none older than ${STALE_DAYS} day(s)."
        fi
    fi

    prune_old_wheels
    echo
    print_status
}

run_prune_debug() {
    echo "=== Running --prune-debug cleanup (dry_run=$DRY_RUN) ==="
    rm_path "$TARGET_DIR/debug"
    rm_path "$TARGET_DIR/maturin"
    echo
    print_status
}

run_all() {
    echo "=== Running --all cleanup (dry_run=$DRY_RUN) ==="
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[dry-run] would run: cargo clean (target=$(human_size "$TARGET_DIR"))"
    else
        (cd "$REPO_ROOT" && cargo clean)
    fi
    rm_path "$TARGET_DIR/maturin"
    echo
    print_status
}

case "$MODE" in
    status)      print_status ;;
    soft)        run_soft ;;
    prune-debug) run_prune_debug ;;
    all)         run_all ;;
esac
