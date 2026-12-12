//! Executable wrapper for the T3 external-provenance VectorBT golden.

use std::path::PathBuf;
use std::process::Command;

#[test]
#[ignore = "requires vectorbt==1.1.0 Python wheel and local market data"]
fn account_matrix_vectorbt_flat_cost_real_data() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let python = std::env::var_os("ALFARS_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("py-alfars/.venv/bin/python"));
    assert!(
        python.is_file(),
        "the pinned VectorBT test environment is absent"
    );
    let output = Command::new(python)
        .current_dir(&root)
        .args([
            "-m",
            "pytest",
            "-q",
            "py-alfars/tests/test_account_backtest_vectorbt.py::test_account_matrix_vectorbt_flat_cost_real_data",
        ])
        .output()
        .expect("launch the external T3 VectorBT anchor");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "external T3 VectorBT anchor failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}
