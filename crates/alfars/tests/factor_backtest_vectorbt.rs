//! Executable wrapper for the external-provenance VectorBT golden.

use std::path::PathBuf;
use std::process::Command;

#[test]
#[ignore = "requires vectorbt==1.1.0 Python wheel and local market data"]
fn factor_backtest_vectorbt_signed_real_data() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let configured = std::env::var_os("ALFARS_PYTHON").map(PathBuf::from);
    let local = root.join("py-alfars/.venv/bin/python");
    let python = configured.unwrap_or_else(|| {
        assert!(
            local.is_file(),
            "external VectorBT anchor requires ALFARS_PYTHON or py-alfars/.venv/bin/python; install py-alfars/tests/requirements-vectorbt.txt first"
        );
        local
    });
    let output = Command::new(python)
        .current_dir(&root)
        .args([
            "-m",
            "pytest",
            "-q",
            "py-alfars/tests/test_factor_backtest_vectorbt.py::test_factor_backtest_vectorbt_signed_real_data",
        ])
        .output()
        .expect("launch external VectorBT golden");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "external VectorBT golden failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}
