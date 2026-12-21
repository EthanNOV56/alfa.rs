//! Synthetic hand calculation shared with the independent NumPy T2 oracle.

use alfars_executor::{
    MatrixCostDecl, RebalanceSchedule, T2SizingMode, TradableState, serial_matrix_t2_slice_gross,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    booksize: f64,
    weights: Vec<[f64; 2]>,
    open_prices: Vec<[f64; 2]>,
    vwap: Vec<[f64; 2]>,
    close: Vec<[f64; 2]>,
    skip_rebalance: Vec<bool>,
    buy_fee: f64,
    sell_fee: f64,
    buy_slippage: f64,
    sell_slippage: f64,
    expected: Expected,
}

#[derive(Deserialize)]
struct Expected {
    gross_pnl: Vec<f64>,
    net_pnl: Vec<f64>,
}

#[test]
fn fixed_book_open_sizing_vwap_execution() {
    let case: Case = serde_json::from_str(include_str!("t2_open_vwap.json")).unwrap();
    let n = case.weights.len();
    let cost = MatrixCostDecl {
        buy_fee: case.buy_fee,
        sell_fee: case.sell_fee,
        buy_slippage: case.buy_slippage,
        sell_slippage: case.sell_slippage,
    };
    let out = serial_matrix_t2_slice_gross(
        case.weights.as_flattened(),
        case.close.as_flattened(),
        Some(case.open_prices.as_flattened()),
        case.vwap.as_flattened(),
        &vec![TradableState::Normal; n * 2],
        n,
        2,
        &cost,
        None,
        T2SizingMode::FixedAtDecision,
        &RebalanceSchedule::Daily,
        1,
        1e-12,
        true, // Fixed budget with partial investment.
        false,
        Some(&case.skip_rebalance),
    )
    .unwrap();
    // The kernel's pnl is per unit book. Its ret uses invested assets instead.
    for t in 0..n {
        let gross = out.gross_pnl[t] * case.booksize;
        let net = out.net.pnl[t] * case.booksize;
        assert!(
            (gross - case.expected.gross_pnl[t]).abs() < 1e-10,
            "gross t={t}"
        );
        assert!((net - case.expected.net_pnl[t]).abs() < 1e-10, "net t={t}");
    }
}
