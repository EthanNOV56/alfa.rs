//! First-class open-source quantitative factor catalogs:
//! - Microsoft Qlib Alpha158 (`158` factors)
//! - WorldQuant Alpha101 (`101` factors: `82` price-volume + `19` industry/cap)
//! - Guotai Junan Alpha191 (`191` factors: `186` price-volume + `5` benchmark)

mod alpha101;
mod alpha158;
mod alpha191;

pub use alpha101::{
    ALPHA101_INDUSTRY_EXPRESSIONS, ALPHA101_PRICE_VOLUME_EXPRESSIONS, alpha101_expressions,
};
pub use alpha158::ALPHA158_EXPRESSIONS;
pub use alpha191::{
    ALPHA191_BENCHMARK_EXPRESSIONS, ALPHA191_PRICE_VOLUME_EXPRESSIONS, alpha191_expressions,
};

/// Return all 158 Microsoft Qlib Alpha158 `(name, expression)` entries.
pub fn alpha158_catalog() -> &'static [(&'static str, &'static str)] {
    ALPHA158_EXPRESSIONS
}

/// Return the 82 WorldQuant Alpha101 pure OHLCV + VWAP `(name, expression)` entries.
pub fn alpha101_price_volume_catalog() -> &'static [(&'static str, &'static str)] {
    ALPHA101_PRICE_VOLUME_EXPRESSIONS
}

/// Return the 19 WorldQuant Alpha101 industry/cap `(name, expression)` entries.
pub fn alpha101_industry_catalog() -> &'static [(&'static str, &'static str)] {
    ALPHA101_INDUSTRY_EXPRESSIONS
}

/// Return all 101 WorldQuant Alpha101 `(name, expression)` entries sorted `alpha001`..`alpha101`.
pub fn alpha101_catalog() -> Vec<(&'static str, &'static str)> {
    alpha101_expressions()
}

/// Return the 186 Guotai Junan Alpha191 pure OHLCV + `amount` + `vwap` `(name, expression)` entries.
pub fn alpha191_price_volume_catalog() -> &'static [(&'static str, &'static str)] {
    ALPHA191_PRICE_VOLUME_EXPRESSIONS
}

/// Return the 5 Guotai Junan Alpha191 benchmark-index `(name, expression)` entries.
pub fn alpha191_benchmark_catalog() -> &'static [(&'static str, &'static str)] {
    ALPHA191_BENCHMARK_EXPRESSIONS
}

/// Return all 191 Guotai Junan Alpha191 `(name, expression)` entries sorted `alpha191_001`..`alpha191_191`.
pub fn alpha191_catalog() -> Vec<(&'static str, &'static str)> {
    alpha191_expressions()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use alfars_contracts::domain_ids::expr::FactorId;
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::ids::{FieldName, InstrumentId};
    use alfars_core::time::TradingDate;
    use alfars_data::{Panel, PanelCore, PanelPriceBasis};

    use crate::{
        EvalEngine, ExprInput, OperatorRegistry, PreparedEvalRequest, parse_checked_expression,
    };

    use super::*;

    fn synthetic_catalog_panel(n_rows: usize, n_instr: usize) -> Panel {
        let dates: Vec<TradingDate> = (1..=n_rows)
            .map(|t| TradingDate::from_days(19_723 + t as u64))
            .collect();
        let instruments: Vec<InstrumentId> =
            (1..=n_instr).map(|i| InstrumentId::new(i as u64)).collect();

        let total = n_rows * n_instr;
        let mut open = vec![0.0_f64; total];
        let mut high = vec![0.0_f64; total];
        let mut low = vec![0.0_f64; total];
        let mut close = vec![0.0_f64; total];
        let mut prev_close = vec![0.0_f64; total];
        let mut volume = vec![0.0_f64; total];
        let mut amount = vec![0.0_f64; total];
        let mut vwap = vec![0.0_f64; total];
        let mut industry = vec![0.0_f64; total];
        let mut cap = vec![0.0_f64; total];
        let mut benchmark_open = vec![0.0_f64; total];
        let mut benchmark_close = vec![0.0_f64; total];

        // Deterministic xorshift64* synthetic price/volume generator (explicitly synthetic test fixture).
        let mut state: u64 = 0x2026_1212_abcd_ef01;
        let mut next_u = || -> f64 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let v = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            ((v >> 11) as f64) / ((1_u64 << 53) as f64)
        };

        let mut cur_px: Vec<f64> = (0..n_instr).map(|i| 12.0 + 3.5 * (i as f64)).collect();
        let mut bench_px = 3500.0_f64;

        for t in 0..n_rows {
            let b_ret = (next_u() - 0.49) * 0.025;
            let b_open = bench_px * (1.0 + (next_u() - 0.5) * 0.008);
            let b_close = bench_px * (1.0 + b_ret);
            bench_px = b_close;

            for i in 0..n_instr {
                let idx = t * n_instr + i;
                let pc = cur_px[i];
                let o = pc * (1.0 + (next_u() - 0.5) * 0.015);
                let ret = (next_u() - 0.49) * 0.04;
                let c = (pc * (1.0 + ret)).max(1.0);
                let hi = o.max(c) * (1.0 + 0.005 + next_u() * 0.025);
                let lo = (o.min(c) * (1.0 - 0.005 - next_u() * 0.025)).max(0.5);
                let vol = 100_000.0 * (0.5 + next_u() * 3.0) * (1.0 + 0.15 * (i as f64));
                let vw = (o + hi + lo + c) / 4.0;
                let amt = vw * vol;

                open[idx] = o;
                high[idx] = hi;
                low[idx] = lo;
                close[idx] = c;
                prev_close[idx] = pc;
                volume[idx] = vol;
                amount[idx] = amt;
                vwap[idx] = vw;
                industry[idx] = (i % 4) as f64;
                cap[idx] = 1.0e9 * (1.0 + (i as f64)) * (c / 10.0);
                benchmark_open[idx] = b_open;
                benchmark_close[idx] = b_close;
                cur_px[i] = c;
            }
        }

        let cols = [
            ("amount", amount),
            ("benchmark_close", benchmark_close),
            ("benchmark_open", benchmark_open),
            ("cap", cap),
            ("close", close),
            ("high", high),
            ("industry", industry),
            ("low", low),
            ("open", open),
            ("prev_close", prev_close),
            ("volume", volume),
            ("vwap", vwap),
        ];
        let field_names: Vec<FieldName> =
            cols.iter().map(|(name, _)| FieldName::new(*name)).collect();
        let mut values = Vec::with_capacity(cols.len() * total);
        for (_, col) in cols {
            values.extend_from_slice(&col);
        }
        let missing = vec![None::<MissingReason>; values.len()];
        let core = PanelCore::try_new(field_names.len(), dates, instruments, values, missing)
            .expect("synthetic catalog PanelCore");
        Panel::try_new_ephemeral(core, field_names, "CN", PanelPriceBasis::Raw)
            .expect("synthetic catalog Panel")
    }

    #[test]
    fn all_450_catalog_factors_have_exact_counts_unique_names_and_eval_cleanly() {
        let a158 = alpha158_catalog();
        let a101_pv = alpha101_price_volume_catalog();
        let a101_ind = alpha101_industry_catalog();
        let a101 = alpha101_catalog();
        let a191_pv = alpha191_price_volume_catalog();
        let a191_bm = alpha191_benchmark_catalog();
        let a191 = alpha191_catalog();

        assert_eq!(a158.len(), 158);
        assert_eq!(a101_pv.len(), 82);
        assert_eq!(a101_ind.len(), 19);
        assert_eq!(a101.len(), 101);
        assert_eq!(a191_pv.len(), 186);
        assert_eq!(a191_bm.len(), 5);
        assert_eq!(a191.len(), 191);

        // Verify exact canonical naming for alpha001..alpha101 and alpha191_001..alpha191_191.
        for idx in 1..=101 {
            let expected = format!("alpha{idx:03}");
            assert_eq!(a101[idx - 1].0, expected);
        }
        for idx in 1..=191 {
            let expected = format!("alpha191_{idx:03}");
            assert_eq!(a191[idx - 1].0, expected);
        }

        let all_factors: Vec<(&str, &str)> = a158
            .iter()
            .copied()
            .chain(a101.iter().copied())
            .chain(a191.iter().copied())
            .collect();
        assert_eq!(all_factors.len(), 450);

        let unique_names: BTreeSet<&str> = all_factors.iter().map(|(n, _)| *n).collect();
        assert_eq!(unique_names.len(), 450, "duplicate factor name in catalog");

        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let panel = synthetic_catalog_panel(115, 12);
        let shared_inputs: std::sync::Arc<[ExprInput]> =
            std::sync::Arc::from([ExprInput::panel(panel)]);

        for (i, (name, expr_src)) in all_factors.iter().enumerate() {
            assert!(
                !expr_src.contains("if("),
                "factor {name} must use where(...), never if(...)"
            );
            let checked = parse_checked_expression(expr_src, &registry).unwrap_or_else(|e| {
                panic!("factor {name} failed parse/check: {e:?}\nsrc={expr_src}")
            });
            let req = PreparedEvalRequest::new_shared(
                FactorId::new(10_000 + i as u64),
                checked,
                std::sync::Arc::clone(&shared_inputs),
                "CN".to_string(),
                None,
                None,
                &registry,
            )
            .unwrap_or_else(|e| panic!("factor {name} failed prepare: {e:?}"));
            let out = engine
                .evaluate_batch(&req)
                .unwrap_or_else(|e| panic!("factor {name} failed eval: {e:?}\nsrc={expr_src}"));
            let finite_cnt = out.values().iter().filter(|v| v.is_finite()).count();
            assert!(
                finite_cnt > 0,
                "factor {name} produced 0 finite values on 115x12 synthetic panel"
            );
        }
    }
}
