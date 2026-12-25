//! Research explicit-weights backtesting (`T1` stateless & `T2` stateful),
//! parallel quantile backtesting, and cutoff-enforced market panel loading
//! (`ADR-020`).

mod explicit;
mod market;
mod quantile_types;
mod quantiles;
mod types;

pub use alfars_diag::ic::{RankAutocorrSummary, RankIcSummary, YearlyRankIc};
pub use alfars_diag::performance::{
    BacktestSummary, TRADING_DAYS_PER_YEAR, summarize_backtest_series,
};
pub use alfars_diag::quantile::{
    DecileGeometryBlock, DecileGeometrySummary, DecileRole, LongOnlyExcessSummary,
    MrBootstrapInput, QuantileCoverage, QuantileMinObsPolicy, QuantileSliceSummary, RoleThresholds,
    classify_decile_role, compute_decile_geometry, compute_mr_stationary_bootstrap,
};
pub use alfars_executor::{
    CommissionAndExtraRates, FeeSchedule, LimitRule, cn_ashare_pit_cost, cn_ashare_pit_cost_sided,
    cn_ashare_pit_statutory_rates, cn_cb_pit_cost, cn_cb_pit_cost_sided,
    resolve_commission_and_extra_rates, resolve_daily_costs,
};

pub use crate::data::data_env::{date_to_ymd_i64, format_ymd};
pub use crate::session::{CachedMarket, SessionCachedMarket, resolve_symbols};

pub use explicit::{
    normalize_weighted_benchmark_matrix, run_explicit_weights, run_signal_backtest,
    run_weighted_benchmark, summarize_backtest,
};
pub use market::load_market_panel;
pub(crate) use market::{
    decode_states, load_optional_adv_plane, load_or_build_market, resolve_market_dataset,
    select_execution_prices,
};
#[cfg(test)]
pub use quantile_types::build_quantile_weights;
pub use quantile_types::{
    CausalOosSummary, IcDecayHorizonSummary, QuantileBacktestReport, QuantileBacktestRequest,
    QuantileBudgetTelemetry, QuantileGroupSummary, QuantileTimings,
};
pub use quantiles::{
    QuantileBatchOutcome, run_quantile_backtest, run_quantile_backtest_many,
    run_quantile_backtest_many_ext,
};
pub use types::{
    ExplicitExecution, ExplicitMode, ExplicitRebalance, ExplicitSizing, ExplicitTier,
    ExplicitWeightsReport, ExplicitWeightsRequest, MarketPanelRequest, MarketPanelResult,
};
pub(crate) use types::{check_lookahead, enrich_executor_coords, explicit_execution_field_name};

#[cfg(test)]
mod tests {
    use super::explicit::{compound_nav, execute_kernel};
    use super::quantile_types::{build_quantile_weights, summarize_compact_group};
    use super::types::{format_trading_ymd, validate};
    use super::*;
    use crate::error::LabError;
    use alfars_book::{SignalAllocation, SignalMatrixView, signal_to_weights};
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::{Date, Timestamp, TradingDate};
    use alfars_diag::ic::summarize_rank_ic_streaming;
    use alfars_diag::quantile::build_quantile_assignment;
    use alfars_executor::{LotRoundingPolicy, MatrixCostDecl, NavSlippageModel, TradableState};

    fn sample_request(weights: Vec<f64>) -> ExplicitWeightsRequest {
        ExplicitWeightsRequest {
            dates: (0..4).map(|d| TradingDate::from_days(19_000 + d)).collect(),
            instruments: vec![InstrumentId(1), InstrumentId(2)],
            symbols: vec!["510300.SH".into(), "511010.SH".into()],
            weights,
            research_cutoff: Timestamp::from_micros(20_000 * 86_400_000_000),
            booksize: 1.0,
            cost: MatrixCostDecl {
                buy_fee: 0.0,
                sell_fee: 0.0,
                buy_slippage: 0.0,
                sell_slippage: 0.0,
            },
            fee_schedule: FeeSchedule::Constant,
            max_task_allocation_bytes: 16 * 1024 * 1024,
            max_threads: None,
            cache_dir: None,
            ignore_tradability: true,
            tier: ExplicitTier::T2,
            mode: ExplicitMode::Auto,
            execution: ExplicitExecution::Open,
            rebalance: ExplicitRebalance::Sparse { threshold: 0.0 },
            allow_cash: false,
            outside_participation: None,
            sizing: ExplicitSizing::Booksize,
            limit_rule: LimitRule::Auto,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            extra_lag_sessions: 0,
            slippage_model: NavSlippageModel::Flat,
            adv_field: None,
            pre_lagged: false,
            skip_rebalance: None,
            contract_multipliers: None,
            min_commission: 0.0,
            buy_commission_rate: None,
            sell_commission_rate: None,
        }
    }

    #[test]
    fn long_only_t1_and_t2_match_on_clean_two_etf_rotation() {
        // Day 0: lag row (0, 0)
        // Day 1: hold ETF A 100%
        // Day 2: keep ETF A 100% (sparse -> no drift rebalance)
        // Day 3: rotate 100% from ETF A to ETF B at open
        let weights = vec![
            0.0, 0.0, // t=0
            1.0, 0.0, // t=1
            1.0, 0.0, // t=2
            0.0, 1.0, // t=3
        ];
        let market = CachedMarket {
            open: vec![
                1.0, 1.0, // t=0
                1.0, 1.0, // t=1 (buy A at 1.0)
                1.1, 1.0, // t=2
                1.2, 1.0, // t=3 (sell A at 1.2, buy B at 1.0)
            ],
            close: vec![
                1.0, 1.0, // t=0
                1.1, 1.0, // t=1 (A +10%)
                1.2, 1.0, // t=2 (A +9.0909%)
                1.2, 1.05, // t=3 (B +5%)
            ],
            vwap: vec![1.0, 1.0, 1.0, 1.0, 1.1, 1.0, 1.2, 1.0],
            states: vec![TradableState::Normal as u8; 8],
        };

        let req_t2 = sample_request(weights.clone());
        let (_, mode_t2, warmup_t2) = validate(&req_t2).unwrap();
        assert_eq!(mode_t2, ExplicitMode::LongOnly);
        assert_eq!(warmup_t2, 1);
        let r2 = execute_kernel(&req_t2, mode_t2, warmup_t2, &market, None).unwrap();

        let mut req_t1 = sample_request(weights);
        req_t1.tier = ExplicitTier::T1;
        let (_, mode_t1, warmup_t1) = validate(&req_t1).unwrap();
        let r1 = execute_kernel(&req_t1, mode_t1, warmup_t1, &market, None).unwrap();

        assert_eq!(r2.returns.len(), 4);
        assert!((r2.returns[0] - 0.0).abs() < 1e-12);
        assert!((r2.returns[1] - 0.1).abs() < 1e-12);
        assert!((r2.returns[2] - (1.2 / 1.1 - 1.0)).abs() < 1e-12);
        assert!((r2.returns[3] - 0.05).abs() < 1e-12);
        // Compound NAV: 1.0 -> 1.1 -> 1.2 -> 1.26
        assert!((r2.nav[3] - 1.26).abs() < 1e-10);
        // T1 matches T2 on every bar when no blocking/drift occurs
        for t in 0..4 {
            assert!(
                (r1.returns[t] - r2.returns[t]).abs() < 1e-10,
                "t={t}: t1={} vs t2={}",
                r1.returns[t],
                r2.returns[t]
            );
        }
        // Day 2 held ETF A unchanged under Sparse -> zero turnover
        assert!(r2.turnover[2].abs() < 1e-12);
        // Day 3 rotated 100% out of A into B -> double-sided turnover = 2.0
        assert!((r2.turnover[3] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn pre_listing_zero_weight_is_allowed_but_nonzero_fails_closed() {
        let weights_ok = vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let market = CachedMarket {
            open: vec![f64::NAN, 1.0, f64::NAN, 1.0, 2.0, 1.0, 2.0, 1.0],
            close: vec![f64::NAN, 1.0, f64::NAN, 1.0, 2.0, 1.0, 2.2, 1.0],
            vwap: vec![f64::NAN, 1.0, f64::NAN, 1.0, 2.0, 1.0, 2.0, 1.0],
            states: vec![
                TradableState::Suspended as u8,
                TradableState::Normal as u8,
                TradableState::Suspended as u8,
                TradableState::Normal as u8,
                TradableState::Normal as u8,
                TradableState::Normal as u8,
                TradableState::Normal as u8,
                TradableState::Normal as u8,
            ],
        };
        let req_ok = sample_request(weights_ok);
        let (_, m, w) = validate(&req_ok).unwrap();
        let rep = execute_kernel(&req_ok, m, w, &market, None).unwrap();
        assert!((rep.returns[3] - 0.1).abs() < 1e-10);

        let weights_bad = vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let req_bad = sample_request(weights_bad);
        let (_, m, w) = validate(&req_bad).unwrap();
        assert!(execute_kernel(&req_bad, m, w, &market, None).is_err());
    }

    #[test]
    fn af121_zero_dispersion_signed_signal_emits_flat_zeros_and_valid_report() {
        let dates: Vec<TradingDate> = (0..4).map(|d| TradingDate::from_days(19_000 + d)).collect();
        let symbols = vec!["A".to_string(), "B".to_string(), "C".to_string()];
        // Day 1: signal with dispersion -> +1/-1
        // Day 2: constant 5.0 -> zero dispersion -> exact 0.0 and reset prev_target
        // Day 3: all-zero -> exact 0.0
        let values = vec![
            0.0, 0.0, 0.0, // t=0 (lag)
            1.0, 2.0, 3.0, // t=1
            5.0, 5.0, 5.0, // t=2 (constant)
            0.0, 0.0, 0.0, // t=3 (all zero)
        ];
        let valid_mask = vec![true; 12];
        let alloc = SignalAllocation {
            top_k: None,
            top_hold: None,
            rebalance_every: 1,
            warmup: 1,
            min_score: None,
            fallback: None,
        };
        let w = signal_to_weights(
            &SignalMatrixView {
                dates: &dates,
                values: &values,
                valid_mask: &valid_mask,
                symbols: &symbols,
            },
            &alloc,
            None,
        )
        .unwrap()
        .weights;
        assert!(w[3..6].iter().any(|&v| v > 0.0) && w[3..6].iter().any(|&v| v < 0.0));
        assert!(w[6..9].iter().all(|&v| v == 0.0));
        assert!(w[9..12].iter().all(|&v| v == 0.0));

        // 100%-flat all-zero signed window validates and returns zero return / zero turnover / constant booksize.
        let mut req = sample_request(vec![0.0; 8]);
        req.mode = ExplicitMode::Signed;
        req.booksize = 100_000.0;
        let market = CachedMarket {
            open: vec![10.0; 8],
            close: vec![10.0; 8],
            vwap: vec![10.0; 8],
            states: vec![TradableState::Normal as u8; 8],
        };
        let (_, mode, warmup) = validate(&req).unwrap();
        assert_eq!(mode, ExplicitMode::Signed);
        let rep = execute_kernel(&req, mode, warmup, &market, None).unwrap();
        assert!(rep.returns.iter().all(|&r| r == 0.0));
        assert!(rep.turnover.iter().all(|&t| t == 0.0));
        assert!(rep.nav.iter().all(|&n| (n - 100_000.0).abs() < 1e-12));
    }

    #[test]
    fn af123_af114_af118_signed_general_weights_and_nav_account_with_skip() {
        // Gross=1.0 [+0.5, -0.5], interior flat [0.0, 0.0], directional [-0.8, 0.0].
        let weights = vec![
            0.0, 0.0, // t=0
            0.5, -0.5, // t=1
            0.0, 0.0, // t=2 (flat or skipped)
            -0.8, 0.0, // t=3
        ];
        let market = CachedMarket {
            open: vec![10.0, 20.0, 10.0, 20.0, 11.0, 18.0, 11.0, 18.0],
            close: vec![10.0, 20.0, 11.0, 18.0, 12.0, 18.0, 10.0, 18.0],
            vwap: vec![10.0, 20.0, 10.0, 20.0, 11.0, 18.0, 11.0, 18.0],
            states: vec![TradableState::Normal as u8; 8],
        };

        // 1) T2 Signed booksize with arbitrary gross/net + interior flat row
        let mut req_t2 = sample_request(weights.clone());
        req_t2.rebalance = ExplicitRebalance::Daily;
        req_t2.mode = ExplicitMode::Signed;
        let (_, mode, warmup) = validate(&req_t2).unwrap();
        let rep_t2 = execute_kernel(&req_t2, mode, warmup, &market, None).unwrap();
        assert!(rep_t2.returns[1] > 0.0);
        // Day 2 liquidates to flat -> positive turnover on day 2, zero return on day 2 close
        assert!(rep_t2.turnover[2] > 0.0);

        // 2) T2 Signed with skip_rebalance on day 2 -> zero turnover on day 2!
        let mut req_skip = req_t2.clone();
        req_skip.skip_rebalance = Some(vec![false, false, true, false]);
        let (_, mode_s, warmup_s) = validate(&req_skip).unwrap();
        let rep_skip = execute_kernel(&req_skip, mode_s, warmup_s, &market, None).unwrap();
        assert!(rep_skip.turnover[2].abs() < 1e-12);

        // 3) Signed NAV account with lot_size + contract_multipliers
        let mut req_nav = sample_request(weights);
        req_nav.rebalance = ExplicitRebalance::Daily;
        req_nav.sizing = ExplicitSizing::Nav;
        req_nav.booksize = 100_000.0;
        req_nav.lot_size = Some(1);
        req_nav.contract_multipliers = Some(vec![10.0, 5.0]);
        let (_, mode_n, warmup_n) = validate(&req_nav).unwrap();
        assert_eq!(mode_n, ExplicitMode::Signed);
        let rep_nav = execute_kernel(&req_nav, mode_n, warmup_n, &market, None).unwrap();
        assert!(rep_nav.returns[1] > 0.0);
        assert!(rep_nav.cost.is_some());
    }

    #[test]
    fn af134_cn_ashare_commission_split_and_min_commission_validation() {
        let post_2023 = Date::from_civil(2024, 1, 10).unwrap();
        let base = MatrixCostDecl {
            buy_fee: 0.00025,
            sell_fee: 0.00025,
            buy_slippage: 0.0005,
            sell_slippage: 0.0005,
        };
        let split = resolve_commission_and_extra_rates(
            post_2023,
            &base,
            FeeSchedule::CnAsharePit,
            None,
            None,
        );
        // Brokerage commission isolated from stamp duty (5 bps) + handling/reg (0.541 bps) + transfer (0.1 bps).
        assert!((split.buy_commission_rate - 0.00025).abs() < 1e-15);
        assert!((split.sell_commission_rate - 0.00025).abs() < 1e-15);
        assert!((split.buy_extra_rate - (0.0000541 + 0.00001 + 0.0005)).abs() < 1e-15);
        assert!((split.sell_extra_rate - (0.0000541 + 0.00001 + 0.0005 + 0.0005)).abs() < 1e-15);

        // Fail fast on T1 or booksize <= min_commission
        let mut req_t1 = sample_request(vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        req_t1.tier = ExplicitTier::T1;
        req_t1.booksize = 100_000.0;
        req_t1.min_commission = 5.0;
        assert!(validate(&req_t1).is_err());

        let mut req_small = sample_request(vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        req_small.booksize = 5.0;
        req_small.min_commission = 5.0;
        assert!(validate(&req_small).is_err());
    }

    #[test]
    fn lookahead_cutoff_is_rejected_fail_closed() {
        let mut req = sample_request(vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        // Cutoff earlier than last requested date (19_003)
        req.research_cutoff = Timestamp::from_micros(19_002 * 86_400_000_000);
        let err = validate(&req).unwrap_err();
        assert!(matches!(err, LabError::Lookahead { .. }));
    }

    #[test]
    fn compact_quantile_assignment_matches_dense_weights_and_streaming_rank_ic() {
        let n_dates = 6;
        let n_assets = 25;
        let groups = 5;
        let dates: Vec<TradingDate> = (0..n_dates)
            .map(|d| TradingDate::from_days(19_500 + d as u64))
            .collect();
        let symbols: Vec<String> = (0..n_assets).map(|i| format!("{:06}.SZ", i + 1)).collect();
        let mut values = vec![f64::NAN; n_dates * n_assets];
        let mut valid_mask = vec![false; n_dates * n_assets];
        for t in 1..n_dates {
            for i in 0..n_assets {
                let idx = t * n_assets + i;
                // Deterministic pseudo-scores with occasional ties and missing cells
                if (t + i) % 11 == 0 {
                    continue;
                }
                values[idx] = ((i * 7 + t * 3) % 19) as f64 - 9.0;
                valid_mask[idx] = true;
            }
        }

        // Test rebalance_every = 2 carry-forward + tie-breaking
        let (assign, cov1) = build_quantile_assignment(
            &dates,
            &values,
            &valid_mask,
            &symbols,
            n_dates,
            n_assets,
            groups,
            2,
            1,
            false,
            None,
            None,
            QuantileMinObsPolicy::Raise,
        )
        .unwrap();
        let (dense_groups, dense_ls, cov2) = build_quantile_weights(
            &dates,
            &values,
            &valid_mask,
            &symbols,
            n_dates,
            n_assets,
            groups,
            2,
            1,
        )
        .unwrap();
        assert_eq!(cov1.active_days, cov2.active_days);
        assert_eq!(cov1.valid_min, cov2.valid_min);
        assert_eq!(cov1.valid_max, cov2.valid_max);
        assert_eq!(assign.group_of.len(), n_dates * n_assets);
        for g in 0..groups {
            let mat = assign.materialize_group(g);
            assert_eq!(mat.len(), dense_groups[g].len());
            for (a, b) in mat.iter().zip(&dense_groups[g]) {
                assert_eq!(a.to_bits(), b.to_bits(), "group {g} weight mismatch");
            }
        }
        let ls = assign.materialize_ls();
        for (a, b) in ls.iter().zip(&dense_ls) {
            assert_eq!(a.to_bits(), b.to_bits(), "L/S weight mismatch");
        }
        // Compact assignment must be dramatically smaller than (groups + 1) dense f64 matrices.
        let dense_bytes = ((groups + 1) * n_dates * n_assets * std::mem::size_of::<f64>()) as u64;
        assert!(assign.bytes() < dense_bytes / 4);

        // Verify streaming RankIC matches explicit forward-return computation.
        let mut prices = vec![10.0_f64; n_dates * n_assets];
        for t in 0..n_dates {
            for i in 0..n_assets {
                prices[t * n_assets + i] =
                    10.0 + 0.25 * (t as f64) + 0.05 * (((t * i) % 13) as f64);
            }
        }
        let oos_cut = Date(dates[n_dates / 2].days() as u32);
        let ic_fwd = summarize_rank_ic_streaming(
            &dates,
            &values,
            &valid_mask,
            &prices,
            true,
            1,
            n_dates,
            n_assets,
            1,
            Some(oos_cut),
            true,
        );
        let ic_close = summarize_rank_ic_streaming(
            &dates,
            &values,
            &valid_mask,
            &prices,
            false,
            1,
            n_dates,
            n_assets,
            1,
            Some(oos_cut),
            false,
        );
        assert_eq!(ic_fwd.horizon, 1);
        assert_eq!(ic_fwd.scored_days, n_dates - 2);
        assert_eq!(ic_fwd.dates.as_ref().unwrap().len(), ic_fwd.scored_days);
        assert_eq!(ic_fwd.daily_ic.as_ref().unwrap().len(), ic_fwd.scored_days);
        assert_eq!(ic_fwd.cum_ic.as_ref().unwrap().len(), ic_fwd.scored_days);
        assert_eq!(ic_close.scored_days, n_dates - 1);
        assert!(ic_close.dates.is_none());
        // Multi-horizon RankIC (horizon=3): VWAP needs t+3 < n_dates, Close needs t+2 < n_dates
        let ic_h3_fwd = summarize_rank_ic_streaming(
            &dates,
            &values,
            &valid_mask,
            &prices,
            true,
            3,
            n_dates,
            n_assets,
            1,
            Some(oos_cut),
            true,
        );
        assert_eq!(ic_h3_fwd.horizon, 3);
        assert_eq!(ic_h3_fwd.scored_days, n_dates - 4);
        assert_eq!(
            ic_h3_fwd.dates.as_ref().unwrap()[0],
            format_trading_ymd(dates[4])
        );
        assert_eq!(
            ic_fwd.is_summary.as_ref().unwrap().days + ic_fwd.oos_summary.as_ref().unwrap().days,
            ic_fwd.scored_days
        );
        assert_eq!(
            ic_close.is_summary.as_ref().unwrap().days
                + ic_close.oos_summary.as_ref().unwrap().days,
            ic_close.scored_days
        );
        assert!(ic_fwd.mean_rank_ic.is_finite());
        assert!(ic_close.mean_rank_ic.is_finite());
    }

    #[test]
    fn cr206_clamped_split_fail_closed() {
        // Verify clamped split when oos_t < active_start never panics and yields empty IS slice.
        let returns = [0.0, 0.0, 0.0, 0.01, 0.02, -0.01];
        let nav = compound_nav(&returns, 1.0);
        let tv = [0.0; 6];
        let summary =
            summarize_compact_group(1.0, 3, &returns, &nav, &tv, 0.0, Some(1), true, false);
        assert_eq!(summary.is_summary.as_ref().unwrap().active_days, 0);
        assert_eq!(summary.oos_summary.as_ref().unwrap().active_days, 3);
    }

    #[test]
    fn af009_external_calendar_inplace_overwrite_invalidates_fingerprint_and_cache() {
        use super::market::compute_market_source_fingerprint;
        use crate::data::dataspec::DirectLabOptions;
        use crate::session::AlfarsLab;
        use alfars_data::panel::dataspec::{
            ColumnData, DataSpec, DataTable, InMemoryEnvOptions, TableSource, write_table_parquet,
        };
        use arrow::array::StringArray;
        use chrono::NaiveDate;

        let tmp = tempfile::tempdir().unwrap();
        let pq_path = tmp.path().join("panel.parquet");
        let cal_path = tmp.path().join("cal.parquet");
        let shared_cache_pq = tmp.path().join("cache_pq");
        let shared_cache_ds = tmp.path().join("cache_ds");
        std::fs::create_dir_all(&shared_cache_pq).unwrap();
        std::fs::create_dir_all(&shared_cache_ds).unwrap();

        let panel_tbl = DataTable::try_new(vec![
            (
                "ts_code".into(),
                ColumnData::Str(StringArray::from(vec![
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                    "000002.SZ",
                    "000002.SZ",
                    "000002.SZ",
                    "000002.SZ",
                ])),
            ),
            (
                "trade_date".into(),
                ColumnData::Str(StringArray::from(vec![
                    "20240102", "20240103", "20240104", "20240105", "20240102", "20240103",
                    "20240104", "20240105",
                ])),
            ),
            (
                "open".into(),
                ColumnData::f64_non_null(vec![10.0, 10.2, 10.4, 10.6, 20.0, 20.1, 20.2, 20.3]),
            ),
            (
                "close".into(),
                ColumnData::f64_non_null(vec![10.1, 10.3, 10.5, 10.7, 20.1, 20.2, 20.3, 20.4]),
            ),
            (
                "vwap".into(),
                ColumnData::f64_non_null(vec![
                    10.05, 10.25, 10.45, 10.65, 20.05, 20.15, 20.25, 20.35,
                ]),
            ),
            ("adj_factor".into(), ColumnData::f64_non_null(vec![1.0; 8])),
        ])
        .unwrap();
        write_table_parquet(&panel_tbl, &pq_path, false).unwrap();

        let write_cal = |dates: &[&str], flags: &[i64]| {
            let cal_tbl = DataTable::try_new(vec![
                (
                    "cal_date".into(),
                    ColumnData::Str(StringArray::from(dates.to_vec())),
                ),
                (
                    "is_open".into(),
                    ColumnData::I64 {
                        values: flags.to_vec(),
                        valid: None,
                    },
                ),
            ])
            .unwrap();
            write_table_parquet(&cal_tbl, &cal_path, false).unwrap();
        };

        let start = NaiveDate::from_ymd_opt(2024, 1, 2).unwrap();
        let end = NaiveDate::from_ymd_opt(2024, 1, 5).unwrap();
        let trading_dates: Vec<TradingDate> = [
            Date::from_civil(2024, 1, 2).unwrap(),
            Date::from_civil(2024, 1, 3).unwrap(),
            Date::from_civil(2024, 1, 4).unwrap(),
            Date::from_civil(2024, 1, 5).unwrap(),
        ]
        .into_iter()
        .map(TradingDate::from)
        .collect();
        let cutoff_ts = Timestamp::from_micros(
            (Date::from_civil(2024, 1, 6).unwrap().days() as u64) * 86_400_000_000,
        );

        let make_probe = |lab: &AlfarsLab, cache_dir: &std::path::Path| -> ExplicitWeightsRequest {
            let env = lab.data_env().unwrap();
            let mut ids: Vec<(InstrumentId, String)> = env
                .env
                .symbol_ids
                .iter()
                .map(|(&id, sym)| (InstrumentId(id), sym.clone()))
                .collect();
            ids.sort_by_key(|(id, _)| *id);
            let instruments: Vec<InstrumentId> = ids.iter().map(|(id, _)| *id).collect();
            let symbols: Vec<String> = ids.into_iter().map(|(_, s)| s).collect();
            let mut req = sample_request(vec![0.0; trading_dates.len() * instruments.len()]);
            req.dates = trading_dates.clone();
            req.instruments = instruments;
            req.symbols = symbols;
            req.research_cutoff = cutoff_ts;
            req.max_task_allocation_bytes = 256 * 1024 * 1024;
            req.cache_dir = Some(cache_dir.to_path_buf());
            req
        };

        // --- Part 1: AlfarsLab::from_parquet_direct(..., calendar_source=cal_path) ---
        write_cal(
            &["20240102", "20240103", "20240104", "20240105"],
            &[1, 1, 1, 1],
        );
        let make_pq_opts = || DirectLabOptions {
            env_opts: InMemoryEnvOptions {
                calendar_source: Some(cal_path.clone()),
                cutoff: Some(end),
                ..InMemoryEnvOptions::default()
            },
            data_range: Some((start, end)),
        };

        let mut pq_lab1 = AlfarsLab::from_parquet_direct(&pq_path, &[], None, None, make_pq_opts())
            .unwrap()
            .lab;
        assert!(
            pq_lab1
                .data_env()
                .unwrap()
                .env
                .source_roots
                .contains_key("cal_src")
        );
        let ds_tag = resolve_market_dataset(&pq_lab1.data_env().unwrap().env).unwrap();
        let pq_fp1 = compute_market_source_fingerprint(&pq_lab1, &ds_tag);
        let probe_pq1 = make_probe(&pq_lab1, &shared_cache_pq);
        let (_, _, hit1) = load_or_build_market(&mut pq_lab1, &probe_pq1, 0).unwrap();
        assert!(!hit1);

        // Unmodified cal.parquet hits disk market cache.
        let mut pq_lab_same =
            AlfarsLab::from_parquet_direct(&pq_path, &[], None, None, make_pq_opts())
                .unwrap()
                .lab;
        assert_eq!(
            compute_market_source_fingerprint(&pq_lab_same, &ds_tag),
            pq_fp1
        );
        let probe_pq_same = make_probe(&pq_lab_same, &shared_cache_pq);
        let (_, _, hit_same) = load_or_build_market(&mut pq_lab_same, &probe_pq_same, 0).unwrap();
        assert!(hit_same);

        // In-place overwrite keeping open dates inside data_range identical (appending closed day).
        write_cal(
            &["20240102", "20240103", "20240104", "20240105", "20240106"],
            &[1, 1, 1, 1, 0],
        );
        let mut pq_lab2 = AlfarsLab::from_parquet_direct(&pq_path, &[], None, None, make_pq_opts())
            .unwrap()
            .lab;
        let pq_fp2 = compute_market_source_fingerprint(&pq_lab2, &ds_tag);
        assert_ne!(
            pq_fp1, pq_fp2,
            "in-place cal.parquet overwrite must change market source fingerprint (from_parquet)"
        );
        let probe_pq2 = make_probe(&pq_lab2, &shared_cache_pq);
        let (_, _, hit2) = load_or_build_market(&mut pq_lab2, &probe_pq2, 0).unwrap();
        assert!(
            !hit2,
            "in-place cal.parquet overwrite must invalidate market cache (from_parquet)"
        );

        // --- Part 2: AlfarsLab::from_data_spec_direct(..., calendar=cal_path) ---
        write_cal(
            &["20240102", "20240103", "20240104", "20240105"],
            &[1, 1, 1, 1],
        );
        let mut spec = DataSpec::new(TableSource::new(&pq_path));
        spec.calendar = Some(TableSource::new(&cal_path));

        let mut ds_lab1 = AlfarsLab::from_data_spec_direct(
            &spec,
            Some(end),
            None,
            Some((start, end)),
            None,
            "CN",
            "research",
        )
        .unwrap()
        .0
        .lab;
        assert!(
            ds_lab1
                .data_env()
                .unwrap()
                .env
                .source_roots
                .contains_key("cal_src")
        );
        let ds_fp1 = compute_market_source_fingerprint(&ds_lab1, &ds_tag);
        let probe_ds1 = make_probe(&ds_lab1, &shared_cache_ds);
        let (_, _, ds_hit1) = load_or_build_market(&mut ds_lab1, &probe_ds1, 0).unwrap();
        assert!(!ds_hit1);

        // Unmodified cal.parquet hits disk market cache.
        let mut ds_lab_same = AlfarsLab::from_data_spec_direct(
            &spec,
            Some(end),
            None,
            Some((start, end)),
            None,
            "CN",
            "research",
        )
        .unwrap()
        .0
        .lab;
        assert_eq!(
            compute_market_source_fingerprint(&ds_lab_same, &ds_tag),
            ds_fp1
        );
        let probe_ds_same = make_probe(&ds_lab_same, &shared_cache_ds);
        let (_, _, ds_hit_same) =
            load_or_build_market(&mut ds_lab_same, &probe_ds_same, 0).unwrap();
        assert!(ds_hit_same);

        // In-place overwrite keeping open dates inside data_range identical.
        write_cal(
            &["20240102", "20240103", "20240104", "20240105", "20240106"],
            &[1, 1, 1, 1, 0],
        );
        let mut ds_lab2 = AlfarsLab::from_data_spec_direct(
            &spec,
            Some(end),
            None,
            Some((start, end)),
            None,
            "CN",
            "research",
        )
        .unwrap()
        .0
        .lab;
        let ds_fp2 = compute_market_source_fingerprint(&ds_lab2, &ds_tag);
        assert_ne!(
            ds_fp1, ds_fp2,
            "in-place cal.parquet overwrite must change market source fingerprint (from_data_spec)"
        );
        let probe_ds2 = make_probe(&ds_lab2, &shared_cache_ds);
        let (_, _, ds_hit2) = load_or_build_market(&mut ds_lab2, &probe_ds2, 0).unwrap();
        assert!(
            !ds_hit2,
            "in-place cal.parquet overwrite must invalidate market cache (from_data_spec)"
        );
    }
}
