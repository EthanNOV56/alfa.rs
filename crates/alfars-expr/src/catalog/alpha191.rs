//! Guotai Junan Alpha191 canonical expression catalog (191 factors).
//!
//! Partitioned into:
//! - `ALPHA191_PRICE_VOLUME_EXPRESSIONS`: 186 pure OHLCV + `amount` + `vwap` factors
//! - `ALPHA191_BENCHMARK_EXPRESSIONS`: 5 factors referencing `benchmark_close` / `benchmark_open`
//!
//! Semantic mappings to `alfars-expr`:
//! - `SMA(x, n, m)` -> `sma(x, n, m)`
//! - `WMA(x, n)` -> `ts_decay_exp(x, n, 0.9)`
//! - `DECAYLINEAR(x, n)` -> `ts_decay_linear(x, n)`
//! - `HIGHDAY(x, n)` / `LOWDAY(x, n)` -> `ts_argmax(x, n)` / `ts_argmin(x, n)`
//! - `COUNT(cond, n)` -> `ts_cond_count(1.0, cond, n)`
//! - `SUMIF(val, n, cond)` -> `fill_nan(ts_cond_sum(val, cond, n), 0.0)`
//! - `REGBETA(A, SEQUENCE(n))` -> `ts_slope(A, n)`
//! - `PROD(x, n)` -> `ts_product(x, n)`; `RANK(x)` -> `cs_rank_pct(x)`

/// The 186 Guotai Junan Alpha191 factors requiring only OHLCV + `amount` + `vwap`.
pub const ALPHA191_PRICE_VOLUME_EXPRESSIONS: &[(&str, &str)] = &[
    (
        "alpha191_001",
        "-1.0 * ts_corr(cs_rank_pct(ts_delta(log(volume), 1)), cs_rank_pct((close - open) / open), 6)",
    ),
    (
        "alpha191_002",
        "-1.0 * ts_delta(((close - low) - (high - close)) / (high - low), 1)",
    ),
    (
        "alpha191_003",
        "ts_sum(where(close == ts_delay(close, 1), 0.0, close - where(close > ts_delay(close, 1), min(low, ts_delay(close, 1)), max(high, ts_delay(close, 1)))), 6)",
    ),
    (
        "alpha191_004",
        "where((ts_sum(close, 8) / 8.0 + ts_std(close, 8)) < (ts_sum(close, 2) / 2.0), -1.0, where((ts_sum(close, 2) / 2.0) < (ts_sum(close, 8) / 8.0 - ts_std(close, 8)), 1.0, where((volume / ts_mean(volume, 20)) >= 1.0, 1.0, -1.0)))",
    ),
    (
        "alpha191_005",
        "-1.0 * ts_max(ts_corr(ts_rank(volume, 5), ts_rank(high, 5), 5), 3)",
    ),
    (
        "alpha191_006",
        "cs_rank_pct(sign(ts_delta(open * 0.85 + high * 0.15, 4))) * -1.0",
    ),
    (
        "alpha191_007",
        "(cs_rank_pct(ts_max(vwap - close, 3)) + cs_rank_pct(ts_min(vwap - close, 3))) * cs_rank_pct(ts_delta(volume, 3))",
    ),
    (
        "alpha191_008",
        "cs_rank_pct(ts_delta((high + low) / 2.0 * 0.2 + vwap * 0.8, 4) * -1.0)",
    ),
    (
        "alpha191_009",
        "sma(((high + low) / 2.0 - (ts_delay(high, 1) + ts_delay(low, 1)) / 2.0) * (high - low) / volume, 7, 2)",
    ),
    (
        "alpha191_010",
        "cs_rank_pct(ts_max(where(returns(close) < 0.0, ts_std(returns(close), 20), close) ^ 2.0, 5))",
    ),
    (
        "alpha191_011",
        "ts_sum(((close - low) - (high - close)) / (high - low) * volume, 6)",
    ),
    (
        "alpha191_012",
        "cs_rank_pct(open - ts_sum(vwap, 10) / 10.0) * (-1.0 * cs_rank_pct(abs(close - vwap)))",
    ),
    ("alpha191_013", "((high * low) ^ 0.5) - vwap"),
    ("alpha191_014", "close - ts_delay(close, 5)"),
    ("alpha191_015", "open / ts_delay(close, 1) - 1.0"),
    (
        "alpha191_016",
        "-1.0 * ts_max(cs_rank_pct(ts_corr(cs_rank_pct(volume), cs_rank_pct(vwap), 5)), 5)",
    ),
    (
        "alpha191_017",
        "signed_power(cs_rank_pct(vwap - ts_max(vwap, 15)), ts_delta(close, 5))",
    ),
    ("alpha191_018", "close / ts_delay(close, 5)"),
    (
        "alpha191_019",
        "where(close < ts_delay(close, 5), (close - ts_delay(close, 5)) / ts_delay(close, 5), where(close == ts_delay(close, 5), 0.0, (close - ts_delay(close, 5)) / close))",
    ),
    (
        "alpha191_020",
        "(close - ts_delay(close, 6)) / ts_delay(close, 6) * 100.0",
    ),
    ("alpha191_021", "ts_slope(ts_mean(close, 6), 6)"),
    (
        "alpha191_022",
        "sma((close - ts_mean(close, 6)) / ts_mean(close, 6) - ts_delay((close - ts_mean(close, 6)) / ts_mean(close, 6), 3), 12, 1)",
    ),
    (
        "alpha191_023",
        "sma(where(close > ts_delay(close, 1), ts_std(close, 20), 0.0), 20, 1) / (sma(where(close > ts_delay(close, 1), ts_std(close, 20), 0.0), 20, 1) + sma(where(close <= ts_delay(close, 1), ts_std(close, 20), 0.0), 20, 1)) * 100.0",
    ),
    ("alpha191_024", "sma(close - ts_delay(close, 5), 5, 1)"),
    (
        "alpha191_025",
        "(-1.0 * cs_rank_pct(ts_delta(close, 7) * (1.0 - cs_rank_pct(ts_decay_linear(volume / ts_mean(volume, 20), 9))))) * (1.0 + cs_rank_pct(ts_sum(returns(close), 250)))",
    ),
    (
        "alpha191_026",
        "(ts_sum(close, 7) / 7.0 - close) + ts_corr(vwap, ts_delay(close, 5), 230)",
    ),
    (
        "alpha191_027",
        "ts_decay_exp((close - ts_delay(close, 3)) / ts_delay(close, 3) * 100.0 + (close - ts_delay(close, 6)) / ts_delay(close, 6) * 100.0, 12, 0.9)",
    ),
    (
        "alpha191_028",
        "3.0 * sma((close - ts_min(low, 9)) / (ts_max(high, 9) - ts_min(low, 9)) * 100.0, 3, 1) - 2.0 * sma(sma((close - ts_min(low, 9)) / (ts_max(high, 9) - ts_min(low, 9)) * 100.0, 3, 1), 3, 1)",
    ),
    (
        "alpha191_029",
        "(close - ts_delay(close, 6)) / ts_delay(close, 6) * volume",
    ),
    (
        "alpha191_031",
        "(close - ts_mean(close, 12)) / ts_mean(close, 12) * 100.0",
    ),
    (
        "alpha191_032",
        "-1.0 * ts_sum(cs_rank_pct(ts_corr(cs_rank_pct(high), cs_rank_pct(volume), 3)), 3)",
    ),
    (
        "alpha191_033",
        "((-1.0 * ts_min(low, 5) + ts_delay(ts_min(low, 5), 5)) * cs_rank_pct((ts_sum(returns(close), 240) - ts_sum(returns(close), 20)) / 220.0)) * ts_rank(volume, 5)",
    ),
    ("alpha191_034", "ts_mean(close, 12) / close"),
    (
        "alpha191_035",
        "min(cs_rank_pct(ts_decay_linear(ts_delta(open, 1), 15)), cs_rank_pct(ts_decay_linear(ts_corr(volume, open * 0.65 + open * 0.35, 17), 7))) * -1.0",
    ),
    (
        "alpha191_036",
        "cs_rank_pct(ts_sum(ts_corr(cs_rank_pct(volume), cs_rank_pct(vwap), 6), 2))",
    ),
    (
        "alpha191_037",
        "-1.0 * cs_rank_pct((ts_sum(open, 5) * ts_sum(returns(close), 5)) - ts_delay(ts_sum(open, 5) * ts_sum(returns(close), 5), 10))",
    ),
    (
        "alpha191_038",
        "where((ts_sum(high, 20) / 20.0) < high, -1.0 * ts_delta(high, 2), 0.0)",
    ),
    (
        "alpha191_039",
        "(cs_rank_pct(ts_decay_linear(ts_delta(close, 2), 8)) - cs_rank_pct(ts_decay_linear(ts_corr(vwap * 0.3 + open * 0.7, ts_sum(ts_mean(volume, 180), 37), 14), 12))) * -1.0",
    ),
    (
        "alpha191_040",
        "ts_sum(where(close > ts_delay(close, 1), volume, 0.0), 26) / ts_sum(where(close <= ts_delay(close, 1), volume, 0.0), 26) * 100.0",
    ),
    (
        "alpha191_041",
        "cs_rank_pct(ts_max(ts_delta(vwap, 3), 5)) * -1.0",
    ),
    (
        "alpha191_042",
        "(-1.0 * cs_rank_pct(ts_std(high, 10))) * ts_corr(high, volume, 10)",
    ),
    (
        "alpha191_043",
        "ts_sum(where(close > ts_delay(close, 1), volume, where(close < ts_delay(close, 1), -volume, 0.0)), 6)",
    ),
    (
        "alpha191_044",
        "ts_rank(ts_decay_linear(ts_corr(low, ts_mean(volume, 10), 7), 6), 4) + ts_rank(ts_decay_linear(ts_delta(vwap, 3), 10), 15)",
    ),
    (
        "alpha191_045",
        "cs_rank_pct(ts_delta(close * 0.6 + open * 0.4, 1)) * cs_rank_pct(ts_corr(vwap, ts_mean(volume, 150), 15))",
    ),
    (
        "alpha191_046",
        "(ts_mean(close, 3) + ts_mean(close, 6) + ts_mean(close, 12) + ts_mean(close, 24)) / (4.0 * close)",
    ),
    (
        "alpha191_047",
        "sma((ts_max(high, 6) - close) / (ts_max(high, 6) - ts_min(low, 6)) * 100.0, 9, 1)",
    ),
    (
        "alpha191_048",
        "-1.0 * ((cs_rank_pct(sign(close - ts_delay(close, 1)) + sign(ts_delay(close, 1) - ts_delay(close, 2)) + sign(ts_delay(close, 2) - ts_delay(close, 3))) * ts_sum(volume, 5)) / ts_sum(volume, 20))",
    ),
    (
        "alpha191_049",
        "ts_sum(where((high + low) >= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12) / (ts_sum(where((high + low) >= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12) + ts_sum(where((high + low) <= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12))",
    ),
    (
        "alpha191_050",
        "ts_sum(where((high + low) <= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12) / (ts_sum(where((high + low) <= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12) + ts_sum(where((high + low) >= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12)) - ts_sum(where((high + low) >= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12) / (ts_sum(where((high + low) >= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12) + ts_sum(where((high + low) <= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12))",
    ),
    (
        "alpha191_051",
        "ts_sum(where((high + low) <= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12) / (ts_sum(where((high + low) <= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12) + ts_sum(where((high + low) >= (ts_delay(high, 1) + ts_delay(low, 1)), 0.0, max(abs(high - ts_delay(high, 1)), abs(low - ts_delay(low, 1)))), 12))",
    ),
    (
        "alpha191_052",
        "ts_sum(max(0.0, high - ts_delay((high + low + close) / 3.0, 1)), 26) / ts_sum(max(0.0, ts_delay((high + low + close) / 3.0, 1) - low), 26) * 100.0",
    ),
    (
        "alpha191_053",
        "ts_cond_count(1.0, close > ts_delay(close, 1), 12) / 12.0 * 100.0",
    ),
    (
        "alpha191_054",
        "-1.0 * cs_rank_pct((ts_std(abs(close - open), 10) + (close - open)) + ts_corr(close, open, 10))",
    ),
    (
        "alpha191_055",
        "ts_sum(16.0 * (close - ts_delay(close, 1) + (close - open) / 2.0 + ts_delay(close, 1) - ts_delay(open, 1)) / where((abs(high - ts_delay(close, 1)) > abs(low - ts_delay(close, 1))) & (abs(high - ts_delay(close, 1)) > abs(high - ts_delay(low, 1))), abs(high - ts_delay(close, 1)) + abs(low - ts_delay(close, 1)) / 2.0 + abs(ts_delay(close, 1) - ts_delay(open, 1)) / 4.0, where((abs(low - ts_delay(close, 1)) > abs(high - ts_delay(low, 1))) & (abs(low - ts_delay(close, 1)) > abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1)) + abs(high - ts_delay(close, 1)) / 2.0 + abs(ts_delay(close, 1) - ts_delay(open, 1)) / 4.0, abs(high - ts_delay(low, 1)) + abs(ts_delay(close, 1) - ts_delay(open, 1)) / 4.0)) * max(abs(high - ts_delay(close, 1)), abs(low - ts_delay(close, 1))), 20)",
    ),
    (
        "alpha191_056",
        "cs_rank_pct(open - ts_min(open, 12)) < cs_rank_pct(cs_rank_pct(ts_corr(ts_sum((high + low) / 2.0, 19), ts_sum(ts_mean(volume, 40), 19), 13)) ^ 5.0)",
    ),
    (
        "alpha191_057",
        "sma((close - ts_min(low, 9)) / (ts_max(high, 9) - ts_min(low, 9)) * 100.0, 3, 1)",
    ),
    (
        "alpha191_058",
        "ts_cond_count(1.0, close > ts_delay(close, 1), 20) / 20.0 * 100.0",
    ),
    (
        "alpha191_059",
        "ts_sum(where(close == ts_delay(close, 1), 0.0, close - where(close > ts_delay(close, 1), min(low, ts_delay(close, 1)), max(high, ts_delay(close, 1)))), 20)",
    ),
    (
        "alpha191_060",
        "ts_sum(((close - low) - (high - close)) / (high - low) * volume, 20)",
    ),
    (
        "alpha191_061",
        "max(cs_rank_pct(ts_decay_linear(ts_delta(vwap, 1), 12)), cs_rank_pct(ts_decay_linear(cs_rank_pct(ts_corr(low, ts_mean(volume, 80), 8)), 17))) * -1.0",
    ),
    (
        "alpha191_062",
        "-1.0 * ts_corr(high, cs_rank_pct(volume), 5)",
    ),
    (
        "alpha191_063",
        "sma(max(close - ts_delay(close, 1), 0.0), 6, 1) / sma(abs(close - ts_delay(close, 1)), 6, 1) * 100.0",
    ),
    (
        "alpha191_064",
        "max(cs_rank_pct(ts_decay_linear(ts_corr(cs_rank_pct(vwap), cs_rank_pct(volume), 4), 4)), cs_rank_pct(ts_decay_linear(ts_max(ts_corr(cs_rank_pct(close), cs_rank_pct(ts_mean(volume, 60)), 4), 13), 14))) * -1.0",
    ),
    ("alpha191_065", "ts_mean(close, 6) / close"),
    (
        "alpha191_066",
        "(close - ts_mean(close, 6)) / ts_mean(close, 6) * 100.0",
    ),
    (
        "alpha191_067",
        "sma(max(close - ts_delay(close, 1), 0.0), 24, 1) / sma(abs(close - ts_delay(close, 1)), 24, 1) * 100.0",
    ),
    (
        "alpha191_068",
        "sma(((high + low) / 2.0 - (ts_delay(high, 1) + ts_delay(low, 1)) / 2.0) * (high - low) / volume, 15, 2)",
    ),
    (
        "alpha191_069",
        "where(ts_sum(where(open <= ts_delay(open, 1), 0.0, max(high - open, open - ts_delay(open, 1))), 20) > ts_sum(where(open >= ts_delay(open, 1), 0.0, max(open - low, open - ts_delay(open, 1))), 20), (ts_sum(where(open <= ts_delay(open, 1), 0.0, max(high - open, open - ts_delay(open, 1))), 20) - ts_sum(where(open >= ts_delay(open, 1), 0.0, max(open - low, open - ts_delay(open, 1))), 20)) / ts_sum(where(open <= ts_delay(open, 1), 0.0, max(high - open, open - ts_delay(open, 1))), 20), where(ts_sum(where(open <= ts_delay(open, 1), 0.0, max(high - open, open - ts_delay(open, 1))), 20) == ts_sum(where(open >= ts_delay(open, 1), 0.0, max(open - low, open - ts_delay(open, 1))), 20), 0.0, (ts_sum(where(open <= ts_delay(open, 1), 0.0, max(high - open, open - ts_delay(open, 1))), 20) - ts_sum(where(open >= ts_delay(open, 1), 0.0, max(open - low, open - ts_delay(open, 1))), 20)) / ts_sum(where(open >= ts_delay(open, 1), 0.0, max(open - low, open - ts_delay(open, 1))), 20)))",
    ),
    ("alpha191_070", "ts_std(amount, 6)"),
    (
        "alpha191_071",
        "(close - ts_mean(close, 24)) / ts_mean(close, 24) * 100.0",
    ),
    (
        "alpha191_072",
        "sma((ts_max(high, 6) - close) / (ts_max(high, 6) - ts_min(low, 6)) * 100.0, 15, 1)",
    ),
    (
        "alpha191_073",
        "(ts_rank(ts_decay_linear(ts_decay_linear(ts_corr(close, volume, 10), 16), 4), 5) - cs_rank_pct(ts_decay_linear(ts_corr(vwap, ts_mean(volume, 30), 4), 3))) * -1.0",
    ),
    (
        "alpha191_074",
        "cs_rank_pct(ts_corr(ts_sum(low * 0.35 + vwap * 0.65, 20), ts_sum(ts_mean(volume, 40), 20), 7)) + cs_rank_pct(ts_corr(cs_rank_pct(vwap), cs_rank_pct(volume), 6))",
    ),
    (
        "alpha191_076",
        "ts_std(abs(close / ts_delay(close, 1) - 1.0) / volume, 20) / ts_mean(abs(close / ts_delay(close, 1) - 1.0) / volume, 20)",
    ),
    (
        "alpha191_077",
        "min(cs_rank_pct(ts_decay_linear((((high + low) / 2.0) + high) - (vwap + high), 20)), cs_rank_pct(ts_decay_linear(ts_corr((high + low) / 2.0, ts_mean(volume, 40), 3), 6)))",
    ),
    (
        "alpha191_078",
        "((high + low + close) / 3.0 - ts_mean((high + low + close) / 3.0, 12)) / (0.015 * ts_mean(abs(close - ts_mean((high + low + close) / 3.0, 12)), 12))",
    ),
    (
        "alpha191_079",
        "sma(max(close - ts_delay(close, 1), 0.0), 12, 1) / sma(abs(close - ts_delay(close, 1)), 12, 1) * 100.0",
    ),
    (
        "alpha191_080",
        "(volume - ts_delay(volume, 5)) / ts_delay(volume, 5) * 100.0",
    ),
    ("alpha191_081", "sma(volume, 21, 2)"),
    (
        "alpha191_082",
        "sma((ts_max(high, 6) - close) / (ts_max(high, 6) - ts_min(low, 6)) * 100.0, 20, 1)",
    ),
    (
        "alpha191_083",
        "-1.0 * cs_rank_pct(ts_cov(cs_rank_pct(high), cs_rank_pct(volume), 5))",
    ),
    (
        "alpha191_084",
        "ts_sum(where(close > ts_delay(close, 1), volume, where(close < ts_delay(close, 1), -volume, 0.0)), 20)",
    ),
    (
        "alpha191_085",
        "ts_rank(volume / ts_mean(volume, 20), 20) * ts_rank(-1.0 * ts_delta(close, 7), 8)",
    ),
    (
        "alpha191_086",
        "where(0.25 < ((ts_delay(close, 20) - ts_delay(close, 10)) / 10.0 - (ts_delay(close, 10) - close) / 10.0), -1.0, where(((ts_delay(close, 20) - ts_delay(close, 10)) / 10.0 - (ts_delay(close, 10) - close) / 10.0) < 0.0, 1.0, -1.0 * (close - ts_delay(close, 1))))",
    ),
    (
        "alpha191_087",
        "(cs_rank_pct(ts_decay_linear(ts_delta(vwap, 4), 7)) + ts_rank(ts_decay_linear(((low * 0.9 + low * 0.1) - vwap) / (open - (high + low) / 2.0), 11), 7)) * -1.0",
    ),
    (
        "alpha191_088",
        "(close - ts_delay(close, 20)) / ts_delay(close, 20) * 100.0",
    ),
    (
        "alpha191_089",
        "2.0 * (sma(close, 13, 2) - sma(close, 27, 2) - sma(sma(close, 13, 2) - sma(close, 27, 2), 10, 2))",
    ),
    (
        "alpha191_090",
        "cs_rank_pct(ts_corr(cs_rank_pct(vwap), cs_rank_pct(volume), 5)) * -1.0",
    ),
    (
        "alpha191_091",
        "(cs_rank_pct(close - ts_max(close, 5)) * cs_rank_pct(ts_corr(ts_mean(volume, 40), low, 5))) * -1.0",
    ),
    (
        "alpha191_092",
        "max(cs_rank_pct(ts_decay_linear(ts_delta(close * 0.35 + vwap * 0.65, 2), 3)), ts_rank(ts_decay_linear(abs(ts_corr(ts_mean(volume, 180), close, 13)), 5), 15)) * -1.0",
    ),
    (
        "alpha191_093",
        "ts_sum(where(open >= ts_delay(open, 1), 0.0, max(open - low, open - ts_delay(open, 1))), 20)",
    ),
    (
        "alpha191_094",
        "ts_sum(where(close > ts_delay(close, 1), volume, where(close < ts_delay(close, 1), -volume, 0.0)), 30)",
    ),
    ("alpha191_095", "ts_std(amount, 20)"),
    (
        "alpha191_096",
        "sma(sma((close - ts_min(low, 9)) / (ts_max(high, 9) - ts_min(low, 9)) * 100.0, 3, 1), 3, 1)",
    ),
    ("alpha191_097", "ts_std(volume, 10)"),
    (
        "alpha191_098",
        "where((ts_delta(ts_sum(close, 100) / 100.0, 100) / ts_delay(close, 100)) <= 0.05, -1.0 * (close - ts_min(close, 100)), -1.0 * ts_delta(close, 3))",
    ),
    (
        "alpha191_099",
        "-1.0 * cs_rank_pct(ts_cov(cs_rank_pct(close), cs_rank_pct(volume), 5))",
    ),
    ("alpha191_100", "ts_std(volume, 20)"),
    (
        "alpha191_101",
        "(cs_rank_pct(ts_corr(close, ts_sum(ts_mean(volume, 30), 37), 15)) < cs_rank_pct(ts_corr(cs_rank_pct(high * 0.1 + vwap * 0.9), cs_rank_pct(volume), 11))) * -1.0",
    ),
    (
        "alpha191_102",
        "sma(max(volume - ts_delay(volume, 1), 0.0), 6, 1) / sma(abs(volume - ts_delay(volume, 1)), 6, 1) * 100.0",
    ),
    (
        "alpha191_103",
        "((20.0 - ts_argmin(low, 20)) / 20.0) * 100.0",
    ),
    (
        "alpha191_104",
        "-1.0 * (ts_delta(ts_corr(high, volume, 5), 5) * cs_rank_pct(ts_std(close, 20)))",
    ),
    (
        "alpha191_105",
        "-1.0 * ts_corr(cs_rank_pct(open), cs_rank_pct(volume), 10)",
    ),
    ("alpha191_106", "close - ts_delay(close, 20)"),
    (
        "alpha191_107",
        "((-1.0 * cs_rank_pct(open - ts_delay(high, 1))) * cs_rank_pct(open - ts_delay(close, 1))) * cs_rank_pct(open - ts_delay(low, 1))",
    ),
    (
        "alpha191_108",
        "(cs_rank_pct(high - ts_min(high, 2)) ^ cs_rank_pct(ts_corr(vwap, ts_mean(volume, 120), 6))) * -1.0",
    ),
    (
        "alpha191_109",
        "sma(high - low, 10, 2) / sma(sma(high - low, 10, 2), 10, 2)",
    ),
    (
        "alpha191_110",
        "ts_sum(max(0.0, high - ts_delay(close, 1)), 20) / ts_sum(max(0.0, ts_delay(close, 1) - low), 20) * 100.0",
    ),
    (
        "alpha191_111",
        "sma(volume * ((close - low) - (high - close)) / (high - low), 11, 2) - sma(volume * ((close - low) - (high - close)) / (high - low), 4, 2)",
    ),
    (
        "alpha191_112",
        "(ts_sum(where(close - ts_delay(close, 1) > 0.0, close - ts_delay(close, 1), 0.0), 12) - ts_sum(where(close - ts_delay(close, 1) < 0.0, abs(close - ts_delay(close, 1)), 0.0), 12)) / (ts_sum(where(close - ts_delay(close, 1) > 0.0, close - ts_delay(close, 1), 0.0), 12) + ts_sum(where(close - ts_delay(close, 1) < 0.0, abs(close - ts_delay(close, 1)), 0.0), 12)) * 100.0",
    ),
    (
        "alpha191_113",
        "-1.0 * ((cs_rank_pct(ts_sum(ts_delay(close, 5), 20) / 20.0) * ts_corr(close, volume, 2)) * cs_rank_pct(ts_corr(ts_sum(close, 5), ts_sum(close, 20), 2)))",
    ),
    (
        "alpha191_114",
        "(cs_rank_pct(ts_delay((high - low) / (ts_sum(close, 5) / 5.0), 2)) * cs_rank_pct(cs_rank_pct(volume))) / (((high - low) / (ts_sum(close, 5) / 5.0)) / (vwap - close))",
    ),
    (
        "alpha191_115",
        "cs_rank_pct(ts_corr(high * 0.9 + close * 0.1, ts_mean(volume, 30), 10)) ^ cs_rank_pct(ts_corr(ts_rank((high + low) / 2.0, 4), ts_rank(volume, 10), 7))",
    ),
    ("alpha191_116", "ts_slope(close, 20)"),
    (
        "alpha191_117",
        "(ts_rank(volume, 32) * (1.0 - ts_rank((close + high) - low, 16))) * (1.0 - ts_rank(returns(close), 32))",
    ),
    (
        "alpha191_118",
        "ts_sum(high - open, 20) / ts_sum(open - low, 20) * 100.0",
    ),
    (
        "alpha191_119",
        "cs_rank_pct(ts_decay_linear(ts_corr(vwap, ts_sum(ts_mean(volume, 5), 26), 5), 7)) - cs_rank_pct(ts_decay_linear(ts_rank(ts_min(ts_corr(cs_rank_pct(open), cs_rank_pct(ts_mean(volume, 15)), 21), 9), 7), 8))",
    ),
    (
        "alpha191_120",
        "cs_rank_pct(vwap - close) / cs_rank_pct(vwap + close)",
    ),
    (
        "alpha191_121",
        "(cs_rank_pct(vwap - ts_min(vwap, 12)) ^ ts_rank(ts_corr(ts_rank(vwap, 20), ts_rank(ts_mean(volume, 60), 2), 18), 3)) * -1.0",
    ),
    (
        "alpha191_122",
        "(sma(sma(sma(log(close), 13, 2), 13, 2), 13, 2) - ts_delay(sma(sma(sma(log(close), 13, 2), 13, 2), 13, 2), 1)) / ts_delay(sma(sma(sma(log(close), 13, 2), 13, 2), 13, 2), 1)",
    ),
    (
        "alpha191_123",
        "(cs_rank_pct(ts_corr(ts_sum((high + low) / 2.0, 20), ts_sum(ts_mean(volume, 60), 20), 9)) < cs_rank_pct(ts_corr(low, volume, 6))) * -1.0",
    ),
    (
        "alpha191_124",
        "(close - vwap) / ts_decay_linear(cs_rank_pct(ts_max(close, 30)), 2)",
    ),
    (
        "alpha191_125",
        "cs_rank_pct(ts_decay_linear(ts_corr(vwap, ts_mean(volume, 80), 17), 20)) / cs_rank_pct(ts_decay_linear(ts_delta(close * 0.5 + vwap * 0.5, 3), 16))",
    ),
    ("alpha191_126", "(close + high + low) / 3.0"),
    (
        "alpha191_127",
        "ts_mean((100.0 * (close - ts_max(close, 12)) / ts_max(close, 12)) ^ 2.0, 12) ^ 0.5",
    ),
    (
        "alpha191_128",
        "100.0 - 100.0 / (1.0 + ts_sum(where((high + low + close) / 3.0 > ts_delay((high + low + close) / 3.0, 1), (high + low + close) / 3.0 * volume, 0.0), 14) / ts_sum(where((high + low + close) / 3.0 < ts_delay((high + low + close) / 3.0, 1), (high + low + close) / 3.0 * volume, 0.0), 14))",
    ),
    (
        "alpha191_129",
        "ts_sum(where(close - ts_delay(close, 1) < 0.0, abs(close - ts_delay(close, 1)), 0.0), 12)",
    ),
    (
        "alpha191_130",
        "cs_rank_pct(ts_decay_linear(ts_corr((high + low) / 2.0, ts_mean(volume, 40), 9), 10)) / cs_rank_pct(ts_decay_linear(ts_corr(cs_rank_pct(vwap), cs_rank_pct(volume), 7), 3))",
    ),
    (
        "alpha191_131",
        "cs_rank_pct(ts_delta(vwap, 1)) ^ ts_rank(ts_corr(close, ts_mean(volume, 50), 18), 18)",
    ),
    ("alpha191_132", "ts_mean(amount, 20)"),
    (
        "alpha191_133",
        "((20.0 - ts_argmax(high, 20)) / 20.0) * 100.0 - ((20.0 - ts_argmin(low, 20)) / 20.0) * 100.0",
    ),
    (
        "alpha191_134",
        "(close - ts_delay(close, 12)) / ts_delay(close, 12) * volume",
    ),
    (
        "alpha191_135",
        "sma(ts_delay(close / ts_delay(close, 20), 1), 20, 1)",
    ),
    (
        "alpha191_136",
        "(-1.0 * cs_rank_pct(ts_delta(returns(close), 3))) * ts_corr(open, volume, 10)",
    ),
    (
        "alpha191_137",
        "16.0 * (close - ts_delay(close, 1) + (close - open) / 2.0 + ts_delay(close, 1) - ts_delay(open, 1)) / where((abs(high - ts_delay(close, 1)) > abs(low - ts_delay(close, 1))) & (abs(high - ts_delay(close, 1)) > abs(high - ts_delay(low, 1))), abs(high - ts_delay(close, 1)) + abs(low - ts_delay(close, 1)) / 2.0 + abs(ts_delay(close, 1) - ts_delay(open, 1)) / 4.0, where((abs(low - ts_delay(close, 1)) > abs(high - ts_delay(low, 1))) & (abs(low - ts_delay(close, 1)) > abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1)) + abs(high - ts_delay(close, 1)) / 2.0 + abs(ts_delay(close, 1) - ts_delay(open, 1)) / 4.0, abs(high - ts_delay(low, 1)) + abs(ts_delay(close, 1) - ts_delay(open, 1)) / 4.0)) * max(abs(high - ts_delay(close, 1)), abs(low - ts_delay(close, 1)))",
    ),
    (
        "alpha191_138",
        "(cs_rank_pct(ts_decay_linear(ts_delta(low * 0.7 + vwap * 0.3, 3), 20)) - ts_rank(ts_decay_linear(ts_rank(ts_corr(ts_rank(low, 8), ts_rank(ts_mean(volume, 60), 17), 5), 19), 16), 7)) * -1.0",
    ),
    ("alpha191_139", "-1.0 * ts_corr(open, volume, 10)"),
    (
        "alpha191_140",
        "min(cs_rank_pct(ts_decay_linear((cs_rank_pct(open) + cs_rank_pct(low)) - (cs_rank_pct(high) + cs_rank_pct(close)), 8)), ts_rank(ts_decay_linear(ts_corr(ts_rank(close, 8), ts_rank(ts_mean(volume, 60), 20), 8), 7), 3))",
    ),
    (
        "alpha191_141",
        "cs_rank_pct(ts_corr(cs_rank_pct(high), cs_rank_pct(ts_mean(volume, 15)), 9)) * -1.0",
    ),
    (
        "alpha191_142",
        "((-1.0 * cs_rank_pct(ts_rank(close, 10))) * cs_rank_pct(ts_delta(ts_delta(close, 1), 1))) * cs_rank_pct(ts_rank(volume / ts_mean(volume, 20), 5))",
    ),
    (
        "alpha191_143",
        "ts_cumprod(where(close > ts_delay(close, 1), 1.0 + returns(close), 1.0))",
    ),
    (
        "alpha191_144",
        "fill_nan(ts_cond_sum(abs(close / ts_delay(close, 1) - 1.0) / amount, close < ts_delay(close, 1), 20), 0.0) / ts_cond_count(1.0, close < ts_delay(close, 1), 20)",
    ),
    (
        "alpha191_145",
        "(ts_mean(volume, 9) - ts_mean(volume, 26)) / ts_mean(volume, 12) * 100.0",
    ),
    (
        "alpha191_146",
        "ts_mean(returns(close) - sma(returns(close), 61, 2), 20) * (returns(close) - sma(returns(close), 61, 2)) / sma((returns(close) - (returns(close) - sma(returns(close), 61, 2))) ^ 2.0, 60, 1)",
    ),
    ("alpha191_147", "ts_slope(ts_mean(close, 12), 12)"),
    (
        "alpha191_148",
        "(cs_rank_pct(ts_corr(open, ts_sum(ts_mean(volume, 60), 9), 6)) < cs_rank_pct(open - ts_min(open, 14))) * -1.0",
    ),
    ("alpha191_150", "(close + high + low) / 3.0 * volume"),
    ("alpha191_151", "sma(close - ts_delay(close, 20), 20, 1)"),
    (
        "alpha191_152",
        "sma(ts_mean(ts_delay(sma(ts_delay(close / ts_delay(close, 9), 1), 9, 1), 1), 12) - ts_mean(ts_delay(sma(ts_delay(close / ts_delay(close, 9), 1), 9, 1), 1), 26), 9, 1)",
    ),
    (
        "alpha191_153",
        "(ts_mean(close, 3) + ts_mean(close, 6) + ts_mean(close, 12) + ts_mean(close, 24)) / 4.0",
    ),
    (
        "alpha191_154",
        "(vwap - ts_min(vwap, 16)) < ts_corr(vwap, ts_mean(volume, 180), 18)",
    ),
    (
        "alpha191_155",
        "sma(volume, 13, 2) - sma(volume, 27, 2) - sma(sma(volume, 13, 2) - sma(volume, 27, 2), 10, 2)",
    ),
    (
        "alpha191_156",
        "max(cs_rank_pct(ts_decay_linear(ts_delta(vwap, 5), 3)), cs_rank_pct(ts_decay_linear((ts_delta(open * 0.15 + low * 0.85, 2) / (open * 0.15 + low * 0.85)) * -1.0, 3))) * -1.0",
    ),
    (
        "alpha191_157",
        "ts_min(ts_product(cs_rank_pct(cs_rank_pct(log(ts_sum(ts_min(cs_rank_pct(cs_rank_pct(-1.0 * cs_rank_pct(ts_delta(close - 1.0, 5)))), 2), 1)))), 1), 5) + ts_rank(ts_delay(-1.0 * returns(close), 6), 5)",
    ),
    (
        "alpha191_158",
        "((high - sma(close, 15, 2)) - (low - sma(close, 15, 2))) / close",
    ),
    (
        "alpha191_159",
        "((close - ts_sum(min(low, ts_delay(close, 1)), 6)) / ts_sum(max(high, ts_delay(close, 1)) - min(low, ts_delay(close, 1)), 6) * 12.0 * 24.0 + (close - ts_sum(min(low, ts_delay(close, 1)), 12)) / ts_sum(max(high, ts_delay(close, 1)) - min(low, ts_delay(close, 1)), 12) * 6.0 * 24.0 + (close - ts_sum(min(low, ts_delay(close, 1)), 24)) / ts_sum(max(high, ts_delay(close, 1)) - min(low, ts_delay(close, 1)), 24) * 6.0 * 24.0) * 100.0 / (6.0 * 12.0 + 6.0 * 24.0 + 12.0 * 24.0)",
    ),
    (
        "alpha191_160",
        "sma(where(close <= ts_delay(close, 1), ts_std(close, 20), 0.0), 20, 1)",
    ),
    (
        "alpha191_161",
        "ts_mean(max(max(high - low, abs(ts_delay(close, 1) - high)), abs(ts_delay(close, 1) - low)), 12)",
    ),
    (
        "alpha191_162",
        "(sma(max(close - ts_delay(close, 1), 0.0), 12, 1) / sma(abs(close - ts_delay(close, 1)), 12, 1) * 100.0 - ts_min(sma(max(close - ts_delay(close, 1), 0.0), 12, 1) / sma(abs(close - ts_delay(close, 1)), 12, 1) * 100.0, 12)) / (ts_max(sma(max(close - ts_delay(close, 1), 0.0), 12, 1) / sma(abs(close - ts_delay(close, 1)), 12, 1) * 100.0, 12) - ts_min(sma(max(close - ts_delay(close, 1), 0.0), 12, 1) / sma(abs(close - ts_delay(close, 1)), 12, 1) * 100.0, 12))",
    ),
    (
        "alpha191_163",
        "cs_rank_pct((((-1.0 * returns(close)) * ts_mean(volume, 20)) * vwap) * (high - close))",
    ),
    (
        "alpha191_164",
        "sma((where(close > ts_delay(close, 1), 1.0 / (close - ts_delay(close, 1)), 1.0) - ts_min(where(close > ts_delay(close, 1), 1.0 / (close - ts_delay(close, 1)), 1.0), 12)) / (high - low) * 100.0, 13, 2)",
    ),
    (
        "alpha191_165",
        "(ts_max(ts_sum(close - ts_mean(close, 48), 48), 48) - ts_min(ts_sum(close - ts_mean(close, 48), 48), 48)) / ts_std(close, 48)",
    ),
    (
        "alpha191_166",
        "-20.0 * (19.0 ^ 1.5) * ts_sum(returns(close) - ts_mean(returns(close), 20), 20) / (19.0 * 18.0 * (ts_sum(returns(close) ^ 2.0, 20) ^ 1.5))",
    ),
    (
        "alpha191_167",
        "ts_sum(where(close - ts_delay(close, 1) > 0.0, close - ts_delay(close, 1), 0.0), 12)",
    ),
    ("alpha191_168", "-1.0 * volume / ts_mean(volume, 20)"),
    (
        "alpha191_169",
        "sma(ts_mean(ts_delay(sma(close - ts_delay(close, 1), 9, 1), 1), 12) - ts_mean(ts_delay(sma(close - ts_delay(close, 1), 9, 1), 1), 26), 10, 1)",
    ),
    (
        "alpha191_170",
        "(((cs_rank_pct(1.0 / close) * volume) / ts_mean(volume, 20)) * ((high * cs_rank_pct(high - close)) / (ts_sum(high, 5) / 5.0))) - cs_rank_pct(vwap - ts_delay(vwap, 5))",
    ),
    (
        "alpha191_171",
        "(-1.0 * ((low - close) * (open ^ 5.0))) / ((close - high) * (close ^ 5.0))",
    ),
    (
        "alpha191_172",
        "ts_mean(abs(ts_sum(where(((ts_delay(low, 1) - low) > 0.0) & ((ts_delay(low, 1) - low) > (high - ts_delay(high, 1))), ts_delay(low, 1) - low, 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14) - ts_sum(where(((high - ts_delay(high, 1)) > 0.0) & ((high - ts_delay(high, 1)) > (ts_delay(low, 1) - low)), high - ts_delay(high, 1), 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14)) / (ts_sum(where(((ts_delay(low, 1) - low) > 0.0) & ((ts_delay(low, 1) - low) > (high - ts_delay(high, 1))), ts_delay(low, 1) - low, 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14) + ts_sum(where(((high - ts_delay(high, 1)) > 0.0) & ((high - ts_delay(high, 1)) > (ts_delay(low, 1) - low)), high - ts_delay(high, 1), 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14)) * 100.0, 6)",
    ),
    (
        "alpha191_173",
        "3.0 * sma(close, 13, 2) - 2.0 * sma(sma(close, 13, 2), 13, 2) + sma(sma(sma(log(close), 13, 2), 13, 2), 13, 2)",
    ),
    (
        "alpha191_174",
        "sma(where(close > ts_delay(close, 1), ts_std(close, 20), 0.0), 20, 1)",
    ),
    (
        "alpha191_175",
        "ts_mean(max(max(high - low, abs(ts_delay(close, 1) - high)), abs(ts_delay(close, 1) - low)), 6)",
    ),
    (
        "alpha191_176",
        "ts_corr(cs_rank_pct((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12))), cs_rank_pct(volume), 6)",
    ),
    (
        "alpha191_177",
        "((20.0 - ts_argmax(high, 20)) / 20.0) * 100.0",
    ),
    (
        "alpha191_178",
        "(close - ts_delay(close, 1)) / ts_delay(close, 1) * volume",
    ),
    (
        "alpha191_179",
        "cs_rank_pct(ts_corr(vwap, volume, 4)) * cs_rank_pct(ts_corr(cs_rank_pct(low), cs_rank_pct(ts_mean(volume, 50)), 12))",
    ),
    (
        "alpha191_180",
        "where(ts_mean(volume, 20) < volume, -1.0 * ts_rank(abs(ts_delta(close, 7)), 60) * sign(ts_delta(close, 7)), -1.0 * volume)",
    ),
    (
        "alpha191_183",
        "(ts_max(ts_sum(close - ts_mean(close, 24), 24), 24) - ts_min(ts_sum(close - ts_mean(close, 24), 24), 24)) / ts_std(close, 24)",
    ),
    (
        "alpha191_184",
        "cs_rank_pct(ts_corr(ts_delay(open - close, 1), close, 200)) + cs_rank_pct(open - close)",
    ),
    (
        "alpha191_185",
        "cs_rank_pct(-1.0 * ((1.0 - open / close) ^ 2.0))",
    ),
    (
        "alpha191_186",
        "(ts_mean(abs(ts_sum(where(((ts_delay(low, 1) - low) > 0.0) & ((ts_delay(low, 1) - low) > (high - ts_delay(high, 1))), ts_delay(low, 1) - low, 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14) - ts_sum(where(((high - ts_delay(high, 1)) > 0.0) & ((high - ts_delay(high, 1)) > (ts_delay(low, 1) - low)), high - ts_delay(high, 1), 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14)) / (ts_sum(where(((ts_delay(low, 1) - low) > 0.0) & ((ts_delay(low, 1) - low) > (high - ts_delay(high, 1))), ts_delay(low, 1) - low, 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14) + ts_sum(where(((high - ts_delay(high, 1)) > 0.0) & ((high - ts_delay(high, 1)) > (ts_delay(low, 1) - low)), high - ts_delay(high, 1), 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14)) * 100.0, 6) + ts_delay(ts_mean(abs(ts_sum(where(((ts_delay(low, 1) - low) > 0.0) & ((ts_delay(low, 1) - low) > (high - ts_delay(high, 1))), ts_delay(low, 1) - low, 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14) - ts_sum(where(((high - ts_delay(high, 1)) > 0.0) & ((high - ts_delay(high, 1)) > (ts_delay(low, 1) - low)), high - ts_delay(high, 1), 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14)) / (ts_sum(where(((ts_delay(low, 1) - low) > 0.0) & ((ts_delay(low, 1) - low) > (high - ts_delay(high, 1))), ts_delay(low, 1) - low, 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14) + ts_sum(where(((high - ts_delay(high, 1)) > 0.0) & ((high - ts_delay(high, 1)) > (ts_delay(low, 1) - low)), high - ts_delay(high, 1), 0.0), 14) * 100.0 / ts_sum(max(max(high - low, abs(high - ts_delay(close, 1))), abs(low - ts_delay(close, 1))), 14)) * 100.0, 6), 6)) / 2.0",
    ),
    (
        "alpha191_187",
        "ts_sum(where(open <= ts_delay(open, 1), 0.0, max(high - open, open - ts_delay(open, 1))), 20)",
    ),
    (
        "alpha191_188",
        "((high - low - sma(high - low, 11, 2)) / sma(high - low, 11, 2)) * 100.0",
    ),
    ("alpha191_189", "ts_mean(abs(close - ts_mean(close, 6)), 6)"),
    (
        "alpha191_190",
        "log((ts_cond_count(1.0, returns(close) > ((close / ts_delay(close, 19)) ^ 0.05 - 1.0), 20) - 1.0) * fill_nan(ts_cond_sum((returns(close) - ((close / ts_delay(close, 19)) ^ 0.05 - 1.0)) ^ 2.0, returns(close) < ((close / ts_delay(close, 19)) ^ 0.05 - 1.0), 20), 0.0) / (ts_cond_count(1.0, returns(close) < ((close / ts_delay(close, 19)) ^ 0.05 - 1.0), 20) * fill_nan(ts_cond_sum((returns(close) - ((close / ts_delay(close, 19)) ^ 0.05 - 1.0)) ^ 2.0, returns(close) > ((close / ts_delay(close, 19)) ^ 0.05 - 1.0), 20), 0.0)))",
    ),
    (
        "alpha191_191",
        "(ts_corr(ts_mean(volume, 20), low, 5) + (high + low) / 2.0) - close",
    ),
];

/// The 5 Guotai Junan Alpha191 factors referencing `benchmark_close` / `benchmark_open`.
pub const ALPHA191_BENCHMARK_EXPRESSIONS: &[(&str, &str)] = &[
    (
        "alpha191_030",
        "ts_decay_exp(ts_regresi(returns(close), returns(benchmark_close), 60) ^ 2.0, 20, 0.9)",
    ),
    (
        "alpha191_075",
        "ts_cond_count(1.0, (close > open) & (benchmark_close < benchmark_open), 50) / ts_cond_count(1.0, benchmark_close < benchmark_open, 50)",
    ),
    (
        "alpha191_149",
        "ts_regbeta(where(benchmark_close < ts_delay(benchmark_close, 1), returns(close), nan), where(benchmark_close < ts_delay(benchmark_close, 1), returns(benchmark_close), nan), 252)",
    ),
    (
        "alpha191_181",
        "ts_sum((returns(close) - ts_mean(returns(close), 20)) - ((benchmark_close - ts_mean(benchmark_close, 20)) ^ 2.0), 20) / ts_sum((benchmark_close - ts_mean(benchmark_close, 20)) ^ 3.0, 20)",
    ),
    (
        "alpha191_182",
        "ts_cond_count(1.0, ((close > open) & (benchmark_close > benchmark_open)) | ((close < open) & (benchmark_close < benchmark_open)), 20) / 20.0",
    ),
];

/// Return all 191 Guotai Junan Alpha191 factors sorted by canonical name (`alpha191_001`..`alpha191_191`).
pub fn alpha191_expressions() -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::with_capacity(
        ALPHA191_PRICE_VOLUME_EXPRESSIONS.len() + ALPHA191_BENCHMARK_EXPRESSIONS.len(),
    );
    out.extend_from_slice(ALPHA191_PRICE_VOLUME_EXPRESSIONS);
    out.extend_from_slice(ALPHA191_BENCHMARK_EXPRESSIONS);
    out.sort_unstable_by_key(|(name, _)| *name);
    out
}
