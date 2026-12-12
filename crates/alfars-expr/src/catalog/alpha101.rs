//! WorldQuant Alpha101 canonical expression catalog (Kakushadze 2016, 101 factors).
//!
//! Partitioned into:
//! - `ALPHA101_PRICE_VOLUME_EXPRESSIONS`: 82 pure OHLCV + VWAP factors
//! - `ALPHA101_INDUSTRY_EXPRESSIONS`: 19 factors requiring `industry` (`group_neutralize`) or `cap`
//!
//! Semantic mappings to `alfars-expr`:
//! - `rank(x)` -> `cs_rank_pct(x)` (average-tie `r / N`)
//! - `scale(x)` -> `x / cs_sum(abs(x))`
//! - `IndNeutralize(x, g)` -> `group_neutralize(x, industry)`
//! - `signedpower(x, a)` -> `signed_power(x, a)`
//! - ternaries -> `where(cond, a, b)`; fractional window lengths floored to positive integer literals.

/// The 82 WorldQuant Alpha101 factors requiring only OHLCV + `vwap`.
pub const ALPHA101_PRICE_VOLUME_EXPRESSIONS: &[(&str, &str)] = &[
    (
        "alpha001",
        "cs_rank_pct(ts_argmax(signed_power(where(returns(close) < 0.0, ts_std(returns(close), 20), close), 2.0), 5)) - 0.5",
    ),
    (
        "alpha002",
        "-1.0 * ts_corr(cs_rank_pct(ts_delta(log(volume), 2)), cs_rank_pct((close - open) / open), 6)",
    ),
    (
        "alpha003",
        "-1.0 * ts_corr(cs_rank_pct(open), cs_rank_pct(volume), 10)",
    ),
    ("alpha004", "-1.0 * ts_rank(cs_rank_pct(low), 9)"),
    (
        "alpha005",
        "cs_rank_pct(open - ts_sum(vwap, 10) / 10.0) * (-1.0 * abs(cs_rank_pct(close - vwap)))",
    ),
    ("alpha006", "-1.0 * ts_corr(open, volume, 10)"),
    (
        "alpha007",
        "where(ts_mean(volume, 20) < volume, -1.0 * ts_rank(abs(ts_delta(close, 7)), 60) * sign(ts_delta(close, 7)), -1.0)",
    ),
    (
        "alpha008",
        "-1.0 * cs_rank_pct((ts_sum(open, 5) * ts_sum(returns(close), 5)) - ts_delay(ts_sum(open, 5) * ts_sum(returns(close), 5), 10))",
    ),
    (
        "alpha009",
        "where(0.0 < ts_min(ts_delta(close, 1), 5), ts_delta(close, 1), where(ts_max(ts_delta(close, 1), 5) < 0.0, ts_delta(close, 1), -1.0 * ts_delta(close, 1)))",
    ),
    (
        "alpha010",
        "cs_rank_pct(where(0.0 < ts_min(ts_delta(close, 1), 4), ts_delta(close, 1), where(ts_max(ts_delta(close, 1), 4) < 0.0, ts_delta(close, 1), -1.0 * ts_delta(close, 1))))",
    ),
    (
        "alpha011",
        "(cs_rank_pct(ts_max(vwap - close, 3)) + cs_rank_pct(ts_min(vwap - close, 3))) * cs_rank_pct(ts_delta(volume, 3))",
    ),
    (
        "alpha012",
        "sign(ts_delta(volume, 1)) * (-1.0 * ts_delta(close, 1))",
    ),
    (
        "alpha013",
        "-1.0 * cs_rank_pct(ts_cov(cs_rank_pct(close), cs_rank_pct(volume), 5))",
    ),
    (
        "alpha014",
        "(-1.0 * cs_rank_pct(ts_delta(returns(close), 3))) * ts_corr(open, volume, 10)",
    ),
    (
        "alpha015",
        "-1.0 * ts_sum(cs_rank_pct(ts_corr(cs_rank_pct(high), cs_rank_pct(volume), 3)), 3)",
    ),
    (
        "alpha016",
        "-1.0 * cs_rank_pct(ts_cov(cs_rank_pct(high), cs_rank_pct(volume), 5))",
    ),
    (
        "alpha017",
        "((-1.0 * cs_rank_pct(ts_rank(close, 10))) * cs_rank_pct(ts_delta(ts_delta(close, 1), 1))) * cs_rank_pct(ts_rank(volume / ts_mean(volume, 20), 5))",
    ),
    (
        "alpha018",
        "-1.0 * cs_rank_pct((ts_std(abs(close - open), 5) + (close - open)) + ts_corr(close, open, 10))",
    ),
    (
        "alpha019",
        "(-1.0 * sign((close - ts_delay(close, 7)) + ts_delta(close, 7))) * (1.0 + cs_rank_pct(1.0 + ts_sum(returns(close), 250)))",
    ),
    (
        "alpha020",
        "((-1.0 * cs_rank_pct(open - ts_delay(high, 1))) * cs_rank_pct(open - ts_delay(close, 1))) * cs_rank_pct(open - ts_delay(low, 1))",
    ),
    (
        "alpha021",
        "where((ts_sum(close, 8) / 8.0 + ts_std(close, 8)) < (ts_sum(close, 2) / 2.0), -1.0, where((ts_sum(close, 2) / 2.0) < (ts_sum(close, 8) / 8.0 - ts_std(close, 8)), 1.0, where((volume / ts_mean(volume, 20)) >= 1.0, 1.0, -1.0)))",
    ),
    (
        "alpha022",
        "-1.0 * (ts_delta(ts_corr(high, volume, 5), 5) * cs_rank_pct(ts_std(close, 20)))",
    ),
    (
        "alpha023",
        "where((ts_sum(high, 20) / 20.0) < high, -1.0 * ts_delta(high, 2), 0.0)",
    ),
    (
        "alpha024",
        "where((ts_delta(ts_sum(close, 100) / 100.0, 100) / ts_delay(close, 100)) <= 0.05, -1.0 * (close - ts_min(close, 100)), -1.0 * ts_delta(close, 3))",
    ),
    (
        "alpha025",
        "cs_rank_pct((((-1.0 * returns(close)) * ts_mean(volume, 20)) * vwap) * (high - close))",
    ),
    (
        "alpha026",
        "-1.0 * ts_max(ts_corr(ts_rank(volume, 5), ts_rank(high, 5), 5), 3)",
    ),
    (
        "alpha027",
        "where(0.5 < cs_rank_pct(ts_sum(ts_corr(cs_rank_pct(volume), cs_rank_pct(vwap), 6), 2) / 2.0), -1.0, 1.0)",
    ),
    (
        "alpha028",
        "((ts_corr(ts_mean(volume, 20), low, 5) + (high + low) / 2.0) - close) / cs_sum(abs((ts_corr(ts_mean(volume, 20), low, 5) + (high + low) / 2.0) - close))",
    ),
    (
        "alpha029",
        "ts_min(ts_product(cs_rank_pct(cs_rank_pct(log(ts_sum(ts_min(cs_rank_pct(cs_rank_pct(-1.0 * cs_rank_pct(ts_delta(close - 1.0, 5)))), 2), 1)) / cs_sum(abs(log(ts_sum(ts_min(cs_rank_pct(cs_rank_pct(-1.0 * cs_rank_pct(ts_delta(close - 1.0, 5)))), 2), 1)))))), 1), 5) + ts_rank(ts_delay(-1.0 * returns(close), 6), 5)",
    ),
    (
        "alpha030",
        "((1.0 - cs_rank_pct(sign(close - ts_delay(close, 1)) + sign(ts_delay(close, 1) - ts_delay(close, 2)) + sign(ts_delay(close, 2) - ts_delay(close, 3)))) * ts_sum(volume, 5)) / ts_sum(volume, 20)",
    ),
    (
        "alpha031",
        "(cs_rank_pct(cs_rank_pct(cs_rank_pct(ts_decay_linear(-1.0 * cs_rank_pct(cs_rank_pct(ts_delta(close, 10))), 10)))) + cs_rank_pct(-1.0 * ts_delta(close, 3))) + sign(ts_corr(ts_mean(volume, 20), low, 12) / cs_sum(abs(ts_corr(ts_mean(volume, 20), low, 12))))",
    ),
    (
        "alpha032",
        "((ts_sum(close, 7) / 7.0 - close) / cs_sum(abs(ts_sum(close, 7) / 7.0 - close))) + 20.0 * (ts_corr(vwap, ts_delay(close, 5), 230) / cs_sum(abs(ts_corr(vwap, ts_delay(close, 5), 230))))",
    ),
    (
        "alpha033",
        "cs_rank_pct(-1.0 * ((1.0 - open / close) ^ 1.0))",
    ),
    (
        "alpha034",
        "cs_rank_pct((1.0 - cs_rank_pct(ts_std(returns(close), 2) / ts_std(returns(close), 5))) + (1.0 - cs_rank_pct(ts_delta(close, 1))))",
    ),
    (
        "alpha035",
        "(ts_rank(volume, 32) * (1.0 - ts_rank((close + high) - low, 16))) * (1.0 - ts_rank(returns(close), 32))",
    ),
    (
        "alpha036",
        "2.21 * cs_rank_pct(ts_corr(close - open, ts_delay(volume, 1), 15)) + 0.7 * cs_rank_pct(open - close) + 0.73 * cs_rank_pct(ts_rank(ts_delay(-1.0 * returns(close), 6), 5)) + cs_rank_pct(abs(ts_corr(vwap, ts_mean(volume, 20), 6))) + 0.6 * cs_rank_pct((ts_sum(close, 200) / 200.0 - open) * (close - open))",
    ),
    (
        "alpha037",
        "cs_rank_pct(ts_corr(ts_delay(open - close, 1), close, 200)) + cs_rank_pct(open - close)",
    ),
    (
        "alpha038",
        "(-1.0 * cs_rank_pct(ts_rank(close, 10))) * cs_rank_pct(close / open)",
    ),
    (
        "alpha039",
        "(-1.0 * cs_rank_pct(ts_delta(close, 7) * (1.0 - cs_rank_pct(ts_decay_linear(volume / ts_mean(volume, 20), 9))))) * (1.0 + cs_rank_pct(ts_sum(returns(close), 250)))",
    ),
    (
        "alpha040",
        "(-1.0 * cs_rank_pct(ts_std(high, 10))) * ts_corr(high, volume, 10)",
    ),
    ("alpha041", "((high * low) ^ 0.5) - vwap"),
    (
        "alpha042",
        "cs_rank_pct(vwap - close) / cs_rank_pct(vwap + close)",
    ),
    (
        "alpha043",
        "ts_rank(volume / ts_mean(volume, 20), 20) * ts_rank(-1.0 * ts_delta(close, 7), 8)",
    ),
    ("alpha044", "-1.0 * ts_corr(high, cs_rank_pct(volume), 5)"),
    (
        "alpha045",
        "-1.0 * ((cs_rank_pct(ts_sum(ts_delay(close, 5), 20) / 20.0) * ts_corr(close, volume, 2)) * cs_rank_pct(ts_corr(ts_sum(close, 5), ts_sum(close, 20), 2)))",
    ),
    (
        "alpha046",
        "where(0.25 < ((ts_delay(close, 20) - ts_delay(close, 10)) / 10.0 - (ts_delay(close, 10) - close) / 10.0), -1.0, where(((ts_delay(close, 20) - ts_delay(close, 10)) / 10.0 - (ts_delay(close, 10) - close) / 10.0) < 0.0, 1.0, -1.0 * (close - ts_delay(close, 1))))",
    ),
    (
        "alpha047",
        "(((cs_rank_pct(1.0 / close) * volume) / ts_mean(volume, 20)) * ((high * cs_rank_pct(high - close)) / (ts_sum(high, 5) / 5.0))) - cs_rank_pct(vwap - ts_delay(vwap, 5))",
    ),
    (
        "alpha049",
        "where(((ts_delay(close, 20) - ts_delay(close, 10)) / 10.0 - (ts_delay(close, 10) - close) / 10.0) < -0.1, 1.0, -1.0 * (close - ts_delay(close, 1)))",
    ),
    (
        "alpha050",
        "-1.0 * ts_max(cs_rank_pct(ts_corr(cs_rank_pct(volume), cs_rank_pct(vwap), 5)), 5)",
    ),
    (
        "alpha051",
        "where(((ts_delay(close, 20) - ts_delay(close, 10)) / 10.0 - (ts_delay(close, 10) - close) / 10.0) < -0.05, 1.0, -1.0 * (close - ts_delay(close, 1)))",
    ),
    (
        "alpha052",
        "((-1.0 * ts_min(low, 5) + ts_delay(ts_min(low, 5), 5)) * cs_rank_pct((ts_sum(returns(close), 240) - ts_sum(returns(close), 20)) / 220.0)) * ts_rank(volume, 5)",
    ),
    (
        "alpha053",
        "-1.0 * ts_delta(((close - low) - (high - close)) / (close - low), 9)",
    ),
    (
        "alpha054",
        "(-1.0 * ((low - close) * (open ^ 5.0))) / ((low - high) * (close ^ 5.0))",
    ),
    (
        "alpha055",
        "-1.0 * ts_corr(cs_rank_pct((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12))), cs_rank_pct(volume), 6)",
    ),
    (
        "alpha057",
        "-1.0 * ((close - vwap) / ts_decay_linear(cs_rank_pct(ts_argmax(close, 30)), 2))",
    ),
    (
        "alpha060",
        "-1.0 * (2.0 * (cs_rank_pct(((close - low) - (high - close)) / (high - low) * volume) / cs_sum(abs(cs_rank_pct(((close - low) - (high - close)) / (high - low) * volume)))) - (cs_rank_pct(ts_argmax(close, 10)) / cs_sum(abs(cs_rank_pct(ts_argmax(close, 10))))))",
    ),
    (
        "alpha061",
        "cs_rank_pct(vwap - ts_min(vwap, 16)) < cs_rank_pct(ts_corr(vwap, ts_mean(volume, 180), 17))",
    ),
    (
        "alpha062",
        "(cs_rank_pct(ts_corr(vwap, ts_sum(ts_mean(volume, 20), 22), 9)) < cs_rank_pct((cs_rank_pct(open) + cs_rank_pct(open)) < (cs_rank_pct((high + low) / 2.0) + cs_rank_pct(high)))) * -1.0",
    ),
    (
        "alpha064",
        "(cs_rank_pct(ts_corr(ts_sum(open * 0.178404 + low * (1.0 - 0.178404), 12), ts_sum(ts_mean(volume, 120), 12), 16)) < cs_rank_pct(ts_delta((high + low) / 2.0 * 0.178404 + vwap * (1.0 - 0.178404), 3))) * -1.0",
    ),
    (
        "alpha065",
        "(cs_rank_pct(ts_corr(open * 0.00817205 + vwap * (1.0 - 0.00817205), ts_sum(ts_mean(volume, 60), 8), 6)) < cs_rank_pct(open - ts_min(open, 13))) * -1.0",
    ),
    (
        "alpha066",
        "(cs_rank_pct(ts_decay_linear(ts_delta(vwap, 3), 7)) + ts_rank(ts_decay_linear(((low * 0.96633 + low * (1.0 - 0.96633)) - vwap) / (open - (high + low) / 2.0), 11), 6)) * -1.0",
    ),
    (
        "alpha068",
        "(ts_rank(ts_corr(cs_rank_pct(high), cs_rank_pct(ts_mean(volume, 15)), 8), 13) < cs_rank_pct(ts_delta(close * 0.518371 + low * (1.0 - 0.518371), 1))) * -1.0",
    ),
    (
        "alpha071",
        "max(ts_rank(ts_decay_linear(ts_corr(ts_rank(close, 3), ts_rank(ts_mean(volume, 180), 12), 18), 4), 15), ts_rank(ts_decay_linear(cs_rank_pct((low + open) - (vwap + vwap)) ^ 2.0, 16), 4))",
    ),
    (
        "alpha072",
        "cs_rank_pct(ts_decay_linear(ts_corr((high + low) / 2.0, ts_mean(volume, 40), 8), 10)) / cs_rank_pct(ts_decay_linear(ts_corr(ts_rank(vwap, 3), ts_rank(volume, 18), 6), 2))",
    ),
    (
        "alpha073",
        "max(cs_rank_pct(ts_decay_linear(ts_delta(vwap, 4), 2)), ts_rank(ts_decay_linear((ts_delta(open * 0.147155 + low * (1.0 - 0.147155), 2) / (open * 0.147155 + low * (1.0 - 0.147155))) * -1.0, 3), 16)) * -1.0",
    ),
    (
        "alpha074",
        "(cs_rank_pct(ts_corr(close, ts_sum(ts_mean(volume, 30), 37), 15)) < cs_rank_pct(ts_corr(cs_rank_pct(high * 0.0261661 + vwap * (1.0 - 0.0261661)), cs_rank_pct(volume), 11))) * -1.0",
    ),
    (
        "alpha075",
        "cs_rank_pct(ts_corr(vwap, volume, 4)) < cs_rank_pct(ts_corr(cs_rank_pct(low), cs_rank_pct(ts_mean(volume, 50)), 12))",
    ),
    (
        "alpha077",
        "min(cs_rank_pct(ts_decay_linear((((high + low) / 2.0) + high) - (vwap + high), 20)), cs_rank_pct(ts_decay_linear(ts_corr((high + low) / 2.0, ts_mean(volume, 40), 3), 5)))",
    ),
    (
        "alpha078",
        "cs_rank_pct(ts_corr(ts_sum(low * 0.352233 + vwap * (1.0 - 0.352233), 19), ts_sum(ts_mean(volume, 40), 19), 6)) ^ cs_rank_pct(ts_corr(cs_rank_pct(vwap), cs_rank_pct(volume), 5))",
    ),
    (
        "alpha081",
        "(cs_rank_pct(log(ts_product(cs_rank_pct(cs_rank_pct(ts_corr(vwap, ts_sum(ts_mean(volume, 10), 49), 8)) ^ 4.0), 14))) < cs_rank_pct(ts_corr(cs_rank_pct(vwap), cs_rank_pct(volume), 5))) * -1.0",
    ),
    (
        "alpha083",
        "(cs_rank_pct(ts_delay((high - low) / (ts_sum(close, 5) / 5.0), 2)) * cs_rank_pct(cs_rank_pct(volume))) / (((high - low) / (ts_sum(close, 5) / 5.0)) / (vwap - close))",
    ),
    (
        "alpha084",
        "signed_power(ts_rank(vwap - ts_max(vwap, 15), 20), ts_delta(close, 4))",
    ),
    (
        "alpha085",
        "cs_rank_pct(ts_corr(high * 0.876703 + close * (1.0 - 0.876703), ts_mean(volume, 30), 9)) ^ cs_rank_pct(ts_corr(ts_rank((high + low) / 2.0, 3), ts_rank(volume, 10), 7))",
    ),
    (
        "alpha086",
        "(ts_rank(ts_corr(close, ts_sum(ts_mean(volume, 20), 14), 6), 20) < cs_rank_pct((open + close) - (vwap + open))) * -1.0",
    ),
    (
        "alpha088",
        "min(cs_rank_pct(ts_decay_linear((cs_rank_pct(open) + cs_rank_pct(low)) - (cs_rank_pct(high) + cs_rank_pct(close)), 8)), ts_rank(ts_decay_linear(ts_corr(ts_rank(close, 8), ts_rank(ts_mean(volume, 60), 20), 8), 6), 2))",
    ),
    (
        "alpha092",
        "min(ts_rank(ts_decay_linear((((high + low) / 2.0 + close) < (low + open)), 14), 18), ts_rank(ts_decay_linear(ts_corr(cs_rank_pct(low), cs_rank_pct(ts_mean(volume, 30)), 7), 6), 6))",
    ),
    (
        "alpha094",
        "(cs_rank_pct(vwap - ts_min(vwap, 11)) ^ ts_rank(ts_corr(ts_rank(vwap, 19), ts_rank(ts_mean(volume, 60), 4), 18), 2)) * -1.0",
    ),
    (
        "alpha095",
        "cs_rank_pct(open - ts_min(open, 12)) < ts_rank(cs_rank_pct(ts_corr(ts_sum((high + low) / 2.0, 19), ts_sum(ts_mean(volume, 40), 19), 12)) ^ 5.0, 11)",
    ),
    (
        "alpha096",
        "max(ts_rank(ts_decay_linear(ts_corr(cs_rank_pct(vwap), cs_rank_pct(volume), 3), 4), 8), ts_rank(ts_decay_linear(ts_argmax(ts_corr(ts_rank(close, 7), ts_rank(ts_mean(volume, 60), 4), 3), 12), 14), 13)) * -1.0",
    ),
    (
        "alpha098",
        "cs_rank_pct(ts_decay_linear(ts_corr(vwap, ts_sum(ts_mean(volume, 5), 26), 4), 7)) - cs_rank_pct(ts_decay_linear(ts_rank(ts_argmin(ts_corr(cs_rank_pct(open), cs_rank_pct(ts_mean(volume, 15)), 20), 8), 6), 8))",
    ),
    (
        "alpha099",
        "(cs_rank_pct(ts_corr(ts_sum((high + low) / 2.0, 19), ts_sum(ts_mean(volume, 60), 19), 8)) < cs_rank_pct(ts_corr(low, volume, 6))) * -1.0",
    ),
    ("alpha101", "(close - open) / ((high - low) + 0.001)"),
];

/// The 19 WorldQuant Alpha101 factors requiring `industry` (`group_neutralize`) or `cap`.
pub const ALPHA101_INDUSTRY_EXPRESSIONS: &[(&str, &str)] = &[
    (
        "alpha048",
        "group_neutralize((ts_corr(ts_delta(close, 1), ts_delta(ts_delay(close, 1), 1), 250) * ts_delta(close, 1)) / close, industry) / ts_sum((ts_delta(close, 1) / ts_delay(close, 1)) ^ 2.0, 250)",
    ),
    (
        "alpha056",
        "-1.0 * (cs_rank_pct(ts_sum(returns(close), 10) / ts_sum(ts_sum(returns(close), 2), 3)) * cs_rank_pct(returns(close) * cap))",
    ),
    (
        "alpha058",
        "-1.0 * ts_rank(ts_decay_linear(ts_corr(group_neutralize(vwap, industry), volume, 3), 7), 5)",
    ),
    (
        "alpha059",
        "-1.0 * ts_rank(ts_decay_linear(ts_corr(group_neutralize(vwap * 0.728317 + vwap * (1.0 - 0.728317), industry), volume, 4), 16), 8)",
    ),
    (
        "alpha063",
        "(cs_rank_pct(ts_decay_linear(ts_delta(group_neutralize(close, industry), 2), 8)) - cs_rank_pct(ts_decay_linear(ts_corr(vwap * 0.318108 + open * (1.0 - 0.318108), ts_sum(ts_mean(volume, 180), 37), 13), 12))) * -1.0",
    ),
    (
        "alpha067",
        "(cs_rank_pct(high - ts_min(high, 2)) ^ cs_rank_pct(ts_corr(group_neutralize(vwap, industry), group_neutralize(ts_mean(volume, 20), industry), 6))) * -1.0",
    ),
    (
        "alpha069",
        "(cs_rank_pct(ts_max(ts_delta(group_neutralize(vwap, industry), 2), 4)) ^ ts_rank(ts_corr(close * 0.490655 + vwap * (1.0 - 0.490655), ts_mean(volume, 20), 4), 9)) * -1.0",
    ),
    (
        "alpha070",
        "(cs_rank_pct(ts_delta(vwap, 1)) ^ ts_rank(ts_corr(group_neutralize(close, industry), ts_mean(volume, 50), 17), 17)) * -1.0",
    ),
    (
        "alpha076",
        "max(cs_rank_pct(ts_decay_linear(ts_delta(vwap, 1), 11)), ts_rank(ts_decay_linear(ts_rank(ts_corr(group_neutralize(low, industry), ts_mean(volume, 81), 8), 19), 17), 19)) * -1.0",
    ),
    (
        "alpha079",
        "cs_rank_pct(ts_delta(group_neutralize(close * 0.60733 + open * (1.0 - 0.60733), industry), 1)) < cs_rank_pct(ts_corr(ts_rank(vwap, 3), ts_rank(ts_mean(volume, 150), 9), 14))",
    ),
    (
        "alpha080",
        "(cs_rank_pct(sign(ts_delta(group_neutralize(open * 0.868128 + high * (1.0 - 0.868128), industry), 4))) ^ ts_rank(ts_corr(high, ts_mean(volume, 10), 5), 5)) * -1.0",
    ),
    (
        "alpha082",
        "min(cs_rank_pct(ts_decay_linear(ts_delta(open, 1), 14)), ts_rank(ts_decay_linear(ts_corr(group_neutralize(volume, industry), open * 0.634196 + open * (1.0 - 0.634196), 17), 6), 13)) * -1.0",
    ),
    (
        "alpha087",
        "max(cs_rank_pct(ts_decay_linear(ts_delta(close * 0.369701 + vwap * (1.0 - 0.369701), 1), 2)), ts_rank(ts_decay_linear(abs(ts_corr(group_neutralize(ts_mean(volume, 81), industry), close, 13)), 4), 14)) * -1.0",
    ),
    (
        "alpha089",
        "ts_rank(ts_decay_linear(ts_corr(low * 0.967285 + low * (1.0 - 0.967285), ts_mean(volume, 10), 6), 5), 3) - ts_rank(ts_decay_linear(ts_delta(group_neutralize(vwap, industry), 3), 10), 15)",
    ),
    (
        "alpha090",
        "(cs_rank_pct(close - ts_max(close, 4)) ^ ts_rank(ts_corr(group_neutralize(ts_mean(volume, 40), industry), low, 5), 3)) * -1.0",
    ),
    (
        "alpha091",
        "(ts_rank(ts_decay_linear(ts_decay_linear(ts_corr(group_neutralize(close, industry), volume, 9), 16), 3), 4) - cs_rank_pct(ts_decay_linear(ts_corr(vwap, ts_mean(volume, 30), 4), 2))) * -1.0",
    ),
    (
        "alpha093",
        "ts_rank(ts_decay_linear(ts_corr(group_neutralize(vwap, industry), ts_mean(volume, 81), 17), 19), 7) / cs_rank_pct(ts_decay_linear(ts_delta(close * 0.524434 + vwap * (1.0 - 0.524434), 2), 16))",
    ),
    (
        "alpha097",
        "(cs_rank_pct(ts_decay_linear(ts_delta(group_neutralize(low * 0.721001 + vwap * (1.0 - 0.721001), industry), 3), 20)) - ts_rank(ts_decay_linear(ts_rank(ts_corr(ts_rank(low, 7), ts_rank(ts_mean(volume, 60), 17), 4), 18), 15), 6)) * -1.0",
    ),
    (
        "alpha100",
        "-1.0 * (((1.5 * (group_neutralize(group_neutralize(cs_rank_pct(((close - low) - (high - close)) / (high - low) * volume), industry), industry) / cs_sum(abs(group_neutralize(group_neutralize(cs_rank_pct(((close - low) - (high - close)) / (high - low) * volume), industry), industry))))) - (group_neutralize(ts_corr(close, cs_rank_pct(ts_mean(volume, 20)), 5) - cs_rank_pct(ts_argmin(close, 30)), industry) / cs_sum(abs(group_neutralize(ts_corr(close, cs_rank_pct(ts_mean(volume, 20)), 5) - cs_rank_pct(ts_argmin(close, 30)), industry))))) * (volume / ts_mean(volume, 20)))",
    ),
];

/// Return all 101 WorldQuant Alpha101 factors sorted by canonical name (`alpha001`..`alpha101`).
pub fn alpha101_expressions() -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::with_capacity(
        ALPHA101_PRICE_VOLUME_EXPRESSIONS.len() + ALPHA101_INDUSTRY_EXPRESSIONS.len(),
    );
    out.extend_from_slice(ALPHA101_PRICE_VOLUME_EXPRESSIONS);
    out.extend_from_slice(ALPHA101_INDUSTRY_EXPRESSIONS);
    out.sort_unstable_by_key(|(name, _)| *name);
    out
}
