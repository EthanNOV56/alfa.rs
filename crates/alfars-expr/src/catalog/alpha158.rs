//! Microsoft Qlib Alpha158 canonical expression catalog (158 factors).
//!
//! Composition:
//! - 9 candlestick KBAR features (`KMID`..`KSFT2`)
//! - 4 price-ratio features (`OPEN0`, `HIGH0`, `LOW0`, `VWAP0`)
//! - 29 rolling families x 5 windows (`5, 10, 20, 30, 60`) = 145 rolling features
//!
//! All denominator guards follow Qlib (`+ 1e-12`), and conditionals use `where(...)`.

/// All 158 canonical Microsoft Qlib Alpha158 `(name, expression)` definitions.
pub const ALPHA158_EXPRESSIONS: &[(&str, &str)] = &[
    // --- 9 KBAR candlestick features ---
    ("KMID", "(close - open) / (open + 1e-12)"),
    ("KLEN", "(high - low) / (open + 1e-12)"),
    ("KMID2", "(close - open) / (high - low + 1e-12)"),
    ("KUP", "(high - max(open, close)) / (open + 1e-12)"),
    ("KUP2", "(high - max(open, close)) / (high - low + 1e-12)"),
    ("KLOW", "(min(open, close) - low) / (open + 1e-12)"),
    ("KLOW2", "(min(open, close) - low) / (high - low + 1e-12)"),
    ("KSFT", "(2.0 * close - high - low) / (open + 1e-12)"),
    ("KSFT2", "(2.0 * close - high - low) / (high - low + 1e-12)"),
    // --- 4 PRICE ratio features ---
    ("OPEN0", "open / (close + 1e-12)"),
    ("HIGH0", "high / (close + 1e-12)"),
    ("LOW0", "low / (close + 1e-12)"),
    ("VWAP0", "vwap / (close + 1e-12)"),
    // --- 29 rolling families x 5 windows (5, 10, 20, 30, 60) = 145 features ---
    // 1. ROC
    ("ROC5", "ts_delay(close, 5) / (close + 1e-12)"),
    ("ROC10", "ts_delay(close, 10) / (close + 1e-12)"),
    ("ROC20", "ts_delay(close, 20) / (close + 1e-12)"),
    ("ROC30", "ts_delay(close, 30) / (close + 1e-12)"),
    ("ROC60", "ts_delay(close, 60) / (close + 1e-12)"),
    // 2. MA
    ("MA5", "ts_mean(close, 5) / (close + 1e-12)"),
    ("MA10", "ts_mean(close, 10) / (close + 1e-12)"),
    ("MA20", "ts_mean(close, 20) / (close + 1e-12)"),
    ("MA30", "ts_mean(close, 30) / (close + 1e-12)"),
    ("MA60", "ts_mean(close, 60) / (close + 1e-12)"),
    // 3. STD
    ("STD5", "ts_std(close, 5) / (close + 1e-12)"),
    ("STD10", "ts_std(close, 10) / (close + 1e-12)"),
    ("STD20", "ts_std(close, 20) / (close + 1e-12)"),
    ("STD30", "ts_std(close, 30) / (close + 1e-12)"),
    ("STD60", "ts_std(close, 60) / (close + 1e-12)"),
    // 4. BETA
    ("BETA5", "ts_slope(close, 5) / (close + 1e-12)"),
    ("BETA10", "ts_slope(close, 10) / (close + 1e-12)"),
    ("BETA20", "ts_slope(close, 20) / (close + 1e-12)"),
    ("BETA30", "ts_slope(close, 30) / (close + 1e-12)"),
    ("BETA60", "ts_slope(close, 60) / (close + 1e-12)"),
    // 5. RSQR
    ("RSQR5", "ts_rsquare(close, 5)"),
    ("RSQR10", "ts_rsquare(close, 10)"),
    ("RSQR20", "ts_rsquare(close, 20)"),
    ("RSQR30", "ts_rsquare(close, 30)"),
    ("RSQR60", "ts_rsquare(close, 60)"),
    // 6. RESI
    ("RESI5", "ts_resi(close, 5) / (close + 1e-12)"),
    ("RESI10", "ts_resi(close, 10) / (close + 1e-12)"),
    ("RESI20", "ts_resi(close, 20) / (close + 1e-12)"),
    ("RESI30", "ts_resi(close, 30) / (close + 1e-12)"),
    ("RESI60", "ts_resi(close, 60) / (close + 1e-12)"),
    // 7. MAX
    ("MAX5", "ts_max(high, 5) / (close + 1e-12)"),
    ("MAX10", "ts_max(high, 10) / (close + 1e-12)"),
    ("MAX20", "ts_max(high, 20) / (close + 1e-12)"),
    ("MAX30", "ts_max(high, 30) / (close + 1e-12)"),
    ("MAX60", "ts_max(high, 60) / (close + 1e-12)"),
    // 8. MIN
    ("MIN5", "ts_min(low, 5) / (close + 1e-12)"),
    ("MIN10", "ts_min(low, 10) / (close + 1e-12)"),
    ("MIN20", "ts_min(low, 20) / (close + 1e-12)"),
    ("MIN30", "ts_min(low, 30) / (close + 1e-12)"),
    ("MIN60", "ts_min(low, 60) / (close + 1e-12)"),
    // 9. QTLU
    ("QTLU5", "ts_quantile(close, 5, 0.8) / (close + 1e-12)"),
    ("QTLU10", "ts_quantile(close, 10, 0.8) / (close + 1e-12)"),
    ("QTLU20", "ts_quantile(close, 20, 0.8) / (close + 1e-12)"),
    ("QTLU30", "ts_quantile(close, 30, 0.8) / (close + 1e-12)"),
    ("QTLU60", "ts_quantile(close, 60, 0.8) / (close + 1e-12)"),
    // 10. QTLD
    ("QTLD5", "ts_quantile(close, 5, 0.2) / (close + 1e-12)"),
    ("QTLD10", "ts_quantile(close, 10, 0.2) / (close + 1e-12)"),
    ("QTLD20", "ts_quantile(close, 20, 0.2) / (close + 1e-12)"),
    ("QTLD30", "ts_quantile(close, 30, 0.2) / (close + 1e-12)"),
    ("QTLD60", "ts_quantile(close, 60, 0.2) / (close + 1e-12)"),
    // 11. RANK
    ("RANK5", "ts_rank(close, 5)"),
    ("RANK10", "ts_rank(close, 10)"),
    ("RANK20", "ts_rank(close, 20)"),
    ("RANK30", "ts_rank(close, 30)"),
    ("RANK60", "ts_rank(close, 60)"),
    // 12. RSV
    (
        "RSV5",
        "(close - ts_min(low, 5)) / (ts_max(high, 5) - ts_min(low, 5) + 1e-12)",
    ),
    (
        "RSV10",
        "(close - ts_min(low, 10)) / (ts_max(high, 10) - ts_min(low, 10) + 1e-12)",
    ),
    (
        "RSV20",
        "(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 1e-12)",
    ),
    (
        "RSV30",
        "(close - ts_min(low, 30)) / (ts_max(high, 30) - ts_min(low, 30) + 1e-12)",
    ),
    (
        "RSV60",
        "(close - ts_min(low, 60)) / (ts_max(high, 60) - ts_min(low, 60) + 1e-12)",
    ),
    // 13. IMAX
    ("IMAX5", "ts_argmax(high, 5) / 5.0"),
    ("IMAX10", "ts_argmax(high, 10) / 10.0"),
    ("IMAX20", "ts_argmax(high, 20) / 20.0"),
    ("IMAX30", "ts_argmax(high, 30) / 30.0"),
    ("IMAX60", "ts_argmax(high, 60) / 60.0"),
    // 14. IMIN
    ("IMIN5", "ts_argmin(low, 5) / 5.0"),
    ("IMIN10", "ts_argmin(low, 10) / 10.0"),
    ("IMIN20", "ts_argmin(low, 20) / 20.0"),
    ("IMIN30", "ts_argmin(low, 30) / 30.0"),
    ("IMIN60", "ts_argmin(low, 60) / 60.0"),
    // 15. IMXD
    ("IMXD5", "(ts_argmax(high, 5) - ts_argmin(low, 5)) / 5.0"),
    (
        "IMXD10",
        "(ts_argmax(high, 10) - ts_argmin(low, 10)) / 10.0",
    ),
    (
        "IMXD20",
        "(ts_argmax(high, 20) - ts_argmin(low, 20)) / 20.0",
    ),
    (
        "IMXD30",
        "(ts_argmax(high, 30) - ts_argmin(low, 30)) / 30.0",
    ),
    (
        "IMXD60",
        "(ts_argmax(high, 60) - ts_argmin(low, 60)) / 60.0",
    ),
    // 16. CORR
    ("CORR5", "ts_corr(close, log(volume + 1.0), 5)"),
    ("CORR10", "ts_corr(close, log(volume + 1.0), 10)"),
    ("CORR20", "ts_corr(close, log(volume + 1.0), 20)"),
    ("CORR30", "ts_corr(close, log(volume + 1.0), 30)"),
    ("CORR60", "ts_corr(close, log(volume + 1.0), 60)"),
    // 17. CORD
    (
        "CORD5",
        "ts_corr(close / (ts_delay(close, 1) + 1e-12), log(volume / (ts_delay(volume, 1) + 1e-12) + 1.0), 5)",
    ),
    (
        "CORD10",
        "ts_corr(close / (ts_delay(close, 1) + 1e-12), log(volume / (ts_delay(volume, 1) + 1e-12) + 1.0), 10)",
    ),
    (
        "CORD20",
        "ts_corr(close / (ts_delay(close, 1) + 1e-12), log(volume / (ts_delay(volume, 1) + 1e-12) + 1.0), 20)",
    ),
    (
        "CORD30",
        "ts_corr(close / (ts_delay(close, 1) + 1e-12), log(volume / (ts_delay(volume, 1) + 1e-12) + 1.0), 30)",
    ),
    (
        "CORD60",
        "ts_corr(close / (ts_delay(close, 1) + 1e-12), log(volume / (ts_delay(volume, 1) + 1e-12) + 1.0), 60)",
    ),
    // 18. CNTP
    (
        "CNTP5",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 5)",
    ),
    (
        "CNTP10",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 10)",
    ),
    (
        "CNTP20",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 20)",
    ),
    (
        "CNTP30",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 30)",
    ),
    (
        "CNTP60",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 60)",
    ),
    // 19. CNTN
    (
        "CNTN5",
        "ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 5)",
    ),
    (
        "CNTN10",
        "ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 10)",
    ),
    (
        "CNTN20",
        "ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 20)",
    ),
    (
        "CNTN30",
        "ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 30)",
    ),
    (
        "CNTN60",
        "ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 60)",
    ),
    // 20. CNTD
    (
        "CNTD5",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 5) - ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 5)",
    ),
    (
        "CNTD10",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 10) - ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 10)",
    ),
    (
        "CNTD20",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 20) - ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 20)",
    ),
    (
        "CNTD30",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 30) - ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 30)",
    ),
    (
        "CNTD60",
        "ts_mean(where(close > ts_delay(close, 1), 1.0, 0.0), 60) - ts_mean(where(close < ts_delay(close, 1), 1.0, 0.0), 60)",
    ),
    // 21. SUMP
    (
        "SUMP5",
        "ts_sum(max(close - ts_delay(close, 1), 0.0), 5) / (ts_sum(abs(close - ts_delay(close, 1)), 5) + 1e-12)",
    ),
    (
        "SUMP10",
        "ts_sum(max(close - ts_delay(close, 1), 0.0), 10) / (ts_sum(abs(close - ts_delay(close, 1)), 10) + 1e-12)",
    ),
    (
        "SUMP20",
        "ts_sum(max(close - ts_delay(close, 1), 0.0), 20) / (ts_sum(abs(close - ts_delay(close, 1)), 20) + 1e-12)",
    ),
    (
        "SUMP30",
        "ts_sum(max(close - ts_delay(close, 1), 0.0), 30) / (ts_sum(abs(close - ts_delay(close, 1)), 30) + 1e-12)",
    ),
    (
        "SUMP60",
        "ts_sum(max(close - ts_delay(close, 1), 0.0), 60) / (ts_sum(abs(close - ts_delay(close, 1)), 60) + 1e-12)",
    ),
    // 22. SUMN
    (
        "SUMN5",
        "ts_sum(max(ts_delay(close, 1) - close, 0.0), 5) / (ts_sum(abs(close - ts_delay(close, 1)), 5) + 1e-12)",
    ),
    (
        "SUMN10",
        "ts_sum(max(ts_delay(close, 1) - close, 0.0), 10) / (ts_sum(abs(close - ts_delay(close, 1)), 10) + 1e-12)",
    ),
    (
        "SUMN20",
        "ts_sum(max(ts_delay(close, 1) - close, 0.0), 20) / (ts_sum(abs(close - ts_delay(close, 1)), 20) + 1e-12)",
    ),
    (
        "SUMN30",
        "ts_sum(max(ts_delay(close, 1) - close, 0.0), 30) / (ts_sum(abs(close - ts_delay(close, 1)), 30) + 1e-12)",
    ),
    (
        "SUMN60",
        "ts_sum(max(ts_delay(close, 1) - close, 0.0), 60) / (ts_sum(abs(close - ts_delay(close, 1)), 60) + 1e-12)",
    ),
    // 23. SUMD
    (
        "SUMD5",
        "(ts_sum(max(close - ts_delay(close, 1), 0.0), 5) - ts_sum(max(ts_delay(close, 1) - close, 0.0), 5)) / (ts_sum(abs(close - ts_delay(close, 1)), 5) + 1e-12)",
    ),
    (
        "SUMD10",
        "(ts_sum(max(close - ts_delay(close, 1), 0.0), 10) - ts_sum(max(ts_delay(close, 1) - close, 0.0), 10)) / (ts_sum(abs(close - ts_delay(close, 1)), 10) + 1e-12)",
    ),
    (
        "SUMD20",
        "(ts_sum(max(close - ts_delay(close, 1), 0.0), 20) - ts_sum(max(ts_delay(close, 1) - close, 0.0), 20)) / (ts_sum(abs(close - ts_delay(close, 1)), 20) + 1e-12)",
    ),
    (
        "SUMD30",
        "(ts_sum(max(close - ts_delay(close, 1), 0.0), 30) - ts_sum(max(ts_delay(close, 1) - close, 0.0), 30)) / (ts_sum(abs(close - ts_delay(close, 1)), 30) + 1e-12)",
    ),
    (
        "SUMD60",
        "(ts_sum(max(close - ts_delay(close, 1), 0.0), 60) - ts_sum(max(ts_delay(close, 1) - close, 0.0), 60)) / (ts_sum(abs(close - ts_delay(close, 1)), 60) + 1e-12)",
    ),
    // 24. VMA
    ("VMA5", "ts_mean(volume, 5) / (volume + 1e-12)"),
    ("VMA10", "ts_mean(volume, 10) / (volume + 1e-12)"),
    ("VMA20", "ts_mean(volume, 20) / (volume + 1e-12)"),
    ("VMA30", "ts_mean(volume, 30) / (volume + 1e-12)"),
    ("VMA60", "ts_mean(volume, 60) / (volume + 1e-12)"),
    // 25. VSTD
    ("VSTD5", "ts_std(volume, 5) / (volume + 1e-12)"),
    ("VSTD10", "ts_std(volume, 10) / (volume + 1e-12)"),
    ("VSTD20", "ts_std(volume, 20) / (volume + 1e-12)"),
    ("VSTD30", "ts_std(volume, 30) / (volume + 1e-12)"),
    ("VSTD60", "ts_std(volume, 60) / (volume + 1e-12)"),
    // 26. WVMA
    (
        "WVMA5",
        "ts_std(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 5) / (ts_mean(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 5) + 1e-12)",
    ),
    (
        "WVMA10",
        "ts_std(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 10) / (ts_mean(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 10) + 1e-12)",
    ),
    (
        "WVMA20",
        "ts_std(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 20) / (ts_mean(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 20) + 1e-12)",
    ),
    (
        "WVMA30",
        "ts_std(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 30) / (ts_mean(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 30) + 1e-12)",
    ),
    (
        "WVMA60",
        "ts_std(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 60) / (ts_mean(abs(close / (ts_delay(close, 1) + 1e-12) - 1.0) * volume, 60) + 1e-12)",
    ),
    // 27. VSUMP
    (
        "VSUMP5",
        "ts_sum(max(volume - ts_delay(volume, 1), 0.0), 5) / (ts_sum(abs(volume - ts_delay(volume, 1)), 5) + 1e-12)",
    ),
    (
        "VSUMP10",
        "ts_sum(max(volume - ts_delay(volume, 1), 0.0), 10) / (ts_sum(abs(volume - ts_delay(volume, 1)), 10) + 1e-12)",
    ),
    (
        "VSUMP20",
        "ts_sum(max(volume - ts_delay(volume, 1), 0.0), 20) / (ts_sum(abs(volume - ts_delay(volume, 1)), 20) + 1e-12)",
    ),
    (
        "VSUMP30",
        "ts_sum(max(volume - ts_delay(volume, 1), 0.0), 30) / (ts_sum(abs(volume - ts_delay(volume, 1)), 30) + 1e-12)",
    ),
    (
        "VSUMP60",
        "ts_sum(max(volume - ts_delay(volume, 1), 0.0), 60) / (ts_sum(abs(volume - ts_delay(volume, 1)), 60) + 1e-12)",
    ),
    // 28. VSUMN
    (
        "VSUMN5",
        "ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 5) / (ts_sum(abs(volume - ts_delay(volume, 1)), 5) + 1e-12)",
    ),
    (
        "VSUMN10",
        "ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 10) / (ts_sum(abs(volume - ts_delay(volume, 1)), 10) + 1e-12)",
    ),
    (
        "VSUMN20",
        "ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 20) / (ts_sum(abs(volume - ts_delay(volume, 1)), 20) + 1e-12)",
    ),
    (
        "VSUMN30",
        "ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 30) / (ts_sum(abs(volume - ts_delay(volume, 1)), 30) + 1e-12)",
    ),
    (
        "VSUMN60",
        "ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 60) / (ts_sum(abs(volume - ts_delay(volume, 1)), 60) + 1e-12)",
    ),
    // 29. VSUMD
    (
        "VSUMD5",
        "(ts_sum(max(volume - ts_delay(volume, 1), 0.0), 5) - ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 5)) / (ts_sum(abs(volume - ts_delay(volume, 1)), 5) + 1e-12)",
    ),
    (
        "VSUMD10",
        "(ts_sum(max(volume - ts_delay(volume, 1), 0.0), 10) - ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 10)) / (ts_sum(abs(volume - ts_delay(volume, 1)), 10) + 1e-12)",
    ),
    (
        "VSUMD20",
        "(ts_sum(max(volume - ts_delay(volume, 1), 0.0), 20) - ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 20)) / (ts_sum(abs(volume - ts_delay(volume, 1)), 20) + 1e-12)",
    ),
    (
        "VSUMD30",
        "(ts_sum(max(volume - ts_delay(volume, 1), 0.0), 30) - ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 30)) / (ts_sum(abs(volume - ts_delay(volume, 1)), 30) + 1e-12)",
    ),
    (
        "VSUMD60",
        "(ts_sum(max(volume - ts_delay(volume, 1), 0.0), 60) - ts_sum(max(ts_delay(volume, 1) - volume, 0.0), 60)) / (ts_sum(abs(volume - ts_delay(volume, 1)), 60) + 1e-12)",
    ),
];
