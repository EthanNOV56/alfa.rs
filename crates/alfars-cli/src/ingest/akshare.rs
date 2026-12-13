//! Pure-Rust AkShare write-side ingest facade, built-in liquid CN presets,
//! symbol-list loader, and end-to-end loopback tests (L4 `alfars-cli`).

pub mod client;
pub mod writer;

pub use client::{
    AkShareClient, DEFAULT_BASE_URL, DailyBar, chunk_date_range, normalize_ts_code,
    ts_code_to_tx_code, tx_volume_multiplier,
};
pub use writer::{
    AkShareLakeWriter, WriteSummary, render_akshare_config_toml, write_akshare_config_toml,
};

use std::collections::HashSet;
use std::path::Path;

use alfars_persistence::fs::read_regular_nofollow_bounded;
use anyhow::{Context, Result};

const MAX_SYMBOLS_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Built-in `small` preset: 30 liquid CSI 300 A-shares spanning major sectors
/// (consumer, financials, technology, new energy, healthcare, energy, industrials, telecom).
pub const PRESET_SMALL_STOCKS: [&str; 30] = [
    "600519.SH", // Kweichow Moutai
    "000858.SZ", // Wuliangye
    "600887.SH", // Yili
    "000333.SZ", // Midea Group
    "600690.SH", // Haier Smart Home
    "601318.SH", // Ping An Insurance
    "600036.SH", // China Merchants Bank
    "000001.SZ", // Ping An Bank
    "601398.SH", // ICBC
    "601166.SH", // Industrial Bank
    "600030.SH", // CITIC Securities
    "300059.SZ", // East Money
    "300750.SZ", // CATL
    "002594.SZ", // BYD
    "601012.SH", // LONGi Green Energy
    "600900.SH", // China Yangtze Power
    "601857.SH", // PetroChina
    "601088.SH", // China Shenhua
    "601899.SH", // Zijin Mining
    "600028.SH", // Sinopec
    "600276.SH", // Hengrui Pharma
    "300760.SZ", // Mindray Medical
    "603259.SH", // WuXi AppTec
    "002415.SZ", // Hikvision
    "688981.SH", // SMIC (STAR Market: exercises 1x shares volume multiplier)
    "000063.SZ", // ZTE
    "600941.SH", // China Mobile
    "601668.SH", // CSCEC
    "600031.SH", // Sany Heavy Industry
    "002352.SZ", // SF Holding
];

/// Built-in benchmark index paired with the `small` stock preset.
pub const PRESET_SMALL_INDICES: [&str; 1] = ["000300.SH"];

/// Built-in `etf` preset: 12 liquid CN broad-index, sector, bond, gold, and QDII ETFs.
pub const PRESET_ETF: [&str; 12] = [
    "510300.SH", // CSI 300 ETF
    "510500.SH", // CSI 500 ETF
    "159915.SZ", // ChiNext ETF
    "510050.SH", // SSE 50 ETF
    "518880.SH", // Gold ETF
    "511010.SH", // Treasury Bond ETF
    "513100.SH", // Nasdaq 100 ETF
    "513050.SH", // China Internet ETF
    "512100.SH", // CSI 1000 ETF
    "512880.SH", // Securities ETF
    "512010.SH", // Healthcare ETF
    "512690.SH", // Consumer Staples ETF
];

/// Load canonical `ts_code`s from a newline-delimited text file (`#` comments and blank
/// lines ignored; preserves first-seen order and deduplicates).
pub fn load_symbols_file(path: &Path) -> Result<Vec<String>> {
    let bytes = read_regular_nofollow_bounded(path, MAX_SYMBOLS_FILE_BYTES)
        .map_err(|err| anyhow::anyhow!("cannot read symbols file {}: {err}", path.display()))?;
    let text = String::from_utf8(bytes)
        .with_context(|| format!("symbols file {} is not valid UTF-8", path.display()))?;
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let stripped = raw_line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        let code = normalize_ts_code(stripped).with_context(|| {
            format!(
                "symbols file {} line {}: invalid symbol {stripped:?}",
                path.display(),
                idx + 1
            )
        })?;
        if seen.insert(code.clone()) {
            out.push(code);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::time::{Date, DateRange, ProdCtx, VisibilityCtx};
    use alfars_data::storage::sources::AkShareProduct;
    use alfars_data::storage::sources::tushare::hive::read_parquet;
    use alfars_data::{FieldName, Master, SyncMode, from_config};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use std::thread;

    fn spawn_mock_tencent_server(
        expected_requests: usize,
    ) -> (String, Arc<AtomicUsize>, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let counter = Arc::new(AtomicUsize::new(0));
        let counter_bg = Arc::clone(&counter);

        let handle = thread::spawn(move || {
            for _ in 0..expected_requests {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req_buf = [0_u8; 4096];
                let n = stream.read(&mut req_buf).unwrap();
                let req = String::from_utf8_lossy(&req_buf[..n]);
                counter_bg.fetch_add(1, Ordering::SeqCst);

                let first_line = req.lines().next().unwrap_or("");
                let target = first_line.split_whitespace().nth(1).unwrap_or("");
                let query = target.split_once("param=").map(|(_, q)| q).unwrap_or("");
                let parts: Vec<&str> = query.split(',').collect();
                let tx_code = parts.first().copied().unwrap_or("");
                let beg = parts.get(2).copied().unwrap_or("2023-01-01");
                let fin = parts.get(3).copied().unwrap_or("2025-12-31");
                let adj = parts.get(5).copied().unwrap_or("");

                // Mock multi-year kline with an ex-dividend event on 2024-06-14 for sh600519
                // and STAR Market shares-native volume for sh688981.
                let body = match (tx_code, adj) {
                    ("sh600519", "") => {
                        let all_rows = [
                            (
                                "2023-01-03",
                                "1500.0",
                                "1520.0",
                                "1530.0",
                                "1495.0",
                                "1000",
                                "1.20",
                                "15100.0",
                            ),
                            (
                                "2023-01-04",
                                "1520.0",
                                "1540.0",
                                "1550.0",
                                "1510.0",
                                "1200",
                                "1.50",
                                "18360.0",
                            ),
                            (
                                "2024-06-14",
                                "1400.0",
                                "1420.0",
                                "1430.0",
                                "1395.0",
                                "1500",
                                "1.80",
                                "21150.0",
                            ),
                        ];
                        build_mock_json(tx_code, "day", &all_rows, beg, fin)
                    }
                    ("sh600519", "hfq") => {
                        let all_rows = [
                            (
                                "2023-01-03",
                                "1500.0",
                                "1520.0",
                                "1530.0",
                                "1495.0",
                                "1000",
                                "1.20",
                                "15100.0",
                            ),
                            (
                                "2023-01-04",
                                "1520.0",
                                "1540.0",
                                "1550.0",
                                "1510.0",
                                "1200",
                                "1.50",
                                "18360.0",
                            ),
                            // Backward-adjusted close jumps strictly causally on 2024-06-14 (ratio = 1.1)
                            (
                                "2024-06-14",
                                "1540.0",
                                "1562.0",
                                "1573.0",
                                "1534.5",
                                "1500",
                                "1.80",
                                "21150.0",
                            ),
                        ];
                        build_mock_json(tx_code, "hfqday", &all_rows, beg, fin)
                    }
                    ("sh688981", "") => {
                        let all_rows = [
                            (
                                "2023-01-03",
                                "40.0",
                                "41.0",
                                "41.5",
                                "39.5",
                                "500000",
                                "2.00",
                                "2025.0",
                            ),
                            (
                                "2023-01-04",
                                "41.0",
                                "42.0",
                                "42.5",
                                "40.5",
                                "600000",
                                "2.40",
                                "2490.0",
                            ),
                            (
                                "2024-06-14",
                                "45.0",
                                "46.0",
                                "46.5",
                                "44.5",
                                "550000",
                                "2.20",
                                "2502.5",
                            ),
                        ];
                        build_mock_json(tx_code, "day", &all_rows, beg, fin)
                    }
                    ("sh688981", "hfq") => {
                        // No splits -> Tencent returns "day" key even for adj=hfq!
                        let all_rows = [
                            (
                                "2023-01-03",
                                "40.0",
                                "41.0",
                                "41.5",
                                "39.5",
                                "500000",
                                "2.00",
                                "2025.0",
                            ),
                            (
                                "2023-01-04",
                                "41.0",
                                "42.0",
                                "42.5",
                                "40.5",
                                "600000",
                                "2.40",
                                "2490.0",
                            ),
                            (
                                "2024-06-14",
                                "45.0",
                                "46.0",
                                "46.5",
                                "44.5",
                                "550000",
                                "2.20",
                                "2502.5",
                            ),
                        ];
                        build_mock_json(tx_code, "day", &all_rows, beg, fin)
                    }
                    ("sh000300", "") => {
                        let all_rows = [
                            (
                                "2023-01-03",
                                "3880.0",
                                "3900.0",
                                "3910.0",
                                "3870.0",
                                "1000000",
                                "",
                                "25000000.0",
                            ),
                            (
                                "2023-01-04",
                                "3900.0",
                                "3920.0",
                                "3930.0",
                                "3890.0",
                                "1100000",
                                "",
                                "27000000.0",
                            ),
                            (
                                "2024-06-14",
                                "3540.0",
                                "3550.0",
                                "3560.0",
                                "3530.0",
                                "900000",
                                "",
                                "21000000.0",
                            ),
                        ];
                        build_mock_json(tx_code, "day", &all_rows, beg, fin)
                    }
                    _ => r#"{"code":0,"msg":"","data":{}}"#.to_string(),
                };

                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(resp.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });

        (format!("http://{addr}"), counter, handle)
    }

    fn build_mock_json(
        tx_code: &str,
        key: &str,
        rows: &[(&str, &str, &str, &str, &str, &str, &str, &str)],
        beg: &str,
        fin: &str,
    ) -> String {
        let filtered: Vec<serde_json::Value> = rows
            .iter()
            .filter(|r| r.0 >= beg && r.0 <= fin)
            .map(|r| serde_json::json!([r.0, r.1, r.2, r.3, r.4, r.5, {}, r.6, r.7]))
            .collect();
        serde_json::json!({
            "code": 0,
            "msg": "",
            "data": {
                tx_code: {
                    key: filtered
                }
            }
        })
        .to_string()
    }

    #[test]
    fn akshare_end_to_end_chunking_causality_incremental_merge_and_l1_readback() {
        // 20230101..20240630 spans 547 days -> 2 chunks per series.
        // Fetch 1: 600519.SH (raw + hfq = 4 reqs)
        // Fetch 2: 688981.SH (raw + hfq = 4 reqs)
        // Fetch 3: 000300.SH index (raw only = 2 reqs)
        // Total = 10 HTTP requests.
        let (base_url, req_count, server) = spawn_mock_tencent_server(10);
        let client = AkShareClient::new(0, 2).unwrap().with_base_url(base_url);

        let chunks = chunk_date_range("20230101", "20240630").unwrap();
        assert_eq!(chunks.len(), 2, "547-day range must split into 2 chunks");

        let bars_moutai = client
            .fetch_daily_bars("600519.SH", AkShareProduct::Stock, "20230101", "20240630")
            .unwrap();
        assert_eq!(bars_moutai.len(), 3);
        // Volume hands * 100, amount 10k-CNY * 10_000, turnover % * 0.01
        assert!((bars_moutai[0].volume - 100_000.0).abs() < 1e-9);
        assert!((bars_moutai[0].amount - 151_000_000.0).abs() < 1e-6);
        assert!((bars_moutai[0].turnover_rate - 0.012).abs() < 1e-9);
        assert!((bars_moutai[0].prev_close - 1500.0).abs() < 1e-9);
        assert!((bars_moutai[1].prev_close - 1520.0).abs() < 1e-9);
        // Causal adj_factor: 1.0 before ex-date, 1.1 on ex-date
        assert!((bars_moutai[0].adj_factor - 1.0).abs() < 1e-12);
        assert!((bars_moutai[1].adj_factor - 1.0).abs() < 1e-12);
        assert!((bars_moutai[2].adj_factor - 1.1).abs() < 1e-12);

        let bars_smic = client
            .fetch_daily_bars("688981.SH", AkShareProduct::Stock, "20230101", "20240630")
            .unwrap();
        assert_eq!(bars_smic.len(), 3);
        // STAR Market (sh688) volume multiplier is 1.0 (shares directly, NOT 100x)
        assert!((bars_smic[0].volume - 500_000.0).abs() < 1e-9);
        assert!((bars_smic[0].amount - 20_250_000.0).abs() < 1e-6);
        assert!((bars_smic[0].adj_factor - 1.0).abs() < 1e-12);

        let bars_hs300 = client
            .fetch_daily_bars("000300.SH", AkShareProduct::Index, "20230101", "20240630")
            .unwrap();
        assert_eq!(bars_hs300.len(), 3);
        assert!((bars_hs300[0].adj_factor - 1.0).abs() < 1e-12);
        assert!(bars_hs300[0].turnover_rate.is_nan());

        server.join().unwrap();
        assert_eq!(req_count.load(Ordering::SeqCst), 10);

        // Incremental lake write: first Moutai, then merge SMIC into the same partitions!
        let lake_dir = tempfile::tempdir().unwrap();
        let writer = AkShareLakeWriter::new(lake_dir.path());
        let sum1 = writer
            .write_daily_bars(AkShareProduct::Stock, &bars_moutai)
            .unwrap();
        assert_eq!(sum1.partitions_updated, 3);
        assert_eq!(sum1.symbols_updated, 1);

        let sum2 = writer
            .write_daily_bars(AkShareProduct::Stock, &bars_smic)
            .unwrap();
        assert_eq!(sum2.partitions_updated, 3);
        assert_eq!(sum2.min_date.as_deref(), Some("20230103"));
        assert_eq!(sum2.max_date.as_deref(), Some("20240614"));

        // Verify partition contains BOTH symbols after incremental merge
        let merged_part = read_parquet(
            &lake_dir
                .path()
                .join("hive/stock_daily/trade_date=20230103/20230103.parquet"),
        )
        .unwrap();
        assert_eq!(merged_part.num_rows(), 2);

        // Write index table too
        writer
            .write_daily_bars(AkShareProduct::Index, &bars_hs300)
            .unwrap();

        // Check _akshare_state.json committed cleanly with no pending_run
        let state_text = std::fs::read_to_string(writer.state_path()).unwrap();
        let state_json: serde_json::Value = serde_json::from_str(&state_text).unwrap();
        assert_eq!(state_json["version"], 1);
        assert!(
            state_json["tables"]["stock_daily"]
                .get("pending_run")
                .is_none()
        );
        assert_eq!(
            state_json["tables"]["stock_daily"]["symbols"]["600519.SH"],
            "20240614"
        );
        assert_eq!(
            state_json["tables"]["stock_daily"]["symbols"]["688981.SH"],
            "20240614"
        );

        // End-to-end pure-Rust read-back via L1 `alfars_data::from_config`!
        let cfg_path = lake_dir.path().join("akshare.toml");
        write_akshare_config_toml(
            &cfg_path,
            lake_dir.path(),
            AkShareProduct::Stock,
            &["600519.SH".to_string(), "688981.SH".to_string()],
        )
        .unwrap();

        let mut env = from_config(&cfg_path).unwrap();
        let source_id = env
            .sources
            .iter()
            .find(|(name, _)| name == "akshare_stock")
            .map(|(_, id)| *id)
            .unwrap();
        let dataset = env.registry.resolve("stock_1d").unwrap();
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let window = DateRange::new(
            Date::from_civil(2023, 1, 3).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap();
        env.feed
            .sync(
                &pool,
                &source_id,
                &dataset,
                SyncMode::FullBaseline,
                Some(window),
            )
            .unwrap();

        let fields = ["close", "volume", "amount", "vwap", "adj_factor"].map(FieldName::new);
        let moutai_id = alfars_data::storage::sources::stable_instrument_id("600519.SH");
        let slice = pool
            .slice(
                &VisibilityCtx::Prod(ProdCtx),
                &dataset,
                moutai_id,
                window,
                &fields,
            )
            .unwrap();
        assert_eq!(slice.rows.len(), 3);
        let vwap = slice
            .columns
            .iter()
            .find(|(f, _)| f.as_str() == "vwap")
            .map(|(_, v)| v.as_slice())
            .unwrap();
        assert!((vwap[0] - 1510.0).abs() < 1e-9);
        assert!((vwap[1] - 1530.0).abs() < 1e-9);
        assert!((vwap[2] - 1410.0).abs() < 1e-9);

        let smic_id = alfars_data::storage::sources::stable_instrument_id("688981.SH");
        let smic_slice = pool
            .slice(
                &VisibilityCtx::Prod(ProdCtx),
                &dataset,
                smic_id,
                window,
                &fields,
            )
            .unwrap();
        let smic_vwap = smic_slice
            .columns
            .iter()
            .find(|(f, _)| f.as_str() == "vwap")
            .map(|(_, v)| v.as_slice())
            .unwrap();
        assert!((smic_vwap[0] - 40.5).abs() < 1e-9);
    }

    #[test]
    fn akshare_symbol_normalization_and_file_loader() {
        assert_eq!(ts_code_to_tx_code("600519.SH").unwrap(), "sh600519");
        assert_eq!(ts_code_to_tx_code("000001.sz").unwrap(), "sz000001");
        assert_eq!(ts_code_to_tx_code("830799.BJ").unwrap(), "bj830799");
        assert_eq!(tx_volume_multiplier("sh688981"), 1.0);
        assert_eq!(tx_volume_multiplier("sh600519"), 100.0);
        assert!(ts_code_to_tx_code("INVALID").is_err());

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("symbols.txt");
        std::fs::write(
            &file,
            "# CSI300 sample\n600519.SH\n\n000001.sz # comment\n600519.SH\n",
        )
        .unwrap();
        let syms = load_symbols_file(&file).unwrap();
        assert_eq!(syms, vec!["600519.SH", "000001.SZ"]);
    }

    #[test]
    fn akshare_client_rejects_oversized_response_body() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let bg = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 1024];
            let _ = stream.read(&mut buf);
            let big = "x".repeat(2048);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                big.len(),
                big
            );
            let _ = stream.write_all(resp.as_bytes());
        });

        let client = AkShareClient::new(0, 1)
            .unwrap()
            .with_base_url(format!("http://{addr}"))
            .with_max_response_bytes(128);
        let err = client
            .fetch_daily_bars("600519.SH", AkShareProduct::Stock, "20240101", "20240110")
            .unwrap_err();
        assert!(err.to_string().contains("exceeded"));
        bg.join().unwrap();
    }

    #[test]
    fn akshare_parallel_writer_multi_partition_incremental_merge_is_deterministic_and_clean() {
        let lake_dir = tempfile::tempdir().unwrap();
        let writer = AkShareLakeWriter::new(lake_dir.path());
        let dates: Vec<String> = (1..=64)
            .map(|idx| format!("2024{:02}{:02}", 1 + ((idx - 1) / 28), 1 + ((idx - 1) % 28)))
            .collect();

        let make_bars = |syms: &[&str], px_offset: f64| -> Vec<DailyBar> {
            let mut bars = Vec::with_capacity(dates.len() * syms.len());
            for (d_idx, date) in dates.iter().enumerate() {
                for (s_idx, &sym) in syms.iter().enumerate() {
                    let close = 10.0 + px_offset + (d_idx as f64) * 0.1 + (s_idx as f64);
                    bars.push(DailyBar {
                        ts_code: sym.to_string(),
                        trade_date: date.clone(),
                        open: close - 0.05,
                        high: close + 0.10,
                        low: close - 0.10,
                        close,
                        prev_close: close - 0.02,
                        volume: 100_000.0 + (s_idx as f64) * 1_000.0,
                        amount: close * 100_000.0,
                        adj_factor: 1.0,
                        turnover_rate: 0.01,
                    });
                }
            }
            bars
        };

        let wave1 = make_bars(&["600519.SH", "000858.SZ", "601318.SH"], 0.0);
        let sum1 = writer
            .write_daily_bars(AkShareProduct::Stock, &wave1)
            .unwrap();
        assert_eq!(sum1.partitions_updated, 64);
        assert_eq!(sum1.symbols_updated, 3);
        assert_eq!(sum1.rows_written, 64 * 3);

        // Second incremental merge adds 2 new symbols and updates 1 existing symbol across all 64 dates.
        let wave2 = make_bars(&["601318.SH", "300750.SZ", "688981.SH"], 0.5);
        let sum2 = writer
            .write_daily_bars(AkShareProduct::Stock, &wave2)
            .unwrap();
        assert_eq!(sum2.partitions_updated, 64);
        assert_eq!(sum2.symbols_updated, 3);

        // Verify every single partition has exactly 5 deduplicated symbols and zero leftover .tmp files.
        let table_dir = lake_dir.path().join("hive/stock_daily");
        for date in &dates {
            let part_dir = table_dir.join(format!("trade_date={date}"));
            let entries: Vec<String> = std::fs::read_dir(&part_dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            assert_eq!(
                entries,
                vec![format!("{date}.parquet")],
                "unexpected temp/foreign file in {part_dir:?}"
            );
            let batch = read_parquet(&part_dir.join(format!("{date}.parquet"))).unwrap();
            assert_eq!(batch.num_rows(), 5);
        }

        let cal = read_parquet(&lake_dir.path().join("hive/trade_cal/trade_cal.parquet")).unwrap();
        assert_eq!(cal.num_rows(), 64);

        let state_text = std::fs::read_to_string(writer.state_path()).unwrap();
        let state_json: serde_json::Value = serde_json::from_str(&state_text).unwrap();
        assert!(
            state_json["tables"]["stock_daily"]
                .get("pending_run")
                .is_none()
        );
        assert_eq!(
            state_json["tables"]["stock_daily"]["symbols"]
                .as_object()
                .unwrap()
                .len(),
            5
        );
    }
}
