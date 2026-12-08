use super::*;
use alfars_core::time::Date;
use alfars_data::legacy::execution::lob_experiment::{ReadLimits, inventory_archive, read_case};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

// All five core tests share authentic decoded cases, not generated fixtures.
pub(super) fn real_case(year: i32, month: u8, day: u8, symbol: &str) -> Arc<CorpusCase> {
    static CASES: OnceLock<Mutex<BTreeMap<String, Arc<CorpusCase>>>> = OnceLock::new();
    let key = format!("{year:04}{month:02}{day:02}/{symbol}");
    let mut cases = CASES
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap();
    if let Some(case) = cases.get(&key) {
        return Arc::clone(case);
    }
    let root = PathBuf::from(
        std::env::var_os("ALFARS_LOB_DATA_ROOT")
            .expect("set ALFARS_LOB_DATA_ROOT to the authentic stock_l2 corpus"),
    );
    let date = Date::from_civil(year, month, day).unwrap();
    let limits = ReadLimits::default();
    let inventory = inventory_archive(&root, date, limits).unwrap();
    let case = Arc::new(
        read_case(
            &inventory,
            CaseSelection {
                date,
                symbol: symbol.into(),
            },
            limits,
        )
        .unwrap(),
    );
    cases.insert(key, Arc::clone(&case));
    case
}

#[test]
#[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
fn lob_core_real_admission_and_provenance() {
    let case = real_case(2017, 1, 6, "000001.SZ");
    let limits = EngineLimits::default();
    let replay = OrderBookReplay::try_new(&case, limits).unwrap();
    let matcher = SnapshotMatchEngine::try_new(&case, limits).unwrap();
    let baseline_path = std::env::var("ALFARS_LOB_RECONSTRUCTION_JSON")
        .expect("set ALFARS_LOB_RECONSTRUCTION_JSON to run real admission parity");
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(baseline_path).unwrap()).unwrap();
    let expected = &expected["cases"][0];
    assert_eq!(
        serde_json::to_value(&replay.provenance().members).unwrap(),
        expected["members"]
    );
    assert_eq!(
        serde_json::to_value(matcher.provenance()).unwrap(),
        serde_json::to_value(replay.provenance()).unwrap()
    );
    assert_eq!(replay.provenance().selection, case.selection);
    let manifest = replay.assumptions();
    assert_eq!(manifest.profile_id, PROFILE_ID);
    assert!(
        !manifest.source_sequence_available
            && !manifest.receipt_time_available
            && !manifest.provider_confirmed
    );
    assert!(
        manifest
            .rules
            .iter()
            .any(|rule| rule.name == "sse_status_codes"
                && rule.basis == AssumptionBasis::Provisional)
    );
    assert_eq!(
        serde_json::to_value(manifest).unwrap(),
        serde_json::to_value(matcher.assumptions()).unwrap()
    );
    assert_eq!(
        replay.try_view().unwrap().quality.status,
        ReconstructionStatus::Unverified
    );

    // The cap includes genuine queue rows, even though they supply no liquidity.
    let without_queue = case.quotes.len() + case.orders.as_ref().unwrap().len() + case.trades.len();
    assert!(!case.queues.as_ref().unwrap().is_empty());
    let constrained = EngineLimits {
        max_source_rows: without_queue,
        ..limits
    };
    assert!(OrderBookReplay::try_new(&case, constrained).is_err());
    assert!(SnapshotMatchEngine::try_new(&case, constrained).is_err());
    for invalid in [
        EngineLimits {
            max_source_rows: 0,
            ..limits
        },
        EngineLimits {
            command_budget: 0,
            ..limits
        },
        EngineLimits {
            examples_per_category: 0,
            ..limits
        },
        EngineLimits {
            max_fills: 0,
            ..limits
        },
    ] {
        assert!(OrderBookReplay::try_new(&case, invalid).is_err());
        assert!(SnapshotMatchEngine::try_new(&case, invalid).is_err());
    }

    // Genuine prefixes and row reordering cannot masquerade as a full product.
    let mut prefix = (*case).clone();
    prefix.quotes.pop();
    assert!(OrderBookReplay::try_new(&prefix, limits).is_err());
    assert!(SnapshotMatchEngine::try_new(&prefix, limits).is_err());
    let mut reordered = (*case).clone();
    reordered.quotes.swap(0, 1);
    assert!(OrderBookReplay::try_new(&reordered, limits).is_err());
    let mut evidence_missing = (*case).clone();
    evidence_missing.members.pop();
    assert!(SnapshotMatchEngine::try_new(&evidence_missing, limits).is_err());

    // Bind real metadata from another date to the unchanged source: reject the
    // incoherent selection before any timestamp comparison can use it.
    let other = real_case(2025, 12, 31, "000001.SZ");
    let mut wrong_date = (*case).clone();
    wrong_date.selection = other.selection.clone();
    assert!(OrderBookReplay::try_new(&wrong_date, limits).is_err());
    assert_eq!(replay.try_view().unwrap().quality.processed_order_rows, 0);
    assert_eq!(matcher.try_view().unwrap().fill_count, 0);

    // Original queue delivery can regress without changing replay chronology.
    // Keep its actual row order and provenance instead of sorting the source.
    let sh = real_case(2017, 1, 6, "600000.SH");
    let queue = sh.queues.as_ref().unwrap();
    let regressions: Vec<_> = queue
        .windows(2)
        .filter(|rows| rows[1].meta.at < rows[0].meta.at)
        .collect();
    assert_eq!(regressions.len(), 1089);
    let first = regressions[0];
    assert_eq!((first[0].meta.row, first[1].meta.row), (8, 9));
    assert_eq!(
        (first[0].meta.time_ms, first[1].meta.time_ms),
        (34_208_000, 34_205_000)
    );
    let sh_replay = OrderBookReplay::try_new(&sh, limits).unwrap();
    let sh_matcher = SnapshotMatchEngine::try_new(&sh, limits).unwrap();
    assert_eq!(
        sh_replay.try_view().unwrap().quality.status,
        ReconstructionStatus::Unavailable
    );
    assert_eq!(sh_matcher.try_view().unwrap().fill_count, 0);
}
