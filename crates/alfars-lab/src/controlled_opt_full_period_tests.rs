//! Genuine native-score replay across the fitted/OOS boundary, CR-170.
use super::*;

thread_local! {
    // Test-only fault/partition configuration on the genuine consumer thread.
    pub(super) static OPT_PROBE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static EXECUTION_DEMAND_PROBE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static EXECUTION_DEMAND_REOPENED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // Genuine test-harness destinations are established before the consumer.
    // The admitted evidence capture borrows them without getenv/join copies.
    static EXECUTION_CAPTURE_PATHS: std::cell::RefCell<Option<[std::path::PathBuf; 3]>> = const { std::cell::RefCell::new(None) };
}

#[test]
#[ignore = "requires genuine catalog, Data lake and bounded controlled consumer export"]
fn execution_demand_consumer_real() {
    EXECUTION_DEMAND_PROBE.set(true);
    EXECUTION_DEMAND_REOPENED.set(0);
    OPT_PROBE.set(1); // Genuine two-decision chunks exercise chronological carry.
    // This executes both real Opt entry points, commits actual chronological
    // chunks and reopens their attachments; it is not a pair of factory calls.
    replay_real(true);
    assert_eq!(EXECUTION_DEMAND_REOPENED.get(), 3);
    OPT_PROBE.set(0);
    EXECUTION_DEMAND_PROBE.set(false);
}

pub(super) fn check_execution_demand_session(
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    allocation: &ExecutionPriceAllocation,
    axis: &[u64],
    exchange: &alfars_data::legacy::research::ShareExchangeSnapshot,
    cost: alfars_executor::MatrixCostDecl,
    additional_bytes: usize,
) -> Option<usize> {
    if !EXECUTION_DEMAND_PROBE.get() {
        return None;
    }
    assert_eq!(
        prices.retained_allocation_bytes().unwrap(),
        allocation.product_bytes
    );
    assert!(allocation.factory_grant >= allocation.product_bytes);
    assert!(allocation.lease_bytes > 0);
    assert_eq!(
        allocation.with_inputs_and_product,
        allocation
            .caller_before_factory
            .checked_add(allocation.product_bytes)
            .unwrap()
    );
    assert_eq!(
        allocation.with_lease_and_product,
        allocation
            .with_inputs_and_product
            .checked_sub(allocation.input_bytes)
            .unwrap()
            .checked_add(allocation.lease_bytes)
            .unwrap()
    );
    assert_eq!(
        allocation.after_lease_drop,
        allocation
            .with_lease_and_product
            .checked_sub(allocation.lease_bytes)
            .unwrap()
    );
    assert_eq!(
        &prices.parent_version().dates[prices.output_start()..],
        prices.dates()
    );
    assert_eq!(prices.close().len(), prices.dates().len() * axis.len());
    assert_eq!(prices.execution_price().len(), prices.share_scales().len());
    // Invoke the direct N3 entry with the *same genuine product*, then release
    // its session before production constructs its own session from that owner.
    let direct =
        opt_allocation_real::execution_session(prices, axis, exchange, cost, additional_bytes)
            .unwrap();
    assert_eq!(direct.last_completed_row(), None);
    let bytes = direct.retained_allocation_bytes();
    drop(direct);
    Some(bytes)
}

fn same_execution_prices(
    actual: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    expected: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
) {
    assert_eq!(actual.fingerprint(), expected.fingerprint());
    assert_eq!(actual.parent_version(), expected.parent_version());
    assert_eq!(actual.output_start(), expected.output_start());
    assert_eq!(actual.dates(), expected.dates());
    assert_eq!(actual.instruments(), expected.instruments());
    assert_eq!(actual.symbols(), expected.symbols());
    assert_eq!(
        actual.suspension_fingerprint(),
        expected.suspension_fingerprint()
    );
    for (a, b) in [
        (actual.close(), expected.close()),
        (actual.execution_price(), expected.execution_price()),
        (actual.share_scales(), expected.share_scales()),
    ] {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    for row in 0..actual.dates().len() {
        for asset in 0..actual.instruments().len() {
            assert_eq!(
                actual.scale(row, asset).map(f64::to_bits),
                expected.scale(row, asset).map(f64::to_bits)
            );
        }
    }
}

pub(super) fn check_execution_demand_checkpoint(
    store: &alfars_persistence::FactorWarehouseStore,
    checkpoint: &alfars_persistence::factor_warehouse::WarehouseCheckpoint,
    reference: &serde_json::Value,
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    additional_bytes: usize,
    method: &str,
) {
    if !EXECUTION_DEMAND_PROBE.get() {
        return;
    }
    use controlled_opt::full_period::reopen_execution_prices;
    // The original production lease and checkpoint remain caller-held. Lookup
    // returns a distinct whole owner and its actual capacity must be subtracted
    // before either the artifact read or Data reconstruction receives a grant.
    assert!(matches!(
        store.execution_checkpoint_lease(&checkpoint.key, 0),
        Err(alfars_persistence::PersistenceError::LimitExceeded(_))
    ));
    assert!(matches!(
        store.execution_checkpoint_lease(&checkpoint.key, additional_bytes),
        Err(alfars_persistence::PersistenceError::WriterBusy)
    ));
    let looked_up = store
        .execution_checkpoint(&checkpoint.key, additional_bytes)
        .unwrap()
        .unwrap();
    assert_eq!(&looked_up, checkpoint);
    let lookup_bytes = looked_up.retained_allocation_bytes().unwrap();
    let additional_bytes = additional_bytes.checked_sub(lookup_bytes).unwrap();
    // B and the production session/chunk/report owners are excluded from this
    // additional grant. Reopen separately admits E and reconstructed B/scratch.
    let reopened = reopen_execution_prices(store, &looked_up, reference, additional_bytes).unwrap();
    same_execution_prices(&reopened, prices);
    drop(reopened);
    // Change only the small reference's membership claim to the real state id.
    // Its seven-entry clone fits the measured capacities of the source object;
    // the larger replacement id is pre-admitted separately before conversion.
    let reference_copy =
        controlled_opt::full_period::execution_reference_retained(reference).unwrap();
    let state_id = checkpoint.state.id.as_str();
    let copy_grant = additional_bytes
        .checked_sub(reference_copy)
        .unwrap()
        .checked_sub(state_id.len())
        .unwrap();
    let mut missing = reference.clone();
    missing["artifact_id"] = serde_json::Value::String(state_id.to_owned());
    let actual_copy = controlled_opt::full_period::execution_reference_retained(&missing).unwrap();
    assert!(actual_copy <= reference_copy + state_id.len());
    assert!(reopen_execution_prices(store, checkpoint, &missing, copy_grant).is_err());
    drop(missing);
    // Preserve the genuine capture's independent readback and frame-negative
    // anchors. The current looked-up checkpoint remains charged throughout.
    check_execution_capture_bytes(
        store,
        checkpoint,
        reference,
        prices,
        method,
        additional_bytes,
    );
    drop(looked_up);
    println!(
        "EXECUTION_DEMAND_REOPEN method={method} lookup_owner_bytes={lookup_bytes} remaining_grant={additional_bytes} same_genuine_owner=true competing_lease=WriterBusy"
    );
    EXECUTION_DEMAND_REOPENED.set(EXECUTION_DEMAND_REOPENED.get() + 1);
}

fn check_execution_capture_bytes(
    store: &alfars_persistence::FactorWarehouseStore,
    checkpoint: &alfars_persistence::factor_warehouse::WarehouseCheckpoint,
    reference: &serde_json::Value,
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    method: &str,
    additional_bytes: usize,
) {
    use alfars_data::legacy::research::factor_inputs::DataExecutionPrices;
    use sha2::{Digest, Sha256};
    use std::io::Read;
    use std::mem::size_of;
    let index = match method {
        "lightgbm" => 0,
        "equal_zscore" => 1,
        "positive_pearson_ic" => 2,
        _ => panic!("unknown genuine execution capture method"),
    };
    let id = reference["artifact_id"].as_str().unwrap();
    let manifest = checkpoint
        .artifacts
        .iter()
        .find(|value| value.id.as_str() == id)
        .unwrap();
    let bytes = EXECUTION_CAPTURE_PATHS.with_borrow(|paths| {
        let path = &paths.as_ref().expect("genuine capture destinations")[index];
        let native = path
            .as_os_str()
            .as_encoded_bytes()
            .len()
            .checked_mul(6)
            .unwrap()
            .checked_add(1038)
            .unwrap();
        // Native path conversion ends when open returns. The file and metadata
        // struct stay reserved until their actual last use/drop, then E alone.
        let file_owner = size_of::<std::fs::File>()
            .checked_add(size_of::<std::fs::Metadata>())
            .unwrap()
            .checked_add(1)
            .unwrap(); // EOF stack probe
        additional_bytes
            .checked_sub(native.checked_add(file_owner).unwrap())
            .unwrap();
        let mut file = std::fs::File::open(path).unwrap();
        let length = usize::try_from(file.metadata().unwrap().len()).unwrap();
        assert_eq!(
            u64::try_from(length).unwrap(),
            manifest.total_uncompressed_bytes
        );
        assert!(length <= usize::try_from(store.config().max_artifact_bytes).unwrap());
        let available = additional_bytes
            .checked_sub(file_owner)
            .unwrap()
            .checked_sub(size_of::<Vec<u8>>())
            .unwrap();
        available.checked_sub(length).unwrap();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(length).unwrap();
        available.checked_sub(bytes.capacity()).unwrap();
        bytes.resize(length, 0);
        file.read_exact(&mut bytes).unwrap();
        let mut tail = [0_u8; 1];
        assert_eq!(file.read(&mut tail).unwrap(), 0);
        drop(file);
        bytes
    });
    let remaining = additional_bytes
        .checked_sub(size_of::<Vec<u8>>())
        .unwrap()
        .checked_sub(bytes.capacity())
        .unwrap();
    // Exact captured-byte identity is checked against the committed manifest,
    // without encoding or copying another positive wire. The digest is stack
    // scratch and disappears before Data reconstruction receives its grant.
    {
        let hash_scratch = size_of::<Sha256>().checked_add(32 + 64).unwrap();
        remaining.checked_sub(hash_scratch).unwrap();
        let digest = Sha256::digest(&bytes);
        let mut text = [0_u8; 64];
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for (index, byte) in digest.iter().enumerate() {
            text[2 * index] = HEX[usize::from(byte >> 4)];
            text[2 * index + 1] = HEX[usize::from(byte & 15)];
        }
        assert_eq!(text.as_slice(), manifest.complete_payload_sha256.as_bytes());
    }
    let reopened = DataExecutionPrices::reopen_evidence(&bytes, remaining).unwrap();
    same_execution_prices(&reopened, prices);
    drop(reopened);
    write_execution_capture_sidecar(store, checkpoint, manifest, prices, method, remaining);
    // Each altered frame is a serial negative copy of real captured bytes.
    // Both E capacities and inline Vec owners remain excluded from decoding.
    let copy_request = bytes.len().checked_add(1).unwrap();
    let copy_grant = remaining.checked_sub(size_of::<Vec<u8>>()).unwrap();
    for kind in 0..4 {
        copy_grant.checked_sub(copy_request).unwrap();
        let mut bad = Vec::new();
        bad.try_reserve_exact(copy_request).unwrap();
        let reject_grant = copy_grant.checked_sub(bad.capacity()).unwrap();
        bad.extend_from_slice(&bytes);
        match kind {
            0 => {
                bad.pop();
            }
            1 => {
                bad[0] ^= 1;
            }
            2 => {
                bad.push(0);
            }
            3 => {
                let last = bad.len() - 1;
                bad[last] ^= 1;
            }
            _ => unreachable!(),
        }
        assert!(DataExecutionPrices::reopen_evidence(&bad, reject_grant).is_err());
        drop(bad);
    }
    drop(bytes);
}

// Raw capture observations remain distinct from the later independently released
// two-role I53 receipt. Borrow the actual persisted writer context; do not invent
// an upstream context for a Data/N3 attachment that never entered Persistence.
fn write_execution_capture_sidecar(
    store: &alfars_persistence::FactorWarehouseStore,
    checkpoint: &alfars_persistence::factor_warehouse::WarehouseCheckpoint,
    manifest: &alfars_persistence::factor_warehouse::WarehouseArtifactManifest,
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    method: &str,
    additional_bytes: usize,
) {
    use std::io::{self, Write};
    use std::mem::size_of;
    use std::path::PathBuf;
    // Strings are borrowed and streamed bytewise. Escaping uses exactly six
    // bytes; integers use a separate twenty-byte decimal buffer. No JSON Value,
    // serializer output Vec, copied context or copied E is constructed.
    fn string(file: &mut std::fs::File, value: &str) -> io::Result<()> {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        file.write_all(b"\"")?;
        for byte in value.bytes() {
            match byte {
                b'"' => file.write_all(b"\\\"")?,
                b'\\' => file.write_all(b"\\\\")?,
                0..=31 => {
                    let escaped = [
                        b'\\',
                        b'u',
                        b'0',
                        b'0',
                        HEX[usize::from(byte >> 4)],
                        HEX[usize::from(byte & 15)],
                    ];
                    file.write_all(&escaped)?;
                }
                _ => file.write_all(std::slice::from_ref(&byte))?,
            }
        }
        file.write_all(b"\"")
    }
    fn number(file: &mut std::fs::File, mut value: u64) -> io::Result<()> {
        let mut digits = [0u8; 20];
        let mut start = digits.len();
        loop {
            start -= 1;
            digits[start] = b'0' + (value % 10) as u8;
            value /= 10;
            if value == 0 {
                break;
            }
        }
        file.write_all(&digits[start..])
    }
    let index = match method {
        "lightgbm" => 0,
        "equal_zscore" => 1,
        "positive_pearson_ic" => 2,
        _ => panic!("unknown genuine execution capture method"),
    };
    EXECUTION_CAPTURE_PATHS.with_borrow(|paths| {
        let captured = &paths.as_ref().expect("genuine capture destinations")[index];
        const SUFFIX: &str = ".capture.json";
        let requested = captured.as_os_str().as_encoded_bytes().len().checked_add(SUFFIX.len()).unwrap();
        let native = requested.checked_mul(6).unwrap().checked_add(1038).unwrap();
        let serializer = (6usize + 20).checked_add(size_of::<std::str::Bytes<'_>>()).unwrap()
            .checked_add(size_of::<u64>()).unwrap().checked_add(size_of::<usize>()).unwrap()
            .checked_add(size_of::<u8>()).unwrap();
        let fixed = size_of::<PathBuf>().checked_add(size_of::<std::fs::File>()).unwrap()
            .checked_add(native).unwrap().checked_add(serializer).unwrap();
        assert!(fixed.checked_add(requested).unwrap() <= additional_bytes);
        let mut path = PathBuf::new();
        path.try_reserve_exact(requested).unwrap();
        let owned = fixed.checked_add(path.capacity()).unwrap();
        let reader_grant = additional_bytes.checked_sub(owned).unwrap();
        path.push(captured);
        path.as_mut_os_string().push(SUFFIX);
        let reader = store.open_execution_checkpoint_artifact(checkpoint, &manifest.id, reader_grant).unwrap();
        assert!(reader.retained_allocation_bytes().unwrap() <= reader_grant);
        let context = reader.first_writer_context();
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"{\"schema\":\"execution-capture-observation.v1\",\"capture_origin\":\"lab_checkpoint\",\"artifact_id\":").unwrap();
        string(&mut file, manifest.id.as_str()).unwrap();
        file.write_all(b",\"source_fingerprint\":").unwrap();
        string(&mut file, &manifest.source_fingerprint).unwrap();
        file.write_all(b",\"bytes\":").unwrap();
        number(&mut file, manifest.total_uncompressed_bytes).unwrap();
        file.write_all(b",\"sha256\":").unwrap();
        string(&mut file, &manifest.complete_payload_sha256).unwrap();
        file.write_all(b",\"parent_dates\":").unwrap();
        number(&mut file, u64::try_from(prices.parent_version().dates.len()).unwrap()).unwrap();
        file.write_all(b",\"output_start\":").unwrap();
        number(&mut file, u64::try_from(prices.output_start()).unwrap()).unwrap();
        file.write_all(b",\"output_dates\":").unwrap();
        number(&mut file, u64::try_from(prices.dates().len()).unwrap()).unwrap();
        file.write_all(b",\"assets\":").unwrap();
        number(&mut file, u64::try_from(prices.instruments().len()).unwrap()).unwrap();
        file.write_all(b",\"suspension_fingerprint\":").unwrap();
        string(&mut file, prices.suspension_fingerprint()).unwrap();
        file.write_all(b",\"upstream_first_writer\":{\"attempted_at_micros\":").unwrap();
        number(&mut file, context.attempted_at_micros).unwrap();
        file.write_all(b",\"code_git_hash\":").unwrap();
        string(&mut file, &context.code_git_hash).unwrap();
        file.write_all(b"}}\n").unwrap();
        drop(file);
        drop(reader);
        drop(path);
    });
}

// Reuse the genuine acquired owners; no additional Data or model execution.
#[allow(clippy::too_many_arguments)]
pub(super) fn check_score_history(
    research: &ResearchScoreView<'_>,
    membership: &[BTreeSet<InstrumentId>],
    instruments: &[InstrumentId],
    columns: &[Option<usize>],
    states: &[TradableState],
    state_first: usize,
    score_first: usize,
    first: usize,
    end: usize,
    allowed: &[bool],
) {
    let Some(directory) = std::env::var_os("ALFARS_TEST_FULL_OPT_DIR") else {
        return;
    };
    use chrono::Datelike;

    let m = instruments.len();
    let dates = &research.signal.rows;
    assert_eq!(
        state_first,
        opt_state_dependency_start(dates, score_first, first, end).unwrap()
    );
    assert_eq!(states.len(), (end - state_first) * m);
    assert_eq!(allowed.len(), (end - first + 1) * m);
    assert!(opt_state_dependency_start(dates, 0, first, end).is_err());
    assert!(opt_state_dependency_start(dates, score_first, 0, end).is_err());
    assert!(opt_state_dependency_start(dates, score_first, first, dates.len() + 1).is_err());
    let method = research
        .benchmark_summary
        .and_then(|v| v["method"].as_str())
        .unwrap_or("lightgbm");
    let values: Vec<_> = (score_first..end)
        .flat_map(|row| {
            let (values, _) = research.score_row(row);
            columns.iter().map(move |column| column.map(|i| values[i]))
        })
        .collect();
    let missing: Vec<_> = (score_first..end)
        .flat_map(|row| {
            let (_, missing) = research.score_row(row);
            columns
                .iter()
                .map(move |column| column.and_then(|i| missing[i].clone()))
        })
        .collect();
    let members: Vec<_> = membership[state_first..end]
        .iter()
        .flat_map(|row| instruments.iter().map(|key| row.contains(key)))
        .collect();
    let mut membership_exits = 0;
    let mut membership_reentries = 0;
    let mut year_predecessors = 0;
    for row in score_first..end {
        assert!(row > state_first);
        if dates[row - 1].date().as_naive().year() != dates[row].date().as_naive().year() {
            year_predecessors += 1;
        }
        for (column, key) in instruments.iter().enumerate() {
            membership_exits +=
                usize::from(membership[row - 1].contains(key) && !membership[row].contains(key));
            membership_reentries +=
                usize::from(!membership[row - 1].contains(key) && membership[row].contains(key));
            if row < first {
                continue;
            }
            // Backward dependency evaluation is a regression reference using
            // only genuine score/membership/state owners, not a new market path.
            let expected = columns[column].is_some_and(|signal_column| {
                let (_, missing) = research.score_row(row);
                if !membership[row].contains(key)
                    || !matches!(
                        missing[signal_column],
                        Some(
                            alfars_contracts::market::missing::MissingReason::Missing
                                | alfars_contracts::market::missing::MissingReason::NotInUniverse
                                | alfars_contracts::market::missing::MissingReason::NotTradable
                        )
                    )
                {
                    return false;
                }
                for prior in (score_first..=row).rev() {
                    let (_, reasons) = research.score_row(prior);
                    if !membership[prior].contains(key) || reasons[signal_column].is_none() {
                        return false;
                    }
                    let previous = (prior - 1 - state_first) * m + column;
                    assert!(previous < states.len());
                    if !membership[prior - 1].contains(key)
                        || states[previous] == TradableState::Suspended
                    {
                        return true;
                    }
                }
                false
            });
            assert_eq!(allowed[(row - first + 1) * m + column], expected);
        }
    }
    for cut in first + 1..end {
        assert_eq!(
            opt_state_dependency_start(dates, score_first, cut, end).unwrap(),
            state_first,
            "chunk replay keeps the original fitted/inference score predecessor"
        );
        let suffix = explained_score_gaps(
            research,
            membership,
            instruments,
            columns,
            states,
            state_first,
            score_first,
            cut,
            end,
        )
        .unwrap();
        assert_eq!(&suffix[m..], &allowed[(cut - first + 1) * m..]);
    }
    // Corrupt only missing-reason metadata of an actually unavailable inference
    // value. A finite invented market observation is never introduced.
    let inference = research
        .signal
        .rows
        .iter()
        .position(|d| d.date() == research.origin.inference_window.start)
        .unwrap();
    if EXECUTION_DEMAND_PROBE.get() {
        assert!(research.fitted.is_some());
        assert!(score_first < inference && inference < end);
        assert!(
            year_predecessors > 0,
            "genuine cross-year predecessor required"
        );
    }
    let width = research.signal.instruments.len();
    let malformed = (inference..end).find_map(|row| {
        columns.iter().flatten().find_map(|&column| {
            let index = row * width + column;
            (research.missing[index].is_some()
                && !research.values[index].is_finite()
                && membership[row].contains(&research.signal.instruments[column]))
            .then_some(index)
        })
    });
    assert!(
        malformed.is_some(),
        "genuine unavailable inference witness required"
    );
    let mut reasons = research.missing.to_vec();
    reasons[malformed.unwrap()] = None;
    let mut bad = research.clone();
    bad.missing = &reasons;
    assert!(
        explained_score_gaps(
            &bad,
            membership,
            instruments,
            columns,
            states,
            state_first,
            score_first,
            first,
            end
        )
        .is_err()
    );
    let snapshot = serde_json::json!({"assets":instruments.iter().map(|key|key.as_u64()).collect::<Vec<_>>(),
        "state_first":state_first,"score_first":score_first,"first":first,"end":end,
        "inference_first":inference,"membership_exits_checked":membership_exits,
        "membership_reentries_checked":membership_reentries,"year_predecessors_checked":year_predecessors,
        "values":values,"missing":missing,"membership":members,"states":states,"allowed":allowed});
    serde_json::to_writer(
        std::io::BufWriter::new(
            std::fs::File::create(
                std::path::PathBuf::from(directory).join(format!("{method}-score-history.json")),
            )
            .unwrap(),
        ),
        &snapshot,
    )
    .unwrap();
}

#[test]
#[ignore = "requires retained genuine catalog and controlled replay export directory"]
fn controlled_opt_projected_replay_real() {
    replay_real(true);
}

#[test]
#[ignore = "requires retained genuine catalog and controlled replay export directory"]
fn controlled_opt_complete_input_replay_real() {
    // An OOS-only slice still retains fitted history for causal score availability.
    // This deliberately does not claim to verify the fitted/OOS carry boundary.
    replay_real(false);
}

fn replay_real(across_boundary: bool) {
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::{Date, SystemClock, Timestamp};
    use alfars_persistence::PersistenceStore;

    let source = std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FULL_REPLAY_DIR").unwrap());
    let output = std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FULL_OPT_DIR").unwrap());
    std::fs::create_dir_all(&output).unwrap();
    let capture_root = output.canonicalize().unwrap();
    EXECUTION_CAPTURE_PATHS.set(Some([
        capture_root.join("lightgbm-execution-prices.bin"),
        capture_root.join("equal_zscore-execution-prices.bin"),
        capture_root.join("positive_pearson_ic-execution-prices.bin"),
    ]));
    let config = source.join("factor-warehouse.toml");
    let plan_path = source.join("plan.json");
    let fresh_consumer = EXECUTION_DEMAND_PROBE.get();
    let existing_plan: Option<serde_json::Value> = if fresh_consumer {
        assert!(!plan_path.exists(), "fresh consumer plan must not exist");
        None
    } else {
        Some(serde_json::from_slice(&std::fs::read(&plan_path).unwrap()).unwrap())
    };
    let (warehouse, profile) = crate::load_factor_warehouse_config(&config)
        .unwrap()
        .unwrap();
    if fresh_consumer {
        let empty = match std::fs::read_dir(&warehouse.root) {
            Ok(mut entries) => entries.next().transpose().unwrap().is_none(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
            Err(error) => panic!("fresh consumer warehouse inspection failed: {error}"),
        };
        assert!(empty, "fresh consumer warehouse must be empty or absent");
    }
    let clock = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    let mut lab = AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle(0), "full-opt-real".into()),
        audit,
    );
    let env = alfars_data::from_config(&config).unwrap();
    lab.bind_profile(&env.scope, None);
    lab.bind_data_env(env);
    lab.bind_factor_warehouse(warehouse, profile).unwrap();
    lab.set_cutoff(Timestamp::from_civil_utc(2026, 10, 4, 3, 22, 30, 0).unwrap())
        .unwrap();
    let cap = if EXECUTION_DEMAND_PROBE.get() {
        10 * 1024 * 1024 * 1024
    } else {
        16 * 1024 * 1024 * 1024
    };
    let plan = if fresh_consumer {
        // Generate this fixture at the consumer's exact epoch in its empty
        // warehouse; an older catalog's frozen cutoff cannot be relabeled.
        lab.universe_define("full-period-replay-real", "hs300", vec![], None)
            .unwrap();
        let definitions = [
            "daily-v1-7ee6491ad91add07f59731e625689330979b644a3b588d27cfa5312f543e34fe",
            "daily-v1-d78eef04f54f0ee607d4d5165c602006851f5a8a9b2faa64ec5408109b4a9e71",
            "daily-v1-e48c218544939dd49f540fe0c0c3c81c7c84ea17521cf725c8ec11fd38a59f5f",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let generated = lab
            .plan_strat_catalog(
                "full-period-replay-real",
                DateRange::new(
                    Date::from_civil(2019, 10, 8).unwrap(),
                    Date::from_civil(2019, 12, 31).unwrap(),
                )
                .unwrap(),
                Some(definitions),
                cap,
                Some("cn_public_share_exchange_v2".into()),
            )
            .unwrap();
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&plan_path)
            .unwrap();
        serde_json::to_writer_pretty(&mut file, &generated).unwrap();
        file.sync_all().unwrap();
        serde_json::to_value(generated).unwrap()
    } else {
        existing_plan.unwrap()
    };
    let id = plan["plan_id"].as_str().unwrap();
    let selection = lab.select_lgbm_catalog(id, 0.70, cap).unwrap();
    let window = |a, b| DateRange::new(a, b).unwrap();
    let fit = window(
        Date::from_civil(2019, 10, 8).unwrap(),
        Date::from_civil(2019, 12, 31).unwrap(),
    );
    let inference = window(
        Date::from_civil(2020, 1, 2).unwrap(),
        Date::from_civil(2020, 1, 17).unwrap(),
    );
    let replay = window(
        if across_boundary {
            Date::from_civil(2019, 12, 30).unwrap()
        } else {
            // The genuine availability scan confirms complete lagged scores here.
            Date::from_civil(2020, 1, 3).unwrap()
        },
        Date::from_civil(2020, 1, 13).unwrap(),
    );
    let model = lab
        .research_lgbm_catalog(&selection, fit, inference, 6, 64, cap)
        .unwrap();
    let partition_probe =
        std::env::var_os("ALFARS_TEST_OPT_PARTITION").is_some() && !EXECUTION_DEMAND_PROBE.get();
    if partition_probe {
        OPT_PROBE.set(1);
    }
    assert!(lab.backtest_lgbm_opt(&model, replay, 1).is_err());
    let result = lab.backtest_lgbm_opt(&model, replay, cap).unwrap();
    controlled_opt_report_reopen_real(&config, &output, "lightgbm", &result);
    if partition_probe {
        use alfars_warehouse::WarehouseForeignId;
        assert_eq!(
            result.summary["diagnostic_artifacts"]
                .as_array()
                .unwrap()
                .len(),
            5
        );
        let (store_config, _) = crate::load_factor_warehouse_config(&config)
            .unwrap()
            .unwrap();
        let store = alfars_persistence::FactorWarehouseStore::open(&store_config).unwrap();
        for probe in [2, 3, 4] {
            OPT_PROBE.set(probe);
            let failure = lab.backtest_lgbm_opt(&model, replay, cap).unwrap_err();
            let prefix: serde_json::Value = serde_json::from_slice(
                &std::fs::read(output.join(format!("fault-{probe}-prefix.json"))).unwrap(),
            )
            .unwrap();
            let key = WarehouseForeignId::parse(prefix["key"].as_str().unwrap()).unwrap();
            // This post-run inspection has its own additional grant. Its
            // ordinary progress/report decoder keeps the inherited generic
            // allocation qualification; it is not a bounded execution reader.
            let checkpoint = store.execution_checkpoint(&key, cap).unwrap().unwrap();
            let inspection_grant = cap
                .checked_sub(checkpoint.retained_allocation_bytes().unwrap())
                .unwrap();
            assert_eq!(
                checkpoint.deterministic_fingerprint,
                prefix["fingerprint"].as_str().unwrap()
            );
            let state: serde_json::Value = serde_json::from_reader(
                store
                    .open_execution_checkpoint_artifact(
                        &checkpoint,
                        &checkpoint.state.id,
                        inspection_grant,
                    )
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(state["status"], "running");
            assert_eq!(state["completed_sessions"], 2);
            assert_eq!(state["diagnostic_artifacts"].as_array().unwrap().len(), 1);
            let message = failure.to_string();
            match probe {
                2 => assert!(message.contains("overlap close changed"), "{message}"),
                3 => assert!(
                    message.contains("Opt report encoding/publication"),
                    "{message}"
                ),
                4 => assert!(message.contains("checkpoint"), "{message}"),
                _ => unreachable!(),
            }
            println!(
                "OPT_CONSUMER_FAULT probe={probe} no_completed_result=true durable_prefix=2 error={message}"
            );
        }
        OPT_PROBE.set(0);
        println!(
            "OPT_PARTITION_REAL method=lightgbm chunks=5 faults=3 committed_reports_reopened=true"
        );
        EXECUTION_CAPTURE_PATHS.set(None);
        return;
    }
    let ids: Vec<_> = selection
        .summary()
        .selected
        .iter()
        .map(|row| row.definition_id.clone())
        .collect();
    let pair = lab
        .research_factor_benchmarks(id, &ids, fit, inference, 6, cap)
        .unwrap();
    for (name, score) in [
        ("equal_zscore", pair.equal_weight()),
        ("positive_pearson_ic", pair.ic_weighted()),
    ] {
        let result = lab.backtest_factor_opt(score, replay, cap).unwrap();
        controlled_opt_report_reopen_real(&config, &output, name, &result);
    }
    println!(
        "CONTROLLED_OPT_REPLAY_REAL methods=3 fitted_OOS_continuity={across_boundary} committed_reports_reopened=true"
    );
    EXECUTION_CAPTURE_PATHS.set(None);
}

fn controlled_opt_report_reopen_real(
    config: &std::path::Path,
    output: &std::path::Path,
    name: &str,
    result: &StratResearchBacktest,
) {
    use alfars_warehouse::{WarehouseArtifactId, WarehouseForeignId};
    let (store_config, _) = crate::load_factor_warehouse_config(config)
        .unwrap()
        .unwrap();
    let store = alfars_persistence::FactorWarehouseStore::open(&store_config).unwrap();
    let key = WarehouseForeignId::parse(result.summary["checkpoint"].as_str().unwrap()).unwrap();
    // Use the caller's existing test cap as a separate inspection grant. This
    // does not certify the complete post-run test harness or generic decoder.
    let inspection_cap = if EXECUTION_DEMAND_PROBE.get() {
        10 * 1024 * 1024 * 1024
    } else {
        16 * 1024 * 1024 * 1024
    };
    let checkpoint = store
        .execution_checkpoint(&key, inspection_cap)
        .unwrap()
        .unwrap();
    let inspection_grant = inspection_cap
        .checked_sub(checkpoint.retained_allocation_bytes().unwrap())
        .unwrap();
    let state: serde_json::Value = serde_json::from_reader(
        store
            .open_execution_checkpoint_artifact(&checkpoint, &checkpoint.state.id, inspection_grant)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(state["status"], "complete");
    assert_eq!(state["completed_sessions"], result.dates.len() - 1);
    assert_eq!(state["nav"], serde_json::json!(result.nav));
    assert_eq!(state["excess"], serde_json::json!(result.excess));
    assert_eq!(
        state["execution_prices"],
        result.summary["execution_prices"]
    );
    assert_eq!(
        state["execution_prices"]["schema"],
        controlled_opt::full_period::EXECUTION_PRICE_SCHEMA
    );
    assert_eq!(result.summary["controls"]["max_position"], 0.05);
    let periods = result.summary["evaluation_periods"].as_array().unwrap();
    let carry = &result.summary["carry_at_split"];
    if periods.len() == 2 {
        assert!(!carry["positions"].as_array().unwrap().is_empty());
        assert_eq!(carry["date"], periods[0]["end"]);
        assert_eq!(carry["next_decision"], periods[1]["start"]);
    } else {
        assert_eq!(periods.len(), 1);
        assert!(carry.is_null());
    }
    let mut seen = 1;
    for entry in state["diagnostic_artifacts"].as_array().unwrap() {
        let id = WarehouseArtifactId::parse(entry["artifact_id"].as_str().unwrap()).unwrap();
        let report: serde_json::Value = serde_json::from_reader(
            store
                .open_execution_checkpoint_artifact(&checkpoint, &id, inspection_grant)
                .unwrap(),
        )
        .unwrap();
        let first = report["first_original_row"].as_u64().unwrap() as usize;
        assert_eq!(report["execution_prices"], state["execution_prices"]);
        assert_eq!(
            report["price_owner"],
            state["execution_prices"]["fingerprint"]
        );
        assert_eq!(first + 1, seen);
        assert!(!report["score_origin"].is_null());
        assert!(!report["score_origin"]["fitted_summary"].is_null());
        let m = report["asset_keys"].as_array().unwrap().len();
        let previous = report["trace"]["previous_weights"].as_array().unwrap();
        if first == 0 {
            assert!(previous[m..2 * m].iter().all(|v| v.as_f64() == Some(0.0)));
            assert!(
                previous[2 * m..3 * m]
                    .iter()
                    .any(|v| v.as_f64().unwrap() > 0.0)
            );
        }
        for (offset, diagnostic) in report["diagnostics"].as_array().unwrap().iter().enumerate() {
            for (date, name, excluded) in [
                ((2019, 12, 31), "002841.SZ", true),
                ((2020, 1, 2), "002841.SZ", false),
                ((2020, 1, 2), "603799.SH", true),
                ((2020, 1, 3), "603799.SH", false),
            ] {
                let date = alfars_core::time::Date::from_civil(date.0, date.1, date.2).unwrap();
                if diagnostic["date"].as_u64() != Some(date.days().into()) {
                    continue;
                }
                let storage = report["symbols"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .position(|v| v == name)
                    .unwrap();
                let key = &report["asset_keys"][storage];
                let axis = diagnostic["asset_keys"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .position(|v| v == key)
                    .unwrap();
                let actual = diagnostic["unavailable_strategy_scores"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| &v["asset_key"] == key);
                assert_eq!(actual, excluded, "{name} {date:?}");
                if excluded {
                    assert_eq!(diagnostic["target_positions"][axis].as_f64(), Some(0.0));
                }
            }
            if first + offset == 0 {
                assert!(diagnostic["target_one_way_turnover"].is_null());
            } else {
                assert!(diagnostic["target_one_way_turnover"].as_f64().unwrap() <= 0.10000001);
            }
            assert!(diagnostic["target_max_violation"].as_f64().unwrap() <= 1e-8);
            assert!((0.0..=1e-12).contains(&diagnostic["numerical_zero_mass"].as_f64().unwrap()));
            assert!(diagnostic["numerical_zero_count"].as_u64().unwrap() <= m as u64);
            assert!(
                diagnostic["target_weights"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|v| (0.0..=0.05000001).contains(&v.as_f64().unwrap()))
            );
        }
        let daily = report["returns"].as_array().unwrap();
        for (local, daily_return) in daily.iter().enumerate().skip(1) {
            let row = first + local;
            let expected = result.nav[row - 1] * (1.0 + daily_return.as_f64().unwrap());
            assert!((result.nav[row] - expected).abs() <= 1e-12);
            assert!(
                (result.excess[row] - (result.nav[row] - result.benchmark_nav[row])).abs() <= 1e-12
            );
            seen += 1;
        }
        serde_json::to_writer(
            std::fs::File::create(output.join(format!("{name}-chunk-{first}.json"))).unwrap(),
            &report,
        )
        .unwrap();
    }
    assert_eq!(seen, result.dates.len());
    serde_json::to_writer(
        std::fs::File::create(output.join(format!("{name}-state.json"))).unwrap(),
        &state,
    )
    .unwrap();
    serde_json::to_writer(
        std::fs::File::create(output.join(format!("{name}-summary.json"))).unwrap(),
        &result.summary,
    )
    .unwrap();
}

// Serial byte capture borrows the exact E used by Persistence and the paths
// established by the genuine fixture. It creates no second wire allocation.
pub(super) fn capture_execution_evidence(
    method: &str,
    encoded: &[u8],
    additional_bytes: usize,
) -> Result<Option<&'static str>, LabError> {
    use std::io::Write;
    let (index, name) = match method {
        "lightgbm" => (0, "lightgbm-execution-prices.bin"),
        "equal_zscore" => (1, "equal_zscore-execution-prices.bin"),
        "positive_pearson_ic" => (2, "positive_pearson_ic-execution-prices.bin"),
        _ => return Err(invalid("unknown genuine execution capture method")),
    };
    EXECUTION_CAPTURE_PATHS.with_borrow(|paths| {
        let Some(paths) = paths else { return Ok(None) };
        let path = &paths[index];
        // The harness retains these pre-existing canonical paths; this phase
        // constructs only the file/native conversion owners and borrows E.
        let path_bytes = path.as_os_str().as_encoded_bytes().len();
        let native = path_bytes
            .checked_mul(6)
            .and_then(|n| n.checked_add(1038))
            .ok_or_else(|| resource("execution capture path overflow"))?;
        let request = native
            .checked_add(std::mem::size_of::<std::fs::File>())
            .ok_or_else(|| resource("execution capture owner overflow"))?;
        additional_bytes
            .checked_sub(request)
            .ok_or_else(|| resource("execution capture native owner exceeds grant"))?;
        let mut file = std::fs::File::create(path).map_err(|e| invalid(e.to_string()))?;
        file.write_all(encoded)
            .map_err(|e| invalid(e.to_string()))?;
        drop(file);
        Ok(Some(name))
    })
}

pub(super) fn capture_market(method: &str, snapshot: &serde_json::Value) {
    let directory = std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FULL_OPT_DIR").unwrap());
    serde_json::to_writer(
        std::io::BufWriter::new(
            std::fs::File::create(directory.join(format!("{method}-market.json"))).unwrap(),
        ),
        snapshot,
    )
    .unwrap();
}

pub(super) fn capture_first_solve(
    projection: &alfars_data::legacy::research::DailyStyleProjection,
    termination_notices: Option<&alfars_data::legacy::research::TerminationNoticeSnapshot>,
    input: &alfars_book::ProjectedLongOnlyControlInput<'_>,
    output: &alfars_book::LongOnlyControlOutput,
    scores: &[Option<f64>],
    method: &str,
) {
    let Some(directory) = std::env::var_os("ALFARS_TEST_TERMINATION_QP_DIR")
        .or_else(|| std::env::var_os("ALFARS_TEST_FULL_OPT_DIR"))
    else {
        return;
    };
    let styles = input.styles;
    let returns = input.covariance_source;
    let covariance = input.covariance;
    let c = input.controls;
    let benchmark = projection.benchmark_universe().benchmark();
    let n = styles.asset_keys().len();
    let mut industry = vec![None; n];
    for (&i, name) in projection
        .industry_rows()
        .iter()
        .zip(projection.industries().industries())
    {
        industry[i] = Some(name.as_str());
    }
    let mut original_scores = vec![None; n];
    for (&i, value) in projection.eligible_rows().iter().zip(scores) {
        original_scores[i] = *value;
    }
    let mut snapshot = serde_json::json!({
        "asset_keys":styles.asset_keys(),"symbols":styles.symbols(),
        "benchmark":projection.benchmark_weights(),"benchmark_keys":benchmark.asset_keys(),"benchmark_unit_weights":benchmark.unit_weights(),
        "z":styles.values(),"reasons":styles.missing_reasons(),"eligible":projection.eligible_rows(),"held":projection.held_rows(),"age_eligible":projection.age_eligible(),"industry":industry,
        "covariance_rows":styles.covariance_rows(projection).unwrap(),"returns":returns.values(),"centered":covariance.centered(),"covariance_scale":covariance.scale(),"covariance_diagonal":covariance.diagonal(),
        "target_positions":input.target_positions,"score_prices":original_scores,"previous":input.previous_weights,"weights":output.weights,"objective":output.objective,"one_way_turnover":output.one_way_turnover,"industry_active":output.industry_active,"style_active":output.style_active,
        "upper":c.max_position,"turnover":c.one_way_turnover_limit,"industry_bound":c.industry_active_bound,"style_bound":c.style_active_bound,"risk":c.risk_aversion,"rho":c.position_tracking_penalty,"penalty":c.turnover_penalty,"tolerance":c.solver.tolerance,
        "parent":projection.fingerprint(),"style_source":styles.input_fingerprint(),"returns_parent":returns.parent_fingerprint(),"returns_fingerprint":returns.fingerprint(),"covariance_source":covariance.input_fingerprint(),"date":styles.at().micros(),"observation_end":styles.observation_end(),"solve_reference":true,
    });
    if let Some(source) = termination_notices {
        snapshot["termination_policy"] =
            serde_json::to_value(crate::research_termination::sidecar(source)).unwrap();
        snapshot["restricted_asset_keys"] = serde_json::json!(
            projection
                .observations()
                .symbols()
                .iter()
                .enumerate()
                .filter_map(|(i, symbol)| source
                    .blocks(symbol, styles.at())
                    .unwrap()
                    .then_some(styles.asset_keys()[i]))
                .collect::<Vec<_>>()
        );
    }
    serde_json::to_writer(
        std::io::BufWriter::new(
            std::fs::File::create(
                std::path::PathBuf::from(directory).join(format!("{method}-first-solve.json")),
            )
            .unwrap(),
        ),
        &snapshot,
    )
    .unwrap();
}
