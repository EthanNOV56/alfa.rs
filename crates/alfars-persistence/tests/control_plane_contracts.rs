//! Cross-module L1 Control-Plane integration contracts (`alfars-persistence`, ADR-009 Stage 3b):
//! 1. `compress` + `atomic` durable compressed publication & decompression-bomb interception.
//! 2. `compress` + `blob::BlobStore` + `sweep_unreferenced` compressed CAS lifecycle.
//! 3. `wal` + `checkpoint` snapshot + incremental WAL replay recovery with zero cross-coupling.

use std::collections::{BTreeMap, HashSet};
use std::io::{Cursor, Write};
use std::path::Path;

use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic, write_with_atomic};
use alfars_persistence::blob::{BlobPublishOutcome, BlobStore, BlobStoreConfig, BlobSweepReport};
use alfars_persistence::compress::{
    CompressionLevel, Lz4StreamEncoder, compress_block, decompress_block_bounded,
    decompress_block_exact, read_stream_bounded,
};
use alfars_persistence::fs::read_regular_nofollow;
use alfars_persistence::wal::{WalConfig, WalOpenMode, WalSeq, WalStore, WalSyncPolicy};
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceError};

#[test]
fn compress_and_atomic_write_roundtrip_with_decompression_bomb_interception() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let opts = AtomicWriteOptions::default();

    // 1. Block compression + atomic publication + no-follow read + exact/bounded decode.
    let payload = b"alfars-control-plane-factor-slice-0123456789\n".repeat(512);
    let compressed_block =
        compress_block(&payload, CompressionLevel::Level(4)).expect("compress block");
    assert!(compressed_block.len() < payload.len() / 4);

    let block_path = tmp.path().join("slice.lz4blk");
    write_bytes_atomic(&block_path, &compressed_block, &opts).expect("atomic write block");
    let on_disk_block =
        read_regular_nofollow(tmp.path(), "slice.lz4blk", 1024 * 1024).expect("read block");
    assert_eq!(on_disk_block, compressed_block);
    assert_eq!(
        decompress_block_exact(&on_disk_block, payload.len(), payload.len()).expect("exact decode"),
        payload
    );
    assert_eq!(
        decompress_block_bounded(&on_disk_block, payload.len() * 2).expect("bounded decode"),
        payload
    );

    // 2. Streaming LZ4 decompression bomb written atomically -> intercepted fail-closed on read.
    let bomb_path = tmp.path().join("bomb.lz4");
    write_with_atomic(&bomb_path, &opts, |file| {
        let mut encoder = Lz4StreamEncoder::new(file, CompressionLevel::Fast)?;
        let zeros = vec![0u8; 64 * 1024];
        for _ in 0..32 {
            encoder
                .write_all(&zeros)
                .map_err(|err| PersistenceError::Io(format!("bomb write failed: {err}")))?;
        }
        let _file = encoder.finish()?;
        Ok(())
    })
    .expect("atomically publish compressed 2 MiB zero bomb");

    let on_disk_bomb =
        read_regular_nofollow(tmp.path(), "bomb.lz4", 1024 * 1024).expect("read bomb file");
    assert!(
        on_disk_bomb.len() < 32 * 1024,
        "2 MiB zero stream should compress tightly on disk"
    );

    // Bounded stream decoder MUST intercept before emitting past 32 KiB.
    let limit = 32 * 1024;
    let stream_res = read_stream_bounded(Cursor::new(&on_disk_bomb), limit);
    assert!(
        matches!(
            stream_res,
            Err(PersistenceError::DecompressionLimitExceeded { limit: observed, .. })
                if observed == limit
        ),
        "bounded LZ4 stream decoder must intercept decompression bomb fail-closed"
    );

    // Block bomb exact-API MUST fail before allocation when expected_len > safety cap.
    let block_bomb_plain = vec![0u8; 1024 * 1024];
    let block_bomb =
        compress_block(&block_bomb_plain, CompressionLevel::Fast).expect("compress 1 MiB bomb");
    let block_bomb_path = tmp.path().join("block_bomb.lz4blk");
    write_bytes_atomic(&block_bomb_path, &block_bomb, &opts).expect("atomic write block bomb");
    let read_bomb =
        read_regular_nofollow(tmp.path(), "block_bomb.lz4blk", 1024 * 1024).expect("read bomb");
    assert!(matches!(
        decompress_block_exact(&read_bomb, block_bomb_plain.len(), 16 * 1024),
        Err(PersistenceError::DecompressionLimitExceeded {
            requested: 1_048_576,
            limit: 16_384,
        })
    ));
}

#[test]
fn compress_with_blob_store_and_sweep_unreferenced() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cas_root = tmp.path().join("cas");
    std::fs::create_dir(&cas_root).expect("create cas root");

    let store = BlobStore::open(&BlobStoreConfig {
        root: cas_root,
        max_blob_bytes: 1024 * 1024,
        max_total_bytes: 4 * 1024 * 1024,
        max_blob_count: 16,
        buffer_bytes: 8 * 1024,
        max_task_allocation_bytes: 1024 * 1024,
    })
    .expect("open BlobStore");

    // Store two live compressed artifacts (1 block-compressed, 1 stream-compressed) and 1 orphan.
    let keep_block_plain = b"factor-panel-2025Q1-compressed-block-".repeat(200);
    let keep_block_lz4 =
        compress_block(&keep_block_plain, CompressionLevel::Fast).expect("compress keep block");

    let keep_stream_plain = b"raw-envelope-stream-line-abcdef0123456789\n".repeat(300);
    let mut enc = Lz4StreamEncoder::new(Vec::new(), CompressionLevel::Level(4)).expect("encoder");
    enc.write_all(&keep_stream_plain).expect("write stream");
    let keep_stream_lz4 = enc.finish().expect("finish stream");

    let orphan_plain = b"superseded-temporary-trial-artifact-".repeat(250);
    let orphan_lz4 =
        compress_block(&orphan_plain, CompressionLevel::Fast).expect("compress orphan");

    let BlobPublishOutcome::Published(d_block) =
        store.put_bytes(&keep_block_lz4).expect("put block blob")
    else {
        panic!("expected published block blob");
    };
    let BlobPublishOutcome::Published(d_stream) =
        store.put_bytes(&keep_stream_lz4).expect("put stream blob")
    else {
        panic!("expected published stream blob");
    };
    let BlobPublishOutcome::Published(d_orphan) =
        store.put_bytes(&orphan_lz4).expect("put orphan blob")
    else {
        panic!("expected published orphan blob");
    };
    assert_eq!(store.stats().expect("stats before sweep").0, 3);

    // Sweep unreferenced compressed orphan while keeping both live compressed blobs.
    let reachable: HashSet<String> = [d_block.sha256.clone(), d_stream.sha256.clone()]
        .into_iter()
        .collect();
    let report = store.sweep_unreferenced(&reachable).expect("sweep");
    assert_eq!(
        report,
        BlobSweepReport {
            scanned: 3,
            kept: 2,
            deleted: 1,
            reclaimed_bytes: d_orphan.byte_len,
        }
    );
    assert!(!store.contains(&d_orphan.sha256).expect("orphan gone"));
    assert_eq!(
        store.stats().expect("stats after sweep"),
        (2, d_block.byte_len + d_stream.byte_len)
    );

    // Retained compressed blobs pass full SHA-256 verification and decompress bitwise identically.
    let loaded_block = store
        .read_verified(&d_block.sha256, 1024 * 1024)
        .expect("read verified block blob");
    assert_eq!(
        decompress_block_exact(
            &loaded_block,
            keep_block_plain.len(),
            keep_block_plain.len()
        )
        .expect("decompress block"),
        keep_block_plain
    );

    let loaded_stream = store
        .read_verified(&d_stream.sha256, 1024 * 1024)
        .expect("read verified stream blob");
    assert_eq!(
        read_stream_bounded(Cursor::new(&loaded_stream), keep_stream_plain.len() as u64)
            .expect("decompress stream"),
        keep_stream_plain
    );
}

fn apply_kv_delta(state: &mut BTreeMap<String, i64>, frame_payload: &[u8]) {
    let text = std::str::from_utf8(frame_payload).expect("utf8 delta");
    let (key, delta_str) = text.split_once('=').expect("key=delta");
    let delta: i64 = delta_str.parse().expect("parse i64 delta");
    *state.entry(key.to_owned()).or_insert(0) += delta;
}

fn encode_snapshot(last_seq: u64, state: &BTreeMap<String, i64>) -> Vec<u8> {
    let mut out = format!("seq={last_seq}\n");
    for (k, v) in state {
        out.push_str(&format!("{k}={v}\n"));
    }
    out.into_bytes()
}

fn decode_snapshot(bytes: &[u8]) -> (u64, BTreeMap<String, i64>) {
    let text = std::str::from_utf8(bytes).expect("utf8 snapshot");
    let mut lines = text.lines();
    let header = lines.next().expect("watermark header");
    let last_seq: u64 = header
        .strip_prefix("seq=")
        .expect("seq= prefix")
        .parse()
        .expect("parse watermark seq");
    let mut map = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.to_owned(), v.parse::<i64>().expect("parse value"));
        }
    }
    (last_seq, map)
}

fn open_wal(path: &Path, mode: WalOpenMode) -> WalStore {
    let (wal, _report) = WalStore::open(WalConfig {
        path: path.to_path_buf(),
        open_mode: mode,
        sync_policy: WalSyncPolicy::EveryWrite,
        max_frame_payload_bytes: 64 * 1024,
        max_file_bytes: 1024 * 1024,
        unix_mode: 0o600,
    })
    .expect("open WAL");
    wal
}

#[test]
fn wal_and_checkpoint_complementary_snapshot_plus_incremental_replay_with_zero_coupling() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wal_dir = tmp.path().join("wal_domain");
    std::fs::create_dir(&wal_dir).expect("create wal_dir");
    let wal_path = wal_dir.join("ledger.wal");

    let ckpt_key = Checkpoint::new("ledger/snapshot/v1");

    // On Linux, exercise the durable LocalFile checkpoint backend alongside WAL;
    // on other platforms, exercise the in-memory CheckpointStore alongside physical WAL.
    #[cfg(target_os = "linux")]
    let ckpt_root = {
        use std::os::unix::fs::PermissionsExt;
        let dir = tmp.path().join("checkpoint_domain");
        std::fs::create_dir(&dir).expect("create checkpoint_domain");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
            .expect("chmod 0700 checkpoint_domain");
        dir
    };

    #[cfg(target_os = "linux")]
    let ckpt_config = alfars_persistence::ResearchLocalPersistenceConfig {
        root: ckpt_root,
        limits: alfars_persistence::PersistenceLimits {
            max_key_bytes: 256,
            max_record_bytes: 64 * 1024,
            max_records: 64,
            max_state_bytes: 512 * 1024,
            max_stale_tmp_entries: 64,
            max_task_allocation_bytes: 256 * 1024,
        },
    };

    #[cfg(not(target_os = "linux"))]
    let mem_store = alfars_persistence::PersistenceStore::new(
        alfars_core::ids::StorageHandle(1),
        "control-plane-contract".into(),
    );

    // Phase 1: Append initial WAL deltas (seq 0, 1, 2) and persist checkpoint watermark at seq 2.
    let mut live_state = BTreeMap::new();
    let mut wal = open_wal(&wal_path, WalOpenMode::ReadWriteStrict);
    let initial_deltas: [&[u8]; 3] = [b"alpha=10", b"beta=25", b"alpha=5"];
    let initial_recs = wal
        .append_batch(&initial_deltas)
        .expect("append initial batch");
    for rec in &initial_recs {
        apply_kv_delta(&mut live_state, &rec.payload);
    }
    let snapshot_seq = initial_recs.last().expect("nonempty").seq.0;
    assert_eq!(snapshot_seq, 2);

    {
        #[cfg(target_os = "linux")]
        let ckpt_store = {
            let local = alfars_persistence::ResearchLocalPersistenceStore::open(
                &ckpt_config,
                "control-plane-contract".into(),
            )
            .expect("open local checkpoint store");
            CheckpointStore::from_research_local(&local)
        };
        #[cfg(not(target_os = "linux"))]
        let ckpt_store = CheckpointStore::new(&mem_store);

        ckpt_store
            .save(&ckpt_key, &encode_snapshot(snapshot_seq, &live_state))
            .expect("save checkpoint snapshot");
    }

    // Phase 2: Append post-checkpoint deltas (seq 3, 4) to WAL WITHOUT updating checkpoint
    // (simulating crash after WAL commit and before next periodic checkpoint).
    let post_deltas: [&[u8]; 2] = [b"beta=-7", b"gamma=42"];
    let post_recs = wal
        .append_batch(&post_deltas)
        .expect("append post-checkpoint deltas");
    for rec in &post_recs {
        apply_kv_delta(&mut live_state, &rec.payload);
    }
    let expected_head_hash = post_recs.last().expect("nonempty").frame_hash;
    drop(wal);

    // Phase 3: Reopen checkpoint and WAL completely independently, restore snapshot,
    // replay strictly incremental frames (from snapshot_seq + 1), and verify exact parity!
    let snapshot_bytes = {
        #[cfg(target_os = "linux")]
        let ckpt_store = {
            let local = alfars_persistence::ResearchLocalPersistenceStore::open(
                &ckpt_config,
                "control-plane-contract".into(),
            )
            .expect("reopen local checkpoint store");
            CheckpointStore::from_research_local(&local)
        };
        #[cfg(not(target_os = "linux"))]
        let ckpt_store = CheckpointStore::new(&mem_store);

        ckpt_store
            .load_bounded(&ckpt_key, 64 * 1024)
            .expect("load checkpoint snapshot")
    };
    let (watermark_seq, mut recovered_state) = decode_snapshot(&snapshot_bytes);
    assert_eq!(watermark_seq, 2);

    let reopened_wal = open_wal(&wal_path, WalOpenMode::ReadOnlyStrict);
    let verified = reopened_wal.verify_chain().expect("verify WAL chain");
    assert_eq!(verified.valid_frames, 5);
    assert_eq!(verified.head_hash, expected_head_hash);

    let tail_records = reopened_wal
        .replay_from(WalSeq(watermark_seq + 1), 64, 64 * 1024)
        .expect("replay incremental WAL frames");
    assert_eq!(tail_records.len(), 2);
    assert_eq!(tail_records[0].seq, WalSeq(3));
    assert_eq!(tail_records[1].seq, WalSeq(4));
    for rec in &tail_records {
        apply_kv_delta(&mut recovered_state, &rec.payload);
    }

    // Snapshot + incremental tail replay MUST match full ground-truth state AND full-from-0 replay!
    assert_eq!(recovered_state, live_state);
    assert_eq!(recovered_state.get("alpha"), Some(&15));
    assert_eq!(recovered_state.get("beta"), Some(&18));
    assert_eq!(recovered_state.get("gamma"), Some(&42));

    let mut full_replay_state = BTreeMap::new();
    for rec in reopened_wal
        .replay_from(WalSeq(0), 64, 64 * 1024)
        .expect("full replay")
    {
        apply_kv_delta(&mut full_replay_state, &rec.payload);
    }
    assert_eq!(recovered_state, full_replay_state);
}
