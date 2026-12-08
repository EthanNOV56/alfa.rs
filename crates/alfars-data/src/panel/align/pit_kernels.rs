//! Rayon-parallel dense 2D PIT join kernels (L1).
//!
//! Operates over a shared `(symbol_id, date_id)` dense index for large panel
//! assembly (`TableJoin` directly over Hive/Parquet files, `IntervalJoin`, and
//! `EventCountJoin`), eliminating Python/GIL overhead and multi-million-row
//! string hash joins while preserving exact PIT truncation and `keep="last"`
//! semantics.

use std::fs::File;
use std::path::Path;

use ahash::AHashMap;
use arrow::array::{
    Array, BooleanArray, Date32Array, DictionaryArray, Float32Array, Float64Array, Int32Array,
    Int64Array, LargeStringArray, StringArray, StringViewArray, UInt32Array, UInt64Array,
};
use arrow::datatypes::{
    DataType, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type,
    UInt64Type,
};
use chrono::NaiveDate;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;

use crate::DataError;

const EPOCH_CE_DAYS: i32 = 719_163; // 1970-01-01 in chrono::Datelike::num_days_from_ce()

#[inline]
fn epoch_day_to_ymd_i64(day: i32) -> i64 {
    if let Some(nd) = NaiveDate::from_num_days_from_ce_opt(day + EPOCH_CE_DAYS) {
        use chrono::Datelike;
        i64::from(nd.year()) * 10_000 + i64::from(nd.month()) * 100 + i64::from(nd.day())
    } else {
        -1
    }
}

#[inline]
fn parse_date_str_to_ymd(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() >= 8 && b[0..8].iter().all(u8::is_ascii_digit) {
        let mut v: i64 = 0;
        for &ch in &b[0..8] {
            v = v * 10 + i64::from(ch - b'0');
        }
        return Some(v);
    }
    if b.len() >= 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
    {
        let y = (i64::from(b[0] - b'0') * 1000)
            + (i64::from(b[1] - b'0') * 100)
            + (i64::from(b[2] - b'0') * 10)
            + i64::from(b[3] - b'0');
        let m = i64::from(b[5] - b'0') * 10 + i64::from(b[6] - b'0');
        let d = i64::from(b[8] - b'0') * 10 + i64::from(b[9] - b'0');
        return Some(y * 10_000 + m * 100 + d);
    }
    None
}

fn extract_hive_partition_ymd(path: &Path, date_col: &str) -> Option<i64> {
    let prefix = format!("{date_col}=");
    for comp in path.components() {
        if let Some(s) = comp.as_os_str().to_str() {
            if let Some(val) = s.strip_prefix(&prefix)
                && let Some(ymd) = parse_date_str_to_ymd(val)
            {
                return Some(ymd);
            }
            if let Some(val) = s.strip_prefix("trade_date=")
                && let Some(ymd) = parse_date_str_to_ymd(val)
            {
                return Some(ymd);
            }
            if let Some(val) = s.strip_prefix("date=")
                && let Some(ymd) = parse_date_str_to_ymd(val)
            {
                return Some(ymd);
            }
        }
    }
    None
}

#[inline]
fn read_str_at(col: &dyn Array, row: usize) -> Option<&str> {
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
        return Some(a.value(row));
    }
    macro_rules! try_dict {
        ($k:ty) => {
            if let Some(d) = col.as_any().downcast_ref::<DictionaryArray<$k>>() {
                let k_idx = d.keys().value(row) as usize;
                return read_str_at(d.values().as_ref(), k_idx);
            }
        };
    }
    try_dict!(UInt32Type);
    try_dict!(Int32Type);
    try_dict!(UInt16Type);
    try_dict!(Int16Type);
    try_dict!(UInt8Type);
    try_dict!(Int8Type);
    try_dict!(UInt64Type);
    try_dict!(Int64Type);
    None
}

#[inline]
fn is_numeric_or_bool_dtype(dt: &DataType) -> bool {
    match dt {
        DataType::Float64
        | DataType::Float32
        | DataType::Int64
        | DataType::Int32
        | DataType::Int16
        | DataType::Int8
        | DataType::UInt64
        | DataType::UInt32
        | DataType::UInt16
        | DataType::UInt8
        | DataType::Boolean => true,
        DataType::Dictionary(_, v) => is_numeric_or_bool_dtype(v.as_ref()),
        _ => false,
    }
}

#[inline]
fn read_f64_at(col: &dyn Array, row: usize) -> Option<f64> {
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
        return Some(f64::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(row) as f64);
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        return Some(f64::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
        return Some(a.value(row) as f64);
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
        return Some(f64::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<BooleanArray>() {
        return Some(if a.value(row) { 1.0 } else { 0.0 });
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int16Array>() {
        return Some(f64::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int8Array>() {
        return Some(f64::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt16Array>() {
        return Some(f64::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt8Array>() {
        return Some(f64::from(a.value(row)));
    }
    None
}

/// Output of one column produced by `pit_table_join_parquet`.
pub struct DenseJoinColumn {
    pub name: String,
    pub values: Vec<f64>,
    /// `1` if matched and non-null in source, `0` if unmatched or null in source.
    pub valid: Vec<u8>,
}

struct FileSparseChunk {
    cells: Vec<u32>,
    /// Column-major per requested val_col: `col_vals[c][k]` and `col_valid[c][k]`.
    col_vals: Vec<Vec<f64>>,
    col_valid: Vec<Vec<u8>>,
}

/// Read Parquet files in parallel (with column projection), scatter onto the
/// `(n_s, n_d)` dense grid in deterministic file order (`keep="last"`), and
/// gather `l_idx` in parallel.
///
/// Returns `Ok(None)` when any requested value column is non-numeric/unsupported
/// so the caller can fall back to the general Polars join path.
#[allow(clippy::too_many_arguments)]
pub fn pit_table_join_parquet<P: AsRef<Path> + Sync>(
    files: &[P],
    sym_col_candidates: &[String],
    date_col_candidates: &[String],
    val_cols: &[String],
    u_syms: &[String],
    u_dts_i32: &[i32],
    l_idx: &[i64],
) -> Result<Option<Vec<DenseJoinColumn>>, DataError> {
    let n_s = u_syms.len();
    let n_d = u_dts_i32.len();
    let n_val = val_cols.len();
    if n_s == 0 || n_d == 0 || n_val == 0 || files.is_empty() {
        return Ok(Some(
            val_cols
                .iter()
                .map(|nm| DenseJoinColumn {
                    name: nm.clone(),
                    values: vec![f64::NAN; l_idx.len()],
                    valid: vec![0u8; l_idx.len()],
                })
                .collect(),
        ));
    }
    let sentinel = n_s.checked_mul(n_d).ok_or_else(|| DataError::Internal {
        reason: "pit_table_join_parquet grid shape overflow".to_string(),
    })?;
    if sentinel > u32::MAX as usize - 1 {
        return Ok(None);
    }

    let mut sym_map: AHashMap<&str, u32> = AHashMap::with_capacity(n_s);
    for (i, s) in u_syms.iter().enumerate() {
        sym_map.insert(s.as_str(), i as u32);
    }
    let u_dts_ymd: Vec<i64> = u_dts_i32.iter().map(|&d| epoch_day_to_ymd_i64(d)).collect();

    enum FileReadOutcome {
        Chunk(FileSparseChunk),
        Fallback,
    }

    let outcomes: Result<Vec<FileReadOutcome>, DataError> = files
        .par_iter()
        .map(|path_ref| -> Result<FileReadOutcome, DataError> {
            let path = path_ref.as_ref();
            let file = File::open(path).map_err(|e| DataError::Internal {
                reason: format!("open parquet {} failed: {e}", path.display()),
            })?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| {
                DataError::Internal {
                    reason: format!("parquet metadata {} failed: {e}", path.display()),
                }
            })?;
            if builder.metadata().file_metadata().num_rows() == 0 {
                return Ok(FileReadOutcome::Chunk(FileSparseChunk {
                    cells: Vec::new(),
                    col_vals: vec![Vec::new(); n_val],
                    col_valid: vec![Vec::new(); n_val],
                }));
            }
            let schema = builder.schema().clone();
            let parquet_schema = builder.parquet_schema().clone();

            // Resolve symbol column
            let Some(sym_idx) = sym_col_candidates
                .iter()
                .find_map(|c| schema.index_of(c).ok())
            else {
                return Ok(FileReadOutcome::Fallback);
            };
            // Resolve date column (either in file schema or from Hive partition path)
            let date_idx = date_col_candidates
                .iter()
                .find_map(|c| schema.index_of(c).ok());
            let hive_did: Option<usize> = if date_idx.is_none() {
                let Some(ymd) = date_col_candidates
                    .iter()
                    .find_map(|c| extract_hive_partition_ymd(path, c))
                else {
                    return Ok(FileReadOutcome::Fallback);
                };
                match u_dts_ymd.binary_search(&ymd) {
                    Ok(pos) => Some(pos),
                    Err(_) => {
                        return Ok(FileReadOutcome::Chunk(FileSparseChunk {
                            cells: Vec::new(),
                            col_vals: vec![Vec::new(); n_val],
                            col_valid: vec![Vec::new(); n_val],
                        }));
                    }
                }
            } else {
                None
            };

            // Resolve value columns; if any missing or non-numeric, signal fallback
            let mut val_schema_indices: Vec<usize> = Vec::with_capacity(n_val);
            for vc in val_cols {
                let Ok(idx) = schema.index_of(vc) else {
                    return Ok(FileReadOutcome::Fallback);
                };
                if !is_numeric_or_bool_dtype(schema.field(idx).data_type()) {
                    return Ok(FileReadOutcome::Fallback);
                }
                val_schema_indices.push(idx);
            }

            // Build Parquet ProjectionMask for ONLY needed columns
            let mut proj_roots: Vec<usize> = Vec::with_capacity(2 + n_val);
            proj_roots.push(sym_idx);
            if let Some(di) = date_idx {
                proj_roots.push(di);
            }
            for &vi in &val_schema_indices {
                if !proj_roots.contains(&vi) {
                    proj_roots.push(vi);
                }
            }
            proj_roots.sort_unstable();
            proj_roots.dedup();
            let proj_sym = proj_roots
                .binary_search(&sym_idx)
                .expect("sym in proj_roots");
            let proj_date =
                date_idx.map(|di| proj_roots.binary_search(&di).expect("date in proj_roots"));
            let proj_vals: Vec<usize> = val_schema_indices
                .iter()
                .map(|vi| proj_roots.binary_search(vi).expect("val in proj_roots"))
                .collect();

            let mask = ProjectionMask::roots(&parquet_schema, proj_roots);
            let reader = builder
                .with_projection(mask)
                .with_batch_size(65_536)
                .build()
                .map_err(|e| DataError::Internal {
                    reason: format!("build parquet reader {} failed: {e}", path.display()),
                })?;

            let mut cells: Vec<u32> = Vec::new();
            let mut col_vals: Vec<Vec<f64>> = vec![Vec::new(); n_val];
            let mut col_valid: Vec<Vec<u8>> = vec![Vec::new(); n_val];

            // Cache last date value within batch (Hive daily files have constant date per file!)
            let mut last_raw_i64: i64 = i64::MIN;
            let mut last_did: Option<usize> = None;

            for batch_res in reader {
                let batch = batch_res.map_err(|e| DataError::Internal {
                    reason: format!("read parquet batch {} failed: {e}", path.display()),
                })?;
                let nrows = batch.num_rows();
                if nrows == 0 {
                    continue;
                }
                let sym_arr = batch.column(proj_sym).as_ref();
                let date_arr = proj_date.map(|pi| batch.column(pi).as_ref());
                let val_arrs: Vec<&dyn Array> = proj_vals
                    .iter()
                    .map(|&pi| batch.column(pi).as_ref())
                    .collect();

                for r in 0..nrows {
                    let Some(sym_str) = read_str_at(sym_arr, r) else {
                        continue;
                    };
                    let Some(&sid) = sym_map.get(sym_str) else {
                        continue;
                    };
                    let did = if let Some(hd) = hive_did {
                        hd
                    } else {
                        let d_arr = date_arr.expect("date_arr present");
                        if d_arr.is_null(r) {
                            continue;
                        }
                        let resolved = if let Some(a) = d_arr.as_any().downcast_ref::<Int64Array>()
                        {
                            let v = a.value(r);
                            if v == last_raw_i64 {
                                last_did
                            } else {
                                last_raw_i64 = v;
                                last_did = u_dts_ymd.binary_search(&v).ok();
                                last_did
                            }
                        } else if let Some(a) = d_arr.as_any().downcast_ref::<Int32Array>() {
                            let v = i64::from(a.value(r));
                            if v == last_raw_i64 {
                                last_did
                            } else {
                                last_raw_i64 = v;
                                last_did = u_dts_ymd.binary_search(&v).ok();
                                last_did
                            }
                        } else if let Some(a) = d_arr.as_any().downcast_ref::<Date32Array>() {
                            let v = a.value(r);
                            let key = i64::from(v) ^ (1i64 << 62);
                            if key == last_raw_i64 {
                                last_did
                            } else {
                                last_raw_i64 = key;
                                last_did = u_dts_i32.binary_search(&v).ok();
                                last_did
                            }
                        } else if let Some(s) = read_str_at(d_arr, r) {
                            if let Some(ymd) = parse_date_str_to_ymd(s) {
                                if ymd == last_raw_i64 {
                                    last_did
                                } else {
                                    last_raw_i64 = ymd;
                                    last_did = u_dts_ymd.binary_search(&ymd).ok();
                                    last_did
                                }
                            } else {
                                None
                            }
                        } else {
                            return Ok(FileReadOutcome::Fallback);
                        };
                        let Some(d_pos) = resolved else {
                            continue;
                        };
                        d_pos
                    };
                    let cell = (sid as usize * n_d + did) as u32;
                    cells.push(cell);
                    for c in 0..n_val {
                        match read_f64_at(val_arrs[c], r) {
                            Some(v) => {
                                col_vals[c].push(v);
                                col_valid[c].push(1u8);
                            }
                            None => {
                                col_vals[c].push(f64::NAN);
                                col_valid[c].push(0u8);
                            }
                        }
                    }
                }
            }
            Ok(FileReadOutcome::Chunk(FileSparseChunk {
                cells,
                col_vals,
                col_valid,
            }))
        })
        .collect();

    let outcomes = outcomes?;
    let mut chunks: Vec<FileSparseChunk> = Vec::with_capacity(outcomes.len());
    for o in outcomes {
        match o {
            FileReadOutcome::Fallback => return Ok(None),
            FileReadOutcome::Chunk(ch) => chunks.push(ch),
        }
    }

    // Scatter & gather each value column in parallel (each column merges chunks in exact file order)
    let grid_len = sentinel + 1;
    let h = l_idx.len();
    let results: Vec<DenseJoinColumn> = (0..n_val)
        .into_par_iter()
        .map(|c| {
            let mut val_grid = vec![f64::NAN; grid_len];
            let mut valid_grid = vec![0u8; grid_len];
            for ch in &chunks {
                let cs = &ch.cells;
                let vs = &ch.col_vals[c];
                let ms = &ch.col_valid[c];
                for i in 0..cs.len() {
                    let cell = cs[i] as usize;
                    val_grid[cell] = vs[i];
                    valid_grid[cell] = ms[i];
                }
            }
            let mut out_vals = vec![0.0_f64; h];
            let mut out_valid = vec![0u8; h];
            if h >= 131_072 {
                out_vals
                    .par_chunks_mut(65_536)
                    .zip(out_valid.par_chunks_mut(65_536))
                    .zip(l_idx.par_chunks(65_536))
                    .for_each(|((ov, om), li)| {
                        for j in 0..li.len() {
                            let idx = li[j] as usize;
                            ov[j] = val_grid[idx];
                            om[j] = valid_grid[idx];
                        }
                    });
            } else {
                for j in 0..h {
                    let idx = l_idx[j] as usize;
                    out_vals[j] = val_grid[idx];
                    out_valid[j] = valid_grid[idx];
                }
            }
            DenseJoinColumn {
                name: val_cols[c].clone(),
                values: out_vals,
                valid: out_valid,
            }
        })
        .collect();

    Ok(Some(results))
}

/// Rayon-parallel dense 2D `IntervalJoin`: paints `[i0, i1)` intervals onto a
/// `(n_s, n_d)` bool grid and gathers `l_idx` into `f64` (`0.0` / `1.0`).
pub fn pit_interval_join_dense(
    n_s: usize,
    n_d: usize,
    l_idx: &[i64],
    iv_sids: &[u32],
    iv_i0s: &[i64],
    iv_i1s: &[i64],
) -> Result<Vec<f64>, DataError> {
    let sentinel = n_s.checked_mul(n_d).ok_or_else(|| DataError::Internal {
        reason: "pit_interval_join_dense grid overflow".to_string(),
    })?;
    let mut flat = vec![0u8; sentinel + 1];
    for ((&sid, &i0), &i1) in iv_sids.iter().zip(iv_i0s.iter()).zip(iv_i1s.iter()) {
        let s = sid as usize;
        if s < n_s && i0 < i1 {
            let lo = (i0.max(0) as usize).min(n_d);
            let hi = (i1.max(0) as usize).min(n_d);
            if lo < hi {
                let row_off = s * n_d;
                flat[row_off + lo..row_off + hi].fill(1u8);
            }
        }
    }
    let h = l_idx.len();
    let mut out = vec![0.0_f64; h];
    if h >= 131_072 {
        out.par_chunks_mut(65_536)
            .zip(l_idx.par_chunks(65_536))
            .for_each(|(dst, li)| {
                for j in 0..li.len() {
                    dst[j] = if flat[li[j] as usize] != 0 { 1.0 } else { 0.0 };
                }
            });
    } else {
        for j in 0..h {
            out[j] = if flat[l_idx[j] as usize] != 0 {
                1.0
            } else {
                0.0
            };
        }
    }
    Ok(out)
}

/// Rayon-parallel dense 2D `EventCountJoin`: computes trailing `window_td`
/// trading-day event counts over a compact `[lo_bound..=hi_bound]` window and
/// gathers `l_idx` into `f64`.
pub fn pit_event_count_join_dense(
    n_s: usize,
    n_d: usize,
    l_idx: &[i64],
    ev_sids: &[u32],
    ev_pos: &[i64],
    d_pos: &[i64],
    window_td: usize,
) -> Result<Vec<f64>, DataError> {
    let h = l_idx.len();
    if n_s == 0 || n_d == 0 || window_td == 0 || ev_sids.is_empty() {
        return Ok(vec![0.0_f64; h]);
    }
    let sentinel = n_s.checked_mul(n_d).ok_or_else(|| DataError::Internal {
        reason: "pit_event_count_join_dense grid overflow".to_string(),
    })?;
    let min_d_pos = d_pos[0];
    let max_d_pos = d_pos[n_d - 1];
    let w_i64 = window_td as i64;
    let lo_bound = min_d_pos - w_i64 + 1;
    let hi_bound = max_d_pos;
    if hi_bound < lo_bound {
        return Ok(vec![0.0_f64; h]);
    }
    let width = (hi_bound - lo_bound + 2) as usize;
    let work_cells = n_s.checked_mul(width).ok_or_else(|| DataError::Internal {
        reason: "pit_event_count_join_dense window buffer overflow".to_string(),
    })?;
    if work_cells > 50_000_000 {
        return Err(DataError::Internal {
            reason: format!("event count dense window {work_cells} exceeds 50M cell guard"),
        });
    }

    let mut cnt = vec![0i32; work_cells];
    for (&sid, &pos) in ev_sids.iter().zip(ev_pos.iter()) {
        if (sid as usize) < n_s && pos >= lo_bound && pos <= hi_bound {
            let col = (pos - lo_bound + 1) as usize;
            cnt[(sid as usize) * width + col] += 1;
        }
    }

    let hi_cols: Vec<usize> = d_pos
        .iter()
        .map(|&dp| ((dp - lo_bound + 1).clamp(0, (width - 1) as i64)) as usize)
        .collect();
    let lo_cols: Vec<usize> = d_pos
        .iter()
        .map(|&dp| ((dp - w_i64 - lo_bound + 1).max(0).min((width - 1) as i64)) as usize)
        .collect();

    let mut flat = vec![0.0_f64; sentinel + 1];
    flat[..sentinel]
        .par_chunks_mut(n_d)
        .zip(cnt.par_chunks_mut(width))
        .for_each(|(out_row, cnt_row)| {
            let mut acc = 0i32;
            for v in cnt_row.iter_mut() {
                acc += *v;
                *v = acc;
            }
            for d in 0..n_d {
                out_row[d] = f64::from(cnt_row[hi_cols[d]] - cnt_row[lo_cols[d]]);
            }
        });

    let mut out = vec![0.0_f64; h];
    if h >= 131_072 {
        out.par_chunks_mut(65_536)
            .zip(l_idx.par_chunks(65_536))
            .for_each(|(dst, li)| {
                for j in 0..li.len() {
                    dst[j] = flat[li[j] as usize];
                }
            });
    } else {
        for j in 0..h {
            out[j] = flat[l_idx[j] as usize];
        }
    }
    Ok(out)
}
