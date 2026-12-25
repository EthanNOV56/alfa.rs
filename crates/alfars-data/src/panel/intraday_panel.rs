//! Exchange-agnostic multi-symbol intraday L2 bar panel built on L0b
//! `alfars_contracts::{SessionSegment, IntradayBarAxis, L2BarTensorView}` (L1).
//!
//! Zero hardcoded bar intervals (`3s`), depth levels (`10`), or exchange/vendor schemas:
//! depth `L >= 1` is auto-detected from standard Parquet columns (`bid_p_1..L`, `bid_v_1..L`,
//! `ask_p_1..L`, `ask_v_1..L`), RowGroups are Footer-pruned by key via
//! [`crate::storage::parquet_rg`], and [`IntradayBarPanel::resample`] never crosses session
//! boundaries.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use alfars_contracts::{IntradayBarAxis, L2BarTensorView, SessionSegment};
use arrow::array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, StringArray, UInt16Array,
    UInt32Array,
};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;

use crate::DataError;
use crate::storage::parquet_rg::{
    inspect_parquet_row_group_keys, read_parquet_file_metadata_kv, read_parquet_row_groups_by_keys,
};

/// Standard Parquet file-level metadata key storing `bar_interval_ms` (u32 decimal string).
pub const META_BAR_INTERVAL_MS: &str = "alfars.bar_interval_ms";
/// Standard Parquet file-level metadata key storing `Vec<SessionSegment>` as JSON.
pub const META_SESSION_SEGMENTS: &str = "alfars.session_segments";

/// Contiguous multi-symbol L2 intraday bar panel aligned to a shared [`IntradayBarAxis`].
#[derive(Debug, Clone, PartialEq)]
pub struct IntradayBarPanel {
    axis: IntradayBarAxis,
    symbols: Vec<String>,
    symbol_index: HashMap<String, usize>,
    n_levels: usize,
    bid_prices: Vec<f64>,
    bid_vols: Vec<f64>,
    ask_prices: Vec<f64>,
    ask_vols: Vec<f64>,
    mid: Vec<f64>,
    last: Vec<f64>,
    trade_vol: Vec<f64>,
    trade_notional: Option<Vec<f64>>,
    buy_vol: Option<Vec<f64>>,
    sell_vol: Option<Vec<f64>>,
}

/// Owned input buffers for constructing an [`IntradayBarPanel`] directly.
#[derive(Debug, Clone)]
pub struct IntradayBarPanelBuffers {
    pub bid_prices: Vec<f64>,
    pub bid_vols: Vec<f64>,
    pub ask_prices: Vec<f64>,
    pub ask_vols: Vec<f64>,
    pub mid: Vec<f64>,
    pub last: Vec<f64>,
    pub trade_vol: Vec<f64>,
    pub trade_notional: Option<Vec<f64>>,
    pub buy_vol: Option<Vec<f64>>,
    pub sell_vol: Option<Vec<f64>>,
}

impl IntradayBarPanel {
    /// Validate and construct an [`IntradayBarPanel`] from pre-aligned contiguous buffers.
    pub fn try_new(
        axis: IntradayBarAxis,
        symbols: Vec<String>,
        n_levels: usize,
        bufs: IntradayBarPanelBuffers,
    ) -> Result<Self, DataError> {
        let n_syms = symbols.len();
        let n_bars = axis.n_bars();
        if n_syms == 0 {
            return Err(DataError::Contract {
                detail: "IntradayBarPanel requires at least one symbol".into(),
            });
        }
        if n_levels == 0 {
            return Err(DataError::Contract {
                detail: "IntradayBarPanel requires n_levels >= 1".into(),
            });
        }
        let mut symbol_index = HashMap::with_capacity(n_syms);
        for (idx, sym) in symbols.iter().enumerate() {
            if symbol_index.insert(sym.clone(), idx).is_some() {
                return Err(DataError::Contract {
                    detail: format!("duplicate symbol {sym:?} in IntradayBarPanel"),
                });
            }
        }
        let bar_total = n_syms
            .checked_mul(n_bars)
            .ok_or_else(|| DataError::Contract {
                detail: "n_symbols * n_bars overflows usize".into(),
            })?;
        let l2_total = bar_total
            .checked_mul(n_levels)
            .ok_or_else(|| DataError::Contract {
                detail: "n_symbols * n_bars * n_levels overflows usize".into(),
            })?;
        if bufs.bid_prices.len() != l2_total
            || bufs.bid_vols.len() != l2_total
            || bufs.ask_prices.len() != l2_total
            || bufs.ask_vols.len() != l2_total
            || bufs.mid.len() != bar_total
            || bufs.last.len() != bar_total
            || bufs.trade_vol.len() != bar_total
        {
            return Err(DataError::Contract {
                detail: format!(
                    "IntradayBarPanel buffer length mismatch (expected bar_total={bar_total}, l2_total={l2_total})"
                ),
            });
        }
        if let Some(ref tn) = bufs.trade_notional
            && tn.len() != bar_total
        {
            return Err(DataError::Contract {
                detail: format!(
                    "IntradayBarPanel trade_notional length ({}) != {bar_total}",
                    tn.len()
                ),
            });
        }
        if let Some(ref bv) = bufs.buy_vol
            && bv.len() != bar_total
        {
            return Err(DataError::Contract {
                detail: format!(
                    "IntradayBarPanel buy_vol length ({}) != {bar_total}",
                    bv.len()
                ),
            });
        }
        if let Some(ref sv) = bufs.sell_vol
            && sv.len() != bar_total
        {
            return Err(DataError::Contract {
                detail: format!(
                    "IntradayBarPanel sell_vol length ({}) != {bar_total}",
                    sv.len()
                ),
            });
        }

        let panel = Self {
            axis,
            symbols,
            symbol_index,
            n_levels,
            bid_prices: bufs.bid_prices,
            bid_vols: bufs.bid_vols,
            ask_prices: bufs.ask_prices,
            ask_vols: bufs.ask_vols,
            mid: bufs.mid,
            last: bufs.last,
            trade_vol: bufs.trade_vol,
            trade_notional: bufs.trade_notional,
            buy_vol: bufs.buy_vol,
            sell_vol: bufs.sell_vol,
        };
        for s in 0..n_syms {
            if let Some(view) = panel.symbol_view(s) {
                view.validate().map_err(|e| DataError::Contract {
                    detail: format!("symbol {:?}: {e}", panel.symbols[s]),
                })?;
            }
        }
        Ok(panel)
    }

    /// Shared intraday bar axis.
    pub fn axis(&self) -> &IntradayBarAxis {
        &self.axis
    }

    /// Ordered symbols in this panel.
    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }

    /// Number of symbols in this panel.
    pub fn n_symbols(&self) -> usize {
        self.symbols.len()
    }

    /// Number of bars per symbol.
    pub fn n_bars(&self) -> usize {
        self.axis.n_bars()
    }

    /// Number of order-book depth levels (`>= 1`).
    pub fn n_levels(&self) -> usize {
        self.n_levels
    }

    /// Lookup symbol ordinal by name.
    pub fn symbol_index(&self, symbol: &str) -> Option<usize> {
        self.symbol_index.get(symbol).copied()
    }

    /// Zero-copy [`L2BarTensorView`] for symbol ordinal `symbol_idx`.
    pub fn symbol_view(&self, symbol_idx: usize) -> Option<L2BarTensorView<'_>> {
        if symbol_idx >= self.symbols.len() {
            return None;
        }
        let n_bars = self.axis.n_bars();
        let b_lo = symbol_idx * n_bars;
        let b_hi = b_lo + n_bars;
        let l2_stride = n_bars * self.n_levels;
        let l_lo = symbol_idx * l2_stride;
        let l_hi = l_lo + l2_stride;
        Some(L2BarTensorView {
            axis: &self.axis,
            n_levels: self.n_levels,
            bid_prices: &self.bid_prices[l_lo..l_hi],
            bid_vols: &self.bid_vols[l_lo..l_hi],
            ask_prices: &self.ask_prices[l_lo..l_hi],
            ask_vols: &self.ask_vols[l_lo..l_hi],
            mid: &self.mid[b_lo..b_hi],
            last: &self.last[b_lo..b_hi],
            trade_vol: &self.trade_vol[b_lo..b_hi],
            buy_vol: self.buy_vol.as_deref().map(|v| &v[b_lo..b_hi]),
            sell_vol: self.sell_vol.as_deref().map(|v| &v[b_lo..b_hi]),
        })
    }

    /// Zero-copy [`L2BarTensorView`] looked up by symbol string.
    pub fn symbol_view_by_name(&self, symbol: &str) -> Option<L2BarTensorView<'_>> {
        self.symbol_index(symbol)
            .and_then(|idx| self.symbol_view(idx))
    }

    /// Optional per-bar trade notional slice for symbol ordinal `symbol_idx`.
    pub fn trade_notional(&self, symbol_idx: usize) -> Option<&[f64]> {
        let tn = self.trade_notional.as_deref()?;
        if symbol_idx >= self.symbols.len() {
            return None;
        }
        let n_bars = self.axis.n_bars();
        let lo = symbol_idx * n_bars;
        Some(&tn[lo..lo + n_bars])
    }

    /// Load an [`IntradayBarPanel`] from a standard Parquet v2 RowGroup-per-key file, reading
    /// ONLY the requested `symbols` RowGroups via Footer statistics (`symbols = None` loads all
    /// keys discovered in the Footer).
    ///
    /// Automatically detects depth `n_levels >= 1` from `bid_p_1..L` / `bid_v_1..L` /
    /// `ask_p_1..L` / `ask_v_1..L`. If `axis_override` is `None`, reconstructs the
    /// [`IntradayBarAxis`] from Parquet metadata (`alfars.bar_interval_ms`,
    /// `alfars.session_segments`) or from the distinct `(session_id, bar_ts_ms)` bars present.
    pub fn from_parquet_rg(
        path: &Path,
        key_column: &str,
        symbols: Option<&[&str]>,
        axis_override: Option<IntradayBarAxis>,
    ) -> Result<Self, DataError> {
        let target_symbols: Vec<String> = match symbols {
            Some(requested) => {
                if requested.is_empty() {
                    return Err(DataError::Contract {
                        detail: "IntradayBarPanel::from_parquet_rg requires non-empty symbols slice when Some".into(),
                    });
                }
                let mut seen = HashMap::new();
                let mut dedup = Vec::with_capacity(requested.len());
                for &s in requested {
                    if seen.insert(s, ()).is_none() {
                        dedup.push(s.to_string());
                    }
                }
                dedup
            }
            None => {
                let infos = inspect_parquet_row_group_keys(path, key_column)?;
                let mut keys: Vec<String> = Vec::with_capacity(infos.len());
                for info in infos {
                    if let Some(k) = info.min_key
                        && info.is_exact_key
                        && !keys.contains(&k)
                    {
                        keys.push(k);
                    }
                }
                if keys.is_empty() {
                    return Err(DataError::Storage {
                        stage: "intraday_panel".into(),
                        reason: format!(
                            "no exact RowGroup keys found in {} for column {key_column:?}",
                            path.display()
                        ),
                    });
                }
                keys
            }
        };

        let key_refs: Vec<&str> = target_symbols.iter().map(String::as_str).collect();
        let batches = read_parquet_row_groups_by_keys(path, key_column, &key_refs, None)?;
        if batches.is_empty() {
            return Err(DataError::Storage {
                stage: "intraday_panel".into(),
                reason: format!(
                    "no matching RowGroups found for {:?} in {}",
                    target_symbols,
                    path.display()
                ),
            });
        }

        let schema = batches[0].schema();
        let n_levels = detect_l2_levels(&schema)?;
        let axis = match axis_override {
            Some(ax) => ax,
            None => infer_axis_from_parquet(path, &batches)?,
        };

        assemble_panel_from_batches(key_column, &target_symbols, axis, n_levels, &batches)
    }

    /// Strictly session-safe downsampling by integer factor `dt_mult >= 1`.
    ///
    /// Processes each contiguous [`SessionSegment`] independently (`n'_s = floor(n_s / dt_mult)`),
    /// never combining bars across lunch breaks or session boundaries:
    /// - Book state & prices (`bid_prices`, `bid_vols`, `ask_prices`, `ask_vols`, `mid`, `last`):
    ///   take **last** bar of each bucket;
    /// - Flow volumes (`trade_vol`, `trade_notional`, `buy_vol`, `sell_vol`):
    ///   take **sum** across each bucket.
    pub fn resample(&self, dt_mult: usize) -> Result<Self, DataError> {
        if dt_mult == 0 {
            return Err(DataError::Contract {
                detail: "IntradayBarPanel::resample requires dt_mult >= 1".into(),
            });
        }
        if dt_mult == 1 {
            return Ok(self.clone());
        }
        let dt_mult_u32 = u32::try_from(dt_mult).map_err(|_| DataError::Contract {
            detail: format!("dt_mult {dt_mult} overflows u32"),
        })?;
        let new_interval_ms = self
            .axis
            .bar_interval_ms
            .checked_mul(dt_mult_u32)
            .ok_or_else(|| DataError::Contract {
                detail: "resampled bar_interval_ms overflows u32".into(),
            })?;

        let ranges = self.axis.session_ranges();
        let mut bucket_spans: Vec<(usize, usize)> = Vec::new();
        let mut new_ts_ms: Vec<u32> = Vec::new();
        let mut new_sids: Vec<u16> = Vec::new();
        let mut kept_segment_ids: Vec<u16> = Vec::new();

        for (sid, seg_start, seg_end) in ranges {
            let seg_len = seg_end.saturating_sub(seg_start);
            let n_buckets = seg_len / dt_mult;
            if n_buckets == 0 {
                continue;
            }
            kept_segment_ids.push(sid);
            for b in 0..n_buckets {
                let src_lo = seg_start + b * dt_mult;
                let src_hi = src_lo + dt_mult;
                bucket_spans.push((src_lo, src_hi));
                new_ts_ms.push(self.axis.bar_ts_ms[src_lo]);
                new_sids.push(sid);
            }
        }
        if bucket_spans.is_empty() {
            return Err(DataError::Contract {
                detail: format!(
                    "IntradayBarPanel::resample(dt_mult={dt_mult}) yields 0 bars across all sessions"
                ),
            });
        }

        let new_segments: Vec<SessionSegment> = self
            .axis
            .segments
            .iter()
            .copied()
            .filter(|seg| kept_segment_ids.contains(&seg.session_id))
            .collect();
        let new_axis = IntradayBarAxis::try_new(new_interval_ms, new_segments, new_ts_ms, new_sids)
            .map_err(|e| DataError::Contract {
                detail: format!("resampled axis invalid: {e}"),
            })?;

        let n_syms = self.symbols.len();
        let old_bars = self.axis.n_bars();
        let new_bars = new_axis.n_bars();
        let l = self.n_levels;

        let mut bid_prices = vec![0.0_f64; n_syms * new_bars * l];
        let mut bid_vols = vec![0.0_f64; n_syms * new_bars * l];
        let mut ask_prices = vec![0.0_f64; n_syms * new_bars * l];
        let mut ask_vols = vec![0.0_f64; n_syms * new_bars * l];
        let mut mid = vec![0.0_f64; n_syms * new_bars];
        let mut last = vec![0.0_f64; n_syms * new_bars];
        let mut trade_vol = vec![0.0_f64; n_syms * new_bars];
        let mut trade_notional = self
            .trade_notional
            .as_ref()
            .map(|_| vec![0.0_f64; n_syms * new_bars]);
        let mut buy_vol = self
            .buy_vol
            .as_ref()
            .map(|_| vec![0.0_f64; n_syms * new_bars]);
        let mut sell_vol = self
            .sell_vol
            .as_ref()
            .map(|_| vec![0.0_f64; n_syms * new_bars]);

        for s in 0..n_syms {
            let old_b_off = s * old_bars;
            let new_b_off = s * new_bars;
            let old_l_off = old_b_off * l;
            let new_l_off = new_b_off * l;

            for (nb, &(src_lo, src_hi)) in bucket_spans.iter().enumerate() {
                let last_src = src_hi - 1;
                let dst_b = new_b_off + nb;
                let dst_l = new_l_off + nb * l;
                let src_l = old_l_off + last_src * l;

                bid_prices[dst_l..dst_l + l].copy_from_slice(&self.bid_prices[src_l..src_l + l]);
                bid_vols[dst_l..dst_l + l].copy_from_slice(&self.bid_vols[src_l..src_l + l]);
                ask_prices[dst_l..dst_l + l].copy_from_slice(&self.ask_prices[src_l..src_l + l]);
                ask_vols[dst_l..dst_l + l].copy_from_slice(&self.ask_vols[src_l..src_l + l]);
                mid[dst_b] = self.mid[old_b_off + last_src];
                last[dst_b] = self.last[old_b_off + last_src];

                let mut sum_tv = 0.0_f64;
                let mut sum_tn = 0.0_f64;
                let mut sum_bv = 0.0_f64;
                let mut sum_sv = 0.0_f64;
                for r in src_lo..src_hi {
                    let sr = old_b_off + r;
                    sum_tv += self.trade_vol[sr];
                    if let Some(ref src_tn) = self.trade_notional {
                        sum_tn += src_tn[sr];
                    }
                    if let Some(ref src_bv) = self.buy_vol {
                        sum_bv += src_bv[sr];
                    }
                    if let Some(ref src_sv) = self.sell_vol {
                        sum_sv += src_sv[sr];
                    }
                }
                trade_vol[dst_b] = sum_tv;
                if let Some(ref mut dst_tn) = trade_notional {
                    dst_tn[dst_b] = sum_tn;
                }
                if let Some(ref mut dst_bv) = buy_vol {
                    dst_bv[dst_b] = sum_bv;
                }
                if let Some(ref mut dst_sv) = sell_vol {
                    dst_sv[dst_b] = sum_sv;
                }
            }
        }

        Self::try_new(
            new_axis,
            self.symbols.clone(),
            self.n_levels,
            IntradayBarPanelBuffers {
                bid_prices,
                bid_vols,
                ask_prices,
                ask_vols,
                mid,
                last,
                trade_vol,
                trade_notional,
                buy_vol,
                sell_vol,
            },
        )
    }

    /// Bounded-memory symbol-chunked reader over a RowGroup-per-key Parquet file.
    ///
    /// Discovers target keys from the Parquet Footer, reads at most `chunk_size` symbols per
    /// batch (via Footer RowGroup pruning), and invokes `on_chunk(panel)`. Returns total symbols
    /// streamed.
    pub fn stream_symbol_chunks<F>(
        path: &Path,
        key_column: &str,
        symbols: Option<&[&str]>,
        chunk_size: usize,
        axis_override: Option<IntradayBarAxis>,
        mut on_chunk: F,
    ) -> Result<usize, DataError>
    where
        F: FnMut(IntradayBarPanel) -> Result<(), DataError>,
    {
        if chunk_size == 0 {
            return Err(DataError::Contract {
                detail: "IntradayBarPanel::stream_symbol_chunks requires chunk_size >= 1".into(),
            });
        }
        let all_keys: Vec<String> = match symbols {
            Some(req) => req.iter().map(|s| (*s).to_string()).collect(),
            None => {
                let infos = inspect_parquet_row_group_keys(path, key_column)?;
                let mut ks = Vec::with_capacity(infos.len());
                for info in infos {
                    if info.is_exact_key
                        && let Some(k) = info.min_key
                        && !ks.contains(&k)
                    {
                        ks.push(k);
                    }
                }
                ks
            }
        };
        let mut total = 0usize;
        for chunk in all_keys.chunks(chunk_size) {
            let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            let panel =
                Self::from_parquet_rg(path, key_column, Some(&refs), axis_override.clone())?;
            total += panel.n_symbols();
            on_chunk(panel)?;
        }
        Ok(total)
    }
}

fn detect_l2_levels(schema: &SchemaRef) -> Result<usize, DataError> {
    let mut level = 0usize;
    loop {
        let next = level + 1;
        let has_bp = schema.index_of(&format!("bid_p_{next}")).is_ok();
        let has_bv = schema.index_of(&format!("bid_v_{next}")).is_ok();
        let has_ap = schema.index_of(&format!("ask_p_{next}")).is_ok();
        let has_av = schema.index_of(&format!("ask_v_{next}")).is_ok();
        if has_bp && has_bv && has_ap && has_av {
            level = next;
        } else if !has_bp && !has_bv && !has_ap && !has_av {
            break;
        } else {
            return Err(DataError::Contract {
                detail: format!(
                    "incomplete L2 depth columns at level {next} (expected bid_p_{next}, bid_v_{next}, ask_p_{next}, ask_v_{next})"
                ),
            });
        }
    }
    if level == 0 {
        return Err(DataError::Contract {
            detail: "Parquet L2 schema missing bid_p_1/bid_v_1/ask_p_1/ask_v_1 columns".into(),
        });
    }
    Ok(level)
}

fn extract_u32_col(batch: &RecordBatch, name: &str) -> Result<Vec<u32>, DataError> {
    let idx = batch
        .schema()
        .index_of(name)
        .map_err(|_| DataError::Contract {
            detail: format!("missing required column {name:?} in L2 Parquet batch"),
        })?;
    let col = batch.column(idx);
    if let Some(arr) = col.as_any().downcast_ref::<UInt32Array>() {
        return Ok((0..arr.len()).map(|i| arr.value(i)).collect());
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        return (0..arr.len())
            .map(|i| {
                u32::try_from(arr.value(i)).map_err(|_| DataError::Contract {
                    detail: format!("column {name:?} value {} out of u32 range", arr.value(i)),
                })
            })
            .collect();
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
        return (0..arr.len())
            .map(|i| {
                u32::try_from(arr.value(i)).map_err(|_| DataError::Contract {
                    detail: format!("column {name:?} value {} out of u32 range", arr.value(i)),
                })
            })
            .collect();
    }
    Err(DataError::Contract {
        detail: format!(
            "column {name:?} has unsupported integer type {:?}",
            col.data_type()
        ),
    })
}

fn extract_u16_col(batch: &RecordBatch, name: &str) -> Result<Vec<u16>, DataError> {
    let idx = batch
        .schema()
        .index_of(name)
        .map_err(|_| DataError::Contract {
            detail: format!("missing required column {name:?} in L2 Parquet batch"),
        })?;
    let col = batch.column(idx);
    if let Some(arr) = col.as_any().downcast_ref::<UInt16Array>() {
        return Ok((0..arr.len()).map(|i| arr.value(i)).collect());
    }
    if let Some(arr) = col.as_any().downcast_ref::<UInt32Array>() {
        return (0..arr.len())
            .map(|i| {
                u16::try_from(arr.value(i)).map_err(|_| DataError::Contract {
                    detail: format!("column {name:?} value {} out of u16 range", arr.value(i)),
                })
            })
            .collect();
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
        return (0..arr.len())
            .map(|i| {
                u16::try_from(arr.value(i)).map_err(|_| DataError::Contract {
                    detail: format!("column {name:?} value {} out of u16 range", arr.value(i)),
                })
            })
            .collect();
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        return (0..arr.len())
            .map(|i| {
                u16::try_from(arr.value(i)).map_err(|_| DataError::Contract {
                    detail: format!("column {name:?} value {} out of u16 range", arr.value(i)),
                })
            })
            .collect();
    }
    Err(DataError::Contract {
        detail: format!(
            "column {name:?} has unsupported integer type {:?}",
            col.data_type()
        ),
    })
}

fn extract_f64_col(batch: &RecordBatch, name: &str) -> Result<Vec<f64>, DataError> {
    let idx = batch
        .schema()
        .index_of(name)
        .map_err(|_| DataError::Contract {
            detail: format!("missing required column {name:?} in L2 Parquet batch"),
        })?;
    let col = batch.column(idx);
    if let Some(arr) = col.as_any().downcast_ref::<Float64Array>() {
        return Ok((0..arr.len())
            .map(|i| if arr.is_null(i) { 0.0 } else { arr.value(i) })
            .collect());
    }
    if let Some(arr) = col.as_any().downcast_ref::<Float32Array>() {
        return Ok((0..arr.len())
            .map(|i| {
                if arr.is_null(i) {
                    0.0
                } else {
                    f64::from(arr.value(i))
                }
            })
            .collect());
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        return Ok((0..arr.len())
            .map(|i| {
                if arr.is_null(i) {
                    0.0
                } else {
                    arr.value(i) as f64
                }
            })
            .collect());
    }
    Err(DataError::Contract {
        detail: format!(
            "column {name:?} has unsupported float type {:?}",
            col.data_type()
        ),
    })
}

fn infer_axis_from_parquet(
    path: &Path,
    batches: &[RecordBatch],
) -> Result<IntradayBarAxis, DataError> {
    let kv = read_parquet_file_metadata_kv(path)?;
    if let (Some(iv_raw), Some(seg_raw)) =
        (kv.get(META_BAR_INTERVAL_MS), kv.get(META_SESSION_SEGMENTS))
    {
        let interval_ms = iv_raw
            .trim()
            .parse::<u32>()
            .map_err(|e| DataError::Contract {
                detail: format!("invalid {META_BAR_INTERVAL_MS} metadata {iv_raw:?}: {e}"),
            })?;
        let segments: Vec<SessionSegment> =
            serde_json::from_str(seg_raw).map_err(|e| DataError::Contract {
                detail: format!("invalid {META_SESSION_SEGMENTS} JSON metadata: {e}"),
            })?;
        return IntradayBarAxis::from_segments(interval_ms, segments).map_err(|e| {
            DataError::Contract {
                detail: format!("invalid Parquet metadata axis: {e}"),
            }
        });
    }

    // Fallback: reconstruct sorted distinct (bar_ts_ms, session_id) axis from observed rows.
    let mut ts_to_sid: BTreeMap<u32, u16> = BTreeMap::new();
    for batch in batches {
        let ts = extract_u32_col(batch, "bar_ts_ms")?;
        let sids = extract_u16_col(batch, "session_id")?;
        for (&t, &sid) in ts.iter().zip(sids.iter()) {
            ts_to_sid.entry(t).or_insert(sid);
        }
    }
    if ts_to_sid.is_empty() {
        return Err(DataError::Contract {
            detail: "cannot infer IntradayBarAxis from empty L2 batches".into(),
        });
    }
    let bar_ts_ms: Vec<u32> = ts_to_sid.keys().copied().collect();
    let session_ids: Vec<u16> = ts_to_sid.values().copied().collect();

    // Infer bar_interval_ms from minimum positive intra-session step (fallback 1000ms for single bar).
    let mut min_step: Option<u32> = None;
    for i in 1..bar_ts_ms.len() {
        if session_ids[i] == session_ids[i - 1] {
            let diff = bar_ts_ms[i].saturating_sub(bar_ts_ms[i - 1]);
            if diff > 0 {
                min_step = Some(min_step.map_or(diff, |cur| cur.min(diff)));
            }
        }
    }
    let bar_interval_ms = min_step.unwrap_or(1_000);

    let mut segments: Vec<SessionSegment> = Vec::new();
    let mut i = 0usize;
    while i < bar_ts_ms.len() {
        let sid = session_ids[i];
        let start_ms = bar_ts_ms[i];
        let mut last_ms = start_ms;
        i += 1;
        while i < bar_ts_ms.len() && session_ids[i] == sid {
            last_ms = bar_ts_ms[i];
            i += 1;
        }
        let end_ms = last_ms.saturating_add(bar_interval_ms);
        let seg = SessionSegment::new(sid, start_ms, end_ms).map_err(|e| DataError::Contract {
            detail: e.to_string(),
        })?;
        segments.push(seg);
    }

    IntradayBarAxis::try_new(bar_interval_ms, segments, bar_ts_ms, session_ids).map_err(|e| {
        DataError::Contract {
            detail: format!("failed to construct inferred IntradayBarAxis: {e}"),
        }
    })
}

fn assemble_panel_from_batches(
    key_column: &str,
    requested_symbols: &[String],
    axis: IntradayBarAxis,
    n_levels: usize,
    batches: &[RecordBatch],
) -> Result<IntradayBarPanel, DataError> {
    let schema = batches[0].schema();
    let has_trade_notional = schema.index_of("trade_notional").is_ok();
    let has_buy_vol = schema.index_of("buy_vol").is_ok();
    let has_sell_vol = schema.index_of("sell_vol").is_ok();

    let n_bars = axis.n_bars();
    let mut ts_pos: HashMap<(u16, u32), usize> = HashMap::with_capacity(n_bars);
    for (idx, (&sid, &ts)) in axis
        .session_ids
        .iter()
        .zip(axis.bar_ts_ms.iter())
        .enumerate()
    {
        ts_pos.insert((sid, ts), idx);
    }

    // Track which requested symbols actually appeared in the returned batches.
    let mut present_order: Vec<String> = Vec::new();
    let mut sym_to_slot: HashMap<String, usize> = HashMap::new();
    for s in requested_symbols {
        sym_to_slot.insert(s.clone(), present_order.len());
        present_order.push(s.clone());
    }

    let n_syms = present_order.len();
    let bar_total = n_syms * n_bars;
    let l2_total = bar_total * n_levels;

    let mut bid_prices = vec![0.0_f64; l2_total];
    let mut bid_vols = vec![0.0_f64; l2_total];
    let mut ask_prices = vec![0.0_f64; l2_total];
    let mut ask_vols = vec![0.0_f64; l2_total];
    let mut mid = vec![0.0_f64; bar_total];
    let mut last = vec![0.0_f64; bar_total];
    let mut trade_vol = vec![0.0_f64; bar_total];
    let mut trade_notional = has_trade_notional.then(|| vec![0.0_f64; bar_total]);
    let mut buy_vol = has_buy_vol.then(|| vec![0.0_f64; bar_total]);
    let mut sell_vol = has_sell_vol.then(|| vec![0.0_f64; bar_total]);
    let mut seen_symbol = vec![false; n_syms];

    for batch in batches {
        let key_idx = batch
            .schema()
            .index_of(key_column)
            .map_err(|_| DataError::Contract {
                detail: format!("missing key_column {key_column:?} in L2 batch"),
            })?;
        let sym_col = batch
            .column(key_idx)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| DataError::Contract {
                detail: format!("key_column {key_column:?} must be Utf8 StringArray"),
            })?;
        let ts_col = extract_u32_col(batch, "bar_ts_ms")?;
        let sid_col = extract_u16_col(batch, "session_id")?;
        let mid_col = extract_f64_col(batch, "mid")?;
        let last_col = extract_f64_col(batch, "last")?;
        let tv_col = extract_f64_col(batch, "trade_vol")?;
        let tn_col = if has_trade_notional {
            Some(extract_f64_col(batch, "trade_notional")?)
        } else {
            None
        };
        let bv_col = if has_buy_vol {
            Some(extract_f64_col(batch, "buy_vol")?)
        } else {
            None
        };
        let sv_col = if has_sell_vol {
            Some(extract_f64_col(batch, "sell_vol")?)
        } else {
            None
        };

        let mut bp_cols = Vec::with_capacity(n_levels);
        let mut bv_l_cols = Vec::with_capacity(n_levels);
        let mut ap_cols = Vec::with_capacity(n_levels);
        let mut av_l_cols = Vec::with_capacity(n_levels);
        for lv in 1..=n_levels {
            bp_cols.push(extract_f64_col(batch, &format!("bid_p_{lv}"))?);
            bv_l_cols.push(extract_f64_col(batch, &format!("bid_v_{lv}"))?);
            ap_cols.push(extract_f64_col(batch, &format!("ask_p_{lv}"))?);
            av_l_cols.push(extract_f64_col(batch, &format!("ask_v_{lv}"))?);
        }

        for r in 0..batch.num_rows() {
            if sym_col.is_null(r) {
                continue;
            }
            let sym = sym_col.value(r);
            let Some(&s_idx) = sym_to_slot.get(sym) else {
                continue;
            };
            let Some(&b_idx) = ts_pos.get(&(sid_col[r], ts_col[r])) else {
                return Err(DataError::Contract {
                    detail: format!(
                        "row bar (session_id={}, bar_ts_ms={}) for symbol {sym:?} is not on IntradayBarAxis",
                        sid_col[r], ts_col[r]
                    ),
                });
            };
            seen_symbol[s_idx] = true;
            let flat_b = s_idx * n_bars + b_idx;
            mid[flat_b] = mid_col[r];
            last[flat_b] = last_col[r];
            trade_vol[flat_b] = tv_col[r];
            if let (Some(dst), Some(src)) = (trade_notional.as_mut(), tn_col.as_ref()) {
                dst[flat_b] = src[r];
            }
            if let (Some(dst), Some(src)) = (buy_vol.as_mut(), bv_col.as_ref()) {
                dst[flat_b] = src[r];
            }
            if let (Some(dst), Some(src)) = (sell_vol.as_mut(), sv_col.as_ref()) {
                dst[flat_b] = src[r];
            }
            let flat_l = flat_b * n_levels;
            for lv in 0..n_levels {
                bid_prices[flat_l + lv] = bp_cols[lv][r];
                bid_vols[flat_l + lv] = bv_l_cols[lv][r];
                ask_prices[flat_l + lv] = ap_cols[lv][r];
                ask_vols[flat_l + lv] = av_l_cols[lv][r];
            }
        }
    }

    // Compact away any requested symbols that had 0 rows in the file.
    if seen_symbol.iter().any(|&present| !present) {
        let kept_indices: Vec<usize> = seen_symbol
            .iter()
            .enumerate()
            .filter_map(|(idx, &p)| p.then_some(idx))
            .collect();
        if kept_indices.is_empty() {
            return Err(DataError::Storage {
                stage: "intraday_panel".into(),
                reason: "none of the requested symbols contained rows".into(),
            });
        }
        let k = kept_indices.len();
        let mut syms_out = Vec::with_capacity(k);
        let mut bp_out = Vec::with_capacity(k * n_bars * n_levels);
        let mut bv_out = Vec::with_capacity(k * n_bars * n_levels);
        let mut ap_out = Vec::with_capacity(k * n_bars * n_levels);
        let mut av_out = Vec::with_capacity(k * n_bars * n_levels);
        let mut mid_out = Vec::with_capacity(k * n_bars);
        let mut last_out = Vec::with_capacity(k * n_bars);
        let mut tv_out = Vec::with_capacity(k * n_bars);
        let mut tn_out = trade_notional
            .as_ref()
            .map(|_| Vec::with_capacity(k * n_bars));
        let mut buy_out = buy_vol.as_ref().map(|_| Vec::with_capacity(k * n_bars));
        let mut sell_out = sell_vol.as_ref().map(|_| Vec::with_capacity(k * n_bars));
        for s in kept_indices {
            syms_out.push(present_order[s].clone());
            let blo = s * n_bars;
            let bhi = blo + n_bars;
            let llo = blo * n_levels;
            let lhi = bhi * n_levels;
            bp_out.extend_from_slice(&bid_prices[llo..lhi]);
            bv_out.extend_from_slice(&bid_vols[llo..lhi]);
            ap_out.extend_from_slice(&ask_prices[llo..lhi]);
            av_out.extend_from_slice(&ask_vols[llo..lhi]);
            mid_out.extend_from_slice(&mid[blo..bhi]);
            last_out.extend_from_slice(&last[blo..bhi]);
            tv_out.extend_from_slice(&trade_vol[blo..bhi]);
            if let (Some(dst), Some(src)) = (tn_out.as_mut(), trade_notional.as_ref()) {
                dst.extend_from_slice(&src[blo..bhi]);
            }
            if let (Some(dst), Some(src)) = (buy_out.as_mut(), buy_vol.as_ref()) {
                dst.extend_from_slice(&src[blo..bhi]);
            }
            if let (Some(dst), Some(src)) = (sell_out.as_mut(), sell_vol.as_ref()) {
                dst.extend_from_slice(&src[blo..bhi]);
            }
        }
        return IntradayBarPanel::try_new(
            axis,
            syms_out,
            n_levels,
            IntradayBarPanelBuffers {
                bid_prices: bp_out,
                bid_vols: bv_out,
                ask_prices: ap_out,
                ask_vols: av_out,
                mid: mid_out,
                last: last_out,
                trade_vol: tv_out,
                trade_notional: tn_out,
                buy_vol: buy_out,
                sell_vol: sell_out,
            },
        );
    }

    IntradayBarPanel::try_new(
        axis,
        present_order,
        n_levels,
        IntradayBarPanelBuffers {
            bid_prices,
            bid_vols,
            ask_prices,
            ask_vols,
            mid,
            last,
            trade_vol,
            trade_notional,
            buy_vol,
            sell_vol,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::parquet_rg::{KeyedParquetRowGroupWriter, ParquetRowGroupWriterConfig};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    fn write_sample_l2_rg_parquet(path: &Path) -> IntradayBarAxis {
        // Two disjoint sessions: 5 bars in session 0, 4 bars in session 1 (odd count in seg 0
        // specifically tests that resample(2) drops trailing partial bar instead of bridging sessions!).
        let s0 = SessionSegment::new(0, 34_200_000, 34_225_000).unwrap(); // 5 x 5s bars
        let s1 = SessionSegment::new(1, 46_800_000, 46_820_000).unwrap(); // 4 x 5s bars
        let axis = IntradayBarAxis::from_segments(5_000, vec![s0, s1]).unwrap();
        assert_eq!(axis.n_bars(), 9);

        let schema = Arc::new(Schema::new(vec![
            Field::new("symbol", DataType::Utf8, false),
            Field::new("bar_ts_ms", DataType::UInt32, false),
            Field::new("session_id", DataType::UInt16, false),
            Field::new("mid", DataType::Float64, false),
            Field::new("last", DataType::Float64, false),
            Field::new("bid_p_1", DataType::Float64, false),
            Field::new("bid_v_1", DataType::Float64, false),
            Field::new("ask_p_1", DataType::Float64, false),
            Field::new("ask_v_1", DataType::Float64, false),
            Field::new("bid_p_2", DataType::Float64, false),
            Field::new("bid_v_2", DataType::Float64, false),
            Field::new("ask_p_2", DataType::Float64, false),
            Field::new("ask_v_2", DataType::Float64, false),
            Field::new("trade_vol", DataType::Float64, false),
            Field::new("buy_vol", DataType::Float64, false),
            Field::new("sell_vol", DataType::Float64, false),
        ]));

        let seg_json = serde_json::to_string(&axis.segments).unwrap();
        let cfg = ParquetRowGroupWriterConfig::new("symbol")
            .with_metadata(META_BAR_INTERVAL_MS, axis.bar_interval_ms.to_string())
            .with_metadata(META_SESSION_SEGMENTS, seg_json);
        let mut writer =
            KeyedParquetRowGroupWriter::try_new(path, Arc::clone(&schema), &cfg).unwrap();

        for (sym_i, sym) in ["AAA", "BBB", "CCC"].iter().enumerate() {
            let base = (sym_i as f64 + 1.0) * 10.0;
            let n = axis.n_bars();
            let mids: Vec<f64> = (0..n).map(|b| base + b as f64 * 0.1).collect();
            let lasts: Vec<f64> = mids.iter().map(|m| m + 0.01).collect();
            let bp1: Vec<f64> = mids.iter().map(|m| m - 0.02).collect();
            let ap1: Vec<f64> = mids.iter().map(|m| m + 0.02).collect();
            let bp2: Vec<f64> = mids.iter().map(|m| m - 0.04).collect();
            let ap2: Vec<f64> = mids.iter().map(|m| m + 0.04).collect();
            let bv1 = vec![100.0; n];
            let av1 = vec![120.0; n];
            let bv2 = vec![200.0; n];
            let av2 = vec![220.0; n];
            let tvol: Vec<f64> = (0..n).map(|b| (b + 1) as f64 * 10.0).collect();
            let bvol: Vec<f64> = tvol.iter().map(|v| v * 0.6).collect();
            let svol: Vec<f64> = tvol.iter().map(|v| v * 0.4).collect();

            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(vec![*sym; n])),
                    Arc::new(UInt32Array::from(axis.bar_ts_ms.clone())),
                    Arc::new(UInt16Array::from(axis.session_ids.clone())),
                    Arc::new(Float64Array::from(mids)),
                    Arc::new(Float64Array::from(lasts)),
                    Arc::new(Float64Array::from(bp1)),
                    Arc::new(Float64Array::from(bv1)),
                    Arc::new(Float64Array::from(ap1)),
                    Arc::new(Float64Array::from(av1)),
                    Arc::new(Float64Array::from(bp2)),
                    Arc::new(Float64Array::from(bv2)),
                    Arc::new(Float64Array::from(ap2)),
                    Arc::new(Float64Array::from(av2)),
                    Arc::new(Float64Array::from(tvol)),
                    Arc::new(Float64Array::from(bvol)),
                    Arc::new(Float64Array::from(svol)),
                ],
            )
            .unwrap();
            writer.write_key_batch(sym, &batch).unwrap();
        }
        writer.finish().unwrap();
        axis
    }

    #[test]
    fn intraday_panel_loads_pruned_resamples_session_safely_and_streams_chunks() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("day.parquet");
        let axis = write_sample_l2_rg_parquet(&path);

        let panel =
            IntradayBarPanel::from_parquet_rg(&path, "symbol", Some(&["BBB"]), None).unwrap();
        assert_eq!(panel.n_symbols(), 1);
        assert_eq!(panel.n_bars(), 9);
        assert_eq!(panel.n_levels(), 2);
        assert_eq!(panel.axis(), &axis);

        let view = panel.symbol_view_by_name("BBB").unwrap();
        view.validate().unwrap();
        assert!((view.mid[0] - 20.0).abs() < 1e-12);

        // Session-safe resample by 2:
        // seg 0 (5 bars) -> floor(5/2) = 2 buckets ([0,1], [2,3]; bar 4 dropped, never merged into seg 1!)
        // seg 1 (4 bars) -> floor(4/2) = 2 buckets ([5,6], [7,8])
        let resampled = panel.resample(2).unwrap();
        assert_eq!(resampled.axis().bar_interval_ms, 10_000);
        assert_eq!(resampled.n_bars(), 4);
        assert_eq!(
            resampled.axis().session_ranges(),
            vec![(0, 0, 2), (1, 2, 4)]
        );
        let rv = resampled.symbol_view(0).unwrap();
        // Bucket 0 = bars [0, 1]: last mid = mid[1] = 20.1, sum trade_vol = 10 + 20 = 30
        assert!((rv.mid[0] - 20.1).abs() < 1e-12);
        assert!((rv.trade_vol[0] - 30.0).abs() < 1e-12);
        // Bucket 2 = first bucket of seg 1 = bars [5, 6]: last mid = mid[6] = 20.6, sum trade_vol = 60 + 70 = 130
        assert!((rv.mid[2] - 20.6).abs() < 1e-12);
        assert!((rv.trade_vol[2] - 130.0).abs() < 1e-12);

        // Bounded-memory chunked streaming across all 3 symbols with chunk_size=2 -> 2 chunks (2, 1)
        let mut chunk_sizes = Vec::new();
        let total = IntradayBarPanel::stream_symbol_chunks(&path, "symbol", None, 2, None, |p| {
            chunk_sizes.push(p.n_symbols());
            Ok(())
        })
        .unwrap();
        assert_eq!(total, 3);
        assert_eq!(chunk_sizes, vec![2, 1]);
    }
}
