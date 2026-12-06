use super::types::*;

#[derive(Clone)]
pub struct Gateway {
    _private: (),
}

impl Default for Gateway {
    fn default() -> Self {
        Self::new()
    }
}

impl Gateway {
    pub fn new() -> Self {
        Self { _private: () }
    }
}

// ---------------------------------------------------------------------------
// §3.2 Gateway
// ---------------------------------------------------------------------------

impl Gateway {
    pub fn check(
        &self,
        batch: &RawBatch,
        contract: &DataContract,
        calendar: &CalendarFacts,
    ) -> GateOutcome {
        let mut marks = Vec::new();
        let mut violations = 0usize;
        let mut total = 0usize;
        let rows: Vec<CleanRow> = match &batch.rows {
            RawRows::Text(raw) => raw
                .iter()
                .map(|r| {
                    let mut fields = Vec::new();
                    let mut missing = None;
                    for spec in &contract.fields {
                        total += 1;
                        let value = r
                            .fields
                            .iter()
                            .find(|(f, _)| *f == spec.name)
                            .map(|(_, v)| v.clone());
                        match value {
                            Some(v) if !v.is_empty() => match v.parse::<f64>() {
                                Ok(num) if num.is_finite() => {
                                    if let Some(range) = &spec.range {
                                        if let Some(min) = range.min
                                            && num < min
                                        {
                                            violations += 1;
                                            marks.push(QualityMark {
                                                rule: format!("range.min:{}", spec.name.as_str()),
                                                disposition: Disposition::Repaired,
                                                missing: None,
                                                source: batch.source,
                                                at: batch.received_at,
                                            });
                                        }
                                        if let Some(max) = range.max
                                            && num > max
                                        {
                                            violations += 1;
                                            marks.push(QualityMark {
                                                rule: format!("range.max:{}", spec.name.as_str()),
                                                disposition: Disposition::Repaired,
                                                missing: None,
                                                source: batch.source,
                                                at: batch.received_at,
                                            });
                                        }
                                    }
                                    fields.push((spec.name.clone(), num));
                                }
                                Ok(_) | Err(_) => {
                                    violations += 1;
                                    missing = Some(MissingReason::Missing);
                                    marks.push(QualityMark {
                                        rule: format!("parse:{}", spec.name.as_str()),
                                        disposition: Disposition::Repaired,
                                        missing: Some(MissingReason::Missing),
                                        source: batch.source,
                                        at: batch.received_at,
                                    });
                                    fields.push((spec.name.clone(), f64::NAN));
                                }
                            },
                            _ => {
                                missing = Some(MissingReason::Missing);
                                fields.push((spec.name.clone(), f64::NAN));
                            }
                        }
                    }
                    CleanRow {
                        // cr-064: the instrument axis is resolved from the
                        // row's symbol column (stable id, the single
                        // authority); a symbol-less row keeps the 0 sentinel.
                        instrument: r
                            .fields
                            .iter()
                            .find(|(f, _)| f.as_str() == "symbol")
                            .map(|(_, code)| crate::sources::stable_instrument_id(code))
                            .unwrap_or(InstrumentId(0)),
                        fields,
                        missing,
                    }
                })
                .collect(),
            RawRows::Typed(typed) => {
                // Pre-map contract field positions against the first row's layout
                // so homogeneous columnar/Parquet batches run in O(R * C) instead
                // of O(R * C^2). Rows with differing layouts fall back to linear scan.
                let first_len = typed.first().map_or(0, |r| r.values.len());
                let cached_pos: Vec<Option<usize>> = if let Some(first) = typed.first() {
                    contract
                        .fields
                        .iter()
                        .map(|spec| first.values.iter().position(|(f, _)| *f == spec.name))
                        .collect()
                } else {
                    Vec::new()
                };
                let cached_sym_pos: Option<usize> = typed.first().and_then(|first| {
                    first
                        .values
                        .iter()
                        .position(|(f, _)| f.as_str() == "symbol")
                });
                let mut sym_cache: std::collections::HashMap<&str, InstrumentId> =
                    std::collections::HashMap::new();

                typed
                    .iter()
                    .map(|r| {
                        let mut fields = Vec::with_capacity(contract.fields.len());
                        let mut missing = None;
                        let same_len = r.values.len() == first_len;
                        for (spec_idx, spec) in contract.fields.iter().enumerate() {
                            total += 1;
                            let value = if same_len
                                && let Some(pos) = cached_pos.get(spec_idx).copied().flatten()
                                && r.values[pos].0 == spec.name
                            {
                                Some(&r.values[pos])
                            } else {
                                r.values.iter().find(|(f, _)| *f == spec.name)
                            };
                            match value {
                                Some((f, TypedValue::Number(n))) => fields.push((f.clone(), *n)),
                                Some((f, TypedValue::Integer(i))) => {
                                    fields.push((f.clone(), *i as f64))
                                }
                                // Declared Text field carrying a Text value:
                                // dtype match — non-numeric fields pass the gate
                                // without entering the numeric clean row.
                                Some((_, TypedValue::Text(_)))
                                    if spec.dtype == FieldDType::Text => {}
                                Some(_) => {
                                    violations += 1;
                                    missing = Some(MissingReason::Missing);
                                    marks.push(QualityMark {
                                        rule: format!("dtype:{}", spec.name.as_str()),
                                        disposition: Disposition::Repaired,
                                        missing: Some(MissingReason::Missing),
                                        source: batch.source,
                                        at: batch.received_at,
                                    });
                                    fields.push((spec.name.clone(), f64::NAN));
                                }
                                None => {
                                    missing = Some(MissingReason::Missing);
                                    fields.push((spec.name.clone(), f64::NAN));
                                }
                            }
                        }
                        let sym_entry = if same_len
                            && let Some(pos) = cached_sym_pos
                            && r.values[pos].0.as_str() == "symbol"
                        {
                            Some(&r.values[pos])
                        } else {
                            r.values.iter().find(|(f, _)| f.as_str() == "symbol")
                        };
                        let instrument = sym_entry
                            .and_then(|(_, v)| match v {
                                TypedValue::Text(code) => {
                                    Some(*sym_cache.entry(code.as_str()).or_insert_with(|| {
                                        crate::sources::stable_instrument_id(code)
                                    }))
                                }
                                _ => None,
                            })
                            .unwrap_or(InstrumentId(0));
                        CleanRow {
                            instrument,
                            fields,
                            missing,
                        }
                    })
                    .collect()
            }
        };
        // Cross-field rules (data-gateway A-02 extension).
        for rule in &contract.cross_rules {
            match rule {
                CrossRule::HighGeLow => {
                    if let (Some(hi), Some(lo)) = (
                        contract
                            .fields
                            .iter()
                            .find(|f| f.name.as_str().ends_with("high"))
                            .map(|f| f.name.clone()),
                        contract
                            .fields
                            .iter()
                            .find(|f| f.name.as_str().ends_with("low"))
                            .map(|f| f.name.clone()),
                    ) {
                        for row in &rows {
                            let high = row
                                .fields
                                .iter()
                                .find(|(f, _)| *f == hi)
                                .map(|(_, v)| *v)
                                .unwrap_or(f64::NAN);
                            let low = row
                                .fields
                                .iter()
                                .find(|(f, _)| *f == lo)
                                .map(|(_, v)| *v)
                                .unwrap_or(f64::NAN);
                            if high.is_finite() && low.is_finite() && high < low {
                                violations += 1;
                                marks.push(QualityMark {
                                    rule: "cross.high_ge_low".to_string(),
                                    disposition: Disposition::Repaired,
                                    missing: None,
                                    source: batch.source,
                                    at: batch.received_at,
                                });
                            }
                        }
                    }
                }
                CrossRule::VolumeImpliesPrice => {
                    if let (Some(vol), Some(price)) = (
                        contract
                            .fields
                            .iter()
                            .find(|f| f.name.as_str().ends_with("volume"))
                            .map(|f| f.name.clone()),
                        contract
                            .fields
                            .iter()
                            .find(|f| {
                                f.name.as_str().ends_with("close")
                                    || f.name.as_str().ends_with("price")
                            })
                            .map(|f| f.name.clone()),
                    ) {
                        for row in &rows {
                            let volume = row
                                .fields
                                .iter()
                                .find(|(f, _)| *f == vol)
                                .map(|(_, v)| *v)
                                .unwrap_or(0.0);
                            let price = row
                                .fields
                                .iter()
                                .find(|(f, _)| *f == price)
                                .map(|(_, v)| *v)
                                .unwrap_or(0.0);
                            if volume > 0.0 && price == 0.0 {
                                violations += 1;
                                marks.push(QualityMark {
                                    rule: "cross.volume_implies_price".to_string(),
                                    disposition: Disposition::Repaired,
                                    missing: None,
                                    source: batch.source,
                                    at: batch.received_at,
                                });
                            }
                        }
                    }
                }
                // DEBT-064: declared temporal cross-rules (Temporal /
                // AdjRatioBound / Reconciliation) silently no-op — implement
                // or fail explicitly.
                _ => {}
            }
        }
        let calendar_ok = batch
            .received_at
            .date_in(alfars_core::time::MarketTz::Utc)
            .ok()
            .is_some_and(|received_date| {
                calendar
                    .days
                    .iter()
                    .any(|d| d.date == received_date && !d.sessions.is_empty())
            });
        if !calendar_ok && !rows.is_empty() {
            marks.push(QualityMark {
                rule: "calendar.not_tradable".to_string(),
                disposition: Disposition::Downgraded,
                missing: Some(MissingReason::NotTradable),
                source: batch.source,
                at: batch.received_at,
            });
        }
        let rate = if total == 0 {
            0.0
        } else {
            violations as f64 / total as f64
        };
        let allowed = contract
            .fields
            .iter()
            .filter_map(|f| f.range.as_ref())
            .map(|r| r.max_violation_rate)
            .fold(0.0, f64::max);
        let (verdict, control) = if rate > allowed {
            (Disposition::Rejected, vec![ControlSignal::BlockPublish])
        } else if violations > 0 {
            (Disposition::Repaired, vec![])
        } else if marks
            .iter()
            .any(|m| m.disposition == Disposition::Downgraded)
        {
            (Disposition::Downgraded, vec![])
        } else {
            (Disposition::Pass, vec![])
        };
        let batch_out = if verdict == Disposition::Rejected {
            None
        } else {
            Some(CleanBatch {
                raw_version: DataVersion {
                    dataset: DatasetHandle(0),
                    schema: SchemaVersion { major: 1, minor: 0 },
                    fingerprint: String::new(),
                    created_at: batch.received_at,
                    supersedes: None,
                },
                rows: CleanRows::Numeric(rows),
                marks: marks.clone(),
                verdict,
            })
        };
        GateOutcome {
            verdict,
            batch: batch_out,
            marks,
            control,
        }
    }
}
