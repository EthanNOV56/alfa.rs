//! cr-057alpha §A-ter: canonical contract catalog seed — the single source
//! of `FieldName` legality and the (dtype/unit/range) triple per field.
//! The seed is DATA (a code fixture, same shape as testkit.rs), not a spec
//! clause; at startup (`from_env`/`from_config` paths) it is registered
//! wholesale into the `DatasetRegistry` metadata catalog, and registration
//! derives contracts from it — a lookup miss is a registration-time Err
//! (fail-closed: the catalog is the only derivation source).
//!
//! Lookup key = `(frequency, field)` (review-3 N-16): same-name fields of
//! different families never mix units (1d `open` = raw float `CNY`; tick
//! `open` = integer-scaled `1e-4 CNY`). Seed provenance discipline: every
//! entry is evidenced by a real data schema (this batch = the cr-057alpha
//! attachment-3 audit: CH `stock_1d` columns + parquet `1d_price` columns);
//! new fields require real-source evidence (no invented fields — the
//! synthetic-data ban extended to the catalog face). `range` is None for
//! the whole seed — value-domain rules belong to a later independent CR.

use super::types::*;
use alfars_core::temporal::Frequency;
use std::collections::HashMap;

/// cr-057alpha §A-ter: code-level seed table, keyed `(frequency, field)`.
/// The frequency axis carries the family label (`"1d"`, `"tick"`, …) rather
/// than the `Frequency` enum because the enum has no tick variant (tick is
/// a data face, not a bar frequency) — labels mirror the `FieldName`
/// frequency-prefix vocabulary (types.rs `FieldName::try_new`).
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalFieldCatalog {
    entries: HashMap<(String, String), FieldSpec>,
}

impl Default for CanonicalFieldCatalog {
    fn default() -> Self {
        Self::seed()
    }
}

impl CanonicalFieldCatalog {
    /// The full seed: the 1d family (including optional daily indicators)
    /// plus the tick family (mirrors the existing contract at
    /// testkit.rs:12-26 — that fixture is `cfg(test)`, so non-test builds
    /// seed the same triples inline here).
    pub fn seed() -> Self {
        let mut entries = HashMap::new();
        let mut put = |frequency: &str, name: &str, dtype: FieldDType, unit: &str| {
            entries.insert(
                (frequency.to_string(), name.to_string()),
                FieldSpec {
                    name: FieldName::new(name),
                    dtype,
                    unit: unit.to_string(),
                    range: None,
                },
            );
        };
        // 1d family (CH `stock_1d` + parquet `1d_price` column audit).
        put("1d", "symbol", FieldDType::Text, "code");
        put("1d", "trade_date", FieldDType::Count, "yyyymmdd");
        for name in ["open", "high", "low", "close", "prev_close", "vwap"] {
            put("1d", name, FieldDType::Price, "CNY");
        }
        // CR-202: explicit nominal (unadjusted) escape-hatch fields projected at
        // Panel assembly under `BackwardAdjusted(Cumulative)` without duplicating
        // physical storage columns.
        for name in [
            "raw_open",
            "raw_high",
            "raw_low",
            "raw_close",
            "raw_prev_close",
            "raw_vwap",
        ] {
            put("1d", name, FieldDType::Price, "CNY");
        }
        put("1d", "volume", FieldDType::Volume, "shares");
        put("1d", "raw_volume", FieldDType::Volume, "shares");
        put("1d", "amount", FieldDType::Amount, "CNY");
        put("1d", "adj_factor", FieldDType::Ratio, "1");
        // TuShare daily_basic: doc_id=32. Percent and ten-thousand units
        // are assigned by the physical source and converted once at ingest.
        for name in [
            "pe",
            "pe_ttm",
            "pb",
            "ps",
            "ps_ttm",
            "volume_ratio",
            "turnover_rate",
            "turnover_rate_f",
            "dv_ratio",
            "dv_ttm",
        ] {
            put("1d", name, FieldDType::Ratio, "1");
        }
        for name in ["total_share", "float_share", "free_share"] {
            put("1d", name, FieldDType::Volume, "shares");
        }
        for name in ["total_mv", "circ_mv"] {
            put("1d", name, FieldDType::Amount, "CNY");
        }
        // Convertible Bond (CB) 1d canonical fields (CanonicalPanel contract).
        // Units match the CB panel contract:
        // prices in CNY, cb_volume in sheets (张), cb_amount/stock_amount in CNY,
        // conv_prem/pure_prem in percent, issue_size/pit_remain_size in 1e8 CNY (亿元),
        // remain_years in years, rf/cb_ret/stock_ret/stock_turnover in decimal (1).
        for name in [
            "cb_open",
            "cb_high",
            "cb_low",
            "cb_close",
            "conv_val",
            "pure_bond_val",
            "conv_price",
            "stock_close",
            "stock_high",
            "stock_low",
        ] {
            put("1d", name, FieldDType::Price, "CNY");
        }
        put("1d", "cb_volume", FieldDType::Volume, "sheets");
        put("1d", "stock_vol", FieldDType::Volume, "shares");
        for name in ["cb_amount", "stock_amount"] {
            put("1d", name, FieldDType::Amount, "CNY");
        }
        for name in ["issue_size", "pit_remain_size"] {
            put("1d", name, FieldDType::Amount, "1e8 CNY");
        }
        for name in ["cb_ret", "stock_ret", "rf", "stock_turnover"] {
            put("1d", name, FieldDType::Ratio, "1");
        }
        for name in ["conv_prem", "pure_prem"] {
            put("1d", name, FieldDType::Ratio, "percent");
        }
        put("1d", "remain_years", FieldDType::Ratio, "years");
        // Intraday 1m, 5m, 1h, and 8h OHLCV families (AF-079/AF-080/AF-088).
        for freq in ["1m", "5m", "1h", "8h"] {
            put(freq, "symbol", FieldDType::Text, "code");
            put(freq, "trade_date", FieldDType::Count, "yyyymmdd");
            put(freq, "bar_time", FieldDType::Count, "hhmmss");
            for name in ["open", "high", "low", "close", "vwap"] {
                put(freq, name, FieldDType::Price, "CNY");
            }
            put(freq, "volume", FieldDType::Volume, "shares");
            put(freq, "amount", FieldDType::Amount, "CNY");
        }
        // tick family (mirrors testkit.rs:12-26, integer-scaled `1e-4 CNY`).
        put("tick", "time_ms", FieldDType::Count, "ms");
        put("tick", "price", FieldDType::Price, "1e-4 CNY");
        put("tick", "volume", FieldDType::Volume, "shares");
        put("tick", "trade_id", FieldDType::Count, "id");
        put("tick", "trade_code", FieldDType::Text, "code");
        put("tick", "trade_date", FieldDType::Count, "yyyymmdd");
        put("tick", "symbol", FieldDType::Text, "code");
        put("tick", "amount", FieldDType::Amount, "CNY");
        for name in ["high", "low", "open", "prev_close"] {
            put("tick", name, FieldDType::Price, "1e-4 CNY");
        }
        put("tick", "event_kind", FieldDType::Text, "kind");
        // Ten-level snapshot columns (mirrors testkit.rs:37-49): both price
        // and volume ladders, `bid|ask` × `prices|vols` × 1..=10 — the
        // catalog is the only legality source, so the tick family's full
        // existing contract must be derivable here (cr-057alpha acceptance
        // F-2).
        for i in 1..=10 {
            for side in ["bid", "ask"] {
                put(
                    "tick",
                    &format!("{side}_prices_{i}"),
                    FieldDType::Price,
                    "1e-4 CNY",
                );
                put(
                    "tick",
                    &format!("{side}_vols_{i}"),
                    FieldDType::Volume,
                    "shares",
                );
            }
        }
        // 1q family (CR-201 §3.1/§3.6): the prebuilt PIT quarterly panel.
        // Evidence = the real panel schema
        // (`notebooks/quarterly_panel/build_q1_panel.py`, 659,357 x 133
        // parquet columns). Every entry declares dtype and unit explicitly;
        // nothing is inferred from the value. The panel's ratio columns
        // (`gross_margin`, `netprofit_margin`, `roe`, `roa`,
        // `debt_to_assets`) are CR-201 §3.3 expression definitions, not data
        // fields, so they are deliberately absent from this family.
        //
        // Dimensions: `symbol` is the panel's `ts_code` after the config
        // rename; `end_date` is the report-period label and is NEVER a
        // decision/as-of key (CR-201 §3.4); `visible_date` is the sole
        // visibility gate (CR-201 §3.4), carried as an ordinary field.
        put("1q", "symbol", FieldDType::Text, "code");
        for name in ["end_date", "announced_on", "visible_date"] {
            put("1q", name, FieldDType::Count, "yyyymmdd");
        }
        put(
            "1q",
            "report_type",
            FieldDType::Count,
            "source_report_type_code",
        );
        put("1q", "quarter", FieldDType::Count, "quarter_number");
        put("1q", "comp_type", FieldDType::Count, "company_type_code");
        put("1q", "total_share", FieldDType::Volume, "shares");
        put("1q", "holder_num", FieldDType::Count, "holders");
        // CR-201 §2/§3.6/§3.8/Q7: per-share fields (EPS/BPS) stay out of v1.
        // `basic_eps`, `basic_eps_q` and `basic_eps_ttm` are deliberately
        // absent from this family even though the research artifact still
        // publishes those three columns; `eps_q` stays unregistered until a
        // source/formula is confirmed.
        // Balance-sheet stock items: quarter-end point values, never
        // differenced or TTM-summed (CR-201 §3.3).
        for name in [
            "total_assets",
            "total_liab",
            "total_hldr_eqy_exc_min_int",
            "total_hldr_eqy_inc_min_int",
            "total_cur_assets",
            "total_cur_liab",
            "inventories",
            "accounts_receiv",
            "notes_receiv",
            "notes_payable",
            "non_cur_liab_due_1y",
            "fix_assets",
            "intan_assets",
            "goodwill",
            "st_borr",
            "lt_borr",
            "adv_receipts",
            "prepayments",
            "money_cap",
            "acct_payable",
            "taxes_payable",
            "defer_tax_assets",
        ] {
            put("1q", name, FieldDType::Amount, "CNY");
        }
        // Income/cash-flow source items are cumulative YTD as published
        // (CR-201 §3.2/§3.3); the raw names below are the YTD values.
        for name in [
            "revenue",
            "oper_cost",
            "total_cogs",
            "operate_profit",
            "total_profit",
            "n_income",
            "n_income_attr_p",
            "rd_exp",
            "sell_exp",
            "admin_exp",
            "fin_exp",
            "assets_impair_loss",
            "ebit",
            "income_tax",
            "n_cashflow_act",
            "c_fr_sale_sg",
            "c_pay_acq_const_fiolta",
            "depr_fa_coga_dpba",
            "amort_intang_assets",
            "profit_dedt",
        ] {
            put("1q", name, FieldDType::Amount, "CNY");
        }
        // Derived quarter/TTM names of the `ytd_to_q_ttm_v1` caliber
        // (CR-201 §3.3). The catalog declares their dtype/unit only; the
        // derivation semantics stay with the registry/panel batch.
        //
        // CR-201 §3.6/Q8: the two `fina_indicator.profit_dedt` mappings
        // (`profit_dedt_q` / `profit_dedt_ttm`) are held back until the YTD
        // caliber confirmation lands, so they are deliberately NOT seeded
        // here; only the raw YTD `profit_dedt` above is registered.
        for name in [
            "revenue",
            "oper_cost",
            "total_cogs",
            "operate_profit",
            "total_profit",
            "n_income",
            "n_income_attr_p",
            "rd_exp",
            "sell_exp",
            "admin_exp",
            "fin_exp",
            "assets_impair_loss",
            "ebit",
            "income_tax",
            "n_cashflow_act",
            "c_fr_sale_sg",
            "c_pay_acq_const_fiolta",
            "depr_fa_coga_dpba",
            "amort_intang_assets",
        ] {
            put("1q", &format!("{name}_q"), FieldDType::Amount, "CNY");
            put("1q", &format!("{name}_ttm"), FieldDType::Amount, "CNY");
        }
        // v1 alias names from the panel build (same dtype/unit as target).
        for name in [
            "equity_parent_q",
            "total_equity_q",
            "total_liabilities_q",
            "total_assets_q",
            "inventory_q",
            "fixed_assets_q",
            "intangible_assets_q",
            "goodwill_q",
            "accounts_payable_q",
            "accounts_receivable_q",
            "notes_payable_q",
            "notes_receivable_q",
            "current_portion_ncl_q",
            "short_term_borrow_q",
            "long_term_borrow_q",
            "monetary_funds_q",
            "advance_receipts",
            "deferred_tax_assets_q",
            // CR-201 §3.6: `prepayments_q` is held back until the
            // `prepayment` versus `prepayments` reconciliation lands; the
            // raw `prepayments` balance-sheet column above stays registered.
            "operating_cost_q",
            "operating_cost_ttm",
            "net_profit_q",
            "net_profit_ttm",
            "op_profit_q",
            "op_profit_ttm",
            "cfo_q",
            "cfo_ttm",
            "total_operation_cost_q",
            "total_operation_cost_ttm",
            "rd_expense_ttm",
            "selling_expense_ttm",
            "admin_expense_ttm",
            "finance_expense_ttm",
            "impairment_ttm",
        ] {
            put("1q", name, FieldDType::Amount, "CNY");
        }
        // Derived D1 as-of family (lead ruling 2026-11-15, CR-201 §3.4/§3.8):
        // every numeric 1q field gets a pure D1 alias `<name>_asof` whose
        // value at trading day d is the latest Q1 row with
        // `visible_date <= d` (no future fill). The projection itself is a
        // Data-owned derived panel; the expression layer only ever sees an
        // ordinary `1d` leaf, so no runtime `align` node is introduced.
        // Report-period/audit columns (`end_date`, `announced_on`,
        // `visible_date`, `report_type`, `quarter`, `comp_type`) are time or
        // caliber keys, not measurable values, and get no as-of alias.
        const ASOF_EXCLUDED: [&str; 7] = [
            "symbol",
            "end_date",
            "announced_on",
            "visible_date",
            "report_type",
            "quarter",
            "comp_type",
        ];
        // The closure above borrows `entries` mutably, so close it before
        // reading the seeded 1q rows back.
        drop(put);
        let asof_fields: Vec<(String, FieldDType, String)> = entries
            .iter()
            .filter(|((frequency, name), _)| {
                frequency == "1q" && !ASOF_EXCLUDED.contains(&name.as_str())
            })
            .map(|((_, name), spec)| (name.clone(), spec.dtype.clone(), spec.unit.clone()))
            .collect();
        for (name, dtype, unit) in asof_fields {
            let asof = format!("{name}_asof");
            entries.insert(
                ("1d".to_string(), asof.clone()),
                FieldSpec {
                    name: FieldName::new(asof),
                    dtype,
                    unit,
                    range: None,
                },
            );
        }
        Self { entries }
    }

    /// Catalog lookup by `(frequency, field)`; a miss is a registration-time
    /// Err at the call site (the catalog is the only derivation source).
    pub fn lookup(&self, frequency: &str, field: &str) -> Option<&FieldSpec> {
        self.entries
            .get(&(frequency.to_string(), field.to_string()))
    }

    /// Register an explicitly declared user custom field for a parquet dataset
    /// (no-op if already present in the seeded canonical catalog).
    pub fn register_custom(&mut self, frequency: &str, field: &str, spec: FieldSpec) {
        self.entries
            .entry((frequency.to_string(), field.to_string()))
            .or_insert(spec);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Bar-frequency catalog labels, mirroring the `FieldName` prefix
/// vocabulary; tick is not a `Frequency` variant (face, not bar).
pub fn catalog_frequency_label(frequency: Frequency) -> &'static str {
    match frequency {
        Frequency::M1 => "1m",
        Frequency::M5 => "5m",
        Frequency::M15 => "15m",
        Frequency::M30 => "30m",
        Frequency::H1 => "1h",
        Frequency::H8 => "8h",
        Frequency::D1 => "1d",
        Frequency::W1 => "1w",
        Frequency::MN1 => "1mn",
        Frequency::Q1 => "1q",
    }
}

/// Inverse of `catalog_frequency_label` (cr-057alpha batch 3: TOML config
/// parses frequency strings). "tick" has no `Frequency` variant, so it is
/// NOT accepted here — routes keys admit it separately at the config layer.
pub fn frequency_from_catalog_label(label: &str) -> Option<Frequency> {
    Some(match label {
        "1m" => Frequency::M1,
        "5m" => Frequency::M5,
        "15m" => Frequency::M15,
        "30m" => Frequency::M30,
        "1h" => Frequency::H1,
        "8h" => Frequency::H8,
        "1d" => Frequency::D1,
        "1w" => Frequency::W1,
        "1mn" => Frequency::MN1,
        "1q" => Frequency::Q1,
        _ => return None,
    })
}

/// Convert a numeric value between the canonical catalog's closed unit
/// vocabulary. The source archive remains untouched; conversion happens on
/// the ingest batch after physical columns have been mapped.
pub fn unit_scale(unit_from: &str, unit_to: &str) -> Result<f64, DataError> {
    if unit_from == unit_to {
        return Ok(1.0);
    }
    match (unit_from, unit_to) {
        ("hand", "shares") => Ok(100.0),
        ("thousand CNY", "CNY") => Ok(1_000.0),
        ("percent", "1") => Ok(0.01),
        ("ten thousand shares", "shares") | ("ten thousand CNY", "CNY") => Ok(10_000.0),
        _ => Err(DataError::Internal {
            reason: format!("unit conversion not configured: {unit_from} -> {unit_to}"),
        }),
    }
}

pub fn convert_typed_unit(
    value: TypedValue,
    unit_from: &str,
    unit_to: &str,
) -> Result<TypedValue, DataError> {
    let scale = unit_scale(unit_from, unit_to)?;
    if scale == 1.0 {
        return Ok(value);
    }
    let number = match value {
        TypedValue::Number(value) => value,
        TypedValue::Integer(value) => value as f64,
        other => {
            return Err(DataError::Internal {
                reason: format!(
                    "unit conversion {unit_from} -> {unit_to} requires a numeric value, got {other:?}"
                ),
            });
        }
    };
    let converted = number * scale;
    if !converted.is_finite() {
        return Err(DataError::Internal {
            reason: format!("unit conversion {unit_from} -> {unit_to} produced a non-finite value"),
        });
    }
    Ok(TypedValue::Number(converted))
}

pub fn convert_text_unit(
    value: String,
    unit_from: &str,
    unit_to: &str,
) -> Result<String, DataError> {
    let scale = unit_scale(unit_from, unit_to)?;
    if scale == 1.0 {
        return Ok(value);
    }
    let number = value.parse::<f64>().map_err(|error| DataError::Internal {
        reason: format!(
            "unit conversion {unit_from} -> {unit_to} requires numeric text {value:?}: {error}"
        ),
    })?;
    let converted = number * scale;
    if !converted.is_finite() {
        return Err(DataError::Internal {
            reason: format!("unit conversion {unit_from} -> {unit_to} produced a non-finite value"),
        });
    }
    Ok(converted.to_string())
}

/// Apply explicitly declared canonical derivations. Derivations never fill
/// missing source observations: VWAP is present only when both canonical
/// amount and a strictly positive canonical volume are present.
pub fn derive_canonical_fields(
    raw: RawBatch,
    derived_fields: &[FieldName],
) -> Result<RawBatch, DataError> {
    if derived_fields.is_empty() {
        return Ok(raw);
    }
    for field in derived_fields {
        if field.as_str() != "vwap" {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!("unsupported canonical derivation {:?}", field.as_str()),
            });
        }
    }

    let rows = match raw.rows {
        RawRows::Typed(rows) => RawRows::Typed(
            rows.into_iter()
                .map(|mut row| {
                    derive_vwap_typed(&mut row)?;
                    Ok(row)
                })
                .collect::<Result<Vec<_>, DataError>>()?,
        ),
        RawRows::Text(rows) => RawRows::Text(
            rows.into_iter()
                .map(|mut row| {
                    derive_vwap_text(&mut row)?;
                    Ok(row)
                })
                .collect::<Result<Vec<_>, DataError>>()?,
        ),
    };
    Ok(RawBatch { rows, ..raw })
}

fn derive_vwap_typed(row: &mut TypedRawRow) -> Result<(), DataError> {
    if row.values.iter().any(|(name, _)| name.as_str() == "vwap") {
        return Ok(());
    }
    let number = |name: &str| -> Result<Option<f64>, DataError> {
        match row.values.iter().find(|(field, _)| field.as_str() == name) {
            Some((_, TypedValue::Number(value))) => Ok(Some(*value)),
            Some((_, TypedValue::Integer(value))) => Ok(Some(*value as f64)),
            Some((_, value)) => Err(DataError::Internal {
                reason: format!("canonical {name} must be numeric to derive vwap, got {value:?}"),
            }),
            None => Ok(None),
        }
    };
    if let (Some(amount), Some(volume)) = (number("amount")?, number("volume")?)
        && volume > 0.0
    {
        let vwap = amount / volume;
        if vwap.is_finite() {
            row.values
                .push((FieldName::new("vwap"), TypedValue::Number(vwap)));
        }
    }
    Ok(())
}

fn derive_vwap_text(row: &mut RawRow) -> Result<(), DataError> {
    if row.fields.iter().any(|(name, _)| name.as_str() == "vwap") {
        return Ok(());
    }
    let number = |name: &str| -> Result<Option<f64>, DataError> {
        row.fields
            .iter()
            .find(|(field, _)| field.as_str() == name)
            .map(|(_, value)| {
                value.parse::<f64>().map_err(|error| DataError::Internal {
                    reason: format!(
                        "canonical {name} must be numeric to derive vwap, got {value:?}: {error}"
                    ),
                })
            })
            .transpose()
    };
    if let (Some(amount), Some(volume)) = (number("amount")?, number("volume")?)
        && volume > 0.0
    {
        let vwap = amount / volume;
        if vwap.is_finite() {
            row.fields.push((FieldName::new("vwap"), vwap.to_string()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::temporal::Timestamp;

    /// Official Tushare `daily` sample for 000001.SZ / 2018-07-18:
    /// vol=525152.77 hands and amount=460697.377 thousand CNY.
    #[test]
    fn canonical_pipeline_converts_official_tushare_units_and_derives_vwap() {
        let volume = convert_typed_unit(TypedValue::Number(525_152.77), "hand", "shares").unwrap();
        let amount =
            convert_typed_unit(TypedValue::Number(460_697.377), "thousand CNY", "CNY").unwrap();
        assert_eq!(volume, TypedValue::Number(52_515_277.0));
        assert_eq!(amount, TypedValue::Number(460_697_377.0));

        let raw = RawBatch {
            source: SourceId(1),
            rows: RawRows::Typed(vec![TypedRawRow {
                values: vec![
                    (FieldName::new("volume"), volume),
                    (FieldName::new("amount"), amount),
                ],
            }]),
            received_at: Timestamp::from_micros(1),
            encoding_applied: true,
        };
        let derived = derive_canonical_fields(raw, &[FieldName::new("vwap")]).unwrap();
        let RawRows::Typed(rows) = derived.rows else {
            panic!("typed input must remain typed")
        };
        let vwap = rows[0]
            .values
            .iter()
            .find(|(field, _)| field.as_str() == "vwap")
            .map(|(_, value)| value)
            .expect("vwap must be derived");
        assert_eq!(vwap, &TypedValue::Number(460_697_377.0 / 52_515_277.0));
    }

    #[test]
    fn canonical_vwap_derivation_never_fills_missing_or_zero_volume() {
        let raw = RawBatch {
            source: SourceId(1),
            rows: RawRows::Typed(vec![
                TypedRawRow {
                    values: vec![(FieldName::new("amount"), TypedValue::Number(100.0))],
                },
                TypedRawRow {
                    values: vec![
                        (FieldName::new("amount"), TypedValue::Number(100.0)),
                        (FieldName::new("volume"), TypedValue::Number(0.0)),
                    ],
                },
                TypedRawRow {
                    values: vec![
                        (FieldName::new("amount"), TypedValue::Number(100.0)),
                        (FieldName::new("volume"), TypedValue::Number(-1.0)),
                    ],
                },
            ]),
            received_at: Timestamp::from_micros(1),
            encoding_applied: true,
        };
        let derived = derive_canonical_fields(raw, &[FieldName::new("vwap")]).unwrap();
        let RawRows::Typed(rows) = derived.rows else {
            panic!("typed input must remain typed")
        };
        assert!(
            rows.iter()
                .all(|row| row.values.iter().all(|(field, _)| field.as_str() != "vwap"))
        );

        let raw = RawBatch {
            source: SourceId(1),
            rows: RawRows::Text(vec![
                RawRow {
                    fields: vec![(FieldName::new("amount"), "100".to_string())],
                },
                RawRow {
                    fields: vec![
                        (FieldName::new("amount"), "100".to_string()),
                        (FieldName::new("volume"), "0".to_string()),
                    ],
                },
            ]),
            received_at: Timestamp::from_micros(1),
            encoding_applied: true,
        };
        let derived = derive_canonical_fields(raw, &[FieldName::new("vwap")]).unwrap();
        let RawRows::Text(rows) = derived.rows else {
            panic!("text input must remain text")
        };
        assert!(
            rows.iter()
                .all(|row| row.fields.iter().all(|(field, _)| field.as_str() != "vwap"))
        );
    }

    /// Acceptance F-2 anchor: the tick family seed must cover the FULL
    /// existing testkit contract — base columns plus both ten-level
    /// ladders (`bid|ask` × `prices|vols` × 1..=10, 40 fields); the catalog
    /// is the only legality source, so a tick dataset registration must be
    /// able to derive every one of them.
    #[test]
    fn canonical_tick_seed_covers_ten_level_ladders() {
        let catalog = CanonicalFieldCatalog::seed();
        for i in 1..=10 {
            for side in ["bid", "ask"] {
                let prices = catalog
                    .lookup("tick", &format!("{side}_prices_{i}"))
                    .unwrap_or_else(|| panic!("tick {side}_prices_{i} must be seeded"));
                assert_eq!(prices.dtype, FieldDType::Price);
                assert_eq!(prices.unit, "1e-4 CNY");
                let vols = catalog
                    .lookup("tick", &format!("{side}_vols_{i}"))
                    .unwrap_or_else(|| panic!("tick {side}_vols_{i} must be seeded"));
                assert_eq!(vols.dtype, FieldDType::Volume);
                assert_eq!(vols.unit, "shares");
            }
        }
        // 1d family untouched: thirteen fields still derive.
        for field in [
            "symbol",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "prev_close",
            "volume",
            "amount",
            "vwap",
            "adj_factor",
            "pe",
            "pb",
        ] {
            assert!(catalog.lookup("1d", field).is_some(), "1d {field} missing");
        }
    }
}
