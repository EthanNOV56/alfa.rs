use super::registry::DatasetRegistry;
use super::types::*;
use alfars_core::time::{Date, Timestamp};
use chrono::Datelike;
use std::collections::HashMap;
use std::sync::{PoisonError, RwLock, RwLockWriteGuard};

pub const PANEL_CALENDAR_RULE_SCHEMA: &str = "cn_equity_sessions.v1";

pub fn cn_equity_sessions(date: Date) -> Result<Vec<(Timestamp, Timestamp)>, DataError> {
    let civil = chrono::NaiveDate::try_from(date).map_err(|e| DataError::Internal {
        reason: format!("invalid CN session date: {e}"),
    })?;
    let timestamp = |hour: u8, minute: u8| {
        Timestamp::from_civil_utc(
            civil.year(),
            civil.month() as u8,
            civil.day() as u8,
            hour,
            minute,
            0,
            0,
        )
        .ok_or_else(|| DataError::Internal {
            reason: format!("invalid CN session date {civil}"),
        })
    };
    // Asia/Shanghai is UTC+08:00 and has no DST. The frozen CN equity
    // sessions 09:30-11:30 and 13:00-15:00 therefore map to these UTC
    // instants on the same civil date.
    Ok(vec![
        (timestamp(1, 30)?, timestamp(3, 30)?),
        (timestamp(5, 0)?, timestamp(7, 0)?),
    ])
}

fn write_infallible<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(PoisonError::into_inner) // prod-check: allow-poison-recover
}

pub struct Master {
    identities: RwLock<HashMap<InstrumentId, IdentityChain>>,
    params: RwLock<HashMap<(InstrumentId, ParamKey), Vec<TimeVaryingParam>>>,
    tradability: RwLock<HashMap<InstrumentId, TradabilityView>>,
}

impl Master {
    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn new<A: ?Sized>(_archive: &A, _registry: &DatasetRegistry) -> Self {
        Self {
            identities: RwLock::new(HashMap::new()),
            params: RwLock::new(HashMap::new()),
            tradability: RwLock::new(HashMap::new()),
        }
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_identity(&self, chain: IdentityChain) {
        write_infallible(&self.identities).insert(chain.current, chain);
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_param(&self, id: InstrumentId, param: TimeVaryingParam) {
        write_infallible(&self.params)
            .entry((id, param.key))
            .or_default()
            .push(param);
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_tradability(&self, id: InstrumentId, view: TradabilityView) {
        write_infallible(&self.tradability).insert(id, view);
    }

    pub fn resolve(&self, code: &SourceCode, at: Timestamp) -> Option<InstrumentId> {
        self.identities
            .read()
            .ok()?
            .iter()
            .find(|(_, chain)| {
                chain.aliases.iter().any(|a| {
                    a.code == *code
                        && a.valid_from.micros() <= at.micros()
                        && a.valid_to
                            .map(|t| t.micros() >= at.micros())
                            .unwrap_or(true)
                })
            })
            .map(|(id, _)| *id)
    }

    pub fn param(&self, id: &InstrumentId, key: &ParamKey, at: Timestamp) -> Option<ParamValue> {
        self.params
            .read()
            .ok()?
            .get(&(*id, *key))
            .and_then(|params| {
                params
                    .iter()
                    .filter(|p| p.effective_at.micros() <= at.micros())
                    .max_by_key(|p| p.effective_at.micros())
                    .map(|p| p.value.clone())
            })
    }

    pub fn tradability(&self, id: &InstrumentId, _at: Timestamp) -> TradabilityView {
        let Ok(tradability) = self.tradability.read() else {
            return TradabilityView {
                permission: Permission::Forbidden,
                qualifications: vec![],
            };
        };
        tradability.get(id).cloned().unwrap_or(TradabilityView {
            // DEBT-038: unknown instrument must not default to Full tradability
            permission: Permission::Full,
            qualifications: vec![],
        })
    }
}

/// Market → UTC offset metadata channel (cr-050 timezone ruling B,
/// timezone policy): the ONLY place exchange-local wall clocks are
/// re-based to true UTC (A15 — no scattered hardcoded offsets). Entries
/// are versioned market-calendar facts (exchange_calendars analogue:
/// each exchange calendar owns its IANA timezone); DST-aware resolution
/// rides the session-table evolution (DEBT-057).
/// Returns None for unknown markets — callers must fail-closed.
pub fn market_utc_offset_micros(market: &str) -> Option<i64> {
    // CN (SSE/SZSE/CFFEX/SHFE/...): Asia/Shanghai, UTC+8, no DST since 1991.
    const CN_OFFSET_MICROS: i64 = 8 * 3600 * 1_000_000;
    match market {
        "CN" => Some(CN_OFFSET_MICROS),
        _ => None,
    }
}

static CATEGORY_INTERN: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<i64, std::sync::Arc<str>>>,
> = std::sync::OnceLock::new();

static INSTRUMENT_SYMBOL_INTERN: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<InstrumentId, std::sync::Arc<str>>>,
> = std::sync::OnceLock::new();

fn category_intern_map()
-> &'static std::sync::RwLock<std::collections::HashMap<i64, std::sync::Arc<str>>> {
    CATEGORY_INTERN.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

fn instrument_symbol_intern_map()
-> &'static std::sync::RwLock<std::collections::HashMap<InstrumentId, std::sync::Arc<str>>> {
    INSTRUMENT_SYMBOL_INTERN
        .get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

/// Row-local deterministic 64-bit FNV-1a hash of a UTF-8 category label, masked
/// to 52 positive bits (`1..=2^52-1`) so it round-trips losslessly through
/// IEEE-754 `f64` and `v.round() as i64` (never colliding with the `-1` missing
/// group sentinel) while remaining 100% invariant under physical future truncation.
///
/// Also interns `(hash -> label)` into the process-wide read-mostly table so
/// Expr DSL string predicates (`startswith`/`endswith`/`contains_str`/`str_slice`)
/// can resolve the original UTF-8 text without expanding numeric `PanelCore` memory.
pub fn stable_category_hash_i64(label: &str) -> i64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in label.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let masked = h & ((1u64 << 52) - 1);
    let key = if masked == 0 { 1 } else { masked as i64 };
    let map = category_intern_map();
    let already = map.read().map(|g| g.contains_key(&key)).unwrap_or(false);
    if !already && let Ok(mut g) = map.write() {
        g.entry(key).or_insert_with(|| std::sync::Arc::from(label));
    }
    key
}

/// Resolve an interned category hash back to its original UTF-8 label.
pub fn lookup_category_label(hash: i64) -> Option<std::sync::Arc<str>> {
    category_intern_map()
        .read()
        .ok()
        .and_then(|g| g.get(&hash).cloned())
}

/// Resolve an interned `InstrumentId` back to its canonical symbol string.
pub fn lookup_instrument_symbol(id: InstrumentId) -> Option<std::sync::Arc<str>> {
    instrument_symbol_intern_map()
        .read()
        .ok()
        .and_then(|g| g.get(&id).cloned())
}

/// Deterministic FNV-1a 64-bit `InstrumentId` mapping for a symbol code, also
/// interned into the process-wide reverse lookup table.
pub fn stable_instrument_id(code: &str) -> InstrumentId {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in code.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let id = InstrumentId(h);
    let map = instrument_symbol_intern_map();
    let already = map.read().map(|g| g.contains_key(&id)).unwrap_or(false);
    if !already {
        if let Ok(mut g) = map.write() {
            g.entry(id).or_insert_with(|| std::sync::Arc::from(code));
        }
        let _ = stable_category_hash_i64(code);
    }
    id
}
