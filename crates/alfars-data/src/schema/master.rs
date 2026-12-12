use super::registry::DatasetRegistry;
use super::types::*;
use alfars_core::time::{Date, Timestamp};
use chrono::Datelike;
use std::collections::HashMap;
use std::sync::RwLock;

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

pub struct Master {
    identities: RwLock<HashMap<InstrumentId, IdentityChain>>,
    params: RwLock<HashMap<(InstrumentId, ParamKey), Vec<TimeVaryingParam>>>,
    tradability: RwLock<HashMap<InstrumentId, TradabilityView>>,
}

impl Master {
    pub fn new<A: ?Sized>(_archive: &A, _registry: &DatasetRegistry) -> Self {
        Self {
            identities: RwLock::new(HashMap::new()),
            params: RwLock::new(HashMap::new()),
            tradability: RwLock::new(HashMap::new()),
        }
    }

    pub fn insert_identity(&self, chain: IdentityChain) -> Result<(), DataError> {
        let mut guard = self.identities.write().map_err(|_| DataError::Internal {
            reason: "master identities lock poisoned".to_string(),
        })?;
        guard.insert(chain.current, chain);
        Ok(())
    }

    pub fn insert_param(&self, id: InstrumentId, param: TimeVaryingParam) -> Result<(), DataError> {
        let mut guard = self.params.write().map_err(|_| DataError::Internal {
            reason: "master params lock poisoned".to_string(),
        })?;
        guard.entry((id, param.key)).or_default().push(param);
        Ok(())
    }

    pub fn insert_tradability(
        &self,
        id: InstrumentId,
        view: TradabilityView,
    ) -> Result<(), DataError> {
        let mut guard = self.tradability.write().map_err(|_| DataError::Internal {
            reason: "master tradability lock poisoned".to_string(),
        })?;
        guard.insert(id, view);
        Ok(())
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

/// Hard cap on entries retained in process-global category & symbol intern tables
/// so unbounded cardinality inputs cannot exhaust heap memory.
const MAX_INTERN_ENTRIES: usize = 1_000_000;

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

fn intern_bounded<K>(
    map: &std::sync::RwLock<std::collections::HashMap<K, std::sync::Arc<str>>>,
    key: K,
    label: &str,
    cap: usize,
) -> bool
where
    K: Eq + std::hash::Hash + Copy,
{
    let skip = map
        .read()
        .map(|g| g.contains_key(&key) || g.len() >= cap)
        .unwrap_or(true);
    if !skip
        && let Ok(mut g) = map.write()
        && !g.contains_key(&key)
        && g.len() < cap
    {
        g.insert(key, std::sync::Arc::from(label));
        return true;
    }
    false
}

/// Row-local deterministic 64-bit FNV-1a hash of a UTF-8 category label, masked
/// to 52 positive bits (`1..=2^52-1`) so it round-trips losslessly through
/// IEEE-754 `f64` and `v.round() as i64` (never colliding with the `-1` missing
/// group sentinel) while remaining 100% invariant under physical future truncation.
///
/// Also interns `(hash -> label)` into the process-wide read-mostly table (bounded
/// by [`MAX_INTERN_ENTRIES`]) so Expr DSL string predicates (`startswith`/`endswith`/
/// `contains_str`/`str_slice`) can resolve the original UTF-8 text without expanding
/// numeric `PanelCore` memory. Once saturated, hashing remains deterministic with
/// zero additional heap growth.
pub fn stable_category_hash_i64(label: &str) -> i64 {
    let key = alfars_core::ids::stable_category_hash_i64(label);
    let _ = intern_bounded(category_intern_map(), key, label, MAX_INTERN_ENTRIES);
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
/// interned into the bounded process-wide reverse lookup table.
pub fn stable_instrument_id(code: &str) -> InstrumentId {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in code.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let id = InstrumentId(h);
    if intern_bounded(instrument_symbol_intern_map(), id, code, MAX_INTERN_ENTRIES) {
        let _ = stable_category_hash_i64(code);
    }
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intern_bounded_caps_growth_while_preserving_deterministic_hashes() {
        let map: std::sync::RwLock<std::collections::HashMap<i64, std::sync::Arc<str>>> =
            std::sync::RwLock::new(std::collections::HashMap::new());
        for i in 0..10 {
            let label = format!("cat_{i}");
            let h = alfars_core::ids::stable_category_hash_i64(&label);
            let inserted = intern_bounded(&map, h, &label, 4);
            assert_eq!(inserted, i < 4);
        }
        let guard = map.read().unwrap();
        assert_eq!(guard.len(), 4);
        let h_overflow_1 = stable_category_hash_i64("overflow_probe_sym");
        let h_overflow_2 = stable_category_hash_i64("overflow_probe_sym");
        assert_eq!(h_overflow_1, h_overflow_2);
    }
}
