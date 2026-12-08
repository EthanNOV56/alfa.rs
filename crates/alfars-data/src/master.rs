use super::archive::Archive;
use super::registry::DatasetRegistry;
use super::types::*;
use alfars_core::time::Timestamp;
use std::collections::HashMap;
use std::sync::{PoisonError, RwLock, RwLockWriteGuard};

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
    pub fn new(_archive: &Archive, _registry: &DatasetRegistry) -> Self {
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
