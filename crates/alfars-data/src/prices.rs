//! Price query surface (cr-042 T4): `PriceView` + `DataPool`.
//! Price is supplied only by the data contract (portfolio/risk consume);
//! `PriceView` is a dates×instruments matrix with the bound data version.

use std::collections::HashMap;
use std::sync::{PoisonError, RwLock};

use crate::{DataVersion, InstrumentId};
use alfars_core::temporal::{DateRange, TradingDate, VisibilityCtx};

use super::DataError;

/// Dates × instruments price matrix (row-major: dates × instruments).
#[derive(Debug, Clone, PartialEq)]
pub struct PriceView {
    pub instruments: Vec<InstrumentId>,
    pub dates: Vec<TradingDate>,
    pub prices: Vec<f64>,
    pub data_version: DataVersion,
}

/// Price query handle (cr-042): lab-assembled per scope (research/production
/// each own one instance); `prices` is the single price supply verb.
pub struct DataPool {
    prices: RwLock<HashMap<(u64, u32), f64>>, // (instrument.0, date.0) -> price
    version: DataVersion,
}

impl DataPool {
    pub fn new(version: DataVersion) -> Self {
        Self {
            prices: RwLock::new(HashMap::new()),
            version,
        }
    }

    /// Real-data ingestion seam (lab/data source feeds prices; no synthetic
    /// production path). Consumed by lab data-source wiring (cr-042); transitional note.
    #[allow(dead_code)]
    pub fn insert(&self, instrument: InstrumentId, date: TradingDate, price: f64) {
        let mut guard = self.prices.write().unwrap_or_else(PoisonError::into_inner); // prod-check: allow-poison-recover
        guard.insert((instrument.0, date.0 as u32), price);
    }

    /// cr-046 I-38: consumed by the data-version pinning validation.
    pub fn version(&self) -> &DataVersion {
        &self.version
    }

    pub fn prices(
        &self,
        ctx: &VisibilityCtx,
        instruments: &[InstrumentId],
        window: DateRange,
    ) -> Result<PriceView, DataError> {
        // cr-055: day-keyed rows — days beyond the ctx's visible upper bound
        // are not queried at all (mechanical day-granularity dispatch);
        // admitted days still fail closed on a missing price.
        let mut dates = Vec::new();
        let mut day = window.start.0;
        while day <= window.end.0 {
            let td = TradingDate::from_days(day as u64);
            if ctx.admits_day(td) {
                dates.push(td);
            }
            day += 1;
        }
        let map = self.prices.read().map_err(|_| DataError::Internal {
            reason: "price pool lock poisoned".to_string(),
        })?;
        let mut values = Vec::with_capacity(dates.len() * instruments.len());
        for d in &dates {
            for ins in instruments {
                let v = map.get(&(ins.0, d.0 as u32)).copied().ok_or_else(|| {
                    DataError::PriceUnavailable {
                        reason: format!("no price for instrument {} at {}", ins.0, d.0),
                    }
                })?;
                values.push(v);
            }
        }
        Ok(PriceView {
            instruments: instruments.to_vec(),
            dates,
            prices: values,
            data_version: self.version.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DataVersion, DatasetHandle, SchemaVersion, SourceId};
    use alfars_core::temporal::{Date, DateRange, ProdCtx, Timestamp, VisibilityCtx};

    fn version() -> DataVersion {
        DataVersion {
            dataset: DatasetHandle(0),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "price-v1".into(),
            created_at: Timestamp::from_u64(0),
            supersedes: None,
        }
    }

    #[test]
    fn lane4_data_pool_prices_roundtrip() {
        let pool = DataPool::new(version());
        let ins = InstrumentId::new(1);
        pool.insert(ins, TradingDate::from_days(10), 100.0);
        pool.insert(ins, TradingDate::from_days(11), 101.0);
        let window = DateRange::new(Date::from_days(10), Date::from_days(11)).unwrap();
        // cr-055: price mechanism tests carry no research boundary (ProdCtx,
        // pointwise equivalent); the lane dispatch has a dedicated test below.
        let view = pool
            .prices(&VisibilityCtx::Prod(ProdCtx), &[ins], window)
            .unwrap();
        assert_eq!(view.prices, vec![100.0, 101.0]);
        assert_eq!(view.dates.len(), 2);
        assert_eq!(view.data_version.fingerprint, "price-v1");
    }

    #[test]
    fn lane4_data_pool_price_unavailable_explicit() {
        let pool = DataPool::new(version());
        let ins = InstrumentId::new(1);
        pool.insert(ins, TradingDate::from_days(10), 100.0);
        let window = DateRange::new(Date::from_days(10), Date::from_days(12)).unwrap();
        assert!(matches!(
            pool.prices(&VisibilityCtx::Prod(ProdCtx), &[ins], window),
            Err(DataError::PriceUnavailable { .. })
        ));
    }
}

#[cfg(test)]
mod tests_extra {
    use super::*;
    use crate::{DataError, DatasetHandle, InstrumentId, SchemaVersion};
    use alfars_core::temporal::{Date, DateRange, ProdCtx, Timestamp, TradingDate, VisibilityCtx};

    fn version() -> crate::DataVersion {
        crate::DataVersion {
            dataset: DatasetHandle(0),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "price-v1".into(),
            created_at: Timestamp::from_u64(0),
            supersedes: None,
        }
    }

    #[test]
    fn lane4_price_version_mismatch() {
        // cr-042 data I-31: version is bound to the view; consumer-side checks
        // compare expected vs actual explicitly.
        let v1 = version();
        let mut v2 = v1.clone();
        v2.fingerprint = "price-v2".into();
        let pool = DataPool::new(v1.clone());
        let ins = InstrumentId::new(1);
        pool.insert(ins, TradingDate::from_days(10), 100.0);
        let view = pool
            .prices(
                &VisibilityCtx::Prod(ProdCtx),
                &[ins],
                DateRange::new(Date::from_days(10), Date::from_days(10)).unwrap(),
            )
            .unwrap();
        assert_eq!(view.data_version, v1);
        assert_ne!(view.data_version, v2);
        // Simulated consumer-side version validation: mismatch is explicitly rejected.
        assert!(view.data_version != v2);
    }

    #[test]
    fn lane4_data_pool_scope_bound() {
        // cr-042 data I-32: research/production pools do not share state.
        let a = DataPool::new(version());
        let b = DataPool::new(version());
        let ins = InstrumentId::new(1);
        a.insert(ins, TradingDate::from_days(10), 100.0);
        let window = DateRange::new(Date::from_days(10), Date::from_days(10)).unwrap();
        assert!(
            a.prices(&VisibilityCtx::Prod(ProdCtx), &[ins], window)
                .is_ok()
        );
        assert!(matches!(
            b.prices(&VisibilityCtx::Prod(ProdCtx), &[ins], window),
            Err(DataError::PriceUnavailable { .. })
        ));
    }

    #[test]
    fn lane4_prices_visibility_dispatch() {
        // cr-055: day-granularity dispatch — days beyond the ctx's upper
        // bound are not queried at all; admitted days still fail closed.
        let pool = DataPool::new(version());
        let ins = InstrumentId::new(1);
        pool.insert(ins, TradingDate::from_days(10), 100.0);
        pool.insert(ins, TradingDate::from_days(11), 101.0);
        let window = DateRange::new(Date::from_days(10), Date::from_days(11)).unwrap();
        // PseudoProd water mid-day10 (day 10 = 1970-01-11, cr-057): the
        // water's own day row is not visible — no day admitted at all.
        let pp = VisibilityCtx::PseudoProd(alfars_core::temporal::PseudoProdCtx::starting_at(
            Timestamp::from_micros(10 * 86_400_000_000 + 1_000_000),
        ));
        let view = pool.prices(&pp, &[ins], window).unwrap();
        assert!(view.dates.is_empty(), "water-day row not visible (cr-057)");
        assert!(view.prices.is_empty());
        // Research Date cutoff on day 10: only day 10.
        let rc = VisibilityCtx::Research(alfars_core::temporal::ResearchCtx::new(
            alfars_core::temporal::ResearchCutoff::on(TradingDate::from_days(10)),
            0,
        ));
        let view = pool.prices(&rc, &[ins], window).unwrap();
        assert_eq!(view.dates, vec![TradingDate::from_days(10)]);
        // Prod: no research boundary — both days (pointwise equivalent).
        let view = pool
            .prices(&VisibilityCtx::Prod(ProdCtx), &[ins], window)
            .unwrap();
        assert_eq!(view.prices, vec![100.0, 101.0]);
    }
}
