//! Pure Stratum-0 bounded thread-pool and memory-admission leaf (ADR-020).
//!
//! Local, memory-admitted parallel work; all financial reductions stay serial.
//! Zero legacy imports and zero internal dependencies beyond `crate::error::LabError`.

use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use rayon::prelude::*;

use crate::error::LabError;

const STACK_BYTES: usize = 2 * 1024 * 1024;

fn resource(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("parallel research pool: {detail}"),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Workers(usize);

impl Workers {
    pub(crate) fn count(self) -> usize {
        self.0
    }

    pub(crate) fn overhead(self) -> Result<u64, LabError> {
        if self.0 == 1 {
            return Ok(0);
        }
        (self.0 as u64)
            .checked_mul((STACK_BYTES + 64 * 1024) as u64)
            .and_then(|n| n.checked_add(1024 * 1024))
            .ok_or_else(|| resource("parallel pool allocation overflow"))
    }

    pub(crate) fn admit(self, retained: u64, cap: u64) -> Result<u64, LabError> {
        retained
            .checked_add(self.overhead()?)
            .filter(|n| *n <= cap)
            .ok_or_else(|| resource("retained phase and all worker stacks exceed cap"))
    }

    #[cfg(test)]
    pub(crate) fn for_test(count: usize) -> Self {
        assert!(count >= 1);
        Self(count)
    }

    /// Resolve worker count capped at host `available_parallelism()`:
    /// explicit `requested` > `RAYON_NUM_THREADS` > (`available` if
    /// `default_to_available` else `1`).
    pub(crate) fn resolve(
        requested: Option<usize>,
        default_to_available: bool,
    ) -> Result<Self, LabError> {
        let available = std::thread::available_parallelism()
            .map_err(resource)?
            .get();
        let wanted = match requested {
            Some(0) => return Err(resource("max_threads must be a positive integer")),
            Some(n) => n,
            None => match std::env::var("RAYON_NUM_THREADS") {
                Ok(value) => value
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| resource("RAYON_NUM_THREADS must be a positive integer"))?,
                Err(std::env::VarError::NotPresent) => {
                    if default_to_available {
                        available
                    } else {
                        1
                    }
                }
                Err(error) => return Err(resource(error)),
            },
        };
        Ok(Self(wanted.min(available).max(1)))
    }

    pub(crate) fn from_env() -> Result<Self, LabError> {
        Self::resolve(None, false)
    }

    pub(crate) fn capped(self, max_jobs: usize) -> Self {
        Self(self.0.min(max_jobs.max(1)).max(1))
    }
}

pub(crate) struct ResearchPool {
    pool: Option<rayon::ThreadPool>,
    threads: Vec<std::thread::JoinHandle<()>>,
    exited: std::sync::Arc<AtomicUsize>,
    workers: usize,
    overhead: u64,
    shared: u64,
    cap: u64,
    active: AtomicUsize,
    peak_active: AtomicUsize,
    peak_grant: std::sync::atomic::AtomicU64,
    peak_pending: AtomicUsize,
    refills_while_active: AtomicUsize,
    started: Instant,
}

impl ResearchPool {
    pub(crate) fn new(workers: Workers, shared: u64, cap: u64) -> Result<Self, LabError> {
        // Charge every created worker, even while a memory-limited batch leaves
        // some idle. The control reserve includes all bounded job/result slots.
        let overhead = workers.overhead()?;
        let admitted = workers.admit(shared, cap)?;
        let mut threads = Vec::with_capacity(workers.0);
        let exited = std::sync::Arc::new(AtomicUsize::new(0));
        let pool = if workers.0 == 1 {
            None
        } else {
            let built = rayon::ThreadPoolBuilder::new()
                .num_threads(workers.0)
                .stack_size(STACK_BYTES)
                .thread_name(|i| format!("research-{i}"))
                .spawn_handler(|thread| {
                    let exited = exited.clone();
                    let handle = std::thread::Builder::new()
                        .name(thread.name().unwrap_or("research").to_owned())
                        .stack_size(STACK_BYTES)
                        .spawn(move || {
                            thread.run();
                            exited.fetch_add(1, Ordering::SeqCst);
                        })?;
                    threads.push(handle);
                    Ok(())
                })
                .build();
            match built {
                Ok(pool) => Some(pool),
                Err(error) => {
                    // Rayon terminates a partially built registry. Retain its
                    // stack debit until each successfully spawned thread exits.
                    for thread in threads {
                        let _ = thread.join();
                    }
                    return Err(resource(error));
                }
            }
        };
        tracing::debug!(
            workers = workers.0,
            shared,
            overhead,
            cap,
            "RESEARCH_POOL initialized"
        );
        Ok(Self {
            pool,
            threads,
            exited,
            workers: workers.0,
            overhead,
            shared,
            cap,
            active: AtomicUsize::new(0),
            peak_active: AtomicUsize::new(0),
            peak_grant: std::sync::atomic::AtomicU64::new(admitted),
            peak_pending: AtomicUsize::new(0),
            refills_while_active: AtomicUsize::new(0),
            started: Instant::now(),
        })
    }

    pub(crate) fn width(&self, costs: &[u64]) -> Result<usize, LabError> {
        let mut total = self
            .shared
            .checked_add(self.overhead)
            .ok_or_else(|| resource("parallel shared allocation overflow"))?;
        let mut width = 0;
        for cost in costs.iter().take(self.workers) {
            let next = total
                .checked_add(*cost)
                .ok_or_else(|| resource("parallel working allocation overflow"))?;
            if next > self.cap {
                if width == 0 {
                    return Err(resource(format!(
                        "parallel singleton requires {next} bytes; cap {}",
                        self.cap
                    )));
                }
                break;
            }
            total = next;
            width += 1;
        }
        self.peak_grant.fetch_max(total, Ordering::Relaxed);
        Ok(width)
    }

    pub(crate) fn map<T: Send>(
        &self,
        costs: &[u64],
        job: impl Fn(usize, u64) -> T + Sync + Send,
    ) -> Result<Vec<T>, LabError> {
        let width = self.width(costs)?;
        let evaluate = |i: usize| {
            let count = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_active.fetch_max(count, Ordering::SeqCst);
            struct Active<'a>(&'a AtomicUsize);
            impl Drop for Active<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let _active = Active(&self.active);
            // width() already checked this sum and every concurrent grant.
            job(i, self.shared + self.overhead + costs[i])
        };
        Ok(match &self.pool {
            Some(pool) => pool.install(|| (0..width).into_par_iter().map(evaluate).collect()),
            None => (0..width).map(evaluate).collect(),
        })
    }

    pub(crate) fn overhead(&self) -> u64 {
        self.overhead
    }

    /// Keep whole grants until ordered consumption has dropped each result.
    pub(crate) fn stream<T: Send>(
        &self,
        costs: &[Result<u64, LabError>],
        job: impl Fn(usize, u64) -> Result<T, LabError> + Sync,
        mut consume: impl FnMut(usize, T) -> Result<(), LabError>,
    ) -> Result<(), LabError> {
        let base = self.shared + self.overhead;
        let execute = |i: usize, grant: u64| {
            let count = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_active.fetch_max(count, Ordering::SeqCst);
            struct Active<'a>(&'a AtomicUsize);
            impl Drop for Active<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let _active = Active(&self.active);
            job(i, grant)
        };
        let Some(pool) = &self.pool else {
            for (i, cost) in costs.iter().enumerate() {
                let cost = *cost.as_ref().map_err(Clone::clone)?;
                self.width(&[cost])?;
                self.peak_pending.fetch_max(1, Ordering::SeqCst);
                consume(i, execute(i, base + cost)?)?;
            }
            return Ok(());
        };
        // The calling coordinator does not occupy a compute worker. In
        // particular, receiving on this channel cannot starve a one-slot job.
        pool.in_place_scope(|scope| {
            let (sender, receiver) =
                mpsc::channel::<(usize, u64, std::thread::Result<Result<T, LabError>>)>();
            let (mut dispatched, mut consumed, mut running) = (0, 0, 0);
            let mut live = base;
            let mut ready = BTreeMap::new();
            let mut admission_failure = None;
            while consumed < costs.len() {
                for (index, cost, result) in receiver.try_iter() {
                    running -= 1;
                    ready.insert(index, (cost, result));
                }
                if let Some((admitted_cost, result)) = ready.remove(&consumed) {
                    let result = result.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    consume(consumed, result?)?;
                    live -= admitted_cost;
                    consumed += 1;
                }
                while dispatched < costs.len()
                    && admission_failure.is_none()
                    && running < self.workers
                    && dispatched - consumed < 2 * self.workers
                {
                    let admission =
                        costs[dispatched]
                            .as_ref()
                            .map_err(Clone::clone)
                            .and_then(|&cost| {
                                let own = base
                                    .checked_add(cost)
                                    .ok_or_else(|| resource("feature grant overflow"))?;
                                if own > self.cap {
                                    return Err(resource("parallel feature singleton exceeds cap"));
                                }
                                let total = live
                                    .checked_add(cost)
                                    .ok_or_else(|| resource("live feature grants overflow"))?;
                                Ok((cost, own, total))
                            });
                    let (cost, own, total) = match admission {
                        Ok(grants) => grants,
                        Err(error) => {
                            // This belongs to the next undispatched index.
                            // Earlier computation/consumer failures take priority.
                            admission_failure = Some(error);
                            break;
                        }
                    };
                    if total > self.cap {
                        break;
                    }
                    let index = dispatched;
                    if dispatched >= self.workers && self.active.load(Ordering::SeqCst) > 0 {
                        self.refills_while_active.fetch_add(1, Ordering::SeqCst);
                    }
                    let sender = sender.clone();
                    let execute = &execute;
                    scope.spawn(move |_| {
                        // Always notify the coordinator, even on panic; scope
                        // exit still joins every started task before unwinding.
                        let result =
                            std::panic::catch_unwind(AssertUnwindSafe(|| execute(index, own)));
                        let _ = sender.send((index, cost, result));
                    });
                    live = total;
                    dispatched += 1;
                    running += 1;
                    self.peak_pending
                        .fetch_max(dispatched - consumed, Ordering::SeqCst);
                    self.peak_grant.fetch_max(live, Ordering::SeqCst);
                }
                if consumed == costs.len() {
                    break;
                }
                if consumed == dispatched
                    && let Some(error) = admission_failure.take()
                {
                    return Err(error);
                }
                if ready.contains_key(&consumed) {
                    continue;
                }
                let (index, cost, result) = receiver.recv().map_err(resource)?;
                running -= 1;
                ready.insert(index, (cost, result));
            }
            Ok(())
        })
    }

    #[cfg(test)]
    pub(crate) fn pending(&self) -> usize {
        self.peak_pending.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn refills(&self) -> usize {
        self.refills_while_active.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn exits(&self) -> std::sync::Arc<AtomicUsize> {
        self.exited.clone()
    }

    pub(crate) fn workers(&self) -> usize {
        self.workers
    }

    pub(crate) fn peak_active(&self) -> usize {
        self.peak_active.load(Ordering::SeqCst)
    }

    pub(crate) fn peak_allocation(&self) -> u64 {
        self.peak_grant.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn measurements(&self) -> (usize, u64) {
        (
            self.peak_active.load(Ordering::SeqCst),
            self.peak_grant.load(Ordering::SeqCst),
        )
    }
}

impl Drop for ResearchPool {
    fn drop(&mut self) {
        // Rayon Drop signals termination but does not join OS threads. Join
        // them here before the next phase can spend this pool's stack debit.
        drop(self.pool.take());
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        tracing::debug!(
            workers = self.workers,
            exited = self.exited.load(Ordering::SeqCst),
            peak_active = self.peak_active.load(Ordering::Relaxed),
            peak_pending = self.peak_pending.load(Ordering::Relaxed),
            refills_while_active = self.refills_while_active.load(Ordering::Relaxed),
            peak_grant = self.peak_grant.load(Ordering::Relaxed),
            cap = self.cap,
            elapsed_seconds = self.started.elapsed().as_secs_f64(),
            "RESEARCH_POOL_DONE"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_resolve_and_budget_checks() {
        assert!(matches!(
            Workers::resolve(Some(0), true),
            Err(LabError::ResourceLimit { .. })
        ));
        let single = Workers::for_test(1);
        assert_eq!(single.count(), 1);
        assert_eq!(single.overhead().unwrap(), 0);
        assert_eq!(single.admit(100, 100).unwrap(), 100);
        assert!(matches!(
            single.admit(101, 100),
            Err(LabError::ResourceLimit { .. })
        ));

        let multi = Workers::for_test(2);
        let oh = multi.overhead().unwrap();
        assert!(oh > 0);
        assert_eq!(multi.capped(1).count(), 1);
        assert_eq!(multi.capped(0).count(), 1);
        assert!(matches!(
            multi.admit(1, oh),
            Err(LabError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn research_pool_stream_tracks_admitted_costs_and_joins_threads_on_drop() {
        let workers = Workers::for_test(2);
        let shared = 1024_u64;
        let overhead = workers.overhead().unwrap();
        let cap = shared + overhead + 512;
        let exits = {
            let pool = ResearchPool::new(workers, shared, cap).unwrap();
            let costs = vec![Ok(256), Ok(256), Ok(256), Ok(256)];
            let mut seen = Vec::new();
            pool.stream(
                &costs,
                |idx, grant| {
                    assert!(grant <= cap);
                    Ok(idx * 10)
                },
                |idx, val| {
                    seen.push((idx, val));
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(seen, vec![(0, 0), (1, 10), (2, 20), (3, 30)]);
            assert!(pool.pending() >= 1);
            let _ = pool.refills();
            let (peak_active, peak_grant) = pool.measurements();
            assert!(peak_active >= 1);
            assert!(peak_grant <= cap);
            pool.exits()
        };
        assert_eq!(exits.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn research_pool_stream_propagates_admission_error_after_prior_items() {
        let workers = Workers::for_test(2);
        let shared = 1024_u64;
        let overhead = workers.overhead().unwrap();
        let cap = shared + overhead + 1024;
        let pool = ResearchPool::new(workers, shared, cap).unwrap();
        let costs = vec![
            Ok(128),
            Err(LabError::ResourceLimit {
                detail: "synthetic admission error".into(),
            }),
        ];
        let mut consumed = Vec::new();
        let err = pool
            .stream(
                &costs,
                |idx, _| Ok(idx),
                |idx, val| {
                    consumed.push((idx, val));
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(consumed, vec![(0, 0)]);
        assert!(matches!(err, LabError::ResourceLimit { .. }));
    }
}
