//! CR-176: local, memory-admitted work; all financial reductions stay serial.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use std::{collections::BTreeMap, panic::AssertUnwindSafe, sync::mpsc};

use rayon::prelude::*;

use super::super::LabError;
use super::library::{calculate_library_feature_bound, resource};
use alfars_core::time::DateRange;
use alfars_data::legacy::research::factor_inputs::DailyFactorInputs;
use alfars_expr::legacy::factor_warehouse::FactorRelease;
use alfars_expr::legacy::registry::FactorReservation;
use alfars_expr::{OperatorRegistry, parse_checked_program};

const STACK_BYTES: usize = 2 * 1024 * 1024;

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
                mpsc::channel::<(usize, std::thread::Result<Result<T, LabError>>)>();
            let (mut dispatched, mut consumed, mut running) = (0, 0, 0);
            let mut live = base;
            let mut ready = BTreeMap::new();
            let mut admission_failure = None;
            while consumed < costs.len() {
                for (index, result) in receiver.try_iter() {
                    running -= 1;
                    ready.insert(index, result);
                }
                if let Some(result) = ready.remove(&consumed) {
                    let result = result.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    consume(consumed, result?)?;
                    live -= *costs[consumed]
                        .as_ref()
                        .expect("dispatched cost was admitted");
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
                                Ok((own, total))
                            });
                    let (own, total) = match admission {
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
                        let _ = sender.send((index, result));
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
                let (index, result) = receiver.recv().map_err(resource)?;
                running -= 1;
                ready.insert(index, result);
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

pub(crate) struct FeatureJob<'a> {
    pub compatibility: Option<&'a super::super::research_stage_cache::Compatibility>,
    pub candidate: &'a super::super::factor_research::FactorCandidateSpec,
    pub reservation: &'a FactorReservation,
    pub release: &'a FactorRelease,
}

fn feature_costs(
    jobs: &[FeatureJob<'_>],
    inputs: &DailyFactorInputs,
    operators: &OperatorRegistry,
    symbols: &BTreeMap<u64, String>,
    window: DateRange,
) -> Vec<Result<u64, LabError>> {
    jobs.iter()
        .map(|job| {
            let base = parse_checked_program(&job.candidate.expression, operators)
                .map_err(|e| resource(format!("checked feature: {e:?}")))?;
            let expression = super::super::scheduler::factor_direction_expression(
                base,
                job.candidate.direction,
                operators,
            )?;
            let (_, cold) = super::library::partitioned_feature_allocation(
                job.candidate,
                &expression,
                operators,
                inputs.dates().len(),
                inputs.instruments().len(),
                0,
                u64::MAX,
                inputs.security_code_history(),
            )?;
            let cache = super::library::factor_cache_unit(job, inputs, symbols, window)?;
            let Some(path) = cache.as_ref().and_then(|unit| unit.completed()) else {
                return Ok(cold);
            };
            let (dates, instruments) = inputs
                .research_cache_axes(symbols, window)
                .map_err(|e| resource(format!("cache axes: {e}")))?;
            let cells = dates
                .len()
                .checked_mul(instruments.len())
                .ok_or_else(|| resource("cache axes overflow"))?;
            let restore =
                super::super::records::FactorValueRecord::stage_cache_allocation(path, Some(cells))
                    .map_err(|e| resource(format!("cache restore admission: {e}")))?;
            // A completed unit is decoded, never recomputed: read_stage_cache
            // restores it and check_payload fails closed when the payload or its
            // binding changed (strat_library_research.rs:303-327). The cold
            // evaluation bound therefore cannot be consumed by this job, and
            // reserving it collapses the pool width: measured 2 of 8 workers at
            // top-4000 geometry, ~9% of a 16-core host while ~2.5 GiB resident.
            Ok(restore)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn feature_stream(
    pool: &ResearchPool,
    jobs: &[FeatureJob<'_>],
    env: &alfars_data::AssembledDataEnv,
    inputs: &DailyFactorInputs,
    operators: &OperatorRegistry,
    window: DateRange,
    retained: u64,
    consume: impl FnMut(usize, super::super::records::FactorValueRecord) -> Result<(), LabError>,
) -> Result<(), LabError> {
    let costs = feature_costs(jobs, inputs, operators, &env.symbol_ids, window);
    let registry = &env.registry;
    let symbols = &env.symbol_ids;
    pool.stream(
        &costs,
        |i, cap| {
            let job = &jobs[i];
            calculate_library_feature_bound(
                job.compatibility,
                job.candidate,
                job.reservation,
                job.release,
                registry,
                symbols,
                inputs,
                operators,
                window,
                retained + pool.overhead,
                cap,
            )
        },
        consume,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn feature_batch(
    pool: &ResearchPool,
    jobs: &[FeatureJob<'_>],
    first: usize,
    env: &alfars_data::AssembledDataEnv,
    inputs: &DailyFactorInputs,
    operators: &OperatorRegistry,
    window: DateRange,
    retained: u64,
) -> Result<Vec<Result<super::super::records::FactorValueRecord, LabError>>, LabError> {
    // Labels must be acquired by the mutable coordinator after the first
    // feature alone. No other result owner may be resident at that boundary.
    let count = if first == 0 { 1 } else { pool.workers }.min(jobs.len() - first);
    let jobs = &jobs[first..first + count];
    let costs = feature_costs(jobs, inputs, operators, &env.symbol_ids, window)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let width = pool.width(&costs)?;
    eprintln!(
        "FEATURE_BATCH first={} width={width} workers={}",
        first + 1,
        pool.workers
    );
    let registry = &env.registry;
    let symbols = &env.symbol_ids;
    pool.map(&costs, |i, cap| {
        let job = &jobs[i];
        calculate_library_feature_bound(
            job.compatibility,
            job.candidate,
            job.reservation,
            job.release,
            registry,
            symbols,
            inputs,
            operators,
            window,
            retained + pool.overhead,
            cap,
        )
    })
}
