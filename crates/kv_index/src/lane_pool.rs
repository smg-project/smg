//! Lanes steal whole workers so one lane at a time applies each engine rank's events in FIFO order.

use std::{
    collections::VecDeque,
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Mutex, MutexGuard, PoisonError,
    },
    thread::Thread,
    time::{Duration, Instant},
};

use crossbeam_utils::CachePadded;

const IDLE: u8 = 0;
const READY: u8 = 1;
const RUNNING: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanePoolConfig {
    pub lanes: usize,
    pub max_workers: usize,
    pub depth_cap: usize,
    pub batch: usize,
    /// Least queued events on a non-serving lane's first ready worker before another lane steals
    /// it; zero disables this fallback for stalled lanes.
    pub steal_after: usize,
}

/// The event handed back by [`LanePool::enqueue`] when the worker's queue is at its cap.
pub struct QueueFull<E>(pub E);

impl<E> fmt::Debug for QueueFull<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("QueueFull")
    }
}

/// What a lane does after its `pump` or `wait` hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Continue,
    Stop,
}

/// Worker slot and state. State is `None` initially and again when [`LaneHooks::apply`] takes it.
pub struct Claimed<'a, W> {
    pub worker: u32,
    pub state: &'a mut Option<W>,
}

/// Hooks for [`LanePool::run_lane`], also accepted as an `(apply, pump, wait)` tuple.
pub trait LaneHooks<W, E> {
    /// Apply one event with exclusive access to this worker's state.
    fn apply(&mut self, claimed: Claimed<'_, W>, event: E);

    /// Accept input without blocking at the start of each turn.
    fn pump(&mut self) -> Control {
        Control::Continue
    }

    /// If the lane finds no work locally or by stealing, it may block for a bounded time on ingress
    /// or in [`LanePool::park_lane`].
    fn wait(&mut self) -> Control;
}

impl<W, E, A, P, T> LaneHooks<W, E> for (A, P, T)
where
    A: FnMut(Claimed<'_, W>, E),
    P: FnMut() -> Control,
    T: FnMut() -> Control,
{
    fn apply(&mut self, claimed: Claimed<'_, W>, event: E) {
        (self.0)(claimed, event);
    }

    fn pump(&mut self) -> Control {
        (self.1)()
    }

    fn wait(&mut self) -> Control {
        (self.2)()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolMetrics {
    pub enqueued: u64,
    pub applied: u64,
    pub rejected: u64,
    pub steals: u64,
    /// Events waiting now (those being applied by a lane count until the batch ends).
    pub queued: usize,
    pub max_depth: usize,
    pub max_queued: usize,
    pub busy_ns: u64,
    pub idle_ns: u64,
}

const KEEP_CAPACITY: usize = 256;

struct WorkerSlot<W, E> {
    state: AtomicU8,
    queue: Mutex<VecDeque<E>>,
    /// Only the lane that moved the slot from READY to RUNNING takes this lock, so it is never
    /// contended; it is a lock rather than a cell so the exclusivity is the type system's.
    held: Mutex<Option<W>>,
}

struct Lane {
    ready: Mutex<VecDeque<u32>>,
    parked: AtomicBool,
    serving: AtomicBool,
    thread: Mutex<Option<Thread>>,
    busy_ns: AtomicU64,
    idle_ns: AtomicU64,
    enqueued: AtomicU64,
    rejected: AtomicU64,
    applied: AtomicU64,
    steals: AtomicU64,
    max_depth: AtomicUsize,
    max_queued: AtomicUsize,
}

const SAMPLE_EVERY: u64 = 256;

pub struct LanePool<W, E> {
    config: LanePoolConfig,
    workers: Box<[CachePadded<WorkerSlot<W, E>>]>,
    lanes: Box<[CachePadded<Lane>]>,
    /// A stale bit can cost an empty probe and a missed bit can delay a steal by a batch.
    stealable: Box<[CachePadded<AtomicU64>]>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<W: Send, E: Send> LanePool<W, E> {
    #[must_use]
    pub fn new(config: LanePoolConfig) -> Self {
        assert!(config.lanes > 0, "a lane pool needs at least one lane");
        assert!(
            config.max_workers > 0,
            "a lane pool needs at least one worker slot"
        );
        assert!(
            config.depth_cap > 0,
            "a lane pool needs a positive depth cap"
        );
        assert!(config.batch > 0, "a lane pool needs a positive batch");
        Self {
            config,
            workers: (0..config.max_workers)
                .map(|_| {
                    CachePadded::new(WorkerSlot {
                        state: AtomicU8::new(IDLE),
                        queue: Mutex::new(VecDeque::new()),
                        held: Mutex::new(None),
                    })
                })
                .collect(),
            stealable: (0..config.lanes.div_ceil(64))
                .map(|_| CachePadded::new(AtomicU64::new(0)))
                .collect(),
            lanes: (0..config.lanes)
                .map(|_| {
                    CachePadded::new(Lane {
                        ready: Mutex::new(VecDeque::new()),
                        parked: AtomicBool::new(false),
                        serving: AtomicBool::new(false),
                        thread: Mutex::new(None),
                        busy_ns: AtomicU64::new(0),
                        idle_ns: AtomicU64::new(0),
                        enqueued: AtomicU64::new(0),
                        rejected: AtomicU64::new(0),
                        applied: AtomicU64::new(0),
                        steals: AtomicU64::new(0),
                        max_depth: AtomicUsize::new(0),
                        max_queued: AtomicUsize::new(0),
                    })
                })
                .collect(),
        }
    }

    #[must_use]
    pub fn config(&self) -> &LanePoolConfig {
        &self.config
    }

    /// Enqueue never waits for queue space; the caller must keep a refused event and retry it or
    /// resync the rank, since a lost event can leave the index wrong for the block's lifetime.
    pub fn enqueue(&self, lane: usize, worker: u32, event: E) -> Result<(), QueueFull<E>> {
        let slot = &self.workers[worker as usize];
        let me = &self.lanes[lane];
        let depth = {
            let mut queue = lock(&slot.queue);
            if queue.len() >= self.config.depth_cap {
                drop(queue);
                me.rejected.fetch_add(1, Ordering::Relaxed);
                return Err(QueueFull(event));
            }
            queue.push_back(event);
            queue.len()
        };
        me.enqueued.fetch_add(1, Ordering::Relaxed);
        me.max_depth.fetch_max(depth, Ordering::Relaxed);
        if slot
            .state
            .compare_exchange(IDLE, READY, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            self.make_ready(lane, worker);
        }
        Ok(())
    }

    #[must_use]
    pub fn depth(&self, worker: u32) -> usize {
        lock(&self.workers[worker as usize].queue).len()
    }

    /// Events queued across all workers now (enqueued minus applied, summed over lanes).
    #[must_use]
    pub fn queued(&self) -> usize {
        let (mut enqueued, mut applied) = (0u64, 0u64);
        for lane in &self.lanes {
            enqueued += lane.enqueued.load(Ordering::Relaxed);
            applied += lane.applied.load(Ordering::Relaxed);
        }
        usize::try_from(enqueued.saturating_sub(applied)).unwrap_or(usize::MAX)
    }

    #[must_use]
    pub fn metrics(&self) -> PoolMetrics {
        let mut metrics = PoolMetrics::default();
        for lane in &self.lanes {
            metrics.enqueued += lane.enqueued.load(Ordering::Relaxed);
            metrics.rejected += lane.rejected.load(Ordering::Relaxed);
            metrics.applied += lane.applied.load(Ordering::Relaxed);
            metrics.steals += lane.steals.load(Ordering::Relaxed);
            metrics.busy_ns += lane.busy_ns.load(Ordering::Relaxed);
            metrics.idle_ns += lane.idle_ns.load(Ordering::Relaxed);
            metrics.max_depth = metrics
                .max_depth
                .max(lane.max_depth.load(Ordering::Relaxed));
            metrics.max_queued = metrics
                .max_queued
                .max(lane.max_queued.load(Ordering::Relaxed));
        }
        metrics.queued = metrics
            .enqueued
            .saturating_sub(metrics.applied)
            .try_into()
            .unwrap_or(usize::MAX);
        metrics
    }

    fn make_ready(&self, lane: usize, worker: u32) {
        let target = &self.lanes[lane];
        lock(&target.ready).push_back(worker);
        if target.serving.load(Ordering::Relaxed) {
            self.mark_stealable(lane, true);
        }
        if Self::take_parked(target) {
            Self::unpark(target);
        } else {
            for (index, other) in self.lanes.iter().enumerate() {
                if index != lane && Self::take_parked(other) {
                    Self::unpark(other);
                    break;
                }
            }
        }
    }

    // Read SeqCst before swapping so unparked lanes stay shared instead of taking RFO invalidations.
    fn take_parked(lane: &Lane) -> bool {
        lane.parked.load(Ordering::SeqCst) && lane.parked.swap(false, Ordering::SeqCst)
    }

    fn unpark(lane: &Lane) {
        if let Some(thread) = lock(&lane.thread).as_ref() {
            thread.unpark();
        }
    }

    /// Take the oldest local ready worker or, if none, try stealing another lane's oldest.
    pub fn run_lane(&self, lane: usize, hooks: &mut impl LaneHooks<W, E>) {
        let me = &self.lanes[lane];
        *lock(&me.thread) = Some(std::thread::current());
        let mut seed = (lane as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        loop {
            if hooks.pump() == Control::Stop {
                break;
            }
            let next = lock(&me.ready)
                .pop_front()
                .or_else(|| self.steal(lane, &mut seed));
            let Some(worker) = next else {
                let started = Instant::now();
                let control = hooks.wait();
                me.idle_ns
                    .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if control == Control::Stop {
                    break;
                }
                continue;
            };
            self.serve(lane, worker, hooks);
        }
        *lock(&me.thread) = None;
    }

    /// Park for up to `timeout`.
    pub fn park_lane(&self, lane: usize, timeout: Duration) {
        let me = &self.lanes[lane];
        me.parked.store(true, Ordering::SeqCst);
        // An enqueue that pushed before this check is seen here; one that pushes after it sees
        // the flag (both go through the list's lock) and unparks, which a later park consumes.
        if lock(&me.ready).is_empty() {
            std::thread::park_timeout(timeout);
        }
        me.parked.store(false, Ordering::SeqCst);
    }

    /// Hint for idle lanes about serving lanes with more work.
    #[must_use]
    pub fn has_stealable(&self) -> bool {
        self.stealable
            .iter()
            .any(|word| word.load(Ordering::Relaxed) != 0)
    }

    fn mark_stealable(&self, lane: usize, on: bool) {
        let word = &self.stealable[lane / 64];
        let bit = 1u64 << (lane % 64);
        if on {
            word.fetch_or(bit, Ordering::Relaxed);
        } else {
            word.fetch_and(!bit, Ordering::Relaxed);
        }
    }

    fn steal(&self, lane: usize, seed: &mut u64) -> Option<u32> {
        if self.lanes.len() == 1 {
            return None;
        }
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        let start = (*seed % self.stealable.len() as u64) as usize;
        for step in 0..self.stealable.len() {
            let index = (start + step) % self.stealable.len();
            let mut word = self.stealable[index].load(Ordering::Relaxed);
            if index == lane / 64 {
                word &= !(1u64 << (lane % 64));
            }
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let victim = index * 64 + bit;
                let Ok(mut ready) = self.lanes[victim].ready.try_lock() else {
                    continue;
                };
                let taken = ready.pop_front();
                if ready.is_empty() {
                    self.mark_stealable(victim, false);
                }
                drop(ready);
                if let Some(worker) = taken {
                    self.lanes[lane].steals.fetch_add(1, Ordering::Relaxed);
                    return Some(worker);
                }
            }
        }
        if self.config.steal_after == 0 {
            return None;
        }
        let count = self.lanes.len();
        let start = (*seed % count as u64) as usize;
        for step in 0..count {
            let victim = (start + step) % count;
            if victim == lane || self.lanes[victim].serving.load(Ordering::Relaxed) {
                continue;
            }
            let Ok(mut ready) = self.lanes[victim].ready.try_lock() else {
                continue;
            };
            let Some(&worker) = ready.front() else {
                continue;
            };
            if lock(&self.workers[worker as usize].queue).len() < self.config.steal_after {
                continue;
            }
            ready.pop_front();
            drop(ready);
            self.lanes[lane].steals.fetch_add(1, Ordering::Relaxed);
            return Some(worker);
        }
        None
    }

    fn serve(&self, lane: usize, worker: u32, hooks: &mut impl LaneHooks<W, E>) {
        let slot = &self.workers[worker as usize];
        let claimed = slot
            .state
            .compare_exchange(READY, RUNNING, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok();
        debug_assert!(claimed, "a ready worker is claimed by exactly one lane");
        let me = &self.lanes[lane];
        me.serving.store(true, Ordering::Relaxed);
        if !lock(&me.ready).is_empty() {
            self.mark_stealable(lane, true);
        }
        let started = Instant::now();
        let mut applied = 0;
        {
            let mut held = lock(&slot.held);
            while applied < self.config.batch {
                let event = {
                    let mut queue = lock(&slot.queue);
                    let event = queue.pop_front();
                    if event.is_none() && queue.capacity() > KEEP_CAPACITY {
                        queue.shrink_to(KEEP_CAPACITY);
                    }
                    event
                };
                let Some(event) = event else {
                    break;
                };
                hooks.apply(
                    Claimed {
                        worker,
                        state: &mut held,
                    },
                    event,
                );
                applied += 1;
            }
        }
        me.busy_ns
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let total = me.applied.fetch_add(applied as u64, Ordering::Relaxed) + applied as u64;
        me.serving.store(false, Ordering::Relaxed);
        self.mark_stealable(lane, false);
        if total / SAMPLE_EVERY != (total - applied as u64) / SAMPLE_EVERY {
            me.max_queued.fetch_max(self.queued(), Ordering::Relaxed);
        }
        slot.state.store(IDLE, Ordering::Release);
        // Recheck after publishing IDLE. Enqueues that saw RUNNING relied on us to schedule.
        // If an enqueue races this check, only the winner of IDLE → READY schedules the worker.
        let pending = !lock(&slot.queue).is_empty();
        if pending
            && slot
                .state
                .compare_exchange(IDLE, READY, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            self.make_ready(lane, worker);
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/lane_pool/tests.rs"]
mod tests;
