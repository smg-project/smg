//! A worker's shared runtime state: what a same-URL replacement inherits.

use std::{
    any::Any,
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt,
    marker::PhantomData,
    sync::{
        atomic::{
            fence, AtomicBool, AtomicI64, AtomicIsize, AtomicU64, AtomicU8, AtomicUsize, Ordering,
        },
        Arc, OnceLock, Weak,
    },
    thread::Builder,
    time::{Duration, Instant},
};

use arc_swap::{ArcSwap, ArcSwapOption};
use parking_lot::{Condvar, Mutex, MutexGuard};
use tokio::{runtime::Handle, sync::Notify};

use crate::{
    health::circuit_breaker::{CircuitBreaker, CircuitState},
    metrics::writers::Metrics,
};

/// Called lock-free, outside any `WorkerRuntime` mutex, immediately after the atomic load counter
/// update.
pub trait WorkerLoadObserver: Send + Sync + fmt::Debug {
    /// Called immediately after `load_counter` increased.
    fn on_load_incremented(&self);

    /// Called immediately after `load_counter` decreased.
    fn on_load_decremented(&self);
}

/// RAII handle that unregisters a [`WorkerLoadObserver`] from its [`WorkerRuntime`] on drop.
#[derive(Debug)]
pub struct LoadObserverGuard {
    runtime: Weak<WorkerRuntime>,
    id: u64,
}

impl Drop for LoadObserverGuard {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.upgrade() {
            runtime.unregister_load_observer(self.id);
        }
    }
}

type LoadObserverEntry = (u64, Arc<dyn WorkerLoadObserver>);

/// Called synchronously and sequentially (never nested) on the publishing thread, outside any
/// `WorkerRuntime` or `WorkerRegistry` mutex, after published readiness changes.
///
/// May run inside routing reads (`routing_state`, `circuit_breaker_state`, `is_available`) that
/// republish a breaker timeout or stale state, so callbacks must stay fast and non-blocking.
pub trait WorkerReadinessObserver: Send + Sync + fmt::Debug {
    /// Called after published state changes whether the worker is routable ignoring overload, or
    /// marks published state stale; re-read live readiness via the current handle's
    /// `routing_state()` so a stale state is republished and cleared.
    fn on_readiness_changed(&self);
}

/// RAII handle that unregisters a [`WorkerReadinessObserver`] from its [`WorkerRuntime`] on drop.
#[derive(Debug)]
pub struct ReadinessObserverGuard {
    runtime: Weak<WorkerRuntime>,
    id: u64,
}

impl Drop for ReadinessObserverGuard {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.upgrade() {
            runtime.unregister_readiness_observer(self.id);
        }
    }
}

#[derive(Clone, Debug)]
struct ReadinessObserverEntry(u64, Option<Arc<dyn WorkerReadinessObserver>>);

impl Drop for ReadinessObserverEntry {
    fn drop(&mut self) {
        if let Some(observer) = self.1.take() {
            WorkerRuntime::drop_isolated(observer, std::thread::panicking());
        }
    }
}

type DeferredEntry = (Arc<WorkerRuntime>, usize, u64);
type DeferredReadiness = (usize, [Option<DeferredEntry>; 2], VecDeque<DeferredEntry>);
type PendingEntry = (u64, usize, u64);
type PendingReadiness = ([PendingEntry; 4], VecDeque<PendingEntry>);
type PendingBatch = (Option<(usize, u64)>, Vec<(usize, u64)>);

static NEXT_READINESS_SCOPE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_WAKE_SCOPE_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_WAKE_FALLBACK_COUNT: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_WAKE_SCOPES: Mutex<Vec<(std::thread::ThreadId, u64, usize, u64)>> =
    Mutex::new(Vec::new());
type OverflowWakeItem = (Arc<dyn AvailableWaker>, Arc<AvailableAggregate>);

struct OverflowWakeQueue {
    pending: VecDeque<OverflowWakeItem>,
    present: BTreeSet<(usize, usize)>,
    worker_running: bool,
}

struct OverflowWakeState {
    queue: Mutex<OverflowWakeQueue>,
    wake: Condvar,
    has_unspawned: AtomicBool,
}

static OVERFLOW_WAKES: OnceLock<OverflowWakeState> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static TEST_OVERFLOW_WAKES: std::cell::Cell<Option<&'static OverflowWakeState>> =
        const { std::cell::Cell::new(None) };
    static TEST_OVERFLOW_SPAWN_FAIL_BUDGET: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

fn new_overflow_wake_state() -> OverflowWakeState {
    OverflowWakeState {
        queue: Mutex::new(OverflowWakeQueue {
            pending: VecDeque::new(),
            present: BTreeSet::new(),
            worker_running: false,
        }),
        wake: Condvar::new(),
        has_unspawned: AtomicBool::new(false),
    }
}

fn overflow_wake_state() -> &'static OverflowWakeState {
    #[cfg(test)]
    if let Some(state) = TEST_OVERFLOW_WAKES
        .try_with(std::cell::Cell::get)
        .ok()
        .flatten()
    {
        return state;
    }
    OVERFLOW_WAKES.get_or_init(new_overflow_wake_state)
}

thread_local! {
    static DEFERRED_READINESS: RefCell<DeferredReadiness> =
        const { RefCell::new((0, [None, None], VecDeque::new())) };
    static PENDING_READINESS: RefCell<PendingReadiness> =
        const { RefCell::new(([(0, 0, 0); 4], VecDeque::new())) };
    static DEFERRED_AVAILABLE_WAKES: RefCell<(usize, VecDeque<PendingAvailableWake>)> =
        const { RefCell::new((0, VecDeque::new())) };
    static LOCAL_AGG_EPOCH_STEPS: RefCell<Vec<(usize, u64)>> = const { RefCell::new(Vec::new()) };
}

enum ActiveWakeScopeKind {
    Empty,
    Tls(usize),
    Fallback { scope_id: u64 },
}

struct ActiveWakeScope(ActiveWakeScopeKind);

impl ActiveWakeScope {
    fn enter(addrs: impl IntoIterator<Item = usize>) -> Self {
        let mut iter = addrs.into_iter().peekable();
        if iter.peek().is_none() {
            return Self(ActiveWakeScopeKind::Empty);
        }
        if let Ok(start) = LOCAL_AGG_EPOCH_STEPS.try_with(|c| {
            let mut steps = c.borrow_mut();
            let start = steps.len();
            for addr in &mut iter {
                steps.push((addr, 0));
            }
            start
        }) {
            return Self(ActiveWakeScopeKind::Tls(start));
        }
        let tid = std::thread::current().id();
        let scope_id = NEXT_WAKE_SCOPE_ID.fetch_add(1, Ordering::Relaxed);
        ACTIVE_WAKE_FALLBACK_COUNT.fetch_add(1, Ordering::AcqRel);
        let mut scopes = ACTIVE_WAKE_SCOPES.lock();
        for addr in iter {
            scopes.push((tid, scope_id, addr, 0));
        }
        Self(ActiveWakeScopeKind::Fallback { scope_id })
    }

    fn record_agg_step(addr: usize) {
        if LOCAL_AGG_EPOCH_STEPS
            .try_with(|c| {
                if let Ok(mut steps) = c.try_borrow_mut() {
                    for (tracked, count) in steps.iter_mut() {
                        if *tracked == addr {
                            *count = count.wrapping_add(1);
                        }
                    }
                }
            })
            .is_err()
            && ACTIVE_WAKE_FALLBACK_COUNT.load(Ordering::Acquire) > 0
        {
            let tid = std::thread::current().id();
            let mut scopes = ACTIVE_WAKE_SCOPES.lock();
            for (entry_tid, _, tracked, count) in scopes.iter_mut() {
                if *entry_tid == tid && *tracked == addr {
                    *count = count.wrapping_add(1);
                }
            }
        }
    }

    fn finish(mut self) -> Option<Vec<u64>> {
        match std::mem::replace(&mut self.0, ActiveWakeScopeKind::Empty) {
            ActiveWakeScopeKind::Empty => Some(Vec::new()),
            ActiveWakeScopeKind::Tls(start) => LOCAL_AGG_EPOCH_STEPS
                .try_with(|c| {
                    let mut steps = c.borrow_mut();
                    steps.drain(start..).map(|(_, n)| n).collect()
                })
                .ok(),
            ActiveWakeScopeKind::Fallback { scope_id } => {
                let mut steps = Vec::new();
                {
                    let mut scopes = ACTIVE_WAKE_SCOPES.lock();
                    scopes.retain(|entry| {
                        if entry.1 == scope_id {
                            steps.push(entry.3);
                            false
                        } else {
                            true
                        }
                    });
                }
                ACTIVE_WAKE_FALLBACK_COUNT.fetch_sub(1, Ordering::AcqRel);
                Some(steps)
            }
        }
    }
}

impl Drop for ActiveWakeScope {
    fn drop(&mut self) {
        match std::mem::replace(&mut self.0, ActiveWakeScopeKind::Empty) {
            ActiveWakeScopeKind::Empty => {}
            ActiveWakeScopeKind::Tls(start) => {
                let _ = LOCAL_AGG_EPOCH_STEPS.try_with(|c| {
                    let mut steps = c.borrow_mut();
                    let _ = steps.drain(start..);
                });
            }
            ActiveWakeScopeKind::Fallback { scope_id } => {
                ACTIVE_WAKE_SCOPES
                    .lock()
                    .retain(|entry| entry.1 != scope_id);
                ACTIVE_WAKE_FALLBACK_COUNT.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

const MAX_SYNC_WAKE_RETRIES: u8 = 8;

#[derive(Clone, Debug)]
enum WakeAggs {
    None,
    One(Arc<AvailableAggregate>),
    Many(Vec<Arc<AvailableAggregate>>),
}

impl WakeAggs {
    fn push(&mut self, agg: Arc<AvailableAggregate>) {
        match self {
            Self::None => *self = Self::One(agg),
            Self::One(first) if Arc::ptr_eq(first, &agg) => {}
            Self::One(_) => {
                let Self::One(first) = std::mem::replace(self, Self::None) else {
                    return;
                };
                *self = Self::Many(vec![first, agg]);
            }
            Self::Many(list) => {
                if !list.iter().any(|existing| Arc::ptr_eq(existing, &agg)) {
                    list.push(agg);
                }
            }
        }
    }

    fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, Self::None) => true,
            (Self::One(a), Self::One(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

#[derive(Debug)]
struct PendingAvailableWake {
    waker: Arc<dyn AvailableWaker>,
    aggs: WakeAggs,
    retries: u8,
}

#[derive(Debug, Default)]
struct WakeBatch {
    wakes: Vec<PendingAvailableWake>,
    keep_aggs: Vec<Arc<AvailableAggregate>>,
    keep_summaries: Vec<Arc<PoolRoutingSummary>>,
}

impl WakeBatch {
    fn is_empty(&self) -> bool {
        self.wakes.is_empty() && self.keep_aggs.is_empty() && self.keep_summaries.is_empty()
    }

    fn extend(&mut self, other: Self) {
        self.wakes.extend(other.wakes);
        self.keep_aggs.extend(other.keep_aggs);
        self.keep_summaries.extend(other.keep_summaries);
    }

    fn push_wake(&mut self, wake: PendingAvailableWake) {
        self.wakes.push(wake);
    }

    fn keep_agg(&mut self, agg: Arc<AvailableAggregate>) {
        self.keep_aggs.push(agg);
    }

    fn keep_summary(&mut self, summary: Arc<PoolRoutingSummary>) {
        if summary.gates.is_some() {
            self.keep_summaries.push(summary);
        }
    }
}

#[derive(Debug)]
struct AvailableWakeDefer {
    tls_active: bool,
    isolate_panics: bool,
    drained: bool,
    fallback: VecDeque<PendingAvailableWake>,
    _marker: PhantomData<*const ()>,
}

fn defer_available_wakes() -> AvailableWakeDefer {
    defer_available_wakes_with(false)
}

fn defer_available_wakes_with(isolate_panics: bool) -> AvailableWakeDefer {
    let tls_active = DEFERRED_AVAILABLE_WAKES
        .try_with(|c| c.borrow_mut().0 += 1)
        .is_ok();
    AvailableWakeDefer {
        tls_active,
        isolate_panics,
        drained: false,
        fallback: VecDeque::new(),
        _marker: PhantomData,
    }
}

fn push_tls_available_wake(item: PendingAvailableWake) -> Result<(), PendingAvailableWake> {
    let mut item = Some(item);
    match DEFERRED_AVAILABLE_WAKES.try_with(|c| {
        let mut s = c.borrow_mut();
        if let Some(wake) = item.take() {
            let duplicate = s.1.back().is_some_and(|last| {
                Arc::ptr_eq(&last.waker, &wake.waker) && last.aggs.is_same(&wake.aggs)
            });
            if !duplicate {
                s.1.push_back(wake);
            }
        }
    }) {
        Ok(()) => Ok(()),
        Err(_) => match item {
            Some(wake) => Err(wake),
            None => Ok(()),
        },
    }
}

fn pop_deferred_available_wake() -> Option<PendingAvailableWake> {
    DEFERRED_AVAILABLE_WAKES
        .try_with(|c| c.borrow_mut().1.pop_front())
        .ok()
        .flatten()
}

fn dispatch_other_requeued_wakes(
    waker: &Arc<dyn AvailableWaker>,
    local_requeue: &mut VecDeque<PendingAvailableWake>,
) {
    let others: Vec<_> = local_requeue
        .drain(..)
        .filter(|item| !Arc::ptr_eq(&item.waker, waker))
        .collect();
    if !others.is_empty() {
        let mut defer = defer_available_wakes_with(true);
        defer.push(others);
    }
}

fn run_continuation_step(waker: &Arc<dyn AvailableWaker>, agg: &Arc<AvailableAggregate>) -> bool {
    let mut local_requeue = VecDeque::new();
    let Some(seq) = agg.readable_seq() else {
        agg.rearm_if_unreadable(waker, &mut local_requeue, 0);
        if local_requeue.is_empty() {
            return false;
        }
        dispatch_other_requeued_wakes(waker, &mut local_requeue);
        return true;
    };
    let scope = ActiveWakeScope::enter([Arc::as_ptr(agg).addr()]);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        waker.wake_available();
    }));
    let self_steps = scope.finish().and_then(|steps| steps.first().copied());
    if let Err(payload) = res {
        WorkerRuntime::release_panic_payload(payload);
        return false;
    }
    if agg.sequence_unchanged(seq) {
        return false;
    }
    if agg.is_readable() {
        if let Some(steps) = self_steps {
            let expected_self = seq.wrapping_add(steps.wrapping_mul(EPOCH_STEP));
            if agg.seq.load(Ordering::Acquire) == expected_self {
                return false;
            }
        }
        return true;
    }
    agg.rearm_if_unreadable(waker, &mut local_requeue, 0);
    if local_requeue.is_empty() {
        return false;
    }
    dispatch_other_requeued_wakes(waker, &mut local_requeue);
    true
}

fn spawn_tokio_continuation(
    handle: &Handle,
    waker: Arc<dyn AvailableWaker>,
    agg: Arc<AvailableAggregate>,
) {
    // Best-effort wake retry continuation beyond synchronous drain budget; may terminate on shutdown.
    handle.spawn(async move {
        loop {
            tokio::task::yield_now().await;
            if !run_continuation_step(&waker, &agg) {
                return;
            }
        }
    });
}

fn try_start_overflow_wake_worker_with(
    state: &'static OverflowWakeState,
    spawn: impl FnOnce() -> std::io::Result<std::thread::JoinHandle<()>>,
) {
    {
        let mut queue = state.queue.lock();
        if queue.worker_running || queue.pending.is_empty() {
            if queue.pending.is_empty() {
                state.has_unspawned.store(false, Ordering::Release);
            }
            return;
        }
        queue.worker_running = true;
    }
    match spawn() {
        Ok(_) => {
            state.has_unspawned.store(false, Ordering::Release);
            state.wake.notify_one();
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failed to spawn available-wake retry thread; preserving overflow wakes for retry"
            );
            let mut queue = state.queue.lock();
            queue.worker_running = false;
            state
                .has_unspawned
                .store(!queue.pending.is_empty(), Ordering::Release);
        }
    }
}

fn try_start_overflow_wake_worker(state: &'static OverflowWakeState) {
    try_start_overflow_wake_worker_with(state, || {
        #[cfg(test)]
        {
            let failed = TEST_OVERFLOW_SPAWN_FAIL_BUDGET
                .try_with(|budget| {
                    let cur = budget.get();
                    if cur > 0 {
                        budget.set(cur - 1);
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false);
            if failed {
                return Err(std::io::Error::other(
                    "injected overflow wake spawn failure",
                ));
            }
        }
        Builder::new()
            .name("smg-avail-wake-retry".into())
            .spawn(move || run_overflow_wake_thread(state))
    });
}

fn retry_unspawned_overflow_wakes_on(state: &'static OverflowWakeState) {
    if !state.has_unspawned.load(Ordering::Acquire) || std::thread::panicking() {
        return;
    }
    try_start_overflow_wake_worker(state);
}

fn retry_unspawned_overflow_wakes() {
    #[cfg(test)]
    if let Some(state) = TEST_OVERFLOW_WAKES
        .try_with(std::cell::Cell::get)
        .ok()
        .flatten()
    {
        retry_unspawned_overflow_wakes_on(state);
        return;
    }
    if let Some(state) = OVERFLOW_WAKES.get() {
        retry_unspawned_overflow_wakes_on(state);
    }
}

fn run_overflow_wake_thread(state: &'static OverflowWakeState) {
    struct RunningGuard(&'static OverflowWakeState);
    impl Drop for RunningGuard {
        fn drop(&mut self) {
            tracing::warn!(
                "available-wake retry thread exited unexpectedly; preserving pending wakes"
            );
            let mut queue = self.0.queue.lock();
            queue.worker_running = false;
            self.0
                .has_unspawned
                .store(!queue.pending.is_empty(), Ordering::Release);
        }
    }
    let _guard = RunningGuard(state);
    loop {
        let (waker, agg) = {
            let mut queue = state.queue.lock();
            while queue.pending.is_empty() {
                state.wake.wait(&mut queue);
            }
            let Some((waker, agg)) = queue.pending.pop_front() else {
                continue;
            };
            let key = (Arc::as_ptr(&waker).addr(), Arc::as_ptr(&agg).addr());
            queue.present.remove(&key);
            (waker, agg)
        };
        if run_continuation_step(&waker, &agg) {
            std::thread::yield_now();
            let key = (Arc::as_ptr(&waker).addr(), Arc::as_ptr(&agg).addr());
            let dup = {
                let mut queue = state.queue.lock();
                if queue.present.insert(key) {
                    queue.pending.push_back((waker, agg));
                    None
                } else {
                    Some((waker, agg))
                }
            };
            if let Some((w, a)) = dup {
                WorkerRuntime::drop_isolated(w, true);
                WorkerRuntime::drop_isolated(a, true);
            }
        } else {
            WorkerRuntime::drop_isolated(waker, true);
            WorkerRuntime::drop_isolated(agg, true);
        }
    }
}

fn enqueue_overflow_wake_on(
    state: &'static OverflowWakeState,
    waker: Arc<dyn AvailableWaker>,
    agg: Arc<AvailableAggregate>,
) -> bool {
    let key = (Arc::as_ptr(&waker).addr(), Arc::as_ptr(&agg).addr());
    let (dup, need_spawn) = {
        let mut queue = state.queue.lock();
        let dup = if queue.present.insert(key) {
            queue.pending.push_back((waker, agg));
            None
        } else {
            Some((waker, agg))
        };
        let need_spawn = !queue.worker_running;
        if !need_spawn {
            state.wake.notify_one();
        }
        (dup, need_spawn)
    };
    if let Some((w, a)) = dup {
        WorkerRuntime::drop_isolated(w, true);
        WorkerRuntime::drop_isolated(a, true);
    }
    need_spawn
}

fn spawn_or_yield_available_wake(waker: Arc<dyn AvailableWaker>, agg: Arc<AvailableAggregate>) {
    if let Ok(handle) = Handle::try_current() {
        spawn_tokio_continuation(&handle, waker, agg);
        return;
    }
    if std::thread::panicking() {
        return;
    }
    let state = overflow_wake_state();
    if enqueue_overflow_wake_on(state, waker, agg) {
        try_start_overflow_wake_worker(state);
    }
}

fn run_pending_available_wake(
    item: PendingAvailableWake,
    requeue: &mut VecDeque<PendingAvailableWake>,
    isolate: bool,
    first_panic: &mut Option<Box<dyn Any + Send>>,
) {
    let PendingAvailableWake {
        waker,
        aggs,
        retries,
    } = item;
    let mut before_seqs: Vec<(Arc<AvailableAggregate>, u64)> = Vec::new();
    let mut had_unreadable = false;
    let mut had_readable = false;
    let next_retries = retries.saturating_add(1);
    match aggs {
        WakeAggs::None => had_readable = true,
        WakeAggs::One(agg) => match agg.readable_seq() {
            Some(seq) => {
                had_readable = true;
                before_seqs.push((agg, seq));
            }
            None => {
                had_unreadable = true;
                agg.rearm_if_unreadable(&waker, requeue, next_retries);
            }
        },
        WakeAggs::Many(list) => {
            for agg in list {
                match agg.readable_seq() {
                    Some(seq) => {
                        had_readable = true;
                        before_seqs.push((agg, seq));
                    }
                    None => {
                        had_unreadable = true;
                        agg.rearm_if_unreadable(&waker, requeue, next_retries);
                    }
                }
            }
        }
    }
    if !had_readable && had_unreadable {
        WorkerRuntime::drop_isolated(waker, isolate || first_panic.is_some());
        return;
    }
    let scope = ActiveWakeScope::enter(before_seqs.iter().map(|(agg, _)| Arc::as_ptr(agg).addr()));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        waker.wake_available();
    }));
    let local_steps = scope.finish().unwrap_or_default();
    if let Err(payload) = res {
        if !isolate && first_panic.is_none() {
            *first_panic = Some(payload);
        } else {
            WorkerRuntime::release_panic_payload(payload);
        }
    } else {
        for (idx, (agg, seq)) in before_seqs.into_iter().enumerate() {
            if !agg.sequence_unchanged(seq) {
                if agg.is_readable() {
                    let steps = local_steps.get(idx).copied().unwrap_or(0);
                    let expected_self = seq.wrapping_add(steps.wrapping_mul(EPOCH_STEP));
                    let only_self =
                        idx < local_steps.len() && agg.seq.load(Ordering::Acquire) == expected_self;
                    if !only_self {
                        if retries < MAX_SYNC_WAKE_RETRIES {
                            requeue.push_back(PendingAvailableWake {
                                waker: Arc::clone(&waker),
                                aggs: WakeAggs::One(agg),
                                retries: next_retries,
                            });
                        } else if !std::thread::panicking() {
                            spawn_or_yield_available_wake(Arc::clone(&waker), agg);
                        }
                    }
                } else {
                    agg.rearm_if_unreadable(&waker, requeue, next_retries);
                }
            }
        }
    }
    WorkerRuntime::drop_isolated(waker, isolate || first_panic.is_some());
}

fn drain_available_wakes_step(
    drain_tls: bool,
    fallback: &mut VecDeque<PendingAvailableWake>,
    isolate: bool,
    first_panic: &mut Option<Box<dyn Any + Send>>,
) -> bool {
    let mut did_work = false;
    while let Some(item) = fallback.pop_front() {
        did_work = true;
        run_pending_available_wake(item, fallback, isolate, first_panic);
    }
    if drain_tls {
        let mut requeue = VecDeque::new();
        while let Some(item) = pop_deferred_available_wake() {
            did_work = true;
            run_pending_available_wake(item, &mut requeue, isolate, first_panic);
            while let Some(re) = requeue.pop_front() {
                if let Err(fb) = push_tls_available_wake(re) {
                    fallback.push_back(fb);
                }
            }
        }
    }
    did_work
}

fn finish_notification_panic(first_panic: Option<Box<dyn Any + Send>>, isolate: bool) {
    if let Some(payload) = first_panic {
        if isolate {
            WorkerRuntime::release_panic_payload(payload);
        } else {
            std::panic::resume_unwind(payload);
        }
    }
}

fn drain_deferred_available_wakes(
    fallback: &mut VecDeque<PendingAvailableWake>,
    drain_tls: bool,
    isolate_panics: bool,
) {
    struct DrainGuard(bool);
    impl Drop for DrainGuard {
        fn drop(&mut self) {
            if !self.0 {
                return;
            }
            if std::thread::panicking() {
                let mut requeue = VecDeque::new();
                let mut ignored = None;
                let _ = drain_available_wakes_step(true, &mut requeue, true, &mut ignored);
            }
            let _ = DEFERRED_AVAILABLE_WAKES.try_with(|c| {
                let mut s = c.borrow_mut();
                s.0 = s.0.saturating_sub(1);
            });
        }
    }
    let isolate = isolate_panics || std::thread::panicking();
    let guard = DrainGuard(drain_tls);
    let mut first_panic = None;
    while drain_available_wakes_step(drain_tls, fallback, isolate, &mut first_panic) {}
    drop(guard);
    retry_unspawned_overflow_wakes();
    finish_notification_panic(first_panic, isolate);
}

impl AvailableWakeDefer {
    fn push(&mut self, wakes: Vec<PendingAvailableWake>) {
        if wakes.is_empty() {
            return;
        }
        if self.tls_active {
            for wake in wakes {
                if let Err(fallback) = push_tls_available_wake(wake) {
                    self.fallback.push_back(fallback);
                }
            }
        } else {
            self.fallback.extend(wakes);
        }
    }
}

impl Drop for AvailableWakeDefer {
    fn drop(&mut self) {
        if self.drained {
            return;
        }
        self.drained = true;
        let (avail_zero, drain_tls) = if self.tls_active {
            DEFERRED_AVAILABLE_WAKES
                .try_with(|c| {
                    let mut s = c.borrow_mut();
                    s.0 = s.0.saturating_sub(1);
                    if s.0 == 0 {
                        if s.1.is_empty() {
                            (true, false)
                        } else {
                            s.0 = 1;
                            (true, true)
                        }
                    } else {
                        (false, false)
                    }
                })
                .unwrap_or((false, false))
        } else {
            (false, false)
        };
        if !drain_tls && self.fallback.is_empty() {
            if avail_zero || !self.tls_active {
                retry_unspawned_overflow_wakes();
            }
            return;
        }
        drain_deferred_available_wakes(&mut self.fallback, drain_tls, self.isolate_panics);
    }
}

fn dispatch_wake_batch_with(batch: WakeBatch, isolate_panics: bool) {
    if batch.is_empty() {
        return;
    }
    let WakeBatch {
        wakes,
        keep_aggs,
        keep_summaries,
    } = batch;
    let mut defer = defer_available_wakes_with(isolate_panics);
    defer.push(wakes);
    drop(keep_summaries);
    drop(keep_aggs);
    drop(defer);
}

fn dispatch_wake_batch(batch: WakeBatch) {
    dispatch_wake_batch_with(batch, false);
}

#[derive(Debug)]
pub(crate) struct ReadinessNotifyDefer {
    _marker: PhantomData<*const ()>,
    avail: AvailableWakeDefer,
}

impl Drop for ReadinessNotifyDefer {
    fn drop(&mut self) {
        let mut fallback = if self.avail.drained {
            VecDeque::new()
        } else {
            self.avail.drained = true;
            std::mem::take(&mut self.avail.fallback)
        };
        let (avail_zero, avail_non_empty) = if self.avail.tls_active {
            DEFERRED_AVAILABLE_WAKES
                .try_with(|c| {
                    let mut s = c.borrow_mut();
                    s.0 = s.0.saturating_sub(1);
                    (s.0 == 0, !s.1.is_empty())
                })
                .unwrap_or((false, false))
        } else {
            (false, false)
        };
        let (readiness_zero, readiness_non_empty) = DEFERRED_READINESS
            .try_with(|c| {
                let s = &mut *c.borrow_mut();
                s.0 = s.0.saturating_sub(1);
                (s.0 == 0, s.1[0].is_some())
            })
            .unwrap_or((false, false));
        let any_work = (readiness_zero && readiness_non_empty)
            || (avail_zero && avail_non_empty)
            || !fallback.is_empty();
        if !any_work {
            if avail_zero || !self.avail.tls_active {
                retry_unspawned_overflow_wakes();
            }
            return;
        }
        let drain_readiness = readiness_zero
            && DEFERRED_READINESS
                .try_with(|c| c.borrow_mut().0 = 1)
                .is_ok();
        let drain_avail_tls = avail_zero
            && DEFERRED_AVAILABLE_WAKES
                .try_with(|c| c.borrow_mut().0 = 1)
                .is_ok();
        struct BothGuard {
            readiness: bool,
            avail: bool,
        }
        impl Drop for BothGuard {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    if self.readiness {
                        while let Some((rt, cutoff)) = WorkerRuntime::pop_deferred_readiness() {
                            WorkerRuntime::dispatch_deferred(rt, cutoff, true);
                        }
                    }
                    if self.avail {
                        let mut requeue = VecDeque::new();
                        let mut ignored = None;
                        let _ = drain_available_wakes_step(true, &mut requeue, true, &mut ignored);
                    }
                }
                if self.readiness {
                    let _ = DEFERRED_READINESS.try_with(|c| {
                        let mut s = c.borrow_mut();
                        s.0 = s.0.saturating_sub(1);
                    });
                }
                if self.avail {
                    let _ = DEFERRED_AVAILABLE_WAKES.try_with(|c| {
                        let mut s = c.borrow_mut();
                        s.0 = s.0.saturating_sub(1);
                    });
                }
            }
        }
        let guard = BothGuard {
            readiness: drain_readiness,
            avail: drain_avail_tls,
        };
        let isolate = self.avail.isolate_panics || std::thread::panicking();
        let mut first_panic: Option<Box<dyn Any + Send>> = None;
        loop {
            let mut did_work = false;
            if drain_readiness {
                while let Some((rt, cutoff)) = WorkerRuntime::pop_deferred_readiness() {
                    did_work = true;
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        WorkerRuntime::dispatch_deferred(
                            rt,
                            cutoff,
                            isolate || first_panic.is_some(),
                        );
                    }));
                    if let Err(payload) = res {
                        if !isolate && first_panic.is_none() {
                            first_panic = Some(payload);
                        } else {
                            WorkerRuntime::release_panic_payload(payload);
                        }
                    }
                }
            }
            did_work |= drain_available_wakes_step(
                drain_avail_tls,
                &mut fallback,
                isolate,
                &mut first_panic,
            );
            if !did_work {
                break;
            }
        }
        drop(guard);
        if avail_zero || !self.avail.tls_active {
            retry_unspawned_overflow_wakes();
        }
        finish_notification_panic(first_panic, isolate);
    }
}

struct PublishFlushGuard<'a> {
    rt: &'a Arc<WorkerRuntime>,
    extra_readiness: Option<(usize, u64)>,
}

impl fmt::Debug for PublishFlushGuard<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PublishFlushGuard").finish_non_exhaustive()
    }
}

impl Drop for PublishFlushGuard<'_> {
    fn drop(&mut self) {
        let pending_readiness = self.rt.take_pending_readiness();
        let extra = self.extra_readiness.take();
        let stashed = if self.rt.defer_lock_depth.fetch_sub(1, Ordering::AcqRel) == 1 {
            fence(Ordering::SeqCst);
            if self.rt.has_pending_available_wakes.load(Ordering::Acquire) {
                self.rt.take_pending_available_wakes()
            } else {
                WakeBatch::default()
            }
        } else {
            WakeBatch::default()
        };
        let mut avail = defer_available_wakes();
        let WakeBatch {
            wakes,
            keep_aggs,
            keep_summaries,
        } = stashed;
        avail.push(wakes);
        drop(keep_summaries);
        drop(keep_aggs);
        if let Some((count, cutoff)) = extra {
            if self.rt.has_readiness_observers.load(Ordering::Acquire) {
                self.rt.notify_or_defer_readiness_slow(count, cutoff);
            }
        }
        self.rt.flush_pending_batch(pending_readiness);
        drop(avail);
    }
}

/// RAII guard for [`WorkerRuntime::publish_lock`] that unlocks, flushes pending transitions, and
/// drains deferred readiness and available notifications on drop.
#[must_use = "if unused the publish lock will immediately unlock"]
#[derive(Debug)]
pub struct PublishGuard<'a> {
    // Field drop order: unlock `_guard`, flush pending transitions/wakes in `_flush`, then drain `_defer`.
    _guard: MutexGuard<'a, ()>,
    _flush: PublishFlushGuard<'a>,
    _defer: ReadinessNotifyDefer,
}

impl PublishGuard<'_> {
    pub(crate) fn record_readiness(&mut self, notify: bool) {
        if !notify {
            return;
        }
        fence(Ordering::SeqCst);
        if self
            ._flush
            .rt
            .has_readiness_observers
            .load(Ordering::Acquire)
        {
            let cutoff = self
                ._flush
                .rt
                .next_readiness_observer_id
                .load(Ordering::Acquire);
            self._flush.extra_readiness = Some(match self._flush.extra_readiness {
                Some((n, _)) => (n.saturating_add(1), cutoff),
                None => (1, cutoff),
            });
        }
    }
}

#[derive(Debug)]
struct LivenessFlushGuard<'a>(&'a WorkerRuntime);

impl Drop for LivenessFlushGuard<'_> {
    fn drop(&mut self) {
        if self.0.defer_lock_depth.fetch_sub(1, Ordering::AcqRel) == 1 {
            fence(Ordering::SeqCst);
            if self.0.has_pending_available_wakes.load(Ordering::Acquire) {
                dispatch_wake_batch(self.0.take_pending_available_wakes());
            }
        }
    }
}

#[must_use = "if unused the liveness lock will immediately unlock"]
#[derive(Debug)]
pub(crate) struct LivenessGuard<'a> {
    _guard: MutexGuard<'a, ()>,
    _flush: LivenessFlushGuard<'a>,
    _defer: ReadinessNotifyDefer,
}

use crate::{
    identity::basic::{BasicWorker, Worker, WorkerLivenessGuard, WorkerRoutingKeyLoad},
    kv_events::{
        port::ResyncReason,
        stats::{KvBatchDisposition, KvEventStats, KvEventTotals, KvGapOutcome},
    },
    load::state::{decode_member_tag, LoadKey},
    worker::{WorkerStatus, WorkerType},
};

/// Why the liveness tracker keeps a worker out of routing (see the `liveness` module).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StallReason {
    Unreachable = 1,
    Wedged = 2,
}

impl StallReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unreachable => "unreachable",
            Self::Wedged => "wedged",
        }
    }

    const fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Unreachable),
            2 => Some(Self::Wedged),
            _ => None,
        }
    }
}

const STALL_REASON_MASK: u8 = 0x7f;
/// An uncommitted `Unreachable` in `stall`, set only inside `note_contact_failure` (under
/// `unreachable_since_ms` and `publish_lock`). `stall_reason()` masks it; a contact path tests it
/// after moving the epoch, then waits on `liveness_lock` for that failure to commit or roll back.
const STALL_PROVISIONAL_UNREACHABLE_BIT: u8 = 0x80;

/// A worker's health, breaker, load, overload and stall facts, read together for one routing
/// decision.
#[derive(Clone, Copy, Debug)]
pub struct RoutingState {
    pub healthy: bool,
    pub can_execute: bool,
    pub load: usize,
    pub processed: usize,
    pub overloaded: bool,
    pub stalled: bool,
}

impl RoutingState {
    /// Whether the worker may take a request, overload aside: healthy, its circuit breaker closed
    /// or half-open, and not stalled.
    pub const fn eligible_ignoring_overload(self) -> bool {
        self.healthy && self.can_execute && !self.stalled
    }

    /// Whether the worker may take a request: [`Self::eligible_ignoring_overload`] and not
    /// overloaded.
    pub const fn eligible(self) -> bool {
        self.eligible_ignoring_overload() && !self.overloaded
    }
}

pub(super) const ROUTING_STATE_SERIES: [(&str, &str); 9] = [
    ("available", "none"),
    ("excluded", "pending"),
    ("excluded", "not_ready"),
    ("excluded", "failed"),
    ("excluded", "draining"),
    ("excluded", "overloaded"),
    ("excluded", "unreachable"),
    ("excluded", "wedged"),
    ("excluded", "circuit_open"),
];

/// Set with a series code while the breaker is open, so `breaker_allows` checks `circuit_open` and
/// overloaded+open with one bitmask test.
pub(super) const BREAKER_OPEN_BIT: u8 = 0x40;

const CIRCUIT_OPEN_SERIES: u8 = 9;

#[cfg(test)]
pub(super) const CIRCUIT_OPEN_CODE: u8 = CIRCUIT_OPEN_SERIES | BREAKER_OPEN_BIT;
const _: () = assert!(matches!(
    ROUTING_STATE_SERIES[CIRCUIT_OPEN_SERIES as usize - 1]
        .1
        .as_bytes(),
    b"circuit_open"
));

/// The one code that says no routing veto held at the last publish; routing reads answer from it
/// without the breaker's guard.
pub(super) const AVAILABLE_CODE: u8 = 1;
const _: () = assert!(matches!(
    ROUTING_STATE_SERIES[AVAILABLE_CODE as usize - 1]
        .0
        .as_bytes(),
    b"available"
));

const PENDING_CODE: u8 = 2;
const DRAINING_CODE: u8 = 5;
const OVERLOADED_CODE: u8 = 6;
const UNREACHABLE_CODE: u8 = 7;
const WEDGED_CODE: u8 = 8;
const _: () = {
    let s = ROUTING_STATE_SERIES;
    assert!(matches!(
        s[PENDING_CODE as usize - 1].1.as_bytes(),
        b"pending"
    ));
    assert!(matches!(
        s[DRAINING_CODE as usize - 1].1.as_bytes(),
        b"draining"
    ));
    assert!(matches!(
        s[OVERLOADED_CODE as usize - 1].1.as_bytes(),
        b"overloaded"
    ));
    assert!(matches!(s[6].1.as_bytes(), b"unreachable"));
    assert!(matches!(s[7].1.as_bytes(), b"wedged"));
};

/// Set by a retired instance when a fact it still writes moves; a stale code answers no routing
/// read from the fast path, and the next publish by a registered instance clears it.
pub(super) const STALE_BIT: u8 = 0x80;
pub(super) const SERIES_MASK: u8 = !(STALE_BIT | BREAKER_OPEN_BIT);
const _: () = assert!(
    BREAKER_OPEN_BIT as usize > ROUTING_STATE_SERIES.len()
        && STALE_BIT as usize > ROUTING_STATE_SERIES.len()
        && BREAKER_OPEN_BIT & STALE_BIT == 0
);

/// Summary of a worker's published routing state for O(1) pool checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u8)]
pub enum PublishedRouting {
    Available = 0,
    Overloaded = 1,
    Unavailable = 2,
    Other = 3,
}

const SUMMARY_BUCKETS: usize = 7;
const AVAILABLE_BUCKET: usize = classify_summary_bucket(AVAILABLE_CODE) as usize;
const OVERLOADED_BUCKET: usize = classify_summary_bucket(OVERLOADED_CODE) as usize;
const OVER_OPEN_BUCKET: usize =
    classify_summary_bucket(OVERLOADED_CODE | BREAKER_OPEN_BIT) as usize;
const STALLED_BUCKET: usize = classify_summary_bucket(UNREACHABLE_CODE) as usize;
const BREAKER_OPEN_BUCKET: usize =
    classify_summary_bucket(CIRCUIT_OPEN_SERIES | BREAKER_OPEN_BIT) as usize;
const OTHER_BUCKET: usize = SUMMARY_BUCKETS - 1;

#[inline]
const fn is_ready_breaker_open_bucket(bucket: u8) -> bool {
    bucket as usize == OVER_OPEN_BUCKET || bucket as usize == BREAKER_OPEN_BUCKET
}

#[inline]
const fn classify_summary_bucket(code: u8) -> u8 {
    match code {
        AVAILABLE_CODE => 0,
        OVERLOADED_CODE => 1,
        c if c & STALE_BIT != 0 => 6,
        c if matches!(c & SERIES_MASK, PENDING_CODE..=DRAINING_CODE) => 2,
        c if c == (OVERLOADED_CODE | BREAKER_OPEN_BIT) => 3,
        UNREACHABLE_CODE | WEDGED_CODE => 4,
        c if c == (CIRCUIT_OPEN_SERIES | BREAKER_OPEN_BIT)
            || c == (UNREACHABLE_CODE | BREAKER_OPEN_BIT)
            || c == (WEDGED_CODE | BREAKER_OPEN_BIT) =>
        {
            5
        }
        _ => 6,
    }
}

#[inline]
const fn classify_published_state(code: u8) -> PublishedRouting {
    match code {
        AVAILABLE_CODE => PublishedRouting::Available,
        OVERLOADED_CODE => PublishedRouting::Overloaded,
        c if c & STALE_BIT != 0 => PublishedRouting::Other,
        c if matches!(c & SERIES_MASK, PENDING_CODE..=DRAINING_CODE)
            || c == (OVERLOADED_CODE | BREAKER_OPEN_BIT) =>
        {
            PublishedRouting::Unavailable
        }
        _ => PublishedRouting::Other,
    }
}

/// Result of a summary-initiated due breaker probe on a [`BasicWorker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DueBreakerProbe {
    Superseded,
    StillOpen,
    Recovered,
}

/// Maximum expired open-breaker members probed synchronously in one request-path call.
pub const MAX_SYNC_BREAKER_PROBES: usize = 8;
const DRAIN_BATCH_BREAKER_PROBES: usize = 16;

/// Outcome of a bounded synchronous probe of due open-breaker members.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BreakerProbeOutcome {
    /// No tracked ready open-breaker member was due for probing.
    NoneDue,
    /// Probed within the requested budget and no due members remain.
    Drained,
    /// Bounded work ran (or another caller holds the probe lock) and remaining due members are
    /// draining asynchronously or concurrently.
    InProgress,
    /// The summary cannot probe due members or schedule an asynchronous drain.
    Unprobeable,
}

/// Probe readiness of tracked ready open-breaker members in a [`PoolRoutingSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BreakerProbe {
    None,
    Due,
    In(Duration),
}

/// Coherent snapshot of one pool's published routing-state counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolRoutingSnapshot {
    len: usize,
    counts: [usize; SUMMARY_BUCKETS],
    breaker_open_until_ms: u64,
}

impl PoolRoutingSnapshot {
    /// Number of pool members in `state` at the snapshot instant.
    #[inline]
    pub const fn count(self, state: PublishedRouting) -> usize {
        let [avail, over, not_ready, over_open, stalled, breaker_open, other] = self.counts;
        match state {
            PublishedRouting::Available => avail,
            PublishedRouting::Overloaded => over,
            PublishedRouting::Unavailable => not_ready + over_open,
            PublishedRouting::Other => stalled + breaker_open + other,
        }
    }

    /// Whether every member is [`PublishedRouting::Available`] (true if empty).
    #[inline]
    pub const fn all_available(self) -> bool {
        self.count(PublishedRouting::Available) == self.len
    }

    /// Whether at least one member is [`PublishedRouting::Available`].
    #[inline]
    pub const fn any_available(self) -> bool {
        self.count(PublishedRouting::Available) > 0
    }

    /// Number of pool members in a stalled (`unreachable`/`wedged`) state whose liveness veto Grand
    /// Central may lift as a last resort.
    #[inline]
    #[must_use]
    pub const fn stalled(self) -> usize {
        self.counts[STALLED_BUCKET]
    }

    /// Whether any member is in a stale/unpublished state or has a non-overloaded open breaker
    /// whose probe deadline has elapsed (or is untracked).
    #[inline]
    #[must_use]
    pub fn has_indeterminate(self) -> bool {
        self.counts[OTHER_BUCKET] != 0
            || (self.counts[BREAKER_OPEN_BUCKET] != 0
                && super::health::circuit_breaker::now_ms() >= self.breaker_open_until_ms)
    }

    #[inline]
    #[must_use]
    pub const fn has_untracked_indeterminate(self) -> bool {
        self.counts[OTHER_BUCKET] != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_breaker_open(self) -> bool {
        (self.counts[OVER_OPEN_BUCKET] | self.counts[BREAKER_OPEN_BUCKET]) != 0
    }

    #[inline]
    #[must_use]
    pub fn has_due_breaker_probe(self) -> bool {
        matches!(self.breaker_probe_status(), BreakerProbe::Due)
    }

    #[inline]
    #[must_use]
    pub fn breaker_probe_status(self) -> BreakerProbe {
        if self.counts[OVER_OPEN_BUCKET] | self.counts[BREAKER_OPEN_BUCKET] == 0 {
            return BreakerProbe::None;
        }
        match self
            .breaker_open_until_ms
            .checked_sub(super::health::circuit_breaker::now_ms())
            .filter(|&ms| ms > 0)
        {
            Some(ms) => BreakerProbe::In(Duration::from_millis(ms)),
            None => BreakerProbe::Due,
        }
    }

    #[inline]
    #[must_use]
    pub fn breaker_probe_in(self) -> Option<Duration> {
        match self.breaker_probe_status() {
            BreakerProbe::In(wait) => Some(wait),
            _ => None,
        }
    }

    /// Definite O(1) availability verdict, or `None` when an open-breaker or stale member needs a live check.
    #[inline]
    pub const fn has_available(self) -> Option<bool> {
        let [avail, .., breaker_open, other] = self.counts;
        if avail != 0 {
            Some(true)
        } else if breaker_open | other == 0 {
            Some(false)
        } else {
            None
        }
    }

    /// `Unavailable` members are allowed because health and breaker filters exclude them before
    /// overload checks.
    #[inline]
    pub const fn all_overloaded(self) -> bool {
        self.count(PublishedRouting::Overloaded) > 0
            && self.count(PublishedRouting::Available) == 0
            && self.count(PublishedRouting::Other) == 0
    }

    /// Definite O(1) verdict for `selection_overloaded`, or `None` when an open-breaker or stale member needs a live check.
    #[inline]
    pub const fn selection_overloaded(self, saturated_by_policy: bool) -> Option<bool> {
        let [avail, over, _, over_open, stalled, breaker_open, other_raw] = self.counts;
        let other = breaker_open + other_raw;
        if self.len == 0 {
            return Some(false);
        }
        match saturated_by_policy {
            true if avail | over | stalled != 0 => Some(true),
            true if over_open | other == 0 => Some(false),
            false if avail | stalled != 0 => Some(false),
            false if over != 0 && other == 0 => Some(true),
            false if over | over_open | other == 0 => Some(false),
            _ => None,
        }
    }
}

/// Low 19 bits of `seq` count in-flight writers, bit 19 is `INVALIDATED_BIT`, and the high 44 bits
/// hold the epoch.
const IN_FLIGHT_BITS: u32 = 20;
const INVALIDATED_BIT: u64 = 1u64 << (IN_FLIGHT_BITS - 1);
const IN_FLIGHT_MASK: u64 = (1u64 << IN_FLIGHT_BITS) - 1;
const EPOCH_STEP: u64 = 1u64 << IN_FLIGHT_BITS;

/// Order-independent membership signature over a published pool's worker handle incarnations,
/// passed to [`crate::load::state::LoadSnapshot::decode_active_kv_mean_for_pool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeMembers {
    count: u32,
    xor: u64,
    sum: u64,
}

impl DecodeMembers {
    /// Add one worker handle's incarnation tag without reading worker fields or taking any lock.
    #[inline]
    pub fn add_worker(&mut self, worker: &dyn Worker) {
        let tag = decode_member_tag(worker);
        self.count = self.count.saturating_add(1);
        self.xor ^= tag;
        self.sum = self.sum.wrapping_add(tag);
    }

    /// Compute the membership signature from worker handle addresses without reading worker fields
    /// or taking any lock.
    #[must_use]
    pub fn from_workers(workers: &[Arc<dyn Worker>]) -> Self {
        let mut members = Self::default();
        for worker in workers {
            members.add_worker(worker.as_ref());
        }
        if usize::try_from(members.count).ok() != Some(workers.len()) {
            members.count = 0;
        }
        members
    }

    /// Member count, XOR, and wrapping sum of handle incarnation tags.
    #[inline]
    pub const fn parts(self) -> (u32, u64, u64) {
        (self.count, self.xor, self.sum)
    }

    /// Number of pool members captured in this signature.
    #[inline]
    pub const fn count(self) -> u32 {
        self.count
    }
}

/// Coherent snapshot of an [`AvailableAggregate`], paired with its release and mutation stamps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GatedCounts {
    pub available: usize,
    pub overloaded: usize,
    pub stalled: usize,
    pub release_seq: u64,
    pub seq: u64,
}

/// Weak observer woken whenever a gated [`PoolRoutingSummary`] member enters `Available`, becomes
/// routable via `Overloaded` or liftable `stalled`, or switches between `Overloaded` and `stalled`.
/// May also run when a summary drops; must not block, take registry locks, or panic.
pub trait AvailableWaker: fmt::Debug + Send + Sync + 'static {
    fn wake_available(&self);
}

#[inline]
fn add_signed_isize(slot: &AtomicIsize, delta: isize) {
    if delta != 0 {
        slot.fetch_add(delta, Ordering::Relaxed);
    }
}

/// Coherent aggregate of `Available`, `Overloaded`, and stalled counts across a dynamic subset of
/// gated [`PoolRoutingSummary`] instances, guarded by a sequence stamp for lock-free O(1) reads.
#[derive(Debug, Default)]
pub struct AvailableAggregate {
    available: AtomicIsize,
    overloaded: AtomicIsize,
    stalled: AtomicIsize,
    pending: AtomicUsize,
    release_seq: AtomicU64,
    seq: AtomicU64,
    has_deferred_wakes: AtomicBool,
    deferred_wakes: Mutex<Vec<Weak<dyn AvailableWaker>>>,
}

impl AvailableAggregate {
    #[inline]
    fn readable_seq(&self) -> Option<u64> {
        let seq = self.seq.load(Ordering::Acquire);
        (seq & IN_FLIGHT_MASK == 0 && self.pending.load(Ordering::Acquire) == 0).then_some(seq)
    }

    #[inline]
    fn is_readable(&self) -> bool {
        self.readable_seq().is_some()
    }

    #[cold]
    #[inline(never)]
    fn rearm_if_unreadable(
        self: &Arc<Self>,
        waker: &Arc<dyn AvailableWaker>,
        requeue: &mut VecDeque<PendingAvailableWake>,
        self_retries: u8,
    ) {
        let weak = Arc::downgrade(waker);
        let immediate = {
            let mut pending = self.deferred_wakes.lock();
            pending.retain(|w| w.strong_count() > 0);
            if !pending
                .iter()
                .any(|existing| std::ptr::addr_eq(existing.as_ptr(), weak.as_ptr()))
            {
                pending.push(weak);
            }
            self.has_deferred_wakes.store(true, Ordering::Release);
            fence(Ordering::SeqCst);
            if self.is_readable() {
                self.has_deferred_wakes.store(false, Ordering::Release);
                pending.drain(..).filter_map(|w| w.upgrade()).collect()
            } else {
                Vec::new()
            }
        };
        for w in immediate {
            let is_self = Arc::ptr_eq(&w, waker);
            if is_self && self_retries >= MAX_SYNC_WAKE_RETRIES {
                if !std::thread::panicking() {
                    spawn_or_yield_available_wake(w, Arc::clone(self));
                }
                continue;
            }
            requeue.push_back(PendingAvailableWake {
                waker: w,
                aggs: WakeAggs::One(Arc::clone(self)),
                retries: if is_self { self_retries } else { 0 },
            });
        }
    }

    #[cold]
    #[inline(never)]
    fn defer_wakes_if_unreadable_into(
        self: &Arc<Self>,
        wakers: &[Weak<dyn AvailableWaker>],
        out: &mut WakeBatch,
    ) {
        if wakers.is_empty() || self.is_readable() {
            return;
        }
        let immediate = {
            let mut pending = self.deferred_wakes.lock();
            pending.retain(|w| w.strong_count() > 0);
            for weak in wakers {
                if weak.strong_count() > 0
                    && !pending
                        .iter()
                        .any(|existing| std::ptr::addr_eq(existing.as_ptr(), weak.as_ptr()))
                {
                    pending.push(Weak::clone(weak));
                }
            }
            self.has_deferred_wakes
                .store(!pending.is_empty(), Ordering::Release);
            fence(Ordering::SeqCst);
            if self.is_readable() {
                self.has_deferred_wakes.store(false, Ordering::Release);
                pending.drain(..).filter_map(|w| w.upgrade()).collect()
            } else {
                Vec::new()
            }
        };
        for waker in immediate {
            out.push_wake(PendingAvailableWake {
                waker,
                aggs: WakeAggs::One(Arc::clone(self)),
                retries: 0,
            });
        }
    }

    #[cold]
    #[inline(never)]
    fn flush_deferred_wakes_into(self: &Arc<Self>, out: &mut WakeBatch) {
        let to_wake = {
            let mut pending = self.deferred_wakes.lock();
            if !self.is_readable() {
                return;
            }
            self.has_deferred_wakes.store(false, Ordering::Release);
            pending
                .drain(..)
                .filter_map(|w| w.upgrade())
                .collect::<Vec<_>>()
        };
        for waker in to_wake {
            out.push_wake(PendingAvailableWake {
                waker,
                aggs: WakeAggs::One(Arc::clone(self)),
                retries: 0,
            });
        }
    }

    #[inline]
    fn begin_write(&self) {
        self.begin_writes(1);
    }

    #[inline]
    fn begin_writes(&self, n: usize) {
        ActiveWakeScope::record_agg_step(std::ptr::from_ref(self).addr());
        self.seq.fetch_add(EPOCH_STEP + n as u64, Ordering::Relaxed);
        fence(Ordering::Release);
    }

    #[inline]
    fn end_writes_into(self: &Arc<Self>, n: usize, out: &mut WakeBatch) {
        let prev = self.seq.fetch_sub(n as u64, Ordering::AcqRel);
        if (prev.wrapping_sub(n as u64) & IN_FLIGHT_MASK) == 0 {
            fence(Ordering::SeqCst);
            if self.has_deferred_wakes.load(Ordering::Acquire)
                && self.pending.load(Ordering::Acquire) == 0
            {
                self.flush_deferred_wakes_into(out);
            }
        }
    }

    #[inline]
    fn apply_deltas_unchecked(&self, d_avail: isize, d_over: isize, d_stalled: isize) {
        add_signed_isize(&self.available, d_avail);
        add_signed_isize(&self.overloaded, d_over);
        add_signed_isize(&self.stalled, d_stalled);
    }

    #[inline]
    fn apply_deltas_into(
        self: &Arc<Self>,
        d_avail: isize,
        d_over: isize,
        d_stalled: isize,
        out: &mut WakeBatch,
    ) {
        if d_avail == 0 && d_over == 0 && d_stalled == 0 {
            return;
        }
        self.begin_write();
        self.apply_deltas_unchecked(d_avail, d_over, d_stalled);
        self.end_writes_into(1, out);
    }

    #[inline]
    fn finish_pending_into(self: &Arc<Self>, out: &mut WakeBatch) {
        self.begin_write();
        self.pending.fetch_sub(1, Ordering::AcqRel);
        self.end_writes_into(1, out);
    }

    /// Read the aggregate counts paired with quiescent release and sequence stamps, or `None`
    /// while any gated summary is still attaching or a writer is in flight.
    #[inline]
    #[must_use]
    pub fn try_read_with_sequence(&self) -> Option<GatedCounts> {
        let seq = self.seq.load(Ordering::Acquire);
        if seq & IN_FLIGHT_MASK != 0 || self.pending.load(Ordering::Relaxed) != 0 {
            return None;
        }
        let available = usize::try_from(self.available.load(Ordering::Relaxed)).unwrap_or(0);
        let overloaded = usize::try_from(self.overloaded.load(Ordering::Relaxed)).unwrap_or(0);
        let stalled = usize::try_from(self.stalled.load(Ordering::Relaxed)).unwrap_or(0);
        let release_seq = self.release_seq.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        (self.seq.load(Ordering::Relaxed) == seq).then_some(GatedCounts {
            available,
            overloaded,
            stalled,
            release_seq,
            seq,
        })
    }

    /// Whether `seq` still matches with no update started or completed since the read.
    #[inline]
    #[must_use]
    pub fn sequence_unchanged(&self, seq: u64) -> bool {
        fence(Ordering::Acquire);
        self.seq.load(Ordering::Relaxed) == seq
    }
}

impl Drop for AvailableAggregate {
    fn drop(&mut self) {
        let wakes = std::mem::take(self.deferred_wakes.get_mut());
        if wakes.is_empty() {
            return;
        }
        let pending = wakes
            .into_iter()
            .filter_map(|w| w.upgrade())
            .map(|waker| PendingAvailableWake {
                waker,
                aggs: WakeAggs::None,
                retries: 0,
            })
            .collect::<Vec<_>>();
        if !pending.is_empty() {
            let mut defer = defer_available_wakes_with(true);
            defer.push(pending);
        }
    }
}

#[derive(Debug)]
struct GateEntry {
    agg: Weak<AvailableAggregate>,
    owner: u64,
    counted_pending: bool,
    counted_in_flight: usize,
}

#[derive(Clone)]
struct MemberTarget {
    worker: Weak<dyn Worker>,
    runtime: Weak<WorkerRuntime>,
    breaker: Weak<CircuitBreaker>,
}

type SummaryMember = (usize, MemberTarget);
type OpenBreakerEntry = (u64, Option<MemberTarget>);

struct SummaryGates {
    ready: bool,
    retired: bool,
    wake_on_ready: bool,
    in_flight_writes: usize,
    // Signed while pre-`finish_initial` notifications can briefly decrement before initial credit.
    avail: isize,
    overloaded: isize,
    stalled: isize,
    // Sorted `(rt_addr, MemberTarget)` populated by `from_workers_gated` for due-breaker probing.
    members: Box<[SummaryMember]>,
    open_breakers: BTreeSet<(u64, usize)>,
    open_breaker_by_rt: BTreeMap<usize, OpenBreakerEntry>,
    // Runtimes cleared out of a ready open-breaker bucket before `finish_initial` ran.
    closed_before_init: Vec<usize>,
    entries: Vec<GateEntry>,
    wakers: Vec<Weak<dyn AvailableWaker>>,
}

impl SummaryGates {
    fn find_member(&self, rt_addr: usize) -> Option<MemberTarget> {
        self.members
            .binary_search_by_key(&rt_addr, |&(addr, _)| addr)
            .ok()
            .map(|idx| self.members[idx].1.clone())
    }
}

struct DrainScheduleGuard {
    summary: Weak<PoolRoutingSummary>,
    armed: bool,
}

impl DrainScheduleGuard {
    fn armed(summary: Weak<PoolRoutingSummary>) -> Self {
        Self {
            summary,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }

    fn rearm(&mut self) {
        self.armed = true;
    }
}

impl Drop for DrainScheduleGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(summary) = self.summary.upgrade() {
            if let Some(gated) = &summary.gates {
                gated.drain_scheduled.store(false, Ordering::Release);
            }
        }
    }
}

struct GatedSummary {
    // Ordered strictly outside `WorkerRuntime::publish_lock -> routing_summaries -> gates`.
    probe_lock: Mutex<()>,
    drain_scheduled: AtomicBool,
    gates: Mutex<SummaryGates>,
}

impl fmt::Debug for GatedSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GatedSummary").finish_non_exhaustive()
    }
}

/// Writers run three passes, each over every live summary attached to the runtime: add
/// `EPOCH_STEP + 1` to `seq` (then one fence(Release) and the store of `published_state`);
/// decrement `counts[before]` before incrementing `counts[after]`; decrement `seq`.
/// `RoutingMutationGuard` adds `EPOCH_STEP + 1` before storing any fact and subtracts `1` after
/// publication (`mark_pending` applies active guards to summaries attaching mid-mutation).
#[derive(Debug)]
pub struct PoolRoutingSummary {
    len: usize,
    counts: [AtomicUsize; SUMMARY_BUCKETS],
    next_breaker_probe_ms: AtomicU64,
    seq: AtomicU64,
    pending_init: AtomicUsize,
    decode_members: DecodeMembers,
    gates: Option<Box<GatedSummary>>,
}

impl Drop for PoolRoutingSummary {
    fn drop(&mut self) {
        if self.gates.is_none() {
            return;
        }
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut batch = WakeBatch::default();
            self.retire_gates_into(&mut batch);
            dispatch_wake_batch_with(batch, true);
        }));
        if let Err(payload) = res {
            WorkerRuntime::release_panic_payload(payload);
        }
    }
}

impl PoolRoutingSummary {
    fn new_empty(
        len: usize,
        decode_members: DecodeMembers,
        gated: bool,
        members: Box<[SummaryMember]>,
    ) -> Arc<Self> {
        Arc::new(Self {
            len,
            counts: std::array::from_fn(|_| AtomicUsize::new(0)),
            next_breaker_probe_ms: AtomicU64::new(if gated { u64::MAX } else { 0 }),
            seq: AtomicU64::new(if len == 0 { 0 } else { EPOCH_STEP + 1 }),
            pending_init: AtomicUsize::new(usize::from(len != 0)),
            decode_members,
            gates: gated.then(|| {
                Box::new(GatedSummary {
                    probe_lock: Mutex::new(()),
                    drain_scheduled: AtomicBool::new(false),
                    gates: Mutex::new(SummaryGates {
                        ready: len == 0,
                        retired: false,
                        wake_on_ready: false,
                        in_flight_writes: 0,
                        avail: 0,
                        overloaded: 0,
                        stalled: 0,
                        members,
                        open_breakers: BTreeSet::new(),
                        open_breaker_by_rt: BTreeMap::new(),
                        closed_before_init: Vec::new(),
                        entries: Vec::new(),
                        wakers: Vec::new(),
                    }),
                })
            }),
        })
    }

    fn collect_live_wakers(gates: &mut SummaryGates, out: &mut WakeBatch) {
        if gates.wakers.is_empty() {
            return;
        }
        let mut aggs = WakeAggs::None;
        gates.entries.retain(|entry| {
            let Some(agg) = entry.agg.upgrade() else {
                return false;
            };
            out.keep_agg(Arc::clone(&agg));
            aggs.push(agg);
            true
        });
        gates.wakers.retain(|weak| {
            let Some(waker) = weak.upgrade() else {
                return false;
            };
            out.push_wake(PendingAvailableWake {
                waker,
                aggs: aggs.clone(),
                retries: 0,
            });
            true
        });
    }

    /// Precomputed membership signature over the worker handle incarnations in this published pool,
    /// passed to [`crate::load::state::LoadSnapshot::decode_active_kv_mean_for_pool`].
    #[inline]
    pub const fn decode_members(&self) -> DecodeMembers {
        self.decode_members
    }

    #[cold]
    #[inline(never)]
    fn defer_wakes_to_unreadable_aggs(gates: &mut SummaryGates, out: &mut WakeBatch) {
        if gates.wakers.is_empty() || gates.entries.is_empty() {
            return;
        }
        gates.entries.retain(|entry| {
            let Some(agg) = entry.agg.upgrade() else {
                return false;
            };
            agg.defer_wakes_if_unreadable_into(&gates.wakers, out);
            out.keep_agg(agg);
            true
        });
    }

    #[cold]
    #[inline(never)]
    fn retire_gates_into(&self, out: &mut WakeBatch) {
        let Some(gated) = &self.gates else {
            return;
        };
        let mut gates = gated.gates.lock();
        if gates.retired {
            return;
        }
        gates.retired = true;
        gates.open_breakers.clear();
        gates.open_breaker_by_rt.clear();
        gates.closed_before_init.clear();
        gates.wakers.clear();
        self.next_breaker_probe_ms
            .store(u64::MAX, Ordering::Release);
        let (avail, over, stalled) = (gates.avail, gates.overloaded, gates.stalled);
        for entry in gates.entries.drain(..) {
            let Some(agg) = entry.agg.upgrade() else {
                continue;
            };
            agg.begin_write();
            if entry.counted_pending {
                agg.pending.fetch_sub(1, Ordering::AcqRel);
            }
            agg.apply_deltas_unchecked(-avail, -over, -stalled);
            agg.release_seq.fetch_add(1, Ordering::Relaxed);
            agg.end_writes_into(1 + entry.counted_in_flight, out);
            out.keep_agg(agg);
        }
    }

    #[cold]
    #[inline(never)]
    fn begin_gated_writes(&self, n: usize, out: &mut WakeBatch) {
        let Some(gated) = &self.gates else {
            return;
        };
        if n == 0 {
            return;
        }
        let mut gates = gated.gates.lock();
        if gates.retired {
            return;
        }
        gates.in_flight_writes = gates.in_flight_writes.saturating_add(n);
        gates.entries.retain_mut(|entry| {
            let Some(agg) = entry.agg.upgrade() else {
                return false;
            };
            agg.begin_writes(n);
            entry.counted_in_flight = entry.counted_in_flight.saturating_add(n);
            out.keep_agg(agg);
            true
        });
    }

    #[cold]
    #[inline(never)]
    fn end_gated_writes(
        &self,
        n: usize,
        d_avail: isize,
        d_over: isize,
        d_stalled: isize,
        wake: bool,
        out: &mut WakeBatch,
    ) {
        let Some(gated) = &self.gates else {
            return;
        };
        let mut gates = gated.gates.lock();
        gates.in_flight_writes = gates.in_flight_writes.saturating_sub(n);
        gates.avail += d_avail;
        gates.overloaded += d_over;
        gates.stalled += d_stalled;
        if !gates.retired {
            gates.entries.retain_mut(|entry| {
                let Some(agg) = entry.agg.upgrade() else {
                    return false;
                };
                let release = entry.counted_in_flight.min(n);
                if release > 0 {
                    entry.counted_in_flight -= release;
                    agg.apply_deltas_unchecked(d_avail, d_over, d_stalled);
                    agg.end_writes_into(release, out);
                } else {
                    agg.apply_deltas_into(d_avail, d_over, d_stalled, out);
                }
                out.keep_agg(agg);
                true
            });
        }
        let drain_wake =
            wake || (gates.ready && gates.in_flight_writes == 0 && gates.wake_on_ready);
        if !drain_wake {
            return;
        }
        if gates.ready && gates.in_flight_writes == 0 {
            gates.wake_on_ready = false;
            Self::defer_wakes_to_unreadable_aggs(&mut gates, out);
            Self::collect_live_wakers(&mut gates, out);
        } else {
            gates.wake_on_ready = true;
        }
    }

    #[cold]
    #[inline(never)]
    fn adjust_gated_counts(&self, d_avail: isize, d_over: isize, d_stalled: isize, wake: bool) {
        let mut batch = WakeBatch::default();
        self.end_gated_writes(0, d_avail, d_over, d_stalled, wake, &mut batch);
        dispatch_wake_batch(batch);
    }

    #[cold]
    #[inline(never)]
    fn set_breaker_gate(
        &self,
        rt_addr: usize,
        open_until_ms: Option<u64>,
        wake_on_earlier: bool,
        out: &mut WakeBatch,
    ) {
        let Some(gated) = &self.gates else {
            return;
        };
        let mut gates = gated.gates.lock();
        if gates.retired {
            return;
        }
        if let Some((prev, _)) = gates.open_breaker_by_rt.remove(&rt_addr) {
            gates.open_breakers.remove(&(prev, rt_addr));
        }
        if !gates.ready {
            if let Some(pos) = gates
                .closed_before_init
                .iter()
                .position(|&addr| addr == rt_addr)
            {
                gates.closed_before_init.swap_remove(pos);
            }
        }
        match open_until_ms {
            Some(until) => {
                let weak = gates.find_member(rt_addr);
                gates.open_breaker_by_rt.insert(rt_addr, (until, weak));
                gates.open_breakers.insert((until, rt_addr));
            }
            None if !gates.ready => {
                gates.closed_before_init.push(rt_addr);
            }
            None => {}
        }
        let prev_min = self.next_breaker_probe_ms.load(Ordering::Relaxed);
        let new_min = gates.open_breakers.first().map_or(u64::MAX, |&(ms, _)| ms);
        let stored = if gates.ready {
            new_min
        } else {
            new_min.min(prev_min)
        };
        self.next_breaker_probe_ms.store(stored, Ordering::Release);
        if !gates.ready {
            if open_until_ms.is_some() {
                gates.wake_on_ready = true;
            }
        } else if wake_on_earlier && stored < prev_min {
            if gates.in_flight_writes > 0 {
                gates.wake_on_ready = true;
            } else {
                Self::defer_wakes_to_unreadable_aggs(&mut gates, out);
                Self::collect_live_wakers(&mut gates, out);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn record_initial_breakers(&self, initial_breakers: &[(usize, u64)]) {
        let Some(gated) = &self.gates else {
            return;
        };
        let mut gates = gated.gates.lock();
        if gates.retired {
            return;
        }
        for &(rt_addr, until) in initial_breakers {
            if gates.open_breaker_by_rt.contains_key(&rt_addr)
                || gates.closed_before_init.contains(&rt_addr)
            {
                continue;
            }
            let weak = gates.find_member(rt_addr);
            gates.open_breaker_by_rt.insert(rt_addr, (until, weak));
            gates.open_breakers.insert((until, rt_addr));
        }
        if !gates.ready && !gates.open_breakers.is_empty() {
            gates.wake_on_ready = true;
        }
        let new_min = gates.open_breakers.first().map_or(u64::MAX, |&(ms, _)| ms);
        let prev_min = self.next_breaker_probe_ms.load(Ordering::Relaxed);
        self.next_breaker_probe_ms.store(
            if gates.ready {
                new_min
            } else {
                new_min.min(prev_min)
            },
            Ordering::Release,
        );
    }

    fn wake_available_wakers(&self) {
        let Some(gated) = &self.gates else {
            return;
        };
        let mut batch = WakeBatch::default();
        {
            let mut gates = gated.gates.lock();
            Self::collect_live_wakers(&mut gates, &mut batch);
        }
        dispatch_wake_batch(batch);
    }

    /// Whether a bounded due-breaker probe or asynchronous drain task is currently active.
    #[inline]
    #[must_use]
    pub fn is_breaker_probe_in_progress(&self) -> bool {
        self.gates.as_ref().is_some_and(|gated| {
            gated.drain_scheduled.load(Ordering::Acquire) || gated.probe_lock.is_locked()
        })
    }

    fn probe_due_batch(
        &self,
        gated: &GatedSummary,
        limit: usize,
        now: u64,
        mut transitioned: Option<&mut Vec<Arc<dyn Worker>>>,
    ) -> Option<bool> {
        let mut out = {
            let mut gates = gated.gates.lock();
            if gates.retired || (self.len > 0 && gates.members.is_empty()) {
                return None;
            }
            let cap = limit.min(gates.open_breakers.len());
            let mut out: Vec<(u64, usize, MemberTarget)> = Vec::with_capacity(cap);
            let mut dead = Vec::new();
            for &(until, rt_addr) in gates.open_breakers.iter().take(limit) {
                if until > now {
                    break;
                }
                match gates
                    .open_breaker_by_rt
                    .get(&rt_addr)
                    .and_then(|(_, target)| target.as_ref())
                {
                    Some(target) => {
                        out.push((until, rt_addr, target.clone()));
                    }
                    None => dead.push((until, rt_addr)),
                }
            }
            for (until, rt_addr) in dead {
                gates.open_breakers.remove(&(until, rt_addr));
                gates.open_breaker_by_rt.remove(&rt_addr);
            }
            if out.is_empty() {
                if gates.ready {
                    let new_min = gates.open_breakers.first().map_or(u64::MAX, |&(ms, _)| ms);
                    self.next_breaker_probe_ms.store(new_min, Ordering::Release);
                }
                return Some(
                    gates
                        .open_breakers
                        .first()
                        .is_some_and(|&(ms, _)| ms <= now),
                );
            }
            out
        };
        struct ProbeResult {
            until: u64,
            rt_addr: usize,
            alive: bool,
            moved: bool,
            worker: Option<Arc<dyn Worker>>,
        }
        let track = transitioned.is_some();
        let mut results = Vec::with_capacity(out.len());
        let mut unprobeable = false;
        for (until, rt_addr, target) in out.drain(..) {
            if self.seq.load(Ordering::Acquire) & INVALIDATED_BIT != 0 {
                return None;
            }
            let (alive, moved, worker) = match (target.runtime.upgrade(), target.breaker.upgrade())
            {
                (Some(rt), Some(cb)) => {
                    if rt.is_active_breaker(&cb) {
                        let fallback_live = || {
                            target.worker.upgrade().filter(|w| {
                                (&**w as &dyn Any)
                                    .downcast_ref::<BasicWorker>()
                                    .is_some_and(|b| {
                                        !b.superseded.load(Ordering::Acquire)
                                            && Arc::ptr_eq(&rt, &b.runtime.load())
                                            && Arc::ptr_eq(&cb, &b.circuit_breaker.load_full())
                                    })
                            })
                        };
                        if track && rt.active_worker(&cb).is_none() && fallback_live().is_none() {
                            unprobeable = true;
                            break;
                        }
                        let (probe, published_owner) = rt.probe_breaker_with_owner(&cb, track);
                        let report = if track {
                            rt.active_worker(&cb)
                                .or(published_owner)
                                .or_else(fallback_live)
                        } else {
                            None
                        };
                        match probe {
                            DueBreakerProbe::Superseded => (false, false, None),
                            DueBreakerProbe::StillOpen => (true, false, report),
                            DueBreakerProbe::Recovered => {
                                if track && report.is_none() {
                                    unprobeable = true;
                                    break;
                                }
                                (true, true, report)
                            }
                        }
                    } else {
                        (false, false, None)
                    }
                }
                _ => (false, false, None),
            };
            results.push(ProbeResult {
                until,
                rt_addr,
                alive,
                moved,
                worker,
            });
        }
        let still_due = {
            let mut gates = gated.gates.lock();
            if gates.retired {
                return None;
            }
            for result in &mut results {
                let until = result.until;
                let rt_addr = result.rt_addr;
                let unchanged = gates
                    .open_breaker_by_rt
                    .get(&rt_addr)
                    .is_some_and(|&(cur, _)| cur == until);
                if let Some(out) = transitioned.as_deref_mut() {
                    if !unchanged || result.moved {
                        if let Some(worker) = result.worker.take() {
                            out.push(worker);
                        }
                    }
                }
                if !unchanged {
                    continue;
                }
                if !result.alive {
                    gates.open_breakers.remove(&(until, rt_addr));
                    gates.open_breaker_by_rt.remove(&rt_addr);
                    if !gates.ready && !gates.closed_before_init.contains(&rt_addr) {
                        gates.closed_before_init.push(rt_addr);
                    }
                    continue;
                }
                let bumped = now.saturating_add(1).max(until);
                if bumped > until {
                    gates.open_breakers.remove(&(until, rt_addr));
                    if let Some(entry) = gates.open_breaker_by_rt.get_mut(&rt_addr) {
                        entry.0 = bumped;
                    }
                    gates.open_breakers.insert((bumped, rt_addr));
                }
            }
            if gates.ready {
                let new_min = gates.open_breakers.first().map_or(u64::MAX, |&(ms, _)| ms);
                self.next_breaker_probe_ms.store(new_min, Ordering::Release);
            }
            gates
                .open_breakers
                .first()
                .is_some_and(|&(ms, _)| ms <= now)
        };
        drop(results);
        if unprobeable {
            return None;
        }
        Some(still_due)
    }

    fn schedule_breaker_drain(self: &Arc<Self>, gated: &GatedSummary) -> bool {
        if self.seq.load(Ordering::Acquire) & INVALIDATED_BIT != 0 {
            return false;
        }
        if gated.drain_scheduled.load(Ordering::Acquire) {
            return true;
        }
        let Ok(handle) = Handle::try_current() else {
            return false;
        };
        if gated
            .drain_scheduled
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return true;
        }
        let weak = Arc::downgrade(self);
        let mut clear = DrainScheduleGuard::armed(Weak::clone(&weak));
        // Best-effort batched breaker recovery: exits once due entries drain or the summary drops,
        // and may terminate safely on runtime shutdown.
        handle.spawn(async move {
            let mut ran_batch = false;
            while let Some(summary) = weak.upgrade() {
                if summary.seq.load(Ordering::Acquire) & INVALIDATED_BIT != 0 {
                    break;
                }
                let Some(gated) = &summary.gates else {
                    break;
                };
                let min_ms = summary.next_breaker_probe_ms.load(Ordering::Acquire);
                if min_ms == u64::MAX || super::health::circuit_breaker::now_ms() < min_ms {
                    clear.disarm();
                    gated.drain_scheduled.store(false, Ordering::Release);
                    let recheck = summary.next_breaker_probe_ms.load(Ordering::Acquire);
                    if recheck != u64::MAX
                        && super::health::circuit_breaker::now_ms() >= recheck
                        && gated
                            .drain_scheduled
                            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                    {
                        clear.rearm();
                        continue;
                    }
                    if ran_batch {
                        summary.wake_available_wakers();
                    }
                    break;
                }
                let still_due = {
                    let _probe = gated.probe_lock.lock();
                    let now = super::health::circuit_breaker::now_ms();
                    summary.probe_due_batch(gated, DRAIN_BATCH_BREAKER_PROBES, now, None)
                };
                ran_batch = true;
                match still_due {
                    Some(true) => tokio::task::yield_now().await,
                    Some(false) => {
                        clear.disarm();
                        gated.drain_scheduled.store(false, Ordering::Release);
                        let more_due = {
                            let now = super::health::circuit_breaker::now_ms();
                            let gates = gated.gates.lock();
                            gates
                                .open_breakers
                                .first()
                                .is_some_and(|&(ms, _)| ms <= now)
                        };
                        if more_due
                            && gated
                                .drain_scheduled
                                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                                .is_ok()
                        {
                            clear.rearm();
                            tokio::task::yield_now().await;
                            continue;
                        }
                        if ran_batch {
                            summary.wake_available_wakers();
                        }
                        break;
                    }
                    None => break,
                }
            }
        });
        true
    }

    /// Probes at most `max_probes` due open-breaker members without blocking on `probe_lock` or
    /// scanning non-due members, scheduling a single batched task for any remainder.
    #[cold]
    #[inline(never)]
    pub fn probe_due_breakers(self: &Arc<Self>, max_probes: usize) -> BreakerProbeOutcome {
        self.probe_due_breakers_inner(max_probes, None)
    }

    /// Like [`Self::probe_due_breakers`], appending up to `max_probes` synchronously probed workers
    /// whose circuit breaker opened for execution or changed its tracked probe deadline.
    #[cold]
    #[inline(never)]
    pub fn probe_due_breakers_reporting(
        self: &Arc<Self>,
        max_probes: usize,
        transitioned: &mut Vec<Arc<dyn Worker>>,
    ) -> BreakerProbeOutcome {
        self.probe_due_breakers_inner(max_probes, Some(transitioned))
    }

    fn probe_due_breakers_inner(
        self: &Arc<Self>,
        max_probes: usize,
        transitioned: Option<&mut Vec<Arc<dyn Worker>>>,
    ) -> BreakerProbeOutcome {
        if self.seq.load(Ordering::Acquire) & INVALIDATED_BIT != 0 {
            return BreakerProbeOutcome::Unprobeable;
        }
        let Some(gated) = &self.gates else {
            return BreakerProbeOutcome::Unprobeable;
        };
        let min_ms = self.next_breaker_probe_ms.load(Ordering::Acquire);
        if min_ms == u64::MAX {
            return BreakerProbeOutcome::NoneDue;
        }
        let now = super::health::circuit_breaker::now_ms();
        if now < min_ms {
            return BreakerProbeOutcome::NoneDue;
        }
        // Let the scheduled drain task own remaining batches instead of taking synchronous probes
        // between yields on a single-threaded runtime.
        if gated.drain_scheduled.load(Ordering::Acquire) {
            return BreakerProbeOutcome::InProgress;
        }
        let Some(probe) = gated.probe_lock.try_lock() else {
            let _ = self.schedule_breaker_drain(gated);
            return BreakerProbeOutcome::InProgress;
        };
        let limit = max_probes.clamp(1, DRAIN_BATCH_BREAKER_PROBES);
        let now = super::health::circuit_breaker::now_ms();
        let still_due = self.probe_due_batch(gated, limit, now, transitioned);
        drop(probe);
        match still_due {
            None => BreakerProbeOutcome::Unprobeable,
            Some(false) => BreakerProbeOutcome::Drained,
            Some(true) => {
                if self.schedule_breaker_drain(gated) {
                    BreakerProbeOutcome::InProgress
                } else {
                    BreakerProbeOutcome::Unprobeable
                }
            }
        }
    }

    fn complete_init_step(&self) {
        let mut batch = WakeBatch::default();
        self.complete_init_step_into(&mut batch);
        dispatch_wake_batch(batch);
    }

    fn complete_init_step_into(&self, out: &mut WakeBatch) {
        if self.pending_init.fetch_sub(1, Ordering::AcqRel) == 1 {
            if let Some(gated) = &self.gates {
                let mut gates = gated.gates.lock();
                gates.ready = true;
                gates.closed_before_init.clear();
                gates.closed_before_init.shrink_to_fit();
                let new_min = if gates.retired {
                    u64::MAX
                } else {
                    gates.open_breakers.first().map_or(u64::MAX, |&(ms, _)| ms)
                };
                self.next_breaker_probe_ms.store(new_min, Ordering::Release);
                gates.entries.retain_mut(|entry| {
                    let Some(agg) = entry.agg.upgrade() else {
                        return false;
                    };
                    if entry.counted_pending {
                        entry.counted_pending = false;
                        agg.finish_pending_into(out);
                    }
                    out.keep_agg(agg);
                    true
                });
                // Publish readable `seq` under `gates` so concurrent `add_available_waker` either
                // joins `out` or observes the readable summary immediately.
                self.seq.fetch_sub(1, Ordering::Release);
                let should_wake = !gates.retired
                    && (std::mem::take(&mut gates.wake_on_ready)
                        || gates.avail > 0
                        || gates.overloaded > 0
                        || gates.stalled > 0
                        || !gates.open_breakers.is_empty());
                if should_wake && gates.in_flight_writes == 0 {
                    Self::defer_wakes_to_unreadable_aggs(&mut gates, out);
                    Self::collect_live_wakers(&mut gates, out);
                } else if should_wake {
                    gates.wake_on_ready = true;
                }
            } else {
                self.seq.fetch_sub(1, Ordering::Release);
            }
        }
    }

    fn finish_initial(&self, initial: [usize; SUMMARY_BUCKETS], initial_breakers: &[(usize, u64)]) {
        if self.len == 0 {
            return;
        }
        for (bucket, count) in initial.into_iter().enumerate().filter(|&(_, c)| c != 0) {
            self.counts[bucket].fetch_add(count, Ordering::AcqRel);
        }
        if self.gates.is_some()
            && (initial[AVAILABLE_BUCKET] != 0
                || initial[OVERLOADED_BUCKET] != 0
                || initial[STALLED_BUCKET] != 0)
        {
            let d_avail = isize::try_from(initial[AVAILABLE_BUCKET]).unwrap_or(0);
            let d_over = isize::try_from(initial[OVERLOADED_BUCKET]).unwrap_or(0);
            let d_stalled = isize::try_from(initial[STALLED_BUCKET]).unwrap_or(0);
            self.adjust_gated_counts(d_avail, d_over, d_stalled, false);
        }
        if self.gates.is_some() && !initial_breakers.is_empty() {
            self.record_initial_breakers(initial_breakers);
        }
        self.complete_init_step();
    }

    /// A runtime whose summaries lock is held attaches when the holder unlocks; until then
    /// [`Self::try_snapshot`] returns `None`.
    pub fn from_runtimes(runtimes: &[Arc<WorkerRuntime>]) -> Arc<Self> {
        let summary = Self::new_empty(
            runtimes.len(),
            DecodeMembers::default(),
            false,
            Box::default(),
        );
        let mut initial = [0usize; SUMMARY_BUCKETS];
        for rt in runtimes {
            if let Some((state, _)) = rt.attach_routing_summary(&summary) {
                initial[state as usize] += 1;
            }
        }
        summary.finish_initial(initial, &[]);
        summary
    }

    /// Returns `None` for empty lists or lists containing a custom or superseded `Worker`; while a
    /// runtime's summaries lock is held, `try_snapshot` returns `None` until the holder unlocks.
    pub fn from_workers(workers: &[Arc<dyn Worker>]) -> Option<Arc<Self>> {
        Self::from_workers_inner(workers, false)
    }

    /// Like [`Self::from_workers`], enabling [`Self::set_available_gate`] forwarding into
    /// [`AvailableAggregate`] observers.
    pub fn from_workers_gated(workers: &[Arc<dyn Worker>]) -> Option<Arc<Self>> {
        Self::from_workers_inner(workers, true)
    }

    fn from_workers_inner(workers: &[Arc<dyn Worker>], gated: bool) -> Option<Arc<Self>> {
        fn basic_of(worker: &Arc<dyn Worker>) -> Option<&BasicWorker> {
            let object: &dyn Any = &**worker;
            object.downcast_ref::<BasicWorker>().filter(|b| {
                !b.superseded.load(Ordering::Acquire)
                    && b.runtime
                        .load()
                        .is_active_breaker(&b.circuit_breaker.load_full())
            })
        }
        if workers.is_empty() || !workers.iter().all(|w| basic_of(w).is_some()) {
            return None;
        }
        let members = if gated {
            let mut list: Vec<SummaryMember> = Vec::with_capacity(workers.len());
            for worker in workers {
                let basic = basic_of(worker)?;
                let runtime = basic.runtime.load();
                let breaker = basic.circuit_breaker.load_full();
                if !runtime.is_active_breaker(&breaker) {
                    return None;
                }
                list.push((
                    Arc::as_ptr(&runtime).addr(),
                    MemberTarget {
                        worker: Arc::downgrade(worker),
                        runtime: Arc::downgrade(&runtime),
                        breaker: Arc::downgrade(&breaker),
                    },
                ));
            }
            list.sort_unstable_by_key(|&(addr, _)| addr);
            list.dedup_by_key(|(addr, _)| *addr);
            list.into_boxed_slice()
        } else {
            Box::default()
        };
        let summary = Self::new_empty(
            workers.len(),
            DecodeMembers::from_workers(workers),
            gated,
            members,
        );
        let mut initial = [0usize; SUMMARY_BUCKETS];
        let mut initial_breakers = Vec::new();
        for worker in workers {
            let runtime = basic_of(worker)?.runtime.load();
            if let Some((state, until)) = runtime.attach_routing_summary(&summary) {
                initial[state as usize] += 1;
                if gated && is_ready_breaker_open_bucket(state) {
                    initial_breakers.push((Arc::as_ptr(&runtime).addr(), until));
                }
            }
        }
        if !workers.iter().all(|w| basic_of(w).is_some()) {
            return None;
        }
        summary.finish_initial(initial, &initial_breakers);
        Some(summary)
    }

    /// Include (`active = true`) or exclude (`active = false`) this summary's live `Available`
    /// and `Overloaded` counts in `aggregate`. `owner` is a strictly monotonic token; a stale
    /// `owner` cannot downgrade a newer attachment or detach a gate owned by a different token.
    pub fn set_available_gate(
        &self,
        aggregate: &Arc<AvailableAggregate>,
        owner: u64,
        active: bool,
    ) -> bool {
        let Some(gated) = &self.gates else {
            return false;
        };
        let mut batch = WakeBatch::default();
        let target = Arc::as_ptr(aggregate);
        {
            let mut gates = gated.gates.lock();
            if gates.retired {
                return false;
            }
            gates.entries.retain(|entry| entry.agg.strong_count() > 0);
            let existing = gates
                .entries
                .iter()
                .position(|entry| std::ptr::eq(entry.agg.as_ptr(), target));
            let (avail, over, stalled) = (gates.avail, gates.overloaded, gates.stalled);
            match (existing, active) {
                (None, true) => {
                    let counted_pending = !gates.ready;
                    let counted_in_flight = gates.in_flight_writes;
                    aggregate.begin_writes(1 + counted_in_flight);
                    if counted_pending {
                        aggregate.pending.fetch_add(1, Ordering::Relaxed);
                    }
                    aggregate.apply_deltas_unchecked(avail, over, stalled);
                    gates.entries.push(GateEntry {
                        agg: Arc::downgrade(aggregate),
                        owner,
                        counted_pending,
                        counted_in_flight,
                    });
                    aggregate.end_writes_into(1, &mut batch);
                }
                (Some(idx), true) => {
                    gates.entries[idx].owner = gates.entries[idx].owner.max(owner);
                }
                (Some(idx), false) if gates.entries[idx].owner == owner => {
                    aggregate.begin_write();
                    let removed = gates.entries.swap_remove(idx);
                    if removed.counted_pending {
                        aggregate.pending.fetch_sub(1, Ordering::AcqRel);
                    }
                    aggregate.apply_deltas_unchecked(-avail, -over, -stalled);
                    aggregate.release_seq.fetch_add(1, Ordering::Relaxed);
                    aggregate.end_writes_into(1 + removed.counted_in_flight, &mut batch);
                }
                _ => {}
            }
        }
        dispatch_wake_batch(batch);
        true
    }

    /// Register a weak waker notified whenever a member enters `Available`, becomes routable via
    /// `Overloaded`/stalled, or publishes an earlier open-breaker probe deadline.
    pub fn add_available_waker(&self, waker: &Arc<dyn AvailableWaker>) -> bool {
        let Some(gated) = &self.gates else {
            return false;
        };
        let target = Arc::as_ptr(waker);
        let mut gates = gated.gates.lock();
        gates.wakers.retain(|weak| weak.strong_count() > 0);
        if !gates
            .wakers
            .iter()
            .any(|weak| std::ptr::addr_eq(weak.as_ptr(), target))
        {
            gates.wakers.push(Arc::downgrade(waker));
        }
        true
    }

    /// Whether this summary currently contributes its `Available` count to `aggregate`.
    #[must_use]
    pub fn is_gated_by(&self, aggregate: &AvailableAggregate) -> bool {
        let target = std::ptr::from_ref(aggregate);
        self.gates.as_ref().is_some_and(|gated| {
            gated
                .gates
                .lock()
                .entries
                .iter()
                .any(|entry| std::ptr::eq(entry.agg.as_ptr(), target))
        })
    }

    /// [`Self::from_workers`] of each of the `N` parts that `part_of` puts a worker's type in. A
    /// type whose part is `N` or more is in none. It blocks on nothing.
    pub fn by_worker_type<const N: usize>(
        workers: &[Arc<dyn Worker>],
        part_of: impl Fn(WorkerType) -> usize,
    ) -> [Option<Arc<Self>>; N] {
        let mut parts: [Vec<Arc<dyn Worker>>; N] = std::array::from_fn(|_| Vec::new());
        for worker in workers {
            if let Some(part) = parts.get_mut(part_of(*worker.worker_type())) {
                part.push(Arc::clone(worker));
            }
        }
        parts.map(|part| Self::from_workers(&part))
    }

    /// Number of pool members tracked by this summary.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this summary tracks zero members.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// True when every member of each pool is [`PublishedRouting::Available`] at one quiescent instant.
    #[inline]
    pub fn all_available_in<const N: usize>(pools: [&Self; N]) -> bool {
        let mut seqs = [0u64; N];
        for i in 0..N {
            let seq = pools[i].seq.load(Ordering::Acquire);
            if seq & IN_FLIGHT_MASK != 0 {
                return false;
            }
            let avail = pools[i].counts[AVAILABLE_BUCKET].load(Ordering::Relaxed);
            summary_hook(i as u8);
            if avail != pools[i].len {
                return false;
            }
            seqs[i] = seq;
        }
        fence(Ordering::Acquire);
        (0..N).all(|i| pools[i].seq.load(Ordering::Relaxed) == seqs[i])
    }

    /// Returns `false` if initialization or a writer is in flight or raced.
    #[inline]
    pub fn all_available(&self) -> bool {
        Self::all_available_in([self])
    }

    /// Loads each `seq` (Acquire, rejecting in-flight) and the counts before `fence(Acquire)`, then
    /// re-checks every `seq`; pairs with the writer's three-pass protocol.
    #[inline]
    fn read_coherent<const N: usize>(pools: [&Self; N]) -> Option<[PoolRoutingSnapshot; N]> {
        let mut seqs = [0u64; N];
        let mut snaps = [PoolRoutingSnapshot::default(); N];
        for i in 0..N {
            let seq = pools[i].seq.load(Ordering::Acquire);
            if seq & IN_FLIGHT_MASK != 0 {
                return None;
            }
            seqs[i] = seq;
            let counts = pools[i]
                .counts
                .each_ref()
                .map(|c| c.load(Ordering::Relaxed));
            let breaker_open_until_ms =
                if counts[OVER_OPEN_BUCKET] | counts[BREAKER_OPEN_BUCKET] == 0 {
                    0
                } else {
                    pools[i].next_breaker_probe_ms.load(Ordering::Relaxed)
                };
            snaps[i] = PoolRoutingSnapshot {
                len: pools[i].len,
                counts,
                breaker_open_until_ms,
            };
            summary_hook(i as u8);
        }
        fence(Ordering::Acquire);
        (0..N)
            .all(|i| pools[i].seq.load(Ordering::Relaxed) == seqs[i])
            .then_some(snaps)
    }

    /// Non-blocking snapshot of all four counts; `None` if initialization or a writer is in flight
    /// or raced.
    #[inline]
    pub fn try_snapshot(&self) -> Option<PoolRoutingSnapshot> {
        Self::read_coherent([self]).map(|[s]| s)
    }

    /// Non-blocking snapshot paired with its quiescent sequence stamp so callers can validate
    /// subsequent member reads against [`Self::sequence_unchanged`].
    #[inline]
    #[must_use]
    pub fn try_snapshot_with_sequence(&self) -> Option<(PoolRoutingSnapshot, u64)> {
        let seq = self.seq.load(Ordering::Acquire);
        if seq & IN_FLIGHT_MASK != 0 {
            return None;
        }
        let counts = self.counts.each_ref().map(|c| c.load(Ordering::Relaxed));
        let breaker_open_until_ms = if counts[OVER_OPEN_BUCKET] | counts[BREAKER_OPEN_BUCKET] == 0 {
            0
        } else {
            self.next_breaker_probe_ms.load(Ordering::Relaxed)
        };
        let snap = PoolRoutingSnapshot {
            len: self.len,
            counts,
            breaker_open_until_ms,
        };
        fence(Ordering::Acquire);
        (self.seq.load(Ordering::Relaxed) == seq).then_some((snap, seq))
    }

    /// Whether `seq` (from [`Self::try_snapshot_with_sequence`]) still matches with no writer
    /// having started, completed, or invalidated the summary since the snapshot was taken.
    #[inline]
    #[must_use]
    pub fn sequence_unchanged(&self, seq: u64) -> bool {
        fence(Ordering::Acquire);
        self.seq.load(Ordering::Relaxed) == seq
    }

    /// Counts of two pools read at one instant, without blocking; `None` if initialization or a
    /// writer is in flight or raced.
    #[inline]
    pub fn coherent_pair(
        first: &Self,
        second: &Self,
    ) -> Option<(PoolRoutingSnapshot, PoolRoutingSnapshot)> {
        Self::read_coherent([first, second]).map(|[a, b]| (a, b))
    }

    /// Counts of three pools read at one instant, without blocking; `None` if initialization or a
    /// writer is in flight or raced.
    #[inline]
    pub fn coherent_triple(
        first: &Self,
        second: &Self,
        third: &Self,
    ) -> Option<(
        PoolRoutingSnapshot,
        PoolRoutingSnapshot,
        PoolRoutingSnapshot,
    )> {
        Self::read_coherent([first, second, third]).map(|[a, b, c]| (a, b, c))
    }
}

#[derive(Debug, Default)]
struct RoutingSummaries {
    pending_mutations: u64,
    inline: [Option<(Weak<PoolRoutingSummary>, usize)>; 4],
    overflow: Vec<(Weak<PoolRoutingSummary>, usize)>,
    published_ready: Option<bool>,
}

impl RoutingSummaries {
    fn mark_pending(&self, s: &PoolRoutingSummary, out: &mut WakeBatch) {
        if self.pending_mutations != 0 {
            s.seq
                .fetch_add(EPOCH_STEP + self.pending_mutations, Ordering::Relaxed);
            if s.gates.is_some() {
                s.begin_gated_writes(self.pending_mutations as usize, out);
            }
        }
    }

    fn push(
        &mut self,
        summary: &Arc<PoolRoutingSummary>,
        out: &mut WakeBatch,
    ) -> Option<Weak<PoolRoutingSummary>> {
        let ptr = Arc::as_ptr(summary);
        let mut free = None;
        for (i, slot) in self.inline.iter_mut().enumerate() {
            match slot {
                Some((w, wt)) if std::ptr::eq(w.as_ptr(), ptr) => {
                    *wt += 1;
                    return None;
                }
                Some((w, _)) if free.is_none() && w.strong_count() == 0 => free = Some(i),
                None if free.is_none() => free = Some(i),
                _ => {}
            }
        }
        if !self.overflow.is_empty() {
            return self.push_with_overflow(summary, free, out);
        }
        self.mark_pending(summary, out);
        let entry = (Arc::downgrade(summary), 1);
        if let Some(i) = free {
            return self.inline[i].replace(entry).map(|(old, _)| old);
        }
        self.overflow.push(entry);
        None
    }

    #[cold]
    #[inline(never)]
    fn push_with_overflow(
        &mut self,
        summary: &Arc<PoolRoutingSummary>,
        free: Option<usize>,
        out: &mut WakeBatch,
    ) -> Option<Weak<PoolRoutingSummary>> {
        let ptr = Arc::as_ptr(summary);
        let replaced = if let Some((_, wt)) = self
            .overflow
            .iter_mut()
            .find(|(w, _)| std::ptr::eq(w.as_ptr(), ptr))
        {
            *wt += 1;
            None
        } else if let Some(i) = free {
            self.mark_pending(summary, out);
            self.inline[i]
                .replace((Arc::downgrade(summary), 1))
                .map(|(old, _)| old)
        } else {
            self.mark_pending(summary, out);
            self.overflow.retain(|(w, _)| w.strong_count() > 0);
            self.overflow.push((Arc::downgrade(summary), 1));
            return None;
        };
        if free.is_some() {
            self.overflow.retain(|(w, _)| w.strong_count() > 0);
            for slot in &mut self.inline {
                if slot.as_ref().is_none_or(|(w, _)| w.strong_count() == 0) {
                    *slot = self.overflow.pop();
                }
            }
        }
        replaced
    }

    fn update_breaker_probe(&mut self, rt_addr: usize, until: u64, out: &mut WakeBatch) {
        let mut inline = [const { None }; 4];
        let mut n = 0;
        for slot in &mut self.inline {
            if let Some((w, _)) = slot.as_ref() {
                if let Some(s) = w.upgrade() {
                    inline[n] = Some(s);
                    n += 1;
                } else {
                    *slot = None;
                }
            }
        }
        let mut overflow = Vec::new();
        self.overflow.retain(|(w, _)| match w.upgrade() {
            Some(s) => {
                overflow.push(s);
                true
            }
            None => false,
        });
        for s in inline[..n]
            .iter_mut()
            .filter_map(Option::take)
            .chain(overflow)
        {
            if s.gates.is_some() {
                s.seq.fetch_add(EPOCH_STEP + 1, Ordering::Relaxed);
                fence(Ordering::Release);
                s.set_breaker_gate(rt_addr, Some(until), true, out);
                s.seq.fetch_sub(1, Ordering::Release);
                out.keep_summary(s);
            }
        }
    }

    fn notify(
        &mut self,
        rt_addr: usize,
        before: u8,
        after: u8,
        breaker_open_until_ms: u64,
        out: &mut WakeBatch,
        publish: impl FnOnce(),
    ) {
        let mut inline = [const { None }; 4];
        let mut n = 0;
        for slot in &mut self.inline {
            if let Some((w, wt)) = slot.as_ref() {
                if let Some(s) = w.upgrade() {
                    inline[n] = Some((s, *wt));
                    n += 1;
                } else {
                    *slot = None;
                }
            }
        }
        let mut overflow = Vec::new();
        if !self.overflow.is_empty() {
            let mut i = 0;
            while i < self.overflow.len() {
                let Some(s) = self.overflow[i].0.upgrade() else {
                    self.overflow.swap_remove(i);
                    continue;
                };
                let wt = self.overflow[i].1;
                if n < 4 {
                    if let Some(slot) = self.inline.iter_mut().find(|slot| slot.is_none()) {
                        *slot = Some(self.overflow.swap_remove(i));
                        inline[n] = Some((s, wt));
                        n += 1;
                        continue;
                    }
                }
                overflow.push((s, wt));
                i += 1;
            }
        }
        if n == 0 && overflow.is_empty() {
            return publish();
        }
        let live = || inline[..n].iter().flatten().chain(&overflow);
        let avail_sign = isize::from(after as usize == AVAILABLE_BUCKET)
            - isize::from(before as usize == AVAILABLE_BUCKET);
        let over_sign = isize::from(after as usize == OVERLOADED_BUCKET)
            - isize::from(before as usize == OVERLOADED_BUCKET);
        let stalled_sign = isize::from(after as usize == STALLED_BUCKET)
            - isize::from(before as usize == STALLED_BUCKET);
        let affects_gates = avail_sign != 0 || over_sign != 0 || stalled_sign != 0;
        for (s, _) in live() {
            s.seq.fetch_add(EPOCH_STEP + 1, Ordering::Relaxed);
            if affects_gates && s.gates.is_some() {
                s.begin_gated_writes(1, out);
            }
        }
        fence(Ordering::Release);
        publish();
        summary_hook(9);
        for (s, w) in live() {
            s.counts[before as usize].fetch_sub(*w, Ordering::Relaxed);
            summary_hook(10);
            s.counts[after as usize].fetch_add(*w, Ordering::Release);
            summary_hook(11);
        }
        if affects_gates {
            let is_bucket_routable =
                |b: usize| matches!(b, AVAILABLE_BUCKET | OVERLOADED_BUCKET | STALLED_BUCKET);
            let was_routable = is_bucket_routable(before as usize);
            let is_routable = is_bucket_routable(after as usize);
            let veto_changed = matches!(
                (before as usize, after as usize),
                (STALLED_BUCKET, OVERLOADED_BUCKET) | (OVERLOADED_BUCKET, STALLED_BUCKET)
            );
            let wake = avail_sign > 0 || (!was_routable && is_routable) || veto_changed;
            for (s, w) in live() {
                if s.gates.is_some() {
                    let weight = isize::try_from(*w).unwrap_or(0);
                    s.end_gated_writes(
                        1,
                        avail_sign * weight,
                        over_sign * weight,
                        stalled_sign * weight,
                        wake,
                        out,
                    );
                }
            }
        }
        if is_ready_breaker_open_bucket(before) || is_ready_breaker_open_bucket(after) {
            let until = is_ready_breaker_open_bucket(after).then_some(breaker_open_until_ms);
            for (s, _) in live() {
                if s.gates.is_some() {
                    s.set_breaker_gate(rt_addr, until, true, out);
                }
            }
        }
        for (s, _) in live() {
            s.seq.fetch_sub(1, Ordering::Release);
            summary_hook(12);
        }
        for (s, _) in inline[..n]
            .iter_mut()
            .filter_map(Option::take)
            .chain(overflow)
        {
            out.keep_summary(s);
        }
    }
}

#[derive(Debug)]
struct PendingSummary {
    observer: Weak<PoolRoutingSummary>,
    next: Option<Arc<PendingSummary>>,
}

impl Drop for PendingSummary {
    fn drop(&mut self) {
        let mut next = self.next.take();
        while let Some(node) = next {
            next = Arc::into_inner(node).and_then(|mut n| n.next.take());
        }
    }
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static SUMMARY_HOOK: std::cell::Cell<Option<fn(u8)>> =
        const { std::cell::Cell::new(None) };
}

#[inline(always)]
pub(crate) fn summary_hook(_point: u8) {
    #[cfg(test)]
    if let Some(f) = SUMMARY_HOOK.get() {
        f(_point);
    }
}

#[cfg(test)]
std::thread_local! {
    static OBSERVER_UNLOCK_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
}

#[inline(always)]
fn unlock_observer_write<T>(guard: MutexGuard<'_, T>) {
    drop(guard);
    #[cfg(test)]
    if let Some(f) = OBSERVER_UNLOCK_HOOK.get() {
        f();
    }
}

/// Alone on its cache lines: every routing decision may load it, and a write beside it would cost
/// each a miss.
#[repr(align(128))]
struct PublishedWord(AtomicU64);

static PUBLISHED_WORD: PublishedWord = PublishedWord(AtomicU64::new(1));

/// A caller that reads it before a check and reads the same value again knows no worker's
/// published routing state changed in between. For pool-level availability without a
/// process-wide word load, use [`PoolRoutingSummary`].
#[inline]
pub fn published_word() -> u64 {
    PUBLISHED_WORD.0.load(Ordering::Acquire)
}

pub(super) fn routing_state_series(
    status: WorkerStatus,
    overloaded: bool,
    stall: Option<StallReason>,
    circuit_open: bool,
) -> usize {
    match status {
        WorkerStatus::Pending => 1,
        WorkerStatus::NotReady => 2,
        WorkerStatus::Failed => 3,
        WorkerStatus::Draining => 4,
        WorkerStatus::Ready if overloaded => 5,
        WorkerStatus::Ready => match stall {
            Some(StallReason::Unreachable) => 6,
            Some(StallReason::Wedged) => 7,
            None if circuit_open => 8,
            None => 0,
        },
    }
}

const LOAD_TIMELINE_CAP: usize = 512;

#[derive(Debug, Default)]
struct LoadTimeline {
    entries: VecDeque<(Instant, usize)>,
}

impl LoadTimeline {
    fn record(&mut self, at: Instant, load: usize) {
        if let Some(last) = self.entries.back_mut() {
            if last.0 == at {
                last.1 = load;
                return;
            }
        }
        if self.entries.len() >= LOAD_TIMELINE_CAP {
            self.entries.pop_front();
        }
        self.entries.push_back((at, load));
    }

    /// `None` if `start` predates retained history or the count changed during `(start, end]`.
    fn load_at_window(&self, start: Instant, end: Instant) -> Option<usize> {
        let start_idx = self.entries.partition_point(|&(at, _)| at <= start);
        if start_idx == 0 {
            return None;
        }
        let baseline = self.entries[start_idx - 1].1;
        if end <= start {
            return Some(baseline);
        }
        let end_idx = self.entries.partition_point(|&(at, _)| at <= end);
        self.entries
            .range(start_idx..end_idx)
            .all(|&(_, load)| load == baseline)
            .then_some(baseline)
    }

    /// `None` if `earliest` predates retained history; otherwise the count at `at`.
    fn load_at_if_retained(&self, earliest: Instant, at: Instant) -> Option<usize> {
        if self
            .entries
            .front()
            .is_none_or(|&(first, _)| first > earliest)
        {
            return None;
        }
        let idx = self.entries.partition_point(|&(t, _)| t <= at);
        idx.checked_sub(1).map(|i| self.entries[i].1)
    }
}

/// Shared mutable worker state preserved across same-URL replacements.
#[derive(Debug)]
pub struct WorkerRuntime {
    url: Box<str>,
    status: AtomicU8,
    status_epoch: AtomicU64,
    cache_trace_epochs_valid: AtomicBool,
    consecutive_failures: AtomicUsize,
    consecutive_successes: AtomicUsize,
    total_pending_probes: AtomicUsize,
    load_counter: AtomicUsize,
    load_key: LoadKey,
    load_timeline_enabled: AtomicBool,
    load_timeline: Mutex<LoadTimeline>,
    /// Admission must claim against the engine's running window, not read `load_counter`: two
    /// dispatches that saw the last free slot would both send.
    pd_admitted: AtomicUsize,
    /// Updated only under the queue's lock.
    pd_waiting_rooms: AtomicUsize,
    pd_queue: Mutex<PdQueue>,
    processed_counter: AtomicUsize,
    worker_routing_key_load: WorkerRoutingKeyLoad,
    revision: AtomicU64,
    drained_at: AtomicU64,
    overloaded: AtomicBool,
    /// Liveness veto: low 7 bits hold a [`StallReason`] (0 = none); high bit is the private
    /// `STALL_PROVISIONAL_UNREACHABLE_BIT` (masked by `stall_reason()`).
    stall: AtomicU8,
    /// Serializes liveness's moves of `stall` and `engine_stalled`. Taken inside the load
    /// monitor's reports lock, the registry's mutation lock, and the collector's slot lock,
    /// outside `publish_lock` and `prefill`.
    liveness_lock: Mutex<()>,
    liveness_signalled: AtomicBool,
    /// Series table index plus one (0 = none yet), with `BREAKER_OPEN_BIT` when the breaker is open
    /// and `STALE_BIT` when a retired instance marked it.
    published_state: AtomicU8,
    /// Monotonic `circuit_breaker::now_ms` deadline for the last published open-breaker state.
    breaker_open_until_ms: AtomicU64,
    /// Held from the read of the facts to the last gauge write: racing publishes would otherwise
    /// leave two series at 1, or a stale code over a fresh one.
    publish_lock: Mutex<()>,
    defer_lock_depth: AtomicUsize,
    has_pending_available_wakes: AtomicBool,
    pending_available_wakes: Mutex<WakeBatch>,
    active_breaker: ArcSwapOption<CircuitBreaker>,
    transferred_to: ArcSwapOption<WorkerRuntime>,
    active_worker: Mutex<Option<Weak<dyn Worker>>>,
    /// Fast-path flag paired with `pending_summaries` so uncontended unlocks skip `ArcSwap::load`.
    has_pending_summaries: AtomicBool,
    routing_summaries: Mutex<RoutingSummaries>,
    pending_summaries: ArcSwapOption<PendingSummary>,
    /// In [`super::health::liveness::now_ms`] milliseconds.
    last_contact_ms: AtomicU64,
    last_sibling_contact_ms: AtomicU64,
    last_waiting_reqs: AtomicI64,
    contact_state: AtomicU64,
    unreachable_since_ms: Mutex<u64>,
    pushed_loads: AtomicBool,
    load_record_seq: AtomicU64,
    engine_stalled: AtomicBool,
    contact_wake: Arc<Notify>,
    admitted_at_ms: AtomicU64,
    warmup_base_admitted_ms: AtomicU64,
    warmup_base_blocks: AtomicUsize,
    divert_until_ms: AtomicU64,
    /// Per-engine streaming activity counters and busy clock.
    activity: ArcSwap<EngineActivity>,
    has_load_observers: AtomicBool,
    load_observers: ArcSwapOption<Box<[LoadObserverEntry]>>,
    load_observers_write: Mutex<u64>,
    has_readiness_observers: AtomicBool,
    readiness_scope_id: u64,
    next_readiness_observer_id: AtomicU64,
    readiness_observers: ArcSwapOption<Box<[ReadinessObserverEntry]>>,
    readiness_observers_write: Mutex<()>,
    kv_events: OnceLock<Box<KvEventStats>>,
    pub(crate) liveness_guard: ArcSwapOption<WorkerLivenessGuard>,
}

/// Per-engine streaming activity and busy-clock state, shared across same-engine replacements and
/// replaced when a worker moves to a different engine identity.
#[derive(Debug)]
pub struct EngineActivity {
    last_token_ms: AtomicU64,
    busy_since_ms: AtomicU64,
    active_requests: AtomicUsize,
    tracked_in_flight: AtomicUsize,
    producing_streams: AtomicUsize,
    last_load_sample: AtomicUsize,
    /// One lock for the whole book: a request's end racing another's start would otherwise lose
    /// the busy interval.
    prefill: Mutex<PrefillBook>,
    encoded_cold_start_answered: AtomicBool,
    encoded_cold_start: Mutex<ColdStartClock>,
}

impl EngineActivity {
    pub(crate) fn new(now_ms: u64) -> Self {
        Self {
            last_token_ms: AtomicU64::new(now_ms),
            busy_since_ms: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
            tracked_in_flight: AtomicUsize::new(0),
            producing_streams: AtomicUsize::new(0),
            last_load_sample: AtomicUsize::new(0),
            prefill: Mutex::new(PrefillBook::default()),
            encoded_cold_start_answered: AtomicBool::new(false),
            encoded_cold_start: Mutex::new(ColdStartClock::default()),
        }
    }

    /// Record that a prefill started on this engine generation.
    pub fn note_prefill_started(&self, tokens: u64, timed: bool) {
        self.note_prefill_started_at(tokens, timed, super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_prefill_started`] at `now_ms` on the gateway clock.
    pub fn note_prefill_started_at(&self, tokens: u64, timed: bool, now_ms: u64) {
        self.prefill.lock().started(tokens, timed, now_ms);
    }

    /// Record that a prefill finished on this engine generation.
    pub fn note_prefill_ended(&self, tokens: u64, timed: bool, cached: Option<u64>) {
        self.note_prefill_ended_at(
            tokens,
            timed,
            cached,
            super::health::liveness::now_ms().max(1),
        );
    }

    /// [`Self::note_prefill_ended`] at `now_ms` on the gateway clock.
    pub fn note_prefill_ended_at(
        &self,
        tokens: u64,
        timed: bool,
        cached: Option<u64>,
        now_ms: u64,
    ) {
        self.prefill.lock().ended(tokens, timed, cached, now_ms);
    }

    /// Estimated prefill throughput for this engine generation, or `0` until sampled.
    pub fn prefill_rate_tps(&self) -> u64 {
        self.prefill.lock().rate_tps
    }

    /// Estimated time to drain the prefill backlog on this engine generation.
    pub fn prefill_backlog(&self) -> Duration {
        self.prefill.lock().eta(0)
    }

    /// Estimated prefill time for `tokens` behind this engine generation's pending backlog.
    pub fn prefill_eta(&self, tokens: u64) -> Duration {
        self.prefill.lock().eta(tokens)
    }

    /// Time since this engine generation last answered a prefill, or `None` if it never has.
    pub fn prefill_answered_ago(&self) -> Option<Duration> {
        self.prefill_answered_ago_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_answered_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_answered_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.prefill.lock().answered_ago(now_ms)
    }

    /// Stamp now as the last time a decode worker showed output from KV this engine generation
    /// handed off.
    pub fn note_prefill_handoff(&self) {
        self.note_prefill_handoff_at(super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_prefill_handoff`] at `now_ms` on the gateway clock.
    pub fn note_prefill_handoff_at(&self, now_ms: u64) {
        self.prefill.lock().handed_off(now_ms);
    }

    /// Time since this engine generation's last decode-witnessed KV handoff, or `None`.
    pub fn prefill_handed_off_ago(&self) -> Option<Duration> {
        self.prefill_handed_off_ago_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_handed_off_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_handed_off_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.prefill.lock().handed_off_ago(now_ms)
    }

    /// Whether `tokens` or a pending prompt exceeds the longest prompt this engine generation has
    /// answered.
    pub fn prefill_cold_shape(&self, tokens: u64) -> bool {
        self.prefill.lock().cold_shape(tokens)
    }

    /// Duration of this engine generation's current unanswered prefill run, or `None`.
    pub fn prefill_unanswered_run(&self) -> Option<Duration> {
        self.prefill_unanswered_run_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_unanswered_run`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_run_at(&self, now_ms: u64) -> Option<Duration> {
        self.prefill.lock().unanswered_run(now_ms)
    }

    /// Cumulative unanswered prefill time on this engine generation since its last answer.
    pub fn prefill_unanswered_total(&self) -> Duration {
        self.prefill_unanswered_total_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_unanswered_total`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_total_at(&self, now_ms: u64) -> Duration {
        self.prefill.lock().unanswered_total(now_ms)
    }

    /// Whether this engine generation has answered a behind-encode prefill.
    #[inline]
    pub fn encoded_cold_start_answered(&self) -> bool {
        self.encoded_cold_start_answered.load(Ordering::Acquire)
    }

    /// Record that a behind-encode prefill started on this engine generation.
    pub fn note_encoded_cold_start_started(&self) {
        self.note_encoded_cold_start_started_at(super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_encoded_cold_start_started`] at `now_ms` on the gateway clock.
    pub fn note_encoded_cold_start_started_at(&self, now_ms: u64) {
        if self.encoded_cold_start_answered() {
            return;
        }
        self.encoded_cold_start.lock().started(now_ms);
    }

    /// Record that a behind-encode prefill finished on this engine generation.
    pub fn note_encoded_cold_start_ended(&self, answered: bool) {
        self.note_encoded_cold_start_ended_at(answered, super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_encoded_cold_start_ended`] at `now_ms` on the gateway clock.
    pub fn note_encoded_cold_start_ended_at(&self, answered: bool, now_ms: u64) {
        if self.encoded_cold_start_answered() {
            return;
        }
        if self.encoded_cold_start.lock().ended(answered, now_ms) {
            self.encoded_cold_start_answered
                .store(true, Ordering::Release);
        }
    }

    /// Unanswered behind-encode time before this engine generation's first encoded answer, or
    /// `None` once warm.
    pub fn encoded_cold_start_unanswered_total(&self) -> Option<Duration> {
        self.encoded_cold_start_unanswered_total_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::encoded_cold_start_unanswered_total`] as of `now_ms` on the gateway clock.
    pub fn encoded_cold_start_unanswered_total_at(&self, now_ms: u64) -> Option<Duration> {
        if self.encoded_cold_start_answered() {
            return None;
        }
        self.encoded_cold_start.lock().unanswered_total(now_ms)
    }

    pub fn note_tracked_started(&self) {
        self.note_tracked_started_at(super::health::liveness::now_ms());
    }

    pub fn note_tracked_started_at(&self, now_ms: u64) {
        if self.tracked_in_flight.fetch_add(1, Ordering::Relaxed) == 0 {
            self.busy_since_ms.store(now_ms.max(1), Ordering::Relaxed);
        }
    }

    pub fn note_tracked_ended(&self) {
        let _ =
            self.tracked_in_flight
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |tracked| {
                    Some(tracked.saturating_sub(1))
                });
    }

    pub fn note_output_started(&self) {
        self.producing_streams.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_output_ended(&self) {
        let _ = self
            .producing_streams
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(1))
            });
    }

    pub fn output_silence(&self) -> Option<Duration> {
        (self.producing_streams.load(Ordering::Relaxed) > 0)
            .then(|| WorkerRuntime::age_of(self.last_token_ms.load(Ordering::Relaxed)))
    }

    pub fn note_engine_progress_at(&self, now: u64) {
        if self.last_token_ms.load(Ordering::Relaxed) < now {
            self.last_token_ms.fetch_max(now, Ordering::Relaxed);
        }
    }

    pub(crate) fn tracked_load(&self) -> usize {
        self.tracked_in_flight.load(Ordering::Relaxed)
    }

    pub(crate) fn progress_reference_ms(&self) -> u64 {
        self.last_token_ms
            .load(Ordering::Relaxed)
            .max(self.busy_since_ms.load(Ordering::Relaxed))
    }

    pub(crate) fn token_progress_age(&self) -> Duration {
        WorkerRuntime::age_of(self.progress_reference_ms())
    }

    pub(crate) fn note_request_started(&self) {
        if self.active_requests.fetch_add(1, Ordering::Relaxed) == 0 {
            self.busy_since_ms
                .store(super::health::liveness::now_ms().max(1), Ordering::Relaxed);
        }
    }

    pub(crate) fn note_request_ended(&self) {
        if self
            .active_requests
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            == Ok(1)
        {
            self.busy_since_ms.store(0, Ordering::Relaxed);
        }
    }
}

/// Low on purpose: a higher prior can call a cold engine wedged on a burst of long prompts before
/// it can have answered.
pub(crate) const COLD_PREFILL_TOKENS_PER_SEC: u64 = 10_000;

const PREFILL_WINDOW_MS: u64 = 1_000;

const PREFILL_AVERAGE_SPAN_MS: u64 = 30_000;

const TRANSPORT_FAILED_BIT: u64 = 1;
const FAILURE_QUEUED_BIT: u64 = 1 << 1;
const FAILURE_BITS: u64 = TRANSPORT_FAILED_BIT | FAILURE_QUEUED_BIT;
const FAILURE_SEQ_SHIFT: u32 = 2;
const FAILURE_SEQ_BITS: u32 = 31;
const FAILURE_SEQ_STEP: u64 = 1 << FAILURE_SEQ_SHIFT;
const FAILURE_SEQ_MASK: u64 = ((1u64 << FAILURE_SEQ_BITS) - 1) << FAILURE_SEQ_SHIFT;
const CONTACT_EPOCH_SHIFT: u32 = FAILURE_SEQ_SHIFT + FAILURE_SEQ_BITS;
const CONTACT_EPOCH_STEP: u64 = 1u64 << CONTACT_EPOCH_SHIFT;
const CONTACT_EPOCH_MASK: u64 = !((1u64 << CONTACT_EPOCH_SHIFT) - 1);

fn bump_failure_seq(cur: u64) -> u64 {
    let next = (cur & FAILURE_SEQ_MASK).wrapping_add(FAILURE_SEQ_STEP) & FAILURE_SEQ_MASK;
    (cur & !FAILURE_SEQ_MASK) | next
}

fn advance_epoch_word(cur: u64) -> u64 {
    (cur & CONTACT_EPOCH_MASK).wrapping_add(CONTACT_EPOCH_STEP) | (cur & FAILURE_SEQ_MASK)
}

#[derive(Debug, Default)]
struct ColdStartClock {
    answered: bool,
    pending: u32,
    run_since_ms: u64,
    unanswered_ms: u64,
}

impl ColdStartClock {
    fn started(&mut self, now_ms: u64) {
        if self.answered {
            return;
        }
        if self.pending == 0 {
            self.run_since_ms = now_ms.max(1);
        }
        self.pending = self.pending.saturating_add(1);
    }

    fn ended(&mut self, answered: bool, now_ms: u64) -> bool {
        if self.answered {
            return false;
        }
        self.pending = self.pending.saturating_sub(1);
        if answered {
            self.answered = true;
            self.pending = 0;
            self.run_since_ms = 0;
            self.unanswered_ms = 0;
            return true;
        }
        if self.pending == 0 && self.run_since_ms > 0 {
            self.unanswered_ms = self
                .unanswered_ms
                .saturating_add(now_ms.saturating_sub(self.run_since_ms));
            self.run_since_ms = 0;
        }
        false
    }

    fn unanswered_total(&self, now_ms: u64) -> Option<Duration> {
        (!self.answered).then(|| {
            let open = if self.pending > 0 && self.run_since_ms > 0 {
                now_ms.saturating_sub(self.run_since_ms)
            } else {
                0
            };
            Duration::from_millis(self.unanswered_ms.saturating_add(open))
        })
    }
}

/// Only streaming prompts are timed; a non-streaming prompt counts in the backlog but opens no busy
/// interval and makes no sample.
#[derive(Debug, Default)]
struct PrefillBook {
    pending: u64,
    timed: u64,
    /// Zero until a window of first tokens has been seen.
    rate_tps: u64,
    average_tokens: u64,
    average_busy_ms: u64,
    busy_since_ms: Option<u64>,
    window_busy_ms: u64,
    window_tokens: u64,
    last_answer_ms: u64,
    last_timed_answer_ms: u64,
    last_handoff_ms: u64,
    pending_prompts: BTreeMap<u64, u32>,
    longest_answered: u64,
    run_since_ms: u64,
    run_answered: bool,
    unanswered_ms: u64,
}

impl PrefillBook {
    fn started(&mut self, tokens: u64, timed: bool, now_ms: u64) {
        if tokens == 0 {
            return;
        }
        if self.pending == 0 {
            self.run_since_ms = now_ms.max(1);
            self.run_answered = false;
        }
        self.pending = self.pending.saturating_add(tokens);
        *self.pending_prompts.entry(tokens).or_insert(0) += 1;
        if !timed {
            return;
        }
        if self.timed == 0 {
            self.busy_since_ms = Some(now_ms);
        }
        self.timed = self.timed.saturating_add(tokens);
    }

    fn ended(&mut self, tokens: u64, timed: bool, cached: Option<u64>, now_ms: u64) {
        self.pending = self.pending.saturating_sub(tokens);
        self.forget_prompt(tokens);
        if cached.is_some() {
            // Two first responses can take their stamps in one order and
            // this lock in the other: the latest answer stays the latest.
            self.last_answer_ms = self.last_answer_ms.max(now_ms);
            self.longest_answered = self.longest_answered.max(tokens);
            self.run_answered = true;
            self.unanswered_ms = 0;
        }
        if self.pending == 0 && self.run_since_ms > 0 {
            if cached.is_none() {
                let since = self.last_answer_ms.max(self.run_since_ms);
                self.unanswered_ms = self
                    .unanswered_ms
                    .saturating_add(now_ms.saturating_sub(since));
            }
            self.run_since_ms = 0;
        }
        if !timed {
            return;
        }
        self.timed = self.timed.saturating_sub(tokens);
        let Some(cached) = cached else {
            // With no timed prompt left, the interval closes banking only time up to the latest
            // timed answer; an untimed answer put no tokens in the window.
            if self.timed == 0 {
                if let Some(since) = self.busy_since_ms.take() {
                    let answered = self.last_timed_answer_ms.min(now_ms);
                    self.window_busy_ms = self
                        .window_busy_ms
                        .saturating_add(answered.saturating_sub(since));
                }
            }
            return;
        };
        self.last_timed_answer_ms = self.last_timed_answer_ms.max(now_ms);
        if tokens > 0 {
            self.observe(tokens.saturating_sub(cached), now_ms);
        }
        if self.timed == 0 {
            if let Some(since) = self.busy_since_ms.take() {
                self.window_busy_ms = self
                    .window_busy_ms
                    .saturating_add(now_ms.saturating_sub(since));
            }
        }
    }

    fn window_span_ms(&self, now_ms: u64) -> u64 {
        let open = self
            .busy_since_ms
            .map_or(0, |since| now_ms.saturating_sub(since));
        self.window_busy_ms.saturating_add(open)
    }

    fn observe(&mut self, tokens: u64, now_ms: u64) {
        self.window_tokens = self.window_tokens.saturating_add(tokens);
        let span_ms = self.window_span_ms(now_ms);
        if span_ms < PREFILL_WINDOW_MS {
            return;
        }
        if self.window_tokens > 0 {
            let sample = self.window_tokens.saturating_mul(1000) / span_ms;
            let estimate = if self.rate_tps == 0 {
                sample
            } else {
                self.rate_tps.midpoint(sample)
            };
            let average = self.average_with(self.window_tokens, span_ms);
            self.rate_tps = estimate.min(average).max(1);
        }
        self.window_busy_ms = 0;
        self.window_tokens = 0;
        if self.busy_since_ms.is_some() {
            self.busy_since_ms = Some(now_ms);
        }
    }

    fn average_with(&mut self, tokens: u64, busy_ms: u64) -> u64 {
        self.average_tokens = self.average_tokens.saturating_add(tokens);
        self.average_busy_ms = self.average_busy_ms.saturating_add(busy_ms);
        let average = self.average_tokens.saturating_mul(1000) / self.average_busy_ms;
        if self.average_busy_ms > PREFILL_AVERAGE_SPAN_MS {
            self.average_tokens =
                self.average_tokens.saturating_mul(PREFILL_AVERAGE_SPAN_MS) / self.average_busy_ms;
            self.average_busy_ms = PREFILL_AVERAGE_SPAN_MS;
        }
        average
    }

    fn eta(&self, extra: u64) -> Duration {
        let pending = self.pending.saturating_add(extra);
        if pending == 0 {
            return Duration::ZERO;
        }
        let rate = match self.rate_tps {
            0 => COLD_PREFILL_TOKENS_PER_SEC,
            rate => rate,
        };
        Duration::from_millis(pending.saturating_mul(1000) / rate)
    }

    fn answered_ago(&self, now_ms: u64) -> Option<Duration> {
        (self.last_answer_ms > 0)
            .then(|| Duration::from_millis(now_ms.saturating_sub(self.last_answer_ms)))
    }

    fn handed_off(&mut self, now_ms: u64) {
        self.last_handoff_ms = self.last_handoff_ms.max(now_ms);
    }

    fn handed_off_ago(&self, now_ms: u64) -> Option<Duration> {
        (self.last_handoff_ms > 0)
            .then(|| Duration::from_millis(now_ms.saturating_sub(self.last_handoff_ms)))
    }

    fn unanswered_run(&self, now_ms: u64) -> Option<Duration> {
        (self.run_since_ms > 0 && !self.run_answered).then(|| {
            Duration::from_millis(
                self.unanswered_ms
                    .saturating_add(now_ms.saturating_sub(self.run_since_ms)),
            )
        })
    }

    fn unanswered_total(&self, now_ms: u64) -> Duration {
        let run = if self.run_since_ms > 0 && !self.run_answered {
            now_ms.saturating_sub(self.run_since_ms)
        } else {
            0
        };
        Duration::from_millis(self.unanswered_ms.saturating_add(run))
    }

    fn cold_shape(&self, extra: u64) -> bool {
        let longest_pending = self
            .pending_prompts
            .keys()
            .next_back()
            .copied()
            .unwrap_or(0);
        self.longest_answered > 0 && longest_pending.max(extra) > self.longest_answered
    }

    fn forget_prompt(&mut self, tokens: u64) {
        if let Some(count) = self.pending_prompts.get_mut(&tokens) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.pending_prompts.remove(&tokens);
            }
        }
    }
}

/// Outcome of trying to claim PD admission rooms immediately or join the queue.
#[derive(Debug)]
#[must_use = "a queued place goes back through `pd_dequeue`"]
pub enum PdTry {
    Claimed,
    Queued {
        place: u64,
        wake: Option<Arc<Notify>>,
    },
}

#[derive(Debug, Default)]
struct PdQueue {
    next: u64,
    waiting: VecDeque<PdPlace>,
    min_rooms: Option<usize>,
}

#[derive(Debug)]
struct PdPlace {
    place: u64,
    rooms: usize,
    wake: Arc<Notify>,
}

impl PdQueue {
    fn push(&mut self, rooms: usize) -> (u64, Arc<Notify>) {
        let place = self.next;
        self.next += 1;
        let wake = Arc::new(Notify::new());
        self.waiting.push_back(PdPlace {
            place,
            rooms,
            wake: Arc::clone(&wake),
        });
        self.min_rooms = Some(self.min_rooms.map_or(rooms, |min| min.min(rooms)));
        (place, wake)
    }

    fn remove(&mut self, place: u64) -> Option<(usize, Vec<Arc<Notify>>)> {
        let mut fewest_ahead: Option<usize> = None;
        let mut found = None;
        for (idx, waiting) in self.waiting.iter().enumerate() {
            if waiting.place == place {
                let could_claim = fewest_ahead.is_none_or(|fewest| waiting.rooms < fewest);
                found = Some((idx, could_claim));
                break;
            }
            fewest_ahead = Some(fewest_ahead.map_or(waiting.rooms, |min| min.min(waiting.rooms)));
        }
        let (at, could_claim) = found?;
        let rooms = self.waiting.remove(at).map_or(0, |gone| gone.rooms);
        if could_claim {
            let (wakes, min_rooms) = self.claimable_wakes_and_min();
            self.min_rooms = min_rooms;
            Some((rooms, wakes))
        } else {
            Some((rooms, Vec::new()))
        }
    }

    fn may_claim(&self, place: u64) -> bool {
        let mut fewest_ahead: Option<usize> = None;
        for waiting in &self.waiting {
            if waiting.place == place {
                return fewest_ahead.is_none_or(|fewest| waiting.rooms < fewest);
            }
            fewest_ahead = Some(fewest_ahead.map_or(waiting.rooms, |min| min.min(waiting.rooms)));
        }
        false
    }

    fn may_claim_newcomer(&self, rooms: usize) -> bool {
        self.min_rooms.is_none_or(|min| rooms < min)
    }

    fn claimable_wakes_and_min(&self) -> (Vec<Arc<Notify>>, Option<usize>) {
        let mut fewest_ahead: Option<usize> = None;
        let mut wakes = Vec::new();
        for waiting in &self.waiting {
            if fewest_ahead.is_none_or(|fewest| waiting.rooms < fewest) {
                wakes.push(Arc::clone(&waiting.wake));
                fewest_ahead = Some(waiting.rooms);
            }
        }
        (wakes, fewest_ahead)
    }
}

impl WorkerRuntime {
    pub fn new(url: &str, initial_status: WorkerStatus) -> Self {
        Self {
            url: Box::from(url),
            status: AtomicU8::new(initial_status as u8),
            status_epoch: AtomicU64::new(0),
            cache_trace_epochs_valid: AtomicBool::new(!matches!(
                initial_status,
                WorkerStatus::NotReady | WorkerStatus::Failed
            )),
            consecutive_failures: AtomicUsize::new(0),
            consecutive_successes: AtomicUsize::new(0),
            total_pending_probes: AtomicUsize::new(0),
            load_counter: AtomicUsize::new(0),
            load_key: LoadKey::for_url(url),
            load_timeline_enabled: AtomicBool::new(false),
            load_timeline: Mutex::new(LoadTimeline::default()),
            pd_admitted: AtomicUsize::new(0),
            pd_waiting_rooms: AtomicUsize::new(0),
            pd_queue: Mutex::new(PdQueue::default()),
            processed_counter: AtomicUsize::new(0),
            worker_routing_key_load: WorkerRoutingKeyLoad::new(url),
            revision: AtomicU64::new(0),
            drained_at: AtomicU64::new(0),
            overloaded: AtomicBool::new(false),
            stall: AtomicU8::new(0),
            liveness_lock: Mutex::new(()),
            liveness_signalled: AtomicBool::new(false),
            published_state: AtomicU8::new(0),
            breaker_open_until_ms: AtomicU64::new(0),
            publish_lock: Mutex::new(()),
            defer_lock_depth: AtomicUsize::new(0),
            has_pending_available_wakes: AtomicBool::new(false),
            pending_available_wakes: Mutex::new(WakeBatch::default()),
            active_breaker: ArcSwapOption::empty(),
            transferred_to: ArcSwapOption::empty(),
            active_worker: Mutex::new(None),
            has_pending_summaries: AtomicBool::new(false),
            routing_summaries: Mutex::new(RoutingSummaries {
                published_ready: Some(initial_status == WorkerStatus::Ready),
                ..Default::default()
            }),
            pending_summaries: ArcSwapOption::empty(),
            last_contact_ms: AtomicU64::new(super::health::liveness::now_ms()),
            last_sibling_contact_ms: AtomicU64::new(0),
            last_waiting_reqs: AtomicI64::new(0),
            contact_state: AtomicU64::new(0),
            unreachable_since_ms: Mutex::new(u64::MAX),
            pushed_loads: AtomicBool::new(false),
            load_record_seq: AtomicU64::new(0),
            engine_stalled: AtomicBool::new(false),
            contact_wake: Arc::new(Notify::new()),
            admitted_at_ms: AtomicU64::new(super::health::liveness::now_ms()),
            warmup_base_admitted_ms: AtomicU64::new(u64::MAX),
            warmup_base_blocks: AtomicUsize::new(0),
            divert_until_ms: AtomicU64::new(0),
            activity: ArcSwap::from_pointee(EngineActivity::new(super::health::liveness::now_ms())),
            has_load_observers: AtomicBool::new(false),
            load_observers: ArcSwapOption::empty(),
            load_observers_write: Mutex::new(0),
            has_readiness_observers: AtomicBool::new(false),
            readiness_scope_id: NEXT_READINESS_SCOPE_ID.fetch_add(1, Ordering::Relaxed),
            next_readiness_observer_id: AtomicU64::new(1),
            readiness_observers: ArcSwapOption::empty(),
            readiness_observers_write: Mutex::new(()),
            kv_events: OnceLock::new(),
            liveness_guard: ArcSwapOption::empty(),
        }
    }

    /// Dense slot handle for O(1) scored-load lookup in [`crate::load::state::LoadSnapshot`].
    #[inline(always)]
    pub fn load_key(&self) -> &LoadKey {
        &self.load_key
    }

    pub fn note_admitted(&self) {
        self.admitted_at_ms
            .store(super::health::liveness::now_ms(), Ordering::Relaxed);
    }

    pub fn admitted_age(&self) -> Duration {
        Self::age_of(self.admitted_at_ms.load(Ordering::Relaxed))
    }

    pub fn divert_until_ms(&self) -> u64 {
        self.divert_until_ms.load(Ordering::Relaxed)
    }

    pub fn note_diverted(&self, until_ms: u64) {
        self.divert_until_ms.store(until_ms, Ordering::Relaxed);
    }

    /// The baseline is the count first seen for the current admission, since a restarted engine's
    /// stale blocks stay indexed; it drops to zero if the index was cleared.
    pub fn warmup_growth(&self, indexed: usize) -> usize {
        let admitted = self.admitted_at_ms.load(Ordering::Relaxed);
        if self.warmup_base_admitted_ms.load(Ordering::Relaxed) != admitted {
            self.warmup_base_admitted_ms
                .store(admitted, Ordering::Relaxed);
            self.warmup_base_blocks.store(indexed, Ordering::Relaxed);
            return 0;
        }
        let base = self.warmup_base_blocks.load(Ordering::Relaxed);
        if indexed < base {
            self.warmup_base_blocks.store(0, Ordering::Relaxed);
            return indexed;
        }
        indexed - base
    }

    pub fn engine_activity(&self) -> Arc<EngineActivity> {
        self.activity.load_full()
    }

    pub(crate) fn replace_activity(&self, activity: Arc<EngineActivity>) {
        if activity.tracked_in_flight.load(Ordering::Relaxed) == 0
            && activity.active_requests.load(Ordering::Relaxed) == 0
        {
            activity
                .last_token_ms
                .store(super::health::liveness::now_ms(), Ordering::Relaxed);
        }
        self.activity.store(activity);
    }

    pub fn note_transport_failure(&self) {
        let _g = self.unreachable_since_ms.lock();
        self.contact_state
            .update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
                bump_failure_seq(cur) | TRANSPORT_FAILED_BIT
            });
    }

    pub(crate) fn contact_failure_seq(&self) -> u64 {
        self.contact_state.load(Ordering::Acquire) & FAILURE_SEQ_MASK
    }

    pub(crate) fn queue_contact_failure(&self) -> u64 {
        self.contact_state
            .update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                bump_failure_seq(cur) | FAILURE_QUEUED_BIT
            })
            & CONTACT_EPOCH_MASK
    }

    pub(crate) fn note_contact_failure(
        &self,
        stall: Duration,
        observed_epoch: u64,
    ) -> Option<Option<StallReason>> {
        let mut since = self.unreachable_since_ms.lock();
        if self
            .contact_state
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                ((cur & CONTACT_EPOCH_MASK) == observed_epoch)
                    .then_some((cur & !FAILURE_QUEUED_BIT) | TRANSPORT_FAILED_BIT)
            })
            .is_err()
        {
            return None;
        }
        let prev = self.stall_reason();
        if prev == Some(StallReason::Unreachable) {
            *since = super::health::liveness::now_ms();
            return None;
        }
        if self.contact_age() < stall {
            return None;
        }
        // Hold `publish_lock` across the provisional check and commit while keeping the provisional
        // bit private from lock-free `stall_reason()` readers.
        let _publish = self.publish_lock.lock();
        let prev_raw = prev.map_or(0, |r| r as u8);
        self.stall.store(
            prev_raw | STALL_PROVISIONAL_UNREACHABLE_BIT,
            Ordering::Release,
        );
        fence(Ordering::SeqCst);
        #[cfg(test)]
        tests::fire_provisional_stall_hook(tests::ProvisionalStallPoint::BeforeEpochCheck);
        if self.contact_state.load(Ordering::Acquire) & CONTACT_EPOCH_MASK != observed_epoch {
            self.stall.store(prev_raw, Ordering::Release);
            return None;
        }
        #[cfg(test)]
        tests::fire_provisional_stall_hook(tests::ProvisionalStallPoint::BeforeCommit);
        self.set_stall_locked(&mut since, Some(StallReason::Unreachable));
        Some(prev)
    }

    pub(crate) fn try_release_unreachable_trial(&self, trial: Duration) -> bool {
        let mut since = self.unreachable_since_ms.lock();
        if trial.is_zero()
            || self.stall_reason() != Some(StallReason::Unreachable)
            || Self::age_of(*since) < trial
        {
            return false;
        }
        self.contact_state
            .fetch_and(!TRANSPORT_FAILED_BIT, Ordering::Release);
        self.set_stall_locked(&mut since, None)
    }

    pub fn transport_failure_pending(&self) -> bool {
        self.contact_state.load(Ordering::Acquire) & TRANSPORT_FAILED_BIT != 0
    }

    pub(crate) fn contact_failure_active(&self) -> bool {
        self.contact_state.load(Ordering::Acquire) & FAILURE_BITS != 0
    }

    pub fn stall_reason(&self) -> Option<StallReason> {
        StallReason::from_u8(self.stall.load(Ordering::Acquire) & STALL_REASON_MASK)
    }

    pub(crate) fn unreachable_or_provisional(&self) -> bool {
        let raw = self.stall.load(Ordering::Acquire);
        raw & STALL_PROVISIONAL_UNREACHABLE_BIT != 0
            || StallReason::from_u8(raw & STALL_REASON_MASK) == Some(StallReason::Unreachable)
    }

    pub(crate) fn has_stall_or_provisional(&self) -> bool {
        self.stall.load(Ordering::Acquire) != 0
    }

    fn set_stall_locked(&self, since: &mut u64, reason: Option<StallReason>) -> bool {
        let next = reason.map_or(0, |r| r as u8);
        if self.stall.swap(next, Ordering::AcqRel) & STALL_REASON_MASK == next {
            return false;
        }
        *since = (reason == Some(StallReason::Unreachable))
            .then(super::health::liveness::now_ms)
            .unwrap_or(u64::MAX);
        true
    }

    /// Set or clear the veto; `true` when it changed.
    pub fn set_stall(&self, reason: Option<StallReason>) -> bool {
        self.set_stall_locked(&mut self.unreachable_since_ms.lock(), reason)
    }

    /// Returns `true` when no signal was waiting, which is when the caller sends one.
    pub(crate) fn mark_liveness_signalled(&self) -> bool {
        !self.liveness_signalled.swap(true, Ordering::AcqRel)
    }

    /// The loop calls this before its sink reads the veto; as a swap it orders against marks so no
    /// move is lost.
    pub(crate) fn liveness_signal_taken(&self) {
        self.liveness_signalled.swap(false, Ordering::AcqRel);
    }

    /// The code of the `smg_worker_state` series published last (0 when none was), with `STALE_BIT`
    /// and `BREAKER_OPEN_BIT` set as they apply.
    pub fn published_state(&self) -> u8 {
        self.published_state.load(Ordering::Acquire)
    }

    /// Classify the last published routing state for O(1) pool-level checks.
    #[inline]
    pub fn published_routing(&self) -> PublishedRouting {
        classify_published_state(self.published_state())
    }

    /// Whether the last published state falls in the stalled (`unreachable`/`wedged`) bucket.
    #[inline]
    #[must_use]
    pub fn is_published_stalled(&self) -> bool {
        classify_summary_bucket(self.published_state()) as usize == STALLED_BUCKET
    }

    /// Whether the last published state falls in either tracked ready open-breaker bucket.
    #[inline]
    #[must_use]
    pub fn is_published_breaker_open(&self) -> bool {
        is_ready_breaker_open_bucket(classify_summary_bucket(self.published_state()))
    }

    /// Number of live [`PoolRoutingSummary`] observers currently attached to this runtime.
    #[cfg(any(test, feature = "test-util"))]
    pub fn live_routing_summary_count(&self) -> usize {
        let mut batch = WakeBatch::default();
        let mut summaries = self.routing_summaries.lock();
        self.drain_pending(&mut summaries, &mut batch);
        let count = summaries
            .inline
            .iter()
            .flatten()
            .chain(&summaries.overflow)
            .filter(|(w, _)| w.strong_count() > 0)
            .count();
        self.unlock_and_drain(summaries, &mut batch);
        self.dispatch_or_defer_wakes(batch);
        count
    }

    /// Number of live [`PoolRoutingSummary`] observers currently stored past the inline slots.
    #[cfg(any(test, feature = "test-util"))]
    pub fn routing_summary_overflow_len(&self) -> usize {
        let mut batch = WakeBatch::default();
        let mut summaries = self.routing_summaries.lock();
        self.drain_pending(&mut summaries, &mut batch);
        let count = summaries
            .overflow
            .iter()
            .filter(|(w, _)| w.strong_count() > 0)
            .count();
        self.unlock_and_drain(summaries, &mut batch);
        self.dispatch_or_defer_wakes(batch);
        count
    }

    /// Hold the `routing_summaries` mutex so a test can verify a path does not lock it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn lock_routing_summaries_for_test(&self) -> impl Drop + '_ {
        struct Guard<'a>(&'a WorkerRuntime, Option<MutexGuard<'a, RoutingSummaries>>);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                if let Some(guard) = self.1.take() {
                    let mut batch = WakeBatch::default();
                    self.0.unlock_and_drain(guard, &mut batch);
                    self.0.dispatch_or_defer_wakes(batch);
                }
            }
        }
        Guard(self, Some(self.routing_summaries.lock()))
    }

    #[inline]
    fn drain_pending(&self, summaries: &mut RoutingSummaries, out: &mut WakeBatch) {
        if self.has_pending_summaries.load(Ordering::Relaxed) {
            self.drain_pending_slow(summaries, out);
        }
    }

    #[cold]
    #[inline(never)]
    fn drain_pending_slow(&self, summaries: &mut RoutingSummaries, out: &mut WakeBatch) {
        // Cleared before the take, so a push after the take raises the flag again.
        // Acquire pairs with every producer's Release RMW sequence on `has_pending_summaries`.
        self.has_pending_summaries.swap(false, Ordering::Acquire);
        summary_hook(15);
        let Some(mut node) = self.pending_summaries.swap(None) else {
            return;
        };
        let rt_addr = std::ptr::from_ref(self).addr();
        let state = classify_summary_bucket(self.published_state.load(Ordering::Relaxed));
        let breaker_until = self.breaker_open_until_ms.load(Ordering::Relaxed);
        loop {
            if let Some(summary) = node.observer.upgrade() {
                let _ = summaries.push(&summary, out);
                summary.counts[state as usize].fetch_add(1, Ordering::AcqRel);
                if summary.gates.is_some() {
                    let d_avail = isize::from(state as usize == AVAILABLE_BUCKET);
                    let d_over = isize::from(state as usize == OVERLOADED_BUCKET);
                    let d_stalled = isize::from(state as usize == STALLED_BUCKET);
                    if d_avail != 0 || d_over != 0 || d_stalled != 0 {
                        summary.end_gated_writes(0, d_avail, d_over, d_stalled, true, out);
                    }
                    if is_ready_breaker_open_bucket(state) {
                        summary.set_breaker_gate(rt_addr, Some(breaker_until), true, out);
                    }
                }
                summary.complete_init_step_into(out);
                out.keep_summary(summary);
            }
            let Some(next) = node.next.as_ref().cloned() else {
                break;
            };
            node = next;
        }
    }

    #[inline]
    fn unlock_and_drain<'a>(
        &'a self,
        mut guard: MutexGuard<'a, RoutingSummaries>,
        out: &mut WakeBatch,
    ) {
        loop {
            self.drain_pending(&mut guard, out);
            summary_hook(13);
            drop(guard);
            fence(Ordering::SeqCst);
            if !self.has_pending_summaries.load(Ordering::Relaxed) {
                return;
            }
            let Some(next) = self.routing_summaries.try_lock() else {
                return;
            };
            guard = next;
        }
    }

    pub(crate) fn set_active_breaker(&self, breaker: Arc<CircuitBreaker>) {
        self.transferred_to.store(None);
        self.active_breaker.store(Some(breaker));
    }

    pub(crate) fn clear_active_breaker(&self) {
        self.active_breaker.store(None);
        *self.active_worker.lock() = None;
    }

    pub(crate) fn set_transferred_to(&self, target: &Arc<Self>) {
        self.transferred_to.store(Some(Arc::clone(target)));
    }

    pub(crate) fn has_active_breaker(&self) -> bool {
        self.active_breaker.load().is_some()
    }

    pub(crate) fn set_active_worker(self: &Arc<Self>, worker: &Arc<dyn Worker>) {
        let valid = (&**worker as &dyn Any)
            .downcast_ref::<BasicWorker>()
            .is_some_and(|basic| {
                !basic.superseded.load(Ordering::Acquire)
                    && Arc::ptr_eq(self, &basic.runtime.load())
                    && self.is_active_breaker(&basic.circuit_breaker.load_full())
            });
        *self.active_worker.lock() = valid.then(|| Arc::downgrade(worker));
    }

    pub(crate) fn clear_active_worker(&self) {
        *self.active_worker.lock() = None;
    }

    pub(crate) fn active_worker(
        self: &Arc<Self>,
        breaker: &Arc<CircuitBreaker>,
    ) -> Option<Arc<dyn Worker>> {
        let worker = self.active_worker.lock().as_ref().and_then(Weak::upgrade)?;
        let valid = (&*worker as &dyn Any)
            .downcast_ref::<BasicWorker>()
            .is_some_and(|basic| {
                !basic.superseded.load(Ordering::Acquire)
                    && Arc::ptr_eq(self, &basic.runtime.load())
                    && Arc::ptr_eq(&basic.circuit_breaker.load_full(), breaker)
                    && self.is_active_breaker(breaker)
            });
        valid.then_some(worker)
    }

    pub(crate) fn is_active_breaker(&self, breaker: &Arc<CircuitBreaker>) -> bool {
        self.active_breaker
            .load()
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, breaker))
    }

    pub(crate) fn publish_state_for_breaker_locked(
        &self,
        breaker: &CircuitBreaker,
        forget_previous: bool,
    ) -> bool {
        if forget_previous {
            let _ = self.update_published_state_raw(|p| (p != 0).then_some(0), None);
        }
        let (status, stall) = (self.status(), self.stall_reason());
        let open_until_ms = breaker.open_until_ms();
        let circuit_open = open_until_ms.is_some();
        let index = routing_state_series(status, self.is_overloaded(), stall, circuit_open);
        let series = index as u8 + 1;
        let code = series | (u8::from(circuit_open) * BREAKER_OPEN_BIT);
        let ready = status == WorkerStatus::Ready && !circuit_open && stall.is_none();
        let (prev, notify) = self.update_published_state_with_breaker(
            |p| (p != code).then_some(code),
            Some(ready),
            open_until_ms,
        );
        let previous = prev & SERIES_MASK;
        if previous == series {
            return notify;
        }
        let (state, reason) = ROUTING_STATE_SERIES[index];
        Metrics::set_worker_state(&self.url, state, reason, true);
        if let Some(left) = (previous as usize).checked_sub(1) {
            let (state, reason) = ROUTING_STATE_SERIES[left];
            Metrics::set_worker_state(&self.url, state, reason, false);
        }
        notify
    }

    fn publish_active_breaker_probe_with_owner(
        self: &Arc<Self>,
        breaker: &Arc<CircuitBreaker>,
        in_flight: Option<RoutingMutationGuard>,
        track_owner: bool,
    ) -> (bool, Option<Arc<dyn Worker>>) {
        let _defer = Self::defer_readiness_notifications();
        let mut publish = self.publish_lock();
        let active = self.is_active_breaker(breaker);
        let (notify, owner) = if active {
            let notify = self.publish_state_for_breaker_locked(breaker, false);
            let owner = track_owner.then(|| self.active_worker(breaker)).flatten();
            (notify, owner)
        } else {
            (false, None)
        };
        publish.record_readiness(notify);
        drop(publish);
        drop(in_flight);
        (active, owner)
    }

    #[cfg(test)]
    pub(crate) fn publish_active_breaker_probe(
        self: &Arc<Self>,
        breaker: &Arc<CircuitBreaker>,
        in_flight: Option<RoutingMutationGuard>,
    ) -> bool {
        self.publish_active_breaker_probe_with_owner(breaker, in_flight, false)
            .0
    }

    fn publish_transferred_breaker_probe(self: &Arc<Self>, breaker: &Arc<CircuitBreaker>) {
        let mut cur = Arc::clone(self);
        for _ in 0..16 {
            let Some(next) = cur.transferred_to.load_full() else {
                return;
            };
            if Arc::ptr_eq(&cur, &next) {
                return;
            }
            if next
                .publish_active_breaker_probe_with_owner(breaker, None, false)
                .0
            {
                return;
            }
            cur = next;
        }
    }

    #[cfg(test)]
    pub(crate) fn probe_breaker(
        self: &Arc<Self>,
        breaker: &Arc<CircuitBreaker>,
    ) -> DueBreakerProbe {
        self.probe_breaker_with_owner(breaker, false).0
    }

    fn probe_breaker_with_owner(
        self: &Arc<Self>,
        breaker: &Arc<CircuitBreaker>,
        track_owner: bool,
    ) -> (DueBreakerProbe, Option<Arc<dyn Worker>>) {
        if !self.is_active_breaker(breaker) {
            return (DueBreakerProbe::Superseded, None);
        }
        if breaker.peek_state() != CircuitState::Open {
            if self.published_state() & BREAKER_OPEN_BIT != 0 {
                let (active, owner) =
                    self.publish_active_breaker_probe_with_owner(breaker, None, track_owner);
                if !active {
                    self.publish_transferred_breaker_probe(breaker);
                    return (DueBreakerProbe::Superseded, None);
                }
                return (DueBreakerProbe::Recovered, owner);
            }
            let owner = track_owner.then(|| self.active_worker(breaker)).flatten();
            return (DueBreakerProbe::Recovered, owner);
        }
        let g = breaker
            .open_window_left()
            .is_none()
            .then(|| self.begin_routing_mutation());
        let (state, transitioned) = breaker.state_with_transition();
        let mut owner = None;
        if transitioned
            || (state != CircuitState::Open && self.published_state() & BREAKER_OPEN_BIT != 0)
        {
            let (active, published_owner) =
                self.publish_active_breaker_probe_with_owner(breaker, g, track_owner);
            if !active {
                if transitioned {
                    self.publish_transferred_breaker_probe(breaker);
                }
                return (DueBreakerProbe::Superseded, None);
            }
            owner = published_owner;
        }
        if !self.is_active_breaker(breaker) {
            if transitioned {
                self.publish_transferred_breaker_probe(breaker);
            }
            return (DueBreakerProbe::Superseded, None);
        }
        if track_owner {
            owner = self.active_worker(breaker).or(owner);
        }
        let probe = if state == CircuitState::Open {
            DueBreakerProbe::StillOpen
        } else {
            DueBreakerProbe::Recovered
        };
        (probe, owner)
    }

    fn take_pending_available_wakes(&self) -> WakeBatch {
        let mut pending = self.pending_available_wakes.lock();
        self.has_pending_available_wakes
            .store(false, Ordering::Release);
        std::mem::take(&mut *pending)
    }

    fn dispatch_or_defer_wakes(&self, batch: WakeBatch) {
        if batch.is_empty() {
            return;
        }
        let mut defer = defer_available_wakes();
        if defer.tls_active {
            let WakeBatch {
                wakes,
                keep_aggs,
                keep_summaries,
            } = batch;
            defer.push(wakes);
            drop(keep_summaries);
            drop(keep_aggs);
            return;
        }
        drop(defer);
        if self.defer_lock_depth.load(Ordering::Acquire) > 0 {
            {
                let mut pending = self.pending_available_wakes.lock();
                pending.extend(batch);
                self.has_pending_available_wakes
                    .store(true, Ordering::Release);
            }
            fence(Ordering::SeqCst);
            if self.defer_lock_depth.load(Ordering::Acquire) == 0 {
                let drained = self.take_pending_available_wakes();
                dispatch_wake_batch(drained);
            }
            return;
        }
        dispatch_wake_batch(batch);
    }

    fn attach_routing_summary(&self, summary: &Arc<PoolRoutingSummary>) -> Option<(u8, u64)> {
        if let Some(mut guard) = self.routing_summaries.try_lock() {
            let mut batch = WakeBatch::default();
            let replaced = guard.push(summary, &mut batch);
            let code = self.published_state.load(Ordering::Relaxed);
            let until = self.breaker_open_until_ms.load(Ordering::Relaxed);
            self.unlock_and_drain(guard, &mut batch);
            drop(replaced);
            self.dispatch_or_defer_wakes(batch);
            return Some((classify_summary_bucket(code), until));
        }
        self.attach_routing_summary_deferred(summary);
        None
    }

    #[cold]
    #[inline(never)]
    fn attach_routing_summary_deferred(&self, summary: &Arc<PoolRoutingSummary>) {
        summary.pending_init.fetch_add(1, Ordering::Relaxed);
        let observer = Arc::downgrade(summary);
        self.pending_summaries.rcu(|head| {
            Some(Arc::new(PendingSummary {
                observer: observer.clone(),
                next: head.as_ref().cloned(),
            }))
        });
        summary_hook(14);
        // Release RMW preserves C++20 release sequences across concurrent producers.
        self.has_pending_summaries.swap(true, Ordering::Release);
        fence(Ordering::SeqCst);
        if let Some(guard) = self.routing_summaries.try_lock() {
            let mut batch = WakeBatch::default();
            self.unlock_and_drain(guard, &mut batch);
            self.dispatch_or_defer_wakes(batch);
        }
    }

    pub(super) fn update_published_state_raw(
        &self,
        next: impl FnOnce(u8) -> Option<u8>,
        next_ready: Option<bool>,
    ) -> (u8, bool) {
        self.update_published_state_with_breaker(next, next_ready, None)
    }

    pub(super) fn update_published_state_with_breaker(
        &self,
        next: impl FnOnce(u8) -> Option<u8>,
        next_ready: Option<bool>,
        open_until_ms: Option<u64>,
    ) -> (u8, bool) {
        let mut batch = WakeBatch::default();
        let mut summaries = self.routing_summaries.lock();
        let previous = self.published_state.load(Ordering::Relaxed);
        let prev_until = self.breaker_open_until_ms.load(Ordering::Relaxed);
        let next_until = open_until_ms.unwrap_or(0);
        let readiness_changed = next_ready.is_some_and(|ready| {
            let changed = summaries.published_ready != Some(ready);
            summaries.published_ready = Some(ready);
            changed
        });
        let rt_addr = std::ptr::from_ref(self).addr();
        let Some(code) = next(previous) else {
            if is_ready_breaker_open_bucket(classify_summary_bucket(previous))
                && next_until != prev_until
            {
                self.breaker_open_until_ms
                    .store(next_until, Ordering::Release);
                summaries.update_breaker_probe(rt_addr, next_until, &mut batch);
            }
            self.unlock_and_drain(summaries, &mut batch);
            self.dispatch_or_defer_wakes(batch);
            return (previous, readiness_changed);
        };
        if next_ready.is_none() && code & STALE_BIT != 0 {
            summaries.published_ready = None;
        }
        let (before, after) = (
            classify_summary_bucket(previous),
            classify_summary_bucket(code),
        );
        self.breaker_open_until_ms.store(
            if is_ready_breaker_open_bucket(after) {
                next_until
            } else {
                0
            },
            Ordering::Release,
        );
        let store = || self.published_state.store(code, Ordering::Release);
        if before == after {
            store();
            if is_ready_breaker_open_bucket(after) && next_until != prev_until {
                summaries.update_breaker_probe(rt_addr, next_until, &mut batch);
            }
        } else {
            summaries.notify(rt_addr, before, after, next_until, &mut batch, store);
        }
        PUBLISHED_WORD.0.fetch_add(1, Ordering::AcqRel);
        self.unlock_and_drain(summaries, &mut batch);
        self.dispatch_or_defer_wakes(batch);
        let stale_marked = code & STALE_BIT != 0 && previous & STALE_BIT == 0;
        (previous, readiness_changed || stale_marked)
    }

    fn push_pending_readiness(&self, cutoff: u64) {
        let id = self.readiness_scope_id;
        let _ = PENDING_READINESS.try_with(|c| {
            let (inl, ovf) = &mut *c.borrow_mut();
            let tail = ovf
                .iter_mut()
                .rev()
                .chain(inl.iter_mut().rev())
                .find(|e| e.0 == id);
            if let Some((_, n, _)) = tail.filter(|e| e.2 == cutoff) {
                *n = n.saturating_add(1);
            } else if let Some(s) = ovf
                .is_empty()
                .then(|| inl.iter_mut().find(|e| e.0 == 0))
                .flatten()
            {
                *s = (id, 1, cutoff);
            } else {
                ovf.push_back((id, 1, cutoff));
            }
        });
    }

    fn take_pending_readiness(&self) -> PendingBatch {
        let id = self.readiness_scope_id;
        PENDING_READINESS
            .try_with(|c| {
                let (inl, ovf) = &mut *c.borrow_mut();
                if inl[0].0 == 0 && ovf.is_empty() {
                    return (None, Vec::new());
                }
                let (mut first, mut rest) = (None, Vec::new());
                let mut push = |item| {
                    if first.is_none() {
                        first = Some(item);
                    } else {
                        rest.push(item);
                    }
                };
                let mut write = 0;
                for read in 0..inl.len() {
                    let e = inl[read];
                    if e.0 == 0 {
                        break;
                    } else if e.0 == id {
                        push((e.1, e.2));
                    } else {
                        inl[write] = e;
                        write += 1;
                    }
                }
                ovf.retain(|&(k, n, cut)| {
                    if k == id {
                        push((n, cut));
                        false
                    } else {
                        true
                    }
                });
                while write < inl.len() {
                    inl[write] = ovf.pop_front().unwrap_or((0, 0, 0));
                    write += 1;
                }
                (first, rest)
            })
            .unwrap_or_default()
    }

    fn flush_pending_batch(self: &Arc<Self>, (first, rest): PendingBatch) {
        let Some((count, cutoff)) = first else { return };
        let _defer = (!rest.is_empty()).then(Self::defer_readiness_notifications);
        for (count, cutoff) in std::iter::once((count, cutoff)).chain(rest) {
            if count > 0 && self.has_readiness_observers.load(Ordering::Acquire) {
                self.notify_or_defer_readiness_slow(count, cutoff);
            }
        }
    }

    fn record_pending_readiness(&self, notify: bool) {
        if notify {
            fence(Ordering::SeqCst);
            if self.has_readiness_observers.load(Ordering::Acquire) {
                debug_assert!(
                    self.publish_lock.is_locked(),
                    "swap_published_state/mark_published_stale require publish_lock() held"
                );
                let cutoff = self.next_readiness_observer_id.load(Ordering::Acquire);
                self.push_pending_readiness(cutoff);
            }
        }
    }

    /// Called under [`Self::publish_lock`]; dropping the guard dispatches readiness notifications.
    pub fn mark_published_stale(&self) {
        let (_, notify) = self
            .update_published_state_raw(|p| (p & STALE_BIT == 0).then_some(p | STALE_BIT), None);
        self.record_pending_readiness(notify);
    }

    /// Called under [`Self::publish_lock`]; returns the previous code (0 when none). A change moves
    /// [`published_word`] after the code is written and notifies when the publish guard drops.
    pub fn swap_published_state(&self, code: u8) -> u8 {
        let ready = (code & STALE_BIT == 0).then(|| {
            matches!(code, AVAILABLE_CODE | OVERLOADED_CODE) && self.stall_reason().is_none()
        });
        let (prev, notify) =
            self.update_published_state_raw(|p| (p != code).then_some(code), ready);
        self.record_pending_readiness(notify);
        prev
    }

    /// The lock a publish of the `smg_worker_state` series holds from the read of the facts to its
    /// last gauge write. Takes `&Arc<Self>` so dropping the returned [`PublishGuard`] unlocks,
    /// flushes pending readiness transitions, and drains deferred callbacks (with unwind-isolated
    /// observer drops) outside the mutex.
    pub fn publish_lock(self: &Arc<Self>) -> PublishGuard<'_> {
        let _guard = self.publish_lock.lock();
        self.defer_lock_depth.fetch_add(1, Ordering::AcqRel);
        let _flush = PublishFlushGuard {
            rt: self,
            extra_readiness: None,
        };
        let _defer = Self::defer_readiness_notifications();
        PublishGuard {
            _guard,
            _flush,
            _defer,
        }
    }

    /// Run `f` under [`Self::publish_lock`] and notify readiness observers after releasing it.
    pub fn with_publish_lock<R>(self: &Arc<Self>, f: impl FnOnce() -> R) -> R {
        let _publish = self.publish_lock();
        f()
    }

    pub(crate) fn liveness_lock(&self) -> LivenessGuard<'_> {
        let _guard = self.liveness_lock.lock();
        self.defer_lock_depth.fetch_add(1, Ordering::AcqRel);
        let _flush = LivenessFlushGuard(self);
        let _defer = Self::defer_readiness_notifications();
        LivenessGuard {
            _guard,
            _flush,
            _defer,
        }
    }

    fn advance_contact_epoch(&self) {
        self.contact_state
            .update(Ordering::AcqRel, Ordering::Relaxed, advance_epoch_word);
        fence(Ordering::SeqCst);
    }

    pub fn note_contact(&self) {
        self.last_contact_ms
            .fetch_max(super::health::liveness::now_ms(), Ordering::Release);
        self.advance_contact_epoch();
        self.contact_wake.notify_one();
    }

    pub(crate) fn note_contact_if_failure_seq(
        &self,
        expected_failure_seq: u64,
        contact_ms: u64,
    ) -> bool {
        self.last_contact_ms
            .fetch_max(contact_ms, Ordering::Release);
        let expected = expected_failure_seq & FAILURE_SEQ_MASK;
        if self
            .contact_state
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                ((cur & FAILURE_SEQ_MASK) == expected).then_some(advance_epoch_word(cur))
            })
            .is_err()
        {
            return false;
        }
        fence(Ordering::SeqCst);
        #[cfg(test)]
        tests::fire_probe_epoch_hook();
        self.contact_wake.notify_one();
        true
    }

    pub fn note_token_progress(&self) {
        self.note_token_progress_at(super::health::liveness::now_ms());
    }

    /// [`Self::note_token_progress`] at `now` on the gateway clock.
    pub fn note_token_progress_at(&self, now: u64) {
        self.activity.load().note_engine_progress_at(now);
        self.note_token_contact_at(now);
    }

    /// Record primary-transport contact at `now` on the gateway clock without touching engine
    /// activity; returns after loads alone within the stamped millisecond when no failure flags are
    /// set.
    pub(crate) fn note_token_contact_at(&self, now: u64) {
        if self.last_contact_ms.load(Ordering::Relaxed) >= now
            && self.contact_state.load(Ordering::Acquire) & FAILURE_BITS == 0
        {
            return;
        }
        self.last_contact_ms.fetch_max(now, Ordering::Release);
        self.advance_contact_epoch();
        self.contact_wake.notify_one();
    }

    /// Record decoded token progress without touching primary-transport contact state.
    pub fn note_engine_progress_at(&self, now: u64) {
        self.activity.load().note_engine_progress_at(now);
    }

    /// `notify_one` semantics: a contact before anyone waits is not lost.
    pub fn contact_wake(&self) -> Arc<Notify> {
        Arc::clone(&self.contact_wake)
    }

    pub fn contact_age(&self) -> Duration {
        Self::age_of(self.last_contact_ms.load(Ordering::Acquire))
    }

    pub fn note_sibling_contact(&self) {
        self.last_sibling_contact_ms
            .store(super::health::liveness::now_ms(), Ordering::Relaxed);
    }

    pub fn latest_contact_age(&self) -> Duration {
        let primary = self.last_contact_ms.load(Ordering::Acquire);
        let sibling = self.last_sibling_contact_ms.load(Ordering::Relaxed);
        Self::age_of(primary.max(sibling))
    }

    pub fn note_load_record(&self) {
        self.pushed_loads.store(true, Ordering::Relaxed);
    }

    /// Called only from `liveness::on_load_report_on`, under `liveness_lock` and after its
    /// superseded check: the stall fences compare this seq under that lock, against accepted
    /// pushed reports alone.
    pub(crate) fn note_pushed_load_report(&self) {
        self.load_record_seq.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn load_record_seq(&self) -> u64 {
        self.load_record_seq.load(Ordering::Acquire)
    }

    /// The monitor that took this worker's load records stopped: the worker
    /// reads as one whose stream never pushed, until that stream's next
    /// record ([`Self::note_load_record`]). Preserves `engine_stalled`.
    pub(crate) fn forget_load_records(&self) {
        self.pushed_loads.store(false, Ordering::Relaxed);
    }

    /// Clears `pushed_loads` and `engine_stalled` under `liveness_lock` if `expected_seq` matches.
    pub(crate) fn retire_load_records(&self, expected_seq: Option<u64>) -> bool {
        let _liveness = self.liveness_lock.lock();
        if expected_seq.is_some_and(|seq| self.load_record_seq() != seq) {
            return false;
        }
        self.pushed_loads.store(false, Ordering::Relaxed);
        self.engine_stalled.store(false, Ordering::Relaxed);
        true
    }

    pub fn pushes_load_records(&self) -> bool {
        self.pushed_loads.load(Ordering::Relaxed)
    }

    fn kv_stats(&self) -> &KvEventStats {
        self.kv_events.get_or_init(Box::default)
    }

    pub fn init_kv_event_stats(&self, events: bool) {
        self.kv_stats().init(events);
    }

    pub fn clear_kv_event_subscription(&self) {
        if let Some(stats) = self.kv_events.get() {
            stats.clear_subscription();
        }
    }

    pub fn set_kv_events_unavailable(&self, unavailable: bool) {
        self.kv_stats().set_unavailable(unavailable);
    }

    pub fn record_kv_event_batch(&self, disposition: KvBatchDisposition) {
        self.kv_stats().record_batch(disposition);
    }

    pub fn record_kv_event_resync(&self, reason: ResyncReason) {
        self.kv_stats().record_resync(reason);
    }

    pub fn record_kv_event_gap(&self, outcome: KvGapOutcome, missed: u64) {
        self.kv_stats().record_gap(outcome, missed);
    }

    pub fn record_kv_event_missed_batches(&self, missed: u64) {
        self.kv_stats().record_missed_batches(missed);
    }

    pub fn record_kv_event_stream_error(&self, code: tonic::Code) {
        self.kv_stats().record_stream_error(code);
    }

    pub fn kv_event_totals(&self) -> Option<KvEventTotals> {
        self.kv_events.get().map(|stats| stats.totals())
    }

    pub fn note_engine_stall(&self, stalled: bool) {
        self.engine_stalled.store(stalled, Ordering::Relaxed);
    }

    pub fn engine_stalled(&self) -> bool {
        self.engine_stalled.load(Ordering::Relaxed)
    }

    /// Time without a token or completion, counted from the later of the last one and the start of
    /// the current run of in-flight requests.
    pub fn token_progress_age(&self) -> Duration {
        Self::age_of(self.progress_reference_ms())
    }

    /// The stamp [`Self::token_progress_age`] counts from.
    pub fn progress_reference_ms(&self) -> u64 {
        self.activity.load().progress_reference_ms()
    }

    /// Record a prefill start; capture [`Self::engine_activity`] once across engine replacements.
    pub fn note_prefill_started(&self, tokens: u64, timed: bool) {
        self.activity.load().note_prefill_started(tokens, timed);
    }

    /// [`Self::note_prefill_started`] at `now_ms` on the gateway clock.
    pub fn note_prefill_started_at(&self, tokens: u64, timed: bool, now_ms: u64) {
        self.activity
            .load()
            .note_prefill_started_at(tokens, timed, now_ms);
    }

    /// Record a prefill end; prefer one captured [`Self::engine_activity`] across replacements.
    pub fn note_prefill_ended(&self, tokens: u64, timed: bool, cached: Option<u64>) {
        self.activity
            .load()
            .note_prefill_ended(tokens, timed, cached);
    }

    /// [`Self::note_prefill_ended`] at `now_ms` on the gateway clock.
    pub fn note_prefill_ended_at(
        &self,
        tokens: u64,
        timed: bool,
        cached: Option<u64>,
        now_ms: u64,
    ) {
        self.activity
            .load()
            .note_prefill_ended_at(tokens, timed, cached, now_ms);
    }

    pub fn prefill_rate_tps(&self) -> u64 {
        self.activity.load().prefill_rate_tps()
    }

    pub fn prefill_backlog(&self) -> Duration {
        self.activity.load().prefill_backlog()
    }

    pub fn prefill_eta(&self, tokens: u64) -> Duration {
        self.activity.load().prefill_eta(tokens)
    }

    pub fn prefill_answered_ago(&self) -> Option<Duration> {
        self.activity.load().prefill_answered_ago()
    }

    /// [`Self::prefill_answered_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_answered_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.activity.load().prefill_answered_ago_at(now_ms)
    }

    /// Stamp now as the last time a decode worker showed output from KV this prefill worker handed
    /// off, apart from its answers.
    pub fn note_prefill_handoff(&self) {
        self.activity.load().note_prefill_handoff();
    }

    /// [`Self::note_prefill_handoff`] at `now_ms` on the gateway clock.
    pub fn note_prefill_handoff_at(&self, now_ms: u64) {
        self.activity.load().note_prefill_handoff_at(now_ms);
    }

    pub fn prefill_handed_off_ago(&self) -> Option<Duration> {
        self.activity.load().prefill_handed_off_ago()
    }

    /// [`Self::prefill_handed_off_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_handed_off_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.activity.load().prefill_handed_off_ago_at(now_ms)
    }

    pub fn prefill_cold_shape(&self, tokens: u64) -> bool {
        self.activity.load().prefill_cold_shape(tokens)
    }

    pub fn prefill_unanswered_run(&self) -> Option<Duration> {
        self.activity.load().prefill_unanswered_run()
    }

    /// [`Self::prefill_unanswered_run`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_run_at(&self, now_ms: u64) -> Option<Duration> {
        self.activity.load().prefill_unanswered_run_at(now_ms)
    }

    pub fn prefill_unanswered_total(&self) -> Duration {
        self.activity.load().prefill_unanswered_total()
    }

    /// [`Self::prefill_unanswered_total`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_total_at(&self, now_ms: u64) -> Duration {
        self.activity.load().prefill_unanswered_total_at(now_ms)
    }

    pub fn swap_waiting_reqs(&self, waiting: i64) -> i64 {
        self.last_waiting_reqs.swap(waiting, Ordering::Relaxed)
    }

    pub fn swap_load_sample(&self, load: usize) -> usize {
        self.activity
            .load()
            .last_load_sample
            .swap(load, Ordering::Relaxed)
    }

    fn age_of(stamp_ms: u64) -> Duration {
        Duration::from_millis(super::health::liveness::now_ms().saturating_sub(stamp_ms))
    }

    pub fn status(&self) -> WorkerStatus {
        WorkerStatus::from_u8(self.status.load(Ordering::Acquire))
    }

    pub(crate) fn status_epoch(&self) -> u64 {
        self.status_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn bump_status_epoch(&self) {
        self.status_epoch.fetch_add(1, Ordering::AcqRel);
    }

    pub(super) fn cache_trace_epochs_valid(&self) -> bool {
        self.cache_trace_epochs_valid.load(Ordering::Acquire)
    }

    pub fn set_status(&self, status: WorkerStatus) {
        if matches!(status, WorkerStatus::NotReady | WorkerStatus::Failed) {
            self.cache_trace_epochs_valid
                .store(false, Ordering::Release);
        }
        if status == WorkerStatus::Draining && self.status() != WorkerStatus::Draining {
            self.drained_at.store(self.revision(), Ordering::Release);
        }
        self.status.store(status as u8, Ordering::Release);
        self.status_epoch.fetch_add(1, Ordering::AcqRel);
    }

    #[cfg(feature = "workflow")]
    pub(crate) fn drained_at(&self) -> u64 {
        self.drained_at.load(Ordering::Acquire)
    }

    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    pub fn bump_revision(&self) -> u64 {
        self.revision.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// A mesh import's claim publishes at this revision, which restarts at zero with the process,
    /// and peers follow only above their recorded version.
    pub fn raise_revision_to(&self, floor: u64) {
        self.revision.fetch_max(floor, Ordering::AcqRel);
    }

    pub fn consecutive_failures(&self) -> usize {
        self.consecutive_failures.load(Ordering::Acquire)
    }

    pub fn consecutive_failures_increment(&self) -> usize {
        self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn consecutive_failures_reset(&self) {
        self.consecutive_failures.store(0, Ordering::Release);
    }

    pub fn consecutive_successes_increment(&self) -> usize {
        self.consecutive_successes.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn consecutive_successes_reset(&self) {
        self.consecutive_successes.store(0, Ordering::Release);
    }

    pub fn total_pending_probes(&self) -> usize {
        self.total_pending_probes.load(Ordering::Relaxed)
    }

    pub fn total_pending_probes_increment(&self) -> usize {
        self.total_pending_probes.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn total_pending_probes_reset(&self) {
        self.total_pending_probes.store(0, Ordering::Relaxed);
    }

    pub fn load(&self) -> usize {
        self.load_counter.load(Ordering::Acquire)
    }

    /// Synchronizes with `load_counter` RMWs via `SeqCst` (flag published under the lock before
    /// reading the counter; each RMW precedes its read of the flag) so no racing update is missed.
    pub fn enable_load_timeline(&self) {
        if self.load_timeline_enabled.load(Ordering::Acquire) {
            return;
        }
        let mut timeline = self.load_timeline.lock();
        if !self.load_timeline_enabled.load(Ordering::Relaxed) {
            self.load_timeline_enabled.store(true, Ordering::SeqCst);
            if timeline.entries.is_empty() {
                let load = self.load_counter.load(Ordering::SeqCst);
                timeline.record(tokio::time::Instant::now().into_std(), load);
            }
        }
    }

    /// `None` when timeline recording is inactive, `start` predates retained history, or local load
    /// changed during `(start, end]`.
    pub fn load_at_window(&self, start: Instant, end: Instant) -> Option<usize> {
        if !self.load_timeline_enabled.load(Ordering::Acquire) {
            return None;
        }
        self.load_timeline.lock().load_at_window(start, end)
    }

    /// `None` when timeline recording is inactive or `earliest` predates retained history;
    /// otherwise the local load at `at` under one timeline lock acquisition.
    pub(crate) fn load_at_if_retained(&self, earliest: Instant, at: Instant) -> Option<usize> {
        if !self.load_timeline_enabled.load(Ordering::Acquire) {
            return None;
        }
        self.load_timeline.lock().load_at_if_retained(earliest, at)
    }

    #[inline]
    fn maybe_record_load_transition(&self) {
        if self.load_timeline_enabled.load(Ordering::SeqCst) {
            self.record_load_transition();
        }
    }

    #[cold]
    fn record_load_transition(&self) {
        let mut timeline = self.load_timeline.lock();
        let at = tokio::time::Instant::now().into_std();
        let load = self.load_counter.load(Ordering::SeqCst);
        timeline.record(at, load);
    }

    pub fn increment_load(&self) {
        self.increment_load_on(&self.activity.load());
    }

    pub(crate) fn increment_load_on(&self, activity: &EngineActivity) {
        self.load_counter.fetch_add(1, Ordering::SeqCst);
        self.maybe_record_load_transition();
        activity.note_request_started();
        self.notify_load_observers(true);
    }

    pub fn try_increment_load(&self, max: usize) -> bool {
        self.try_increment_load_on(&self.activity.load(), max)
    }

    pub(crate) fn try_increment_load_on(&self, activity: &EngineActivity, max: usize) -> bool {
        match self
            .load_counter
            .try_update(Ordering::SeqCst, Ordering::Acquire, |current| {
                current.checked_add(1).filter(|next| *next <= max)
            }) {
            Ok(_) => {
                self.maybe_record_load_transition();
                activity.note_request_started();
                self.notify_load_observers(true);
                true
            }
            Err(_) => false,
        }
    }

    /// Register an observer called lock-free after every load counter increment or decrement, until
    /// the returned guard drops.
    #[must_use]
    pub fn register_load_observer(
        self: &Arc<Self>,
        observer: Arc<dyn WorkerLoadObserver>,
    ) -> LoadObserverGuard {
        let mut next_id = self.load_observers_write.lock();
        *next_id = next_id.wrapping_add(1);
        let id = *next_id;
        let current = self.load_observers.load();
        let mut next = Vec::with_capacity(current.as_ref().map_or(1, |s| s.len() + 1));
        if let Some(entries) = current.as_deref() {
            next.extend(entries.iter().cloned());
        }
        next.push((id, observer));
        let old = self
            .load_observers
            .swap(Some(Arc::new(next.into_boxed_slice())));
        self.has_load_observers.store(true, Ordering::Release);
        // Drop the old snapshot before unlocking so a racing unregister cannot drop its Arc here.
        drop((current, old));
        unlock_observer_write(next_id);
        LoadObserverGuard {
            runtime: Arc::downgrade(self),
            id,
        }
    }

    fn unregister_load_observer(&self, id: u64) {
        let write = self.load_observers_write.lock();
        let current = self.load_observers.load();
        let Some(entries) = current.as_deref() else {
            self.has_load_observers.store(false, Ordering::Release);
            return;
        };
        let removed = entries
            .iter()
            .find(|(entry_id, _)| *entry_id == id)
            .map(|(_, observer)| Arc::clone(observer));
        let next: Vec<_> = entries
            .iter()
            .filter(|(entry_id, _)| *entry_id != id)
            .cloned()
            .collect();
        let swapped = (!next.is_empty()).then(|| Arc::new(next.into_boxed_slice()));
        if swapped.is_none() {
            self.has_load_observers.store(false, Ordering::Release);
        }
        let old = self.load_observers.swap(swapped);
        // Drop the old snapshot before unlocking so a racing unregister cannot drop its Arc here.
        drop((current, old));
        unlock_observer_write(write);
        drop(removed);
    }

    #[inline]
    fn notify_load_observers(&self, incremented: bool) {
        if !self.has_load_observers.load(Ordering::Acquire) {
            return;
        }
        self.notify_load_observers_slow(incremented);
    }

    #[cold]
    #[inline(never)]
    fn notify_load_observers_slow(&self, incremented: bool) {
        let snapshot = self.load_observers.load();
        let Some(entries) = snapshot.as_deref() else {
            return;
        };
        for (_, observer) in entries {
            if incremented {
                observer.on_load_incremented();
            } else {
                observer.on_load_decremented();
            }
        }
    }

    /// Register an observer called synchronously outside any `WorkerRuntime` or `WorkerRegistry`
    /// mutex after every published readiness transition, until the returned guard drops.
    #[must_use]
    pub fn register_readiness_observer(
        self: &Arc<Self>,
        observer: Arc<dyn WorkerReadinessObserver>,
    ) -> ReadinessObserverGuard {
        let write = self.readiness_observers_write.lock();
        let id = self.next_readiness_observer_id.load(Ordering::Relaxed);
        let current = self.readiness_observers.load();
        let mut next = current.as_deref().map_or_else(Vec::new, |s| s.to_vec());
        next.push(ReadinessObserverEntry(id, Some(observer)));
        let old = self
            .readiness_observers
            .swap(Some(Arc::new(next.into_boxed_slice())));
        self.next_readiness_observer_id
            .store(id.wrapping_add(1), Ordering::Release);
        self.has_readiness_observers.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        // Drop the old snapshot before unlocking so a racing unregister cannot drop its Arc here.
        drop((current, old));
        unlock_observer_write(write);
        ReadinessObserverGuard {
            runtime: Arc::downgrade(self),
            id,
        }
    }

    fn unregister_readiness_observer(&self, id: u64) {
        let write = self.readiness_observers_write.lock();
        let current = self.readiness_observers.load();
        let Some(entries) = current.as_deref() else {
            self.has_readiness_observers.store(false, Ordering::Release);
            return;
        };
        let removed = entries
            .iter()
            .find(|entry| entry.0 == id)
            .and_then(|entry| entry.1.clone());
        let mut next = entries.to_vec();
        next.retain(|entry| entry.0 != id);
        let swapped = (!next.is_empty()).then(|| Arc::new(next.into_boxed_slice()));
        if swapped.is_none() {
            self.has_readiness_observers.store(false, Ordering::Release);
        }
        let old = self.readiness_observers.swap(swapped);
        // Drop the old snapshot before unlocking so a racing unregister cannot drop its Arc here.
        drop((current, old));
        unlock_observer_write(write);
        Self::drop_isolated(removed, std::thread::panicking());
    }

    pub(crate) fn defer_readiness_notifications() -> ReadinessNotifyDefer {
        let _ = DEFERRED_READINESS.try_with(|c| c.borrow_mut().0 += 1);
        ReadinessNotifyDefer {
            _marker: PhantomData,
            avail: defer_available_wakes(),
        }
    }

    fn push_deferred_readiness(
        s: &mut DeferredReadiness,
        rt: &Arc<WorkerRuntime>,
        count: usize,
        cutoff: u64,
    ) {
        let tail =
            s.2.back_mut()
                .or_else(|| s.1.iter_mut().rev().flatten().next());
        if let Some((last, n, last_cutoff)) = tail {
            if Arc::ptr_eq(last, rt) && *last_cutoff == cutoff {
                *n = n.saturating_add(count);
                return;
            }
        }
        if let Some(slot) = s.1.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some((Arc::clone(rt), count, cutoff));
        } else {
            s.2.push_back((Arc::clone(rt), count, cutoff));
        }
    }

    fn pop_deferred_readiness() -> Option<(Arc<WorkerRuntime>, u64)> {
        DEFERRED_READINESS
            .try_with(|c| {
                let s = &mut *c.borrow_mut();
                let (rt, count, cutoff) = s.1[0].as_mut()?;
                if *count > 1 {
                    *count -= 1;
                    return Some((Arc::clone(rt), *cutoff));
                }
                let popped = s.1[0].take().map(|(rt, _, cutoff)| (rt, cutoff));
                s.1[0] = s.1[1].take();
                s.1[1] = s.2.pop_front();
                popped
            })
            .ok()
            .flatten()
    }

    fn drop_isolated<T>(value: T, isolate: bool) {
        if !isolate {
            drop(value);
        } else if let Err(payload) =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(value)))
        {
            Self::release_panic_payload(payload);
        }
    }

    fn dispatch_deferred(rt: Arc<WorkerRuntime>, cutoff: u64, isolate: bool) {
        struct RtDrop(Option<Arc<WorkerRuntime>>);
        impl Drop for RtDrop {
            fn drop(&mut self) {
                if let Some(rt) = self.0.take() {
                    WorkerRuntime::drop_isolated(rt, std::thread::panicking());
                }
            }
        }
        let guard = RtDrop(Some(rt));
        if let Some(rt) = guard.0.as_deref() {
            rt.dispatch_readiness_observers(cutoff, isolate);
        }
    }

    fn drain_deferred_readiness(first: Option<(&Self, u64)>) {
        struct DrainGuard;
        impl Drop for DrainGuard {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    while let Some((rt, cutoff)) = WorkerRuntime::pop_deferred_readiness() {
                        WorkerRuntime::dispatch_deferred(rt, cutoff, true);
                    }
                }
                let _ = DEFERRED_READINESS.try_with(|c| c.borrow_mut().0 -= 1);
            }
        }
        let isolate = std::thread::panicking();
        let _guard = DrainGuard;
        if let Some((rt, cutoff)) = first {
            rt.dispatch_readiness_observers(cutoff, isolate);
        }
        while let Some((rt, cutoff)) = Self::pop_deferred_readiness() {
            Self::dispatch_deferred(rt, cutoff, isolate);
        }
    }

    #[inline]
    #[cfg(test)]
    pub(super) fn notify_or_defer_readiness(self: &Arc<Self>, count: usize) {
        if count == 0 {
            return;
        }
        fence(Ordering::SeqCst);
        if self.has_readiness_observers.load(Ordering::Acquire) {
            let cutoff = self.next_readiness_observer_id.load(Ordering::Acquire);
            self.notify_or_defer_readiness_slow(count, cutoff);
        }
    }

    #[cold]
    #[inline(never)]
    fn notify_or_defer_readiness_slow(self: &Arc<Self>, count: usize, cutoff: u64) {
        match DEFERRED_READINESS.try_with(|c| {
            let s = &mut *c.borrow_mut();
            if s.0 > 0 {
                Self::push_deferred_readiness(s, self, count, cutoff);
                return false;
            }
            s.0 = 1;
            if count > 1 {
                Self::push_deferred_readiness(s, self, count - 1, cutoff);
            }
            true
        }) {
            Ok(false) => {}
            Ok(true) => Self::drain_deferred_readiness(Some((self, cutoff))),
            Err(_) => {
                let isolate = std::thread::panicking();
                (0..count).for_each(|_| self.dispatch_readiness_observers(cutoff, isolate));
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn release_panic_payload(payload: Box<dyn Any + Send>) {
        let mut next = Some(payload);
        for _ in 0..4 {
            let Some(payload) = next.take() else { return };
            next = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))).err();
        }
        std::mem::forget(next);
    }

    #[cold]
    #[inline(never)]
    fn dispatch_readiness_observers(&self, cutoff: u64, isolate_panics: bool) {
        let guard = self.readiness_observers.load();
        let Some(entries) = guard.as_deref() else {
            return;
        };
        let mut first_panic = None;
        for observer in entries
            .iter()
            .filter(|entry| entry.0 < cutoff)
            .filter_map(|entry| entry.1.as_deref())
        {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                observer.on_readiness_changed();
            }));
            if let Err(payload) = res {
                if !isolate_panics && first_panic.is_none() {
                    first_panic = Some(payload);
                } else {
                    Self::release_panic_payload(payload);
                }
            }
        }
        Self::drop_isolated(guard, isolate_panics || first_panic.is_some());
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
    }

    pub fn note_tracked_started(&self) {
        self.activity.load().note_tracked_started();
    }
    /// [`Self::note_tracked_started`] at `now_ms`: the dispatch's instant, read once by the caller
    /// and shared with its prefill booking.
    pub fn note_tracked_started_at(&self, now_ms: u64) {
        self.activity.load().note_tracked_started_at(now_ms);
    }
    pub fn note_tracked_ended(&self) {
        self.activity.load().note_tracked_ended();
    }
    pub fn tracked_load(&self) -> usize {
        self.activity.load().tracked_load()
    }
    /// A stream from this worker produced its first token or completion.
    pub fn note_output_started(&self) {
        self.activity.load().note_output_started();
    }
    /// A stream that had produced output ended.
    pub fn note_output_ended(&self) {
        self.activity.load().note_output_ended();
    }
    /// The age of the last token or completion while a stream that produced output is still open;
    /// `None` when none is open.
    pub fn output_silence(&self) -> Option<Duration> {
        self.activity.load().output_silence()
    }

    /// Returns `false` if the counter was already zero.
    pub fn try_decrement_load(&self) -> bool {
        self.try_decrement_load_on(&self.activity.load())
    }

    pub(crate) fn try_decrement_load_on(&self, activity: &EngineActivity) -> bool {
        match self
            .load_counter
            .try_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                current.checked_sub(1)
            }) {
            Ok(_) => {
                self.maybe_record_load_transition();
                activity.note_request_ended();
                self.notify_load_observers(false);
                true
            }
            Err(_) => false,
        }
    }

    pub fn pd_admitted(&self) -> usize {
        self.pd_admitted.load(Ordering::Relaxed)
    }

    /// The rooms that all places waiting in the PD admission queue need together.
    pub fn pd_waiting_rooms(&self) -> usize {
        self.pd_waiting_rooms.load(Ordering::Relaxed)
    }

    /// Claim `count` rooms, but only while the claimed total stays within `window`.
    pub fn try_admit_pd(&self, count: usize, window: usize) -> bool {
        self.pd_admitted
            .try_update(Ordering::AcqRel, Ordering::Acquire, |admitted| {
                admitted.checked_add(count).filter(|total| *total <= window)
            })
            .is_ok()
    }

    /// Release `count` claimed rooms, saturating at zero, and wake the waits that may claim now.
    pub fn release_pd(&self, count: usize) {
        let _ = self
            .pd_admitted
            .try_update(Ordering::AcqRel, Ordering::Acquire, |admitted| {
                Some(admitted.saturating_sub(count))
            });
        self.wake_claimable();
    }

    /// One wakeup per claimable place; `notify_one` keeps a permit for a wait between tries, so
    /// none is lost.
    fn wake_claimable(&self) {
        let wakes = self.pd_queue.lock().claimable_wakes_and_min().0;
        for wake in wakes {
            wake.notify_one();
        }
    }

    fn enqueue_locked(&self, queue: &mut PdQueue, rooms: usize) -> (u64, Arc<Notify>) {
        let queued = queue.push(rooms);
        self.pd_waiting_rooms.fetch_add(rooms, Ordering::Relaxed);
        queued
    }

    /// Claim `rooms` without queueing when no older waiter needs as few rooms.
    #[must_use]
    pub fn pd_try_claim_immediate(&self, rooms: usize, window: usize) -> bool {
        let queue = self.pd_queue.lock();
        queue.may_claim_newcomer(rooms) && self.try_admit_pd(rooms, window)
    }

    /// Claim `rooms` now as [`Self::pd_try_claim_immediate`] would, else take a place in the queue
    /// in the same hold of its lock.
    pub fn pd_try_admit_or_enqueue(&self, rooms: usize, window: usize) -> PdTry {
        let mut queue = self.pd_queue.lock();
        if queue.may_claim_newcomer(rooms) && self.try_admit_pd(rooms, window) {
            PdTry::Claimed
        } else {
            let (place, wake) = self.enqueue_locked(&mut queue, rooms);
            PdTry::Queued {
                place,
                wake: Some(wake),
            }
        }
    }

    /// The place comes back through `pd_dequeue` on every way out of the wait.
    pub fn pd_enqueue(&self, rooms: usize) -> u64 {
        self.enqueue_locked(&mut self.pd_queue.lock(), rooms).0
    }

    /// Whether `place` may claim: no older place still waiting needs as few rooms as it does, or
    /// fewer (see `PdQueue::may_claim`).
    pub fn pd_may_claim(&self, place: u64) -> bool {
        self.pd_queue.lock().may_claim(place)
    }

    /// Take `place` out of the PD admission queue, whether it claimed, was refused or stopped
    /// waiting early, and wake the places that may claim.
    pub fn pd_dequeue(&self, place: u64) {
        let wakes = {
            let mut queue = self.pd_queue.lock();
            let Some((rooms, wakes)) = queue.remove(place) else {
                return;
            };
            let _ =
                self.pd_waiting_rooms
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |waiting| {
                        Some(waiting.saturating_sub(rooms))
                    });
            wakes
        };
        for wake in wakes {
            wake.notify_one();
        }
    }

    /// The notifier of `place` (see [`Worker::pd_wake`]); `None` once the place is given back.
    pub fn pd_wake(&self, place: u64) -> Option<Arc<Notify>> {
        self.pd_queue
            .lock()
            .waiting
            .iter()
            .find(|waiting| waiting.place == place)
            .map(|waiting| Arc::clone(&waiting.wake))
    }

    pub fn routing_key_load(&self) -> usize {
        self.worker_routing_key_load.value()
    }

    pub fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.worker_routing_key_load.key_inflight(routing_key)
    }

    pub fn increment_routing_key_load(&self, routing_key: &str) {
        self.worker_routing_key_load.increment(routing_key);
    }

    pub fn decrement_routing_key_load(&self, routing_key: &str) {
        self.worker_routing_key_load.decrement(routing_key);
    }

    pub fn processed_requests(&self) -> usize {
        self.processed_counter.load(Ordering::Relaxed)
    }

    pub fn increment_processed(&self) {
        self.processed_counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn is_overloaded(&self) -> bool {
        self.overloaded.load(Ordering::Acquire)
    }

    /// Returns `true` when the flag transitioned.
    pub fn set_overloaded(&self, overloaded: bool) -> bool {
        self.overloaded.swap(overloaded, Ordering::AcqRel) != overloaded
    }

    fn touch_summaries(&self, delta: i8, detach: bool) {
        let mut batch = WakeBatch::default();
        let mut s = self.routing_summaries.lock();
        self.drain_pending(&mut s, &mut batch);
        s.pending_mutations = s.pending_mutations.wrapping_add_signed(i64::from(delta));
        let mut step = |p: Arc<PoolRoutingSummary>| {
            match (delta, detach) {
                (_, true) => {
                    p.seq.fetch_or(INVALIDATED_BIT, Ordering::Release);
                    p.retire_gates_into(&mut batch);
                }
                (1, _) => {
                    p.seq.fetch_add(EPOCH_STEP + 1, Ordering::Relaxed);
                    if p.gates.is_some() {
                        p.begin_gated_writes(1, &mut batch);
                    }
                }
                _ => {
                    if p.gates.is_some() {
                        p.end_gated_writes(1, 0, 0, 0, false, &mut batch);
                    }
                    p.seq.fetch_sub(1, Ordering::Release);
                }
            }
            batch.keep_summary(p);
        };
        for slot in &mut s.inline {
            let dead = slot.as_ref().is_some_and(|(w, _)| {
                if let Some(p) = w.upgrade() {
                    step(p);
                    false
                } else {
                    true
                }
            });
            if dead {
                *slot = None;
            }
        }
        s.overflow.retain(|(w, _)| {
            if let Some(p) = w.upgrade() {
                step(p);
                true
            } else {
                false
            }
        });
        if detach {
            s.inline = [const { None }; 4];
            s.overflow.clear();
        }
        if delta > 0 {
            fence(Ordering::Release);
        }
        self.unlock_and_drain(s, &mut batch);
        self.dispatch_or_defer_wakes(batch);
    }

    /// Every writer of a fact the published code reads (status, overload flag, stall, breaker)
    /// holds this from before its store until its publish returns, or a summary can read settled
    /// while a stored fact is still unpublished.
    pub(crate) fn begin_routing_mutation(self: &Arc<Self>) -> RoutingMutationGuard {
        let avail = defer_available_wakes();
        self.touch_summaries(1, false);
        RoutingMutationGuard {
            runtime: Arc::clone(self),
            _avail: avail,
        }
    }

    pub(crate) fn invalidate_routing_summaries(&self) {
        // Pairs with the fence in `attach_routing_summary_deferred`: `touch_summaries` drains and
        // invalidates a node pushed concurrently, or `from_workers` sees the caller's `superseded`.
        fence(Ordering::SeqCst);
        self.touch_summaries(0, true);
    }
}

pub(crate) struct RoutingMutationGuard {
    runtime: Arc<WorkerRuntime>,
    _avail: AvailableWakeDefer,
}

impl Drop for RoutingMutationGuard {
    fn drop(&mut self) {
        self.runtime.touch_summaries(-1, false);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::thread;

    use tokio::time;

    use super::*;
    use crate::health::liveness::now_ms;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum ProvisionalStallPoint {
        BeforeEpochCheck,
        BeforeCommit,
    }

    type ProvisionalStallHook = Box<dyn FnMut(ProvisionalStallPoint)>;

    std::thread_local! {
        pub(crate) static PROBE_EPOCH_HOOK: RefCell<Option<Box<dyn FnOnce()>>> =
            const { RefCell::new(None) };
        pub(crate) static PROVISIONAL_STALL_HOOK: RefCell<Option<ProvisionalStallHook>> =
            const { RefCell::new(None) };
    }

    pub(super) fn fire_probe_epoch_hook() {
        if let Some(hook) = PROBE_EPOCH_HOOK.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    pub(super) fn fire_provisional_stall_hook(point: ProvisionalStallPoint) {
        let hook = PROVISIONAL_STALL_HOOK.with(|slot| slot.borrow_mut().take());
        if let Some(mut hook) = hook {
            hook(point);
            PROVISIONAL_STALL_HOOK.with(|slot| {
                if slot.borrow().is_none() {
                    *slot.borrow_mut() = Some(hook);
                }
            });
        }
    }

    impl WorkerRuntime {
        pub(crate) fn unreachable_age(&self) -> Option<Duration> {
            let since = *self.unreachable_since_ms.lock();
            (since != u64::MAX).then(|| Self::age_of(since))
        }

        pub(crate) fn set_unreachable_since_for_test(&self, ms: u64) {
            *self.unreachable_since_ms.lock() = ms;
        }

        pub(crate) fn lock_stall_for_test(&self) -> MutexGuard<'_, u64> {
            self.unreachable_since_ms.lock()
        }

        pub(crate) fn set_progress_stamps_for_test(&self, ms: u64) {
            let activity = self.activity.load();
            activity.last_token_ms.store(ms, Ordering::Relaxed);
            activity.busy_since_ms.store(ms, Ordering::Relaxed);
        }

        pub(crate) fn set_last_contact_for_test(&self, ms: u64) {
            self.last_contact_ms.store(ms, Ordering::Relaxed);
        }

        pub(crate) fn failure_queued_for_test(&self) -> bool {
            self.contact_state.load(Ordering::Acquire) & FAILURE_QUEUED_BIT != 0
        }
    }

    #[test]
    fn a_token_within_the_stamped_millisecond_records_nothing_new_and_keeps_the_semantics() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let wake = runtime.contact_wake();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let permit = |bound_ms: u64| {
            rt.block_on(async {
                time::timeout(Duration::from_millis(bound_ms), wake.notified())
                    .await
                    .is_ok()
            })
        };

        let mut aligned = false;
        for _ in 0..1_000 {
            thread::sleep(Duration::from_millis(2));
            let ms = now_ms();
            runtime.note_token_progress();
            assert!(permit(50), "the first token leaves the notifier's permit");
            runtime.note_token_progress();
            if now_ms() == ms {
                aligned = true;
                break;
            }
            let _ = permit(50);
        }
        assert!(aligned, "two tokens never landed in one millisecond");
        assert!(
            !permit(10),
            "a token within the stamped millisecond leaves no new permit"
        );

        runtime.note_transport_failure();
        assert!(runtime.transport_failure_pending());
        runtime.note_token_progress();
        assert!(
            !runtime.transport_failure_pending(),
            "progress clears a transport failure, same millisecond or not"
        );
        assert!(permit(50), "the clearing token wakes the notifier");

        let stamped = runtime.progress_reference_ms();
        thread::sleep(Duration::from_millis(3));
        runtime.note_token_progress();
        assert!(runtime.progress_reference_ms() > stamped);
        assert!(
            permit(50),
            "a token in a new millisecond wakes the notifier"
        );
    }

    #[test]
    fn a_later_answer_stamp_stays_when_an_earlier_one_is_stored_after_it() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(1_000, true, 1_000);
        runtime.note_prefill_started_at(1_000, true, 1_000);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 2_000);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 1_900);
        assert_eq!(
            runtime.prefill_answered_ago_at(3_000),
            Some(Duration::from_millis(1_000))
        );
    }

    #[test]
    fn progress_is_counted_from_the_first_dispatch_not_registration() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let registered = runtime.progress_reference_ms();
        thread::sleep(Duration::from_millis(15));
        runtime.increment_load();
        assert!(
            runtime.progress_reference_ms() > registered,
            "the clock starts at the dispatch, not at registration"
        );
        assert!(runtime.try_decrement_load());
        assert_eq!(
            runtime.progress_reference_ms(),
            registered,
            "idle again: back to the last token"
        );
        assert!(runtime.try_increment_load(4));
        assert!(runtime.progress_reference_ms() > registered);
    }

    #[test]
    fn prefill_backlog_follows_pending_tokens_and_the_observed_rate() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        runtime.note_prefill_started_at(128 * 1_152, true, 1_000);
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(14_745));
        runtime.note_prefill_ended_at(64 * 1_152, true, Some(0), 1_600);
        runtime.note_prefill_ended_at(64 * 1_152, true, Some(0), 2_500);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        assert_eq!(runtime.prefill_rate_tps(), 98_304);
        runtime.note_prefill_started_at(1_000_000, true, 3_000);
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(10_172));
        runtime.note_prefill_ended_at(2_000_000, true, None, 3_500);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
    }

    #[test]
    fn prefill_eta_adds_a_prompt_about_to_be_dispatched_to_the_backlog() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(runtime.prefill_eta(0), Duration::ZERO);
        assert_eq!(runtime.prefill_eta(30_000), Duration::from_secs(3));
        runtime.note_prefill_started_at(20_000, true, 1_000);
        assert_eq!(runtime.prefill_eta(30_000), Duration::from_secs(5));
        assert_eq!(runtime.prefill_eta(0), runtime.prefill_backlog());
        runtime.note_prefill_ended_at(10_000, true, Some(0), 1_600);
        runtime.note_prefill_ended_at(10_000, true, Some(0), 2_500);
        assert_eq!(runtime.prefill_rate_tps(), 13_333);
        assert_eq!(runtime.prefill_eta(40_000), Duration::from_millis(3_000));
    }

    #[test]
    fn a_prompt_longer_than_any_answered_is_a_cold_shape_once_the_worker_has_answered_one() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(8_192, true, 1_000);
        assert!(!runtime.prefill_cold_shape(0));
        assert!(!runtime.prefill_cold_shape(100_000));
        runtime.note_prefill_ended_at(8_192, true, Some(0), 2_000);
        assert!(!runtime.prefill_cold_shape(0), "nothing pending");
        runtime.note_prefill_started_at(4_096, true, 2_000);
        assert!(!runtime.prefill_cold_shape(0));
        assert!(
            !runtime.prefill_cold_shape(8_192),
            "as long as one answered"
        );
        assert!(runtime.prefill_cold_shape(16_384), "about to be dispatched");
        runtime.note_prefill_started_at(16_384, true, 2_100);
        runtime.note_prefill_started_at(16_384, true, 2_200);
        assert!(runtime.prefill_cold_shape(0), "pending");
        runtime.note_prefill_ended_at(4_096, true, Some(0), 2_500);
        assert!(runtime.prefill_cold_shape(0));
        runtime.note_prefill_ended_at(16_384, true, None, 3_000);
        assert!(runtime.prefill_cold_shape(0), "the twin is still pending");
        runtime.note_prefill_ended_at(16_384, true, Some(0), 4_000);
        assert!(!runtime.prefill_cold_shape(0), "nothing pending");
        assert!(!runtime.prefill_cold_shape(16_384), "shown");
        assert!(runtime.prefill_cold_shape(16_385));
        runtime.note_prefill_started_at(32_768, false, 5_000);
        assert!(runtime.prefill_cold_shape(0));
        runtime.note_prefill_ended_at(32_768, false, Some(0), 9_000);
        assert!(!runtime.prefill_cold_shape(32_768));
        runtime.note_prefill_ended_at(1_000_000, true, None, 9_500);
        assert!(!runtime.prefill_cold_shape(0));
    }

    #[test]
    fn the_latest_first_response_is_stamped_on_the_worker() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(
            runtime.prefill_answered_ago_at(5_000),
            None,
            "never answered"
        );
        runtime.note_prefill_started_at(256, true, 1_000);
        runtime.note_prefill_started_at(256, true, 1_000);
        runtime.note_prefill_ended_at(256, true, None, 1_500);
        assert_eq!(
            runtime.prefill_answered_ago_at(5_000),
            None,
            "a dropped stream is no answer"
        );
        runtime.note_prefill_ended_at(256, true, Some(0), 2_000);
        assert_eq!(
            runtime.prefill_answered_ago_at(5_000),
            Some(Duration::from_secs(3))
        );
        runtime.note_prefill_started_at(64, false, 6_000);
        runtime.note_prefill_ended_at(64, false, Some(0), 6_500);
        assert_eq!(
            runtime.prefill_answered_ago_at(7_000),
            Some(Duration::from_millis(500)),
            "a non-streaming generation's one answer counts too"
        );
    }

    #[test]
    fn a_handoff_is_evidence_for_the_silence_rule_and_nothing_else() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(4_096, true, 1_000);
        runtime.note_prefill_handoff_at(3_000);
        let second = Some(Duration::from_secs(1));
        assert_eq!(runtime.prefill_handed_off_ago_at(4_000), second);
        assert_eq!(runtime.prefill_answered_ago_at(4_000), None, "no answer");
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(409));
        assert_eq!(runtime.prefill_rate_tps(), 0, "nothing timed");
        assert_eq!(
            runtime.prefill_unanswered_run_at(4_000),
            Some(Duration::from_secs(3)),
            "the run still awaits its first answer"
        );
        assert!(!runtime.prefill_cold_shape(0), "no shape shown");
        runtime.note_prefill_handoff_at(2_000);
        assert_eq!(runtime.prefill_handed_off_ago_at(4_000), second, "not back");
        runtime.note_prefill_ended_at(4_096, true, Some(0), 5_000);
        assert_eq!(runtime.prefill_answered_ago_at(5_000), Some(Duration::ZERO));
        assert_eq!(runtime.prefill_unanswered_run_at(5_000), None);
        assert_eq!(
            runtime.prefill_handed_off_ago_at(5_000),
            Some(Duration::from_secs(2)),
            "the answer leaves the handoff alone"
        );
    }

    #[test]
    fn a_tracked_run_started_at_a_stamp_starts_the_busy_clock_there() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_tracked_started_at(5_000);
        assert_eq!(
            runtime
                .activity
                .load()
                .busy_since_ms
                .load(Ordering::Relaxed),
            5_000
        );
        runtime.note_tracked_started_at(6_000);
        assert_eq!(
            runtime
                .activity
                .load()
                .busy_since_ms
                .load(Ordering::Relaxed),
            5_000
        );
        runtime.note_tracked_ended();
        runtime.note_tracked_ended();
        runtime.note_tracked_started_at(9_000);
        assert_eq!(
            runtime
                .activity
                .load()
                .busy_since_ms
                .load(Ordering::Relaxed),
            9_000
        );
    }

    #[test]
    fn unanswered_total_is_the_open_run_plus_what_earlier_runs_banked() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(
            runtime.prefill_unanswered_total_at(5_000),
            Duration::ZERO,
            "nothing at all"
        );
        runtime.note_prefill_started_at(1_000, true, 1_000);
        assert_eq!(
            runtime.prefill_unanswered_total_at(4_000),
            Duration::from_secs(3),
            "the open run, from its start"
        );
        runtime.note_prefill_ended_at(1_000, true, None, 4_500);
        assert_eq!(
            runtime.prefill_unanswered_total_at(10_000),
            Duration::from_millis(3_500),
            "banked, not growing"
        );
        runtime.note_prefill_started_at(1_000, true, 10_000);
        assert_eq!(
            runtime.prefill_unanswered_total_at(12_000),
            Duration::from_millis(5_500),
            "banked plus the open run"
        );
        runtime.note_prefill_ended_at(1_000, true, Some(0), 12_500);
        assert_eq!(
            runtime.prefill_unanswered_total_at(20_000),
            Duration::ZERO,
            "answered"
        );
        runtime.note_prefill_started_at(1_000, true, 20_000);
        assert_eq!(
            runtime.prefill_unanswered_total_at(21_000),
            Duration::from_secs(1),
            "the run after the answer, from its start"
        );
    }

    #[test]
    fn encoded_cold_start_tracks_burst_and_banked_time_independently_of_plain_answers() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let activity = runtime.engine_activity();
        assert!(!activity.encoded_cold_start_answered());
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(1_000),
            Some(Duration::ZERO),
            "fresh worker starts cold"
        );
        // Plain text prefill answers leave the behind-encode cold-start clock untouched.
        activity.note_prefill_started_at(42, true, 1_000);
        activity.note_prefill_ended_at(42, true, Some(0), 2_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(5_000),
            Some(Duration::ZERO),
            "plain text answers do not clear behind-encode cold start"
        );
        // Concurrent burst shares one open-run start and banks once the last request drops.
        activity.note_encoded_cold_start_started_at(5_000);
        activity.note_encoded_cold_start_started_at(8_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(10_000),
            Some(Duration::from_secs(5)),
            "burst measures from the first dispatch"
        );
        activity.note_encoded_cold_start_ended_at(false, 12_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(15_000),
            Some(Duration::from_secs(10)),
            "still open while one request remains in flight"
        );
        activity.note_encoded_cold_start_ended_at(false, 15_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(30_000),
            Some(Duration::from_secs(10)),
            "banked after burst ends without answer; idle time adds nothing"
        );
        activity.note_encoded_cold_start_started_at(30_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(34_000),
            Some(Duration::from_secs(14)),
            "banked plus open run"
        );
        activity.note_encoded_cold_start_ended_at(true, 34_000);
        assert!(activity.encoded_cold_start_answered());
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(40_000),
            None,
            "first encoded answer flips worker warm"
        );
        activity.note_encoded_cold_start_ended_at(false, 45_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(50_000),
            None,
            "late drop after answer stays warm"
        );
    }

    #[test]
    fn a_prompt_released_without_an_answer_leaves_no_busy_time_in_the_rate_window() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(95, true, 1_000);
        runtime.note_prefill_ended_at(95, true, None, 121_000);
        assert_eq!(runtime.prefill_rate_tps(), 0, "nothing answered yet");
        runtime.note_prefill_started_at(95, true, 121_000);
        runtime.note_prefill_ended_at(95, true, Some(0), 122_000);
        assert_eq!(
            runtime.prefill_rate_tps(),
            95,
            "95 tokens over the second they took"
        );
        assert_eq!(runtime.prefill_eta(95), Duration::from_secs(1));
    }

    #[test]
    fn an_untimed_answer_does_not_bank_a_cancelled_timed_prompts_wait() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(95, true, 1_000);
        runtime.note_prefill_started_at(95, false, 1_000);
        runtime.note_prefill_ended_at(95, false, Some(0), 120_000);
        runtime.note_prefill_ended_at(95, true, None, 121_000);
        assert_eq!(runtime.prefill_rate_tps(), 0, "no timed answer yet");
        runtime.note_prefill_started_at(95, true, 121_000);
        runtime.note_prefill_ended_at(95, true, Some(0), 122_000);
        assert_eq!(
            runtime.prefill_rate_tps(),
            95,
            "95 tokens over the second they took, not over the untimed answer's wait"
        );
    }

    #[test]
    fn a_release_without_an_answer_keeps_the_interval_open_for_the_prompts_still_in_flight() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(100_000, true, 0);
        runtime.note_prefill_started_at(100, true, 9_900);
        runtime.note_prefill_ended_at(100, true, None, 9_950);
        runtime.note_prefill_ended_at(100_000, true, Some(0), 10_000);
        assert_eq!(
            runtime.prefill_rate_tps(),
            10_000,
            "100k tokens over the ten seconds they took"
        );
        let mut at = 10_000;
        for _ in 0..10 {
            runtime.note_prefill_started_at(1_000, true, at);
            at += 100;
            runtime.note_prefill_ended_at(1_000, true, Some(0), at);
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            10_000,
            "ten short answers at the same speed"
        );
        assert_eq!(runtime.prefill_eta(100_000), Duration::from_secs(10));
    }

    #[test]
    fn an_answer_then_a_cancel_keeps_the_answers_time_in_the_window() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(9_000, true, 0);
        runtime.note_prefill_started_at(100, true, 500);
        runtime.note_prefill_ended_at(9_000, true, Some(0), 900);
        runtime.note_prefill_ended_at(100, true, None, 950);
        runtime.note_prefill_started_at(1_000, true, 950);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 1_050);
        assert_eq!(
            runtime.prefill_rate_tps(),
            10_000,
            "10k tokens over the 900 ms up to the first answer plus the 100 ms of the next"
        );
    }

    #[test]
    fn a_run_of_prompts_awaits_its_first_answer_from_its_start() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(
            runtime.prefill_unanswered_run_at(5_000),
            None,
            "nothing at all"
        );
        runtime.note_prefill_started_at(1_000, true, 1_000);
        runtime.note_prefill_started_at(1_000, true, 1_200);
        assert_eq!(
            runtime.prefill_unanswered_run_at(4_000),
            Some(Duration::from_secs(3))
        );
        runtime.note_prefill_ended_at(1_000, true, None, 4_500);
        assert_eq!(
            runtime.prefill_unanswered_run_at(5_000),
            Some(Duration::from_secs(4))
        );
        runtime.note_prefill_ended_at(1_000, true, Some(0), 6_000);
        assert_eq!(runtime.prefill_unanswered_run_at(7_000), None, "idle");
        runtime.note_prefill_started_at(1_000, true, 66_000);
        assert_eq!(
            runtime.prefill_unanswered_run_at(67_000),
            Some(Duration::from_secs(1)),
            "waiting since the burst after the idle minute"
        );
        assert_eq!(
            runtime.prefill_answered_ago_at(67_000),
            Some(Duration::from_secs(61)),
            "the latest answer itself is still a minute back"
        );
        runtime.note_prefill_started_at(1_000, true, 67_500);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 68_000);
        assert_eq!(runtime.prefill_unanswered_run_at(69_000), None);
        assert_eq!(
            runtime.prefill_answered_ago_at(69_000),
            Some(Duration::from_secs(1))
        );
    }

    #[test]
    fn a_run_that_ends_unanswered_leaves_its_silence_to_the_next() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(1_000, true, 1_000);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 1_100);
        runtime.note_prefill_started_at(1_000, true, 2_000);
        runtime.note_prefill_ended_at(1_000, true, None, 60_000);
        assert_eq!(runtime.prefill_unanswered_run_at(60_500), None, "idle");
        runtime.note_prefill_started_at(1_000, true, 61_000);
        assert_eq!(
            runtime.prefill_unanswered_run_at(62_000),
            Some(Duration::from_secs(59)),
            "58 s held unanswered before, one second since"
        );
        runtime.note_prefill_ended_at(1_000, true, None, 63_000);
        runtime.note_prefill_started_at(1_000, true, 64_000);
        runtime.note_prefill_started_at(1_000, true, 64_000);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 65_000);
        runtime.note_prefill_ended_at(1_000, true, None, 70_000);
        runtime.note_prefill_started_at(1_000, true, 80_000);
        assert_eq!(
            runtime.prefill_unanswered_run_at(81_000),
            Some(Duration::from_secs(6)),
            "five seconds held since the answer at 65 s, one since the new run"
        );
        runtime.note_prefill_ended_at(1_000, true, Some(0), 82_000);
        runtime.note_prefill_started_at(1_000, true, 90_000);
        assert_eq!(
            runtime.prefill_unanswered_run_at(91_000),
            Some(Duration::from_secs(1))
        );
    }

    #[test]
    fn an_idle_gap_between_sparse_prompts_is_not_slow_prefill() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(47, true, 1_000);
        runtime.note_prefill_ended_at(47, true, Some(0), 1_010);
        runtime.note_prefill_started_at(47, true, 61_000);
        runtime.note_prefill_ended_at(47, true, Some(0), 61_010);
        assert_eq!(
            runtime.prefill_rate_tps(),
            0,
            "20 ms of busy time is no window yet: the prior stands"
        );
        runtime.note_prefill_started_at(47, true, 62_000);
        assert_eq!(
            runtime.prefill_backlog(),
            Duration::from_millis(4),
            "one short pending prompt at the cold prior, not 47 s"
        );
        runtime.note_prefill_ended_at(47, true, Some(0), 62_010);
        let mut now = 100_000;
        for _ in 0..97 {
            runtime.note_prefill_started_at(47, true, now);
            runtime.note_prefill_ended_at(47, true, Some(0), now + 10);
            now += 5_000;
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            4_700,
            "4,700 tokens over 1,000 ms of busy time"
        );
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(10_000, true, 1_000);
        runtime.note_prefill_started_at(10_000, true, 1_200);
        runtime.note_prefill_ended_at(10_000, true, Some(0), 1_900);
        runtime.note_prefill_ended_at(10_000, true, Some(0), 2_400);
        assert_eq!(runtime.prefill_rate_tps(), 20_000 * 1000 / 1_400);
    }

    #[test]
    fn a_worker_that_is_never_idle_keeps_updating_its_prefill_rate() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let mut now = 1_000;
        let mut samples = 0;
        let mut last_rate = 0;
        for i in 0..60u64 {
            runtime.note_prefill_started_at(500, true, now);
            if i >= 2 {
                runtime.note_prefill_ended_at(500, true, Some(0), now - 100);
            }
            if runtime.prefill_rate_tps() != last_rate {
                samples += 1;
                last_rate = runtime.prefill_rate_tps();
            }
            now += 200;
        }
        assert!(samples >= 8, "the rate kept updating: {samples} samples");
        let rate = runtime.prefill_rate_tps();
        assert!(
            (2_000..=3_000).contains(&rate),
            "about 2,500 tokens/s, got {rate}"
        );
        assert!(runtime.prefill_backlog() < Duration::from_secs(1));
    }

    #[test]
    fn first_tokens_that_come_back_together_never_raise_the_rate_past_the_busy_time_average() {
        const RATE: u64 = 20_000;
        let answer = |runtime: &WorkerRuntime, tokens: u64, at: u64| {
            runtime.note_prefill_ended_at(tokens, true, Some(0), at);
            let rate = runtime.prefill_rate_tps();
            assert!(rate <= RATE, "{rate} tokens/s at {at} ms, over {RATE}");
        };
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(90_000, true, 1_000);
        runtime.note_prefill_started_at(90_000, true, 1_000);
        for second in 0..30 {
            let at = 1_000 + second * 1_000;
            if at == 11_000 {
                answer(&runtime, 90_000, at);
                answer(&runtime, 90_000, at);
            }
            runtime.note_prefill_started_at(2_000, true, at);
            answer(&runtime, 2_000, at + 100);
        }
        assert_eq!(runtime.prefill_rate_tps(), RATE);
        assert_eq!(
            runtime.prefill_eta(90_000),
            Duration::from_millis(4_500),
            "the prefill a 90k prompt takes"
        );
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        for _ in 0..8 {
            runtime.note_prefill_started_at(20_000, true, 1_000);
        }
        for _ in 0..8 {
            answer(&runtime, 20_000, 9_000);
        }
        for second in 0..20 {
            let at = 9_000 + second * 1_000;
            runtime.note_prefill_started_at(2_000, true, at);
            answer(&runtime, 2_000, at + 100);
        }
        assert_eq!(runtime.prefill_rate_tps(), RATE);
    }

    fn warmed_at_20k_tokens_per_sec() -> (WorkerRuntime, u64) {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let mut at = 1_000;
        for _ in 0..400 {
            runtime.note_prefill_started_at(2_000, true, at);
            runtime.note_prefill_ended_at(2_000, true, Some(0), at + 100);
            at += 1_000;
        }
        assert_eq!(runtime.prefill_rate_tps(), 20_000);
        (runtime, at)
    }

    #[test]
    fn a_pair_answered_together_after_a_warm_spell_lifts_the_rate_less_than_five_percent() {
        const RATE: u64 = 20_000;
        let (runtime, start) = warmed_at_20k_tokens_per_sec();
        runtime.note_prefill_started_at(90_000, true, start);
        runtime.note_prefill_started_at(90_000, true, start);
        for second in 0..30 {
            let at = start + second * 1_000;
            if second == 10 {
                runtime.note_prefill_ended_at(90_000, true, Some(0), at);
                runtime.note_prefill_ended_at(90_000, true, Some(0), at);
            }
            runtime.note_prefill_started_at(2_000, true, at);
            runtime.note_prefill_ended_at(2_000, true, Some(0), at + 100);
            let rate = runtime.prefill_rate_tps();
            assert!(
                rate <= RATE * 105 / 100,
                "{rate} tokens/s {second} s into the pair: over 5% above {RATE}"
            );
        }
    }

    #[test]
    fn an_engine_that_slows_down_pulls_the_rate_down_at_its_next_sample() {
        let (runtime, mut at) = warmed_at_20k_tokens_per_sec();
        for rate in [15_000, 12_500, 11_250] {
            for _ in 0..5 {
                runtime.note_prefill_started_at(2_000, true, at);
                runtime.note_prefill_ended_at(2_000, true, Some(0), at + 200);
                at += 1_000;
            }
            assert_eq!(
                runtime.prefill_rate_tps(),
                rate,
                "halfway to the 10k sample at each window"
            );
        }
    }

    #[test]
    fn a_request_ending_as_another_starts_never_loses_the_busy_interval() {
        for order in ["end-then-start", "start-then-end"] {
            let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
            runtime.note_prefill_started_at(100, true, 1_000);
            match order {
                "end-then-start" => {
                    runtime.note_prefill_ended_at(100, true, Some(0), 1_500);
                    runtime.note_prefill_started_at(50, true, 1_500);
                }
                _ => {
                    runtime.note_prefill_started_at(50, true, 1_500);
                    runtime.note_prefill_ended_at(100, true, Some(0), 1_500);
                }
            }
            runtime.note_prefill_ended_at(50, true, Some(0), 2_100);
            assert_eq!(
                runtime.prefill_rate_tps(),
                150 * 1000 / 1_100,
                "{order}: the window closed and the rate is measured"
            );
            assert_eq!(runtime.prefill_backlog(), Duration::ZERO, "{order}");
        }
    }

    #[test]
    fn a_non_streaming_generation_in_flight_times_no_prefill() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(4_000, false, 1_000);
        assert_eq!(
            runtime.prefill_backlog(),
            Duration::from_millis(400),
            "its prompt is in the backlog at the cold prior"
        );
        let mut now = 6_000;
        for _ in 0..5 {
            runtime.note_prefill_started_at(47, true, now);
            runtime.note_prefill_ended_at(47, true, Some(0), now + 10);
            now += 5_000;
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            0,
            "50 ms of busy time is no window: the gaps stayed idle"
        );
        runtime.note_prefill_ended_at(4_000, false, Some(0), 31_000);
        assert_eq!(
            runtime.prefill_rate_tps(),
            0,
            "its one answer times no prefill"
        );
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        runtime.note_prefill_started_at(47, true, 31_500);
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(4));
    }

    #[test]
    fn a_prefix_cache_hit_teaches_the_tokens_the_engine_computed() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let mut now = 1_000;
        for _ in 0..100 {
            runtime.note_prefill_started_at(2_000, true, now);
            runtime.note_prefill_ended_at(2_000, true, Some(1_900), now + 10);
            now += 500;
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            10_000,
            "a hundred turns of 100 computed tokens over a second of busy time"
        );
        runtime.note_prefill_started_at(4 * 16_000, true, now);
        assert_eq!(
            runtime.prefill_backlog(),
            Duration::from_millis(6_400),
            "the cold burst's prefill time at the rate learned, not 320 ms"
        );
        runtime.note_prefill_ended_at(4 * 16_000, true, Some(0), now + 6_400);
        assert_eq!(runtime.prefill_rate_tps(), 10_000);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        for i in 0..100u64 {
            let now = 1_000 + i * 500;
            runtime.note_prefill_started_at(2_000, true, now);
            runtime.note_prefill_ended_at(2_000, true, Some(2_000), now + 10);
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            0,
            "nothing computed, nothing learned"
        );
        runtime.note_prefill_started_at(4 * 16_000, true, 60_000);
        assert_eq!(
            runtime.prefill_backlog(),
            Duration::from_millis(6_400),
            "the cold prior, 10k tokens/s"
        );
    }

    #[test]
    fn warm_up_growth_is_measured_since_admission_and_survives_a_clear() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(runtime.warmup_growth(2000), 0);
        assert_eq!(runtime.warmup_growth(2100), 100);
        assert_eq!(runtime.warmup_growth(50), 50);
        assert_eq!(runtime.warmup_growth(700), 700);
        thread::sleep(Duration::from_millis(2));
        runtime.note_admitted();
        assert_eq!(runtime.warmup_growth(900), 0);
        assert_eq!(runtime.warmup_growth(1300), 400);
    }

    #[test]
    fn load_timeline_reconciles_windows_and_evicts_past_cap() {
        let t0 = Instant::now();
        let ms = |n| t0 + Duration::from_millis(n);
        let mut tl = LoadTimeline::default();
        tl.record(ms(10), 0);
        tl.record(ms(20), 10);
        tl.record(ms(20), 10); // same-instant coalesce
        tl.record(ms(30), 0);
        tl.record(ms(50), 8);

        for (start, end, want, msg) in [
            (ms(5), ms(5), None, "before anchor yields None"),
            (ms(15), ms(15), Some(0), "prior to first arrival was 0"),
            (ms(25), ms(25), Some(10), "post-sample completions keep 10"),
            (ms(15), ms(25), None, "window spanning change yields None"),
            (ms(35), ms(45), Some(0), "unchanged window keeps baseline"),
            (ms(40), ms(40), Some(0), "post-sample arrivals keep 0"),
        ] {
            assert_eq!(tl.load_at_window(start, end), want, "{msg}");
        }
        assert_eq!(tl.load_at_if_retained(ms(5), ms(25)), None);
        assert_eq!(tl.load_at_if_retained(ms(15), ms(25)), Some(10));
        assert_eq!(tl.load_at_if_retained(ms(25), ms(40)), Some(0));

        for i in 0..LOAD_TIMELINE_CAP as u64 {
            tl.record(ms(60 + i), (i % 2) as usize);
        }
        assert_eq!(tl.load_at_window(ms(25), ms(25)), None, "evicted instant");
        assert_eq!(
            tl.load_at_if_retained(ms(25), ms(60 + LOAD_TIMELINE_CAP as u64 - 1)),
            None
        );

        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let before = Instant::now();
        assert_eq!(runtime.load_at_window(before, before), None, "disabled");
        assert_eq!(runtime.load_at_if_retained(before, before), None);
        runtime.enable_load_timeline();
        let anchor = Instant::now();
        assert_eq!(runtime.load_at_window(anchor, anchor), Some(0));
        assert!(runtime.try_increment_load(10));
        runtime.increment_load();
        let at_two = Instant::now();
        assert_eq!(runtime.load_at_window(at_two, at_two), Some(2));
        assert!(runtime.try_decrement_load());
        let at_one = Instant::now();
        assert_eq!(runtime.load_at_window(at_one, at_one), Some(1));
        assert_eq!(runtime.load_at_if_retained(anchor, at_one), Some(1));
        assert_eq!(runtime.load_at_if_retained(before, at_one), None);
    }

    #[test]
    fn load_observer_receives_load_changes_and_cleans_up_on_drop() {
        #[derive(Debug, Default)]
        struct Spy {
            inc: AtomicUsize,
            dec: AtomicUsize,
        }

        impl WorkerLoadObserver for Spy {
            fn on_load_incremented(&self) {
                self.inc.fetch_add(1, Ordering::SeqCst);
            }
            fn on_load_decremented(&self) {
                self.dec.fetch_add(1, Ordering::SeqCst);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
        assert!(!runtime.has_load_observers.load(Ordering::Acquire));

        let spy = Arc::new(Spy::default());
        let reg = runtime.register_load_observer(Arc::clone(&spy) as Arc<dyn WorkerLoadObserver>);
        assert!(runtime.has_load_observers.load(Ordering::Acquire));

        runtime.increment_load();
        assert!(runtime.try_increment_load(2));
        assert!(!runtime.try_increment_load(2));
        assert_eq!(spy.inc.load(Ordering::SeqCst), 2);
        assert_eq!(spy.dec.load(Ordering::SeqCst), 0);

        assert!(runtime.try_decrement_load());
        assert!(runtime.try_decrement_load());
        assert!(!runtime.try_decrement_load());
        assert_eq!(spy.dec.load(Ordering::SeqCst), 2);

        drop(reg);
        assert!(!runtime.has_load_observers.load(Ordering::Acquire));
        runtime.increment_load();
        assert!(runtime.try_decrement_load());
        assert_eq!(spy.inc.load(Ordering::SeqCst), 2);
        assert_eq!(spy.dec.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn readiness_observer_notifies_on_published_state_transitions_and_cleans_up_on_drop() {
        #[derive(Debug)]
        struct Spy {
            runtime: Arc<WorkerRuntime>,
            calls: AtomicUsize,
            seen: Mutex<Vec<PublishedRouting>>,
        }

        impl WorkerReadinessObserver for Spy {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.seen.lock().push(self.runtime.published_routing());
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
        assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));

        let spy = Arc::new(Spy {
            runtime: Arc::clone(&runtime),
            calls: AtomicUsize::new(0),
            seen: Mutex::new(Vec::new()),
        });
        let reg = runtime
            .register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);
        assert!(runtime.has_readiness_observers.load(Ordering::Acquire));

        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            0
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(OVERLOADED_CODE)),
            AVAILABLE_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            OVERLOADED_CODE
        );
        assert_eq!(spy.calls.load(Ordering::SeqCst), 0);

        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(DRAINING_CODE)),
            AVAILABLE_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(PENDING_CODE)),
            DRAINING_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            PENDING_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(CIRCUIT_OPEN_CODE)),
            AVAILABLE_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            CIRCUIT_OPEN_CODE
        );
        runtime.with_publish_lock(|| runtime.mark_published_stale());
        runtime.with_publish_lock(|| runtime.mark_published_stale());
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            AVAILABLE_CODE | STALE_BIT
        );

        assert_eq!(spy.calls.load(Ordering::SeqCst), 6);
        assert_eq!(
            *spy.seen.lock(),
            vec![
                PublishedRouting::Unavailable,
                PublishedRouting::Available,
                PublishedRouting::Other,
                PublishedRouting::Available,
                PublishedRouting::Other,
                PublishedRouting::Available,
            ]
        );

        drop(reg);
        assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(DRAINING_CODE));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
        assert_eq!(spy.calls.load(Ordering::SeqCst), 6);

        #[derive(Debug)]
        struct NoopObserver;
        impl WorkerReadinessObserver for NoopObserver {
            fn on_readiness_changed(&self) {}
        }

        drop(spy);
        let weak_runtime = Arc::downgrade(&runtime);
        let guard_after_drop =
            runtime.register_readiness_observer(
                Arc::new(NoopObserver) as Arc<dyn WorkerReadinessObserver>
            );
        drop(runtime);
        assert!(weak_runtime.upgrade().is_none());
        drop(guard_after_drop);
    }

    #[test]
    fn readiness_observer_allows_reentrant_unregister_and_panic_safe_drop() {
        use std::sync::mpsc;

        #[derive(Debug)]
        struct SelfUnregister {
            runtime: Arc<WorkerRuntime>,
            guard: Mutex<Option<ReadinessObserverGuard>>,
            calls: AtomicUsize,
        }

        impl WorkerReadinessObserver for SelfUnregister {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let _publish_lock = self.runtime.publish_lock();
                let _summary_lock = self.runtime.lock_routing_summaries_for_test();
                assert_eq!(
                    self.runtime.published_routing(),
                    PublishedRouting::Unavailable
                );
                drop((_summary_lock, _publish_lock));
                drop(self.guard.lock().take());
            }
        }

        let (tx, rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
            let obs = Arc::new(SelfUnregister {
                runtime: Arc::clone(&runtime),
                guard: Mutex::new(None),
                calls: AtomicUsize::new(0),
            });
            let guard = runtime
                .register_readiness_observer(Arc::clone(&obs) as Arc<dyn WorkerReadinessObserver>);
            *obs.guard.lock() = Some(guard);

            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(DRAINING_CODE));
            assert_eq!(obs.calls.load(Ordering::SeqCst), 1);
            assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));

            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
            assert_eq!(obs.calls.load(Ordering::SeqCst), 1);

            #[derive(Debug)]
            struct ChainedDrop {
                other: Mutex<Option<ReadinessObserverGuard>>,
            }
            impl WorkerReadinessObserver for ChainedDrop {
                fn on_readiness_changed(&self) {}
            }
            impl Drop for ChainedDrop {
                fn drop(&mut self) {
                    drop(self.other.lock().take());
                }
            }

            let second = Arc::new(ChainedDrop {
                other: Mutex::new(None),
            });
            let guard_second = runtime.register_readiness_observer(
                Arc::clone(&second) as Arc<dyn WorkerReadinessObserver>
            );
            let first = Arc::new(ChainedDrop {
                other: Mutex::new(Some(guard_second)),
            });
            let guard_first =
                runtime.register_readiness_observer(first as Arc<dyn WorkerReadinessObserver>);
            drop(second);
            drop(guard_first);
            assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));

            #[derive(Debug)]
            struct Panicking;
            impl WorkerReadinessObserver for Panicking {
                fn on_readiness_changed(&self) {
                    panic!("observer boom");
                }
            }

            let rt_clone = Arc::clone(&runtime);
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _guard = rt_clone.register_readiness_observer(
                    Arc::new(Panicking) as Arc<dyn WorkerReadinessObserver>
                );
                let _ = rt_clone.with_publish_lock(|| rt_clone.swap_published_state(DRAINING_CODE));
            }));
            assert!(unwound.is_err());
            assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));
            assert_eq!(runtime.published_routing(), PublishedRouting::Unavailable);
            assert_eq!(
                runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
                DRAINING_CODE
            );
            let _ = tx.send(());
        });
        assert!(
            !matches!(
                rx.recv_timeout(Duration::from_secs(5)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "reentrant readiness observer deadlocked"
        );
        handle.join().expect("worker thread panicked");
    }

    #[test]
    fn readiness_observer_supports_multiple_concurrent_observers() {
        use std::sync::Barrier;

        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);

        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

        let a = Arc::new(Counter::default());
        let b = Arc::new(Counter::default());
        let c = Arc::new(Counter::default());
        let ga =
            runtime.register_readiness_observer(Arc::clone(&a) as Arc<dyn WorkerReadinessObserver>);
        let gb =
            runtime.register_readiness_observer(Arc::clone(&b) as Arc<dyn WorkerReadinessObserver>);
        let gc =
            runtime.register_readiness_observer(Arc::clone(&c) as Arc<dyn WorkerReadinessObserver>);

        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(DRAINING_CODE));
        assert_eq!(a.0.load(Ordering::Relaxed), 1);
        assert_eq!(b.0.load(Ordering::Relaxed), 1);
        assert_eq!(c.0.load(Ordering::Relaxed), 1);

        drop(gb);
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
        assert_eq!(a.0.load(Ordering::Relaxed), 2);
        assert_eq!(b.0.load(Ordering::Relaxed), 1);
        assert_eq!(c.0.load(Ordering::Relaxed), 2);
        drop((ga, gc));
        assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));

        let standing = Arc::new(Counter::default());
        let standing_guard = runtime
            .register_readiness_observer(Arc::clone(&standing) as Arc<dyn WorkerReadinessObserver>);
        let sync = Arc::new(Barrier::new(5));
        let stop = Arc::new(AtomicBool::new(false));
        let registrar_cycles = Arc::new(AtomicUsize::new(0));
        thread::scope(|scope| {
            let rt_w = Arc::clone(&runtime);
            let sync_w = Arc::clone(&sync);
            let stop_w = Arc::clone(&stop);
            scope.spawn(move || {
                sync_w.wait();
                let _ = rt_w.with_publish_lock(|| rt_w.swap_published_state(DRAINING_CODE));
                sync_w.wait();
                for i in 1..400u32 {
                    let code = match i % 3 {
                        0 => DRAINING_CODE,
                        1 => AVAILABLE_CODE,
                        _ => OVERLOADED_CODE,
                    };
                    let _ = rt_w.with_publish_lock(|| rt_w.swap_published_state(code));
                }
                stop_w.store(true, Ordering::Release);
            });
            for _ in 0..4 {
                let rt_r = Arc::clone(&runtime);
                let sync_r = Arc::clone(&sync);
                let stop_r = Arc::clone(&stop);
                let cycles_r = Arc::clone(&registrar_cycles);
                scope.spawn(move || {
                    let obs = Arc::new(Counter::default());
                    let first = rt_r.register_readiness_observer(
                        Arc::clone(&obs) as Arc<dyn WorkerReadinessObserver>
                    );
                    sync_r.wait();
                    sync_r.wait();
                    assert!(obs.0.load(Ordering::SeqCst) >= 1);
                    drop(first);
                    cycles_r.fetch_add(1, Ordering::Relaxed);
                    while !stop_r.load(Ordering::Acquire) {
                        let g = rt_r.register_readiness_observer(
                            Arc::clone(&obs) as Arc<dyn WorkerReadinessObserver>
                        );
                        cycles_r.fetch_add(1, Ordering::Relaxed);
                        thread::yield_now();
                        drop(g);
                    }
                });
            }
        });
        assert!(registrar_cycles.load(Ordering::Acquire) >= 4);
        assert_eq!(standing.0.load(Ordering::SeqCst), 267);
        drop(standing_guard);
        assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));
    }

    #[test]
    fn readiness_observer_concurrent_publish_scopes_do_not_steal_pending_notifications() {
        use std::sync::Barrier;

        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);

        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
        let counter = Arc::new(Counter::default());
        let _guard = runtime
            .register_readiness_observer(Arc::clone(&counter) as Arc<dyn WorkerReadinessObserver>);

        let a_unlocked = Arc::new(Barrier::new(2));
        let b_done = Arc::new(Barrier::new(2));
        let ((a_prev, a_still_pending), (b_prev, b_count)) = thread::scope(|scope| {
            let rt_a = Arc::clone(&runtime);
            let a_u = Arc::clone(&a_unlocked);
            let b_d = Arc::clone(&b_done);
            let ha = scope.spawn(move || {
                let PublishGuard {
                    _guard,
                    _flush,
                    _defer,
                } = rt_a.publish_lock();
                let prev = rt_a.swap_published_state(DRAINING_CODE);
                drop(_guard);
                let still_pending = PENDING_READINESS.with(|c| {
                    c.borrow()
                        .0
                        .iter()
                        .any(|&(id, count, _)| id == rt_a.readiness_scope_id && count == 1)
                });
                a_u.wait();
                b_d.wait();
                drop(_flush);
                drop(_defer);
                (prev, still_pending)
            });
            let rt_b = Arc::clone(&runtime);
            let ctr_b = Arc::clone(&counter);
            let hb = scope.spawn(move || {
                a_unlocked.wait();
                let prev = rt_b.with_publish_lock(|| rt_b.swap_published_state(AVAILABLE_CODE));
                let count = ctr_b.0.load(Ordering::SeqCst);
                b_done.wait();
                (prev, count)
            });
            (ha.join().expect("thread A"), hb.join().expect("thread B"))
        });
        assert!(a_still_pending);
        assert_eq!(a_prev, AVAILABLE_CODE);
        assert_eq!(b_prev, DRAINING_CODE);
        assert_eq!(b_count, 1);
        assert_eq!(counter.0.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn readiness_observer_isolates_panicking_drop_payload_during_unwind() {
        #[derive(Debug)]
        struct Bomb {
            drops: Arc<AtomicUsize>,
            recursive: bool,
        }
        impl Drop for Bomb {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                if self.recursive {
                    std::panic::panic_any(Self {
                        drops: Arc::clone(&self.drops),
                        recursive: true,
                    });
                }
                panic!("payload drop panic");
            }
        }
        #[derive(Debug)]
        struct BombObserver {
            drops: Arc<AtomicUsize>,
            recursive: bool,
        }
        impl WorkerReadinessObserver for BombObserver {
            fn on_readiness_changed(&self) {
                std::panic::panic_any(Bomb {
                    drops: Arc::clone(&self.drops),
                    recursive: self.recursive,
                });
            }
        }
        #[derive(Debug)]
        struct FirstPanic;
        impl WorkerReadinessObserver for FirstPanic {
            fn on_readiness_changed(&self) {
                panic!("first callback panic");
            }
        }
        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://bomb:8000", WorkerStatus::Ready));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

        let single_drops = Arc::new(AtomicUsize::new(0));
        let recursive_drops = Arc::new(AtomicUsize::new(0));
        let after = Arc::new(Counter::default());
        let g1 = runtime.register_readiness_observer(Arc::new(BombObserver {
            drops: Arc::clone(&single_drops),
            recursive: false,
        }));
        let g2 = runtime.register_readiness_observer(Arc::new(BombObserver {
            drops: Arc::clone(&recursive_drops),
            recursive: true,
        }));
        let g3 = runtime
            .register_readiness_observer(Arc::clone(&after) as Arc<dyn WorkerReadinessObserver>);

        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.with_publish_lock(|| {
                let _ = runtime.swap_published_state(DRAINING_CODE);
                panic!("outer unwind");
            });
        }))
        .expect_err("outer unwind must propagate");
        assert_eq!(err.downcast_ref::<&str>().copied(), Some("outer unwind"));
        assert_eq!(single_drops.load(Ordering::SeqCst), 1);
        assert_eq!(recursive_drops.load(Ordering::SeqCst), 4);
        assert_eq!(after.0.load(Ordering::SeqCst), 1);
        drop((g1, g2, g3));

        let _first = runtime.register_readiness_observer(Arc::new(FirstPanic));
        let _second = runtime.register_readiness_observer(Arc::new(BombObserver {
            drops: Arc::clone(&single_drops),
            recursive: false,
        }));
        let _after2 = runtime
            .register_readiness_observer(Arc::clone(&after) as Arc<dyn WorkerReadinessObserver>);
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
        }))
        .expect_err("first callback panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("first callback panic")
        );
        assert_eq!(single_drops.load(Ordering::SeqCst), 2);
        assert_eq!(after.0.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn readiness_observer_exercises_deferred_and_pending_overflow_queues() {
        #[derive(Debug)]
        struct LogObserver {
            idx: usize,
            log: Arc<Mutex<Vec<usize>>>,
        }
        impl WorkerReadinessObserver for LogObserver {
            fn on_readiness_changed(&self) {
                self.log.lock().push(self.idx);
            }
        }

        thread::spawn(|| {
            let log = Arc::new(Mutex::new(Vec::new()));
            let mut rts = Vec::with_capacity(6);
            let mut guards = Vec::with_capacity(6);
            for idx in 0..6 {
                let rt = Arc::new(WorkerRuntime::new(
                    &format!("http://ovf-{idx}:8000"),
                    WorkerStatus::Ready,
                ));
                let _ = rt.with_publish_lock(|| rt.swap_published_state(AVAILABLE_CODE));
                let guard = rt.register_readiness_observer(Arc::new(LogObserver {
                    idx,
                    log: Arc::clone(&log),
                }));
                rts.push(rt);
                guards.push(guard);
            }

            let defer = WorkerRuntime::defer_readiness_notifications();
            for idx in [0, 1, 2, 2, 0] {
                rts[idx].notify_or_defer_readiness(1);
            }
            assert!(log.lock().is_empty());
            assert_eq!(DEFERRED_READINESS.with(|c| c.borrow().2.len()), 2);
            drop(defer);
            assert_eq!(std::mem::take(&mut *log.lock()), vec![0, 1, 2, 2, 0]);
            assert!(DEFERRED_READINESS.with(|c| c.borrow().2.is_empty()));

            let mut locks: Vec<_> = rts.iter().map(|rt| Some(rt.publish_lock())).collect();
            for rt in &rts {
                assert_eq!(rt.swap_published_state(DRAINING_CODE), AVAILABLE_CODE);
            }
            assert_eq!(rts[4].swap_published_state(AVAILABLE_CODE), DRAINING_CODE);
            assert!(log.lock().is_empty());
            assert_eq!(PENDING_READINESS.with(|c| c.borrow().1.len()), 2);

            for idx in [4, 5, 0, 1, 2, 3] {
                drop(locks[idx].take());
            }
            assert_eq!(std::mem::take(&mut *log.lock()), vec![4, 4, 5, 0, 1, 2, 3]);
            assert!(PENDING_READINESS.with(|c| c.borrow().1.is_empty()));
            drop(guards);
        })
        .join()
        .expect("overflow test thread panicked");
    }

    #[test]
    fn readiness_observer_pending_cutoff_skips_observer_registered_between_swaps() {
        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new(
            "http://pending-cut:8000",
            WorkerStatus::Ready,
        ));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

        let standing = Arc::new(Counter::default());
        let _g_standing = runtime
            .register_readiness_observer(Arc::clone(&standing) as Arc<dyn WorkerReadinessObserver>);

        let mid = Arc::new(Counter::default());
        let trailing = Arc::new(Counter::default());
        let (g_mid, g_trailing) = runtime.with_publish_lock(|| {
            assert_eq!(runtime.swap_published_state(DRAINING_CODE), AVAILABLE_CODE);
            let g_mid = runtime
                .register_readiness_observer(Arc::clone(&mid) as Arc<dyn WorkerReadinessObserver>);
            assert_eq!(runtime.swap_published_state(AVAILABLE_CODE), DRAINING_CODE);
            let g_trailing = runtime.register_readiness_observer(
                Arc::clone(&trailing) as Arc<dyn WorkerReadinessObserver>
            );
            (g_mid, g_trailing)
        });
        assert_eq!(standing.0.load(Ordering::SeqCst), 2);
        assert_eq!(mid.0.load(Ordering::SeqCst), 1);
        assert_eq!(trailing.0.load(Ordering::SeqCst), 0);
        drop((g_mid, g_trailing));

        let manual = Arc::new(Counter::default());
        let lock = runtime.publish_lock();
        assert_eq!(runtime.swap_published_state(DRAINING_CODE), AVAILABLE_CODE);
        let g_manual = runtime
            .register_readiness_observer(Arc::clone(&manual) as Arc<dyn WorkerReadinessObserver>);
        assert_eq!(runtime.swap_published_state(AVAILABLE_CODE), DRAINING_CODE);
        assert_eq!(manual.0.load(Ordering::SeqCst), 0);
        drop(lock);
        assert_eq!(standing.0.load(Ordering::SeqCst), 4);
        assert_eq!(manual.0.load(Ordering::SeqCst), 1);
        drop(g_manual);
    }

    #[test]
    fn readiness_observer_isolates_panicking_observer_drop_when_draining_last_runtime_during_unwind(
    ) {
        #[derive(Debug)]
        struct RecursivePayload(Arc<AtomicUsize>);
        impl Drop for RecursivePayload {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
                std::panic::panic_any(Self(Arc::clone(&self.0)));
            }
        }
        #[derive(Debug)]
        struct PanickingDropObserver {
            calls: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
            payload_drops: Option<Arc<AtomicUsize>>,
            panic_in_callback: bool,
        }
        impl WorkerReadinessObserver for PanickingDropObserver {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                assert!(!self.panic_in_callback, "solo callback panic");
            }
        }
        impl Drop for PanickingDropObserver {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                if let Some(payload_drops) = &self.payload_drops {
                    std::panic::panic_any(RecursivePayload(Arc::clone(payload_drops)));
                }
                panic!("observer drop panic");
            }
        }
        #[derive(Debug)]
        struct FirstCallbackPanic;
        impl WorkerReadinessObserver for FirstCallbackPanic {
            fn on_readiness_changed(&self) {
                panic!("first deferred panic");
            }
        }

        let outer = Arc::new(WorkerRuntime::new("http://outer:8000", WorkerStatus::Ready));
        let _ = outer.with_publish_lock(|| outer.swap_published_state(AVAILABLE_CODE));

        let calls = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let payload_drops = Arc::new(AtomicUsize::new(0));
        let mut weak_inner = Weak::new();
        let mut held_guard = None;
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            outer.with_publish_lock(|| {
                let inner = Arc::new(WorkerRuntime::new("http://inner:8000", WorkerStatus::Ready));
                let _ = inner.with_publish_lock(|| inner.swap_published_state(AVAILABLE_CODE));
                held_guard = Some(inner.register_readiness_observer(Arc::new(
                    PanickingDropObserver {
                        calls: Arc::clone(&calls),
                        drops: Arc::clone(&drops),
                        payload_drops: Some(Arc::clone(&payload_drops)),
                        panic_in_callback: false,
                    },
                )));
                let _ = inner.with_publish_lock(|| inner.swap_published_state(DRAINING_CODE));
                weak_inner = Arc::downgrade(&inner);
                drop(inner);
                assert!(weak_inner.upgrade().is_some());
                panic!("outer closure unwind");
            });
        }))
        .expect_err("outer panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("outer closure unwind")
        );
        assert!(weak_inner.upgrade().is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(payload_drops.load(Ordering::SeqCst), 4);
        drop(held_guard);

        let first_rt = Arc::new(WorkerRuntime::new("http://first:8000", WorkerStatus::Ready));
        let _ = first_rt.with_publish_lock(|| first_rt.swap_published_state(AVAILABLE_CODE));
        let _g_first = first_rt.register_readiness_observer(Arc::new(FirstCallbackPanic));

        let calls2 = Arc::new(AtomicUsize::new(0));
        let drops2 = Arc::new(AtomicUsize::new(0));
        let mut weak_second = Weak::new();
        let mut held_guard2 = None;
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            outer.with_publish_lock(|| {
                let _ = first_rt.with_publish_lock(|| first_rt.swap_published_state(DRAINING_CODE));
                let second = Arc::new(WorkerRuntime::new(
                    "http://second:8000",
                    WorkerStatus::Ready,
                ));
                let _ = second.with_publish_lock(|| second.swap_published_state(AVAILABLE_CODE));
                held_guard2 = Some(second.register_readiness_observer(Arc::new(
                    PanickingDropObserver {
                        calls: Arc::clone(&calls2),
                        drops: Arc::clone(&drops2),
                        payload_drops: None,
                        panic_in_callback: false,
                    },
                )));
                let _ = second.with_publish_lock(|| second.swap_published_state(DRAINING_CODE));
                weak_second = Arc::downgrade(&second);
                drop(second);
                assert!(weak_second.upgrade().is_some());
            });
        }))
        .expect_err("first deferred callback panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("first deferred panic")
        );
        assert!(weak_second.upgrade().is_none());
        assert_eq!(calls2.load(Ordering::SeqCst), 1);
        assert_eq!(drops2.load(Ordering::SeqCst), 1);
        drop(held_guard2);

        let calls3 = Arc::new(AtomicUsize::new(0));
        let drops3 = Arc::new(AtomicUsize::new(0));
        let mut weak_solo = Weak::new();
        let mut held_guard3 = None;
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            outer.with_publish_lock(|| {
                let solo = Arc::new(WorkerRuntime::new("http://solo:8000", WorkerStatus::Ready));
                let _ = solo.with_publish_lock(|| solo.swap_published_state(AVAILABLE_CODE));
                held_guard3 = Some(solo.register_readiness_observer(Arc::new(
                    PanickingDropObserver {
                        calls: Arc::clone(&calls3),
                        drops: Arc::clone(&drops3),
                        payload_drops: None,
                        panic_in_callback: true,
                    },
                )));
                let _ = solo.with_publish_lock(|| solo.swap_published_state(DRAINING_CODE));
                weak_solo = Arc::downgrade(&solo);
                drop(solo);
                assert!(weak_solo.upgrade().is_some());
            });
        }))
        .expect_err("solo callback panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("solo callback panic")
        );
        assert!(weak_solo.upgrade().is_none());
        assert_eq!(calls3.load(Ordering::SeqCst), 1);
        assert_eq!(drops3.load(Ordering::SeqCst), 1);
        drop(held_guard3);

        #[derive(Debug)]
        struct SelfUnregisterPanickingDrop {
            guard: Mutex<Option<ReadinessObserverGuard>>,
            calls: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
            panic_in_callback: bool,
        }
        impl WorkerReadinessObserver for SelfUnregisterPanickingDrop {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                drop(self.guard.lock().take());
                assert!(!self.panic_in_callback, "first self-unreg callback panic");
            }
        }
        impl Drop for SelfUnregisterPanickingDrop {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                panic!("snapshot guard observer drop panic");
            }
        }

        let live = Arc::new(WorkerRuntime::new("http://live:8000", WorkerStatus::Ready));
        let _ = live.with_publish_lock(|| live.swap_published_state(AVAILABLE_CODE));
        let calls4 = Arc::new(AtomicUsize::new(0));
        let drops4 = Arc::new(AtomicUsize::new(0));
        for _ in 0..2 {
            let self_unreg = Arc::new(SelfUnregisterPanickingDrop {
                guard: Mutex::new(None),
                calls: Arc::clone(&calls4),
                drops: Arc::clone(&drops4),
                panic_in_callback: false,
            });
            let reg_guard = live.register_readiness_observer(
                Arc::clone(&self_unreg) as Arc<dyn WorkerReadinessObserver>
            );
            *self_unreg.guard.lock() = Some(reg_guard);
            drop(self_unreg);
        }
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            live.with_publish_lock(|| {
                let _ = live.swap_published_state(DRAINING_CODE);
                panic!("live runtime unwind");
            });
        }))
        .expect_err("live runtime unwind must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("live runtime unwind")
        );
        assert_eq!(calls4.load(Ordering::SeqCst), 2);
        assert_eq!(drops4.load(Ordering::SeqCst), 2);

        let calls5 = Arc::new(AtomicUsize::new(0));
        let drops5 = Arc::new(AtomicUsize::new(0));
        for panic_in_callback in [true, false] {
            let self_unreg = Arc::new(SelfUnregisterPanickingDrop {
                guard: Mutex::new(None),
                calls: Arc::clone(&calls5),
                drops: Arc::clone(&drops5),
                panic_in_callback,
            });
            let reg_guard = live.register_readiness_observer(
                Arc::clone(&self_unreg) as Arc<dyn WorkerReadinessObserver>
            );
            *self_unreg.guard.lock() = Some(reg_guard);
            drop(self_unreg);
        }
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = live.with_publish_lock(|| live.swap_published_state(AVAILABLE_CODE));
        }))
        .expect_err("first self-unreg callback panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("first self-unreg callback panic")
        );
        assert_eq!(calls5.load(Ordering::SeqCst), 2);
        assert_eq!(drops5.load(Ordering::SeqCst), 2);

        let calls6 = Arc::new(AtomicUsize::new(0));
        let drops6 = Arc::new(AtomicUsize::new(0));
        let mut weak_pair = Weak::new();
        let mut pair_guards = Vec::new();
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            outer.with_publish_lock(|| {
                let pair = Arc::new(WorkerRuntime::new("http://pair:8000", WorkerStatus::Ready));
                let _ = pair.with_publish_lock(|| pair.swap_published_state(AVAILABLE_CODE));
                for _ in 0..2 {
                    pair_guards.push(pair.register_readiness_observer(Arc::new(
                        PanickingDropObserver {
                            calls: Arc::clone(&calls6),
                            drops: Arc::clone(&drops6),
                            payload_drops: None,
                            panic_in_callback: false,
                        },
                    )));
                }
                let _ = pair.with_publish_lock(|| pair.swap_published_state(DRAINING_CODE));
                weak_pair = Arc::downgrade(&pair);
                drop(pair);
                assert!(weak_pair.upgrade().is_some());
                panic!("pair runtime unwind");
            });
        }))
        .expect_err("pair runtime unwind must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("pair runtime unwind")
        );
        assert!(weak_pair.upgrade().is_none());
        assert_eq!(calls6.load(Ordering::SeqCst), 2);
        assert_eq!(drops6.load(Ordering::SeqCst), 2);
        drop(pair_guards);
    }

    #[test]
    fn readiness_observer_publish_guard_debug_does_not_recurse_through_observer_runtime() {
        #[derive(Debug)]
        struct Spy {
            runtime: Arc<WorkerRuntime>,
        }

        impl WorkerReadinessObserver for Spy {
            fn on_readiness_changed(&self) {
                let _ = self.runtime.published_routing();
            }
        }

        let runtime = Arc::new(WorkerRuntime::new(
            "http://dbg-guard:8000",
            WorkerStatus::Ready,
        ));
        let _obs = runtime.register_readiness_observer(Arc::new(Spy {
            runtime: Arc::clone(&runtime),
        }));
        let guard = runtime.publish_lock();
        let formatted = format!("{guard:?}");
        assert!(formatted.contains("PublishGuard"), "{formatted}");
        assert!(formatted.contains("PublishFlushGuard"), "{formatted}");
        assert!(!formatted.contains("WorkerRuntime"), "{formatted}");
        drop(guard);
    }

    #[test]
    fn readiness_observer_load_unregister_drops_observer_outside_load_observers_write_lock() {
        use std::sync::mpsc;

        #[derive(Debug)]
        struct NoopLoadObserver;
        impl WorkerLoadObserver for NoopLoadObserver {
            fn on_load_incremented(&self) {}
            fn on_load_decremented(&self) {}
        }

        #[derive(Debug)]
        struct StaleOnDropLoadObserver {
            runtime: Arc<WorkerRuntime>,
            dropped: Arc<AtomicUsize>,
        }
        impl WorkerLoadObserver for StaleOnDropLoadObserver {
            fn on_load_incremented(&self) {}
            fn on_load_decremented(&self) {}
        }
        impl Drop for StaleOnDropLoadObserver {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::SeqCst);
                let guard = self.runtime.publish_lock();
                self.runtime.mark_published_stale();
                drop(guard);
            }
        }

        #[derive(Debug)]
        struct DropOtherLoadGuard {
            other: Mutex<Option<LoadObserverGuard>>,
            calls: AtomicUsize,
        }
        impl WorkerReadinessObserver for DropOtherLoadGuard {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                drop(self.other.lock().take());
            }
        }

        let (tx, rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let runtime = Arc::new(WorkerRuntime::new(
                "http://load-unreg-reent:8000",
                WorkerStatus::Ready,
            ));
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

            let other_load_guard = runtime.register_load_observer(Arc::new(NoopLoadObserver));
            let readiness = Arc::new(DropOtherLoadGuard {
                other: Mutex::new(Some(other_load_guard)),
                calls: AtomicUsize::new(0),
            });
            let _readiness_guard = runtime.register_readiness_observer(
                Arc::clone(&readiness) as Arc<dyn WorkerReadinessObserver>
            );

            let dropped = Arc::new(AtomicUsize::new(0));
            let first_load_guard =
                runtime.register_load_observer(Arc::new(StaleOnDropLoadObserver {
                    runtime: Arc::clone(&runtime),
                    dropped: Arc::clone(&dropped),
                }));

            drop(first_load_guard);
            assert_eq!(dropped.load(Ordering::SeqCst), 1);
            assert_eq!(readiness.calls.load(Ordering::SeqCst), 1);
            assert!(readiness.other.lock().is_none());
            assert!(!runtime.has_load_observers.load(Ordering::Acquire));

            let _ = tx.send(());
        });

        assert!(
            !matches!(
                rx.recv_timeout(Duration::from_secs(2)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "unregister_load_observer deadlocked reentrant readiness callback on load_observers_write"
        );
        handle
            .join()
            .expect("unregister_load_observer reentrant test thread panicked");
    }

    type ObserverUnlockCb = Box<dyn FnMut()>;

    std::thread_local! {
        static OBSERVER_UNLOCK_CB: RefCell<Option<ObserverUnlockCb>> =
            const { RefCell::new(None) };
    }

    fn dispatch_observer_unlock_hook() {
        let cb = OBSERVER_UNLOCK_CB.with(|slot| slot.borrow_mut().take());
        if let Some(mut f) = cb {
            f();
            OBSERVER_UNLOCK_CB.with(|slot| *slot.borrow_mut() = Some(f));
        }
    }

    struct ObserverUnlockHookGuard;
    impl Drop for ObserverUnlockHookGuard {
        fn drop(&mut self) {
            OBSERVER_UNLOCK_HOOK.set(None);
            OBSERVER_UNLOCK_CB.with(|slot| *slot.borrow_mut() = None);
        }
    }

    fn set_observer_unlock_hook(cb: impl FnMut() + 'static) -> ObserverUnlockHookGuard {
        OBSERVER_UNLOCK_CB.with(|slot| *slot.borrow_mut() = Some(Box::new(cb)));
        OBSERVER_UNLOCK_HOOK.set(Some(dispatch_observer_unlock_hook));
        ObserverUnlockHookGuard
    }

    fn assert_concurrent_load_writer_does_not_drop_other_observer_under_publish_lock(
        register_on_a: bool,
    ) {
        use std::sync::mpsc;

        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        #[derive(Debug)]
        struct NoopLoadObserver;
        impl WorkerLoadObserver for NoopLoadObserver {
            fn on_load_incremented(&self) {}
            fn on_load_decremented(&self) {}
        }

        #[derive(Debug)]
        struct StaleOnDropLoadObserver {
            runtime: Arc<WorkerRuntime>,
            drop_thread: Arc<Mutex<Option<thread::ThreadId>>>,
            b_progressed: mpsc::SyncSender<()>,
        }
        impl WorkerLoadObserver for StaleOnDropLoadObserver {
            fn on_load_incremented(&self) {}
            fn on_load_decremented(&self) {}
        }
        impl Drop for StaleOnDropLoadObserver {
            fn drop(&mut self) {
                *self.drop_thread.lock() = Some(thread::current().id());
                let _ = self.b_progressed.try_send(());
                let guard = self.runtime.publish_lock();
                self.runtime.mark_published_stale();
                drop(guard);
            }
        }

        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let runtime = Arc::new(WorkerRuntime::new(
                "http://load-obs-conc:8000",
                WorkerStatus::Ready,
            ));
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

            let counter = Arc::new(Counter::default());
            let _readiness_guard = runtime.register_readiness_observer(
                Arc::clone(&counter) as Arc<dyn WorkerReadinessObserver>
            );

            let (a_unlocked_tx, a_unlocked_rx) = mpsc::sync_channel(1);
            let (b_progressed_tx, b_progressed_rx) = mpsc::sync_channel(1);
            let stale_drop_thread = Arc::new(Mutex::new(None));

            let guard_a = (!register_on_a)
                .then(|| runtime.register_load_observer(Arc::new(NoopLoadObserver)));
            let guard_b = runtime.register_load_observer(Arc::new(StaleOnDropLoadObserver {
                runtime: Arc::clone(&runtime),
                drop_thread: Arc::clone(&stale_drop_thread),
                b_progressed: b_progressed_tx.clone(),
            }));

            let ((a_id, registered_a), b_id) = thread::scope(|scope| {
                let rt_a = Arc::clone(&runtime);
                let ha = scope.spawn(move || {
                    let mut a_unlocked_tx = Some(a_unlocked_tx);
                    let b_progressed_rx = Mutex::new(b_progressed_rx);
                    let id = thread::current().id();
                    let registered_a = rt_a.with_publish_lock(|| {
                        let _hook = set_observer_unlock_hook(move || {
                            if let Some(tx) = a_unlocked_tx.take() {
                                let _ = tx.send(());
                                let _ = b_progressed_rx.lock().recv();
                            }
                        });
                        if let Some(guard_a) = guard_a {
                            drop(guard_a);
                            None
                        } else {
                            Some(rt_a.register_load_observer(Arc::new(NoopLoadObserver)))
                        }
                    });
                    (id, registered_a)
                });
                let hb = scope.spawn(move || {
                    let id = thread::current().id();
                    a_unlocked_rx
                        .recv()
                        .expect("thread A must unlock load_observers_write");
                    drop(guard_b);
                    let _ = b_progressed_tx.try_send(());
                    id
                });
                (ha.join().expect("thread A"), hb.join().expect("thread B"))
            });

            drop(registered_a);
            assert_ne!(a_id, b_id);
            assert_eq!(*stale_drop_thread.lock(), Some(b_id));
            assert_eq!(counter.0.load(Ordering::SeqCst), 1);
            assert!(!runtime.has_load_observers.load(Ordering::Acquire));

            let _ = done_tx.send(());
        });

        let op = if register_on_a {
            "register"
        } else {
            "unregister"
        };
        assert!(
            !matches!(
                done_rx.recv_timeout(Duration::from_secs(2)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "concurrent load-observer {op} deadlocked on publish_lock"
        );
        handle
            .join()
            .expect("concurrent load-observer test thread panicked");
    }

    #[test]
    fn readiness_observer_concurrent_load_unregister_does_not_drop_other_observer_under_publish_lock(
    ) {
        assert_concurrent_load_writer_does_not_drop_other_observer_under_publish_lock(false);
    }

    #[test]
    fn readiness_observer_concurrent_load_register_does_not_drop_other_observer_under_publish_lock()
    {
        assert_concurrent_load_writer_does_not_drop_other_observer_under_publish_lock(true);
    }

    fn assert_concurrent_readiness_writer_does_not_drop_other_observer_under_publish_lock(
        register_on_a: bool,
    ) {
        use std::sync::mpsc;

        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        #[derive(Debug)]
        struct NoopReadinessObserver;
        impl WorkerReadinessObserver for NoopReadinessObserver {
            fn on_readiness_changed(&self) {}
        }

        #[derive(Debug)]
        struct StaleOnDropReadinessObserver {
            runtime: Arc<WorkerRuntime>,
            drop_thread: Arc<Mutex<Option<thread::ThreadId>>>,
            b_progressed: mpsc::SyncSender<()>,
        }
        impl WorkerReadinessObserver for StaleOnDropReadinessObserver {
            fn on_readiness_changed(&self) {}
        }
        impl Drop for StaleOnDropReadinessObserver {
            fn drop(&mut self) {
                *self.drop_thread.lock() = Some(thread::current().id());
                let _ = self.b_progressed.try_send(());
                let guard = self.runtime.publish_lock();
                self.runtime.mark_published_stale();
                drop(guard);
            }
        }

        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let runtime = Arc::new(WorkerRuntime::new(
                "http://ready-obs-conc:8000",
                WorkerStatus::Ready,
            ));
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

            let (a_unlocked_tx, a_unlocked_rx) = mpsc::sync_channel(1);
            let (b_progressed_tx, b_progressed_rx) = mpsc::sync_channel(1);
            let stale_drop_thread = Arc::new(Mutex::new(None));

            let guard_a = (!register_on_a)
                .then(|| runtime.register_readiness_observer(Arc::new(NoopReadinessObserver)));
            let guard_b =
                runtime.register_readiness_observer(Arc::new(StaleOnDropReadinessObserver {
                    runtime: Arc::clone(&runtime),
                    drop_thread: Arc::clone(&stale_drop_thread),
                    b_progressed: b_progressed_tx.clone(),
                }));
            let counter = Arc::new(Counter::default());
            let _guard_c = runtime.register_readiness_observer(
                Arc::clone(&counter) as Arc<dyn WorkerReadinessObserver>
            );

            let ((a_id, registered_a), b_id) = thread::scope(|scope| {
                let rt_a = Arc::clone(&runtime);
                let ha = scope.spawn(move || {
                    let mut a_unlocked_tx = Some(a_unlocked_tx);
                    let b_progressed_rx = Mutex::new(b_progressed_rx);
                    let id = thread::current().id();
                    let registered_a = rt_a.with_publish_lock(|| {
                        let _hook = set_observer_unlock_hook(move || {
                            if let Some(tx) = a_unlocked_tx.take() {
                                let _ = tx.send(());
                                let _ = b_progressed_rx.lock().recv();
                            }
                        });
                        if let Some(guard_a) = guard_a {
                            drop(guard_a);
                            None
                        } else {
                            Some(rt_a.register_readiness_observer(Arc::new(NoopReadinessObserver)))
                        }
                    });
                    (id, registered_a)
                });
                let hb = scope.spawn(move || {
                    let id = thread::current().id();
                    a_unlocked_rx
                        .recv()
                        .expect("thread A must unlock readiness_observers_write");
                    drop(guard_b);
                    let _ = b_progressed_tx.try_send(());
                    id
                });
                (ha.join().expect("thread A"), hb.join().expect("thread B"))
            });

            drop(registered_a);
            assert_ne!(a_id, b_id);
            assert_eq!(*stale_drop_thread.lock(), Some(b_id));
            assert_eq!(counter.0.load(Ordering::SeqCst), 1);

            let _ = done_tx.send(());
        });

        let op = if register_on_a {
            "register"
        } else {
            "unregister"
        };
        assert!(
            !matches!(
                done_rx.recv_timeout(Duration::from_secs(2)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "concurrent readiness-observer {op} deadlocked on publish_lock"
        );
        handle
            .join()
            .expect("concurrent readiness-observer test thread panicked");
    }

    #[test]
    fn readiness_observer_concurrent_unregister_does_not_drop_other_observer_under_publish_lock() {
        assert_concurrent_readiness_writer_does_not_drop_other_observer_under_publish_lock(false);
    }

    #[test]
    fn readiness_observer_concurrent_register_does_not_drop_other_observer_under_publish_lock() {
        assert_concurrent_readiness_writer_does_not_drop_other_observer_under_publish_lock(true);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn readiness_observer_unlocked_publish_helpers_trip_debug_assert() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        #[derive(Debug)]
        struct NoopObserver;
        impl WorkerReadinessObserver for NoopObserver {
            fn on_readiness_changed(&self) {}
        }

        let rt_swap = Arc::new(WorkerRuntime::new(
            "http://unlocked-swap:8000",
            WorkerStatus::Ready,
        ));
        let _ = rt_swap.with_publish_lock(|| rt_swap.swap_published_state(AVAILABLE_CODE));
        let _guard_swap = rt_swap.register_readiness_observer(Arc::new(NoopObserver));
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = rt_swap.swap_published_state(DRAINING_CODE);
            }))
            .is_err(),
            "swap_published_state without publish_lock must trip debug_assert"
        );

        let rt_stale = Arc::new(WorkerRuntime::new(
            "http://unlocked-stale:8000",
            WorkerStatus::Ready,
        ));
        let _ = rt_stale.with_publish_lock(|| rt_stale.swap_published_state(AVAILABLE_CODE));
        let _guard_stale = rt_stale.register_readiness_observer(Arc::new(NoopObserver));
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                rt_stale.mark_published_stale();
            }))
            .is_err(),
            "mark_published_stale without publish_lock must trip debug_assert"
        );
    }

    #[test]
    fn pd_queue_tracks_min_rooms_across_enqueue_and_dequeue() {
        let runtime = WorkerRuntime::new("grpc://w:30001", WorkerStatus::Ready);
        assert_eq!(runtime.pd_queue.lock().min_rooms, None);
        assert!(runtime.pd_queue.lock().may_claim_newcomer(usize::MAX));

        let four = runtime.pd_enqueue(4);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(4));
        assert!(runtime.pd_queue.lock().may_claim_newcomer(3));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(4));

        let two_a = runtime.pd_enqueue(2);
        let three = runtime.pd_enqueue(3);
        let two_b = runtime.pd_enqueue(2);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));
        assert!(runtime.pd_queue.lock().may_claim_newcomer(1));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(2));

        runtime.pd_dequeue(three);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));

        runtime.pd_dequeue(two_a);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(2));

        runtime.pd_dequeue(two_b);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(4));
        assert!(runtime.pd_queue.lock().may_claim_newcomer(3));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(4));

        runtime.pd_dequeue(four);
        assert_eq!(runtime.pd_queue.lock().min_rooms, None);
        assert!(runtime.pd_queue.lock().may_claim_newcomer(usize::MAX));
    }

    #[test]
    fn pd_dequeue_of_blocked_minimum_waiter_keeps_cached_min_rooms_without_rescanning() {
        let runtime = WorkerRuntime::new("grpc://w:30001", WorkerStatus::Ready);
        let p0 = runtime.pd_enqueue(2);
        let p1 = runtime.pd_enqueue(2);
        let p2 = runtime.pd_enqueue(3);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));

        // Lowers an entry without updating `min_rooms` so a full rescan would show up as `Some(1)`.
        runtime.pd_queue.lock().waiting[2].rooms = 1;

        runtime.pd_dequeue(p1);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));

        runtime.pd_dequeue(p0);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(1));

        runtime.pd_dequeue(p2);
        assert_eq!(runtime.pd_queue.lock().min_rooms, None);
    }

    #[test]
    fn pd_queue_handles_usize_max_rooms_as_claimable() {
        let runtime = WorkerRuntime::new("grpc://w:30001", WorkerStatus::Ready);
        let p = runtime.pd_enqueue(usize::MAX);
        assert!(runtime.pd_may_claim(p));
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(usize::MAX));
        runtime.pd_dequeue(p);
        assert_eq!(runtime.pd_queue.lock().min_rooms, None);
    }

    #[test]
    fn forget_load_records_preserves_engine_stalled_while_retire_clears_it() {
        let runtime = WorkerRuntime::new("grpc://w:30002", WorkerStatus::Ready);
        runtime.note_load_record();
        runtime.note_engine_stall(true);
        assert!(runtime.pushes_load_records());
        assert!(runtime.engine_stalled());

        runtime.forget_load_records();
        assert!(!runtime.pushes_load_records());
        assert!(
            runtime.engine_stalled(),
            "forgetting load records on monitor stop must preserve engine_stalled"
        );

        runtime.note_load_record();
        assert!(runtime.retire_load_records(None));
        assert!(!runtime.pushes_load_records());
        assert!(
            !runtime.engine_stalled(),
            "retiring load records must clear engine_stalled"
        );
    }

    #[test]
    fn summary_bucket_classification_matches_published_routing_for_all_codes() {
        for code in 0..=u8::MAX {
            let expected = match classify_summary_bucket(code) {
                0 => PublishedRouting::Available,
                1 => PublishedRouting::Overloaded,
                2 | 3 => PublishedRouting::Unavailable,
                _ => PublishedRouting::Other,
            };
            assert_eq!(classify_published_state(code), expected, "code={code:#x}");
        }
    }

    #[test]
    fn has_indeterminate_excludes_stalled_buckets() {
        for code in [
            AVAILABLE_CODE,
            OVERLOADED_CODE,
            PENDING_CODE,
            DRAINING_CODE,
            OVERLOADED_CODE | BREAKER_OPEN_BIT,
            UNREACHABLE_CODE,
            WEDGED_CODE,
        ] {
            let mut counts = [0; SUMMARY_BUCKETS];
            counts[classify_summary_bucket(code) as usize] = 1;
            let snap = PoolRoutingSnapshot {
                len: 1,
                counts,
                ..PoolRoutingSnapshot::default()
            };
            assert!(!snap.has_indeterminate(), "code={code:#x}");
            assert_eq!(
                snap.stalled(),
                usize::from(matches!(code, UNREACHABLE_CODE | WEDGED_CODE)),
                "code={code:#x}"
            );
        }
        for code in [
            CIRCUIT_OPEN_CODE,
            UNREACHABLE_CODE | BREAKER_OPEN_BIT,
            AVAILABLE_CODE | STALE_BIT,
        ] {
            let mut counts = [0; SUMMARY_BUCKETS];
            counts[classify_summary_bucket(code) as usize] = 1;
            let snap = PoolRoutingSnapshot {
                len: 1,
                counts,
                ..PoolRoutingSnapshot::default()
            };
            assert!(snap.has_indeterminate(), "code={code:#x}");
            assert_eq!(snap.stalled(), 0, "code={code:#x}");
        }
        let mut counts = [0; SUMMARY_BUCKETS];
        counts[BREAKER_OPEN_BUCKET] = 1;
        let active_open = PoolRoutingSnapshot {
            len: 1,
            counts,
            breaker_open_until_ms: u64::MAX,
        };
        assert!(!active_open.has_indeterminate());
        assert!(active_open.breaker_probe_in().is_some());
    }

    #[test]
    fn overloaded_and_stalled_transitions_wake_available_waker() {
        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl AvailableWaker for Counter {
            fn wake_available(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let runtime = WorkerRuntime::new("grpc://w:30003", WorkerStatus::Ready);
        runtime.update_published_state_raw(|_| Some(UNREACHABLE_CODE), Some(false));
        let summary = PoolRoutingSummary::new_empty(
            1,
            DecodeMembers::from_workers(&[]),
            true,
            Box::default(),
        );
        let mut initial = [0usize; SUMMARY_BUCKETS];
        if let Some((state, until)) = runtime.attach_routing_summary(&summary) {
            initial[state as usize] += 1;
            let breakers = is_ready_breaker_open_bucket(state)
                .then_some([(std::ptr::from_ref(&runtime).addr(), until)]);
            summary.finish_initial(initial, breakers.as_ref().map_or(&[], <[_; 1]>::as_slice));
        }
        let counter = Arc::new(Counter::default());
        let waker: Arc<dyn AvailableWaker> = Arc::<Counter>::clone(&counter);
        assert!(summary.add_available_waker(&waker));

        // Stalled -> Overloaded wakes waiters.
        runtime.update_published_state_raw(|_| Some(OVERLOADED_CODE), Some(false));
        assert_eq!(counter.0.load(Ordering::SeqCst), 1);

        // Overloaded -> Stalled wakes waiters so policies lifting liveness vetoes can re-check.
        runtime.update_published_state_raw(|_| Some(UNREACHABLE_CODE), Some(false));
        assert_eq!(counter.0.load(Ordering::SeqCst), 2);
        let snap = summary.try_snapshot().expect("snapshot ready");
        assert_eq!(snap.stalled(), 1);
        assert_eq!(snap.count(PublishedRouting::Overloaded), 0);

        // Available -> Overloaded does not wake.
        runtime.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        assert_eq!(counter.0.load(Ordering::SeqCst), 3);
        runtime.update_published_state_raw(|_| Some(OVERLOADED_CODE), Some(false));
        assert_eq!(counter.0.load(Ordering::SeqCst), 3);
    }

    #[tokio::test(start_paused = true)]
    async fn load_timeline_follows_paused_tokio_clock() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let t0 = time::Instant::now().into_std();
        runtime.enable_load_timeline();
        time::advance(Duration::from_secs(5)).await;
        let t1 = time::Instant::now().into_std();
        runtime.increment_load();
        assert_eq!(runtime.load_at_window(t0, t0), Some(0));
        assert_eq!(
            runtime.load_at_window(t0 + Duration::from_secs(2), t0 + Duration::from_secs(2)),
            Some(0)
        );
        assert_eq!(runtime.load_at_window(t1, t1), Some(1));
        assert_eq!(runtime.load_at_window(t0, t1), None);
    }

    #[test]
    fn drain_schedule_guard_disarm_preserves_successor_and_probe_yields_to_scheduled_drain() {
        let summary = PoolRoutingSummary::new_empty(
            1,
            DecodeMembers::from_workers(&[]),
            true,
            Box::default(),
        );
        let gated = summary.gates.as_ref().expect("gated");

        // Disarming when relinquishing ownership must not clear a successor's flag on drop.
        gated.drain_scheduled.store(true, Ordering::Release);
        {
            let mut guard = DrainScheduleGuard::armed(Arc::downgrade(&summary));
            guard.disarm();
            gated.drain_scheduled.store(false, Ordering::Release);
            gated.drain_scheduled.store(true, Ordering::Release);
        }
        assert!(gated.drain_scheduled.load(Ordering::Acquire));

        // Rearming clears the flag when dropped without relinquishing ownership.
        {
            let mut guard = DrainScheduleGuard::armed(Arc::downgrade(&summary));
            guard.disarm();
            guard.rearm();
        }
        assert!(!gated.drain_scheduled.load(Ordering::Acquire));

        // A due probe returns `InProgress` immediately without taking `probe_lock` while a drain
        // task already owns `drain_scheduled`.
        summary.next_breaker_probe_ms.store(0, Ordering::Release);
        gated.drain_scheduled.store(true, Ordering::Release);
        assert_eq!(
            summary.probe_due_breakers(MAX_SYNC_BREAKER_PROBES),
            BreakerProbeOutcome::InProgress
        );
        assert!(!gated.probe_lock.is_locked());
        gated.drain_scheduled.store(false, Ordering::Release);

        // Dropping an unpolled drain task when a runtime shuts down must release `drain_scheduled`.
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let enter = rt.enter();
        assert!(summary.schedule_breaker_drain(gated));
        assert!(gated.drain_scheduled.load(Ordering::Acquire));
        drop(enter);
        drop(rt);
        assert!(!gated.drain_scheduled.load(Ordering::Acquire));
    }

    #[test]
    fn aggregate_rejects_phantom_overlap_and_retires_on_drop_and_deferred_wake() {
        use std::sync::Barrier;

        // 1. Pre-publish aggregate in-flight prevents observing available == 2 across A↓ and B↑.
        let rt_a = Arc::new(WorkerRuntime::new("grpc://a:30011", WorkerStatus::Ready));
        let rt_b = Arc::new(WorkerRuntime::new("grpc://b:30012", WorkerStatus::NotReady));
        rt_a.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        rt_b.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let make_gated = |rt: &Arc<WorkerRuntime>| {
            let s = PoolRoutingSummary::new_empty(
                1,
                DecodeMembers::from_workers(&[]),
                true,
                Box::default(),
            );
            let mut initial = [0usize; SUMMARY_BUCKETS];
            if let Some((state, _)) = rt.attach_routing_summary(&s) {
                initial[state as usize] += 1;
            }
            s.finish_initial(initial, &[]);
            s
        };
        let sum_a = make_gated(&rt_a);
        let sum_b = make_gated(&rt_b);
        let agg = Arc::new(AvailableAggregate::default());
        assert!(sum_a.set_available_gate(&agg, 1, true));
        assert!(sum_b.set_available_gate(&agg, 1, true));
        assert_eq!(agg.try_read_with_sequence().map(|g| g.available), Some(1));

        let hit_pause = Arc::new(Barrier::new(2));
        let release_pause = Arc::new(Barrier::new(2));
        #[derive(Debug)]
        struct AggReadableWaker {
            agg: Arc<AvailableAggregate>,
            saw_readable: AtomicUsize,
        }
        impl AvailableWaker for AggReadableWaker {
            fn wake_available(&self) {
                if self.agg.try_read_with_sequence().is_some() {
                    self.saw_readable.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        let b_waker = Arc::new(AggReadableWaker {
            agg: Arc::clone(&agg),
            saw_readable: AtomicUsize::new(0),
        });
        let b_dyn: Arc<dyn AvailableWaker> = Arc::<AggReadableWaker>::clone(&b_waker);
        assert!(sum_b.add_available_waker(&b_dyn));
        thread_local! {
            static PAUSE: RefCell<Option<(Arc<Barrier>, Arc<Barrier>)>> = const { RefCell::new(None) };
        }
        let rt_a_bg = Arc::clone(&rt_a);
        let hit_bg = Arc::clone(&hit_pause);
        let rel_bg = Arc::clone(&release_pause);
        let t = thread::spawn(move || {
            PAUSE.with(|p| *p.borrow_mut() = Some((hit_bg, rel_bg)));
            SUMMARY_HOOK.set(Some(|pt| {
                if pt == 9 {
                    PAUSE.with(|p| {
                        if let Some((h, r)) = p.borrow().as_ref() {
                            h.wait();
                            r.wait();
                        }
                    });
                }
            }));
            rt_a_bg.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
            SUMMARY_HOOK.set(None);
        });
        hit_pause.wait();
        rt_b.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        assert!(
            agg.try_read_with_sequence().is_none(),
            "aggregate must stay in-flight while A's transition is mid-publish"
        );
        assert_eq!(b_waker.saw_readable.load(Ordering::SeqCst), 0);
        release_pause.wait();
        t.join().expect("join");
        assert_eq!(agg.try_read_with_sequence().map(|g| g.available), Some(1));
        assert!(
            b_waker.saw_readable.load(Ordering::SeqCst) >= 1,
            "shared aggregate must re-wake B's listener once A's in-flight write finishes"
        );

        // 1b. Pausing A at summary_hook(12) while B holds a new mutation guard (whose release
        // passes wake=false) must re-arm B's retry until B's guard drops.
        rt_a.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        rt_b.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let before_12 = b_waker.saw_readable.load(Ordering::SeqCst);
        let hit_9 = Arc::new(Barrier::new(2));
        let rel_9 = Arc::new(Barrier::new(2));
        let hit_12 = Arc::new(Barrier::new(2));
        let rel_12 = Arc::new(Barrier::new(2));
        thread_local! {
            static PAUSE2: RefCell<Option<[Arc<Barrier>; 4]>> = const { RefCell::new(None) };
        }
        let rt_a_bg2 = Arc::clone(&rt_a);
        let barriers = [
            Arc::clone(&hit_9),
            Arc::clone(&rel_9),
            Arc::clone(&hit_12),
            Arc::clone(&rel_12),
        ];
        let t2 = thread::spawn(move || {
            PAUSE2.with(|p| *p.borrow_mut() = Some(barriers));
            SUMMARY_HOOK.set(Some(|pt| {
                PAUSE2.with(|p| {
                    if let Some([h9, r9, h12, r12]) = p.borrow().as_ref() {
                        if pt == 9 {
                            h9.wait();
                            r9.wait();
                        } else if pt == 12 {
                            h12.wait();
                            r12.wait();
                        }
                    }
                });
            }));
            rt_a_bg2.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
            SUMMARY_HOOK.set(None);
        });
        hit_9.wait();
        rt_b.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        assert_eq!(b_waker.saw_readable.load(Ordering::SeqCst), before_12);
        rel_9.wait();
        hit_12.wait();
        let b_guard = rt_b.begin_routing_mutation();
        assert!(agg.try_read_with_sequence().is_none());
        rel_12.wait();
        t2.join().expect("join t2");
        assert_eq!(
            b_waker.saw_readable.load(Ordering::SeqCst),
            before_12,
            "waker must not report readable while B's mutation guard holds the aggregate"
        );
        drop(b_guard);
        assert_eq!(agg.try_read_with_sequence().map(|g| g.available), Some(1));
        assert!(
            b_waker.saw_readable.load(Ordering::SeqCst) > before_12,
            "re-armed aggregate retry must fire once B's non-waking mutation guard drops"
        );

        // 2. Dropping a gated summary with pending deferred attachment retires credits cleanly.
        let rt_c = Arc::new(WorkerRuntime::new("grpc://c:30013", WorkerStatus::Ready));
        rt_c.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        let hold_c = rt_c.lock_routing_summaries_for_test();
        let sum_c = make_gated(&rt_c);
        assert!(sum_c.set_available_gate(&agg, 1, true));
        assert!(agg.try_read_with_sequence().is_none());
        drop(sum_c);
        assert_eq!(agg.try_read_with_sequence().map(|g| g.available), Some(1));
        drop(hold_c);
        assert_eq!(agg.try_read_with_sequence().map(|g| g.available), Some(1));

        // 3. Deferred attachment with open breaker wakes listener after summary & aggregate become readable.
        #[derive(Debug)]
        struct ReenterWaker {
            rt: Arc<WorkerRuntime>,
            summary: Weak<PoolRoutingSummary>,
            agg: Arc<AvailableAggregate>,
            woke_readable: AtomicUsize,
        }
        impl AvailableWaker for ReenterWaker {
            fn wake_available(&self) {
                let readable = self
                    .summary
                    .upgrade()
                    .is_some_and(|s| s.try_snapshot().is_some())
                    && self.agg.try_read_with_sequence().is_some();
                // Re-entering `begin_routing_mutation` must not deadlock `routing_summaries`.
                drop(self.rt.begin_routing_mutation());
                if readable {
                    self.woke_readable.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        let rt_d = Arc::new(WorkerRuntime::new("grpc://d:30014", WorkerStatus::Ready));
        rt_d.update_published_state_with_breaker(
            |_| Some(CIRCUIT_OPEN_SERIES | BREAKER_OPEN_BIT),
            Some(false),
            Some(1),
        );
        let hold_d = rt_d.lock_routing_summaries_for_test();
        let sum_d = make_gated(&rt_d);
        let agg_d = Arc::new(AvailableAggregate::default());
        assert!(sum_d.set_available_gate(&agg_d, 1, true));
        let waker_d = Arc::new(ReenterWaker {
            rt: Arc::clone(&rt_d),
            summary: Arc::downgrade(&sum_d),
            agg: Arc::clone(&agg_d),
            woke_readable: AtomicUsize::new(0),
        });
        let dyn_waker: Arc<dyn AvailableWaker> = Arc::<ReenterWaker>::clone(&waker_d);
        assert!(sum_d.add_available_waker(&dyn_waker));
        drop(hold_d);
        assert_eq!(waker_d.woke_readable.load(Ordering::SeqCst), 1);

        // 4. Re-entering `begin_routing_mutation` from a live transition waker must not deadlock.
        let rt_e = Arc::new(WorkerRuntime::new("grpc://e:30015", WorkerStatus::NotReady));
        rt_e.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let sum_e = make_gated(&rt_e);
        let agg_e = Arc::new(AvailableAggregate::default());
        assert!(sum_e.set_available_gate(&agg_e, 1, true));
        let waker_e = Arc::new(ReenterWaker {
            rt: Arc::clone(&rt_e),
            summary: Arc::downgrade(&sum_e),
            agg: Arc::clone(&agg_e),
            woke_readable: AtomicUsize::new(0),
        });
        let dyn_e: Arc<dyn AvailableWaker> = Arc::<ReenterWaker>::clone(&waker_e);
        assert!(sum_e.add_available_waker(&dyn_e));
        {
            let _m = rt_e.begin_routing_mutation();
            rt_e.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
            assert_eq!(waker_e.woke_readable.load(Ordering::SeqCst), 0);
        }
        assert_eq!(waker_e.woke_readable.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn async_breaker_drain_exits_when_due_set_empties_before_init_completes() {
        use crate::{
            health::circuit_breaker::CircuitBreakerConfig, test_support::BasicWorkerBuilder,
        };

        let cb = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_millis(1),
            window_duration: Duration::from_secs(60),
        };
        let make_worker = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .circuit_breaker_config(cb.clone())
                    .status(WorkerStatus::Ready)
                    .build(),
            )
        };
        let w1 = make_worker("grpc://b1:30021");
        let w2 = make_worker("grpc://b2:30022");
        let w3 = make_worker("grpc://b3:30023");
        w1.record_outcome(500);
        w2.record_outcome(500);
        assert!(w1.runtime_state().expect("rt1").is_published_breaker_open());
        assert!(w2.runtime_state().expect("rt2").is_published_breaker_open());
        time::sleep(Duration::from_millis(5)).await;

        let rt3 = w3.runtime_state().expect("rt3");
        let hold3 = rt3.lock_routing_summaries_for_test();
        let summary =
            PoolRoutingSummary::from_workers_gated(&[Arc::clone(&w1), Arc::clone(&w2), w3])
                .expect("gated summary");
        let gated = summary.gates.as_ref().expect("gated");
        assert!(summary.schedule_breaker_drain(gated));
        let deadline = time::Instant::now() + Duration::from_secs(2);
        while gated.drain_scheduled.load(Ordering::Acquire) {
            assert!(
                time::Instant::now() < deadline,
                "breaker drain spun while summary initialization was pending"
            );
            tokio::task::yield_now().await;
        }
        assert_eq!(
            w1.runtime_state().expect("rt1").published_routing(),
            PublishedRouting::Available
        );
        assert_eq!(
            w2.runtime_state().expect("rt2").published_routing(),
            PublishedRouting::Available
        );
        drop(hold3);

        // Retiring (invalidating) a summary clears breaker tracking and rejects further probes.
        let w4 = make_worker("grpc://b4:30024");
        w4.record_outcome(500);
        assert!(w4.runtime_state().expect("rt4").is_published_breaker_open());
        time::sleep(Duration::from_millis(5)).await;
        let retired = PoolRoutingSummary::from_workers_gated(&[Arc::clone(&w4)]).expect("gated");
        w4.runtime_state()
            .expect("rt4")
            .invalidate_routing_summaries();
        assert_eq!(
            retired.probe_due_breakers(MAX_SYNC_BREAKER_PROBES),
            BreakerProbeOutcome::Unprobeable
        );
        assert!(
            w4.runtime_state().expect("rt4").is_published_breaker_open(),
            "retired summary must not probe superseded worker"
        );
    }

    #[test]
    fn panicking_available_waker_still_dispatches_later_wakes_and_isolates_unwind() {
        #[derive(Debug)]
        struct PanicThenPublish {
            rt_b: Arc<WorkerRuntime>,
        }
        impl AvailableWaker for PanicThenPublish {
            fn wake_available(&self) {
                self.rt_b
                    .update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
                panic!("intentional waker panic");
            }
        }
        #[derive(Debug, Default)]
        struct CountWaker(AtomicUsize);
        impl AvailableWaker for CountWaker {
            fn wake_available(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let rt_a = Arc::new(WorkerRuntime::new(
            "grpc://pa:30031",
            WorkerStatus::NotReady,
        ));
        let rt_b = Arc::new(WorkerRuntime::new(
            "grpc://pb:30032",
            WorkerStatus::NotReady,
        ));
        rt_a.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        rt_b.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let attach = |rt: &Arc<WorkerRuntime>| {
            let s = PoolRoutingSummary::new_empty(
                1,
                DecodeMembers::from_workers(&[]),
                true,
                Box::default(),
            );
            let mut initial = [0usize; SUMMARY_BUCKETS];
            if let Some((state, _)) = rt.attach_routing_summary(&s) {
                initial[state as usize] += 1;
            }
            s.finish_initial(initial, &[]);
            s
        };
        let sum_a = attach(&rt_a);
        let sum_b = attach(&rt_b);
        let w_a: Arc<dyn AvailableWaker> = Arc::new(PanicThenPublish {
            rt_b: Arc::clone(&rt_b),
        });
        let w_b = Arc::new(CountWaker::default());
        let w_b_dyn: Arc<dyn AvailableWaker> = Arc::<CountWaker>::clone(&w_b);
        assert!(sum_a.add_available_waker(&w_a));
        assert!(sum_b.add_available_waker(&w_b_dyn));

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rt_a.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        }));
        assert!(res.is_err(), "first callback panic must propagate");
        assert_eq!(
            w_b.0.load(Ordering::SeqCst),
            1,
            "queued wake from B must still dispatch when A's callback panics"
        );
    }

    #[test]
    fn superseded_breaker_probe_never_marks_replacement_runtime_stale() {
        use crate::{
            health::circuit_breaker::CircuitBreakerConfig,
            registry::{RoutingSnapshot, WorkerRegistry},
            test_support::BasicWorkerBuilder,
        };

        let cb_old = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_millis(1),
            window_duration: Duration::from_secs(60),
        };
        let cb_new = CircuitBreakerConfig {
            failure_threshold: 5,
            success_threshold: 2,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        };
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let old_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://replace-cb:30041")
                .circuit_breaker_config(cb_old)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let id = registry.register(Arc::clone(&old_worker)).expect("reg old");
        old_worker.record_outcome(500);
        assert!(old_worker
            .runtime_state()
            .expect("rt")
            .is_published_breaker_open());
        thread::sleep(Duration::from_millis(5));

        let new_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://replace-cb:30041")
                .circuit_breaker_config(cb_new)
                .status(WorkerStatus::Ready)
                .build(),
        );
        assert!(registry.replace(&id, Arc::clone(&new_worker)));
        let shared_rt = new_worker.runtime_state().expect("shared rt");
        assert_eq!(shared_rt.published_state() & STALE_BIT, 0);

        // Probing the superseded worker via summary probe path or racing mid-probe publication
        // must revalidate ownership under publish_lock and never taint the shared runtime.
        let basic_old = old_worker
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("basic");
        assert_eq!(basic_old.probe_due_breaker(), DueBreakerProbe::Superseded);
        let old_breaker = basic_old.circuit_breaker.load_full();
        assert!(!shared_rt.publish_active_breaker_probe(&old_breaker, None));
        assert_eq!(
            shared_rt.published_state() & STALE_BIT,
            0,
            "superseded breaker probe must not set STALE_BIT on replacement's shared runtime"
        );
        assert!(new_worker.is_available());
    }

    #[test]
    fn thread_teardown_available_wake_dispatches_after_unlock_without_deadlock() {
        #[derive(Debug)]
        struct ReenterOnTeardown {
            rt: Arc<WorkerRuntime>,
            woke: AtomicUsize,
        }
        impl AvailableWaker for ReenterOnTeardown {
            fn wake_available(&self) {
                drop(self.rt.begin_routing_mutation());
                self.woke.fetch_add(1, Ordering::SeqCst);
            }
        }
        struct TeardownPublish(Option<Arc<WorkerRuntime>>);
        impl Drop for TeardownPublish {
            fn drop(&mut self) {
                if let Some(rt) = self.0.take() {
                    rt.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
                }
            }
        }
        thread_local! {
            static TEARDOWN_PUBLISH: RefCell<TeardownPublish> = const { RefCell::new(TeardownPublish(None)) };
        }

        let rt = Arc::new(WorkerRuntime::new(
            "grpc://teardown:30042",
            WorkerStatus::NotReady,
        ));
        rt.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let summary = PoolRoutingSummary::new_empty(
            1,
            DecodeMembers::from_workers(&[]),
            true,
            Box::default(),
        );
        let mut initial = [0usize; SUMMARY_BUCKETS];
        if let Some((state, _)) = rt.attach_routing_summary(&summary) {
            initial[state as usize] += 1;
        }
        summary.finish_initial(initial, &[]);
        let waker = Arc::new(ReenterOnTeardown {
            rt: Arc::clone(&rt),
            woke: AtomicUsize::new(0),
        });
        let dyn_waker: Arc<dyn AvailableWaker> = Arc::<ReenterOnTeardown>::clone(&waker);
        assert!(summary.add_available_waker(&dyn_waker));

        let rt_bg = Arc::clone(&rt);
        thread::spawn(move || {
            // Initialize TEARDOWN_PUBLISH before DEFERRED_AVAILABLE_WAKES so LIFO TLS teardown
            // destroys DEFERRED_AVAILABLE_WAKES first, exercising the TLS-unavailable fallback.
            TEARDOWN_PUBLISH.with(|slot| slot.borrow_mut().0 = Some(rt_bg));
            drop(defer_available_wakes());
        })
        .join()
        .expect("teardown thread must not deadlock");
        assert_eq!(waker.woke.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn panicking_available_waker_preserves_readiness_and_isolates_summary_drop() {
        use std::sync::Barrier;

        use crate::test_support::BasicWorkerBuilder;

        #[derive(Debug)]
        struct PanicWaker(AtomicUsize);
        impl AvailableWaker for PanicWaker {
            fn wake_available(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
                panic!("intentional available waker panic");
            }
        }
        #[derive(Debug, Default)]
        struct CountReadiness(AtomicUsize);
        impl WorkerReadinessObserver for CountReadiness {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        // 1. Panicking available wake flushed during worker A's mutation guard drop must not
        // suppress A's committed readiness notification.
        let w_a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://pr-a:30043")
                .status(WorkerStatus::Ready)
                .build(),
        );
        let w_b: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://pr-b:30044")
                .status(WorkerStatus::NotReady)
                .build(),
        );
        let rt_a = w_a.runtime_state().expect("rt_a");
        let sum_a = PoolRoutingSummary::from_workers_gated(&[Arc::clone(&w_a)]).expect("sum_a");
        let sum_b = PoolRoutingSummary::from_workers_gated(&[Arc::clone(&w_b)]).expect("sum_b");
        let agg = Arc::new(AvailableAggregate::default());
        assert!(sum_a.set_available_gate(&agg, 1, true));
        assert!(sum_b.set_available_gate(&agg, 1, true));

        let b_waker = Arc::new(PanicWaker(AtomicUsize::new(0)));
        let b_dyn: Arc<dyn AvailableWaker> = Arc::<PanicWaker>::clone(&b_waker);
        assert!(sum_b.add_available_waker(&b_dyn));

        let readiness_obs = Arc::new(CountReadiness::default());
        let _reg = rt_a.register_readiness_observer(Arc::<CountReadiness>::clone(&readiness_obs));

        // Pause A inside `set_status`'s `publish_state_under` (holding A's `in_flight` guard),
        // transition B to Ready so B's panicking waker defers onto `agg`, then resume A with NO
        // outer deferral guard: B's waker panics when `in_flight` drops, yet A's readiness fires.
        let hit = Arc::new(Barrier::new(2));
        let rel = Arc::new(Barrier::new(2));
        thread_local! {
            static PR_PAUSE: RefCell<Option<(Arc<Barrier>, Arc<Barrier>)>> =
                const { RefCell::new(None) };
        }
        let w_a_bg = Arc::clone(&w_a);
        let (h_bg, r_bg) = (Arc::clone(&hit), Arc::clone(&rel));
        let t = thread::spawn(move || {
            PR_PAUSE.with(|p| *p.borrow_mut() = Some((h_bg, r_bg)));
            SUMMARY_HOOK.set(Some(|pt| {
                if pt == 9 {
                    PR_PAUSE.with(|p| {
                        if let Some((h, r)) = p.borrow().as_ref() {
                            h.wait();
                            r.wait();
                        }
                    });
                }
            }));
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                w_a_bg.set_status(WorkerStatus::NotReady);
            }));
            SUMMARY_HOOK.set(None);
            res
        });
        hit.wait();
        w_b.set_status(WorkerStatus::Ready);
        assert_eq!(b_waker.0.load(Ordering::SeqCst), 0);
        rel.wait();
        let res = t.join().expect("join");
        assert!(
            res.is_err(),
            "waker panic must propagate after both queues drain"
        );
        assert_eq!(b_waker.0.load(Ordering::SeqCst), 1);
        assert_eq!(
            readiness_obs.0.load(Ordering::SeqCst),
            1,
            "A's committed readiness notification must still fire despite B's panicking waker"
        );

        // 2. Dropping a gated summary that makes a shared aggregate readable must isolate any
        // waker panic so it never escapes `PoolRoutingSummary::drop`.
        let rt_c = Arc::new(WorkerRuntime::new(
            "grpc://drop-c:30045",
            WorkerStatus::Ready,
        ));
        rt_c.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        let rt_d = Arc::new(WorkerRuntime::new(
            "grpc://drop-d:30046",
            WorkerStatus::NotReady,
        ));
        rt_d.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let agg2 = Arc::new(AvailableAggregate::default());
        let hold_c = rt_c.lock_routing_summaries_for_test();
        let sum_c = PoolRoutingSummary::new_empty(
            1,
            DecodeMembers::from_workers(&[]),
            true,
            Box::default(),
        );
        let mut init_c = [0usize; SUMMARY_BUCKETS];
        if let Some((state, _)) = rt_c.attach_routing_summary(&sum_c) {
            init_c[state as usize] += 1;
        }
        sum_c.finish_initial(init_c, &[]);
        assert!(sum_c.set_available_gate(&agg2, 1, true));
        assert!(agg2.try_read_with_sequence().is_none());

        let sum_d = PoolRoutingSummary::new_empty(
            1,
            DecodeMembers::from_workers(&[]),
            true,
            Box::default(),
        );
        let mut init_d = [0usize; SUMMARY_BUCKETS];
        if let Some((state, _)) = rt_d.attach_routing_summary(&sum_d) {
            init_d[state as usize] += 1;
        }
        sum_d.finish_initial(init_d, &[]);
        assert!(sum_d.set_available_gate(&agg2, 1, true));
        let d_waker = Arc::new(PanicWaker(AtomicUsize::new(0)));
        let d_dyn: Arc<dyn AvailableWaker> = Arc::<PanicWaker>::clone(&d_waker);
        assert!(sum_d.add_available_waker(&d_dyn));
        rt_d.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        assert_eq!(d_waker.0.load(Ordering::SeqCst), 0);

        drop(sum_c);
        assert_eq!(
            d_waker.0.load(Ordering::SeqCst),
            1,
            "dropping pending summary flushes deferred waker while isolating its panic"
        );
        drop(hold_c);
    }

    #[test]
    fn same_config_replacement_preserves_breaker_deadline_and_publishes_shared_recovery() {
        use std::sync::atomic::AtomicUsize;

        use crate::{
            health::circuit_breaker::CircuitBreakerConfig, test_support::BasicWorkerBuilder,
        };

        #[derive(Debug, Default)]
        struct CountReadiness(AtomicUsize);
        impl WorkerReadinessObserver for CountReadiness {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        // 1. Same-config replacement with an unexpired open breaker keeps the deadline tracked
        // when a retained summary probes the superseded old handle.
        let long_cb = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        };
        let old_long: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://same-cb-long:30051")
                .circuit_breaker_config(long_cb.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        old_long.record_outcome(500);
        let rt_long = old_long.runtime_state().expect("rt_long");
        assert!(rt_long.is_published_breaker_open());
        let summary_long =
            PoolRoutingSummary::from_workers_gated(&[Arc::clone(&old_long)]).expect("gated");

        let new_long: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://same-cb-long:30051")
                .circuit_breaker_config(long_cb)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let reg_long = crate::registry::WorkerRegistry::<crate::registry::RoutingSnapshot>::new();
        let id_long = reg_long.register(Arc::clone(&old_long)).expect("register");
        assert!(reg_long.replace(&id_long, Arc::clone(&new_long)));
        // Drop the replaced handle so only `new_long` keeps `rt_long` and the open breaker alive.
        drop(old_long);
        // Force the tracked deadline due so probe_due_batch probes via `Weak<WorkerRuntime>`.
        {
            let gated = summary_long.gates.as_ref().expect("gated");
            let mut gates = gated.gates.lock();
            let rt_addr = std::ptr::from_ref(rt_long.as_ref()).addr();
            if let Some(entry) = gates.open_breaker_by_rt.get_mut(&rt_addr) {
                let prev = entry.0;
                entry.0 = 0;
                gates.open_breakers.remove(&(prev, rt_addr));
                gates.open_breakers.insert((0, rt_addr));
            }
            summary_long
                .next_breaker_probe_ms
                .store(0, Ordering::Release);
        }
        let _ = summary_long.probe_due_breakers(MAX_SYNC_BREAKER_PROBES);
        let still_tracked = summary_long
            .gates
            .as_ref()
            .expect("gated")
            .gates
            .lock()
            .open_breaker_by_rt
            .contains_key(&std::ptr::from_ref(rt_long.as_ref()).addr());
        assert!(
            still_tracked,
            "same-config replacement must not drop live open-breaker deadline"
        );
        assert!(rt_long.is_published_breaker_open());

        // 2. Probing a superseded old handle after a same-config replacement with an expired
        // shared breaker publishes recovery and notifies readiness observers on the shared runtime.
        let fast_cb = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        };
        let old_fast: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://same-cb-fast:30052")
                .circuit_breaker_config(fast_cb.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        old_fast.record_outcome(500);
        let rt_fast = old_fast.runtime_state().expect("rt_fast");
        assert!(rt_fast.is_published_breaker_open());
        let summary_fast =
            PoolRoutingSummary::from_workers_gated(&[Arc::clone(&old_fast)]).expect("gated");

        let new_fast: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://same-cb-fast:30052")
                .circuit_breaker_config(fast_cb)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let reg_fast = crate::registry::WorkerRegistry::<crate::registry::RoutingSnapshot>::new();
        let id_fast = reg_fast.register(Arc::clone(&old_fast)).expect("register");
        assert!(reg_fast.replace(&id_fast, Arc::clone(&new_fast)));
        drop(old_fast);
        let obs = Arc::new(CountReadiness::default());
        let _reg = rt_fast.register_readiness_observer(Arc::<CountReadiness>::clone(&obs));
        assert_eq!(
            summary_fast.probe_due_breakers(MAX_SYNC_BREAKER_PROBES),
            BreakerProbeOutcome::Drained
        );
        assert_eq!(
            rt_fast.published_routing(),
            PublishedRouting::Available,
            "shared breaker recovery through superseded handle must publish Available"
        );
        assert_eq!(
            rt_fast.published_state() & STALE_BIT,
            0,
            "shared breaker recovery must not mark runtime stale"
        );
        assert_eq!(
            obs.0.load(Ordering::SeqCst),
            1,
            "readiness observer must be notified of shared breaker recovery"
        );
    }

    #[test]
    fn dropping_pending_aggregate_transfers_skipped_summary_wakes() {
        #[derive(Debug, Default)]
        struct CountWaker(AtomicUsize);
        impl AvailableWaker for CountWaker {
            fn wake_available(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let rt_a = Arc::new(WorkerRuntime::new(
            "grpc://agg-a:30053",
            WorkerStatus::Ready,
        ));
        rt_a.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        let rt_b = Arc::new(WorkerRuntime::new(
            "grpc://agg-b:30054",
            WorkerStatus::NotReady,
        ));
        rt_b.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));

        let agg = Arc::new(AvailableAggregate::default());
        let hold_a = rt_a.lock_routing_summaries_for_test();
        let sum_a = PoolRoutingSummary::new_empty(
            1,
            DecodeMembers::from_workers(&[]),
            true,
            Box::default(),
        );
        let mut init_a = [0usize; SUMMARY_BUCKETS];
        if let Some((state, _)) = rt_a.attach_routing_summary(&sum_a) {
            init_a[state as usize] += 1;
        }
        sum_a.finish_initial(init_a, &[]);
        assert!(sum_a.set_available_gate(&agg, 1, true));
        assert!(agg.try_read_with_sequence().is_none());

        let sum_b = PoolRoutingSummary::new_empty(
            1,
            DecodeMembers::from_workers(&[]),
            true,
            Box::default(),
        );
        let mut init_b = [0usize; SUMMARY_BUCKETS];
        if let Some((state, _)) = rt_b.attach_routing_summary(&sum_b) {
            init_b[state as usize] += 1;
        }
        sum_b.finish_initial(init_b, &[]);
        assert!(sum_b.set_available_gate(&agg, 2, true));

        let waker = Arc::new(CountWaker::default());
        let dyn_waker: Arc<dyn AvailableWaker> = Arc::<CountWaker>::clone(&waker);
        assert!(sum_b.add_available_waker(&dyn_waker));

        // B becomes available while A's attachment keeps `agg` unreadable; B's wake parks on `agg`.
        rt_b.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        assert_eq!(waker.0.load(Ordering::SeqCst), 0);

        // Dropping the unrelated aggregate must deliver B's parked listener instead of losing it.
        drop(agg);
        assert_eq!(
            waker.0.load(Ordering::SeqCst),
            1,
            "dropping pending aggregate must deliver parked summary wakes"
        );
        drop(hold_a);
    }

    #[test]
    fn overlapping_mutations_across_ten_listeners_never_drop_wakes() {
        #[derive(Debug)]
        struct MutateOnceWaker {
            rt_other: Arc<WorkerRuntime>,
            agg: Arc<AvailableAggregate>,
            injected: AtomicBool,
            clean_reads: AtomicUsize,
        }
        impl AvailableWaker for MutateOnceWaker {
            fn wake_available(&self) {
                if !self.injected.swap(true, Ordering::SeqCst) {
                    let rt = Arc::clone(&self.rt_other);
                    thread::spawn(move || {
                        let _g = rt.begin_routing_mutation();
                    })
                    .join()
                    .expect("join mutator");
                    return;
                }
                if self.agg.try_read_with_sequence().is_some() {
                    self.clean_reads.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        let rt_a = Arc::new(WorkerRuntime::new(
            "grpc://ten-a:30055",
            WorkerStatus::NotReady,
        ));
        rt_a.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let rt_b = Arc::new(WorkerRuntime::new(
            "grpc://ten-b:30056",
            WorkerStatus::Ready,
        ));
        rt_b.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));

        let make = |rt: &Arc<WorkerRuntime>| {
            let sum = PoolRoutingSummary::new_empty(
                1,
                DecodeMembers::from_workers(&[]),
                true,
                Box::default(),
            );
            let mut init = [0usize; SUMMARY_BUCKETS];
            if let Some((state, _)) = rt.attach_routing_summary(&sum) {
                init[state as usize] += 1;
            }
            sum.finish_initial(init, &[]);
            sum
        };
        let sum_a = make(&rt_a);
        let sum_b = make(&rt_b);
        let agg = Arc::new(AvailableAggregate::default());
        assert!(sum_a.set_available_gate(&agg, 1, true));
        assert!(sum_b.set_available_gate(&agg, 2, true));

        let wakers: Vec<Arc<MutateOnceWaker>> = (0..10)
            .map(|_| {
                let w = Arc::new(MutateOnceWaker {
                    rt_other: Arc::clone(&rt_b),
                    agg: Arc::clone(&agg),
                    injected: AtomicBool::new(false),
                    clean_reads: AtomicUsize::new(0),
                });
                let dyn_w: Arc<dyn AvailableWaker> = Arc::<MutateOnceWaker>::clone(&w);
                assert!(sum_a.add_available_waker(&dyn_w));
                w
            })
            .collect();

        rt_a.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        for (idx, w) in wakers.iter().enumerate() {
            assert_eq!(
                w.clean_reads.load(Ordering::SeqCst),
                1,
                "listener {idx} missed its post-mutation wake"
            );
        }
    }

    #[test]
    fn tls_teardown_publish_guard_dispatches_wakes_after_unlocking_publish_lock() {
        use std::sync::mpsc;

        use crate::test_support::BasicWorkerBuilder;

        #[derive(Debug)]
        struct RelockPublishWaker {
            rt: Arc<WorkerRuntime>,
            hits: Arc<AtomicUsize>,
        }
        impl AvailableWaker for RelockPublishWaker {
            fn wake_available(&self) {
                let _publish = self.rt.publish_lock();
                self.hits.fetch_add(1, Ordering::SeqCst);
            }
        }

        let worker = Arc::new(
            BasicWorkerBuilder::new("grpc://tls-pub:30057")
                .status(WorkerStatus::NotReady)
                .build(),
        );
        let rt = worker.runtime_state().expect("rt");
        let summary = PoolRoutingSummary::from_workers_gated(&[Arc::clone(&worker) as _])
            .expect("gated summary");
        let hits = Arc::new(AtomicUsize::new(0));
        let waker = Arc::new(RelockPublishWaker {
            rt: Arc::clone(&rt),
            hits: Arc::clone(&hits),
        });
        let dyn_waker: Arc<dyn AvailableWaker> = Arc::<RelockPublishWaker>::clone(&waker);
        assert!(summary.add_available_waker(&dyn_waker));

        let (done_tx, done_rx) = mpsc::channel();
        let worker_bg = Arc::clone(&worker);
        let handle = thread::spawn(move || {
            struct OnExit(Option<(Arc<BasicWorker>, mpsc::Sender<()>)>);
            impl Drop for OnExit {
                fn drop(&mut self) {
                    if let Some((w, tx)) = self.0.take() {
                        w.set_status(WorkerStatus::Ready);
                        let _ = tx.send(());
                    }
                }
            }
            thread_local! {
                static EXIT_TRIGGER: RefCell<Option<OnExit>> = const { RefCell::new(None) };
            }
            EXIT_TRIGGER.with(|slot| *slot.borrow_mut() = Some(OnExit(Some((worker_bg, done_tx)))));
            // Touch `DEFERRED_AVAILABLE_WAKES` AFTER `EXIT_TRIGGER` so LIFO teardown destroys it first.
            drop(defer_available_wakes());
        });

        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("TLS-teardown PublishGuard wake must not deadlock on publish_lock");
        handle.join().expect("join teardown thread");
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn continuation_preserves_retries_past_budget_and_dispatches_sibling_wakes() {
        #[derive(Debug)]
        struct RepeatMutateWaker {
            rt_other: Arc<WorkerRuntime>,
            agg: Arc<AvailableAggregate>,
            remaining: AtomicUsize,
            clean_reads: AtomicUsize,
        }
        impl AvailableWaker for RepeatMutateWaker {
            fn wake_available(&self) {
                if self
                    .remaining
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                    .is_ok()
                {
                    let rt = Arc::clone(&self.rt_other);
                    thread::spawn(move || {
                        let _g = rt.begin_routing_mutation();
                    })
                    .join()
                    .expect("join mutator");
                    return;
                }
                if self.agg.try_read_with_sequence().is_some() {
                    self.clean_reads.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        #[derive(Debug, Default)]
        struct CountWaker(AtomicUsize);
        impl AvailableWaker for CountWaker {
            fn wake_available(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let rt_a = Arc::new(WorkerRuntime::new(
            "grpc://cont-a:30058",
            WorkerStatus::NotReady,
        ));
        rt_a.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let rt_b = Arc::new(WorkerRuntime::new(
            "grpc://cont-b:30059",
            WorkerStatus::Ready,
        ));
        rt_b.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));

        let make = |rt: &Arc<WorkerRuntime>| {
            let sum = PoolRoutingSummary::new_empty(
                1,
                DecodeMembers::from_workers(&[]),
                true,
                Box::default(),
            );
            let mut init = [0usize; SUMMARY_BUCKETS];
            if let Some((state, _)) = rt.attach_routing_summary(&sum) {
                init[state as usize] += 1;
            }
            sum.finish_initial(init, &[]);
            sum
        };
        let sum_a = make(&rt_a);
        let sum_b = make(&rt_b);
        let agg = Arc::new(AvailableAggregate::default());
        assert!(sum_a.set_available_gate(&agg, 1, true));
        assert!(sum_b.set_available_gate(&agg, 2, true));

        // Exhaust all 8 sync retries inside an isolating drain so continuation must spawn.
        let l1 = Arc::new(RepeatMutateWaker {
            rt_other: Arc::clone(&rt_b),
            agg: Arc::clone(&agg),
            remaining: AtomicUsize::new(usize::from(MAX_SYNC_WAKE_RETRIES) + 2),
            clean_reads: AtomicUsize::new(0),
        });
        let l1_dyn: Arc<dyn AvailableWaker> = Arc::<RepeatMutateWaker>::clone(&l1);
        assert!(sum_a.add_available_waker(&l1_dyn));
        {
            let _iso = defer_available_wakes_with(true);
            rt_a.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        }
        let deadline = time::Instant::now() + Duration::from_secs(2);
        while l1.clean_reads.load(Ordering::SeqCst) == 0 {
            assert!(
                time::Instant::now() < deadline,
                "spawned continuation did not finish post-budget retry"
            );
            tokio::task::yield_now().await;
        }

        // Draining sibling parked wakes during continuation rearm must deliver them, not clear them.
        let l2 = Arc::new(CountWaker::default());
        let l2_dyn: Arc<dyn AvailableWaker> = Arc::<CountWaker>::clone(&l2);
        agg.deferred_wakes.lock().push(Arc::downgrade(&l2_dyn));
        agg.has_deferred_wakes.store(true, Ordering::Release);
        let mut local_requeue = VecDeque::new();
        agg.rearm_if_unreadable(&l1_dyn, &mut local_requeue, 0);
        assert!(local_requeue.len() >= 2);
        dispatch_other_requeued_wakes(&l1_dyn, &mut local_requeue);
        assert_eq!(
            l2.0.load(Ordering::SeqCst),
            1,
            "sibling listener drained during continuation rearm must be dispatched"
        );
    }

    #[test]
    fn incoming_worker_discarded_breaker_cannot_publish_over_live_runtime() {
        use crate::{
            health::circuit_breaker::CircuitBreakerConfig, test_support::BasicWorkerBuilder,
        };

        let cb = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        };
        let old = Arc::new(
            BasicWorkerBuilder::new("grpc://discarded-cb:30060")
                .circuit_breaker_config(cb.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        old.record_outcome(500);
        let shared_rt = old.runtime_state().expect("shared_rt");
        assert!(shared_rt.is_published_breaker_open());

        let incoming = Arc::new(
            BasicWorkerBuilder::new("grpc://discarded-cb:30060")
                .circuit_breaker_config(cb)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let discarded_private_breaker = incoming.circuit_breaker.load_full();
        assert!(incoming.inherit_shared_state_from(old.as_ref()));

        // A probe that captured `shared_rt` and `incoming`'s private breaker must not publish Available.
        assert!(!shared_rt.publish_active_breaker_probe(&discarded_private_breaker, None));
        assert!(shared_rt.is_published_breaker_open());
        assert_eq!(shared_rt.published_state() & STALE_BIT, 0);
        assert!(!incoming.is_available());
    }

    #[test]
    fn non_inheriting_replacement_revokes_active_breaker_and_invalidates_summaries() {
        use crate::{
            health::circuit_breaker::CircuitBreakerConfig,
            registry::{RoutingSnapshot, WorkerRegistry},
            test_support::{without_overload_setter, BasicWorkerBuilder},
        };

        let cb = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        };
        let old_basic = Arc::new(
            BasicWorkerBuilder::new("grpc://no-inherit:30061")
                .circuit_breaker_config(cb)
                .status(WorkerStatus::Ready)
                .build(),
        );
        old_basic.record_outcome(500);
        let old_rt = old_basic.runtime_state().expect("old_rt");
        assert!(old_rt.is_published_breaker_open());

        let old_worker: Arc<dyn Worker> = Arc::<BasicWorker>::clone(&old_basic);
        let retained =
            PoolRoutingSummary::from_workers_gated(&[Arc::clone(&old_worker)]).expect("gated");

        let reg = WorkerRegistry::<RoutingSnapshot>::new();
        let id = reg.register(Arc::clone(&old_worker)).expect("register");
        let replacement = without_overload_setter(Arc::new(
            BasicWorkerBuilder::new("grpc://no-inherit:30061")
                .status(WorkerStatus::Ready)
                .build(),
        ));
        assert!(reg.replace(&id, replacement));

        assert!(retained.try_snapshot().is_none());
        assert_eq!(old_basic.probe_due_breaker(), DueBreakerProbe::Superseded);
        assert_eq!(
            retained.probe_due_breakers(MAX_SYNC_BREAKER_PROBES),
            BreakerProbeOutcome::Unprobeable
        );
        assert!(PoolRoutingSummary::from_workers_gated(&[old_worker]).is_none());
        assert_ne!(old_rt.published_routing(), PublishedRouting::Available);
    }

    #[test]
    fn dropping_last_aggregate_during_deferred_attach_does_not_deadlock() {
        #[derive(Debug)]
        struct ReenterMutationWaker {
            rt: Arc<WorkerRuntime>,
            hits: AtomicUsize,
        }
        impl AvailableWaker for ReenterMutationWaker {
            fn wake_available(&self) {
                drop(self.rt.begin_routing_mutation());
                self.hits.fetch_add(1, Ordering::SeqCst);
            }
        }

        let rt = Arc::new(WorkerRuntime::new(
            "grpc://agg-drop-lock:30062",
            WorkerStatus::Ready,
        ));
        rt.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));

        let sum = PoolRoutingSummary::new_empty(
            1,
            DecodeMembers::from_workers(&[]),
            true,
            Box::default(),
        );
        let agg = Arc::new(AvailableAggregate::default());
        assert!(sum.set_available_gate(&agg, 1, true));

        let waker = Arc::new(ReenterMutationWaker {
            rt: Arc::clone(&rt),
            hits: AtomicUsize::new(0),
        });
        let dyn_waker: Arc<dyn AvailableWaker> = Arc::<ReenterMutationWaker>::clone(&waker);
        agg.deferred_wakes.lock().push(Arc::downgrade(&dyn_waker));
        agg.has_deferred_wakes.store(true, Ordering::Release);

        // Hold `routing_summaries` while `end_gated_writes` runs; `WakeBatch` must keep `agg`
        // alive until after `routing_summaries` unlocks so `AvailableAggregate::drop` never runs
        // a reentrant listener under either lock.
        let mut batch = WakeBatch::default();
        let guard = rt.routing_summaries.lock();
        sum.end_gated_writes(0, 1, 0, 0, false, &mut batch);
        assert!(Arc::strong_count(&agg) >= 2);
        drop(agg);
        assert_eq!(waker.hits.load(Ordering::SeqCst), 0);
        rt.unlock_and_drain(guard, &mut batch);
        rt.dispatch_or_defer_wakes(batch);
        assert_eq!(waker.hits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn thread_teardown_gated_reentrant_listener_and_non_tokio_overflow_do_not_spin() {
        use std::sync::mpsc;

        #[derive(Debug)]
        struct GatedReentrantTeardown {
            rt: Arc<WorkerRuntime>,
            woke: AtomicUsize,
        }
        impl AvailableWaker for GatedReentrantTeardown {
            fn wake_available(&self) {
                drop(self.rt.begin_routing_mutation());
                self.woke.fetch_add(1, Ordering::SeqCst);
            }
        }
        struct TeardownPublish(Option<(Arc<WorkerRuntime>, mpsc::Sender<()>)>);
        impl Drop for TeardownPublish {
            fn drop(&mut self) {
                if let Some((rt, tx)) = self.0.take() {
                    rt.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
                    let _ = tx.send(());
                }
            }
        }
        thread_local! {
            static GATED_TEARDOWN: RefCell<TeardownPublish> = const { RefCell::new(TeardownPublish(None)) };
        }

        // 1. Gated ReenterOnTeardown with `LOCAL_AGG_EPOCH_STEPS` destroyed before teardown publish.
        let rt = Arc::new(WorkerRuntime::new(
            "grpc://teardown-gated:30063",
            WorkerStatus::NotReady,
        ));
        rt.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let sum = PoolRoutingSummary::new_empty(
            1,
            DecodeMembers::from_workers(&[]),
            true,
            Box::default(),
        );
        let mut init = [0usize; SUMMARY_BUCKETS];
        if let Some((state, _)) = rt.attach_routing_summary(&sum) {
            init[state as usize] += 1;
        }
        sum.finish_initial(init, &[]);
        let agg = Arc::new(AvailableAggregate::default());
        assert!(sum.set_available_gate(&agg, 1, true));
        let waker = Arc::new(GatedReentrantTeardown {
            rt: Arc::clone(&rt),
            woke: AtomicUsize::new(0),
        });
        let dyn_waker: Arc<dyn AvailableWaker> = Arc::<GatedReentrantTeardown>::clone(&waker);
        assert!(sum.add_available_waker(&dyn_waker));

        let (done_tx, done_rx) = mpsc::channel();
        let rt_bg = Arc::clone(&rt);
        let handle = thread::spawn(move || {
            GATED_TEARDOWN.with(|slot| slot.borrow_mut().0 = Some((Arc::clone(&rt_bg), done_tx)));
            // Initialize both wake TLS slots after `GATED_TEARDOWN` so LIFO teardown destroys them first.
            drop(rt_bg.begin_routing_mutation());
            drop(defer_available_wakes());
        });
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("gated teardown reentrant listener must not spin");
        handle.join().expect("join gated teardown thread");
        assert_eq!(waker.woke.load(Ordering::SeqCst), 1);

        // 2. Non-Tokio overflow retries hand off outside the caller's synchronous drain.
        #[derive(Debug)]
        struct NonTokioOverflowWaker {
            rt_other: Arc<WorkerRuntime>,
            agg: Arc<AvailableAggregate>,
            remaining: AtomicUsize,
            clean_tx: Mutex<Option<mpsc::Sender<()>>>,
        }
        impl AvailableWaker for NonTokioOverflowWaker {
            fn wake_available(&self) {
                if self
                    .remaining
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                    .is_ok()
                {
                    let rt = Arc::clone(&self.rt_other);
                    thread::spawn(move || {
                        let _g = rt.begin_routing_mutation();
                    })
                    .join()
                    .expect("join mutator");
                    return;
                }
                if self.agg.try_read_with_sequence().is_some() {
                    if let Some(tx) = self.clean_tx.lock().take() {
                        let _ = tx.send(());
                    }
                }
            }
        }

        let rt_a = Arc::new(WorkerRuntime::new(
            "grpc://overflow-a:30064",
            WorkerStatus::NotReady,
        ));
        rt_a.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let rt_b = Arc::new(WorkerRuntime::new(
            "grpc://overflow-b:30065",
            WorkerStatus::Ready,
        ));
        rt_b.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        let make = |r: &Arc<WorkerRuntime>| {
            let s = PoolRoutingSummary::new_empty(
                1,
                DecodeMembers::from_workers(&[]),
                true,
                Box::default(),
            );
            let mut i = [0usize; SUMMARY_BUCKETS];
            if let Some((st, _)) = r.attach_routing_summary(&s) {
                i[st as usize] += 1;
            }
            s.finish_initial(i, &[]);
            s
        };
        let sum_a = make(&rt_a);
        let sum_b = make(&rt_b);
        let agg2 = Arc::new(AvailableAggregate::default());
        assert!(sum_a.set_available_gate(&agg2, 1, true));
        assert!(sum_b.set_available_gate(&agg2, 2, true));

        let (clean_tx, clean_rx) = mpsc::channel();
        let overflow_waker = Arc::new(NonTokioOverflowWaker {
            rt_other: Arc::clone(&rt_b),
            agg: Arc::clone(&agg2),
            remaining: AtomicUsize::new(usize::from(MAX_SYNC_WAKE_RETRIES) + 2),
            clean_tx: Mutex::new(Some(clean_tx)),
        });
        let dyn_ov: Arc<dyn AvailableWaker> = Arc::<NonTokioOverflowWaker>::clone(&overflow_waker);
        assert!(sum_a.add_available_waker(&dyn_ov));

        rt_a.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        clean_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("non-Tokio overflow retry thread must deliver post-budget clean wake");
    }

    #[test]
    fn overflow_spawn_failure_preserves_and_coalesces_wakes_until_retry_succeeds() {
        use std::{io::Error, sync::mpsc};

        #[derive(Debug)]
        struct NotifyOnceWaker {
            hits: AtomicUsize,
            tx: Mutex<Option<mpsc::Sender<()>>>,
        }
        impl AvailableWaker for NotifyOnceWaker {
            fn wake_available(&self) {
                self.hits.fetch_add(1, Ordering::SeqCst);
                if let Some(tx) = self.tx.lock().take() {
                    let _ = tx.send(());
                }
            }
        }

        static TEST_STATE: OnceLock<OverflowWakeState> = OnceLock::new();
        let state = TEST_STATE.get_or_init(new_overflow_wake_state);

        let (tx, rx) = mpsc::channel();
        let waker = Arc::new(NotifyOnceWaker {
            hits: AtomicUsize::new(0),
            tx: Mutex::new(Some(tx)),
        });
        let dyn_waker: Arc<dyn AvailableWaker> = Arc::<NotifyOnceWaker>::clone(&waker);
        let agg = Arc::new(AvailableAggregate::default());

        assert!(enqueue_overflow_wake_on(
            state,
            Arc::clone(&dyn_waker),
            Arc::clone(&agg)
        ));
        assert!(enqueue_overflow_wake_on(
            state,
            Arc::clone(&dyn_waker),
            Arc::clone(&agg)
        ));
        try_start_overflow_wake_worker_with(state, || Err(Error::other("injected spawn failure")));
        {
            let q = state.queue.lock();
            let key = (Arc::as_ptr(&dyn_waker).addr(), Arc::as_ptr(&agg).addr());
            assert!(
                q.present.contains(&key),
                "transient spawn failure must preserve undelivered wake"
            );
            assert_eq!(
                q.pending.len(),
                1,
                "duplicate overflow enqueues must coalesce"
            );
            assert!(state.has_unspawned.load(Ordering::Acquire));
        }

        retry_unspawned_overflow_wakes_on(state);
        rx.recv_timeout(Duration::from_secs(5))
            .expect("preserved overflow wake must be delivered once spawn retry succeeds");
        assert!(waker.hits.load(Ordering::SeqCst) >= 1);
    }

    #[test]
    fn wrapper_around_saved_clone_after_config_change_revokes_active_breaker() {
        use crate::{
            health::circuit_breaker::CircuitBreakerConfig,
            registry::{RoutingSnapshot, WorkerRegistry},
            test_support::{without_overload_setter, BasicWorkerBuilder},
        };

        let cb_a = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        };
        let cb_b = CircuitBreakerConfig {
            failure_threshold: 2,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        };
        let old_basic = Arc::new(
            BasicWorkerBuilder::new("grpc://wrap-saved:30066")
                .circuit_breaker_config(cb_a)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let saved_clone: Arc<dyn Worker> = Arc::new((*old_basic).clone());
        let reg = WorkerRegistry::<RoutingSnapshot>::new();
        let id = reg
            .register(Arc::<BasicWorker>::clone(&old_basic))
            .expect("register");

        let next_basic = Arc::new(
            BasicWorkerBuilder::new("grpc://wrap-saved:30066")
                .circuit_breaker_config(cb_b)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let next_worker: Arc<dyn Worker> = Arc::<BasicWorker>::clone(&next_basic);
        assert!(reg.replace(&id, Arc::clone(&next_worker)));
        next_basic.record_outcome(500);
        next_basic.record_outcome(500);
        assert!(next_basic
            .runtime_state()
            .expect("rt")
            .is_published_breaker_open());

        let retained =
            PoolRoutingSummary::from_workers_gated(&[Arc::clone(&next_worker)]).expect("gated");
        assert!(reg.replace(&id, without_overload_setter(saved_clone)));

        assert!(retained.try_snapshot().is_none());
        assert_eq!(next_basic.probe_due_breaker(), DueBreakerProbe::Superseded);
        assert_eq!(
            retained.probe_due_breakers(MAX_SYNC_BREAKER_PROBES),
            BreakerProbeOutcome::Unprobeable
        );
        assert!(PoolRoutingSummary::from_workers_gated(&[next_worker]).is_none());
    }

    #[test]
    fn dropped_handle_summary_cannot_probe_different_config_replacement_breaker() {
        use crate::{
            health::circuit_breaker::CircuitBreakerConfig,
            registry::{RoutingSnapshot, WorkerRegistry},
            test_support::BasicWorkerBuilder,
        };

        let cb_fast = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        };
        let cb_other = CircuitBreakerConfig {
            failure_threshold: 2,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        };
        let old_fast = Arc::new(
            BasicWorkerBuilder::new("grpc://drop-race:30067")
                .circuit_breaker_config(cb_fast.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        old_fast.record_outcome(500);
        let rt = old_fast.runtime_state().expect("rt");
        assert!(rt.is_published_breaker_open());

        let reg = WorkerRegistry::<RoutingSnapshot>::new();
        let old_dyn: Arc<dyn Worker> = Arc::<BasicWorker>::clone(&old_fast);
        let id = reg.register(Arc::clone(&old_dyn)).expect("register");
        let summary = PoolRoutingSummary::from_workers_gated(&[Arc::clone(&old_dyn)]).expect("sum");
        let agg = Arc::new(AvailableAggregate::default());
        assert!(summary.set_available_gate(&agg, 1, true));

        let mid_fast = Arc::new(
            BasicWorkerBuilder::new("grpc://drop-race:30067")
                .circuit_breaker_config(cb_fast)
                .status(WorkerStatus::Ready)
                .build(),
        );
        assert!(reg.replace(&id, Arc::<BasicWorker>::clone(&mid_fast)));
        drop(old_dyn);
        drop(old_fast);

        let new_closed = Arc::new(
            BasicWorkerBuilder::new("grpc://drop-race:30067")
                .circuit_breaker_config(cb_other)
                .status(WorkerStatus::Ready)
                .build(),
        );
        // Simulate different-config swap installing its closed breaker before invalidating summaries.
        {
            let _publish = rt.publish_lock();
            mid_fast.superseded.store(true, Ordering::Release);
            rt.clear_active_worker();
            rt.set_active_breaker(new_closed.circuit_breaker.load_full());
        }

        let _ = summary.probe_due_breakers(MAX_SYNC_BREAKER_PROBES);
        assert!(rt.is_published_breaker_open());
        assert_eq!(agg.try_read_with_sequence().expect("agg").available, 0);
    }

    #[test]
    fn probe_due_breakers_reporting_after_dropped_handle_reports_successor_or_unprobeable() {
        use crate::{
            health::circuit_breaker::CircuitBreakerConfig,
            registry::{RoutingSnapshot, WorkerRegistry},
            test_support::BasicWorkerBuilder,
        };

        let cb_fast = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        };
        let old_fast = Arc::new(
            BasicWorkerBuilder::new("grpc://report-succ:30068")
                .circuit_breaker_config(cb_fast.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        old_fast.record_outcome(500);
        let reg = WorkerRegistry::<RoutingSnapshot>::new();
        let old_dyn: Arc<dyn Worker> = Arc::<BasicWorker>::clone(&old_fast);
        let id = reg.register(Arc::clone(&old_dyn)).expect("register");
        let summary = PoolRoutingSummary::from_workers_gated(&[Arc::clone(&old_dyn)]).expect("sum");

        let new_fast: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://report-succ:30068")
                .circuit_breaker_config(cb_fast.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        assert!(reg.replace(&id, Arc::clone(&new_fast)));
        drop(old_dyn);
        drop(old_fast);

        let mut transitioned = Vec::new();
        assert_eq!(
            summary.probe_due_breakers_reporting(MAX_SYNC_BREAKER_PROBES, &mut transitioned),
            BreakerProbeOutcome::Drained
        );
        assert_eq!(transitioned.len(), 1);
        assert!(Arc::ptr_eq(&transitioned[0], &new_fast));
        assert!(summary.try_snapshot().expect("snap").any_available());

        // Without a registered successor handle, reporting mode must fail closed before probing.
        let old_unreg: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://report-unreg:30069")
                .circuit_breaker_config(cb_fast.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        old_unreg.record_outcome(500);
        let summary2 =
            PoolRoutingSummary::from_workers_gated(&[Arc::clone(&old_unreg)]).expect("sum2");
        let new_unreg: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://report-unreg:30069")
                .circuit_breaker_config(cb_fast)
                .status(WorkerStatus::Ready)
                .build(),
        );
        assert!(new_unreg.inherit_shared_state_from(old_unreg.as_ref()));
        drop(old_unreg);

        let mut transitioned2 = Vec::new();
        assert_eq!(
            summary2.probe_due_breakers_reporting(MAX_SYNC_BREAKER_PROBES, &mut transitioned2),
            BreakerProbeOutcome::Unprobeable
        );
        assert!(transitioned2.is_empty());
        assert!(new_unreg
            .runtime_state()
            .expect("rt")
            .is_published_breaker_open());
    }

    #[test]
    fn real_overflow_spawn_failure_survives_unpolled_tokio_and_recovers_on_status_publish() {
        use std::sync::mpsc;

        use crate::test_support::BasicWorkerBuilder;

        struct OverflowTestGuard;
        impl Drop for OverflowTestGuard {
            fn drop(&mut self) {
                let _ = TEST_OVERFLOW_WAKES.try_with(|c| c.set(None));
                let _ = TEST_OVERFLOW_SPAWN_FAIL_BUDGET.try_with(|c| c.set(0));
            }
        }

        #[derive(Debug)]
        struct NonTokioOverflowWaker {
            rt_other: Arc<WorkerRuntime>,
            agg: Arc<AvailableAggregate>,
            remaining: AtomicUsize,
            clean_tx: Mutex<Option<mpsc::Sender<()>>>,
        }
        impl AvailableWaker for NonTokioOverflowWaker {
            fn wake_available(&self) {
                if self
                    .remaining
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                    .is_ok()
                {
                    let rt = Arc::clone(&self.rt_other);
                    thread::spawn(move || {
                        let _g = rt.begin_routing_mutation();
                    })
                    .join()
                    .expect("join mutator");
                    return;
                }
                if self.agg.try_read_with_sequence().is_some() {
                    if let Some(tx) = self.clean_tx.lock().take() {
                        let _ = tx.send(());
                    }
                }
            }
        }

        static STATE1: OnceLock<OverflowWakeState> = OnceLock::new();
        let state1 = STATE1.get_or_init(new_overflow_wake_state);
        let other_worker = BasicWorkerBuilder::new("grpc://ov-other:30072")
            .status(WorkerStatus::Ready)
            .build();
        let _guard = OverflowTestGuard;
        TEST_OVERFLOW_WAKES.with(|c| c.set(Some(state1)));
        TEST_OVERFLOW_SPAWN_FAIL_BUDGET.with(|c| c.set(usize::MAX));

        let rt_a = Arc::new(WorkerRuntime::new(
            "grpc://ov-real-a:30070",
            WorkerStatus::NotReady,
        ));
        rt_a.update_published_state_raw(|_| Some(PENDING_CODE), Some(false));
        let rt_b = Arc::new(WorkerRuntime::new(
            "grpc://ov-real-b:30071",
            WorkerStatus::Ready,
        ));
        rt_b.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        let make = |r: &Arc<WorkerRuntime>| {
            let s = PoolRoutingSummary::new_empty(
                1,
                DecodeMembers::from_workers(&[]),
                true,
                Box::default(),
            );
            let mut i = [0usize; SUMMARY_BUCKETS];
            if let Some((st, _)) = r.attach_routing_summary(&s) {
                i[st as usize] += 1;
            }
            s.finish_initial(i, &[]);
            s
        };
        let sum_a = make(&rt_a);
        let sum_b = make(&rt_b);
        let agg = Arc::new(AvailableAggregate::default());
        assert!(sum_a.set_available_gate(&agg, 1, true));
        assert!(sum_b.set_available_gate(&agg, 2, true));

        let (clean_tx, clean_rx) = mpsc::channel();
        let waker = Arc::new(NonTokioOverflowWaker {
            rt_other: Arc::clone(&rt_b),
            agg: Arc::clone(&agg),
            remaining: AtomicUsize::new(usize::from(MAX_SYNC_WAKE_RETRIES) + 2),
            clean_tx: Mutex::new(Some(clean_tx)),
        });
        let dyn_waker: Arc<dyn AvailableWaker> = Arc::<NonTokioOverflowWaker>::clone(&waker);
        assert!(sum_a.add_available_waker(&dyn_waker));

        // 1. Trigger real overflow; OS-thread spawn fails and preserves the wake.
        rt_a.update_published_state_raw(|_| Some(AVAILABLE_CODE), Some(true));
        assert!(state1.has_unspawned.load(Ordering::Acquire));
        assert_eq!(state1.queue.lock().pending.len(), 1);

        // 2. Entering an unpolled current_thread Tokio runtime must not hijack global native wakes.
        let unpolled = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("rt");
        {
            let _enter = unpolled.enter();
            other_worker.set_status(WorkerStatus::NotReady);
        }
        drop(unpolled);
        assert!(state1.has_unspawned.load(Ordering::Acquire));
        assert_eq!(state1.queue.lock().pending.len(), 1);

        // 3. Subsequent normal worker status publish retries via ReadinessNotifyDefer::drop.
        TEST_OVERFLOW_SPAWN_FAIL_BUDGET.with(|c| c.set(0));
        other_worker.set_status(WorkerStatus::Ready);
        clean_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("ReadinessNotifyDefer::drop must retry and deliver preserved overflow wake");

        // 4. Empty AvailableWakeDefer::drop early-return path also retries preserved wakes.
        #[derive(Debug)]
        struct SimpleTxWaker(Mutex<Option<mpsc::Sender<()>>>);
        impl AvailableWaker for SimpleTxWaker {
            fn wake_available(&self) {
                if let Some(tx) = self.0.lock().take() {
                    let _ = tx.send(());
                }
            }
        }
        static STATE2: OnceLock<OverflowWakeState> = OnceLock::new();
        let state2 = STATE2.get_or_init(new_overflow_wake_state);
        TEST_OVERFLOW_WAKES.with(|c| c.set(Some(state2)));
        TEST_OVERFLOW_SPAWN_FAIL_BUDGET.with(|c| c.set(usize::MAX));
        let (tx2, rx2) = mpsc::channel();
        let w2: Arc<dyn AvailableWaker> = Arc::new(SimpleTxWaker(Mutex::new(Some(tx2))));
        let agg2 = Arc::new(AvailableAggregate::default());
        assert!(enqueue_overflow_wake_on(state2, w2, agg2));
        try_start_overflow_wake_worker(state2);
        assert!(state2.has_unspawned.load(Ordering::Acquire));
        TEST_OVERFLOW_SPAWN_FAIL_BUDGET.with(|c| c.set(0));
        drop(defer_available_wakes());
        rx2.recv_timeout(Duration::from_secs(5))
            .expect("empty AvailableWakeDefer::drop must retry preserved overflow wake");

        // 5. Nonempty ReadinessNotifyDefer::drop retries a single spawn failure without a second publish.
        static STATE3: OnceLock<OverflowWakeState> = OnceLock::new();
        let state3 = STATE3.get_or_init(new_overflow_wake_state);
        TEST_OVERFLOW_WAKES.with(|c| c.set(Some(state3)));
        TEST_OVERFLOW_SPAWN_FAIL_BUDGET.with(|c| c.set(1));

        let worker_a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://ov-nonempty-a:30073")
                .status(WorkerStatus::NotReady)
                .build(),
        );
        let worker_b: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://ov-nonempty-b:30074")
                .status(WorkerStatus::Ready)
                .build(),
        );
        let sum_wa = PoolRoutingSummary::from_workers_gated(&[Arc::clone(&worker_a)]).expect("wa");
        let sum_wb = PoolRoutingSummary::from_workers_gated(&[Arc::clone(&worker_b)]).expect("wb");
        let agg3 = Arc::new(AvailableAggregate::default());
        assert!(sum_wa.set_available_gate(&agg3, 1, true));
        assert!(sum_wb.set_available_gate(&agg3, 2, true));

        let (tx3, rx3) = mpsc::channel();
        let w3 = Arc::new(NonTokioOverflowWaker {
            rt_other: worker_b.runtime_state().expect("rt_b"),
            agg: Arc::clone(&agg3),
            remaining: AtomicUsize::new(usize::from(MAX_SYNC_WAKE_RETRIES) + 2),
            clean_tx: Mutex::new(Some(tx3)),
        });
        let dyn_w3: Arc<dyn AvailableWaker> = Arc::<NonTokioOverflowWaker>::clone(&w3);
        assert!(sum_wa.add_available_waker(&dyn_w3));

        worker_a.set_status(WorkerStatus::Ready);
        rx3.recv_timeout(Duration::from_secs(5)).expect(
            "single set_status(Ready) must retry and deliver overflow wake on nonempty drain",
        );
    }

    #[test]
    fn abandoned_private_runtime_summary_cannot_recover_transferred_breaker() {
        use std::sync::Barrier;

        use crate::{
            health::circuit_breaker::CircuitBreakerConfig,
            registry::{RoutingSnapshot, WorkerRegistry},
            test_support::BasicWorkerBuilder,
        };

        let cb_old = CircuitBreakerConfig {
            failure_threshold: 2,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        };
        let cb_new = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        };

        // 1. Post-transfer probe on abandoned private runtime/summary must fail as superseded.
        let reg = WorkerRegistry::<RoutingSnapshot>::new();
        let old: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://xfer-post:30075")
                .circuit_breaker_config(cb_old.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        let id = reg.register(Arc::clone(&old)).expect("register");
        let incoming: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://xfer-post:30075")
                .circuit_breaker_config(cb_new.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        incoming.record_outcome(500);
        let private_rt = incoming.runtime_state().expect("private_rt");
        let private_summary =
            PoolRoutingSummary::from_workers_gated(&[Arc::clone(&incoming)]).expect("private_sum");
        assert!(private_rt.is_published_breaker_open());

        assert!(reg.replace(&id, Arc::clone(&incoming)));
        let shared_rt = incoming.runtime_state().expect("shared_rt");
        assert!(!Arc::ptr_eq(&private_rt, &shared_rt));
        assert!(private_summary.try_snapshot().is_none());
        assert_eq!(
            private_summary.probe_due_breakers(MAX_SYNC_BREAKER_PROBES),
            BreakerProbeOutcome::Unprobeable
        );
        assert!(shared_rt.is_published_breaker_open());

        // 2. In-flight probe paused at breaker transition must publish to live runtime, not private.
        let reg2 = WorkerRegistry::<RoutingSnapshot>::new();
        let old2: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://xfer-race:30076")
                .circuit_breaker_config(cb_old)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let id2 = reg2.register(Arc::clone(&old2)).expect("register2");
        let incoming2: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://xfer-race:30076")
                .circuit_breaker_config(cb_new)
                .status(WorkerStatus::Ready)
                .build(),
        );
        incoming2.record_outcome(500);
        let private_rt2 = incoming2.runtime_state().expect("private_rt2");
        let private_summary2 =
            PoolRoutingSummary::from_workers_gated(&[Arc::clone(&incoming2)]).expect("priv_sum2");

        let hit = Arc::new(Barrier::new(2));
        let rel = Arc::new(Barrier::new(2));
        thread_local! {
            static XFER_PAUSE: RefCell<Option<(Arc<Barrier>, Arc<Barrier>)>> =
                const { RefCell::new(None) };
        }
        let (h_bg, r_bg) = (Arc::clone(&hit), Arc::clone(&rel));
        let sum_bg = Arc::clone(&private_summary2);
        let prober = thread::spawn(move || {
            XFER_PAUSE.with(|p| *p.borrow_mut() = Some((h_bg, r_bg)));
            SUMMARY_HOOK.set(Some(|pt| {
                if pt == 16 {
                    XFER_PAUSE.with(|p| {
                        if let Some((h, r)) = p.borrow_mut().take() {
                            h.wait();
                            r.wait();
                        }
                    });
                }
            }));
            let outcome = sum_bg.probe_due_breakers(MAX_SYNC_BREAKER_PROBES);
            SUMMARY_HOOK.set(None);
            outcome
        });
        hit.wait();
        assert!(reg2.replace(&id2, Arc::clone(&incoming2)));
        let shared_rt2 = incoming2.runtime_state().expect("shared_rt2");
        assert!(shared_rt2.is_published_breaker_open());
        rel.wait();
        let _ = prober.join().expect("join prober");

        assert_ne!(private_rt2.published_routing(), PublishedRouting::Available);
        assert_eq!(shared_rt2.published_routing(), PublishedRouting::Available);
    }

    #[test]
    fn probe_due_breakers_reporting_paused_at_breaker_returns_final_replacement() {
        use std::sync::Barrier;

        use crate::{
            health::circuit_breaker::CircuitBreakerConfig,
            registry::{RoutingSnapshot, WorkerRegistry},
            test_support::BasicWorkerBuilder,
        };

        let cb_fast = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        };
        let old_fast: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://rep-race:30077")
                .circuit_breaker_config(cb_fast.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        old_fast.record_outcome(500);
        let reg = WorkerRegistry::<RoutingSnapshot>::new();
        let id = reg.register(Arc::clone(&old_fast)).expect("register");
        let summary = PoolRoutingSummary::from_workers_gated(&[Arc::clone(&old_fast)]).expect("s");

        let new_fast: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://rep-race:30077")
                .circuit_breaker_config(cb_fast.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        assert!(reg.replace(&id, Arc::clone(&new_fast)));
        drop(old_fast);

        let final_fast: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://rep-race:30077")
                .circuit_breaker_config(cb_fast)
                .status(WorkerStatus::Ready)
                .build(),
        );

        let hit = Arc::new(Barrier::new(2));
        let rel = Arc::new(Barrier::new(2));
        thread_local! {
            static REP_PAUSE: RefCell<Option<(Arc<Barrier>, Arc<Barrier>)>> =
                const { RefCell::new(None) };
        }
        let (h_bg, r_bg) = (Arc::clone(&hit), Arc::clone(&rel));
        let sum_bg = Arc::clone(&summary);
        let prober = thread::spawn(move || {
            REP_PAUSE.with(|p| *p.borrow_mut() = Some((h_bg, r_bg)));
            SUMMARY_HOOK.set(Some(|pt| {
                if pt == 16 {
                    REP_PAUSE.with(|p| {
                        if let Some((h, r)) = p.borrow_mut().take() {
                            h.wait();
                            r.wait();
                        }
                    });
                }
            }));
            let mut transitioned = Vec::new();
            let outcome =
                sum_bg.probe_due_breakers_reporting(MAX_SYNC_BREAKER_PROBES, &mut transitioned);
            SUMMARY_HOOK.set(None);
            (outcome, transitioned)
        });
        hit.wait();
        assert!(reg.replace(&id, Arc::clone(&final_fast)));
        drop(new_fast);
        rel.wait();

        let (outcome, transitioned) = prober.join().expect("join prober");
        assert_eq!(outcome, BreakerProbeOutcome::Drained);
        assert_eq!(transitioned.len(), 1);
        assert!(
            Arc::ptr_eq(&transitioned[0], &final_fast),
            "reporting probe must return the final live replacement"
        );
        assert!(summary.try_snapshot().expect("snap").any_available());
    }
}
