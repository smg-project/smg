use std::{
    collections::{btree_map::Entry, BTreeMap, HashMap},
    fmt,
    num::NonZeroU16,
    str::FromStr,
    sync::{
        atomic::{fence, AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering},
        Arc, Weak,
    },
};

use arc_swap::ArcSwapOption;
use parking_lot::{Mutex, MutexGuard};
use tokio::sync::watch;

use crate::{sync_barrier::SyncBox, worker::WorkerLoadResponse};

/// The order matches the servicer's load report, so the label and `GetLoads` agree.
pub const WINDOW_LABELS: [&str; 2] = ["max_num_seqs", "max_running_requests"];

/// The running window `labels` name: the first label of [`WINDOW_LABELS`]
/// that holds a count above zero. Whoever builds a worker's metadata reads
/// it here once, into `WorkerMetadata::running_window`.
pub fn running_window(labels: &HashMap<String, String>, worker: &str) -> Option<u16> {
    first_count(labels, &WINDOW_LABELS, Some(worker)).map(saturated)
}

/// The first count above zero among `family`'s labels; with a `worker` to name, warns of each skip.
pub(crate) fn first_count<N: FromStr + PartialOrd + From<u8>>(
    labels: &HashMap<String, String>,
    family: &[&str],
    worker: Option<&str>,
) -> Option<N> {
    family.iter().find_map(|label| {
        let value = labels.get(*label)?;
        let window = value.parse::<N>().ok().filter(|n| *n > N::from(0));
        if let (None, Some(worker)) = (&window, worker) {
            tracing::warn!(
                %worker,
                %label,
                value = %value.chars().take(32).collect::<String>(),
                bytes = value.len(),
                "skipped a window label with no count"
            );
        }
        window
    })
}

/// Running-window capacity bound across paired decode workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeWindowBound {
    /// No bound can be stated: a paired decode states no running window, cannot be tracked, or
    /// has a move in flight.
    Unbounded,
    /// Every paired decode reports a running window; this is the widest.
    Bounded(u16),
}

impl DecodeWindowBound {
    /// Widest reported running window, or `None` when any paired decode is unbounded.
    pub const fn bounded(self) -> Option<u16> {
        match self {
            Self::Unbounded => None,
            Self::Bounded(window) => Some(window),
        }
    }
}

const UNBOUNDED_PACKED: u32 = u32::MAX;
const IN_FLIGHT_MASK: u64 = (1 << 20) - 1;
const EPOCH_STEP: u64 = 1 << 20;

#[derive(Debug)]
struct StackNode<T> {
    item: T,
    next: Option<Arc<Self>>,
}

impl<T> Drop for StackNode<T> {
    fn drop(&mut self) {
        let mut next = self.next.take();
        while let Some(node) = next {
            next = Arc::into_inner(node).and_then(|mut n| n.next.take());
        }
    }
}

#[derive(Debug)]
struct PendingStack<T> {
    has_items: AtomicBool,
    head: SyncBox<ArcSwapOption<StackNode<T>>>,
}

impl<T: Send + Sync + 'static> Default for PendingStack<T> {
    fn default() -> Self {
        Self {
            has_items: AtomicBool::new(false),
            head: SyncBox::new(ArcSwapOption::empty()),
        }
    }
}

impl<T: Clone> PendingStack<T> {
    fn push(&self, item: T) {
        self.head.rcu(|head| {
            Some(Arc::new(StackNode {
                item: item.clone(),
                next: head.as_ref().cloned(),
            }))
        });
        self.has_items.swap(true, Ordering::Release);
        fence(Ordering::SeqCst);
    }

    /// Every holder of the paired mutex must release it through this method, or a pushed item can
    /// be stranded.
    fn unlock_and_drain<'a, G>(
        &self,
        mutex: &'a Mutex<G>,
        mut guard: MutexGuard<'a, G>,
        mut step: impl FnMut(&mut G, &T) -> usize,
        mut after: impl FnMut(&mut G, usize),
    ) {
        loop {
            let mut count = 0usize;
            if self.has_items.load(Ordering::Relaxed) {
                self.has_items.swap(false, Ordering::Acquire);
                let mut current = self.head.swap(None);
                while let Some(node) = current {
                    count += step(&mut guard, &node.item);
                    current = node.next.as_ref().cloned();
                }
            }
            after(&mut guard, count);
            drop(guard);
            fence(Ordering::SeqCst);
            if !self.has_items.load(Ordering::Relaxed) {
                return;
            }
            let Some(next) = mutex.try_lock() else {
                return;
            };
            guard = next;
        }
    }
}

#[derive(Debug, Default)]
struct WindowCounts {
    fixed_max: Option<u16>,
    unreported: isize,
    dynamic: BTreeMap<u16, isize>,
}

impl WindowCounts {
    fn adjust(&mut self, window: u16, delta: isize) {
        if window == 0 {
            self.unreported += delta;
        } else if let Entry::Occupied(mut e) = self.dynamic.entry(window) {
            *e.get_mut() += delta;
            if *e.get() == 0 {
                e.remove();
            }
        } else {
            self.dynamic.insert(window, delta);
        }
    }

    fn apply(&mut self, prev: Option<u16>, next: u16) {
        if let Some(prev) = prev {
            self.adjust(prev, -1);
        }
        self.adjust(next, 1);
    }

    fn packed(&self) -> u32 {
        let Some(fixed_max) = self.fixed_max.filter(|_| self.unreported <= 0) else {
            return UNBOUNDED_PACKED;
        };
        let dyn_max = self
            .dynamic
            .iter()
            .rev()
            .find_map(|(&w, &c)| (c > 0).then_some(w))
            .unwrap_or(0);
        u32::from(fixed_max.max(dyn_max))
    }
}

#[derive(Debug)]
pub(crate) struct DecodeWindowBucket {
    packed: AtomicU32,
    // Low 20 bits count active writers and pending initializations; upper bits are a monotonic epoch.
    seq: AtomicU64,
    state: Mutex<WindowCounts>,
    pending_deltas: PendingStack<(Option<u16>, u16, bool)>,
}

impl DecodeWindowBucket {
    pub(crate) fn new(fixed_max: Option<u16>) -> Arc<Self> {
        Arc::new(Self {
            packed: AtomicU32::new(fixed_max.map_or(UNBOUNDED_PACKED, u32::from)),
            seq: AtomicU64::new(0),
            state: Mutex::new(WindowCounts {
                fixed_max,
                ..Default::default()
            }),
            pending_deltas: PendingStack::default(),
        })
    }

    fn unlock_and_drain<'a>(&'a self, guard: MutexGuard<'a, WindowCounts>) {
        self.pending_deltas.unlock_and_drain(
            &self.state,
            guard,
            |state, &(prev, next, finish_init)| {
                state.apply(prev, next);
                usize::from(finish_init)
            },
            |state, finished| {
                self.packed.store(state.packed(), Ordering::Release);
                if finished > 0 {
                    self.seq.fetch_sub(finished as u64, Ordering::Release);
                }
            },
        );
    }

    pub(crate) fn apply_delta_nonblocking(&self, prev: Option<u16>, next: u16, finish_init: bool) {
        if let Some(mut guard) = self.state.try_lock() {
            guard.apply(prev, next);
            self.packed.store(guard.packed(), Ordering::Release);
            if finish_init {
                self.seq.fetch_sub(1, Ordering::Release);
            }
            self.unlock_and_drain(guard);
            return;
        }
        self.pending_deltas.push((prev, next, finish_init));
        if let Some(guard) = self.state.try_lock() {
            self.unlock_and_drain(guard);
        }
    }

    pub(crate) fn record_move(&self, prev: u16, next: u16) {
        let mut guard = self.state.lock();
        guard.apply(Some(prev), next);
        self.unlock_and_drain(guard);
    }

    pub(crate) fn read_sample(&self) -> Option<(u64, DecodeWindowBound)> {
        let seq = self.seq.load(Ordering::Acquire);
        if seq & IN_FLIGHT_MASK != 0 {
            return None;
        }
        let packed = self.packed.load(Ordering::Acquire);
        #[cfg(test)]
        tests::run_after_packed_hook();
        let bound = match packed {
            UNBOUNDED_PACKED => DecodeWindowBound::Unbounded,
            window => DecodeWindowBound::Bounded(window as u16),
        };
        Some((seq, bound))
    }

    pub(crate) fn seq_unchanged(&self, before: u64) -> bool {
        self.seq.load(Ordering::Relaxed) == before
    }

    pub(crate) fn bound(&self) -> DecodeWindowBound {
        let Some((before, bound)) = self.read_sample() else {
            return DecodeWindowBound::Unbounded;
        };
        fence(Ordering::SeqCst);
        if self.seq_unchanged(before) {
            bound
        } else {
            DecodeWindowBound::Unbounded
        }
    }
}

/// Read-only view of a worker's live [`ReportedWindow`].
#[derive(Clone, Copy, Debug)]
pub struct WindowSource<'a>(&'a ReportedWindow);

impl<'a> WindowSource<'a> {
    /// Current reported running window, or `None` while unreported.
    pub fn get(self) -> Option<u16> {
        self.0.get()
    }

    /// Receiver told of each later move, with the window it moved to.
    pub fn moves(self) -> watch::Receiver<u16> {
        self.0.moves()
    }

    pub(crate) fn record(self, load: &WorkerLoadResponse) {
        self.0.record(load);
    }

    /// Originating term of the latest term-fenced window write (`0` if unfenced).
    pub fn term(self) -> u64 {
        self.0.term.load(Ordering::Acquire)
    }

    /// Keep `load`'s running window under `term`, rejecting writes older than the latest term.
    pub fn record_for_term(self, load: &WorkerLoadResponse, term: u64) {
        if let Some(w) = stated_window(load).filter(|_| term > 0) {
            self.0.set_term(w, term);
        }
    }

    pub(crate) fn attach(self, bucket: &Arc<DecodeWindowBucket>) {
        self.0.attach(bucket);
    }
}

/// The running window a worker's newest complete load record states (fenced by leader term once
/// recorded with one). Each worker holds its own: a replacement at the same URL starts with none.
///
/// A record moves the window with no registry event, so each move is also sent on a watch for
/// whoever derived a value from the window before it. Requests read the atomic without locking.
pub struct ReportedWindow {
    window: AtomicU16,
    term: AtomicU64,
    moves: watch::Sender<u16>,
    // Lock order: `observers` before any `DecodeWindowBucket::state`.
    observers: Mutex<Vec<Weak<DecodeWindowBucket>>>,
    pending_observers: PendingStack<Weak<DecodeWindowBucket>>,
}

impl fmt::Debug for ReportedWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReportedWindow")
            .field("window", &self.get())
            .finish_non_exhaustive()
    }
}

impl ReportedWindow {
    fn new(window: u16) -> Self {
        Self {
            window: AtomicU16::new(window),
            term: AtomicU64::new(0),
            moves: watch::Sender::new(window),
            observers: Mutex::new(Vec::new()),
            pending_observers: PendingStack::default(),
        }
    }

    /// Read-only view of this window for [`crate::identity::basic::Worker::reported_window`].
    pub fn source(&self) -> WindowSource<'_> {
        WindowSource(self)
    }

    /// Current reported running window, or `None` while unreported.
    pub fn get(&self) -> Option<u16> {
        NonZeroU16::new(self.window.load(Ordering::Relaxed)).map(NonZeroU16::get)
    }

    fn unlock_and_drain<'a>(&'a self, guard: MutexGuard<'a, Vec<Weak<DecodeWindowBucket>>>) {
        self.pending_observers.unlock_and_drain(
            &self.observers,
            guard,
            |observers, weak| {
                if let Some(bucket) = weak.upgrade() {
                    observers.push(weak.clone());
                    let current = self.window.load(Ordering::Relaxed);
                    bucket.apply_delta_nonblocking(None, current, true);
                }
                0
            },
            |_, _| {},
        );
    }

    pub(crate) fn attach(&self, bucket: &Arc<DecodeWindowBucket>) {
        bucket.seq.fetch_add(EPOCH_STEP + 1, Ordering::AcqRel);
        if let Some(mut guard) = self.observers.try_lock() {
            let current = self.window.load(Ordering::Relaxed);
            guard.retain(|weak| weak.strong_count() > 0);
            guard.push(Arc::downgrade(bucket));
            self.unlock_and_drain(guard);
            bucket.apply_delta_nonblocking(None, current, true);
            return;
        }
        self.pending_observers.push(Arc::downgrade(bucket));
        if let Some(guard) = self.observers.try_lock() {
            self.unlock_and_drain(guard);
        }
    }

    /// Set the reported running window (`0` marks it unreported) and notify observers.
    /// Ignored once a term-fenced write has landed.
    pub fn set(&self, window: u16) {
        self.set_term(window, 0);
    }

    fn set_term(&self, window: u16, term: u64) {
        let current = self.term.load(Ordering::Acquire);
        if term < current || (term == current && self.window.load(Ordering::Acquire) == window) {
            return;
        }
        let mut observers = self.observers.lock();
        if term < self.term.load(Ordering::Acquire) {
            return self.unlock_and_drain(observers);
        }
        let prev = self.window.load(Ordering::Relaxed);
        if prev == window {
            self.term.fetch_max(term, Ordering::Release);
            return self.unlock_and_drain(observers);
        }
        let mut live = Vec::new();
        observers.retain(|weak| match weak.upgrade() {
            Some(bucket) => {
                bucket.seq.fetch_add(EPOCH_STEP + 1, Ordering::SeqCst);
                live.push(bucket);
                true
            }
            None => false,
        });
        self.window.store(window, Ordering::SeqCst);
        for bucket in &live {
            bucket.record_move(prev, window);
            bucket.seq.fetch_sub(1, Ordering::Release);
        }
        self.moves.send_replace(window);
        self.term.fetch_max(term, Ordering::Release);
        self.unlock_and_drain(observers);
    }

    /// Keep the window `load` states; a record that states none leaves the window kept before.
    /// Ignored once a term-fenced write has landed.
    pub fn record(&self, load: &WorkerLoadResponse) {
        if let Some(window) = stated_window(load) {
            self.set(window);
        }
    }

    /// A receiver told of each later move, with the window it moved to.
    pub fn moves(&self) -> watch::Receiver<u16> {
        self.moves.subscribe()
    }
}

impl Default for ReportedWindow {
    fn default() -> Self {
        Self::new(0)
    }
}

/// What a load report states about a worker's running window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatedWindow {
    /// Every rank is present and current, and every rank states a positive window.
    Known(u32),
    /// Every rank is present and current, and no rank states a positive window.
    None,
    /// Ranks are missing or excluded, or positive and non-positive windows are mixed.
    Incomplete,
}

/// Incremental folder for [`stated_running_window`] so callers that already
/// walk a report's ranks do not make a second pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct WindowAccumulator {
    sum: u64,
    any_positive: bool,
    any_unknown: bool,
}

impl WindowAccumulator {
    /// Fold one non-excluded rank's `max_running_requests` field.
    #[inline]
    pub fn push(&mut self, max_running_requests: i32) {
        if let Some(window) = u64::try_from(max_running_requests).ok().filter(|&n| n > 0) {
            self.any_positive = true;
            self.sum = self.sum.saturating_add(window);
        } else {
            self.any_unknown = true;
        }
    }

    /// Finish classifying the window after folding every rank of a complete report.
    #[inline]
    pub fn finish(self) -> StatedWindow {
        match (self.any_positive, self.any_unknown) {
            (true, false) => StatedWindow::Known(u32::try_from(self.sum).unwrap_or(u32::MAX)),
            (false, true) => StatedWindow::None,
            _ => StatedWindow::Incomplete,
        }
    }
}

/// Classify the running window `load` states across its ranks.
pub fn stated_running_window(load: &WorkerLoadResponse) -> StatedWindow {
    if !load.lists_every_rank() {
        return StatedWindow::Incomplete;
    }
    let mut acc = WindowAccumulator::default();
    for rank in &load.loads {
        if rank.verdict_excluded {
            return StatedWindow::Incomplete;
        }
        acc.push(rank.max_running_requests);
    }
    acc.finish()
}

/// The sum of the ranks' windows, when `load` lists every rank and each rank
/// is current and states one: a zero or excluded rank means no sum is whole.
fn stated_window(load: &WorkerLoadResponse) -> Option<u16> {
    match stated_running_window(load) {
        StatedWindow::Known(window) => Some(saturated(u64::from(window))),
        StatedWindow::None | StatedWindow::Incomplete => None,
    }
}

impl Clone for ReportedWindow {
    fn clone(&self) -> Self {
        Self::new(self.window.load(Ordering::Relaxed))
    }
}

/// A window wider than a u16 saturates: it is the widest the gate and the capacity sum can use, not
/// no window at all.
fn saturated(window: u64) -> u16 {
    u16::try_from(window).unwrap_or(u16::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::SchedulerLoadSnapshot;

    fn record(windows: &[i32], ranks: i32) -> WorkerLoadResponse {
        WorkerLoadResponse {
            dp_rank_count: ranks,
            loads: windows
                .iter()
                .map(|&max_running_requests| SchedulerLoadSnapshot {
                    max_running_requests,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn a_record_states_a_window_only_when_every_rank_states_one() {
        for (windows, ranks, stated) in [
            (&[4, 4][..], 2, Some(8)),
            (&[4], 1, Some(4)),
            (&[], 0, None),
            (&[4], 2, None),
            (&[4, 0], 2, None),
            (&[0, 0], 2, None),
            (&[4, -1], 2, None),
            (&[70_000], 1, Some(u16::MAX)),
        ] {
            assert_eq!(
                stated_window(&record(windows, ranks)),
                stated,
                "{windows:?} of {ranks} ranks"
            );
        }
        let mut excluded = record(&[4, 4], 2);
        excluded.loads[1].verdict_excluded = true;
        assert_eq!(stated_window(&excluded), None);
    }

    #[test]
    fn only_a_record_that_moves_the_window_tells_its_receivers() {
        let window = ReportedWindow::default();
        let mut moves = window.moves();
        for (windows, moved) in [
            (&[4, 4][..], Some(8)),
            (&[4, 4][..], None),
            (&[4, 0][..], None),
            (&[2, 2][..], Some(4)),
        ] {
            window.record(&record(windows, 2));
            let told = moves.has_changed().expect("the window is alive");
            assert_eq!(
                told.then(|| *moves.borrow_and_update()),
                moved,
                "{windows:?}"
            );
        }
    }

    #[test]
    fn a_record_that_states_no_window_keeps_the_window_kept_before() {
        let window = ReportedWindow::default();
        window.record(&record(&[4, 4], 2));
        window.record(&record(&[4, 0], 2));
        assert_eq!(window.get(), Some(8));
    }

    #[test]
    fn a_verdict_excluded_rank_states_no_window() {
        let mut excluded = record(&[4, 4], 2);
        excluded.loads[0].verdict_excluded = true;
        assert_eq!(stated_window(&excluded), None);
        assert_eq!(stated_running_window(&excluded), StatedWindow::Incomplete);

        let mut excluded_zero = record(&[0, 0], 2);
        excluded_zero.loads[0].verdict_excluded = true;
        assert_eq!(
            stated_running_window(&excluded_zero),
            StatedWindow::Incomplete
        );
    }

    #[test]
    fn stated_running_window_distinguishes_known_none_and_incomplete() {
        for (windows, ranks, expected) in [
            (&[4, 4][..], 2, StatedWindow::Known(8)),
            (&[70_000], 1, StatedWindow::Known(70_000)),
            (&[0, 0], 2, StatedWindow::None),
            (&[0], 1, StatedWindow::None),
            (&[-1, 0], 2, StatedWindow::None),
            (&[4, 0], 2, StatedWindow::Incomplete),
            (&[4, -1], 2, StatedWindow::Incomplete),
            (&[4], 2, StatedWindow::Incomplete),
            (&[], 0, StatedWindow::Incomplete),
        ] {
            assert_eq!(
                stated_running_window(&record(windows, ranks)),
                expected,
                "{windows:?} of {ranks} ranks"
            );
        }
    }

    #[test]
    fn decode_window_bucket_tracks_unreported_counts_and_max_across_moves() {
        let a = ReportedWindow::default();
        let b = ReportedWindow::default();
        let bucket = DecodeWindowBucket::new(Some(4));
        a.attach(&bucket);
        b.attach(&bucket);
        assert_eq!(bucket.bound(), DecodeWindowBound::Unbounded);

        a.record(&record(&[8], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Unbounded);

        b.record(&record(&[8], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(8));

        a.record(&record(&[2], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(8));

        b.record(&record(&[6], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(6));

        b.record(&record(&[2], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(4));

        drop(bucket);
        a.record(&record(&[12], 1));
        assert!(a.observers.lock().is_empty());
    }

    #[test]
    fn fixed_unbounded_bucket_stays_unbounded_after_reported_move() {
        let w = ReportedWindow::default();
        let bucket = DecodeWindowBucket::new(None);
        w.attach(&bucket);
        w.record(&record(&[8], 1));
        assert_eq!(bucket.bound(), DecodeWindowBound::Unbounded);
    }

    #[test]
    fn attach_does_not_block_while_observers_lock_is_held() {
        use std::{sync::mpsc, time::Duration};

        struct UnlockGuard<'a>(
            &'a ReportedWindow,
            Option<MutexGuard<'a, Vec<Weak<DecodeWindowBucket>>>>,
        );
        impl Drop for UnlockGuard<'_> {
            fn drop(&mut self) {
                if let Some(guard) = self.1.take() {
                    self.0.unlock_and_drain(guard);
                }
            }
        }

        let w = Arc::new(ReportedWindow::default());
        w.record(&record(&[8], 1));
        let bucket = DecodeWindowBucket::new(Some(4));
        let guard = UnlockGuard(&w, Some(w.observers.lock()));
        let (tx, rx) = mpsc::channel();
        let w_bg = Arc::clone(&w);
        let b_bg = Arc::clone(&bucket);
        let handle = std::thread::spawn(move || {
            w_bg.attach(&b_bg);
            let _ = tx.send(());
        });
        let finished = rx.recv_timeout(Duration::from_secs(5)).is_ok();
        let bound_while_locked = bucket.bound();
        drop(guard);
        handle.join().expect("attach thread");
        assert!(finished, "attach blocked while observers lock was held");
        assert_eq!(bound_while_locked, DecodeWindowBound::Unbounded);
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(8));
    }

    #[test]
    fn pending_deltas_do_not_block_while_bucket_state_is_held() {
        use std::{sync::mpsc, time::Duration};

        struct StateGuard<'a>(&'a DecodeWindowBucket, Option<MutexGuard<'a, WindowCounts>>);
        impl Drop for StateGuard<'_> {
            fn drop(&mut self) {
                if let Some(guard) = self.1.take() {
                    self.0.unlock_and_drain(guard);
                }
            }
        }

        let bucket = DecodeWindowBucket::new(Some(4));
        bucket.seq.fetch_add(EPOCH_STEP + 1, Ordering::AcqRel);
        let guard = StateGuard(&bucket, Some(bucket.state.lock()));
        let (tx, rx) = mpsc::channel();
        let b_bg = Arc::clone(&bucket);
        let handle = std::thread::spawn(move || {
            b_bg.apply_delta_nonblocking(None, 10, true);
            let _ = tx.send(());
        });
        let finished = rx.recv_timeout(Duration::from_secs(5)).is_ok();
        let bound_while_locked = bucket.bound();
        drop(guard);
        handle.join().expect("delta thread");
        assert!(finished, "apply_delta_nonblocking blocked on bucket state");
        assert_eq!(bound_while_locked, DecodeWindowBound::Unbounded);
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(10));
    }

    #[test]
    fn widening_report_does_not_expose_stale_narrow_bound_while_watch_borrow_blocks() {
        use std::time::{Duration, Instant};

        let w = Arc::new(ReportedWindow::default());
        w.record(&record(&[4], 1));
        let bucket = DecodeWindowBucket::new(Some(2));
        w.attach(&bucket);
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(4));

        let rx = w.moves();
        let held = rx.borrow();
        let w_bg = Arc::clone(&w);
        let handle = std::thread::spawn(move || {
            w_bg.record(&record(&[8], 1));
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while w.get() != Some(8) && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let observed_window = w.get();
        let observed_bound = bucket.bound();
        drop(held);
        handle.join().expect("record thread");
        assert_eq!(observed_window, Some(8));
        assert_ne!(
            observed_bound,
            DecodeWindowBound::Bounded(4),
            "widening report exposed worker window 8 while bucket still read stale 4"
        );
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(8));
    }

    thread_local! {
        static AFTER_PACKED_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::RefCell::new(None) };
    }

    pub(super) fn run_after_packed_hook() {
        if let Some(hook) = AFTER_PACKED_HOOK.with(|cell| cell.borrow_mut().take()) {
            hook();
        }
    }

    #[test]
    fn bound_rejects_torn_read_when_concurrent_moves_complete_between_checks() {
        let a = Arc::new(ReportedWindow::default());
        let b = Arc::new(ReportedWindow::default());
        a.record(&record(&[4], 1));
        b.record(&record(&[4], 1));
        let bucket = DecodeWindowBucket::new(Some(2));
        a.attach(&bucket);
        b.attach(&bucket);
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(4));

        let a_hook = Arc::clone(&a);
        AFTER_PACKED_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                a_hook.record(&record(&[8], 1));
            }));
        });
        assert_eq!(
            bucket.bound(),
            DecodeWindowBound::Unbounded,
            "bound must reject a packed read when a concurrent move completes before the second check"
        );
        assert_eq!(bucket.bound(), DecodeWindowBound::Bounded(8));
    }

    #[test]
    fn debug_format_does_not_lock_observers_or_strand_attach() {
        struct UnlockGuard<'a>(
            &'a ReportedWindow,
            Option<MutexGuard<'a, Vec<Weak<DecodeWindowBucket>>>>,
        );
        impl Drop for UnlockGuard<'_> {
            fn drop(&mut self) {
                if let Some(guard) = self.1.take() {
                    self.0.unlock_and_drain(guard);
                }
            }
        }

        let w = ReportedWindow::default();
        w.set(8);
        let guard = UnlockGuard(&w, Some(w.observers.lock()));
        let formatted = format!("{w:?}");
        drop(guard);
        assert!(
            !formatted.contains("<locked>") && formatted.contains("Some(8)"),
            "Debug must not lock observers mutex: {formatted}"
        );
    }

    #[test]
    fn dropping_deep_pending_stack_does_not_overflow_thread_stack() {
        use std::thread;

        let handle = thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let stack = PendingStack::<usize>::default();
                for i in 0..50_000 {
                    stack.push(i);
                }
                let head = stack.head.swap(None);
                drop(head);
            })
            .expect("spawn bounded-stack thread");
        handle.join().expect("deep PendingStack drop overflowed");
    }

    #[test]
    fn term_fenced_window_rejects_older_and_unfenced_writes() {
        let window = ReportedWindow::default();
        let mut moves = window.moves();

        window.source().record_for_term(&record(&[140], 1), 2);
        assert_eq!((window.get(), window.source().term()), (Some(140), 2));
        assert!(moves.has_changed().expect("window alive"));
        assert_eq!(*moves.borrow_and_update(), 140);

        window.source().record_for_term(&record(&[100], 1), 1);
        assert_eq!((window.get(), window.source().term()), (Some(140), 2));
        assert!(!moves.has_changed().expect("window alive"));

        window.set(120);
        assert_eq!((window.get(), window.source().term()), (Some(140), 2));
        assert!(!moves.has_changed().expect("window alive"));

        window.set(0);
        assert_eq!((window.get(), window.source().term()), (Some(140), 2));
        assert!(!moves.has_changed().expect("window alive"));

        window.record(&record(&[90], 1));
        assert_eq!((window.get(), window.source().term()), (Some(140), 2));
        assert!(!moves.has_changed().expect("window alive"));

        window.source().record_for_term(&record(&[160], 1), 2);
        assert_eq!((window.get(), window.source().term()), (Some(160), 2));
        assert!(moves.has_changed().expect("window alive"));
        assert_eq!(*moves.borrow_and_update(), 160);

        window.source().record_for_term(&record(&[160], 1), 3);
        assert_eq!((window.get(), window.source().term()), (Some(160), 3));
        assert!(!moves.has_changed().expect("window alive"));

        window.source().record_for_term(&record(&[180], 1), 4);
        assert_eq!((window.get(), window.source().term()), (Some(180), 4));
        assert!(moves.has_changed().expect("window alive"));
        assert_eq!(*moves.borrow_and_update(), 180);
    }
}
