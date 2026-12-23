//! O(1) worker-owned healthy-peer eligibility index for breaker-veto substitution.

use std::{
    collections::BTreeSet,
    mem, ptr,
    sync::{
        atomic::{fence, AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
};

use arc_swap::ArcSwapOption;
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use tokio::time::Instant;

use crate::identity::basic::{BasicWorker, Worker};

const WIRE_MASK: u8 = 0b111;

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static PEER_BUCKET_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PEER_INDEX_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PEER_INDEX_EXCLUSION_TOUCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    static PEER_TREE_ITERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-util"))]
pub fn take_peer_bucket_probes() -> usize {
    PEER_BUCKET_PROBES.with(|p| p.replace(0))
}

#[cfg(any(test, feature = "test-util"))]
pub fn take_peer_index_builds() -> usize {
    PEER_INDEX_BUILDS.with(|p| p.replace(0))
}

#[cfg(any(test, feature = "test-util"))]
pub fn take_peer_index_exclusion_touches() -> usize {
    PEER_INDEX_EXCLUSION_TOUCHES.with(|p| p.replace(0))
}

/// Host row id, wire-mode bitmask (`0..8`), and optional gateway restriction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PeerEntry(pub u64, pub u8, pub Option<u64>);

type Query = (u8, Option<u64>, u64, Instant);
type BucketEntry = (Option<Instant>, u64);

#[derive(Debug, Default)]
struct Bucket {
    entries: BTreeSet<BucketEntry>,
    top2: [Option<BucketEntry>; 2],
}

impl Bucket {
    fn refresh_top2(&mut self) {
        #[cfg(test)]
        PEER_TREE_ITERS.with(|p| p.set(p.get() + 1));
        let mut it = self.entries.iter().copied();
        self.top2 = [it.next(), it.next()];
    }

    fn insert(&mut self, item: BucketEntry) {
        if self.entries.insert(item) && self.top2[1].is_none_or(|second| item < second) {
            self.refresh_top2();
        }
    }

    fn remove(&mut self, item: &BucketEntry) {
        if self.entries.remove(item) && self.top2.contains(&Some(*item)) {
            self.refresh_top2();
        }
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[derive(Debug, Default)]
struct State {
    slots: FxHashMap<u64, (usize, PeerEntry, bool, Option<Instant>)>,
    buckets: FxHashMap<(Option<u64>, u8), Bucket>,
}

impl State {
    fn toggle(
        &mut self,
        PeerEntry(row, wires, from): PeerEntry,
        until: Option<Instant>,
        add: bool,
    ) {
        let key = (from, wires & WIRE_MASK);
        if add {
            self.buckets.entry(key).or_default().insert((until, row));
        } else if let Some(b) = self.buckets.get_mut(&key) {
            b.remove(&(until, row));
            if b.is_empty() {
                self.buckets.remove(&key);
            }
        }
    }

    fn set_excluded(&mut self, row: u64, new_until: Option<Instant>) {
        if let Some(&mut (_, entry, healthy, ref mut until)) = self.slots.get_mut(&row) {
            if *until != new_until {
                let old = mem::replace(until, new_until);
                if healthy {
                    self.toggle(entry, old, false);
                    self.toggle(entry, new_until, true);
                }
            }
        }
    }

    fn insert_slot(
        &mut self,
        ptr: usize,
        mut entry: PeerEntry,
        healthy: bool,
        until: Option<Instant>,
    ) {
        entry.1 &= WIRE_MASK;
        if let Some(&(existing_ptr, existing_entry, was_h, old_until)) = self.slots.get(&entry.0) {
            if existing_ptr == ptr {
                if was_h != healthy || old_until != until {
                    if was_h {
                        self.toggle(existing_entry, old_until, false);
                    }
                    self.slots.insert(entry.0, (ptr, entry, healthy, until));
                    if healthy {
                        self.toggle(entry, until, true);
                    }
                }
                return;
            }
            if was_h {
                self.toggle(existing_entry, old_until, false);
            }
            self.slots.remove(&entry.0);
        }
        self.slots.insert(entry.0, (ptr, entry, healthy, until));
        if healthy {
            self.toggle(entry, until, true);
        }
    }

    fn pick(&self, (wires, gw, exclude, now): Query) -> Option<(u64, usize)> {
        let need = wires & WIRE_MASK;
        for from in [None, gw] {
            for w in 0..8u8 {
                if (w & need) != need {
                    continue;
                }
                let Some(b) = self.buckets.get(&(from, w)) else {
                    continue;
                };
                #[cfg(any(test, feature = "test-util"))]
                PEER_BUCKET_PROBES.with(|p| p.set(p.get() + 1));
                for (until, row) in b.top2.into_iter().flatten() {
                    if until.is_some_and(|t| t > now) {
                        break;
                    }
                    if row != exclude {
                        if let Some(&(ptr, ..)) = self.slots.get(&row) {
                            return Some((row, ptr));
                        }
                    }
                }
            }
            if gw.is_none() {
                break;
            }
        }
        None
    }
}

#[derive(Debug)]
struct PendingSlot {
    ptr: usize,
    entry: PeerEntry,
    healthy: bool,
    until: Option<Instant>,
    retired: Arc<AtomicBool>,
    next: Option<Arc<PendingSlot>>,
}

/// O(1) healthy-peer eligibility index over [`BasicWorker`]s carrying [`PeerEntry`] keys.
#[derive(Debug, Default)]
pub struct PoolPeerIndex {
    pending_init: AtomicUsize,
    state: Mutex<State>,
    pending: ArcSwapOption<PendingSlot>,
    has_pending: AtomicBool,
}

pub(crate) fn basic_peer_entry(worker: &dyn Worker) -> Option<(&BasicWorker, PeerEntry)> {
    let basic = worker.as_any().downcast_ref::<BasicWorker>()?;
    let (entry, _) = basic.peer_entry.as_ref()?;
    Some((basic, *entry))
}

pub(crate) fn basic_peer_entry_with_retired(
    worker: &dyn Worker,
) -> Option<(&BasicWorker, PeerEntry, &Arc<AtomicBool>)> {
    let basic = worker.as_any().downcast_ref::<BasicWorker>()?;
    let (entry, retired) = basic.peer_entry.as_ref()?;
    Some((basic, *entry, retired))
}

/// Immediately invalidate `worker`'s peer-index slot across every subscribed [`PoolPeerIndex`]
/// and prevent any deferred attachment from re-inserting it.
pub fn retire_peer_worker(worker: &dyn Worker) {
    if let Some((basic, _, retired)) = basic_peer_entry_with_retired(worker) {
        retired.store(true, Ordering::SeqCst);
        basic
            .runtime
            .load()
            .retire_peer_worker(ptr::from_ref(basic).addr());
    }
}

impl PoolPeerIndex {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn from_workers(workers: &[Arc<dyn Worker>]) -> Option<Arc<Self>> {
        workers
            .iter()
            .any(|w| basic_peer_entry(w.as_ref()).is_some())
            .then(|| {
                #[cfg(any(test, feature = "test-util"))]
                PEER_INDEX_BUILDS.with(|p| p.set(p.get() + 1));
                let index = Arc::new(Self {
                    pending_init: AtomicUsize::new(1),
                    state: Mutex::default(),
                    pending: ArcSwapOption::const_empty(),
                    has_pending: AtomicBool::new(false),
                });
                workers.iter().for_each(|w| index.insert_worker(w));
                index.complete_init_step();
                index
            })
    }

    #[inline]
    pub fn is_ready(&self) -> bool {
        self.pending_init.load(Ordering::Acquire) == 0
    }

    pub(crate) fn begin_deferred_init(&self) {
        self.pending_init.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn complete_init_step(&self) {
        self.pending_init.fetch_sub(1, Ordering::AcqRel);
    }

    #[inline]
    fn drain_pending(&self, st: &mut State) {
        if self.has_pending.load(Ordering::Relaxed) {
            self.drain_pending_slow(st);
        }
    }

    #[cold]
    #[inline(never)]
    fn drain_pending_slow(&self, st: &mut State) {
        self.has_pending.swap(false, Ordering::Acquire);
        let Some(mut node) = self.pending.swap(None) else {
            return;
        };
        if node.next.is_none() {
            if !node.retired.load(Ordering::SeqCst) {
                st.insert_slot(node.ptr, node.entry, node.healthy, node.until);
            }
            self.complete_init_step();
            return;
        }
        let mut batch = Vec::new();
        loop {
            let next = node.next.clone();
            batch.push(node);
            let Some(next) = next else {
                break;
            };
            node = next;
        }
        for op in batch.into_iter().rev() {
            if !op.retired.load(Ordering::SeqCst) {
                st.insert_slot(op.ptr, op.entry, op.healthy, op.until);
            }
            self.complete_init_step();
        }
    }

    #[inline]
    fn unlock_and_drain<'a>(&'a self, mut st: MutexGuard<'a, State>) {
        loop {
            self.drain_pending(&mut st);
            drop(st);
            fence(Ordering::SeqCst);
            if !self.has_pending.load(Ordering::Relaxed) {
                return;
            }
            let Some(next) = self.state.try_lock() else {
                return;
            };
            st = next;
        }
    }

    pub fn is_empty(&self) -> bool {
        if !self.is_ready() {
            return false;
        }
        let mut st = self.state.lock();
        self.drain_pending(&mut st);
        let empty = st.slots.is_empty();
        self.unlock_and_drain(st);
        empty
    }

    pub fn insert_worker(self: &Arc<Self>, worker: &Arc<dyn Worker>) {
        if let Some((b, entry, retired)) = basic_peer_entry_with_retired(worker.as_ref()) {
            if !b.superseded.load(Ordering::Acquire) && !retired.load(Ordering::Acquire) {
                b.runtime
                    .load()
                    .attach_peer_index(self, ptr::from_ref(b).addr(), entry, retired);
            }
        }
    }

    pub(crate) fn insert_slot_nonblocking(
        &self,
        ptr: usize,
        entry: PeerEntry,
        healthy: bool,
        until: Option<Instant>,
        retired: &Arc<AtomicBool>,
    ) {
        if let Some(mut st) = self.state.try_lock() {
            self.drain_pending(&mut st);
            if !retired.load(Ordering::SeqCst) {
                st.insert_slot(ptr, entry, healthy, until);
            }
            self.unlock_and_drain(st);
            return;
        }
        self.insert_slot_deferred(ptr, entry, healthy, until, retired);
    }

    #[cold]
    #[inline(never)]
    fn insert_slot_deferred(
        &self,
        ptr: usize,
        entry: PeerEntry,
        healthy: bool,
        until: Option<Instant>,
        retired: &Arc<AtomicBool>,
    ) {
        self.begin_deferred_init();
        let retired = Arc::clone(retired);
        self.pending.rcu(|head| {
            Some(Arc::new(PendingSlot {
                ptr,
                entry,
                healthy,
                until,
                retired: Arc::clone(&retired),
                next: head.as_ref().cloned(),
            }))
        });
        self.has_pending.swap(true, Ordering::Release);
        fence(Ordering::SeqCst);
        if let Some(st) = self.state.try_lock() {
            self.unlock_and_drain(st);
        }
    }

    pub(crate) fn remove_worker(&self, row: u64, ptr: usize) {
        let mut st = self.state.lock();
        self.drain_pending(&mut st);
        if st.slots.get(&row).is_some_and(|s| s.0 == ptr) {
            if let Some((_, entry, healthy, until)) = st.slots.remove(&row) {
                if healthy {
                    st.toggle(entry, until, false);
                }
            }
        }
        self.unlock_and_drain(st);
    }

    pub(crate) fn set_worker_healthy(&self, row: u64, ptr: usize, now_healthy: bool) {
        let mut st = self.state.lock();
        self.drain_pending(&mut st);
        if let Some(&mut (p, entry, ref mut healthy, until)) = st.slots.get_mut(&row) {
            if p == ptr && *healthy != now_healthy {
                *healthy = now_healthy;
                st.toggle(entry, until, now_healthy);
            }
        }
        self.unlock_and_drain(st);
    }

    pub fn set_excluded_until(&self, row: u64, until: Option<Instant>) {
        #[cfg(any(test, feature = "test-util"))]
        PEER_INDEX_EXCLUSION_TOUCHES.with(|p| p.set(p.get() + 1));
        let mut st = self.state.lock();
        self.drain_pending(&mut st);
        st.set_excluded(row, until);
        self.unlock_and_drain(st);
    }

    /// Returns `(row_id, worker_ptr)` for a healthy, unvetoed standing peer in O(1), or `None`
    /// while deferred initialization is still in flight.
    pub fn find_peer(&self, q: Query) -> Option<(u64, usize)> {
        if !self.is_ready() {
            return None;
        }
        let mut st = self.state.lock();
        self.drain_pending(&mut st);
        let picked = st.pick(q);
        self.unlock_and_drain(st);
        picked
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, thread, time::Duration};

    use super::*;
    use crate::{
        connection::engine::NoConnector,
        identity::builder::BasicWorkerBuilder,
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
    };

    impl PoolPeerIndex {
        pub(crate) fn lock_state_for_test(&self) -> impl Drop + '_ {
            self.state.lock()
        }

        pub(crate) fn has_pending_slots_for_test(&self) -> bool {
            self.has_pending.load(Ordering::Acquire) || !self.is_ready()
        }
    }

    fn peer_worker(url: &str, entry: PeerEntry, models: &[&str]) -> Arc<dyn Worker> {
        let cards: Vec<_> = models.iter().map(|m| ModelCard::new(*m)).collect();
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::<NoConnector>::new(url)
                .models(cards)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..HealthCheckConfig::default()
                })
                .peer_entry(entry)
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    }

    fn worker_ptr(w: &Arc<dyn Worker>) -> usize {
        Arc::as_ptr(w).cast::<()>().addr()
    }

    #[tokio::test(start_paused = true)]
    async fn pool_peer_index_tracks_health_wires_gateway_and_timed_exclusions_in_o1() {
        const N: usize = 256;
        let workers: Vec<Arc<dyn Worker>> = (0..N)
            .map(|i| {
                let wires = if i == 0 || i == N - 1 { 0b011 } else { 0b001 };
                let gw = if i == N - 1 { Some(42) } else { None };
                peer_worker(
                    &format!("http://w-{i}:8000"),
                    PeerEntry(i as u64 + 1, wires, gw),
                    &["m"],
                )
            })
            .collect();
        let index = PoolPeerIndex::from_workers(&workers).expect("index built");
        let now = Instant::now();
        let last_ptr = worker_ptr(&workers[N - 1]);

        // Only the last worker covers both wires for gateway 42; other gateways see none.
        let _ = take_peer_bucket_probes();
        assert_eq!(
            index.find_peer((0b011, Some(42), 1, now)),
            Some((N as u64, last_ptr))
        );
        assert!(take_peer_bucket_probes() <= 8);
        assert_eq!(index.find_peer((0b011, Some(99), 1, now)), None);

        // Marking the last worker unhealthy removes it immediately; restoring brings it back.
        workers[N - 1].set_status(WorkerStatus::NotReady);
        assert_eq!(index.find_peer((0b011, Some(42), 1, now)), None);
        workers[N - 1].set_status(WorkerStatus::Ready);
        assert_eq!(
            index.find_peer((0b011, Some(42), 1, now)),
            Some((N as u64, last_ptr))
        );

        // Timed exclusion hides the peer until expiry and discovers expiry in O(1).
        index.set_excluded_until(N as u64, Some(now + Duration::from_secs(30)));
        assert_eq!(index.find_peer((0b011, Some(42), 1, now)), None);
        tokio::time::advance(Duration::from_secs(31)).await;
        let _ = take_peer_bucket_probes();
        assert_eq!(
            index.find_peer((0b011, Some(42), 1, Instant::now())),
            Some((N as u64, last_ptr))
        );
        assert!(take_peer_bucket_probes() <= 8);

        // Retiring the worker via abort_background_tasks removes it from the index.
        workers[N - 1].abort_background_tasks();
        assert_eq!(index.find_peer((0b011, Some(42), 1, Instant::now())), None);
    }

    #[tokio::test(start_paused = true)]
    async fn pool_peer_index_warm_pick_reads_top2_without_btree_descent() {
        const N: usize = 512;
        let workers: Vec<Arc<dyn Worker>> = (0..N)
            .map(|i| {
                peer_worker(
                    &format!("http://same-bucket-{i}:8000"),
                    PeerEntry(i as u64 + 1, 0b001, None),
                    &["m"],
                )
            })
            .collect();
        let index = PoolPeerIndex::from_workers(&workers).expect("index built");
        let now = Instant::now();

        let assert_top2_matches = |idx: &PoolPeerIndex| {
            let st = idx.state.lock();
            for b in st.buckets.values() {
                let mut it = b.entries.iter().copied();
                assert_eq!(b.top2, [it.next(), it.next()]);
            }
        };
        assert_top2_matches(&index);

        // Warm picks read cached top2 directly with zero BTreeSet iterator descents.
        PEER_TREE_ITERS.with(|p| p.set(0));
        assert_eq!(
            index.find_peer((0b001, None, 1, now)),
            Some((2, worker_ptr(&workers[1])))
        );
        assert_eq!(
            index.find_peer((0b001, None, 2, now)),
            Some((1, worker_ptr(&workers[0])))
        );
        assert_eq!(
            PEER_TREE_ITERS.with(|p| p.get()),
            0,
            "warm pick must not descend BTreeSet"
        );

        // Removing tail workers beyond top2 does not even re-iterate the BTreeSet.
        PEER_TREE_ITERS.with(|p| p.set(0));
        workers[N - 1].set_status(WorkerStatus::NotReady);
        assert_eq!(PEER_TREE_ITERS.with(|p| p.get()), 0);
        assert_top2_matches(&index);

        // Vetoing or removing top1/top2 promotes the next ordered entry cleanly.
        index.set_excluded_until(1, Some(now + Duration::from_secs(60)));
        assert_top2_matches(&index);
        PEER_TREE_ITERS.with(|p| p.set(0));
        assert_eq!(
            index.find_peer((0b001, None, 2, now)),
            Some((3, worker_ptr(&workers[2])))
        );
        assert_eq!(PEER_TREE_ITERS.with(|p| p.get()), 0);

        workers[1].set_status(WorkerStatus::NotReady);
        assert_top2_matches(&index);
        PEER_TREE_ITERS.with(|p| p.set(0));
        assert_eq!(
            index.find_peer((0b001, None, 3, now)),
            Some((4, worker_ptr(&workers[3])))
        );
        assert_eq!(PEER_TREE_ITERS.with(|p| p.get()), 0);

        // Lifting veto restores row 1 to top2[0].
        index.set_excluded_until(1, None);
        assert_top2_matches(&index);
        PEER_TREE_ITERS.with(|p| p.set(0));
        assert_eq!(
            index.find_peer((0b001, None, 3, now)),
            Some((1, worker_ptr(&workers[0])))
        );
        assert_eq!(PEER_TREE_ITERS.with(|p| p.get()), 0);
    }

    #[test]
    fn pool_peer_index_insert_worker_does_not_block_while_state_lock_is_held() {
        let w0 = peer_worker("http://w0:8000", PeerEntry(1, 0b001, None), &["m1"]);
        let w1 = peer_worker("http://w1:8000", PeerEntry(2, 0b001, None), &["m1"]);
        let w2 = peer_worker("http://w2:8000", PeerEntry(3, 0b001, None), &["m1"]);
        let w3 = peer_worker("http://w3:8000", PeerEntry(4, 0b001, None), &["m1"]);
        let index = PoolPeerIndex::new();
        index.insert_worker(&w0);
        let (entered, started) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let index_bg = Arc::clone(&index);
        let w1_bg = Arc::clone(&w1);
        let w2_bg = Arc::clone(&w2);
        let w3_bg = Arc::clone(&w3);
        let guard = index.state.lock();
        let handle = thread::spawn(move || {
            entered.send(()).expect("signal start");
            index_bg.insert_worker(&w1_bg);
            index_bg.insert_worker(&w2_bg);
            index_bg.insert_worker(&w3_bg);
            done_tx.send(()).expect("signal done");
        });
        started.recv().expect("thread started");
        let completed = done_rx.recv_timeout(Duration::from_millis(200));
        assert!(
            completed.is_ok(),
            "insert_worker must not block while another worker's health update holds index.state"
        );
        handle.join().expect("insert_worker thread finished");
        assert!(
            !index.is_ready(),
            "index must withhold readiness until deferred slots drain"
        );
        assert_eq!(index.find_peer((0b001, None, 1, Instant::now())), None);

        // Retire w2 and flip w3 unhealthy concurrently before state unlocks.
        let w2_retire = Arc::clone(&w2);
        let retire_handle = thread::spawn(move || retire_peer_worker(w2_retire.as_ref()));
        let w3_flip = Arc::clone(&w3);
        let flip_handle = thread::spawn(move || w3_flip.set_status(WorkerStatus::NotReady));

        index.unlock_and_drain(guard);
        retire_handle.join().expect("retire finished");
        flip_handle.join().expect("health flip finished");

        assert!(index.is_ready());
        let now = Instant::now();
        assert_eq!(
            index.find_peer((0b001, None, 1, now)),
            Some((2, worker_ptr(&w1)))
        );
        // Once w0 and w1 are excluded/not ready, neither retired w2 nor unhealthy w3 stands.
        w1.set_status(WorkerStatus::NotReady);
        assert_eq!(index.find_peer((0b001, None, 1, now)), None);
    }
}
