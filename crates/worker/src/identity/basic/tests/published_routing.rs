use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Barrier, Condvar, Mutex,
    },
    thread,
    time::Duration,
};

use super::*;
use crate::runtime::{
    published_word, PoolRoutingSnapshot, PoolRoutingSummary, PublishedRouting, WorkerRuntime,
    AVAILABLE_CODE, SUMMARY_HOOK,
};

const HOOK_AFTER_POOL_0: u8 = 0;
const HOOK_AFTER_POOL_1: u8 = 1;
const HOOK_AFTER_MARK_IN_FLIGHT: u8 = 9;
const HOOK_MID_COUNT_MOVE: u8 = 10;
const HOOK_AFTER_COUNT_MOVE: u8 = 11;
const HOOK_AFTER_CLEAR: u8 = 12;

struct StopOnDrop<'a>(&'a AtomicBool);
impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

type TestHookCb = Box<dyn FnMut(u8)>;

std::thread_local! {
    static TEST_HOOK_CB: std::cell::RefCell<Option<TestHookCb>> =
        const { std::cell::RefCell::new(None) };
}

fn dispatch_test_hook(point: u8) {
    let cb = TEST_HOOK_CB.with(|slot| slot.borrow_mut().take());
    if let Some(mut f) = cb {
        f(point);
        TEST_HOOK_CB.with(|slot| *slot.borrow_mut() = Some(f));
    }
}

struct HookGuard;
impl Drop for HookGuard {
    fn drop(&mut self) {
        SUMMARY_HOOK.set(None);
        TEST_HOOK_CB.with(|slot| *slot.borrow_mut() = None);
    }
}

fn set_hook(cb: impl FnMut(u8) + 'static) -> HookGuard {
    TEST_HOOK_CB.with(|slot| *slot.borrow_mut() = Some(Box::new(cb)));
    SUMMARY_HOOK.set(Some(dispatch_test_hook));
    HookGuard
}

#[derive(Default)]
struct Signal {
    done: Mutex<bool>,
    cv: Condvar,
}

impl Signal {
    fn fire(&self) {
        *self.done.lock().expect("signal lock") = true;
        self.cv.notify_all();
    }

    fn wait(&self) {
        let mut done = self.done.lock().expect("signal lock");
        while !*done {
            done = self.cv.wait(done).expect("signal wait");
        }
    }
}

struct FireOnDrop(Arc<Signal>);
impl Drop for FireOnDrop {
    fn drop(&mut self) {
        self.0.fire();
    }
}

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn runtimes_of(workers: &[Arc<BasicWorker>]) -> Vec<Arc<WorkerRuntime>> {
    workers
        .iter()
        .map(|w| w.runtime_state().expect("basic worker runtime"))
        .collect()
}

fn summary_of(workers: &[Arc<BasicWorker>]) -> Arc<PoolRoutingSummary> {
    PoolRoutingSummary::from_runtimes(&runtimes_of(workers))
}

fn full_scan(workers: &[Arc<BasicWorker>]) -> (usize, usize, usize, usize) {
    let (mut avail, mut over, mut unavail, mut other) = (0, 0, 0, 0);
    for worker in workers {
        let rt = worker.runtime_state().expect("basic worker runtime");
        match rt.published_routing() {
            PublishedRouting::Available => avail += 1,
            PublishedRouting::Overloaded => over += 1,
            PublishedRouting::Unavailable => unavail += 1,
            _ => other += 1,
        }
    }
    (avail, over, unavail, other)
}

fn assert_matches_scan(summary: &PoolRoutingSummary, workers: &[Arc<BasicWorker>]) {
    let snap: PoolRoutingSnapshot = summary.try_snapshot().expect("quiescent snapshot");
    let (avail, over, unavail, other) = full_scan(workers);
    assert_eq!(
        (
            snap.count(PublishedRouting::Available),
            snap.count(PublishedRouting::Overloaded),
            snap.count(PublishedRouting::Unavailable),
            snap.count(PublishedRouting::Other),
        ),
        (avail, over, unavail, other)
    );
    assert_eq!(summary.all_available(), avail == workers.len());
    assert_eq!(snap.all_available(), avail == workers.len());
    assert_eq!(snap.any_available(), avail > 0);
    assert_eq!(snap.all_overloaded(), over > 0 && avail == 0 && other == 0);
}

fn test_worker(url: &str) -> Arc<BasicWorker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::ZERO,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    )
}

#[test]
fn tripping_breaker_while_overloaded_moves_published_word() {
    let worker = test_worker("http://worker:8000");
    worker.set_status(WorkerStatus::Ready);
    assert!(worker.set_overloaded(true));
    let before = published_word();
    worker.record_circuit_breaker_outcome(false);
    assert!(
        published_word() > before,
        "tripping the breaker while overloaded must move published_word"
    );
    assert_eq!(
        worker
            .runtime_state()
            .expect("basic worker runtime")
            .published_routing(),
        PublishedRouting::Unavailable
    );
}

#[test]
fn circuit_breaker_state_clears_open_bit_when_overloaded_and_updates_summary() {
    let worker = test_worker("http://worker:8000");
    let rt = worker.runtime_state().expect("basic worker runtime");
    worker.set_status(WorkerStatus::Ready);
    let summary = summary_of(&[Arc::clone(&worker)]);
    assert!(worker.set_overloaded(true));
    worker.record_circuit_breaker_outcome(false);
    assert_eq!(rt.published_routing(), PublishedRouting::Unavailable);
    assert!(!summary.try_snapshot().expect("quiescent").all_overloaded());

    let before = published_word();
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
    assert_eq!(rt.published_routing(), PublishedRouting::Overloaded);
    assert!(published_word() > before);
    assert_matches_scan(&summary, &[Arc::clone(&worker)]);
    assert!(summary.try_snapshot().expect("quiescent").all_overloaded());
    assert_eq!(
        assert_no_publish_on(&worker, |w| w.circuit_breaker_state()),
        CircuitState::HalfOpen
    );
}

#[test]
fn published_routing_tracks_overload_unavailability_and_breaker_moves() {
    let worker = test_worker("http://worker:8000");
    let rt = worker.runtime_state().expect("basic worker runtime");

    assert_eq!(rt.published_routing(), PublishedRouting::Other);

    let moves = |write: &dyn Fn(), expected: PublishedRouting| {
        let before = published_word();
        write();
        assert!(published_word() > before, "expected published_word to move");
        assert_eq!(rt.published_routing(), expected);
    };

    moves(
        &|| worker.set_status(WorkerStatus::Ready),
        PublishedRouting::Available,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Pending),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::NotReady),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Failed),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Draining),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Ready),
        PublishedRouting::Available,
    );
    moves(
        &|| assert!(worker.set_overloaded(true)),
        PublishedRouting::Overloaded,
    );
    moves(
        &|| worker.record_circuit_breaker_outcome(false),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| assert!(worker.routing_state().can_execute),
        PublishedRouting::Overloaded,
    );
    moves(
        &|| assert!(worker.set_overloaded(false)),
        PublishedRouting::Available,
    );
    moves(
        &|| assert!(worker.set_stall(Some(StallReason::Unreachable))),
        PublishedRouting::Other,
    );
    moves(
        &|| assert!(worker.set_overloaded(true)),
        PublishedRouting::Overloaded,
    );
    moves(
        &|| assert!(worker.set_overloaded(false)),
        PublishedRouting::Other,
    );
    moves(
        &|| assert!(worker.set_stall(None)),
        PublishedRouting::Available,
    );
    moves(
        &|| worker.record_circuit_breaker_outcome(false),
        PublishedRouting::Other,
    );
    moves(
        &|| assert!(worker.routing_state().can_execute),
        PublishedRouting::Available,
    );
    worker.abort_background_tasks();
    moves(
        &|| assert!(worker.set_overloaded(true)),
        PublishedRouting::Other,
    );
}

#[test]
fn all_overloaded_predicate_allows_unavailable_and_rejects_available_other_or_empty() {
    let empty = PoolRoutingSummary::from_runtimes(&[]);
    assert!(empty.all_available());
    assert!(!empty.try_snapshot().expect("empty").all_overloaded());

    let workers: Vec<Arc<BasicWorker>> = (0..4)
        .map(|i| test_worker(&format!("http://ovp-{i}:8000")))
        .collect();
    for w in &workers {
        w.set_status(WorkerStatus::NotReady);
    }
    let summary = summary_of(&workers);
    assert!(
        !summary.try_snapshot().expect("snap").all_overloaded(),
        "0 overloaded + 4 unavailable must not report all_overloaded"
    );

    workers[0].set_status(WorkerStatus::Ready);
    assert!(workers[0].set_overloaded(true));
    assert!(
        summary.try_snapshot().expect("snap").all_overloaded(),
        "1 overloaded + 3 NotReady must report all_overloaded"
    );

    workers[1].set_status(WorkerStatus::Ready);
    assert!(workers[1].set_overloaded(true));
    workers[1].record_circuit_breaker_outcome(false);
    assert!(
        summary.try_snapshot().expect("snap").all_overloaded(),
        "1 overloaded + overloaded-with-open-breaker (Unavailable) must report all_overloaded"
    );

    workers[2].set_status(WorkerStatus::Ready);
    assert!(
        !summary.try_snapshot().expect("snap").all_overloaded(),
        "any Available member must clear all_overloaded"
    );

    assert!(workers[2].set_stall(Some(StallReason::Unreachable)));
    assert!(
        !summary.try_snapshot().expect("snap").all_overloaded(),
        "any Other member must clear all_overloaded"
    );
}

#[test]
fn pool_routing_summary_matches_full_scan_after_random_publishes_membership_changes_and_drops() {
    let empty_summary = PoolRoutingSummary::from_runtimes(&[]);
    assert_matches_scan(&empty_summary, &[]);

    let mut state = 0x5EED_CAFE_1234_5678u64;
    let fleet: Vec<Arc<BasicWorker>> = (0..12)
        .map(|i| test_worker(&format!("http://pool-w{i}:8000")))
        .collect();
    let mut retired: Vec<Option<Arc<BasicWorker>>> = vec![None; fleet.len()];
    type TrackedPool = (Vec<Arc<BasicWorker>>, Arc<PoolRoutingSummary>);
    let mut active_pools: Vec<TrackedPool> = Vec::new();

    for pool_idx in 0..8 {
        let mut members: Vec<Arc<BasicWorker>> = fleet
            .iter()
            .enumerate()
            .filter(|(i, _)| (*i + pool_idx) % 2 == 0 || pool_idx == 0)
            .map(|(_, w)| Arc::clone(w))
            .collect();
        if pool_idx == 7 {
            members.push(Arc::clone(&fleet[0]));
            members.push(Arc::clone(&fleet[0]));
        }
        let summary = summary_of(&members);
        assert_matches_scan(&summary, &members);
        active_pools.push((members, summary));
    }

    let statuses = [
        WorkerStatus::Pending,
        WorkerStatus::NotReady,
        WorkerStatus::Failed,
        WorkerStatus::Draining,
        WorkerStatus::Ready,
    ];
    let stalls = [
        None,
        Some(StallReason::Unreachable),
        Some(StallReason::Wedged),
    ];

    for step in 0..400 {
        let idx = (next_u64(&mut state) as usize) % fleet.len();
        let w = &fleet[idx];
        match next_u64(&mut state) % 9 {
            0 => w.set_status(statuses[(next_u64(&mut state) as usize) % statuses.len()]),
            1 => {
                let _ = w.set_overloaded(next_u64(&mut state).is_multiple_of(2));
            }
            2 => {
                let _ = w.set_stall(stalls[(next_u64(&mut state) as usize) % stalls.len()]);
            }
            3 => w.record_circuit_breaker_outcome(false),
            4 => {
                let _ = w.routing_state();
            }
            5 => {
                let replacement = test_worker(&format!("http://pool-w{idx}:8000"));
                assert!(replacement.inherit_shared_state_from(w.as_ref()));
                w.abort_background_tasks();
                let _ = w.set_overloaded(next_u64(&mut state).is_multiple_of(2));
                retired[idx] = Some(replacement);
            }
            6 => {
                if let Some(rep) = &retired[idx] {
                    let _ = rep.routing_state();
                }
            }
            7 => {
                if active_pools.len() > 2 {
                    let drop_at = (next_u64(&mut state) as usize) % active_pools.len();
                    active_pools.swap_remove(drop_at);
                }
            }
            _ => {
                let members: Vec<Arc<BasicWorker>> = fleet
                    .iter()
                    .filter(|_| next_u64(&mut state).is_multiple_of(2))
                    .cloned()
                    .collect();
                let summary = summary_of(&members);
                assert_matches_scan(&summary, &members);
                active_pools.push((members, summary));
            }
        }

        if step % 5 == 0 {
            for (members, summary) in &active_pools {
                assert_matches_scan(summary, members);
            }
        }
    }

    for (members, summary) in &active_pools {
        assert_matches_scan(summary, members);
    }
}

#[test]
fn pool_routing_summary_stays_exact_under_concurrent_publishes_and_attaches() {
    let fleet: Vec<Arc<BasicWorker>> = (0..16)
        .map(|i| test_worker(&format!("http://conc-w{i}:8000")))
        .collect();
    for w in &fleet {
        w.set_status(WorkerStatus::Ready);
    }
    let runtimes = runtimes_of(&fleet);
    let standing = PoolRoutingSummary::from_runtimes(&runtimes);
    let stop = AtomicBool::new(false);

    let kept = thread::scope(|scope| {
        let _stop_guard = StopOnDrop(&stop);
        for t in 0..4usize {
            let fleet = &fleet;
            let stop = &stop;
            scope.spawn(move || {
                let mut rng = (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                while !stop.load(Ordering::Relaxed) {
                    let w = &fleet[(next_u64(&mut rng) as usize) % fleet.len()];
                    match next_u64(&mut rng) % 4 {
                        0 => w.set_status(WorkerStatus::Ready),
                        1 => w.set_status(WorkerStatus::NotReady),
                        2 => {
                            let _ = w.set_overloaded(next_u64(&mut rng).is_multiple_of(2));
                        }
                        _ => {
                            let _ = w.set_stall(if next_u64(&mut rng).is_multiple_of(2) {
                                Some(StallReason::Unreachable)
                            } else {
                                None
                            });
                        }
                    }
                }
            });
        }

        let mut kept = Vec::new();
        for round in 0..200 {
            let summary = PoolRoutingSummary::from_runtimes(&runtimes);
            if let Some(snap) = summary.try_snapshot() {
                let sum = snap.count(PublishedRouting::Available)
                    + snap.count(PublishedRouting::Overloaded)
                    + snap.count(PublishedRouting::Unavailable)
                    + snap.count(PublishedRouting::Other);
                assert_eq!(sum, fleet.len(), "coherent snapshot must sum to pool len");
            }
            if round % 20 == 0 {
                kept.push(summary);
            }
        }
        kept
    });

    assert_matches_scan(&standing, &fleet);
    for summary in &kept {
        assert_matches_scan(summary, &fleet);
    }
}

#[test]
fn coherent_pair_and_triple_ignore_unrelated_pools_and_never_observe_impossible_state() {
    let prefills: Vec<Arc<BasicWorker>> = (0..4)
        .map(|i| test_worker(&format!("http://coh-p{i}:8000")))
        .collect();
    let decodes: Vec<Arc<BasicWorker>> = (0..4)
        .map(|i| test_worker(&format!("http://coh-d{i}:8000")))
        .collect();
    let encodes: Vec<Arc<BasicWorker>> = (0..4)
        .map(|i| test_worker(&format!("http://coh-e{i}:8000")))
        .collect();
    let unrelated = test_worker("http://coh-unrelated:8000");

    for w in &prefills {
        w.set_status(WorkerStatus::NotReady);
    }
    for w in &decodes {
        w.set_status(WorkerStatus::Ready);
        let _ = w.set_overloaded(true);
    }
    for w in &encodes {
        w.set_status(WorkerStatus::Ready);
    }
    unrelated.set_status(WorkerStatus::Ready);

    let p_sum = summary_of(&prefills);
    let d_sum = summary_of(&decodes);
    let e_sum = summary_of(&encodes);

    let before = published_word();
    let _ = unrelated.set_overloaded(true);
    assert!(published_word() > before);
    let (p, d) = PoolRoutingSummary::coherent_pair(&p_sum, &d_sum).expect("coherent pair");
    assert!(!p.any_available() && d.all_overloaded());
    let (p, d, e) =
        PoolRoutingSummary::coherent_triple(&p_sum, &d_sum, &e_sum).expect("coherent triple");
    assert!(!p.any_available() && d.all_overloaded() && e.all_available());

    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let _stop_guard = StopOnDrop(&stop);
        let stop_r = &stop;
        let (p_ref, d_ref, e_ref) = (&p_sum, &d_sum, &e_sum);
        scope.spawn(move || {
            while !stop_r.load(Ordering::Relaxed) {
                if let Some((p, d)) = PoolRoutingSummary::coherent_pair(p_ref, d_ref) {
                    assert!(
                        !(p.any_available() && d.all_overloaded()),
                        "torn pair snapshot observed: p={p:?} d={d:?}"
                    );
                }
                if let Some((p, d, e)) = PoolRoutingSummary::coherent_triple(p_ref, d_ref, e_ref) {
                    assert!(
                        !(p.any_available() && d.all_overloaded()),
                        "torn triple snapshot observed: p={p:?} d={d:?} e={e:?}"
                    );
                    assert!(e.all_available());
                }
            }
        });
        for _ in 0..2_000 {
            let _ = decodes[0].set_overloaded(false);
            prefills[0].set_status(WorkerStatus::Ready);
            prefills[0].set_status(WorkerStatus::NotReady);
            let _ = decodes[0].set_overloaded(true);
        }
    });
}

#[test]
fn pool_routing_summary_tracks_65536_or_more_members() {
    let runtimes: Vec<Arc<WorkerRuntime>> = (0..65_537)
        .map(|i| {
            let rt = Arc::new(WorkerRuntime::new(
                &format!("http://big-{i}:8000"),
                WorkerStatus::Ready,
            ));
            rt.swap_published_state(AVAILABLE_CODE);
            rt
        })
        .collect();

    let below_boundary = PoolRoutingSummary::from_runtimes(&runtimes[..65_535]);
    let at_boundary = PoolRoutingSummary::from_runtimes(&runtimes[..65_536]);
    let above_boundary = PoolRoutingSummary::from_runtimes(&runtimes);

    assert!(below_boundary.all_available());
    assert!(at_boundary.all_available());
    assert!(above_boundary.all_available());

    let (a, b, c) =
        PoolRoutingSummary::coherent_triple(&below_boundary, &at_boundary, &above_boundary)
            .expect("coherent triple across boundary sizes");
    assert_eq!(a.count(PublishedRouting::Available), 65_535);
    assert_eq!(b.count(PublishedRouting::Available), 65_536);
    assert_eq!(c.count(PublishedRouting::Available), 65_537);

    runtimes[65_535].swap_published_state(6); // Overloaded
    runtimes[65_536].swap_published_state(2); // Pending (Unavailable)
    assert!(below_boundary.all_available());
    assert!(!at_boundary.all_available());
    assert!(!above_boundary.all_available());

    let snap_at = at_boundary.try_snapshot().expect("65536 snapshot");
    assert_eq!(snap_at.count(PublishedRouting::Available), 65_535);
    assert_eq!(snap_at.count(PublishedRouting::Overloaded), 1);

    let snap_above = above_boundary.try_snapshot().expect("65537 snapshot");
    assert_eq!(snap_above.count(PublishedRouting::Available), 65_535);
    assert_eq!(snap_above.count(PublishedRouting::Overloaded), 1);
    assert_eq!(snap_above.count(PublishedRouting::Unavailable), 1);

    runtimes[65_535].swap_published_state(AVAILABLE_CODE);
    runtimes[65_536].swap_published_state(AVAILABLE_CODE);
    assert!(at_boundary.all_available());
    assert!(above_boundary.all_available());
}

#[test]
fn duplicate_member_pool_never_exposes_torn_counts_during_transition() {
    let solo = test_worker("http://dup-solo:8000");
    solo.set_status(WorkerStatus::Ready);
    let solo_rt = solo.runtime_state().expect("basic worker runtime");
    let solo_dup = PoolRoutingSummary::from_runtimes(&[Arc::clone(&solo_rt), Arc::clone(&solo_rt)]);

    for (target_overloaded, pause_point) in [
        (true, HOOK_MID_COUNT_MOVE),
        (false, HOOK_MID_COUNT_MOVE),
        (true, HOOK_AFTER_COUNT_MOVE),
        (false, HOOK_AFTER_COUNT_MOVE),
    ] {
        let entered = Arc::new(Signal::default());
        let release = Arc::new(Signal::default());
        thread::scope(|scope| {
            let _release_on_drop = FireOnDrop(Arc::clone(&release));
            let w_ref = &solo;
            let entered_w = Arc::clone(&entered);
            let release_w = Arc::clone(&release);
            let writer = scope.spawn(move || {
                let _entered_on_drop = FireOnDrop(Arc::clone(&entered_w));
                let _hook = set_hook(move |point| {
                    if point == pause_point {
                        entered_w.fire();
                        release_w.wait();
                    }
                });
                let _ = w_ref.set_overloaded(target_overloaded);
            });
            entered.wait();
            assert!(
                solo_dup.try_snapshot().is_none(),
                "try_snapshot must reject mid-transition on [w, w]"
            );
            assert!(
                !solo_dup.all_available(),
                "all_available() must reject mid-transition on [w, w] at pause point {pause_point}"
            );
            release.fire();
            writer.join().expect("writer finished");
        });
        let snap = solo_dup.try_snapshot().expect("quiescent [w, w]");
        if target_overloaded {
            assert_eq!(snap.count(PublishedRouting::Available), 0);
            assert_eq!(snap.count(PublishedRouting::Overloaded), 2);
        } else {
            assert_eq!(snap.count(PublishedRouting::Available), 2);
            assert_eq!(snap.count(PublishedRouting::Overloaded), 0);
        }
    }

    let worker = test_worker("http://dup-torn:8000");
    worker.set_status(WorkerStatus::Ready);
    let rt = worker.runtime_state().expect("basic worker runtime");
    let _inline_fillers: Vec<Arc<PoolRoutingSummary>> = (0..4)
        .map(|_| PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]))
        .collect();
    let pair_dup = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt), Arc::clone(&rt)]);
    let wide_dup = PoolRoutingSummary::from_runtimes(&vec![Arc::clone(&rt); 64]);

    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let _stop = StopOnDrop(&stop);
        let worker_ref = &worker;
        let stop_ref = &stop;
        scope.spawn(move || {
            let _stop_writer = StopOnDrop(stop_ref);
            for _ in 0..5_000 {
                if stop_ref.load(Ordering::Relaxed) {
                    break;
                }
                let _ = worker_ref.set_overloaded(true);
                let _ = worker_ref.set_overloaded(false);
            }
        });
        while !stop.load(Ordering::Acquire) {
            if let Some(snap) = pair_dup.try_snapshot() {
                let avail = snap.count(PublishedRouting::Available);
                let over = snap.count(PublishedRouting::Overloaded);
                assert!(
                    (avail == 2 && over == 0) || (avail == 0 && over == 2),
                    "torn [w, w] snapshot: avail={avail} over={over}"
                );
            }
            if let Some(snap) = wide_dup.try_snapshot() {
                let avail = snap.count(PublishedRouting::Available);
                let over = snap.count(PublishedRouting::Overloaded);
                assert!(
                    (avail == 64 && over == 0) || (avail == 0 && over == 64),
                    "torn [w; 64] snapshot: avail={avail} over={over}"
                );
            }
        }
    });
}

#[test]
fn overlapping_pools_never_disagree_in_coherent_pair_and_triple() {
    let shared = test_worker("http://ov-shared:8000");
    let extra_a = test_worker("http://ov-a:8000");
    let extra_b = test_worker("http://ov-b:8000");
    let extra_c = test_worker("http://ov-c:8000");
    for w in [&shared, &extra_a, &extra_b, &extra_c] {
        w.set_status(WorkerStatus::Ready);
    }

    let pool_a = summary_of(&[Arc::clone(&shared), Arc::clone(&extra_a)]);
    let pool_b = summary_of(&[Arc::clone(&shared), Arc::clone(&extra_b)]);
    let pool_c = summary_of(&[Arc::clone(&shared), Arc::clone(&extra_c)]);

    for (target_overloaded, pause_point) in [
        (true, HOOK_AFTER_MARK_IN_FLIGHT),
        (false, HOOK_AFTER_COUNT_MOVE),
        (true, HOOK_AFTER_CLEAR),
        (false, HOOK_AFTER_CLEAR),
    ] {
        let entered = Arc::new(Signal::default());
        let release = Arc::new(Signal::default());
        thread::scope(|scope| {
            let _release_on_drop = FireOnDrop(Arc::clone(&release));
            let shared_w = &shared;
            let entered_w = Arc::clone(&entered);
            let release_w = Arc::clone(&release);
            let mut fired = false;
            let writer = scope.spawn(move || {
                let _entered_on_drop = FireOnDrop(Arc::clone(&entered_w));
                let _hook = set_hook(move |point| {
                    if point == pause_point && !fired {
                        fired = true;
                        entered_w.fire();
                        release_w.wait();
                    }
                });
                let _ = shared_w.set_overloaded(target_overloaded);
            });
            entered.wait();
            assert!(
                PoolRoutingSummary::coherent_pair(&pool_a, &pool_b).is_none(),
                "coherent_pair(a, b) must reject at pause point {pause_point}"
            );
            assert!(
                PoolRoutingSummary::coherent_pair(&pool_b, &pool_a).is_none(),
                "coherent_pair(b, a) must reject at pause point {pause_point}"
            );
            assert!(
                PoolRoutingSummary::coherent_triple(&pool_a, &pool_b, &pool_c).is_none(),
                "coherent_triple must reject at pause point {pause_point}"
            );
            release.fire();
            writer.join().expect("writer finished");
        });
        let (a, b, c) =
            PoolRoutingSummary::coherent_triple(&pool_a, &pool_b, &pool_c).expect("settled");
        assert_eq!(a.all_available(), !target_overloaded);
        assert_eq!(b.all_available(), !target_overloaded);
        assert_eq!(c.all_available(), !target_overloaded);
    }

    let rt = shared.runtime_state().expect("shared runtime");
    let _fillers: Vec<Arc<PoolRoutingSummary>> = (0..32)
        .map(|_| PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]))
        .collect();
    let far_pool = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let _stop = StopOnDrop(&stop);
        let shared_ref = &shared;
        let stop_ref = &stop;
        scope.spawn(move || {
            let _stop_writer = StopOnDrop(stop_ref);
            for _ in 0..5_000 {
                if stop_ref.load(Ordering::Relaxed) {
                    break;
                }
                let _ = shared_ref.set_overloaded(true);
                let _ = shared_ref.set_overloaded(false);
            }
        });
        while !stop.load(Ordering::Acquire) {
            if let Some((a, far)) = PoolRoutingSummary::coherent_pair(&pool_a, &far_pool) {
                assert_eq!(
                    a.all_available(),
                    far.all_available(),
                    "overlapping pools disagreed: a={a:?} far={far:?}"
                );
            }
            if let Some((a, b, far)) =
                PoolRoutingSummary::coherent_triple(&pool_a, &pool_b, &far_pool)
            {
                assert_eq!(a.all_available(), b.all_available());
                assert_eq!(a.all_available(), far.all_available());
            }
        }
    });
}

#[test]
fn coherent_pair_and_triple_reject_writer_paused_interleavings() {
    for pause_point in [
        HOOK_AFTER_MARK_IN_FLIGHT,
        HOOK_MID_COUNT_MOVE,
        HOOK_AFTER_COUNT_MOVE,
    ] {
        let prefill = test_worker("http://pause-p:8000");
        let decode = test_worker("http://pause-d:8000");
        prefill.set_status(WorkerStatus::Ready);
        decode.set_status(WorkerStatus::Ready);
        let _ = decode.set_overloaded(true);
        let p_sum = summary_of(&[Arc::clone(&prefill)]);
        let d_sum = summary_of(&[Arc::clone(&decode)]);

        let start = Arc::new(Signal::default());
        let entered = Arc::new(Signal::default());
        let release = Arc::new(Signal::default());

        let result = thread::scope(|scope| {
            let _start_drop = FireOnDrop(Arc::clone(&start));
            let _release_drop = FireOnDrop(Arc::clone(&release));
            let prefill_w = Arc::clone(&prefill);
            let start_w = Arc::clone(&start);
            let entered_w = Arc::clone(&entered);
            let release_w = Arc::clone(&release);
            let writer = scope.spawn(move || {
                let _entered_on_drop = FireOnDrop(Arc::clone(&entered_w));
                let _hook = set_hook(move |point| {
                    if point == pause_point {
                        entered_w.fire();
                        release_w.wait();
                    }
                });
                start_w.wait();
                prefill_w.set_status(WorkerStatus::NotReady);
            });

            let decode_r = Arc::clone(&decode);
            let start_r = Arc::clone(&start);
            let entered_r = Arc::clone(&entered);
            let _reader_hook = set_hook(move |point| {
                if point == HOOK_AFTER_POOL_0 {
                    start_r.fire();
                    entered_r.wait();
                    let _ = decode_r.set_overloaded(false);
                }
            });
            let res = PoolRoutingSummary::coherent_pair(&p_sum, &d_sum);
            release.fire();
            writer.join().expect("writer finished");
            res
        });
        assert!(
            result.is_none(),
            "coherent_pair accepted impossible state at pause point {pause_point}: {result:?}"
        );
    }

    for (reader_hook_point, stall_pool_idx) in [
        (HOOK_AFTER_POOL_0, 0usize),
        (HOOK_AFTER_POOL_1, 1usize),
        (HOOK_AFTER_POOL_1, 2usize),
    ] {
        let prefill = test_worker("http://tp-p:8000");
        let decode = test_worker("http://tp-d:8000");
        let encode = test_worker("http://tp-e:8000");
        prefill.set_status(WorkerStatus::Ready);
        decode.set_status(WorkerStatus::Ready);
        encode.set_status(WorkerStatus::Ready);
        let _ = encode.set_overloaded(true);
        let p_sum = summary_of(&[Arc::clone(&prefill)]);
        let d_sum = summary_of(&[Arc::clone(&decode)]);
        let e_sum = summary_of(&[Arc::clone(&encode)]);

        let start = Arc::new(Signal::default());
        let entered = Arc::new(Signal::default());
        let release = Arc::new(Signal::default());
        let stalled = [
            Arc::clone(&prefill),
            Arc::clone(&decode),
            Arc::clone(&encode),
        ][stall_pool_idx]
            .clone();

        let result = thread::scope(|scope| {
            let _start_drop = FireOnDrop(Arc::clone(&start));
            let _release_drop = FireOnDrop(Arc::clone(&release));
            let start_w = Arc::clone(&start);
            let entered_w = Arc::clone(&entered);
            let release_w = Arc::clone(&release);
            let writer = scope.spawn(move || {
                let _entered_on_drop = FireOnDrop(Arc::clone(&entered_w));
                let _hook = set_hook(move |point| {
                    if point == HOOK_AFTER_COUNT_MOVE {
                        entered_w.fire();
                        release_w.wait();
                    }
                });
                start_w.wait();
                stalled.set_status(WorkerStatus::NotReady);
            });

            let encode_r = Arc::clone(&encode);
            let start_r = Arc::clone(&start);
            let entered_r = Arc::clone(&entered);
            let _reader_hook = set_hook(move |point| {
                if point == reader_hook_point {
                    start_r.fire();
                    entered_r.wait();
                    if stall_pool_idx != 2 {
                        let _ = encode_r.set_overloaded(false);
                    }
                }
            });
            let res = PoolRoutingSummary::coherent_triple(&p_sum, &d_sum, &e_sum);
            release.fire();
            writer.join().expect("writer finished");
            res
        });
        assert!(
            result.is_none(),
            "coherent_triple accepted impossible state (stall_pool={stall_pool_idx}): {result:?}"
        );
    }
}

#[test]
fn all_available_rejects_in_flight_two_writer_interleaving() {
    let worker_a = test_worker("http://all-avail-a:8000");
    let worker_b = test_worker("http://all-avail-b:8000");
    worker_a.set_status(WorkerStatus::Ready);
    worker_b.set_status(WorkerStatus::Ready);
    assert!(worker_b.set_overloaded(true));
    let summary = summary_of(&[Arc::clone(&worker_a), Arc::clone(&worker_b)]);
    assert!(!summary.all_available());

    let entered = Arc::new(Signal::default());
    let release = Arc::new(Signal::default());
    thread::scope(|scope| {
        let _release_on_drop = FireOnDrop(Arc::clone(&release));
        let worker_a_ref = &worker_a;
        let entered_w = Arc::clone(&entered);
        let release_w = Arc::clone(&release);
        let writer = scope.spawn(move || {
            let _entered_on_drop = FireOnDrop(Arc::clone(&entered_w));
            let _hook = set_hook(move |point| {
                if point == HOOK_AFTER_MARK_IN_FLIGHT {
                    entered_w.fire();
                    release_w.wait();
                }
            });
            let _ = worker_a_ref.set_stall(Some(StallReason::Unreachable));
        });
        entered.wait();
        assert!(worker_b.set_overloaded(false));
        assert!(
            !summary.all_available(),
            "all_available() accepted pool while worker A's stall was in flight at hook 9"
        );
        release.fire();
        writer.join().expect("writer finished");
    });

    assert!(!summary.all_available());
    let snap = summary.try_snapshot().expect("quiescent snapshot");
    assert_eq!(snap.count(PublishedRouting::Available), 1);
    assert_eq!(snap.count(PublishedRouting::Other), 1);

    assert!(worker_a.set_stall(None));
    assert!(summary.all_available());
}

#[test]
fn from_workers_builds_summary_for_basic_workers_and_rejects_empty_or_custom() {
    use crate::test_support::without_runtime_state;

    assert!(PoolRoutingSummary::from_workers(&[]).is_none());

    let w1: Arc<dyn Worker> = test_worker("http://fw-1:8000");
    let w2: Arc<dyn Worker> = test_worker("http://fw-2:8000");
    w1.set_status(WorkerStatus::Ready);
    w2.set_status(WorkerStatus::Ready);
    let rt1 = w1.runtime_state().expect("basic worker runtime");
    let rt2 = w2.runtime_state().expect("basic worker runtime");

    let wrapped = without_runtime_state(Arc::clone(&w2));
    assert!(PoolRoutingSummary::from_workers(&[Arc::clone(&w1), wrapped]).is_none());
    assert_eq!(rt1.live_routing_summary_count(), 0);
    assert_eq!(rt2.live_routing_summary_count(), 0);

    let summary =
        PoolRoutingSummary::from_workers(&[Arc::clone(&w1), Arc::clone(&w2), Arc::clone(&w1)])
            .expect("basic workers yield a summary");
    assert_eq!(summary.len(), 3);
    assert!(!summary.is_empty());
    assert!(summary.all_available());
    assert_eq!(rt1.live_routing_summary_count(), 1);
    assert_eq!(rt2.live_routing_summary_count(), 1);

    assert!(w1.set_overloaded(true));
    assert!(!summary.all_available());
    let snap = summary.try_snapshot().expect("quiescent snapshot");
    assert_eq!(snap.count(PublishedRouting::Available), 1);
    assert_eq!(snap.count(PublishedRouting::Overloaded), 2);

    assert!(w1.set_overloaded(false));
    assert!(summary.all_available());
    drop(summary);
    assert_eq!(rt1.live_routing_summary_count(), 0);
    assert_eq!(rt2.live_routing_summary_count(), 0);
}

#[test]
fn by_worker_type_builds_one_summary_a_part() {
    use crate::test_support::without_runtime_state;

    let of_type = |url: &str, worker_type| -> Arc<dyn Worker> {
        let builder = BasicWorkerBuilder::new(url).worker_type(worker_type);
        let worker = Arc::new(builder.health_config(no_health_check()).build());
        worker.set_status(WorkerStatus::Ready);
        worker
    };
    let first = of_type("http://bt-regular-1:8000", WorkerType::Regular);
    let second = of_type("http://bt-regular-2:8000", WorkerType::Regular);
    let prefill = of_type("http://bt-prefill:8000", WorkerType::Prefill);
    let decode = of_type("http://bt-decode:8000", WorkerType::Decode);
    let workers = [
        Arc::clone(&first),
        Arc::clone(&prefill),
        without_runtime_state(Arc::clone(&decode)),
        Arc::clone(&second),
    ];
    let part_of = |worker_type| match worker_type {
        WorkerType::Regular => 0,
        WorkerType::Prefill => 1,
        WorkerType::Decode => 2,
        WorkerType::Encode => 3,
    };
    let attached = |worker: &Arc<dyn Worker>| {
        let state = worker.runtime_state().expect("basic worker runtime");
        state.live_routing_summary_count()
    };

    let [regulars, prefills, decodes, encoders] =
        PoolRoutingSummary::by_worker_type(&workers, part_of);
    let regulars = regulars.expect("the regular workers' summary");
    let prefills = prefills.expect("the prefill's summary");
    assert_eq!((regulars.len(), prefills.len()), (2, 1));
    assert!(decodes.is_none(), "a part with a custom worker");
    assert!(encoders.is_none(), "a part with no worker");
    let counts = [&first, &second, &prefill, &decode].map(attached);
    assert_eq!(counts, [1, 1, 1, 0], "one summary a worker of a part");

    // Each summary follows its own part's workers.
    assert!(regulars.all_available() && prefills.all_available());
    assert!(second.set_overloaded(true));
    assert!(!regulars.all_available() && prefills.all_available());
    assert!(second.set_overloaded(false));
    drop((regulars, prefills));

    // A type whose part is past the last is in no summary.
    let [regulars, prefills] = PoolRoutingSummary::by_worker_type(&workers, part_of);
    let lens = [regulars, prefills].map(|part| part.map(|summary| summary.len()));
    assert_eq!(lens, [Some(2), Some(1)]);
    assert_eq!(attached(&decode), 0);
}

#[test]
fn all_available_in_rejects_post_load_writer_race() {
    for pause_point in [
        HOOK_AFTER_MARK_IN_FLIGHT,
        HOOK_MID_COUNT_MOVE,
        HOOK_AFTER_COUNT_MOVE,
    ] {
        let worker = test_worker("http://aa-race-solo:8000");
        worker.set_status(WorkerStatus::Ready);
        let summary = summary_of(&[Arc::clone(&worker)]);

        let start = Arc::new(Signal::default());
        let entered = Arc::new(Signal::default());
        let release = Arc::new(Signal::default());

        let available = thread::scope(|scope| {
            let _start_drop = FireOnDrop(Arc::clone(&start));
            let _release_drop = FireOnDrop(Arc::clone(&release));
            let worker_w = Arc::clone(&worker);
            let start_w = Arc::clone(&start);
            let entered_w = Arc::clone(&entered);
            let release_w = Arc::clone(&release);
            let writer = scope.spawn(move || {
                let _entered_on_drop = FireOnDrop(Arc::clone(&entered_w));
                let _hook = set_hook(move |point| {
                    if point == pause_point {
                        entered_w.fire();
                        release_w.wait();
                    }
                });
                start_w.wait();
                let _ = worker_w.set_overloaded(true);
            });

            let start_r = Arc::clone(&start);
            let entered_r = Arc::clone(&entered);
            let _reader_hook = set_hook(move |point| {
                if point == HOOK_AFTER_POOL_0 {
                    start_r.fire();
                    entered_r.wait();
                }
            });
            let res = summary.all_available();
            release.fire();
            writer.join().expect("writer finished");
            res
        });
        assert!(
            !available,
            "all_available accepted raced read at pause point {pause_point}"
        );
    }

    let prefill = test_worker("http://aa-race-p:8000");
    let decode = test_worker("http://aa-race-d:8000");
    let encode = test_worker("http://aa-race-e:8000");
    for w in [&prefill, &decode, &encode] {
        w.set_status(WorkerStatus::Ready);
    }
    let _ = decode.set_overloaded(true);
    let p_sum = summary_of(&[Arc::clone(&prefill)]);
    let d_sum = summary_of(&[Arc::clone(&decode)]);
    let e_sum = summary_of(&[Arc::clone(&encode)]);

    let start = Arc::new(Signal::default());
    let entered = Arc::new(Signal::default());
    let release = Arc::new(Signal::default());
    let pair_ok = thread::scope(|scope| {
        let _start_drop = FireOnDrop(Arc::clone(&start));
        let _release_drop = FireOnDrop(Arc::clone(&release));
        let prefill_w = Arc::clone(&prefill);
        let start_w = Arc::clone(&start);
        let entered_w = Arc::clone(&entered);
        let release_w = Arc::clone(&release);
        let writer = scope.spawn(move || {
            let _entered_on_drop = FireOnDrop(Arc::clone(&entered_w));
            let _hook = set_hook(move |point| {
                if point == HOOK_AFTER_COUNT_MOVE {
                    entered_w.fire();
                    release_w.wait();
                }
            });
            start_w.wait();
            prefill_w.set_status(WorkerStatus::NotReady);
        });
        let decode_r = Arc::clone(&decode);
        let start_r = Arc::clone(&start);
        let entered_r = Arc::clone(&entered);
        let _reader_hook = set_hook(move |point| {
            if point == HOOK_AFTER_POOL_0 {
                start_r.fire();
                entered_r.wait();
                let _ = decode_r.set_overloaded(false);
            }
        });
        let res = PoolRoutingSummary::all_available_in([&*p_sum, &*d_sum]);
        release.fire();
        writer.join().expect("writer finished");
        res
    });
    assert!(!pair_ok, "all_available_in pair accepted impossible state");

    prefill.set_status(WorkerStatus::Ready);
    let _ = encode.set_overloaded(true);
    let start = Arc::new(Signal::default());
    let entered = Arc::new(Signal::default());
    let release = Arc::new(Signal::default());
    let triple_ok = thread::scope(|scope| {
        let _start_drop = FireOnDrop(Arc::clone(&start));
        let _release_drop = FireOnDrop(Arc::clone(&release));
        let decode_w = Arc::clone(&decode);
        let start_w = Arc::clone(&start);
        let entered_w = Arc::clone(&entered);
        let release_w = Arc::clone(&release);
        let writer = scope.spawn(move || {
            let _entered_on_drop = FireOnDrop(Arc::clone(&entered_w));
            let _hook = set_hook(move |point| {
                if point == HOOK_AFTER_COUNT_MOVE {
                    entered_w.fire();
                    release_w.wait();
                }
            });
            start_w.wait();
            decode_w.set_status(WorkerStatus::NotReady);
        });
        let encode_r = Arc::clone(&encode);
        let start_r = Arc::clone(&start);
        let entered_r = Arc::clone(&entered);
        let _reader_hook = set_hook(move |point| {
            if point == HOOK_AFTER_POOL_1 {
                start_r.fire();
                entered_r.wait();
                let _ = encode_r.set_overloaded(false);
            }
        });
        let res = PoolRoutingSummary::all_available_in([&*p_sum, &*d_sum, &*e_sum]);
        release.fire();
        writer.join().expect("writer finished");
        res
    });
    assert!(
        !triple_ok,
        "all_available_in triple accepted impossible state"
    );
}

#[test]
fn snapshot_attachment_does_not_block_behind_routing_state_update() {
    use std::sync::mpsc;

    use crate::{
        model_card::ModelCard,
        registry::{RoutingPool, RoutingSnapshot, WorkerRegistry},
    };

    let make = |url: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m1"))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let w1 = make("grpc://nb-1:8000");
    let w2 = make("grpc://nb-2:8000");
    registry.register(Arc::clone(&w1)).expect("register w1");

    let entered = Arc::new(Signal::default());
    let release = Arc::new(Signal::default());
    let (model_sum, dup_sum) = thread::scope(|scope| {
        let _release_on_drop = FireOnDrop(Arc::clone(&release));
        let w1_writer = Arc::clone(&w1);
        let entered_w = Arc::clone(&entered);
        let release_w = Arc::clone(&release);
        let mut fired = false;
        let writer = scope.spawn(move || {
            let _entered_on_drop = FireOnDrop(Arc::clone(&entered_w));
            let _hook = set_hook(move |point| {
                if point == HOOK_MID_COUNT_MOVE && !fired {
                    fired = true;
                    entered_w.fire();
                    release_w.wait();
                }
            });
            assert!(w1_writer.set_overloaded(true));
        });

        entered.wait();

        let (tx, rx) = mpsc::channel();
        let reg_ref = &registry;
        let w1_reg = Arc::clone(&w1);
        let w2_reg = Arc::clone(&w2);
        let registrar = scope.spawn(move || {
            reg_ref
                .register(Arc::clone(&w2_reg))
                .expect("register w2 while w1 notify holds routing_summaries");
            let gen = reg_ref.generation("m1");
            let model_sum = Arc::clone(
                gen.pool_summary(RoutingPool::GrpcPipelineRegular)
                    .expect("model summary"),
            );
            let dup_sum = PoolRoutingSummary::from_workers(&[
                Arc::clone(&w1_reg),
                Arc::clone(&w2_reg),
                w1_reg,
            ])
            .expect("dup summary");
            let _ = tx.send((model_sum, dup_sum));
        });

        let result = rx.recv_timeout(Duration::from_secs(1));
        if let Ok((ref model_sum, ref dup_sum)) = result {
            assert!(
                model_sum.try_snapshot().is_none(),
                "summary with deferred attach must stay in-flight until writer releases"
            );
            assert!(
                dup_sum.try_snapshot().is_none(),
                "duplicate summary with deferred attach must stay in-flight until writer releases"
            );
        }
        release.fire();
        writer.join().expect("writer finished");
        registrar.join().expect("registrar finished");
        result.expect("snapshot registration must not block behind routing-state update")
    });

    let snap = model_sum.try_snapshot().expect("quiescent model summary");
    assert_eq!(snap.count(PublishedRouting::Available), 1);
    assert_eq!(snap.count(PublishedRouting::Overloaded), 1);

    let dup_snap = dup_sum.try_snapshot().expect("quiescent dup summary");
    assert_eq!(dup_snap.count(PublishedRouting::Available), 1);
    assert_eq!(dup_snap.count(PublishedRouting::Overloaded), 2);

    assert!(w1.set_overloaded(false));
    assert!(model_sum.all_available());
    assert!(dup_sum.all_available());
}

#[test]
fn concurrent_nonblocking_attach_and_state_updates_converge_without_torn_counts() {
    use crate::{
        model_card::ModelCard,
        registry::{Generation, RoutingPool, RoutingSnapshot},
    };

    let make = |url: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let w1 = make("grpc://stress-1:8000");
    let w2 = make("grpc://stress-2:8000");
    let members: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1), Arc::clone(&w2)]);
    let dup_slice = [Arc::clone(&w1), Arc::clone(&w2), Arc::clone(&w1)];

    struct FinishReader<'a>(&'a AtomicUsize);
    impl Drop for FinishReader<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }

    const READERS: usize = 2;
    const ITERS_PER_READER: usize = 512;
    const KEPT_PER_READER: usize = 32;

    let start = Barrier::new(READERS + 1);
    let readers_left = AtomicUsize::new(READERS);
    let kept: Mutex<Vec<(Arc<PoolRoutingSummary>, Arc<PoolRoutingSummary>)>> =
        Mutex::new(Vec::new());
    thread::scope(|scope| {
        let w1_ref = &w1;
        let start_ref = &start;
        let readers_left_ref = &readers_left;
        scope.spawn(move || {
            start_ref.wait();
            while readers_left_ref.load(Ordering::Acquire) > 0 {
                let _ = w1_ref.set_overloaded(true);
                let _ = w1_ref.set_overloaded(false);
            }
        });
        for _ in 0..READERS {
            let members = Arc::clone(&members);
            let dup = dup_slice.clone();
            let kept = &kept;
            scope.spawn(move || {
                let _finish = FinishReader(readers_left_ref);
                start_ref.wait();
                let mut local = Vec::with_capacity(KEPT_PER_READER);
                for iter in 0..ITERS_PER_READER {
                    let snap = RoutingSnapshot::of(Arc::clone(&members));
                    let s1 = Arc::clone(
                        snap.pool_summary(RoutingPool::GrpcPipelineRegular)
                            .expect("summary"),
                    );
                    let s2 = PoolRoutingSummary::from_workers(&dup).expect("dup");
                    if let Some(p) = s1.try_snapshot() {
                        let avail = p.count(PublishedRouting::Available);
                        let over = p.count(PublishedRouting::Overloaded);
                        assert!(
                            (avail == 2 && over == 0) || (avail == 1 && over == 1),
                            "torn pool summary: avail={avail} over={over}"
                        );
                    }
                    if let Some(p) = s2.try_snapshot() {
                        let avail = p.count(PublishedRouting::Available);
                        let over = p.count(PublishedRouting::Overloaded);
                        assert!(
                            (avail == 3 && over == 0) || (avail == 1 && over == 2),
                            "torn dup summary: avail={avail} over={over}"
                        );
                    }
                    if iter % (ITERS_PER_READER / KEPT_PER_READER) == 0 {
                        local.push((s1, s2));
                    }
                }
                kept.lock().expect("kept").extend(local);
            });
        }
    });

    let _ = w1.set_overloaded(false);
    let kept = kept.into_inner().expect("kept");
    assert_eq!(kept.len(), READERS * KEPT_PER_READER);
    for (s1, s2) in kept {
        let p1 = s1.try_snapshot().expect("settled s1");
        assert_eq!(p1.count(PublishedRouting::Available), 2);
        assert_eq!(p1.count(PublishedRouting::Overloaded), 0);
        let p2 = s2.try_snapshot().expect("settled s2");
        assert_eq!(p2.count(PublishedRouting::Available), 3);
        assert_eq!(p2.count(PublishedRouting::Overloaded), 0);
    }
}

#[test]
fn deferred_attachments_past_in_flight_bit_width_stay_in_flight_until_drained() {
    let rt = Arc::new(WorkerRuntime::new(
        "http://overflow-attach:8000",
        WorkerStatus::Ready,
    ));
    rt.swap_published_state(AVAILABLE_CODE);

    let guard = rt.lock_routing_summaries_for_test();
    let count = 1usize << 20;
    let runtimes = vec![Arc::clone(&rt); count];
    let summary = PoolRoutingSummary::from_runtimes(&runtimes);
    assert!(
        summary.try_snapshot().is_none(),
        "summary with 2^20 deferred attachments must stay in-flight until drained"
    );
    drop(guard);

    let snap = summary
        .try_snapshot()
        .expect("summary settles after lock release");
    assert_eq!(summary.len(), count);
    assert_eq!(snap.count(PublishedRouting::Available), count);
    assert!(summary.all_available());

    rt.swap_published_state(6); // Overloaded
    let snap = summary.try_snapshot().expect("post-transition snapshot");
    assert_eq!(snap.count(PublishedRouting::Available), 0);
    assert_eq!(snap.count(PublishedRouting::Overloaded), count);
}

#[test]
fn three_model_worker_compacts_overflow_summary_into_freed_inline_slot_across_fleet_swaps() {
    use crate::{
        model_card::ModelCard,
        registry::{RoutingPool, RoutingSnapshot, WorkerRegistry},
    };

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let three_model: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://three-model:8000")
            .models(vec![
                ModelCard::new("m0"),
                ModelCard::new("m1"),
                ModelCard::new("m2"),
            ])
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build(),
    );
    three_model.set_status(WorkerStatus::Ready);
    let rt = three_model.runtime_state().expect("basic worker runtime");
    registry
        .register(Arc::clone(&three_model))
        .expect("register 3-model worker");
    assert_eq!(rt.live_routing_summary_count(), 4);
    assert_eq!(rt.routing_summary_overflow_len(), 0);

    for join in 0..=4usize {
        if join > 0 {
            let extra: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://unrelated-{join}:8000"))
                    .model(ModelCard::new(format!("u{join}")))
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .build(),
            );
            extra.set_status(WorkerStatus::Ready);
            registry.register(extra).expect("register unrelated worker");
        }

        assert!(three_model.set_overloaded(true));
        assert_eq!(rt.live_routing_summary_count(), 4, "join {join}");
        assert_eq!(
            rt.routing_summary_overflow_len(),
            0,
            "join {join}: fleet summary stayed in overflow after transition"
        );
        for model in ["m0", "m1", "m2"] {
            let gen = registry.generation(model);
            let snap = gen
                .pool_summary(RoutingPool::GrpcPipelineRegular)
                .expect("model summary")
                .try_snapshot()
                .expect("quiescent model summary");
            assert_eq!(
                snap.count(PublishedRouting::Overloaded),
                1,
                "join {join} {model}"
            );
        }
        let global_snap = registry
            .global_generation()
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("fleet summary")
            .try_snapshot()
            .expect("quiescent fleet summary");
        assert_eq!(
            global_snap.count(PublishedRouting::Overloaded),
            1,
            "join {join}"
        );
        assert_eq!(
            global_snap.count(PublishedRouting::Available),
            join,
            "join {join}"
        );

        assert!(three_model.set_overloaded(false));
        assert_eq!(rt.routing_summary_overflow_len(), 0, "join {join} recovery");
        assert!(registry
            .global_generation()
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("fleet summary")
            .all_available());
    }
}

#[test]
fn push_compacts_overflow_into_freed_inline_slots_and_preserves_weight() {
    let w = test_worker("http://compact-push:8000");
    w.set_status(WorkerStatus::Ready);
    let rt = w.runtime_state().expect("basic worker runtime");

    let s0 = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
    let s1 = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
    let s2 = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
    let s3 = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
    let dup = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt), Arc::clone(&rt)]);
    assert_eq!(rt.live_routing_summary_count(), 5);
    assert_eq!(rt.routing_summary_overflow_len(), 1);

    drop(s1);
    drop(s3);
    let s4 = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
    assert_eq!(rt.live_routing_summary_count(), 4);
    assert_eq!(
        rt.routing_summary_overflow_len(),
        0,
        "push must promote live overflow entry into remaining freed inline slot"
    );

    assert!(w.set_overloaded(true));
    let dup_snap = dup.try_snapshot().expect("quiescent dup summary");
    assert_eq!(dup_snap.count(PublishedRouting::Overloaded), 2);
    assert_eq!(dup_snap.count(PublishedRouting::Available), 0);
    for s in [&s0, &s2, &s4] {
        let snap = s.try_snapshot().expect("quiescent summary");
        assert_eq!(snap.count(PublishedRouting::Overloaded), 1);
    }

    assert!(w.set_overloaded(false));
    assert!(dup.all_available());
    assert!(s0.all_available() && s2.all_available() && s4.all_available());
}

#[test]
fn concurrent_attach_and_publish_state_never_strands_or_loses_deltas() {
    let w1: Arc<dyn Worker> = test_worker("http://fastpath-1:8000");
    let w2: Arc<dyn Worker> = test_worker("http://fastpath-2:8000");
    w1.set_status(WorkerStatus::Ready);
    w2.set_status(WorkerStatus::Ready);
    let pool = [Arc::clone(&w1), Arc::clone(&w2)];
    let dup_pool = [Arc::clone(&w1), Arc::clone(&w2), Arc::clone(&w1)];

    const ATTACHERS: usize = 4;
    const ITERS: usize = 1_000;
    let start = Barrier::new(ATTACHERS + 2);
    let attachers_left = AtomicUsize::new(ATTACHERS);
    let kept: Mutex<Vec<(Arc<PoolRoutingSummary>, Arc<PoolRoutingSummary>)>> =
        Mutex::new(Vec::new());

    struct Finish<'a>(&'a AtomicUsize);
    impl Drop for Finish<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }

    thread::scope(|scope| {
        for worker in [&w1, &w2] {
            let start_ref = &start;
            let left_ref = &attachers_left;
            scope.spawn(move || {
                start_ref.wait();
                while left_ref.load(Ordering::Acquire) > 0 {
                    let _ = worker.set_overloaded(true);
                    let _ = worker.set_overloaded(false);
                }
            });
        }
        for _ in 0..ATTACHERS {
            let start_ref = &start;
            let left_ref = &attachers_left;
            let pool_ref = &pool;
            let dup_ref = &dup_pool;
            let kept_ref = &kept;
            scope.spawn(move || {
                let _finish = Finish(left_ref);
                start_ref.wait();
                let mut local = Vec::with_capacity(ITERS);
                for _ in 0..ITERS {
                    let s1 = PoolRoutingSummary::from_workers(pool_ref).expect("pool summary");
                    let s2 = PoolRoutingSummary::from_workers(dup_ref).expect("dup summary");
                    if let Some(snap) = s1.try_snapshot() {
                        assert_eq!(
                            snap.count(PublishedRouting::Available)
                                + snap.count(PublishedRouting::Overloaded),
                            2
                        );
                    }
                    if let Some(snap) = s2.try_snapshot() {
                        assert_eq!(
                            snap.count(PublishedRouting::Available)
                                + snap.count(PublishedRouting::Overloaded),
                            3
                        );
                    }
                    local.push((s1, s2));
                }
                kept_ref.lock().expect("kept lock").extend(local);
            });
        }
    });

    let kept = kept.into_inner().expect("kept");
    assert_eq!(kept.len(), ATTACHERS * ITERS);
    // Check quiescence BEFORE any further state write can rescue a stranded pending node.
    let w1_over = usize::from(w1.is_overloaded());
    let w2_over = usize::from(w2.is_overloaded());
    let want_s1_over = w1_over + w2_over;
    let want_s2_over = 2 * w1_over + w2_over;
    for (idx, (s1, s2)) in kept.iter().enumerate() {
        let p1 = s1
            .try_snapshot()
            .unwrap_or_else(|| panic!("summary s1[{idx}] stranded in-flight"));
        assert_eq!(
            p1.count(PublishedRouting::Overloaded),
            want_s1_over,
            "s1[{idx}]"
        );
        assert_eq!(
            p1.count(PublishedRouting::Available),
            2 - want_s1_over,
            "s1[{idx}]"
        );
        let p2 = s2
            .try_snapshot()
            .unwrap_or_else(|| panic!("summary s2[{idx}] stranded in-flight"));
        assert_eq!(
            p2.count(PublishedRouting::Overloaded),
            want_s2_over,
            "s2[{idx}]"
        );
        assert_eq!(
            p2.count(PublishedRouting::Available),
            3 - want_s2_over,
            "s2[{idx}]"
        );
    }

    let _ = w1.set_overloaded(false);
    let _ = w2.set_overloaded(false);
    assert!(w1.set_overloaded(true));
    for (idx, (s1, s2)) in kept.iter().enumerate() {
        let p1 = s1.try_snapshot().expect("settled s1 after transition");
        assert_eq!(p1.count(PublishedRouting::Available), 1, "s1[{idx}]");
        assert_eq!(p1.count(PublishedRouting::Overloaded), 1, "s1[{idx}]");
        let p2 = s2.try_snapshot().expect("settled s2 after transition");
        assert_eq!(p2.count(PublishedRouting::Available), 1, "s2[{idx}]");
        assert_eq!(p2.count(PublishedRouting::Overloaded), 2, "s2[{idx}]");
    }
}

#[test]
fn deferred_attach_across_unlock_and_drain_race_windows_never_strands() {
    use std::sync::mpsc;

    const HOOK_BEFORE_UNLOCK: u8 = 13;
    const HOOK_BEFORE_SET_PENDING_FLAG: u8 = 14;
    const HOOK_BETWEEN_CLEAR_AND_TAKE: u8 = 15;
    const HOOK_WAIT: Duration = Duration::from_secs(5);

    // Window 1: producer arrives after drain_pending saw false, before drop(guard).
    let w = test_worker("http://race-w1:8000");
    w.set_status(WorkerStatus::Ready);
    let rt = w.runtime_state().expect("basic worker runtime");
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let release = Arc::new(Signal::default());
    let summary = thread::scope(|scope| {
        let _release_drop = FireOnDrop(Arc::clone(&release));
        let w_ref = &w;
        let release_w = Arc::clone(&release);
        let mut fired = false;
        let writer = scope.spawn(move || {
            let _hook = set_hook(move |point| {
                if point == HOOK_BEFORE_UNLOCK && !fired {
                    fired = true;
                    let _ = entered_tx.send(());
                    release_w.wait();
                }
            });
            assert!(w_ref.set_overloaded(true));
        });
        entered_rx
            .recv_timeout(HOOK_WAIT)
            .expect("window 1 hook 13 must fire");
        let summary = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
        assert!(
            summary.try_snapshot().is_none(),
            "deferred attach must wait for writer post-unlock rescue"
        );
        release.fire();
        writer.join().expect("writer finished");
        summary
    });
    let snap = summary.try_snapshot().expect("window 1 must settle");
    assert_eq!(snap.count(PublishedRouting::Overloaded), 1);

    // Window 2: producer pauses after rcu push, before setting flag; writer finishes and exits.
    let w = test_worker("http://race-w2:8000");
    w.set_status(WorkerStatus::Ready);
    let rt = w.runtime_state().expect("basic worker runtime");
    let guard = rt.lock_routing_summaries_for_test();
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let release = Arc::new(Signal::default());
    let summary = thread::scope(|scope| {
        let _release_drop = FireOnDrop(Arc::clone(&release));
        let rt_p = Arc::clone(&rt);
        let release_p = Arc::clone(&release);
        let producer = scope.spawn(move || {
            let _hook = set_hook(move |point| {
                if point == HOOK_BEFORE_SET_PENDING_FLAG {
                    let _ = entered_tx.send(());
                    release_p.wait();
                }
            });
            PoolRoutingSummary::from_runtimes(&[rt_p])
        });
        entered_rx
            .recv_timeout(HOOK_WAIT)
            .expect("window 2 hook 14 must fire");
        drop(guard);
        assert!(w.set_overloaded(true));
        release.fire();
        producer.join().expect("producer finished")
    });
    let snap = summary.try_snapshot().expect("window 2 must settle");
    assert_eq!(snap.count(PublishedRouting::Overloaded), 1);

    // Window 3: second producer arrives between clearing flag and taking pending_summaries.
    let w = test_worker("http://race-w3:8000");
    w.set_status(WorkerStatus::Ready);
    let rt = w.runtime_state().expect("basic worker runtime");
    let locked = Arc::new(Signal::default());
    let s0_queued = Arc::new(Signal::default());
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let release = Arc::new(Signal::default());
    let (s0, s1) = thread::scope(|scope| {
        let _s0_drop = FireOnDrop(Arc::clone(&s0_queued));
        let _release_drop = FireOnDrop(Arc::clone(&release));
        let rt_c = Arc::clone(&rt);
        let locked_c = Arc::clone(&locked);
        let s0_queued_c = Arc::clone(&s0_queued);
        let release_c = Arc::clone(&release);
        let mut fired = false;
        let drainer = scope.spawn(move || {
            let _locked_drop = FireOnDrop(Arc::clone(&locked_c));
            let guard = rt_c.lock_routing_summaries_for_test();
            locked_c.fire();
            s0_queued_c.wait();
            let _hook = set_hook(move |point| {
                if point == HOOK_BETWEEN_CLEAR_AND_TAKE && !fired {
                    fired = true;
                    let _ = entered_tx.send(());
                    release_c.wait();
                }
            });
            drop(guard);
        });
        locked.wait();
        let s0 = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
        s0_queued.fire();
        entered_rx
            .recv_timeout(HOOK_WAIT)
            .expect("window 3 hook 15 must fire");
        let s1 = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
        release.fire();
        drainer.join().expect("drainer finished");
        (s0, s1)
    });
    assert_eq!(
        s0.try_snapshot()
            .expect("window 3 s0 settles")
            .count(PublishedRouting::Available),
        1
    );
    assert_eq!(
        s1.try_snapshot()
            .expect("window 3 s1 settles")
            .count(PublishedRouting::Available),
        1
    );
    assert!(w.set_overloaded(true));
    assert_eq!(
        s0.try_snapshot()
            .expect("s0 post-transition")
            .count(PublishedRouting::Overloaded),
        1
    );
    assert_eq!(
        s1.try_snapshot()
            .expect("s1 post-transition")
            .count(PublishedRouting::Overloaded),
        1
    );
}

#[test]
fn selection_overloaded_and_has_available_match_live_scan_across_states() {
    use crate::health::circuit_breaker::CircuitBreakerConfig;

    let make = |url: &str, timeout_secs: u64| {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    timeout_duration: Duration::from_secs(timeout_secs),
                    ..Default::default()
                })
                .build(),
        )
    };
    let live_selection_overloaded = |workers: &[Arc<BasicWorker>], saturated: bool| {
        let mut ready = workers
            .iter()
            .filter(|w| w.is_healthy() && w.circuit_breaker_can_execute())
            .peekable();
        ready.peek().is_some() && (saturated || ready.all(|w| w.is_overloaded()))
    };
    let live_has_available =
        |workers: &[Arc<BasicWorker>]| workers.iter().any(|w| w.is_available());

    let empty = PoolRoutingSummary::from_runtimes(&[]);
    let empty_snap = empty.try_snapshot().expect("empty");
    assert_eq!(empty_snap.selection_overloaded(false), Some(false));
    assert_eq!(empty_snap.selection_overloaded(true), Some(false));
    assert_eq!(empty_snap.has_available(), Some(false));

    let a = make("http://so-a:8000", 3600);
    let b = make("http://so-b:8000", 3600);
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let summary = summary_of(&workers);

    let check = |expected_false: Option<bool>,
                 expected_true: Option<bool>,
                 expected_avail: Option<bool>| {
        let snap = summary.try_snapshot().expect("quiescent");
        assert_eq!(snap.selection_overloaded(false), expected_false);
        assert_eq!(snap.selection_overloaded(true), expected_true);
        assert_eq!(snap.has_available(), expected_avail);
        if let Some(v) = expected_false {
            assert_eq!(v, live_selection_overloaded(&workers, false));
        }
        if let Some(v) = expected_true {
            assert_eq!(v, live_selection_overloaded(&workers, true));
        }
        if let Some(v) = expected_avail {
            assert_eq!(v, live_has_available(&workers));
        }
    };

    // Unpublished workers fall back.
    check(None, None, None);

    // All NotReady -> definite false for all verdicts.
    a.set_status(WorkerStatus::NotReady);
    b.set_status(WorkerStatus::Draining);
    check(Some(false), Some(false), Some(false));

    // All Overloaded + NotReady -> definite true for selection_overloaded, false for available.
    a.set_status(WorkerStatus::Ready);
    assert!(a.set_overloaded(true));
    check(Some(true), Some(true), Some(false));

    // Overloaded + OverloadedBreakerOpen -> definite true for selection_overloaded, false for available.
    b.set_status(WorkerStatus::Ready);
    assert!(b.set_overloaded(true));
    b.record_circuit_breaker_outcome(false);
    check(Some(true), Some(true), Some(false));

    // Only OverloadedBreakerOpen + NotReady -> must fall back so an expired breaker can half-open.
    a.set_status(WorkerStatus::NotReady);
    check(None, None, Some(false));

    // Ready + StalledRoutable + Overloaded -> definite false (saturated=false), true (saturated=true), false (available).
    a.set_status(WorkerStatus::Ready);
    assert!(a.set_overloaded(false));
    assert!(a.set_stall(Some(StallReason::Wedged)));
    check(Some(false), Some(true), Some(false));

    // Stalled + breaker open (Other) alongside Overloaded -> must fall back for saturated=false.
    b.reset_circuit_breaker();
    a.record_circuit_breaker_outcome(false);
    check(None, Some(true), None);

    // One Available + one Overloaded -> definite false (saturated=false), true (saturated=true), true (available).
    a.reset_circuit_breaker();
    assert!(a.set_stall(None));
    check(Some(false), Some(true), Some(true));

    // Expired open breaker on overloaded worker is caught via None fallback when no other worker is Overloaded.
    let exp = make("http://so-exp:8000", 0);
    exp.set_status(WorkerStatus::Ready);
    assert!(exp.set_overloaded(true));
    exp.record_circuit_breaker_outcome(false);
    let exp_sum = summary_of(&[Arc::clone(&exp)]);
    let snap = exp_sum.try_snapshot().expect("quiescent");
    assert_eq!(snap.selection_overloaded(false), None);
    assert_eq!(snap.selection_overloaded(true), None);
    assert!(live_selection_overloaded(&[Arc::clone(&exp)], false));
    let after = exp_sum.try_snapshot().expect("quiescent after half-open");
    assert_eq!(after.selection_overloaded(false), Some(true));
    assert_eq!(after.selection_overloaded(true), Some(true));
}

#[test]
fn summary_invalidates_before_routing_state_change_is_exposed() {
    use std::time::Instant;

    let worker = test_worker("http://paused-not-ready:8000");
    worker.set_status(WorkerStatus::Ready);
    assert!(worker.set_overloaded(true));
    let summary = summary_of(&[Arc::clone(&worker)]);
    assert_eq!(
        summary
            .try_snapshot()
            .expect("quiescent")
            .selection_overloaded(false),
        Some(true)
    );

    let rt = worker.runtime_state().expect("basic worker runtime");
    let publish_guard = rt.publish_lock();
    let w_bg = Arc::clone(&worker);
    let handle = thread::spawn(move || {
        w_bg.set_status(WorkerStatus::NotReady);
    });

    let deadline = Instant::now() + Duration::from_secs(2);
    while worker.status() != WorkerStatus::NotReady {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for status store before publish_lock"
        );
        thread::yield_now();
    }
    assert!(!worker.routing_state().healthy);

    let during_existing = summary.try_snapshot();
    let fresh = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);
    let during_fresh = fresh.try_snapshot();
    drop(publish_guard);
    handle.join().expect("status transition finished");

    assert!(
        during_existing.is_none(),
        "existing summary must stay invalid while NotReady transition is unpublished"
    );
    assert!(
        during_fresh.is_none(),
        "summary attached mid-transition must stay invalid until publication completes"
    );
    assert_eq!(
        summary
            .try_snapshot()
            .expect("settled existing")
            .selection_overloaded(false),
        Some(false)
    );
    assert_eq!(
        fresh
            .try_snapshot()
            .expect("settled fresh")
            .selection_overloaded(false),
        Some(false)
    );
}

#[test]
fn breaker_ownership_change_invalidates_retained_summaries() {
    let make = |url: &str, failure_threshold: u32| {
        let w = Arc::new(
            BasicWorkerBuilder::new(url)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    timeout_duration: Duration::from_secs(3600),
                    ..Default::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let overloaded = make("http://brk-a:8000", 1);
    assert!(overloaded.set_overloaded(true));
    let old_peer = make("http://brk-b:8000", 1);
    old_peer.record_circuit_breaker_outcome(false);
    assert!(!old_peer.circuit_breaker_can_execute());

    let retained = PoolRoutingSummary::from_workers(&[
        Arc::clone(&overloaded) as Arc<dyn Worker>,
        Arc::clone(&old_peer) as Arc<dyn Worker>,
    ])
    .expect("retained summary");

    // Replacement with matching config keeps breaker shared and summary valid.
    let same_cfg = make("http://brk-b:8000", 1);
    assert!(same_cfg.inherit_shared_state_from(old_peer.as_ref()));
    assert!(
        retained.try_snapshot().is_some(),
        "matching breaker config keeps retained summary valid"
    );

    // Replacement with different config takes a fresh closed breaker and must invalidate retained summaries.
    let diff_cfg = make("http://brk-b:8000", 2);
    assert!(diff_cfg.inherit_shared_state_from(same_cfg.as_ref()));
    assert!(
        retained.try_snapshot().is_none(),
        "breaker ownership change must invalidate retained summaries"
    );

    // Fresh summary over the replacement pair stays valid and O(1).
    let fresh = PoolRoutingSummary::from_workers(&[
        Arc::clone(&overloaded) as Arc<dyn Worker>,
        Arc::clone(&diff_cfg) as Arc<dyn Worker>,
    ])
    .expect("fresh summary");
    let snap = fresh.try_snapshot().expect("quiescent fresh summary");
    assert_eq!(snap.selection_overloaded(false), Some(false));
    assert_eq!(snap.has_available(), Some(true));
}

#[test]
fn breaker_ownership_change_blocks_new_summary_before_retirement() {
    let make = |url: &str, failure_threshold: u32| {
        let w = Arc::new(
            BasicWorkerBuilder::new(url)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    timeout_duration: Duration::from_secs(3600),
                    ..Default::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let overloaded = make("http://brk-pre-a:8000", 1);
    assert!(overloaded.set_overloaded(true));
    let old_peer = make("http://brk-pre-b:8000", 1);
    old_peer.record_circuit_breaker_outcome(false);
    assert!(!old_peer.circuit_breaker_can_execute());

    let diff_cfg = make("http://brk-pre-b:8000", 2);
    assert!(diff_cfg.inherit_shared_state_from(old_peer.as_ref()));

    // Before `old_peer.abort_background_tasks()` runs, attaching a summary to `old_peer` must be
    // refused so it cannot observe `diff_cfg`'s closed breaker as available.
    let stale = PoolRoutingSummary::from_workers(&[
        Arc::clone(&overloaded) as Arc<dyn Worker>,
        Arc::clone(&old_peer) as Arc<dyn Worker>,
    ]);
    assert!(
        stale.is_none(),
        "summary attached to old worker after breaker ownership change and before retirement must be refused"
    );

    let fresh = PoolRoutingSummary::from_workers(&[
        Arc::clone(&overloaded) as Arc<dyn Worker>,
        Arc::clone(&diff_cfg) as Arc<dyn Worker>,
    ])
    .expect("fresh summary");
    let snap = fresh.try_snapshot().expect("quiescent fresh summary");
    assert_eq!(snap.selection_overloaded(false), Some(false));
    assert_eq!(snap.has_available(), Some(true));
}

#[test]
fn from_workers_racing_breaker_ownership_change_does_not_return_valid_summary() {
    use std::sync::mpsc;

    const HOOK_BEFORE_SET_PENDING_FLAG: u8 = 14;
    const HOOK_WAIT: Duration = Duration::from_secs(5);

    let make = |url: &str, failure_threshold: u32| {
        let w = Arc::new(
            BasicWorkerBuilder::new(url)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    timeout_duration: Duration::from_secs(3600),
                    ..Default::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let overloaded = make("http://brk-race-a:8000", 1);
    assert!(overloaded.set_overloaded(true));
    let old_peer = make("http://brk-race-b:8000", 1);
    old_peer.record_circuit_breaker_outcome(false);
    let diff_cfg = make("http://brk-race-b:8000", 2);

    let rt = old_peer.runtime_state().expect("runtime");
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let release = Arc::new(Signal::default());

    let raced = thread::scope(|scope| {
        let _release_drop = FireOnDrop(Arc::clone(&release));
        let guard = rt.lock_routing_summaries_for_test();
        let old_p = Arc::clone(&old_peer);
        let overloaded_p = Arc::clone(&overloaded);
        let release_p = Arc::clone(&release);
        let mut fired = false;
        let producer = scope.spawn(move || {
            let _hook = set_hook(move |point| {
                if point == HOOK_BEFORE_SET_PENDING_FLAG && !fired {
                    fired = true;
                    let _ = entered_tx.send(());
                    release_p.wait();
                }
            });
            PoolRoutingSummary::from_workers(&[
                old_p as Arc<dyn Worker>,
                overloaded_p as Arc<dyn Worker>,
            ])
        });

        entered_rx
            .recv_timeout(HOOK_WAIT)
            .expect("hook 14 must fire during deferred attach");
        drop(guard);
        assert!(diff_cfg.inherit_shared_state_from(old_peer.as_ref()));
        release.fire();
        producer.join().expect("producer thread finished")
    });

    assert!(
        raced.as_ref().and_then(|s| s.try_snapshot()).is_none(),
        "from_workers racing breaker ownership change must not yield a valid summary over the replacement's breaker"
    );
}

#[test]
fn readmit_circuit_breaker_does_not_skip_when_threshold_failure_holds_breaker_lock() {
    use std::sync::mpsc;

    const HOOK_BREAKER_BEFORE_LOCK: u8 = 16;
    const HOOK_BREAKER_BEFORE_ROUTING_STORE: u8 = 17;
    const HOOK_WAIT: Duration = Duration::from_secs(5);

    let worker = Arc::new(
        BasicWorkerBuilder::new("http://readmit-race:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::from_secs(3600),
                ..Default::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let summary = summary_of(&[Arc::clone(&worker)]);
    assert_eq!(
        summary
            .try_snapshot()
            .expect("initial snapshot")
            .has_available(),
        Some(true)
    );

    let (fail_entered_tx, fail_entered_rx) = mpsc::channel::<()>();
    let (readmit_entered_tx, readmit_entered_rx) = mpsc::channel::<()>();
    let release_fail = Arc::new(Signal::default());

    let readmitted = thread::scope(|scope| {
        let _release_drop = FireOnDrop(Arc::clone(&release_fail));
        let w_fail = Arc::clone(&worker);
        let rel_fail = Arc::clone(&release_fail);
        let mut fail_fired = false;
        let fail_thread = scope.spawn(move || {
            let _hook = set_hook(move |point| {
                if point == HOOK_BREAKER_BEFORE_ROUTING_STORE && !fail_fired {
                    fail_fired = true;
                    let _ = fail_entered_tx.send(());
                    rel_fail.wait();
                }
            });
            w_fail.record_circuit_breaker_outcome(false);
        });

        fail_entered_rx
            .recv_timeout(HOOK_WAIT)
            .expect("threshold failure must pause under circuit lock before routing store");
        assert_eq!(
            worker.circuit_breaker.load().peek_state(),
            CircuitState::Closed,
            "routing word is not yet published while failure holds circuit lock"
        );

        let w_readmit = Arc::clone(&worker);
        let mut readmit_fired = false;
        let readmit_thread = scope.spawn(move || {
            let _hook = set_hook(move |point| {
                if point == HOOK_BREAKER_BEFORE_LOCK && !readmit_fired {
                    readmit_fired = true;
                    let _ = readmit_entered_tx.send(());
                }
            });
            w_readmit.readmit_circuit_breaker()
        });

        readmit_entered_rx
            .recv_timeout(HOOK_WAIT)
            .expect("readmit must reach breaker lock while failure still holds it");
        release_fail.fire();

        fail_thread.join().expect("failure thread finished");
        readmit_thread.join().expect("readmit thread finished")
    });

    assert!(
        readmitted,
        "readmit_circuit_breaker must transition Open -> HalfOpen after waiting for in-flight threshold failure"
    );
    assert_eq!(
        summary
            .try_snapshot()
            .expect("quiescent snapshot after readmit")
            .has_available(),
        Some(true)
    );
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
    assert!(worker.is_available());

    worker.record_circuit_breaker_outcome(false);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(
        summary
            .try_snapshot()
            .expect("quiescent open snapshot")
            .has_available(),
        None
    );

    let (guard_entered_tx, guard_entered_rx) = mpsc::channel::<()>();
    let release_guard = Arc::new(Signal::default());
    let readmitted_guarded = thread::scope(|scope| {
        let _release_drop = FireOnDrop(Arc::clone(&release_guard));
        let w = Arc::clone(&worker);
        let rel = Arc::clone(&release_guard);
        let mut fired = false;
        let t = scope.spawn(move || {
            let _hook = set_hook(move |point| {
                if point == HOOK_BREAKER_BEFORE_LOCK && !fired {
                    fired = true;
                    let _ = guard_entered_tx.send(());
                    rel.wait();
                }
            });
            w.readmit_circuit_breaker()
        });

        guard_entered_rx
            .recv_timeout(HOOK_WAIT)
            .expect("readmit must reach breaker lock");
        assert!(
            summary.try_snapshot().is_none(),
            "mutation guard must invalidate summary before readmit takes the breaker lock"
        );
        release_guard.fire();
        t.join().expect("guarded readmit thread finished")
    });
    assert!(readmitted_guarded);
    assert_eq!(
        summary
            .try_snapshot()
            .expect("settled snapshot after guarded readmit")
            .has_available(),
        Some(true)
    );
}

#[test]
fn clone_spanning_replace_captures_breaker_generation_and_runtime_coherently() {
    use std::sync::mpsc as std_mpsc;

    let url = "http://clone-span-replace:8000";
    let cfg = CircuitBreakerConfig {
        failure_threshold: 1,
        ..CircuitBreakerConfig::default()
    };
    let build = || {
        let w = Arc::new(
            BasicWorkerBuilder::new(url)
                .health_config(no_health_check())
                .circuit_breaker_config(cfg.clone())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let registry = crate::test_support::WorkerRegistry::new();
    let predecessor = build();
    let id = registry
        .register(Arc::clone(&predecessor) as Arc<dyn Worker>)
        .expect("register predecessor");
    predecessor.record_circuit_breaker_outcome(false);
    assert_eq!(predecessor.circuit_breaker_state(), CircuitState::Open);

    let incoming = build();
    assert_eq!(incoming.circuit_breaker_state(), CircuitState::Closed);

    let (reached_tx, reached_rx) = std_mpsc::channel();
    let (resume_tx, resume_rx) = std_mpsc::channel();

    let cloned = thread::scope(|scope| {
        let incoming_clone = Arc::clone(&incoming);
        let cloner = scope.spawn(move || {
            CLONE_AFTER_BREAKER_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    reached_tx.send(()).expect("clone reached after breaker");
                    resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("resume clone after replace");
                }));
            });
            (*incoming_clone).clone()
        });

        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("clone paused after reading incoming breaker");

        assert!(registry.replace(&id, Arc::clone(&incoming) as Arc<dyn Worker>));
        assert_eq!(incoming.circuit_breaker_state(), CircuitState::Open);

        resume_tx.send(()).expect("release clone");
        cloner.join().expect("clone finished")
    });

    let summary = PoolRoutingSummary::from_workers(&[Arc::clone(&incoming) as Arc<dyn Worker>])
        .expect("incoming live summary");
    let before = summary.try_snapshot().expect("quiescent open summary");
    assert_eq!(before.has_available(), None);
    assert_eq!(before.count(PublishedRouting::Available), 0);

    let cloned_state = cloned.routing_state();
    assert_eq!(
        cloned.circuit_breaker_state(),
        CircuitState::Open,
        "clone spanning replace must not retain the old closed breaker on the new runtime"
    );
    assert!(!cloned_state.can_execute);
    assert!(!incoming.published_available());
    assert!(!incoming.routing_state().can_execute);

    let after = summary
        .try_snapshot()
        .expect("reading clone routing state must not invalidate live pool summary");
    assert_eq!(after.has_available(), None);
    assert_eq!(after.count(PublishedRouting::Available), 0);
}
