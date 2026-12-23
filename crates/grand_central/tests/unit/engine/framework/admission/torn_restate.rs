//! Deterministic regression tests for torn multi-pool restate publication (#14292).

use std::{
    cell::RefCell,
    future::Future,
    panic::{catch_unwind, AssertUnwindSafe},
    pin::pin,
    slice,
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst},
        mpsc, Arc, Mutex,
    },
    task::{Context, Poll, Waker},
    thread,
    time::{Duration, Instant},
};

use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::{
        panicking_reads, ready_worker, WorkerMonitor, WorkerRegistry, PANIC_ROUTING_STATE,
    },
    worker::WorkerStatus,
};

use super::{
    clear_set_step, load_limit, look, on_set_step, worker_id, Admitted, BandEntries, DecisionClock,
    DispatchCredit, Hold, IncrementalSink, Key, LoadLimitRule, LoadLimits, Part, QueuedSample,
    SentSettings, Target, WorkerId, DECODES, FIRST, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    document::{
        spec::{Admission, QueueOrder},
        AppliedSpec, PolicySpec,
    },
    engine::{
        decision::Pair,
        framework::admission::{booked::Under, BandTerms, DeferredDrops, CROSSED},
        in_process::{
            lists::PublishedList,
            pair::{PairAdmission, PairLists},
            InProcess, WorkerLists,
        },
        PartnerClasses, PlaceRequest, Unplaced,
    },
    stages::{cost_terms::CostTerm, StageRegistry},
    tracking::lease::ReleaseReason,
};

type RestateStep = Box<dyn FnMut((WorkerId, u16))>;

thread_local! {
    static RESTATE_STEP: RefCell<Option<RestateStep>> = const { RefCell::new(None) };
}

pub(crate) fn run_the_restate_step(key: (WorkerId, u16)) {
    if let Some(mut step) = RESTATE_STEP.with(RefCell::take) {
        step(key);
        RESTATE_STEP.with(|slot| *slot.borrow_mut() = Some(step));
    }
}

pub(crate) struct RestateHookGuard;

impl Drop for RestateHookGuard {
    fn drop(&mut self) {
        RESTATE_STEP.with(|slot| *slot.borrow_mut() = None);
    }
}

pub(crate) fn on_restate_worker(step: impl FnMut((WorkerId, u16)) + 'static) -> RestateHookGuard {
    RESTATE_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
    RestateHookGuard
}

struct MidGate {
    enter_tx: mpsc::SyncSender<()>,
    exit_rx: Mutex<Option<mpsc::Receiver<()>>>,
    failed: Arc<AtomicBool>,
}

struct MidWaiter {
    enter_rx: mpsc::Receiver<()>,
    exit_tx: mpsc::SyncSender<()>,
    failed: Arc<AtomicBool>,
}

fn mid_gate() -> (MidGate, MidWaiter) {
    let (enter_tx, enter_rx) = mpsc::sync_channel(0);
    let (exit_tx, exit_rx) = mpsc::sync_channel(0);
    let failed = Arc::new(AtomicBool::new(false));
    (
        MidGate {
            enter_tx,
            exit_rx: Mutex::new(Some(exit_rx)),
            failed: Arc::clone(&failed),
        },
        MidWaiter {
            enter_rx,
            exit_tx,
            failed,
        },
    )
}

impl MidGate {
    fn pause(&self) {
        self.pause_within(Duration::from_secs(5));
    }

    fn pause_within(&self, timeout: Duration) {
        if self.enter_tx.send(()).is_err() {
            self.failed.store(true, SeqCst);
            return;
        }
        let mut guard = self.exit_rx.lock().unwrap_or_else(|e| e.into_inner());
        let ok = guard
            .as_ref()
            .is_some_and(|rx| rx.recv_timeout(timeout).is_ok());
        if !ok {
            self.failed.store(true, SeqCst);
            // Drop receiver immediately so a stalled waiter's release send fails without blocking.
            guard.take();
        }
    }
}

impl MidWaiter {
    fn run<T>(self, f: impl FnOnce() -> T) -> Option<T> {
        let Self {
            enter_rx,
            exit_tx,
            failed,
        } = self;
        if enter_rx.recv_timeout(Duration::from_secs(5)).is_err() {
            failed.store(true, SeqCst);
            return None;
        }
        struct Release(Option<mpsc::SyncSender<()>>, Arc<AtomicBool>);
        impl Drop for Release {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    if tx.send(()).is_err() {
                        self.1.store(true, SeqCst);
                    }
                }
            }
        }
        let mut release = Release(Some(exit_tx), Arc::clone(&failed));
        let out = f();
        let ok = release.0.take().is_some_and(|tx| tx.send(()).is_ok());
        if !ok || failed.load(SeqCst) {
            failed.store(true, SeqCst);
            return None;
        }
        Some(out)
    }
}

fn free_at(limits: &LoadLimits, pool: usize, level: usize) -> i32 {
    limits.pools[pool].free[level].load(SeqCst)
}

fn ready_with_id(url: &str) -> (Arc<dyn Worker>, WorkerId) {
    let worker = ready_worker(url, MODEL);
    let id = worker_id(&*worker);
    (worker, id)
}

type OrderedWorker = (String, Arc<dyn Worker>, WorkerId);

/// Builds two ready workers whose keys `(first, 0)` and `(second, 0)` iterate in that order
/// in `FxHashMap` after inserting `first` then `second`.
fn ordered_pair(first_prefix: &str, second_prefix: &str) -> (OrderedWorker, OrderedWorker) {
    for i in 0..256usize {
        let u1 = format!("http://{first_prefix}-{i}:8000");
        let (w1, id1) = ready_with_id(&u1);
        for j in 0..256usize {
            let u2 = format!("http://{second_prefix}-{j}:8000");
            let (w2, id2) = ready_with_id(&u2);
            if id1 == id2 {
                continue;
            }
            let mut map: FxHashMap<(WorkerId, u16), u64> = FxHashMap::default();
            map.insert((id1, 0), 0);
            map.insert((id2, 0), 0);
            let order: Vec<WorkerId> = map.keys().map(|&(k, _)| k).collect();
            if order == [id1, id2] {
                return ((u1, w1, id1), (u2, w2, id2));
            }
        }
    }
    panic!("could not find ordered pair for {first_prefix}/{second_prefix}");
}

/// Builds three ready workers inserted in order `[first, second, third]` whose `FxHashMap`
/// iteration order places `third` before `second` (and when `exact`, equals `[third, first, second]`).
fn ordered_triple(
    first_prefix: &str,
    second_prefix: &str,
    third_prefix: &str,
    exact: bool,
) -> (OrderedWorker, OrderedWorker, OrderedWorker) {
    for i in 0..64usize {
        let u1 = format!("http://{first_prefix}-{i}:8000");
        let (w1, id1) = ready_with_id(&u1);
        for j in 0..64usize {
            let u2 = format!("http://{second_prefix}-{j}:8000");
            let (w2, id2) = ready_with_id(&u2);
            if id1 == id2 {
                continue;
            }
            for k in 0..64usize {
                let u3 = format!("http://{third_prefix}-{k}:8000");
                let (w3, id3) = ready_with_id(&u3);
                if id3 == id1 || id3 == id2 {
                    continue;
                }
                let mut map: FxHashMap<(WorkerId, u16), u64> = FxHashMap::default();
                map.insert((id1, 0), 0);
                map.insert((id2, 0), 0);
                map.insert((id3, 0), 0);
                let order: Vec<WorkerId> = map.keys().map(|&(id, _)| id).collect();
                let ok = if exact {
                    order == [id3, id1, id2]
                } else {
                    let pos3 = order.iter().position(|&x| x == id3);
                    let pos2 = order.iter().position(|&x| x == id2);
                    pos3 < pos2
                };
                if ok {
                    return ((u1, w1, id1), (u2, w2, id2), (u3, w3, id3));
                }
            }
        }
    }
    panic!("could not find ordered triple for {first_prefix}/{second_prefix}/{third_prefix}");
}

#[derive(Debug)]
struct OpenPairs;

impl PairAdmission for OpenPairs {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn pd_hold(entries: BandEntries) -> Hold {
    Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 5_000,
        queue_size: 16,
        retry_after_s: (1, 2),
        entries,
    }
}

fn pd_sent_rules(limit: f64) -> Vec<LoadLimitRule> {
    let p_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let d_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let prefill = LoadLimitRule {
        role: "prefill",
        pool: 0,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], limit, Some(&p_tally))
    };
    let decode = LoadLimitRule {
        role: "decode",
        index: 1,
        pool: 1,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], limit, Some(&d_tally))
    };
    vec![prefill, decode]
}

fn pd_queued_and_sent_rules(limit: f64) -> Vec<LoadLimitRule> {
    let p_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let d_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let prefill = LoadLimitRule {
        role: "prefill",
        pool: 0,
        reopen: 100,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            limit,
            Some(&p_tally),
        )
    };
    let decode = LoadLimitRule {
        role: "decode",
        index: 1,
        pool: 1,
        reopen: 100,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            limit,
            Some(&d_tally),
        )
    };
    vec![prefill, decode]
}

fn snapshot_of(entries: &[(&str, i32)], at: Instant) -> Arc<LoadSnapshot> {
    let reports = entries.iter().map(|&(url, queued)| {
        let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        report.sampled_at = Some(at);
        (url.to_string(), report)
    });
    LoadSnapshot::from_loads_for_test(reports.collect())
}

/// Reproduces #14292 end-to-end: Update::Join enters a free prefiller visited before an unready
/// sole decoder while a concurrent InProcess::give_up cancels FIFO ticket t1 behind waiting t2.
#[test]
fn join_restate_does_not_expose_new_prefiller_before_unready_decoder_drops() {
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    let admission: Admission = serde_json::from_value(serde_json::json!({
        "load_limits": {
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }],
        },
    }))
    .expect("pd admission");
    document.admissions.insert("pd".to_owned(), admission);
    document.bindings[0].admission = Some("pd".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("spec validates");
    let admitted = Arc::clone(spec.engine().admitted().expect("admission on"));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let ((_, p0, _), (_, d0, d0_id), (_, p1, p1_id)) =
        ordered_triple("pd-prefill", "pd-decode", "pd-prefill-new", false);
    let prefills = PublishedList::new(Arc::from([Arc::clone(&p0)]));
    let decodes = PublishedList::new(Arc::from([Arc::clone(&d0)]));
    let classes1 = PartnerClasses::number(1, [&[0][..]]);
    let pair1 = PairLists::of(prefills.lent(), decodes.lent(), &classes1, &OpenPairs);
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Pair(pair1));
    req.priority = -100;

    // First placement fills prefill (limit 1 -> free[0] == 0) while decode stays free (free[1] == 1).
    let filled = engine.place(&req).expect("first PD pair places");
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert!(!limits.open());

    let t1 = match engine.place(&req) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected held t1, got {other:?}"),
    };
    let t2 = match engine.place(&req) {
        Err(Unplaced::Held(t)) => t,
        other => panic!("expected held t2, got {other:?}"),
    };

    // Sole decoder becomes NotReady before the next restate visits it (stale free[1] == 1).
    d0.set_status(WorkerStatus::NotReady);
    assert_eq!(free_at(&limits, 1, 0), 1, "decode free is still stale");

    let expanded_prefill = PublishedList::new(Arc::from([Arc::clone(&p0), Arc::clone(&p1)]));
    let classes2 = PartnerClasses::number(1, [&[0][..], &[0][..]]);
    let pair2 = PairLists::of(
        expanded_prefill.lent(),
        decodes.lent(),
        &classes2,
        &OpenPairs,
    );
    let mut join_req = PlaceRequest::of(MODEL, WorkerLists::Pair(pair2));
    join_req.priority = -100;

    let (gate, waiter) = mid_gate();
    let saw_p1_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let canceller = thread::spawn(move || {
        waiter.run(|| {
            engine.give_up(t1, ReleaseReason::Abandoned);
            let room = t_adm.load_limits(0, MODEL).expect("pd room");
            let open = room.open();
            let cand = room.candidate(Part::default());
            let booked = room.book(Part::default(), FIRST | DECODES);
            if booked {
                room.unbook(FIRST | DECODES);
            }
            (open, cand, booked)
        })
    });

    let h_saw_p1 = Arc::clone(&saw_p1_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p1_id && !h_saw_d0.load(SeqCst) {
            h_saw_p1.store(true, SeqCst);
            gate.pause();
        }
    });

    let join_outcome = engine.place(&join_req);
    drop(_hook);
    let observed = canceller.join().expect("canceller thread joins");

    assert!(
        saw_p1_before_d0.load(SeqCst),
        "test must visit new prefiller before unready decoder"
    );
    let (mid_open, mid_candidate, mid_book) = observed.expect("canceller observed mid-restate");
    let t3 = match join_outcome {
        Err(Unplaced::Held(t)) => t,
        other => panic!("join request must stay held with decoder unready, got {other:?}"),
    };
    assert_eq!(
        limits.pools[0].turns_out.load(SeqCst),
        0,
        "FIFO ticket t2 must not hold a prefill turn booked against torn PD state"
    );
    assert_eq!(
        limits.pools[1].turns_out.load(SeqCst),
        0,
        "FIFO ticket t2 must not hold a decode turn booked against torn PD state"
    );
    assert!(!mid_open, "latch must stay closed mid-restate");
    assert!(!mid_candidate, "candidate() must stay false mid-restate");
    assert!(!mid_book, "book() must not grant a turn mid-restate");
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
    assert!(!limits.open());

    // Asking with t2 confirms t2 is still waiting (not granted a turn).
    let mut check_t2 = PlaceRequest::of(MODEL, WorkerLists::Pair(pair2));
    check_t2.priority = -100;
    check_t2.ticket = Some(t2);
    match engine.place(&check_t2) {
        Err(Unplaced::Held(same)) => assert_eq!(same.id, t2.id),
        other => panic!("t2 must still wait while decoder is unready, got {other:?}"),
    }

    engine.give_up(t2, ReleaseReason::Abandoned);
    engine.give_up(t3, ReleaseReason::Abandoned);
    drop(filled);

    // Once d0 becomes Ready again and restates, a new PD placement succeeds cleanly.
    d0.set_status(WorkerStatus::Ready);
    let _ = admitted.swept(&DecisionClock::new(), Instant::now());
    assert_eq!(free_at(&limits, 0, 0), 2);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert!(limits.open());
    let placed = engine
        .place(&join_req)
        .expect("PD pair places once decoder is ready");
    drop(placed);
}

/// Symmetric reverse: Update::Join enters a free decoder visited before an unready sole prefiller.
#[test]
fn symmetric_decode_join_does_not_expose_new_decoder_before_unready_prefiller_drops() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_sent_rules(1.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let now = Instant::now();

    // Insert d0 first, p0 second, then d1 so d1 iterates ahead of p0 in Kept::workers.
    let ((_, d0, d0_id), (_, p0, p0_id), (_, d1, d1_id)) =
        ordered_triple("sym-decode", "sym-prefill", "sym-decode-new", false);
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );

    // Fill decode pool so free[1] == 0 while prefill free[0] == 1.
    let target = Target {
        id: p0_id,
        pair: Some(Pair {
            decode_id: d0_id,
            ..Pair::default()
        }),
        ..Target::default()
    };
    assert!(admitted.record(Key::Lease(1), &limits, Part::default(), DECODES, &target));
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);

    p0.set_status(WorkerStatus::NotReady);
    let expanded_decode: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0), Arc::clone(&d1)]);

    let (gate, waiter) = mid_gate();
    let saw_d1_before_p0 = Arc::new(AtomicBool::new(false));
    let saw_p0 = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let reader = thread::spawn(move || {
        waiter.run(|| {
            let room = t_adm.load_limits(0, MODEL).expect("pd room");
            let booked = room.book(Part::default(), FIRST | DECODES);
            if booked {
                room.unbook(FIRST | DECODES);
            }
            booked
        })
    });

    let h_saw_d1 = Arc::clone(&saw_d1_before_p0);
    let h_saw_p0 = Arc::clone(&saw_p0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == p0_id {
            h_saw_p0.store(true, SeqCst);
        } else if id == d1_id && !h_saw_p0.load(SeqCst) {
            h_saw_d1.store(true, SeqCst);
            gate.pause();
        }
    });

    let mut join_drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[Some((
            1,
            (&expanded_decode, None, &[d0_id, d1_id], None, 0),
        ))],
        None,
        (&clock, now),
        &mut join_drops,
        (|_| true, |_| {}),
    );
    drop(_hook);
    let mid_book = reader.join().expect("reader joins");

    assert!(saw_d1_before_p0.load(SeqCst));
    assert!(!mid_book.expect("reader observed mid-restate"));
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);
}

/// Incremental Update::Publication must not expose a reopened prefiller before a simultaneously
/// overloaded decoder in the same snapshot drops its free slot.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn publication_restate_does_not_expose_reopened_prefiller_before_shrunk_decoder_closes() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_queued_and_sent_rules(5.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let ((_, p0, p0_id), (_, d0, d0_id)) = ordered_pair("pub-prefill", "pub-decode");
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);

    let reg = Arc::new(WorkerRegistry::new());
    assert!(reg.register(Arc::clone(&p0)).is_some());
    assert!(reg.register(Arc::clone(&d0)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        reg,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    monitor.apply_pushed_load(&p0, 0, &QueuedSample(10), t0);
    monitor.apply_pushed_load(&d0, 0, &QueuedSample(0), t0);
    monitor.flush_pushed_for_test();
    let snap0 = monitor.load_snapshot();

    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        Some(&snap0),
        (&clock, t0),
        &mut drops,
        (|_| true, |_| {}),
    );
    assert_eq!(admitted.reported(&snap0, &clock, t0), 0);
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);

    // Next incremental snapshot: flush p0 first then d0 so changed_since yields p0 before d0.
    let t1 = t0 + Duration::from_secs(1);
    monitor.apply_pushed_load(&p0, 0, &QueuedSample(0), t1);
    monitor.flush_pushed_for_test();
    monitor.apply_pushed_load(&d0, 0, &QueuedSample(10), t1);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();
    assert!(snap1.changed_since(snap0.cursor()).is_some());

    let (gate, waiter) = mid_gate();
    let saw_p0_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let reader = thread::spawn(move || {
        waiter.run(|| {
            let room = t_adm.load_limits(0, MODEL).expect("pd room");
            let booked = room.book(Part::default(), FIRST | DECODES);
            if booked {
                room.unbook(FIRST | DECODES);
            }
            booked
        })
    });

    let h_saw_p0 = Arc::clone(&saw_p0_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p0_id && !h_saw_d0.load(SeqCst) {
            h_saw_p0.store(true, SeqCst);
            gate.pause();
        }
    });

    assert_eq!(admitted.reported(&snap1, &clock, t1), 0);
    drop(_hook);
    let mid_book = reader.join().expect("reader joins");

    assert!(saw_p0_before_d0.load(SeqCst));
    assert!(!mid_book.expect("reader observed mid-restate"));
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
    assert!(!limits.open());
}

/// Multi-level limit_percent bands: opening level 1 on prefill must not expose level 1 before
/// decode closes level 1 in the same pass, while level 0 stays open.
#[test]
fn multi_level_band_restate_does_not_expose_lower_band_before_other_pool_drops() {
    let entries = BandEntries::of([BandTerms {
        bands: (-100, -11),
        limit_percent: 50,
        queue_order: QueueOrder::Fifo,
        ..BandTerms::default()
    }]);
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_queued_and_sent_rules(10.0),
        pd_hold(entries),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let level = limits.hold().entries.level_of(-100);
    assert_eq!(level, 1);

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let ((p0_url, p0, p0_id), (d0_url, d0, d0_id)) = ordered_pair("lvl-prefill", "lvl-decode");
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);

    // Initially: p0 at 6 (level 0 open, level 1 closed), d0 at 2 (both levels open).
    let snap0 = snapshot_of(&[(&p0_url, 6), (&d0_url, 2)], t0);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        Some(&snap0),
        (&clock, t0),
        &mut drops,
        (|_| true, |_| {}),
    );
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 0, 1), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert_eq!(free_at(&limits, 1, 1), 1);

    // Next snapshot: p0 drops to 2 (opens level 1), d0 rises to 6 (closes level 1, keeps level 0).
    let t1 = t0 + Duration::from_secs(1);
    let snap1 = snapshot_of(&[(&p0_url, 2), (&d0_url, 6)], t1);

    let (gate, waiter) = mid_gate();
    let saw_p0_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let reader = thread::spawn(move || {
        waiter.run(|| {
            let room = t_adm.load_limits(0, MODEL).expect("pd room");
            let part = Under {
                part: Part::default(),
                level: 1,
            };
            let booked = room.book(part, FIRST | DECODES);
            if booked {
                room.unbook(FIRST | DECODES);
            }
            booked
        })
    });

    let h_saw_p0 = Arc::clone(&saw_p0_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p0_id && !h_saw_d0.load(SeqCst) {
            h_saw_p0.store(true, SeqCst);
            gate.pause();
        }
    });

    assert_eq!(admitted.reported(&snap1, &clock, t1), 0);
    drop(_hook);
    let mid_lvl1_book = reader.join().expect("reader joins");

    assert!(saw_p0_before_d0.load(SeqCst));
    assert!(!mid_lvl1_book.expect("reader observed mid-restate"));
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 0, 1), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert_eq!(free_at(&limits, 1, 1), 0);
    assert!(limits.open_at(0));
    assert!(!limits.open_at(1));
}

/// Sized PD queue (FirstFit): neither joining a larger prefiller nor shrinking an existing
/// prefiller's load may expose a torn 50-token fit before the unready sole decoder drops.
#[test]
fn sized_pd_restate_does_not_expose_grown_prefiller_before_unready_decoder_drops() {
    let entries = BandEntries::of([BandTerms {
        bands: (-100, -1),
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    }]);
    let p_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let d_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let prefill = LoadLimitRule {
        role: "prefill",
        pool: 0,
        reopen: 100,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
            100.0,
            Some(&p_tally),
        )
    };
    let decode = LoadLimitRule {
        role: "decode",
        index: 1,
        pool: 1,
        reopen: 100,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
            100.0,
            Some(&d_tally),
        )
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        vec![prefill, decode],
        pd_hold(entries),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    limits.waits(true);
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let ((p0_url, p0, p0_id), (d0_url, d0, d0_id), (p1_url, p1, p1_id)) =
        ordered_triple("sized-prefill", "sized-decode", "sized-prefill-new", true);
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);

    // p0 has free=1 with only 10 tokens room; d0 has free=1 with 100 tokens room.
    let snap0 = snapshot_of(&[(&p0_url, 90), (&d0_url, 0)], t0);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        Some(&snap0),
        (&clock, t0),
        &mut drops,
        (|_| true, |_| {}),
    );
    let ask50 = Part {
        tokens: 50,
        uncached: 0,
        output: 0,
    };
    assert!(!limits.fits(ask50, FIRST | DECODES));

    // Subcase A: joining a new 100-token prefiller p1 visited before unready d0 must not expose
    // a 50-token fit even though prefill already had free[0] == 1 from small p0.
    d0.set_status(WorkerStatus::NotReady);
    let expanded_prefill: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let t1 = t0 + Duration::from_secs(1);
    let snap_join = snapshot_of(&[(&p0_url, 90), (&p1_url, 0), (&d0_url, 0)], t1);

    let (gate_j, waiter_j) = mid_gate();
    let saw_p1_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0_join = Arc::new(AtomicBool::new(false));

    let t_adm_j = Arc::clone(&admitted);
    let reader_j = thread::spawn(move || {
        waiter_j.run(|| {
            let room = t_adm_j.load_limits(0, MODEL).expect("pd room");
            (room.fits(ask50, FIRST | DECODES), room.measure(0).full())
        })
    });

    let h_saw_p1 = Arc::clone(&saw_p1_before_d0);
    let h_saw_d0_j = Arc::clone(&saw_d0_join);
    let _hook_j = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0_j.store(true, SeqCst);
        } else if id == p1_id && !h_saw_d0_j.load(SeqCst) {
            h_saw_p1.store(true, SeqCst);
            gate_j.pause();
        }
    });

    let mut join_drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[Some((
            0,
            (&expanded_prefill, None, &[p0_id, p1_id], None, 0),
        ))],
        Some(&snap_join),
        (&clock, t1),
        &mut join_drops,
        (|_| true, |_| {}),
    );
    drop(_hook_j);
    let observed_j = reader_j.join().expect("join reader joins");
    assert!(saw_p1_before_d0.load(SeqCst));
    let (mid_join_fits, mid_join_measure_full) = observed_j.expect("join reader observed mid");
    assert!(
        !mid_join_fits,
        "sized fits(50) must not observe new prefiller alongside unready decoder"
    );
    assert!(mid_join_measure_full);
    assert!(!limits.fits(ask50, FIRST | DECODES));

    // Subcase B: existing p0 grows 10 -> 100 in Publication while d0 becomes NotReady.
    drop(expanded_prefill);
    d0.set_status(WorkerStatus::Ready);
    let _ = admitted.swept(&clock, t1);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert!(!limits.fits(ask50, FIRST | DECODES));

    d0.set_status(WorkerStatus::NotReady);
    let t2 = t1 + Duration::from_secs(1);
    let snap1 = snapshot_of(&[(&p0_url, 0), (&d0_url, 0)], t2);

    let (gate_b, waiter_b) = mid_gate();
    let saw_p0_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let reader = thread::spawn(move || {
        waiter_b.run(|| {
            let room = t_adm.load_limits(0, MODEL).expect("pd room");
            (room.fits(ask50, FIRST | DECODES), room.measure(0).full())
        })
    });

    let h_saw_p0 = Arc::clone(&saw_p0_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p0_id && !h_saw_d0.load(SeqCst) {
            h_saw_p0.store(true, SeqCst);
            gate_b.pause();
        }
    });

    assert_eq!(admitted.reported(&snap1, &clock, t2), 0);
    drop(_hook);
    let observed_b = reader.join().expect("reader joins");

    assert!(saw_p0_before_d0.load(SeqCst));
    let (mid_fits, mid_measure_full) = observed_b.expect("reader observed mid");
    assert!(
        !mid_fits,
        "sized fits(50) must not observe grown prefiller alongside unready decoder"
    );
    assert!(
        mid_measure_full,
        "sized measure() must report FULL during torn PD restate"
    );
    assert!(!limits.fits(ask50, FIRST | DECODES));

    // Subcase C: when d0 IS ready and a concurrent fits() defers during restated_of_added
    // (wake_sized = false, unchanged load), only sizing_recheck sets woke=true (no lost wake).
    d0.set_status(WorkerStatus::Ready);
    let _ = admitted.swept(&clock, t2);
    assert!(limits.fits(ask50, FIRST | DECODES));

    let (gate_w, waiter_w) = mid_gate();
    let t_adm2 = Arc::clone(&admitted);
    let waiter = thread::spawn(move || {
        waiter_w.run(|| {
            let room = t_adm2.load_limits(0, MODEL).expect("pd room");
            room.fits(ask50, FIRST | DECODES)
        })
    });

    let fired = Arc::new(AtomicBool::new(false));
    let h_fired = Arc::clone(&fired);
    let _hook2 = on_restate_worker(move |(id, _)| {
        if id == p0_id && !h_fired.swap(true, SeqCst) {
            gate_w.pause();
        }
    });
    let pair_target = Target {
        id: p0_id,
        pair: Some(Pair {
            decode_id: d0_id,
            ..Pair::default()
        }),
        ..Target::default()
    };
    let (woke, faults) = admitted.restated_of_added(&pair_target, &clock, t2);
    drop(_hook2);
    let mid_wake_fits = waiter.join().expect("waiter joins");
    assert_eq!(faults, 0);
    assert!(fired.load(SeqCst));
    assert!(
        !mid_wake_fits.expect("waiter observed mid-restate"),
        "fits() must defer during multi-pool sizing restate"
    );
    assert!(
        woke,
        "deferred sized fits() during restate must trigger post-pass wake"
    );
    assert!(limits.fits(ask50, FIRST | DECODES));
}

/// Admitted::restated_of on a PD pair visits prefill before decode; opening prefill must not
/// expose capacity before the unready decode worker in the same call drops.
#[test]
fn restated_of_pair_does_not_expose_opened_prefiller_before_unready_decoder_drops() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_sent_rules(1.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let (p0, p0_id) = ready_with_id("http://pair-prefill-0:8000");
    let (d0, d0_id) = ready_with_id("http://pair-decode-0:8000");
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );

    p0.set_status(WorkerStatus::NotReady);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);

    p0.set_status(WorkerStatus::Ready);
    d0.set_status(WorkerStatus::NotReady);

    let (gate, waiter) = mid_gate();
    let saw_p0_first = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let reader = thread::spawn(move || {
        waiter.run(|| {
            let room = t_adm.load_limits(0, MODEL).expect("pd room");
            let booked = room.book(Part::default(), FIRST | DECODES);
            if booked {
                room.unbook(FIRST | DECODES);
            }
            booked
        })
    });

    let h_p0 = Arc::clone(&saw_p0_first);
    let h_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_d0.store(true, SeqCst);
        } else if id == p0_id && !h_d0.load(SeqCst) {
            h_p0.store(true, SeqCst);
            gate.pause();
        }
    });

    let pair_target = Target {
        id: p0_id,
        pair: Some(Pair {
            decode_id: d0_id,
            ..Pair::default()
        }),
        ..Target::default()
    };
    let (_, faults) = admitted.restated_of(&pair_target, &clock, now);
    drop(_hook);
    let mid_book = reader.join().expect("reader joins");

    assert_eq!(faults, 0);
    assert!(saw_p0_first.load(SeqCst));
    assert!(!mid_book.expect("reader observed mid-restate"));
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
}

/// Panic inside Update::Join's worker loop is caught per worker so the unready decoder still drops
/// before the new prefiller's deferred +free flushes, leaving exact free counts after unwind.
#[test]
fn join_restate_panic_in_other_worker_still_closes_unready_decoder_and_flushes_free() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_sent_rules(1.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let ((_, p0, p0_id), (_, d0, d0_id), (_, p1, p1_id)) =
        ordered_triple("panic-prefill", "panic-decode", "panic-prefill-new", true);
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );
    let target = Target {
        id: p0_id,
        ..Target::default()
    };
    assert!(admitted.record(Key::Seed(1), &limits, Part::default(), FIRST, &target));
    d0.set_status(WorkerStatus::NotReady);

    let expanded_prefill: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);

    let (gate, waiter) = mid_gate();
    let saw_p1_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let reader = thread::spawn(move || {
        waiter.run(|| {
            let room = t_adm.load_limits(0, MODEL).expect("pd room");
            let booked = room.book(Part::default(), FIRST | DECODES);
            if booked {
                room.unbook(FIRST | DECODES);
            }
            booked
        })
    });

    let h_saw_p1 = Arc::clone(&saw_p1_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p1_id && !h_saw_d0.load(SeqCst) {
            h_saw_p1.store(true, SeqCst);
            gate.pause();
            // Next worker in iteration order is p0: panic inside p0's Held::restate.
            look::at_the_look(|| panic!("injected join restate panic"));
        }
    });

    let mut join_drops = DeferredDrops::default();
    let res = catch_unwind(AssertUnwindSafe(|| {
        admitted.staffed_into_pools(
            &limits,
            &[Some((
                0,
                (&expanded_prefill, None, &[p0_id, p1_id], None, 0),
            ))],
            None,
            (&clock, now),
            &mut join_drops,
            (|_| true, |_| {}),
        );
    }));
    drop(_hook);
    look::at_the_look(|| {});
    let mid_book = reader.join().expect("reader joins");

    assert!(res.is_err(), "join restate must resume injected panic");
    assert!(saw_p1_before_d0.load(SeqCst));
    assert!(
        saw_d0.load(SeqCst),
        "d0 must still be restated after p0 panicked"
    );
    assert!(!mid_book.expect("reader observed mid-restate"));
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
    assert!(!limits.open());
    d0.set_status(WorkerStatus::Ready);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert!(limits.open());
}

/// An uncaught unwind mid-Sweep keeps affected rooms closed until reconciliation without drifting free counts.
#[test]
fn uncaught_unwind_during_sweep_holds_staged_free_until_reconciliation_and_releases_sizing_hold() {
    let entries = BandEntries::of([BandTerms {
        bands: (-100, -1),
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    }]);
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_sent_rules(1.0),
        pd_hold(entries),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    limits.waits(true);
    let clock = DecisionClock::new();
    let now = Instant::now();

    let ((_, p0, p0_id), (_, d0, d0_id)) = ordered_pair("unwind-prefill", "unwind-decode");
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );

    p0.set_status(WorkerStatus::NotReady);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);

    p0.set_status(WorkerStatus::Ready);
    let saw_p0 = Arc::new(AtomicBool::new(false));
    let h_saw_p0 = Arc::clone(&saw_p0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == p0_id {
            h_saw_p0.store(true, SeqCst);
            panic!("uncaught unwind after staging +free");
        }
    });

    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = admitted.swept(&clock, now);
    }));
    drop(_hook);

    assert!(res.is_err());
    assert!(saw_p0.load(SeqCst));
    // Unwind keeps staged +1 unpublished and room closed until a full Sweep visits every worker.
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert_ne!(limits.latch.load(SeqCst) & CROSSED, 0);
    assert!(!limits.fits(Part::default(), FIRST | DECODES));

    // Reconciling full Sweep visits both workers, flushes staged +1, opens latch, and wakes waiters.
    let (drops, faults) = admitted.swept(&clock, now);
    assert_eq!(faults, 0);
    assert!(
        drops.reopened,
        "reconciling sweep must wake waiting tickets"
    );
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert_eq!(limits.latch.load(SeqCst) & CROSSED, 0);
    assert!(limits.fits(Part::default(), FIRST | DECODES));
    limits.waits(false);
    assert!(limits.open());

    // A subsequent Sweep must not double-flush any stale staged delta.
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
}

/// FIFO book() must not combine pre-drop prefill=1 with post-flush decode=1 across a restate pass.
#[test]
fn fifo_book_does_not_combine_pre_drop_prefill_with_post_flush_decode() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_sent_rules(1.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let (p0, p0_id) = ready_with_id("http://split-prefill:8000");
    let (d0, d0_id) = ready_with_id("http://split-decode:8000");
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );

    d0.set_status(WorkerStatus::NotReady);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);

    p0.set_status(WorkerStatus::NotReady);
    d0.set_status(WorkerStatus::Ready);

    let (gate, waiter) = mid_gate();
    let calls = Arc::new(AtomicUsize::new(0));
    let h_calls = Arc::clone(&calls);
    let t_limits = Arc::clone(&limits);
    let booker = thread::spawn(move || {
        struct ClearSetStep;
        impl Drop for ClearSetStep {
            fn drop(&mut self) {
                clear_set_step();
            }
        }
        let _clear = ClearSetStep;
        on_set_step(move || {
            if h_calls.fetch_add(1, SeqCst) == 1 {
                gate.pause();
            }
        });
        let booked = t_limits.book(Part::default(), FIRST | DECODES);
        if booked {
            t_limits.unbook(FIRST | DECODES);
        }
        booked
    });

    let ran_restate = waiter
        .run(|| {
            let _ = admitted.swept(&clock, now);
        })
        .is_some();
    let booked = booker.join().expect("booker joins");

    assert!(ran_restate, "on_set_step must pause on second pool read");
    assert!(calls.load(SeqCst) >= 2);
    assert!(
        !booked,
        "book() must not combine pre-drop prefill=1 with post-flush decode=1"
    );
    assert_eq!(limits.pools[0].turns_out.load(SeqCst), 0);
    assert_eq!(limits.pools[1].turns_out.load(SeqCst), 0);
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);
}

/// Single-pool restated_of_added and unrelated models must not take sizing_restating.
#[test]
fn unpaired_restated_of_added_and_other_model_do_not_take_sizing_restate_turn() {
    const MODEL_B: &str = "model-b";
    let entries = BandEntries::of([BandTerms {
        bands: (-100, -1),
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    }]);
    let p_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let d_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = vec![
        LoadLimitRule {
            role: "prefill",
            pool: 0,
            reopen: 100,
            ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&p_tally))
        },
        LoadLimitRule {
            role: "decode",
            index: 1,
            pool: 1,
            reopen: 100,
            ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&d_tally))
        },
    ];
    let mut admitted = Admitted::new(1);
    admitted.admit("pd", (i32::MIN, -1), rules, pd_hold(entries), [0]);
    let admitted = Arc::new(admitted);
    let room_a = admitted.load_limits(0, MODEL).expect("model-a room");
    let room_b = admitted.load_limits(0, MODEL_B).expect("model-b room");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let (pa, pa_id) = ready_with_id("http://scope-a-prefill:8000");
    let (da, da_id) = ready_with_id("http://scope-a-decode:8000");
    let pb = ready_worker("http://scope-b-prefill:8000", MODEL_B);
    let db = ready_worker("http://scope-b-decode:8000", MODEL_B);
    let (pb_id, db_id) = (worker_id(&*pb), worker_id(&*db));
    let pa_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pa)]);
    let da_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&da)]);
    let pb_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pb)]);
    let db_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&db)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &room_a,
        &[
            Some((0, (&pa_list, None, &[pa_id], None, 0))),
            Some((1, (&da_list, None, &[da_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );
    admitted.staffed_into_pools(
        &room_b,
        &[
            Some((0, (&pb_list, None, &[pb_id], None, 0))),
            Some((1, (&db_list, None, &[db_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );
    let ask50 = Part {
        tokens: 50,
        uncached: 0,
        output: 0,
    };
    assert!(room_a.fits(ask50, FIRST | DECODES));
    assert!(room_b.fits(ask50, FIRST | DECODES));

    // Unpaired restated_of_added touches only pool 0 of model-a: neither room holds sizing turn.
    let (gate1, waiter1) = mid_gate();
    let (ra1, rb1) = (Arc::clone(&room_a), Arc::clone(&room_b));
    let reader1 = thread::spawn(move || {
        waiter1.run(|| {
            (
                ra1.fits(ask50, FIRST | DECODES),
                rb1.fits(ask50, FIRST | DECODES),
            )
        })
    });
    let _hook1 = on_restate_worker(move |(id, _)| {
        if id == pa_id {
            gate1.pause();
        }
    });
    let unpaired = Target {
        id: pa_id,
        ..Target::default()
    };
    let (_, faults1) = admitted.restated_of_added(&unpaired, &clock, now);
    drop(_hook1);
    let (fit_a1, fit_b1) = reader1
        .join()
        .expect("reader1 joins")
        .expect("unpaired hook fired");
    assert_eq!(faults1, 0);
    assert!(
        fit_a1,
        "unpaired single-pool restate must not block model-a"
    );
    assert!(
        fit_b1,
        "unpaired single-pool restate must not block model-b"
    );

    // Paired restated_of_added on model-a holds sizing turn for model-a only, leaving model-b open.
    let (gate2, waiter2) = mid_gate();
    let (ra2, rb2) = (Arc::clone(&room_a), Arc::clone(&room_b));
    let reader2 = thread::spawn(move || {
        waiter2.run(|| {
            (
                ra2.fits(ask50, FIRST | DECODES),
                rb2.fits(ask50, FIRST | DECODES),
            )
        })
    });
    let fired2 = Arc::new(AtomicBool::new(false));
    let h_fired2 = Arc::clone(&fired2);
    let _hook2 = on_restate_worker(move |(id, _)| {
        if id == pa_id && !h_fired2.swap(true, SeqCst) {
            gate2.pause();
        }
    });
    let paired = Target {
        id: pa_id,
        pair: Some(Pair {
            decode_id: da_id,
            ..Pair::default()
        }),
        ..Target::default()
    };
    let (_, faults2) = admitted.restated_of_added(&paired, &clock, now);
    drop(_hook2);
    let (fit_a2, fit_b2) = reader2
        .join()
        .expect("reader2 joins")
        .expect("paired hook fired");
    assert_eq!(faults2, 0);
    assert!(
        !fit_a2,
        "paired multi-pool restate must hold model-a sizing turn"
    );
    assert!(
        fit_b2,
        "paired model-a restate must not hold unrelated model-b"
    );
}

/// Preemption must defer while a reopening worker's +free is staged and evict once the pass ends.
#[test]
fn put_out_defers_during_staged_reopening_and_evicts_after_pass_finishes() {
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    let admission: Admission = serde_json::from_value(serde_json::json!({
        "load_limits": {
            "prefill": [{
                "limit": 2,
                "reopen_at_percent": 100,
                "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
            }],
            "decode": [{
                "limit": 1,
                "reopen_at_percent": 100,
                "metrics": [{ "name": "sent.requests" }],
            }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": -10, "size": 4, "timeout_ms": 5000, "can_preempt": true },
                { "priority": -100, "size": 4, "timeout_ms": 5000, "preemptible": "before_first_byte" },
            ],
        },
    }))
    .expect("pd preemption admission");
    document.admissions.insert("pd".to_owned(), admission);
    document.bindings[0].admission = Some("pd".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("spec validates");
    let admitted = Arc::clone(spec.engine().admitted().expect("admission on"));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let ((p0_url, p0, p0_id), (d0_url, d0, _)) = ordered_pair("evict-prefill", "evict-decode");
    let prefills = Arc::new(PublishedList::new(Arc::from([Arc::clone(&p0)])));
    let decodes = Arc::new(PublishedList::new(Arc::from([Arc::clone(&d0)])));
    let classes = PartnerClasses::number(1, [&[0][..]]);
    let t0 = Instant::now();
    let snap0 = snapshot_of(&[(&p0_url, 1), (&d0_url, 0)], t0);
    engine.reported(&snap0, t0);

    let pair = PairLists::of(prefills.lent(), decodes.lent(), &classes, &OpenPairs);
    let mut victim_req = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    victim_req.priority = -100;
    let (victim, victim_wait) = engine.preemptible(|| engine.place(&victim_req));
    let _victim = victim.expect("victim places on (p0, d0)");
    let victim_wait = victim_wait.expect("victim listed for preemption");
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 0);

    let t1 = t0 + Duration::from_secs(1);
    let snap1 = snapshot_of(&[(&p0_url, 0)], t1);

    let (gate, waiter) = mid_gate();
    let prefills_hi = Arc::clone(&prefills);
    let decodes_hi = Arc::clone(&decodes);
    let seeker = thread::spawn(move || {
        waiter.run(|| {
            let classes_hi = PartnerClasses::number(1, [&[0][..]]);
            let pair_hi = PairLists::of(
                prefills_hi.lent(),
                decodes_hi.lent(),
                &classes_hi,
                &OpenPairs,
            );
            let mut hi_req = PlaceRequest::of(MODEL, WorkerLists::Pair(pair_hi));
            hi_req.priority = -10;
            matches!(engine.place(&hi_req), Err(Unplaced::Held(_)))
        })
    });

    let fired = Arc::new(AtomicBool::new(false));
    let h_fired = Arc::clone(&fired);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == p0_id && !h_fired.swap(true, SeqCst) {
            gate.pause();
        }
    });

    engine.reported(&snap1, t1);
    drop(_hook);
    let hi_held = seeker
        .join()
        .expect("seeker joins")
        .expect("seeker ran mid-restate");

    assert!(fired.load(SeqCst));
    assert!(
        hi_held,
        "high-priority arrival must queue while decode is full"
    );
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
    let evicted = {
        let mut ended = pin!(victim_wait.preempted());
        let mut cx = Context::from_waker(Waker::noop());
        matches!(ended.as_mut().poll(&mut cx), Poll::Ready(_))
    };
    assert!(
        evicted,
        "deferred seek must retry and evict victim once staged prefill reopening publishes"
    );
}

/// Concurrent pick filling a staged worker must cancel staged credit before subtracting idle peer free.
#[test]
fn concurrent_pick_filling_staged_worker_does_not_close_idle_peer() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_sent_rules(1.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let ((_, p0, p0_id), (_, p1, p1_id), (_, d0, d0_id)) =
        ordered_triple("pick-prefill-a", "pick-prefill-b", "pick-decode", false);
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id, p1_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );

    p0.set_status(WorkerStatus::NotReady);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert!(limits.open());

    p0.set_status(WorkerStatus::Ready);

    let (gate, waiter) = mid_gate();
    let t_adm = Arc::clone(&admitted);
    let t_lim = Arc::clone(&limits);
    let picker = thread::spawn(move || {
        waiter.run(|| {
            let target = Target {
                id: p0_id,
                ..Target::default()
            };
            let recorded = t_adm.record(Key::Seed(1), &t_lim, Part::default(), FIRST, &target);
            (
                recorded,
                free_at(&t_lim, 0, 0),
                t_lim.open(),
                t_lim.candidate(Part::default()),
            )
        })
    });

    let fired = Arc::new(AtomicBool::new(false));
    let h_fired = Arc::clone(&fired);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == p0_id && !h_fired.swap(true, SeqCst) {
            gate.pause();
        }
    });

    let _ = admitted.swept(&clock, now);
    drop(_hook);
    let (recorded, mid_free0, mid_open, mid_cand) = picker
        .join()
        .expect("picker joins")
        .expect("picker ran mid-restate");

    assert!(fired.load(SeqCst));
    assert!(recorded);
    assert_eq!(
        mid_free0, 1,
        "filling staged worker A must not subtract from idle peer B's published free"
    );
    assert!(mid_open, "pool must remain open for idle peer B mid-pass");
    assert!(
        mid_cand,
        "candidate() must stay true for idle peer B mid-pass"
    );
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert!(limits.open());
}

/// Uncaught Sweep unwind after staging prefill +1 must keep admission closed against unvisited unready decoder.
#[test]
fn uncaught_sweep_unwind_does_not_publish_staged_prefill_against_unready_decoder() {
    let entries = BandEntries::of([BandTerms {
        bands: (-100, -1),
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    }]);
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_sent_rules(1.0),
        pd_hold(entries),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let ((_, p0, p0_id), (_, d0, d0_id)) = ordered_pair("abort-prefill", "abort-decode");
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );

    p0.set_status(WorkerStatus::NotReady);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);

    p0.set_status(WorkerStatus::Ready);
    d0.set_status(WorkerStatus::NotReady);
    let saw_p0 = Arc::new(AtomicBool::new(false));
    let h_saw_p0 = Arc::clone(&saw_p0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == p0_id {
            h_saw_p0.store(true, SeqCst);
            panic!("mid-sweep unwind before unready decoder");
        }
    });

    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = admitted.swept(&clock, now);
    }));
    drop(_hook);

    assert!(res.is_err());
    assert!(saw_p0.load(SeqCst));
    assert_eq!(
        free_at(&limits, 0, 0),
        0,
        "unwind must not publish staged prefill +1 before unvisited decoder runs"
    );
    assert!(!limits.open(), "admission must stay closed after unwind");
    assert!(!limits.candidate(Part::default()));
    assert!(!limits.book(Part::default(), FIRST | DECODES));
    assert!(!limits.fits(Part::default(), FIRST | DECODES));
    assert!(limits.measure(0).full());

    // Incremental restated_of on p0 alone must not publish aborted staged credit before full sweep.
    let p0_only = Target {
        id: p0_id,
        ..Target::default()
    };
    let _ = admitted.restated_of(&p0_only, &clock, now);
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert!(!limits.open());

    // Reconciling full Sweep visits d0 (NotReady -> drops free[1]) then flushes staged prefill +1.
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
    assert!(!limits.open());
    assert!(!limits.book(Part::default(), FIRST | DECODES));

    // Once d0 recovers, the next Sweep restores exact (1, 1) with no drift or double-flush.
    d0.set_status(WorkerStatus::Ready);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert!(limits.open());
    assert!(limits.fits(Part::default(), FIRST | DECODES));
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
}

/// Filling published peer B while A is staged must decrement published free rather than canceling A's staged credit.
#[test]
fn concurrent_pick_filling_published_peer_does_not_cancel_staged_worker() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_sent_rules(1.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let ((_, d0, d0_id), (_, p1, p1_id), (_, p0, p0_id)) =
        ordered_triple("peer-decode", "peer-prefill-b", "peer-prefill-a", true);
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p1), Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
            Some((0, (&prefill_list, None, &[p1_id, p0_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );

    // Start with A (p0) closed and B (p1) the sole published prefiller; decoder d0 is open.
    p0.set_status(WorkerStatus::NotReady);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);

    // A reopens while decoder d0 goes NotReady; pass visits A before d0.
    p0.set_status(WorkerStatus::Ready);
    d0.set_status(WorkerStatus::NotReady);

    let (gate, waiter) = mid_gate();
    let t_adm = Arc::clone(&admitted);
    let t_lim = Arc::clone(&limits);
    let picker = thread::spawn(move || {
        waiter.run(|| {
            let b = Target {
                id: p1_id,
                ..Target::default()
            };
            let recorded = t_adm.record(Key::Seed(1), &t_lim, Part::default(), FIRST, &b);
            let booked = t_lim.book(Part::default(), FIRST | DECODES);
            if booked {
                t_lim.unbook(FIRST | DECODES);
            }
            (
                recorded,
                free_at(&t_lim, 0, 0),
                t_lim.open(),
                t_lim.candidate(Part::default()),
                booked,
            )
        })
    });

    let saw_p0_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));
    let h_saw_p0 = Arc::clone(&saw_p0_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p0_id && !h_saw_d0.load(SeqCst) {
            h_saw_p0.store(true, SeqCst);
            gate.pause();
        }
    });

    let _ = admitted.swept(&clock, now);
    drop(_hook);
    let (recorded, mid_free0, mid_open, mid_cand, mid_book) = picker
        .join()
        .expect("picker joins")
        .expect("picker ran mid-restate");

    assert!(saw_p0_before_d0.load(SeqCst));
    assert!(recorded);
    assert_eq!(
        mid_free0, 0,
        "filling published peer B must decrement free[0] instead of canceling A's staged credit"
    );
    assert!(!mid_open, "pool must close once published peer B fills");
    assert!(!mid_cand, "candidate() must stay false against unready d0");
    assert!(
        !mid_book,
        "book() must not expose staged A against unready d0"
    );
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
    assert!(!limits.open());
}

/// Filling and immediately unpicking staged worker A outside the pass must keep A's credit staged until pass ends.
#[test]
fn concurrent_fill_and_unpick_of_staged_worker_stays_staged_until_pass_ends() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_sent_rules(1.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let ((_, p0, p0_id), (_, d0, d0_id)) = ordered_pair("reopen-prefill", "reopen-decode");
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        None,
        (&clock, now),
        &mut drops,
        (|_| true, |_| {}),
    );

    p0.set_status(WorkerStatus::NotReady);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);

    p0.set_status(WorkerStatus::Ready);
    d0.set_status(WorkerStatus::NotReady);

    let (gate, waiter) = mid_gate();
    let t_adm = Arc::clone(&admitted);
    let t_lim = Arc::clone(&limits);
    let picker = thread::spawn(move || {
        waiter.run(|| {
            let a = Target {
                id: p0_id,
                ..Target::default()
            };
            let recorded = t_adm.record(Key::Seed(1), &t_lim, Part::default(), FIRST, &a);
            t_adm.unbook(Key::Seed(1), FIRST);
            let booked = t_lim.book(Part::default(), FIRST | DECODES);
            if booked {
                t_lim.unbook(FIRST | DECODES);
            }
            (recorded, free_at(&t_lim, 0, 0), t_lim.open(), booked)
        })
    });

    let saw_p0_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));
    let h_saw_p0 = Arc::clone(&saw_p0_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p0_id && !h_saw_d0.load(SeqCst) {
            h_saw_p0.store(true, SeqCst);
            gate.pause();
        }
    });

    let _ = admitted.swept(&clock, now);
    drop(_hook);
    let (recorded, mid_free0, mid_open, mid_book) = picker
        .join()
        .expect("picker joins")
        .expect("picker ran mid-restate");

    assert!(saw_p0_before_d0.load(SeqCst));
    assert!(recorded);
    assert_eq!(
        mid_free0, 0,
        "unpicking staged worker A outside pass must not publish its +1 to free[0] before pass ends"
    );
    assert!(!mid_open);
    assert!(!mid_book);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
    assert!(!limits.open());
}

/// Multi-pool sized fits() must not straddle (100,10) -> (10,10) -> (10,100) across two single-pool restates.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn sized_fits_does_not_straddle_two_single_pool_restates() {
    let entries = BandEntries::of([BandTerms {
        bands: (-100, -1),
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    }]);
    let mut admitted = Admitted::new(1);
    let p_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let d_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tok_rule = |role, index, pool, sent: &Arc<DispatchCredit>| LoadLimitRule {
        role,
        index,
        pool,
        reopen: 100,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
            100.0,
            Some(sent),
        )
    };
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        vec![
            tok_rule("prefill", 0, 0, &p_tally),
            tok_rule("decode", 1, 1, &d_tally),
        ],
        pd_hold(entries),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let (p0_url, p0, p0_id) = (
        "http://straddle-prefill:8000",
        ready_worker("http://straddle-prefill:8000", MODEL),
        worker_id(&*ready_worker("http://straddle-prefill:8000", MODEL)),
    );
    let (d0_url, d0, d0_id) = (
        "http://straddle-decode:8000",
        ready_worker("http://straddle-decode:8000", MODEL),
        worker_id(&*ready_worker("http://straddle-decode:8000", MODEL)),
    );
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&p0)).is_some());
    assert!(registry.register(Arc::clone(&d0)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    // Initial capacity: (prefill=100, decode=10) — both under limit (free=1 on both pools).
    monitor.apply_pushed_load(&p0, 0, &QueuedSample(0), t0);
    monitor.apply_pushed_load(&d0, 0, &QueuedSample(90), t0);
    monitor.flush_pushed_for_test();
    let snap0 = monitor.load_snapshot();

    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        Some(&snap0),
        (&clock, t0),
        &mut drops,
        (|_| true, |_| {}),
    );
    assert_eq!(admitted.reported(&snap0, &clock, t0), 0);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);

    let ask50 = Part {
        tokens: 50,
        uncached: 0,
        output: 0,
    };
    assert!(
        !limits.fits(ask50, FIRST | DECODES),
        "before straddle: (100, 10) must reject 50 tokens"
    );
    let (gate, waiter) = mid_gate();
    let calls = Arc::new(AtomicUsize::new(0));
    let h_calls = Arc::clone(&calls);
    let t_lim = Arc::clone(&limits);
    let reader = thread::spawn(move || {
        struct ClearSetStep;
        impl Drop for ClearSetStep {
            fn drop(&mut self) {
                clear_set_step();
            }
        }
        let _clear = ClearSetStep;
        on_set_step(move || {
            if h_calls.fetch_add(1, SeqCst) == 1 {
                gate.pause();
            }
        });
        t_lim.fits(ask50, FIRST | DECODES)
    });

    // While fits() is paused after reading prefill=100, run two single-pool restates:
    // (100,10) -> (10,10) -> (10,100). Neither crosses the free threshold.
    let ran = waiter
        .run(|| {
            let t1 = t0 + Duration::from_secs(1);
            monitor.apply_pushed_load(&p0, 0, &QueuedSample(90), t1);
            monitor.flush_pushed_for_test();
            assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 0);

            let t2 = t0 + Duration::from_secs(2);
            monitor.apply_pushed_load(&d0, 0, &QueuedSample(0), t2);
            monitor.flush_pushed_for_test();
            assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t2), 0);
        })
        .is_some();
    let fits = reader.join().expect("reader joins");

    assert!(
        ran,
        "fits() must pause between prefill and decode pool reads"
    );
    assert!(calls.load(SeqCst) >= 2);
    assert!(
        !fits,
        "50-token fits() must not combine prefill=100 with decode=100 across single-pool restates ({p0_url}, {d0_url})"
    );
    assert!(
        !limits.fits(ask50, FIRST | DECODES),
        "after straddle: (10, 100) must reject 50 tokens"
    );
}

/// Recovery Sweep after an aborted load publication must replay latest_heard to the unvisited decoder.
#[test]
fn aborted_load_publication_sweep_replays_latest_snapshot_to_unvisited_decoder() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_queued_and_sent_rules(1.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let ((p0_url, p0, p0_id), (d0_url, d0, d0_id)) =
        ordered_pair("replay-prefill", "replay-decode");
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let snap0 = snapshot_of(&[(&p0_url, 1), (&d0_url, 0)], t0);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        Some(&snap0),
        (&clock, t0),
        &mut drops,
        (|_| true, |_| {}),
    );
    assert_eq!(admitted.reported(&snap0, &clock, t0), 0);
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);

    // Snapshot 1 changes (prefill=0, decode=1) -> (1, 0), then unwinds after staging prefill.
    let t1 = t0 + Duration::from_secs(1);
    let snap1 = snapshot_of(&[(&p0_url, 0), (&d0_url, 1)], t1);
    let saw_p0 = Arc::new(AtomicBool::new(false));
    let h_saw_p0 = Arc::clone(&saw_p0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == p0_id {
            h_saw_p0.store(true, SeqCst);
            panic!("mid-publication unwind before unvisited decoder");
        }
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _ = admitted.reported(&snap1, &clock, t1);
    }));
    drop(_hook);

    assert!(unwound.is_err());
    assert!(saw_p0.load(SeqCst));
    assert!(!limits.open());

    // Next whole Sweep must replay latest_heard (snap1) to d0 before clearing RESTATE_CLOSED.
    let _ = admitted.swept(&clock, t1);
    assert_eq!(
        free_at(&limits, 1, 0),
        0,
        "unvisited decoder must apply latest_heard snap1 (decode=0) during recovery sweep"
    );
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert!(
        !limits.open(),
        "recovery must publish (1,0), never stale (1,1)"
    );
}

/// Update::Refresh must only hold sizing_restating for models with due workers, leaving other models unblocked.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn refresh_only_holds_sizing_for_due_model_and_skips_unrelated_models() {
    use crate::load::signals::SignalColumn;

    let entries = BandEntries::of([BandTerms {
        bands: (-100, -1),
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    }]);
    let mut admitted = Admitted::new(1);
    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    admitted.name_signals(slice::from_ref(&held));
    let p_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let d_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mk_rule = |role, index, pool, sent: &Arc<DispatchCredit>| LoadLimitRule {
        role,
        index,
        pool,
        signals: [(held.clone(), 1.0)].into_iter().collect(),
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
            100.0,
            Some(sent),
        )
    };
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        vec![
            mk_rule("prefill", 0, 0, &p_tally),
            mk_rule("decode", 1, 1, &d_tally),
        ],
        pd_hold(entries),
        [0],
    );
    let admitted = Arc::new(admitted);
    let lim_a = admitted.load_limits(0, "model-a").expect("model-a room");
    let lim_b = admitted.load_limits(0, "model-b").expect("model-b room");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let pa = ready_worker("http://ref-a-p:8000", "model-a");
    let da = ready_worker("http://ref-a-d:8000", "model-a");
    let pb = ready_worker("http://ref-b-p:8000", "model-b");
    let db = ready_worker("http://ref-b-d:8000", "model-b");
    let (pa_id, da_id, pb_id, db_id) = (
        worker_id(&*pa),
        worker_id(&*da),
        worker_id(&*pb),
        worker_id(&*db),
    );
    let registry = Arc::new(WorkerRegistry::new());
    for w in [&pa, &da, &pb, &db] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    // Model A gets a sample at t0 (expires at t0 + MAX_AGE); Model B gets a fresher sample at t0 + 10s.
    monitor.apply_pushed_load(&pa, 0, &QueuedSample(0), t0);
    monitor.apply_pushed_load(&da, 0, &QueuedSample(0), t0);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();
    let t_b = t0 + Duration::from_secs(10);
    monitor.apply_pushed_load(&pb, 0, &QueuedSample(0), t_b);
    monitor.apply_pushed_load(&db, 0, &QueuedSample(0), t_b);
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();

    let mut drops = DeferredDrops::default();
    let pa_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pa)]);
    let da_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&da)]);
    let pb_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pb)]);
    let db_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&db)]);
    admitted.staffed_into_pools(
        &lim_a,
        &[
            Some((0, (&pa_list, None, &[pa_id], None, 0))),
            Some((1, (&da_list, None, &[da_id], None, 0))),
        ],
        Some(&snap_a),
        (&clock, t0),
        &mut drops,
        (|_| true, |_| {}),
    );
    admitted.staffed_into_pools(
        &lim_b,
        &[
            Some((0, (&pb_list, None, &[pb_id], None, 0))),
            Some((1, (&db_list, None, &[db_id], None, 0))),
        ],
        Some(&snap_b),
        (&clock, t_b),
        &mut drops,
        (|_| true, |_| {}),
    );
    assert!(lim_b.fits(
        Part {
            tokens: 10,
            uncached: 0,
            output: 0
        },
        FIRST | DECODES
    ));

    let (gate, waiter) = mid_gate();
    let t_lim_b = Arc::clone(&lim_b);
    let reader = thread::spawn(move || {
        waiter.run(|| {
            t_lim_b.fits_checked(
                Part {
                    tokens: 10,
                    uncached: 0,
                    output: 0,
                },
                FIRST | DECODES,
            )
        })
    });

    let fired = Arc::new(AtomicBool::new(false));
    let h_fired = Arc::clone(&fired);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == pa_id && !h_fired.swap(true, SeqCst) {
            gate.pause();
        }
    });

    let t_refresh = t0 + MAX_AGE + Duration::from_millis(1);
    let _ = admitted.refresh(&clock, t_refresh);
    drop(_hook);
    let mid_fits_b = reader
        .join()
        .expect("reader joins")
        .expect("reader observed mid-refresh");

    assert!(fired.load(SeqCst));
    assert_eq!(
        mid_fits_b,
        Some(true),
        "Update::Refresh for expired model-a must not take sizing_restating hold on non-due model-b"
    );
}

/// A failed non-whole full-scan publication after a FIFO abort must not keep the room closed through the next clean sweep.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn failed_partial_publication_after_fifo_abort_does_not_block_next_clean_sweep() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        pd_queued_and_sent_rules(2.0),
        pd_hold(BandEntries::NONE),
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let ((_, p0, p0_id), (_, d0_raw, d0_id)) = ordered_pair("keep-prefill", "keep-decode");
    let d0_mask = Arc::new(AtomicU8::new(0));
    let d0: Arc<dyn Worker> = panicking_reads(Arc::clone(&d0_raw), Arc::clone(&d0_mask));
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);

    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&p0)).is_some());
    assert!(registry.register(Arc::clone(&d0)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    monitor.apply_pushed_load(&p0, 0, &QueuedSample(2), t0);
    monitor.apply_pushed_load(&d0, 0, &QueuedSample(0), t0);
    monitor.flush_pushed_for_test();
    let snap0 = monitor.load_snapshot();

    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        Some(&snap0),
        (&clock, t0),
        &mut drops,
        (|_| true, |_| {}),
    );
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 1);

    // 1. Trigger a FIFO abort by unwinding after staging prefill +1 during Publication.
    let t1 = t0 + Duration::from_secs(1);
    monitor.apply_pushed_load(&p0, 0, &QueuedSample(0), t1);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();
    let saw_p0 = Arc::new(AtomicBool::new(false));
    let h_saw_p0 = Arc::clone(&saw_p0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == p0_id {
            h_saw_p0.store(true, SeqCst);
            panic!("fifo abort after staging prefill");
        }
    });
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = admitted.reported(&snap1, &clock, t1);
    }));
    drop(_hook);
    assert!(res.is_err());
    assert!(saw_p0.load(SeqCst));
    assert!(limits.unbooking_closed(), "FIFO room must close on unwind");

    // 2. Run a non-whole full-scan Update::Publication where d0 fails without staging anything.
    let t2 = t0 + Duration::from_secs(2);
    monitor.apply_pushed_load(&d0, 0, &QueuedSample(1), t2);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    d0_mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert!(admitted.reported(&snap2, &clock, t2) > 0);
    assert!(limits.unbooking_closed());

    // 3. Heal d0 and run a clean whole Sweep: recovery must succeed on this very sweep.
    d0_mask.store(0, SeqCst);
    let t3 = t0 + Duration::from_secs(3);
    let _ = admitted.swept(&clock, t3);
    assert!(
        !limits.unbooking_closed(),
        "clean whole sweep after failed partial publication must clear RESTATE_CLOSED"
    );
    assert!(limits.open());
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
}

#[test]
fn mid_gate_timeout_fails_rendezvous() {
    let (gate, waiter) = mid_gate();
    let failed = Arc::clone(&gate.failed);
    let (done_tx, done_rx) = mpsc::sync_channel(0);
    let reader = thread::spawn(move || {
        waiter.run(|| {
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
            true
        })
    });
    gate.pause_within(Duration::from_millis(20));
    assert!(
        failed.load(SeqCst),
        "timed-out MidGate::pause must record failed rendezvous"
    );
    let _ = done_tx.send(());
    let observed = reader.join().expect("reader joins without blocking");
    assert!(
        observed.is_none(),
        "stalled waiter must observe failed rendezvous (None) instead of silently passing"
    );
}

/// Preemption must stay deferred after `free_gen` bumps and `staged` drains until `RESTATE_STAGED` clears.
#[test]
fn put_out_defers_across_staged_drain_until_restate_staged_clears() {
    use super::super::{put_out::PutOut, RESTATE_RECHECK, RESTATE_STAGED};

    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    let admission: Admission = serde_json::from_value(serde_json::json!({
        "load_limits": {
            "prefill": [{
                "limit": 2,
                "reopen_at_percent": 100,
                "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
            }],
            "decode": [{
                "limit": 1,
                "reopen_at_percent": 100,
                "metrics": [{ "name": "sent.requests" }],
            }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": -10, "size": 4, "timeout_ms": 5000, "can_preempt": true },
                { "priority": -100, "size": 4, "timeout_ms": 5000, "preemptible": "before_first_byte" },
            ],
        },
    }))
    .expect("pd preemption admission");
    document.admissions.insert("pd".to_owned(), admission);
    document.bindings[0].admission = Some("pd".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("spec validates");
    let admitted = Arc::clone(spec.engine().admitted().expect("admission on"));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let ((p0_url, p0, p0_id), (d0_url, d0, _)) = ordered_pair("drain-prefill", "drain-decode");
    let prefills = Arc::new(PublishedList::new(Arc::from([Arc::clone(&p0)])));
    let decodes = Arc::new(PublishedList::new(Arc::from([Arc::clone(&d0)])));
    let classes = PartnerClasses::number(1, [&[0][..]]);
    let t0 = Instant::now();
    let snap0 = snapshot_of(&[(&p0_url, 1), (&d0_url, 0)], t0);
    engine.reported(&snap0, t0);

    let pair = PairLists::of(prefills.lent(), decodes.lent(), &classes, &OpenPairs);
    let mut victim_req = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    victim_req.priority = -100;
    let (victim, victim_wait) = engine.preemptible(|| engine.place(&victim_req));
    let _victim = victim.expect("victim places on (p0, d0)");
    let _victim_wait = victim_wait.expect("victim listed for preemption");
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    assert_eq!(free_at(&limits, 0, 0), 0);
    assert_eq!(free_at(&limits, 1, 0), 0);

    let t1 = t0 + Duration::from_secs(1);
    let snap1 = snapshot_of(&[(&p0_url, 0)], t1);
    let observed = Arc::new(Mutex::new(None));
    let h_obs = Arc::clone(&observed);
    let h_lim = Arc::clone(&limits);
    let _hook = on_restate_worker(move |(id, _)| {
        if id != p0_id || h_obs.lock().expect("obs lock").is_some() {
            return;
        }
        // Emulate the publication window after free_gen bumps and staged drains, before free adds
        // and RESTATE_STAGED clears.
        h_lim.free_gen.fetch_add(1, SeqCst);
        let drained = h_lim.pools[0].staged[0].swap(0, SeqCst);
        let mid_out = h_lim.put_out_checked(-10, None);
        let mid_hold = h_lim.seek_deferred_hold();
        let recheck_set = h_lim.restate_flags.load(SeqCst) & RESTATE_RECHECK != 0;
        h_lim.pools[0].staged[0].store(drained, SeqCst);
        *h_obs.lock().expect("obs lock") = Some((drained, mid_out, mid_hold, recheck_set));
    });

    engine.reported(&snap1, t1);
    drop(_hook);

    let (drained, mid_out, mid_hold, recheck_set) = observed
        .lock()
        .expect("obs lock")
        .expect("hook ran after p0 staged +1");
    assert_eq!(drained, 1, "prefill +1 must be staged before publication");
    assert_eq!(
        mid_out,
        PutOut::Deferred,
        "put_out_checked must defer while RESTATE_STAGED is set even after staged drains"
    );
    assert!(
        mid_hold,
        "seek_deferred_hold must stay true while RESTATE_STAGED is set even after staged drains"
    );
    assert!(
        recheck_set,
        "seek_deferred_hold must set RESTATE_RECHECK while publication is in progress"
    );
    assert_eq!(
        limits.restate_flags.load(SeqCst) & (RESTATE_STAGED | RESTATE_RECHECK),
        0
    );
    assert!(!limits.seek_deferred_hold());
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
    assert_eq!(
        limits.put_out_checked(-10, None),
        PutOut::Evicted(-100),
        "after publication completes, decode-only shortage must evict the victim"
    );
}
