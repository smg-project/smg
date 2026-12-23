//! Deterministic regression tests for torn multi-pool restate publication (#14292).

use std::{
    cell::RefCell,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering::SeqCst},
        Arc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};

use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::{ready_worker, WorkerMonitor, WorkerRegistry},
    worker::WorkerStatus,
};

use super::{
    load_limit, look, worker_id, Admitted, BandEntries, DecisionClock, DispatchCredit, Hold,
    IncrementalSink, Key, LoadLimitRule, LoadLimits, Part, QueuedSample, SentSettings, Target,
    WorkerId, DECODES, FIRST, MODEL, QUEUED,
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

struct RestateHookGuard;

impl Drop for RestateHookGuard {
    fn drop(&mut self) {
        RESTATE_STEP.with(|slot| *slot.borrow_mut() = None);
    }
}

fn on_restate_worker(step: impl FnMut((WorkerId, u16)) + 'static) -> RestateHookGuard {
    RESTATE_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
    RestateHookGuard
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

    let enter_mid = Arc::new(Barrier::new(2));
    let exit_mid = Arc::new(Barrier::new(2));
    let saw_p1_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));
    let mid_open = Arc::new(AtomicBool::new(false));
    let mid_candidate = Arc::new(AtomicBool::new(false));
    let mid_book = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let t_enter = Arc::clone(&enter_mid);
    let t_exit = Arc::clone(&exit_mid);
    let t_open = Arc::clone(&mid_open);
    let t_cand = Arc::clone(&mid_candidate);
    let t_book = Arc::clone(&mid_book);
    let canceller = thread::spawn(move || {
        t_enter.wait();
        // Cancel FIFO ticket t1 -> Tickets::release_ticket -> lock-free load_limits -> book(t2).
        engine.give_up(t1, ReleaseReason::Abandoned);
        let room = t_adm.load_limits(0, MODEL).expect("pd room");
        t_open.store(room.open(), SeqCst);
        t_cand.store(room.candidate(Part::default()), SeqCst);
        let booked = room.book(Part::default(), FIRST | DECODES);
        if booked {
            room.unbook(FIRST | DECODES);
        }
        t_book.store(booked, SeqCst);
        t_exit.wait();
    });

    let h_saw_p1 = Arc::clone(&saw_p1_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p1_id && !h_saw_d0.load(SeqCst) {
            h_saw_p1.store(true, SeqCst);
            enter_mid.wait();
            exit_mid.wait();
        }
    });

    // Placing against the new prefill list triggers staff_pools_first -> Update::Join restate.
    let join_outcome = engine.place(&join_req);
    drop(_hook);
    canceller.join().expect("canceller thread joins");

    assert!(
        saw_p1_before_d0.load(SeqCst),
        "test must visit new prefiller before unready decoder"
    );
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
    assert!(!mid_open.load(SeqCst), "latch must stay closed mid-restate");
    assert!(
        !mid_candidate.load(SeqCst),
        "candidate() must stay false mid-restate"
    );
    assert!(
        !mid_book.load(SeqCst),
        "book() must not grant a turn mid-restate"
    );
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

    let enter_mid = Arc::new(Barrier::new(2));
    let exit_mid = Arc::new(Barrier::new(2));
    let saw_d1_before_p0 = Arc::new(AtomicBool::new(false));
    let saw_p0 = Arc::new(AtomicBool::new(false));
    let mid_book = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let t_enter = Arc::clone(&enter_mid);
    let t_exit = Arc::clone(&exit_mid);
    let t_book = Arc::clone(&mid_book);
    let reader = thread::spawn(move || {
        t_enter.wait();
        let room = t_adm.load_limits(0, MODEL).expect("pd room");
        let booked = room.book(Part::default(), FIRST | DECODES);
        if booked {
            room.unbook(FIRST | DECODES);
        }
        t_book.store(booked, SeqCst);
        t_exit.wait();
    });

    let h_saw_d1 = Arc::clone(&saw_d1_before_p0);
    let h_saw_p0 = Arc::clone(&saw_p0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == p0_id {
            h_saw_p0.store(true, SeqCst);
        } else if id == d1_id && !h_saw_p0.load(SeqCst) {
            h_saw_d1.store(true, SeqCst);
            enter_mid.wait();
            exit_mid.wait();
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
    reader.join().expect("reader joins");

    assert!(saw_d1_before_p0.load(SeqCst));
    assert!(!mid_book.load(SeqCst));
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

    let enter_mid = Arc::new(Barrier::new(2));
    let exit_mid = Arc::new(Barrier::new(2));
    let saw_p0_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));
    let mid_book = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let t_enter = Arc::clone(&enter_mid);
    let t_exit = Arc::clone(&exit_mid);
    let t_book = Arc::clone(&mid_book);
    let reader = thread::spawn(move || {
        t_enter.wait();
        let room = t_adm.load_limits(0, MODEL).expect("pd room");
        let booked = room.book(Part::default(), FIRST | DECODES);
        if booked {
            room.unbook(FIRST | DECODES);
        }
        t_book.store(booked, SeqCst);
        t_exit.wait();
    });

    let h_saw_p0 = Arc::clone(&saw_p0_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p0_id && !h_saw_d0.load(SeqCst) {
            h_saw_p0.store(true, SeqCst);
            enter_mid.wait();
            exit_mid.wait();
        }
    });

    assert_eq!(admitted.reported(&snap1, &clock, t1), 0);
    drop(_hook);
    reader.join().expect("reader joins");

    assert!(saw_p0_before_d0.load(SeqCst));
    assert!(!mid_book.load(SeqCst));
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

    let enter_mid = Arc::new(Barrier::new(2));
    let exit_mid = Arc::new(Barrier::new(2));
    let saw_p0_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));
    let mid_lvl1_book = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let t_enter = Arc::clone(&enter_mid);
    let t_exit = Arc::clone(&exit_mid);
    let t_lvl1 = Arc::clone(&mid_lvl1_book);
    let reader = thread::spawn(move || {
        t_enter.wait();
        let room = t_adm.load_limits(0, MODEL).expect("pd room");
        let part = Under {
            part: Part::default(),
            level: 1,
        };
        let booked = room.book(part, FIRST | DECODES);
        if booked {
            room.unbook(FIRST | DECODES);
        }
        t_lvl1.store(booked, SeqCst);
        t_exit.wait();
    });

    let h_saw_p0 = Arc::clone(&saw_p0_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p0_id && !h_saw_d0.load(SeqCst) {
            h_saw_p0.store(true, SeqCst);
            enter_mid.wait();
            exit_mid.wait();
        }
    });

    assert_eq!(admitted.reported(&snap1, &clock, t1), 0);
    drop(_hook);
    reader.join().expect("reader joins");

    assert!(saw_p0_before_d0.load(SeqCst));
    assert!(!mid_lvl1_book.load(SeqCst));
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

    let enter_join = Arc::new(Barrier::new(2));
    let exit_join = Arc::new(Barrier::new(2));
    let saw_p1_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0_join = Arc::new(AtomicBool::new(false));
    let mid_join_fits = Arc::new(AtomicBool::new(false));
    let mid_join_measure_full = Arc::new(AtomicBool::new(false));

    let t_adm_j = Arc::clone(&admitted);
    let t_enter_j = Arc::clone(&enter_join);
    let t_exit_j = Arc::clone(&exit_join);
    let t_fits_j = Arc::clone(&mid_join_fits);
    let t_meas_j = Arc::clone(&mid_join_measure_full);
    let reader_j = thread::spawn(move || {
        t_enter_j.wait();
        let room = t_adm_j.load_limits(0, MODEL).expect("pd room");
        t_fits_j.store(room.fits(ask50, FIRST | DECODES), SeqCst);
        t_meas_j.store(room.measure(0).full(), SeqCst);
        t_exit_j.wait();
    });

    let h_saw_p1 = Arc::clone(&saw_p1_before_d0);
    let h_saw_d0_j = Arc::clone(&saw_d0_join);
    let _hook_j = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0_j.store(true, SeqCst);
        } else if id == p1_id && !h_saw_d0_j.load(SeqCst) {
            h_saw_p1.store(true, SeqCst);
            enter_join.wait();
            exit_join.wait();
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
    reader_j.join().expect("join reader joins");
    assert!(saw_p1_before_d0.load(SeqCst));
    assert!(
        !mid_join_fits.load(SeqCst),
        "sized fits(50) must not observe new prefiller alongside unready decoder"
    );
    assert!(mid_join_measure_full.load(SeqCst));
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

    let enter_mid = Arc::new(Barrier::new(2));
    let exit_mid = Arc::new(Barrier::new(2));
    let saw_p0_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));
    let mid_fits = Arc::new(AtomicBool::new(false));
    let mid_measure_full = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let t_enter = Arc::clone(&enter_mid);
    let t_exit = Arc::clone(&exit_mid);
    let t_fits = Arc::clone(&mid_fits);
    let t_meas = Arc::clone(&mid_measure_full);
    let reader = thread::spawn(move || {
        t_enter.wait();
        let room = t_adm.load_limits(0, MODEL).expect("pd room");
        t_fits.store(room.fits(ask50, FIRST | DECODES), SeqCst);
        t_meas.store(room.measure(0).full(), SeqCst);
        t_exit.wait();
    });

    let h_saw_p0 = Arc::clone(&saw_p0_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p0_id && !h_saw_d0.load(SeqCst) {
            h_saw_p0.store(true, SeqCst);
            enter_mid.wait();
            exit_mid.wait();
        }
    });

    assert_eq!(admitted.reported(&snap1, &clock, t2), 0);
    drop(_hook);
    reader.join().expect("reader joins");

    assert!(saw_p0_before_d0.load(SeqCst));
    assert!(
        !mid_fits.load(SeqCst),
        "sized fits(50) must not observe grown prefiller alongside unready decoder"
    );
    assert!(
        mid_measure_full.load(SeqCst),
        "sized measure() must report FULL during torn PD restate"
    );
    assert!(!limits.fits(ask50, FIRST | DECODES));

    // Subcase C: when d0 IS ready and a concurrent fits() defers during restated_of_added
    // (wake_sized = false, unchanged load), only sizing_recheck sets woke=true (no lost wake).
    d0.set_status(WorkerStatus::Ready);
    let _ = admitted.swept(&clock, t2);
    assert!(limits.fits(ask50, FIRST | DECODES));

    let enter_wake = Arc::new(Barrier::new(2));
    let exit_wake = Arc::new(Barrier::new(2));
    let t_adm2 = Arc::clone(&admitted);
    let t_enter2 = Arc::clone(&enter_wake);
    let t_exit2 = Arc::clone(&exit_wake);
    let waiter = thread::spawn(move || {
        t_enter2.wait();
        let room = t_adm2.load_limits(0, MODEL).expect("pd room");
        assert!(!room.fits(ask50, FIRST | DECODES));
        t_exit2.wait();
    });

    let fired = Arc::new(AtomicBool::new(false));
    let h_fired = Arc::clone(&fired);
    let _hook2 = on_restate_worker(move |(id, _)| {
        if id == p0_id && !h_fired.swap(true, SeqCst) {
            enter_wake.wait();
            exit_wake.wait();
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
    waiter.join().expect("waiter joins");
    assert_eq!(faults, 0);
    assert!(fired.load(SeqCst));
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

    let enter_mid = Arc::new(Barrier::new(2));
    let exit_mid = Arc::new(Barrier::new(2));
    let saw_p0_first = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));
    let mid_book = Arc::new(AtomicBool::new(false));

    let t_adm = Arc::clone(&admitted);
    let t_enter = Arc::clone(&enter_mid);
    let t_exit = Arc::clone(&exit_mid);
    let t_book = Arc::clone(&mid_book);
    let reader = thread::spawn(move || {
        t_enter.wait();
        let room = t_adm.load_limits(0, MODEL).expect("pd room");
        let booked = room.book(Part::default(), FIRST | DECODES);
        if booked {
            room.unbook(FIRST | DECODES);
        }
        t_book.store(booked, SeqCst);
        t_exit.wait();
    });

    let h_p0 = Arc::clone(&saw_p0_first);
    let h_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_d0.store(true, SeqCst);
        } else if id == p0_id && !h_d0.load(SeqCst) {
            h_p0.store(true, SeqCst);
            enter_mid.wait();
            exit_mid.wait();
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
    reader.join().expect("reader joins");

    assert_eq!(faults, 0);
    assert!(saw_p0_first.load(SeqCst));
    assert!(!mid_book.load(SeqCst));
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

    let saw_p1_before_d0 = Arc::new(AtomicBool::new(false));
    let saw_d0 = Arc::new(AtomicBool::new(false));
    let mid_book = Arc::new(AtomicBool::new(false));
    let enter_mid = Arc::new(Barrier::new(2));
    let exit_mid = Arc::new(Barrier::new(2));

    let t_adm = Arc::clone(&admitted);
    let t_enter = Arc::clone(&enter_mid);
    let t_exit = Arc::clone(&exit_mid);
    let t_book = Arc::clone(&mid_book);
    let reader = thread::spawn(move || {
        t_enter.wait();
        let room = t_adm.load_limits(0, MODEL).expect("pd room");
        let booked = room.book(Part::default(), FIRST | DECODES);
        if booked {
            room.unbook(FIRST | DECODES);
        }
        t_book.store(booked, SeqCst);
        t_exit.wait();
    });

    let h_saw_p1 = Arc::clone(&saw_p1_before_d0);
    let h_saw_d0 = Arc::clone(&saw_d0);
    let _hook = on_restate_worker(move |(id, _)| {
        if id == d0_id {
            h_saw_d0.store(true, SeqCst);
        } else if id == p1_id && !h_saw_d0.load(SeqCst) {
            h_saw_p1.store(true, SeqCst);
            enter_mid.wait();
            exit_mid.wait();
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
    reader.join().expect("reader joins");

    assert!(res.is_err(), "join restate must resume injected panic");
    assert!(saw_p1_before_d0.load(SeqCst));
    assert!(
        saw_d0.load(SeqCst),
        "d0 must still be restated after p0 panicked"
    );
    assert!(!mid_book.load(SeqCst));
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 0);
    assert!(!limits.open());
    d0.set_status(WorkerStatus::Ready);
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert!(limits.open());
}

/// An uncaught unwind mid-Sweep must flush all deferred +free deltas, clear staging, and release
/// the multi-pool sizing restate guard so PoolRoom::free never drifts and fits() never wedges.
#[test]
fn uncaught_unwind_during_sweep_flushes_staged_free_and_releases_sizing_hold() {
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

    // Close p0, then mark p0 Ready so the next Sweep stages +1 on pool 0 before unwinding.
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
    // Drop flushed +1 cleanly, cleared CROSSED on latch, owed a wake, and released sizing hold.
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
    assert_eq!(
        limits.latch.load(SeqCst) & CROSSED,
        0,
        "Drop must clear CROSSED on latch after flush"
    );
    assert!(
        limits.fits(Part::default(), FIRST | DECODES),
        "Drop must release sizing restate hold"
    );
    assert!(admitted.takes_owed(), "Drop must owe wake for waiters");
    limits.waits(false);
    assert!(limits.open(), "latch must be open once waiters clear");

    // A subsequent Sweep must not double-flush any stale staged delta.
    let _ = admitted.swept(&clock, now);
    assert_eq!(free_at(&limits, 0, 0), 1);
    assert_eq!(free_at(&limits, 1, 0), 1);
}
