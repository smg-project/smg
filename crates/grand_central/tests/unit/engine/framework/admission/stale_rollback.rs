//! Exact O(1) stale-member tracking and reconciliation after rollback unwinds.

use std::{
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        mpsc, Arc, Barrier, Weak,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::{
    load_limit, load_panics::on_worker_load, look, worker_id, Admitted, DecisionClock, Key,
    LoadLimits, Part, Role, Target, WorkerId, WorkerVerdict, COUNT_ONLY, FIRST, MODEL,
};
use crate::{
    engine::framework::admission::{
        over_bit,
        put_out::{Carried, PutOut},
        sizing::NO_SLOT,
    },
    stages::cost_terms::CostTerm,
};

const FLEET: usize = 64;
const OTHER_MODEL: &str = "model-b";

fn url_of(prefix: &str, idx: usize) -> String {
    format!("http://{prefix}-{idx}:8000")
}

fn target_of(id: WorkerId) -> Target {
    Target {
        position: 0,
        id,
        dp_rank: 0,
        pair: None,
    }
}

fn staff_fleet(
    admitted: &Admitted,
    limits: &Arc<LoadLimits>,
    prefix: &str,
    model: &str,
    count: usize,
    clock: &DecisionClock,
    now: Instant,
) -> (Arc<[Arc<dyn Worker>]>, Vec<WorkerId>) {
    let workers: Arc<[Arc<dyn Worker>]> = (0..count)
        .map(|i| ready_worker(&url_of(prefix, i), model))
        .collect::<Vec<_>>()
        .into();
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(limits, 0, (&workers, &ids, None), None, clock, now);
    (workers, ids)
}

#[test]
fn stale_rollback_reconciles_only_affected_member_in_o1_without_locking_kept() {
    let mut admitted = Admitted::new(2);
    let rule = || load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    admitted.admit("room-a", (i32::MIN, -1), vec![rule()], COUNT_ONLY, [0]);
    admitted.admit("room-b", (i32::MIN, -1), vec![rule()], COUNT_ONLY, [1]);
    let admitted = Arc::new(admitted);
    let room_a = admitted.load_limits(0, MODEL).expect("room-a");
    let room_b = admitted.load_limits(1, OTHER_MODEL).expect("room-b");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let (_workers_a, ids_a) = staff_fleet(&admitted, &room_a, "obs-a", MODEL, FLEET, &clock, t0);
    let (_workers_b, _ids_b) =
        staff_fleet(&admitted, &room_b, "obs-b", OTHER_MODEL, 16, &clock, t0);
    assert_eq!(room_a.pools[0].free[0].load(SeqCst), FLEET as i32);

    assert!(admitted.record(
        Key::Seed(1),
        &room_a,
        Part::default(),
        FIRST,
        &target_of(ids_a[0])
    ));
    assert_eq!(
        admitted
            .verdicts(&room_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(true)
    );
    assert_eq!(room_a.pools[0].free[0].load(SeqCst), (FLEET - 1) as i32);

    admitted.rollback_unbook(Key::Seed(1), FIRST);
    assert!(room_a.unbooking_closed());
    assert!(room_a.needs_unobservable_recheck());

    let locked = Arc::new(Barrier::new(2));
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let holder_admitted = Arc::clone(&admitted);
    let holder_locked = Arc::clone(&locked);
    let holder = thread::spawn(move || {
        let _kept = holder_admitted.kept.lock();
        holder_locked.wait();
        let _ = release_rx.recv_timeout(Duration::from_secs(5));
    });
    locked.wait();

    let w0_reads = Arc::new(AtomicUsize::new(0));
    let other_a_reads = Arc::new(AtomicUsize::new(0));
    let b_reads = Arc::new(AtomicUsize::new(0));
    let (done_tx, done_rx) = mpsc::channel::<bool>();
    let rec_admitted = Arc::clone(&admitted);
    let rec_room_a = Arc::clone(&room_a);
    let w0_cb = Arc::clone(&w0_reads);
    let other_a_cb = Arc::clone(&other_a_reads);
    let b_cb = Arc::clone(&b_reads);
    let w0_url = url_of("obs-a", 0);
    let reconciler = thread::spawn(move || {
        let _hook = on_worker_load(move |w| {
            let url = w.url();
            if url == w0_url {
                w0_cb.fetch_add(1, SeqCst);
            } else if url.starts_with("http://obs-a-") {
                other_a_cb.fetch_add(1, SeqCst);
            } else {
                b_cb.fetch_add(1, SeqCst);
            }
        });
        let reopened = rec_admitted.recheck_unobservable_in_flight(&rec_room_a);
        let _ = done_tx.send(reopened);
    });

    let completed_unlocked = done_rx.recv_timeout(Duration::from_millis(300));
    let _ = release_tx.send(());
    holder.join().expect("holder thread joins");
    reconciler.join().expect("reconciler thread joins");

    assert_eq!(
        completed_unlocked,
        Ok(true),
        "observable stale rollback reconciliation must finish without locking Admitted::kept"
    );
    assert!(
        w0_reads.load(SeqCst) >= 1,
        "affected rolled-back worker w0 must be rejudged"
    );
    assert_eq!(
        other_a_reads.load(SeqCst),
        0,
        "other 63 observable workers in the same room must not be scanned"
    );
    assert_eq!(
        b_reads.load(SeqCst),
        0,
        "workers in unrelated rooms must not be scanned"
    );
    assert_eq!(
        admitted
            .verdicts(&room_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(false)
    );
    assert_eq!(room_a.pools[0].free[0].load(SeqCst), FLEET as i32);
    assert!(!room_a.unbooking_closed());
    assert!(!room_a.needs_unobservable_recheck());
}

#[test]
fn stale_rollback_retired_member_and_panicking_load_stay_consistent_and_bounded() {
    // Part A: stale member retired concurrently before reconciliation.
    {
        let mut admitted = Admitted::new(1);
        let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
        admitted.admit("room", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
        let room = admitted.load_limits(0, MODEL).expect("room");
        let clock = DecisionClock::new();
        let t0 = Instant::now();

        let (workers, ids) = staff_fleet(&admitted, &room, "ret", MODEL, FLEET, &clock, t0);
        assert!(admitted.record(
            Key::Seed(1),
            &room,
            Part::default(),
            FIRST,
            &target_of(ids[0])
        ));
        admitted.rollback_unbook(Key::Seed(1), FIRST);
        assert!(room.needs_unobservable_recheck());

        let w0_since = admitted
            .member_of(&room, 0, (ids[0], 0))
            .expect("w0 member");
        w0_since.gone();
        assert_eq!(room.pools[0].free[0].load(SeqCst), (FLEET - 1) as i32);

        let reads = Arc::new(AtomicUsize::new(0));
        let reads_cb = Arc::clone(&reads);
        let _hook = on_worker_load(move |_| {
            reads_cb.fetch_add(1, SeqCst);
        });
        assert!(admitted.recheck_unobservable_in_flight(&room));
        assert_eq!(
            reads.load(SeqCst),
            0,
            "retired stale member and untouched peers must not incur load reads"
        );
        assert_eq!(room.pools[0].free[0].load(SeqCst), (FLEET - 1) as i32);
        assert!(!room.unbooking_closed());
        assert!(!room.needs_unobservable_recheck());

        // Drop the old list, keep workers[1..], and add a replacement to recycle the freed slot.
        let mut next_workers: Vec<Arc<dyn Worker>> = workers[1..].to_vec();
        let w_new = ready_worker(&url_of("ret", FLEET), MODEL);
        let new_id = worker_id(&*w_new);
        next_workers.push(w_new);
        let next_list: Arc<[Arc<dyn Worker>]> = next_workers.into();
        let mut next_ids: Vec<_> = ids[1..].to_vec();
        next_ids.push(new_id);
        drop(workers);
        admitted.staffed(
            &room,
            0,
            (&next_list, &next_ids, None),
            None,
            &clock,
            t0 + Duration::from_secs(1),
        );
        assert_eq!(room.pools[0].free[0].load(SeqCst), FLEET as i32);
        assert!(!room.needs_unobservable_recheck());
    }

    // Part B: stale member whose `Worker::load()` panics with a re-entrant payload.
    {
        struct ReenterRecheck {
            admitted: Arc<Admitted>,
            room: Arc<LoadLimits>,
            reentered: Arc<AtomicUsize>,
        }
        impl Drop for ReenterRecheck {
            fn drop(&mut self) {
                let _ = self.admitted.recheck_unobservable_in_flight(&self.room);
                self.reentered.fetch_add(1, SeqCst);
            }
        }

        let mut admitted = Admitted::new(1);
        let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
        admitted.admit("panic-room", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
        let admitted = Arc::new(admitted);
        let room = admitted.load_limits(0, MODEL).expect("panic-room");
        let clock = DecisionClock::new();
        let t0 = Instant::now();

        let (_workers, ids) = staff_fleet(&admitted, &room, "pan", MODEL, FLEET, &clock, t0);
        let w0_member = admitted
            .member_of(&room, 0, (ids[0], 0))
            .expect("w0 member");
        assert!(admitted.record(
            Key::Seed(2),
            &room,
            Part::default(),
            FIRST,
            &target_of(ids[0])
        ));
        admitted.rollback_unbook(Key::Seed(2), FIRST);
        assert!(room.needs_unobservable_recheck());

        let w0_url = url_of("pan", 0);
        let other_reads = Arc::new(AtomicUsize::new(0));
        let reentered = Arc::new(AtomicUsize::new(0));
        let other_cb = Arc::clone(&other_reads);
        let reentered_cb = Arc::clone(&reentered);
        let adm_cb = Arc::clone(&admitted);
        let room_cb = Arc::clone(&room);
        let _hook = on_worker_load(move |w| {
            if w.url() == w0_url {
                panic_any(ReenterRecheck {
                    admitted: Arc::clone(&adm_cb),
                    room: Arc::clone(&room_cb),
                    reentered: Arc::clone(&reentered_cb),
                });
            }
            other_cb.fetch_add(1, SeqCst);
        });

        let _ = admitted.recheck_unobservable_in_flight(&room);
        assert_eq!(reentered.load(SeqCst), 1, "payload dropped after unlock");
        assert_eq!(
            other_reads.load(SeqCst),
            0,
            "panicking stale member must not trigger reads on unrelated workers"
        );
        assert_ne!(
            w0_member.load.over.load(SeqCst) & over_bit(0, 0),
            0,
            "panicking stale worker must stay marked full"
        );
        assert_eq!(room.pools[0].free[0].load(SeqCst), (FLEET - 1) as i32);
        assert!(!room.unbooking_closed());
        assert!(!room.needs_unobservable_recheck());

        // Bounded: a follow-up call performs zero reads.
        let again_reads = Arc::new(AtomicUsize::new(0));
        let again_cb = Arc::clone(&again_reads);
        let _hook2 = on_worker_load(move |_| {
            again_cb.fetch_add(1, SeqCst);
        });
        assert!(!admitted.recheck_unobservable_in_flight(&room));
        assert_eq!(again_reads.load(SeqCst), 0);
    }

    // Part C: single-worker room stays closed when its sole stale member panics on load().
    {
        let mut admitted = Admitted::new(1);
        let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
        admitted.admit("solo", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
        let room = admitted.load_limits(0, MODEL).expect("solo");
        let clock = DecisionClock::new();
        let t0 = Instant::now();

        let (_workers, ids) = staff_fleet(&admitted, &room, "solo", MODEL, 1, &clock, t0);
        let member = admitted.member_of(&room, 0, (ids[0], 0)).expect("member");
        assert!(admitted.record(
            Key::Seed(3),
            &room,
            Part::default(),
            FIRST,
            &target_of(ids[0])
        ));
        admitted.rollback_unbook(Key::Seed(3), FIRST);

        let _hook = on_worker_load(|_| panic_any("solo load panic"));
        let _ = admitted.recheck_unobservable_in_flight(&room);
        assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
        assert_eq!(room.pools[0].free[0].load(SeqCst), 0);
        assert!(!room.open());
        assert!(!room.unbooking_closed());
        assert!(!room.needs_unobservable_recheck());
    }
}

#[test]
fn stale_reconcile_deferred_during_restate_retains_dirty_member() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    admitted.admit("defer", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let room = admitted.load_limits(0, MODEL).expect("defer");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let (_workers, ids) = staff_fleet(&admitted, &room, "def", MODEL, FLEET, &clock, t0);
    let w0 = admitted.member_of(&room, 0, (ids[0], 0)).expect("w0");
    assert!(admitted.record(
        Key::Seed(4),
        &room,
        Part::default(),
        FIRST,
        &target_of(ids[0])
    ));
    admitted.rollback_unbook(Key::Seed(4), FIRST);

    // Simulate an in-progress `Held::restate` on w0 (odd `restating` turn).
    w0.load.restating.fetch_add(1, SeqCst);
    let other_reads = Arc::new(AtomicUsize::new(0));
    let other_cb = Arc::clone(&other_reads);
    let w0_url = url_of("def", 0);
    let w0_reads = Arc::new(AtomicUsize::new(0));
    let w0_cb = Arc::clone(&w0_reads);
    let _hook = on_worker_load(move |w| {
        if w.url() == w0_url {
            w0_cb.fetch_add(1, SeqCst);
        } else {
            other_cb.fetch_add(1, SeqCst);
        }
    });

    assert!(!admitted.recheck_unobservable_in_flight(&room));
    assert!(
        room.needs_unobservable_recheck() && room.unbooking_closed(),
        "deferred stale member must keep stale flag set until rejudged"
    );
    assert!(w0.load.rejudge.load(SeqCst));
    assert_eq!(other_reads.load(SeqCst), 0);

    // Once restate finishes (even turn), the retained dirty bit reconciles w0 in O(1).
    w0.load.restating.fetch_add(1, SeqCst);
    assert!(admitted.recheck_unobservable_in_flight(&room));
    assert!(w0_reads.load(SeqCst) >= 1);
    assert_eq!(other_reads.load(SeqCst), 0);
    assert_eq!(room.pools[0].free[0].load(SeqCst), FLEET as i32);
    assert!(!room.unbooking_closed());
    assert!(!room.needs_unobservable_recheck());
}

#[test]
fn stale_rollback_epoch_prevents_old_reconciler_clearing_newer_rollback() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    admitted.admit("epoch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let room = admitted.load_limits(0, MODEL).expect("epoch");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let (_workers, ids) = staff_fleet(&admitted, &room, "ep", MODEL, 4, &clock, t0);
    assert!(admitted.record(
        Key::Seed(10),
        &room,
        Part::default(),
        FIRST,
        &target_of(ids[0])
    ));
    admitted.rollback_unbook(Key::Seed(10), FIRST);
    assert!(room.needs_unobservable_recheck());

    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let paused = Arc::new(AtomicBool::new(false));
    let paused_cb = Arc::clone(&paused);
    let w0_url = url_of("ep", 0);
    let rec_admitted = Arc::clone(&admitted);
    let rec_room = Arc::clone(&room);
    let reconciler = thread::spawn(move || {
        let _hook = on_worker_load(move |w| {
            if w.url() == w0_url && !paused_cb.swap(true, SeqCst) {
                let _ = entered_tx.send(());
                let _ = resume_rx.recv_timeout(Duration::from_secs(5));
            }
        });
        rec_admitted.recheck_unobservable_in_flight(&rec_room)
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reconciler enters w0 rejudge after snapshotting generation");

    let _ = admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert!(!room.needs_unobservable_recheck());

    assert!(admitted.record(
        Key::Seed(11),
        &room,
        Part::default(),
        FIRST,
        &target_of(ids[1])
    ));
    admitted.rollback_unbook(Key::Seed(11), FIRST);
    assert!(room.needs_unobservable_recheck());
    assert_eq!(room.pools[0].free[0].load(SeqCst), 3);

    resume_tx.send(()).expect("resume old reconciler");
    let _ = reconciler.join().expect("reconciler joins");

    assert!(
        room.needs_unobservable_recheck() && room.unbooking_closed(),
        "older reconciler CAS must not clear a newer rollback published after a concurrent sweep"
    );
    assert_eq!(room.pools[0].free[0].load(SeqCst), 3);

    assert!(admitted.recheck_unobservable_in_flight(&room));
    assert_eq!(room.pools[0].free[0].load(SeqCst), 4);
    assert!(!room.needs_unobservable_recheck());
    assert!(!room.unbooking_closed());
}

#[test]
fn stale_rollback_paused_restate_keeps_stale_gate_until_publish_and_restores_on_unwind() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    admitted.admit("paused", (-100, 99), vec![rule], look::putting_out(), [0]);
    let admitted = Arc::new(admitted);
    let room = admitted.load_limits(0, MODEL).expect("paused");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let (_workers, ids) = staff_fleet(&admitted, &room, "pr", MODEL, 1, &clock, t0);
    let target = target_of(ids[0]);
    let listed = admitted
        .list_placed(
            &room,
            (Part::default(), FIRST, -50),
            &target,
            Carried::default(),
        )
        .expect("listed lower-band request");

    // Part A: paused Held::restate keeps stale gate armed until publication.
    assert!(admitted.record(Key::Seed(20), &room, Part::default(), FIRST, &target));
    admitted.rollback_unbook(Key::Seed(20), FIRST);
    assert!(room.unbooking_closed());

    let (paused_tx, paused_rx) = mpsc::channel::<()>();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let h_adm = Arc::clone(&admitted);
    let h_clock = Arc::clone(&clock);
    let restater = thread::spawn(move || {
        look::at_the_look(move || {
            let _ = paused_tx.send(());
            let _ = resume_rx.recv_timeout(Duration::from_secs(5));
        });
        let _ = h_adm.restated_of(&target, &h_clock, t0 + Duration::from_secs(1));
    });

    paused_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("Held::restate pauses after taking stale work");

    assert!(
        !admitted.recheck_unobservable_in_flight(&room),
        "unlocked reconciler must not clear stale gate while Held::restate holds claimed work"
    );
    assert!(
        room.unbooking_closed() && room.needs_unobservable_recheck(),
        "claimed rollback work must stay visible until Held::restate publishes capacity"
    );
    assert_eq!(
        room.put_out_checked(0, None),
        PutOut::Deferred,
        "eviction must defer instead of using obsolete pre-rollback capacity"
    );

    resume_tx.send(()).expect("resume Held::restate");
    restater.join().expect("restater joins");

    assert_eq!(room.pools[0].free[0].load(SeqCst), 1);
    assert!(admitted.recheck_unobservable_in_flight(&room));
    assert!(!room.unbooking_closed());
    assert!(!room.needs_unobservable_recheck());

    // Part B: unwinding Held::restate restores both dirty member and pending gate.
    assert!(admitted.record(Key::Seed(21), &room, Part::default(), FIRST, &target));
    admitted.rollback_unbook(Key::Seed(21), FIRST);
    assert_eq!(room.pools[0].free[0].load(SeqCst), 0);

    let (paused_tx2, paused_rx2) = mpsc::channel::<()>();
    let (resume_tx2, resume_rx2) = mpsc::channel::<()>();
    let h_adm2 = Arc::clone(&admitted);
    let h_clock2 = Arc::clone(&clock);
    let unwinder = thread::spawn(move || {
        look::at_the_look(move || {
            let _ = paused_tx2.send(());
            let _ = resume_rx2.recv_timeout(Duration::from_secs(5));
            panic!("simulated unwind during Held::restate");
        });
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _ = h_adm2.restated_of(&target, &h_clock2, t0 + Duration::from_secs(2));
        }));
    });

    paused_rx2
        .recv_timeout(Duration::from_secs(5))
        .expect("Held::restate pauses before unwind");
    assert!(!admitted.recheck_unobservable_in_flight(&room));
    assert!(room.unbooking_closed());

    resume_tx2.send(()).expect("trigger unwind");
    unwinder.join().expect("unwinder joins");

    assert!(
        room.unbooking_closed() && room.needs_unobservable_recheck(),
        "unwinding Held::restate must restore both dirty member and stale gate"
    );
    assert_eq!(room.pools[0].free[0].load(SeqCst), 0);

    assert!(admitted.recheck_unobservable_in_flight(&room));
    assert_eq!(room.pools[0].free[0].load(SeqCst), 1);
    assert!(!room.unbooking_closed());
    assert!(!room.needs_unobservable_recheck());
    let _ = room.put_out_list().expect("put_out list").commit(&listed);
}

#[test]
fn stale_rollback_drain_holds_slots_lock_across_overflow_page_growth() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    admitted.admit("overflow", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let room = admitted.load_limits(0, MODEL).expect("overflow");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    // Fill slots 0..8192 (inline page + first overflow page).
    for _ in 0..8192 {
        let _ = room.stale.register(Weak::new());
    }
    room.stale.dirty.mark(4096);
    room.mark_unobservable_stale();

    // Hold `slots` as `register` does while growing overflow pages past 8,192 slots.
    let slots_guard = room.stale.slots.lock();
    let rec_admitted = Arc::clone(&admitted);
    let rec_room = Arc::clone(&room);
    let drainer = thread::spawn(move || rec_admitted.recheck_unobservable_in_flight(&rec_room));

    let start = Instant::now();
    while !room.stale.reconcile.is_locked() && start.elapsed() < Duration::from_secs(2) {
        thread::yield_now();
    }
    assert!(room.stale.reconcile.is_locked());
    thread::sleep(Duration::from_millis(20));

    assert!(
        room.stale.dirty.drain_while(|_| false),
        "drain must hold slots lock before draining dirty bitmap so overflow-page growth cannot lose marks"
    );
    drop(slots_guard);
    assert!(drainer.join().expect("drainer joins"));
    assert!(!room.needs_unobservable_recheck());

    // Register a real member onto the second overflow page (slot >= 8192) and reconcile it.
    let (_workers, ids) = staff_fleet(&admitted, &room, "ovf", MODEL, 1, &clock, t0);
    let member = admitted
        .member_of(&room, 0, (ids[0], 0))
        .expect("ovf member");
    assert!(member.stale_slot.load(SeqCst) >= 8192);
    assert!(admitted.record(
        Key::Seed(30),
        &room,
        Part::default(),
        FIRST,
        &target_of(ids[0])
    ));
    admitted.rollback_unbook(Key::Seed(30), FIRST);
    assert_eq!(room.pools[0].free[0].load(SeqCst), 0);
    assert!(admitted.recheck_unobservable_in_flight(&room));
    assert_eq!(room.pools[0].free[0].load(SeqCst), 1);
    assert!(!room.needs_unobservable_recheck());
}

#[test]
fn stale_rollback_retired_booking_does_not_rejudge_recycled_slot_replacement() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    admitted.admit("recycle", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let room = admitted.load_limits(0, MODEL).expect("recycle");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let (workers, ids) = staff_fleet(&admitted, &room, "old", MODEL, 2, &clock, t0);
    let old_w0 = admitted.member_of(&room, 0, (ids[0], 0)).expect("old w0");
    let recycled_slot = old_w0.stale_slot.load(SeqCst);

    old_w0.gone();
    let new_w0 = ready_worker(&url_of("rep", 0), MODEL);
    let new_id = worker_id(&*new_w0);
    let next_workers: Arc<[Arc<dyn Worker>]> =
        vec![Arc::clone(&new_w0), Arc::clone(&workers[1])].into();
    let next_ids = vec![new_id, ids[1]];
    drop(workers);
    admitted.staffed(
        &room,
        0,
        (&next_workers, &next_ids, None),
        None,
        &clock,
        t0 + Duration::from_secs(1),
    );
    let rep_since = admitted
        .member_of(&room, 0, (new_id, 0))
        .expect("replacement");
    assert_eq!(rep_since.stale_slot.load(SeqCst), recycled_slot);

    // Late mark from the retired booking after the slot was recycled to the replacement.
    room.mark_stale_member(recycled_slot);
    assert!(room.needs_unobservable_recheck());

    let rep_reads = Arc::new(AtomicUsize::new(0));
    let rep_reads_cb = Arc::clone(&rep_reads);
    let rep_url = url_of("rep", 0);
    let _hook = on_worker_load(move |w| {
        if w.url() == rep_url {
            rep_reads_cb.fetch_add(1, SeqCst);
            panic_any("spurious load read on unrelated replacement");
        }
    });

    assert!(admitted.recheck_unobservable_in_flight(&room));
    assert_eq!(
        rep_reads.load(SeqCst),
        0,
        "retired booking mark must not read unrelated replacement's load"
    );
    assert!(
        !rep_since.load.load_panicked.load(SeqCst),
        "replacement must not have a load panic latched from a retired booking's stale mark"
    );
    assert_eq!(rep_since.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert!(!room.needs_unobservable_recheck());
    assert!(!room.unbooking_closed());
}

#[test]
fn stale_rollback_reactivated_member_gets_fresh_slot_after_slot_reuse() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    admitted.admit("reactivate", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let room = admitted.load_limits(0, MODEL).expect("reactivate");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let w0 = ready_worker(&url_of("react", 0), MODEL);
    let w0_id = worker_id(&*w0);
    let orig_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let pub1 = Arc::new(());
    admitted.staffed_published(
        &room,
        0,
        (&orig_list, Some(&pub1), &[w0_id], None, 0),
        None,
        &clock,
        t0,
    );
    let orig_since = admitted.member_of(&room, 0, (w0_id, 0)).expect("orig w0");
    let old_slot = orig_since.stale_slot.load(SeqCst);
    assert_ne!(old_slot, NO_SLOT);
    assert!(admitted.record(
        Key::Seed(50),
        &room,
        Part::default(),
        FIRST,
        &target_of(w0_id)
    ));
    assert_eq!(room.pools[0].free[0].load(SeqCst), 0);

    // Park the booked member so its stale slot returns to the free list.
    drop(pub1);
    let _ = admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(orig_since.memberships((w0_id, 0)), 0);
    assert_eq!(orig_since.stale_slot.load(SeqCst), NO_SLOT);

    // Reuse the freed slot for an unrelated replacement worker.
    let rep = ready_worker(&url_of("react-rep", 0), MODEL);
    let rep_id = worker_id(&*rep);
    let rep_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&rep)]);
    let pub_rep = Arc::new(());
    admitted.staffed_published(
        &room,
        0,
        (&rep_list, Some(&pub_rep), &[rep_id], None, 0),
        None,
        &clock,
        t0 + Duration::from_secs(2),
    );
    let rep_since = admitted
        .member_of(&room, 0, (rep_id, 0))
        .expect("replacement");
    assert_eq!(rep_since.stale_slot.load(SeqCst), old_slot);
    assert_eq!(room.pools[0].free[0].load(SeqCst), 1);

    // Rejoin the original list so Held::join reactivates the parked Since with a fresh slot.
    let pub2 = Arc::new(());
    admitted.staffed_published(
        &room,
        0,
        (&orig_list, Some(&pub2), &[w0_id], None, 0),
        None,
        &clock,
        t0 + Duration::from_secs(3),
    );
    let rejoined = admitted
        .member_of(&room, 0, (w0_id, 0))
        .expect("rejoined w0");
    assert!(
        Arc::ptr_eq(&rejoined, &orig_since),
        "rejoining the original list must reactivate the parked Since"
    );
    assert_ne!(rejoined.stale_slot.load(SeqCst), old_slot);
    assert_eq!(
        admitted
            .verdicts(&room, Some(-100))
            .overloaded(Role::Single, (w0_id, 0)),
        Some(true)
    );
    assert_eq!(room.pools[0].free[0].load(SeqCst), 1);

    admitted.rollback_unbook(Key::Seed(50), FIRST);

    let w0_reads = Arc::new(AtomicUsize::new(0));
    let rep_reads = Arc::new(AtomicUsize::new(0));
    let w0_reads_cb = Arc::clone(&w0_reads);
    let rep_reads_cb = Arc::clone(&rep_reads);
    let w0_url = url_of("react", 0);
    let rep_url = url_of("react-rep", 0);
    let _hook = on_worker_load(move |w| {
        let url = w.url();
        if url == w0_url {
            w0_reads_cb.fetch_add(1, SeqCst);
        } else if url == rep_url {
            rep_reads_cb.fetch_add(1, SeqCst);
            panic_any("spurious load read on replacement holding old slot");
        }
    });

    let (reopened, more) = admitted.recheck_stale_bounded(&room, true);
    assert!(
        reopened,
        "one bounded recheck must restore capacity for the reactivated member"
    );
    assert!(
        !more,
        "one bounded recheck must finish the single stale reactivated member"
    );
    assert_ne!(rejoined.stale_slot.load(SeqCst), NO_SLOT);
    assert!(
        w0_reads.load(SeqCst) >= 1,
        "reactivated rolled-back worker must be rejudged"
    );
    assert_eq!(
        rep_reads.load(SeqCst),
        0,
        "replacement holding the recycled slot must not be read"
    );
    assert!(!rep_since.load.load_panicked.load(SeqCst));
    assert_eq!(
        admitted
            .verdicts(&room, Some(-100))
            .overloaded(Role::Single, (w0_id, 0)),
        Some(false)
    );
    assert_eq!(
        admitted
            .verdicts(&room, Some(-100))
            .overloaded(Role::Single, (rep_id, 0)),
        Some(false)
    );
    assert_eq!(room.pools[0].free[0].load(SeqCst), 2);
    assert!(!room.needs_unobservable_recheck());
    assert!(!room.unbooking_closed());
    drop((pub_rep, pub2));
}

#[test]
fn stale_rollback_reconcile_pending_stale_releases_stale_rooms_lock_before_recheck() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    admitted.admit("lock-free-bg", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let room = admitted.load_limits(0, MODEL).expect("lock-free-bg");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let (_workers, ids) = staff_fleet(&admitted, &room, "bg", MODEL, 2, &clock, t0);
    for (i, &id) in ids.iter().enumerate() {
        assert!(admitted.record(
            Key::Seed(40 + i as u64),
            &room,
            Part::default(),
            FIRST,
            &target_of(id)
        ));
    }
    for i in 0..ids.len() {
        admitted.rollback_unbook(Key::Seed(40 + i as u64), FIRST);
    }

    let (_, more) = admitted.recheck_stale_bounded(&room, true);
    assert!(
        more,
        "second dirty member must queue room for background drain"
    );

    let saw_load = Arc::new(AtomicBool::new(false));
    let locked_during_recheck = Arc::new(AtomicBool::new(false));
    let saw_cb = Arc::clone(&saw_load);
    let locked_cb = Arc::clone(&locked_during_recheck);
    let adm_cb = Arc::clone(&admitted);
    let _hook = on_worker_load(move |_| {
        saw_cb.store(true, SeqCst);
        if adm_cb.stale.get().is_some_and(|s| s.rooms.is_locked()) {
            locked_cb.store(true, SeqCst);
        }
    });

    assert!(admitted.has_stale_rooms());
    assert!(admitted.reconcile_pending_stale());
    assert!(!admitted.has_stale_rooms());
    assert!(
        saw_load.load(SeqCst),
        "reconcile_pending_stale must recheck the remaining dirty member"
    );
    assert!(
        !locked_during_recheck.load(SeqCst),
        "stale_rooms lock must not be held while recheck_unobservable_in_flight runs"
    );
    assert!(!room.needs_unobservable_recheck());
    assert!(!room.unbooking_closed());
}
