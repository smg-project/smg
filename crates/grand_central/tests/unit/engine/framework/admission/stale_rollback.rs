//! Exact O(1) stale-member tracking and reconciliation after rollback unwinds.

use std::{
    panic::panic_any,
    sync::{
        atomic::{AtomicUsize, Ordering::SeqCst},
        mpsc, Arc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::{
    load_limit, load_panics::on_worker_load, worker_id, Admitted, DecisionClock, Key, LoadLimits,
    Part, Role, Target, WorkerId, WorkerVerdict, COUNT_ONLY, FIRST, MODEL,
};
use crate::{engine::framework::admission::over_bit, stages::cost_terms::CostTerm};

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
