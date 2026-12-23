//! Booking and token charge counts for the hold and rate limit tests.

use std::{
    cell::Cell,
    sync::{atomic::Ordering::SeqCst, Arc},
};

use rustc_hash::FxHashMap;

use super::{Admitted, Bookings, Part, Standing, SHARDS};

thread_local! {
    static LOOKUPS: Cell<u32> = const { Cell::new(0) };
}

pub(super) fn looked_up() {
    LOOKUPS.with(|count| count.set(count.get() + 1));
}

pub(crate) fn lookups() -> u32 {
    LOOKUPS.with(Cell::get)
}

fn tables_of(admitted: &Admitted) -> Vec<Arc<Bookings>> {
    if let Some(active) = admitted.active.get() {
        if let Some(kept) = active.documents.load().as_deref() {
            return kept.iter().map(|(_, table, _)| Arc::clone(table)).collect();
        }
    }
    admitted
        .bookings
        .get()
        .map(Arc::clone)
        .into_iter()
        .collect()
}

/// Bookings that still hold a pool must end by the request's last word.
pub(crate) fn booked(admitted: &Admitted) -> usize {
    let mut parts = 0;
    for bookings in tables_of(admitted) {
        for kept in &bookings.0 {
            let kept = kept.lock();
            parts += kept
                .booked
                .values()
                .filter(|booking| booking.pools != 0)
                .count();
        }
    }
    parts
}

pub(crate) fn with_kept_locked<R>(admitted: &Admitted, f: impl FnOnce() -> R) -> R {
    let _kept = admitted.kept.lock();
    f()
}

pub(crate) fn worker_on_reader(admitted: &Admitted, pool: usize) -> Box<dyn Fn() -> i64> {
    let kept = admitted.kept.lock();
    let loads: Vec<_> = kept
        .workers
        .values()
        .flat_map(|held| held.of.iter())
        .filter(|member| member.pool == pool)
        .map(|member| Arc::clone(&member.since.load))
        .collect();
    assert!(!loads.is_empty(), "pool {pool} must have a joined worker");
    Box::new(move || loads.iter().map(|load| load.on.read().0).sum())
}

pub(crate) fn on_workers(admitted: &Admitted) -> (Vec<Vec<f64>>, u32) {
    let kept = admitted.kept.lock();
    let mut loads = Vec::new();
    let mut turns = 0;
    for known in &kept.known {
        let load_limits = &known.load_limits;
        let out = load_limits.pools.iter();
        turns += out.map(|room| room.turns_out.load(SeqCst)).sum::<u32>();
        for (at, (rule, _)) in load_limits.limits().enumerate() {
            if load_limits.counts_nothing(rule) {
                continue;
            }
            let mut counted = Vec::new();
            for held in kept.workers.values() {
                for member in &held.of {
                    let stands = member.since.stands_in(load_limits, rule.pool);
                    if let (true, Some(Some((used, _, _)))) = (stands, member.parts.get(at)) {
                        let load = used + rule.added_on(&member.since.load);
                        counted.push((held.worker.url().to_owned(), load));
                    }
                }
            }
            counted.sort_by(|one, other| one.0.cmp(&other.0));
            loads.push(counted.into_iter().map(|(_, load)| load).collect());
        }
    }
    (loads, turns)
}

/// A decode call may leave a pair's record with no pool booked until its next event.
/// No booking record may outlive its pair.
pub(crate) fn records(admitted: &Admitted) -> usize {
    tables_of(admitted)
        .into_iter()
        .flat_map(|bookings| {
            bookings
                .0
                .iter()
                .map(|kept| kept.lock().booked.len())
                .collect::<Vec<_>>()
        })
        .sum()
}

/// Capacity in entries must stay zero until the first booking, even on a missed lookup.
pub(crate) fn room(admitted: &Admitted) -> usize {
    admitted.bookings.get().map_or(0, |bookings| {
        bookings
            .0
            .iter()
            .map(|kept| kept.lock().booked.capacity())
            .sum()
    })
}

pub(crate) fn bookings_charged(bookings: &Bookings) -> usize {
    bookings
        .0
        .iter()
        .map(|kept| {
            let kept = kept.lock();
            kept.charged.len() + kept.chosen.len() + kept.asked.len()
        })
        .sum()
}

pub(crate) fn charged(admitted: &Admitted) -> usize {
    admitted.bookings.get().map_or(0, |bookings| {
        bookings
            .0
            .iter()
            .map(|kept| {
                let kept = kept.lock();
                kept.charged.len() + kept.chosen.len() + kept.asked.len()
            })
            .sum()
    })
}

pub(crate) fn chosen(admitted: &Admitted) -> usize {
    admitted.bookings.get().map_or(0, |bookings| {
        bookings.0.iter().map(|kept| kept.lock().chosen.len()).sum()
    })
}

pub(crate) fn at_the_crossing(step: impl FnMut() + 'static) {
    super::super::tests::at_the_crossing(step);
}

pub(crate) fn at_the_rejudge(step: impl FnOnce() + 'static) {
    super::super::tests::at_the_rejudge(step);
}

pub(crate) fn released(admitted: &Admitted, pool: usize) {
    admitted.senders.load().for_each(&mut |_, members| {
        let of_pool = members.iter().filter(|member| member.pool == pool);
        for member in of_pool.filter(|member| member.load.on.read().0 > 0) {
            member.unpicked(Part::default(), 0, true);
        }
    });
}

/// Each shard holds one booking map and three charge maps, even when empty.
#[test]
fn an_engine_that_keeps_no_charge_holds_1536_bytes_for_the_words() {
    let map = size_of::<FxHashMap<u64, u64>>();
    assert_eq!(map, 32);
    // Controller builds add 512 bytes per engine for leases whose requests an arrival may evict.
    let kept_out = usize::from(cfg!(feature = "controller"));
    assert_eq!(size_of::<Standing>(), (4 + kept_out) * map);
    assert_eq!(3 * map * SHARDS, 1_536);
    assert_eq!(kept_out * map * SHARDS, 512 * kept_out);
}

#[test]
fn a_validated_spec_leaves_its_booking_table_unallocated() {
    use serde_json::json;

    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        stages::registry::StageRegistry,
    };

    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let admitted = spec.engine().admitted().expect("an admission");
    assert!(admitted.bookings.get().is_none());
}

#[test]
fn a_slot_claimed_by_generation_one_is_shared_with_generation_zero() {
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize};

    use serde_json::json;
    use smg_worker::{
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        worker::WorkerType,
    };

    use super::{
        super::{Since, Tally, WorkerLoad},
        ActiveBookings, Slots,
    };
    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        engine::view::WorkerId,
        stages::registry::StageRegistry,
    };

    let make = |generation: u64, active: &Arc<ActiveBookings>| {
        let mut doc = PolicySpec::preset("round_robin").expect("preset");
        doc.generation = generation;
        let adm: Admission = serde_json::from_value(json!({
            "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        }))
        .expect("admission");
        doc.admissions.insert("batch".to_owned(), adm);
        doc.bindings[0].admission = Some("batch".to_owned());
        let catalog = StageRegistry::builtin().holding_requests();
        let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates");
        let admitted = spec.engine().admitted().expect("admitted");
        admitted.share_active(Arc::clone(active));
        admitted.load_limits(0, "model-a").expect("limits")
    };
    let make_worker = || -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new("http://w0:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        )
    };
    let make_since = |limits: &Arc<super::LoadLimits>, slot: &Arc<super::BookedSlot>| {
        let worker = (WorkerId(1), 0);
        Arc::new(Since {
            load_limits: Arc::clone(limits),
            pool: 0,
            worker: (worker.0, worker.1, 1),
            memberships: AtomicUsize::new(1),
            load: Arc::new(WorkerLoad {
                slot: Arc::clone(slot),
                over: AtomicU64::new(0),
                provisional: AtomicU64::new(0),
                stated: limits.unstated(1),
                near: Tally::default(),
                restating: AtomicU32::new(0),
                live_worker: None,
                rejudge: AtomicBool::new(false),
                worker: (worker.0, worker.1, 1),
                report_at: AtomicU64::new(0),
                load_panicked: AtomicBool::new(false),
                restate_drained: AtomicU64::new(0),
                restate_read: AtomicU64::new(0),
                restate_published: AtomicU64::new(0),
                room_lock: None,
            }),
            unobservable: false,
            sizing_slot: AtomicU32::new(super::super::sizing::NO_SLOT),
            last_unobservable_in_flight: AtomicI64::new(0),
        })
    };

    let active = Arc::new(ActiveBookings::default());
    let (g2, g1, g0) = (make(2, &active), make(1, &active), make(0, &active));
    let worker_a = make_worker();
    let worker_b = make_worker();
    let worker = (WorkerId(1), 0);

    let claim1 = active.slots.claim(&g1, 0, worker, &worker_a);
    let slot1 = Arc::clone(&claim1.1);
    let since1 = make_since(&g1, &slot1);
    Slots::install(claim1, 1, &since1);

    let claim0 = active.slots.claim(&g0, 0, worker, &worker_a);
    let slot0 = Arc::clone(&claim0.1);
    assert!(Arc::ptr_eq(&slot1, &slot0), "gen 0 reuses gen 1's slot");
    assert_eq!(slot0.generation.load(SeqCst), 1, "gen 1 remains owner");
    drop(claim0);

    let claim_other = active.slots.claim(&g0, 0, worker, &worker_b);
    let slot_other = Arc::clone(&claim_other.1);
    assert!(
        !Arc::ptr_eq(&slot1, &slot_other),
        "different registration gets its own slot"
    );
    let since_other = make_since(&g0, &slot_other);
    Slots::install(claim_other, 0, &since_other);

    let claim2 = active.slots.claim(&g2, 0, worker, &worker_a);
    assert!(
        Arc::ptr_eq(&slot1, &claim2.1),
        "lower-generation install did not clobber gen 1's live slot"
    );
    drop(claim2);
}

#[test]
fn claim_does_not_upgrade_replaced_worker_under_slots_lock() {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        },
        thread,
    };

    use serde_json::json;
    use smg_worker::{
        identity::{
            basic::{RequestCompletionSink, Worker},
            builder::BasicWorkerBuilder,
        },
        worker::WorkerType,
    };

    use super::{ActiveBookings, Slots};
    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        engine::{records::DecisionClock, view::WorkerId},
        stages::registry::StageRegistry,
    };

    #[derive(Debug)]
    struct CheckUnlocked {
        slots: Arc<Slots>,
        saw_unlocked: Arc<AtomicBool>,
    }

    impl RequestCompletionSink for CheckUnlocked {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }

    impl Drop for CheckUnlocked {
        fn drop(&mut self) {
            assert!(
                !self.slots.map.is_locked(),
                "worker destructor must not run under Slots lock"
            );
            self.saw_unlocked.store(true, SeqCst);
        }
    }

    let make = |generation: u64, active: &Arc<ActiveBookings>| {
        let mut doc = PolicySpec::preset("round_robin").expect("preset");
        doc.generation = generation;
        let adm: Admission = serde_json::from_value(json!({
            "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        }))
        .expect("admission");
        doc.admissions.insert("batch".to_owned(), adm);
        doc.bindings[0].admission = Some("batch".to_owned());
        let catalog = StageRegistry::builtin().holding_requests();
        let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates");
        let admitted = Arc::clone(spec.engine().admitted().expect("admitted"));
        admitted.share_active(Arc::clone(active));
        let limits = admitted.load_limits(0, "model-a").expect("limits");
        (admitted, limits)
    };

    let active = Arc::new(ActiveBookings::default());
    let (admitted1, limits1) = make(1, &active);
    let (_admitted2, limits2) = make(2, &active);
    let worker_a: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://w0:8000")
            .worker_type(WorkerType::Regular)
            .build(),
    );
    let saw_unlocked = Arc::new(AtomicBool::new(false));
    worker_a.set_completion_sink(Some(Arc::new(CheckUnlocked {
        slots: Arc::clone(&active.slots),
        saw_unlocked: Arc::clone(&saw_unlocked),
    })));
    let worker_b: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://w0:8000")
            .worker_type(WorkerType::Regular)
            .build(),
    );
    let id = WorkerId(1);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);
    let clock = DecisionClock::new();
    let _ = admitted1.staffed(
        &limits1,
        0,
        (&list_a, &[id], None),
        None,
        &clock,
        std::time::Instant::now(),
    );
    let _keep_since = Arc::clone(
        &admitted1
            .senders
            .load()
            .get(&(id, 0))
            .expect("gen 1 sender")[0],
    );
    drop((list_a, admitted1, limits1));
    assert_eq!(Arc::strong_count(&worker_a), 1);

    let done = AtomicBool::new(false);
    let upgraded = AtomicBool::new(false);
    let ready = Barrier::new(2);
    thread::scope(|scope| {
        scope.spawn(|| {
            ready.wait();
            for _ in 0..2000 {
                let claim = active.slots.claim(&limits2, 0, (id, 0), &worker_b);
                drop(claim);
                if upgraded.load(Ordering::Acquire) {
                    break;
                }
            }
            done.store(true, Ordering::Release);
        });
        let mut held = Some(worker_a);
        ready.wait();
        while !done.load(Ordering::Acquire) {
            if held.as_ref().is_some_and(|w| Arc::strong_count(w) > 1) {
                upgraded.store(true, Ordering::Release);
                held = None;
                break;
            }
            std::hint::spin_loop();
        }
        drop(held);
    });
    assert!(
        !upgraded.load(Ordering::Acquire),
        "Slots::claim must not upgrade the old worker's Weak under the lock"
    );
    assert!(saw_unlocked.load(SeqCst));
}

#[cfg(feature = "controller")]
pub(crate) fn outs(admitted: &Admitted) -> usize {
    admitted.bookings.get().map_or(0, |bookings| {
        bookings.0.iter().map(|kept| kept.lock().outs.len()).sum()
    })
}

#[cfg(feature = "controller")]
pub(crate) fn kept_offer_stub() -> super::KeptOffer {
    super::KeptOffer(std::sync::Weak::new(), Part::default(), 0, 0)
}

#[cfg(feature = "controller")]
impl Admitted {
    pub(crate) fn out_was_put_out(&self, lease: u64) -> bool {
        use super::{Key, OfLease};

        let standing = self.bookings.of(Key::Lease(lease)).lock();
        matches!(
            standing.outs.get(&lease),
            Some(OfLease::Listed { listed, .. }) if listed.was_put_out()
        )
    }
}

#[cfg(feature = "controller")]
#[test]
fn a_kept_pair_offer_leaves_when_both_distinct_sides_end_and_stays_on_duplicate_side() {
    use serde_json::json;

    use super::{OfLease, DECODES, FIRST};
    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        stages::registry::StageRegistry,
        tracking::lease::Side,
    };

    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("a preset");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": -1, "size": 8, "timeout_ms": 1000, "can_preempt": true },
                { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
            ],
        },
    }))
    .expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let admitted = spec.engine().admitted().expect("an admission");
    let room = admitted.load_limits(0, "m").expect("load limits");

    admitted.ended_side(99, Side::Prefill);
    let shard = &admitted.bookings.get().expect("a table").0[99 % SHARDS];
    assert_eq!(
        shard.lock().outs.capacity(),
        0,
        "a miss on an empty shard reserves nothing"
    );

    for (lease, first, second) in [
        (1, Side::Prefill, Side::Decode),
        (2, Side::Decode, Side::Prefill),
    ] {
        admitted.keep_out(
            lease,
            OfLease::Offered {
                room: Arc::clone(&room),
                part: Part::default(),
                pools: FIRST | DECODES,
                band: -100,
                ended: None,
            },
        );
        assert_eq!(outs(admitted), 1, "{first:?}: offer kept");
        admitted.ended_side(lease, Side::Encode);
        assert_eq!(
            outs(admitted),
            1,
            "{first:?}: encode before first keeps offer"
        );
        admitted.ended_side(lease, first);
        assert_eq!(outs(admitted), 1, "{first:?}: first side leaves offer live");
        admitted.ended_side(lease, first);
        assert_eq!(outs(admitted), 1, "{first:?}: duplicate side keeps offer");
        admitted.ended_side(lease, Side::Encode);
        admitted.ended_side(lease, Side::Single);
        assert_eq!(outs(admitted), 1, "{first:?}: non-pair sides keep offer");
        admitted.ended_side(lease, second);
        assert_eq!(
            outs(admitted),
            0,
            "{first:?} then {second:?}: both distinct sides remove offer"
        );
    }
}
