//! Booking and token charge counts for the hold and rate limit tests.

use std::{
    cell::{Cell, RefCell},
    sync::{atomic::Ordering::SeqCst, Arc},
};

use rustc_hash::FxHashMap;

use super::{Admitted, Bookings, Part, Reopened, Standing, WorkerId, SHARDS};

thread_local! {
    static LOOKUPS: Cell<u32> = const { Cell::new(0) };
    static PARTIAL_READ: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static VERIFIED_READ: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(crate) use super::super::tests::at_the_set_step_once;

pub(crate) fn at_the_partial_read(step: impl FnOnce() + 'static) {
    PARTIAL_READ.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

pub(super) fn run_the_partial_read_step() {
    if let Some(step) = PARTIAL_READ.with(|slot| slot.borrow_mut().take()) {
        step();
    }
}

pub(crate) fn at_the_verified_read(step: impl FnOnce() + 'static) {
    VERIFIED_READ.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

pub(super) fn run_the_verified_read_step() {
    if let Some(step) = VERIFIED_READ.with(|slot| slot.borrow_mut().take()) {
        step();
    }
}

pub(crate) fn reopened_for_test(id: WorkerId, rank: u16) -> Reopened {
    Reopened {
        id,
        rank,
        has_first: true,
        woke: true,
    }
}

pub(crate) fn pulse_unobservable_free(room: &super::LoadLimits) {
    let over = super::super::over_bit(0, 0);
    room.moved(0, true, over, 0);
    room.moved(0, true, 0, over);
}

pub(super) fn looked_up() {
    LOOKUPS.with(|count| count.set(count.get() + 1));
}

pub(crate) fn lookups() -> u32 {
    LOOKUPS.with(Cell::get)
}

/// Bookings that still hold a pool must end by the request's last word.
pub(crate) fn booked(admitted: &Admitted) -> usize {
    let Some(bookings) = admitted.bookings.get() else {
        return 0;
    };
    let mut parts = 0;
    for kept in &bookings.0 {
        let kept = kept.lock();
        let booked = kept.booked.values();
        parts += booked.filter(|booking| booking.pools != 0).count();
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
                    if let (true, Some(Some((used, _, _, _)))) = (stands, member.parts.get(at)) {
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
    admitted.bookings.get().map_or(0, |bookings| {
        bookings.0.iter().map(|kept| kept.lock().booked.len()).sum()
    })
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
            let _ = member.unpicked(Part::default(), 0, true, true);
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
