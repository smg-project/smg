//! Booking and token charge counts for the hold and rate limit tests.

use std::sync::atomic::Ordering::SeqCst;

use rustc_hash::FxHashMap;

use super::{Admitted, Part, Standing, SHARDS};

/// Bookings that still hold a pool must end by the request's last word.
pub(crate) fn booked(admitted: &Admitted) -> usize {
    let mut parts = 0;
    for kept in &admitted.bookings.0 {
        let kept = kept.lock();
        let booked = kept.booked.values();
        parts += booked.filter(|booking| booking.pools != 0).count();
    }
    parts
}

/// Limits follow [`Admitted::uses`] order, with counted workers sorted by address within each.
/// Load includes the last restatement plus unsent picks and sends since, weighted by the rule.
/// Turns count admitted requests without a worker across all pools. Each ends at the placing call.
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
    let shards = admitted.bookings.0.iter();
    shards.map(|kept| kept.lock().booked.len()).sum()
}

/// Capacity in entries must stay zero until the first booking, even on a missed lookup.
pub(crate) fn room(admitted: &Admitted) -> usize {
    let shards = admitted.bookings.0.iter();
    shards.map(|kept| kept.lock().booked.capacity()).sum()
}

/// Pending charge records include chosen and issued decodes.
/// None may outlive the request's last word.
pub(crate) fn charged(admitted: &Admitted) -> usize {
    let shards = admitted.bookings.0.iter();
    let words = shards.map(|kept| {
        let kept = kept.lock();
        kept.charged.len() + kept.chosen.len() + kept.asked.len()
    });
    words.sum()
}

/// Prefill's last word drops the charge record without adjustment if decode is still chosen.
pub(crate) fn chosen(admitted: &Admitted) -> usize {
    let shards = admitted.bookings.0.iter();
    shards.map(|kept| kept.lock().chosen.len()).sum()
}

/// For a host's case: the step inside a worker's next judgment by the test of the bound.
pub(crate) fn at_the_crossing(step: impl FnMut() + 'static) {
    super::super::tests::at_the_crossing(step);
}

/// For a host's case: the step inside the next recheck that changes a mark.
pub(crate) fn at_the_rejudge(step: impl FnOnce() + 'static) {
    super::super::tests::at_the_rejudge(step);
}

/// A request of no tokens comes off each member of `pool` that holds one, as at its release but
/// under no booking's lock: a host's case runs it inside another request's pick, which holds its
/// own.
pub(crate) fn released(admitted: &Admitted, pool: usize) {
    for members in admitted.senders.load().values() {
        let of_pool = members.iter().filter(|member| member.pool == pool);
        for member in of_pool.filter(|member| member.load.on.read().0 > 0) {
            member.unpicked(Part::default(), 0, true);
        }
    }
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
