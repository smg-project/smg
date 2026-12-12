//! The parts an engine keeps booked, as the cases of a hold read them, and
//! what the limits charged the requests that are out, as the cases of a
//! limit of tokens read it.

use std::sync::atomic::Ordering::SeqCst;

use rustc_hash::FxHashMap;

use super::{Admitted, Standing, SHARDS};

/// How many parts stand booked under the engine: the records that book a
/// pool. A case of the hold reads it to hold that no booking outlives its
/// request's last word.
pub(crate) fn booked(admitted: &Admitted) -> usize {
    let mut parts = 0;
    for kept in &admitted.bookings.0 {
        let kept = kept.lock();
        let booked = kept.booked.values();
        parts += booked.filter(|booking| booking.pools != 0).count();
    }
    parts
}

/// What each worker holds under each load limit that the engine tells, in
/// the order of that telling ([`Admitted::uses`]): the load of each worker
/// that the load limit counts, in the order of the workers' addresses. A
/// worker's load is what its last restate stated and what the host put on
/// it since: its picks that are not sent yet, and its sends. Beside them
/// stand the turns that are out: the requests that passed and hold no
/// worker yet, over every pool. A case of the hold reads the two to hold
/// which worker a request's part stands on, and that a turn ends at its
/// request's placing call.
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
                        let load = used + rule.added(member.since.load.on.read());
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

/// How many records the engine keeps of its bookings, those that book no
/// pool too: a pair that a decode call asked keeps its record off the
/// load limits until its next word. A case of the hold reads it to hold that no
/// record outlives its pair.
pub(crate) fn records(admitted: &Admitted) -> usize {
    let shards = admitted.bookings.0.iter();
    shards.map(|kept| kept.lock().booked.len()).sum()
}

/// The room the engine's maps of bookings hold, in entries: none until
/// a first booking is kept. A case of the hold reads it to hold that a
/// word which ends no booking allocates nothing.
pub(crate) fn room(admitted: &Admitted) -> usize {
    let shards = admitted.bookings.0.iter();
    shards.map(|kept| kept.lock().booked.capacity()).sum()
}

/// How many requests the engine keeps the word of a charge for: each
/// waits for the end that trues it up, a pair whose decode stands chosen
/// or was issued by a decode call among them. A case of a limit of tokens
/// reads it to hold that no word outlives its request's last word.
pub(crate) fn charged(admitted: &Admitted) -> usize {
    let shards = admitted.bookings.0.iter();
    let words = shards.map(|kept| {
        let kept = kept.lock();
        kept.charged.len() + kept.chosen.len() + kept.asked.len()
    });
    words.sum()
}

/// How many of those words are a pair's whose decode stands chosen: the
/// prefill's last word takes such a word.
pub(crate) fn chosen(admitted: &Admitted) -> usize {
    let shards = admitted.bookings.0.iter();
    shards.map(|kept| kept.lock().chosen.len()).sum()
}

/// What the words of the charges cost an engine that keeps none: three
/// maps beside the bookings' one under each of the engine's locks, 32
/// bytes an empty map. So 1,536 bytes an engine, once.
///
/// A controller's build keeps one map more under each lock, of the leases
/// whose requests an arrival may put out ([`Admitted::keep_out`]): 512
/// bytes more an engine, once.
#[test]
fn an_engine_that_keeps_no_charge_holds_1536_bytes_for_the_words() {
    let map = size_of::<FxHashMap<u64, u64>>();
    assert_eq!(map, 32);
    let kept_out = usize::from(cfg!(feature = "controller"));
    assert_eq!(size_of::<Standing>(), (4 + kept_out) * map);
    assert_eq!(3 * map * SHARDS, 1_536);
    assert_eq!(kept_out * map * SHARDS, 512 * kept_out);
}
