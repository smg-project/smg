use std::time::{Duration, Instant};

use super::{Key, Remembered, Tables, AGED_AN_END};
use crate::{
    engine::view::WorkerId,
    store::{
        leases::{LeaseRecord, LeaseState, PickRecord, Sides},
        GatewayId,
    },
    tracking::lease::{Lease, LeaseId, REMEMBERED, REMEMBERED_FOR},
};

impl Remembered {
    pub(in crate::store::memory) fn held(&self) -> (usize, usize) {
        let held = |tables: &Tables| (tables.leases.len(), tables.order.len());
        self.0.as_deref().map_or((0, 0), held)
    }

    fn room(&self) -> (usize, usize) {
        let room = |tables: &Tables| (tables.leases.capacity(), tables.order.capacity());
        self.0.as_deref().map_or((0, 0), room)
    }
}

fn key(gateway: u64, id: u64) -> Key {
    (GatewayId(gateway), LeaseId(id))
}

fn single(key: Key, now: Instant) -> Sides {
    let record = LeaseRecord {
        lease: Lease {
            id: key.1,
            ..Lease::default()
        },
        gateway: key.0,
        request: key.1 .0,
        target: WorkerId(7),
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now,
        state: LeaseState::ISSUED,
    };
    Sides {
        record,
        decode: None,
    }
}

fn keep(table: &mut Remembered, id: u64, ended: Instant) -> bool {
    let key = key(1, id);
    table.keep(
        key,
        single(key, ended),
        false,
        (false, 0, 0, false),
        ended,
        (None, 0),
    )
}

fn remembers(table: &mut Remembered, id: u64, now: Instant) -> bool {
    table.get(&key(1, id), now).is_some()
}

#[test]
fn a_file_remembers_the_last_4096_ends_and_the_oldest_leaves_first() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    assert_eq!(REMEMBERED, 4_096);
    let ends = REMEMBERED as u64 + 1;
    for id in 1..=ends {
        keep(&mut table, id, t0);
    }
    assert_eq!(table.held(), (REMEMBERED, REMEMBERED));
    assert!(!remembers(&mut table, 1, t0), "the first end left");
    assert!(remembers(&mut table, 2, t0), "the second stands");
    assert!(remembers(&mut table, ends, t0), "and so does the last");
}

#[test]
fn a_lease_is_found_one_second_inside_its_age_and_is_gone_at_it() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    assert_eq!(REMEMBERED_FOR, Duration::from_secs(120));
    keep(&mut table, 1, t0);
    keep(&mut table, 2, t0);
    let inside = t0 + REMEMBERED_FOR - Duration::from_secs(1);
    assert!(remembers(&mut table, 1, inside));
    assert!(!remembers(&mut table, 2, t0 + REMEMBERED_FOR), "at its age");
    // An expiry read leaves an empty place in the queue.
    assert!(!remembers(&mut table, 2, t0), "the read let it go");
    assert_eq!(table.held(), (1, 2));
}

#[test]
fn the_sweep_lets_every_aged_place_go_and_an_end_two_at_most() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    assert_eq!(AGED_AN_END, 2);
    for id in 1..=5 {
        keep(&mut table, id, t0);
    }
    assert_eq!(table.first_leaves(), Some(t0 + REMEMBERED_FOR));
    // Three expired places remain alongside the new one. None of the three can serve a dispatch.
    let late = t0 + REMEMBERED_FOR;
    assert!(!keep(&mut table, 6, late), "the first place is an aged one");
    assert_eq!(table.held(), (4, 4));
    assert!(
        !remembers(&mut table, 3, late),
        "an aged lease answers none"
    );
    table.forget_aged(late);
    assert_eq!(table.held(), (1, 1));
    assert!(remembers(&mut table, 6, late));
    assert_eq!(table.first_leaves(), Some(late + REMEMBERED_FOR));
}

#[test]
fn a_file_that_remembers_nothing_holds_no_table() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    assert_eq!(size_of::<Remembered>(), size_of::<usize>());
    assert_eq!(table.room(), (0, 0), "none before its first end");
    assert!(keep(&mut table, 1, t0), "the first place asks the sweep");
    assert!(!keep(&mut table, 2, t0), "a place behind it asks nothing");
    assert_ne!(table.room(), (0, 0));
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!((table.held(), table.room()), ((0, 0), (0, 0)));
    assert_eq!(table.first_leaves(), None);
}

#[test]
fn a_lease_leaves_by_a_take_a_word_its_gateway_or_its_files_emptying() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    for id in 1..=4 {
        keep(&mut table, id, t0);
    }
    let other = key(2, 9);
    table.keep(
        other,
        single(other, t0),
        true,
        (true, 7, 16, true),
        t0,
        (None, 0),
    );
    let taken = table.take(&key(1, 1)).expect("remembered");
    assert_eq!((taken.sides, taken.keyed), (single(key(1, 1), t0), false));
    assert_eq!(
        (
            taken.canary,
            taken.prefill_row,
            taken.held_tokens,
            taken.named
        ),
        (false, 0, 0, false)
    );
    assert!(!remembers(&mut table, 1, t0), "taken once");
    table.forget(&key(1, 2));
    assert!(!remembers(&mut table, 2, t0));
    table.forget_gateways(&[GatewayId(1)]);
    assert!(!remembers(&mut table, 3, t0) && !remembers(&mut table, 4, t0));
    let kept = table.take(&other).expect("another gateway's stands");
    assert_eq!(
        (
            kept.keyed,
            kept.canary,
            kept.prefill_row,
            kept.held_tokens,
            kept.named
        ),
        (true, true, 7, 16, true)
    );
    assert_eq!(table.held(), (0, 5));
    keep(&mut table, 5, t0);
    table.clear();
    assert_eq!((table.held(), table.room()), ((0, 0), (0, 0)));
}

#[test]
fn a_lease_kept_again_under_its_key_outlives_the_place_of_its_first_end() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    keep(&mut table, 1, t0);
    table.take(&key(1, 1)).expect("remembered");
    let again = t0 + Duration::from_secs(60);
    keep(&mut table, 1, again);
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!(table.held(), (1, 1));
    assert!(remembers(&mut table, 1, t0 + REMEMBERED_FOR));
    table.forget_aged(again + REMEMBERED_FOR);
    assert_eq!(table.held(), (0, 0));
}

#[cfg(feature = "controller")]
#[test]
fn a_held_lease_is_let_go_by_no_later_end_and_leaves_no_table_behind() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    let later = t0 + Duration::from_secs(1);
    keep(&mut table, 1, t0);
    let held = key(1, 1);
    table.hold(
        held,
        single(held, later),
        true,
        (true, 7, 32, true),
        later,
        None,
    );
    for id in 2..=1 + u64::try_from(REMEMBERED).expect("a count") {
        keep(&mut table, id, later);
    }
    assert_eq!(table.held(), (REMEMBERED + 1, REMEMBERED));
    assert!(remembers(&mut table, 1, later) && remembers(&mut table, 2, later));
    let kept = table.take(&held).expect("the held lease");
    assert_eq!(
        (
            kept.keyed,
            kept.canary,
            kept.prefill_row,
            kept.held_tokens,
            kept.named
        ),
        (true, true, 7, 32, true)
    );
    assert_eq!(table.held(), (REMEMBERED, REMEMBERED));

    let mut alone = Remembered::default();
    alone.hold(
        held,
        single(held, t0),
        false,
        (false, 0, 0, false),
        t0,
        None,
    );
    assert_eq!(alone.held(), (1, 0));
    // A held lease can expire on lookup even though the sweep skips it.
    alone.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!(alone.held(), (1, 0));
    assert!(alone.take(&held).is_some());
    assert_eq!((alone.held(), alone.room()), ((0, 0), (0, 0)));

    let mut pair_table = Remembered::default();
    let pk = key(1, 42);
    let mut pair = single(pk, t0);
    use crate::store::{
        leases::{DecodeMark, DecodeSide},
        memory::UNSAID,
    };
    pair.record.decode = Some(DecodeMark);
    pair.decode = Some(DecodeSide {
        target: WorkerId(9),
        picked: PickRecord::default(),
        session: Default::default(),
        session_verdict: Default::default(),
        state: LeaseState::ISSUED,
        tokens: 0,
        target_index: 0,
        untold: false,
    });
    pair_table.keep(pk, pair, false, UNSAID, t0, (None, 77));
    pair_table.hold(pk, pair, false, UNSAID, later, None);
    assert_eq!(
        pair_table.take_seq(&pk),
        Some((pk, 77)),
        "hold must preserve saved submit seq for an expired pair"
    );
    assert!(pair_table.take(&pk).is_some());
}

#[cfg(feature = "controller")]
#[test]
fn sparse_offers_allocate_nothing_unused_and_evict_with_their_leases() {
    use crate::{
        engine::framework::admission::booked::tests::kept_offer_stub, store::memory::UNSAID,
    };

    let (mut table, t0) = (Remembered::default(), Instant::now());
    for id in 1..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
    }
    let offers_cap = |table: &Remembered| table.0.as_deref().map_or(0, |t| t.offers.capacity());
    let offers_len = |table: &Remembered| table.0.as_deref().map_or(0, |t| t.offers.len());
    assert_eq!(offers_cap(&table), 0, "unused offers map allocates nothing");

    table.keep_offer(key(9, 9), kept_offer_stub());
    assert_eq!(offers_len(&table), 0, "missing lease stores no offer");

    table.keep_offer(key(1, 1), kept_offer_stub());
    assert_eq!(offers_len(&table), 1);
    keep(&mut table, REMEMBERED as u64 + 1, t0);
    assert_eq!(offers_len(&table), 0, "capacity eviction drops offer");

    table.keep_offer(key(1, 2), kept_offer_stub());
    assert!(!remembers(&mut table, 2, t0 + REMEMBERED_FOR));
    assert_eq!(offers_len(&table), 0, "aged lookup drops offer");

    table.keep_offer(key(1, 3), kept_offer_stub());
    table.forget(&key(1, 3));
    assert_eq!(offers_len(&table), 0, "forget drops offer");

    table.keep_offer(key(1, 4), kept_offer_stub());
    assert!(table.take(&key(1, 4)).is_some());
    assert_eq!(offers_len(&table), 0, "take drops offer");

    table.keep_offer(key(1, 5), kept_offer_stub());
    keep(&mut table, 5, t0 + Duration::from_secs(1));
    assert_eq!(
        offers_len(&table),
        0,
        "re-keeping same key clears stale offer"
    );

    table.keep_offer(key(1, 6), kept_offer_stub());
    let held = key(1, 6);
    let later = t0 + Duration::from_secs(1);
    table.hold(held, single(held, later), false, UNSAID, later, None);
    assert_eq!(offers_len(&table), 1, "hold preserves existing offer");
    assert!(table.take_offer(&held).is_some());
    assert_eq!(offers_len(&table), 0);

    let other = key(2, 1);
    table.keep(other, single(other, later), false, UNSAID, later, (None, 0));
    table.keep_offer(key(1, 7), kept_offer_stub());
    table.keep_offer(other, kept_offer_stub());
    table.forget_gateways(&[GatewayId(1)]);
    assert_eq!(offers_len(&table), 1, "only removed gateway's offers leave");
    assert!(table.take_offer(&other).is_some());
}
