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
        let held = |tables: &Tables| (tables.leases.len(), tables.places());
        self.0.as_deref().map_or((0, 0), held)
    }

    fn ordered(&self) -> usize {
        self.0.as_deref().map_or(0, |tables| tables.ordered)
    }

    fn room(&self) -> (usize, usize) {
        let room = |tables: &Tables| (tables.leases.capacity(), tables.order.capacity());
        self.0.as_deref().map_or((0, 0), room)
    }

    fn repeat_heap_bytes(&self) -> usize {
        self.0.as_deref().map_or(0, |t| {
            t.repeats
                .values()
                .map(|rq| match rq {
                    super::RepeatQueue::One(..) => 0,
                    super::RepeatQueue::Many(q, _) => {
                        q.capacity() * size_of::<(Instant, LeaseId)>()
                    }
                })
                .sum()
        })
    }

    fn repeat_total_bytes(&self) -> usize {
        self.0.as_deref().map_or(0, |t| {
            let map_bytes =
                t.repeats.capacity() * (size_of::<(GatewayId, super::RepeatQueue)>() + 1);
            map_bytes + self.repeat_heap_bytes()
        })
    }

    fn estimated_total_bytes(&self) -> usize {
        self.0.as_deref().map_or(0, |t| {
            let leases_map = t.leases.capacity() * (size_of::<(Key, Box<super::Kept>)>() + 1);
            let kept_heap = t.leases.len() * size_of::<super::Kept>();
            let order_heap = t.order.capacity() * size_of::<(Instant, Key)>();
            size_of::<Tables>() + leases_map + kept_heap + order_heap + self.repeat_total_bytes()
        })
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
    table.keep(key, single(key, ended), false, (false, 0, 0, false), ended)
}

fn keep_again(table: &mut Remembered, key: Key, ended: Instant) -> bool {
    let ends = (false, true);
    table.keep_as(key, single(key, ended), ends, (false, 0, 0, false), ended)
}

fn remembers(table: &mut Remembered, id: u64, now: Instant) -> bool {
    remembers_of(table, 1, id, now)
}

fn remembers_of(table: &mut Remembered, gateway: u64, id: u64, now: Instant) -> bool {
    table.get(&key(gateway, id), now).is_some()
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

    // A repeat's place leaves ahead of every one a deadline made, and takes none of theirs.
    assert!(!keep_again(&mut table, key(2, 1), t0));
    assert!(!remembers_of(&mut table, 2, 1, t0) && remembers(&mut table, 2, t0));
    let mut table = Remembered::default();
    for id in 1..ends - 1 {
        keep(&mut table, id, t0);
    }
    assert!(!keep_again(&mut table, key(2, 1), t0));
    assert!(!keep_again(&mut table, key(2, 2), t0));
    assert!(!remembers_of(&mut table, 2, 1, t0) && remembers_of(&mut table, 2, 2, t0));
    keep(&mut table, ends, t0);
    assert!(!remembers_of(&mut table, 2, 2, t0) && remembers(&mut table, 1, t0));
    assert_eq!(table.held(), (REMEMBERED, REMEMBERED));

    // Of the gateways that repeat, the one with the most live places gives up its oldest.
    let mut table = Remembered::default();
    let of = |table: &mut Remembered, gateway: u64| {
        let stands = |id: &u64| remembers_of(table, gateway, *id, t0);
        (1..=2 * ends).filter(stands).collect::<Vec<_>>()
    };
    for (gateway, repeats) in [(1, 2), (2, ends - 1)] {
        for id in 1..=repeats {
            keep_again(&mut table, key(gateway, id), t0);
        }
    }
    assert_eq!(of(&mut table, 1), [1, 2]);
    assert_eq!(of(&mut table, 2), (3..ends).collect::<Vec<_>>());
    for id in 1..=2 * ends {
        keep_again(&mut table, key(3, id), t0);
    }
    assert_eq!(of(&mut table, 1), [1, 2]);
    let [second, third] = [2, 3].map(|gateway| of(&mut table, gateway).len());
    assert_eq!(second + third, REMEMBERED - 2);
    assert_eq!(
        [second, third],
        [(REMEMBERED - 2) / 2; 2],
        "equal-count tie favors incoming gateway deterministically"
    );
    table.forget_gateways(&[GatewayId(3)]);
    let left = second + 2;
    assert_eq!(table.held(), (left, left), "one that goes takes its places");
    table.forget_gateways(&[GatewayId(1), GatewayId(2)]);
    assert_eq!((table.held(), table.room()), ((0, 0), (0, 0)));

    // A gone gateway's count leaves too, so it cannot block eviction at the bound.
    let mut table = Remembered::default();
    keep(&mut table, 1, t0);
    for id in 1..REMEMBERED as u64 {
        keep_again(&mut table, key(3, id), t0);
    }
    table.forget_gateways(&[GatewayId(3)]);
    assert_eq!(table.held(), (1, 1));
    for (gateway, count) in [(2, REMEMBERED / 2 - 1), (4, REMEMBERED / 2 + 1)] {
        for id in 1..=count as u64 {
            keep_again(&mut table, key(gateway, id), t0);
        }
    }
    assert!(remembers(&mut table, 1, t0), "deadline stands");
    assert!(remembers_of(&mut table, 2, 1, t0) && !remembers_of(&mut table, 4, 1, t0));
    assert!(remembers_of(&mut table, 4, REMEMBERED as u64 / 2 + 1, t0));

    // Gone deadline places leave too, so a full table of a gone gateway blocks no live repeat.
    let mut table = Remembered::default();
    for id in 1..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
    }
    table.forget_gateways(&[GatewayId(1)]);
    assert_eq!((table.held(), table.room()), ((0, 0), (0, 0)));
    assert!(keep_again(&mut table, key(2, 1), t0));
    assert!(remembers_of(&mut table, 2, 1, t0));

    // Dead deadline slots do not block repeats or force eviction of live leases at the bound.
    let mut table = Remembered::default();
    for id in 1..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
        table.forget(&key(1, id));
    }
    assert!(!keep_again(&mut table, key(2, 1), t0));
    assert!(remembers_of(&mut table, 2, 1, t0), "reclaimed dead order");

    let mut table = Remembered::default();
    keep(&mut table, 1, t0);
    for id in 2..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
        assert!(table.take(&key(1, id)).is_some());
    }
    keep_again(&mut table, key(2, 1), t0);
    assert!(remembers(&mut table, 1, t0) && remembers_of(&mut table, 2, 1, t0));

    // Dead deadline slots also yield ahead of a live repeat.
    let mut table = Remembered::default();
    for id in 1..REMEMBERED as u64 {
        keep(&mut table, id, t0);
        table.forget(&key(1, id));
    }
    keep_again(&mut table, key(2, 1), t0);
    keep_again(&mut table, key(3, 1), t0);
    assert!(remembers_of(&mut table, 2, 1, t0) && remembers_of(&mut table, 3, 1, t0));

    // Partial gateway drop keeps live deadline counts accurate (repeats do not count as order).
    let mut table = Remembered::default();
    keep(&mut table, 1, t0);
    table.forget(&key(1, 1));
    keep_again(&mut table, key(1, 2), t0);
    let gone = key(2, 1);
    table.keep(gone, single(gone, t0), false, (false, 0, 0, false), t0);
    table.forget_gateways(&[GatewayId(2)]);
    for id in 3..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
    }
    keep_again(&mut table, key(3, 1), t0);
    assert!(
        remembers_of(&mut table, 1, 2, t0) && remembers_of(&mut table, 3, 1, t0),
        "dead order slot reclaimed ahead of live repeat after partial forget_gateways"
    );

    // Dead repeat slots do not count against a gateway's live repeats at the bound.
    let mut table = Remembered::default();
    keep_again(&mut table, key(1, 1), t0);
    for id in 2..=2_501_u64 {
        keep_again(&mut table, key(1, id), t0);
        assert!(table.take(&key(1, id)).is_some());
    }
    let second_live = REMEMBERED as u64 - 2_501;
    for id in 1..=second_live + 1 {
        keep_again(&mut table, key(2, id), t0);
    }
    assert!(
        remembers_of(&mut table, 1, 1, t0) && remembers_of(&mut table, 2, 1, t0),
        "dead slot reclaimed before evicting either gateway's live repeat"
    );
    for id in second_live + 2..=REMEMBERED as u64 {
        keep_again(&mut table, key(2, id), t0);
    }
    assert!(remembers_of(&mut table, 1, 1, t0));
    assert!(!remembers_of(&mut table, 2, 1, t0));

    // Dead slots of another gateway leave ahead of a live repeat (even with 0 live of its own).
    let mut table = Remembered::default();
    keep_again(&mut table, key(1, 1), t0);
    for id in 1..=REMEMBERED as u64 {
        keep_again(&mut table, key(2, id), t0);
        table.forget(&key(2, id));
    }
    assert!(remembers_of(&mut table, 1, 1, t0), "dead slots yield first");

    // Duplicate same-instant repeat slots coalesce so gateway 2's second lease survives.
    let mut table = Remembered::default();
    keep_again(&mut table, key(1, 1), t0);
    assert!(!keep_again(&mut table, key(1, 1), t0));
    assert_eq!(table.held(), (1, 1));
    for id in 1..=REMEMBERED as u64 {
        keep_again(&mut table, key(2, id), t0);
    }
    assert_eq!(table.held(), (REMEMBERED, REMEMBERED));
    assert!(remembers_of(&mut table, 1, 1, t0));
    assert!(!remembers_of(&mut table, 2, 1, t0));
    assert!(remembers_of(&mut table, 2, 2, t0));

    // Duplicate same-instant deadline slots coalesce and preserve all 4,096 live leases.
    let mut table = Remembered::default();
    assert!(keep(&mut table, 1, t0));
    assert!(!keep(&mut table, 1, t0));
    assert_eq!((table.held(), table.ordered()), ((1, 1), 1));
    for id in 2..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
    }
    assert_eq!(
        (table.held(), table.ordered()),
        ((REMEMBERED, REMEMBERED), REMEMBERED)
    );
    assert!(remembers(&mut table, 1, t0) && remembers(&mut table, 2, t0));

    // Re-keeping after forget, take, or kind-flip at one instant leaves duplicate live slots that
    // must be deduplicated at the bound rather than growing past REMEMBERED.
    let mut table = Remembered::default();
    keep(&mut table, 1, t0);
    table.forget(&key(1, 1));
    keep(&mut table, 1, t0);
    keep(&mut table, 2, t0);
    assert!(table.take(&key(1, 2)).is_some());
    keep(&mut table, 2, t0);
    keep(&mut table, 3, t0);
    keep_again(&mut table, key(1, 3), t0);
    keep(&mut table, 3, t0);
    for id in 4..=REMEMBERED as u64 + 10 {
        keep(&mut table, id, t0);
        assert!(
            table.held().1 <= REMEMBERED,
            "order places never exceed bound after same-instant re-keep"
        );
    }
    assert_eq!(
        (table.held(), table.ordered()),
        ((REMEMBERED, REMEMBERED), REMEMBERED)
    );
    if let Some(tables) = table.0.as_mut() {
        assert!(
            !super::reclaim_dead(&mut tables.order, |p| super::live_in(
                &tables.leases,
                p,
                super::Kind::Order
            )),
            "reclaim_dead returns false when every entry is distinct and live"
        );
    }
    assert!(remembers(&mut table, REMEMBERED as u64 + 10, t0));

    // Same-instant forget/take/re-keep on repeats also deduplicates at the bound.
    let mut table = Remembered::default();
    keep_again(&mut table, key(1, 1), t0);
    table.forget(&key(1, 1));
    keep_again(&mut table, key(1, 1), t0);
    keep_again(&mut table, key(1, 2), t0);
    assert!(table.take(&key(1, 2)).is_some());
    keep_again(&mut table, key(1, 2), t0);
    for id in 1..=REMEMBERED as u64 + 10 {
        keep_again(&mut table, key(2, id), t0);
        assert!(
            table.held().1 <= REMEMBERED,
            "repeat places never exceed bound after same-instant re-keep"
        );
    }
    assert_eq!(table.held(), (REMEMBERED, REMEMBERED));
    assert!(remembers_of(&mut table, 1, 1, t0) && remembers_of(&mut table, 1, 2, t0));
    assert!(remembers_of(&mut table, 2, REMEMBERED as u64 + 10, t0));

    // Out-of-order overwrite then revert at t0 never lets order exceed REMEMBERED.
    let mut table = Remembered::default();
    let t1 = t0 + Duration::from_secs(1);
    keep(&mut table, 1, t0);
    keep(&mut table, 1, t1);
    keep(&mut table, 1, t0);
    for id in 2..=REMEMBERED as u64 + 4 {
        keep(&mut table, id, t0);
        assert!(table.held().1 <= REMEMBERED);
    }
    assert_eq!(
        (table.held(), table.ordered()),
        ((REMEMBERED, REMEMBERED), REMEMBERED)
    );

    // Interior dead deadline slots compact in one pass without dropping live ends.
    let mut table = Remembered::default();
    for id in 1..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
    }
    for id in 2..=2_049_u64 {
        table.forget(&key(1, id));
    }
    assert_eq!(table.ordered(), REMEMBERED - 2_048);
    keep_again(&mut table, key(2, 1), t0);
    assert_eq!(
        table.held(),
        (REMEMBERED - 2_047, REMEMBERED - 2_047),
        "one pass compacts all interior dead order slots"
    );
    assert!(remembers(&mut table, 1, t0) && remembers(&mut table, REMEMBERED as u64, t0));
    assert!(remembers_of(&mut table, 2, 1, t0));

    // Front dead deadline slot yields in O(1) without touching a live back or interior dead slot.
    let mut table = Remembered::default();
    for id in 1..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
    }
    table.forget(&key(1, 1));
    table.forget(&key(1, 3));
    keep_again(&mut table, key(2, 1), t0);
    assert_eq!(table.held(), (REMEMBERED - 1, REMEMBERED));
    assert!(remembers(&mut table, 2, t0) && remembers(&mut table, REMEMBERED as u64, t0));

    // Interior dead repeat slots compact in one pass without dropping live ends.
    let mut table = Remembered::default();
    for id in 1..=REMEMBERED as u64 {
        keep_again(&mut table, key(1, id), t0);
    }
    for id in 2..=2_049_u64 {
        table.forget(&key(1, id));
    }
    keep_again(&mut table, key(2, 1), t0);
    assert_eq!(
        table.held(),
        (REMEMBERED - 2_047, REMEMBERED - 2_047),
        "one pass compacts all interior dead repeat slots"
    );
    assert!(
        remembers_of(&mut table, 1, 1, t0)
            && remembers_of(&mut table, 1, REMEMBERED as u64, t0)
            && remembers_of(&mut table, 2, 1, t0)
    );

    // Front dead repeat slot yields in O(1) without touching a live back or interior dead slot.
    let mut table = Remembered::default();
    for id in 1..=REMEMBERED as u64 {
        keep_again(&mut table, key(1, id), t0);
    }
    table.forget(&key(1, 1));
    table.forget(&key(1, 3));
    keep_again(&mut table, key(2, 1), t0);
    assert_eq!(table.held(), (REMEMBERED - 1, REMEMBERED));
    assert!(
        remembers_of(&mut table, 1, 2, t0) && remembers_of(&mut table, 1, REMEMBERED as u64, t0)
    );

    // Taking one of a busy gateway's repeats keeps its remaining live count intact.
    let mut table = Remembered::default();
    for id in 1..=3 {
        keep_again(&mut table, key(1, id), t0);
    }
    for id in 1..=REMEMBERED as u64 - 2 {
        keep_again(&mut table, key(2, id), t0);
    }
    assert!(table.take(&key(2, REMEMBERED as u64 - 2)).is_some());
    keep_again(&mut table, key(2, REMEMBERED as u64), t0);
    keep_again(&mut table, key(2, REMEMBERED as u64 + 1), t0);
    assert!(remembers_of(&mut table, 1, 1, t0) && !remembers_of(&mut table, 2, 1, t0));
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

    let (mut table, later) = (Remembered::default(), t0 + Duration::from_secs(1));
    assert!(keep_again(&mut table, key(1, 1), t0), "a repeat's asks too");
    assert!(!keep(&mut table, 2, later));
    assert_eq!(table.first_leaves(), Some(late));
    table.forget_aged(late);
    assert_eq!(table.held(), (1, 1));
    assert_eq!(table.first_leaves(), Some(later + REMEMBERED_FOR));
    for id in 3..=5 {
        keep_again(&mut table, key(1, id), later);
    }
    keep_again(&mut table, key(1, 6), later + REMEMBERED_FOR);
    assert_eq!(
        table.held(),
        (2, 2),
        "two aged repeats and the aged end left"
    );
    table.forget_aged(later + 2 * REMEMBERED_FOR);
    assert_eq!((table.held(), table.room()), ((0, 0), (0, 0)));

    // An older timestamp behind 4,095 newer entries inserts in order, updates the sweep hint, and
    // ages out at +120 s so a repeat can take its place.
    let mut table = Remembered::default();
    let newer = t0 + Duration::from_secs(1);
    for id in 1..REMEMBERED as u64 {
        keep(&mut table, id, newer);
    }
    assert_eq!(table.first_leaves(), Some(newer + REMEMBERED_FOR));
    assert!(
        keep(&mut table, REMEMBERED as u64, t0),
        "earlier front asks for an earlier sweep"
    );
    assert_eq!(table.first_leaves(), Some(t0 + REMEMBERED_FOR));
    let due = t0 + REMEMBERED_FOR;
    assert!(!keep_again(&mut table, key(2, 1), due));
    assert!(
        remembers_of(&mut table, 2, 1, due),
        "aged older entry yielded so the repeat is kept"
    );
    assert!(!remembers(&mut table, REMEMBERED as u64, due));
    assert!(remembers(&mut table, 1, due));

    // Equal timestamps keep FIFO order and middle timestamps sort between ends.
    let (mut table, t1, t2) = (
        Remembered::default(),
        t0 + Duration::from_secs(1),
        t0 + Duration::from_secs(2),
    );
    assert!(keep(&mut table, 1, t0));
    assert!(!keep(&mut table, 3, t2));
    assert!(!keep(&mut table, 2, t0));
    assert!(!keep(&mut table, 4, t1));
    for id in 5..=REMEMBERED as u64 + 1 {
        keep(&mut table, id, t2);
    }
    assert!(!remembers(&mut table, 1, t2), "older tie left first");
    assert!(remembers(&mut table, 2, t2) && remembers(&mut table, 4, t2));
    keep(&mut table, REMEMBERED as u64 + 2, t2);
    assert!(!remembers(&mut table, 2, t2) && remembers(&mut table, 4, t2));
    keep(&mut table, REMEMBERED as u64 + 3, t2);
    assert!(!remembers(&mut table, 4, t2) && remembers(&mut table, 3, t2));
    check_compact_repeat_queues_and_earliest_repeat(t0);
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
    table.keep(other, single(other, t0), true, (true, 7, 16, true), t0);
    assert_eq!(table.ordered(), 5);
    let taken = table.take(&key(1, 1)).expect("remembered");
    assert_eq!(table.ordered(), 4);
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
    assert_eq!(table.ordered(), 3);
    assert!(!remembers(&mut table, 2, t0));
    keep_again(&mut table, key(2, 10), t0);
    table.forget_gateways(&[GatewayId(1)]);
    assert_eq!(table.ordered(), 1, "only live order entries count");
    assert!(!remembers(&mut table, 3, t0) && !remembers(&mut table, 4, t0));
    assert!(table.take(&key(2, 10)).is_some());
    assert_eq!(table.ordered(), 1);
    let kept = table.take(&other).expect("another gateway's stands");
    assert_eq!(table.ordered(), 0);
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
    assert_eq!(table.held(), (0, 2));
    keep(&mut table, 5, t0);
    assert_eq!(table.ordered(), 1);
    table.clear();
    assert_eq!(
        (table.held(), table.room(), table.ordered()),
        ((0, 0), (0, 0), 0)
    );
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

    // Both ends at one instant: the repeat's place leaves at the bound, the lease stands.
    keep_again(&mut table, key(1, 1), t0);
    for id in 1..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
    }
    assert_eq!(
        (table.held(), table.ordered()),
        ((REMEMBERED, REMEMBERED), REMEMBERED)
    );
    assert!(remembers(&mut table, 1, t0));

    // Overwriting a live lease at a later instant pushes a new place that ages out on time.
    let mut table = Remembered::default();
    keep(&mut table, 1, t0);
    keep(&mut table, 1, again);
    assert_eq!((table.held(), table.ordered()), ((1, 2), 1));
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!((table.held(), table.ordered()), ((1, 1), 1));
    table.forget_aged(again + REMEMBERED_FOR);
    assert_eq!((table.held(), table.ordered()), ((0, 0), 0));
}

#[cfg(feature = "controller")]
#[test]
fn a_held_lease_is_let_go_by_no_later_end_and_leaves_no_table_behind() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    let later = t0 + Duration::from_secs(1);
    keep(&mut table, 1, t0);
    assert_eq!(table.ordered(), 1);
    let held = key(1, 1);
    table.hold(held, single(held, later), true, (true, 7, 32, true), later);
    assert_eq!(table.ordered(), 0, "hold uncounts replaced order lease");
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
    alone.hold(held, single(held, t0), false, (false, 0, 0, false), t0);
    assert_eq!(alone.held(), (1, 0));
    // A held lease can expire on lookup even though the sweep skips it.
    alone.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!(alone.held(), (1, 0));
    assert!(alone.take(&held).is_some());
    assert_eq!((alone.held(), alone.room()), ((0, 0), (0, 0)));
    alone.hold(held, single(held, t0), false, (false, 0, 0, false), t0);
    alone.forget(&held);
    assert_eq!((alone.held(), alone.room()), ((0, 0), (0, 0)));
    alone.hold(held, single(held, t0), false, (false, 0, 0, false), t0);
    alone.forget_gateways(&[GatewayId(1)]);
    assert_eq!((alone.held(), alone.room()), ((0, 0), (0, 0)));

    // Replacing a remembered repeat with hold uncounts its gateway's live repeats.
    let mut table = Remembered::default();
    keep_again(&mut table, key(1, 1), t0);
    for id in 2..=2_501_u64 {
        keep_again(&mut table, key(1, id), t0);
        let k = key(1, id);
        table.hold(k, single(k, t0), false, (false, 0, 0, false), t0);
    }
    for id in 1..=REMEMBERED as u64 {
        keep_again(&mut table, key(2, id), t0);
    }
    assert!(remembers_of(&mut table, 1, 1, t0));
    assert!(!remembers_of(&mut table, 2, 1, t0));

    // A held lease beside 4,095 live deadlines and 1 dead deadline still lets a repeat reclaim the
    // dead deadline slot.
    let mut table = Remembered::default();
    for id in 1..=REMEMBERED as u64 {
        keep(&mut table, id, t0);
    }
    table.forget(&key(1, 2));
    let held_key = key(1, 9_999);
    table.hold(
        held_key,
        single(held_key, t0),
        false,
        (false, 0, 0, false),
        t0,
    );
    keep_again(&mut table, key(2, 1), t0);
    assert!(remembers(&mut table, 1, t0) && remembers_of(&mut table, 2, 1, t0));

    // keep -> hold -> keep at one instant leaves a duplicate live slot that deduplicates at bound.
    let mut table = Remembered::default();
    keep(&mut table, 1, t0);
    table.hold(
        key(1, 1),
        single(key(1, 1), t0),
        false,
        (false, 0, 0, false),
        t0,
    );
    keep(&mut table, 1, t0);
    for id in 2..=REMEMBERED as u64 + 5 {
        keep(&mut table, id, t0);
        assert!(table.held().1 <= REMEMBERED);
    }
    assert_eq!(
        (table.held(), table.ordered()),
        ((REMEMBERED, REMEMBERED), REMEMBERED)
    );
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
    keep(&mut table, 5, t0);
    assert_eq!(
        offers_len(&table),
        0,
        "coalescing same-instant key clears stale offer"
    );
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
    table.hold(held, single(held, later), false, UNSAID, later);
    assert_eq!(offers_len(&table), 1, "hold preserves existing offer");
    assert!(table.take_offer(&held).is_some());
    assert_eq!(offers_len(&table), 0);

    let other = key(2, 1);
    table.keep(other, single(other, later), false, UNSAID, later);
    table.keep_offer(key(1, 7), kept_offer_stub());
    table.keep_offer(other, kept_offer_stub());
    table.forget_gateways(&[GatewayId(1)]);
    assert_eq!(offers_len(&table), 1, "only removed gateway's offers leave");
    assert!(table.take_offer(&other).is_some());

    let rep = key(3, 1);
    keep_again(&mut table, rep, t0);
    table.keep_offer(rep, kept_offer_stub());
    assert_eq!(offers_len(&table), 1);
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!(offers_len(&table), 0, "aged repeat sweep drops offer");
}

fn check_compact_repeat_queues_and_earliest_repeat(t0: Instant) {
    assert_eq!(size_of::<super::RepeatQueue>(), 40);

    // Equal-count tie-break favors incoming gateway regardless of id order, and deadline sweeps
    // break equal-count ties by smallest gateway id.
    for (first, incoming) in [(2_u64, 3_u64), (3, 2), (100, 1)] {
        let mut table = Remembered::default();
        let half = REMEMBERED as u64 / 2;
        for id in 1..=half {
            keep_again(&mut table, key(first, id), t0);
            keep_again(&mut table, key(incoming, id), t0);
        }
        keep_again(&mut table, key(incoming, half + 1), t0);
        assert!(remembers_of(&mut table, first, 1, t0));
        assert!(!remembers_of(&mut table, incoming, 1, t0));
        assert!(remembers_of(&mut table, incoming, half + 1, t0));
    }
    let mut table = Remembered::default();
    let per = REMEMBERED as u64 / 4;
    for gw in [10_u64, 2, 7, 4] {
        for id in 1..=per {
            keep_again(&mut table, key(gw, id), t0);
        }
    }
    keep(&mut table, 1, t0);
    assert!(!remembers_of(&mut table, 2, 1, t0));
    assert!(remembers_of(&mut table, 4, 1, t0));

    // 4,096 gateways x 1 repeat: zero heap deque bytes and < 2 MiB aggregate BEFORE sweep.
    let mut table = Remembered::default();
    for gw in 1..=REMEMBERED as u64 {
        keep_again(&mut table, key(gw, 1), t0);
    }
    assert_eq!(table.repeat_heap_bytes(), 0, "singletons allocate no deque");
    assert!(
        table.repeat_total_bytes() < 400 * 1024,
        "4,096 singleton repeat map stays < 400 KiB (got {})",
        table.repeat_total_bytes()
    );
    assert!(
        table.estimated_total_bytes() < 2 * 1024 * 1024,
        "4,096 singleton gateways stay < 2 MiB before sweep (got {})",
        table.estimated_total_bytes()
    );
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!((table.held(), table.room()), ((0, 0), (0, 0)));

    // 2,048 gateways x 2 repeats stays well under 2 MiB too.
    let mut table = Remembered::default();
    for gw in 1..=(REMEMBERED as u64 / 2) {
        keep_again(&mut table, key(gw, 1), t0);
        keep_again(&mut table, key(gw, 2), t0);
    }
    assert!(
        table.repeat_total_bytes() < 400 * 1024 && table.estimated_total_bytes() < 2 * 1024 * 1024,
        "2,048 x 2 repeats stay < 2 MiB (repeat={}, total={})",
        table.repeat_total_bytes(),
        table.estimated_total_bytes()
    );

    // 32 sparse gateways fill-to-4096 / keep-first-and-last / reclaim stays tightly bounded.
    let mut table = Remembered::default();
    let mut kept = Vec::new();
    for gw in 1..=32_u64 {
        let fill = REMEMBERED as u64 - 2 * (gw - 1);
        for id in 1..=fill {
            keep_again(&mut table, key(gw, id), t0);
        }
        for id in 2..fill {
            table.forget(&key(gw, id));
        }
        kept.push((gw, fill));
    }
    keep_again(&mut table, key(33, 1), t0);
    assert!(
        table.repeat_heap_bytes() < 32 * 1024,
        "32 sparse gateways shrink tightly (heap={})",
        table.repeat_heap_bytes()
    );
    for &(gw, last) in &kept {
        assert!(remembers_of(&mut table, gw, 1, t0));
        assert!(remembers_of(&mut table, gw, last, t0));
    }

    // Aging down to 1 collapses Many back to One (0 heap bytes) and updates live count accurately.
    let mut table = Remembered::default();
    let fresh = t0 + Duration::from_secs(60);
    for id in 1..REMEMBERED as u64 {
        keep_again(&mut table, key(1, id), t0);
    }
    keep_again(&mut table, key(1, REMEMBERED as u64), fresh);
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!(table.held(), (1, 1));
    assert_eq!(table.repeat_heap_bytes(), 0, "collapsed back to One");
    for id in 1..=REMEMBERED as u64 {
        keep_again(&mut table, key(2, id), fresh);
    }
    assert!(remembers_of(&mut table, 1, REMEMBERED as u64, fresh));
    assert!(!remembers_of(&mut table, 2, 1, fresh));

    // Evicting gw 1 down to 1 collapses Many back to One (0 heap bytes).
    let mut table = Remembered::default();
    for id in 1..=REMEMBERED as u64 {
        keep_again(&mut table, key(1, id), t0);
    }
    for gw in 2..=REMEMBERED as u64 {
        keep_again(&mut table, key(gw, 1), t0);
    }
    assert_eq!(
        table.repeat_heap_bytes(),
        0,
        "evicted gw 1 collapsed to One"
    );

    // 3x/2x hysteresis bounds on Many.
    let mut table = Remembered::default();
    for id in 1..=2 {
        keep_again(&mut table, key(1, id), t0);
    }
    for id in 3..=5 {
        keep_again(&mut table, key(1, id), fresh);
    }
    table.forget_aged(t0 + REMEMBERED_FOR);
    let cap = |t: &Remembered| {
        t.0.as_deref()
            .and_then(|tb| tb.repeats.get(&GatewayId(1)))
            .map_or(0, |rq| match rq {
                super::RepeatQueue::One(..) => 1,
                super::RepeatQueue::Many(q, _) => q.capacity(),
            })
    };
    assert_eq!(cap(&table), 8, "cap=8 at len=3 (8 <= 9) does not shrink");

    let mut table = Remembered::default();
    for id in 1..=3 {
        keep_again(&mut table, key(1, id), t0);
    }
    for id in 4..=5 {
        keep_again(&mut table, key(1, id), fresh);
    }
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!(cap(&table), 4, "cap=8 at len=2 (8 > 6) shrinks to 2*len=4");

    let mut table = Remembered::default();
    for id in 1..=23 {
        keep_again(&mut table, key(1, id), t0);
    }
    for id in 24..=33 {
        keep_again(&mut table, key(1, id), fresh);
    }
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!(cap(&table), 26, "stepwise 3x/2x shrink retains hysteresis");

    // Cross-gateway AGED_AN_END budget caps aged repeat pops to 2 across gateways.
    let mut table = Remembered::default();
    for gw in [1_u64, 2] {
        for id in 1..=2 {
            keep_again(&mut table, key(gw, id), t0);
        }
    }
    keep_again(&mut table, key(3, 1), t0 + REMEMBERED_FOR);
    assert_eq!(table.held(), (3, 3));

    // Dead singleton reclaimed at bound; out-of-order 2nd repeat sorts front; earliest_repeat tracks
    // min across 2,048 fresh repeat queues + 2,048 deadline ends, eviction, and forget_gateways.
    let mut table = Remembered::default();
    let t1 = t0 + Duration::from_secs(1);
    let t2 = t0 + Duration::from_secs(2);
    let t10 = t0 + Duration::from_secs(10);
    keep_again(&mut table, key(1, 1), t10);
    assert_eq!(table.first_leaves(), Some(t10 + REMEMBERED_FOR));
    assert!(
        keep_again(&mut table, key(1, 2), t1),
        "earlier 2nd repeat asks sweep"
    );
    assert_eq!(table.first_leaves(), Some(t1 + REMEMBERED_FOR));
    keep_again(&mut table, key(2, 1), t2);
    table.forget(&key(2, 1));
    for gw in 3..=(REMEMBERED as u64 / 2) {
        keep_again(&mut table, key(gw, 1), t10);
    }
    for id in 1..=(REMEMBERED as u64 / 2) {
        keep(&mut table, 10_000 + id, t10);
    }
    assert!(remembers_of(&mut table, 1, 2, t10));
    assert_eq!(table.first_leaves(), Some(t1 + REMEMBERED_FOR));
    keep(&mut table, 20_000, t10);
    assert!(
        !remembers_of(&mut table, 1, 2, t10),
        "oldest of gw 1 evicted"
    );
    assert_eq!(
        table.first_leaves(),
        Some(t10 + REMEMBERED_FOR),
        "earliest_repeat recomputed after evicting minimum repeat"
    );
    table.forget_gateways(&[GatewayId(1)]);
    assert_eq!(table.first_leaves(), Some(t10 + REMEMBERED_FOR));
}
