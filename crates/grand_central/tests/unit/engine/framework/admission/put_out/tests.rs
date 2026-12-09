//! The list of the placed requests that an arrival may put out: who is
//! listed, who is put out, and what the list holds of the requests that
//! left it.

use std::{
    cell::Cell,
    sync::{atomic::AtomicBool, Weak},
    task::Wake,
};

use super::*;
use crate::engine::framework::admission::BandTerms;

/// One entry, of the bands `lowest` to `highest`.
fn entry(lowest: i32, highest: i32) -> BandTerms {
    BandTerms {
        bands: (lowest, highest),
        ..BandTerms::default()
    }
}

/// A list under three entries, written the highest first: the bands of 100
/// and over, the bands 0 to 99, and the bands -100 to -1. The first two
/// may put a request out.
fn list() -> Box<List> {
    let entries = BandEntries::of([entry(100, i32::MAX), entry(0, 99), entry(-100, -1)]);
    let entries = entries.putting_out([true, true, false]);
    List::of(&entries, "model", &Weak::new()).expect("an entry states the right")
}

/// A part of ten tokens.
const PART: Part = Part {
    tokens: 10,
    uncached: 0,
};

/// A waker that says whether it was woken.
#[derive(Default)]
struct Woken(AtomicBool);

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Relaxed);
    }
}

#[test]
fn entries_that_state_no_right_keep_no_list() {
    let entries = BandEntries::of([entry(100, i32::MAX), entry(0, 99)]);
    assert!(List::of(&entries, "model", &Weak::new()).is_none());
    let entries = entries.putting_out([false, false]);
    assert!(List::of(&entries, "model", &Weak::new()).is_none());
}

#[test]
fn a_band_is_listed_under_an_entry_with_the_right_alone() {
    let list = list();
    // The highest entry with the right begins at 100: its own bands and
    // the bands over it lie under no such entry.
    assert!(list.list(PART, 1, 100).is_none());
    assert!(list.list(PART, 1, i32::MAX).is_none());
    // A band of the middle entry lies under the highest, though its own
    // entry states the right too.
    assert_eq!(list.list(PART, 1, 99).map(|listed| listed.band), Some(99));
    // So does a band that no entry names.
    assert!(list.list(PART, 1, -500).is_some());
    assert_eq!(list.held(), (2, 2));
}

#[test]
fn an_arrival_puts_out_a_band_under_its_own_entry_alone() {
    let list = list();
    let own = list.list(PART, 1, 50).expect("listed");
    // The middle entry begins at 0: a request of its own band stands.
    assert!(list.put_out(0, 0, |_, _| true).is_none());
    // The highest entry begins at 100: the same request goes.
    let out = list.put_out(100, 0, |_, _| true).expect("put out");
    assert!(Arc::ptr_eq(&out, &own));
    assert!(
        list.put_out(100, 0, |_, _| true).is_none(),
        "one request, once"
    );
}

#[test]
fn the_lowest_class_goes_first_and_in_it_the_request_placed_last() {
    let list = list();
    let first = list.list(PART, 1, -50).expect("listed");
    let second = list.list(PART, 1, -50).expect("listed");
    let higher = list.list(PART, 1, 50).expect("listed");
    for expected in [&second, &first, &higher] {
        let out = list.put_out(100, 0, |_, _| true).expect("put out");
        assert!(Arc::ptr_eq(&out, expected), "the band {}", out.band);
    }
    assert!(list.put_out(100, 0, |_, _| true).is_none());
}

#[test]
fn inside_a_class_the_lower_band_goes_first() {
    let list = list();
    let lower = list.list(PART, 1, -90).expect("listed");
    let newer = list.list(PART, 1, -10).expect("listed");
    let out = list.put_out(100, 0, |_, _| true).expect("put out");
    assert!(
        Arc::ptr_eq(&out, &lower),
        "the lower band, though placed first"
    );
    let out = list.put_out(100, 0, |_, _| true).expect("put out");
    assert!(Arc::ptr_eq(&out, &newer));
}

#[test]
fn a_request_whose_part_does_not_serve_stays() {
    let list = list();
    let small = list.list(PART, 1, -50).expect("listed");
    let large = Part {
        tokens: 30,
        uncached: 0,
    };
    let large = list.list(large, 1, 50).expect("listed");
    // No request of the lowest class serves: the walk goes on to the next.
    let out = list
        .put_out(100, 0, |part, _| part.tokens >= 20)
        .expect("put out");
    assert!(Arc::ptr_eq(&out, &large));
    assert!(!list.ended(&small), "the small one was never put out");
}

/// A queue that states a ceiling of its own and gives no entry keeps a
/// class of its own, as an entry does. Under one entry with the right, the
/// lower of two such queues holds the one request that serves, placed
/// first. The queue over it then lists 32 small requests, two for each
/// shard. In one class with them, the large request would stand behind the
/// two newest of its shard, where no arrival looks. In its own class, the
/// lowest, it is read first and goes.
#[test]
fn a_queue_with_a_ceiling_of_its_own_keeps_its_class_with_no_entry() {
    let ceilings = [((100, i32::MAX), 100), ((0, 99), 75), ((-100, -1), 50)];
    let entries = BandEntries::of([entry(100, i32::MAX)]).lowering(ceilings);
    let entries = entries.putting_out([true]);
    let (ranges, stated) = entries.ranges();
    assert_eq!(stated, 3, "the entry and the two queues");
    assert_eq!(ranges[..3], [(-100, -1), (0, 99), (100, i32::MAX)]);
    let list = List::of(&entries, "model", &Weak::new()).expect("an entry states the right");
    let large = Part {
        tokens: 40,
        uncached: 0,
    };
    let only = list.list(large, 1, -50).expect("listed");
    for _ in 0..32 {
        list.list(PART, 1, 50).expect("listed");
    }
    let out = list
        .put_out(100, 100, |part, _| part.tokens >= 22)
        .expect("put out");
    assert!(Arc::ptr_eq(&out, &only), "the band {}", out.band);
}

#[test]
fn the_first_byte_and_a_put_out_take_one_mark() {
    let list = list();
    // The first byte first: nobody puts the request out behind it.
    let sent = list.list(PART, 1, 0).expect("listed");
    assert!(list.first_byte(&sent));
    assert!(list.put_out(100, 0, |_, _| true).is_none());
    assert!(list.first_byte(&sent), "told again, the same answer");
    assert!(!list.ended(&sent));
    // The put-out first: the first byte may not go. The wait let go finds
    // the request put out with its placement still to end, and that end
    // hands the room on, once.
    let out = list.list(PART, 1, 0).expect("listed");
    assert!(list.put_out(100, 0, |_, _| true).is_some());
    assert!(!list.first_byte(&out));
    assert!(list.let_go(&out), "its placement is still to end");
    assert!(list.ended(&out), "the end hands the room on");
    assert!(!list.ended(&out), "one room, once");
    assert!(!list.let_go(&out), "nothing is left to hand on");
    assert!(!list.first_byte(&out), "it was put out all the same");
    // An end ahead of both: the request leaves the list, put out by
    // nobody, and its first byte may go.
    let ended = list.list(PART, 1, 0).expect("listed");
    assert!(!list.ended(&ended));
    assert!(list.put_out(100, 0, |_, _| true).is_none());
    assert!(list.first_byte(&ended), "an ended listing passes");
    // A wait let go ahead of both takes the request off the list too.
    let gone = list.list(PART, 1, 0).expect("listed");
    assert!(!list.let_go(&gone));
    assert!(list.put_out(100, 0, |_, _| true).is_none());
}

#[test]
fn a_put_out_wakes_the_wait_of_its_request() {
    let list = list();
    let listed = list.list(PART, 1, 0).expect("listed");
    let woken = Arc::new(Woken::default());
    let waker = Waker::from(Arc::clone(&woken));
    let mut cx = Context::from_waker(&waker);
    assert!(listed.poll_put_out(&mut cx).is_pending());
    assert!(!woken.0.load(Relaxed));
    assert!(list.put_out(100, 0, |_, _| true).is_some());
    assert!(woken.0.load(Relaxed), "the wait is woken");
    assert!(listed.poll_put_out(&mut cx).is_ready());
}

#[test]
fn an_arrival_reads_32_entries_at_the_most() {
    let list = list();
    for _ in 0..80 {
        list.list(PART, 1, -50).expect("listed");
    }
    let looks = Cell::new(0);
    let serves = |_: Part, _: u8| {
        looks.set(looks.get() + 1);
        false
    };
    assert!(list.put_out(100, 0, serves).is_none());
    assert_eq!(looks.get(), REACH);
}

#[test]
fn an_arrival_that_finds_every_count_at_zero_reads_no_entry() {
    let list = list();
    let ended = list.list(PART, 1, -50).expect("listed");
    assert!(!list.ended(&ended));
    // The entry stands in its shard, ended. The counts read zero.
    assert_eq!(list.held(), (1, 0));
    let serves = |_: Part, _: u8| panic!("no entry is read");
    assert!(list.put_out(100, 0, serves).is_none());
}

#[test]
fn a_listing_drops_the_ended_entries_that_outnumber_the_live_ones() {
    let list = list();
    // Three requests a shard, all of one class.
    let listed: Vec<_> = (0..3 * SHARDS)
        .map(|_| list.list(PART, 1, -50).expect("listed"))
        .collect();
    for listed in &listed {
        assert!(!list.ended(listed));
    }
    // No listing came since: every ended entry stands.
    assert_eq!(list.held(), (3 * SHARDS, 0));
    // The next listing drops the three ended entries of its own shard.
    list.list(PART, 1, -50).expect("listed");
    assert_eq!(list.held(), (3 * SHARDS - 3 + 1, 1));
    // The upkeep's pass drops the rest.
    list.sweep();
    assert_eq!(list.held(), (1, 1));
}

#[test]
fn ended_entries_that_do_not_outnumber_the_live_ones_stand_until_the_sweep() {
    let list = list();
    let listed: Vec<_> = (0..4 * SHARDS)
        .map(|_| list.list(PART, 1, -50).expect("listed"))
        .collect();
    // Half of each shard's entries end: as many ended as live.
    for listed in listed.iter().take(2 * SHARDS) {
        assert!(!list.ended(listed));
    }
    for _ in 0..SHARDS {
        list.list(PART, 1, -50).expect("listed");
    }
    assert_eq!(list.held(), (5 * SHARDS, 3 * SHARDS));
    list.sweep();
    assert_eq!(list.held(), (3 * SHARDS, 3 * SHARDS));
}

#[test]
fn a_room_that_is_owed_is_taken_once_and_forgiven_whole() {
    let list = list();
    assert!(!list.take_owed(), "nothing is owed at first");
    list.owe();
    list.owe();
    assert!(list.take_owed());
    assert!(list.take_owed());
    assert!(!list.take_owed(), "each room owed is taken once");
    list.owe();
    list.forgive();
    assert!(!list.take_owed(), "no ticket waits: nothing is owed more");
}

/// One arrival names a lease that a controller listed. The walk of a
/// put-out ends under no lock, so two arrivals may choose one entry: the
/// one whose band the entry takes first tries the mark, and the other
/// gives up there. Here an arrival of the band 150 took the entry's band
/// and has not taken its mark yet. An arrival of the band 120 that chooses
/// the same entry puts nobody out: the entry stands, under the first band.
/// The first arrival's swap of the mark then puts the request out, and its
/// end reads that arrival's band.
#[cfg(feature = "controller")]
#[test]
fn a_lease_that_one_arrival_named_is_put_out_by_no_other() {
    let list = list();
    let woken = Arc::new(Woken::default());
    let waker = Waker::from(Arc::clone(&woken));
    let listed = list.list_named(PART, 1, -50, waker).expect("listed");
    assert_eq!(listed.named_by(), None, "nobody named it yet");
    // The first arrival took the entry's band, and not its mark yet.
    let named = listed.named.as_ref().expect("a lease's entry");
    let first = named.compare_exchange(UNNAMED, 150, Relaxed, Relaxed);
    assert!(first.is_ok(), "the entry takes one band");
    let second = list.put_out(100, 120, |_, _| true);
    assert!(second.is_none(), "the second arrival gives up");
    assert!(listed.stands(), "nobody took its mark");
    assert!(!woken.0.load(Relaxed), "and nobody was told");
    assert!(listed.take(PUT_OUT), "the first arrival's swap");
    assert!(list.ended(&listed), "the request was put out");
    assert_eq!(listed.named_by(), Some(150), "by the arrival that named it");
}
