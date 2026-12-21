use std::{cell::Cell, sync::atomic::AtomicBool, task::Wake};

use super::*;
use crate::engine::framework::admission::BandTerms;

fn entry(lowest: i32, highest: i32) -> BandTerms {
    BandTerms {
        bands: (lowest, highest),
        ..BandTerms::default()
    }
}

fn list_reaching(reach: QueuePreemptible) -> Box<List> {
    let entries = BandEntries::of([entry(100, i32::MAX), entry(0, 99), entry(-100, -1)]);
    let entries = entries.putting_out([
        (true, QueuePreemptible::Never),
        (true, reach),
        (false, reach),
    ]);
    List::of(&entries, "model").expect("an entry states the right")
}

fn list() -> Box<List> {
    list_reaching(QueuePreemptible::BeforeFirstByte)
}

const PART: Part = Part {
    tokens: 10,
    uncached: 0,
};

impl List {
    fn list(&self, part: Part, pools: u8, band: i32, carried: Carried) -> Option<Arc<Listed>> {
        self.list_as(
            (part, pools, band),
            [None, None],
            Mark::new(),
            Some(carried),
            |_| {},
        )
    }
}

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
    assert!(List::of(&entries, "model").is_none());
    let reach = QueuePreemptible::BeforeFirstByte;
    let entries = entries.putting_out([(false, reach), (false, reach)]);
    assert!(List::of(&entries, "model").is_none());
}

#[test]
fn a_queue_that_says_never_has_no_request_listed() {
    let list = list_reaching(QueuePreemptible::Never);
    for band in [99, 0, -1, -100] {
        assert!(!list.holds(band), "the band {band}");
        let listed = list.list(PART, 1, band, Carried::default());
        assert!(listed.is_none(), "the band {band}");
    }
    assert_eq!(list.held(), (0, 0));
    assert!(list.put_out(100, 150, |_| true).is_none());
}

#[test]
fn under_always_a_request_is_put_out_behind_its_first_byte_to_end() {
    let list = list_reaching(QueuePreemptible::Always);
    let sent = list.list(PART, 1, -50, Carried::default());
    let sent = sent.expect("listed");
    let first_byte = |chosen: &Listed| {
        assert!(list.first_byte(chosen), "the byte may go");
        true
    };
    let out = list.put_out_held(100, 150, |_| true, first_byte);
    assert!(out.is_none(), "the first byte won during the second look");
    assert!(list.first_byte(&sent), "told again, the same answer");
    assert_eq!(list.held(), (1, 1), "it stands listed behind the byte");
    let out = list.put_out(100, 150, |_| true).expect("put out");
    assert!(Arc::ptr_eq(&out, &sent));
    assert!(!sent.sent_none(), "a byte went: the request ends");
    assert!(list.first_byte(&sent), "the byte went ahead of the put-out");
    let waker = Waker::from(Arc::new(Woken::default()));
    assert!(sent
        .poll_put_out(&mut Context::from_waker(&waker))
        .is_ready());
    assert!(list.let_go(&sent), "its placement is still to end");
    assert!(list.ended(&sent), "the end hands the room on");
    assert!(!list.ended(&sent), "one room, once");
    assert!(!sent.sent_none(), "and it is put back at no later word");
    let unsent = list.list(PART, 1, -50, Carried::default());
    let unsent = unsent.expect("listed");
    assert!(list.put_out(100, 150, |_| true).is_some());
    assert!(unsent.sent_none());
    assert!(!list.first_byte(&unsent), "no byte may go");
    let ended = list.list(PART, 1, -50, Carried::default());
    let ended = ended.expect("listed");
    assert!(list.first_byte(&ended));
    assert!(!list.ended(&ended), "nobody put it out");
    assert!(list.put_out(100, 150, |_| true).is_none());
}

#[test]
fn a_host_that_commits_leaves_no_request_to_evict_even_under_always() {
    for streaming in [false, true] {
        let list = list_reaching(QueuePreemptible::Always);
        let placed = || list.list(PART, 1, 0, Carried::default()).expect("listed");
        let kept = placed();
        if streaming {
            assert!(list.first_byte(&kept));
        }
        // Commit after the arrival reads the mark, before it tries to take it.
        let out = list.put_out(100, 150, |_| {
            assert!(list.commit(&kept));
            true
        });
        assert!(out.is_none());
        assert_eq!(list.held(), (1, 0));
        assert!(list.commit(&kept));
        assert!(list.put_out(100, 150, |_| true).is_none());
        assert!(!list.let_go(&kept));
        assert!(!list.any_under(100), "the commit left the list once");

        let lost = placed();
        if streaming {
            assert!(list.first_byte(&lost));
        }
        assert!(list.put_out(100, 150, |_| true).is_some());
        assert!(!list.commit(&lost));
        assert!(list.ended(&lost));
        assert!(!list.commit(&lost), "the eviction still won after release");
    }
}

#[test]
fn a_request_that_sent_nothing_goes_ahead_of_one_that_sent_a_byte() {
    let list = list_reaching(QueuePreemptible::Always);
    let lower = list.list(PART, 1, -50, Carried::default());
    let lower = lower.expect("listed");
    assert!(list.first_byte(&lower));
    let newer_lower = list.list(PART, 1, -50, Carried::default());
    let newer_lower = newer_lower.expect("listed");
    assert!(list.first_byte(&newer_lower));
    let higher = list.list(PART, 1, 50, Carried::default());
    let higher = higher.expect("listed");
    for expected in [&higher, &newer_lower, &lower] {
        let out = list.put_out(100, 150, |_| true).expect("put out");
        assert!(Arc::ptr_eq(&out, expected), "the band {}", out.band);
    }
    assert!(list.put_out(100, 150, |_| true).is_none());
}

#[test]
fn a_band_is_listed_under_an_entry_with_the_right_alone() {
    let list = list();
    assert!(list.list(PART, 1, 100, Carried::default()).is_none());
    assert!(list.list(PART, 1, i32::MAX, Carried::default()).is_none());
    let middle = list.list(PART, 1, 99, Carried::default());
    assert_eq!(middle.map(|listed| listed.band), Some(99));
    assert!(list.list(PART, 1, -500, Carried::default()).is_none());
    assert_eq!(list.held(), (1, 1));
}

#[test]
fn a_queue_with_a_ceiling_of_its_own_keeps_its_class() {
    let reach = QueuePreemptible::BeforeFirstByte;
    let entries = BandEntries::of([
        BandTerms {
            limit_percent: 100,
            ..entry(100, i32::MAX)
        },
        BandTerms {
            limit_percent: 75,
            ..entry(0, 99)
        },
        BandTerms {
            limit_percent: 50,
            ..entry(-100, -1)
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, reach),
        (false, reach),
    ]);
    let (ranges, stated) = entries.ranges();
    assert_eq!(stated, 3);
    assert_eq!(
        ranges[..3],
        [
            (-100, -1, reach),
            (0, 99, reach),
            (100, i32::MAX, QueuePreemptible::Never),
        ]
    );
    let list = List::of(&entries, "model").expect("an entry states the right");
    let large = Part {
        tokens: 40,
        uncached: 0,
    };
    let only = list
        .list(large, 1, -50, Carried::default())
        .expect("listed");
    for _ in 0..32 {
        list.list(PART, 1, 50, Carried::default()).expect("listed");
    }
    let out = list
        .put_out(100, 100, |listed| listed.part.tokens >= 22)
        .expect("put out");
    assert!(Arc::ptr_eq(&out, &only), "the band {}", out.band);
}

#[test]
fn an_arrival_puts_out_a_band_under_its_own_entry_alone() {
    let list = list();
    let own = list.list(PART, 1, 50, Carried::default()).expect("listed");
    assert!(list.put_out(0, 0, |_| true).is_none());
    let out = list.put_out(100, 0, |_| true).expect("put out");
    assert!(Arc::ptr_eq(&out, &own));
    assert!(
        list.put_out(100, 0, |_| true).is_none(),
        "one request, once"
    );
}

#[test]
fn the_lowest_class_goes_first_and_in_it_the_request_placed_last() {
    let list = list();
    let first = list.list(PART, 1, -50, Carried::default()).expect("listed");
    let second = list.list(PART, 1, -50, Carried::default()).expect("listed");
    let higher = list.list(PART, 1, 50, Carried::default()).expect("listed");
    for expected in [&second, &first, &higher] {
        let out = list.put_out(100, 0, |_| true).expect("put out");
        assert!(Arc::ptr_eq(&out, expected), "the band {}", out.band);
    }
    assert!(list.put_out(100, 0, |_| true).is_none());
}

#[test]
fn inside_a_queue_the_request_placed_last_goes_whatever_its_number() {
    let list = list();
    let lower = list.list(PART, 1, -90, Carried::default()).expect("listed");
    let newer = list.list(PART, 1, -10, Carried::default()).expect("listed");
    let out = list.put_out(100, 0, |_| true).expect("put out");
    assert!(
        Arc::ptr_eq(&out, &newer),
        "the one placed last, though its number is the higher"
    );
    let out = list.put_out(100, 0, |_| true).expect("put out");
    assert!(Arc::ptr_eq(&out, &lower));
}

#[test]
fn a_request_whose_part_does_not_serve_stays() {
    let list = list();
    let small = list.list(PART, 1, -50, Carried::default()).expect("listed");
    let large = Part {
        tokens: 30,
        uncached: 0,
    };
    let large = list.list(large, 1, 50, Carried::default()).expect("listed");
    let out = list
        .put_out(100, 0, |listed| listed.part_on(0).tokens >= 20)
        .expect("put out");
    assert!(Arc::ptr_eq(&out, &large));
    assert!(!list.ended(&small), "the small one was never put out");
}

#[test]
fn the_first_byte_and_a_put_out_take_one_mark() {
    let list = list();
    let sent = list.list(PART, 1, 0, Carried::default()).expect("listed");
    assert!(list.first_byte(&sent));
    assert!(list.put_out(100, 0, |_| true).is_none());
    assert!(list.first_byte(&sent), "told again, the same answer");
    assert!(!list.ended(&sent));
    let out = list.list(PART, 1, 0, Carried::default()).expect("listed");
    assert!(list.put_out(100, 0, |_| true).is_some());
    assert!(!list.first_byte(&out));
    assert!(list.let_go(&out), "its placement is still to end");
    assert!(list.ended(&out), "the end hands the room on");
    assert!(!list.ended(&out), "one room, once");
    assert!(!list.let_go(&out), "nothing is left to hand on");
    assert!(!list.first_byte(&out), "it was put out all the same");
    let ended = list.list(PART, 1, 0, Carried::default()).expect("listed");
    assert!(!list.ended(&ended));
    assert!(list.put_out(100, 0, |_| true).is_none());
    assert!(list.first_byte(&ended), "an ended listing passes");
    let gone = list.list(PART, 1, 0, Carried::default()).expect("listed");
    assert!(!list.let_go(&gone));
    assert!(list.put_out(100, 0, |_| true).is_none());
}

#[test]
fn a_put_out_wakes_the_wait_of_its_request() {
    let list = list();
    let listed = list.list(PART, 1, 0, Carried::default()).expect("listed");
    let woken = Arc::new(Woken::default());
    let waker = Waker::from(Arc::clone(&woken));
    let mut cx = Context::from_waker(&waker);
    assert!(listed.poll_put_out(&mut cx).is_pending());
    assert!(!woken.0.load(Relaxed));
    assert!(list.put_out(100, 0, |_| true).is_some());
    assert!(woken.0.load(Relaxed), "the wait is woken");
    assert!(listed.poll_put_out(&mut cx).is_ready());
}

#[test]
fn an_arrival_reads_32_entries_at_the_most() {
    let list = list();
    for _ in 0..80 {
        list.list(PART, 1, -50, Carried::default()).expect("listed");
    }
    let looks = Cell::new(0);
    let serves = |_: &Listed| {
        looks.set(looks.get() + 1);
        false
    };
    assert!(list.put_out(100, 0, serves).is_none());
    assert_eq!(looks.get(), REACH);
}

#[test]
fn an_arrival_that_finds_every_count_at_zero_reads_no_entry() {
    let list = list();
    let ended = list.list(PART, 1, -50, Carried::default()).expect("listed");
    assert!(!list.ended(&ended));
    assert_eq!(list.held(), (1, 0));
    let serves = |_: &Listed| panic!("no entry is read");
    assert!(list.put_out(100, 0, serves).is_none());
}

#[test]
fn a_listing_drops_the_ended_entries_that_outnumber_the_live_ones() {
    let list = list();
    let listed: Vec<_> = (0..3 * SHARDS)
        .map(|_| list.list(PART, 1, -50, Carried::default()).expect("listed"))
        .collect();
    for listed in &listed {
        assert!(!list.ended(listed));
    }
    assert_eq!(list.held(), (3 * SHARDS, 0));
    list.list(PART, 1, -50, Carried::default()).expect("listed");
    assert_eq!(list.held(), (3 * SHARDS - 3 + 1, 1));
    list.sweep();
    assert_eq!(list.held(), (1, 1));
}

#[test]
fn ended_entries_that_do_not_outnumber_the_live_ones_stand_until_the_sweep() {
    let list = list();
    let listed: Vec<_> = (0..4 * SHARDS)
        .map(|_| list.list(PART, 1, -50, Carried::default()).expect("listed"))
        .collect();
    for listed in listed.iter().take(2 * SHARDS) {
        assert!(!list.ended(listed));
    }
    for _ in 0..SHARDS {
        list.list(PART, 1, -50, Carried::default()).expect("listed");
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

#[cfg(feature = "controller")]
#[test]
fn a_lease_that_one_arrival_named_is_put_out_by_no_other() {
    let list = list();
    let woken = Arc::new(Woken::default());
    let waker = Waker::from(Arc::clone(&woken));
    let sent = Cell::new(false);
    let before = |_: &Listed| {
        assert!(!list.any_under(100));
        sent.set(true);
    };
    let listed = list
        .list_as(
            (PART, 1, -50),
            [None, None],
            Mark::waking(waker),
            None,
            before,
        )
        .expect("listed");
    assert!(sent.get());
    let refused = list.put_out_held(100, 120, |_| true, |_| false);
    assert!(refused.is_none(), "the credit no longer covers the arrival");
    assert_eq!(listed.named_by(), None, "nobody named it yet");
    // The walk ends under no lock, so two arrivals may choose one entry: the one whose band the
    // entry takes first tries the mark. The first arrival took the band, and not its mark yet.
    let named = listed.named.as_ref().expect("a lease's entry");
    let first = named.compare_exchange(UNNAMED, 150, Relaxed, Relaxed);
    assert!(first.is_ok(), "the entry takes one band");
    let second = list.put_out(100, 120, |_| true);
    assert!(second.is_none(), "the second arrival gives up");
    assert!(listed.stands(), "nobody took its mark");
    assert!(!woken.0.load(Relaxed), "and nobody was told");
    assert!(listed.take(PUT_OUT), "the first arrival's swap");
    assert!(list.ended(&listed), "the request was put out");
    assert_eq!(listed.named_by(), Some(150), "by the arrival that named it");
}
