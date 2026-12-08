//! The cases of a host's share of a load limit's room: a load limit keeps
//! the host's own sends in what its workers hold apart, and they stay on
//! the host's side of the share's rule across a restate.

use std::{
    cell::RefCell,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::worker::WorkerStatus;

use super::{
    between, load_limit, request, room_holding, Admitted, Hold, LoadLimitRule, Part, Room, BETWEEN,
    COUNT_ONLY, FIRST, QUEUED,
};
use crate::{
    stages::cost_terms::CostTerm,
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::{Lease, Side},
    },
};

impl Room {
    /// The end of one send of `tokens` tokens to `worker`, made at `sent`,
    /// told to `tally` as the engine tells a request's end to a count.
    fn end(&self, tally: &DispatchCredit, worker: usize, tokens: u32, sent: Instant) {
        let lease = Lease {
            issued_micros: self.clock.micros(sent),
            tokens,
            ..Lease::default()
        };
        tally.send_ended(0, (self.ids[worker], 0), &lease, Side::Single, 0);
    }
}

/// A room of two workers, twelve each, under a host that keeps `share`
/// of a load limit's room. Its load limit reads the workers' queues and
/// this host's sends, with the count the load limit reads. Its list was
/// asked at `start`, under reports that state nothing.
fn sharing(share: f64, start: Instant) -> (Room, Arc<DispatchCredit>) {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let hold = Hold {
        enforce: true,
        share,
        ..COUNT_ONLY
    };
    let rule = load_limit(&terms, 12.0, Some(&tally));
    let room = room_holding(hold, |_| vec![rule], 2);
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    (room, tally)
}

/// A restate states the host's own sends beside what its workers hold: a
/// send is added since until its worker's restate, and is in the worker's
/// part from there, where the load limit keeps it apart. A report that
/// states a worker's sends makes them the report's.
#[test]
fn a_restate_states_the_hosts_own_sends_beside_what_its_workers_hold() {
    let start = Instant::now();
    let (room, tally) = sharing(0.25, start);
    let sums = &room.load_limits.sums[0];
    assert_eq!(sums.whole_and_sent(), (0.0, 24.0, 0.0));
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 0, sent);
    room.send(&tally, 0, 0, sent);
    room.send(&tally, 1, 0, sent);
    assert_eq!(
        sums.whole_and_sent(),
        (0.0, 24.0, 0.0),
        "a send is added since, until its worker's restate"
    );
    assert_eq!(room.first(), (3.0, 24.0, 2));
    room.admitted.swept(&room.clock, sent);
    assert_eq!(
        sums.whole_and_sent(),
        (3.0, 24.0, 3.0),
        "three sends in the workers' parts, each the host's own"
    );
    // The first worker's report states its two sends.
    let later = sent + Duration::from_secs(1);
    let loads = room.loads(&[(0, 2)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(
        sums.whole_and_sent(),
        (3.0, 24.0, 1.0),
        "the report holds two, and one send of the host's is out"
    );
}

/// The third word holds every `sent.` term of the use: a send's request
/// and its tokens, each by its coefficient, and the send of a pick that
/// a sessions rule keeps from the profile, which the admissions' own
/// count takes. One request and 300 tokens of the side's count, one
/// request and 100 tokens of the admissions' own: 2 and half of 400.
#[test]
fn the_third_word_holds_each_sent_term_and_the_admissions_own_count() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(CostTerm::SentRequests, 1.0), (CostTerm::SentTokens, 0.5)];
    let hold = Hold {
        enforce: true,
        share: 0.25,
        ..COUNT_ONLY
    };
    let rules = |admitted: &mut Admitted| {
        let untold = Some(admitted.untold_count(0, &tally));
        vec![LoadLimitRule {
            untold,
            ..load_limit(&terms, 1000.0, Some(&tally))
        }]
    };
    let room = room_holding(hold, rules, 1);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 300, sent);
    room.send_untold(0, 100, sent);
    assert_eq!(room.first(), (202.0, 1000.0, 1));
    room.admitted.swept(&room.clock, sent);
    assert_eq!(
        room.load_limits.sums[0].whole_and_sent(),
        (202.0, 1000.0, 202.0),
        "each term of both counts is the host's own"
    );
}

/// The share's rule across a restate. A quarter of a room of 24 is six
/// requests, and six sends use it up. A restate moves them from what the
/// host added since into its workers' parts, where they are the host's
/// own still: no part books behind it. A send that ends gives its share
/// back at its worker's next restate, and a report that states the sends
/// leaves the host its share of the room that is left.
#[test]
fn a_hosts_sends_stay_on_its_side_of_the_share_across_a_restate() {
    let start = Instant::now();
    let (room, tally) = sharing(0.25, start);
    let part = Part::of(&request(-100));
    let sent = start + Duration::from_secs(1);
    for at in 0..6 {
        assert!(
            room.load_limits.book(part, FIRST),
            "{at} of the share's six"
        );
        room.send(&tally, at % 2, 0, sent);
        room.load_limits.unbook(part, FIRST);
    }
    assert!(!room.load_limits.book(part, FIRST), "six are out, of six");
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first(), (6.0, 24.0, 2));
    assert!(
        !room.load_limits.book(part, FIRST),
        "the six are the host's own behind the restate"
    );
    assert!(
        !room.load_limits.candidate(part, FIRST),
        "and a look says what the booking says"
    );
    // Two of the first worker's sends end.
    room.end(&tally, 0, 0, sent);
    room.end(&tally, 0, 0, sent);
    assert!(
        !room.load_limits.book(part, FIRST),
        "an end moves no load limit"
    );
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first(), (4.0, 24.0, 2));
    // A quarter of 20, less three quarters of the four that are out.
    for at in 0..2 {
        assert!(
            room.load_limits.book(part, FIRST),
            "{at} of the two given back"
        );
    }
    assert!(!room.load_limits.book(part, FIRST), "and no third");
    room.load_limits.unbook(part, FIRST);
    room.load_limits.unbook(part, FIRST);
    // Each worker's report states its sends: four requests wait in all.
    let later = sent + Duration::from_secs(1);
    let loads = room.loads(&[(0, 1), (1, 3)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(room.load_limits.sums[0].whole_and_sent(), (4.0, 24.0, 0.0));
    for at in 0..5 {
        assert!(
            room.load_limits.book(part, FIRST),
            "{at} of a quarter of 20"
        );
    }
    assert!(!room.load_limits.book(part, FIRST), "and no sixth");
}

/// At the whole share the rule is the one of the two words: the host's
/// own sends in its workers' parts take nothing from its room.
#[test]
fn the_whole_share_books_by_what_the_workers_hold_and_the_ceiling_alone() {
    let start = Instant::now();
    let (room, tally) = sharing(1.0, start);
    let part = Part::of(&request(-100));
    let sent = start + Duration::from_secs(1);
    for at in 0..6 {
        room.send(&tally, at % 2, 0, sent);
    }
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.load_limits.sums[0].whole_and_sent(), (6.0, 24.0, 6.0));
    for at in 0..18 {
        assert!(room.load_limits.book(part, FIRST), "{at} of the room's 18");
    }
    assert!(
        !room.load_limits.book(part, FIRST),
        "the load limit is at its ceiling"
    );
}

/// A read of the three that a restate overtakes is taken again: the
/// three are of one restate. Here a worker joins between the read of the
/// first word and the second, as its restate writes it.
#[test]
fn a_read_of_the_three_that_a_restate_overtakes_is_taken_again() {
    let start = Instant::now();
    let (room, _tally) = sharing(0.25, start);
    let (load_limits, mut joins) = (Arc::clone(&room.load_limits), Some((9.0, 10.0, 4.0)));
    between(move || {
        if let Some(part) = joins.take() {
            load_limits.sums[0].restated(&mut None, Some(part));
        }
    });
    let read = room.load_limits.sums[0].whole_and_sent();
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(read, (9.0, 34.0, 4.0), "as the restate left the three");
}

/// A worker that leaves the sums takes its own sends out of the third
/// word with its part, and a load limit that counts nobody holds nothing
/// in any word.
#[test]
fn a_worker_that_leaves_the_sums_takes_its_own_sends_with_it() {
    let start = Instant::now();
    let (room, tally) = sharing(0.25, start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 0, sent);
    room.send(&tally, 0, 0, sent);
    room.send(&tally, 1, 0, sent);
    room.admitted.swept(&room.clock, sent);
    let sums = &room.load_limits.sums[0];
    assert_eq!(sums.whole_and_sent(), (3.0, 24.0, 3.0));
    room.workers[0].set_status(WorkerStatus::NotReady);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(sums.whole_and_sent(), (1.0, 12.0, 1.0));
    room.workers[1].set_status(WorkerStatus::NotReady);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(sums.whole_and_sent(), (0.0, 0.0, 0.0));
}

/// A part's answer on an idle pool, by its size beside the host's share
/// of a load limit's ceiling. One worker holds 1,000 tokens here, and a
/// host at a quarter keeps 250 of them. A part at or under the share
/// holds. A part over the whole ceiling holds too, by the rule of a part
/// that no room takes: what the others use stands at or under the reopen
/// mark. So a part between the two holds as well: nothing else is out,
/// and it would wait for room that no end can bring. The three ways
/// answer alike: the booking, which reads the part among the tried ones,
/// the look, which reads it beside them, and the judgment that keeps no
/// booking, by the rule's arm that reads no send of the host's.
#[test]
fn a_part_over_a_hosts_share_holds_on_an_idle_pool() {
    // Each part's tokens: under the share of 250, at it, over it, at the
    // ceiling of 1,000 and over that.
    let sizes = [249, 250, 251, 1000, 1001];
    let answer = |way: &str, tokens: u32| {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let hold = Hold {
            enforce: true,
            share: 0.25,
            ..COUNT_ONLY
        };
        let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
        let room = room_holding(hold, |_| vec![rule], 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0)], start), start);
        assert_eq!(room.first(), (0.0, 1000.0, 1), "an idle pool");
        let part = Part {
            tokens,
            uncached: 0,
        };
        match way {
            "booked" => room.load_limits.book(part, FIRST),
            "looked" => room.load_limits.candidate(part, FIRST),
            _ => room.load_limits.fits(part, FIRST),
        }
    };
    let ways = ["booked", "looked", "judged"];
    let table = |holds: &dyn Fn(&str, u32) -> bool| -> Vec<(&str, u32, bool)> {
        let rows = ways
            .iter()
            .flat_map(|way| sizes.map(|tokens| (*way, tokens)));
        rows.map(|(way, tokens)| (way, tokens, holds(way, tokens)))
            .collect()
    };
    assert_eq!(
        table(&answer),
        table(&|_, _| true),
        "an idle pool takes each part"
    );
}
