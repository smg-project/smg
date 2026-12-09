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
    between, load_limit, request, room_holding, Admitted, BandEntries, Hold, LoadLimitRule,
    LoadLimits, Part, Room, BETWEEN, COUNT_ONLY, FIRST, QUEUED,
};
use crate::{
    engine::framework::admission::{
        booked::{Left, Under},
        BandTerms,
    },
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
/// requests, and the host places those six and one part more: seven
/// sends. A restate moves them from what the host added since into its
/// workers' parts, where they are the host's own still: no part books
/// behind it. A send that ends gives its share back at its worker's next
/// restate, and a report that states the sends leaves the host its share
/// of the room that is left, and one part more.
#[test]
fn a_hosts_sends_stay_on_its_side_of_the_share_across_a_restate() {
    let start = Instant::now();
    let (room, tally) = sharing(0.25, start);
    let part = Part::of(&request(-100));
    let sent = start + Duration::from_secs(1);
    for at in 0..7 {
        assert!(
            room.load_limits.book(part, FIRST),
            "{at} of the share's six and one more"
        );
        room.send(&tally, at % 2, 0, sent);
        room.load_limits.unbook(part, FIRST);
    }
    assert!(
        !room.load_limits.book(part, FIRST),
        "seven are out, over the share's six"
    );
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first(), (7.0, 24.0, 2));
    assert!(
        !room.load_limits.book(part, FIRST),
        "the seven are the host's own behind the restate"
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
    assert_eq!(room.first(), (5.0, 24.0, 2));
    // A quarter of 19, less three quarters of the five that are out, is
    // one: one part stands inside it, and one more books beside it.
    for at in 0..2 {
        assert!(
            room.load_limits.book(part, FIRST),
            "{at} of the two given back"
        );
    }
    assert!(!room.load_limits.book(part, FIRST), "and no third");
    room.load_limits.unbook(part, FIRST);
    room.load_limits.unbook(part, FIRST);
    // Each worker's report states its sends: five requests wait in all.
    let later = sent + Duration::from_secs(1);
    let loads = room.loads(&[(0, 2), (1, 3)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(room.load_limits.sums[0].whole_and_sent(), (5.0, 24.0, 0.0));
    // A quarter of 19 is 4.75: four parts stand inside it, and one more
    // books beside them.
    for at in 0..5 {
        assert!(
            room.load_limits.book(part, FIRST),
            "{at} of a quarter of 19 and one more"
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

/// A room of one worker whose load limit holds 1,000 and reopens at 900,
/// under a host that keeps `share` of its room. The load limit reads the
/// worker's queue and the tokens of this host's sends, so a part asks its
/// tokens. The worker's report states `reports` at `start`.
fn of_a_thousand(share: f64, reports: i32, start: Instant) -> (Room, Arc<DispatchCredit>) {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)];
    let hold = Hold {
        enforce: true,
        share,
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 0.9,
        ..load_limit(&terms, 1000.0, Some(&tally))
    };
    let room = room_holding(hold, |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, reports)], start), start);
    (room, tally)
}

/// A part of `tokens` tokens.
const fn sized(tokens: u32) -> Part {
    Part {
        tokens,
        uncached: 0,
    }
}

/// What the two roads of a share below 1 say of `part`: the booking,
/// which reads the part among the tried ones, and the look, which reads
/// it beside them. A part that books is given back. The pair that hands
/// on the room of a request put out runs the same body. No judgment
/// with nothing booked runs under such a share: its hold keeps a
/// booking ([`Hold::keeps`]).
fn both(load_limits: &LoadLimits, part: Part) -> [bool; 2] {
    let looked = load_limits.candidate(part, FIRST);
    let booked = load_limits.book(part, FIRST);
    if booked {
        load_limits.unbook(part, FIRST);
    }
    [booked, looked]
}

/// The share's rule, row by row. A part that asks no more than the load
/// limit's whole ceiling holds by two tests. Its host's parts beside it
/// stand inside the host's share of the room that the reports leave, and
/// that room holds the part beside them. So a part larger than the share
/// holds where the room takes it, a host stands above its share by one
/// part at the most, and the use stays at or under the ceiling. A part
/// over the whole ceiling holds by its own rule, which reads no share.
/// The booking and the look answer alike.
#[test]
fn a_part_holds_where_its_hosts_other_parts_keep_the_share_and_the_room_takes_it() {
    // The host's share, what the report states, the tokens of the host's
    // sends since, the part's tokens, and whether the part holds.
    let rows = [
        // Under the share, and the share exactly.
        (0.25, 0, 0, 249, true),
        (0.25, 0, 0, 250, true),
        // Larger than the share, with nothing else in the pool: up to the
        // whole ceiling, and over it by the rule of such a part.
        (0.25, 0, 0, 251, true),
        (0.25, 0, 0, 1000, true),
        (0.25, 0, 0, 1001, true),
        // The host's other parts at the share exactly, and one above it.
        (0.25, 0, 250, 251, true),
        (0.25, 0, 251, 251, false),
        // A small part lifts its host one part above its share.
        (0.25, 0, 250, 100, true),
        (0.25, 0, 251, 100, false),
        // The room that the reports leave holds the part exactly, and
        // not one token more: the ceiling is never passed.
        (0.25, 800, 0, 200, true),
        (0.25, 800, 0, 201, false),
        // The others at a quarter of that room, and above it.
        (0.25, 800, 50, 150, true),
        (0.25, 800, 51, 149, false),
        // Half the room: one above the share.
        (0.5, 0, 0, 501, true),
    ];
    let start = Instant::now();
    let told = rows.map(|(share, reports, others, tokens, _)| {
        let (room, tally) = of_a_thousand(share, reports, start);
        if others != 0 {
            room.send(&tally, 0, others, start);
        }
        let used = f64::from(reports) + f64::from(others);
        assert_eq!(room.first(), (used, 1000.0, 1));
        let holds = both(&room.load_limits, sized(tokens));
        (share, reports, others, tokens, holds)
    });
    let owed = rows.map(|(share, reports, others, tokens, holds)| {
        (share, reports, others, tokens, [holds; 2])
    });
    assert_eq!(told, owed, "the booking's answer, then the look's");
}

/// The host's own sends in what the workers hold stand on its side of
/// the first test. The workers hold 400 here. Where 100 of them are the
/// host's, a quarter of the room of 600 less three quarters of those 100
/// leaves its other parts 75: beside 75 a part of 400 holds, and beside
/// 76 it waits. Where 300 of them are the host's, nothing is left: the
/// host stands above its share by its own sends, and every part waits.
#[test]
fn a_hosts_own_sends_in_what_the_workers_hold_stand_beside_its_other_parts() {
    let start = Instant::now();
    let later = start + Duration::from_secs(1);
    // What the report states, the host's send that a restate moved into
    // its worker's part, its sends since, the part, and whether it holds.
    let rows = [
        (300, 100, 75, 400, true),
        (300, 100, 76, 400, false),
        (100, 300, 0, 1, false),
        (100, 300, 0, 600, false),
    ];
    for (reports, own, others, tokens, holds) in rows {
        let (room, tally) = of_a_thousand(0.25, reports, start);
        room.send(&tally, 0, own, later);
        room.admitted.swept(&room.clock, later);
        let sums = &room.load_limits.sums[0];
        assert_eq!(sums.whole_and_sent(), (400.0, 1000.0, f64::from(own)));
        if others != 0 {
            room.send(&tally, 0, others, later);
        }
        assert_eq!(
            both(&room.load_limits, sized(tokens)),
            [holds; 2],
            "{own} of the 400 its own, {others} beside a part of {tokens}"
        );
    }
}

/// Under an entry's own ceiling both tests read that ceiling. The entry
/// of the part's band states four fifths here, so the band reads 800 of
/// the 1,000, and a quarter of that is 200. A part of 201 holds, and so
/// does one of 800. A part of 801 holds nowhere: the room of its band does
/// not take it, and what lies over its band's ceiling stays free. A
/// starved ticket states no band: it reads the load limit's own ceiling,
/// and its part of 801 holds.
#[test]
fn a_part_larger_than_the_share_holds_under_its_bands_own_ceiling() {
    let start = Instant::now();
    // The part's tokens, whether a starved ticket states it, and whether
    // it holds.
    let rows = [
        (201, false, true),
        (800, false, true),
        (801, false, false),
        (801, true, true),
    ];
    for (tokens, starved, holds) in rows {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let entry = BandTerms {
            bands: (-100, -11),
            limit_percent: 80,
            ..BandTerms::default()
        };
        let hold = Hold {
            enforce: true,
            share: 0.25,
            entries: BandEntries::of([entry]),
            ..COUNT_ONLY
        };
        let rule = LoadLimitRule {
            reopen: 0.9,
            ..load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally))
        };
        let room = room_holding(hold, |_| vec![rule], 1);
        room.staffed(&room.loads(&[(0, 0)], start), start);
        let whole = sized(tokens);
        let answers = if starved {
            both(&room.load_limits, whole)
        } else {
            let level = room.load_limits.hold().entries.level_of(-100);
            let part = Under { part: whole, level };
            let looked = room.load_limits.candidate(part, FIRST);
            let booked = room.load_limits.book(part, FIRST);
            if booked {
                room.load_limits.unbook(whole, FIRST);
            }
            [booked, looked]
        };
        assert_eq!(answers, [holds; 2], "{tokens} tokens, starved {starved}");
    }
}

/// No part holds where a smaller one waits, up to the whole ceiling. The
/// first test reads no size of the part, and the second grows with it.
/// At each of four states of the pool the sizes from 1 to 1,000 hold up
/// to one size, and none holds above it.
#[test]
fn no_part_holds_where_a_smaller_one_waits_up_to_the_whole_ceiling() {
    let start = Instant::now();
    // What the report states, the tokens of the host's sends since, and
    // the largest part that holds: nothing in the pool, the others at
    // half the share, and the reports at half the ceiling and at its
    // reopen mark.
    let states = [(0, 0, 1000), (0, 125, 875), (500, 0, 500), (900, 0, 100)];
    for (reports, others, largest) in states {
        let (room, tally) = of_a_thousand(0.25, reports, start);
        if others != 0 {
            room.send(&tally, 0, others, start);
        }
        let holds: Vec<_> = (1..=1000)
            .map(|tokens| both(&room.load_limits, sized(tokens)))
            .collect();
        let held = holds.iter().take_while(|told| **told == [true; 2]).count();
        assert_eq!(held, largest, "{reports} reported, {others} beside");
        let above = &holds[held..];
        assert!(
            above.iter().all(|told| *told == [false; 2]),
            "{reports} reported, {others} beside: a part holds over one that waits"
        );
    }
}

/// Hosts that read one report each place their share and one part more.
/// Each host has load limits of its own here, and nothing else is in the
/// pool. Equal parts are offered to a host until one waits. Four hosts at
/// a quarter place three parts of 100 each, and two hosts at a half place
/// six: 1,200 together, where the room holds 1,000. A part as large as
/// the room is placed once by each host. That is the bound between two
/// reports: the room, and one part for each host.
#[test]
fn hosts_on_one_report_each_place_their_share_and_one_part_more() {
    let start = Instant::now();
    // The hosts, the share of each, a part's tokens, how many parts each
    // host places, and the tokens they place together.
    let rows = [
        (4, 0.25, 100, 3, 1200),
        (2, 0.5, 100, 6, 1200),
        (4, 0.25, 300, 1, 1200),
        (2, 0.5, 300, 2, 1200),
        (4, 0.25, 1000, 1, 4000),
        (2, 0.5, 1000, 1, 2000),
    ];
    for (hosts, share, tokens, each, together) in rows {
        let placed: Vec<u32> = (0..hosts)
            .map(|_| {
                let (room, _tally) = of_a_thousand(share, 0, start);
                let mut placed = 0;
                while room.load_limits.book(sized(tokens), FIRST) {
                    placed += 1;
                }
                placed
            })
            .collect();
        assert_eq!(placed, vec![each; hosts], "parts of {tokens} at {share}");
        assert_eq!(placed.iter().sum::<u32>() * tokens, together);
    }
}

/// Behind the upkeep's restate a host above its share places nothing
/// until its own side stands inside the share again. A host at a quarter
/// places 250 and then a part of 300, and sends both. The restate moves
/// the 550 into what its worker holds, each token the host's own: a
/// quarter of the room of 450 less three quarters of the 550 is below
/// zero, and every part waits. The send of 300 ends. Behind the next
/// restate the worker holds the 250, a quarter of 750 less three quarters
/// of 250 is zero, and one part passes again.
#[test]
fn a_host_above_its_share_places_nothing_until_its_own_side_is_inside_it() {
    let start = Instant::now();
    let sent = start + Duration::from_secs(1);
    let (room, tally) = of_a_thousand(0.25, 0, start);
    for tokens in [250, 300] {
        let part = sized(tokens);
        assert!(room.load_limits.book(part, FIRST), "{tokens} tokens");
        room.send(&tally, 0, tokens, sent);
        room.load_limits.unbook(part, FIRST);
    }
    room.admitted.swept(&room.clock, sent);
    let sums = &room.load_limits.sums[0];
    assert_eq!(sums.whole_and_sent(), (550.0, 1000.0, 550.0));
    assert_eq!(both(&room.load_limits, sized(1)), [false; 2]);
    assert_eq!(both(&room.load_limits, sized(450)), [false; 2]);
    room.end(&tally, 0, 300, sent);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(sums.whole_and_sent(), (250.0, 1000.0, 250.0));
    assert_eq!(both(&room.load_limits, sized(100)), [true; 2]);
    assert!(room.load_limits.book(sized(100), FIRST), "one part passes");
    assert_eq!(
        both(&room.load_limits, sized(1)),
        [false; 2],
        "and no second beside it"
    );
}

/// The look for a request to put out lacks by the booking's two tests, and
/// asks a victim by the larger lack ([`LoadLimits::put_out`]). The report
/// states 800 of the 1,000 here, two listed requests of 100 among them,
/// and the host keeps a quarter. An arrival of 301 lacks 101 of the room:
/// no request of 100 serves, and both stay. An arrival of 201 lacks one
/// token of the room, and nothing of its share: one request goes. The host
/// then sends 60, ten over its quarter of the room. An arrival of 100
/// lacks those ten, though the room takes it: the other request goes.
#[test]
fn an_arrival_asks_a_victim_by_the_larger_of_the_bookings_two_lacks() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // Two entries, the higher first: its bands may put a request out.
    let entries = [(0, 99), (-100, -1)].map(|bands| BandTerms {
        bands,
        ..BandTerms::default()
    });
    let hold = Hold {
        enforce: true,
        share: 0.25,
        entries: BandEntries::of(entries).putting_out([true, false]),
        ..COUNT_ONLY
    };
    let terms = [(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)];
    let rule = LoadLimitRule {
        reopen: 0.9,
        ..load_limit(&terms, 1000.0, Some(&tally))
    };
    let room = room_holding(hold, |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 800)], start), start);
    let list = room.load_limits.put_out_list().expect("a right is stated");
    for _ in 0..2 {
        assert!(list.list(sized(100), FIRST, -50).is_some(), "listed");
    }
    let out = |tokens| room.load_limits.put_out(sized(tokens), FIRST, 0);
    assert_eq!(out(301), None, "101 of the room, and a request frees 100");
    assert_eq!(list.held(), (2, 2));
    assert_eq!(out(201), Some(-50), "one token of the room");
    assert_eq!(list.held(), (2, 1));
    room.send(&tally, 0, 60, start);
    assert_eq!(out(100), Some(-50), "ten over the share's fifty");
    assert_eq!(list.held(), (2, 0));
    assert_eq!(out(100), None, "nobody is listed more");
}

/// Parts that fill the share to its decimal stand inside it. One worker
/// is bounded at 0.6, at 0.1 a token, and its host keeps half of the room:
/// a share of 0.3. Three booked tokens read 0.30000000000000004, a step
/// over that decimal. The share's test is a test of a bound, so the three
/// stand inside the share, and a fourth part holds: a host stands above
/// its share by one part. Beside four the fifth waits, though the room
/// takes it.
#[test]
fn parts_that_fill_the_share_to_its_decimal_stand_inside_it() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        enforce: true,
        share: 0.5,
        ..COUNT_ONLY
    };
    let rule = load_limit(&[(CostTerm::SentTokens, 0.1)], 0.6, Some(&tally));
    let room = room_holding(hold, |_| vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let load_limits = &room.load_limits;
    for part in 1..=3 {
        assert!(load_limits.book(sized(1), FIRST), "inside it: {part}");
    }
    assert_eq!(both(load_limits, sized(1)), [true; 2], "one part above it");
    assert!(load_limits.book(sized(1), FIRST), "the fourth");
    assert_eq!(both(load_limits, sized(1)), [false; 2], "the fifth waits");
}

/// A room of one worker under a hold of two entries, the higher first:
/// its bands may put a request out. The worker is bounded by `rule`, and
/// its report states `reports` at `start`.
fn putting_out(rule: LoadLimitRule, reports: i32, start: Instant) -> Room {
    putting_out_under(vec![rule], reports, start)
}

/// [`putting_out`], the worker bounded by each load limit of `rules`.
fn putting_out_under(rules: Vec<LoadLimitRule>, reports: i32, start: Instant) -> Room {
    let entries = [(0, 99), (-100, -1)].map(|bands| BandTerms {
        bands,
        ..BandTerms::default()
    });
    let hold = Hold {
        enforce: true,
        entries: BandEntries::of(entries).putting_out([true, false]),
        ..COUNT_ONLY
    };
    let room = room_holding(hold, |_| rules, 1);
    room.staffed(&room.loads(&[(0, reports)], start), start);
    room
}

/// A load limit of the plan's one pool that reads the tokens left to
/// prefill alone, at 1 a token, each worker holding `capacity`. Its count
/// of sends keeps a floor of one token, so a part of its admission states
/// those tokens ([`LoadLimits::sized`]).
fn reading_left(capacity: f64) -> LoadLimitRule {
    let settings = SentSettings {
        uncached_floor: Some(1),
        ..SentSettings::default()
    };
    LoadLimitRule {
        uncached: 1.0,
        left: Some(Arc::new(DispatchCredit::new(settings))),
        ..load_limit(&[], capacity, None)
    }
}

/// An arrival puts out a request of any size whose end empties the load
/// limit. One worker is bounded at 1, and a part of 1,073,741,824 tokens
/// adds two to the 41st at 2,048 a token, and two to the 53rd at
/// 8,388,608: over the whole ceiling, so it books on the empty load
/// limit. An arrival of that size lacks the whole use. The listed request
/// leaves the counts in whole numbers, so the load limit reads empty
/// behind its end, at either size. As a size beside the ceiling, a slack
/// of the two sizes together passed that request over at the first, and
/// the second took the ceiling's 1 in its own rounding.
#[test]
fn an_arrival_puts_out_a_request_whose_size_dwarfs_the_ceiling() {
    for weight in [2048.0, 8_388_608.0] {
        let start = Instant::now();
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = load_limit(&[(CostTerm::SentTokens, weight)], 1.0, Some(&tally));
        let room = putting_out(rule, 0, start);
        let large = sized(1 << 30);
        assert!(room.load_limits.book(large, FIRST), "{weight}: empty");
        let list = room.load_limits.put_out_list().expect("a right is stated");
        assert!(list.list(large, FIRST, -50).is_some(), "{weight}: listed");
        let out = room.load_limits.put_out(large, FIRST, 0);
        assert_eq!(out, Some(-50), "{weight}: its end empties the load limit");
        assert_eq!(list.held(), (1, 0), "{weight}");
    }
}

/// A request put out leaves the counts ahead of the load limit's terms.
/// One worker is bounded at 0.2 and reopens at 0.18, at 0.1 a token. One
/// token is booked, and a listed request of 40,960 tokens beside it: over
/// the whole ceiling, it booked under the mark. An arrival of one token
/// lacks room. The end of the listed request leaves two tokens with it,
/// which read 0.2: the ceiling to the digit, as the booking behind that
/// end reads them. As sizes, the use with the arrival read
/// 4096.200000000001 against 4096.2 on the ceiling's side, and the one
/// request that serves was passed over.
#[test]
fn a_request_put_out_leaves_the_counts_ahead_of_the_terms() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 0.9,
        ..load_limit(&[(CostTerm::SentTokens, 0.1)], 0.2, Some(&tally))
    };
    let room = putting_out(rule, 0, start);
    assert!(room.load_limits.book(sized(1), FIRST), "one token");
    let large = sized(40_960);
    assert!(room.load_limits.book(large, FIRST), "under its mark");
    let list = room.load_limits.put_out_list().expect("a right is stated");
    assert!(list.list(large, FIRST, -50).is_some(), "listed");
    let out = room.load_limits.put_out(sized(1), FIRST, 0);
    assert_eq!(out, Some(-50), "its end leaves 0.2 of 0.2");
    assert_eq!(list.held(), (1, 0));
    // The end of the request put out, and the booking that takes its room.
    room.load_limits.unbook(large, FIRST);
    let handed = room.load_limits.book_handed(sized(1), FIRST);
    assert!(handed, "the booking reads what the look read");
}

/// A load limit that gives the tokens left to prefill no weight asks none
/// of a request put out. Beside a load limit that reads those tokens a
/// listed request states them, and the look keeps no count of them for
/// the first load limit. Asked for them there, no request stood whole in
/// its counts: each stood beside the bound as a size, and the two that
/// the counts give up in whole numbers were passed over. They are the
/// request of 40,960 tokens under 0.2 at 0.1 a token, beside one booked
/// token, and the request of two to the 53rd under a ceiling of 1.
#[test]
fn a_load_limit_that_weighs_no_tokens_left_asks_none_of_a_request_put_out() {
    // A token's weight, the ceiling and its reopen mark, the tokens booked
    // ahead, and the tokens of the listed request and of the arrival.
    let rows = [
        (0.1, 0.2, 0.9, 1, 40_960, 1),
        (8_388_608.0, 1.0, 0.5, 0, 1 << 30, 1 << 30),
    ];
    for (weight, ceiling, reopen, ahead, listed, arrival) in rows {
        let start = Instant::now();
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let tokens = LoadLimitRule {
            reopen,
            ..load_limit(&[(CostTerm::SentTokens, weight)], ceiling, Some(&tally))
        };
        let room = putting_out_under(vec![tokens, reading_left(1e12)], 0, start);
        let load_limits = &room.load_limits;
        assert!(load_limits.sized(), "{weight}: the second reads them");
        if ahead > 0 {
            assert!(load_limits.book(Left(sized(ahead)), FIRST), "{weight}");
        }
        let large = sized(listed);
        assert!(load_limits.book(Left(large), FIRST), "{weight}: its mark");
        let list = load_limits.put_out_list().expect("a right is stated");
        assert!(list.list(large, FIRST, -50).is_some(), "{weight}: listed");
        let out = load_limits.put_out(sized(arrival), FIRST, 0);
        assert_eq!(out, Some(-50), "{weight}: the counts hold it whole");
        assert_eq!(list.held(), (1, 0), "{weight}");
    }
}

/// A listed request that no count holds stands beside each bound. A
/// restate read its send, so its part stands in what the workers hold,
/// and the host's counts never held it. One worker is bounded at 1, and
/// its report states 1,073,741,824 requests at 2,048 each: two to the
/// 41st. A listed request of as many tokens, at 2,048 a token, is that
/// use, and an arrival of that size lacks all of it. No count gives up
/// anything for the listed request: its size stands beside the ceiling
/// and beside the reopen mark as it is, with no slack, and the one
/// request serves. Beside one request more in the report, 2,048 stay
/// behind its end, over the ceiling, and nobody goes.
///
/// At 8,388,608 each the use is two to the 53rd, where the step of a
/// double is 2: no ceiling of 1 stands beside that size, and a second
/// request of 0.9 in the report would read as nothing. The look puts
/// nobody out there. A request that went for nothing is the worse error.
#[test]
fn a_listed_request_that_no_count_holds_stands_beside_each_bound() {
    const MANY: u32 = 1 << 30;
    let reports = i32::try_from(MANY).expect("under two to the 31st");
    // The weight, the requests that the report states, and who goes.
    let rows = [
        (2048.0, reports, Some(-50)),
        (2048.0, reports + 1, None),
        (8_388_608.0, reports, None),
    ];
    for (weight, stated, goes) in rows {
        let start = Instant::now();
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let terms = [(QUEUED, weight), (CostTerm::SentTokens, weight)];
        let rule = load_limit(&terms, 1.0, Some(&tally));
        let room = putting_out(rule, stated, start);
        let list = room.load_limits.put_out_list().expect("a right is stated");
        assert!(list.list(sized(MANY), FIRST, -50).is_some(), "{weight}");
        let out = room.load_limits.put_out(sized(MANY), FIRST, 0);
        assert_eq!(out, goes, "{weight} each, {stated} in the report");
        let live = usize::from(goes.is_none());
        assert_eq!(list.held(), (1, live), "{weight} each, {stated}");
    }
}

/// A request put out takes no part of another request out of the counts.
/// One worker is bounded at 0.3, at 0.1 a token and at 0.1 a request in
/// its queue. Two tokens are booked, and the worker's report then states
/// 40,964 in its queue: a listed request that the counts never held. An
/// arrival of one token lacks room, and the end of the listed request
/// leaves three tokens: 0.3, the ceiling to the digit. The counts do not
/// hold that request whole, so they give up nothing for it: its whole
/// size stands beside the ceiling, where the worker's part reads it too.
/// With the two booked tokens counted toward it, 4096.500000000001 stood
/// against 4096.5, and the one request that serves was passed over.
#[test]
fn a_request_put_out_takes_no_part_of_another_out_of_the_counts() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 0.1), (CostTerm::SentTokens, 0.1)];
    let rule = load_limit(&terms, 0.3, Some(&tally));
    let room = putting_out(rule, 0, start);
    for token in 1..=2 {
        assert!(room.load_limits.book(sized(1), FIRST), "token {token}");
    }
    // The report that states the listed request's send.
    let later = start + Duration::from_secs(1);
    let stated = room.loads(&[(0, 40_964)], later);
    room.admitted.reported(&stated, &room.clock, later);
    let list = room.load_limits.put_out_list().expect("a right is stated");
    assert!(list.list(sized(40_964), FIRST, -50).is_some(), "listed");
    let out = room.load_limits.put_out(sized(1), FIRST, 0);
    assert_eq!(out, Some(-50), "its end leaves 0.3 of 0.3");
    assert_eq!(list.held(), (1, 0));
}

/// A booking reads the share as its look reads it. One worker is bounded
/// at 999,999 tokens, and its host keeps 1.000001 millionths of that
/// room: a hair under one token. One booked token stands over it, so a
/// part of 32,768 tokens waits at its look. Its booking puts the part
/// among the tried ones, and the part leaves their counts in whole
/// numbers: the share's test reads the one token again, and the booking
/// waits too. With the part's size on both sides of that test, the
/// share's side read 32,769 to the last digit of a double, and the
/// booking passed what the look refused.
#[test]
fn a_booking_reads_the_share_as_its_look_reads_it() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        enforce: true,
        share: 1.000_001e-6,
        ..COUNT_ONLY
    };
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 999_999.0, Some(&tally));
    let room = room_holding(hold, |_| vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let load_limits = &room.load_limits;
    assert!(
        load_limits.book(sized(1), FIRST),
        "one part above its share"
    );
    let large = sized(32_768);
    assert_eq!(both(load_limits, large), [false; 2], "one token is over it");
}
