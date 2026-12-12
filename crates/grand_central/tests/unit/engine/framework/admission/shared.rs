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
    between, load_limit, look::putting_out, request, room_holding, Admitted, BandEntries, Hold,
    LoadLimitRule, LoadLimits, Part, Room, BETWEEN, COUNT_ONLY, FIRST, QUEUED,
};
use crate::{
    document::spec::QueuePreemptible,
    engine::framework::admission::{booked::Under, put_out::Carried, BandTerms},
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

/// The third word holds every `sent.` metric of the use: a send's request
/// and its tokens, each by its multiplier, and the send of a pick that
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
        "each metric of both counts is the host's own"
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
        reopen: 90,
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

/// Under an entry's reserve both tests read the band's own ceiling. A
/// reserve of a fifth lies over the part's band here, so the band reads
/// 800 of the 1,000, and a quarter of that is 200. A part of 201 holds,
/// and so does one of 800. A part of 801 holds nowhere: the room of its
/// band does not take it, and the reserve over the band stays free. A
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
            bands: (-10, -1),
            reserved_share: 0.2,
            ..BandTerms::default()
        };
        let hold = Hold {
            enforce: true,
            share: 0.25,
            entries: BandEntries::of([entry]),
            ..COUNT_ONLY
        };
        let rule = LoadLimitRule {
            reopen: 90,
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
    // Two entries, the higher first: its bands may put a request out, and
    // the lower one lets its requests be put out ahead of their first byte.
    let entries = [(0, 99), (-100, -1)].map(|bands| BandTerms {
        bands,
        ..BandTerms::default()
    });
    let words = [
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ];
    let hold = Hold {
        enforce: true,
        share: 0.25,
        entries: BandEntries::of(entries).putting_out(words),
        ..COUNT_ONLY
    };
    let terms = [(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)];
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&terms, 1000.0, Some(&tally))
    };
    let room = room_holding(hold, |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 800)], start), start);
    let list = room.load_limits.put_out_list().expect("a right is stated");
    for _ in 0..2 {
        assert!(
            list.list(sized(100), FIRST, -50, Carried::default())
                .is_some(),
            "listed"
        );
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

/// Three tokens at 0.1 read a step over a share of 0.3; a bound's test keeps them inside it.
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

/// The slack is the ceiling's own; one of both sizes together was 2 and passed the request over.
#[test]
fn an_arrival_puts_out_a_request_whose_size_dwarfs_the_ceiling() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 2048.0)], 1.0, Some(&tally));
    let room = room_holding(putting_out(), |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let large = sized(1 << 30);
    assert!(room.load_limits.book(large, FIRST), "an empty load limit");
    let list = room.load_limits.put_out_list().expect("a right is stated");
    assert!(
        list.list(large, FIRST, -50, Carried::default()).is_some(),
        "listed"
    );
    let out = room.load_limits.put_out(large, FIRST, 0);
    assert_eq!(out, Some(-50), "its end empties the load limit");
    assert_eq!(list.held(), (1, 0));
}

/// A victim's size cannot change whether the remaining report and the arrival fit.
#[test]
fn an_arrival_puts_nobody_out_whose_end_leaves_it_no_room() {
    let cases = [
        (99.000_000_01, 40_960, None),
        (99.0, 40_960, Some(-50)),
        (99.000_000_01, 1 << 27, None),
        (99.0, 1 << 27, Some(-50)),
    ];
    for (weight, tokens, out) in cases {
        for sent in [false, true] {
            let start = Instant::now();
            let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
            let terms = [(QUEUED, weight), (CostTerm::SentTokens, 1.0)];
            let rule = load_limit(&terms, 100.0, Some(&tally));
            let room = room_holding(putting_out(), |_| vec![rule], 1);
            room.staffed(&room.loads(&[(0, 0)], start), start);
            let large = sized(tokens);
            assert!(room.load_limits.book(large, FIRST), "an empty load limit");
            let list = room.load_limits.put_out_list().expect("a right is stated");
            let listed = list
                .list(large, FIRST, -50, Carried::default())
                .expect("listed");
            let at = start + Duration::from_secs(1);
            let dispatch = at + Duration::from_secs(1);
            if sent {
                room.send(&tally, 0, tokens, dispatch);
                room.load_limits.unbook(large, FIRST);
                room.load_limits.sent_listed(&listed, Side::Single, Some(0));
            }
            room.admitted
                .reported(&room.loads(&[(0, 1)], at), &room.clock, dispatch);
            let put_out = room.load_limits.put_out(sized(1), FIRST, 0);
            assert_eq!(
                put_out, out,
                "the queue's request at {weight}, {tokens} tokens, sent {sent}"
            );
            if sent {
                room.end(&tally, 0, tokens, dispatch);
                room.admitted.swept(&room.clock, dispatch);
            } else {
                room.load_limits.unbook(large, FIRST);
            }
            assert_eq!(room.load_limits.book_handed(sized(1), FIRST), out.is_some());
        }
    }
}

#[test]
fn a_victims_tokens_leave_the_restate_before_the_remaining_token_is_weighed() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 0.1)], 0.2, Some(&tally));
    let room = room_holding(putting_out(), |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let limits = &room.load_limits;
    let list = limits.put_out_list().expect("a right is stated");
    let sent = start + Duration::from_secs(1);
    let tokens = 1 << 24;
    let large = sized(tokens);
    let listed = list
        .list(large, FIRST, -50, Carried::default())
        .expect("listed");
    room.send(&tally, 0, tokens, sent);
    limits.sent_listed(&listed, Side::Single, Some(0));
    room.send(&tally, 0, 1, sent);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(limits.put_out(sized(1), FIRST, 0), Some(-50));
    room.end(&tally, 0, tokens, sent);
    room.admitted.swept(&room.clock, sent);
    assert!(limits.book_handed(sized(1), FIRST));
    assert_eq!(room.first(), (0.2, 0.2, 1));
}

/// The booking reads the numbers that its look read.
#[test]
fn a_host_over_its_share_books_no_part_that_its_look_refuses() {
    for a_token in [1.000_000_01, 1.000_000_000_002] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let hold = Hold {
            enforce: true,
            share: 0.000_01,
            ..COUNT_ONLY
        };
        let terms = [(CostTerm::SentTokens, a_token)];
        let rule = load_limit(&terms, 100_000.0, Some(&tally));
        let room = room_holding(hold, |_| vec![rule], 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0)], start), start);
        let load_limits = &room.load_limits;
        assert!(load_limits.book(sized(1), FIRST), "{a_token}: one part");
        let second = both(load_limits, sized(40_960));
        assert_eq!(second, [false; 2], "{a_token}: and no second");
    }
}
