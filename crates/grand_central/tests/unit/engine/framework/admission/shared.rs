//! The cases of a host's share of a load limit: the share stands on each
//! worker by itself. A load limit keeps the host's own sends in what a
//! worker holds apart, and they stay on the host's side of the share's rule
//! across that worker's restate.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::worker::WorkerStatus;

use super::{
    load_limit, request, room_holding, Admitted, BandEntries, Hold, LoadLimitRule, LoadLimits,
    Part, Room, COUNT_ONLY, FIRST, QUEUED,
};
use crate::{
    engine::framework::admission::{booked::Under, BandTerms},
    stages::cost_terms::CostTerm,
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::{Lease, Side},
    },
};

impl Room {
    /// The end of one send of `tokens` tokens to `worker`, made at `sent`,
    /// told to `tally` as the engine tells a request's end to a count.
    pub(super) fn end(&self, tally: &DispatchCredit, worker: usize, tokens: u32, sent: Instant) {
        let lease = Lease {
            issued_micros: self.clock.micros(sent),
            tokens,
            ..Lease::default()
        };
        tally.send_ended(0, (self.ids[worker], 0), &lease, Side::Single, 0);
    }

    /// What the room's first load limit held of `worker` at that worker's
    /// last restate: its load with the host's own sends in it, and what
    /// the worker can hold.
    fn stated(&self, worker: usize) -> ((f64, f64), f64) {
        let picked = (self.ids[worker], 0);
        let member = self.admitted.member_of(&self.load_limits, 0, picked);
        let (member, _) = member.expect("a worker that the load limit counts");
        member.stated[0].read()
    }

    /// One request of `tokens` tokens takes its turn and is sent to
    /// `worker` at `at`, as a placing call does: whether the turn stood.
    /// A request that does not pass is sent nowhere.
    pub(super) fn placed(
        &self,
        tally: &DispatchCredit,
        worker: usize,
        tokens: u32,
        at: Instant,
    ) -> bool {
        let passes = self.load_limits.book(sized(tokens), FIRST);
        if passes {
            self.send(tally, worker, tokens, at);
            self.load_limits.unbook(FIRST);
        }
        passes
    }
}

/// A room of two workers, twelve each, under a host that keeps `share`
/// of a load limit. Its load limit reads the workers' queues and this
/// host's sends, with the count the load limit reads. Its list was asked
/// at `start`, under reports that state nothing.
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

/// A restate states the host's own sends beside what its worker holds: a
/// send is added since until its worker's restate, and is in what that
/// worker holds from there, where the load limit keeps it apart. A report
/// that states a worker's sends makes them the report's, on that worker
/// alone.
#[test]
fn a_restate_states_the_hosts_own_sends_beside_what_its_workers_hold() {
    let start = Instant::now();
    let (room, tally) = sharing(0.25, start);
    let nothing = ((0.0, 0.0), 12.0);
    assert_eq!([room.stated(0), room.stated(1)], [nothing; 2]);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 0, sent);
    room.send(&tally, 0, 0, sent);
    room.send(&tally, 1, 0, sent);
    assert_eq!(
        [room.stated(0), room.stated(1)],
        [nothing; 2],
        "a send is added since, until its worker's restate"
    );
    assert_eq!(room.first(), (3.0, 24.0, 2));
    room.admitted.swept(&room.clock, sent);
    assert_eq!(
        [room.stated(0), room.stated(1)],
        [((2.0, 2.0), 12.0), ((1.0, 1.0), 12.0)],
        "each worker holds its own sends, each the host's own"
    );
    // The first worker's report states its two sends.
    let later = sent + Duration::from_secs(1);
    let loads = room.loads(&[(0, 2)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(
        [room.stated(0), room.stated(1)],
        [((2.0, 0.0), 12.0), ((1.0, 1.0), 12.0)],
        "the report holds two, and one send of the host's is out on the other worker"
    );
}

/// The host's own sends hold every `sent.` term of the use: a send's
/// request and its tokens, each by its coefficient, and the send of a pick
/// that a sessions rule keeps from the profile, which the admissions' own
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
        room.stated(0),
        ((202.0, 202.0), 1000.0),
        "each term of both counts is the host's own"
    );
}

/// The share's rule across a restate, on each worker. A quarter of a
/// worker's twelve is three requests: the host places three on each of
/// the two workers, and no seventh. A restate moves them from what the
/// host added since into what each worker holds, where they are the
/// host's own still: no request passes behind it. A send that ends gives
/// its share back at its worker's next restate, and on that worker alone.
/// A report that states the sends leaves the host its share of the room
/// that is left on each worker: a quarter of nine is 2.25, so two stand
/// inside it and the third reaches it.
#[test]
fn a_hosts_sends_stay_on_its_side_of_the_share_across_a_restate() {
    let start = Instant::now();
    let (room, tally) = sharing(0.25, start);
    let part = Part::of(&request(-100));
    let sent = start + Duration::from_secs(1);
    for at in 0..6 {
        assert!(
            room.placed(&tally, at % 2, 0, sent),
            "{at} of the share's three on each worker"
        );
    }
    assert!(
        !room.load_limits.book(part, FIRST),
        "six are out, the share's three on each worker"
    );
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first(), (6.0, 24.0, 2));
    assert_eq!(
        [room.stated(0), room.stated(1)],
        [((3.0, 3.0), 12.0); 2],
        "the six are the host's own behind the restate"
    );
    assert!(
        !room.load_limits.book(part, FIRST),
        "and no worker has room"
    );
    assert!(
        !room.load_limits.candidate(part),
        "and a look says what the turn says"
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
    assert_eq!(room.stated(0), ((1.0, 1.0), 12.0));
    // A quarter of the first worker's eleven, less three quarters of the
    // one that is out, is two: the worker takes two more, and no third.
    // The second worker stands at its share all along.
    for at in 0..2 {
        assert!(
            room.placed(&tally, 0, 0, sent),
            "{at} of the two given back"
        );
    }
    assert!(!room.load_limits.book(part, FIRST), "and no third");
    // Each worker's report states its sends: three requests wait on each.
    let later = sent + Duration::from_secs(1);
    let loads = room.loads(&[(0, 3), (1, 3)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(
        [room.stated(0), room.stated(1)],
        [((3.0, 0.0), 12.0); 2],
        "the reports hold the six, and none of the host's is out"
    );
    // A quarter of a worker's nine is 2.25: two requests stand inside it,
    // and the third reaches it.
    for at in 0..6 {
        assert!(
            room.placed(&tally, at % 2, 0, later),
            "{at} of a quarter of nine on each worker"
        );
    }
    assert!(!room.load_limits.book(part, FIRST), "and no seventh");
}

/// At the whole share a worker is judged by what it holds and its own
/// mark alone: the host's own sends in what a worker holds take nothing
/// more from that worker's room than themselves.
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
    assert_eq!([room.stated(0), room.stated(1)], [((3.0, 3.0), 12.0); 2]);
    for at in 0..18 {
        assert!(
            room.placed(&tally, at % 2, 0, sent),
            "{at} of the nine left on each worker"
        );
    }
    assert!(
        !room.load_limits.book(part, FIRST),
        "each worker is at its mark"
    );
}

/// A worker that the load limit counts no more takes its own sends out of
/// what the load limit holds, and a load limit that counts nobody holds
/// nothing and has no worker with room.
#[test]
fn a_worker_that_is_counted_no_more_takes_its_own_sends_with_it() {
    let start = Instant::now();
    let (room, tally) = sharing(0.25, start);
    let part = Part::of(&request(-100));
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 0, sent);
    room.send(&tally, 0, 0, sent);
    room.send(&tally, 1, 0, sent);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first(), (3.0, 24.0, 2));
    assert_eq!(
        [room.stated(0), room.stated(1)],
        [((2.0, 2.0), 12.0), ((1.0, 1.0), 12.0)]
    );
    room.workers[0].set_status(WorkerStatus::NotReady);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first(), (1.0, 12.0, 1));
    assert_eq!(room.stated(1), ((1.0, 1.0), 12.0));
    room.workers[1].set_status(WorkerStatus::NotReady);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first(), (0.0, 0.0, 0));
    assert!(
        !room.load_limits.book(part, FIRST),
        "a worker that no load limit counts has room for nobody"
    );
}

/// A room of one worker whose load limit holds 1,000 and reopens at 900,
/// under a host that keeps `share` of it. The load limit reads the
/// worker's queue and the tokens of this host's sends. The worker's report
/// states `reports` at `start`.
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

/// What the two roads say of a request of the top level now: the turn,
/// which counts itself and is judged behind its count, and the look, which
/// writes no count. A turn that stands is given back.
fn both(load_limits: &LoadLimits) -> [bool; 2] {
    let part = sized(1);
    let looked = load_limits.candidate(part);
    let booked = load_limits.book(part, FIRST);
    if booked {
        load_limits.unbook(FIRST);
    }
    [booked, looked]
}

/// The host's own sends in what a worker holds stand on its side of the
/// share's rule. The worker holds 400 here. Where 100 of them are the
/// host's, a quarter of the room of 600 less three quarters of those 100
/// leaves its other sends 75: beside 74 a request passes, and the send
/// that makes 75 reaches the bound. Where 300 of them are the host's,
/// nothing is left: the host stands above its share by its own sends, and
/// every request waits.
#[test]
fn a_hosts_own_sends_in_what_the_workers_hold_stand_beside_its_other_parts() {
    let start = Instant::now();
    let later = start + Duration::from_secs(1);
    // What the report states, the host's send that a restate moved into
    // what its worker holds, its sends since, and whether a request passes.
    let rows = [
        (300, 100, 0, true),
        (300, 100, 74, true),
        (300, 100, 75, false),
        (100, 300, 0, false),
    ];
    for (reports, own, others, passes) in rows {
        let (room, tally) = of_a_thousand(0.25, reports, start);
        room.send(&tally, 0, own, later);
        room.admitted.swept(&room.clock, later);
        assert_eq!(room.stated(0), ((400.0, f64::from(own)), 1000.0));
        if others != 0 {
            room.send(&tally, 0, others, later);
        }
        assert_eq!(
            both(&room.load_limits),
            [passes; 2],
            "{own} of the 400 its own, {others} beside them"
        );
    }
}

/// Under an entry's reserve the share's rule reads the band's own mark. A
/// reserve of a fifth lies over the request's band here, so the band reads
/// 800 of the worker's 1,000, and a quarter of that is 200: beside 199 of
/// the host's a request of the band passes, and at 200 it waits. A starved
/// ticket states no band: it reads the load limit's own mark, a quarter of
/// which is 250, and passes beside the 200.
#[test]
fn a_part_larger_than_the_share_holds_under_its_bands_own_ceiling() {
    let start = Instant::now();
    // The tokens of the host's sends, whether a starved ticket asks, and
    // whether its request passes.
    let rows = [
        (199, false, true),
        (200, false, false),
        (200, true, true),
        (250, true, false),
    ];
    for (others, starved, passes) in rows {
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
        room.send(&tally, 0, others, start);
        let answers = if starved {
            both(&room.load_limits)
        } else {
            let level = room.load_limits.hold().entries.level_of(-100);
            let part = Under {
                part: sized(1),
                level,
            };
            let looked = room.load_limits.candidate(part);
            let booked = room.load_limits.book(part, FIRST);
            if booked {
                room.load_limits.unbook(FIRST);
            }
            [booked, looked]
        };
        assert_eq!(
            answers, [passes; 2],
            "{others} of the host's, starved {starved}"
        );
    }
}

/// Hosts that read one report each place up to their share of a worker,
/// and the request that reaches it. Each host has load limits of its own
/// here, and nothing else is on the worker. Equal requests are placed by a
/// host until one waits. Four hosts at a quarter place three requests of
/// 100 each: 1,200 together, where the worker holds 1,000. Two hosts at a
/// half place five each. A request as large as the worker is placed once
/// by each host. That is the bound between two reports: each host's share,
/// and the one request that reaches it.
#[test]
fn hosts_on_one_report_each_place_their_share_and_one_part_more() {
    let start = Instant::now();
    // The hosts, the share of each, a request's tokens, how many requests
    // each host places, and the tokens they place together.
    let rows = [
        (4, 0.25, 100, 3, 1200),
        (2, 0.5, 100, 5, 1000),
        (4, 0.25, 300, 1, 1200),
        (2, 0.5, 300, 2, 1200),
        (4, 0.25, 1000, 1, 4000),
        (2, 0.5, 1000, 1, 2000),
    ];
    for (hosts, share, tokens, each, together) in rows {
        let placed: Vec<u32> = (0..hosts)
            .map(|_| {
                let (room, tally) = of_a_thousand(share, 0, start);
                let mut placed = 0;
                while room.placed(&tally, 0, tokens, start) {
                    placed += 1;
                }
                placed
            })
            .collect();
        assert_eq!(placed, vec![each; hosts], "requests of {tokens} at {share}");
        assert_eq!(placed.iter().sum::<u32>() * tokens, together);
    }
}

/// Behind the upkeep's restate a host above its share places nothing
/// until its own side stands inside the share again. A host at a quarter
/// places 150 and then a request of 300, which reaches its share, and
/// sends both. The restate moves the 450 into what its worker holds, each
/// token the host's own: a quarter of the room of 550 less three quarters
/// of the 450 is below zero, and every request waits. The send of 300
/// ends. Behind the next restate the worker holds the 150, and a quarter
/// of 850 less three quarters of 150 is 100: one request of 100 passes
/// again, and reaches it.
#[test]
fn a_host_above_its_share_places_nothing_until_its_own_side_is_inside_it() {
    let start = Instant::now();
    let sent = start + Duration::from_secs(1);
    let (room, tally) = of_a_thousand(0.25, 0, start);
    for tokens in [150, 300] {
        assert!(room.placed(&tally, 0, tokens, sent), "{tokens} tokens");
    }
    assert_eq!(both(&room.load_limits), [false; 2], "450 are out");
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.stated(0), ((450.0, 450.0), 1000.0));
    assert_eq!(both(&room.load_limits), [false; 2]);
    room.end(&tally, 0, 300, sent);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.stated(0), ((150.0, 150.0), 1000.0));
    assert_eq!(both(&room.load_limits), [true; 2]);
    assert!(room.placed(&tally, 0, 100, sent), "one request passes");
    assert_eq!(
        both(&room.load_limits),
        [false; 2],
        "and no second behind it"
    );
}
