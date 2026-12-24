use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::worker::WorkerStatus;

use super::{
    load_limit, look::putting_out, request, room_holding, Admitted, BandEntries, Hold,
    LoadLimitRule, LoadLimits, Part, Room, COUNT_ONLY, FIRST, QUEUED,
};
use crate::{
    engine::{
        decision::Target,
        framework::admission::{
            booked::{Key, Under},
            put_out::{Carried, Listed},
            BandTerms,
        },
    },
    stages::cost_terms::CostTerm,
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::{Lease, Side},
    },
};

impl Room {
    pub(super) fn end(&self, tally: &DispatchCredit, worker: usize, tokens: u32, sent: Instant) {
        let lease = Lease {
            issued_micros: self.clock.micros(sent),
            tokens,
            ..Lease::default()
        };
        tally.send_ended(0, (self.ids[worker], 0), &lease, Side::Single, 0);
    }

    fn stated(&self, worker: usize) -> ((f64, f64), f64) {
        let picked = (self.ids[worker], 0);
        let member = self.admitted.member_of(&self.load_limits, 0, picked);
        let member = member.expect("a worker that the load limit counts");
        member.load.stated[0].read()
    }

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
    let later = sent + Duration::from_secs(1);
    let loads = room.loads_each(&[(0, 2, later), (1, 0, start)]);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(
        [room.stated(0), room.stated(1)],
        [((2.0, 0.0), 12.0), ((1.0, 1.0), 12.0)],
        "the report holds two, and one send of the host's is out on the other worker"
    );
}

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
    room.end(&tally, 0, 0, sent);
    room.end(&tally, 0, 0, sent);
    assert!(
        !room.load_limits.book(part, FIRST),
        "an end moves no load limit"
    );
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first(), (4.0, 24.0, 2));
    assert_eq!(room.stated(0), ((1.0, 1.0), 12.0));
    for at in 0..2 {
        assert!(
            room.placed(&tally, 0, 0, sent),
            "{at} of the two given back"
        );
    }
    assert!(!room.load_limits.book(part, FIRST), "and no third");
    let later = sent + Duration::from_secs(1);
    let loads = room.loads(&[(0, 3), (1, 3)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(
        [room.stated(0), room.stated(1)],
        [((3.0, 0.0), 12.0); 2],
        "the reports hold the six, and none of the host's is out"
    );
    // A quarter of a worker's nine is 2.25: two requests stand inside it, and the third reaches it.
    for at in 0..6 {
        assert!(
            room.placed(&tally, at % 2, 0, later),
            "{at} of a quarter of nine on each worker"
        );
    }
    assert!(!room.load_limits.book(part, FIRST), "and no seventh");
}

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

const fn sized(tokens: u32) -> Part {
    Part {
        tokens,
        uncached: 0,
        output: 0,
    }
}

fn both(load_limits: &LoadLimits) -> [bool; 2] {
    let part = sized(1);
    let looked = load_limits.candidate(part);
    let booked = load_limits.book(part, FIRST);
    if booked {
        load_limits.unbook(FIRST);
    }
    [booked, looked]
}

#[test]
fn a_hosts_own_sends_in_what_the_workers_hold_stand_beside_its_other_parts() {
    let start = Instant::now();
    let later = start + Duration::from_secs(1);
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

#[test]
fn a_part_larger_than_the_share_holds_under_its_bands_own_ceiling() {
    let start = Instant::now();
    let rows = [
        (199, false, true),
        (200, false, false),
        (200, true, true),
        (250, true, false),
    ];
    for (others, starved, passes) in rows {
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

#[test]
fn hosts_on_one_report_each_place_their_share_and_one_part_more() {
    let start = Instant::now();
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

fn listed(room: &Room, part: Part) -> Arc<Listed> {
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    room.admitted
        .list_placed(
            &room.load_limits,
            (part, FIRST, -50),
            &target,
            None,
            Carried::default(),
        )
        .expect("listed")
}

#[test]
fn an_end_must_bring_the_host_back_to_its_share_of_the_reopen_mark() {
    for (other, out) in [(26, None), (25, Some(-50))] {
        let start = Instant::now();
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let hold = Hold {
            share: 0.25,
            ..putting_out()
        };
        let terms = [(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)];
        let rule = LoadLimitRule {
            reopen: 90,
            ..load_limit(&terms, 1000.0, Some(&tally))
        };
        let room = room_holding(hold, |_| vec![rule], 1);
        room.staffed(&room.loads(&[(0, 800)], start), start);
        assert!(room.pick(1, 0, sized(other)));
        assert!(room.pick(2, 0, sized(100)));
        let victim = listed(&room, sized(100));
        assert_eq!(
            room.load_limits.put_out(0, None),
            out,
            "200 and {other} of 225"
        );
        assert_eq!(victim.sent_none(), out.is_some());
    }
}

#[test]
fn the_token_that_reaches_a_decimal_share_closes_the_worker() {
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
    for part in 1..=3 {
        assert_eq!(both(&room.load_limits), [true; 2], "before part {part}");
        assert!(room.pick(part, 0, sized(1)));
    }
    assert_eq!(both(&room.load_limits), [false; 2], "the fourth waits");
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
    assert!(room.pick(1, 0, large));
    let list = room.load_limits.put_out_list().expect("a right is stated");
    let _victim = listed(&room, large);
    let out = room.load_limits.put_out(0, None);
    assert_eq!(out, Some(-50), "its end empties the load limit");
    assert_eq!(list.held(), (1, 0));
}

/// A victim's size cannot change whether the remaining report reaches the reopen mark.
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
            let rule = LoadLimitRule {
                reopen: 99,
                ..load_limit(&terms, 100.0, Some(&tally))
            };
            let room = room_holding(putting_out(), |_| vec![rule], 1);
            room.staffed(&room.loads(&[(0, 0)], start), start);
            let large = sized(tokens);
            assert!(room.pick(1, 0, large));
            let listed = listed(&room, large);
            let at = start + Duration::from_secs(1);
            let dispatch = at + Duration::from_secs(1);
            if sent {
                room.send(&tally, 0, tokens, dispatch);
                room.admitted.unbook(Key::Seed(1), FIRST);
                room.load_limits
                    .sent_listed(&listed, Side::Single, Some((tokens, 0)));
            }
            room.admitted
                .reported(&room.loads(&[(0, 1)], at), &room.clock, dispatch);
            let put_out = room.load_limits.put_out(0, None);
            assert_eq!(
                put_out, out,
                "the queue's request at {weight}, {tokens} tokens, sent {sent}"
            );
            if sent {
                room.end(&tally, 0, tokens, dispatch);
                room.admitted.swept(&room.clock, dispatch);
            } else {
                room.admitted.unbook(Key::Seed(1), FIRST);
            }
            assert_eq!(both(&room.load_limits), [out.is_some(); 2]);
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
    let sent = start + Duration::from_secs(1);
    let tokens = 1 << 24;
    let large = sized(tokens);
    let listed = listed(&room, large);
    room.send(&tally, 0, tokens, sent);
    limits.sent_listed(&listed, Side::Single, Some((tokens, 0)));
    room.send(&tally, 0, 1, sent);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(limits.put_out(0, None), Some(-50));
    room.end(&tally, 0, tokens, sent);
    room.admitted.swept(&room.clock, sent);
    assert!(limits.book(sized(1), FIRST));
    assert_eq!(room.first(), (0.1, 0.2, 1));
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
        assert!(room.pick(1, 0, sized(1)), "{a_token}: one part");
        let second = both(load_limits);
        assert_eq!(second, [false; 2], "{a_token}: and no second");
    }
}

#[test]
fn resized_dispatch_behind_an_ended_send_is_not_double_counted() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let room = room_holding(putting_out(), |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let t1 = start + Duration::from_secs(1);
    room.send(&tally, 0, 10, t1);
    room.end(&tally, 0, 10, t1);
    room.admitted.ended_on((room.ids[0], 0));
    assert_eq!(both(&room.load_limits), [true, true]);

    assert!(room.pick(1, 0, sized(100)));
    assert_eq!(both(&room.load_limits), [false, false]);

    let t2 = t1 + Duration::from_secs(1);
    let lease = Lease {
        issued_micros: room.clock.micros(t2),
        tokens: 60,
        ..Lease::default()
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(1)),
        FIRST,
        (room.ids[0], 0),
        (sized(60), None)
    ));
    assert_eq!(
        both(&room.load_limits),
        [true, true],
        "resized 60-token dispatch must reopen a 100-token limit"
    );
}

#[test]
fn end_racing_a_restate_that_sets_first_overload_mark_clears_it() {
    use std::rc::Rc;

    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(
        &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
        2.0,
        Some(&tally),
    );
    let room = Rc::new(room_holding(putting_out(), |_| vec![rule], 1));
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent_at = start + Duration::from_secs(1);
    room.send(&tally, 0, 1, sent_at);
    assert_eq!(both(&room.load_limits), [true, true]);

    let inside = Rc::clone(&room);
    let tally_in = Arc::clone(&tally);
    let mut fired = false;
    super::between(move || {
        if !fired {
            fired = true;
            inside.end(&tally_in, 0, 1, sent_at);
            inside.admitted.ended_on((inside.ids[0], 0));
        }
    });
    let report_at = start + Duration::from_millis(500);
    room.admitted
        .reported(&room.loads(&[(0, 1)], report_at), &room.clock, sent_at);
    super::between(|| {});
    assert_eq!(
        both(&room.load_limits),
        [true, true],
        "send ended before restate published the first overload mark must clear it"
    );
}

#[test]
fn ending_a_large_send_preserves_the_exact_reported_load_at_the_reopen_mark() {
    for (weight, open) in [(99.000_000_01, false), (99.0, true)] {
        let start = Instant::now();
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = LoadLimitRule {
            reopen: 99,
            ..load_limit(
                &[(QUEUED, weight), (CostTerm::SentTokens, 1.0)],
                100.0,
                Some(&tally),
            )
        };
        let room = room_holding(putting_out(), |_| vec![rule], 1);
        room.staffed(&room.loads(&[(0, 0)], start), start);
        let at = start + Duration::from_secs(1);
        let sent = at + Duration::from_secs(1);
        let tokens = 1 << 27;
        room.send(&tally, 0, tokens, sent);
        room.admitted
            .reported(&room.loads(&[(0, 1)], at), &room.clock, sent);
        assert_eq!(both(&room.load_limits), [false, false]);

        room.end(&tally, 0, tokens, sent);
        room.admitted.ended_on((room.ids[0], 0));
        assert_eq!(
            both(&room.load_limits),
            [open; 2],
            "reported weight {weight} after ending {tokens} tokens"
        );
    }
}
