use std::{
    cell::Cell,
    rc::Rc,
    sync::atomic::{AtomicBool, Ordering::SeqCst},
    time::Duration,
};

use super::{
    super::{defer_in_flight_observers, suppress_in_flight_decrement},
    *,
};
use crate::{
    document::spec::QueueOrder,
    engine::framework::admission::{
        at_the_in_flight_read,
        booked::{Measure, Under},
        sizing::tests as sizing_tests,
        BandTerms, RequestTerms,
    },
};

pub(super) fn sizing(hold: Hold) -> Hold {
    if !hold.entries.is_empty() {
        return hold;
    }
    let entry = BandTerms {
        bands: (i32::MIN, -1),
        queue_order: QueueOrder::BestFit,
        ..BandTerms::default()
    };
    Hold {
        entries: BandEntries::of([entry]),
        ..hold
    }
}

fn of(tokens: u32) -> Part {
    Part {
        tokens,
        uncached: 0,
        output: 0,
    }
}

fn limited(hold: Hold, limits: &'static [(CostTerm, f64)], workers: usize) -> Room {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = move |_: &mut Admitted| {
        let rule = |&(term, capacity): &(CostTerm, f64)| {
            let sent = (!term.reads_load()).then_some(&tally);
            load_limit(&[(term, 1.0)], capacity, sent)
        };
        limits.iter().map(rule).collect()
    };
    let room = room_holding(sizing(hold), rules, workers);
    room.load_limits.waits(true);
    restated(&room);
    room
}

fn restated(room: &Room) {
    let now = Instant::now();
    let queues: Vec<_> = (0..room.workers.len()).map(|worker| (worker, 3)).collect();
    room.staffed(&room.loads(&queues, now), now);
}

const TOKENS: &[(CostTerm, f64)] = &[(CostTerm::SentTokens, 1000.0)];

#[test]
fn the_measure_is_the_tightest_load_limit_that_sizes_a_request() {
    let limits = &[
        (QUEUED, 4.0),
        (CostTerm::SentRequests, 10.0),
        (CostTerm::SentTokens, 1000.0),
    ];
    let room = limited(COUNT_ONLY, limits, 1);
    let load_limits = &room.load_limits;
    let requests = Measure {
        room: 10.0,
        whole: 10.0,
        request: 1.0,
        token: 0.0,
        uncached: 0.0,
        pool: FIRST,
        ..Measure::NONE
    };
    let tokens = Measure {
        room: 600.0,
        whole: 1000.0,
        request: 0.0,
        token: 1.0,
        uncached: 0.0,
        pool: FIRST,
        ..Measure::NONE
    };
    assert_eq!(load_limits.measure(0), requests);

    // 9 of 10 requests are left, and 600 of 1,000 tokens.
    assert!(room.pick(1, 0, of(400)));
    assert_eq!(load_limits.measure(0), tokens);
    assert!(load_limits.fits(of(600), FIRST), "a look judges");
    assert_eq!(load_limits.measure(0), tokens, "and no look wrote");

    for seed in 2..8 {
        assert!(room.pick(seed, 0, of(10)));
    }
    let left = Measure {
        room: 3.0,
        ..requests
    };
    assert_eq!(load_limits.measure(0), left);
}

#[test]
fn the_measure_reads_the_bands_own_mark() {
    let entry = BandTerms {
        bands: (-100, -11),
        limit_percent: 50,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let room = limited(hold, TOKENS, 1);
    let load_limits = &room.load_limits;
    assert!(room.pick(1, 0, of(200)));
    let level = load_limits.hold().entries.level_of(-100);
    assert_eq!(level, 1, "one lowered ceiling at the band");
    assert_eq!(load_limits.measure(0).room, 800.0);
    assert_eq!(load_limits.measure(level).room, 300.0);
}

#[test]
fn the_first_sized_look_uses_the_workers_current_room() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let unwaited = room_holding(sizing(COUNT_ONLY), |_| vec![rule], 1);
    assert_eq!(unwaited.load_limits.measure(0), Measure::FULL, "unasked");
    restated(&unwaited);
    assert!(unwaited.pick(1, 0, of(400)));
    unwaited.load_limits.waits(true);
    assert_eq!(unwaited.load_limits.measure(0).room, 600.0);
    assert!(!unwaited.load_limits.fits(of(999), FIRST));

    let queue = limited(COUNT_ONLY, &[(QUEUED, 4.0)], 1);
    assert_eq!(queue.load_limits.measure(0), Measure::NONE);
    assert!(
        queue.load_limits.fits(of(u32::MAX), FIRST),
        "no load limit sizes"
    );
}

#[test]
fn a_sized_look_follows_the_worker_with_room_between_reports() {
    let room = limited(COUNT_ONLY, TOKENS, 2);
    let load_limits = &room.load_limits;
    assert!(room.pick(1, 0, of(400)) && room.pick(2, 1, of(100)));
    restated(&room);
    assert_eq!(load_limits.measure(0).room, 900.0);
    assert!(load_limits.fits(of(900), FIRST), "the worker's whole room");
    assert!(!load_limits.fits(of(901), FIRST), "one token over it");
    assert!(
        load_limits.candidate(of(901)),
        "a look for a turn sizes nothing"
    );
    assert!(load_limits.book(of(901), FIRST), "nor does the turn");
    load_limits.unbook(FIRST);

    assert!(room.pick(3, 1, of(600)));
    assert_eq!(load_limits.measure(0).room, 600.0, "the first worker's");
    assert!(load_limits.fits(of(500), FIRST));
    assert!(room.pick(4, 0, of(600)));
    assert_eq!(load_limits.measure(0).room, 300.0);
    assert!(!load_limits.fits(of(301), FIRST));
    assert!(load_limits.fits(of(300), FIRST));
}

#[test]
fn one_worker_must_fit_the_ticket_under_all_its_limits() {
    let limits = &[
        (CostTerm::SentRequests, 3.5),
        (CostTerm::SentTokens, 1000.0),
    ];
    let room = limited(COUNT_ONLY, limits, 2);
    for seed in 1..=3 {
        assert!(room.pick(seed, 0, of(1)));
    }
    assert!(room.pick(4, 1, of(700)));
    assert!(room.load_limits.fits(of(300), FIRST));
    assert!(
        !room.load_limits.fits(of(301), FIRST),
        "the first lacks a request, the second a token"
    );
}

#[test]
fn a_part_over_the_whole_cap_fits_at_the_reopen_mark() {
    let room = limited(COUNT_ONLY, TOKENS, 1);
    let load_limits = &room.load_limits;
    assert!(room.pick(1, 0, of(500)));
    assert!(load_limits.fits(of(1001), FIRST), "at its reopen mark");
    assert!(
        !load_limits.fits(of(501), FIRST),
        "under the cap, over the room"
    );
    assert!(room.pick(2, 0, of(1)));
    assert!(
        !load_limits.fits(of(1001), FIRST),
        "one token over the mark"
    );
    assert!(load_limits.fits(of(499), FIRST), "what is left");
}

#[test]
fn a_closed_gate_is_a_full_measure_that_holds_no_part() {
    let room = limited(COUNT_ONLY, TOKENS, 1);
    let load_limits = &room.load_limits;
    assert!(room.pick(1, 0, of(999)));
    assert!(!load_limits.measure(0).full(), "one token is left");
    assert!(load_limits.fits(of(1), FIRST));

    assert!(load_limits.book(of(1), FIRST));
    assert_eq!(load_limits.measure(0), Measure::FULL);
    assert!(!load_limits.fits(of(1), FIRST), "behind the turn out");
    load_limits.unbook(FIRST);
    assert!(!load_limits.measure(0).full());

    assert!(room.pick(2, 0, of(1)));
    let full = load_limits.measure(0);
    assert_eq!(full, Measure::FULL, "the worker stands at its mark");
    assert!(full.full());
    assert!(!load_limits.fits(of(1), DECODES), "another pool's");
    assert!(!load_limits.fits(of(1), FIRST), "the smallest part");

    assert!(!Measure::NONE.full());
}

#[test]
fn a_part_leaves_the_measures_room_less_what_it_adds_there() {
    let tokens = Measure {
        room: 600.0,
        whole: 1000.0,
        request: 0.0,
        token: 1.0,
        uncached: 0.0,
        pool: FIRST,
        ..Measure::NONE
    };
    assert_eq!(tokens.left_by(of(400), FIRST), Some(200.0));
    assert_eq!(tokens.left_by(of(600), FIRST | DECODES), Some(0.0));
    assert_eq!(tokens.left_by(of(601), FIRST), None, "over the room");
    assert_eq!(tokens.left_by(of(999), FIRST), None, "under the ceiling");
    assert_eq!(tokens.left_by(of(1001), FIRST), Some(0.0), "over it");
    assert_eq!(
        tokens.left_by(of(400), DECODES),
        Some(600.0),
        "another pool"
    );

    let both = Measure {
        room: 100.0,
        request: 2.0,
        token: 0.5,
        ..tokens
    };
    assert_eq!(both.left_by(of(100), FIRST), Some(48.0));

    let left = Measure {
        room: 1000.0,
        token: 0.0,
        uncached: 1.0,
        ..tokens
    };
    let stated = Part {
        tokens: 800,
        uncached: 300,
        output: 0,
    };
    assert_eq!(left.left_by(stated, FIRST), Some(700.0));
    assert_eq!(left.left_by(of(800), FIRST), Some(200.0));

    // A part within a rounding of the room is left to the look: a sum of
    // tenths rounds, and nine of them leave a hair under the tenth.
    let tenths = Measure {
        room: 1.0 - 9.0 * 0.1,
        whole: 1.0,
        request: 0.1,
        token: 0.0,
        ..tokens
    };
    assert!(tenths.room < 0.1, "a hair under");
    assert_eq!(tenths.left_by(of(800), FIRST), Some(0.0));

    let lifted = Measure {
        room: 2000.0,
        ..tokens
    };
    assert_eq!(lifted.left_by(of(900), FIRST), Some(1100.0));
    assert_eq!(lifted.left_by(of(1100), FIRST), Some(0.0), "in the room");
    assert_eq!(lifted.left_by(of(2100), FIRST), Some(0.0), "over it");

    assert_eq!(Measure::NONE.left_by(of(800), FIRST), Some(0.0));
}

fn weighted(hold: Hold, term: CostTerm, weight: f64, capacity: f64) -> Room {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = move |_: &mut Admitted| vec![load_limit(&[(term, weight)], capacity, Some(&tally))];
    let room = room_holding(sizing(hold), rules, 1);
    room.load_limits.waits(true);
    restated(&room);
    room
}

#[test]
fn a_part_the_measure_says_cannot_fit_is_refused_by_the_look() {
    let half = Hold {
        share: 0.5,
        ..COUNT_ONLY
    };
    let rooms = [
        weighted(COUNT_ONLY, CostTerm::SentTokens, 1.0, 1000.0),
        weighted(COUNT_ONLY, CostTerm::SentRequests, 0.1, 1.0),
        weighted(half, CostTerm::SentTokens, 1.0, 1000.0),
    ];
    let mut spared = 0;
    for room in &rooms {
        let load_limits = &room.load_limits;
        for seed in 1.. {
            let measure = load_limits.measure(0);
            for tokens in (1..=1500).step_by(7) {
                let fits = load_limits.fits(of(tokens), FIRST);
                if measure.left_by(of(tokens), FIRST).is_none() {
                    assert!(!fits, "{tokens} tokens against {measure:?}");
                    spared += 1;
                }
            }
            if measure.full() || !room.pick(seed, 0, of(90)) {
                break;
            }
        }
    }
    assert!(spared > 100, "the measure spared {spared} looks");
}

#[test]
fn sized_load_limits_owes_ends_across_lifecycle_and_drop() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_rule = Arc::clone(&tally);
    let room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            vec![load_limit(
                &[(CostTerm::SentTokens, 1.0)],
                1000.0,
                Some(&tally_rule),
            )]
        },
        1,
    );
    let owes = Arc::clone(&room.admitted.owes);
    assert!(
        !room.load_limits.has_waiters(),
        "starts without waiting tickets"
    );
    assert_eq!(
        owes.1.load(SeqCst),
        1,
        "sized LoadLimits with takes_ends must keep owes.1 > 0 even without waiters"
    );
    room.load_limits.waits(true);
    assert_eq!(
        owes.1.load(SeqCst),
        1,
        "toggling WAITS must not double-count owes.1"
    );
    drop(room);
    assert_eq!(
        owes.1.load(SeqCst),
        0,
        "dropping LoadLimits while WAITS is set must release owes.1 cleanly"
    );
}

#[test]
fn sizing_dirty_marks_cover_every_mutation_and_unconditional_restate() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_rule = Arc::clone(&tally);
    let room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            vec![load_limit(
                &[(CostTerm::SentTokens, 1.0)],
                1000.0,
                Some(&tally_rule),
            )]
        },
        2,
    );
    restated(&room);
    let limits = &room.load_limits;
    assert!(!limits.has_waiters());
    assert!(
        sizing_tests::dirty_slots(limits, 0).is_empty(),
        "initial restate clears dirty state via refresh_slot"
    );

    assert!(room.pick(1, 0, of(400)));
    assert_eq!(sizing_tests::dirty_slots(limits, 0), vec![0]);
    assert_eq!(limits.measure(0).room, 1000.0);
    assert!(sizing_tests::dirty_slots(limits, 0).is_empty());

    let start = Instant::now();
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let l1 = Lease {
        issued_micros: room.clock.micros(start),
        tokens: 400,
        ..Lease::default()
    };
    tally.dispatched(&l1, &target, Side::Single, 0, || true);
    assert!(room
        .admitted
        .sent_booked((0, Key::Seed(1)), FIRST, (room.ids[0], 0), (of(400), None)));
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![0],
        "equal-size Since::went must mark sizing slot dirty"
    );
    assert_eq!(limits.measure(0).room, 1000.0);
    assert!(sizing_tests::dirty_slots(limits, 0).is_empty());

    assert!(room.pick(2, 0, of(200)));
    let _ = limits.measure(0);
    assert!(sizing_tests::dirty_slots(limits, 0).is_empty());
    let l2 = Lease {
        issued_micros: room.clock.micros(start),
        tokens: 250,
        ..Lease::default()
    };
    tally.dispatched(&l2, &target, Side::Single, 0, || true);
    assert!(room
        .admitted
        .sent_booked((0, Key::Seed(2)), FIRST, (room.ids[0], 0), (of(250), None)));
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![0],
        "different-size Since::went (moved_by) must mark sizing slot dirty"
    );
    assert!(limits.fits(of(350), FIRST));
    assert!(sizing_tests::dirty_slots(limits, 0).is_empty());

    room.admitted.sent(room.ids[1], 0, of(50));
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![1],
        "Since::sent must mark sizing slot dirty"
    );
    let _ = limits.measure(0);

    assert!(room.pick(3, 1, of(950)));
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![1],
        "Since::crossed_with_pending must mark sizing slot dirty"
    );
    let _ = limits.measure(0);

    room.admitted.unbook(Key::Seed(3), FIRST);
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![1],
        "Since::unpicked (rejudged clear) must mark sizing slot dirty"
    );
    let _ = limits.measure(0);

    assert!(room.pick(4, 1, of(10)));
    let _ = limits.measure(0);
    room.admitted.unbook(Key::Seed(4), FIRST);
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![1],
        "Since::unpicked (rejudged next == was) must mark sizing slot dirty"
    );
    let _ = limits.measure(0);

    tally.send_ended(0, (room.ids[0], 0), &l1, Side::Single, 0);
    room.admitted.ended_on((room.ids[0], 0));
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![0],
        "waiterless ended_on must mark sizing slot dirty via LoadLimits::sized_ends"
    );
    assert_eq!(limits.measure(0).room, 950.0);

    assert!(room.pick(5, 0, of(10)));
    assert_eq!(sizing_tests::dirty_slots(limits, 0), vec![0]);
    room.admitted.swept(&room.clock, start);
    assert!(
        sizing_tests::dirty_slots(limits, 0).is_empty(),
        "unchanged restate sweep unconditionally clears dirty slot via refresh_slot"
    );

    {
        let senders = room.admitted.senders.load();
        let since = &senders.get(&(room.ids[1], 0)).expect("worker 1")[0];
        since.unpicked_without_rejudge(of(0), 0, false);
    }
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![1],
        "Since::unpicked_without_rejudge must mark sizing slot dirty"
    );
}

#[test]
fn sizing_suppressed_observer_marks_dirty_for_direct_and_deferred_decrements() {
    let wake_id = 0x51a0_0001;
    let room = room_holding(
        sizing(COUNT_ONLY),
        |admitted| {
            admitted.share_in_flight_wake(wake_id, Arc::new(|| {}));
            vec![load_limit(&[(CostTerm::InFlight, 1.0)], 4.0, None)]
        },
        1,
    );
    restated(&room);
    let limits = &room.load_limits;
    let _ = limits.measure(0);
    assert!(sizing_tests::dirty_slots(limits, 0).is_empty());

    room.workers[0].increment_load();
    assert_eq!(sizing_tests::dirty_slots(limits, 0), vec![0]);
    let _ = limits.measure(0);
    assert!(sizing_tests::dirty_slots(limits, 0).is_empty());

    {
        let _suppress = suppress_in_flight_decrement(wake_id);
        room.workers[0].decrement_load();
    }
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![0],
        "suppressed on_load_decremented must mark sizing slot dirty"
    );
    let _ = limits.measure(0);
    assert!(sizing_tests::dirty_slots(limits, 0).is_empty());

    room.workers[0].increment_load();
    let _ = limits.measure(0);
    assert!(sizing_tests::dirty_slots(limits, 0).is_empty());
    {
        let defer = defer_in_flight_observers();
        room.workers[0].decrement_load();
        assert!(
            sizing_tests::dirty_slots(limits, 0).is_empty(),
            "deferred observer has not flushed yet"
        );
        let _suppress = suppress_in_flight_decrement(wake_id);
        drop(defer);
    }
    assert_eq!(
        sizing_tests::dirty_slots(limits, 0),
        vec![0],
        "deferred suppressed run_observer_event must mark sizing slot dirty"
    );
}

#[test]
fn sizing_slot_teardown_via_gone_recycles_and_member_drop_unregisters() {
    let mut room = limited(COUNT_ONLY, TOKENS, 2);
    let limits = Arc::clone(&room.load_limits);
    assert_eq!(
        sizing_tests::member_slots(&limits, 0),
        vec![(0, false), (1, false)]
    );

    let now = Instant::now();
    let loads = room.loads(&[(0, 3), (1, 3)], now);
    let w0 = Arc::clone(&room.workers[0]);
    let w1 = Arc::clone(&room.workers[1]);
    room.workers = Arc::from([Arc::clone(&w1)]);
    room.admitted.staffed(
        &limits,
        0,
        (&room.workers, &room.ids[1..], None),
        Some(&loads),
        &room.clock,
        now,
    );
    assert_eq!(sizing_tests::member_slots(&limits, 0), vec![(1, false)]);
    assert_eq!(sizing_tests::free_len(&limits, 0), 1);

    room.workers = Arc::from([w0, w1]);
    room.staffed(&loads, now);
    assert_eq!(
        sizing_tests::member_slots(&limits, 0),
        vec![(0, false), (1, false)],
        "rejoining worker recycles freed slot 0"
    );
    assert_eq!(sizing_tests::free_len(&limits, 0), 0);

    drop(room);
    assert!(
        sizing_tests::member_slots(&limits, 0).is_empty(),
        "dropping Admitted unregisters all slots via Member::drop"
    );
    assert_eq!(sizing_tests::free_len(&limits, 0), 2);
}

#[test]
fn sizing_odd_restating_preserves_dirty_bit_until_restate_finishes() {
    let room = limited(COUNT_ONLY, TOKENS, 1);
    assert_eq!(room.load_limits.measure(0).room, 1000.0);
    assert!(room.pick(1, 0, of(900)));

    let limits = Arc::clone(&room.load_limits);
    let saw_fit = Arc::new(AtomicBool::new(true));
    let saw_dirty_after_fits = Arc::new(AtomicBool::new(false));
    let saw_dirty_after_refresh = Arc::new(AtomicBool::new(false));
    let ran = Arc::new(AtomicBool::new(false));
    let saw_fit_hook = Arc::clone(&saw_fit);
    let after_fits_hook = Arc::clone(&saw_dirty_after_fits);
    let after_refresh_hook = Arc::clone(&saw_dirty_after_refresh);
    let ran_hook = Arc::clone(&ran);
    look::at_the_look(move || {
        ran_hook.store(true, SeqCst);
        saw_fit_hook.store(limits.fits(of(500), FIRST), SeqCst);
        after_fits_hook.store(sizing_tests::dirty_slots(&limits, 0) == vec![0], SeqCst);
        sizing_tests::refresh_slot(&limits, 0, 0);
        after_refresh_hook.store(sizing_tests::dirty_slots(&limits, 0) == vec![0], SeqCst);
    });

    let now = Instant::now();
    room.admitted.swept(&room.clock, now);
    assert!(ran.load(SeqCst), "look hook must run during restate");
    assert!(
        !saw_fit.load(SeqCst),
        "fits(500) must stay false during restate"
    );
    assert!(
        saw_dirty_after_fits.load(SeqCst),
        "drain_dirty during odd restating must preserve dirty bit"
    );
    assert!(
        saw_dirty_after_refresh.load(SeqCst),
        "refresh_slot during odd restating must preserve dirty bit"
    );
    assert!(
        sizing_tests::dirty_slots(&room.load_limits, 0).is_empty(),
        "post-turn refresh_slot clears dirty bit once restating is even"
    );
    assert_eq!(room.load_limits.measure(0).room, 100.0);
    assert!(!room.load_limits.fits(of(500), FIRST));
    assert!(room.load_limits.fits(of(100), FIRST));
}

#[test]
fn sizing_share_round_trip_keeps_live_room_and_fit() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_rule = Arc::clone(&tally);
    let hold = Hold {
        enforce: true,
        share: Hold::FOLLOWS,
        ..sizing(COUNT_ONLY)
    };
    let room = room_holding(
        hold,
        move |_| {
            vec![LoadLimitRule {
                reopen: 50,
                ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally_rule))
            }]
        },
        1,
    );
    room.load_limits.waits(true);
    let now = Instant::now();
    room.admitted.turn(|| 2.0, &room.clock, now);
    restated(&room);
    assert_eq!(room.load_limits.measure(0).room, 100.0);

    let send_at = Instant::now();
    room.admitted.turn(|| 1.0, &room.clock, send_at);
    let lease = Lease {
        issued_micros: room.clock.micros(send_at),
        tokens: 30,
        ..Lease::default()
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, of(30)));
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    assert!(room
        .admitted
        .sent_booked((0, Key::Seed(1)), FIRST, (room.ids[0], 0), (of(30), None)));
    room.admitted.swept(&room.clock, send_at);

    room.admitted.turn(|| 2.0, &room.clock, send_at);
    assert!(
        !room.load_limits.fits(of(101), FIRST),
        "101 tokens must not fit after 2->1->2 share round trip with 30 tokens sent"
    );
    assert_eq!(room.load_limits.measure(0).room, 70.0);
}

#[test]
fn sizing_share_change_does_not_traverse_clean_slots_on_ticket_lookup() {
    let room = room_holding(
        Hold {
            enforce: true,
            share: Hold::FOLLOWS,
            ..sizing(COUNT_ONLY)
        },
        |_| vec![load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, None)],
        2,
    );
    let now = Instant::now();
    room.admitted.turn(|| 2.0, &room.clock, now);
    restated(&room);
    assert_eq!(room.load_limits.measure(0).room, 100.0);
    assert!(sizing_tests::dirty_slots(&room.load_limits, 0).is_empty());

    let member1 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[1], 0))
        .expect("worker 1");
    member1.load.restating.store(1, SeqCst);
    member1.load.rejudge.store(false, SeqCst);

    room.admitted.turn(|| 1.0, &room.clock, now);
    assert!(
        room.load_limits.fits(of(10), FIRST),
        "first worker fits without scanning clean slot 1"
    );
    assert!(
        !member1.load.rejudge.load(SeqCst)
            && sizing_tests::dirty_slots(&room.load_limits, 0).is_empty(),
        "share change must not trigger a full-pool traversal of clean slots on fits()"
    );
    member1.load.restating.store(2, SeqCst);
}

#[test]
fn sizing_dense_slots_track_max_room_reserves_splits_and_concurrency() {
    for workers in [8_usize, 64, 512] {
        let room = limited(COUNT_ONLY, TOKENS, workers);
        let load_limits = &room.load_limits;
        let mut seed = 1_u64;
        for w in 0..workers {
            let used = 500 + u32::try_from(w % 400).unwrap_or(0);
            assert!(room.pick(seed, w, of(used)));
            seed += 1;
        }
        assert_eq!(load_limits.measure(0).room, 500.0, "w={workers}");
        assert!(load_limits.fits(of(500), FIRST), "w={workers}");
        assert!(!load_limits.fits(of(501), FIRST), "w={workers}");

        let mut filled = Vec::new();
        for w in (0..workers).step_by(400) {
            assert!(room.pick(seed, w, of(400)));
            filled.push(seed);
            seed += 1;
        }
        assert_eq!(load_limits.measure(0).room, 499.0, "w={workers}");
        room.admitted.unbook(Key::Seed(filled[0]), FIRST);
        assert_eq!(load_limits.measure(0).room, 500.0, "w={workers}");
    }

    let limits = &[
        (CostTerm::SentRequests, 3.5),
        (CostTerm::SentTokens, 1000.0),
    ];
    let split = limited(COUNT_ONLY, limits, 64);
    let mut seed = 1_u64;
    for w in 0..62 {
        for _ in 0..3 {
            assert!(split.pick(seed, w, of(1)));
            seed += 1;
        }
    }
    assert!(split.pick(seed, 62, of(700)));
    assert!(split.pick(seed + 1, 63, of(600)));
    assert!(split.load_limits.fits(of(400), FIRST));
    assert!(!split.load_limits.fits(of(401), FIRST));

    let entry = BandTerms {
        bands: (-100, -11),
        limit_percent: 60,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    };
    let reserved = limited(
        Hold {
            entries: BandEntries::of([entry]),
            ..COUNT_ONLY
        },
        TOKENS,
        64,
    );
    let level = reserved.load_limits.hold().entries.level_of(-100);
    assert_eq!(level, 1);
    for w in 0..63 {
        assert!(reserved.pick(w as u64 + 1, w, of(700)));
    }
    assert!(reserved.pick(64, 63, of(250)));
    assert_eq!(reserved.load_limits.measure(level).room, 350.0);
    assert!(reserved.load_limits.fits(
        Under {
            part: of(350),
            level
        },
        FIRST
    ));
    assert!(!reserved.load_limits.fits(
        Under {
            part: of(351),
            level
        },
        FIRST
    ));

    let concurrent = Arc::new(limited(COUNT_ONLY, TOKENS, 64));
    thread::scope(|scope| {
        for tid in 0..4_u64 {
            let room = Arc::clone(&concurrent);
            scope.spawn(move || {
                for step in 0..200_u64 {
                    let seed = tid * 1000 + step + 1;
                    let worker = usize::try_from((tid * 13 + step) % 64).unwrap_or(0);
                    if room.pick(seed, worker, of(150)) {
                        let _ = room.load_limits.fits(of(500), FIRST);
                        let _ = room.load_limits.measure(0);
                        room.admitted.unbook(Key::Seed(seed), FIRST);
                    }
                    if step % 25 == 0 {
                        room.admitted.swept(&room.clock, Instant::now());
                    }
                }
            });
        }
    });
    assert_eq!(concurrent.load_limits.measure(0).room, 1000.0);
    assert!(concurrent.load_limits.fits(of(1000), FIRST));
}

#[test]
fn fits_rejects_dispatched_sends_drained_mid_restate_and_requests_rejudge() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let room = room_holding(sizing(COUNT_ONLY), |_| vec![rule], 1);
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 900, sent);

    assert!(!room.load_limits.fits(of(500), FIRST));
    assert!(!room.load_limits.fits(of(1001), FIRST));
    assert!(room.load_limits.fits(of(100), FIRST));

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker counted by load limit");
    let seen = Rc::new(Cell::new(None));
    let (captured, limits, member_in) = (
        Rc::clone(&seen),
        Arc::clone(&room.load_limits),
        Arc::clone(&member),
    );
    look::at_the_look(move || {
        captured.set(Some((
            limits.fits(of(500), FIRST),
            limits.fits(of(1001), FIRST),
            limits.fits(of(100), FIRST),
            member_in.load.rejudge.load(SeqCst),
        )));
    });
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let (woke, faults) = room.admitted.restated_of_added(&target, &room.clock, sent);
    assert_eq!(faults, 0);

    let (mid_500, mid_over, mid_100, mid_rejudge) = seen.get().expect("look hook ran");
    assert!(
        !mid_500,
        "500 tokens must not fit behind 900 dispatched mid-restate"
    );
    assert!(
        !mid_over,
        "oversized ticket must not fit above reopen mark mid-restate"
    );
    assert!(
        !mid_100,
        "odd restate turn must defer sized fit until post-restate"
    );
    assert!(
        mid_rejudge,
        "odd-turn rejection must request post-restate rejudge"
    );
    assert!(
        woke,
        "rejudge must wake waiting sized tickets after restate"
    );
    assert!(
        !member.load.rejudge.load(SeqCst),
        "restate consumed rejudge"
    );
    assert!(!room.load_limits.fits(of(500), FIRST));
    assert!(!room.load_limits.fits(of(1001), FIRST));
    assert!(room.load_limits.fits(of(100), FIRST));
}

#[test]
fn fits_preserves_limit_percent_and_reopen_hysteresis_across_restate() {
    let entry = BandTerms {
        bands: (-100, -11),
        limit_percent: 60,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let room = room_holding(hold, |_| vec![rule], 1);
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let level = room.load_limits.hold().entries.level_of(-100);
    assert_eq!(level, 1);

    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 400, sent);
    let mid = Rc::new(Cell::new(None));
    let (captured, limits) = (Rc::clone(&mid), Arc::clone(&room.load_limits));
    look::at_the_look(move || {
        captured.set(Some((
            limits.fits(
                Under {
                    part: of(250),
                    level,
                },
                FIRST,
            ),
            limits.fits(
                Under {
                    part: of(200),
                    level,
                },
                FIRST,
            ),
        )));
    });
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert_eq!(
        room.admitted.restated_of_added(&target, &room.clock, sent),
        (true, 0)
    );
    assert_eq!(mid.get(), Some((false, false)));
    assert!(!room.load_limits.fits(
        Under {
            part: of(250),
            level
        },
        FIRST
    ));
    assert!(room.load_limits.fits(
        Under {
            part: of(200),
            level
        },
        FIRST
    ));

    // Cross level-1 ceiling (600) with a pick, then release back to 400 (above level-1 reopen 300).
    assert!(room.pick(1, 0, of(200)));
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(
        !room.load_limits.fits(Under { part: of(1), level }, FIRST),
        "level-1 hysteresis keeps band closed at 400 above reopen mark 300"
    );
    assert!(room.load_limits.fits(of(600), FIRST));
    assert!(!room.load_limits.fits(of(601), FIRST));

    // Oversized ticket at top-level reopen mark (500) still fits once restate finishes.
    room.send(&tally, 0, 100, sent);
    let over_mid = Rc::new(Cell::new(None));
    let (captured, limits) = (Rc::clone(&over_mid), Arc::clone(&room.load_limits));
    look::at_the_look(move || {
        captured.set(Some(limits.fits(of(1001), FIRST)));
    });
    assert_eq!(
        room.admitted.restated_of_added(&target, &room.clock, sent),
        (true, 0)
    );
    assert_eq!(over_mid.get(), Some(false));
    assert!(room.load_limits.fits(of(1001), FIRST));
}

#[test]
fn fits_retries_when_restate_starts_mid_read() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let in_flight = load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None);
    let tokens = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally))
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(
        sizing(COUNT_ONLY),
        |_| vec![in_flight, tokens],
        1,
    )));
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 900, sent);

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker counted by load limit");

    // Restate enters an odd turn and drains sent tokens while `takes` is mid-read.
    let member_odd = Arc::clone(&member);
    at_the_in_flight_read(move || {
        member_odd.load.restating.fetch_add(1, SeqCst);
        member_odd.load.on.less(member_odd.load.sent.take());
    });
    assert!(
        !room.load_limits.fits(of(500), FIRST),
        "mid-read restate must not admit 500 behind 900 drained tokens"
    );
    assert!(
        member.load.rejudge.load(SeqCst),
        "mid-read odd turn must request post-restate rejudge"
    );
    member.load.restating.fetch_add(1, SeqCst);
    member.load.rejudge.store(false, SeqCst);

    // Restate runs to completion mid-read: `fits` retries on the fresh even turn.
    at_the_in_flight_read(move || {
        room.admitted.swept(&room.clock, sent);
    });
    assert!(
        room.load_limits.fits(of(100), FIRST),
        "completed mid-read restate retries and admits valid 100-token ticket"
    );
    at_the_in_flight_read(move || {
        room.admitted.swept(&room.clock, sent);
    });
    assert!(!room.load_limits.fits(of(500), FIRST));
}

#[test]
fn fits_retries_when_completed_restate_updates_earlier_rule() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let in_flight = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(
        sizing(COUNT_ONLY),
        |_| vec![tokens, in_flight],
        1,
    )));
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker counted by load limit");
    let before = member.load.restating.load(SeqCst);

    at_the_in_flight_read(move || {
        room.send(&tally, 0, 900, sent);
        room.admitted.swept(&room.clock, sent);
    });
    assert!(
        !room.load_limits.fits(of(500), FIRST),
        "completed mid-read restate must retry instead of accepting stale SentTokens pass"
    );
    assert_eq!(member.load.restating.load(SeqCst), before + 2);
    assert!(room.load_limits.fits(of(100), FIRST));
}

fn report_running(room: &Room, loads: &[(usize, i32)], at: Instant) -> Arc<LoadSnapshot> {
    let entries = loads.iter().map(|&(worker, running)| {
        let mut r = one_rank_load_reqs_only(0, 0.0, 0.0);
        r.sampled_at = Some(at);
        r.loads[0].num_running_reqs = running;
        (room.workers[worker].url().to_owned(), r)
    });
    LoadSnapshot::from_loads_for_test(entries.collect())
}

fn report_only_request_rule(index: usize, reopen: u8) -> LoadLimitRule {
    LoadLimitRule {
        index,
        reopen,
        request_terms: RequestTerms {
            prompt: 1.0,
            output: 0.0,
        },
        ..load_limit(&[(CostTerm::Load(LoadField::Running), 10.0)], 100.0, None)
    }
}

#[test]
fn takes_after_restate_excludes_worker_in_report_only_request_hysteresis() {
    let in_flight = load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None);
    let request_rule = report_only_request_rule(1, 50);
    let room: &'static Room = Box::leak(Box::new(room_holding(
        sizing(COUNT_ONLY),
        |_| vec![in_flight, request_rule],
        1,
    )));
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&report_running(room, &[(0, 0)], start), start);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker counted");
    let before = member.load.restating.load(SeqCst);

    // Mid-read restates cross 100 then drop to 80 (hysteresis above 50, room 20 > 10),
    // forcing `takes` to retry in `takes_after_restate`.
    let t1 = start + Duration::from_secs(1);
    let t2 = start + Duration::from_secs(2);
    at_the_in_flight_read(move || {
        room.admitted
            .reported(&report_running(room, &[(0, 10)], t1), &room.clock, t1);
        room.admitted
            .reported(&report_running(room, &[(0, 8)], t2), &room.clock, t2);
    });
    assert!(
        !room.load_limits.fits(of(10), FIRST),
        "takes_after_restate must reject worker whose report-only request rule is in hysteresis"
    );
    assert_eq!(member.load.restating.load(SeqCst), before + 4);
}

#[test]
fn room_on_excludes_hysteresis_and_zero_signal_cap_workers_from_measure() {
    use smg_worker::worker::NamedValue;

    use crate::load::signals::SignalColumn;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, Some(&tally));
    let req_rule = report_only_request_rule(1, 50);
    let room = room_holding(sizing(COUNT_ONLY), |_| vec![sends, req_rule], 2);
    let start = Instant::now();
    room.load_limits.waits(true);
    // Worker 0 crosses 100 then drops to 60 (hysteresis, room 40); worker 1 stands healthy at 80 (room 20).
    room.staffed(&report_running(&room, &[(0, 10), (1, 8)], start), start);
    let t1 = start + Duration::from_secs(1);
    room.admitted.reported(
        &report_running(&room, &[(0, 6), (1, 8)], t1),
        &room.clock,
        t1,
    );
    let m = room.load_limits.measure(0);
    assert!(
        m.request_room < 25.0,
        "room_on must exclude worker 0 in hysteresis (40) and report worker 1's 20, got {}",
        m.request_room
    );

    // Zero signal capacity on worker 0 beside healthy worker 1 (room 20).
    let cap_col = SignalColumn::new("cap", "tokens", 0, Some(60_000));
    let tally2 = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends2 = load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, Some(&tally2));
    let sig_rule = LoadLimitRule {
        index: 1,
        capacity: Some(OwnLimit::Signal(cap_col.clone())),
        request_terms: RequestTerms {
            prompt: 1.0,
            output: 0.0,
        },
        ..load_limit(&[], 1.0, None)
    };
    let mut sig_room = room_holding(sizing(COUNT_ONLY), |_| vec![sends2, sig_rule], 2);
    sig_room.admitted.name_signals(&[cap_col]);
    sig_room.load_limits.waits(true);
    let sig_loads = |vals: [(usize, f64); 2], at: Instant| {
        let entries = vals.into_iter().map(|(w, v)| {
            let mut r = one_rank_load_reqs_only(0, 0.0, 0.0);
            r.sampled_at = Some(at);
            r.loads[0].values.push(NamedValue {
                name: "cap".into(),
                unit: "tokens".into(),
                value: v,
                age_ms: None,
            });
            (sig_room.workers[w].url().to_owned(), r)
        });
        LoadSnapshot::from_loads_for_test(entries.collect())
    };
    sig_room.staffed(&sig_loads([(0, 0.0), (1, 20.0)], start), start);
    let sm = sig_room.load_limits.measure(0);
    assert!(
        sm.request_room < 25.0,
        "room_on must skip signal.cap == 0 worker 0 and report worker 1's 20, got {}",
        sm.request_room
    );
}

#[test]
fn hear_no_report_before_restate_keeps_takes_and_preemption_open() {
    use crate::{
        document::spec::QueuePreemptible,
        engine::{
            decision::Target,
            framework::admission::{booked::Key, put_out::Carried, tests::look::putting_out},
        },
    };

    let entries = [
        BandTerms {
            bands: (0, i32::MAX),
            queue_order: QueueOrder::BestFit,
            ..BandTerms::default()
        },
        BandTerms {
            bands: (i32::MIN, -1),
            ..BandTerms::default()
        },
    ];
    let hold = Hold {
        entries: BandEntries::of(entries).putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]),
        ..putting_out()
    };
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let req_rule = report_only_request_rule(1, 50);
    let room = room_holding(hold, |_| vec![sends, req_rule], 1);
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&report_running(&room, &[(0, 10)], start), start);
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&report_running(&room, &[(0, 8)], t1), &room.clock, t1);

    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room
        .admitted
        .record(Key::Seed(1), &room.load_limits, of(1), FIRST, &target));
    assert!(room
        .admitted
        .list_placed(
            &room.load_limits,
            (of(1), FIRST, -50),
            &target,
            Carried::default()
        )
        .is_some());

    // Before hear_no_report: hysteresis blocks preemption even for a 10-token arrival (< room 20).
    assert_eq!(room.load_limits.put_out(0, Some((of(10), FIRST))), None);

    // Call hear_no_report without running restate yet: over_bit(1, 0) stays set and room stays 20.
    room.admitted.hear_no_report();
    assert_eq!(
        room.load_limits.put_out(0, Some((of(50), FIRST))),
        Some(-50),
        "hear_no_report must let preemption bypass stale report-only request over_bit and room"
    );
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(
        room.load_limits.fits(of(50), FIRST),
        "hear_no_report must let takes bypass stale report-only request over_bit before restate"
    );
}

#[test]
fn a_mixed_rules_request_terms_stop_no_put_out_where_no_report_is_heard() {
    use crate::{
        document::spec::QueuePreemptible,
        engine::{
            decision::Target,
            framework::admission::{booked::Key, put_out::Carried, tests::look::putting_out},
        },
    };

    let bands = [(0, i32::MAX), (i32::MIN, -1)];
    let entries = bands.map(|bands| BandTerms {
        bands,
        queue_order: QueueOrder::BestFit,
        ..BandTerms::default()
    });
    let hold = Hold {
        entries: BandEntries::of(entries).putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]),
        ..putting_out()
    };
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let mixed = LoadLimitRule {
        index: 1,
        request_terms: RequestTerms {
            prompt: 1.0,
            output: 0.0,
        },
        ..load_limit(
            &[
                (CostTerm::Load(LoadField::Running), 10.0),
                (CostTerm::SentRequests, 1.0),
            ],
            100.0,
            Some(&tally),
        )
    };
    let room = room_holding(hold, |_| vec![sends, mixed], 1);
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&report_running(&room, &[(0, 8)], start), start);
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let limits = &room.load_limits;
    assert!(room
        .admitted
        .record(Key::Seed(1), limits, of(1), FIRST, &target));
    let listed =
        room.admitted
            .list_placed(limits, (of(1), FIRST, -50), &target, Carried::default());
    assert!(listed.is_some());
    assert_eq!(limits.put_out(0, Some((of(50), FIRST))), None);

    room.admitted.hear_no_report();
    assert_eq!(limits.put_out(0, Some((of(50), FIRST))), Some(-50));
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(limits.fits(of(50), FIRST), "the arrival takes that room");
}

#[test]
fn plain_report_only_rule_without_request_metric_stays_out_of_sized_queue() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, Some(&tally));
    let plain_report = LoadLimitRule {
        index: 1,
        ..load_limit(&[(QUEUED, 1.0)], 2.0, None)
    };
    let room = room_holding(sizing(COUNT_ONLY), |_| vec![sends, plain_report], 1);
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 5)], start), start);
    assert!(
        room.load_limits.fits(of(10), FIRST),
        "overloaded plain report-only rule must not exclude worker from sized queue fit"
    );
    assert_eq!(room.load_limits.measure(0).room, 10.0);
}

#[test]
fn measure_is_full_where_a_request_rule_in_hysteresis_refuses_every_worker() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, Some(&tally));
    let req_rule = report_only_request_rule(1, 50);
    let room = room_holding(sizing(COUNT_ONLY), |_| vec![sends, req_rule], 2);
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&report_running(&room, &[(0, 10), (1, 10)], start), start);
    let t1 = start + Duration::from_secs(1);
    let at_80 = report_running(&room, &[(0, 8), (1, 8)], t1);
    room.admitted.reported(&at_80, &room.clock, t1);
    assert_eq!(room.load_limits.measure(0), Measure::FULL);
}

#[test]
fn measure_is_full_where_a_zero_signal_refuses_every_worker() {
    use smg_worker::worker::NamedValue;

    use crate::load::signals::SignalColumn;

    let cap = SignalColumn::new("cap", "tokens", 0, Some(60_000));
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, Some(&tally));
    let cap_rule = LoadLimitRule {
        index: 1,
        capacity: Some(OwnLimit::Signal(cap.clone())),
        request_terms: RequestTerms {
            prompt: 1.0,
            output: 0.0,
        },
        ..load_limit(&[], 1.0, None)
    };
    let mut room = room_holding(sizing(COUNT_ONLY), |_| vec![sends, cap_rule], 1);
    room.admitted.name_signals(&[cap]);
    room.load_limits.waits(true);
    let start = Instant::now();
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(start);
    report.loads[0].values.push(NamedValue {
        name: "cap".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    });
    let zero = vec![(room.workers[0].url().to_owned(), report)];
    room.staffed(&LoadSnapshot::from_loads_for_test(zero), start);
    assert_eq!(room.load_limits.measure(0), Measure::FULL);
}

#[test]
fn measure_stays_unbounded_where_a_usable_worker_states_no_window() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let req_rule = report_only_request_rule(1, 50);
    let room = room_holding(sizing(COUNT_ONLY), |_| vec![sends, req_rule], 1);
    room.load_limits.waits(true);
    let list = (&room.workers, &room.ids[..], None);
    let start = Instant::now();
    room.admitted
        .staffed(&room.load_limits, 0, list, None, &room.clock, start);
    assert_eq!(room.load_limits.measure(0), Measure::NONE);
}

#[test]
fn measure_is_full_when_usable_workers_do_not_exceed_turns_out() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, Some(&tally));
    let req_rule = report_only_request_rule(1, 50);
    let room = room_holding(sizing(COUNT_ONLY), |_| vec![sends, req_rule], 2);
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&report_running(&room, &[(0, 10), (1, 0)], start), start);
    let t1 = start + Duration::from_secs(1);
    room.admitted.reported(
        &report_running(&room, &[(0, 8), (1, 0)], t1),
        &room.clock,
        t1,
    );
    assert!(
        !room.load_limits.measure(0).full(),
        "one usable worker, zero turns out"
    );
    assert!(room.load_limits.book(of(1), FIRST));
    assert_eq!(
        room.load_limits.measure(0),
        Measure::FULL,
        "usable (1) <= turns_out (1) must short-circuit measure to FULL even with free=2"
    );
    room.admitted.hear_no_report();
    assert!(
        !room.load_limits.measure(0).full(),
        "hears_no_report bypasses usable_beyond_turns in measure"
    );
    room.load_limits.unbook(FIRST);
}
