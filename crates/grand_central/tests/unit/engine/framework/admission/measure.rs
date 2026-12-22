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
        BandTerms,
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
    room.admitted.turn(|| 2, &room.clock, now);
    restated(&room);
    assert_eq!(room.load_limits.measure(0).room, 100.0);

    let send_at = Instant::now();
    room.admitted.turn(|| 1, &room.clock, send_at);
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

    room.admitted.turn(|| 2, &room.clock, send_at);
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
    room.admitted.turn(|| 2, &room.clock, now);
    restated(&room);
    assert_eq!(room.load_limits.measure(0).room, 100.0);
    assert!(sizing_tests::dirty_slots(&room.load_limits, 0).is_empty());

    let member1 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[1], 0))
        .expect("worker 1");
    room.admitted.turn(|| 1, &room.clock, now);
    member1.load.restating.store(1, SeqCst);
    member1.load.rejudge.store(false, SeqCst);

    assert!(
        room.load_limits.fits(of(10), FIRST),
        "first worker fits without scanning clean slot 1"
    );
    assert!(
        room.load_limits.fits(of(200), FIRST),
        "oversized ask fits without triggering a full-pool rebuild on ticket lookup"
    );
    assert!(
        !member1.load.rejudge.load(SeqCst)
            && sizing_tests::dirty_slots(&room.load_limits, 0).is_empty(),
        "share change must not trigger a full-pool traversal of clean slots on fits()"
    );
    member1.load.restating.store(2, SeqCst);
}

#[test]
fn sizing_share_change_request_dependent_does_not_traverse_clean_slots_on_ticket_lookup() {
    let room = room_holding(
        Hold {
            enforce: true,
            share: Hold::FOLLOWS,
            ..sizing(COUNT_ONLY)
        },
        |_| {
            vec![LoadLimitRule {
                request_terms: super::super::RequestTerms {
                    prompt: 0.0,
                    output: 1.0,
                },
                ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, None)
            }]
        },
        2,
    );
    let now = Instant::now();
    room.admitted.turn(|| 2, &room.clock, now);
    restated(&room);
    assert_eq!(room.load_limits.measure(0).room, 100.0);
    assert!(sizing_tests::dirty_slots(&room.load_limits, 0).is_empty());

    let member1 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[1], 0))
        .expect("worker 1");
    room.admitted.turn(|| 1, &room.clock, now);
    member1.load.restating.store(1, SeqCst);
    member1.load.rejudge.store(false, SeqCst);

    assert!(room.load_limits.fits(of(10), FIRST));
    assert!(room.load_limits.fits(of(200), FIRST));
    assert!(
        !member1.load.rejudge.load(SeqCst)
            && sizing_tests::dirty_slots(&room.load_limits, 0).is_empty(),
        "request-dependent share change must refresh slots in turn rather than dirtying clean slots"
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

fn assert_matches_oracle(limits: &LoadLimits, levels: usize, parts: &[Part], ctx: &str) {
    for lv in 0..levels {
        assert_eq!(
            limits.measure(lv),
            sizing_tests::linear_oracle_measure(limits, lv),
            "measure mismatch at level {lv} ({ctx})"
        );
        for &part in parts {
            for rejudge in [true, false] {
                assert_eq!(
                    limits.taken_on(0, (lv, part), rejudge),
                    sizing_tests::linear_oracle_taken_on(limits, 0, (lv, part), rejudge),
                    "taken_on mismatch at level {lv} part={part:?} rejudge={rejudge} ({ctx})"
                );
            }
        }
    }
}

#[test]
fn segtree_matches_linear_scan_across_rules_levels_churn_share_and_panics() {
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // 1. Dual (tokens, uncached) rules + multi-level bands + churn/recycle + NOT_READY + unreported.
    let whole_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rem_tally = Arc::new(DispatchCredit::new(SentSettings {
        uncached_floor: Some(16),
        ..SentSettings::default()
    }));
    let (wt, rt) = (Arc::clone(&whole_tally), Arc::clone(&rem_tally));
    let entry = BandTerms {
        bands: (-100, -11),
        limit_percent: 60,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    };
    let hold = Hold {
        enforce: true,
        share: Hold::FOLLOWS,
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let mut room = room_holding(
        hold,
        move |_| {
            let tokens = LoadLimitRule {
                reopen: 50,
                ..load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&wt))
            };
            let uncached = LoadLimitRule {
                index: 1,
                reopen: 50,
                uncached: 1.0,
                left: Some(Arc::clone(&rt)),
                ..load_limit(&[], 500.0, None)
            };
            vec![tokens, uncached]
        },
        16,
    );
    room.load_limits.waits(true);
    let mut now = Instant::now();
    let all_workers = Arc::clone(&room.workers);
    let all_ids = room.ids.clone();
    let mut active: Vec<usize> = (0..16).collect();
    let restaff = |room: &mut Room, active: &[usize], report_all: bool, at: Instant| {
        let ws: Arc<[Arc<dyn Worker>]> = active
            .iter()
            .map(|&i| Arc::clone(&all_workers[i]))
            .collect();
        let ids: Vec<_> = active.iter().map(|&i| all_ids[i]).collect();
        let mut pairs = Vec::new();
        for (pos, &orig) in active.iter().enumerate() {
            if report_all || orig % 3 != 0 {
                pairs.push((pos, 0));
            }
        }
        room.workers = ws;
        room.ids = ids;
        let loads = room.loads(&pairs, at);
        room.staffed(&loads, at);
    };
    room.admitted.turn(|| 2, &room.clock, now);
    restaff(&mut room, &active, true, now);

    let probe_parts = [
        Part {
            tokens: 1,
            uncached: 1,
            output: 0,
        },
        Part {
            tokens: 100,
            uncached: 50,
            output: 0,
        },
        Part {
            tokens: 300,
            uncached: 200,
            output: 0,
        },
        Part {
            tokens: 500,
            uncached: 500,
            output: 0,
        },
        Part {
            tokens: 600,
            uncached: 300,
            output: 0,
        },
        Part {
            tokens: 1000,
            uncached: 0,
            output: 0,
        },
        Part {
            tokens: 1001,
            uncached: 501,
            output: 0,
        },
    ];
    let mut live_seeds: Vec<u64> = Vec::new();
    let mut seed = 1_u64;
    for step in 0..240_usize {
        now += Duration::from_millis(5);
        match next() % 10 {
            0..=3 => {
                let w = usize::try_from(next() % room.workers.len() as u64).unwrap_or(0);
                let tokens = u32::try_from(20 + next() % 400).unwrap_or(20);
                let uncached = u32::try_from(next() % u64::from(tokens + 1)).unwrap_or(0);
                let part = Part {
                    tokens,
                    uncached,
                    output: 0,
                };
                if room.pick(seed, w, part) {
                    live_seeds.push(seed);
                    seed += 1;
                }
            }
            4..=5 if !live_seeds.is_empty() => {
                let idx = usize::try_from(next() % live_seeds.len() as u64).unwrap_or(0);
                let k = live_seeds.swap_remove(idx);
                if next().is_multiple_of(2) {
                    room.admitted.unbook(Key::Seed(k), FIRST);
                } else {
                    let w = usize::try_from(next() % room.workers.len() as u64).unwrap_or(0);
                    let tokens = u32::try_from(20 + next() % 300).unwrap_or(20);
                    room.admitted.sent_booked(
                        (0, Key::Seed(k)),
                        FIRST,
                        (room.ids[w], 0),
                        (
                            Part {
                                tokens,
                                uncached: 0,
                                output: 0,
                            },
                            Some(16),
                        ),
                    );
                }
            }
            6 => {
                let hosts = match next() % 3 {
                    0 => 1,
                    1 => 2,
                    _ => 3,
                };
                room.admitted.turn(|| hosts, &room.clock, now);
            }
            7 => {
                let w = usize::try_from(next() % room.workers.len() as u64).unwrap_or(0);
                let status = if next().is_multiple_of(2) {
                    WorkerStatus::Ready
                } else {
                    WorkerStatus::NotReady
                };
                room.workers[w].set_status(status);
                room.admitted.swept(&room.clock, now);
            }
            8 => {
                if active.len() > 6 && next().is_multiple_of(2) {
                    let drop_at = usize::try_from(next() % active.len() as u64).unwrap_or(0);
                    active.remove(drop_at);
                } else if active.len() < 16 {
                    if let Some(missing) = (0..16).find(|i| !active.contains(i)) {
                        active.push(missing);
                    }
                }
                restaff(&mut room, &active, next().is_multiple_of(2), now);
            }
            _ => {
                room.admitted.swept(&room.clock, now);
            }
        }
        assert_matches_oracle(
            &room.load_limits,
            2,
            &probe_parts,
            &format!("dual step={step}"),
        );
    }

    // 2. Heterogeneous running-window capacities including `cap == INF`, plus panic/recovery.
    let rw_room = room_holding(
        sizing(COUNT_ONLY),
        |_| {
            vec![
                LoadLimitRule {
                    capacity: Some(OwnLimit::RunningWindow),
                    rest: 100,
                    ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, None)
                },
                LoadLimitRule {
                    index: 1,
                    ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
                },
            ]
        },
        4,
    );
    rw_room.load_limits.waits(true);
    let rw_snapshot = |windows: [i32; 4], at: Instant| {
        let reports = windows.into_iter().enumerate().map(|(w, win)| {
            let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
            report.sampled_at = Some(at);
            report.loads[0].max_running_requests = win;
            (rw_room.workers[w].url().to_owned(), report)
        });
        LoadSnapshot::from_loads_for_test(reports.collect())
    };
    rw_room.staffed(&rw_snapshot([200, 500, 0, 300], now), now);
    let rw_parts = [of(10), of(200), of(201), of(400), of(600)];
    assert_matches_oracle(&rw_room.load_limits, 1, &rw_parts, "rw with cap=INF");

    // Give worker 2 a finite window, then panic and recover worker 0.
    let t1 = now + Duration::from_secs(1);
    rw_room.staffed(&rw_snapshot([200, 500, 150, 300], t1), t1);
    assert!(rw_room.pick(1, 0, of(100)));
    assert!(rw_room.pick(2, 1, of(250)));
    assert_matches_oracle(&rw_room.load_limits, 1, &rw_parts, "rw all finite");

    let armed = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let w0_url = rw_room.workers[0].url().to_owned();
    let _hook = load_panics::on_worker_load(move |w| {
        if armed_cb.load(SeqCst) && w.url() == w0_url {
            std::panic::panic_any("injected worker 0 load panic");
        }
    });
    rw_room.workers[0].increment_load();
    assert_matches_oracle(&rw_room.load_limits, 1, &rw_parts, "rw after panic");
    armed.store(false, SeqCst);
    rw_room
        .admitted
        .swept(&rw_room.clock, now + Duration::from_secs(2));
    assert_matches_oracle(&rw_room.load_limits, 1, &rw_parts, "rw after recovery");

    // 3. Hybrid sends+request and pure report+request rules with share changes and hear_no_report.
    let req_hold = Hold {
        enforce: true,
        share: Hold::FOLLOWS,
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let req_room = room_holding(
        req_hold,
        |_| {
            let hybrid = LoadLimitRule {
                reopen: 50,
                request_terms: super::super::RequestTerms {
                    prompt: 0.0,
                    output: 1.0,
                },
                ..load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, None)
            };
            let pure_req = LoadLimitRule {
                index: 1,
                reopen: 50,
                loads: true,
                request_terms: super::super::RequestTerms {
                    prompt: 1.0,
                    output: 0.5,
                },
                ..load_limit(&[(CostTerm::Load(LoadField::Running), 100.0)], 800.0, None)
            };
            vec![hybrid, pure_req]
        },
        6,
    );
    req_room.load_limits.waits(true);
    let t2 = now + Duration::from_secs(3);
    req_room.admitted.turn(|| 2, &req_room.clock, t2);
    let loads = req_room.loads(&[(0, 0), (1, 2), (2, 4), (3, 6), (4, 1), (5, 7)], t2);
    req_room.staffed(&loads, t2);
    let req_parts = [
        Part {
            tokens: 0,
            uncached: 0,
            output: 0,
        },
        Part {
            tokens: 100,
            uncached: 0,
            output: 50,
        },
        Part {
            tokens: 400,
            uncached: 0,
            output: 300,
        },
        Part {
            tokens: 700,
            uncached: 0,
            output: 200,
        },
        Part {
            tokens: 1001,
            uncached: 0,
            output: 10,
        },
    ];
    assert_matches_oracle(&req_room.load_limits, 2, &req_parts, "req initial");
    for step in 0..40_usize {
        let at = t2 + Duration::from_millis(10 * (step as u64 + 1));
        match step % 4 {
            0 => {
                let w = step % 6;
                let _ = req_room.pick(
                    step as u64 + 1,
                    w,
                    Part {
                        tokens: 150,
                        uncached: 0,
                        output: 50,
                    },
                );
            }
            1 => {
                let hosts = if step % 8 == 1 { 1 } else { 3 };
                req_room.admitted.turn(|| hosts, &req_room.clock, at);
            }
            2 => {
                let loads = req_room.loads(
                    &[
                        (0, (step % 5) as i32),
                        (1, 3),
                        (2, 6),
                        (3, 1),
                        (4, 7),
                        (5, 0),
                    ],
                    at,
                );
                req_room.staffed(&loads, at);
            }
            _ => {
                req_room.admitted.unbook(Key::Seed(step as u64 - 2), FIRST);
            }
        }
        assert_matches_oracle(
            &req_room.load_limits,
            2,
            &req_parts,
            &format!("req step={step}"),
        );
    }
    req_room.admitted.hear_no_report();
    assert_matches_oracle(&req_room.load_limits, 2, &req_parts, "req hear_no_report");

    // 4. Unobservable `without_runtime_state` workers with heterogeneous capacities and equal ties.
    use smg_worker::test_support::without_runtime_state;
    let mut unobs_room = room_holding(
        sizing(COUNT_ONLY),
        |_| {
            vec![
                LoadLimitRule {
                    capacity: Some(OwnLimit::RunningWindow),
                    rest: 100,
                    ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
                },
                LoadLimitRule {
                    index: 1,
                    ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, None)
                },
            ]
        },
        4,
    );
    unobs_room.workers = unobs_room
        .workers
        .iter()
        .map(|w| without_runtime_state(Arc::clone(w)))
        .collect();
    unobs_room.load_limits.waits(true);
    let t3 = now + Duration::from_secs(4);
    let unobs_snap = |windows: [i32; 4], at: Instant| {
        let reports = windows.into_iter().enumerate().map(|(w, win)| {
            let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
            report.sampled_at = Some(at);
            report.loads[0].max_running_requests = win;
            (unobs_room.workers[w].url().to_owned(), report)
        });
        LoadSnapshot::from_loads_for_test(reports.collect())
    };
    unobs_room.staffed(&unobs_snap([10, 20, 15, 30], t3), t3);
    let unobs_parts = [of(0), of(20), of(40), of(60), of(101)];
    for step in 0..24_usize {
        match step % 3 {
            0 => {
                let w = step % 4;
                unobs_room.workers[w].increment_load();
            }
            1 => {
                let w = step % 4;
                let _ = unobs_room.pick(step as u64 + 1, w, of(15));
            }
            _ => {
                let w = step % 4;
                unobs_room.workers[w].decrement_load();
            }
        }
        let _ = unobs_room
            .admitted
            .recheck_unobservable_in_flight(&unobs_room.load_limits);
        assert_matches_oracle(
            &unobs_room.load_limits,
            1,
            &unobs_parts,
            &format!("unobs step={step}"),
        );
    }
}

#[test]
fn segtree_search_probes_scale_logarithmically_with_worker_count() {
    for workers in [64_usize, 512, 4096] {
        let log_w = workers.ilog2() as usize;
        // Single-rule pool where only the last worker (index W - 1) has 600 room.
        let room = limited(COUNT_ONLY, TOKENS, workers);
        for w in 0..workers {
            let used = if w + 1 == workers { 400 } else { 900 };
            assert!(room.pick(w as u64 + 1, w, of(used)));
        }
        assert_eq!(room.load_limits.measure(0).room, 600.0, "w={workers}");

        sizing_tests::reset_probes();
        assert!(!room.load_limits.fits(of(601), FIRST), "w={workers}");
        assert_eq!(
            sizing_tests::probes(),
            0,
            "failed fit must reject at root in O(1) (w={workers})"
        );

        sizing_tests::reset_probes();
        assert!(room.load_limits.fits(of(500), FIRST), "w={workers}");
        let single_hit = sizing_tests::probes();
        assert!(
            single_hit <= log_w + 1,
            "succeeding fit targeting last worker of {workers} probed {single_hit} nodes (expected <= {})",
            log_w + 1
        );

        // Dual-rule (tokens, uncached) pool where workers 0..W-1 fail uncached and only W-1 fits.
        let wt = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rt = Arc::new(DispatchCredit::new(SentSettings {
            uncached_floor: Some(16),
            ..SentSettings::default()
        }));
        let (w_rule, r_rule) = (Arc::clone(&wt), Arc::clone(&rt));
        let dual = room_holding(
            sizing(COUNT_ONLY),
            move |_| {
                vec![
                    load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&w_rule)),
                    LoadLimitRule {
                        index: 1,
                        uncached: 1.0,
                        left: Some(Arc::clone(&r_rule)),
                        ..load_limit(&[], 500.0, None)
                    },
                ]
            },
            workers,
        );
        dual.load_limits.waits(true);
        restated(&dual);
        for w in 0..workers {
            let part = if w + 1 == workers {
                Part {
                    tokens: 400,
                    uncached: 100,
                    output: 0,
                }
            } else {
                Part {
                    tokens: 100,
                    uncached: 450,
                    output: 0,
                }
            };
            assert!(dual.pick(w as u64 + 1, w, part));
        }
        let _ = dual.load_limits.measure(0);

        sizing_tests::reset_probes();
        assert!(
            dual.load_limits.fits(
                Part {
                    tokens: 300,
                    uncached: 300,
                    output: 0,
                },
                FIRST,
            ),
            "w={workers}"
        );
        let dual_hit = sizing_tests::probes();
        assert!(
            dual_hit <= log_w + 1,
            "dual-rule fit targeting last worker of {workers} probed {dual_hit} nodes (expected <= {})",
            log_w + 1
        );

        sizing_tests::reset_probes();
        assert!(
            !dual.load_limits.fits(
                Part {
                    tokens: 300,
                    uncached: 401,
                    output: 0,
                },
                FIRST,
            ),
            "w={workers}"
        );
        assert_eq!(
            sizing_tests::probes(),
            0,
            "dual-rule failed fit ruled out by rule 1 must reject at root (w={workers})"
        );

        sizing_tests::reset_probes();
        assert!(
            !dual.load_limits.fits(
                Part {
                    tokens: 601,
                    uncached: 100,
                    output: 0,
                },
                FIRST,
            ),
            "w={workers}"
        );
        let dual_split_miss = sizing_tests::probes();
        assert!(
            dual_split_miss <= 2 * log_w + 2,
            "dual-rule split miss on {workers} workers probed {dual_split_miss} nodes (expected <= {})",
            2 * log_w + 2
        );
    }
}

#[test]
fn sizing_shared_credit_release_invalidates_cached_fit_bounds() {
    use crate::engine::view::{Candidate, LoadRow, RequestFacts};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    tally.count_ended();
    let tally_rule = Arc::clone(&tally);
    let room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            vec![load_limit(
                &[(CostTerm::SentTokens, 1.0)],
                100.0,
                Some(&tally_rule),
            )]
        },
        1,
    );
    room.load_limits.waits(true);
    restated(&room);

    let send_at = Instant::now();
    let sent_micros = room.clock.micros(send_at);
    let lease = Lease {
        issued_micros: sent_micros,
        tokens: 80,
        ..Lease::default()
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, of(80)));
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    assert!(room
        .admitted
        .sent_booked((0, Key::Seed(1)), FIRST, (room.ids[0], 0), (of(80), None)));
    assert_eq!(room.load_limits.measure(0).room, 20.0);
    assert!(!room.load_limits.fits(of(50), FIRST));

    // A scorer reading a newer supplied snapshot releases the 80-token credit without dirtying sizing.
    let candidate = Candidate {
        id: room.ids[0],
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sent_micros + 1_000,
        ..Candidate::default()
    };
    let released = tally.pass(&RequestFacts::default()).counts(&candidate);
    assert_eq!(released.tokens, 0);

    assert!(
        room.load_limits.fits(of(50), FIRST),
        "50-token ticket must fit after shared DispatchCredit release lowers held tokens to 0"
    );
    assert_eq!(room.load_limits.measure(0).room, 100.0);
}

#[test]
fn sizing_unobservable_measure_breaks_equal_most_ties_by_lowest_slot() {
    use smg_worker::test_support::without_runtime_state;

    let mut room = room_holding(
        sizing(COUNT_ONLY),
        |_| {
            vec![
                LoadLimitRule {
                    capacity: Some(OwnLimit::RunningWindow),
                    rest: 100,
                    ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
                },
                LoadLimitRule {
                    index: 1,
                    ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, None)
                },
            ]
        },
        2,
    );
    room.workers = room
        .workers
        .iter()
        .map(|w| without_runtime_state(Arc::clone(w)))
        .collect();
    room.load_limits.waits(true);

    // Slot 0: cap 10, 4 guards + 1 pick = live 5 -> most 5, mark 10 (ratio 0.5).
    // Slot 1: cap 20, 14 guards + 1 pick = live 15 -> most 5, mark 20 (ratio 0.25).
    // Rule 1: both at 60/100 tokens -> most 40, mark 100 (ratio 0.4).
    let now = Instant::now();
    let reports = [10_i32, 20].into_iter().enumerate().map(|(w, win)| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(now);
        report.loads[0].max_running_requests = win;
        (room.workers[w].url().to_owned(), report)
    });
    room.staffed(&LoadSnapshot::from_loads_for_test(reports.collect()), now);
    for _ in 0..4 {
        room.workers[0].increment_load();
    }
    for _ in 0..14 {
        room.workers[1].increment_load();
    }
    assert!(room.pick(1, 0, of(60)));
    assert!(room.pick(2, 1, of(60)));
    let _ = room
        .admitted
        .recheck_unobservable_in_flight(&room.load_limits);

    let got = room.load_limits.measure(0);
    let oracle = sizing_tests::linear_oracle_measure(&room.load_limits, 0);
    assert_eq!(
        got, oracle,
        "unobservable equal-most tie must keep slot 0 (5/10 = 0.5 > 0.4) so token rule wins"
    );
    assert_eq!(got.token, 1.0);
    assert_eq!(got.room, 40.0);
}

#[test]
fn sizing_unobservable_measure_tree_growth_with_unbounded_worker_omits_rule() {
    use smg_worker::test_support::without_runtime_state;

    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
        }],
        sizing(COUNT_ONLY),
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("admission on");
    limits.waits(true);
    let admitted = Arc::new(admitted);
    let clock = Arc::new(DecisionClock::new());
    let w3: Arc<[Arc<dyn Worker>]> = list(0, 3)
        .iter()
        .map(|w| without_runtime_state(Arc::clone(w)))
        .collect();
    let ids3: Vec<_> = w3.iter().map(|w| worker_id(&**w)).collect();
    let w2: Arc<[Arc<dyn Worker>]> = w3[..2].iter().cloned().collect();
    let ids2 = ids3[..2].to_vec();
    let snap = |ws: &[Arc<dyn Worker>], wins: &[i32], at: Instant| {
        let reports = ws.iter().zip(wins).map(|(w, &win)| {
            let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
            report.sampled_at = Some(at);
            report.loads[0].max_running_requests = win;
            (w.url().to_owned(), report)
        });
        Arc::new(LoadSnapshot::from_loads_for_test(reports.collect()))
    };
    let now = Instant::now();
    let s2 = snap(&w2, &[100, 100], now);
    admitted.staffed(&limits, 0, (&w2, &*ids2, None), Some(&s2), &clock, now);
    assert_eq!(limits.measure(0).room, 100.0);

    // Dirty slot 0 via pick so both old (unobs_max) and new (drain) unlock inside `measure`.
    let target0 = Target {
        id: ids2[0],
        ..Target::default()
    };
    assert!(admitted.record(Key::Seed(1), &limits, of(0), FIRST, &target0));

    let adm_cb = Arc::clone(&admitted);
    let lim_cb = Arc::clone(&limits);
    let clk_cb = Arc::clone(&clock);
    let w3_cb = Arc::clone(&w3);
    let ids3_cb = ids3.clone();
    let t1 = now + Duration::from_secs(1);
    at_the_in_flight_read(move || {
        // Join unbounded worker at slot 2, growing SegTree 2 -> 4 with cap = INF.
        let s3 = snap(&w3_cb, &[100, 100, 0], t1);
        adm_cb.staffed(
            &lim_cb,
            0,
            (&w3_cb, &*ids3_cb, None),
            Some(&s3),
            &clk_cb,
            t1,
        );
    });

    assert_eq!(
        limits.measure(0),
        Measure::NONE,
        "unbounded worker joining across unlock must omit rule rather than mixing old root with INF"
    );
}

#[test]
fn sizing_share_change_lookup_observes_one_consistent_generation() {
    use parking_lot::Mutex;

    let room = room_holding(
        Hold {
            enforce: true,
            share: Hold::FOLLOWS,
            ..sizing(COUNT_ONLY)
        },
        |_| {
            vec![LoadLimitRule {
                capacity: Some(OwnLimit::RunningWindow),
                rest: 100,
                reopen: 50,
                ..load_limit(
                    &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 1.0)],
                    10.0,
                    None,
                )
            }]
        },
        2,
    );
    room.load_limits.waits(true);
    let now = Instant::now();
    room.admitted.turn(|| 2, &room.clock, now);
    let reports = [100_i32, 80].into_iter().enumerate().map(|(w, win)| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(now);
        report.loads[0].max_running_requests = win;
        (room.workers[w].url().to_owned(), report)
    });
    room.staffed(&LoadSnapshot::from_loads_for_test(reports.collect()), now);
    for w in 0..2 {
        for _ in 0..30 {
            room.workers[w].increment_load();
        }
    }
    assert!(!room.load_limits.fits(of(100), FIRST));
    assert!(!room.load_limits.fits(of(80), FIRST));

    let observed: Arc<Mutex<Option<(bool, bool)>>> = Arc::new(Mutex::new(None));
    let lim_cb = Arc::clone(&room.load_limits);
    let obs_cb = Arc::clone(&observed);
    at_the_in_flight_read(move || {
        let f101 = lim_cb.fits(of(100), FIRST);
        let f81 = lim_cb.fits(of(80), FIRST);
        *obs_cb.lock() = Some((f101, f81));
    });

    room.admitted.turn(|| 1, &room.clock, now);
    if let Some((f101, f81)) = *observed.lock() {
        assert_eq!(
            f101, f81,
            "host-share change must never expose partially rebuilt bounds (cost 101={f101}, cost 81={f81})"
        );
    }
    assert!(room.load_limits.fits(of(100), FIRST));
    assert!(room.load_limits.fits(of(80), FIRST));

    room.admitted.turn(|| 2, &room.clock, now);
    assert!(!room.load_limits.fits(of(100), FIRST));
    assert!(!room.load_limits.fits(of(80), FIRST));
    room.workers[0].increment_load();
    room.workers[0].decrement_load();
    assert_eq!(sizing_tests::dirty_slots(&room.load_limits, 0), vec![0]);

    let dirty_obs: Arc<Mutex<Option<(bool, bool)>>> = Arc::new(Mutex::new(None));
    let lim_cb2 = Arc::clone(&room.load_limits);
    let obs_cb2 = Arc::clone(&dirty_obs);
    at_the_in_flight_read(move || {
        let f101 = lim_cb2.fits(of(100), FIRST);
        let f81 = lim_cb2.fits(of(80), FIRST);
        *obs_cb2.lock() = Some((f101, f81));
    });

    room.admitted.turn(|| 1, &room.clock, now);
    assert_eq!(
        *dirty_obs.lock(),
        Some((false, false)),
        "lookup during first unlocked refresh before commit must observe old generation"
    );
    assert!(room.load_limits.fits(of(100), FIRST));
    assert!(room.load_limits.fits(of(80), FIRST));
}

#[test]
fn sizing_unrelated_credit_release_causes_zero_worker_reads() {
    use std::sync::atomic::AtomicUsize;

    use crate::engine::view::{Candidate, LoadRow, RequestFacts};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    tally.count_ended();
    let tally_rule = Arc::clone(&tally);
    let room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            vec![load_limit(
                &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 10.0)],
                100.0,
                Some(&tally_rule),
            )]
        },
        4,
    );
    room.load_limits.waits(true);
    restated(&room);

    let send_at = Instant::now();
    let sent_micros = room.clock.micros(send_at);
    for w in 0..4 {
        let lease = Lease {
            issued_micros: sent_micros,
            tokens: 40,
            ..Lease::default()
        };
        let target = Target {
            id: room.ids[w],
            ..Target::default()
        };
        assert!(room.pick(w as u64 + 1, w, of(40)));
        tally.dispatched(&lease, &target, Side::Single, 0, || true);
        assert!(room.admitted.sent_booked(
            (0, Key::Seed(w as u64 + 1)),
            FIRST,
            (room.ids[w], 0),
            (of(40), None)
        ));
    }
    assert_eq!(room.load_limits.measure(0).room, 60.0);

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = load_panics::on_worker_load(move |_| {
        reads_cb.fetch_add(1, SeqCst);
    });

    let other_tally = DispatchCredit::new(SentSettings::default());
    let other_id = worker_id(&*list(10, 1)[0]);
    let other_lease = Lease {
        issued_micros: sent_micros,
        tokens: 50,
        ..Lease::default()
    };
    let other_target = Target {
        id: other_id,
        ..Target::default()
    };
    other_tally.dispatched(&other_lease, &other_target, Side::Single, 0, || true);
    let other_cand = Candidate {
        id: other_id,
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sent_micros + 1_000,
        ..Candidate::default()
    };
    let _ = other_tally
        .pass(&RequestFacts::default())
        .counts(&other_cand);

    assert_eq!(room.load_limits.measure(0).room, 60.0);
    assert!(!room.load_limits.fits(of(70), FIRST));
    assert_eq!(
        reads.swap(0, SeqCst),
        0,
        "credit release on unrelated DispatchCredit must trigger 0 worker reads"
    );

    tally.dispatched(&other_lease, &other_target, Side::Single, 0, || true);
    let _ = tally.pass(&RequestFacts::default()).counts(&other_cand);
    assert_eq!(room.load_limits.measure(0).room, 60.0);
    assert!(!room.load_limits.fits(of(70), FIRST));
    assert_eq!(
        reads.swap(0, SeqCst),
        0,
        "credit release for unrelated worker on shared DispatchCredit must trigger 0 worker reads"
    );

    let own_cand = Candidate {
        id: room.ids[0],
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sent_micros + 1_000,
        ..Candidate::default()
    };
    let _ = tally.pass(&RequestFacts::default()).counts(&own_cand);
    assert!(room.load_limits.fits(of(70), FIRST));
    assert_eq!(room.load_limits.measure(0).room, 100.0);
    let own_reads = reads.swap(0, SeqCst);
    assert!(
        own_reads <= 2,
        "credit release on worker 0 must refresh only worker 0 (got {own_reads} reads)"
    );
}

#[test]
fn sizing_share_change_does_not_hide_busy_refresh() {
    use std::sync::{mpsc, Barrier};

    use crate::tracking::rank_credit::tests as rank_credit_tests;

    let hold = Hold {
        enforce: true,
        share: Hold::FOLLOWS,
        ..sizing(COUNT_ONLY)
    };
    let tally1 = Arc::new(DispatchCredit::new(SentSettings::default()));
    tally1.count_ended();
    let mut r0 = load_limit(
        &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 10.0)],
        100.0,
        None,
    );
    r0.pool = 0;
    let mut r1 = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally1));
    r1.pool = 1;
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![r0, r1], hold, [0]);
    let lim = admitted.load_limits(0, MODEL).expect("admission on");
    lim.waits(true);
    let clock = DecisionClock::new();
    let now = Instant::now();
    admitted.turn(|| 1, &clock, now);

    let p0 = list(0, 1);
    let p1 = list(10, 1);
    let ids0 = [worker_id(&*p0[0])];
    let ids1 = [worker_id(&*p1[0])];
    let loads = LoadSnapshot::from_loads_for_test(
        [&p0[0], &p1[0]]
            .into_iter()
            .map(|w| {
                let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
                report.sampled_at = Some(now);
                (w.url().to_owned(), report)
            })
            .collect(),
    );
    admitted.staffed(&lim, 0, (&p0, &ids0, None), Some(&loads), &clock, now);
    admitted.staffed(&lim, 1, (&p1, &ids1, None), Some(&loads), &clock, now);
    for _ in 0..8 {
        p0[0].increment_load();
    }
    assert_eq!(lim.measure(0).room, 20.0);
    assert!(!lim.fits(of(60), FIRST));

    // Dirty pool 1 (sent.tokens with takes_ends) so `publish_share` drains pool 0 first and
    // releases pool 0's lock, then pauses inside pool 1's drain before reacquiring both locks.
    let lease = Lease {
        issued_micros: clock.micros(now),
        tokens: 10,
        ..Lease::default()
    };
    let target1 = Target {
        id: ids1[0],
        ..Target::default()
    };
    tally1.dispatched(&lease, &target1, Side::Single, 0, || true);
    admitted.sent(ids1[0], 0, of(10));

    let (parked_tx, parked_rx) = mpsc::channel();
    let release_reader = Arc::new(Barrier::new(2));
    let rel_hook = Arc::clone(&release_reader);
    let p0_w = Arc::clone(&p0[0]);
    let lim_reader = Arc::clone(&lim);
    let reader_handle: Arc<parking_lot::Mutex<Option<thread::JoinHandle<bool>>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let handle_slot = Arc::clone(&reader_handle);

    rank_credit_tests::at_the_watch_step(move || {
        for _ in 0..6 {
            p0_w.decrement_load();
        }
        let rel_b = Arc::clone(&rel_hook);
        let lim_b = Arc::clone(&lim_reader);
        let h = thread::spawn(move || {
            at_the_in_flight_read(move || {
                let _ = parked_tx.send(());
                rel_b.wait();
            });
            lim_b.fits(of(60), FIRST)
        });
        *handle_slot.lock() = Some(h);
        parked_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("reader parked inside pool 0 live read");
    });

    admitted.turn(|| 2, &clock, now);

    // Pool 0's busy reader is still parked mid-read; a concurrent lookup must still see the
    // newly freed 80 room rather than the replayed stale 20-room snapshot.
    let concurrent_fit = lim.fits(of(60), FIRST);
    release_reader.wait();
    let reader_fit = reader_handle
        .lock()
        .take()
        .expect("reader spawned")
        .join()
        .expect("reader joined");
    assert!(reader_fit, "busy reader must see room 80");
    assert!(
        concurrent_fit,
        "share publication must not hide an unfinished busy refresh and expose stale 20 room"
    );
}

#[test]
fn sizing_watch_registration_covers_rows_read_by_flying_live() {
    use crate::{
        engine::view::{Candidate, LoadRow, RequestFacts},
        tracking::rank_credit::tests as rank_credit_tests,
    };

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    tally.count_ended();
    let tally_rule = Arc::clone(&tally);
    let mut room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            vec![load_limit(
                &[(CostTerm::SentTokens, 1.0)],
                100.0,
                Some(&tally_rule),
            )]
        },
        0,
    );
    room.workers = [ranked("http://wide-watch:8000", None, Some(2))].into();
    room.ids = vec![worker_id(&*room.workers[0])];
    room.load_limits.waits(true);
    restated(&room);

    let send_at = Instant::now();
    let sent_micros = room.clock.micros(send_at);
    let lease10 = Lease {
        issued_micros: sent_micros,
        tokens: 10,
        ..Lease::default()
    };
    let rank0 = Target {
        id: room.ids[0],
        dp_rank: 0,
        ..Target::default()
    };
    tally.dispatched(&lease10, &rank0, Side::Single, 0, || true);
    room.admitted.sent(room.ids[0], 0, of(10));

    // Simulate an older generation sharing `tally` inserting an 80-token rank 1 right after
    // rank 0's watch registration.
    let tally_hook = Arc::clone(&tally);
    let wid = room.ids[0];
    rank_credit_tests::at_the_watch_step(move || {
        let lease80 = Lease {
            issued_micros: sent_micros,
            tokens: 80,
            ..Lease::default()
        };
        let rank1 = Target {
            id: wid,
            dp_rank: 1,
            ..Target::default()
        };
        tally_hook.dispatched(&lease80, &rank1, Side::Single, 0, || true);
    });

    let _ = room.load_limits.measure(0);

    // Release rank 1's 80 tokens through a scorer reading a newer report.
    let cand_rank1 = Candidate {
        id: room.ids[0],
        dp_rank: 1,
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sent_micros + 1_000,
        ..Candidate::default()
    };
    let _ = tally.pass(&RequestFacts::default()).counts(&cand_rank1);

    assert!(
        room.load_limits.fits(of(50), FIRST),
        "releasing rank 1's 80 tokens must leave >= 50 room (not stale 10 from an unwatched row)"
    );
    assert_eq!(room.load_limits.measure(0).room, 90.0);

    // Also verify when rank 1 already exists in the tally snapshot read by `flying_live`:
    // watching it invalidates the cached 10-room bound when rank 1 releases.
    let lease80 = Lease {
        issued_micros: sent_micros + 2_000,
        tokens: 80,
        ..Lease::default()
    };
    let rank1 = Target {
        id: room.ids[0],
        dp_rank: 1,
        ..Target::default()
    };
    tally.dispatched(&lease80, &rank1, Side::Single, 0, || true);
    room.admitted.sent(room.ids[0], 1, of(80));
    assert_eq!(room.load_limits.measure(0).room, 10.0);
    assert!(!room.load_limits.fits(of(50), FIRST));

    let cand_rank1_later = Candidate {
        id: room.ids[0],
        dp_rank: 1,
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sent_micros + 3_000,
        ..Candidate::default()
    };
    let _ = tally
        .pass(&RequestFacts::default())
        .counts(&cand_rank1_later);
    assert!(
        room.load_limits.fits(of(50), FIRST),
        "releasing watched rank 1 must invalidate cached 10 room"
    );
    assert_eq!(room.load_limits.measure(0).room, 90.0);
}

#[test]
fn notify_watchers_drops_last_since_outside_locks_during_reload() {
    use std::sync::mpsc;

    use crate::engine::view::{Candidate, LoadRow, RequestFacts};

    let tally_shared = Arc::new(DispatchCredit::new(SentSettings::default()));
    tally_shared.count_ended();
    let tally_old = Arc::new(DispatchCredit::new(SentSettings::default()));
    tally_old.count_ended();

    let s_rule = Arc::clone(&tally_shared);
    let o_rule = Arc::clone(&tally_old);
    let room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            vec![
                load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&s_rule)),
                load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&o_rule)),
            ]
        },
        1,
    );
    room.load_limits.waits(true);
    restated(&room);

    let send_at = Instant::now();
    let sent_micros = room.clock.micros(send_at);
    let wid = room.ids[0];
    let lease = Lease {
        issued_micros: sent_micros,
        tokens: 40,
        ..Lease::default()
    };
    let target = Target {
        id: wid,
        ..Target::default()
    };
    tally_shared.dispatched(&lease, &target, Side::Single, 0, || true);
    tally_old.dispatched(&lease, &target, Side::Single, 0, || true);
    room.admitted.sent(wid, 0, of(40));
    assert_eq!(room.load_limits.measure(0).room, 60.0);

    // Drop the external reference to `tally_old` so `room`'s retired `LoadLimits` owns its last
    // reference, matching a document reload that drops an unshared credit.
    drop(tally_old);

    let room_slot = Arc::new(parking_lot::Mutex::new(Some(room)));
    let (done_tx, done_rx) = mpsc::channel();
    let tally_t = Arc::clone(&tally_shared);
    thread::spawn(move || {
        let drop_slot = Arc::clone(&room_slot);
        at_the_dirty_step(move || {
            drop(drop_slot.lock().take());
        });
        let cand = Candidate {
            id: wid,
            load: Some(LoadRow::default()),
            load_sampled_at_micros: sent_micros + 1_000,
            ..Candidate::default()
        };
        let _ = tally_t.pass(&RequestFacts::default()).counts(&cand);
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("notify_watchers must not deadlock when dropping last Arc<Since> during reload");
}
