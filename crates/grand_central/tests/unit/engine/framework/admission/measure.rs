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
    member1.load.restating.store(1, SeqCst);
    member1.load.rejudge.store(false, SeqCst);

    room.admitted.turn(|| 1, &room.clock, now);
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

#[test]
fn measure_prefers_request_rules_and_left_by_ranks_by_request_room() {
    let req_measure = Measure {
        room: 40.0,
        request_room: 40.0,
        whole: 100.0,
        request: 20.0,
        token: 0.0,
        uncached: 0.0,
        request_terms: RequestTerms {
            prompt: 1.0,
            output: 2.0,
        },
        pool: FIRST,
    };
    let a = Part {
        tokens: 5,
        uncached: 0,
        output: 0,
    };
    let b = Part {
        tokens: 15,
        uncached: 0,
        output: 5,
    };
    let over = Part {
        tokens: 20,
        uncached: 0,
        output: 10,
    };
    assert_eq!(req_measure.left_by(a, FIRST), Some(35.0));
    assert_eq!(req_measure.left_by(b, FIRST), Some(15.0));
    assert_eq!(req_measure.left_by(over, FIRST), None);

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally_r));
            let mut req = load_limit(&[(QUEUED, 15.0)], 100.0, None);
            req.index = 1;
            req.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            vec![sends, req]
        },
        1,
    );
    room.load_limits.waits(true);
    restated(&room);
    assert!(room.pick(1, 0, of(1)));
    let m = room.load_limits.measure(0);
    assert_eq!(
        m.request_terms,
        RequestTerms {
            prompt: 1.0,
            output: 0.0,
        },
        "measure must select the request.* rule (55% room) over non-request sent.requests (50% room)"
    );
    assert!((m.request_room - 55.0).abs() < 1e-6);
}

#[test]
fn request_arrival_and_measure_read_published_room_without_locking_sizing_members() {
    use std::sync::mpsc;

    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut prompt_rule = load_limit(&[(QUEUED, 10.0)], 100.0, None);
            prompt_rule.index = 1;
            prompt_rule.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut out_rule =
                load_limit(&[(CostTerm::Load(LoadField::Running), 10.0)], 100.0, None);
            out_rule.index = 2;
            out_rule.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            vec![sends, prompt_rule, out_rule]
        },
        2,
    );
    let now = Instant::now();
    let mut r0 = one_rank_load_reqs_only(2, 0.0, 0.0);
    r0.loads[0].num_running_reqs = 9;
    r0.sampled_at = Some(now);
    let mut r1 = one_rank_load_reqs_only(9, 0.0, 0.0);
    r1.loads[0].num_running_reqs = 2;
    r1.sampled_at = Some(now);
    let snap = LoadSnapshot::from_loads_for_test(vec![
        (room.workers[0].url().to_owned(), r0),
        (room.workers[1].url().to_owned(), r1),
    ]);
    room.staffed(&snap, now);

    let p_fits_w0 = Part {
        tokens: 70,
        uncached: 0,
        output: 5,
    };
    let p_split = Part {
        tokens: 50,
        uncached: 0,
        output: 50,
    };
    let (got, watcher) = sizing_tests::while_members_locked(&room.load_limits, 0, || {
        let limits = Arc::clone(&room.load_limits);
        let handle = thread::spawn(move || {
            let open_w0 = limits.open_for_request(p_fits_w0, FIRST, 0);
            let open_split = limits.open_for_request(p_split, FIRST, 0);
            let cand_w0 = limits.candidate(p_fits_w0) && limits.fits_request(p_fits_w0, FIRST);
            let cand_split = limits.candidate(p_split) && limits.fits_request(p_split, FIRST);
            let m = limits.measure(0);
            (open_w0, open_split, cand_w0, cand_split, m)
        });
        let (done_tx, done_rx) = mpsc::channel();
        let watcher = thread::spawn(move || {
            let _ = done_tx.send(handle.join());
        });
        (done_rx.recv_timeout(Duration::from_millis(200)), watcher)
    });
    let out = match got {
        Ok(Ok(v)) => {
            let _ = watcher.join();
            v
        }
        Err(_) => {
            let _ = watcher.join();
            panic!("open_for_request / fits_request / measure blocked on Sizing::members() lock");
        }
        Ok(Err(e)) => std::panic::resume_unwind(e),
    };
    assert!(out.0 && out.2, "(70, 5) fits worker 0");
    assert!(
        !out.1 && !out.3,
        "(50, 50) must not fit when worker 0 is (80, 10) and worker 1 is (10, 80)"
    );
    assert!((out.4.request_room - 80.0).abs() < 1e-6);
}

#[test]
fn request_sizing_dirty_mark_on_pick_send_release_is_lock_free_and_rc2_frontier_is_bounded() {
    use std::sync::mpsc;

    use crate::stages::cost_terms::LoadField;

    // Subcase A: mixed sent.requests * 20 + request.prompt_tokens limit; acquire RequestPool's
    // mutex before spawning so pick, send, and release truly execute under contention.
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let room = Arc::new(room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let mut req = load_limit(&[(CostTerm::SentRequests, 20.0)], 1000.0, Some(&tally_r));
            req.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            vec![req]
        },
        2,
    ));
    restated(&room);
    assert!(room.load_limits.open_for_request(of(10), FIRST, 0));

    let (got, watcher) = {
        let _g = room
            .load_limits
            .request_pool(0)
            .expect("request pool")
            .inner
            .lock();
        let bg = Arc::clone(&room);
        let handle = thread::spawn(move || {
            let w0 = bg.ids[0];
            assert!(bg.pick(1, 0, of(10)), "pick must succeed");
            assert!(
                bg.admitted
                    .sent_booked((0, Key::Seed(1)), FIRST, (w0, 0), (of(10), None)),
                "send must convert booking"
            );
            assert!(bg.pick(2, 1, of(10)), "second pick must succeed");
            bg.admitted.unbook(Key::Seed(2), FIRST);
        });
        let (done_tx, done_rx) = mpsc::channel();
        let watcher = thread::spawn(move || {
            let _ = done_tx.send(handle.join());
        });
        (done_rx.recv_timeout(Duration::from_millis(200)), watcher)
    };
    match got {
        Ok(Ok(())) => {
            let _ = watcher.join();
        }
        Err(_) => {
            let _ = watcher.join();
            panic!("pick/send/release blocked on RequestPool internal mutex");
        }
        Ok(Err(e)) => std::panic::resume_unwind(e),
    }
    assert!(
        (room.load_limits.measure(0).request_room - 1000.0).abs() < 1e-6,
        "after release of w1, published room reflects max across workers"
    );

    // Subcase B: report-only request.* rule leaves request row unchanged on pick/send/release,
    // so both write and read paths complete while RequestPool's internal mutex is held.
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let ro_room = Arc::new(room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut req = load_limit(&[(QUEUED, 15.0)], 100.0, None);
            req.index = 1;
            req.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            vec![sends, req]
        },
        1,
    ));
    restated(&ro_room);
    assert!(ro_room.load_limits.open_for_request(of(10), FIRST, 0));
    let (got, watcher) = {
        let _g = ro_room
            .load_limits
            .request_pool(0)
            .expect("request pool")
            .inner
            .lock();
        let bg = Arc::clone(&ro_room);
        let handle = thread::spawn(move || {
            let w0 = bg.ids[0];
            assert!(bg.pick(10, 0, of(10)));
            assert!(bg
                .admitted
                .sent_booked((0, Key::Seed(10)), FIRST, (w0, 0), (of(10), None)));
            assert!(bg.load_limits.open_for_request(of(10), FIRST, 0));
            assert!(bg.load_limits.fits_request(of(10), FIRST));
            assert!((bg.load_limits.measure(0).request_room - 55.0).abs() < 1e-6);
        });
        let (done_tx, done_rx) = mpsc::channel();
        let watcher = thread::spawn(move || {
            let _ = done_tx.send(handle.join());
        });
        (done_rx.recv_timeout(Duration::from_millis(200)), watcher)
    };
    match got {
        Ok(Ok(())) => {
            let _ = watcher.join();
        }
        Err(_) => {
            let _ = watcher.join();
            panic!("unchanged report-only pick/send/read blocked on RequestPool mutex");
        }
        Ok(Err(e)) => std::panic::resume_unwind(e),
    }

    // Subcase C: 80-worker rc == 2 pool with split (80, 10) / (10, 80) rooms must preserve exact
    // same-worker feasibility without scanning all 80 workers.
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let big = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut prompt_rule = load_limit(&[(QUEUED, 10.0)], 100.0, None);
            prompt_rule.index = 1;
            prompt_rule.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut out_rule =
                load_limit(&[(CostTerm::Load(LoadField::Running), 10.0)], 100.0, None);
            out_rule.index = 2;
            out_rule.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            vec![sends, prompt_rule, out_rule]
        },
        80,
    );
    let now = Instant::now();
    let loads: Vec<_> = big
        .workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let mut r = one_rank_load_reqs_only(if i < 79 { 2 } else { 9 }, 0.0, 0.0);
            r.loads[0].num_running_reqs = if i < 79 { 9 } else { 2 };
            r.sampled_at = Some(now);
            (w.url().to_owned(), r)
        })
        .collect();
    big.staffed(&LoadSnapshot::from_loads_for_test(loads), now);
    let _ = big.load_limits.measure(0);
    let p_split = Part {
        tokens: 50,
        uncached: 0,
        output: 50,
    };
    assert!(
        !big.load_limits.fits_request(p_split, FIRST),
        "(50, 50) must be rejected on 80-worker pool when workers only have (80, 10) or (10, 80)"
    );
    assert!(
        !big.load_limits.open_for_request(p_split, FIRST, 0),
        "(50, 50) arrival must not bypass queue on 80-worker pool"
    );
    assert!(
        big.load_limits.fits_request(
            Part {
                tokens: 70,
                uncached: 0,
                output: 5,
            },
            FIRST
        ),
        "(70, 5) fits the (80, 10) workers"
    );
    assert!(
        big.load_limits.fits_request(
            Part {
                tokens: 5,
                uncached: 0,
                output: 70,
            },
            FIRST
        ),
        "(5, 70) fits the (10, 80) worker"
    );

    // Subcase D: 80-worker rc == 2 pool with 12 distinct Pareto points overflows FRONTIER_CAP (8)
    // (exact == false), yet preserves exact same-worker feasibility via O(log N) DomTree lookup.
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let overflow2 = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut prompt_rule = load_limit(&[(QUEUED, 5.0)], 100.0, None);
            prompt_rule.index = 1;
            prompt_rule.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut out_rule =
                load_limit(&[(CostTerm::Load(LoadField::Running), 5.0)], 100.0, None);
            out_rule.index = 2;
            out_rule.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            vec![sends, prompt_rule, out_rule]
        },
        80,
    );
    // Workers 0..12 have rooms (90 - 5*i, 10 + 5*i); workers 12..80 are dominated at (10, 10).
    let loads_ov2: Vec<_> = overflow2
        .workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let (q, run) = if i < 12 {
                (2 + i as i32, 18 - i as i32)
            } else {
                (18, 18)
            };
            let mut r = one_rank_load_reqs_only(q, 0.0, 0.0);
            r.loads[0].num_running_reqs = run;
            r.sampled_at = Some(now);
            (w.url().to_owned(), r)
        })
        .collect();
    overflow2.staffed(&LoadSnapshot::from_loads_for_test(loads_ov2), now);
    let _ = overflow2.load_limits.measure(0);
    assert_eq!(
        overflow2
            .load_limits
            .request_pool(0)
            .expect("request pool")
            .snaps
            .first()
            .map(|s| s.flags.load(SeqCst) & 2 != 0),
        Some(false),
        "12 distinct Pareto points must overflow the 8-point inline frontier"
    );
    assert!(
        overflow2.load_limits.fits_request(
            Part {
                tokens: 42,
                uncached: 0,
                output: 52,
            },
            FIRST
        ),
        "(42, 52) must fit 10th Pareto worker (45, 55) past the 8-point frontier"
    );
    assert!(
        !overflow2.load_limits.fits_request(
            Part {
                tokens: 55,
                uncached: 0,
                output: 55,
            },
            FIRST
        ),
        "(55, 55) must be rejected on frontier overflow when every worker has prompt + output <= 100"
    );

    // Subcase E: 80-worker rc == 3 pool with 3 distinct frontier workers collapses into an exact
    // inline LevelSnap frontier via EnvTree without scanning workers.
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let overflow3 = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut r0 = load_limit(&[(QUEUED, 10.0)], 100.0, None);
            r0.index = 1;
            r0.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut r1 = load_limit(&[(CostTerm::Load(LoadField::Running), 10.0)], 100.0, None);
            r1.index = 2;
            r1.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            let mut r2 = load_limit(&[(QUEUED, 2.0)], 100.0, None);
            r2.index = 3;
            r2.request_terms = RequestTerms {
                prompt: 1.0,
                output: 1.0,
            };
            vec![sends, r0, r1, r2]
        },
        80,
    );
    // Worker 0..78: (80, 10, 96); worker 78: (10, 80, 82); worker 79: (50, 50, 90).
    let loads_ov3: Vec<_> = overflow3
        .workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let (q, run) = match i {
                78 => (9, 2),
                79 => (5, 5),
                _ => (2, 9),
            };
            let mut r = one_rank_load_reqs_only(q, 0.0, 0.0);
            r.loads[0].num_running_reqs = run;
            r.sampled_at = Some(now);
            (w.url().to_owned(), r)
        })
        .collect();
    overflow3.staffed(&LoadSnapshot::from_loads_for_test(loads_ov3), now);
    let _ = overflow3.load_limits.measure(0);
    assert_eq!(
        overflow3
            .load_limits
            .request_pool(0)
            .expect("request pool")
            .snaps
            .first()
            .map(|s| s.flags.load(SeqCst) & 2 != 0),
        Some(true),
        "80-worker rc == 3 pool with 3 frontier points must publish an exact inline frontier"
    );
    assert!(
        !overflow3.load_limits.fits_request(
            Part {
                tokens: 46,
                uncached: 0,
                output: 46,
            },
            FIRST
        ),
        "(46, 46) sums to 92 > 90 on worker 79 and misses both split workers"
    );
    assert!(
        overflow3.load_limits.fits_request(
            Part {
                tokens: 40,
                uncached: 0,
                output: 40,
            },
            FIRST
        ),
        "(40, 40) fits non-root worker 79 (50, 50, 90) on rc == 3 inline frontier"
    );
}

#[test]
fn request_pool_dom_tree_matches_exact_scan_across_mutations_and_overflow() {
    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let pool = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut prompt_rule = load_limit(&[(QUEUED, 5.0)], 100.0, None);
            prompt_rule.index = 1;
            prompt_rule.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut out_rule =
                load_limit(&[(CostTerm::Load(LoadField::Running), 5.0)], 100.0, None);
            out_rule.index = 2;
            out_rule.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            vec![sends, prompt_rule, out_rule]
        },
        80,
    );
    let now = Instant::now();
    let mut seed = 0x5eed_cafe_1234_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) as i32
    };
    let mut overflow_rounds = 0_usize;
    for round in 0..25_usize {
        let t = now + Duration::from_millis((round + 1) as u64);
        let loads: Vec<_> = pool
            .workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let (q, run) = if round < 2 {
                    (next().rem_euclid(23), next().rem_euclid(23))
                } else if i < 16 && (i + round) % 7 != 0 {
                    let base = ((i + round) % 16) as i32;
                    (base, 15 - base)
                } else if i < 16 {
                    (21, 21)
                } else {
                    (8 + next().rem_euclid(15), 8 + next().rem_euclid(15))
                };
                let mut r = one_rank_load_reqs_only(q, 0.0, 0.0);
                r.loads[0].num_running_reqs = run;
                r.sampled_at = Some(t);
                (w.url().to_owned(), r)
            })
            .collect();
        pool.staffed(&LoadSnapshot::from_loads_for_test(loads), t);
        let _ = pool.load_limits.measure(0);
        if pool
            .load_limits
            .request_pool(0)
            .expect("request pool")
            .snaps
            .first()
            .is_some_and(|s| s.flags.load(SeqCst) & 2 == 0)
        {
            overflow_rounds += 1;
        }
        let p95 = Part {
            tokens: 95,
            uncached: 0,
            output: 95,
        };
        if round == 0 {
            assert!(
                !pool.load_limits.fits_request(p95, FIRST),
                "round 0 must not fit (95, 95)"
            );
        } else if round == 1 {
            assert!(
                pool.load_limits.fits_request(p95, FIRST),
                "round 1 must fit (95, 95) once report timestamps advance"
            );
        }
        for p in (0..=100).step_by(5) {
            for o in (0..=100).step_by(5) {
                let part = Part {
                    tokens: p,
                    uncached: 0,
                    output: o,
                };
                let want = pool.load_limits.taken_on(0, (0, part), false);
                let got = pool.load_limits.fits_request(part, FIRST);
                assert_eq!(
                    got, want,
                    "round {round} query ({p}, {o}): fits_request disagreed with exact member scan"
                );
            }
        }
    }
    assert!(
        overflow_rounds >= 15,
        "2-rule mutation test must exercise frontier overflow (got {overflow_rounds} rounds)"
    );
}

#[test]
fn request_pool_env_tree_three_rule_matches_exact_scan_across_mutations_and_overflow() {
    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let pool = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut r0 = load_limit(&[(QUEUED, 5.0)], 100.0, None);
            r0.index = 1;
            r0.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut r1 = load_limit(&[(CostTerm::Load(LoadField::Running), 5.0)], 100.0, None);
            r1.index = 2;
            r1.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            let mut r2 = load_limit(&[(CostTerm::Load(LoadField::KvUsage), 1.0)], 200.0, None);
            r2.index = 3;
            r2.request_terms = RequestTerms {
                prompt: 1.0,
                output: 1.0,
            };
            vec![sends, r0, r1, r2]
        },
        80,
    );
    let now = Instant::now();
    let mut seed = 0x1234_5678_9abc_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) as i32
    };
    let mut overflow_rounds = 0_usize;
    for round in 0..15_usize {
        let t = now + Duration::from_millis((round + 1) as u64);
        let loads: Vec<_> = pool
            .workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let (q, run, kv) = if i < 16 && (i + round) % 7 != 0 {
                    let base = ((i + round) % 16) as i32;
                    (base, 15 - base, 76 + next().rem_euclid(10))
                } else if i < 16 {
                    (21, 21, 210)
                } else {
                    (
                        9 + next().rem_euclid(14),
                        9 + next().rem_euclid(14),
                        90 + next().rem_euclid(120),
                    )
                };
                let mut r = one_rank_load_reqs_only(q, f64::from(kv) / 1000.0, 0.0);
                r.loads[0].num_running_reqs = run;
                r.sampled_at = Some(t);
                (w.url().to_owned(), r)
            })
            .collect();
        pool.staffed(&LoadSnapshot::from_loads_for_test(loads), t);
        let _ = pool.load_limits.measure(0);
        if pool
            .load_limits
            .request_pool(0)
            .expect("request pool")
            .snaps
            .first()
            .is_some_and(|s| s.flags.load(SeqCst) & 2 == 0)
        {
            overflow_rounds += 1;
        }
        for p in (0..=100).step_by(5) {
            for o in (0..=100).step_by(5) {
                let part = Part {
                    tokens: p,
                    uncached: 0,
                    output: o,
                };
                let want = pool.load_limits.taken_on(0, (0, part), false);
                let got = pool.load_limits.fits_request(part, FIRST);
                assert_eq!(
                    got, want,
                    "3-rule round {round} query ({p}, {o}): fits_request disagreed with exact scan"
                );
            }
        }
    }
    assert!(
        overflow_rounds >= 10,
        "3-rule mutation test must exercise EnvTree overflow (got {overflow_rounds} rounds)"
    );
}

#[test]
fn three_rule_alternating_80_worker_pool_avoids_linear_tree_walk_under_pool_lock() {
    use std::sync::mpsc;

    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let pool = Arc::new(room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut r0 = load_limit(&[(CostTerm::Load(LoadField::KvUsage), 1.0)], 200.0, None);
            r0.index = 1;
            r0.request_terms = RequestTerms {
                prompt: 0.5,
                output: 0.5,
            };
            let mut r1 = load_limit(&[(QUEUED, 10.0)], 100.0, None);
            r1.index = 2;
            r1.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut r2 = load_limit(&[(CostTerm::Load(LoadField::Running), 10.0)], 100.0, None);
            r2.index = 3;
            r2.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            vec![sends, r0, r1, r2]
        },
        80,
    ));
    let now = Instant::now();
    // Workers ordered by r0 room = 100 + i with alternating (r1, r2) rooms (80, 10) and (10, 80).
    let mut loads: Vec<_> = pool
        .workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let (q, run) = if i & 1 == 0 { (2, 9) } else { (9, 2) };
            let kv = (100 - i) as f64 / 1000.0;
            let mut r = one_rank_load_reqs_only(q, kv, 0.0);
            r.loads[0].num_running_reqs = run;
            r.sampled_at = Some(now);
            (w.url().to_owned(), r)
        })
        .collect();
    pool.staffed(&LoadSnapshot::from_loads_for_test(loads.clone()), now);

    let rp = pool.load_limits.request_pool(0).expect("request pool");
    let flags = rp.snaps.first().expect("level 0 snap").flags.load(SeqCst);
    assert_ne!(
        flags & 2,
        0,
        "80-worker 3-rule alternating pool collapses to an exact 2-point frontier (flags={flags:#x})"
    );
    assert!(
        ((flags >> 8) & 0xff) <= 2,
        "inline frontier must hold at most 2 witness points (flags={flags:#x})"
    );
    assert_eq!(
        rp.overflow_env_len(0),
        2,
        "2D upper envelope must collapse 80 alternating workers to 2 segments"
    );

    let p_mid = Part {
        tokens: 50,
        uncached: 0,
        output: 50,
    };
    let p_even = Part {
        tokens: 70,
        uncached: 0,
        output: 5,
    };
    let p_odd = Part {
        tokens: 5,
        uncached: 0,
        output: 70,
    };
    let (got, watcher) = {
        let _g = rp.inner.lock();
        let limits = Arc::clone(&pool.load_limits);
        let handle = thread::spawn(move || {
            (
                limits.fits_request(p_mid, FIRST),
                limits.open_for_request(p_mid, FIRST, 0),
                limits.fits_request(p_even, FIRST),
                limits.fits_request(p_odd, FIRST),
            )
        });
        let (tx, rx) = mpsc::channel();
        let watcher = thread::spawn(move || {
            let _ = tx.send(handle.join());
        });
        (rx.recv_timeout(Duration::from_millis(200)), watcher)
    };
    let out = match got {
        Ok(Ok(v)) => {
            let _ = watcher.join();
            v
        }
        Err(_) => {
            let _ = watcher.join();
            panic!("3-rule alternating fit check blocked on RequestPool::inner mutex");
        }
        Ok(Err(e)) => std::panic::resume_unwind(e),
    };
    assert!(
        !out.0 && !out.1,
        "(50, 50) -> (50, 50, 50) fits no worker on alternating (100+i, 80/10, 10/80) pool"
    );
    assert!(out.2, "(70, 5) fits even workers");
    assert!(out.3, "(5, 70) fits odd workers");

    // Mutate one worker via reported without warming through measure(0): first lookup stays lock-free.
    let t1 = now + Duration::from_millis(5);
    loads[0].1.loads[0].num_waiting_reqs = 1;
    loads[0].1.sampled_at = Some(t1);
    let snap1 = Arc::new(LoadSnapshot::from_loads_for_test(loads));
    pool.admitted.reported(&snap1, &pool.clock, t1);
    let p_raised = Part {
        tokens: 85,
        uncached: 0,
        output: 5,
    };
    let (got1, watcher1) = {
        let _g = rp.inner.lock();
        let limits = Arc::clone(&pool.load_limits);
        let handle = thread::spawn(move || limits.fits_request(p_raised, FIRST));
        let (tx, rx) = mpsc::channel();
        let watcher = thread::spawn(move || {
            let _ = tx.send(handle.join());
        });
        (rx.recv_timeout(Duration::from_millis(200)), watcher)
    };
    let raised_fit = match got1 {
        Ok(Ok(v)) => {
            let _ = watcher1.join();
            v
        }
        Err(_) => {
            let _ = watcher1.join();
            panic!("first fits_request after one reported mutation blocked on RequestPool::inner");
        }
        Ok(Err(e)) => std::panic::resume_unwind(e),
    };
    assert!(
        raised_fit,
        "(85, 5) fits worker 0 immediately after single reported mutation"
    );

    // True overflow: 9 distinct 2D Pareto workers + 71 dominated alternating workers force
    // exact == false and exercise logarithmic binary search on EnvTree.
    let t2 = now + Duration::from_millis(10);
    let loads_ov: Vec<_> = pool
        .workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let (q, run, kv) = if i < 9 {
                let q = i as i32;
                let run = 8 - q;
                let kv = 140 + q;
                (q, run, kv)
            } else if i & 1 == 0 {
                (8, 9, 100)
            } else {
                (9, 8, 100)
            };
            let mut r = one_rank_load_reqs_only(q, f64::from(kv) / 1000.0, 0.0);
            r.loads[0].num_running_reqs = run;
            r.sampled_at = Some(t2);
            (w.url().to_owned(), r)
        })
        .collect();
    pool.staffed(&LoadSnapshot::from_loads_for_test(loads_ov), t2);
    let flags_ov = rp.snaps.first().expect("level 0 snap").flags.load(SeqCst);
    assert_eq!(
        flags_ov & 2,
        0,
        "9+ distinct 3-rule Pareto workers must overflow the 8-point inline frontier"
    );
    assert!(
        rp.overflow_env_len(0) <= 32,
        "dominated alternating workers must be pruned from the 2D envelope (len={})",
        rp.overflow_env_len(0)
    );
    for p in (0..=100).step_by(5) {
        for o in (0..=100).step_by(5) {
            let part = Part {
                tokens: p,
                uncached: 0,
                output: o,
            };
            assert_eq!(
                pool.load_limits.fits_request(part, FIRST),
                pool.load_limits.taken_on(0, (0, part), false),
                "3-rule overflow mismatch at ({p}, {o})"
            );
        }
    }
}

#[test]
fn prompt_only_fractional_multipliers_keep_feasible_worker_in_both_orders() {
    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    for reversed in [false, true] {
        let tally_r = Arc::clone(&tally);
        let pool = room_holding(
            sizing(COUNT_ONLY),
            move |_| {
                let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
                let mut r0 = load_limit(
                    &[(QUEUED, 100.0 * super::super::UNDER_SLACK - 69.0)],
                    100.0,
                    None,
                );
                r0.index = 1;
                r0.request_terms = RequestTerms {
                    prompt: 0.69,
                    output: 0.0,
                };
                let mut r1 = load_limit(
                    &[(
                        CostTerm::Load(LoadField::Running),
                        100.0 * super::super::UNDER_SLACK - 29.0,
                    )],
                    100.0,
                    None,
                );
                r1.index = 2;
                r1.request_terms = RequestTerms {
                    prompt: 0.29,
                    output: 0.0,
                };
                let mut r2 = load_limit(&[(CostTerm::Load(LoadField::KvUsage), 1.0)], 200.0, None);
                r2.index = 3;
                r2.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 0.0,
                };
                vec![sends, r0, r1, r2]
            },
            2,
        );
        let now = Instant::now();
        // Worker A: (69, 100, 200), Worker B: (100, 29, 200).
        let (a_idx, b_idx) = if reversed { (1, 0) } else { (0, 1) };
        let mut ra = one_rank_load_reqs_only(1, 0.0, 0.0);
        ra.loads[0].num_running_reqs = 0;
        ra.sampled_at = Some(now);
        let mut rb = one_rank_load_reqs_only(0, 0.0, 0.0);
        rb.loads[0].num_running_reqs = 1;
        rb.sampled_at = Some(now);
        let snap = LoadSnapshot::from_loads_for_test(vec![
            (pool.workers[a_idx].url().to_owned(), ra),
            (pool.workers[b_idx].url().to_owned(), rb),
        ]);
        pool.staffed(&snap, now);

        for tokens in 95..=105 {
            let part = Part {
                tokens,
                uncached: 0,
                output: 0,
            };
            let want = pool.load_limits.taken_on(0, (0, part), false);
            let got = pool.load_limits.fits_request(part, FIRST);
            assert_eq!(
                got, want,
                "reversed={reversed} tokens={tokens}: prompt-only fractional cutoff mismatch"
            );
        }
        assert!(
            pool.load_limits.fits_request(of(100), FIRST),
            "reversed={reversed}: 100 tokens fits B (100 * 0.29 < 29) even though A rejects 100 * 0.69 == 69"
        );
        assert!(
            !pool.load_limits.fits_request(of(101), FIRST),
            "reversed={reversed}: 101 tokens fits neither A nor B"
        );
    }
}

#[test]
fn parallel_line_fractional_multipliers_preserve_ambiguous_witnesses_and_match_exact_scan() {
    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // Parallel-line residual tie in both worker orders plus same-worker tied rules.
    for (label, a_q, b_q, reversed) in [
        ("A(21,50,100) vs B(30,27.3,100)", (1, 0), (0, 1), false),
        ("B(30,27.3,100) vs A(21,50,100)", (1, 0), (0, 1), true),
        (
            "tied A(21,27.3,100) vs B(30,27.3,100)",
            (1, 1),
            (0, 1),
            false,
        ),
        (
            "B(30,27.3,100) vs tied A(21,27.3,100)",
            (1, 1),
            (0, 1),
            true,
        ),
    ] {
        let tally_r = Arc::clone(&tally);
        let pool = room_holding(
            sizing(COUNT_ONLY),
            move |_| {
                let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
                let mut r0 = load_limit(
                    &[(QUEUED, 30.0 * super::super::UNDER_SLACK - 21.0)],
                    30.0,
                    None,
                );
                r0.index = 1;
                r0.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 1.0,
                };
                let mut r1 = load_limit(
                    &[(
                        CostTerm::Load(LoadField::Running),
                        50.0 * super::super::UNDER_SLACK - 27.3,
                    )],
                    50.0,
                    None,
                );
                r1.index = 2;
                r1.request_terms = RequestTerms {
                    prompt: 1.3,
                    output: 1.3,
                };
                let mut r2 = load_limit(&[(CostTerm::Load(LoadField::KvUsage), 1.0)], 100.0, None);
                r2.index = 3;
                r2.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 0.0,
                };
                vec![sends, r0, r1, r2]
            },
            2,
        );
        let now = Instant::now();
        let (a_idx, b_idx) = if reversed { (1, 0) } else { (0, 1) };
        let mut ra = one_rank_load_reqs_only(a_q.0, 0.0, 0.0);
        ra.loads[0].num_running_reqs = a_q.1;
        ra.sampled_at = Some(now);
        let mut rb = one_rank_load_reqs_only(b_q.0, 0.0, 0.0);
        rb.loads[0].num_running_reqs = b_q.1;
        rb.sampled_at = Some(now);
        let snap = LoadSnapshot::from_loads_for_test(vec![
            (pool.workers[a_idx].url().to_owned(), ra),
            (pool.workers[b_idx].url().to_owned(), rb),
        ]);
        pool.staffed(&snap, now);

        let p7_14 = Part {
            tokens: 7,
            uncached: 0,
            output: 14,
        };
        assert!(
            pool.load_limits.fits_request(p7_14, FIRST),
            "{label}: (7, 14) fits B (7*1.3 + 14*1.3 = 27.299999999999997 < 27.3)"
        );
        for p in 0..=25 {
            for o in 0..=25 {
                let part = Part {
                    tokens: p,
                    uncached: 0,
                    output: o,
                };
                assert_eq!(
                    pool.load_limits.fits_request(part, FIRST),
                    pool.load_limits.taken_on(0, (0, part), false),
                    "{label}: mismatch at ({p}, {o})"
                );
            }
        }
    }

    // Differential test with fractional multipliers including nearly-parallel slopes (0.3/0.1 vs 3/1).
    let term_sets: &[&[(f64, f64)]] = &[
        &[(0.3, 0.1), (3.0, 1.0), (0.69, 0.0)],
        &[(0.29, 0.29), (1.3, 1.3), (0.69, 0.13), (0.0, 0.7)],
    ];
    for (set_idx, terms) in term_sets.iter().enumerate() {
        let tally_r = Arc::clone(&tally);
        let terms_vec = terms.to_vec();
        let pool = room_holding(
            sizing(COUNT_ONLY),
            move |_| {
                let mut rules = vec![load_limit(
                    &[(CostTerm::SentRequests, 1.0)],
                    4.0,
                    Some(&tally_r),
                )];
                let fields = [
                    (QUEUED, 0.7),
                    (CostTerm::Load(LoadField::Running), 1.3),
                    (CostTerm::Load(LoadField::KvUsage), 0.1),
                    (CostTerm::Load(LoadField::Queued), 0.29),
                ];
                for (i, &(a, b)) in terms_vec.iter().enumerate() {
                    let (field, coeff) = fields[i];
                    let mut r = load_limit(&[(field, coeff)], 40.0, None);
                    r.index = i + 1;
                    r.request_terms = RequestTerms {
                        prompt: a,
                        output: b,
                    };
                    rules.push(r);
                }
                rules
            },
            24,
        );
        let now = Instant::now();
        let mut seed = 0xfeed_face_0001_u64.wrapping_add(set_idx as u64);
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as i32
        };
        for round in 0..6_usize {
            let t = now + Duration::from_millis((round + 1) as u64);
            let loads: Vec<_> = pool
                .workers
                .iter()
                .enumerate()
                .map(|(i, w)| {
                    let q = if i < 12 {
                        ((i + round) % 12) as i32 * 4
                    } else {
                        next().rem_euclid(55)
                    };
                    let run = if i < 12 {
                        ((11 - (i + round) % 12) as i32) * 2
                    } else {
                        next().rem_euclid(30)
                    };
                    let kv = f64::from(next().rem_euclid(390)) / 1000.0;
                    let mut r = one_rank_load_reqs_only(q, kv, 0.0);
                    r.loads[0].num_running_reqs = run;
                    r.sampled_at = Some(t);
                    (w.url().to_owned(), r)
                })
                .collect();
            pool.staffed(&LoadSnapshot::from_loads_for_test(loads), t);
            for p in 0..=40 {
                for o in 0..=40 {
                    let part = Part {
                        tokens: p,
                        uncached: 0,
                        output: o,
                    };
                    assert_eq!(
                        pool.load_limits.fits_request(part, FIRST),
                        pool.load_limits.taken_on(0, (0, part), false),
                        "fractional set {set_idx} round {round} mismatch at ({p}, {o})"
                    );
                }
            }
        }
    }
}

#[test]
fn staircase_128_workers_publishes_outside_arrival_and_skips_nonbinding_env_rebuild() {
    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let pool = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut r0 = load_limit(&[(QUEUED, 1.0)], 200.0, None);
            r0.index = 1;
            r0.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut r1 = load_limit(&[(CostTerm::Load(LoadField::Running), 1.0)], 200.0, None);
            r1.index = 2;
            r1.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            let mut r2 = load_limit(&[(CostTerm::Load(LoadField::KvUsage), 1.0)], 1000.0, None);
            r2.index = 3;
            r2.request_terms = RequestTerms {
                prompt: 1.0,
                output: 1.0,
            };
            vec![sends, r0, r1, r2]
        },
        128,
    );
    let now = Instant::now();
    // Rooms (200 - i, 73 + i, 1000) for i in 0..128: every worker contributes a root segment.
    let mut loads: Vec<_> = pool
        .workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let mut r = one_rank_load_reqs_only(i as i32, 0.0, 0.0);
            r.loads[0].num_running_reqs = (127 - i) as i32;
            r.sampled_at = Some(now);
            (w.url().to_owned(), r)
        })
        .collect();
    pool.staffed(&LoadSnapshot::from_loads_for_test(loads.clone()), now);

    let rp = pool.load_limits.request_pool(0).expect("request pool");
    assert!(
        rp.is_clean(),
        "staffed must publish RequestPool before returning so arrivals never reconcile"
    );
    assert_eq!(
        rp.overflow_env_len(0),
        128,
        "strict 128-worker staircase retains 128 root envelope segments"
    );

    // Mutate ONLY the nonbinding third room on worker 0 (1000 -> 999); do not call measure(0).
    let t1 = now + Duration::from_millis(10);
    let merges_before = rp.env_merge_count(0);
    loads[0].1.loads[0].token_usage = 0.001;
    loads[0].1.sampled_at = Some(t1);
    let snap1 = Arc::new(LoadSnapshot::from_loads_for_test(loads.clone()));
    pool.admitted.reported(&snap1, &pool.clock, t1);
    assert!(
        rp.is_clean(),
        "reported must publish RequestPool outside the arrival path"
    );
    let probe = Part {
        tokens: 130,
        uncached: 0,
        output: 140,
    };
    assert_eq!(
        pool.load_limits.fits_request(probe, FIRST),
        pool.load_limits.taken_on(0, (0, probe), false),
        "first lookup after nonbinding mutation must match exact scan"
    );
    assert_eq!(
        rp.env_merge_count(0),
        merges_before,
        "changing only a nonbinding third room must trigger zero EnvTree ancestor merges"
    );

    // Mutate worker 0's binding first room (200 -> 199) via reported; verify first lookup does 0 merges.
    let t2 = now + Duration::from_millis(20);
    loads[0].1.loads[0].num_waiting_reqs = 1;
    loads[0].1.sampled_at = Some(t2);
    let snap2 = Arc::new(LoadSnapshot::from_loads_for_test(loads));
    pool.admitted.reported(&snap2, &pool.clock, t2);
    assert!(
        rp.is_clean(),
        "binding room publication must finish outside the arrival path"
    );
    let merges_after_report = rp.env_merge_count(0);
    let p_edge = Part {
        tokens: 199,
        uncached: 0,
        output: 72,
    };
    assert!(
        !pool.load_limits.fits_request(p_edge, FIRST),
        "(199, 72) no longer fits worker 0 after prompt room dropped to 199"
    );
    assert_eq!(
        rp.env_merge_count(0),
        merges_after_report,
        "first arrival lookup after a binding mutation must perform zero EnvTree merges"
    );
}

#[test]
fn request_pool_fits_recomputes_when_hear_no_report_reduces_active_rule_mask_mid_read() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let pool = Arc::new(room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let mut r0 = load_limit(&[(CostTerm::SentRequests, 1.0)], 40.0, Some(&tally_r));
            r0.index = 0;
            r0.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut r1 = load_limit(&[(CostTerm::SentRequests, 1.0)], 40.0, Some(&tally_r));
            r1.index = 1;
            r1.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            let mut r2 = load_limit(&[(QUEUED, 10.0)], 80.0, None);
            r2.index = 2;
            r2.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            vec![r0, r1, r2]
        },
        2,
    ));
    let now = Instant::now();
    // Worker A: r2 room = 80 (q=0); Worker B: r2 room = 10 (q=7).
    let mut ra = one_rank_load_reqs_only(0, 0.0, 0.0);
    ra.sampled_at = Some(now);
    let mut rb = one_rank_load_reqs_only(7, 0.0, 0.0);
    rb.sampled_at = Some(now);
    let snap = LoadSnapshot::from_loads_for_test(vec![
        (pool.workers[0].url().to_owned(), ra),
        (pool.workers[1].url().to_owned(), rb),
    ]);
    pool.staffed(&snap, now);
    // Reduce worker A's r0/r1 rooms from 40 to 20 via 20 sent requests, leaving B at (40, 40, 10).
    for seq in 1..=20_u64 {
        assert!(pool.pick(seq, 0, of(0)));
    }
    let _ = pool.load_limits.measure(0);

    let probe = Part {
        tokens: 5,
        uncached: 0,
        output: 15,
    };
    assert!(
        pool.load_limits.fits_request(probe, FIRST),
        "before hear_no_report, worker A (20, 20, 80) fits (5, 15)"
    );

    // Mid-read between reconcile(0b111) and read_fits: hear_no_report disables r2 and publishes
    // only B under mask 0b011 (B's (40, 40) dominates A's (20, 20) once r2 is ignored).
    let bg = Arc::clone(&pool);
    at_the_fit_read(move || {
        bg.load_limits.hear_no_report();
        let _ = bg.load_limits.measure(0);
    });
    assert!(
        pool.load_limits.fits_request(probe, FIRST),
        "(5, 15) fits worker A under either mask and must not be rejected against a 0b011 frontier"
    );
}

#[test]
fn env_tree_reserve_slot_preallocates_full_capacity_for_dirty_and_level_buffers() {
    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_r = Arc::clone(&tally);
    let pool = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
            let mut r0 = load_limit(&[(QUEUED, 1.0)], 100.0, None);
            r0.index = 1;
            r0.request_terms = RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            let mut r1 = load_limit(&[(CostTerm::Load(LoadField::Running), 1.0)], 100.0, None);
            r1.index = 2;
            r1.request_terms = RequestTerms {
                prompt: 0.0,
                output: 1.0,
            };
            let mut r2 = load_limit(&[(CostTerm::Load(LoadField::KvUsage), 1.0)], 200.0, None);
            r2.index = 3;
            r2.request_terms = RequestTerms {
                prompt: 1.0,
                output: 1.0,
            };
            vec![sends, r0, r1, r2]
        },
        128,
    );
    restated(&pool);
    let rp = pool.load_limits.request_pool(0).expect("request pool");
    let (cap, dirty_cap, cur_cap, next_cap) = rp.env_scratch_capacities(0);
    assert_eq!(cap, 128);
    assert!(
        dirty_cap >= cap && cur_cap >= cap && next_cap >= cap,
        "EnvTree buffers under-reserved for cap={cap}: dirty={dirty_cap}, cur={cur_cap}, next={next_cap}"
    );
}

#[test]
fn equal_load_workers_deduplicate_env_witnesses_without_overflow_or_lock() {
    use std::sync::mpsc;

    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    for (total, same_count) in [(8_usize, 7_usize), (128_usize, 120_usize)] {
        let tally_r = Arc::clone(&tally);
        let pool = Arc::new(room_holding(
            sizing(COUNT_ONLY),
            move |_| {
                let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
                let mut r0 = load_limit(&[(QUEUED, 10.0)], 1000.0, None);
                r0.index = 1;
                r0.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 0.0,
                };
                let mut r1 =
                    load_limit(&[(CostTerm::Load(LoadField::Running), 10.0)], 1000.0, None);
                r1.index = 2;
                r1.request_terms = RequestTerms {
                    prompt: 0.0,
                    output: 1.0,
                };
                let mut r2 =
                    load_limit(&[(CostTerm::Load(LoadField::Running), 10.0)], 1000.0, None);
                r2.index = 3;
                r2.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 1.0,
                };
                vec![sends, r0, r1, r2]
            },
            total,
        ));
        let now = Instant::now();
        let loads: Vec<_> = pool
            .workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let (q, run) = if i < same_count { (5, 2) } else { (0, 6) };
                let mut r = one_rank_load_reqs_only(q, 0.0, 0.0);
                r.loads[0].num_running_reqs = run;
                r.sampled_at = Some(now);
                (w.url().to_owned(), r)
            })
            .collect();
        pool.staffed(&LoadSnapshot::from_loads_for_test(loads), now);

        let rp = pool.load_limits.request_pool(0).expect("request pool");
        let flags = rp.snaps.first().expect("level 0 snap").flags.load(SeqCst);
        let pts_len = (flags >> 8) & 0xff;
        assert_ne!(
            flags & 2,
            0,
            "total={total}: identical-row workers must deduplicate without overflowing (flags={flags:#x})"
        );
        assert_eq!(
            pts_len, 1,
            "total={total}: identical (950,980,980) rows collapse to 1 witness that dominates (1000,940,940) (flags={flags:#x})"
        );
        assert_eq!(
            rp.overflow_env_len(0),
            1,
            "total={total}: root envelope must collapse to 1 exact segment"
        );

        let p_fit = Part {
            tokens: 100,
            uncached: 0,
            output: 200,
        };
        let p_miss = Part {
            tokens: 960,
            uncached: 0,
            output: 5,
        };
        let (got, watcher) = {
            let _g = rp.inner.lock();
            let limits = Arc::clone(&pool.load_limits);
            let handle = thread::spawn(move || {
                (
                    limits.fits_request(p_fit, FIRST),
                    limits.fits_request(p_miss, FIRST),
                )
            });
            let (tx, rx) = mpsc::channel();
            let watcher = thread::spawn(move || {
                let _ = tx.send(handle.join());
            });
            (rx.recv_timeout(Duration::from_millis(200)), watcher)
        };
        let (fit_ok, miss_ok) = match got {
            Ok(Ok(v)) => {
                let _ = watcher.join();
                v
            }
            Err(_) => {
                let _ = watcher.join();
                panic!("total={total}: equal-load fit/miss blocked on RequestPool::inner");
            }
            Ok(Err(e)) => std::panic::resume_unwind(e),
        };
        assert!(
            fit_ok,
            "total={total}: (100, 200) fits the identical workers"
        );
        assert!(
            !miss_ok,
            "total={total}: (960, 5) fits neither (950,980,980) nor (1000,940,940)"
        );
        assert_eq!(
            rp.env_overflow_checks(0),
            0,
            "total={total}: exact frontier must answer without invoking EnvTree overflow"
        );

        for p in [0, 100, 949, 950, 960, 999, 1000] {
            for o in [0, 5, 30, 31, 200, 940, 980] {
                let part = Part {
                    tokens: p,
                    uncached: 0,
                    output: o,
                };
                assert_eq!(
                    pool.load_limits.fits_request(part, FIRST),
                    pool.load_limits.taken_on(0, (0, part), false),
                    "total={total} mismatch at ({p}, {o})"
                );
            }
        }
    }
}

#[test]
fn ambiguous_env_segment_overflow_publishes_witnesses_and_bounds_fallback() {
    use std::sync::mpsc;

    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));

    // Subcase A: 10 genuinely distinct mutually non-dominated ambiguous witnesses on [100, 950],
    // 1 worker on [950, 970), 1 on [0, 100) that holds the largest second and third rooms, and
    // 116 dominated lower-room workers.
    {
        let tally_r = Arc::clone(&tally);
        let pool = Arc::new(room_holding(
            sizing(COUNT_ONLY),
            move |_| {
                let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
                let mut r0 = load_limit(&[(CostTerm::Load(LoadField::KvUsage), 1.0)], 1000.0, None);
                r0.index = 1;
                r0.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 0.0,
                };
                let mut r1 = load_limit(
                    &[(QUEUED, 1e-12), (CostTerm::Load(LoadField::ActiveKv), 1.0)],
                    1200.0,
                    None,
                );
                r1.index = 2;
                r1.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 1.0,
                };
                let mut r2 = load_limit(
                    &[
                        (CostTerm::Load(LoadField::Running), 1.3e-12),
                        (CostTerm::Load(LoadField::ActiveKv), 1.3),
                    ],
                    1200.0 * 1.3,
                    None,
                );
                r2.index = 3;
                r2.request_terms = RequestTerms {
                    prompt: 1.3,
                    output: 1.3,
                };
                vec![sends, r0, r1, r2]
            },
            128,
        ));
        let now = Instant::now();
        let loads: Vec<_> = pool
            .workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let (q, run, kv, active_kv) = if i < 10 {
                    (i as i32, (9 - i) as i32, 0.05, 0.22)
                } else if i == 10 {
                    (0, 0, 0.0, 0.23)
                } else if i == 11 {
                    (0, 0, 0.9, 0.0)
                } else {
                    (0, 0, 0.5, 0.62)
                };
                let mut r = one_rank_load_reqs_only(q, kv, 0.0);
                r.loads[0].num_running_reqs = run;
                r.loads[0].active_token_usage = Some(active_kv);
                r.sampled_at = Some(now);
                (w.url().to_owned(), r)
            })
            .collect();
        pool.staffed(&LoadSnapshot::from_loads_for_test(loads), now);

        let rp = pool.load_limits.request_pool(0).expect("request pool");
        let flags = rp.snaps.first().expect("level 0 snap").flags.load(SeqCst);
        let pts_len = (flags >> 8) & 0xff;
        assert_eq!(
            flags & 2,
            0,
            "10 distinct mutually non-dominated witnesses on one segment must set exact=false"
        );
        assert!(
            pts_len >= 7,
            "segment overflow must still publish recorded and later-segment witnesses (pts_len={pts_len})"
        );

        let p_seg0_fit = Part {
            tokens: 100,
            uncached: 0,
            output: 200,
        };
        let p_seg1_fit = Part {
            tokens: 960,
            uncached: 0,
            output: 5,
        };
        let (got, watcher) = {
            let _g = rp.inner.lock();
            let limits = Arc::clone(&pool.load_limits);
            let handle = thread::spawn(move || {
                (
                    limits.fits_request(p_seg0_fit, FIRST),
                    limits.fits_request(p_seg1_fit, FIRST),
                )
            });
            let (tx, rx) = mpsc::channel();
            let watcher = thread::spawn(move || {
                let _ = tx.send(handle.join());
            });
            (rx.recv_timeout(Duration::from_millis(200)), watcher)
        };
        let (s0_ok, s1_ok) = match got {
            Ok(Ok(v)) => {
                let _ = watcher.join();
                v
            }
            Err(_) => {
                let _ = watcher.join();
                panic!(
                    "fitting requests blocked on RequestPool::inner despite published witnesses"
                );
            }
            Ok(Err(e)) => std::panic::resume_unwind(e),
        };
        assert!(s0_ok, "(100, 200) must hit published witness lock-free");
        assert!(
            s1_ok,
            "(960, 5) must hit later-segment published witness lock-free"
        );

        // A miss past the tied workers' p_max cliff (950) and over the next segment's room (970)
        // passes every single maximum, so the tree answers it, from that segment's one worker.
        let before_cliff = rp.env_overflow_checks(0);
        let p_cliff_miss = Part {
            tokens: 960,
            uncached: 0,
            output: 15,
        };
        assert!(
            !pool.load_limits.fits_request(p_cliff_miss, FIRST),
            "(960, 15) fits no worker"
        );
        let cliff_checks = rp.env_overflow_checks(0) - before_cliff;
        assert!(
            0 < cliff_checks && cliff_checks <= 2,
            "cliff miss past overflowed segment must reach the tree and not scan all rows (checks={cliff_checks})"
        );

        // A miss above the overflowed segment's envelope (500 + 485 = 985 > 980) passes every
        // single maximum too (the worker on [0, 100) holds 1200), and the tree prunes it at root.
        let before_above = rp.env_overflow_checks(0);
        let p_above_miss = Part {
            tokens: 500,
            uncached: 0,
            output: 485,
        };
        assert!(
            !pool.load_limits.fits_request(p_above_miss, FIRST),
            "(500, 485) fits no worker"
        );
        let above_checks = rp.env_overflow_checks(0) - before_above;
        assert!(
            0 < above_checks && above_checks <= 6,
            "above-envelope miss on overflowed segment must reach the tree and prune at root (checks={above_checks})"
        );

        for p in [0, 100, 500, 949, 950, 960, 975, 999, 1000] {
            for o in [0, 5, 10, 30, 479, 480, 485, 979, 980] {
                let part = Part {
                    tokens: p,
                    uncached: 0,
                    output: o,
                };
                assert_eq!(
                    pool.load_limits.fits_request(part, FIRST),
                    pool.load_limits.taken_on(0, (0, part), false),
                    "subcase A mismatch at ({p}, {o})"
                );
            }
        }
    }

    // Subcase B: 10 distinct mutually non-dominated ambiguous witnesses, 1e-14 apart so that
    // their two lines tie, where ONLY slot 9 (dropped from root's 6-slot witness array) accepts
    // (7, 14), and all 128 reject (8, 13).
    {
        let tally_r = Arc::clone(&tally);
        let pool = Arc::new(room_holding(
            sizing(COUNT_ONLY),
            move |_| {
                let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
                let mut r0 = load_limit(&[(CostTerm::Load(LoadField::KvUsage), 1.0)], 100.0, None);
                r0.index = 1;
                r0.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 0.0,
                };
                let mut r1 = load_limit(
                    &[
                        (
                            CostTerm::Load(LoadField::ActiveKv),
                            30.0 * super::super::UNDER_SLACK - 21.0 - 1e-14,
                        ),
                        (QUEUED, 1e-14),
                    ],
                    30.0,
                    None,
                );
                r1.index = 2;
                r1.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 1.0,
                };
                let mut r2 = load_limit(
                    &[
                        (
                            CostTerm::Load(LoadField::ActiveKv),
                            50.0 * super::super::UNDER_SLACK - 27.3 - 10e-14,
                        ),
                        (CostTerm::Load(LoadField::Running), 1e-14),
                    ],
                    50.0,
                    None,
                );
                r2.index = 3;
                r2.request_terms = RequestTerms {
                    prompt: 1.3,
                    output: 1.3,
                };
                vec![sends, r0, r1, r2]
            },
            128,
        ));
        let now = Instant::now();
        let loads: Vec<_> = pool
            .workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let (q, run, kv, active_kv) = if i < 9 {
                    // Slots 7 and 8 trade rows, which leaves slot 9 off the root's list.
                    let row: i32 = [0, 1, 2, 3, 4, 5, 6, 8, 7][i];
                    (9 - row, 1 + row, 0.0, 0.001)
                } else if i == 9 {
                    (0, 10, 0.0, 0.001)
                } else {
                    (0, 0, 0.05, 0.002)
                };
                let mut r = one_rank_load_reqs_only(q, kv, 0.0);
                r.loads[0].num_running_reqs = run;
                r.loads[0].active_token_usage = Some(active_kv);
                r.sampled_at = Some(now);
                (w.url().to_owned(), r)
            })
            .collect();
        pool.staffed(&LoadSnapshot::from_loads_for_test(loads), now);

        let rp = pool.load_limits.request_pool(0).expect("request pool");
        let flags = rp.snaps.first().expect("level 0 snap").flags.load(SeqCst);
        let pts_len = (flags >> 8) & 0xff;
        assert_eq!(
            flags & 2,
            0,
            "subcase B must overflow with 10 distinct witnesses"
        );
        assert!(
            pts_len >= 6,
            "subcase B must still publish 6 witnesses (pts_len={pts_len})"
        );

        let p_hit = Part {
            tokens: 7,
            uncached: 0,
            output: 14,
        };
        let p_miss = Part {
            tokens: 8,
            uncached: 0,
            output: 13,
        };
        assert!(
            pool.load_limits.taken_on(0, (0, p_hit), false),
            "slot 9 must accept (7, 14)"
        );
        assert!(
            !pool.load_limits.taken_on(0, (0, p_miss), false),
            "no worker accepts (8, 13)"
        );

        let before_hit = rp.env_overflow_checks(0);
        assert!(
            pool.load_limits.fits_request(p_hit, FIRST),
            "overflow fallback must find slot 9 for (7, 14)"
        );
        let hit_checks = rp.env_overflow_checks(0) - before_hit;
        assert!(
            6 < hit_checks && hit_checks <= 32,
            "overflow hit must descend past the root's 6 witnesses and prune dominated subtrees rather than scanning all 128 rows (checks={hit_checks})"
        );

        let before_miss = rp.env_overflow_checks(0);
        assert!(
            !pool.load_limits.fits_request(p_miss, FIRST),
            "overflow fallback must reject (8, 13)"
        );
        let miss_checks = rp.env_overflow_checks(0) - before_miss;
        assert!(
            miss_checks <= 32,
            "exact-boundary miss must prune dominated subtrees rather than scanning all 128 rows (checks={miss_checks})"
        );

        for p in 0..=25 {
            for o in 0..=25 {
                let part = Part {
                    tokens: p,
                    uncached: 0,
                    output: o,
                };
                assert_eq!(
                    pool.load_limits.fits_request(part, FIRST),
                    pool.load_limits.taken_on(0, (0, part), false),
                    "subcase B mismatch at ({p}, {o})"
                );
            }
        }
    }
}

#[test]
fn near_tied_output_rules_publish_an_exact_two_point_frontier_at_any_pool_size() {
    use std::sync::mpsc;

    use crate::stages::cost_terms::LoadField;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let under = super::super::UNDER_SLACK;
    // Rooms (200 - i, 10, 10.0000000000003, 300 + i), every eighth worker (1, 20, 30, 500): the
    // two output rules are 3e-13 apart, twice one rounding tolerance of their lines.
    for total in [16_usize, 64, 128] {
        let tally_r = Arc::clone(&tally);
        let pool = Arc::new(room_holding(
            sizing(COUNT_ONLY),
            move |_| {
                let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally_r));
                let running = CostTerm::Load(LoadField::Running);
                let mut r0 = load_limit(
                    &[(QUEUED, 1.0), (running, 200.0 * under - 1.0)],
                    200.0,
                    None,
                );
                r0.index = 1;
                r0.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 0.0,
                };
                let active = CostTerm::Load(LoadField::ActiveKv);
                let usage = CostTerm::Load(LoadField::KvUsage);
                let mut r1 =
                    load_limit(&[(active, 30.0 * under - 10.0), (usage, 10.0)], 30.0, None);
                r1.index = 2;
                r1.request_terms = RequestTerms {
                    prompt: 0.0,
                    output: 1.0,
                };
                let mut r2 =
                    load_limit(&[(active, 30.0 * under - 10.000_000_000_000_3)], 30.0, None);
                r2.index = 3;
                r2.request_terms = RequestTerms {
                    prompt: 0.0,
                    output: 1.0,
                };
                let waiting = CostTerm::Load(LoadField::WaitingUncachedTokens);
                let mut r3 = load_limit(&[(waiting, 1.0)], 500.0, None);
                r3.index = 4;
                r3.request_terms = RequestTerms {
                    prompt: 1.0,
                    output: 1.0,
                };
                vec![sends, r0, r1, r2, r3]
            },
            total,
        ));
        let now = Instant::now();
        let loads: Vec<_> = pool
            .workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let every_eighth = i % 8 == 0;
                let (queued, usage) = if every_eighth {
                    (0, 0.001)
                } else {
                    (i as i32, 0.0)
                };
                let mut r = one_rank_load_reqs_only(queued, usage, 0.0);
                let rank = &mut r.loads[0];
                rank.num_running_reqs = i32::from(every_eighth);
                rank.active_token_usage = Some(if every_eighth { 0.0 } else { 0.001 });
                if !every_eighth {
                    rank.num_waiting_uncached_tokens = (200 - i) as i32;
                }
                r.sampled_at = Some(now);
                (w.url().to_owned(), r)
            })
            .collect();
        pool.staffed(&LoadSnapshot::from_loads_for_test(loads), now);

        let rp = pool.load_limits.request_pool(0).expect("request pool");
        let flags = rp.snaps.first().expect("level 0 snap").flags.load(SeqCst);
        assert_ne!(
            flags & 2,
            0,
            "total={total}: the rules are not tied, so the frontier is exact (flags={flags:#x})"
        );
        assert_eq!(
            (flags >> 8) & 0xff,
            2,
            "total={total}: one point for each kind of worker (flags={flags:#x})"
        );

        // (1, 10) passes every single maximum and fits no worker; two points answer it.
        let miss = Part {
            tokens: 1,
            uncached: 0,
            output: 10,
        };
        let (got, watcher) = {
            let _g = rp.inner.lock();
            let limits = Arc::clone(&pool.load_limits);
            let handle = thread::spawn(move || limits.fits_request(miss, FIRST));
            let (tx, rx) = mpsc::channel();
            let watcher = thread::spawn(move || {
                let _ = tx.send(handle.join());
            });
            (rx.recv_timeout(Duration::from_millis(200)), watcher)
        };
        let _ = watcher.join();
        let fit = match got {
            Ok(Ok(fit)) => fit,
            Err(_) => panic!("total={total}: the boundary miss waited for the pool's lock"),
            Ok(Err(e)) => std::panic::resume_unwind(e),
        };
        assert!(!fit, "total={total}: (1, 10) fits no worker");
        assert_eq!(
            rp.env_overflow_checks(0),
            0,
            "total={total}: the miss read no worker under the pool's lock"
        );
    }
}
