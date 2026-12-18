//! Dispatch can add a booking for a different serving worker without canceling the issue's booking.

use super::*;

/// For a lease's first dispatch, a served host gives the pick index and worker ID but no position.
fn dispatch(
    scorer: &Bucket,
    worker: WorkerId,
    index: u8,
    tokens: u32,
    issued_micros: u64,
    since_micros: u32,
) {
    let lease = Lease {
        target_index: index,
        tokens,
        issued_micros,
        ..Lease::default()
    };
    let target = Target {
        id: worker,
        ..Target::default()
    };
    scorer.on_dispatched(&lease, &target, Side::Single, since_micros);
}

fn last_booked_at(scorer: &Bucket) -> Option<u64> {
    let partition = of(scorer, "m");
    let pool = partition.lock();
    pool.window.back().map(|booking| booking.at_micros)
}

#[test]
fn a_first_dispatch_on_another_target_books_the_worker_that_serves() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(3);
    led(&scorer, &pool, 0, SECOND);
    book(&scorer, &pool, 0, 300, SECOND);
    dispatch(&scorer, pool[0].id, 0, 300, SECOND, 250);
    assert_eq!(loads(&scorer), (vec![300, 0, 0], 300));
    // The second target is pool[2]. Its dispatch predates the intervening booking.
    book(&scorer, &pool, 1, 10, SECOND + 400);
    dispatch(&scorer, pool[2].id, 1, 300, SECOND, 250);
    assert_eq!(loads(&scorer), (vec![300, 10, 300], 610));
    assert_eq!(last_booked_at(&scorer), Some(SECOND + 250));
    // At 6 s plus 1 µs the issue has expired, but the dispatch is still within the window.
    book(&scorer, &pool, 1, 1, 6 * SECOND + 1);
    assert_eq!(loads(&scorer), (vec![0, 11, 300], 311));
    dispatch(&scorer, WorkerId(999), 1, 300, 6 * SECOND, 250);
    assert_eq!(loads(&scorer), (vec![0, 11, 300], 311));
}

#[test]
fn a_dispatch_s_booking_is_dated_no_later_than_the_newest_on_file() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(2);
    led(&scorer, &pool, 0, SECOND);
    // A partition with no booking on file takes the gateway's date.
    dispatch(&scorer, pool[1].id, 1, 50, SECOND, 250);
    assert_eq!(last_booked_at(&scorer), Some(SECOND + 250));
    // A far-future gateway time could expire the entire window. With bookings on file, cap it
    // at the later of the last booking time and the lease's issue time.
    book(&scorer, &pool, 0, 40, 2 * SECOND);
    dispatch(&scorer, pool[1].id, 1, 7, 2 * SECOND, u32::MAX);
    assert_eq!(loads(&scorer), (vec![40, 57], 97));
    assert_eq!(last_booked_at(&scorer), Some(2 * SECOND));
    dispatch(&scorer, pool[1].id, 1, 3, 3 * SECOND, 250);
    assert_eq!(loads(&scorer), (vec![40, 60], 100));
    assert_eq!(last_booked_at(&scorer), Some(3 * SECOND));
}

#[test]
fn a_dispatch_told_past_its_interval_books_nothing() {
    let scorer = scorer(NEVER, 1.5, 1);
    let pool = pool(3);
    led(&scorer, &pool, 0, SECOND);
    book(&scorer, &pool, 0, 300, SECOND);
    book(&scorer, &pool, 1, 10, 3 * SECOND);
    assert_eq!(loads(&scorer), (vec![0, 10, 0], 10));
    // The dispatch was 250 µs after issue but already over a window old when reported.
    dispatch(&scorer, pool[2].id, 1, 300, SECOND, 250);
    assert_eq!(loads(&scorer), (vec![0, 10, 0], 10));
    assert_eq!(last_booked_at(&scorer), Some(3 * SECOND));
}

#[test]
fn a_dispatch_s_booking_ends_no_booking_newer_than_itself() {
    let scorer = scorer(NEVER, 1.5, 1);
    let pool = pool(3);
    let tenth = SECOND / 10;
    led(&scorer, &pool, 0, 10 * SECOND);
    for (tokens, at_micros) in [(1, 100 * tenth), (2, 105 * tenth), (4, 107 * tenth)] {
        book(&scorer, &pool, 0, tokens, at_micros);
    }
    // Below capacity, a dispatch can precede the front by up to one interval.
    dispatch(&scorer, pool[1].id, 1, 8, 90 * tenth, 0);
    assert_eq!(loads(&scorer), (vec![7, 8, 0], 15));
    assert_eq!(last_booked_at(&scorer), Some(90 * tenth));
    // The front sets the limit even when the last arrival has an earlier timestamp.
    dispatch(&scorer, pool[2].id, 1, 16, 89 * tenth, 0);
    assert_eq!(loads(&scorer), (vec![7, 8, 0], 15));
}

#[test]
fn a_late_dispatch_into_a_full_window_ends_no_newer_booking() {
    let scorer = scorer(NEVER, 1.5, 1);
    let pool = pool(3);
    let tenth = SECOND / 10;
    led(&scorer, &pool, 0, 10 * SECOND);
    book(&scorer, &pool, 0, 1, 100 * tenth);
    for _ in 2..WINDOW_CAP {
        book(&scorer, &pool, 1, 1, 105 * tenth);
    }
    let full = WINDOW_CAP as u64;
    assert_eq!(loads(&scorer), (vec![1, full - 2, 0], full - 1));
    dispatch(&scorer, pool[2].id, 1, 8, 92 * tenth, 0);
    assert_eq!(loads(&scorer), (vec![1, full - 2, 8], full + 7));
    assert_eq!(of(&scorer, "m").lock().window.len(), WINDOW_CAP);
    // At capacity the front would be evicted regardless of age, exposing the second booking.
    // The dispatch must be at most one interval earlier than each of the two.
    dispatch(&scorer, pool[2].id, 1, 8, 92 * tenth, 0);
    assert_eq!(loads(&scorer), (vec![1, full - 2, 8], full + 7));
    assert_eq!(of(&scorer, "m").lock().window.len(), WINDOW_CAP);
    dispatch(&scorer, pool[2].id, 1, 8, 95 * tenth, 0);
    assert_eq!(loads(&scorer), (vec![0, full - 2, 16], full + 14));
    assert_eq!(of(&scorer, "m").lock().window.len(), WINDOW_CAP);
}

#[test]
fn a_late_dispatch_is_held_against_the_front_of_a_full_window_too() {
    let scorer = scorer(NEVER, 1.5, 1);
    let pool = pool(3);
    let tenth = SECOND / 10;
    led(&scorer, &pool, 0, 10 * SECOND);
    book(&scorer, &pool, 0, 1, 100 * tenth);
    book(&scorer, &pool, 1, 1, 90 * tenth);
    for _ in 2..WINDOW_CAP {
        book(&scorer, &pool, 1, 1, 105 * tenth);
    }
    let full = WINDOW_CAP as u64;
    assert_eq!(loads(&scorer), (vec![1, full - 1, 0], full));
    // The second booking is older. Passing its check alone would admit 8.5 s.
    dispatch(&scorer, pool[2].id, 1, 8, 85 * tenth, 0);
    assert_eq!(loads(&scorer), (vec![1, full - 1, 0], full));
    assert_eq!(of(&scorer, "m").lock().window.len(), WINDOW_CAP);
    dispatch(&scorer, pool[2].id, 1, 8, 92 * tenth, 0);
    assert_eq!(loads(&scorer), (vec![0, full - 1, 8], full + 7));
    assert_eq!(of(&scorer, "m").lock().window.len(), WINDOW_CAP);
}

#[test]
fn a_late_dispatch_ends_no_booking_newer_than_its_date() {
    let scorer = scorer(NEVER, 1.5, 1);
    let pool = pool(3);
    let tenth = SECOND / 10;
    led(&scorer, &pool, 0, 10 * SECOND);
    // The first issue at 11.2 s expires the 9.6 s booking, leaving 10.5 s ahead of 9 s.
    book(&scorer, &pool, 0, 1, 96 * tenth);
    book(&scorer, &pool, 0, 1, 105 * tenth);
    book(&scorer, &pool, 1, 1, 90 * tenth);
    for _ in 2..WINDOW_CAP {
        book(&scorer, &pool, 1, 1, 112 * tenth);
    }
    let full = WINDOW_CAP as u64;
    assert_eq!(loads(&scorer), (vec![1, full - 1, 0], full));
    assert_eq!(of(&scorer, "m").lock().window.len(), WINDOW_CAP);
    // The cap evicts the 10.5 s booking and the 9 s booking expires. A late dispatch leaves
    // the newer bookings at 11.2 s intact because it does not signal a clock rollback.
    dispatch(&scorer, pool[2].id, 1, 8, 101 * tenth, 0);
    assert_eq!(loads(&scorer), (vec![0, full - 2, 8], full + 6));
    assert_eq!(of(&scorer, "m").lock().window.len(), WINDOW_CAP - 1);
}

#[test]
fn a_late_dispatch_ends_no_newer_booking_short_of_the_cap_either() {
    let scorer = scorer(NEVER, 1.5, 1);
    let pool = pool(3);
    let hundredth = SECOND / 100;
    led(&scorer, &pool, 0, 100 * SECOND);
    book(&scorer, &pool, 0, 1, 10_020 * hundredth);
    book(&scorer, &pool, 0, 2, 10_120 * hundredth);
    dispatch(&scorer, pool[2].id, 1, 4, 9_920 * hundredth, 100_000);
    assert_eq!(loads(&scorer), (vec![3, 0, 4], 7));
    // The issue at 101.9 s expires the front. A clock rollback to 100.15 s removes the next,
    // leaving the 99.3 s dispatch ahead of 101.9 s.
    book(&scorer, &pool, 1, 8, 10_190 * hundredth);
    book(&scorer, &pool, 1, 16, 10_015 * hundredth);
    assert_eq!(loads(&scorer), (vec![0, 24, 4], 28));
    // At 100.5 s the dispatch expires 99.3 s but leaves 101.9 s more than a window ahead.
    dispatch(&scorer, pool[2].id, 1, 32, 10_050 * hundredth, 0);
    assert_eq!(loads(&scorer), (vec![0, 24, 32], 56));
    assert_eq!(of(&scorer, "m").lock().window.len(), 3);
}

#[test]
fn a_dispatch_books_each_partition_that_lists_its_worker() {
    let scorer = scorer(NEVER, 1.5, 5);
    let (pool_a, pool_b) = (pool(2), pool(4));
    for (model, pool) in [("a", &pool_a), ("b", &pool_b)] {
        led_by(&scorer, &prefill(model, 0, SECOND), pool, &all(pool));
    }
    // Both models list the second row, and one alone the fourth.
    dispatch(&scorer, pool_a[1].id, 1, 30, SECOND, 250);
    dispatch(&scorer, pool_b[3].id, 1, 9, SECOND, 250);
    let booked = |model: &str| {
        let partition = of(&scorer, model);
        let held = partition.lock();
        let loads: Vec<u64> = held.members.iter().map(|member| member.load).collect();
        (loads, held.total)
    };
    assert_eq!(booked("a"), (vec![0, 30], 30));
    assert_eq!(booked("b"), (vec![0, 30, 0, 9], 39));
}

#[test]
fn a_dispatch_on_another_target_of_the_issue_s_worker_books_nothing() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(3);
    led(&scorer, &pool, 0, SECOND);
    book(&scorer, &pool, 0, 300, SECOND);
    let told = |index: u8, target: Target| {
        let lease = Lease {
            target_index: index,
            booked: pool[0].id,
            tokens: 300,
            issued_micros: SECOND,
            ..Lease::default()
        };
        scorer.on_dispatched(&lease, &target, Side::Single, 250);
    };
    // The lease's `booked` ID identifies the same worker even on a different rank.
    told(
        1,
        Target {
            id: pool[0].id,
            dp_rank: 1,
            ..Target::default()
        },
    );
    assert_eq!(loads(&scorer), (vec![300, 0, 0], 300));
    told(
        2,
        Target {
            id: pool[2].id,
            ..Target::default()
        },
    );
    assert_eq!(loads(&scorer), (vec![300, 0, 300], 600));
}

#[test]
fn a_pair_pick_s_second_target_books_its_decode_and_not_the_prefill_again() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(3);
    led(&scorer, &pool, 0, SECOND);
    let target = |decode: u32| Target {
        position: 0,
        id: pool[0].id,
        dp_rank: 0,
        pair: Some(Pair {
            decode_position: decode,
            decode_id: pool[decode as usize].id,
            ..Pair::default()
        }),
    };
    let mut targets = Targets::new();
    targets.push(target(1));
    targets.push(target(2));
    let decision = Decision::Pick(Pick {
        targets,
        ..Pick::default()
    });
    let lease = |side: Side, booked: WorkerId, index: u8| Lease {
        side,
        target_index: index,
        booked,
        tokens: 300,
        issued_micros: SECOND,
        ..Lease::default()
    };
    let prefill = pool[0].id;
    scorer.on_decision_issued(&lease(Side::Prefill, prefill, 0), &decision);
    scorer.on_dispatched(
        &lease(Side::Prefill, prefill, 1),
        &target(2),
        Side::Prefill,
        250,
    );
    assert_eq!(loads(&scorer), (vec![300, 0, 0], 300));
    let decode = pool[1].id;
    scorer.on_decision_issued(&lease(Side::Decode, decode, 0), &decision);
    assert_eq!(loads(&scorer), (vec![300, 300, 0], 600));
    scorer.on_dispatched(
        &lease(Side::Decode, decode, 1),
        &target(2),
        Side::Decode,
        250,
    );
    assert_eq!(loads(&scorer), (vec![300, 300, 300], 900));
}

/// Without a decode call, the store reports issue and then dispatch for the target taken.
#[test]
fn a_decode_issued_at_its_dispatch_books_once_and_ends_no_newer_booking() {
    // The store omits pool positions and dates the issue on receipt at 3 s. The gateway's time
    // (1 s plus 250 µs) would imply a rollback of over a window and expire the 3 s booking.
    let datings = [(3 * SECOND, 1_000_u64), (SECOND + 250, 0)];
    for taken in [0_u8, 1] {
        for (issued_micros, stands) in datings {
            let scorer = scorer(NEVER, 1.5, 1);
            let pool = pool(4);
            led(&scorer, &pool, 0, SECOND);
            book(&scorer, &pool, 3, 1_000, 3 * SECOND);
            let target = |decode: usize| Target {
                id: pool[0].id,
                pair: Some(Pair {
                    decode_id: pool[decode].id,
                    ..Pair::default()
                }),
                ..Target::default()
            };
            let mut targets = Targets::new();
            targets.push(target(1));
            targets.push(target(2));
            let decision = Decision::Pick(Pick {
                targets,
                ..Pick::default()
            });
            let serves = 1 + usize::from(taken);
            let lease = |issued_micros: u64| Lease {
                side: Side::Decode,
                target_index: taken,
                booked: pool[serves].id,
                tokens: 300,
                issued_micros,
                ..Lease::default()
            };
            scorer.on_decision_issued(&lease(issued_micros), &decision);
            let sent = Target {
                id: pool[serves].id,
                ..Target::default()
            };
            scorer.on_dispatched(&lease(SECOND), &sent, Side::Decode, 250);
            let mut booked = vec![0, 0, 0, stands];
            booked[serves] = 300;
            let read = loads(&scorer);
            assert_eq!(
                read,
                (booked, 300 + stands),
                "target {taken} at {issued_micros}"
            );
        }
    }
}

/// The store sets `booked` from the decode side's own target when deriving its lease.
#[test]
fn a_decode_side_s_dispatch_on_another_rank_of_its_worker_books_nothing() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(3);
    led(&scorer, &pool, 0, SECOND);
    let mut targets = Targets::new();
    for rank in [0, 1] {
        targets.push(Target {
            position: 0,
            id: pool[0].id,
            dp_rank: 0,
            pair: Some(Pair {
                decode_position: 1,
                decode_id: pool[1].id,
                decode_dp_rank: rank,
                ..Pair::default()
            }),
        });
    }
    let picked = crate::store::PickRecord::of_decodes(&targets);
    let decision = Decision::Pick(Pick {
        targets,
        ..Pick::default()
    });
    let prefill = Lease {
        side: Side::Prefill,
        target_index: 0,
        booked: pool[0].id,
        tokens: 300,
        issued_micros: SECOND,
        ..Lease::default()
    };
    let side = crate::store::DecodeSide {
        target: pool[1].id,
        picked,
        session: view::Session::NONE,
        session_verdict: crate::engine::SessionVerdict::None,
        state: crate::store::LeaseState::ISSUED,
        tokens: 300,
        target_index: 0,
        untold: false,
    };
    let decode = side.lease(&prefill);
    scorer.on_decision_issued(&decode, &decision);
    assert_eq!(loads(&scorer), (vec![0, 300, 0], 300));
    // The first dispatch uses the frame's target index on the decode side's lease.
    let told = Lease {
        target_index: 1,
        ..decode
    };
    let on = Target {
        id: pool[1].id,
        dp_rank: 1,
        ..Target::default()
    };
    scorer.on_dispatched(&told, &on, Side::Decode, 250);
    assert_eq!(loads(&scorer), (vec![0, 300, 0], 300), "booked once");
}

#[test]
fn a_decode_side_lease_books_its_pair_s_decode_and_not_the_prefill() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(2);
    led(&scorer, &pool, 0, SECOND);
    let paired = |decode_position: u32, decode_id: WorkerId| {
        let mut targets = Targets::new();
        targets.push(Target {
            position: 0,
            id: pool[0].id,
            dp_rank: 0,
            pair: Some(Pair {
                decode_position,
                decode_id,
                ..Pair::default()
            }),
        });
        Decision::Pick(Pick {
            targets,
            ..Pick::default()
        })
    };
    let lease = |side: Side| Lease {
        side,
        tokens: 300,
        issued_micros: SECOND,
        ..Lease::default()
    };
    scorer.on_decision_issued(&lease(Side::Decode), &paired(7, WorkerId(907)));
    assert_eq!(
        loads(&scorer),
        (vec![0, 0], 0),
        "a decode this partition does not list books nothing, and not on the pair's prefill"
    );
    scorer.on_decision_issued(&lease(Side::Prefill), &paired(7, WorkerId(907)));
    assert_eq!(
        loads(&scorer),
        (vec![300, 0], 300),
        "the prefill side books the prefill"
    );
    scorer.on_decision_issued(&lease(Side::Decode), &paired(1, pool[1].id));
    assert_eq!(
        loads(&scorer),
        (vec![300, 300], 600),
        "a decode the partition lists is booked as itself"
    );
}
