use super::*;

#[test]
fn adopt_join_and_restart_cap_positions_strictly_below_u64_max() {
    let fresh = Log::new(4);
    assert_eq!(fresh.join(at(u64::MAX, 1)), Err(LogPositionLost));
    assert_eq!(fresh.restart(at(u64::MAX, 1)), Err(LogPositionLost));
    assert_eq!(fresh.head(), Position::default());

    let joined = Log::new(4);
    assert_eq!(joined.join(at(u64::MAX - 1, 1)), Ok(()));
    assert_eq!(joined.head(), at(u64::MAX - 1, 1));
    assert_eq!(joined.adopt(at(u64::MAX, 1)).unwrap_err(), LogPositionLost);
    assert_eq!(joined.adopt(at(0, 1)).unwrap_err(), LogPositionLost);

    let near = Log::new(4);
    near.restart(at(u64::MAX - 2, 1)).unwrap();
    let guard = near.adopt(at(u64::MAX - 1, 1)).expect("last valid seq");
    status_at(&near, at(u64::MAX - 1, 1), 1);
    assert!(guard.landed());
    assert_eq!(near.head(), at(u64::MAX - 1, 1));
    assert_eq!(near.adopt(at(u64::MAX, 1)).unwrap_err(), LogPositionLost);
    assert_eq!(near.adopt(at(0, 1)).unwrap_err(), LogPositionLost);
}

#[test]
fn push_and_fresh_decline_at_ceiling_and_preserve_active_adoption_guard() {
    // Both head.seq and unnamed start at u64::MAX.
    let at_max = Log::new(4).starting_after(u64::MAX);
    assert!(!drains(&at_max, None, None, 1));
    assert!(!at_max.member(None, None, 1, relabel(1), None, None));
    at_max.generation(None, 7);
    assert_eq!(at_max.head(), at(u64::MAX, 0));

    // At u64::MAX - 1, next_seq declines allocating u64::MAX so callers' `seq + 1` cannot overflow.
    let at_ceiling = Log::new(4).starting_after(u64::MAX - 1);
    assert!(!drains(&at_ceiling, None, None, 1));
    assert_eq!(at_ceiling.head(), at(u64::MAX - 1, 0));

    // Lowering head via restart keeps unnamed at u64::MAX - 1; a declined unled push must NOT clear
    // an active AdoptionGuard.
    let lowered = Log::new(4).starting_after(u64::MAX - 1);
    lowered.restart(at(10, 1)).unwrap();
    let guard = lowered.adopt(at(11, 1)).expect("active adoption guard");
    assert!(!drains(&lowered, None, None, 1));
    assert_eq!(lowered.head(), at(10, 1));
    status_at(&lowered, at(11, 1), 1);
    assert!(
        guard.landed(),
        "declined overflow push must not cancel an active AdoptionGuard"
    );
    assert_eq!(lowered.head(), at(11, 1));

    // A leading log that reaches u64::MAX - 1 declines further writes under its term.
    let led = Log::new(4);
    led.restart(at(u64::MAX - 2, 1)).unwrap();
    led.term_rose(2);
    assert_eq!(led.head(), at(u64::MAX - 1, 2));
    assert!(!drains(&led, None, Some(2), 1));
    assert!(!led.member(None, Some(2), 1, relabel(1), None, None));
    led.generation(None, 9);
    assert_eq!(led.head(), at(u64::MAX - 1, 2));
}

#[test]
fn term_rose_declines_without_mutating_state_at_ceiling() {
    let at_max = Log::new(4).starting_after(u64::MAX);
    at_max.term_rose(1);
    assert_eq!(at_max.head(), at(u64::MAX, 0));
    assert_eq!(at_max.term(), 0);
    assert_eq!(at_max.leads(1), Err(NotLeading::NotYet));

    let exhausted = Log::new(4);
    exhausted.restart(at(u64::MAX - 1, 1)).unwrap();
    exhausted.term_rose(2);
    assert_eq!(exhausted.head(), at(u64::MAX - 1, 1));
    assert_eq!(exhausted.term(), 1);
    assert_eq!(exhausted.leads(2), Err(NotLeading::NotYet));
    assert_eq!(exhausted.followed(), Some(1));

    let near = Log::new(4);
    near.restart(at(u64::MAX - 2, 1)).unwrap();
    near.term_rose(2);
    assert_eq!(near.head(), at(u64::MAX - 1, 2));
    assert_eq!(near.leads(2), Ok(()));
    near.term_rose(3);
    assert_eq!(near.head(), at(u64::MAX - 1, 2));
    assert_eq!(near.term(), 2);
    assert_eq!(near.leads(2), Ok(()));
}

#[cfg(feature = "controller")]
#[test]
fn publish_limits_caps_below_u64_max_atomically_for_range_from_callers() {
    let exhausted = Log::new(4);
    exhausted.restart(at(u64::MAX - 2, 1)).unwrap();
    exhausted.term_rose(2);
    assert_eq!(exhausted.head(), at(u64::MAX - 1, 2));
    assert_eq!(exhausted.publish_limits(2, 1, &[0], || true), None);
    assert_eq!(exhausted.publish_limits(2, 1, &[], || true), None);
    assert_eq!(exhausted.head(), at(u64::MAX - 1, 2));

    // Only one sequence slot below u64::MAX remains: publishing two limits must fail atomically.
    let near = Log::new(4);
    near.restart(at(u64::MAX - 3, 1)).unwrap();
    near.term_rose(2);
    assert_eq!(near.head(), at(u64::MAX - 2, 2));
    assert_eq!(near.publish_limits(2, 1, &[0, 1], || true), None);
    assert_eq!(near.head(), at(u64::MAX - 2, 2));

    // Publishing one limit fits at u64::MAX - 1, so callers' `zip(first..)` advances cleanly to u64::MAX.
    let first = near
        .publish_limits(2, 1, &[7], || true)
        .expect("fits at u64::MAX - 1");
    assert_eq!(first, u64::MAX - 1);
    assert_eq!(near.head(), at(u64::MAX - 1, 2));
    let zipped: Vec<u64> = [7usize].iter().zip(first..).map(|(_, s)| s).collect();
    assert_eq!(zipped, vec![u64::MAX - 1]);
    let mut out = Vec::new();
    near.read(at(u64::MAX - 2, 2), 4, &mut out).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].at, at(u64::MAX - 1, 2));
    assert_eq!(
        out[0].event,
        Event::RateLimits {
            generation: 1,
            limit: 7
        }
    );
}
