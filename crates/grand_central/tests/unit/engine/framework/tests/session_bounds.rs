//! The session table's bounds: how long an engine has a worker that left
//! keep its pins, and the room a forgotten worker gives back.

use super::*;
use crate::engine::sticky_sessions::Claim;

const HOUR: u64 = 3_600_000_000;

/// The absence time of an engine with one binding for each rule of the idle
/// time given, then `unruled` bindings with no rule.
fn absence_of(idle_times: &[Option<u64>], unruled: usize) -> u64 {
    let binding = |at: usize, sessions: Option<SessionRule>| Binding {
        model: format!("m{at}"),
        plan: Plan::Single,
        profile: 0,
        decode_profile: None,
        shadow: None,
        decode_shadow: None,
        sessions,
    };
    let mut bindings: Vec<Binding> = idle_times
        .iter()
        .enumerate()
        .map(|(at, &ttl_micros)| {
            binding(
                at,
                Some(SessionRule {
                    ttl_micros,
                    ..SESSIONS
                }),
            )
        })
        .collect();
    bindings.extend((0..unruled).map(|at| binding(idle_times.len() + at, None)));
    let engine = Engine::new(
        vec![least_requests_profile()],
        bindings,
        1,
        Needs::default(),
    );
    assert_eq!(
        engine.sessions().absence_micros(),
        engine.pins_absence_micros()
    );
    engine.pins_absence_micros()
}

#[test]
fn a_worker_that_left_keeps_its_pins_for_the_longest_idle_time_of_the_bindings_rules() {
    assert_eq!(absence_of(&[Some(HOUR), Some(5 * HOUR)], 0), 5 * HOUR);
    assert_eq!(absence_of(&[Some(5 * HOUR), Some(HOUR)], 0), 5 * HOUR);
    assert_eq!(absence_of(&[Some(HOUR)], 0), HOUR);
    // A rule with no expiry counts as four hours, and so does a spec whose
    // bindings name no rule.
    assert_eq!(absence_of(&[Some(HOUR), None], 0), 4 * HOUR);
    assert_eq!(absence_of(&[None, Some(5 * HOUR)], 0), 5 * HOUR);
    assert_eq!(absence_of(&[], 1), 4 * HOUR);
    // A binding that names no rule adds no time beside one that does.
    assert_eq!(absence_of(&[Some(HOUR)], 1), HOUR);
}

#[test]
fn a_full_table_records_new_keys_again_once_it_forgets_the_worker_that_held_them() {
    let rule = SessionRule {
        ttl_micros: None,
        sweep_micros: 0,
        ..SESSIONS
    };
    let table = SessionTable::new(0).with_absence(500);
    let pin = |raw: u64, worker: u64| {
        table.lookup(Session::from_raw(raw), 10, &rule);
        table.dispatched(
            Session::from_raw(raw),
            SessionVerdict::Pinned,
            WorkerId(worker),
            0,
        );
    };
    for raw in 1..=4 {
        pin(raw, 1);
    }
    table.one_room_left();
    pin(5, 2);
    let (fresh, none) = (Session::from_raw(1 << 32), [WorkerId(0); 2]);
    assert_eq!(table.lookup(fresh, 20, &rule), none);
    assert_eq!(
        table.claim(fresh, none, WorkerId(2), 20, &rule),
        Claim::NoRoom
    );
    table.left(WorkerId(1));
    // The read at 100 stamps the absence's end: 600.
    table.lookup(Session::from_raw(5), 100, &rule);
    table.lookup(Session::from_raw(5), 599, &rule);
    assert_eq!(
        table.claim(fresh, none, WorkerId(2), 599, &rule),
        Claim::NoRoom,
        "no room comes back inside the absence"
    );
    table.lookup(Session::from_raw(5), 600, &rule);
    assert_eq!(table.pins(Session::from_raw(1)), None, "its only pin went");
    assert_eq!(table.lookup(fresh, 600, &rule), none);
    assert_eq!(
        table.claim(fresh, none, WorkerId(2), 600, &rule),
        Claim::Made(WorkerId(2))
    );
}
