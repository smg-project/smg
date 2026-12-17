//! Lookups check each key's expiry even between sweeps. A shared table takes the shortest
//! nonzero sweep interval so a slow rule cannot delay reclamation for a faster one.

use super::*;

#[test]
fn idle_keys_are_swept_once_the_interval_passes() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(1), 0, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    table.lookup(s(2), 900, &RULE);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(table.len(), 2);
    table.lookup(s(5), 950, &RULE);
    assert_eq!(table.pins(s(1)), Some([WorkerId(1), WorkerId(0)]));
    table.lookup(s(6), 1_100, &RULE);
    assert_eq!(table.pins(s(1)), None);
    assert_eq!(table.pins(s(2)), Some([WorkerId(2), WorkerId(0)]));
    let forever = SessionTable::new(0);
    let no_ttl = SessionRule {
        ttl_micros: None,
        ..RULE
    };
    forever.lookup(s(1), 0, &no_ttl);
    forever.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    forever.lookup(s(2), 1_000_000, &no_ttl);
    assert_eq!(forever.pins(s(1)), Some([WorkerId(1), WorkerId(0)]));
}

#[test]
fn a_long_sweep_rule_does_not_defer_another_rules_expiry() {
    let hourly = SessionRule {
        ttl_micros: Some(3_600_000_000),
        sweep_micros: 3_600_000_000,
        ..RULE
    };
    let table = SessionTable::new(RULE.sweep_micros.min(hourly.sweep_micros));
    table.lookup(s(1), 0, &hourly);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    table.lookup(s(2), 0, &RULE);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(table.lookup(s(2), 2_000, &RULE), [WorkerId(0); 2]);
    assert_eq!(table.pins(s(1)), Some([WorkerId(1), WorkerId(0)]));
}

/// Changing to a nonzero interval makes a pass due at once. Zero keeps the old one for prior keys.
#[test]
fn a_table_takes_a_new_documents_two_times_and_keeps_its_keys() {
    let pin = |table: &SessionTable, key: u64, at: u64| {
        table.lookup(mixed(key), at, &RULE);
        table.dispatched(mixed(key), SessionVerdict::Pinned, WorkerId(key), 0);
    };
    // With no interval, the first idle pass is due only at `u64::MAX`.
    let table = SessionTable::new(0).with_shards(8);
    pin(&table, 1, 0);
    table.sweep_due(5_000);
    assert_eq!(table.len(), 1, "a table with no interval sweeps nothing");
    table.set_times(RULE.sweep_micros, 7_000);
    assert_eq!((table.sweep_micros(), table.absence_micros()), (100, 7_000));
    assert_eq!(table.len(), 1, "the new times keep the keys");
    table.sweep_due(5_000);
    assert_eq!(table.len(), 0, "the first pass under the new interval");
    pin(&table, 2, 5_000);
    table.set_times(0, 9_000);
    assert_eq!((table.sweep_micros(), table.absence_micros()), (100, 9_000));
    assert_eq!(table.len(), 1, "the new times keep the keys");
    let pins = table.pins(mixed(2));
    assert_eq!(pins, Some([WorkerId(2), WorkerId(0)]), "and their pins");
    table.sweep_due(6_200);
    assert_eq!(table.len(), 0, "a pass under the interval that stood");
    assert_eq!(instants(&table), (6_300, 6_300));
    table.set_times(RULE.sweep_micros, 9_500);
    assert_eq!(table.absence_micros(), 9_500);
    assert_eq!(instants(&table), (6_300, 6_300), "the same interval");

    let table = SessionTable::new(1_000_000).with_shards(8);
    table.sweep_due(10);
    pin(&table, 3, 20);
    table.sweep_due(2_000);
    assert_eq!(table.len(), 1, "the long interval's pass is not due");
    table.set_times(RULE.sweep_micros, 7_000);
    assert_eq!(table.len(), 1, "the new times keep the keys");
    table.sweep_due(2_000);
    assert_eq!(table.len(), 0, "the shorter interval's pass is due at once");
}

/// Next sweep and next pass over idle keys, in microseconds.
fn instants(table: &SessionTable) -> (u64, u64) {
    let read = |word: &AtomicU64| word.load(Ordering::Relaxed);
    (
        read(&table.next_sweep_micros),
        read(&table.next_pass_micros),
    )
}

/// If the absent list is locked, the request leaves the sweep due for a later call.
#[test]
fn a_requests_sweep_takes_no_turn_and_waits_for_none_while_the_list_is_locked() {
    use std::sync::{mpsc, Arc};
    let table = Arc::new(SessionTable::new(1_000_000).with_shards(8));
    table.lookup(mixed(4), 10, &RULE);
    assert_eq!(instants(&table), (1_000_010, 1_000_010));
    let (locked, is_locked) = mpsc::channel();
    let (looked, has_looked) = mpsc::channel::<()>();
    let holder = {
        let table = Arc::clone(&table);
        std::thread::spawn(move || {
            let absent = table.absent.lock();
            locked.send(()).expect("the case waits for the holder");
            // On timeout a blocking sweep takes the turn and fails the test without hanging.
            let _ = has_looked.recv_timeout(std::time::Duration::from_secs(120));
            drop(absent);
        })
    };
    is_locked.recv().expect("the holder took the lock");
    table.lookup(mixed(5), 1_000_020, &RULE);
    assert_eq!(instants(&table), (1_000_010, 1_000_010), "no turn taken");
    assert_eq!(table.len(), 2, "no turn taken: the key past its end stands");
    looked.send(()).expect("the holder waits for the case");
    holder.join().expect("the holder ends");
    table.lookup(mixed(6), 1_000_020, &RULE);
    assert_eq!(instants(&table), (2_000_020, 2_000_020), "the turn left");
    assert_eq!(table.len(), 2, "the key past its end left");
}

/// Read the interval first so a change between reads pairs the new due time with the old interval.
#[test]
fn a_requests_sweep_whose_turn_moved_ahead_of_the_lock_leaves_it() {
    const OLD: u64 = 1_000_000;
    let table = SessionTable::new(OLD).with_shards(8);
    table.lookup(mixed(4), 10, &RULE);
    table.dispatched(mixed(4), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(instants(&table), (1_000_010, 1_000_010));
    // The request saw the old turn due before the spec changed.
    let new = RULE.sweep_micros;
    table.set_times(new, 7_000);
    assert_eq!(instants(&table), (0, 0));
    table.sweep_where_free((1_000_010, OLD), 1_000_015);
    assert_eq!(instants(&table), (0, 0), "the document's pass stays due");
    assert_eq!(table.len(), 1, "and no key was walked");
    // A leave and an interval change can both set the due time to zero.
    // Recheck the interval as well as the due time under the lock.
    table.sweep_where_free((0, OLD), 400);
    assert_eq!(instants(&table), (0, 0), "the document's pass stays due");
    table.sweep_where_free((0, new), 500);
    assert_eq!(instants(&table), (600, 600));
    // Time the absence from the sweep that sees the leave.
    table.left(WorkerId(1));
    assert_eq!(instants(&table), (0, 600));
    table.sweep_where_free((600, new), 650);
    assert_eq!(*table.absent.lock(), [(WorkerId(1), 0)], "not stamped");
    table.sweep_where_free((0, new), 700);
    assert_eq!(*table.absent.lock(), [(WorkerId(1), 7_700)]);
    assert_eq!(instants(&table), (800, 800));
    // A second request saw the same leave before the first took the turn.
    table.sweep_where_free((0, new), 900);
    assert_eq!(instants(&table), (800, 800), "a turn is taken once");
    table.sweep_as_read(750);
    assert_eq!(instants(&table), (800, 800), "nothing is due at 750");
    table.sweep_as_read(900);
    assert_eq!(instants(&table), (1_000, 1_000));
}

/// A due timer rechecks under the lock. Both settings in `set_times` wait for that same lock.
#[test]
fn a_timers_sweep_and_new_times_wait_for_the_lists_lock() {
    use std::sync::Arc;
    const LONG: u64 = 1_000_000;
    type Writes = fn(&SessionTable, &mut Vec<(WorkerId, u64)>);
    let table = Arc::new(SessionTable::new(LONG).with_shards(8));
    table.sweep_due(10);
    table.lookup(mixed(4), 20, &RULE);
    assert_eq!(instants(&table), (1_000_010, 1_000_010));
    // A slow thread may hide a missing wait if it hasn't reached the lock by the last yield.
    // It cannot make a call that waits fail this check.
    let behind_the_lock = |call: fn(&SessionTable), writes: Writes| {
        let started = Arc::new(AtomicBool::new(false));
        let mut absent = table.absent.lock();
        let thread = {
            let (table, started) = (Arc::clone(&table), Arc::clone(&started));
            std::thread::spawn(move || {
                started.store(true, Ordering::Relaxed);
                call(&table);
            })
        };
        while !started.load(Ordering::Relaxed) {
            std::thread::yield_now();
        }
        for _ in 0..1_000 {
            std::thread::yield_now();
        }
        let waited = (
            !thread.is_finished(),
            instants(&table),
            (table.sweep_micros(), table.absence_micros()),
        );
        writes(&table, &mut absent);
        drop(absent);
        thread.join().expect("the call ends");
        waited
    };
    let times = (LONG, ABSENT_WORKER_PIN_TTL_MICROS);
    // The sweep must stamp a leave recorded while it waited.
    let leaves: Writes = |table, absent| {
        absent.push((WorkerId(9), 0));
        table.next_sweep_micros.store(0, Ordering::Relaxed);
    };
    let waited = behind_the_lock(|table| table.sweep_due(1_000_020), leaves);
    assert_eq!(waited, (true, (1_000_010, 1_000_010), times));
    assert_eq!(table.len(), 0, "the turn is taken behind the holder");
    let ends = 1_000_020 + ABSENT_WORKER_PIN_TTL_MICROS;
    assert_eq!(*table.absent.lock(), [(WorkerId(9), ends)], "the leave too");
    assert_eq!(instants(&table), (2_000_020, 2_000_020));
    // Another sweep took the pass while this one waited.
    table.lookup(mixed(5), 2_000_030, &RULE);
    let taken: Writes = |table, _| {
        table.next_pass_micros.store(4_000_000, Ordering::Relaxed);
        table.next_sweep_micros.store(4_000_000, Ordering::Relaxed);
    };
    let waited = behind_the_lock(|table| table.sweep_due(3_000_000), taken);
    assert_eq!(waited, (true, (2_000_020, 2_000_020), times));
    assert_eq!(table.len(), 1, "a pass is not walked twice");
    assert_eq!(instants(&table), (4_000_000, 4_000_000));
    let waited = behind_the_lock(|table| table.set_times(RULE.sweep_micros, 7_000), |_, _| {});
    assert_eq!(waited, (true, (4_000_000, 4_000_000), times));
    assert_eq!(instants(&table), (0, 0), "the new interval's pass is due");
    let times = (table.sweep_micros(), table.absence_micros());
    assert_eq!(times, (RULE.sweep_micros, 7_000));
}

/// On renewal, keep an expiry in `[idle_end, idle_end + new_interval)`. Otherwise use the new rule.
#[test]
fn a_key_renewed_under_a_new_interval_keeps_an_end_inside_it() {
    const SECOND: u64 = 1_000_000;
    let rule = |sweep_s: u64| SessionRule {
        ttl_micros: Some(10 * SECOND),
        sweep_micros: sweep_s * SECOND,
        ..RULE
    };
    let ends = |table: &SessionTable| table.held(s(1)).map(|(_, ends)| ends);
    let table = SessionTable::new(60 * SECOND);
    table.lookup(s(1), 35 * SECOND, &rule(60));
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(ends(&table), Some(SessionExpiry::At(60 * SECOND)));
    // The idle time ends at 55 s. Rounding afresh would move expiry from 60 s to 80 s.
    table.lookup(s(1), 45 * SECOND, &rule(40));
    assert_eq!(ends(&table), Some(SessionExpiry::At(60 * SECOND)));
    table.lookup(s(1), 58 * SECOND, &rule(40));
    assert_eq!(ends(&table), Some(SessionExpiry::At(80 * SECOND)));
}

#[test]
fn a_key_is_held_with_the_instant_its_rule_forgets_it() {
    let table = SessionTable::new(RULE.sweep_micros);
    assert_eq!(table.held(s(1)), None);
    table.lookup(s(1), 50, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    // Idle time ends at 1,050 µs. A lookup can still renew the key before expiry at 1,100 µs.
    assert_eq!(
        table.held(s(1)),
        Some(([WorkerId(1), WorkerId(0)], SessionExpiry::At(1_100)))
    );
    assert_eq!(table.lookup(s(1), 1_060, &RULE), [WorkerId(1), WorkerId(0)]);
    let renewed = table.held(s(1)).map(|(_, ends)| ends);
    assert_eq!(renewed, Some(SessionExpiry::At(2_100)));
    let for_ever = SessionRule {
        ttl_micros: None,
        sweep_micros: 0,
        ..RULE
    };
    table.lookup(s(2), 50, &for_ever);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(
        table.held(s(2)),
        Some(([WorkerId(2), WorkerId(0)], SessionExpiry::Never))
    );
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(3), 0);
    assert_eq!(
        table.held(s(3)),
        Some(([WorkerId(3), WorkerId(0)], SessionExpiry::Unread))
    );
}

/// `pins_at` and `pins_and_idle_at` must agree with a decision's view of the live pins.
#[test]
fn a_keys_pins_are_read_as_they_are_with_nothing_written() {
    let table = SessionTable::new(RULE.sweep_micros);
    assert_eq!(table.pins_at(s(1), 50), [WorkerId(0); 2]);
    assert!(table.is_empty(), "the read makes no key");
    table.lookup(s(1), 50, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(7), 0);
    let held = table.held(s(1));
    assert_eq!(table.pins_at(s(1), 1_099), [WorkerId(7), WorkerId(0)]);
    assert_eq!(table.pins_at(s(1), 1_100), [WorkerId(0); 2], "its end");
    assert_eq!(table.pins_at(s(1), u64::MAX), [WorkerId(0); 2]);
    assert_eq!(table.held(s(1)), held, "nothing renewed or forgotten");
    // Even without a TTL, `pins_at` returns no pins at `u64::MAX` or for an unread key.
    let for_ever = SessionRule {
        ttl_micros: None,
        sweep_micros: 0,
        ..RULE
    };
    table.lookup(s(2), 50, &for_ever);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(9), 0);
    assert_eq!(
        table.pins_at(s(2), u64::MAX - 1),
        [WorkerId(9), WorkerId(0)]
    );
    assert_eq!(table.pins_at(s(2), u64::MAX), [WorkerId(0); 2]);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(3), 0);
    assert_eq!(table.pins_at(s(3), 50), [WorkerId(0); 2]);
}

/// For a current pin, idle time here counts microseconds since the last decision read the key.
#[test]
fn an_operators_read_tells_a_keys_pins_and_its_idle_time_with_nothing_written() {
    let table = SessionTable::new(RULE.sweep_micros);
    assert_eq!(table.pins_and_idle_at(s(1), 50), None);
    assert!(table.is_empty(), "the read makes no key");
    table.lookup(s(1), 50, &RULE);
    assert_eq!(table.pins_and_idle_at(s(1), 60), None, "a key with no pin");
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(7), 0);
    table.lookup(s(1), 80, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(9), 0);
    let held = table.held(s(1));
    let pins = [WorkerId(9), WorkerId(7)];
    assert_eq!(table.pins_and_idle_at(s(1), 80), Some((pins, 0)));
    assert_eq!(table.pins_and_idle_at(s(1), 1_099), Some((pins, 1_019)));
    assert_eq!(table.pins_and_idle_at(s(1), 1_100), None, "its end");
    assert_eq!(table.pins_and_idle_at(s(1), u64::MAX), None);
    assert_eq!(table.held(s(1)), held, "nothing renewed or forgotten");
    assert_eq!(table.len(), 1);
}

#[test]
fn an_expired_key_is_forgotten_at_its_lookup_before_any_sweep() {
    let rarely = SessionTable::new(1_000_000);
    rarely.lookup(s(1), 0, &RULE);
    rarely.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(rarely.lookup(s(1), 500, &RULE), [WorkerId(1), WorkerId(0)]);
    assert_eq!(rarely.lookup(s(1), 2_000, &RULE), [WorkerId(0); 2]);
}

/// With a TTL, use the idle end if the interval is zero or rounding would give `u64::MAX` (never).
#[test]
fn a_keys_end_is_never_rounded_to_no_end() {
    let table = SessionTable::new(RULE.sweep_micros);
    let ends = |key, now, sweep_micros| {
        let rule = SessionRule {
            ttl_micros: Some(60),
            sweep_micros,
            ..RULE
        };
        table.lookup(s(key), now, &rule);
        table.held(s(key)).map(|(_, ends)| ends)
    };
    assert_eq!(ends(1, 10, 0), Some(SessionExpiry::At(70)));
    // The clock's last instant is a multiple of five.
    assert_eq!(
        ends(2, u64::MAX - 63, 5),
        Some(SessionExpiry::At(u64::MAX - 3))
    );
}

/// This boundary case gives one key two rules. The engine normally uses one rule per key.
#[test]
fn an_end_another_rule_wrote_stays_inside_one_interval_alone() {
    let table = SessionTable::new(RULE.sweep_micros);
    let ends = |key, now, ttl, sweep_micros| {
        let rule = SessionRule {
            ttl_micros: Some(ttl),
            sweep_micros,
            ..RULE
        };
        table.lookup(s(key), now, &rule);
        table.held(s(key)).map(|(_, ends)| ends)
    };
    // The old expiry is 10 µs past the new idle end. Rounding afresh would give 1,100 µs.
    assert_eq!(ends(1, 30, 1_000, 70), Some(SessionExpiry::At(1_050)));
    assert_eq!(ends(1, 40, 1_000, 100), Some(SessionExpiry::At(1_050)));
    // An end exactly one interval above the new idle end is replaced.
    assert_eq!(ends(2, 0, 1_100, 0), Some(SessionExpiry::At(1_100)));
    assert_eq!(ends(2, 0, 1_000, 100), Some(SessionExpiry::At(1_000)));
}

/// Recorded rows never advance time, so compare request and host sweeps to a model of the gateway.
#[test]
fn a_keys_pins_end_as_an_entry_of_the_gateways_sticky_map_does() {
    let mut seed = 7_u64;
    let mut draw = |bound: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % bound
    };
    let (mut requests, mut differ) = (0_u32, 0_u32);
    for history in 0..20_000 {
        let idle = [1, 7, 30, 60, 61, 100, 240, 1_000][draw(8) as usize];
        let interval = [1, 7, 60, 100, 3_600][draw(5) as usize];
        let rule = SessionRule {
            ttl_micros: Some(idle),
            sweep_micros: interval,
            ..RULE
        };
        let table = SessionTable::new(interval).with_shards(1);
        // Only ticks evict entries idle for at least the TTL. Each use renews without a TTL check.
        let (mut used, mut tick) = (None, interval);
        let mut now = 0;
        for _ in 0..2 + draw(39) {
            let long = 1 + draw(2 * idle + 2 * interval);
            now += [0, 1, long, 1 + draw(idle + 1)][draw(4) as usize];
            if history % 2 == 1 {
                table.sweep_due(now);
            }
            let kept = table.lookup(s(1), now, &rule) != [WorkerId(0); 2];
            table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
            // A tick at a use's instant runs ahead of the use.
            while tick <= now {
                if used.is_some_and(|used| tick - used >= idle) {
                    used = None;
                }
                tick += interval;
            }
            differ += u32::from(kept != used.replace(now).is_some());
            requests += 1;
        }
    }
    assert_eq!((differ, requests), (0, 420_215), "answers that differ");
}

#[test]
fn an_older_lookup_cannot_shorten_a_newer_touch() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(7), 500, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(1), 0);

    table.lookup(s(7), 1_000, &RULE);
    table.lookup(s(7), 600, &ORIGINAL);

    assert_eq!(
        table.held(s(7)),
        Some(([WorkerId(1), WorkerId(0)], SessionExpiry::At(2_000)))
    );
    assert_eq!(
        table.claim(s(7), [WorkerId(1), WorkerId(0)], WorkerId(2), 0, &ORIGINAL),
        Claim::Made(WorkerId(2))
    );
    assert_eq!(table.lookup(s(7), 1_600, &RULE), [WorkerId(2), WorkerId(1)]);
}

/// An unclaimed key can be live even with no pins.
#[test]
fn the_pass_keeps_a_key_read_and_not_yet_claimed() {
    let rule = SessionRule {
        ttl_micros: Some(100),
        sweep_micros: 1_000,
        ..ORIGINAL
    };
    let table = SessionTable::new(rule.sweep_micros);
    table.lookup(s(1), 10, &rule);
    assert_eq!(table.lookup(s(1), 1_005, &rule), [WorkerId(0); 2]);
    table.lookup(s(2), 1_010, &rule);
    let claim = table.claim(s(1), [WorkerId(0); 2], WorkerId(3), 0, &rule);
    assert_eq!(claim, Claim::Made(WorkerId(3)));
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(3)), WorkerId(3), 0);
    assert_eq!(table.lookup(s(1), 1_020, &rule), [WorkerId(3), WorkerId(0)]);
}

#[test]
fn a_hosts_sweep_drops_the_keys_past_their_end_with_no_read() {
    let table = SessionTable::new(RULE.sweep_micros).with_shards(8);
    table.lookup(mixed(1), 0, &RULE);
    table.dispatched(mixed(1), SessionVerdict::Pinned, WorkerId(1), 0);
    table.lookup(mixed(2), 900, &RULE);
    table.dispatched(mixed(2), SessionVerdict::Pinned, WorkerId(2), 0);
    // The read at 900 µs set the next pass for 1,000 µs. The timer at 950 µs walks no shards.
    table.sweep_due(950);
    assert_eq!(table.len(), 2);
    table.sweep_due(1_100);
    assert_eq!(table.pins(mixed(1)), None);
    assert_eq!(table.pins(mixed(2)), Some([WorkerId(2), WorkerId(0)]));
}
