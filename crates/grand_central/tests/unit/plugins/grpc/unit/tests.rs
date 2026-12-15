use std::time::{Duration, Instant};

use super::Unit;
use crate::plugins::shared::{breaker::Latency, config::BreakerSpec, Budget};

const BUDGET: u64 = 1_000;

fn seeded(micros: u64) -> Budget {
    Budget::seeded(u32::try_from(micros).unwrap_or(u32::MAX))
}

fn unit() -> Unit {
    Unit::new("unit", BreakerSpec::default())
}

/// Neither side spends half the budget on its own. Together they cross the median threshold.
#[test]
fn the_last_close_of_a_decision_takes_its_charges_as_one_sample() {
    let unit = unit();
    for decision in 1..=Latency::EVERY as u64 {
        assert!(!unit.enter(decision));
        assert!(!unit.enter(decision), "the other side of the pair");
        unit.charge(decision, 300, BUDGET);
        unit.charge(decision, 300, BUDGET);
        unit.leave(decision, &seeded(BUDGET), || 5);
        assert_eq!(unit.opens(), 0, "one open is still to close");
        unit.leave(decision, &seeded(BUDGET), || 5);
    }
    assert_eq!(unit.opens(), 1, "the window's first read");
}

/// An in-process request may omit its budget. The maximum seed alone would hide a 60% frame charge.
#[test]
fn a_charge_is_read_against_its_frame_under_a_wider_budget() {
    let unit = unit();
    let widest = u64::from(u32::MAX);
    for decision in 1..=Latency::EVERY as u64 {
        assert!(!unit.enter(decision));
        unit.charge(decision, 600, BUDGET);
        unit.leave(decision, &seeded(widest), || 5);
    }
    assert_eq!(unit.opens(), 1, "the window's first read");
}

/// Three calls at 40% of their frames still use 40% of the combined frames.
#[test]
fn three_calls_under_half_their_frames_are_no_slow_sample() {
    let unit = unit();
    let widest = u64::from(u32::MAX);
    for decision in 1..=Latency::EVERY as u64 {
        assert!(!unit.enter(decision));
        for _ in 0..3 {
            unit.charge(decision, 400, BUDGET);
        }
        unit.leave(decision, &seeded(widest), || 5);
    }
    assert_eq!(unit.opens(), 0);
}

#[test]
fn the_charges_of_a_decision_do_not_carry_into_the_next() {
    let unit = unit();
    for decision in 1..=Latency::EVERY as u64 {
        assert!(!unit.enter(decision));
        unit.charge(decision, if decision == 1 { 900 } else { 100 }, BUDGET);
        unit.leave(decision, &seeded(BUDGET), || 5);
    }
    assert_eq!(unit.opens(), 0);
}

/// A frame may be read after its decision closed.
#[test]
fn a_charge_that_names_another_decision_is_dropped() {
    let unit = unit();
    for decision in 1..=Latency::EVERY as u64 {
        assert!(!unit.enter(decision));
        unit.charge(decision + 1_000, 900, BUDGET);
        unit.leave(decision, &seeded(BUDGET), || 5);
    }
    assert_eq!(unit.opens(), 0);
}

#[test]
fn a_decision_that_charged_nothing_is_no_sample() {
    let unit = unit();
    let idle = Latency::EVERY as u64 / 2;
    for decision in 1..=idle {
        assert!(!unit.enter(decision));
        unit.leave(decision, &seeded(BUDGET), || 5);
    }
    for decision in idle + 1..=idle + Latency::EVERY as u64 {
        assert!(!unit.enter(decision));
        unit.charge(decision, 600, BUDGET);
        unit.leave(decision, &seeded(BUDGET), || 5);
    }
    assert_eq!(unit.opens(), 1, "the 64 charged decisions are the window");
}

#[test]
fn what_a_decision_charged_so_far_is_read_by_its_number() {
    let unit = unit();
    assert!(!unit.enter(1));
    assert_eq!(unit.charged(1), 0);
    unit.charge(1, 300, BUDGET);
    unit.charge(1, 200, BUDGET);
    assert_eq!((unit.charged(1), unit.charged(2)), (500, 0));
    unit.leave(1, &seeded(BUDGET), || 5);
    assert!(!unit.enter(2));
    assert_eq!(unit.charged(2), 0, "the next decision starts over");
    unit.leave(2, &seeded(BUDGET), || 5);
}

#[test]
fn a_failure_marks_its_decision_and_a_report_marks_none() {
    let unit = unit();
    assert!(!unit.enter(1));
    unit.fail(5);
    assert!(unit.failed_in(1));
    assert!(unit.enter(1), "the other side finds the decision failed");
    unit.leave(1, &seeded(BUDGET), || 5);
    unit.leave(1, &seeded(BUDGET), || 5);
    assert!(!unit.enter(2), "the next decision starts clean");
    unit.report(5);
    assert!(!unit.failed_in(2), "a stream's failure marks no decision");
    unit.leave(2, &seeded(BUDGET), || 5);
    // Five failures in the window: the default threshold.
    for _ in 0..3 {
        assert!(!unit.is_open(5));
        unit.report(5);
    }
    assert!(unit.is_open(5));
    assert_eq!(unit.opens(), 1);
}

/// Count at most one `Decide` failure per plugin per 100 ms pause from the last counted failure.
#[test]
fn the_streams_of_one_plugin_count_as_one_lane_at_any_phases() {
    // A half pause would count the second thread's retries and open the breaker at 251 ms.
    let unit = Unit::new(
        "unit",
        BreakerSpec {
            failures: 4,
            window_micros: 60_000_000,
            cooldown_micros: 60_000_000,
        },
    );
    let start = Instant::now();
    for millis in [0, 1, 100, 151, 200, 251] {
        unit.stream_failed(start + Duration::from_millis(millis), || 5);
    }
    assert_eq!(unit.opens(), 0, "three pauses, three failures");
    unit.stream_failed(start + Duration::from_millis(300), || 5);
    assert_eq!(unit.opens(), 1, "the fourth pause's failure opens");
}
