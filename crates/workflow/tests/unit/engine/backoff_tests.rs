//! The exponential retry delays: a base of 100 ms and a cap of one second
//! give intervals that grow by half up to the cap, and each delay lies within
//! half of its interval either way.

use std::ops::RangeInclusive;

use rand::{rngs::StdRng, RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

use super::*;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Data;

impl WorkflowData for Data {
    fn workflow_type() -> &'static str {
        "backoff-test"
    }
}

const BASE: Duration = Duration::from_millis(100);
const MAX: Duration = Duration::from_secs(1);

/// The interval of each attempt: times 1.5 until it reaches the cap.
const INTERVALS_NANOS: [u64; 8] = [
    100_000_000,
    150_000_000,
    225_000_000,
    337_500_000,
    506_250_000,
    759_375_000,
    1_000_000_000,
    1_000_000_000,
];

fn spread(interval_nanos: u64) -> RangeInclusive<Duration> {
    let interval = Duration::from_nanos(interval_nanos);
    interval / 2..=interval * 3 / 2 + Duration::from_nanos(1)
}

#[test]
fn exponential_strategy_draws_each_delay_within_the_spread_of_its_interval() {
    let mut backoff = WorkflowEngine::<Data>::create_backoff(&BackoffStrategy::Exponential {
        base: BASE,
        max: MAX,
    });
    for interval in INTERVALS_NANOS {
        let delay = backoff.next_backoff();
        assert!(
            spread(interval).contains(&delay),
            "{delay:?} outside {:?}",
            spread(interval)
        );
    }
}

#[test]
fn exponential_delays_from_a_seeded_source_stay_within_each_spread() {
    let mut source = StdRng::seed_from_u64(7);
    for _ in 0..100 {
        let mut backoff = ExponentialBackoff::new(BASE, MAX);
        for interval in INTERVALS_NANOS {
            let delay = backoff.next_delay(source.random::<f64>());
            assert!(
                spread(interval).contains(&delay),
                "{delay:?} outside {:?}",
                spread(interval)
            );
        }
    }
}

#[test]
fn exponential_delays_reach_both_ends_of_each_spread() {
    let mut lowest = ExponentialBackoff::new(BASE, MAX);
    let mut highest = ExponentialBackoff::new(BASE, MAX);
    for interval in INTERVALS_NANOS {
        let interval = Duration::from_nanos(interval);
        assert_eq!(lowest.next_delay(0.0), interval / 2);
        let top = highest.next_delay(1.0 - f64::EPSILON);
        assert!(
            top >= interval * 3 / 2 && top <= interval * 3 / 2 + Duration::from_nanos(1),
            "{top:?} is not the top of the spread of {interval:?}"
        );
    }
}
