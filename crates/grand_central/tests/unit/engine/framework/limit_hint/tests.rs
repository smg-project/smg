use super::*;

/// Full host share and a bucket holding the entire per-minute budget.
fn lack(asked: f64, spent: f64, budget: f64) -> Lack {
    Lack {
        asked,
        spent,
        budget,
        bucket: budget,
        bound: budget,
    }
}

/// The share scales the host budget. The stated per-minute amount still bounds one request.
fn lack_of_share(asked: f64, spent: f64, stated: f64, share: f64) -> Lack {
    Lack {
        bound: stated,
        ..lack(asked, spent, stated * share)
    }
}

fn lack_in(asked: f64, spent: f64, budget: f64, seconds: f64) -> Lack {
    Lack {
        bucket: budget * seconds / 60.0,
        ..lack(asked, spent, budget)
    }
}

/// Round refill time up to whole seconds, at least one for a temporary shortfall.
/// A request above the stated amount can never fit.
#[test]
fn a_budget_says_how_long_it_keeps_a_request_out() {
    assert_eq!(lack(1.0, 59.0, 60.0).wait(), Wait::None);
    assert_eq!(lack(1.0, 59.5, 60.0).wait(), Wait::Secs(1));
    assert_eq!(lack(1.0, 60.0, 60.0).wait(), Wait::Secs(1));
    assert_eq!(lack(30.0, 60.0, 60.0).wait(), Wait::Secs(30));
    assert_eq!(lack(60.0, 60.0, 60.0).wait(), Wait::Secs(60));
    assert_eq!(lack(61.0, 0.0, 60.0).wait(), Wait::Never);
    assert_eq!(lack(61.0, 60.0, 60.0).wait(), Wait::Never);

    assert_eq!(lack(1.0, 6.0, 6.0).wait(), Wait::Secs(10));
    assert_eq!(lack(1.0, 5.5, 6.0).wait(), Wait::Secs(5));
    assert_eq!(lack(1.0, 5.25, 6.0).wait(), Wait::Secs(3));

    // Infinity represents an unstated amount, which imposes no wait.
    assert_eq!(lack(1e9, 1e12, f64::INFINITY).wait(), Wait::None);
}

#[test]
fn a_budget_in_debt_stops_at_the_most_a_hint_holds() {
    assert_eq!(lack(1.0, 179.0, 60.0).wait(), Wait::Secs(120));
    assert_eq!(lack(1.0, 65_593.0, 60.0).wait(), Wait::Secs(65_534));
    assert_eq!(lack(1.0, 65_594.0, 60.0).wait(), Wait::Secs(65_535));
    assert_eq!(lack(1.0, 120_000.0, 60.0).wait(), Wait::Secs(65_535));
}

/// Eighths keep the reference bucket calculation exact before rounding the wait.
#[test]
fn the_wait_is_the_wait_of_a_bucket_of_the_same_size_and_refill() {
    let mut waits = 0;
    for capacity in [15.0_f64, 30.0, 60.0, 120.0, 240.0, 3840.0] {
        let a_second = capacity / 60.0;
        for eighths in 0..=8_u32 {
            let spent = capacity * f64::from(eighths) / 8.0;
            let available = capacity - spent;
            for needed in [1.0, 2.0, capacity / 2.0, capacity, capacity + 1.0] {
                let bucket = if needed > capacity {
                    Wait::Never
                } else if needed <= available {
                    Wait::None
                } else {
                    let secs = ((needed - available) / a_second).ceil().max(1.0);
                    waits += 1;
                    Wait::Secs(secs as u16)
                };
                assert_eq!(
                    lack(needed, spent, capacity).wait(),
                    bucket,
                    "{needed} of {capacity} with {spent} spent"
                );
            }
        }
    }
    assert!(waits > 50, "{waits} rows of the table wait");
}

/// `Never` outranks every finite wait but maps to zero. With no shortfall the hint defaults to one.
#[test]
fn the_hint_is_the_longest_wait_and_zero_where_no_retry_helps() {
    let hint = |lacks: &[Lack]| {
        let waits = lacks.iter().copied().map(Lack::wait);
        waits.fold(Wait::None, Wait::max).hint()
    };
    let one = lack(1.0, 60.0, 60.0);
    let ten = lack(1.0, 6.0, 6.0);
    let room = lack(1.0, 0.0, 60.0);
    let never = lack(61.0, 0.0, 60.0);
    assert_eq!(hint(&[one]), 1);
    assert_eq!(hint(&[one, ten]), 10);
    assert_eq!(hint(&[ten, one, room]), 10);
    assert_eq!(hint(&[ten, never]), 0);
    assert_eq!(hint(&[never, room]), 0);
    assert_eq!(hint(&[room]), 1);
    assert_eq!(hint(&[]), 1);
    assert!(Wait::None < Wait::Secs(1));
    assert!(Wait::Secs(1) < Wait::Secs(65_535));
    assert!(Wait::Secs(65_535) < Wait::Never);
}

/// Shortening the burst leaves the per-minute refill rate unchanged.
#[test]
fn a_short_bucket_holds_its_seconds_of_the_budget() {
    assert_eq!(lack_in(1.0, 0.0, 60.0, 1.0).wait(), Wait::None);
    assert_eq!(lack_in(1.0, 0.5, 60.0, 1.0).wait(), Wait::Secs(1));
    assert_eq!(lack_in(1.0, 1.0, 60.0, 1.0).wait(), Wait::Secs(1));
    assert_eq!(lack_in(1.0, 3.0, 60.0, 1.0).wait(), Wait::Secs(3));
    assert_eq!(lack_in(1.0, 99.0, 600.0, 10.0).wait(), Wait::None);
    assert_eq!(lack_in(1.0, 100.0, 600.0, 10.0).wait(), Wait::Secs(1));
    assert_eq!(lack_in(50.0, 100.0, 600.0, 10.0).wait(), Wait::Secs(5));
    for (asked, spent) in [(1.0, 59.0), (1.0, 60.0), (30.0, 60.0), (61.0, 0.0)] {
        assert_eq!(lack_in(asked, spent, 60.0, 60.0), lack(asked, spent, 60.0));
    }
}

/// For a request larger than the bucket but within the stated limit, the wait is for
/// a full bucket. The full charge leaves the excess as debt.
#[test]
fn a_request_larger_than_the_bucket_needs_it_full_and_leaves_a_debt() {
    // At 6,000 per minute a one-second bucket holds 100 and refills at 100 per second.
    let larger = |spent| lack_in(800.0, spent, 6_000.0, 1.0);
    assert_eq!(larger(0.0).wait(), Wait::None);
    assert!(larger(0.0).room());
    assert_eq!(larger(1.0).wait(), Wait::Secs(1));
    assert_eq!(larger(100.0).wait(), Wait::Secs(1));
    assert_eq!(larger(250.0).wait(), Wait::Secs(3));
    // Repaying 700 plus one unit takes 7.01 seconds, rounded up to the same wait as 800.
    assert_eq!(lack_in(1.0, 800.0, 6_000.0, 1.0).wait(), Wait::Secs(8));
    assert_eq!(lack_in(100.0, 800.0, 6_000.0, 1.0).wait(), Wait::Secs(8));
    assert_eq!(lack_in(1.0, 99.0, 6_000.0, 1.0).wait(), Wait::None);
    assert_eq!(lack_in(6_000.0, 0.0, 6_000.0, 1.0).wait(), Wait::None);
    assert_eq!(lack_in(6_001.0, 0.0, 6_000.0, 1.0).wait(), Wait::Never);
    assert!(!lack_in(6_001.0, 0.0, 6_000.0, 1.0).room());
}

/// Charging uses `room` and the retry hint uses `wait`, so the two must agree.
#[test]
fn room_is_said_exactly_where_no_wait_is() {
    let mut rooms = 0;
    for seconds in [1.0, 7.0, 30.0, 60.0] {
        for budget in [6.0_f64, 60.0, 600.0, f64::INFINITY] {
            for spent in [0.0, 0.5, 1.0, 9.0, 10.0, 100.0, 599.0, 600.0, 7_000.0] {
                for asked in [0.0, 1.0, 2.5, 10.0, 60.0, 600.0, 601.0] {
                    let lack = lack_in(asked, spent, budget, seconds);
                    let room = lack.room();
                    assert_eq!(room, lack.wait() == Wait::None, "{lack:?}");
                    rooms += usize::from(room);
                }
            }
        }
    }
    assert!(rooms > 100, "{rooms} rows of the table have room");
}

/// With eight equal shares of 60,000 tokens per minute, each host gets 7,500.
#[test]
fn a_request_over_a_shares_budget_needs_a_full_counter_up_to_the_stated_amount() {
    let of = |asked: f64, spent: f64| lack_of_share(asked, spent, 60_000.0, 0.125);
    assert!(of(7_500.0, 0.0).room());
    assert_eq!(of(7_500.0, 1.0).wait(), Wait::Secs(1));
    for asked in [7_501.0, 8_000.0, 60_000.0] {
        assert!(of(asked, 0.0).room(), "{asked}");
        assert_eq!(of(asked, 0.0).wait(), Wait::None, "{asked}");
        assert!(!of(asked, 1.0).room(), "{asked}, one token spent");
        assert_eq!(of(asked, 1.0).wait(), Wait::Secs(1), "{asked}");
    }
    assert!(!of(60_001.0, 0.0).room());
    assert_eq!(of(60_001.0, 0.0).wait(), Wait::Never);
    // After 8,000 tokens the host owes 500. At 125 tokens per second, another 500 needs
    // eight seconds and a full counter needs 64.
    assert_eq!(of(500.0, 8_000.0).wait(), Wait::Secs(8));
    assert_eq!(of(8_000.0, 8_000.0).wait(), Wait::Secs(64));
    assert!(!lack(60_001.0, 0.0, 60_000.0).room());
    assert_eq!(lack(60_001.0, 0.0, 60_000.0).wait(), Wait::Never);
    for share in [0.125, 0.25, 0.5] {
        for spent in [0.0, 1.0, 7_500.0, 8_000.0, 60_000.0] {
            for asked in [0.0, 500.0, 7_500.0, 7_501.0, 30_000.0, 60_000.0, 60_001.0] {
                let lack = lack_of_share(asked, spent, 60_000.0, share);
                assert_eq!(lack.room(), lack.wait() == Wait::None, "{lack:?}");
            }
        }
    }
}
