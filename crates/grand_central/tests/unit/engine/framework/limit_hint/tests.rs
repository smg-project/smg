use super::*;

/// What a request that asks `asked` lacks of a budget of `budget` a minute
/// of which `spent` is spent, where the bucket holds the whole budget and
/// the host holds the whole share: the limit states the budget itself.
fn lack(asked: f64, spent: f64, budget: f64) -> Lack {
    Lack {
        asked,
        spent,
        budget,
        bucket: budget,
        bound: budget,
    }
}

/// [`lack`] in a host that holds `share` of a limit that states `stated` a
/// minute: its budget is that part, and a request may ask up to `stated`.
fn lack_of_share(asked: f64, spent: f64, stated: f64, share: f64) -> Lack {
    Lack {
        bound: stated,
        ..lack(asked, spent, stated * share)
    }
}

/// [`lack`] where the bucket holds `seconds` of the budget's sixty.
fn lack_in(asked: f64, spent: f64, budget: f64, seconds: f64) -> Lack {
    Lack {
        bucket: budget * seconds / 60.0,
        ..lack(asked, spent, budget)
    }
}

/// A budget with room keeps a request out for no time. One that lacks a
/// part says the seconds until that part fills again, rounded up and one
/// at least. An ask over the whole budget is never taken, and an amount a
/// limit does not state has room for any ask.
#[test]
fn a_budget_says_how_long_it_keeps_a_request_out() {
    // Sixty a minute fill one a second.
    assert_eq!(lack(1.0, 59.0, 60.0).wait(), Wait::None);
    assert_eq!(lack(1.0, 59.5, 60.0).wait(), Wait::Secs(1));
    assert_eq!(lack(1.0, 60.0, 60.0).wait(), Wait::Secs(1));
    assert_eq!(lack(30.0, 60.0, 60.0).wait(), Wait::Secs(30));
    // A whole budget asked of a spent one comes back in a minute.
    assert_eq!(lack(60.0, 60.0, 60.0).wait(), Wait::Secs(60));
    assert_eq!(lack(61.0, 0.0, 60.0).wait(), Wait::Never);
    assert_eq!(lack(61.0, 60.0, 60.0).wait(), Wait::Never);

    // Six a minute fill one in ten seconds.
    assert_eq!(lack(1.0, 6.0, 6.0).wait(), Wait::Secs(10));
    assert_eq!(lack(1.0, 5.5, 6.0).wait(), Wait::Secs(5));
    assert_eq!(lack(1.0, 5.25, 6.0).wait(), Wait::Secs(3));

    // An amount the limit does not state.
    assert_eq!(lack(1e9, 1e12, f64::INFINITY).wait(), Wait::None);
}

/// A budget in debt by more than a minute's amount says a longer wait,
/// and the count stops at the most a hint holds.
#[test]
fn a_budget_in_debt_stops_at_the_most_a_hint_holds() {
    assert_eq!(lack(1.0, 179.0, 60.0).wait(), Wait::Secs(120));
    assert_eq!(lack(1.0, 65_593.0, 60.0).wait(), Wait::Secs(65_534));
    assert_eq!(lack(1.0, 65_594.0, 60.0).wait(), Wait::Secs(65_535));
    assert_eq!(lack(1.0, 120_000.0, 60.0).wait(), Wait::Secs(65_535));
}

/// The rule is a token bucket's, held here by that bucket's own formula
/// written out: what is needed less what is available, over what a second
/// fills, rounded up and one second at least; and never for a need over
/// the bucket's size. Every number of the table is a whole count of
/// eighths, so neither side rounds.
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

/// The hint of a shed is the longest wait among the budgets that refused
/// the request: the greatest of their waits, by the waits' own order. It
/// is zero where one of them is never taken: no retry helps. A budget
/// with room adds nothing, and with no budget that lacks the hint keeps
/// its floor of one.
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
    // The order a hint reads: no wait, a shorter wait, a longer, never.
    assert!(Wait::None < Wait::Secs(1));
    assert!(Wait::Secs(1) < Wait::Secs(65_535));
    assert!(Wait::Secs(65_535) < Wait::Never);
}

/// A bucket of some seconds of the budget holds that part of it, and the
/// budget still fills its whole amount in a minute. A request needs room
/// in the bucket for what it asks: sixty a minute under one second of
/// burst let one request through a full bucket, and the next waits a
/// second. Sixty seconds are the whole budget.
#[test]
fn a_short_bucket_holds_its_seconds_of_the_budget() {
    // One second of sixty a minute: a bucket of one.
    assert_eq!(lack_in(1.0, 0.0, 60.0, 1.0).wait(), Wait::None);
    assert_eq!(lack_in(1.0, 0.5, 60.0, 1.0).wait(), Wait::Secs(1));
    assert_eq!(lack_in(1.0, 1.0, 60.0, 1.0).wait(), Wait::Secs(1));
    assert_eq!(lack_in(1.0, 3.0, 60.0, 1.0).wait(), Wait::Secs(3));
    // Ten seconds of six hundred a minute: a bucket of a hundred, which
    // fills ten a second.
    assert_eq!(lack_in(1.0, 99.0, 600.0, 10.0).wait(), Wait::None);
    assert_eq!(lack_in(1.0, 100.0, 600.0, 10.0).wait(), Wait::Secs(1));
    assert_eq!(lack_in(50.0, 100.0, 600.0, 10.0).wait(), Wait::Secs(5));
    for (asked, spent) in [(1.0, 59.0), (1.0, 60.0), (30.0, 60.0), (61.0, 0.0)] {
        assert_eq!(lack_in(asked, spent, 60.0, 60.0), lack(asked, spent, 60.0));
    }
}

/// A request that asks more than the bucket holds, and no more than the
/// whole budget, needs the bucket full: it counts for the whole bucket.
/// It takes its whole ask, so the request behind it waits until the refill
/// has paid what crossed the bucket and the bucket has room again. One
/// that asks more than the whole budget is never taken, whatever the
/// bucket holds.
#[test]
fn a_request_larger_than_the_bucket_needs_it_full_and_leaves_a_debt() {
    // Six thousand a minute under one second of burst: a bucket of a
    // hundred, which fills a hundred a second.
    let larger = |spent| lack_in(800.0, spent, 6_000.0, 1.0);
    assert_eq!(larger(0.0).wait(), Wait::None);
    assert!(larger(0.0).room());
    assert_eq!(larger(1.0).wait(), Wait::Secs(1));
    assert_eq!(larger(100.0).wait(), Wait::Secs(1));
    assert_eq!(larger(250.0).wait(), Wait::Secs(3));
    // Behind it the counter holds its eight hundred spent. A request of one
    // waits for seven hundred and one of them, and one of the bucket's
    // size for the eight hundred.
    assert_eq!(lack_in(1.0, 800.0, 6_000.0, 1.0).wait(), Wait::Secs(8));
    assert_eq!(lack_in(100.0, 800.0, 6_000.0, 1.0).wait(), Wait::Secs(8));
    assert_eq!(lack_in(1.0, 99.0, 6_000.0, 1.0).wait(), Wait::None);
    // The whole budget is the most a request may ask.
    assert_eq!(lack_in(6_000.0, 0.0, 6_000.0, 1.0).wait(), Wait::None);
    assert_eq!(lack_in(6_001.0, 0.0, 6_000.0, 1.0).wait(), Wait::Never);
    assert!(!lack_in(6_001.0, 0.0, 6_000.0, 1.0).room());
}

/// Room and no wait are one answer under every bucket: a limit charges a
/// request by the first and names its wait by the second.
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

/// A host that holds a share of a limit keeps that share of the amount as
/// its budget. A request that asks more than that budget, and no more than
/// the amount as the limit states it, has room where the counter stands
/// full: it counts at the whole bucket, as a request over a short bucket
/// does. One that asks more than the stated amount is never taken. Eight
/// hosts share sixty thousand tokens a minute here: 7,500 each.
#[test]
fn a_request_over_a_shares_budget_needs_a_full_counter_up_to_the_stated_amount() {
    let of = |asked: f64, spent: f64| lack_of_share(asked, spent, 60_000.0, 0.125);
    // What fits the budget is judged as before.
    assert!(of(7_500.0, 0.0).room());
    assert_eq!(of(7_500.0, 1.0).wait(), Wait::Secs(1));
    // Over the budget and within the stated amount: a full counter alone.
    for asked in [7_501.0, 8_000.0, 60_000.0] {
        assert!(of(asked, 0.0).room(), "{asked}");
        assert_eq!(of(asked, 0.0).wait(), Wait::None, "{asked}");
        assert!(!of(asked, 1.0).room(), "{asked}, one token spent");
        assert_eq!(of(asked, 1.0).wait(), Wait::Secs(1), "{asked}");
    }
    // Over the stated amount: never, whatever is spent.
    assert!(!of(60_001.0, 0.0).room());
    assert_eq!(of(60_001.0, 0.0).wait(), Wait::Never);
    // Behind a request of 8,000 the counter owes 500 over its bucket. A
    // request of 500 fits in 8 seconds, and a second one of 8,000 needs
    // the counter full, 64 seconds on.
    assert_eq!(of(500.0, 8_000.0).wait(), Wait::Secs(8));
    assert_eq!(of(8_000.0, 8_000.0).wait(), Wait::Secs(64));
    // At the whole share the stated amount is the budget itself: nothing
    // over it has room.
    assert!(!lack(60_001.0, 0.0, 60_000.0).room());
    assert_eq!(lack(60_001.0, 0.0, 60_000.0).wait(), Wait::Never);
    // Room and no wait are one answer under a share too.
    for share in [0.125, 0.25, 0.5] {
        for spent in [0.0, 1.0, 7_500.0, 8_000.0, 60_000.0] {
            for asked in [0.0, 500.0, 7_500.0, 7_501.0, 30_000.0, 60_000.0, 60_001.0] {
                let lack = lack_of_share(asked, spent, 60_000.0, share);
                assert_eq!(lack.room(), lack.wait() == Wait::None, "{lack:?}");
            }
        }
    }
}
